"""
Policy amortization of the frozen soft MPC (behaviour cloning) with a safety layer.

    

Evaluation: evaluation2.py --controllers amortized --model models/policy_r1.joblib ...

Information used by the policy = information used by the MPC (no future EVs):
connected EVs (energy, target, departure), day-ahead prices, and EV2Gym's transformer
limit / load / PV forecast (the same update_tr_power the MPC calls).
"""

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import joblib
import numpy as np

from ml_empc import ML_eMPC_V2G, DegradationAware_eMPC_V2G

FEATURE_VERSION = 2               
URGENCY_MARGIN_STEPS = 1          
FLEET_SAFETY = 0.6                
IDLE = 0.05                      



def _eta(eff, mode):
    return ML_eMPC_V2G.normalize_efficiency(eff, mode)


class Featurizer:
    """Per-port features P (n_ports x 8) and shared features g, from current, observable data."""

    def __init__(self, env, horizon=25):
        assert env.number_of_transformers == 1, "features assume one transformer"
        self.env, self.H = env, horizon
        self.T = env.timescale / 60
        # helper used only for EV2Gym's transformer forecast (no optimization is solved)
        self.helper = ML_eMPC_V2G(env, control_horizon=horizon)
        tr = env.transformers[0]
        self.tr_scale = float(max(np.max(np.abs(tr.max_power)), 1e-6))
        ch = np.abs(env.charge_prices[0, :])
        dis = np.abs(env.discharge_prices[0, :])
        self.price_scale = float(max(ch.max(), 1e-6))
        self.ch = np.concatenate([ch, np.repeat(ch[-1], horizon)]) / self.price_scale
        self.dis = np.concatenate([dis, np.repeat(dis[-1], horizon)]) / self.price_scale

    def port_features(self, t):
        rows = []
        for cs in self.env.charging_stations:
            ev = cs.evs_connected[0]
            if ev is None:
                rows.append([0.0] * 8)
                continue
            cap = ev.battery_capacity
            departure = min(ev.time_of_departure + 1, self.env.simulation_length)   # same rule as the MPC
            steps_left = max(1, departure - t)                          # decision steps incl. now
            pch = min(cs.get_max_power(), ev.max_ac_charge_power) * _eta(ev.charge_efficiency, "charge")
            need = max(0.0, ev.desired_capacity - ev.current_capacity)
            urgency = need / max(pch * self.T * steps_left, 1e-6)
            rows.append([1.0,
                         ev.current_capacity / cap,
                         ev.desired_capacity / cap,
                         need / cap,
                         min(steps_left / self.H, 4.0),
                         min(urgency, 3.0),
                         ev.min_battery_capacity / cap,
                         float(ev.time_of_arrival == t)])            # arrival step: MPC relaxes the floor
        return np.asarray(rows, dtype=np.float32)

    def __call__(self):
        t = self.env.current_step
        self.helper.update_tr_power(t)
        P = self.port_features(t)
        lim = self.helper.tr_power_limit[0] / self.tr_scale
        net = (self.helper.tr_loads[0] + self.helper.tr_pv[0]) / self.tr_scale
        day = 2 * np.pi * t / self.env.simulation_length
        on = P[:, 0] > 0.5
        g = np.concatenate([
            self.ch[t:t + self.H], self.dis[t:t + self.H], lim, net,
            [np.sin(day), np.cos(day), t / self.env.simulation_length,
             P[:, 0].mean(),                                   # share of ports occupied
             (lim[0] - net[0]),                                # current headroom
             P[:, 3].sum(),                                    # total missing energy (in batteries)
             P[:, 5].max(),                                    # most urgent car
             P[on, 5].mean() if on.any() else 0.0],            # mean urgency of connected cars
        ]).astype(np.float32)
        return P, g



# Model: mode (discharge / idle / charge) first, then the power level

def to_mode(a):
    return np.where(a > IDLE, 1, np.where(a < -IDLE, -1, 0))


def predict_action(mode_model, level_model, X):
    mode = mode_model.predict(X)
    level = level_model.predict(X)
    return np.where(mode > 0, np.clip(level, IDLE, 1.0),
                    np.where(mode < 0, np.clip(level, -1.0, -IDLE), 0.0))


def mode_accuracy(y, p):
    return float((to_mode(y) == to_mode(p)).mean())


# Safety layer (applied to the network's output at run time)

def safety_layer(env, a, feat):
    """Return a feasible action and whether anything was changed."""
    t, T = env.current_step, env.timescale / 60
    a = np.clip(np.asarray(a, dtype=float).copy(), -1.0, 1.0)
    a_in = a.copy()
    n = len(a)
    urgent = np.zeros(n, dtype=bool)
    room = np.zeros(n)                       # extra charging power still possible (kW)

    # 0. fleet check (earliest deadline first): the EVs leaving first must fit in the
    #    transformer headroom forecast until they leave; if not, they all charge now.
    H = feat.helper.tr_power_limit.shape[1]
    headroom = np.maximum(0.0, feat.helper.tr_power_limit[0]
                          - feat.helper.tr_loads[0] - feat.helper.tr_pv[0])
    evs = []
    for i, cs in enumerate(env.charging_stations):
        ev = cs.evs_connected[0]
        if ev is None:
            continue
        eta = _eta(ev.charge_efficiency, "charge")
        need_kwh = max(0.0, ev.desired_capacity - ev.current_capacity) / eta   # grid energy
        steps_left = max(1, ev.time_of_departure - t + 1)
        pch = min(cs.get_max_power(), ev.max_ac_charge_power)
        laxity = steps_left - need_kwh / max(pch * T, 1e-6)            # spare steps at full power
        evs.append((steps_left, i, need_kwh, laxity))
    required = 0.0
    prefix = []
    for steps_left, i, need_kwh, _ in sorted(evs):
        required += need_kwh
        prefix.append(i)
        usable = max(1, steps_left - URGENCY_MARGIN_STEPS)
        cap = T * (headroom[:min(usable, H)].sum() + max(0, usable - H) * headroom[-1])
        if required > FLEET_SAFETY * cap:
            urgent[prefix] = True

    for i, cs in enumerate(env.charging_stations):
        ev = cs.evs_connected[0]
        if ev is None:
            a[i] = 0.0
            continue
        cmax, dmax = cs.get_max_power(), abs(cs.get_min_power())
        pch = min(cmax, ev.max_ac_charge_power)
        eta = _eta(ev.charge_efficiency, "charge")
        steps_left = max(1, ev.time_of_departure - t + 1)
        need = max(0.0, ev.desired_capacity - ev.current_capacity)
        later = eta * pch * T * max(0, steps_left - 1 - URGENCY_MARGIN_STEPS)

        # 1. urgent (alone, or as part of the fleet check): charge at full power now
        if urgent[i] or need > later + 1e-6:
            if need > 1e-6:
                a[i] = pch / cmax
                urgent[i] = True
                continue
            urgent[i] = False
        # 2. discharging must keep the target reachable and respect the minimum energy
        if a[i] < 0:
            pdis = -a[i] * dmax
            keep_target = (ev.current_capacity + later - ev.desired_capacity) / T
            keep_min = (ev.current_capacity - ev.min_battery_capacity) / T
            pdis = max(0.0, min(pdis, keep_target, keep_min))
            a[i] = -pdis / dmax
        # 3. no charging beyond capacity
        if a[i] > 0:
            free = max(0.0, (ev.battery_capacity - ev.current_capacity) / (eta * T))
            a[i] = min(a[i], free / cmax)
        if ev.current_capacity < ev.battery_capacity - 1e-6:
            room[i] = max(0.0, pch - max(a[i], 0) * cmax)

    # 4. transformer limit at the current step (same forecast the MPC uses)
    cmax_all = np.array([cs.get_max_power() for cs in env.charging_stations])
    dmax_all = np.array([abs(cs.get_min_power()) for cs in env.charging_stations])
    power = np.where(a > 0, a * cmax_all, a * dmax_all)
    base = feat.helper.tr_loads[0, 0] + feat.helper.tr_pv[0, 0]
    upper = feat.helper.tr_power_limit[0, 0]
    lower = -float(np.max(feat.helper.tr_power_limit[0]))

    excess = base + power.sum() - upper
    if excess > 1e-6:                                           # cut non-urgent charging first
        charging = (power > 0) & ~urgent
        total = power[charging].sum()
        if total > 0:
            cut = min(excess, total)
            power[charging] -= cut * power[charging] / total
            excess -= cut
    if excess > 1e-6:                                           # then urgent EVs with most slack
        lax = {i: l for _, i, _, l in evs}
        for i in sorted(np.flatnonzero((power > 0) & urgent), key=lambda j: -lax.get(j, 0)):
            cut = min(excess, power[i])
            power[i] -= cut
            excess -= cut
            if excess <= 1e-6:
                break
    deficit = lower - (base + power.sum())                      # too much export (PV): charge more
    if deficit > 1e-6 and room.sum() > 0:
        power += min(deficit, room.sum()) * room / room.sum()

    a = np.clip(np.where(power > 0, power / cmax_all, power / dmax_all), -1.0, 1.0)
    return a, bool(np.abs(a - a_in).max() > 1e-3)


# Amortized policy (used by the benchmark as a controller)


class AmortizedPolicy:
    def __init__(self, env, model_path, use_safety=True):
        bundle = joblib.load(model_path)
        assert bundle["feature_version"] == FEATURE_VERSION, "model trained with other features"
        self.mode_model = bundle["mode_model"]
        self.level_model = bundle["level_model"]
        self.feat = Featurizer(env, bundle["horizon"])
        self.use_safety = use_safety
        self.safety_interventions = 0          # steps where the safety layer changed the action
        self.network_time_s = 0.0

    def raw_action(self, env):
        P, g = self.feat()
        a = np.zeros(len(P))
        on = P[:, 0] > 0.5
        if on.any():
            X = np.hstack([P[on], np.repeat(g[None, :], on.sum(), axis=0)])
            start = time.perf_counter()
            a[on] = predict_action(self.mode_model, self.level_model, X)
            self.network_time_s += time.perf_counter() - start
        return a

    def get_action(self, env):
        a = self.raw_action(env)
        if not self.use_safety:
            return a
        a, changed = safety_layer(env, a, self.feat)
        self.safety_interventions += int(changed)
        return a


# Collect

def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            seeds += list(range(lo, hi + 1))
        else:
            seeds.append(int(part))
    return seeds


def collect(args):
    import evaluation2 as bench                   # same environment and frozen MPC settings

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"feature_version": FEATURE_VERSION, "config": bench.CONFIG_PATH,
            "horizon": bench.HORIZON, "mpc_params": bench.PROPOSED_PARAMS, "policy": args.policy}
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    for seed in parse_seeds(args.seeds):
        path = out_dir / f"seed_{seed}.npz"
        if path.exists():
            print(f"[skip] {path}")
            continue
        start = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            env = bench.create_environment(seed)
            mpc = DegradationAware_eMPC_V2G(env, **bench.PROPOSED_PARAMS)
            feat = Featurizer(env, bench.HORIZON)
            policy = AmortizedPolicy(env, args.policy) if args.policy else None

        Ps, gs, As, valid = [], [], [], []
        done = False
        while not done:
            P, g = feat()
            before = mpc.fallbacks
            with contextlib.redirect_stdout(io.StringIO()):
                a_mpc = mpc.get_action(env)                 # label
            Ps.append(P); gs.append(g); As.append(a_mpc.astype(np.float32))
            valid.append(mpc.fallbacks == before)           # drop zero-action fallbacks
            a_run = a_mpc if policy is None else policy.get_action(env)   # DAgger: follow the policy
            _, _, done, _, _ = env.step(a_run)

        np.savez_compressed(path, P=np.stack(Ps), g=np.stack(gs), a=np.stack(As),
                            valid=np.array(valid), seed=seed)
        print(f"[saved] seed {seed}: {len(As)} steps, {int(np.sum(valid))} valid, "
              f"{time.time() - start:.1f}s")


# Train

def load_rows(dirs, seeds=None, exclude=None):
    X, y = [], []
    for d in dirs:
        for f in sorted(Path(d).glob("seed_*.npz")):
            z = np.load(f)
            s = int(z["seed"])
            if (seeds is not None and s not in seeds) or (exclude is not None and s in exclude):
                continue
            for P, g, a, ok in zip(z["P"], z["g"], z["a"], z["valid"]):
                if not ok:
                    continue
                on = P[:, 0] > 0.5
                if on.any():
                    X.append(np.hstack([P[on], np.repeat(g[None, :], on.sum(), axis=0)]))
                    y.append(a[on])
    return np.vstack(X), np.concatenate(y)


def train(args):
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    val = set(parse_seeds(args.val_seeds))
    Xtr, ytr = load_rows(args.data, exclude=val)
    Xva, yva = load_rows(args.data, seeds=val)
    print(f"train rows {len(ytr)} | validation rows {len(yva)} | features {Xtr.shape[1]}")
    print(f"labels: discharge {np.mean(ytr < -IDLE):.3f} | idle {np.mean(np.abs(ytr) <= IDLE):.3f} | "
          f"charge {np.mean(ytr > IDLE):.3f}")

    net = dict(hidden_layer_sizes=(128, 128), activation="relu", alpha=1e-4, batch_size=256,
               learning_rate_init=1e-3, max_iter=200, early_stopping=True,
               validation_fraction=0.1, n_iter_no_change=10, random_state=0)
    start = time.time()
    mode_model = make_pipeline(StandardScaler(), MLPClassifier(**net)).fit(Xtr, to_mode(ytr))
    active = to_mode(ytr) != 0
    level_model = make_pipeline(StandardScaler(), MLPRegressor(**net)).fit(Xtr[active], ytr[active])
    print(f"trained in {time.time() - start:.0f}s")

    for name, X, y in (("train", Xtr, ytr), ("validation", Xva, yva)):
        p = predict_action(mode_model, level_model, X)
        print(f"{name:10s} MSE {np.mean((p - y) ** 2):.4f} | MAE {np.mean(np.abs(p - y)):.4f} | "
              f"mode accuracy {mode_accuracy(y, p):.3f} | predicted discharge {np.mean(p < -IDLE):.3f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(args.data[0]) / "metadata.json").read_text())
    joblib.dump({"mode_model": mode_model, "level_model": level_model,
                 "feature_version": FEATURE_VERSION, "horizon": meta["horizon"],
                 "data": args.data, "val_seeds": sorted(val), "mpc_params": meta["mpc_params"]},
                out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--seeds", required=True, help="e.g. 0-99 or 0,1,2")
    c.add_argument("--out", required=True)
    c.add_argument("--policy", default=None, help="DAgger: roll out this model, label with the MPC")
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--val-seeds", required=True)
    t.add_argument("--out", required=True)
    args = ap.parse_args()
    collect(args) if args.cmd == "collect" else train(args)