"""
MPC benchmark

"""

import argparse
from datetime import datetime
import hashlib
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ev2gym.models.ev2gym_env import EV2Gym
from ev2gym.rl_agent.reward import ProfitMax_TrPenalty_UserIncentives
from ev2gym.baselines.heuristics import ChargeAsFastAsPossible
from ev2gym.baselines.mpc.eMPC_v2 import eMPC_V2G_v2

from ml_empc import DegradationAware_eMPC_V2G


# 1. Configuration

CONFIG_PATH = "ev2gym/example_config_files/config_rl.yaml"  

HORIZON = 25
TARGET_TOLERANCE = 0.5          # kWh, for our own target-met metric

# Wear pricing, identical to the teammate (reward.py): 120 EUR/kWh, end of life at 20 % loss
BATTERY_PRICE_EUR_PER_KWH = 120.0
END_OF_LIFE = 0.2

PROPOSED_PARAMS = {
    "control_horizon": HORIZON,     
    "lambda_energy": 0.01,         
    "lambda_deg": 1.0,
    "beta_cyc": 0.04,
    "departure_margin_kwh": 0.0,
    "departure_margin_steps": 2,
    "rho_shortfall": 5.0,
    "rho_grid": 50.0,
    # None = current-step transformer limit hard (exactly the first 100-day run).
    # 500.0 = soft with a high penalty (removes the remaining fallbacks).
    "rho_grid_now": 500.0,
    "verbose": False,
}

RESULTS_DIR = Path("results/mpc_teammate_env")


# 2. Environment (eval_rl.py)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)


def create_environment(seed):
    seed_everything(seed)

    # Seed passed to the constructor AND to reset, as in his creer_env()/jouer().
    # The reward function does not change the simulation (only the total_reward stat).
    env = EV2Gym(
        config_file=CONFIG_PATH,
        seed=seed,
        reward_function=ProfitMax_TrPenalty_UserIncentives,
    )
    env.reset(seed=seed)

    heterogeneous = env.config["heterogeneous_ev_specs"]
    print(f"[ENV] Seed={seed} | {'HETERO' if heterogeneous else 'HOM'}")

    assert env.config["v2g_enabled"]
    assert all(cs.n_ports == 1 for cs in env.charging_stations)

    if not heterogeneous:
        for ev in env.EVs_profiles:
            assert np.isscalar(ev.charge_efficiency)
            assert np.isscalar(ev.discharge_efficiency)
            assert np.isclose(ev.charge_efficiency, 1.0)
            assert np.isclose(ev.discharge_efficiency, 1.0)

    return env


# 3. Environment reproducibility

def environment_snapshot(env):
    profiles = []
    for ev in env.EVs_profiles:
        profiles.append((
            ev.location,
            ev.time_of_arrival,
            ev.time_of_departure,
            ev.battery_capacity,
            ev.battery_capacity_at_arrival,
            ev.desired_capacity,
            ev.max_ac_charge_power,
            ev.max_discharge_power,
            repr(ev.charge_efficiency),
            repr(ev.discharge_efficiency),
        ))

    snapshot = {
        "date": str(env.sim_date),
        "ev_profiles": profiles,
        "charge_prices": env.charge_prices.copy(),
        "discharge_prices": env.discharge_prices.copy(),
    }

    for i, tr in enumerate(env.transformers):
        for name, value in vars(tr).items():
            if isinstance(value, np.ndarray):
                snapshot[f"tr_{i}_{name}"] = value.copy()

    return snapshot


def validate_snapshots(reference, candidate):
    assert reference.keys() == candidate.keys()
    for key in reference:
        a, b = reference[key], candidate[key]
        identical = np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
        if not identical:
            raise AssertionError(f"Environment mismatch: {key}")


# =========================================================
# 4. Controllers
# =========================================================

def create_afap(env):
    # Corresponds to his "Charge au plus vite" (AFAP without safety layer)
    return ChargeAsFastAsPossible(verbose=False)


MIPGAP = None                    # None = Gurobi default; --mipgap 0 as in Diaz-Londono et al.


def create_native_mpc(env):
    # EV2Gym's eMPC_V2G_v2 (+ termination guard only)
    controller = eMPC_V2G_v2(env, control_horizon=HORIZON, verbose=False)
    controller.MIPGap = MIPGAP
    return controller


def create_proposed_mpc(env):
    return DegradationAware_eMPC_V2G(env, **{**PROPOSED_PARAMS, "control_horizon": HORIZON, "MIPGap": MIPGAP})


# (added) Proposed MPC with another horizon or other weights, for the horizon sweep / ablations
def make_proposed(horizon, **overrides):
    def factory(env):
        return DegradationAware_eMPC_V2G(
            env, **{**PROPOSED_PARAMS, "control_horizon": horizon, "MIPGap": MIPGAP, **overrides})
    return factory


AMORTIZED_MODEL = None           


def create_amortized(env):
    from amortize import AmortizedPolicy
    return AmortizedPolicy(env, AMORTIZED_MODEL)


def create_amortized_raw(env):
    from amortize import AmortizedPolicy
    return AmortizedPolicy(env, AMORTIZED_MODEL, use_safety=False)


CONTROLLERS = {
    "AFAP": create_afap,
    "Native eMPC": create_native_mpc,
    "Proposed MPC": create_proposed_mpc,
    "Proposed MPC (no wear cost)": make_proposed(HORIZON, lambda_deg=0.0),   
    "Amortized policy": create_amortized,                                    
    "Amortized (no safety layer)": create_amortized_raw,                     
}


# 5. Connected EVs

def get_connected_evs(env):
    connected = {}
    for port, cs in enumerate(env.charging_stations):
        ev = cs.evs_connected[0]
        if ev is not None:
            connected[(port, ev.time_of_arrival)] = ev
    return connected



def teammate_metrics(env, stats):
    dt = env.timescale / 60
    tr = env.transformers[0]
    fixed = tr.inflexible_load + tr.solar_power
    site = fixed + np.asarray(env.current_power_usage, dtype=float)

    energy = -float(stats["total_profits"])
    wear = sum(
        BATTERY_PRICE_EUR_PER_KWH * ev.battery_capacity / END_OF_LIFE
        * (ev.calendar_loss + ev.cyclic_loss)
        for ev in env.EVs
    )

    return {
        "cost_eur (his)": energy + wear,
        "energy_eur (his)": energy,
        "wear_eur (his)": wear,
        "shortfall_kwh (his)": sum(
            max(0.0, min(ev.desired_capacity, ev.max_energy_AFAP) - ev.current_capacity)
            for ev in env.EVs
        ),
        "above_limit_kwh (his)": float(np.maximum(0, site - tr.max_power).sum() * dt),
        "below_limit_kwh (his)": float(np.maximum(0, tr.min_power - site).sum() * dt),
        "discharged_kwh (his)": float(stats["total_energy_discharged"]),
        "charged_kwh (his)": float(stats["total_energy_charged"]),
        "profit_eur (his)": float(stats["total_profits"]),
        "satisfaction_pct (his)": 100 * float(stats["average_user_satisfaction"]),
        "Qlost_e3 (his)": 1e3 * float(stats["battery_degradation"]),
        "below_limit_without_EVs_kwh (his)": float(np.maximum(0, tr.min_power - fixed).sum() * dt),
    }



# 6b. (added) Step-by-step trace, recorded after each env.step

def trace_row(env, name, seed, t, cum_cost):
    """One row per step: what a visitor needs to replay the day (kW, kWh, EUR/kWh, EUR)."""
    dt = env.timescale / 60
    tr = env.transformers[0]
    minutes = env.config["hour"] * 60 + env.config["minute"] + t * env.timescale
    price_ch = abs(float(env.charge_prices[0, t]))
    price_dis = abs(float(env.discharge_prices[0, t]))

    row = {"controller": name, "seed": seed, "step": t,
           "time": f"{(minutes // 60) % 24:02d}:{minutes % 60:02d}",
           "price_eur_kwh": price_ch,
           "limit_kw": float(tr.max_power[t]),
           "load_kw": float(tr.inflexible_load[t]),
           "pv_kw": float(tr.solar_power[t])}              # PV is negative (generation)

    charge = discharge = 0.0
    n_cars = 0
    for i, cs in enumerate(env.charging_stations):
        p = float(cs.current_power_output)                  # kW in the step just applied (+ charge, - discharge)
        ev = cs.evs_connected[0]
        row[f"p{i}_kw"] = p
        row[f"e{i}_kwh"] = float(ev.current_capacity) if ev is not None else np.nan
        charge += max(p, 0.0)
        discharge += max(-p, 0.0)
        n_cars += ev is not None

    cum_cost += (price_ch * charge - price_dis * discharge) * dt
    row.update({"n_cars": n_cars, "fleet_kw": charge - discharge,
                "site_kw": row["load_kw"] + row["pv_kw"] + charge - discharge,
                "cum_energy_eur": cum_cost})
    return row, cum_cost


# 7. Run one episode

def evaluate_controller(name, factory, seed, reference, traj_path=None):
    env = create_environment(seed)
    validate_snapshots(reference, environment_snapshot(env))

    controller = factory(env)

    decision_times = []
    departures = []
    trace, cum_cost = [], 0.0                                      
    relaxation_events = 0
    relaxation_kwh = 0.0
    tracks_targets = hasattr(controller, "x_final")

    terminated = truncated = False
    info = {}

    print(f"\n[RUN] {name} | Seed={seed}")

    while not (terminated or truncated):
        connected_before = get_connected_evs(env)
        t = env.current_step                                        
        # Initialize newly observed sessions before measuring target changes
        if isinstance(controller, DegradationAware_eMPC_V2G):
            controller.update_ev_predictions(env.current_step)

        targets_before = controller.x_final.copy() if tracks_targets else None

        start = time.perf_counter()
        action = controller.get_action(env)
        decision_times.append(time.perf_counter() - start)

        action = np.asarray(action, dtype=float).reshape(-1)
        assert action.size == env.number_of_ports
        assert np.all(np.isfinite(action))
        assert np.all(np.abs(action) <= 1.000001)

        if targets_before is not None:
            reduction = targets_before - controller.x_final
            relaxed = reduction > 1e-6
            relaxation_events += int(relaxed.sum())
            relaxation_kwh += float(reduction[relaxed].sum())

        obs, reward, terminated, truncated, info = env.step(action)

        if traj_path is not None:                                 
            row, cum_cost = trace_row(env, name, seed, t, cum_cost)
            trace.append(row)

        connected_after = get_connected_evs(env)
        for session, ev in connected_before.items():
            if session not in connected_after:
                desired = float(ev.desired_capacity)
                actual = float(ev.current_capacity)
                shortfall = max(0.0, desired - actual)
                departures.append({
                    "controller": name,
                    "seed": seed,
                    "port": session[0],
                    "arrival_step": session[1],
                    "desired_energy": desired,
                    "achievable_energy": float(min(ev.desired_capacity, ev.max_energy_AFAP)),
                    "departure_energy": actual,
                    "shortfall_kwh": shortfall,
                    "target_met": shortfall <= TARGET_TOLERANCE,
                })

    profit = float(info["total_profits"])
    degradation = float(info["battery_degradation"])
    calendar = float(info["battery_degradation_calendar"])
    cycling = float(info["battery_degradation_cycling"])
    charged = float(info["total_energy_charged"])
    discharged = float(info["total_energy_discharged"])
    evs_served = int(info["total_ev_served"])

    assert len(departures) == evs_served, (
        f"Departure count mismatch: {len(departures)} vs {evs_served}"
    )

    targets_met = sum(d["target_met"] for d in departures)
    shortfall = sum(d["shortfall_kwh"] for d in departures)

    result = {
        "controller": name,
        "seed": seed,
        "profit": profit,
        "battery_degradation": degradation,
        "calendar_degradation": calendar,
        "cycling_degradation": cycling,
        "satisfaction_pct": 100 * float(info["average_user_satisfaction"]),
        "evs_served": evs_served,
        "targets_met": targets_met,
        "target_success_pct": 100 * targets_met / evs_served if evs_served else np.nan,
        "shortfall_kwh": shortfall,
        "energy_charged_kwh": charged,
        "energy_discharged_kwh": discharged,
        "throughput_kwh": charged + discharged,
        "transformer_overload": float(info["total_transformer_overload"]),
        "emergency_violations": int(
            info["total_steps_min_emergency_battery_capacity_violation"]
        ),
        "relaxation_events": relaxation_events if tracks_targets else np.nan,
        "relaxation_kwh": relaxation_kwh if tracks_targets else np.nan,
        "fallback_events": getattr(controller, "fallbacks", np.nan),
        "slack_steps": getattr(controller, "slack_steps", np.nan),
        "predicted_slack_kwh_sum": getattr(
            controller, "predicted_slack_kwh_sum", np.nan
        ),
        "max_predicted_slack_kwh": getattr(
            controller, "max_predicted_slack_kwh", np.nan
        ),
        "grid_slack_steps": getattr(controller, "grid_slack_steps", np.nan),
        "predicted_grid_slack_kwh_sum": getattr(controller, "predicted_grid_slack_kwh_sum", np.nan),
        "max_grid_slack_kw": getattr(controller, "max_grid_slack_kw", np.nan),
        "safety_interventions": getattr(controller, "safety_interventions", np.nan),   # (added) amortized only

        "mean_latency_s": float(np.mean(decision_times)),
        "p95_latency_s": float(np.percentile(decision_times, 95)),
        "max_latency_s": float(np.max(decision_times)),
    }

    # ---------------- teammate's metrics ----------------
    result.update(teammate_metrics(env, info))

    if traj_path is not None:                                       # (added)
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(trace).to_csv(traj_path, index=False)
        print(f"[TRAJ] {traj_path}")

    print(
        f"[RESULT] Cost(his)={result['cost_eur (his)']:.2f} EUR | "
        f"Profit={profit:.2f} | "
        f"Shortfall(his)={result['shortfall_kwh (his)']:.2f} kWh | "
        f"Above limit={result['above_limit_kwh (his)']:.3f} kWh | "
        f"Targets={targets_met}/{evs_served} | "
        f"Latency={result['mean_latency_s']:.4f}s"
    )

    env.close()
    return result, departures


# 8. Aggregate results

def summarize_results(df):
    numeric = df.drop(columns=["seed"]).select_dtypes(include="number").columns
    summary = df.groupby("controller", sort=False)[list(numeric)].mean()
    summary.insert(0, "episodes", df.groupby("controller", sort=False)["seed"].count())

    totals = df.groupby("controller", sort=False)[["evs_served", "targets_met"]].sum()
    summary["target_success_pct"] = 100 * totals["targets_met"] / totals["evs_served"]
    return summary


def paired_vs(df, baseline, metric):
    """Day-by-day difference (controller - baseline): mean and standard error, as in his ecarts_apparies."""
    table = df.pivot(index="seed", columns="controller", values=metric)
    rows = []
    for c in table.columns:
        if c == baseline:
            continue
        d = table[c] - table[baseline]
        rows.append({
            "controller": c,
            "metric": metric,
            f"mean diff vs {baseline}": d.mean(),
            "std error": d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan,
            "days cheaper": int((d < 0).sum()),
            "days": len(d),
        })
    return pd.DataFrame(rows)


# 9. Main

def main():
    global CONFIG_PATH, HORIZON, MIPGAP, AMORTIZED_MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--seeds", help="Comma-separated seed list")
    parser.add_argument("--controllers", default="all",
                        help="all (= afap,native,proposed) or comma-separated: "
                             "afap,native,proposed,proposed_nodeg,amortized,amortized_raw")
    parser.add_argument("--config", default=CONFIG_PATH, help="EV2Gym config file")
    parser.add_argument("--horizon", type=int, default=HORIZON, help="MPC horizon (steps)")
    parser.add_argument("--mipgap", type=float, default=None, help="Gurobi MIPGap (default: Gurobi's)")
    # (added)
    parser.add_argument("--horizons", default=None,
                        help="horizon sweep for the proposed MPC, e.g. 1,6,12,25 (one controller per value)")
    parser.add_argument("--save-traj", action="store_true",
                        help="save a step-by-step CSV per controller and day in RESULTS_DIR/traj/")
    parser.add_argument("--model", default=None, help="amortized policy file (models/....joblib)")
    args = parser.parse_args()

    CONFIG_PATH, HORIZON, MIPGAP = args.config, args.horizon, args.mipgap
    AMORTIZED_MODEL = args.model
    print(f"[SETUP] config={CONFIG_PATH} | horizon={HORIZON} | MIPGap={MIPGAP}")

    try:
        seeds = ([int(x.strip()) for x in args.seeds.split(",")]
                 if args.seeds else list(range(args.start_seed, args.start_seed + args.n_seeds)))
    except ValueError:
        parser.error("--seeds must contain comma-separated integers")
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error("Provide nonnegative, unique seeds")
    aliases = {"afap": "AFAP", "native": "Native eMPC", "proposed": "Proposed MPC",
               "proposed_nodeg": "Proposed MPC (no wear cost)",
               "amortized": "Amortized policy", "amortized_raw": "Amortized (no safety layer)"}
    keys = ["afap", "native", "proposed"] if args.controllers == "all" else args.controllers.lower().split(",")
    keys = [k.strip() for k in keys]
    if any(k not in aliases for k in keys) or len(set(keys)) != len(keys):
        parser.error("Invalid or duplicate controller selection")
    if any(k.startswith("amortized") for k in keys) and not args.model:
        parser.error("--model is required for amortized controllers")
    if args.model and not Path(args.model).exists():
        parser.error(f"model file not found: {args.model}")

    selected = {}
    for k in keys:
        if k == "proposed" and args.horizons:                       # (added) one entry per horizon
            for h in (int(x) for x in args.horizons.split(",")):
                selected[f"Proposed MPC H={h}"] = make_proposed(h)
        elif k == "proposed_nodeg":
            selected[aliases[k]] = make_proposed(HORIZON, lambda_deg=0.0)   # uses --horizon
        else:
            selected[aliases[k]] = CONTROLLERS[aliases[k]]

    digest = hashlib.sha256(str(seeds).encode()).hexdigest()[:8]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tag = Path(CONFIG_PATH).stem
    htag = f"H{args.horizons.replace(',', '-')}" if args.horizons else f"H{HORIZON}"
    prefix = f"{tag}_{htag}_seeds_{min(seeds)}_{max(seeds)}_n{len(seeds)}_{digest}_{'-'.join(keys)}_{stamp}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    records, all_departures = [], []

    for seed in seeds:
        print("\n" + "=" * 65)
        print(f"SEED {seed}")
        print("=" * 65)

        reference_env = create_environment(seed)
        reference = environment_snapshot(reference_env)
        reference_env.close()

        for name, factory in selected.items():
            traj_path = None
            if args.save_traj:                                      # (added)
                slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
                traj_path = RESULTS_DIR / "traj" / prefix / f"{slug}_seed{seed}.csv"
            result, departures = evaluate_controller(name, factory, seed, reference, traj_path)
            records.append(result)
            all_departures.extend(departures)
            # Save completed episodes immediately (atomic replacement per CSV).
            for suffix, frame in [("episodes", pd.DataFrame(records)),
                                  ("departures", pd.DataFrame(all_departures))]:
                path = RESULTS_DIR / f"{prefix}_{suffix}.csv"
                tmp = path.with_suffix(".tmp")
                frame.to_csv(tmp, index=False)
                tmp.replace(path)
            print(f"[CHECKPOINT] {len(records)}/{len(seeds)*len(selected)} episodes saved")

    df = pd.DataFrame(records)

    counts = df.pivot(index="seed", columns="controller", values="evs_served")
    assert counts.nunique(axis=1).eq(1).all(), "EV counts differ between controllers."

    summary = summarize_results(df)
    comparisons = [paired_vs(df, baseline, metric)
                   for baseline in ("AFAP", "Native eMPC")
                   if baseline in selected and len(selected) > 1
                   for metric in ("cost_eur (his)", "shortfall_kwh (his)")]
    paired = pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame(
        columns=["controller", "metric", "std error", "days cheaper", "days"])

    df.to_csv(RESULTS_DIR / f"{prefix}_episodes.csv", index=False)
    summary.to_csv(RESULTS_DIR / f"{prefix}_summary.csv")
    paired.to_csv(RESULTS_DIR / f"{prefix}_paired.csv", index=False)
    pd.DataFrame(all_departures).to_csv(RESULTS_DIR / f"{prefix}_departures.csv", index=False)

    his_cols = [c for c in summary.columns if c.endswith("(his)")]
    print("\n" + "=" * 65)
    print("COMPARISON IN THE TEAMMATE'S METRICS (compare with his eval_rl output)")
    print("=" * 65)
    print(summary[his_cols].T.round(4).to_string())

    print("\n" + "=" * 65)
    print("FULL SUMMARY")
    print("=" * 65)
    print(summary.T.round(6).to_string())

    print("\n" + "=" * 65)
    print("PAIRED DIFFERENCES (per day)")
    print("=" * 65)
    print(paired.round(4).to_string(index=False) if not paired.empty else "Skipped: no selected baseline for paired comparison.")

    print(f"\nResults saved in: {RESULTS_DIR} / {prefix}_*.csv")
    if args.save_traj:
        print(f"Traces saved in: {RESULTS_DIR / 'traj' / prefix}")
    if "AFAP" in selected:
        print("Check: the AFAP row must equal his 'Charge au plus vite' row on the same seeds.")


if __name__ == "__main__":
    main()