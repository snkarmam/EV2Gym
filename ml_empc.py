
"""
Restricted-information, degradation-aware, soft-constrained economic MPC for EV2Gym.

    ML_eMPC_V2G               sees only connected EVs (no env.EVs_profiles), per-EV battery
                              model, departure margin and terminal reachability.
                              Its get_action runs EV2Gym's hard-constraint eMPC_V2G_v2
                              

    DegradationAware_eMPC_V2G the final controller: own Gurobi model with a cycling-wear cost,
                              soft customer requirements and soft transformer limits.

Unchanged and inherited from EV2Gym's MPC: update_tr_power, reconstruct_state,
calculate_InequalityConstraints, set_power_limits_V2G.
"""

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from ev2gym.baselines.mpc.eMPC_v2 import eMPC_V2G_v2


class ML_eMPC_V2G(eMPC_V2G_v2):

    def __init__(self, env, control_horizon=25, verbose=False, time_limit=200,
                 output_flag=0, MIPGap=None, lambda_energy=0.0, departure_margin_kwh=0.0):
        # MPC.__init__ is not called on purpose: it reads env.EVs_profiles (future EVs).
        if departure_margin_kwh < 0:
            raise ValueError("Departure margin must be non-negative.")
        assert all(cs.n_ports == 1 for cs in env.charging_stations), \
            "This implementation assumes one port per station."

        self.env = env
        self.n_ports = self.na = env.number_of_ports
        self.nb = 2 * self.na
        self.T = env.timescale / 60                      # step length in hours
        self.simulation_length = env.simulation_length
        self.control_horizon = control_horizon
        self.verbose = verbose
        self.time_limit = time_limit
        self.output_flag = output_flag
        self.MIPGap = MIPGap
        self.total_exec_time = 0

        self.lambda_energy = float(lambda_energy)
        self.departure_margin_kwh = float(departure_margin_kwh)

        # Per-port, per-step schedules, filled only when an EV is observed
        shape = (self.n_ports, self.simulation_length + control_horizon + 1)
        self.u = np.zeros(shape)               # 1 if an EV is connected
        self.x_init = np.zeros(shape)          # energy at arrival
        self.x_final = np.zeros(shape)         # departure target
        self.x_max_batt = np.zeros(shape)      # battery capacity
        self.p_max_MT = np.zeros(shape)        # max charging power
        self.p_max_MT_dis = np.zeros(shape)    # max discharging power
        self.ch_eff_MT = np.zeros(shape)       # charging efficiency
        self.disch_eff_MT = np.zeros(shape)    # discharging efficiency
        self.min_batt_MT = np.zeros(shape)     # physical minimum energy
        self._seen = set()                     # (port, arrival) sessions already written

        self.max_ch_power = np.array([cs.get_max_power() for cs in env.charging_stations])
        self.max_disch_power = np.array([cs.get_min_power() for cs in env.charging_stations])

        # Transformer data (filled each step by update_tr_power)
        self.number_of_transformers = env.number_of_transformers
        self.cs_transformers = env.cs_transformers
        tr_shape = (self.number_of_transformers, control_horizon)
        self.tr_loads = np.zeros(tr_shape)
        self.tr_pv = np.zeros(tr_shape)
        self.tr_power_limit = np.zeros(tr_shape)

        # Day-ahead prices, padded past the end of the day
        self.ch_prices = np.concatenate((abs(env.charge_prices[0, :]), np.ones(control_horizon) * 100000))
        self.disch_prices = np.concatenate((abs(env.discharge_prices[0, :]), np.zeros(control_horizon)))

        # Needed by reconstruct_state and by the inherited hard get_action
        self.x_next = np.zeros(self.n_ports)
        self.EV_number = 0
        self.varch2 = 0
        # Read only by EV2Gym's print_info (verbose=True); not used by the optimization
        self.Cx0 = self.Cxf = self.arrival_times = self.departure_times = np.zeros(0)

    # 1. Efficiency: dict values are in percent; conservative choice
    @staticmethod
    def normalize_efficiency(efficiency, mode="charge"):
        if isinstance(efficiency, dict):
            values = np.asarray(list(efficiency.values()), dtype=float)
            # min for charging, max for discharging (the model multiplies discharge by eta)
            eta = (values.min() if mode == "charge" else values.max()) / 100.0
        else:
            eta = float(efficiency)
        if not np.isfinite(eta) or not 0 < eta <= 1:
            raise ValueError(f"Invalid {mode} efficiency: {eta}")
        return eta

    # 2. Observable EVs only: each session is written once, at first sight
    def update_ev_predictions(self, t):
        n_connected = 0
        for port, cs in enumerate(self.env.charging_stations):
            ev = cs.evs_connected[0]
            if ev is None:
                continue
            departure = min(ev.time_of_departure + 1, self.simulation_length)
            if departure <= t:
                continue
            n_connected += 1

            session = (port, ev.time_of_arrival)
            if session in self._seen:
                continue
            s = slice(ev.time_of_arrival, departure)

            self.u[port, s] = 1
            self.x_init[port, s] = ev.battery_capacity_at_arrival
            self.x_final[port, s] = min(ev.desired_capacity + self.departure_margin_kwh, ev.battery_capacity)
            self.x_max_batt[port, s] = ev.battery_capacity
            self.p_max_MT[port, s] = min(cs.get_max_power(), ev.max_ac_charge_power)
            self.p_max_MT_dis[port, s] = min(abs(cs.get_min_power()), abs(ev.max_discharge_power))
            self.ch_eff_MT[port, s] = self.normalize_efficiency(ev.charge_efficiency, "charge")
            self.disch_eff_MT[port, s] = self.normalize_efficiency(ev.discharge_efficiency, "discharge")
            self.min_batt_MT[port, s] = ev.min_battery_capacity
            self._seen.add(session)

        self.EV_number = n_connected

    # 3. Battery dynamics with per-EV efficiencies
    #    E_next = E + eta_ch * P_ch * T - eta_dis * P_dis * T
    
    def v2g_station_models(self, t):
        H = self.control_horizon
        self.Amono = np.dstack([np.diag(self.u[:, i]) for i in range(t, t + 1 + H)])
        self.Bmono = np.zeros((self.n_ports, self.nb, H + 1))
        for j in range(t, t + H + 1):
            bnew = self.T * np.diag(self.u[:, j]).T
            cols = []
            for i in range(self.n_ports):
                cols.append(self.ch_eff_MT[i, j] * bnew[:, i])
                cols.append(-self.disch_eff_MT[i, j] * bnew[:, i])
            self.Bmono[:, :, j - t] = np.array(cols).T

    # 4. Required energy per block (XF): minimum, departure target,
    #    departure margin, terminal reachability
    def _last_connected_step(self, port, step):
        last = step
        while last + 1 < self.u.shape[1] and self.u[port, last + 1] == 1:
            last += 1
        return last

    def calculate_XF_V2G(self, t):
        H, n = self.control_horizon, self.n_ports
        margin_steps = getattr(self, "departure_margin_steps", 0)
        XF = np.zeros((H, n))

        for k in range(H):
            step = t + k
            for port in range(n):
                if self.u[port, step] == 0:
                    continue
                physical_minimum = self.min_batt_MT[port, step]
                XF[k, port] = physical_minimum
                if step == 0 or self.u[port, step - 1] == 0:      # arrival step: no requirement
                    XF[k, port] = 0.0

                last = self._last_connected_step(port, step)
                target = self.x_final[port, last]

                if step == last:                                     # departure block
                    XF[k, port] = max(physical_minimum, target)
                    continue

                if margin_steps > 0:                                 # be on track margin_steps early
                    per_step = self.ch_eff_MT[port, step] * self.p_max_MT[port, step] * self.T
                    required = target - per_step * max(0, (last - step) - margin_steps)
                    ev = self.env.charging_stations[port].evs_connected[0]
                    if ev is not None:                               # never ask more than reachable
                        required = min(required, ev.current_capacity + per_step * (k + 1))
                    XF[k, port] = max(XF[k, port], min(required, self.x_max_batt[port, step]))

        # Terminal reachability: at the end of the horizon, the target must still be reachable
        step = t + H - 1
        for port in range(n):
            if self.u[port, step] == 1 and self.u[port, step + 1] == 1:
                last = self._last_connected_step(port, step)
                catch_up = self.ch_eff_MT[port, step] * self.p_max_MT[port, step] * self.T * (last - step)
                required = self.x_final[port, last] - catch_up
                XF[-1, port] = max(XF[-1, port], self.min_batt_MT[port, step],
                                   min(required, self.x_max_batt[port, step]))

        self.XF = XF.flatten()

    # 5. Restricted hard MPC (ablation): observed EVs + EV2Gym eMPC_V2G_v2
    
    def get_action(self, env):
        self.update_ev_predictions(env.current_step)
        return super().get_action(env)


class DegradationAware_eMPC_V2G(ML_eMPC_V2G):
    """
    min  sum_k  T * (c_k * P_ch - d_k * P_dis)            electricity
       + lambda_deg * beta_cyc * T * (P_ch + P_dis)        cycling wear
       - lambda_energy * T * sum_k E_k                     stored-energy term (0 = off)
       + rho_shortfall * sum_i slack_i                     customer requirements (soft)
       + rho_grid * T * (s_import + s_export)              transformer limits (soft)
    s.t. battery capacity and physical minimum (hard), power limits, charge/discharge exclusivity.
    """

    def __init__(self, env, lambda_energy=0.0, beta_cyc=0.04, lambda_deg=1.0,
                 departure_margin_kwh=0.0, departure_margin_steps=0,
                 rho_shortfall=5.0, rho_grid=50.0, rho_grid_now=500.0, **kwargs):
        super().__init__(env=env, lambda_energy=lambda_energy,
                         departure_margin_kwh=departure_margin_kwh, **kwargs)
        if departure_margin_steps < 0:
            raise ValueError("Time margin must be non-negative.")
        if not (np.isfinite(rho_shortfall) and rho_shortfall > 0):
            raise ValueError("rho_shortfall must be positive and finite.")
        self.beta_cyc = float(beta_cyc)
        self.lambda_deg = float(lambda_deg)
        self.departure_margin_steps = int(departure_margin_steps)
        self.rho_shortfall = float(rho_shortfall)
        self.rho_grid = float(rho_grid)
        # Penalty for the current step's transformer limit.
        # None = hard current-step limit (behaviour of the first 100-day run).
        self.rho_grid_now = None if rho_grid_now is None else float(rho_grid_now)

        # Diagnostics read by the benchmark
        self.fallbacks = 0
        self.slack_steps = 0
        self.predicted_slack_kwh_sum = 0.0
        self.max_predicted_slack_kwh = 0.0
        self.grid_slack_steps = 0
        self.predicted_grid_slack_kwh_sum = 0.0
        self.max_grid_slack_kw = 0.0

    def get_action(self, env):
        t = env.current_step
        n, h, nb = self.n_ports, self.control_horizon, self.nb

        # 1. Model data (EV2Gym helpers + our overrides)
        self.update_ev_predictions(t)
        self.update_tr_power(t)
        self.reconstruct_state(t)
        self.calculate_XF_V2G(t)
        self.v2g_station_models(t)
        self.calculate_InequalityConstraints(t)
        self.set_power_limits_V2G(t)

        # 2. Hard physical minimum (0 at the arrival step, except a one-step session)
        active = self.u[:, t:t + h].T.astype(bool)
        physical = self.min_batt_MT[:, t:t + h].T.copy()
        for k in range(h):
            step = t + k
            arrival = (step == 0) | (self.u[:, max(0, step - 1)] == 0)
            departing = self.u[:, step + 1] == 0
            physical[k, arrival & ~departing] = 0.0
        if self.rho_grid_now is not None:
            # an EV already below its minimum must not make the problem infeasible
            physical[0] = np.minimum(physical[0], self.Gxx0[:n])

        rows = np.flatnonzero(active.ravel())
        soft_rows = np.flatnonzero(active.ravel() & (self.XF > physical.ravel() + 1e-9))

        # 3. Linear cost per decision variable [P_ch, P_dis] x port x step
        f = np.empty(nb * h)
        for k in range(h):
            f[k * nb:(k + 1) * nb:2] = self.T * self.ch_prices[t + k]
            f[k * nb + 1:(k + 1) * nb:2] = -self.T * self.disch_prices[t + k]
        f -= self.lambda_energy * self.T * self.Gu.sum(axis=0)
        f += self.lambda_deg * self.beta_cyc * self.T

        with gp.Model("soft_v2g_mpc") as model:
            u = model.addMVar(nb * h, lb=0.0, name="u")
            z = model.addMVar(n * h, vtype=GRB.BINARY, name="Zbin")
            slack = model.addMVar(n, lb=0.0, name="customer_slack")
            s_imp = model.addMVar((self.number_of_transformers, h), lb=0.0, name="grid_import_slack")
            s_exp = model.addMVar((self.number_of_transformers, h), lb=0.0, name="grid_export_slack")

            # 4. Hard battery bounds
            if rows.size:
                energy = self.Gu[rows] @ u + self.Gxx0[rows]
                model.addConstr(energy <= self.XMAX[rows], name="battery_max")
                model.addConstr(energy >= physical.ravel()[rows], name="battery_min")

            # 5. Soft customer requirements: one slack per EV (its largest deficit)
            if soft_rows.size:
                selector = np.eye(n)[soft_rows % n]
                model.addConstr(self.Gu[soft_rows] @ u + self.Gxx0[soft_rows] + selector @ slack
                                >= self.XF[soft_rows], name="customer_requirement")

            # 6. Power limits and charge/discharge exclusivity
            model.addConstr(u[::2] <= self.UB[::2] * z, name="charge_limit")
            model.addConstr(u[1::2] <= self.UB[1::2] * (1 - z), name="discharge_limit")

            # 7. Soft transformer limits
            for tr in range(self.number_of_transformers):
                lower = -self.tr_power_limit[tr, :].max()
                for k in range(h):
                    site = gp.quicksum(u[k * nb + 2 * i].item() - u[k * nb + 2 * i + 1].item()
                                       for i in range(n) if self.cs_transformers[i] == tr)
                    site += self.tr_loads[tr, k] + self.tr_pv[tr, k]
                    if k == 0 and self.rho_grid_now is None:     # hard current step
                        s_imp[tr, k].UB = 0.0
                        s_exp[tr, k].UB = 0.0
                    model.addConstr(site <= self.tr_power_limit[tr, k] + s_imp[tr, k].item(),
                                    name=f"grid_upper_{tr}_{k}")
                    model.addConstr(site >= lower - s_exp[tr, k].item(), name=f"grid_lower_{tr}_{k}")

            w = np.full(h, self.rho_grid)
            if self.rho_grid_now is not None:
                w[0] = self.rho_grid_now
            grid_penalty = self.T * gp.quicksum((s_imp[tr, :] + s_exp[tr, :]) @ w
                                                for tr in range(self.number_of_transformers))

            model.setObjective(f @ u + self.rho_shortfall * slack.sum() + grid_penalty, GRB.MINIMIZE)

            model.Params.OutputFlag = self.output_flag
            model.Params.TimeLimit = self.time_limit
            if self.MIPGap is not None:
                model.Params.MIPGap = self.MIPGap
            model.optimize()
            self.total_exec_time += model.Runtime

            # 8. Fallback: no solution -> zero action (status printed for diagnosis)
            if model.SolCount == 0:
                self.fallbacks += 1
                print(f"SOFT MPC FALLBACK - step {t} status={model.Status}")
                if model.Status == GRB.INFEASIBLE and getattr(self, "diagnose_iis", False):
                    model.computeIIS()
                    model.write(f"soft_infeasible_step_{t}.ilp")
                return np.zeros(n)

            # 9. Diagnostics (predicted slack in this plan)
            total_slack = float(np.maximum(slack.X, 0.0).sum())
            self.slack_steps += int(total_slack > 1e-6)
            self.predicted_slack_kwh_sum += total_slack
            self.max_predicted_slack_kwh = max(self.max_predicted_slack_kwh, total_slack)

            grid = np.maximum(s_imp.X + s_exp.X, 0.0)
            self.grid_slack_steps += int((grid > 1e-6).any())
            self.predicted_grid_slack_kwh_sum += float(self.T * grid.sum())
            self.max_grid_slack_kw = max(self.max_grid_slack_kw, float(grid.max()))

            a = u.X[:nb].copy()

        # 10. First step's powers -> EV2Gym actions in [-1, 1]
        actions = np.zeros(n)
        for i in range(n):
            ch, dis = a[2 * i], a[2 * i + 1]
            if ch > 1e-3 and dis > 1e-3:
                raise ValueError("Simultaneous charging and discharging")
            if ch > 1e-3:
                actions[i] = ch / self.max_ch_power[i]
            elif dis > 1e-3:
                actions[i] = -dis / abs(self.max_disch_power[i])
        return actions