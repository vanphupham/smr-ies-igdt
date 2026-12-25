"""Day-ahead scheduling model of the SMR-IES, Eqs. (1)-(56)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from .config import SMRIESConfig, StorageConfig
from .data import UNCERTAIN, ForecastData
from .smr import SMRModel

OBJECTIVES = ("cost", "carbon", "adfppi")


class SolveError(RuntimeError):
    """The solver stopped without a usable solution."""


class InfeasibleError(SolveError):
    """The model has no feasible schedule."""


def carbon_trading_cost(emission: float, price: float, interval: float, growth: float) -> float:
    """Ladder-type carbon trading cost, Eq. (41). ``emission`` is the tradable amount in kg."""
    x, l, z = emission, interval, growth
    if x < -2 * l:
        return price * (1 + 3 * z) * (x + 2 * l) - (2 + 3 * z) * price * l
    if x < -l:
        return price * (1 + 2 * z) * (x + l) - (1 + z) * price * l
    if x < 0:
        return price * (1 + z) * x
    if x < l:
        return price * x
    if x < 2 * l:
        return price * (1 + z) * (x - l) + price * l
    return price * (1 + 2 * z) * (x - 2 * l) + (2 + z) * price * l


@dataclass(frozen=True)
class Schedule:
    """Solved schedule. ``table`` has one row per hour."""

    table: pd.DataFrame
    objectives: pd.Series  # cost ($), carbon (kg), adfppi (MWh)
    summary: pd.Series
    gap: float


class SchedulingModel:
    """Gurobi model with the three objectives as expressions.

    ``uncertain`` lists the parameters of Table 2 that become decision variables, Eqs. (65)-(66).
    """

    def __init__(
        self,
        config: SMRIESConfig,
        data: ForecastData,
        *,
        uncertain: Iterable[str] = (),
        time_limit: float = 60.0,
        mip_gap: float = 1e-4,
        verbose: bool = False,
    ) -> None:
        self.config, self.data = config, data
        self.uncertain = tuple(uncertain)
        unknown = set(self.uncertain) - set(UNCERTAIN)
        if unknown:
            raise ValueError(f"unknown uncertain parameters: {sorted(unknown)}")
        env = gp.Env(params={"OutputFlag": int(verbose)})
        self.model = gp.Model("SMR-IES", env=env)
        self.model.Params.TimeLimit = time_limit
        self.model.Params.MIPGap = mip_gap
        self.columns: dict[str, object] = {}
        self.alpha: dict[str, gp.MVar] = {}
        self._build()

    # ------------------------------------------------------------------ building blocks
    def _var(self, name: str, ub=GRB.INFINITY, **kwargs) -> gp.MVar:
        var = self.model.addMVar(self.data.horizon, lb=0.0, ub=ub, name=name, **kwargs)
        self.columns[name] = var
        return var

    def _binary(self, name: str) -> gp.MVar:
        return self.model.addMVar(self.data.horizon, vtype=GRB.BINARY, name=name)

    def _parameter(self, name: str):
        """Forecast value, or its unfavourable deviation when the parameter is uncertain."""
        column, sign = UNCERTAIN[name]
        forecast = self.data[column]
        if name not in self.uncertain:
            return forecast
        # The relative deviation is undefined where the forecast is zero.
        alpha = self._var(f"alpha_{name}", ub=(forecast > 0).astype(float))
        self.alpha[name] = alpha
        value = self._var(name)
        self.model.addConstr(value == forecast + sign * forecast * alpha)
        return value

    def _storage(self, name: str, c: StorageConfig, active: bool = True):
        """Eqs. (23)-(25)."""
        m, on = self.model, float(active)
        charge = self._var(f"{name}_charge", ub=c.charge_max * on)
        discharge = self._var(f"{name}_discharge", ub=c.discharge_max * on)
        soe = m.addMVar(self.data.horizon, lb=c.soe_min, ub=c.soe_max, name=f"{name}_soe")
        self.columns[f"{name}_soe"] = soe
        mode = self._binary(f"u_{name}")
        flow = (c.efficiency * charge - discharge / c.efficiency) / c.capacity
        m.addConstr(soe[1:] == soe[:-1] + flow[1:])
        m.addConstr(soe[0] == c.soe_max + flow[0])
        m.addConstr(soe[0] == c.soe_max)
        m.addConstr(soe[-1] == c.soe_max)
        m.addConstr(charge <= c.charge_max * mode)
        m.addConstr(discharge <= c.discharge_max * (1 - mode))
        return charge, discharge

    def _demand_response(self, carrier: str, base: np.ndarray):
        """Eqs. (43)-(46)."""
        m, c = self.model, self.config.drp
        up, down = self._var(f"drp_up_{carrier}"), self._var(f"drp_down_{carrier}")
        cut = self._var(f"drp_cut_{carrier}", ub=c.cut_max * base)
        mode = self._binary(f"u_drp_{carrier}")
        m.addConstr(up <= c.shift_max * base * mode)
        m.addConstr(down <= c.shift_max * base * (1 - mode))
        m.addConstr(up.sum() == down.sum())
        return up, down, cut

    def _chp(self):
        """Eqs. (18)-(22)."""
        m, c = self.model, self.config.chp
        power, heat = self._var("P_CHP", ub=c.a[0]), self._var("T_CHP", ub=c.b[1])
        gas = self._var("G_CHP")
        on = self._binary("u_CHP")
        if c.must_run:
            m.addConstr(on == 1)
        m.addConstr(power >= c.p_min * on)
        m.addConstr(power <= c.a[0] * on)
        m.addConstr(heat <= c.b[1] * on)
        big_m = 2 * (c.a[0] + c.b[1])
        slope = lambda p, q: (p[0] - q[0]) / (p[1] - q[1])
        m.addConstr(power - c.a[0] - slope(c.a, c.b) * (heat - c.a[1]) <= big_m * (1 - on))
        m.addConstr(power - c.b[0] - slope(c.b, c.c) * (heat - c.b[1]) >= -big_m * (1 - on))
        m.addConstr(power - c.c[0] - slope(c.c, c.d) * (heat - c.c[1]) >= -big_m * (1 - on))
        m.addConstr(power[1:] - power[:-1] <= c.ramp_up)
        m.addConstr(power[:-1] - power[1:] <= c.ramp_down)
        m.addConstr(power == c.efficiency * gas)
        return power, heat, gas

    # ------------------------------------------------------------------ model
    def _build(self) -> None:
        m, cfg, d = self.model, self.config, self.data
        ccus = float(cfg.ccus)

        load_e, load_g = self._parameter("electricity_load"), self._parameter("gas_load")
        load_t, load_h = self._parameter("heat_load"), self._parameter("h2_load")
        buy_price, sell_price = self._parameter("buy_price"), self._parameter("sell_price")
        pv_max, wt_max = self._parameter("pv"), self._parameter("wt")

        # Grid, Eqs. (9)-(11)
        g = cfg.grid
        buy, sell = self._var("P_buy", ub=g.p_buy_max), self._var("P_sell", ub=g.p_sell_max)
        buying = self._binary("u_buy")
        m.addConstr(buy <= g.p_buy_max * buying)
        m.addConstr(sell <= g.p_sell_max * (1 - buying))
        gas_buy = self._var("G_buy", ub=g.gas_max)

        # SMR, Eqs. (1)-(8), and renewables, Eqs. (14)-(15)
        smr = SMRModel(m, cfg.smr, d.horizon).power
        self.columns["P_SMR"] = smr
        pv, wt = self._var("P_PV"), self._var("P_WT")
        if cfg.res.curtailment:
            m.addConstr(pv <= pv_max)
            m.addConstr(wt <= wt_max)
        else:
            m.addConstr(pv == pv_max)
            m.addConstr(wt == wt_max)
        abandoned = pv_max + wt_max - pv - wt

        # Electrolyzer, Eqs. (16)-(17)
        e = cfg.elz
        p_elz = self._var("P_ELZ", ub=e.p_max)
        elz_on = self._binary("u_ELZ")
        m.addConstr(p_elz >= e.p_min * elz_on)
        m.addConstr(p_elz <= e.p_max * elz_on)
        h_elz, t_elz = self._var("H_ELZ"), self._var("T_ELZ")
        m.addConstr(h_elz == p_elz * (e.h2_efficiency / e.h2_heating_value * 1000.0))
        m.addConstr(t_elz == e.heat_efficiency * (1 - e.h2_efficiency) * p_elz)

        p_chp, t_chp, g_chp = self._chp()
        bss_in, bss_out = self._storage("BSS", cfg.bss)
        tss_in, tss_out = self._storage("TSS", cfg.tss)
        gss_in, gss_out = self._storage("GSS", cfg.gss)
        hss_in, hss_out = self._storage("HSS", cfg.hss)
        css_in, css_out = self._storage("CSS", cfg.css, active=cfg.ccus)

        # Carbon capture and methanation, Eqs. (26)-(32)
        k, gas_kwh = cfg.carbon, cfg.gas_heating_value
        co2_cc, p_cc = self._var("CO2_CC"), self._var("P_CC")
        m.addConstr(co2_cc == ccus * k.capture_efficiency * (k.grid * buy + k.chp * gas_kwh * g_chp))
        m.addConstr(p_cc == k.capture_power * co2_cc)
        h_mr = self._var("H_MR", ub=GRB.INFINITY if cfg.ccus else 0.0)  # kg
        g_mr, p_mr, co2_mr = self._var("G_MR"), self._var("P_MR"), self._var("CO2_MR")
        m.addConstr(g_mr == k.mr_efficiency * h_mr / 1000.0)
        m.addConstr(p_mr == k.methane_heating_value / k.mr_efficiency * g_mr)
        m.addConstr(co2_mr == k.mr_co2 * p_mr)

        # Hourly uncaptured emission of the whole process, Eqs. (37)-(39)
        co2_net = self._var("CO2_net")
        m.addConstr(
            co2_net == k.grid_actual * buy + k.chp_actual * gas_kwh * g_chp + k.smr_actual * smr
            + k.pv_actual * pv_max + k.wt_actual * wt_max
            + css_out - css_in - co2_cc - co2_mr
        )

        # Demand response and satisfaction, Eqs. (43)-(49)
        r = cfg.drp
        base = {"e": d["electricity_load_mw"], "g": d["gas_load_m3"], "t": d["heat_load_mw"]}
        drp = {c: self._demand_response(c, b) for c, b in base.items()}
        satisfaction = self._var("satisfaction")
        comfort = (
            r.comfort_temperature - d["outdoor_temperature_c"]
            - r.metabolic_rate * (2.43 - d["pmv"]) * (r.clothing + 0.1) / 3.76
        ) * r.heat_transfer
        s_e, s_g = (1 - sum(drp[c]) * (1 / base[c]) for c in "eg")
        m.addConstr(
            satisfaction == r.weights[0] * s_e + r.weights[1] * s_g + r.weights[2] * (1 - comfort / base["t"])
        )
        if r.shift_max or r.cut_max:
            m.addConstr(satisfaction >= r.satisfaction_min)

        # Energy balances, Eqs. (50)-(53)
        def net(c):  # change of the demand of carrier c
            up, down, cut = drp[c]
            return up - down - cut

        m.addConstr(
            buy + smr + pv + wt + bss_out + p_chp
            == load_e + net("e") + sell + p_elz + bss_in + p_cc + p_mr
        )
        m.addConstr(gas_buy + g_mr + gss_out == load_g + net("g") + g_chp + gss_in)
        m.addConstr(t_chp + t_elz + tss_out == load_t + net("t") + tss_in)
        m.addConstr(h_elz + hss_out == load_h + hss_in + h_mr)

        # Objectives, Eqs. (54)-(56)
        gas_price = d["gas_price"] if g.flat_gas_price is None else np.full(d.horizon, g.flat_gas_price)
        incentive = self._var("DRP_incentive")
        shift_cost = {"e": r.shift_cost_e, "g": r.shift_cost_g, "t": r.shift_cost_t}
        m.addConstr(
            incentive == sum(shift_cost[c] * (drp[c][0] + drp[c][1]) + r.cut_cost * drp[c][2] for c in "egt")
        )
        chp_cost = cfg.chp.cost * (g_chp if cfg.chp.cost_basis == "gas" else t_chp)
        electricity = self._var("cost_electricity") if cfg.nonnegative_hourly_cost else m.addMVar(
            d.horizon, lb=-GRB.INFINITY, name="cost_electricity"
        )
        self.columns["cost_electricity"] = electricity
        m.addConstr(
            electricity == buy * buy_price - sell * sell_price
            + cfg.res.pv_cost * pv + cfg.res.wt_cost * wt + cfg.smr.cost * smr
            + cfg.bss.cost * (bss_in + bss_out)
        )
        hourly = (
            electricity + chp_cost + gas_price * gas_buy + e.cost * p_elz + k.mr_cost * p_mr
            + cfg.tss.cost * (tss_in + tss_out) + cfg.gss.cost * (gss_in + gss_out)
            + cfg.hss.cost * (hss_in + hss_out) + cfg.css.cost * (css_in + css_out)
            + cfg.res.curtailment_penalty * abandoned + incentive
        )
        cost_hourly = m.addMVar(d.horizon, lb=-GRB.INFINITY, name="cost_hourly")
        self.columns["cost_hourly"] = cost_hourly
        m.addConstr(cost_hourly == hourly)

        self.carbon = m.addVar(lb=-GRB.INFINITY, name="carbon")
        m.addConstr(self.carbon == co2_net.sum() - k.quota)  # Eq. (40)
        self.cost = m.addVar(lb=-GRB.INFINITY, name="cost")
        trading = m.addVar(lb=-GRB.INFINITY, name="carbon_cost")  # Eq. (41)
        points = [i * k.interval for i in (-1000, -2, -1, 0, 1, 2, 1000)]
        m.addGenConstrPWL(
            self.carbon, trading, points,
            [carbon_trading_cost(x, k.price, k.interval, k.growth) for x in points],
        )
        self.total_cost = m.addVar(lb=-GRB.INFINITY, name="total_cost")
        m.addConstr(self.total_cost == cost_hourly.sum() + trading)
        self.cost = m.addVar(lb=-GRB.INFINITY, name="cost")  # minimised cost
        m.addConstr(self.cost == cost_hourly.sum() + (trading if k.cost_in_objective else 0.0))
        participation = self._var("DRP_participation")
        m.addConstr(
            participation == sum(drp["e"]) + sum(drp["t"]) + sum(drp["g"]) * (gas_kwh / 1000.0)
        )
        peak = [t for t in r.peak_hours if t < d.horizon]
        self.adfppi = m.addVar(name="adfppi")
        m.addConstr(self.adfppi * len(peak) == participation[peak].sum())
        self.columns["P_abandoned"] = abandoned
        m.update()

    # ------------------------------------------------------------------ solving
    @property
    def objective_vars(self) -> dict[str, gp.Var]:
        return {"cost": self.cost, "carbon": self.carbon, "adfppi": self.adfppi}

    def solve(self) -> Schedule:
        """Optimise the current objective and return the schedule."""
        m = self.model
        m.optimize()
        if m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            raise InfeasibleError("no feasible schedule")
        if m.SolCount == 0:
            raise SolveError(f"no solution found (Gurobi status {m.Status})")
        return self._schedule()

    def minimize(self, objective: str) -> Schedule:
        """Single-objective optimisation of ``"cost"``, ``"carbon"`` or ``"adfppi"``."""
        self.model.setObjective(self.objective_vars[objective], GRB.MINIMIZE)
        return self.solve()

    def _schedule(self) -> Schedule:
        cfg, d, k = self.config, self.data, self.config.carbon
        table = pd.DataFrame(
            {n: np.asarray(v.getValue() if hasattr(v, "getValue") else v.X).ravel() for n, v in self.columns.items()}
        )
        table.index.name = "hour"
        base = {"e": "electricity_load_mw", "g": "gas_load_m3", "t": "heat_load_mw"}
        uncertain = {"e": "electricity_load", "g": "gas_load", "t": "heat_load"}
        for c in "egt":
            forecast = table[uncertain[c]] if uncertain[c] in table else d[base[c]]
            table[f"load_{c}"] = forecast
            table[f"load_{c}_drp"] = forecast + table[f"drp_up_{c}"] - table[f"drp_down_{c}"] - table[f"drp_cut_{c}"]
        carbon = self.carbon.X
        trading = carbon_trading_cost(carbon, k.price, k.interval, k.growth)
        cost = table["cost_hourly"].sum() + trading
        available = (table["P_PV"] + table["P_WT"] + table["P_abandoned"]).sum()
        objectives = pd.Series({"cost": cost, "carbon": carbon, "adfppi": self.adfppi.X})
        summary = pd.Series(
            {
                "SMR cost ($)": cfg.smr.cost * table["P_SMR"].sum(),
                "Carbon trading cost ($)": trading,
                "DRP incentive ($)": table["DRP_incentive"].sum(),
                "CO2 used by MR (kg)": table["CO2_MR"].sum(),
                "CO2 captured (kg)": table["CO2_CC"].sum(),
                "Electricity bought (MWh)": table["P_buy"].sum(),
                "Electricity sold (MWh)": table["P_sell"].sum(),
                "Abandoned RES (%)": 100.0 * table["P_abandoned"].sum() / available if available else 0.0,
                "Average satisfaction (%)": 100.0 * table["satisfaction"].mean(),
            }
        )
        return Schedule(table, objectives, summary, self.model.MIPGap if self.model.IsMIP else 0.0)
