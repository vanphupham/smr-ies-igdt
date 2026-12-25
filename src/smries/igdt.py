"""Second layer: risk-averse IGDT, Eqs. (64)-(69)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from gurobipy import GRB

from .config import SMRIESConfig
from .data import UNCERTAIN, ForecastData
from .model import OBJECTIVES, InfeasibleError, Schedule, SchedulingModel


@dataclass(frozen=True)
class IGDTResult:
    beta: float
    radius: float  # objective (69)
    alpha: pd.DataFrame  # uncertainty radius, hours x parameters
    limits: pd.Series  # critical objective values, Eq. (68)
    schedule: Schedule


class RiskAverseIGDT:
    """Largest average uncertainty radius that keeps the three objectives within (1 + beta) F*.

    ``base`` is the compromise schedule of the first layer. Hours in which the forecast of a
    parameter is zero have no relative deviation and do not count in the average. A price only acts
    in hours with trading: its radius is free in the other hours. An uncertain electricity price
    makes the model bilinear.
    """

    def __init__(
        self,
        config: SMRIESConfig,
        data: ForecastData,
        base: Schedule,
        *,
        uncertain: Iterable[str] = tuple(UNCERTAIN),
        time_limit: float = 60.0,
        mip_gap: float = 1e-2,
        verbose: bool = False,
    ) -> None:
        self.config, self.data, self.base = config, data, base
        self.uncertain = tuple(uncertain)
        if not self.uncertain:
            raise ValueError("at least one uncertain parameter is required")
        self.solver = {"time_limit": time_limit, "mip_gap": mip_gap, "verbose": verbose}

    def limits(self, beta: float) -> pd.Series:
        f = self.base.objectives[list(OBJECTIVES)]
        return f + beta * f.abs()

    def solve(self, beta: float) -> IGDTResult:
        if beta < 0:
            raise ValueError("beta must be non-negative")
        sm = SchedulingModel(self.config, self.data, uncertain=self.uncertain, **self.solver)
        limits = self.limits(beta)
        bounded = {"cost": sm.total_cost, "carbon": sm.carbon, "adfppi": sm.adfppi}
        for name, var in bounded.items():
            sm.model.addConstr(var <= limits[name] + 1e-5 * max(1.0, abs(limits[name])))
        count = sum(int((self.data[UNCERTAIN[p][0]] > 0).sum()) for p in self.uncertain)
        sm.model.setObjective(sum(a.sum() for a in sm.alpha.values()) / count, GRB.MAXIMIZE)
        schedule = sm.solve()
        alpha = pd.DataFrame({p: a.X for p, a in sm.alpha.items()})
        alpha.index.name = "hour"
        return IGDTResult(beta, float(sm.model.ObjVal), alpha, limits, schedule)

    def sweep(self, betas: Iterable[float]) -> pd.DataFrame:
        """Indicators of Table 11 and Fig. 24 for several deviation factors.

        Rows without a feasible schedule are filled with NaN.
        """
        rows = {}
        for beta in betas:
            try:
                rows[beta] = self.indicators(self.solve(beta))
            except InfeasibleError:
                rows[beta] = {}
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index.name = "beta"
        return table

    def indicators(self, result: IGDTResult) -> dict[str, float]:
        table, f = result.schedule.table, result.schedule.objectives

        def series(name: str) -> np.ndarray:
            return table[name].to_numpy() if name in table else self.data[UNCERTAIN[name][0]]

        values = {
            "Radius": result.radius,
            "Operation cost (K$)": f["cost"] / 1000,
            "Carbon emission (ton)": f["carbon"] / 1000,
            "ADFPPI (MWh)": f["adfppi"],
            "Electricity demand (MWh)": series("electricity_load").sum(),
            "Thermal demand (MWh)": series("heat_load").sum(),
            "Gas demand (m3)": series("gas_load").sum(),
            "Hydrogen demand (kg)": series("h2_load").sum(),
            "Average buying price ($/MWh)": series("buy_price").mean(),
            "Average selling price ($/MWh)": series("sell_price").mean(),
            "WT output (MWh)": series("wt").sum(),
            "PV output (MWh)": series("pv").sum(),
            "MIP gap": result.schedule.gap,
        }
        return {name: float(value) for name, value in values.items()}
