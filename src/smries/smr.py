"""Mixed-integer model of the SMR load-following operation, Eqs. (1)-(8)."""
from __future__ import annotations

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .config import SMRConfig


class SMRModel:
    """Adds the SMR output ``power`` (MW, one value per hour) to a Gurobi model.

    The output follows full power -> gears down -> minimum power -> gears up -> full power.
    ``down[t, n]`` and ``up[t, n]`` are the binaries of gear n+1, whose output is Eq. (1).
    The reactor passes through every gear; a direct change between full and minimum power
    is possible only when ``gears == 1``.
    """

    def __init__(self, model: gp.Model, config: SMRConfig, horizon: int) -> None:
        self.config = config
        self.power = model.addMVar(horizon, lb=0.0, ub=config.p_max, name="P_SMR")
        if config.mode == "full":
            model.addConstr(self.power == config.p_max)
        elif config.mode == "fixed":
            if len(config.schedule) != horizon:
                raise ValueError("the SMR schedule must have one value per interval")
            model.addConstr(self.power == np.asarray(config.schedule, dtype=float))
        else:
            self._flexible(model, horizon)

    def gear_power(self) -> np.ndarray:
        """Output of gears 1 ... n_bar-1, Eq. (1)."""
        c = self.config
        return c.p_min + np.arange(1, c.gears) / c.gears * (c.p_max - c.p_min)

    def _flexible(self, model: gp.Model, horizon: int) -> None:
        c, last = self.config, self.config.gears - 1  # last: number of intermediate gears
        high = model.addMVar(horizon, vtype=GRB.BINARY, name="h_SMR").tolist()
        low = model.addMVar(horizon, vtype=GRB.BINARY, name="l_SMR").tolist()
        down = model.addVars(horizon, last, vtype=GRB.BINARY, name="d_SMR")
        up = model.addVars(horizon, last, vtype=GRB.BINARY, name="u_SMR")
        switch = model.addVars(range(1, horizon), ub=1.0, name="switch_SMR")
        gear = self.gear_power()

        for t in range(horizon):
            stages = gp.quicksum(down[t, n] + up[t, n] for n in range(last))
            model.addConstr(high[t] + low[t] + stages == 1)  # Eq. (3)
            model.addConstr(  # Eq. (2)
                self.power[t].item() == high[t] * c.p_max + low[t] * c.p_min
                + gp.quicksum((down[t, n] + up[t, n]) * gear[n] for n in range(last))
            )
        if c.start_at_full_power:
            model.addConstr(high[0] == 1)
        for n in range(last):  # Eq. (5), symmetry
            model.addConstr(down.sum("*", n) == up.sum("*", n))
        for t in range(1, horizon):
            for n in range(last - 1):  # Eq. (5), gears follow each other
                model.addConstr(down[t, n] == down[t - 1, n + 1])
                model.addConstr(up[t - 1, n] == up[t, n + 1])
            if last:  # Eqs. (6)-(7)
                model.addConstr(high[t] <= high[t - 1] + up[t - 1, last - 1])
                model.addConstr(high[t - 1] <= high[t] + down[t, last - 1])
                model.addConstr(low[t] <= low[t - 1] + down[t - 1, 0])
                model.addConstr(low[t - 1] <= low[t] + up[t, 0])
                model.addConstr(down[t, last - 1] <= high[t - 1])
                model.addConstr(down[t - 1, 0] <= low[t])
                model.addConstr(up[t - 1, last - 1] <= high[t])
                model.addConstr(up[t, 0] <= low[t - 1])
            for i in range(t, min(t + c.min_hold, horizon)):  # Eq. (4)
                model.addConstr(high[t] - high[t - 1] <= high[i])
                model.addConstr(low[t] - low[t - 1] <= low[i])
            model.addConstr(switch[t] >= high[t] - high[t - 1])  # Eq. (8), linearised
            model.addConstr(switch[t] >= high[t - 1] - high[t])
        model.addConstr(switch.sum() <= c.max_switches)
