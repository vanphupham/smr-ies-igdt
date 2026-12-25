"""First layer: AUGMECON2 and MTOPSIS, Eqs. (57)-(63)."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from gurobipy import GRB

from .config import SMRIESConfig
from .data import ForecastData
from .model import OBJECTIVES, InfeasibleError, Schedule, SchedulingModel, SolveError


class MTOPSIS:
    """Modified TOPSIS ranking of Pareto solutions. All criteria are costs (to be minimised)."""

    def __init__(self, weights=(1 / 2, 1 / 3, 1 / 6)) -> None:
        self.weights = np.asarray(weights, dtype=float)

    def scores(self, front) -> np.ndarray:
        f = np.asarray(front, dtype=float)
        norm = np.sqrt((f**2).sum(axis=0))
        y = f / np.where(norm > 0, norm, 1.0)  # Eq. (59)
        best, worst = y.min(axis=0), y.max(axis=0)  # Eq. (61)
        d_best = np.sqrt((self.weights * (y - best) ** 2).sum(axis=1))  # Eq. (62)
        d_worst = np.sqrt((self.weights * (y - worst) ** 2).sum(axis=1))
        total = d_best + d_worst
        return np.divide(d_worst, total, out=np.ones(len(f)), where=total > 0)  # Eq. (63)

    def best(self, front) -> int:
        return int(np.argmax(self.scores(front)))


@dataclass(frozen=True)
class ParetoResult:
    payoff: pd.DataFrame  # lexicographic payoff table
    front: pd.DataFrame  # Pareto solutions with their MTOPSIS score
    best: Schedule  # compromise solution, F* of the second layer


class AUGMECON2:
    """Improved augmented epsilon-constraint method: cost is minimised, carbon and ADFPPI are bounded."""

    def __init__(
        self,
        config: SMRIESConfig,
        data: ForecastData,
        *,
        grid_points: int = 7,
        eps: float = 1e-3,
        ranking: MTOPSIS | None = None,
        **solver,
    ) -> None:
        if grid_points < 2:
            raise ValueError("grid_points must be at least 2")
        self.config, self.data = config, data
        self.grid_points, self.eps = grid_points, eps
        self.ranking = ranking or MTOPSIS()
        self.solver = solver

    def _model(self) -> SchedulingModel:
        return SchedulingModel(self.config, self.data, **self.solver)

    def single_objective(self, objective: str) -> Schedule:
        return self._model().minimize(objective)

    def payoff_table(self) -> pd.DataFrame:
        """Lexicographic optimisation: each objective first, then the other two in order."""
        rows = {}
        for first in OBJECTIVES:
            sm = self._model()
            for objective in (first, *(o for o in OBJECTIVES if o != first)):
                schedule = sm.minimize(objective)
                var = sm.objective_vars[objective]
                sm.model.addConstr(var <= var.X + 1e-6 * max(1.0, abs(var.X)))
            rows[first] = schedule.objectives
        return pd.DataFrame(rows).T

    def solve(self) -> ParetoResult:
        payoff = self.payoff_table()
        lo, hi = payoff.min(), payoff.max()
        span = (hi - lo).where(hi - lo > 1e-6, 0.0)
        r2, r3 = span["carbon"], span["adfppi"]
        grid2 = np.linspace(hi["carbon"], lo["carbon"], self.grid_points if r2 else 1)
        grid3 = np.linspace(hi["adfppi"], lo["adfppi"], self.grid_points if r3 else 1)
        tolerance = 1e-5 * max(1.0, abs(hi["carbon"]))

        sm = self._model()
        m = sm.model
        s2, s3 = m.addVar(name="s2"), m.addVar(name="s3")
        c2 = m.addConstr(sm.carbon + s2 == grid2[0] + tolerance)
        c3 = m.addConstr(sm.adfppi + s3 == grid3[0] + 1e-5)
        # The slacks are rewarded, so that every grid point gives an efficient solution, Eq. (57).
        m.setObjective(sm.cost - self.eps * (s2 / (r2 or 1.0) + 0.1 * s3 / (r3 or 1.0)), GRB.MINIMIZE)

        solutions: list[Schedule] = []
        step = r2 / (self.grid_points - 1)
        for bound3 in grid3:
            c3.RHS = bound3 + 1e-5
            i = 0
            while i < len(grid2):
                c2.RHS = grid2[i] + tolerance
                try:
                    schedule = sm.solve()
                except InfeasibleError:
                    break  # tighter carbon limits are infeasible as well
                except SolveError as error:
                    warnings.warn(f"grid point skipped (carbon <= {grid2[i]:.1f}, ADFPPI <= {bound3:.2f}): {error}")
                    i += 1
                    continue
                solutions.append(schedule)
                i += 1 + (int(max(s2.X - tolerance, 0.0) / step + 1e-6) if step else 0)  # bypass
        if not solutions:
            raise InfeasibleError("no Pareto solution found")

        front = pd.DataFrame([s.objectives for s in solutions]).reset_index(drop=True)
        front["score"] = self.ranking.scores(front[list(OBJECTIVES)])
        return ParetoResult(payoff, front, solutions[int(front["score"].argmax())])
