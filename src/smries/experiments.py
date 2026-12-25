"""Case studies of Section 4 of the paper."""
from __future__ import annotations

from typing import Iterable, Mapping

import pandas as pd

from .config import FIXED_12_6_3_3, SMRIESConfig
from .data import ForecastData
from .model import Schedule
from .moo import AUGMECON2

#: SMR designs of Fig. 12: load-following range and number of gears.
SMR_DESIGNS = {
    "Case 3: M310": {"p_min": 130.0, "p_max": 400.0, "gears": 3},
    "Case 4: VVER": {"p_min": 120.0, "p_max": 400.0, "gears": 1},
    "Case 5: BWRX-300": {"p_min": 200.0, "p_max": 400.0, "gears": 2},
}

#: SMR operation modes of Table 8 and Fig. 13.
SMR_MODES = {
    "Case 1: no regulation": {"mode": "full"},
    "Case 2: fixed 12-6-3-3": {"mode": "fixed", "schedule": FIXED_12_6_3_3},
    "Case 3: flexible": {"mode": "flexible"},
}

#: Cases of Table 9.
SCENARIOS = {
    "Case 1": {"ccus": False, "drp": False, "lct": False},
    "Case 2": {"ccus": True, "drp": False, "lct": False},
    "Case 3": {"ccus": True, "drp": True, "lct": False},
    "Case 4": {"ccus": True, "drp": False, "lct": True},
    "Case 5": {"ccus": True, "drp": True, "lct": True},
}


class CaseStudies:
    """Runs the first layer (AUGMECON2 + MTOPSIS) for variants of one configuration.

    Keyword arguments are passed to :class:`AUGMECON2`.
    """

    def __init__(self, config: SMRIESConfig, data: ForecastData, **options) -> None:
        self.config, self.data, self.options = config, data, options

    def run(self, variants: Mapping[str, SMRIESConfig]) -> dict[str, Schedule]:
        return {name: AUGMECON2(c, self.data, **self.options).solve().best for name, c in variants.items()}

    def smr_designs(self) -> dict[str, Schedule]:
        """Fig. 12."""
        return self.run({n: self.config.with_(smr=s) for n, s in SMR_DESIGNS.items()})

    def smr_modes(self) -> dict[str, Schedule]:
        """Table 8 and Fig. 13."""
        return self.run({n: self.config.with_(smr=s) for n, s in SMR_MODES.items()})

    def scenarios(self) -> dict[str, Schedule]:
        """Tables 9 and 10, Figs. 14-19."""
        return self.run({n: self.config.scenario(**s) for n, s in SCENARIOS.items()})

    def carbon_sensitivity(self, parameter: str, values: Iterable[float]) -> pd.DataFrame:
        """Figs. 20-22. ``parameter`` is ``"price"`` ($/kg), ``"interval"`` (kg) or ``"growth"``."""
        if parameter not in ("price", "interval", "growth"):
            raise ValueError("parameter must be 'price', 'interval' or 'growth'")
        values = list(values)
        schedules = self.run({v: self.config.with_(carbon={parameter: v}) for v in values})
        table = self.compare(schedules)[["Average satisfaction (%)", "Carbon emission (ton)"]]
        table.index.name = parameter
        return table

    @staticmethod
    def compare(schedules: Mapping[str, Schedule]) -> pd.DataFrame:
        """One row per case: objectives followed by the summary indicators."""
        rows = {}
        for name, s in schedules.items():
            objectives = {
                "Operation cost (K$)": s.objectives["cost"] / 1000,
                "Carbon emission (ton)": s.objectives["carbon"] / 1000,
                "ADFPPI (MWh)": s.objectives["adfppi"],
            }
            rows[name] = {**objectives, **s.summary.to_dict()}
        return pd.DataFrame.from_dict(rows, orient="index")
