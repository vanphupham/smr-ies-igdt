"""Input time series: schema and validation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

#: column name -> (unit, description)
SCHEMA = {
    "electricity_load_mw": ("MW", "Electricity demand"),
    "gas_load_m3": ("m3", "Gas demand in the interval"),
    "heat_load_mw": ("MW", "Thermal demand"),
    "h2_load_kg": ("kg", "Hydrogen demand in the interval"),
    "electricity_price": ("$/MWh", "Electricity price, used for buying and selling"),
    "gas_price": ("$/m3", "Gas purchase price"),
    "pv_mw": ("MW", "Available PV output"),
    "wt_mw": ("MW", "Available wind turbine output"),
    "outdoor_temperature_c": ("degC", "Outdoor temperature"),
    "pmv": ("-", "Predicted mean vote used in the thermal satisfaction index"),
}

SIGNED = ("outdoor_temperature_c", "pmv")
POSITIVE = ("electricity_load_mw", "gas_load_m3", "heat_load_mw")


@dataclass(frozen=True)
class ForecastData:
    """Day-ahead forecasts: one value per hour, columns as in ``SCHEMA``."""

    frame: pd.DataFrame

    def __post_init__(self) -> None:
        missing = [c for c in SCHEMA if c not in self.frame.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}; expected {list(SCHEMA)}")
        frame = self.frame[list(SCHEMA)].apply(pd.to_numeric, errors="raise").astype(float).reset_index(drop=True)
        if len(frame) < 2:
            raise ValueError("at least two intervals are required")
        for name in SCHEMA:
            values = frame[name]
            if not np.isfinite(values).all():
                raise ValueError(f"'{name}' contains missing or non-finite values")
            if name not in SIGNED and (values < 0).any():
                raise ValueError(f"'{name}' contains negative values")
            if name in POSITIVE and (values == 0).any():
                raise ValueError(f"'{name}' must be positive (it divides the satisfaction index)")
        object.__setattr__(self, "frame", frame)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.frame[name].to_numpy()

    @property
    def horizon(self) -> int:
        return len(self.frame)

    @classmethod
    def from_csv(cls, path: str | Path) -> "ForecastData":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Input data are not distributed with this repository; "
                "see docs/data_requirements.md for the expected format."
            )
        return cls(pd.read_csv(path))

    def real_time_price(self) -> np.ndarray:
        """Real-time electricity price: TOU price scaled by load over mean load, Eq. (42)."""
        load = self["electricity_load_mw"]
        return self["electricity_price"] * load / load.mean()

    @staticmethod
    def describe_schema() -> pd.DataFrame:
        return pd.DataFrame(
            [(c, u, d) for c, (u, d) in SCHEMA.items()], columns=["column", "unit", "description"]
        ).set_index("column")


#: Uncertain parameters of Table 2: name -> (input column, unfavourable direction).
UNCERTAIN = {
    "electricity_load": ("electricity_load_mw", 1),
    "gas_load": ("gas_load_m3", 1),
    "heat_load": ("heat_load_mw", 1),
    "h2_load": ("h2_load_kg", 1),
    "buy_price": ("electricity_price", 1),
    "sell_price": ("electricity_price", -1),
    "pv": ("pv_mw", -1),
    "wt": ("wt_mw", -1),
}
