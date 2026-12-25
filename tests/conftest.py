import numpy as np
import pandas as pd
import pytest

from smries import ForecastData


@pytest.fixture(scope="session")
def data() -> ForecastData:
    """Smooth artificial profiles. They are not the data of the paper."""
    h = np.arange(24)
    day = np.sin(np.pi * (h - 5) / 14).clip(0)
    return ForecastData(pd.DataFrame({
        "electricity_load_mw": 480 + 150 * day,
        "gas_load_m3": 12 + 8 * day,
        "heat_load_mw": 240 + 160 * day,
        "h2_load_kg": 90 * day,
        "electricity_price": 1 + day,
        "gas_price": 1.5 + 0.5 * day,
        "pv_mw": 15 * day,
        "wt_mw": 150 + 30 * np.cos(2 * np.pi * h / 24),
        "outdoor_temperature_c": 25 + 3 * day,
        "pmv": np.full(24, 0.5),
    }))
