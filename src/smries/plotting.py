"""Figures. Every function returns a matplotlib figure."""
from __future__ import annotations

from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ForecastData
from .igdt import IGDTResult
from .model import Schedule

BLUE, RED, GREEN, GREY = "#2f6db3", "#c8452f", "#3b8f4a", "#555555"
SERIES = (RED, BLUE, GREEN, "#8a5fb0", "#c98a1b")


def _panels(rows: int, cols: int, size) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes


def plot_inputs(data: ForecastData) -> plt.Figure:
    """Figs. 9-10: demand, prices and renewable output."""
    items = [
        ("electricity_load_mw", "Electricity demand (MW)"), ("gas_load_m3", "Gas demand (m3)"),
        ("heat_load_mw", "Thermal demand (MW)"), ("h2_load_kg", "Hydrogen demand (kg)"),
        ("electricity_price", "Electricity price ($/MWh)"), ("gas_price", "Gas price ($/m3)"),
        ("pv_mw", "PV output (MW)"), ("wt_mw", "WT output (MW)"),
    ]
    fig, axes = _panels(2, 4, (14, 5.5))
    hours = np.arange(data.horizon)
    for ax, (name, title) in zip(axes.flat, items):
        if "price" in name:
            ax.step(hours, data[name], where="mid", color=RED)
        else:
            ax.bar(hours, data[name], color=BLUE)
        ax.set(title=title, xlabel="Time (h)")
    return fig


def _compare(schedules: Mapping[str, Schedule], column: str, ylabel: str, step: bool = True) -> plt.Figure:
    fig, axes = _panels(1, 1, (7, 3.6))
    ax = axes[0, 0]
    for (name, s), color in zip(schedules.items(), SERIES):
        style = {"where": "mid"} if step else {"marker": "o", "markersize": 3.5}
        (ax.step if step else ax.plot)(s.table.index, s.table[column], color=color, label=name, **style)
    ax.set(xlabel="Time (h)", ylabel=ylabel)
    ax.legend(frameon=False)
    return fig


def plot_smr(schedules: Mapping[str, Schedule]) -> plt.Figure:
    """Figs. 11 (case 3), 12 and 13."""
    return _compare(schedules, "P_SMR", "SMR output (MW)", step=False)


def plot_energy_trading(schedules: Mapping[str, Schedule]) -> plt.Figure:
    """Fig. 14: gas and electricity exchanged with the grids."""
    fig, axes = _panels(1, 3, (14, 3.6))
    panels = (("G_buy", "Imported gas (m3)"), ("P_buy", "Imported power (MW)"), ("P_sell", "Exported power (MW)"))
    for ax, (column, title) in zip(axes[0], panels):
        for (name, s), color in zip(schedules.items(), SERIES):
            ax.step(s.table.index, s.table[column], where="mid", color=color, label=name)
        ax.set(title=title, xlabel="Time (h)")
    axes[0, 0].legend(frameon=False)
    return fig


def plot_captured_carbon(schedules: Mapping[str, Schedule]) -> plt.Figure:
    """Fig. 15."""
    return _compare(schedules, "CO2_CC", "Captured carbon (kg)")


def plot_uncaptured_carbon(schedules: Mapping[str, Schedule]) -> plt.Figure:
    """Fig. 19."""
    return _compare(schedules, "CO2_net", "Uncaptured carbon (kg)")


def plot_demand_response(schedule: Schedule) -> plt.Figure:
    """Figs. 16-18: electricity, thermal and gas demand response."""
    t = schedule.table
    fig, axes = _panels(1, 3, (14, 3.8))
    for ax, (c, title) in zip(axes[0], (("e", "Electricity (MW)"), ("t", "Thermal (MW)"), ("g", "Gas (m3)"))):
        ax.bar(t.index, t[f"drp_up_{c}"] - t[f"drp_down_{c}"], color=BLUE, label="Transfer")
        ax.plot(t.index, t[f"drp_cut_{c}"], color=GREEN, label="Curtailment")
        ax.plot(t.index, t[f"load_{c}"], "--", color=GREY, label="Without DRP")
        ax.plot(t.index, t[f"load_{c}_drp"], color=RED, label="With DRP")
        ax.set(title=title, xlabel="Time (h)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    return fig


def plot_carbon_sensitivity(tables: Mapping[str, pd.DataFrame]) -> plt.Figure:
    """Figs. 20-22: one column per trading parameter."""
    fig, axes = _panels(2, len(tables), (4.6 * len(tables), 5.4))
    for column, (label, table) in enumerate(tables.items()):
        for ax, name, color in zip(axes[:, column], table.columns, (BLUE, RED)):
            ax.plot(table.index, table[name], "o-", color=color, markersize=4)
            ax.set(xlabel=label, ylabel=name)
    return fig


def plot_beta(sweep: pd.DataFrame, columns: list[str]) -> plt.Figure:
    """Figs. 23 and 24: indicators against the deviation factor beta."""
    fig, axes = _panels(1, len(columns), (4.6 * len(columns), 3.4))
    for ax, name, color in zip(axes[0], columns, SERIES):
        ax.plot(sweep.index, sweep[name], "o-", color=color, markersize=4)
        ax.set(xlabel=r"$\beta$", ylabel=name)
    return fig


def plot_prices(data: ForecastData, result: IGDTResult) -> plt.Figure:
    """Fig. 25: forecast and unfavourable electricity prices."""
    fig, axes = _panels(1, 1, (7, 3.6))
    ax, t = axes[0, 0], result.schedule.table
    ax.plot(t.index, data["electricity_price"], color=GREY, label="Forecast")
    for name, label, color in (("buy_price", "Buying", RED), ("sell_price", "Selling", BLUE)):
        if name in t:
            ax.plot(t.index, t[name], "--", color=color, label=label)
    ax.set(xlabel="Time (h)", ylabel="Electricity price ($/MWh)", title=rf"$\beta$ = {result.beta:g}")
    ax.legend(frameon=False)
    return fig
