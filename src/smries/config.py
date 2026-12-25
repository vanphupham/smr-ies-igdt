"""Parameters of the SMR-connected integrated energy system (SMR-IES).

``SMRIESConfig.paper_tables()``  -- parameters listed in Tables 3-7 of the paper.
``SMRIESConfig.alternative()``  -- alternative parameter set, default of the notebook.

Units: electricity and heat in MW (one-hour steps), gas in m3, hydrogen and CO2 in kg.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class SMRConfig:
    """Small modular reactor, Eqs. (1)-(8)."""

    p_min: float = 130.0  # MW
    p_max: float = 400.0  # MW
    gears: int = 3  # n_bar: hours needed to go from p_max to p_min
    min_hold: int = 4  # T^N, hours at full or minimum power
    max_switches: int = 2  # Eq. (8)
    start_at_full_power: bool = True  # as in Figs. 11-13; False leaves the first hour free
    mode: str = "flexible"  # "flexible", "full" (always p_max) or "fixed" (given schedule)
    schedule: tuple[float, ...] | None = None  # MW, for mode="fixed"
    cost: float = 1.0  # $/MWh

    def __post_init__(self) -> None:
        if self.mode not in ("flexible", "full", "fixed"):
            raise ValueError(f"unknown SMR mode {self.mode!r}")
        if self.mode == "fixed" and self.schedule is None:
            raise ValueError("mode='fixed' needs a schedule")


#: "12-6-3-3" fixed peak regulation (case 2 of Table 8).
FIXED_12_6_3_3 = (400.0,) * 12 + (310.0, 220.0) + (130.0,) * 6 + (220.0, 310.0) + (400.0,) * 2


@dataclass(frozen=True)
class GridConfig:
    p_buy_max: float = 200.0  # MW
    p_sell_max: float = 200.0  # MW
    gas_max: float = 700.0  # m3/h; not listed in the tables, above the peak of Fig. 14
    flat_gas_price: float | None = None  # $/m3; None uses the hourly input column


@dataclass(frozen=True)
class RESConfig:
    pv_cost: float = 0.001  # $/MWh
    wt_cost: float = 0.008  # $/MWh
    curtailment: bool = True  # Eq. (15)
    curtailment_penalty: float = 0.1  # eta^RES in Eq. (14), $/MWh; user choice


@dataclass(frozen=True)
class ElectrolyzerConfig:
    """Alkaline electrolyzer, Eqs. (16)-(17)."""

    p_min: float = 12.0  # MW
    p_max: float = 30.0  # MW
    h2_efficiency: float = 0.60
    heat_efficiency: float = 0.88
    h2_heating_value: float = 39.4  # kWh/kg
    cost: float = 0.003  # $/MWh


@dataclass(frozen=True)
class CHPConfig:
    """CHP unit, Eqs. (18)-(22). Points are (power, heat) in MW, see Fig. 3."""

    a: tuple[float, float] = (540.0, 0.0)
    b: tuple[float, float] = (470.0, 450.0)
    c: tuple[float, float] = (141.0, 135.0)
    d: tuple[float, float] = (188.0, 0.0)
    p_min: float = 141.0  # MW
    ramp_up: float = 110.0  # MW/h
    ramp_down: float = 250.0  # MW/h
    efficiency: float = 0.82  # MW per m3/h, Eq. (22)
    cost: float = 0.01329
    cost_basis: str = "gas"  # "gas" ($/m3, Eq. (54)) or "heat" ($/MWh of heat)
    must_run: bool = False


@dataclass(frozen=True)
class StorageConfig:
    """Generic storage, Eqs. (23)-(25)."""

    capacity: float
    charge_max: float
    discharge_max: float
    cost: float
    efficiency: float = 0.93  # one-way
    soe_max: float = 0.95  # p.u.
    soe_min: float = 0.285  # p.u., (1 - DOD) * soe_max


@dataclass(frozen=True)
class CarbonConfig:
    """CCUS and ladder-type carbon trading, Eqs. (26)-(41)."""

    grid: float = 0.856  # delta^grid
    chp: float = 0.357  # delta^CHP, per kWh of gas
    grid_actual: float = 0.9752  # whole-process coefficients, Table 7
    chp_actual: float = 0.522
    pv_actual: float = 0.086
    wt_actual: float = 0.0095
    smr_actual: float = 0.0
    capture_efficiency: float = 0.85  # mu^CCS * psi^CCS
    capture_power: float = 0.097e-3  # kappa^CCS, MWh/kg
    mr_efficiency: float = 0.77
    methane_heating_value: float = 15.3  # kWh/kg
    mr_co2: float = 178.0  # psi^MR, kg CO2 per MWh
    mr_cost: float = 0.02  # $/MWh
    quota: float = 5000.0  # CO2^CEQ, kg/day
    price: float = 0.96e-3  # lambda, $/kg
    interval: float = 500.0  # l, kg
    growth: float = 0.3  # zeta
    cost_in_objective: bool = True  # Eq. (54); False adds the trading cost afterwards


@dataclass(frozen=True)
class DRPConfig:
    """Demand response and user satisfaction, Eqs. (43)-(49)."""

    shift_max: float = 0.15  # DPF^up = DPF^down
    cut_max: float = 0.10  # DPF^cut
    shift_cost_e: float = 0.001  # $/MWh
    shift_cost_t: float = 0.004  # $/MWh
    shift_cost_g: float = 0.005  # $/m3
    cut_cost: float = 0.5  # $/MWh or $/m3
    peak_hours: tuple[int, ...] = tuple(range(9, 23))
    satisfaction_min: float = 0.8
    weights: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)  # electricity, gas, heat
    comfort_temperature: float = 33.5  # degC
    metabolic_rate: float = 80.0  # W/m2
    clothing: float = 0.11  # m2 degC/W
    heat_transfer: float = 8.0  # K * F, MW/degC scale of the heat demand


@dataclass(frozen=True)
class SMRIESConfig:
    smr: SMRConfig = field(default_factory=SMRConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    res: RESConfig = field(default_factory=RESConfig)
    elz: ElectrolyzerConfig = field(default_factory=ElectrolyzerConfig)
    chp: CHPConfig = field(default_factory=CHPConfig)
    bss: StorageConfig = StorageConfig(220.0, 60.0, 60.0, 0.001)  # MWh
    tss: StorageConfig = StorageConfig(500.0, 300.0, 300.0, 0.002)  # MWh
    gss: StorageConfig = StorageConfig(15.0, 5.0, 5.0, 0.001)  # m3
    hss: StorageConfig = StorageConfig(80.0, 30.0, 30.0, 0.002)  # kg
    css: StorageConfig = StorageConfig(2030.0, 370.0, 370.0, 0.002)  # kg
    carbon: CarbonConfig = field(default_factory=CarbonConfig)
    drp: DRPConfig = field(default_factory=DRPConfig)
    ccus: bool = True
    gas_heating_value: float = 10.55  # kWh/m3
    nonnegative_hourly_cost: bool = False

    @classmethod
    def paper_tables(cls) -> "SMRIESConfig":
        """Parameters listed in Tables 3-7."""
        return cls()

    @classmethod
    def alternative(cls) -> "SMRIESConfig":
        """Alternative parameter set, default of the notebook."""

        def store(capacity, rate_in, rate_out, cost, soe_min=0.2):
            return StorageConfig(capacity, rate_in, rate_out, cost, 0.95, 0.9, soe_min)

        return cls(
            smr=SMRConfig(start_at_full_power=False),
            grid=GridConfig(flat_gas_price=1.24, gas_max=500.0),
            elz=ElectrolyzerConfig(p_min=0.0, p_max=50.0),
            chp=CHPConfig(c=(188.0, 135.0), d=(141.0, 0.0), p_min=188.0, cost_basis="heat", must_run=True),
            bss=store(150.0, 50.0, 50.0, 0.001, 0.1),
            tss=store(100.0, 30.0, 0.0, 0.002),
            gss=store(15.0, 5.0, 5.0, 0.001),
            hss=store(80.0, 30.0, 30.0, 0.002),
            css=store(2030.0, 310.0, 310.0, 0.002),
            carbon=CarbonConfig(
                grid=0.056, grid_actual=0.0752, pv_actual=0.085, wt_actual=0.026, smr_actual=0.029,
                mr_co2=31.684, mr_cost=0.0, price=0.013, interval=5000.0,
            ),
            drp=DRPConfig(
                shift_cost_e=0.1, shift_cost_t=0.1, shift_cost_g=0.1,
                peak_hours=tuple(range(8, 15)) + tuple(range(18, 23)),
                metabolic_rate=0.08e-3, clothing=110.0,
            ),
            nonnegative_hourly_cost=True,
        )

    def with_(self, **sections: dict) -> "SMRIESConfig":
        """Copy with changed fields, e.g. ``config.with_(carbon={"price": 0.01}, ccus=False)``."""
        changes = {
            name: replace(getattr(self, name), **value) if isinstance(value, dict) else value
            for name, value in sections.items()
        }
        return replace(self, **changes)

    def scenario(self, *, ccus: bool = True, drp: bool = True, lct: bool = True) -> "SMRIESConfig":
        """Cases of Table 9. Without LCT, carbon is traded at the constant benchmark price."""
        config = self.with_(ccus=ccus)
        if not ccus:  # without the MR, surplus hydrogen has no outlet
            config = config.with_(elz={"p_min": 0.0})
        if not drp:
            config = config.with_(drp={"shift_max": 0.0, "cut_max": 0.0})
        if not lct:
            config = config.with_(carbon={"growth": 0.0})
        return config
