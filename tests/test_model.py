import gurobipy as gp
import numpy as np
import pytest

from smries import FIXED_12_6_3_3, SCHEMA, ForecastData, SchedulingModel, SMRIESConfig, SMRModel, carbon_trading_cost
from smries.config import SMRConfig

SETTINGS = {"paper": SMRIESConfig.paper_tables(), "run": SMRIESConfig.alternative()}


@pytest.fixture(scope="module", params=SETTINGS)
def solved(request, data):
    config = SETTINGS[request.param]
    return config, SchedulingModel(config, data, mip_gap=1e-3).minimize("cost")


def test_energy_balances(solved, data):
    _, s = solved
    t = s.table
    e = t.P_buy + t.P_SMR + t.P_PV + t.P_WT + t.BSS_discharge + t.P_CHP
    np.testing.assert_allclose(e, t.load_e_drp + t.P_sell + t.P_ELZ + t.BSS_charge + t.P_CC + t.P_MR, atol=1e-4)
    np.testing.assert_allclose(t.G_buy + t.G_MR + t.GSS_discharge, t.load_g_drp + t.G_CHP + t.GSS_charge, atol=1e-4)
    np.testing.assert_allclose(t.T_CHP + t.T_ELZ + t.TSS_discharge, t.load_t_drp + t.TSS_charge, atol=1e-4)
    np.testing.assert_allclose(t.H_ELZ + t.HSS_discharge, data["h2_load_kg"] + t.HSS_charge + t.H_MR, atol=1e-3)


def test_chp_stays_in_feasible_region(solved):
    config, s = solved
    c, p, q = config.chp, s.table.P_CHP.to_numpy(), s.table.T_CHP.to_numpy()
    on = p > 1e-3
    lower = np.interp(q, [0, c.c[1], c.b[1]], [c.d[0], c.c[0], c.b[0]])
    upper = np.interp(q, [0, c.b[1]], [c.a[0], c.b[0]])
    assert (p[on] >= lower[on] - 1e-3).all() and (p[on] <= upper[on] + 1e-3).all()


def test_storage_and_demand_response(solved):
    config, s = solved
    t = s.table
    for name in ("BSS", "TSS", "GSS", "HSS", "CSS"):
        c = getattr(config, name.lower())
        assert t[f"{name}_soe"].between(c.soe_min - 1e-6, c.soe_max + 1e-6).all()
        assert t[f"{name}_soe"].iloc[-1] == pytest.approx(c.soe_max)
        assert np.minimum(t[f"{name}_charge"], t[f"{name}_discharge"]).max() < 1e-3
    for c in "egt":
        assert t[f"drp_up_{c}"].sum() == pytest.approx(t[f"drp_down_{c}"].sum(), abs=1e-3)
    assert t.satisfaction.min() >= config.drp.satisfaction_min - 1e-6


def test_smr_follows_gears(solved):
    p = solved[1].table.P_SMR.to_numpy()
    assert set(p.round(3)) <= {130.0, 220.0, 310.0, 400.0}
    assert np.abs(np.diff(p)).max() <= 90 + 1e-3
    assert (np.diff((p > 399).astype(int)) != 0).sum() <= 2


@pytest.mark.parametrize("p_min,gears", [(130.0, 3), (120.0, 1), (200.0, 2)])
def test_smr_ramp_shape(p_min, gears):
    model = gp.Model(env=gp.Env(params={"OutputFlag": 0}))
    smr = SMRModel(model, SMRConfig(p_min=p_min, gears=gears), 24)
    weight = np.ones(24)
    weight[8:16] = 5.0
    weight[[0, 23]] = -10.0
    model.setObjective(weight @ smr.power)
    model.optimize()
    p = smr.power.X
    step = (400.0 - p_min) / gears
    moves = np.diff(p)[np.abs(np.diff(p)) > 1e-3]
    assert p.min() == pytest.approx(p_min)
    np.testing.assert_allclose(np.abs(moves), step)
    np.testing.assert_allclose(moves, [-step] * gears + [step] * gears)
    assert (p < p_min + 1e-3).sum() >= 4


def test_fixed_and_full_modes(data):
    for smr, expected in (({"mode": "full"}, [400.0] * 24), ({"mode": "fixed", "schedule": FIXED_12_6_3_3}, FIXED_12_6_3_3)):
        s = SchedulingModel(SMRIESConfig.alternative().with_(smr=smr), data, mip_gap=1e-2).minimize("cost")
        np.testing.assert_allclose(s.table.P_SMR, expected)


def test_carbon_cost_is_continuous_and_increasing():
    x = np.linspace(-2000, 2000, 4001)
    y = np.array([carbon_trading_cost(v, 1e-3, 500, 0.3) for v in x])
    assert (np.diff(y) > 0).all() and np.diff(y).max() < 2e-3 + 1e-12
    assert carbon_trading_cost(500, 1e-3, 500, 0.3) == pytest.approx(0.5)
    assert carbon_trading_cost(1000, 1e-3, 500, 0.3) == pytest.approx(0.5 * 2.3)


def test_scenarios(data):
    paper = SMRIESConfig.paper_tables()  # the thermal storage must discharge when there is no DRP
    config = SMRIESConfig.alternative().with_(tss=paper.tss, grid={"gas_max": paper.grid.gas_max})
    config = config.scenario(ccus=False, drp=False, lct=False)
    s = SchedulingModel(config, data, mip_gap=1e-2).minimize("cost")
    assert s.summary["CO2 used by MR (kg)"] == 0 and s.summary["CO2 captured (kg)"] == 0
    assert s.summary["DRP incentive ($)"] == pytest.approx(0) and s.objectives["adfppi"] == pytest.approx(0)
    assert s.summary["Carbon trading cost ($)"] == pytest.approx(config.carbon.price * s.objectives["carbon"])


def test_input_validation(data):
    with pytest.raises(ValueError, match="missing columns"):
        ForecastData(data.frame.drop(columns="pmv"))
    with pytest.raises(ValueError, match="negative"):
        ForecastData(data.frame.assign(pv_mw=-1.0))
    with pytest.raises(FileNotFoundError, match="data_requirements"):
        ForecastData.from_csv("does_not_exist.csv")


def test_smr_output_is_optimised_not_input(data):
    """The SMR schedule is a result: it is absent from the inputs and beats the fixed schedule."""
    assert not any("smr" in column.lower() for column in SCHEMA)
    for config in SETTINGS.values():
        assert config.smr.mode == "flexible" and config.smr.schedule is None
        free = SchedulingModel(config, data, mip_gap=1e-3).minimize("cost").objectives["cost"]
        fixed = config.with_(smr={"mode": "fixed", "schedule": FIXED_12_6_3_3})
        assert free <= SchedulingModel(fixed, data, mip_gap=1e-3).minimize("cost").objectives["cost"] * 1.001
