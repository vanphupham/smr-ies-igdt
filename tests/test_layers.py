import numpy as np
import pytest

from smries import AUGMECON2, MTOPSIS, CaseStudies, RiskAverseIGDT, SMRIESConfig

CONFIG = SMRIESConfig.alternative()
SOLVER = {"grid_points": 3, "mip_gap": 5e-3, "time_limit": 20}


@pytest.fixture(scope="module")
def first_layer(data):
    return AUGMECON2(CONFIG, data, **SOLVER).solve()


def test_pareto_front(first_layer):
    f = first_layer.front[["cost", "carbon", "adfppi"]].to_numpy()
    assert len(f) >= 3
    tolerance = 1e-2 * np.abs(f).max(axis=0)
    for row in f:  # nobody is clearly better in every objective
        assert not (f < row - tolerance).all(axis=1).any()
    payoff = first_layer.payoff
    for name in payoff.columns:
        assert payoff[name].idxmin() == name or payoff.loc[name, name] <= payoff[name].min() * 1.01 + 1.0


def test_mtopsis():
    front = [[1, 1, 1], [2, 2, 2], [3, 3, 3]]
    np.testing.assert_allclose(MTOPSIS().scores(front), [1, 0.5, 0])
    assert MTOPSIS((1, 0, 0)).best([[2, 0, 0], [1, 9, 9]]) == 1
    assert MTOPSIS().best([[5, 5, 0]]) == 0


@pytest.fixture(scope="module")
def igdt(data, first_layer):
    return RiskAverseIGDT(CONFIG, data, first_layer.best, time_limit=20)


def test_igdt_respects_limits_and_directions(igdt, data):
    r = igdt.solve(0.1)
    assert (r.schedule.objectives <= r.limits + 1e-3 * r.limits.abs() + 1e-3).all()
    t, a = r.schedule.table, r.alpha
    assert ((a >= -1e-9) & (a <= 1 + 1e-9)).all().all()
    np.testing.assert_allclose(t.electricity_load, data["electricity_load_mw"] * (1 + a.electricity_load), rtol=1e-6)
    np.testing.assert_allclose(t.wt, data["wt_mw"] * (1 - a.wt), atol=1e-4)
    assert (a.pv[data["pv_mw"] == 0] == 0).all()
    counted = sum((data[c] > 0).sum() for c in (
        "electricity_load_mw", "gas_load_m3", "heat_load_mw", "h2_load_kg", "electricity_price",
        "electricity_price", "pv_mw", "wt_mw"))
    assert r.radius == pytest.approx(a.to_numpy().sum() / counted, rel=1e-4)


def test_radius_grows_with_beta(data, first_layer):
    igdt = RiskAverseIGDT(CONFIG, data, first_layer.best, uncertain=("electricity_load", "wt"), mip_gap=1e-3)
    radii = igdt.sweep([0.0, 0.1, 0.2])["Radius"]
    assert radii.is_monotonic_increasing and radii.iloc[-1] > radii.iloc[0]
    with pytest.raises(ValueError):
        igdt.solve(-0.1)


def test_case_studies(data):
    studies = CaseStudies(CONFIG, data, grid_points=2, mip_gap=1e-2, time_limit=20)
    table = studies.carbon_sensitivity("price", [0.01, 0.02])
    assert list(table.index) == [0.01, 0.02] and table.notna().all().all()
    with pytest.raises(ValueError):
        studies.carbon_sensitivity("unknown", [1])
