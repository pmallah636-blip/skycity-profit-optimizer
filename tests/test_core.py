import numpy as np, pytest
from src.data import load, state_frame, validate
from src.accounting import pnl, zero_profit_commission
from src.simulate import Scenario, apply_scenario, shift_delivery_mix, total_profit
from src.optimize import optimise_mix, MixConstraints, sd_investment_threshold

@pytest.fixture(scope="module")
def df(): return load()
@pytest.fixture(scope="module")
def s(df): return state_frame(df)

def test_dataset_identities(df):
    assert all(v < 0.01 for v in validate(df).values())

def test_engine_reproduces_source_profits(df, s):
    p = pnl(s)
    for ch in ["InStore", "UberEats", "DoorDash", "SelfDelivery"]:
        assert (p[f"{ch}NetProfit"] - df[f"{ch}NetProfit"]).abs().max() < 0.01
    assert abs(p.TotalNetProfit.sum() - df.TotalNetProfit.sum()) < 1.0

def test_null_scenario_is_identity(s):
    assert total_profit(s, Scenario()) == pytest.approx(pnl(s).TotalNetProfit.sum())

def test_shares_stay_valid(s):
    for sc in [Scenario(d_ue=30), Scenario(d_ue=20, d_dd=20), Scenario(d_sd=-50), Scenario(d_ue=10, d_dd=10, d_sd=10)]:
        x = apply_scenario(s, sc)
        assert np.allclose(x.ue_share + x.dd_share + x.sd_share, 1)
        assert (x[["ue_share", "dd_share", "sd_share", "in_share"]] >= -1e-9).all().all()

def test_pinned_channel_gets_requested_delta():
    base = np.array([[0.5, 0.25, 0.25]])
    out = shift_delivery_mix(base, np.array([10, 0, 0]))
    assert out[0, 0] == pytest.approx(0.6) and out.sum() == pytest.approx(1)
    assert out[0, 1] == pytest.approx(out[0, 2])  # others shrink proportionally

def test_commission_monotonic(s):
    p = [total_profit(s, Scenario(d_commission=c)) for c in (-2, 0, 2)]
    assert p[0] > p[1] > p[2]

def test_commission_effect_is_exact_linear(s):
    ue_dd_rev = (pnl(s).UberEatsRevenue + pnl(s).DoorDashRevenue).sum()
    delta = total_profit(s, Scenario(d_commission=-1)) - total_profit(s, Scenario())
    assert delta == pytest.approx(0.01 * ue_dd_rev, rel=1e-9)

def test_demand_growth_scales_profit(s):
    assert total_profit(s, Scenario(demand_growth_pct=10)) == pytest.approx(1.1 * total_profit(s, Scenario()))

def test_optimiser_never_worse_and_respects_constraints(s):
    sub = s.iloc[:150]; c = MixConstraints()
    o = optimise_mix(sub, c)
    assert (o.uplift_usd >= -1e-6).all()
    assert (o.opt_agg_order_share >= c.agg_floor_ratio * o.cur_agg_order_share - 1e-6).all()
    assert (o.opt_in_share - sub.in_share).abs().max() < 1e-6   # in-store fixed by default

def test_sd_threshold_positive_when_sd_cheaper(s):
    t = sd_investment_threshold(s)
    assert (t.saving_per_order > 0).all()   # in this dataset delivery cost/order << AOV x commission

def test_zero_profit_commission_zeroes_aggregator_profit(s):
    x = s.copy(); x["CommissionRate"] = zero_profit_commission(s)
    assert pnl(x).UberEatsNetProfit.abs().max() < 1e-6
