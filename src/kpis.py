"""Business KPIs required by the brief, computed per branch and aggregated."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .accounting import pnl, zero_profit_commission, sd_indifference_commission
from .config import DEFAULT_TARGET_MARGIN
from .optimize import optimise_mix, MixConstraints


def profit_sensitivity_index(state: pd.DataFrame, shock: float = 0.10) -> pd.Series:
    """Net-margin points lost if ALL cost drivers (COGS, OPEX, commission, delivery cost) rise by `shock` (relative).
    Higher = more vulnerable. Normalised by revenue so thin/negative-profit branches stay comparable."""
    s = state.copy()
    for c in ["COGSRate", "OPEXRate", "CommissionRate", "DeliveryCostPerOrder"]:
        s[c] = s[c] * (1 + shock)
    base, stress = pnl(state), pnl(s)
    return (base.TotalNetProfit - stress.TotalNetProfit) / base.TotalRevenue * 100


def channel_mix_efficiency(profit_now: pd.Series, profit_opt: pd.Series) -> pd.Series:
    """0-100: share of the achievable (constrained-optimal) profit the current mix captures; 0 if loss-making."""
    return (profit_now / profit_opt.where(profit_opt > 0)).clip(0, 1).fillna(0) * 100


def branch_kpis(state: pd.DataFrame, predicted: pd.Series, lo: pd.Series, hi: pd.Series,
                cons: MixConstraints = MixConstraints()) -> pd.DataFrame:
    p = pnl(state)
    opt = optimise_mix(state, cons)
    k = pd.DataFrame(index=state.index)
    k["PredictedNetProfit"], k["Band90Low"], k["Band90High"] = predicted, lo, hi
    k["ActualOrEngineProfit"] = p.TotalNetProfit
    k["ProfitSensitivityIndex"] = profit_sensitivity_index(state)
    k["ChannelMixEfficiency"] = channel_mix_efficiency(p.TotalNetProfit, opt.profit_optimised)
    k["BreakEvenCommission"] = zero_profit_commission(state)
    k["CommissionHeadroom"] = k.BreakEvenCommission - state.CommissionRate
    k["SDIndifferenceCommission"] = sd_indifference_commission(state)
    k["OptimisedProfit"] = opt.profit_optimised
    k["OptimisationUplift"] = opt.uplift_usd
    k["OptimisationUpliftPct"] = opt.uplift_usd / p.TotalNetProfit.abs().clip(lower=100) * 100
    k["LossMaking"] = p.TotalNetProfit < 0
    k["AggregatorLossMaking"] = state.CommissionRate > k.BreakEvenCommission
    return k
