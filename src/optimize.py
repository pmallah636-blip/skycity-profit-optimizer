"""Prescriptive layer: profit-maximising channel mix (LP), safe commission ranges, SD investment thresholds."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from .accounting import pnl, unit_margins, target_margin_commission, zero_profit_commission


@dataclass(frozen=True)
class MixConstraints:
    max_shift: float = 0.15          # max change in any channel's share of total orders
    instore_flex: float = 0.0        # in-store demand is customer-driven: fixed by default
    agg_floor_ratio: float = 0.50    # keep >= this fraction of today's aggregator volume (reach/discovery)
    sd_growth_cap: float = 0.75      # self-delivery volume can grow at most +75% (fleet capacity)


def optimise_mix(state: pd.DataFrame, c: MixConstraints = MixConstraints()) -> pd.DataFrame:
    """Per-branch LP: maximise sum(share_i * unit_margin_i) s.t. shares sum to 1 and box/floor constraints.
    Total demand is held constant (conservative: no volume upside is assumed)."""
    m = unit_margins(state)[["InStore", "UberEats", "DoorDash", "SelfDelivery"]].to_numpy()
    d = 1 - state.in_share.to_numpy()
    cur = np.column_stack([state.in_share, d * state.ue_share, d * state.dd_share, d * state.sd_share])
    res = np.empty_like(cur)
    for i in range(len(state)):
        lo = np.maximum(0, cur[i] - c.max_shift); hi = np.minimum(1, cur[i] + c.max_shift)
        lo[0], hi[0] = max(0, cur[i, 0] - c.instore_flex), min(1, cur[i, 0] + c.instore_flex)
        hi[3] = min(hi[3], cur[i, 3] * (1 + c.sd_growth_cap))
        A_ub = [[0, -1, -1, 0]]; b_ub = [-c.agg_floor_ratio * (cur[i, 1] + cur[i, 2])]
        lo[1:3] = np.minimum(lo[1:3], hi[1:3])
        r = linprog(-m[i], A_ub=A_ub, b_ub=b_ub, A_eq=[[1, 1, 1, 1]], b_eq=[1],
                    bounds=list(zip(lo, hi)), method="highs")
        res[i] = r.x if r.success else cur[i]
    opt = state.copy()
    opt["in_share"] = res[:, 0]
    dl = np.maximum(res[:, 1:].sum(1), 1e-9)
    opt["ue_share"], opt["dd_share"], opt["sd_share"] = res[:, 1] / dl, res[:, 2] / dl, res[:, 3] / dl
    out = pd.DataFrame(index=state.index)
    out["profit_current"] = pnl(state).TotalNetProfit
    out["profit_optimised"] = pnl(opt).TotalNetProfit
    out["uplift_usd"] = out.profit_optimised - out.profit_current
    out["opt_in_share"], out["opt_ue_share"], out["opt_dd_share"], out["opt_sd_share"] = (
        opt.in_share, opt.ue_share, opt.dd_share, opt.sd_share)
    out["opt_agg_order_share"] = res[:, 1] + res[:, 2]
    out["cur_agg_order_share"] = cur[:, 1] + cur[:, 2]
    out["opt_sd_order_share"], out["cur_sd_order_share"] = res[:, 3], cur[:, 3]
    return out


def portfolio_uplift_pct(opt: pd.DataFrame) -> float:
    """Gain vs current strategy, as % of |current portfolio profit| (denominator abs: portfolio can be thin)."""
    return float(opt.uplift_usd.sum() / abs(opt.profit_current.sum()) * 100)


def commission_safe_ranges(df_state: pd.DataFrame, group: str = "Segment", target: float = 0.05) -> pd.DataFrame:
    """Per group: commission ceilings. `safe_cap` is the commission at which 75% of branches still clear `target`."""
    t = df_state.assign(zero=zero_profit_commission(df_state),
                        tgt=target_margin_commission(df_state, target))
    g = t.groupby(group)
    return pd.DataFrame({
        "branches": g.size(),
        "current_avg_commission": g.CommissionRate.mean(),
        "zero_profit_median": g.zero.median(),
        "safe_cap_75pct_clear_target": g.tgt.quantile(0.25),
        "share_loss_making_on_aggregators": g.apply(lambda x: (x.CommissionRate > x.zero).mean(), include_groups=False),
    }).round(4)


def commission_profitability_curve(state: pd.DataFrame, grid=np.arange(0.10, 0.401, 0.01)) -> pd.DataFrame:
    zp = zero_profit_commission(state)
    return pd.DataFrame({"commission": grid, "share_branches_aggregator_profitable": [(zp > g).mean() for g in grid]})


def sd_investment_threshold(state: pd.DataFrame, shift_pts_of_delivery: float = 10.0) -> pd.DataFrame:
    """If `shift_pts` of the delivery mix moves from aggregators to self-delivery, the monthly saving is the most
    a branch can justify spending on fleet/fixed logistics (drivers, insurance, software) before it loses money."""
    delivery_orders = state.MonthlyOrders * (1 - state.in_share)
    shifted = delivery_orders * shift_pts_of_delivery / 100
    saving_per_order = state.CommissionRate * state.AOV - state.DeliveryCostPerOrder
    return pd.DataFrame({
        "shifted_orders": shifted,
        "saving_per_order": saving_per_order,
        "max_monthly_fixed_investment": shifted * saving_per_order,
    }, index=state.index)
