"""Scenario simulation engine: apply what-if changes to restaurant states and re-run the exact P&L."""
from __future__ import annotations
from dataclasses import dataclass, asdict, replace
from typing import Callable
import numpy as np
import pandas as pd
from .accounting import pnl, COST_PER_KM


@dataclass(frozen=True)
class Scenario:
    d_instore: float = 0.0          # percentage points of TOTAL orders
    d_ue: float = 0.0               # percentage points of DELIVERY mix
    d_dd: float = 0.0
    d_sd: float = 0.0
    d_commission: float = 0.0       # percentage points (e.g. -2 => 30% -> 28%)
    delivery_cost_mult: float = 1.0
    d_radius_km: float = 0.0        # self-delivery radius change; cost per order scales with radius
    radius_sd_elasticity: float = 0.0   # % change in SD orders per 1% change in radius (data shows ~0)
    demand_growth_pct: float = 0.0  # per month
    months: int = 1
    agg_incrementality: float = 0.0 # share of newly-won aggregator orders that are truly new demand
    def replace(self, **kw): return replace(self, **kw)


def shift_delivery_mix(base: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Pin channels with a non-zero delta to base+delta; rescale untouched channels proportionally."""
    d = np.asarray(d, float) / 100
    fixed = d != 0
    if not fixed.any():
        return base
    tgt = np.clip(base + d, 0, 1)
    if fixed.all():
        return tgt / np.maximum(tgt.sum(1, keepdims=True), 1e-9)
    out = base.copy()
    fsum = tgt[:, fixed].sum(1)
    out[:, fixed] = tgt[:, fixed] * np.minimum(1, 1 / np.maximum(fsum, 1e-9))[:, None]
    rem = 1 - out[:, fixed].sum(1)
    free = base[:, ~fixed]
    fs = free.sum(1, keepdims=True)
    w = np.where(fs > 1e-9, free / np.maximum(fs, 1e-9), 1 / (~fixed).sum())
    out[:, ~fixed] = w * rem[:, None]
    return out


def apply_scenario(state: pd.DataFrame, sc: Scenario) -> pd.DataFrame:
    s = state.copy()
    T0 = s.MonthlyOrders.to_numpy(float)
    in0 = s.in_share.to_numpy(float)
    mix0 = s[["ue_share", "dd_share", "sd_share"]].to_numpy(float)

    # 1) channel-mix shift at constant demand
    in1 = np.clip(in0 + sc.d_instore / 100, 0.0, 0.95)
    mix1 = shift_delivery_mix(mix0, np.array([sc.d_ue, sc.d_dd, sc.d_sd]))
    cnt0 = np.column_stack([T0 * in0] + [T0 * (1 - in0) * mix0[:, i] for i in range(3)])
    cnt1 = np.column_stack([T0 * in1] + [T0 * (1 - in1) * mix1[:, i] for i in range(3)])

    # 2) incremental demand won through aggregators (rest is cannibalised from other channels)
    if sc.agg_incrementality > 0:
        gain = np.clip(cnt1[:, 1:3] - cnt0[:, 1:3], 0, None)
        cnt1[:, 1:3] += sc.agg_incrementality * gain

    # 3) radius: cost per order scales ~linearly with radius; optional demand response on SD orders
    r0 = s.DeliveryRadiusKM.to_numpy(float)
    r1 = np.clip(r0 + sc.d_radius_km, 1, 40)
    cost = s.DeliveryCostPerOrder.to_numpy(float) * (r1 / r0) * sc.delivery_cost_mult
    cnt1[:, 3] *= 1 + sc.radius_sd_elasticity * (r1 / r0 - 1)

    # 4) organic demand growth over the horizon
    cnt1 *= (1 + sc.demand_growth_pct / 100) ** sc.months

    T1 = cnt1.sum(1)
    s["MonthlyOrders"] = T1
    s["in_share"] = cnt1[:, 0] / T1
    dl = np.maximum(cnt1[:, 1:].sum(1), 1e-9)
    s["ue_share"], s["dd_share"], s["sd_share"] = (cnt1[:, 1] / dl, cnt1[:, 2] / dl, cnt1[:, 3] / dl)
    s["CommissionRate"] = np.clip(s.CommissionRate + sc.d_commission / 100, 0, 0.6)
    s["DeliveryRadiusKM"] = r1
    s["DeliveryCostPerOrder"] = cost
    return s


def simulate(state: pd.DataFrame, sc: Scenario) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (scenario state, scenario P&L)."""
    s1 = apply_scenario(state, sc)
    return s1, pnl(s1)


def total_profit(state: pd.DataFrame, sc: Scenario, predictor: Callable | None = None) -> float:
    s1 = apply_scenario(state, sc)
    return float((predictor(s1) if predictor else pnl(s1).TotalNetProfit).sum())


def sweep(state, param: str, values, base: Scenario = Scenario(), predictor=None) -> pd.DataFrame:
    rows = [{param: v, "profit": total_profit(state, base.replace(**{param: v}), predictor)} for v in values]
    return pd.DataFrame(rows)


def grid(state, p1: str, v1, p2: str, v2, base: Scenario = Scenario(), predictor=None) -> pd.DataFrame:
    z = np.array([[total_profit(state, base.replace(**{p1: a, p2: b}), predictor) for a in v1] for b in v2])
    return pd.DataFrame(z, index=v2, columns=v1)


# ---- Sensitivity (tornado) -----------------------------------------------------------------
def tornado(state: pd.DataFrame, rel: float = 0.10, mix_pts: float = 5.0) -> pd.DataFrame:
    """Profit change for +/- shocks to each driver. Costs/volume: +/-rel relative; mix: +/-mix_pts."""
    base = pnl(state).TotalNetProfit.sum()
    def prof(s): return pnl(s).TotalNetProfit.sum()
    def mult(col, f): s = state.copy(); s[col] = s[col] * f; return prof(s)
    rows = []
    for label, col in [("Commission rate", "CommissionRate"), ("Delivery cost / order", "DeliveryCostPerOrder"),
                       ("COGS rate", "COGSRate"), ("OPEX rate", "OPEXRate"), ("Average order value", "AOV"),
                       ("Monthly orders", "MonthlyOrders")]:
        rows.append((f"{label} (\u00b1{rel:.0%})", mult(col, 1 - rel) - base, mult(col, 1 + rel) - base))
    for label, kw in [("Uber Eats share", "d_ue"), ("DoorDash share", "d_dd"), ("Self-delivery share", "d_sd"),
                      ("In-store share", "d_instore")]:
        rows.append((f"{label} (\u00b1{mix_pts:.0f} pts)",
                     total_profit(state, Scenario(**{kw: -mix_pts})) - base,
                     total_profit(state, Scenario(**{kw: mix_pts})) - base))
    t = pd.DataFrame(rows, columns=["driver", "down", "up"])
    t["span"] = (t.up - t.down).abs()
    return t.sort_values("span", ascending=True).reset_index(drop=True)
