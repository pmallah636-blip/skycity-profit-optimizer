"""Exact P&L engine.

The dataset's profits are deterministic functions of orders, AOV, cost rates, commission and
delivery cost (validated to < $0.005). This module is the *ground truth* the ML models are
benchmarked against, and the engine the optimiser and scenario simulator run on. ML is used
where it adds value (smooth surrogate, uncertainty bands, learning un-modelled structure),
not to re-learn arithmetic we already know.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# Delivery cost per order ~= K * radius (fitted on data: ratio in [0.295, 0.2967] for all rows)
COST_PER_KM = 0.2958


def pnl(s: pd.DataFrame) -> pd.DataFrame:
    """Per-channel orders, revenue, profit and totals for a canonical state frame."""
    out = pd.DataFrame(index=s.index)
    contrib = 1 - s.COGSRate - s.OPEXRate           # contribution margin before channel costs
    o_in = s.MonthlyOrders * s.in_share
    o_del = s.MonthlyOrders - o_in
    o = {"InStore": o_in, "UberEats": o_del * s.ue_share,
         "DoorDash": o_del * s.dd_share, "SelfDelivery": o_del * s.sd_share}
    for k, v in o.items():
        out[f"{k}Orders"] = v
        out[f"{k}Revenue"] = v * s.AOV
    out["InStoreNetProfit"] = out.InStoreRevenue * contrib
    out["UberEatsNetProfit"] = out.UberEatsRevenue * (contrib - s.CommissionRate)
    out["DoorDashNetProfit"] = out.DoorDashRevenue * (contrib - s.CommissionRate)
    out["SD_DeliveryTotalCost"] = out.SelfDeliveryOrders * s.DeliveryCostPerOrder
    out["SelfDeliveryNetProfit"] = out.SelfDeliveryRevenue * contrib - out.SD_DeliveryTotalCost
    out["TotalRevenue"] = sum(out[f"{k}Revenue"] for k in o)
    out["TotalOrders"] = sum(out[f"{k}Orders"] for k in o)
    out["TotalNetProfit"] = sum(out[f"{k}NetProfit"] for k in o)
    out["NetProfitPerOrder"] = out.TotalNetProfit / out.TotalOrders
    for k in o:
        out[f"{k}Margin"] = out[f"{k}NetProfit"] / out[f"{k}Revenue"].replace(0, np.nan)
    return out


def unit_margins(s: pd.DataFrame) -> pd.DataFrame:
    """Net profit per *order* by channel (what the optimiser maximises)."""
    contrib = (1 - s.COGSRate - s.OPEXRate) * s.AOV
    return pd.DataFrame({
        "InStore": contrib,
        "UberEats": contrib - s.CommissionRate * s.AOV,
        "DoorDash": contrib - s.CommissionRate * s.AOV,
        "SelfDelivery": contrib - s.DeliveryCostPerOrder,
    }, index=s.index)


# ---- Break-even benchmarks --------------------------------------------------------------
def zero_profit_commission(s: pd.DataFrame) -> pd.Series:
    """Commission at which an aggregator order earns exactly $0 (negotiation floor)."""
    return 1 - s.COGSRate - s.OPEXRate


def target_margin_commission(s: pd.DataFrame, target: float) -> pd.Series:
    """Highest commission that still leaves `target` net margin on aggregator orders."""
    return 1 - s.COGSRate - s.OPEXRate - target


def sd_indifference_commission(s: pd.DataFrame) -> pd.Series:
    """Commission above which self-delivery beats aggregators per order (= delivery cost / AOV)."""
    return s.DeliveryCostPerOrder / s.AOV


def sd_breakeven_cost(s: pd.DataFrame) -> pd.Series:
    """Max delivery cost/order at which self-delivery still beats an aggregator order."""
    return s.CommissionRate * s.AOV


def sd_breakeven_radius(s: pd.DataFrame) -> pd.Series:
    return sd_breakeven_cost(s) / COST_PER_KM
