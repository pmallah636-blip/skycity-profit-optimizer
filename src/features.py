"""Feature engineering. Three nested feature tiers allow an honest ablation:

raw         decision variables + context only
engineered  + spec-required ratios / interactions / growth-adjusted demand
structural  + dollar cost components (domain knowledge: revenue x contribution, commission $, logistics $)
"""
from __future__ import annotations
import pandas as pd
from .config import CATEGORICAL

RAW_NUM = ["GrowthFactor", "AOV", "MonthlyOrders", "in_share", "ue_share", "dd_share", "sd_share",
           "COGSRate", "OPEXRate", "CommissionRate", "DeliveryRadiusKM", "DeliveryCostPerOrder"]
ENG_NUM = ["gross_revenue", "cost_to_revenue", "contribution_margin", "rev_ratio_instore", "rev_ratio_ue",
           "rev_ratio_dd", "rev_ratio_sd", "comm_x_ue_share", "comm_burden", "delcost_x_sd_share",
           "delcost_to_aov", "growth_adj_orders", "agg_unit_margin", "sd_unit_margin"]
STRUCT_NUM = ["contribution_dollars", "commission_dollars", "sd_logistics_dollars"]

FEATURE_SETS = {
    "raw": RAW_NUM,
    "engineered": RAW_NUM + ENG_NUM,
    "structural": RAW_NUM + ENG_NUM + STRUCT_NUM,
}


def build_features(s: pd.DataFrame) -> pd.DataFrame:
    f = s[CATEGORICAL + RAW_NUM].copy()
    deliv = 1 - s.in_share
    f["gross_revenue"] = s.MonthlyOrders * s.AOV
    f["cost_to_revenue"] = s.COGSRate + s.OPEXRate
    f["contribution_margin"] = 1 - f.cost_to_revenue
    # Revenue ratios (== order ratios because AOV is identical across channels in this data)
    f["rev_ratio_instore"] = s.in_share
    f["rev_ratio_ue"] = deliv * s.ue_share
    f["rev_ratio_dd"] = deliv * s.dd_share
    f["rev_ratio_sd"] = deliv * s.sd_share
    # Spec interaction terms
    f["comm_x_ue_share"] = s.CommissionRate * s.ue_share
    f["delcost_x_sd_share"] = s.DeliveryCostPerOrder * s.sd_share
    f["comm_burden"] = s.CommissionRate * (f.rev_ratio_ue + f.rev_ratio_dd)   # commission as % of total revenue
    f["delcost_to_aov"] = s.DeliveryCostPerOrder / s.AOV
    f["growth_adj_orders"] = s.MonthlyOrders * s.GrowthFactor                 # next-month demand
    f["agg_unit_margin"] = f.contribution_margin - s.CommissionRate
    f["sd_unit_margin"] = f.contribution_margin - f.delcost_to_aov
    # Structural dollar components
    f["contribution_dollars"] = f.gross_revenue * f.contribution_margin
    f["commission_dollars"] = f.gross_revenue * f.comm_burden
    f["sd_logistics_dollars"] = s.MonthlyOrders * f.rev_ratio_sd * s.DeliveryCostPerOrder
    return f


def columns_for(tier: str) -> tuple[list[str], list[str]]:
    return CATEGORICAL, FEATURE_SETS[tier]
