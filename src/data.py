"""Loading, validation and canonicalisation of the SkyCity dataset."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import DATA_PATH, STATE_COLS

REV = {"InStore": "InStoreRevenue", "UberEats": "UberEatsRevenue",
       "DoorDash": "DoorDashRevenue", "SelfDelivery": "SelfDeliveryRevenue"}
ORD = {"InStore": "InStoreOrders", "UberEats": "UberEatsOrders",
       "DoorDash": "DoorDashOrders", "SelfDelivery": "SelfDeliveryOrders"}
PROFIT = {"InStore": "InStoreNetProfit", "UberEats": "UberEatsNetProfit",
          "DoorDash": "DoorDashNetProfit", "SelfDelivery": "SelfDeliveryNetProfit"}


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def validate(df: pd.DataFrame) -> dict[str, float]:
    """Check the accounting identities the dataset claims to obey. Returns max abs errors."""
    m = 1 - df.COGSRate - df.OPEXRate
    chk = {
        "orders_sum": (sum(df[c] for c in ORD.values()) - df.MonthlyOrders).abs().max(),
        "revenue_eq_orders_x_AOV": max((df[REV[k]] - df[ORD[k]] * df.AOV).abs().max() for k in REV),
        "instore_profit": (df.InStoreNetProfit - df.InStoreRevenue * m).abs().max(),
        "ue_profit": (df.UberEatsNetProfit - df.UberEatsRevenue * (m - df.CommissionRate)).abs().max(),
        "dd_profit": (df.DoorDashNetProfit - df.DoorDashRevenue * (m - df.CommissionRate)).abs().max(),
        "sd_profit": (df.SelfDeliveryNetProfit - (df.SelfDeliveryRevenue * m - df.SD_DeliveryTotalCost)).abs().max(),
        "sd_cost": (df.SD_DeliveryTotalCost - df.SelfDeliveryOrders * df.DeliveryCostPerOrder).abs().max(),
    }
    return {k: float(v) for k, v in chk.items()}


def load(path=DATA_PATH, strict: bool = True) -> pd.DataFrame:
    df = load_raw(path)
    if strict:
        errs = validate(df)
        bad = {k: v for k, v in errs.items() if v > 0.01}  # tolerance: 1 cent (source rounds to 2dp)
        if bad:
            raise ValueError(f"Dataset violates accounting identities: {bad}")
    # --- Realised shares -------------------------------------------------------------
    # The published `InStoreShare` is a *nominal* share (corr 0.995 with, but systematically
    # ~18% above, InStoreOrders/MonthlyOrders: delivery demand is layered on top). Profit is
    # computed from order counts, so the simulator must use realised shares to reconcile exactly.
    deliv = df.UberEatsOrders + df.DoorDashOrders + df.SelfDeliveryOrders
    df["in_share"] = df.InStoreOrders / df.MonthlyOrders
    df["ue_share"] = df.UberEatsOrders / deliv
    df["dd_share"] = df.DoorDashOrders / deliv
    df["sd_share"] = df.SelfDeliveryOrders / deliv
    # --- Targets -------------------------------------------------------------------------
    df["TotalRevenue"] = df[list(REV.values())].sum(axis=1)
    df["TotalNetProfit"] = df[list(PROFIT.values())].sum(axis=1)
    df["NetProfitPerOrder"] = df.TotalNetProfit / df.MonthlyOrders
    df["NetMargin"] = df.TotalNetProfit / df.TotalRevenue
    for k in REV:
        df[f"{k}Margin"] = df[PROFIT[k]] / df[REV[k]]
    return df


def state_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df[STATE_COLS].copy()
