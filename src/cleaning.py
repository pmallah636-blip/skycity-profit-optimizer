"""Data-cleaning stage: raw CSV -> validated, flagged, analysis-ready CSV + quality report.

Policy (documented in the report): nothing is silently dropped. Rows are *flagged*, not deleted, because the
unusual margins here are economically real (e.g. full-service branches with thin contribution margins), not errors.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .config import RAW_PATH, PROCESSED
from .data import load_raw, validate

# Ranges documented in the project brief (inclusive)
SPEC_RANGES = {
    "GrowthFactor": (0.99, 1.05), "AOV": (29.79, 47.23), "COGSRate": (0.20, 0.40), "OPEXRate": (0.20, 0.55),
    "DeliveryRadiusKM": (3, 18), "DeliveryCostPerOrder": (0.89, 5.31),
}
CAT = ["CuisineType", "Segment", "Subregion", "RestaurantName"]

DICTIONARY = [
    ("RestaurantID", "Branch identifier", "raw"), ("RestaurantName", "Brand name (several branches per brand)", "raw"),
    ("CuisineType", "Cuisine category", "raw"), ("Segment", "Business model (Cafe, QSR, Full-service, Ghost kitchen)", "raw"),
    ("Subregion", "Auckland subregion", "raw"), ("GrowthFactor", "Month-over-month demand multiplier", "raw"),
    ("AOV", "Average order value ($)", "raw"), ("MonthlyOrders", "Orders across all channels", "raw"),
    ("InStoreShare", "NOMINAL in-store share published in source (not the realised share)", "raw"),
    ("UE_share / DD_share / SD_share", "Share of DELIVERY orders per channel (rounded in source)", "raw"),
    ("in_share", "Realised in-store share of all orders = InStoreOrders / MonthlyOrders", "derived"),
    ("ue_share / dd_share / sd_share", "Realised delivery-mix shares from order counts", "derived"),
    ("TotalRevenue", "Sum of the four channel revenues", "derived"), ("TotalNetProfit", "Sum of the four channel net profits", "derived"),
    ("NetProfitPerOrder", "TotalNetProfit / MonthlyOrders", "derived"), ("NetMargin", "TotalNetProfit / TotalRevenue", "derived"),
    ("<Channel>Margin", "Channel net profit / channel revenue", "derived"),
    ("ProfitStatus", "Profitable / Break-even (|margin|<1%) / Loss-making", "derived"),
    ("MarginOutlier", "NetMargin outside 1.5 x IQR fences (flag only)", "derived"),
    ("MarginExtreme", "NetMargin outside 3 x IQR fences (flag only)", "derived"),
    ("AggregatorLossMaking", "CommissionRate > 1 - COGSRate - OPEXRate (aggregator orders lose money)", "derived"),
]


def _fences(x: pd.Series, k: float) -> tuple[float, float]:
    q1, q3 = x.quantile([.25, .75]); i = q3 - q1
    return q1 - k * i, q3 + k * i


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    from .data import load  # realised shares + targets
    rep: dict = {"rows_raw": int(len(raw)), "columns_raw": int(raw.shape[1])}
    df = raw.copy()
    for c in CAT:
        df[c] = df[c].astype(str).str.strip()
    rep["missing_cells"] = int(df.isna().sum().sum())
    rep["duplicate_rows"] = int(df.duplicated().sum())
    rep["duplicate_ids"] = int(df.RestaurantID.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    rep["range_checks"] = {c: {"min": float(df[c].min()), "max": float(df[c].max()), "spec": list(r),
                               "pass": bool(df[c].min() >= r[0] - 1e-9 and df[c].max() <= r[1] + 1e-9)}
                           for c, r in SPEC_RANGES.items()}
    rep["commission_range"] = [float(df.CommissionRate.min()), float(df.CommissionRate.max())]
    rep["identity_max_abs_error"] = validate(df)
    rep["identities_pass"] = bool(all(v < 0.01 for v in rep["identity_max_abs_error"].values()))
    # enrich (realised shares, targets) via the same code path the models use
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f: df.to_csv(f.name, index=False); p = f.name
    df = load(p); os.unlink(p)
    rep["inconsistent_nominal_instore_share"] = {
        "mean_nominal": float(df.InStoreShare.mean()), "mean_realised": float(df.in_share.mean()),
        "note": "Published InStoreShare overstates the realised order share; models use realised shares."}
    lo15, hi15 = _fences(df.NetMargin, 1.5); lo3, hi3 = _fences(df.NetMargin, 3.0)
    df["MarginOutlier"] = (df.NetMargin < lo15) | (df.NetMargin > hi15)
    df["MarginExtreme"] = (df.NetMargin < lo3) | (df.NetMargin > hi3)
    df["ProfitStatus"] = np.select([df.NetMargin < -0.01, df.NetMargin > 0.01], ["Loss-making", "Profitable"], "Break-even")
    df["AggregatorLossMaking"] = df.CommissionRate > (1 - df.COGSRate - df.OPEXRate)
    rep["outliers"] = {"margin_iqr_1.5": int(df.MarginOutlier.sum()), "margin_iqr_3.0": int(df.MarginExtreme.sum()),
                       "fences_1.5": [float(lo15), float(hi15)], "fences_3.0": [float(lo3), float(hi3)],
                       "policy": "Flagged, not removed: they are real economics (thin-margin full-service branches), not data errors."}
    rep["profit_status"] = df.ProfitStatus.value_counts().to_dict()
    rep["rows_clean"], rep["columns_clean"] = int(len(df)), int(df.shape[1])
    rep["categories"] = {c: int(df[c].nunique()) for c in CAT}
    return df, rep


def run() -> tuple[pd.DataFrame, dict]:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df, rep = clean(load_raw(RAW_PATH))
    df.to_csv(PROCESSED / "skycity_clean.csv", index=False)
    (PROCESSED / "quality_report.json").write_text(json.dumps(rep, indent=2, default=float))
    pd.DataFrame(DICTIONARY, columns=["field", "description", "origin"]).to_csv(PROCESSED / "data_dictionary.csv", index=False)
    return df, rep


if __name__ == "__main__":
    d, r = run(); print(json.dumps({k: r[k] for k in ["rows_clean", "missing_cells", "duplicate_rows", "outliers", "profit_status", "identities_pass"]}, indent=2))
