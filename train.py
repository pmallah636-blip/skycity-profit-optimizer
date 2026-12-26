"""Training pipeline, run in stages so each stays well under typical job time limits.

    python train.py ablation   # models x feature tiers on total profit
    python train.py targets    # all targets x models (engineered features)
    python train.py final      # fit deployables, conformal bands, KPIs, sensitivity table
    python train.py all
"""
import json, sys, joblib
import numpy as np, pandas as pd
from src.config import ARTIFACTS, TARGETS, CONFORMAL_COVERAGE
from src.data import load, state_frame, validate
from src.features import build_features
from src.models import (MODEL_FACTORIES, columns, conformal_quantile, evaluate, group_split, make_pipeline,
                        metrics, oof_predictions)
from src.accounting import pnl
from src.simulate import Scenario, apply_scenario
from src.kpis import branch_kpis

PRIMARY_TIER = "engineered"
ARTIFACTS.mkdir(exist_ok=True, parents=True)


def prep():
    df = load(); s = state_frame(df); return df, s, build_features(s), df.RestaurantName


def stage_ablation():
    df, s, X, g = prep(); rows = []
    for tier in ["raw", "engineered", "structural"]:
        for n in MODEL_FACTORIES:
            r, _ = evaluate(n, tier, X, df.TotalNetProfit, g); rows.append(r)
    pd.DataFrame(rows).to_csv(ARTIFACTS / "ablation.csv", index=False)


def stage_targets():
    df, s, X, g = prep(); rows, preds = [], {}
    te = group_split(g)[1]
    for t in TARGETS:
        for n in MODEL_FACTORIES:
            r, p = evaluate(n, PRIMARY_TIER, X, df[t], g); r["target"] = t; rows.append(r)
            preds[(t, n)] = p
    comp = pd.DataFrame(rows); comp.to_csv(ARTIFACTS / "model_comparison.csv", index=False)
    # derived channel-margin accuracy on the holdout (profit / revenue)
    mrows = []
    for ch in ["InStore", "UberEats", "DoorDash", "SelfDelivery"]:
        for n in MODEL_FACTORIES:
            rev = df[f"{ch}Revenue"].iloc[te].to_numpy()
            m = metrics(df[f"{ch}NetProfit"].iloc[te] / rev, preds[(f"{ch}NetProfit", n)] / rev)
            mrows.append({"channel": ch, "model": n, **m})
    pd.DataFrame(mrows).to_csv(ARTIFACTS / "channel_margin_metrics.csv", index=False)
    pd.DataFrame({"idx": te, "actual": df.TotalNetProfit.iloc[te].to_numpy(),
                  **{n: preds[("TotalNetProfit", n)] for n in MODEL_FACTORIES}}).to_csv(ARTIFACTS / "holdout_preds.csv", index=False)


def stage_final():
    df, s, X, g = prep()
    comp = pd.read_csv(ARTIFACTS / "model_comparison.csv")
    best = comp.sort_values("cv_R2_mean", ascending=False).groupby("target").first()["model"].to_dict()
    bundle = {"tier": PRIMARY_TIER, "models": {}, "best": best, "train_ranges": {}}
    for t in TARGETS:
        bundle["models"][t] = make_pipeline(best[t], PRIMARY_TIER).fit(X[columns(PRIMARY_TIER)], df[t])
    for c in ["CommissionRate", "DeliveryCostPerOrder", "DeliveryRadiusKM", "in_share", "ue_share", "dd_share",
              "sd_share", "MonthlyOrders", "AOV", "COGSRate", "OPEXRate"]:
        bundle["train_ranges"][c] = (float(s[c].min()), float(s[c].max()))
    # Conformal confidence bands from out-of-fold predictions, normalised by gross revenue
    best_total = best["TotalNetProfit"]
    oof = oof_predictions(best_total, PRIMARY_TIER, X, df.TotalNetProfit, g)
    q = conformal_quantile(df.TotalNetProfit, oof, df.TotalRevenue, CONFORMAL_COVERAGE)
    bundle["conformal_q"] = q
    covered = (np.abs(df.TotalNetProfit - oof) <= q * df.TotalRevenue).mean()
    joblib.dump(bundle, ARTIFACTS / "model_bundle.joblib")

    # KPIs per branch: OOF prediction is the honest "predicted" value for historical branches
    lo, hi = oof - q * df.TotalRevenue, oof + q * df.TotalRevenue
    k = branch_kpis(s, pd.Series(oof, index=df.index), lo, hi)
    k.insert(0, "RestaurantID", df.RestaurantID); k.to_csv(ARTIFACTS / "branch_kpis.csv", index=False)

    # Feature importance (primary model, native importances aggregated back from one-hot)
    pipe = bundle["models"]["TotalNetProfit"]; m = pipe.named_steps["model"]
    if hasattr(m, "feature_importances_"):
        names = pipe.named_steps["pre"].get_feature_names_out()
        imp = pd.Series(m.feature_importances_, index=[n.split("__", 1)[1] for n in names])
        for c in ["CuisineType", "Segment", "Subregion"]:
            mask = imp.index.str.startswith(c + "_"); total = imp[mask].sum(); imp = imp[~mask]; imp[c] = total
        imp.sort_values(ascending=False).to_csv(ARTIFACTS / "feature_importance.csv", header=["importance"])

    # Scenario robustness: does the ML surrogate reproduce the *change* in profit under what-ifs? (holdout rows only)
    tr, te = group_split(g)
    pipe_tr = make_pipeline(best_total, PRIMARY_TIER).fit(X[columns(PRIMARY_TIER)].iloc[tr], df.TotalNetProfit.iloc[tr])
    pred = lambda st: pipe_tr.predict(build_features(st)[columns(PRIMARY_TIER)])
    st = s.iloc[te]; base_ml, base_eng = pred(st).sum(), pnl(st).TotalNetProfit.sum()
    sc = {"Commission -2 pts": Scenario(d_commission=-2), "Commission +2 pts": Scenario(d_commission=2),
          "Uber Eats share +10 pts": Scenario(d_ue=10), "Uber Eats share -10 pts": Scenario(d_ue=-10),
          "Self-delivery share +10 pts": Scenario(d_sd=10), "Delivery cost +20%": Scenario(delivery_cost_mult=1.2),
          "Radius +3 km": Scenario(d_radius_km=3), "Demand +5%": Scenario(demand_growth_pct=5),
          "In-store share +5 pts": Scenario(d_instore=5)}
    rows = []
    for name, sc_ in sc.items():
        s1 = apply_scenario(st, sc_)
        e = pnl(s1).TotalNetProfit.sum() - base_eng; mlv = pred(s1).sum() - base_ml
        rows.append({"scenario": name, "engine_delta": e, "ml_delta": mlv, "abs_error": abs(mlv - e),
                     "error_pct": abs(mlv - e) / abs(e) * 100 if e else np.nan})
    sens = pd.DataFrame(rows); sens.to_csv(ARTIFACTS / "scenario_robustness.csv", index=False)
    summary = {"best_models": best, "conformal_q": q, "oof_band_coverage": float(covered),
               "validation_max_abs_errors": validate(df),
               "robustness_median_error_pct": float(sens.error_pct.median())}
    (ARTIFACTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("ablation", stage_ablation), ("targets", stage_targets), ("final", stage_final)]:
        if st in (name, "all"): fn()
