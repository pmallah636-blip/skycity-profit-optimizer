"""Cached assets, the filtered `Scope`, and ML helpers shared by every view."""
from __future__ import annotations
from dataclasses import dataclass
import json
import joblib, numpy as np, pandas as pd, streamlit as st
from src.accounting import pnl
from src.config import ARTIFACTS, PROCESSED
from src.data import load, state_frame
from src.features import build_features
from src.models import columns


@dataclass
class Assets:
    df: pd.DataFrame; S: pd.DataFrame; K: pd.DataFrame; bundle: dict; quality: dict


@st.cache_resource(show_spinner="Loading models…")
def get_assets() -> Assets:
    df = load(); S = state_frame(df)
    try:
        bundle = joblib.load(ARTIFACTS / "model_bundle.joblib")
    except Exception:  # pickles are tied to library versions -> rebuild locally (~15 s)
        import train
        with st.spinner("Saved model was built with a different XGBoost/scikit-learn version — retraining locally (~15 s)…"):
            train.stage_final()
        bundle = joblib.load(ARTIFACTS / "model_bundle.joblib")
    K = pd.read_csv(ARTIFACTS / "branch_kpis.csv")
    q = json.loads((PROCESSED / "quality_report.json").read_text())
    return Assets(df, S, K, bundle, q)


@dataclass
class Scope:
    d: pd.DataFrame      # raw+derived rows in scope
    s: pd.DataFrame      # canonical state frame
    k: pd.DataFrame      # per-branch KPIs
    p: pd.DataFrame      # exact P&L
    mask: pd.Series
    single: bool


def make_scope(a: Assets, mask: pd.Series, single: bool) -> Scope:
    s = a.S[mask]
    return Scope(a.df[mask], s, a.K[mask.to_numpy()].reset_index(drop=True), pnl(s), mask, single)


def ml_profit(a: Assets, state: pd.DataFrame) -> np.ndarray:
    cols = columns(a.bundle["tier"])
    return a.bundle["models"]["TotalNetProfit"].predict(build_features(state)[cols])


def band(a: Assets, revenue) -> float:
    """90% conformal half-width: q x revenue per branch; quadrature across branches (independent-error assumption)."""
    w = a.bundle["conformal_q"] * np.asarray(revenue, float)
    return float(np.sqrt((w ** 2).sum())) if len(w) > 1 else float(w[0])


def out_of_domain(a: Assets, state: pd.DataFrame) -> list[str]:
    msgs = []
    for c, (lo, hi) in a.bundle["train_ranges"].items():
        v = state[c]
        if (v < lo * 0.999).mean() > 0.02 or (v > hi * 1.001).mean() > 0.02:
            msgs.append(f"{c} (trained on {lo:.3g}–{hi:.3g})")
    return msgs
