from __future__ import annotations
import pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from src.config import ARTIFACTS, TARGETS
from ..components import card, kpi_row
from ..state import Assets, Scope
from ..theme import P, money, style


def render(a: Assets, sc: Scope) -> None:
    mc = pd.read_csv(ARTIFACTS / "model_comparison.csv"); ab = pd.read_csv(ARTIFACTS / "ablation.csv")
    rob = pd.read_csv(ARTIFACTS / "scenario_robustness.csv"); hp = pd.read_csv(ARTIFACTS / "holdout_preds.csv")
    mc["target"] = mc.target.str.replace("NetProfit", "").str.replace("PerOrder", "/order").replace({"Total": "Total profit"})
    tot = mc[mc.target == "Total profit"].set_index("model"); best = a.bundle["best"]["TotalNetProfit"]; b = tot.loc[best]
    kpi_row([dict(label="Deployed model", value=best, sub="best CV R² on every target", icon="🏆", c1="rgba(25,211,176,.28)", c2=P["teal"]),
             dict(label="Holdout R²", value=f"{b.test_R2:.4f}", sub="unseen restaurant brands", icon="🎯", c1="rgba(46,229,157,.26)", c2=P["green"]),
             dict(label="Holdout RMSE / MAE", value=f"{money(b.test_RMSE)} / {money(b.test_MAE)}", sub="monthly profit per branch", icon="📏", c1="rgba(78,161,255,.28)", c2=P["blue"]),
             dict(label="90% band half-width", value=f"± {a.bundle['conformal_q']:.2%}", sub="of branch revenue (conformal)", icon="🛡️", c1="rgba(155,123,255,.28)", c2=P["purple"])])
    st.write("")
    c1, c2 = st.columns(2)
    with c1, card("Model comparison — holdout R²", "All six targets × four models (engineered features)"):
        f = px.bar(mc, x="target", y="test_R2", color="model", barmode="group", color_discrete_sequence=[P["muted"], P["blue"], P["amber"], P["teal"]])
        f.update_yaxes(range=[max(0, mc.test_R2.min() - .02), 1.001]); f.update_xaxes(tickangle=-20, title=""); st.plotly_chart(style(f, 340, legend=True), width="stretch")
    with c2, card("Feature-tier ablation", "Total profit: what engineered features buy you"):
        f = px.bar(ab, x="features", y="test_R2", color="model", barmode="group", category_orders={"features": ["raw", "engineered", "structural"]}, color_discrete_sequence=[P["muted"], P["blue"], P["amber"], P["teal"]])
        f.update_yaxes(range=[max(0, ab.test_R2.min() - .01), 1.001]); st.plotly_chart(style(f, 340, legend=True), width="stretch")
        st.caption("Linear regression on `structural` features scores R² = 1.000: profit is an accounting identity here — not a bug.")
    c3, c4, c5 = st.columns(3)
    with c3, card("Holdout: predicted vs actual", best):
        f = go.Figure(); f.add_trace(go.Scatter(x=hp.actual, y=hp[best], mode="markers", marker=dict(size=5, color=P["teal"], opacity=.6)))
        f.add_trace(go.Scatter(x=[hp.actual.min(), hp.actual.max()], y=[hp.actual.min(), hp.actual.max()], mode="lines", line=dict(dash="dash", color=P["amber"]))); st.plotly_chart(style(f, 320), width="stretch")
    with c4, card("Residuals", "Prediction error on holdout ($)"):
        f = px.histogram(x=hp[best] - hp.actual, nbins=40, color_discrete_sequence=[P["blue"]]); st.plotly_chart(style(f, 320), width="stretch")
    with c5, card("Top features", "XGBoost importance"):
        fi = pd.read_csv(ARTIFACTS / "feature_importance.csv", index_col=0).head(10).iloc[::-1]
        f = go.Figure(go.Bar(y=fi.index, x=fi.importance, orientation="h", marker_color=P["purple"])); st.plotly_chart(style(f, 320), width="stretch")
    with card("Scenario robustness — can the ML surrogate reproduce what-if deltas?", "Portfolio Δ profit on holdout rows: exact engine vs ML"):
        f = go.Figure(); f.add_bar(x=rob.scenario, y=rob.engine_delta, name="Exact engine", marker_color=P["teal"]); f.add_bar(x=rob.scenario, y=rob.ml_delta, name="ML surrogate", marker_color=P["amber"])
        f.update_layout(barmode="group"); f.update_xaxes(tickangle=-25); st.plotly_chart(style(f, 340, legend=True), width="stretch")
        st.caption("Cost & demand scenarios agree within ~2–15%. Mix-shift scenarios do not (trees cannot learn smooth mix effects from six observed mixes) — so the simulator and optimiser run on the exact engine.")
    with st.expander("Full metric tables"):
        st.dataframe(mc.round(4), hide_index=True, width="stretch")
        st.dataframe(pd.read_csv(ARTIFACTS / "channel_margin_metrics.csv").round(4), hide_index=True, width="stretch")
