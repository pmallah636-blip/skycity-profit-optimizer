from __future__ import annotations
import numpy as np, plotly.express as px, plotly.graph_objects as go, streamlit as st
from src.accounting import pnl
from src.optimize import commission_profitability_curve
from src.simulate import grid, sweep, tornado
from ..components import card, kpi_row
from ..state import Assets, Scope, ml_profit
from ..theme import P, money, style


def render(a: Assets, sc: Scope) -> None:
    s, k = sc.s, sc.k
    tn = tornado(s); top = tn.iloc[-1]
    kpi_row([dict(label="Profit Sensitivity Index", value=f"{k.ProfitSensitivityIndex.mean():.1f} pts", sub="margin points lost if ALL costs +10%", icon="🌡️", c1="rgba(255,176,32,.26)", c2=P["amber"]),
             dict(label="Most sensitive driver", value=top.driver.split(" (")[0], sub=f"swing {money(top.span)} / month", icon="🎚️", c1="rgba(255,93,115,.26)", c2=P["red"]),
             dict(label="Median break-even commission", value=f"{k.BreakEvenCommission.median():.1%}", sub=f"today's average: {s.CommissionRate.mean():.1%}", icon="🤝", c1="rgba(25,211,176,.26)", c2=P["teal"]),
             dict(label="Median commission headroom", value=f"{k.CommissionHeadroom.median() * 100:+.1f} pts", sub="break-even minus current", icon="📉", c1="rgba(155,123,255,.28)", c2=P["purple"])])
    st.write("")
    use_ml = st.toggle("Use ML surrogate instead of the exact engine for curves and heatmaps", False)
    pr = (lambda x: ml_profit(a, x)) if use_ml else None
    base = ml_profit(a, s).sum() if use_ml else pnl(s).TotalNetProfit.sum()
    c1, c2 = st.columns([1.1, 1])
    with c1, card("What moves profit most?", "Tornado — ±10% on costs/volume, ±5 pts on mix"):
        f = go.Figure(); f.add_bar(y=tn.driver, x=tn.down, orientation="h", name="Shock down", marker_color=P["red"]); f.add_bar(y=tn.driver, x=tn.up, orientation="h", name="Shock up", marker_color=P["green"])
        f.update_layout(barmode="relative"); f.update_xaxes(title="Δ monthly profit ($)"); st.plotly_chart(style(f, 420, legend=True), width="stretch")
    with c2, card("Commission × Uber Eats share", "Δ monthly profit ($)"):
        cg, ug = np.arange(-6, 6.1, 2), np.arange(-20, 21, 10)
        hm = grid(s, "d_commission", cg, "d_ue", ug, predictor=pr) - base
        f = px.imshow(hm, x=[f"{v:+.0f}" for v in cg], y=[f"{v:+.0f}" for v in ug], color_continuous_scale=[[0, "#b5462f"], [.5, "#f1ede4"], [1, "#4a8f5f"]], aspect="auto", text_auto=".2s",
                      labels=dict(x="Commission change (pts)", y="Uber Eats share change (pts)", color="Δ$"))
        f.update_coloraxes(showscale=False); st.plotly_chart(style(f, 420), width="stretch")
    c3, c4, c5 = st.columns(3)
    with c3, card("Profit vs commission rate"):
        cs = sweep(s, "d_commission", np.arange(-10, 10.1, 1), predictor=pr); cs["c"] = s.CommissionRate.mean() * 100 + cs.d_commission
        f = go.Figure(go.Scatter(x=cs.c, y=cs.profit, mode="lines+markers", line=dict(color=P["teal"], width=3), fill="tozeroy", fillcolor="rgba(31,111,92,.10)"))
        f.update_xaxes(title="Average commission (%)"); f.update_yaxes(title="Monthly profit $"); st.plotly_chart(style(f, 320), width="stretch")
    with c4, card("Delivery radius × delivery cost"):
        rg = grid(s, "d_radius_km", np.arange(-6, 10, 3), "delivery_cost_mult", np.array([.8, 1.0, 1.2, 1.5]), predictor=pr)
        f = px.imshow(rg, x=[f"{v:+.0f} km" for v in rg.columns], y=[f"{int(v * 100)}%" for v in rg.index], aspect="auto", text_auto=".3s", color_continuous_scale=[[0, "#f1ede4"], [1, "#1f6f5c"]])
        f.update_coloraxes(showscale=False); st.plotly_chart(style(f, 320), width="stretch")
    with c5, card("Commission tolerance curve", "Share of ALL branches profitable on aggregator orders"):
        cc = commission_profitability_curve(a.S)
        f = go.Figure(go.Scatter(x=cc.commission, y=cc.share_branches_aggregator_profitable, mode="lines", line=dict(color=P["amber"], width=3)))
        f.add_vline(x=.30, line_dash="dash", line_color=P["red"], annotation_text="today ≈30%"); f.update_xaxes(tickformat=".0%"); f.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(f, 320), width="stretch")
