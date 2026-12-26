from __future__ import annotations
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from src.accounting import pnl, zero_profit_commission
from src.simulate import Scenario, apply_scenario
from ..components import card, insight, kpi_row
from ..state import Assets, Scope, band, ml_profit, out_of_domain
from ..theme import CH, CH_COLOR, CH_LABEL, P, money, pct, style

PRESETS = {"Custom": {}, "Uber Eats share +10 pts": dict(d_ue=10), "Commission −2 pts (negotiated)": dict(d_commission=-2),
           "Commission +3 pts (platform hike)": dict(d_commission=3), "Shift 10 pts to self-delivery": dict(d_sd=10),
           "Radius +3 km": dict(d_radius_km=3), "Aggregator push (+10 UE, 30% incremental)": dict(d_ue=10, agg_incrementality=30),
           "Demand +5%/mo for 3 months": dict(demand_growth_pct=5, months=3)}
DEF = dict(d_instore=0, d_ue=0, d_dd=0, d_sd=0, d_commission=0.0, delivery_cost_mult=100, d_radius_km=0,
           radius_sd_elasticity=0.0, demand_growth_pct=0.0, months=1, agg_incrementality=0)


def _load_preset():
    p = PRESETS[st.session_state["preset"]]
    for k, v in DEF.items(): st.session_state[f"w_{k}"] = p.get(k, v)


def _scenario() -> Scenario:
    g = lambda n: st.session_state[f"w_{n}"]
    return Scenario(g("d_instore"), g("d_ue"), g("d_dd"), g("d_sd"), g("d_commission"), g("delivery_cost_mult") / 100, g("d_radius_km"),
                    g("radius_sd_elasticity"), g("demand_growth_pct"), g("months"), g("agg_incrementality") / 100)


def render(a: Assets, sc: Scope) -> None:
    s = sc.s
    for k, v in DEF.items(): st.session_state.setdefault(f"w_{k}", v)
    left, right = st.columns([1, 2.1], gap="medium")
    with left, card("Scenario builder", "Pick a preset or move the sliders — results update live on the right"):
        st.selectbox("Preset scenario", list(PRESETS), key="preset", on_change=_load_preset)
        x = y = z = st.container()
        with x:
            st.markdown("**Channel mix**")
            st.slider("In-store share (pts of all orders)", -20, 20, key="w_d_instore")
            st.slider("Uber Eats share (pts of delivery mix)", -30, 30, key="w_d_ue")
            st.slider("DoorDash share (pts of delivery mix)", -30, 30, key="w_d_dd")
            st.slider("Self-delivery share (pts of delivery mix)", -30, 30, key="w_d_sd")
        with y:
            st.markdown("**Costs**")
            st.slider("Commission rate change (pts)", -10.0, 10.0, step=0.5, key="w_d_commission")
            st.slider("Delivery cost / order (% of today)", 50, 200, key="w_delivery_cost_mult")
            st.slider("Delivery radius change (km)", -8, 12, key="w_d_radius_km")
            st.slider("Radius → self-delivery demand elasticity", 0.0, 1.0, step=0.05, key="w_radius_sd_elasticity", help="Data shows ~0 association, so the default is 0.")
        with z:
            st.markdown("**Demand**")
            st.slider("Organic demand growth (% / month)", -5.0, 10.0, step=0.5, key="w_demand_growth_pct")
            st.slider("Horizon (months)", 1, 12, key="w_months")
            st.slider("Aggregator incrementality (%)", 0, 100, key="w_agg_incrementality", help="Share of extra aggregator orders that are genuinely new demand. An explicit assumption, not measurable from this data.")
    with right:
        sc_ = _scenario(); s1 = apply_scenario(s, sc_); p0, p1 = sc.p, pnl(s1)
        e0, e1 = p0.TotalNetProfit.sum(), p1.TotalNetProfit.sum(); m0, m1 = ml_profit(a, s).sum(), ml_profit(a, s1).sum()
        hybrid = m0 + (e1 - e0); h = band(a, p1.TotalRevenue); mg0, mg1 = e0 / p0.TotalRevenue.sum(), e1 / p1.TotalRevenue.sum()
        st.write("")
        up = lambda v: "up" if v >= 0 else "down"
        kpi_row([
            dict(label="Exact engine", value=money(e1), sub=f"{money(e1 - e0)} ({(e1 - e0) / max(abs(e0), 1):+.1%}) vs baseline", trend=up(e1 - e0), icon="⚙️", c1="rgba(25,211,176,.28)", c2=P["teal"]),
            dict(label="ML surrogate", value=money(m1), sub=f"{money(m1 - m0)} vs ML baseline", trend=up(m1 - m0), icon="🤖", c1="rgba(78,161,255,.28)", c2=P["blue"]),
            dict(label="Hybrid estimate", value=money(hybrid), sub=f"± {money(h)} · 90% band", icon="🧪", c1="rgba(155,123,255,.28)", c2=P["purple"]),
            dict(label="Net margin", value=pct(mg1), sub=f"{(mg1 - mg0) * 100:+.2f} pts vs baseline", trend=up(mg1 - mg0), icon="📊", c1="rgba(46,229,157,.26)", c2=P["green"]),
        ])
        st.write("")
        c1, c2 = st.columns([1.4, 1])
        with c1, card("Net profit by channel", "Baseline vs what-if"):
            t = pd.DataFrame({"Channel": [CH_LABEL[c] for c in CH] * 2, "Scenario": ["Baseline"] * 4 + ["What-if"] * 4,
                              "Profit": [p0[f"{c}NetProfit"].sum() for c in CH] + [p1[f"{c}NetProfit"].sum() for c in CH]})
            f = px.bar(t, x="Channel", y="Profit", color="Scenario", barmode="group", color_discrete_sequence=["#b9b2a3", P["teal"]], text=t.Profit.map(money))
            f.update_traces(textposition="outside", cliponaxis=False); st.plotly_chart(style(f, 340, legend=True), width="stretch")
        with c2, card("Net margin gauge", "Scenario vs baseline"):
            g = go.Figure(go.Indicator(mode="gauge+number+delta", value=mg1 * 100, number=dict(suffix="%", font=dict(color=P["text"], size=38)),
                                       delta=dict(reference=mg0 * 100, suffix=" pts", increasing=dict(color=P["green"]), decreasing=dict(color=P["red"])),
                                       gauge=dict(axis=dict(range=[min(-5, mg1 * 100 - 5), max(25, mg1 * 100 + 5)], tickcolor=P["muted"]), bar=dict(color=P["teal"], thickness=.3), bgcolor=P["card2"], borderwidth=0,
                                                  steps=[dict(range=[-50, 0], color="rgba(181,70,47,.22)"), dict(range=[0, 8], color="rgba(201,138,27,.20)"), dict(range=[8, 60], color="rgba(74,143,95,.18)")],
                                                  threshold=dict(line=dict(color=P["amber"], width=3), value=mg0 * 100))))
            st.plotly_chart(style(g, 340), width="stretch")
        with card("Risk indicators"):
            pm = ml_profit(a, s1); lo_, hi_ = hybrid - h, hybrid + h
            insight("Loss-making branches", f"<b>{(pm < 0).mean():.0%}</b> predicted (baseline <b>{(ml_profit(a, s) < 0).mean():.0%}</b>)", P["red"])
            insight("Aggregator losses", f"Aggregator orders lose money in <b>{(s1.CommissionRate > zero_profit_commission(s1)).mean():.0%}</b> of branches", P["amber"])
            insight("Confidence band", f"{money(lo_)} to {money(hi_)} — " + ("<b>crosses zero </b>" if lo_ < 0 < hi_ else "stays on one side of zero"), P["blue"])
        gap = abs(m1 - m0 - (e1 - e0)) / max(abs(e1 - e0), 1)
        if gap > .25 and abs(e1 - e0) > 0.01 * abs(e0):
            st.warning(f"ML surrogate disagrees with the exact engine on the *change* by {gap:.0%}. Trust the exact engine for mix shifts (the data contains only six discrete mixes).")
        for m in out_of_domain(a, s1): st.warning(f"Outside training range — ML less reliable: {m}")
        st.caption(f"Resulting average shares → in-store {s1.in_share.mean():.0%} · delivery mix UE {s1.ue_share.mean():.0%} / DD {s1.dd_share.mean():.0%} / SD {s1.sd_share.mean():.0%}")
