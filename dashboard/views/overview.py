from __future__ import annotations
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from .. import insights
from ..components import card, insight, kpi_row, side_title
from ..state import Assets, Scope, band
from ..theme import CH, CH_COLOR, CH_LABEL, P, SEG_COLOR, money, pct, style


def render(a: Assets, sc: Scope) -> None:
    d, p, k, s = sc.d, sc.p, sc.k, sc.s
    tot, rev, orders = p.TotalNetProfit.sum(), p.TotalRevenue.sum(), p.TotalOrders.sum()
    pred, half = k.PredictedNetProfit.sum(), band(a, p.TotalRevenue)
    kpi_row([
        dict(label="Predicted profit", value=money(pred), sub=f"± {money(half)} · 90% band", icon="🎯", c1="rgba(25,211,176,.28)", c2=P["teal"]),
        dict(label="Total revenue", value=money(rev), sub=f"{orders:,.0f} orders / month", icon="💰", c1="rgba(78,161,255,.28)", c2=P["blue"]),
        dict(label="Net margin", value=pct(tot / rev), sub=f"${tot / orders:,.2f} profit per order", icon="📈", c1="rgba(46,229,157,.26)", c2=P["green"]),
        dict(label="Loss-making", value=pct(k.LossMaking.mean(), 0), sub=f"{int(k.LossMaking.sum()):,} of {len(k):,} branches", icon="", c1="rgba(255,93,115,.26)", c2=P["red"]),
        dict(label="Aggregator-loss", value=pct(k.AggregatorLossMaking.mean(), 0), sub="branches paying > break-even", icon="🛵", c1="rgba(255,176,32,.26)", c2=P["amber"]),
        dict(label="Mix efficiency", value=f"{k.ChannelMixEfficiency.mean():.0f}/100", sub=f"upside {money(k.OptimisationUplift.sum())} / mo", icon="🧭", c1="rgba(155,123,255,.28)", c2=P["purple"]),
    ])
    st.write("")
    main, side = st.columns([3.7, 1.15], gap="medium")
    with main:
        c1, c2, c3 = st.columns(3)
        with c1, card("Revenue share by channel", "Where the sales come from"):
            f = go.Figure(go.Pie(labels=[CH_LABEL[c] for c in CH], values=[p[f"{c}Revenue"].sum() for c in CH], hole=.64,
                                 marker=dict(colors=[CH_COLOR[c] for c in CH], line=dict(color=P["card"], width=2)), textinfo="percent", sort=False))
            f.add_annotation(text=f"<b>{money(rev)}</b><br><span style='font-size:11px'>revenue</span>", showarrow=False, font=dict(size=17, color=P["text"]))
            st.plotly_chart(style(f, 300, legend=True), width="stretch")
        with c2, card("Net profit by channel", "Bar = profit, label = channel margin"):
            vals = [p[f"{c}NetProfit"].sum() for c in CH]; mg = [p[f"{c}NetProfit"].sum() / max(p[f"{c}Revenue"].sum(), 1) for c in CH]
            f = go.Figure(go.Bar(x=[CH_LABEL[c] for c in CH], y=vals, marker_color=[CH_COLOR[c] for c in CH], text=[f"{money(v)}<br>{pct(m)}" for v, m in zip(vals, mg)], textposition="outside", cliponaxis=False))
            f.update_yaxes(range=[min(0, min(vals)) * 1.25, max(vals) * 1.25]); st.plotly_chart(style(f, 300), width="stretch")
        with c3:
            if sc.single:
                with card("Unit economics", "Net profit per order by channel"):
                    ppo = [p[f"{c}NetProfit"].iloc[0] / max(p[f"{c}Orders"].iloc[0], 1e-9) for c in CH]
                    f = go.Figure(go.Bar(y=[CH_LABEL[c] for c in CH], x=ppo, orientation="h", marker_color=[CH_COLOR[c] for c in CH], text=[f"${v:,.2f}" for v in ppo], textposition="outside"))
                    st.plotly_chart(style(f, 300), width="stretch")
            else:
                with card("Mean profit by segment", "$ per branch per month"):
                    g = d.assign(_p=p.TotalNetProfit.values).groupby("Segment")._p.mean().sort_values()
                    f = go.Figure(go.Bar(y=g.index, x=g.values, orientation="h", marker_color=[P["green"] if v >= 0 else P["red"] for v in g.values], text=[money(v) for v in g.values], textposition="outside", cliponaxis=False))
                    f.update_xaxes(range=[min(0, g.min()) * 4, g.max() * 1.6]); st.plotly_chart(style(f, 300), width="stretch")
        if not sc.single:
            c4, c5, c6 = st.columns(3)
            with c4, card("Top 10 branches by profit", "Monthly net profit"):
                t = d.assign(_p=p.TotalNetProfit.values).nlargest(10, "_p").iloc[::-1]
                f = go.Figure(go.Bar(y=[f"{i} · {n[:16]}" for i, n in zip(t.RestaurantID, t.RestaurantName)], x=t._p, orientation="h", marker=dict(color=t._p, colorscale=[[0, "#6fa58f"], [1, "#1f6f5c"]]), text=[money(v) for v in t._p], textposition="inside"))
                st.plotly_chart(style(f, 330), width="stretch")
            with c5, card("Mean profit by cuisine", "$ per branch per month"):
                g = d.assign(_p=p.TotalNetProfit.values).groupby("CuisineType")._p.mean().sort_values()
                f = go.Figure(go.Bar(y=g.index, x=g.values, orientation="h", marker_color=[P["teal"] if v >= g.median() else P["blue"] for v in g.values], text=[money(v) for v in g.values], textposition="outside", cliponaxis=False))
                f.update_xaxes(range=[0, max(g.max(), 1) * 1.55]); st.plotly_chart(style(f, 330), width="stretch")
            with c6, card("Profit by subregion", "Share of portfolio profit"):
                g = d.assign(_p=p.TotalNetProfit.values).groupby("Subregion")._p.sum()
                f = go.Figure(go.Pie(labels=g.index, values=g.clip(lower=0).values, hole=.55, marker=dict(colors=[P["teal"], P["blue"], P["amber"], P["purple"]], line=dict(color=P["card"], width=2)), textinfo="percent"))
                st.plotly_chart(style(f, 330, legend=True), width="stretch")
            c7, c8 = st.columns(2)
            with c7, card("Branch profit distribution", "Monthly net profit by segment"):
                f = px.histogram(d.assign(Profit=p.TotalNetProfit.values), x="Profit", color="Segment", nbins=45, color_discrete_map=SEG_COLOR, barmode="overlay", opacity=.8)
                f.update_layout(bargap=.03); st.plotly_chart(style(f, 300, legend=True), width="stretch")
            with c8, card("Predicted vs actual", "Out-of-fold predictions with 90% conformal bands"):
                f = go.Figure()
                f.add_trace(go.Scatter(x=d.TotalNetProfit, y=k.PredictedNetProfit, mode="markers", marker=dict(size=4.5, color=P["teal"], opacity=.55),
                                       error_y=dict(type="data", array=(a.bundle["conformal_q"] * d.TotalRevenue).values, visible=True, thickness=.5, color="rgba(31,111,92,.28)"), name="branch"))
                lim = [d.TotalNetProfit.min(), d.TotalNetProfit.max()]
                f.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color=P["amber"]), name="perfect"))
                f.update_xaxes(title="Actual $"); f.update_yaxes(title="Predicted $"); st.plotly_chart(style(f, 300), width="stretch")
        else:
            c4, c5 = st.columns(2)
            with c4, card("Branch vs portfolio margin", "Channel net margin"):
                allp = a.S.pipe(lambda x: __import__("src.accounting", fromlist=["pnl"]).pnl(x))
                f = go.Figure()
                f.add_bar(name="This branch", x=[CH_LABEL[c] for c in CH], y=[p[f"{c}NetProfit"].iloc[0] / max(p[f"{c}Revenue"].iloc[0], 1e-9) for c in CH], marker_color=P["teal"])
                f.add_bar(name="Portfolio", x=[CH_LABEL[c] for c in CH], y=[allp[f"{c}NetProfit"].sum() / allp[f"{c}Revenue"].sum() for c in CH], marker_color="#b9b2a3")
                f.update_yaxes(tickformat=".0%"); f.update_layout(barmode="group"); st.plotly_chart(style(f, 300, legend=True), width="stretch")
            with c5, card("Branch profile"):
                r = d.iloc[0]
                prof = pd.DataFrame({"Field": ["Restaurant", "Cuisine", "Segment", "Subregion", "AOV", "Orders / month", "COGS rate", "OPEX rate", "Commission", "Delivery radius", "Delivery cost / order"],
                                     "Value": [r.RestaurantName, r.CuisineType, r.Segment, r.Subregion, f"${r.AOV:.2f}", f"{r.MonthlyOrders:,.0f}", pct(r.COGSRate), pct(r.OPEXRate), pct(r.CommissionRate), f"{r.DeliveryRadiusKM:.0f} km", f"${r.DeliveryCostPerOrder:.2f}"]})
                st.dataframe(prof, hide_index=True, width="stretch", height=330)
    with side:
        side_title("Key insights")
        for h, t, c in insights.build(sc):
            insight(h, t, c)
