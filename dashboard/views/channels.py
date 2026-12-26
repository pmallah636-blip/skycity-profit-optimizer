from __future__ import annotations
import pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from ..components import card
from ..state import Assets, Scope
from ..theme import CH, CH_COLOR, CH_LABEL, CH_COLOR_L, P, SEG_COLOR, money, pct, style


def render(a: Assets, sc: Scope) -> None:
    d, p, s = sc.d, sc.p, sc.s
    c1, c2 = st.columns([1.2, 1])
    with c1, card("Where every sales dollar goes", "Waterfall: revenue → net profit (monthly, in scope)"):
        rev = p.TotalRevenue.sum(); cogs = (p.TotalRevenue * s.COGSRate).sum(); opex = (p.TotalRevenue * s.OPEXRate).sum()
        comm = ((p.UberEatsRevenue + p.DoorDashRevenue) * s.CommissionRate).sum(); dl = p.SD_DeliveryTotalCost.sum(); net = p.TotalNetProfit.sum()
        f = go.Figure(go.Waterfall(x=["Revenue", "COGS", "OPEX", "Aggregator commission", "Self-delivery cost", "Net profit"], measure=["absolute", "relative", "relative", "relative", "relative", "total"],
                                   y=[rev, -cogs, -opex, -comm, -dl, net], text=[money(v) for v in [rev, -cogs, -opex, -comm, -dl, net]], textposition="outside",
                                   increasing=dict(marker_color=P["green"]), decreasing=dict(marker_color=P["red"]), totals=dict(marker_color=P["teal"]), connector=dict(line=dict(color=P["line"]))))
        st.plotly_chart(style(f, 360), width="stretch")
    with c2, card("Order mix by segment", "Share of orders per channel"):
        t = d.assign(**{f"o_{c}": p[f"{c}Orders"].values for c in CH}).groupby("Segment")[[f"o_{c}" for c in CH]].sum()
        t = t.div(t.sum(1), axis=0).reset_index().melt("Segment", var_name="Channel", value_name="Share")
        t["Channel"] = t.Channel.str[2:].map(CH_LABEL)
        f = px.bar(t, y="Segment", x="Share", color="Channel", orientation="h", color_discrete_map=CH_COLOR_L, text=t.Share.map(lambda v: f"{v:.0%}"))
        f.update_xaxes(tickformat=".0%"); st.plotly_chart(style(f, 360, legend=True), width="stretch")
    c3, c4 = st.columns(2)
    with c3, card("Channel margin heatmap", "Net margin by segment × channel"):
        rows = {}
        for sg, idx in d.groupby("Segment").groups.items():
            pos = d.index.get_indexer(idx); rows[sg] = {CH_LABEL[c]: p[f"{c}NetProfit"].iloc[pos].sum() / max(p[f"{c}Revenue"].iloc[pos].sum(), 1) for c in CH}
        h = pd.DataFrame(rows).T
        f = px.imshow(h, text_auto=".1%", color_continuous_scale=[[0, "#b5462f"], [.5, "#f1ede4"], [1, "#4a8f5f"]], zmin=-.2, zmax=.3, aspect="auto")
        f.update_coloraxes(showscale=False); st.plotly_chart(style(f, 330), width="stretch")
    with c4, card("Commission vs break-even", "Points above the line lose money on every aggregator order"):
        t = pd.DataFrame({"BreakEven": 1 - s.COGSRate - s.OPEXRate, "Commission": s.CommissionRate, "Segment": d.Segment.values})
        f = px.scatter(t, x="BreakEven", y="Commission", color="Segment", color_discrete_map=SEG_COLOR, opacity=.6)
        lo, hi = t.BreakEven.min(), t.BreakEven.max()
        f.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color=P["amber"]), name="break-even line"))
        f.update_xaxes(title="Break-even commission (1 − COGS − OPEX)", tickformat=".0%"); f.update_yaxes(title="Commission charged", tickformat=".0%")
        st.plotly_chart(style(f, 330, legend=True), width="stretch")
    with card("Channel scorecard", "Orders, revenue, profit and unit economics"):
        rows = []
        for c in CH:
            o, r, pf = p[f"{c}Orders"].sum(), p[f"{c}Revenue"].sum(), p[f"{c}NetProfit"].sum()
            rows.append({"Channel": CH_LABEL[c], "Orders": o, "Order share": 100 * o / p.TotalOrders.sum(), "Revenue $": r, "Net profit $": pf, "Net margin": 100 * pf / max(r, 1), "Profit / order $": pf / max(o, 1e-9), "Profit share": 100 * pf / p.TotalNetProfit.sum() if p.TotalNetProfit.sum() else 0})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Orders": st.column_config.NumberColumn(format="%d"), "Order share": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
            "Revenue $": st.column_config.NumberColumn(format="$%d"), "Net profit $": st.column_config.NumberColumn(format="$%d"),
            "Net margin": st.column_config.NumberColumn(format="%.1f%%"), "Profit / order $": st.column_config.NumberColumn(format="$%.2f"), "Profit share": st.column_config.NumberColumn(format="%.0f%%")})
