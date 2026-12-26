from __future__ import annotations
import pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from src.accounting import pnl, sd_breakeven_radius
from src.config import DEFAULT_TARGET_MARGIN
from src.optimize import MixConstraints, commission_safe_ranges, optimise_mix, portfolio_uplift_pct, sd_investment_threshold
from ..components import card, kpi_row, reco
from ..state import Assets, Scope
from ..theme import CH, CH_COLOR_L, CH_LABEL, P, money, pct, style


@st.cache_data(show_spinner="Solving one linear programme per branch…")
def _opt(idx: tuple, c: tuple, _S):
    return optimise_mix(_S.loc[list(idx)], MixConstraints(*c))


def render(a: Assets, sc: Scope) -> None:
    s, d = sc.s, sc.d
    with card("Optimiser constraints", "Realistic guard-rails — the LP never assumes extra demand"):
        c = st.columns(4)
        ms = c[0].slider("Max shift per channel (pts of orders)", 0, 40, 15) / 100
        fl = c[1].slider("Aggregator volume floor (% of today)", 0, 100, 50) / 100
        cap = c[2].slider("Self-delivery capacity growth cap (%)", 0, 300, 75) / 100
        fx = c[3].slider("In-store flexibility (± pts)", 0, 10, 0) / 100
    cons = MixConstraints(ms, fx, fl, cap)
    opt = _opt(tuple(s.index), (cons.max_shift, cons.instore_flex, cons.agg_floor_ratio, cons.sd_growth_cap), a.S)
    cur = sc.p.TotalNetProfit.sum(); upl = opt.uplift_usd.sum()
    st.write("")
    kpi_row([dict(label="Current profit", value=money(cur), sub="per month", icon="📍", c1="rgba(78,161,255,.28)", c2=P["blue"]),
             dict(label="Optimised profit", value=money(opt.profit_optimised.sum()), sub="per month", icon="🚀", c1="rgba(25,211,176,.28)", c2=P["teal"]),
             dict(label="Optimisation uplift", value=f"{portfolio_uplift_pct(opt):+.1f}%", sub=f"{money(upl)} / month", trend="up" if upl >= 0 else "down", icon="📈", c1="rgba(46,229,157,.26)", c2=P["green"]),
             dict(label="Self-delivery share of orders", value=f"{opt.cur_sd_order_share.mean():.0%} → {opt.opt_sd_order_share.mean():.0%}", sub="average across branches", icon="🛵", c1="rgba(255,176,32,.26)", c2=P["amber"])])
    st.write("")
    c1, c2, c3 = st.columns([1.1, 1, 1])
    with c1, card("Order mix: current vs optimised"):
        cur_m = [s.in_share.mean()] + [((1 - s.in_share) * s[f"{x}_share"]).mean() for x in ["ue", "dd", "sd"]]
        opt_m = [opt.opt_in_share.mean()] + [((1 - opt.opt_in_share) * opt[f"opt_{x}_share"]).mean() for x in ["ue", "dd", "sd"]]
        t = pd.DataFrame({"Mix": ["Current"] * 4 + ["Optimised"] * 4, "Channel": [CH_LABEL[x] for x in CH] * 2, "Share": cur_m + opt_m})
        f = px.bar(t, x="Mix", y="Share", color="Channel", color_discrete_map=CH_COLOR_L, text=t.Share.map(lambda v: f"{v:.0%}")); f.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(f, 340, legend=True), width="stretch")
    with c2, card("Uplift per branch", "Monthly $ gain"):
        f = px.histogram(opt, x="uplift_usd", nbins=40, color_discrete_sequence=[P["teal"]]); st.plotly_chart(style(f, 340), width="stretch")
    with c3, card("Uplift by segment"):
        g = opt.assign(Segment=d.Segment.values).groupby("Segment").uplift_usd.sum().sort_values()
        f = go.Figure(go.Bar(y=g.index, x=g.values, orientation="h", marker_color=P["green"], text=[money(v) for v in g.values], textposition="outside", cliponaxis=False))
        f.update_xaxes(range=[0, max(g.max(), 1) * 1.3]); st.plotly_chart(style(f, 340), width="stretch")
    st.markdown("### Recommendations")
    br = sd_breakeven_radius(s).median(); sd_gain = (s.CommissionRate * s.AOV - s.DeliveryCostPerOrder).median()
    reco(1, f"<b>Re-balance the mix</b> — move volume from aggregators to self-delivery and in-store within your limits: <b>{money(upl)}/month ({portfolio_uplift_pct(opt):+.1f}%)</b>, with no extra demand assumed.")
    reco(2, f"<b>Renegotiate commission</b> — median break-even is <b>{pct(sc.k.BreakEvenCommission.median())}</b>; <b>{pct(sc.k.AggregatorLossMaking.mean(), 0)}</b> of branches pay more than they can afford.")
    reco(3, f"<b>Invest in self-delivery</b> — every shifted order saves a median <b>${sd_gain:.2f}</b>; break-even radius ≈ <b>{br:.0f} km</b> (today's max is 18 km).")
    reco(4, "<b>Fix the full-service cost base</b> — their contribution margin is below any realistic commission, so channel moves alone cannot rescue them.")
    c4, c5 = st.columns([1.3, 1])
    with c4, card("Safe commission operating ranges", "Highest commission at which 75% of branches still clear the target margin"):
        tm = st.slider("Minimum acceptable aggregator net margin", 0, 15, int(DEFAULT_TARGET_MARGIN * 100)) / 100
        grp = st.radio("Group by", ["Segment", "CuisineType", "Subregion"], horizontal=True)
        r = commission_safe_ranges(s.assign(), grp, tm) * 1.0
        for col in ["current_avg_commission", "zero_profit_median", "safe_cap_75pct_clear_target", "share_loss_making_on_aggregators"]: r[col] = r[col] * 100
        st.dataframe(r, width="stretch", column_config={"branches": st.column_config.NumberColumn("Branches", format="%d"), "current_avg_commission": st.column_config.NumberColumn("Avg commission", format="%.1f%%"),
                     "zero_profit_median": st.column_config.NumberColumn("Zero-profit (median)", format="%.1f%%"), "safe_cap_75pct_clear_target": st.column_config.NumberColumn("Safe cap", format="%.1f%%"),
                     "share_loss_making_on_aggregators": st.column_config.ProgressColumn("Loss on aggregators", format="%.0f%%", min_value=0, max_value=100)})
        st.caption("Negative safe cap → that group cannot clear the target margin at any commission.")
    with c5, card("Self-delivery investment threshold", "Max fixed monthly spend that still pays back"):
        sp = st.slider("Move this many pts of delivery mix off aggregators", 1, 30, 10)
        th = sd_investment_threshold(s, sp)
        st.metric("Median justifiable fixed spend / branch", money(th.max_monthly_fixed_investment.median()))
        st.metric("Median saving per shifted order", f"${th.saving_per_order.median():.2f}")
        f = px.histogram(th, x="max_monthly_fixed_investment", nbins=35, color_discrete_sequence=[P["amber"]]); st.plotly_chart(style(f, 220), width="stretch")
