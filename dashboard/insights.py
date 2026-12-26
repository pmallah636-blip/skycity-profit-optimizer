"""Auto-generated 'Key insights' for the current filter selection."""
from __future__ import annotations
from .state import Scope
from .theme import CH, CH_LABEL, P, money, pct


def build(sc: Scope) -> list[tuple[str, str, str]]:
    d, p, k = sc.d, sc.p, sc.k
    out: list[tuple[str, str, str]] = []
    rev, prof = p.TotalRevenue.sum(), p.TotalNetProfit.sum()
    mg = {c: p[f"{c}NetProfit"].sum() / max(p[f"{c}Revenue"].sum(), 1) for c in CH}
    best = max(mg, key=mg.get); worst = min(mg, key=mg.get)
    out.append(("Channel leader", f"<b>{CH_LABEL[best]}</b> earns the best net margin at <b>{pct(mg[best])}</b>; <b>{CH_LABEL[worst]}</b> earns only <b>{pct(mg[worst])}</b>.", P["green"]))
    agg_rev = (p.UberEatsRevenue.sum() + p.DoorDashRevenue.sum()) / max(rev, 1)
    agg_pf = (p.UberEatsNetProfit.sum() + p.DoorDashNetProfit.sum()) / prof if prof > 0 else float("nan")
    if prof > 0:
        out.append(("Aggregator dependence", f"Delivery apps bring <b>{pct(agg_rev, 0)}</b> of revenue but only <b>{pct(agg_pf, 1)}</b> of profit.", P["red"]))
    if not sc.single:
        g = d.assign(_p=p.TotalNetProfit.values).groupby("Segment")._p.mean()
        out.append(("Top contributor", f"<b>{g.idxmax()}</b> leads with <b>{money(g.max())}</b> mean profit per branch per month; <b>{g.idxmin()}</b> trails at <b>{money(g.min())}</b>.", P["teal"]))
    out.append(("Risk watch", f"<b>{pct(k.AggregatorLossMaking.mean(), 0)}</b> of branches lose money on every aggregator order (commission above 1 − COGS − OPEX); <b>{pct(k.LossMaking.mean(), 0)}</b> are loss-making overall.", P["amber"]))
    out.append(("Optimisation upside", f"A constrained re-mix is worth about <b>{money(k.OptimisationUplift.sum())}</b>/month (<b>{pct(k.OptimisationUplift.sum() / max(abs(prof), 1), 0)}</b> of today's profit).", P["blue"]))
    out.append(("Negotiation benchmark", f"Median break-even commission is <b>{pct(k.BreakEvenCommission.median())}</b> vs. <b>{pct(sc.s.CommissionRate.mean())}</b> paid today.", P["purple"]))
    return out
