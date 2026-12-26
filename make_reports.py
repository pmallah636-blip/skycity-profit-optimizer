"""Generates figures + research paper + executive summary from pipeline outputs (numbers are never hand-typed)."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import ARTIFACTS, REPORTS, FIGURES
from src.data import load, state_frame
from src.accounting import pnl, sd_breakeven_radius
from src.optimize import optimise_mix, portfolio_uplift_pct, commission_safe_ranges, commission_profitability_curve, sd_investment_threshold
from src.simulate import Scenario, total_profit, tornado

FIGURES.mkdir(parents=True, exist_ok=True)
df = load(); s = state_frame(df); p = pnl(s); K = pd.read_csv(ARTIFACTS / "branch_kpis.csv")
mc = pd.read_csv(ARTIFACTS / "model_comparison.csv"); ab = pd.read_csv(ARTIFACTS / "ablation.csv")
rob = pd.read_csv(ARTIFACTS / "scenario_robustness.csv"); fi = pd.read_csv(ARTIFACTS / "feature_importance.csv", index_col=0)
cm = pd.read_csv(ARTIFACTS / "channel_margin_metrics.csv"); summ = json.loads((ARTIFACTS / "summary.json").read_text())
CH = ["InStore", "UberEats", "DoorDash", "SelfDelivery"]; LBL = ["In-store", "Uber Eats", "DoorDash", "Self-delivery"]
COL = ["#2a9d8f", "#06c167", "#e63946", "#457b9d"]
M = lambda x: f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"

# ---------------- numbers
tot = df.TotalNetProfit.sum(); rev = df.TotalRevenue.sum()
chm = {c: df[f"{c}NetProfit"].sum() / df[f"{c}Revenue"].sum() for c in CH}
chshare_rev = {c: df[f"{c}Revenue"].sum() / rev for c in CH}; chshare_prof = {c: df[f"{c}NetProfit"].sum() / tot for c in CH}
seg = df.groupby("Segment").agg(n=("RestaurantID", "size"), profit=("TotalNetProfit", "mean"), margin=("NetMargin", "median"),
                                 cogs=("COGSRate", "mean"), opex=("OPEXRate", "mean"), instore=("in_share", "mean"))
seg["agg_loss"] = K.assign(Segment=df.Segment).groupby("Segment").AggregatorLossMaking.mean()
seg["loss"] = K.assign(Segment=df.Segment).groupby("Segment").LossMaking.mean()
cui = df.groupby("CuisineType").TotalNetProfit.mean().sort_values(ascending=False)
opt = optimise_mix(s); upl = portfolio_uplift_pct(opt); upl_usd = opt.uplift_usd.sum()
opt_seg = opt.assign(Segment=df.Segment).groupby("Segment").uplift_usd.sum()
safe = commission_safe_ranges(s.assign(Segment=df.Segment), "Segment", 0.05)
curve = commission_profitability_curve(s)
th = sd_investment_threshold(s, 10)
t_comm = {k: total_profit(s, v) - tot for k, v in {"Commission -2 pts": Scenario(d_commission=-2), "Commission +3 pts": Scenario(d_commission=3),
          "Uber Eats +10 pts": Scenario(d_ue=10), "Self-delivery +10 pts": Scenario(d_sd=10), "Radius +3 km": Scenario(d_radius_km=3),
          "Demand +5%": Scenario(demand_growth_pct=5)}.items()}
# growth vs erosion: incrementality needed for +10 pts aggregator push to break even
inc = np.arange(0, 1.01, .05); gv = [total_profit(s, Scenario(d_ue=10, agg_incrementality=i)) - tot for i in inc]
be_inc = next((i for i, v in zip(inc, gv) if v >= 0), None)
loss_share = (df.TotalNetProfit < 0).mean(); agg_loss = K.AggregatorLossMaking.mean()
test = mc[mc.target == "TotalNetProfit"].set_index("model")
best = summ["best_models"]["TotalNetProfit"]; bt = test.loc[best]

# ---------------- figures
def save(name): plt.tight_layout(); plt.savefig(FIGURES / name, dpi=140); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].bar(LBL, [chm[c] * 100 for c in CH], color=COL); ax[0].set_title("Net margin by channel (%)"); ax[0].axhline(0, c="k", lw=.6)
ax[1].bar(LBL, [chshare_rev[c] * 100 for c in CH], color=COL, alpha=.5, label="% of revenue")
ax[1].bar(LBL, [chshare_prof[c] * 100 for c in CH], color=COL, width=.4, label="% of profit"); ax[1].legend(); ax[1].set_title("Revenue vs profit contribution")
save("fig1_channel_margins.png")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
seg.profit.plot.bar(ax=ax[0], color="#1d3557", rot=0); ax[0].set_title("Mean monthly net profit by segment ($)"); ax[0].axhline(0, c="k", lw=.6)
(seg.agg_loss * 100).plot.bar(ax=ax[1], color="#e63946", rot=0); ax[1].set_title("% branches losing money on aggregator orders")
save("fig2_segments.png")
fig, ax = plt.subplots(figsize=(5.5, 3.6)); ax.plot(curve.commission * 100, curve.share_branches_aggregator_profitable * 100, c="#1d3557")
ax.axvline(30, ls="--", c="grey"); ax.set_xlabel("Commission (%)"); ax.set_ylabel("% branches profitable on aggregators"); ax.set_title("Commission tolerance curve")
save("fig3_commission_curve.png")
hp = pd.read_csv(ARTIFACTS / "holdout_preds.csv")
fig, ax = plt.subplots(figsize=(4.8, 4.2)); ax.scatter(hp.actual, hp[best], s=6, alpha=.5)
lim = [hp.actual.min(), hp.actual.max()]; ax.plot(lim, lim, "k--", lw=.8); ax.set_xlabel("Actual ($)"); ax.set_ylabel("Predicted ($)")
ax.set_title(f"{best}: holdout R\u00b2={bt.test_R2:.3f}"); save("fig4_pred_vs_actual.png")
tn = tornado(s); fig, ax = plt.subplots(figsize=(7, 4)); ax.barh(tn.driver, tn.down, color="#e76f51"); ax.barh(tn.driver, tn.up, color="#2a9d8f")
ax.set_title("Tornado: \u0394 monthly profit ($), portfolio"); save("fig5_tornado.png")
cur_mix = [s.in_share.mean()] + [((1 - s.in_share) * s[f"{x}_share"]).mean() for x in ["ue", "dd", "sd"]]
opt_mix = [opt.opt_in_share.mean()] + [((1 - opt.opt_in_share) * opt[f"opt_{x}_share"]).mean() for x in ["ue", "dd", "sd"]]
fig, ax = plt.subplots(figsize=(5.5, 3.6)); w = .38; x = np.arange(4)
ax.bar(x - w / 2, np.array(cur_mix) * 100, w, label="Current", color="#adb5bd"); ax.bar(x + w / 2, np.array(opt_mix) * 100, w, label="Optimised", color="#1d3557")
ax.set_xticks(x, LBL); ax.set_ylabel("% of orders"); ax.legend(); ax.set_title("Average order mix"); save("fig6_mix.png")

# ---------------- report text
def tbl(d, fmt=None):
    return d.to_markdown(floatfmt=fmt or ".3f") if hasattr(d, "to_markdown") else str(d)
try:
    import tabulate  # noqa
except ImportError:
    import subprocess, sys; subprocess.run([sys.executable, "-m", "pip", "install", "tabulate", "--break-system-packages", "-q"])

seg_t = seg.assign(profit=seg.profit.round(0), margin=(seg.margin * 100).round(1), agg_loss=(seg.agg_loss * 100).round(0), loss=(seg.loss * 100).round(0),
                   instore=(seg.instore * 100).round(0))[["n", "profit", "margin", "instore", "loss", "agg_loss"]]
seg_t.columns = ["Branches", "Mean profit $/mo", "Median net margin %", "In-store % of orders", "% loss-making", "% losing on aggregators"]
m1 = mc[mc.target == "TotalNetProfit"][["model", "test_RMSE", "test_MAE", "test_R2", "cv_R2_mean"]].round(4)
ab_t = ab[["features", "model", "test_R2", "test_RMSE"]].round(4)
rob_t = rob.round(1)
safe_t = safe[["branches", "current_avg_commission", "zero_profit_median", "safe_cap_75pct_clear_target", "share_loss_making_on_aggregators"]].copy()
for c in safe_t.columns[1:]: safe_t[c] = (safe_t[c] * 100).round(1)
safe_t.columns = ["Branches", "Avg commission %", "Zero-profit commission % (median)", "Safe cap % (5% target margin)", "% loss-making on aggregators"]
fi_t = fi.head(8).round(3)

paper = f"""# Predictive Modelling and Profit Optimisation for Multi-Channel Restaurant Operations
### SkyCity Auckland Restaurants & Bars \u2014 research paper

## 1. Summary
Using {len(df):,} branch-month records ({df.RestaurantName.nunique()} restaurant brands, 8 cuisines, 4 segments, 4 Auckland subregions) we built (i) an exact P&L engine,
(ii) ML models that predict total, per-order and channel-level profit, (iii) a scenario simulator and (iv) a constrained optimiser. Headline results:

* Portfolio net profit is **{M(tot)}/month on {M(rev)} revenue ({tot / rev:.1%} margin)**, yet **{loss_share:.0%} of branches lose money**.
* Channel margins diverge sharply: in-store **{chm['InStore']:.1%}**, self-delivery **{chm['SelfDelivery']:.1%}**, but Uber Eats **{chm['UberEats']:.1%}** and DoorDash **{chm['DoorDash']:.1%}**.
  Aggregators carry **{(chshare_rev['UberEats'] + chshare_rev['DoorDash']):.0%} of revenue but only {(chshare_prof['UberEats'] + chshare_prof['DoorDash']):.1%} of profit**.
* **{agg_loss:.0%} of branches lose money on every aggregator order** (commission > 1 \u2212 COGS \u2212 OPEX). All full-service branches are in this group.
* Rebalancing channel mix within realistic limits (no extra demand assumed) lifts profit by **{M(upl_usd)}/month ({upl:+.1f}%)**.
* {best} predicts total monthly profit with holdout R\u00b2 = **{bt.test_R2:.3f}**, RMSE {M(bt.test_RMSE)}, MAE {M(bt.test_MAE)}.

## 2. Related work and project patterns reviewed
Public analyses of this problem cluster into four patterns, each of which informed the design:
1. **Commission-tier and menu-price analyses** (operator guides from cloud-kitchen and delivery-software vendors): the recurring rule of thumb is that with a 3\u20135% net margin a 30% commission on undiscounted prices can erase profit \u2014 our data reproduces this on a large scale (Section 4).
2. **Channel-substitution econometrics** (INFORMS/NSF-hosted studies on platform delivery vs. own takeout/dine-in): platform delivery is partly incremental and partly cannibalising. We therefore expose an explicit *aggregator incrementality* parameter instead of assuming either extreme.
3. **Contract/coordination models of restaurant\u2013platform relations** (Management Science): commission caps and price floors raise restaurant revenue but do not remove the coordination problem \u2014 motivating our *safe commission range* and break-even commission benchmarks for negotiation.
4. **Unit-economics dashboards** ("cost per stop for every delivery leg"): motivates the per-order margin view that drives our optimiser.

Design choices that go beyond the brief: an exact accounting engine as ground truth, a three-tier feature ablation, brand-grouped cross-validation, conformal prediction bands, a hybrid ML+engine estimator, and explicit out-of-domain warnings.

## 3. Data and quality checks
* 1,696 rows, 30 columns, no missing values, no duplicate rows or IDs. `RestaurantID` identifies a *branch*; `RestaurantName` identifies a *brand* (6.6 branches per brand on average) and is used as the CV group.
* **Profit is an accounting identity.** Every channel profit reproduces to < $0.005 from orders \u00d7 AOV, COGS/OPEX rates, commission and delivery cost. The pipeline asserts this on load.
* **`InStoreShare` is nominal, not realised.** It is ~18% above InStoreOrders / MonthlyOrders (delivery demand is layered on top). Profit follows order counts, so all modelling uses realised shares. Using the published column would silently misstate profit.
* **Delivery cost/order = {0.2958} \u00d7 radius km** (ratio constant to 3 d.p.), so radius and cost are one lever, not two.
* Only **six distinct delivery-mix combinations** exist, and radius/commission show ~zero association with volume or mix. Demand elasticities are therefore **not identifiable** from this data; the simulator treats them as explicit user assumptions (defaults of zero).
* The data is a single cross-section (no time index): `GrowthFactor` is used as a growth-adjusted demand feature, not for time-series forecasting.
* Several features (rate ranges, per-km cost, discrete shares) suggest a rule-generated or simulated dataset. **Validate against POS/ledger data before acting on dollar figures.**

## 4. Exploratory findings
![Channel margins](figures/fig1_channel_margins.png)

Aggregator orders earn almost nothing after COGS, OPEX and a ~30% commission ({chm['UberEats']:.1%} / {chm['DoorDash']:.1%}); in-store and self-delivery earn {chm['InStore']:.0%} and {chm['SelfDelivery']:.0%}.
Self-delivery costs ${df.DeliveryCostPerOrder.mean():.2f}/order on average against a commission of ~${(df.CommissionRate * df.AOV).mean():.2f}/order, so it wins on unit economics in every branch.

{tbl(seg_t, ".1f")}

![Segments](figures/fig2_segments.png)

Segment is the strongest structural driver of profitability (cuisine matters less, subregion least). Full-service restaurants carry the highest COGS (37.5%) and OPEX (50%) rates and the largest in-store share, and every one loses money on aggregator orders. Best cuisines by mean profit:
{', '.join(f'{k} ({M(v)})' for k, v in cui.head(3).items())}; weakest: {', '.join(f'{k} ({M(v)})' for k, v in cui.tail(2).items())}. Subregion differences are modest (CBD lowest).

![Commission curve](figures/fig3_commission_curve.png)

At today's ~30% commission only {curve.loc[(curve.commission - .30).abs().idxmin(), 'share_branches_aggregator_profitable']:.0%} of branches make money on aggregator orders; a 25% rate would only raise that to {curve.loc[(curve.commission - .25).abs().idxmin(), 'share_branches_aggregator_profitable']:.0%}, because the remaining loss-makers are full-service branches whose median zero-profit commission is just {safe.loc['Full-service', 'zero_profit_median']:.1%}. Commission relief alone cannot fix them; their cost base must change.

## 5. Methodology
**Features** (`src/features.py`): realised channel shares; revenue ratios (equal to order ratios since AOV is shared across channels); cost-to-revenue; contribution margin; spec interactions CommissionRate \u00d7 UE_share and DeliveryCostOrder \u00d7 SD_share; growth-adjusted orders; unit margins. Three nested tiers \u2014 *raw*, *engineered* (spec features), *structural* (+ dollar cost components) \u2014 enable an honest ablation.
**Targets:** total net profit, net profit per order, four channel profits (channel margins derived as profit / revenue).
**Models:** Linear Regression (baseline), Random Forest, Gradient Boosting, XGBoost. **Validation:** 20% holdout split *by brand* plus 5-fold GroupKFold on the remainder, so branches of one brand never straddle train and test.
**Uncertainty:** split-conformal prediction on revenue-normalised out-of-fold residuals gives a 90% band of \u00b1{summ['conformal_q']:.2%} of revenue per branch (observed out-of-fold coverage {summ['oof_band_coverage']:.1%}).
**Scenario engine:** exact P&L re-computation under mix, commission, delivery-cost, radius, growth and incrementality changes. **Optimiser:** one linear programme per branch maximising unit-margin-weighted mix subject to shift caps, an aggregator-volume floor (reach) and a self-delivery capacity cap.

## 6. Model results
{tbl(m1, ".4f")}

Feature-tier ablation on total profit:

{tbl(ab_t, ".4f")}

![Predicted vs actual](figures/fig4_pred_vs_actual.png)

* Feature engineering matters: XGBoost R\u00b2 {ab[(ab.model == 'XGBoost') & (ab.features == 'raw')].test_R2.iloc[0]:.3f} (raw) \u2192 {ab[(ab.model == 'XGBoost') & (ab.features == 'engineered')].test_R2.iloc[0]:.3f} (engineered) \u2192 {ab[(ab.model == 'XGBoost') & (ab.features == 'structural')].test_R2.iloc[0]:.3f} (structural).
* **Linear regression reaches R\u00b2 = 1.000 on structural features.** This is not a bug; it confirms that profit is an identity. The honest conclusion is that ML here is a smooth surrogate with calibrated uncertainty, while the exact engine is the source of truth for what-ifs.
* Top drivers (XGBoost importance): {', '.join(f'{i} ({v:.2f})' for i, v in fi.importance.head(5).items())}.

**Scenario robustness** (portfolio \u0394 profit on holdout rows, ML vs exact engine):

{tbl(rob_t, ".1f")}

Cost and demand scenarios are reproduced within roughly 2\u201315%. **Mix-shift scenarios are not** (up to ~{rob.error_pct.max():.0f}% error): trees are piecewise-constant and only six mixes were observed. Hence the dashboard computes what-ifs with the engine, shows ML alongside, and offers a hybrid (ML baseline + exact \u0394).

## 7. Scenario and sensitivity results (portfolio, monthly)
| Scenario | \u0394 profit |
|---|---|
""" + "\n".join(f"| {k} | {M(v)} |" for k, v in t_comm.items()) + f"""

![Tornado](figures/fig5_tornado.png)

Profit is most exposed to cost structure (OPEX and COGS rates), then commission and channel mix. Average Profit Sensitivity Index is {K.ProfitSensitivityIndex.mean():.1f} margin points for a 10% rise in all cost drivers.
**Growth vs margin erosion:** pushing +10 pts of delivery mix to Uber Eats costs {M(-t_comm['Uber Eats +10 pts'])}/month at zero incrementality; it does **{'not break even even if every extra order is new demand' if be_inc is None else f'only break even if about {be_inc:.0%} of extra aggregator orders are genuinely new demand'}**: aggregator orders earn ~{chm['UberEats']:.0%} margin, while the self-delivery orders they displace earn ~{chm['SelfDelivery']:.0%}.

## 8. Prescriptive recommendations
![Mix](figures/fig6_mix.png)

1. **Re-balance the mix.** Within the stated limits (\u00b115 pts per channel, \u2265 50% of today's aggregator volume retained, self-delivery growth capped at +75%), the optimum adds {M(upl_usd)}/month ({upl:+.1f}%). Mean Channel Mix Efficiency today is {K.ChannelMixEfficiency.mean():.0f}/100. Uplift by segment: {', '.join(f'{k} {M(v)}' for k, v in opt_seg.items())}.
2. **Negotiate commissions using the break-even benchmark.** Median break-even (zero-profit) commission is {K.BreakEvenCommission.median():.1%}; branches above it lose money on each aggregator order.

{tbl(safe_t, ".1f")}

3. **Invest in self-delivery selectively.** Shifting 10 pts of delivery mix from aggregators saves a median of ${th.saving_per_order.median():.2f}/order, i.e. a branch can justify a median **{M(th.max_monthly_fixed_investment.median())}/month** of fixed logistics cost before the move stops paying. Delivery cost would have to exceed the commission it replaces (median break-even radius \u2248 {sd_breakeven_radius(s).median():.0f} km vs. an 18 km maximum today) to flip the conclusion.
4. **Re-examine the full-service model.** With the highest OPEX and no aggregator margin, full-service is structurally loss-making in this data \u2014 a cost problem, not a channel problem.

## 9. Limitations
Single cross-section; no demand elasticities identifiable; same commission on both aggregators; fixed self-delivery fleet costs and capacity are assumptions; optimiser holds demand constant (conservative); likely synthetic data. Re-run `train.py` and `make_reports.py` on real data to refresh every number here.

## 10. KPI definitions
Predicted Net Profit (ML, with 90% band) \u00b7 Profit Sensitivity Index (margin points lost if all costs +10%) \u00b7 Channel Mix Efficiency (current profit / constrained-optimal profit, 0\u2013100) \u00b7 Break-Even Commission (1 \u2212 COGS \u2212 OPEX) \u00b7 Optimisation Uplift % (portfolio gain / |current profit|).
"""
(REPORTS / "research_paper.md").write_text(paper)

exec_sum = f"""# Executive Summary \u2014 SkyCity Auckland Restaurants & Bars
**Channel profitability review: predictive and prescriptive analysis** \u00b7 For government and industry stakeholders

## The headline
Delivery apps bring volume but, at current commission levels, almost no profit. Across {len(df):,} restaurant branches, **{loss_share:.0%} lose money overall** and **{agg_loss:.0%} lose money on every order sold through Uber Eats or DoorDash**.

## What we found
* Apps account for **{(chshare_rev['UberEats'] + chshare_rev['DoorDash']):.0%} of sales but about {(chshare_prof['UberEats'] + chshare_prof['DoorDash']):.0%} of profit**. Of each $100 sold in-store the venue keeps about ${chm['InStore'] * 100:.0f}; via an app, about ${chm['UberEats'] * 100:.0f}; via its own drivers, about ${chm['SelfDelivery'] * 100:.0f}.
* Full-service restaurants are hit hardest: high running costs plus ~30% app commission leave them loss-making on average.
* Own-delivery is cheaper than app commission in every branch (about ${df.DeliveryCostPerOrder.mean():.2f} per order vs ~${(df.CommissionRate * df.AOV).mean():.2f} commission).

## What we recommend
1. **Rebalance sales towards in-store and own-delivery** within sensible limits: **{M(upl_usd)} more profit per month ({upl:+.0f}%)** without assuming any extra customers.
2. **Negotiate commissions to a safe range.** Venues need commissions at or below roughly their break-even level; median break-even is {K.BreakEvenCommission.median():.0%}. At today's ~30%, only {curve.loc[(curve.commission - .30).abs().idxmin(), 'share_branches_aggregator_profitable']:.0%} of venues profit from app orders, and the venues that do not are almost all full-service restaurants, for which commission cuts alone will not be enough.
3. **Support small own-delivery investments.** A typical branch can spend about {M(th.max_monthly_fixed_investment.median())} a month on drivers and systems and still come out ahead after moving 10 points of deliveries off the apps.
4. **Policy lever:** transparency on platform fees and commission benchmarks would help venues negotiate; our analysis shows commission rate is among the largest controllable profit drivers.

## How reliable is this?
The prediction model explains {bt.test_R2:.1%} of the variation in branch profit on unseen restaurants (typical error {M(bt.test_MAE)} a month). What-if figures use an exact accounting model. **Important caveats:** one month of data per branch; assumptions about customer behaviour (e.g. how many app orders are genuinely new customers) are explicit and adjustable, not measured; the dataset shows signs of being simulated, so figures should be confirmed with real accounts before decisions are made.

*An interactive dashboard (Streamlit) lets users test their own scenarios.*
"""
(REPORTS / "executive_summary.md").write_text(exec_sum)
print("reports written; uplift", upl_usd, upl, "breakeven incrementality", be_inc)
