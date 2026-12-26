# Predictive Modelling and Profit Optimisation for Multi-Channel Restaurant Operations
### SkyCity Auckland Restaurants & Bars — research paper

## 1. Summary
Using 1,696 branch-month records (256 restaurant brands, 8 cuisines, 4 segments, 4 Auckland subregions) we built (i) an exact P&L engine,
(ii) ML models that predict total, per-order and channel-level profit, (iii) a scenario simulator and (iv) a constrained optimiser. Headline results:

* Portfolio net profit is **$7,866,306/month on $77,739,307 revenue (10.1% margin)**, yet **24% of branches lose money**.
* Channel margins diverge sharply: in-store **26.8%**, self-delivery **22.9%**, but Uber Eats **0.8%** and DoorDash **0.9%**.
  Aggregators carry **61% of revenue but only 5.2% of profit**.
* **32% of branches lose money on every aggregator order** (commission > 1 − COGS − OPEX). All full-service branches are in this group.
* Rebalancing channel mix within realistic limits (no extra demand assumed) lifts profit by **$2,236,192/month (+28.4%)**.
* XGBoost predicts total monthly profit with holdout R² = **0.994**, RMSE $481, MAE $355.

## 2. Related work and project patterns reviewed
Public analyses of this problem cluster into four patterns, each of which informed the design:
1. **Commission-tier and menu-price analyses** (operator guides from cloud-kitchen and delivery-software vendors): the recurring rule of thumb is that with a 3–5% net margin a 30% commission on undiscounted prices can erase profit — our data reproduces this on a large scale (Section 4).
2. **Channel-substitution econometrics** (INFORMS/NSF-hosted studies on platform delivery vs. own takeout/dine-in): platform delivery is partly incremental and partly cannibalising. We therefore expose an explicit *aggregator incrementality* parameter instead of assuming either extreme.
3. **Contract/coordination models of restaurant–platform relations** (Management Science): commission caps and price floors raise restaurant revenue but do not remove the coordination problem — motivating our *safe commission range* and break-even commission benchmarks for negotiation.
4. **Unit-economics dashboards** ("cost per stop for every delivery leg"): motivates the per-order margin view that drives our optimiser.

Design choices that go beyond the brief: an exact accounting engine as ground truth, a three-tier feature ablation, brand-grouped cross-validation, conformal prediction bands, a hybrid ML+engine estimator, and explicit out-of-domain warnings.

## 3. Data and quality checks
* 1,696 rows, 30 columns, no missing values, no duplicate rows or IDs. `RestaurantID` identifies a *branch*; `RestaurantName` identifies a *brand* (6.6 branches per brand on average) and is used as the CV group.
* **Profit is an accounting identity.** Every channel profit reproduces to < $0.005 from orders × AOV, COGS/OPEX rates, commission and delivery cost. The pipeline asserts this on load.
* **`InStoreShare` is nominal, not realised.** It is ~18% above InStoreOrders / MonthlyOrders (delivery demand is layered on top). Profit follows order counts, so all modelling uses realised shares. Using the published column would silently misstate profit.
* **Delivery cost/order = 0.2958 × radius km** (ratio constant to 3 d.p.), so radius and cost are one lever, not two.
* Only **six distinct delivery-mix combinations** exist, and radius/commission show ~zero association with volume or mix. Demand elasticities are therefore **not identifiable** from this data; the simulator treats them as explicit user assumptions (defaults of zero).
* The data is a single cross-section (no time index): `GrowthFactor` is used as a growth-adjusted demand feature, not for time-series forecasting.
* Several features (rate ranges, per-km cost, discrete shares) suggest a rule-generated or simulated dataset. **Validate against POS/ledger data before acting on dollar figures.**

## 4. Exploratory findings
![Channel margins](figures/fig1_channel_margins.png)

Aggregator orders earn almost nothing after COGS, OPEX and a ~30% commission (0.8% / 0.9%); in-store and self-delivery earn 27% and 23%.
Self-delivery costs $3.12/order on average against a commission of ~$11.56/order, so it wins on unit economics in every branch.

| Segment       |   Branches |   Mean profit $/mo |   Median net margin % |   In-store % of orders |   % loss-making |   % losing on aggregators |
|:--------------|-----------:|-------------------:|----------------------:|-----------------------:|----------------:|--------------------------:|
| Cafe          |      504.0 |             7482.0 |                  15.9 |                   18.0 |             0.0 |                       8.0 |
| Full-service  |      452.0 |            -2880.0 |                  -6.0 |                   25.0 |            90.0 |                     100.0 |
| Ghost Kitchen |      197.0 |             9051.0 |                  21.9 |                    6.0 |             0.0 |                       0.0 |
| QSR           |      543.0 |             6656.0 |                  14.8 |                   15.0 |             0.0 |                       8.0 |

![Segments](figures/fig2_segments.png)

Segment is the strongest structural driver of profitability (cuisine matters less, subregion least). Full-service restaurants carry the highest COGS (37.5%) and OPEX (50%) rates and the largest in-store share, and every one loses money on aggregator orders. Best cuisines by mean profit:
Pizza ($7,305), Burgers ($6,207), Chinese ($4,643); weakest: Indian ($3,438), Kebabs/Mediterranean ($2,198). Subregion differences are modest (CBD lowest).

![Commission curve](figures/fig3_commission_curve.png)

At today's ~30% commission only 70% of branches make money on aggregator orders; a 25% rate would only raise that to 73%, because the remaining loss-makers are full-service branches whose median zero-profit commission is just 12.4%. Commission relief alone cannot fix them; their cost base must change.

## 5. Methodology
**Features** (`src/features.py`): realised channel shares; revenue ratios (equal to order ratios since AOV is shared across channels); cost-to-revenue; contribution margin; spec interactions CommissionRate × UE_share and DeliveryCostOrder × SD_share; growth-adjusted orders; unit margins. Three nested tiers — *raw*, *engineered* (spec features), *structural* (+ dollar cost components) — enable an honest ablation.
**Targets:** total net profit, net profit per order, four channel profits (channel margins derived as profit / revenue).
**Models:** Linear Regression (baseline), Random Forest, Gradient Boosting, XGBoost. **Validation:** 20% holdout split *by brand* plus 5-fold GroupKFold on the remainder, so branches of one brand never straddle train and test.
**Uncertainty:** split-conformal prediction on revenue-normalised out-of-fold residuals gives a 90% band of ±1.49% of revenue per branch (observed out-of-fold coverage 90.1%).
**Scenario engine:** exact P&L re-computation under mix, commission, delivery-cost, radius, growth and incrementality changes. **Optimiser:** one linear programme per branch maximising unit-margin-weighted mix subject to shift caps, an aggregator-volume floor (reach) and a self-delivery capacity cap.

## 6. Model results
|    | model            |   test_RMSE |   test_MAE |   test_R2 |   cv_R2_mean |
|---:|:-----------------|------------:|-----------:|----------:|-------------:|
|  0 | LinearRegression |   2236.6844 |  1583.6497 |    0.8677 |       0.8916 |
|  1 | RandomForest     |    759.2379 |   519.4588 |    0.9848 |       0.9846 |
|  2 | GradientBoosting |    598.3049 |   421.1759 |    0.9905 |       0.9908 |
|  3 | XGBoost          |    481.2923 |   354.7468 |    0.9939 |       0.9926 |

Feature-tier ablation on total profit:

|    | features   | model            |   test_R2 |   test_RMSE |
|---:|:-----------|:-----------------|----------:|------------:|
|  0 | raw        | LinearRegression |    0.8701 |   2215.6160 |
|  1 | raw        | RandomForest     |    0.9596 |   1235.9892 |
|  2 | raw        | GradientBoosting |    0.9843 |    769.7823 |
|  3 | raw        | XGBoost          |    0.9890 |    645.4213 |
|  4 | engineered | LinearRegression |    0.8677 |   2236.6844 |
|  5 | engineered | RandomForest     |    0.9848 |    759.2379 |
|  6 | engineered | GradientBoosting |    0.9905 |    598.3049 |
|  7 | engineered | XGBoost          |    0.9939 |    481.2923 |
|  8 | structural | LinearRegression |    1.0000 |      0.0056 |
|  9 | structural | RandomForest     |    0.9892 |    638.4578 |
| 10 | structural | GradientBoosting |    0.9953 |    420.0068 |
| 11 | structural | XGBoost          |    0.9963 |    375.0845 |

![Predicted vs actual](figures/fig4_pred_vs_actual.png)

* Feature engineering matters: XGBoost R² 0.989 (raw) → 0.994 (engineered) → 0.996 (structural).
* **Linear regression reaches R² = 1.000 on structural features.** This is not a bug; it confirms that profit is an identity. The honest conclusion is that ML here is a smooth surrogate with calibrated uncertainty, while the exact engine is the source of truth for what-ifs.
* Top drivers (XGBoost importance): Segment (0.26), contribution_margin (0.25), agg_unit_margin (0.14), sd_unit_margin (0.10), cost_to_revenue (0.09).

**Scenario robustness** (portfolio Δ profit on holdout rows, ML vs exact engine):

|    | scenario                    |   engine_delta |   ml_delta |   abs_error |   error_pct |
|---:|:----------------------------|---------------:|-----------:|------------:|------------:|
|  0 | Commission -2 pts           |       163130.4 |   159030.0 |      4100.4 |         2.5 |
|  1 | Commission +2 pts           |      -163130.4 |  -152751.6 |     10378.7 |         6.4 |
|  2 | Uber Eats share +10 pts     |      -113817.6 |   -59140.5 |     54677.1 |        48.0 |
|  3 | Uber Eats share -10 pts     |       113817.6 |    91546.1 |     22271.5 |        19.6 |
|  4 | Self-delivery share +10 pts |       240530.7 |   204517.8 |     36013.0 |        15.0 |
|  5 | Delivery cost +20%          |       -45505.8 |   -38539.1 |      6966.7 |        15.3 |
|  6 | Radius +3 km                |       -62649.7 |   -56234.9 |      6414.9 |        10.2 |
|  7 | Demand +5%                  |        64723.8 |    63089.0 |      1634.8 |         2.5 |
|  8 | In-store share +5 pts       |       167303.3 |    97526.0 |     69777.3 |        41.7 |

Cost and demand scenarios are reproduced within roughly 2–15%. **Mix-shift scenarios are not** (up to ~48% error): trees are piecewise-constant and only six mixes were observed. Hence the dashboard computes what-ifs with the engine, shows ML alongside, and offers a hybrid (ML baseline + exact Δ).

## 7. Scenario and sensitivity results (portfolio, monthly)
| Scenario | Δ profit |
|---|---|
| Commission -2 pts | $952,115 |
| Commission +3 pts | -$1,428,173 |
| Uber Eats +10 pts | -$656,688 |
| Self-delivery +10 pts | $1,392,749 |
| Radius +3 km | -$364,366 |
| Demand +5% | $393,315 |

![Tornado](figures/fig5_tornado.png)

Profit is most exposed to cost structure (OPEX and COGS rates), then commission and channel mix. Average Profit Sensitivity Index is 9.0 margin points for a 10% rise in all cost drivers.
**Growth vs margin erosion:** pushing +10 pts of delivery mix to Uber Eats costs $656,688/month at zero incrementality; it does **not break even even if every extra order is new demand**: aggregator orders earn ~1% margin, while the self-delivery orders they displace earn ~23%.

## 8. Prescriptive recommendations
![Mix](figures/fig6_mix.png)

1. **Re-balance the mix.** Within the stated limits (±15 pts per channel, ≥ 50% of today's aggregator volume retained, self-delivery growth capped at +75%), the optimum adds $2,236,192/month (+28.4%). Mean Channel Mix Efficiency today is 62/100. Uplift by segment: Cafe $678,122, Full-service $611,396, Ghost Kitchen $244,822, QSR $701,852.
2. **Negotiate commissions using the break-even benchmark.** Median break-even (zero-profit) commission is 34.7%; branches above it lose money on each aggregator order.

| Segment       |   Branches |   Avg commission % |   Zero-profit commission % (median) |   Safe cap % (5% target margin) |   % loss-making on aggregators |
|:--------------|-----------:|-------------------:|------------------------------------:|--------------------------------:|-------------------------------:|
| Cafe          |      504.0 |               30.0 |                                36.0 |                            28.4 |                            8.3 |
| Full-service  |      452.0 |               30.0 |                                12.4 |                             4.9 |                          100.0 |
| Ghost Kitchen |      197.0 |               30.2 |                                45.0 |                            36.8 |                            0.0 |
| QSR           |      543.0 |               30.0 |                                35.8 |                            28.3 |                            8.1 |

3. **Invest in self-delivery selectively.** Shifting 10 pts of delivery mix from aggregators saves a median of $8.45/order, i.e. a branch can justify a median **$776/month** of fixed logistics cost before the move stops paying. Delivery cost would have to exceed the commission it replaces (median break-even radius ≈ 39 km vs. an 18 km maximum today) to flip the conclusion.
4. **Re-examine the full-service model.** With the highest OPEX and no aggregator margin, full-service is structurally loss-making in this data — a cost problem, not a channel problem.

## 9. Limitations
Single cross-section; no demand elasticities identifiable; same commission on both aggregators; fixed self-delivery fleet costs and capacity are assumptions; optimiser holds demand constant (conservative); likely synthetic data. Re-run `train.py` and `make_reports.py` on real data to refresh every number here.

## 10. KPI definitions
Predicted Net Profit (ML, with 90% band) · Profit Sensitivity Index (margin points lost if all costs +10%) · Channel Mix Efficiency (current profit / constrained-optimal profit, 0–100) · Break-Even Commission (1 − COGS − OPEX) · Optimisation Uplift % (portfolio gain / |current profit|).
