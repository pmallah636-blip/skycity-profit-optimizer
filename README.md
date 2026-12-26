# SkyCity Auckland: Channel Profit Intelligence

Predictive + prescriptive analytics for multi-channel restaurant operations
(Uber Eats / DoorDash / self-delivery / in-store). Built from `data/SkyCity_Auckland_Restaurants___Bars.csv`.

## Folder layout
```
data/raw/          original CSV (never modified)
data/processed/    skycity_clean.csv, quality_report.json, data_dictionary.csv   <- python make_data.py
src/               data, cleaning, accounting engine, features, models, simulate, optimize, kpis
dashboard/         theme.py (design tokens + CSS), components.py, state.py, insights.py, views/ (one file per tab)
artifacts/         trained models, metrics, branch KPIs
reports/           research_paper.md, executive_summary.md, figures/
tests/             unit tests + app smoke test
app.py             Streamlit entry point
```

## Quick start (Windows: double-click `run_app.bat`)
```bash
pip install -r requirements.txt
python make_data.py          # raw -> clean data + quality report
python train.py all          # ~5 min: ablation, model comparison, deployables, KPIs (or run stages separately)
python make_reports.py       # figures + research paper + executive summary (numbers generated, never hand-typed)
streamlit run app.py         # dashboard
pytest -q                    # 11 tests
```
Pre-trained artifacts are included in `artifacts/`, so `streamlit run app.py` works immediately.

## Architecture
| Module | Responsibility |
|---|---|
| `src/data.py` | Load, validate accounting identities (fails loudly), derive realised shares & targets |
| `src/accounting.py` | **Exact P&L engine** (ground truth) + break-even benchmarks |
| `src/features.py` | Three nested feature tiers: raw, engineered (spec), structural |
| `src/models.py` | LR / RF / GBR / XGBoost, brand-grouped CV, conformal bands |
| `src/simulate.py` | Scenario engine, sweeps, grids, tornado |
| `src/optimize.py` | Per-branch LP, safe commission ranges, self-delivery investment threshold |
| `src/kpis.py` | Predicted profit, Profit Sensitivity Index, Channel Mix Efficiency, break-even commission, uplift |
| `app.py` | Streamlit: dashboard, what-if, sensitivity, optimisation, model diagnostics |

## Design decisions (and why)
1. **Profit is an accounting identity in this data** (errors < $0.005), so the exact engine runs what-ifs and optimisation; ML provides prediction, uncertainty and a smooth surrogate. Linear regression on structural features hits R²=1.000, which is reported, not hidden.
2. **`InStoreShare` is nominal**, ~18% above realised order share. The pipeline uses realised shares.
3. **Brand-grouped CV** (`RestaurantName`) prevents leakage across branches of one brand.
4. **Conformal 90% bands**, revenue-normalised; observed out-of-fold coverage is ~90%.
5. **Mix-shift what-ifs are not learnable by trees** here (only 6 discrete mixes observed). The app flags ML/engine disagreement and offers a hybrid estimate.
6. **Elasticities are assumptions, not estimates** (radius->demand, aggregator incrementality). Defaults are 0; sliders expose them.
7. **Out-of-domain warnings** when a scenario leaves the training range.

## Limitations
Single cross-section; likely simulated data; identical commission for both aggregators; fleet fixed costs unknown. Re-train on real POS data before acting on dollar figures.
