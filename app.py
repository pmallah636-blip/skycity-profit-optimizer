"""SkyCity Auckland — Channel Profit Intelligence.   Run:  streamlit run app.py"""
import streamlit as st
from dashboard import components as ui, theme
from dashboard.state import get_assets, make_scope
from dashboard.views import channels, data_quality, models_lab, optimizer, overview, sensitivity, whatif

st.set_page_config(page_title="SkyCity Channel Profit Intelligence", layout="wide", initial_sidebar_state="expanded")
ui.inject_css(theme.CSS)
a = get_assets(); df = a.df

# ------------------------------------------------------------------ sidebar filters
with st.sidebar:
    st.markdown('<div class="sb-title">Filters</div><div class="sb-sub">Every figure recalculates on the filtered data</div>', unsafe_allow_html=True)
    mode = st.radio("Analyse", ["Portfolio / segment", "Single branch"], horizontal=True, label_visibility="collapsed")
    single = mode == "Single branch"
    if single:
        rid = st.selectbox("Restaurant ID", df.RestaurantID.sort_values().tolist())
        mask = df.RestaurantID == rid; r = df[mask].iloc[0]
        st.caption(f"**{r.RestaurantName}** · {r.CuisineType} · {r.Segment} · {r.Subregion}")
    else:
        seg = st.multiselect("Segment", sorted(df.Segment.unique()), default=sorted(df.Segment.unique()))
        cui = st.multiselect("Cuisine type", sorted(df.CuisineType.unique()), default=sorted(df.CuisineType.unique()))
        sub = st.multiselect("Subregion", sorted(df.Subregion.unique()), default=sorted(df.Subregion.unique()))
        lo, hi = int(round(df.CommissionRate.min() * 100)), int(round(df.CommissionRate.max() * 100))
        cr = st.slider("Commission rate", lo, hi, (lo, hi), format="%d%%")
        mask = df.Segment.isin(seg) & df.CuisineType.isin(cui) & df.Subregion.isin(sub) & (df.CommissionRate * 100).round().between(*cr)
    if mask.sum() == 0:
        st.error("No branches match these filters."); st.stop()
    st.metric("Branches in scope", f"{int(mask.sum()):,}")
    st.caption("What-if, sensitivity and optimiser tabs run on this scope.")

sc = make_scope(a, mask, single)
ui.hero("SkyCity Auckland · Channel Profit Intelligence",
        "Predictive & prescriptive analytics for multi-channel restaurant operations — in-store, Uber Eats, DoorDash and self-delivery",
        f"Dec 2026 &nbsp;|&nbsp; {int(mask.sum()):,} branches", ["XGBoost model", "Exact P&amp;L engine", "90% confidence bands", "Linear-programme optimiser"])

tabs = st.tabs(["Dashboard", "Channel analysis", "What-if simulator", "Sensitivity", "Optimiser", "Model lab", "Data quality"])
for t, v in zip(tabs, [overview, channels, whatif, sensitivity, optimizer, models_lab, data_quality]):
    with t: v.render(a, sc)
st.markdown('<div class="foot">SkyCity Channel Profit Intelligence · built with Streamlit, scikit-learn, XGBoost &amp; Plotly · figures are model-based estimates, validate against real accounts before acting</div>', unsafe_allow_html=True)
