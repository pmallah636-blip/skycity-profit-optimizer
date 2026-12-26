from __future__ import annotations
import pandas as pd, plotly.express as px, streamlit as st
from src.config import PROCESSED, RAW_PATH
from ..components import card, kpi_row, pill
from ..state import Assets, Scope
from ..theme import P, style


def render(a: Assets, sc: Scope) -> None:
    q = a.quality; clean = pd.read_csv(PROCESSED / "skycity_clean.csv"); raw = pd.read_csv(RAW_PATH)
    kpi_row([dict(label="Rows (raw → clean)", value=f"{q['rows_raw']:,} → {q['rows_clean']:,}", sub="no rows dropped", icon="🧾", c1="rgba(78,161,255,.28)", c2=P["blue"]),
             dict(label="Columns (raw → clean)", value=f"{q['columns_raw']} → {q['columns_clean']}", sub="derived targets & flags added", icon="🧱", c1="rgba(25,211,176,.28)", c2=P["teal"]),
             dict(label="Missing / duplicate", value=f"{q['missing_cells']} / {q['duplicate_rows']}", sub="cells / rows", icon="🧹", c1="rgba(46,229,157,.26)", c2=P["green"]),
             dict(label="Accounting identities", value="PASS" if q["identities_pass"] else "FAIL", sub="all within $0.005", icon="✅", c1="rgba(155,123,255,.28)", c2=P["purple"])])
    st.write("")
    c1, c2 = st.columns([1.1, 1])
    with c1, card("Validation checks", "Range checks against the project brief"):
        rows = [{"Check": k, "Observed": f"{v['min']:.2f} – {v['max']:.2f}", "Brief": f"{v['spec'][0]} – {v['spec'][1]}", "Status": "PASS" if v["pass"] else "REVIEW"} for k, v in q["range_checks"].items()]
        rows.append({"Check": "CommissionRate (not documented)", "Observed": f"{q['commission_range'][0]:.0%} – {q['commission_range'][1]:.0%}", "Brief": "—", "Status": "INFO"})
        for k, v in q["identity_max_abs_error"].items(): rows.append({"Check": f"identity · {k}", "Observed": f"max err {v:.4f}", "Brief": "< 0.01", "Status": "PASS" if v < .01 else "FAIL"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=380)
    with c2, card("Outliers & extreme margins", "Flagged, never silently dropped"):
        o = q["outliers"]
        st.markdown(f"{pill('IQR 1.5×', 'ok')} **{o['margin_iqr_1.5']}** branches outside fences ({o['fences_1.5'][0]:.0%} … {o['fences_1.5'][1]:.0%}) &nbsp; {pill('IQR 3×', 'ok')} **{o['margin_iqr_3.0']}** extreme", unsafe_allow_html=True)
        f = px.histogram(clean, x="NetMargin", color="ProfitStatus", nbins=50, color_discrete_map={"Profitable": P["green"], "Break-even": P["amber"], "Loss-making": P["red"]})
        f.update_xaxes(tickformat=".0%"); st.plotly_chart(style(f, 260, legend=True), width="stretch")
        st.caption(o["policy"])
        n = q["inconsistent_nominal_instore_share"]
        st.warning(f"**InStoreShare caveat:** published mean {n['mean_nominal']:.1%} vs realised {n['mean_realised']:.1%}. Models use realised shares.")
    t1, t2, t3, t4 = st.tabs(["Raw data", "Clean data", "Data dictionary", "Downloads"])
    with t1: st.dataframe(raw, width="stretch", height=360)
    with t2: st.dataframe(clean, width="stretch", height=360)
    with t3: st.dataframe(pd.read_csv(PROCESSED / "data_dictionary.csv"), hide_index=True, width="stretch", height=360)
    with t4:
        c = st.columns(4)
        c[0].download_button("Download Clean data (CSV)", clean.to_csv(index=False), "skycity_clean.csv", "text/csv")
        c[1].download_button("Download Raw data (CSV)", raw.to_csv(index=False), "skycity_raw.csv", "text/csv")
        c[2].download_button("Download Branch KPIs (CSV)", a.K.to_csv(index=False), "branch_kpis.csv", "text/csv")
        c[3].download_button("Download Filtered scope KPIs", sc.k.to_csv(index=False), "scope_kpis.csv", "text/csv")
