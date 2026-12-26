"""Design tokens, global CSS and Plotly styling. One place to re-skin the whole app."""
from __future__ import annotations
import plotly.graph_objects as go

P = dict(bg="#f4f1ea", panel="#ebe6da", card="#ffffff", card2="#faf8f3", line="#ddd7c9", text="#1d2733", muted="#6b7685",
         teal="#1f6f5c", green="#4a8f5f", blue="#2f5f8f", amber="#c98a1b", red="#b5462f", purple="#6b5b95", pink="#a8577e", ink="#1d2733")
CH = ["InStore", "UberEats", "DoorDash", "SelfDelivery"]
CH_LABEL = {"InStore": "In-store", "UberEats": "Uber Eats", "DoorDash": "DoorDash", "SelfDelivery": "Self-delivery"}
CH_COLOR = {"InStore": P["blue"], "UberEats": P["green"], "DoorDash": P["red"], "SelfDelivery": P["amber"]}
CH_COLOR_L = {CH_LABEL[k]: v for k, v in CH_COLOR.items()}
SEG_COLOR = {"Cafe": P["teal"], "QSR": P["blue"], "Full-service": P["red"], "Ghost Kitchen": P["amber"]}
SEQ = [P["teal"], P["blue"], P["amber"], P["red"], P["purple"], P["green"], P["pink"], "#8a8f98"]


def money(x: float, short: bool = True) -> str:
    sign = "-" if x < 0 else ""; a = abs(x)
    if short and a >= 1e6: return f"{sign}${a / 1e6:,.2f}M"
    if short and a >= 1e4: return f"{sign}${a / 1e3:,.1f}K"
    return f"{sign}${a:,.0f}"


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


CSS = f"""
<style>
:root {{ --bg:{P['bg']}; --panel:{P['panel']}; --card:{P['card']}; --line:{P['line']}; --text:{P['text']}; --muted:{P['muted']}; --accent:{P['teal']}; }}
.stApp {{ background: var(--bg); color: var(--text); }}
header[data-testid="stHeader"] {{ background: transparent; height: 2.2rem; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1650px; }}
h1,h2,h3,h4,p,label,span,div {{ font-feature-settings: "tnum" 1; }}
[data-testid="stMarkdownContainer"] h3 {{ font-family: Georgia, 'Times New Roman', serif; font-weight:600; color:var(--text); letter-spacing:0; }}

/* sidebar */
[data-testid="stSidebar"] {{ background: var(--panel); border-right:1px solid var(--line); }}
.sb-title {{ font-family: Georgia, serif; font-weight:600; font-size:1.15rem; color:var(--text); }}
.sb-sub {{ color:var(--muted); font-size:.76rem; margin-bottom:.7rem; }}
span[data-baseweb="tag"] {{ background: var(--accent) !important; color:#fff !important; border-radius:6px !important; font-weight:500; }}
span[data-baseweb="tag"] span {{ color:#fff !important; }}
div[data-baseweb="select"] > div {{ background: #fff !important; border-color: var(--line) !important; border-radius:8px !important; }}

/* header band */
.hero {{ position:relative; border-radius:10px; padding:24px 30px 20px; margin-bottom:18px; background:{P['ink']}; border-bottom:4px solid #c98a1b; }}
.hero h1 {{ margin:0; font-family: Georgia, 'Times New Roman', serif; font-size:1.7rem; font-weight:600; color:#f6f1e6; letter-spacing:.2px; }}
.hero p {{ margin:.4rem 0 0; color:#b8c0cc; font-size:.9rem; }}
.hero .chip {{ position:absolute; right:28px; top:24px; color:#d8dde5; font-size:.82rem; border:1px solid rgba(255,255,255,.25); border-radius:6px; padding:6px 12px; }}
.hero .tags {{ margin-top:12px; display:flex; gap:18px; flex-wrap:wrap; }}
.hero .tag {{ font-size:.74rem; color:#9fb0c3; letter-spacing:.04em; text-transform:uppercase; }}
.hero .tag:not(:last-child):after {{ content:"/"; margin-left:18px; color:#566274; }}

/* KPI tiles */
.kpi {{ border-radius:10px; padding:14px 16px 12px; height:112px; background:var(--card); border:1px solid var(--line); border-top:3px solid var(--c2); }}
.kpi .l {{ font-size:.7rem; letter-spacing:.07em; text-transform:uppercase; color:var(--muted); font-weight:600; }}
.kpi .v {{ font-size:1.75rem; font-weight:700; color:var(--text); margin-top:6px; line-height:1.1; }}
.kpi .s {{ font-size:.78rem; color:var(--muted); margin-top:6px; }}
.kpi .s b.up {{ color:{P['green']}; }} .kpi .s b.down {{ color:{P['red']}; }}

/* cards */
[class*="st-key-card"] {{ background: var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px 8px; }}
.ct {{ font-weight:600; font-size:.95rem; color:var(--text); margin-bottom:1px; }}
.cs {{ font-size:.76rem; color:var(--muted); margin-bottom:6px; }}

/* insights */
.ins {{ border-radius:8px; padding:11px 14px; margin-bottom:9px; background:var(--card); border:1px solid var(--line); border-left:3px solid var(--c); }}
.ins .h {{ font-size:.68rem; letter-spacing:.08em; text-transform:uppercase; color:var(--c); font-weight:700; }}
.ins .t {{ font-size:.84rem; color:#3a4656; margin-top:3px; line-height:1.4; }}
.ins .t b {{ color:var(--text); }}
.sidehead {{ font-weight:700; letter-spacing:.08em; font-size:.72rem; color:var(--muted); text-transform:uppercase; margin:2px 0 10px; }}

/* tabs */
[data-baseweb="tab-list"] {{ gap:4px; border-bottom:1px solid var(--line); }}
button[data-baseweb="tab"] {{ background:transparent; padding:10px 16px; color:var(--muted); font-weight:600; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color:var(--text); }}
[data-baseweb="tab-highlight"] {{ background: var(--accent) !important; height:3px !important; }}

/* misc */
.pill {{ display:inline-block; padding:2px 9px; border-radius:4px; font-size:.72rem; font-weight:700; }}
.pill.ok {{ background:#e3efe6; color:{P['green']}; }} .pill.warn {{ background:#f6ead0; color:{P['amber']}; }} .pill.bad {{ background:#f3ddd7; color:{P['red']}; }}
.reco {{ display:flex; gap:14px; padding:13px 16px; border-radius:8px; background:var(--card); border:1px solid var(--line); margin-bottom:9px; }}
.reco .n {{ min-width:28px; height:28px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:700; color:#fff; background:{P['ink']}; font-size:.85rem; }}
.reco .b {{ font-size:.88rem; color:#3a4656; line-height:1.45; }} .reco .b b {{ color:var(--text); }}
.foot {{ text-align:center; color:var(--muted); font-size:.74rem; margin-top:26px; }}
div[data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:8px; overflow:hidden; }}
.stSlider [data-baseweb="slider"] div[role="slider"] {{ background:var(--accent) !important; box-shadow:none; }}
</style>
"""


def style(fig: go.Figure, height: int = 310, legend: bool = False, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=28 if title else 10, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=P["muted"], size=12, family="Inter, Segoe UI, Roboto, sans-serif"), showlegend=legend,
        legend=dict(orientation="h", y=-0.18, font=dict(size=11, color=P["muted"]), bgcolor="rgba(0,0,0,0)"),
        colorway=SEQ, hoverlabel=dict(bgcolor="#ffffff", bordercolor=P["line"], font=dict(color=P["text"])),
        title=dict(text=title, font=dict(size=13, color=P["text"])) if title else None,
    )
    fig.update_xaxes(gridcolor="rgba(29,39,51,.07)", zerolinecolor="rgba(29,39,51,.22)", linecolor=P["line"])
    fig.update_yaxes(gridcolor="rgba(29,39,51,.07)", zerolinecolor="rgba(29,39,51,.22)", linecolor=P["line"])
    return fig
