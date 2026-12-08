"""LogPulse UI kit: tokens, CSS and the few building blocks every page uses.

Visual language: white canvas, grey content bands, square corners, bold headlines,
one blue for actions and data. The logo carries the brand red; status colours are
reserved for severity and always come with a text label.
"""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---- Tokens ------------------------------------------------------------------
INK, INK2, INK3 = "#000000", "#4c5257", "#71767c"
BAND, LINE, LINE2 = "#eff1f2", "#e0e2e5", "#c1c7cc"
BLUE, BLUE_DARK = "#007bc0", "#00629a"
GREEN = "#00884a"
FONT = "IBM Plex Sans, Segoe UI, system-ui, sans-serif"
MONO = "IBM Plex Mono, Consolas, monospace"
# severity of an anomaly (always shown with its word)
SEV = {"high": ("#c8001a", "High"), "medium": ("#e86f00", "Medium"), "low": ("#e6a800", "Low")}
# log level lines over time
LEVEL_LINE = {"Info": "#a5abb0", "Warning": "#e6a800", "Error": "#e86f00", "Fatal": "#c8001a"}
# log level as text on white (all >= 4.5:1 contrast)
LEVEL_TEXT = {0: "#5f656b", 1: "#7a5c00", 2: "#a84300", 3: "#b0001a"}

CSS = """
<style>
:root {--ink:#000000; --ink-2:#4c5257; --ink-3:#71767c; --band:#eff1f2; --line:#e0e2e5; --line-2:#c1c7cc;
       --blue:#007bc0; --blue-d:#00629a; --green:#00884a; --mono:"IBM Plex Mono", Consolas, monospace;}
.block-container {max-width:1200px; padding:5rem 2rem 2rem;}
[data-testid="stHeader"] {border-bottom:1px solid var(--line); background:#fff; padding-top:6px;}
[data-testid="stHeader"]::before {content:""; position:absolute; top:0; left:0; right:0; height:6px; z-index:2;
  background:url("/app/static/stripe.png") center / 100% 100% no-repeat;}
[data-testid="stHeader"] img {height:30px !important; max-height:30px; width:auto !important; max-width:none !important;}
a[data-testid="stTopNavLink"] {border-radius:0 !important; padding-left:.9rem !important; padding-right:.9rem !important;}
a[data-testid="stTopNavLink"] span {color:var(--ink) !important; font-weight:500; font-size:.95rem;}
a[data-testid="stTopNavLink"][aria-current="page"], a[data-testid="stTopNavLink"]:has([data-testid="stNavLinkActive"]) {
  box-shadow:inset 0 -3px 0 var(--blue); background:transparent !important;}
*:focus-visible {outline:2px solid var(--blue) !important; outline-offset:2px;}
@media (prefers-reduced-motion: reduce) {* {transition:none !important; animation:none !important;}}

/* hero */
.lp-eyebrow {font-size:.9rem; color:var(--ink-3); margin:0 0 .5rem;}
.lp-h1 {font-size:3.25rem; line-height:1.12; font-weight:700; letter-spacing:-0.015em; color:var(--ink);
        margin:0; max-width:26ch;}
.lp-lead {font-size:1.125rem; line-height:1.55; color:var(--ink-2); margin:.9rem 0 0; max-width:68ch;}

/* stat band */
.lp-stats {display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); background:var(--band); margin:2rem 0 0;}
.lp-stat {padding:1.6rem 1.75rem; border-left:1px solid #dde0e3;}
.lp-stat:first-child {border-left:0;}
.lp-stat .v {font-size:2.75rem; font-weight:700; line-height:1.05; letter-spacing:-0.02em; color:var(--ink);
             font-variant-numeric:tabular-nums;}
.lp-stat .l {font-size:1.05rem; font-weight:500; color:var(--ink); margin-top:.45rem;}
.lp-stat .n {font-size:.875rem; color:var(--ink-3); margin-top:.2rem;}

/* section */
.lp-sec {margin:4rem 0 1.25rem;}
.lp-sec h2 {font-size:2rem !important; font-weight:700 !important; letter-spacing:-0.01em; color:var(--ink);
            margin:0 !important; padding:0 !important; line-height:1.25 !important;}
.lp-sec p {font-size:1rem; color:var(--ink-2); margin:.35rem 0 0; max-width:80ch;}
.lp-ct {font-size:1.05rem; font-weight:700; color:var(--ink); margin:.25rem 0 0;}
.lp-cc {font-size:.85rem; color:var(--ink-3); margin:.1rem 0 .35rem;}

/* process steps */
.lp-steps {display:grid; grid-template-columns:repeat(6, minmax(0,1fr)); gap:2px; background:#fff;}
.lp-st {background:var(--band); padding:1.1rem 1.1rem 1.2rem; border-top:3px solid var(--green);}
.lp-st.next {background:#fff; border:1px solid var(--line); border-top:3px dashed var(--line-2);}
.lp-st .n {font-size:.8rem; color:var(--ink-3); display:flex; justify-content:space-between;}
.lp-st .n b {font-weight:500; color:var(--green);}
.lp-st.next .n b {color:var(--ink-3);}
.lp-st .t {font-size:1.05rem; font-weight:700; color:var(--ink); margin-top:.45rem; line-height:1.3;}
.lp-st .d {font-size:.875rem; color:var(--ink-2); margin-top:.35rem; line-height:1.45;}

/* cards */
.lp-cards {display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:1.5rem;}
.lp-card {padding-top:0;}
.lp-card .t {font-size:1.25rem; font-weight:700; color:var(--ink); line-height:1.3;}
.lp-card .d {font-size:.975rem; color:var(--ink-2); margin-top:.5rem; line-height:1.55;}
.lp-linkdesc {font-size:.9rem; color:var(--ink-2); margin:-.5rem 0 0 0;}
[data-testid="stPageLink"] a {padding-left:0 !important;}
[data-testid="stPageLink"] a span, [data-testid="stPageLink"] a p {color:var(--blue) !important; font-weight:500; font-size:1.05rem;}
[data-testid="stPageLink"] a:hover {background:transparent !important;}
[data-testid="stPageLink"] a:hover p {text-decoration:underline;}

/* tags, lists, rows */
.lp-tag {display:inline-flex; align-items:center; gap:.4rem; font-size:.82rem; font-weight:500; color:var(--ink);
         white-space:nowrap;}
.lp-tag i {width:10px; height:10px; display:inline-block;}
.lp-list {border-top:1px solid var(--line);}
.lp-item {display:grid; grid-template-columns:9.5rem minmax(0,1fr) 13rem; gap:1.25rem; padding:1rem 0;
          border-bottom:1px solid var(--line); align-items:start;}
.lp-item .when {font-size:.85rem; color:var(--ink-3); font-variant-numeric:tabular-nums; line-height:1.6;}
.lp-item .what {font-size:.975rem; color:var(--ink); line-height:1.5;}
.lp-item .why {font-size:.85rem; color:var(--ink-3); line-height:1.55;}
.lp-q {font-family:var(--mono); font-size:.86em; background:var(--band); padding:0 .25rem;}

.lp-evid {border-top:1px solid var(--line); margin-top:.5rem;}
.lp-ev {display:grid; grid-template-columns:12rem minmax(0,1fr) auto; gap:1rem; padding:.7rem 0;
        border-bottom:1px solid var(--line); font-size:.925rem; align-items:baseline;}
.lp-ev .k {color:var(--ink-3); font-size:.85rem;}
.lp-ev .v {color:var(--ink); line-height:1.45; word-break:break-word;}
.lp-ev .x {color:var(--ink); font-weight:600; font-variant-numeric:tabular-nums; white-space:nowrap;}
.lp-ev .x span {color:var(--ink-3); font-weight:400;}
.lp-explain {background:var(--band); border-left:3px solid var(--blue); padding:1rem 1.2rem; font-size:1rem;
             line-height:1.55; color:var(--ink); margin:.25rem 0 .75rem;}

/* trace */
.lp-stage {display:flex; align-items:center; gap:.6rem; font-size:1rem; font-weight:600; color:var(--ink); margin:.5rem 0 .6rem;}
.lp-stage span {width:1.6rem; height:1.6rem; background:var(--ink); color:#fff; display:inline-flex; align-items:center;
                justify-content:center; font-size:.85rem; font-weight:600;}
.lp-code {font-family:var(--mono); font-size:.82rem; line-height:1.6; color:var(--ink); background:var(--band);
          padding:.85rem 1rem; white-space:pre-wrap; word-break:break-all;}
.lp-code .var {background:#d1e4ff; color:#00406b; padding:0 .15rem;}
.lp-kv {width:100%; border-collapse:collapse; font-size:.84rem;}
.lp-kv th {text-align:left; font-weight:400; color:var(--ink-3); padding:.38rem .75rem .38rem 0; width:30%;
           border-bottom:1px solid var(--line); vertical-align:top; white-space:nowrap;}
.lp-kv td {font-family:var(--mono); color:var(--ink); padding:.38rem 0; border-bottom:1px solid var(--line); word-break:break-all;}
.lp-small {font-size:.85rem; color:var(--ink-3); margin-top:.6rem; line-height:1.5;}

.lp-lines {width:100%; border-collapse:collapse; font-family:var(--mono); font-size:.78rem;}
.lp-lines td {padding:.35rem .6rem .35rem 0; border-bottom:1px solid var(--line); color:var(--ink); vertical-align:top;}
.lp-lines td.t {color:var(--ink-3); white-space:nowrap;}
.lp-lines td.lv {white-space:nowrap; font-weight:500;}
.lp-note {font-size:.9rem; color:var(--ink-2); background:var(--band); padding:.85rem 1.1rem; margin-top:.75rem; line-height:1.55;}
.lp-ul {color:var(--ink-2); font-size:.95rem; line-height:1.65; padding-left:1.2rem; margin:0;}
.lp-ul li {margin:.2rem 0;}

.lp-foot {margin:5rem calc(50% - 50vw) -2rem; padding:2.25rem calc(50vw - 50% + 0px) 2.5rem; background:#2e3033; color:#c1c7cc;
          font-size:.875rem; display:flex; justify-content:space-between; flex-wrap:wrap; gap:.75rem;}
.lp-foot b {color:#fff; font-size:1.05rem; font-weight:700; display:block; margin-bottom:.3rem;}

[data-testid="stExpander"] details {border-radius:0 !important;}
[data-testid="stExpander"] summary p {font-weight:500;}

@media (max-width: 900px) {
  .block-container {padding:1rem 1rem 2rem;}
  .lp-h1 {font-size:1.9rem;}
  .lp-stats, .lp-cards {grid-template-columns:1fr;}
  .lp-stat {border-left:0; border-top:1px solid #dde0e3;}
  .lp-steps {grid-template-columns:repeat(2, minmax(0,1fr));}
  .lp-item, .lp-ev {grid-template-columns:1fr;}
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def md(s: str):
    st.markdown(s, unsafe_allow_html=True)


# ---- Building blocks ------------------------------------------------------------
def hero(eyebrow: str, title: str, lead: str = ""):
    md(f"<p class='lp-eyebrow'>{esc(eyebrow)}</p><h1 class='lp-h1'>{esc(title)}</h1>"
       + (f"<p class='lp-lead'>{esc(lead)}</p>" if lead else ""))


def stats(items: list[tuple[str, str, str]]):
    """Up to three headline numbers: (value, label, note)."""
    cells = "".join(f"<div class='lp-stat'><div class='v'>{esc(v)}</div><div class='l'>{esc(l)}</div>"
                    f"<div class='n'>{esc(n)}</div></div>" for v, l, n in items)
    md(f"<div class='lp-stats'>{cells}</div>")


def section(title: str, lead: str = ""):
    md(f"<div class='lp-sec'><h2>{esc(title)}</h2>" + (f"<p>{esc(lead)}</p>" if lead else "") + "</div>")


def chart_title(title: str, caption: str = ""):
    md(f"<div class='lp-ct'>{esc(title)}</div>" + (f"<div class='lp-cc'>{esc(caption)}</div>" if caption else ""))


def steps(items: list[tuple[str, str, str, str]]):
    cells = "".join(
        f"<div class='lp-st {'done' if state.startswith('done') else state}'><div class='n'><span>Step {n}</span>"
        f"<b>{ {'done': 'Done · Day 1', 'done2': 'Done · Day 2'}.get(state, 'Day 2') }</b></div>"
        f"<div class='t'>{esc(t)}</div><div class='d'>{esc(d)}</div></div>" for n, t, d, state in items)
    md(f"<div class='lp-steps' role='list'>{cells}</div>")


def cards(items: list[tuple[str, str]]):
    md("<div class='lp-cards'>" + "".join(f"<div class='lp-card'><div class='t'>{esc(t)}</div>"
                                          f"<div class='d'>{esc(d)}</div></div>" for t, d in items) + "</div>")


def tag(sev: str) -> str:
    color, label = SEV.get(sev, ("#a5abb0", sev.title()))
    return f"<span class='lp-tag'><i style='background:{color}'></i>{label}</span>"


def note(text: str):
    md(f"<div class='lp-note'>{text}</div>")


def footer(left: str, right: str):
    brand, _, tagline = left.partition(" · ")
    md(f"<div class='lp-foot'><span><b>{esc(brand)}</b>{esc(tagline)}</span><span>{esc(right)}</span></div>")


# ---- Charts ---------------------------------------------------------------------
def style(fig: go.Figure, height: int = 300, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
        margin=dict(l=4, r=8, t=30 if legend else 8, b=4), font=dict(family=FONT, color=INK2, size=12),
        showlegend=legend, title_text="",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text="", font=dict(color=INK2),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=LINE2, font=dict(color=INK, family=FONT, size=12)),
        bargap=0.35,
    )
    fig.update_xaxes(gridcolor="#eceef0", linecolor=LINE2, tickfont=dict(color=INK3), title_text="", zeroline=False)
    fig.update_yaxes(gridcolor="#eceef0", linecolor=LINE2, tickfont=dict(color=INK3), title_text="", zeroline=False)
    return fig


def chart(fig: go.Figure):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def hbar(df: pd.DataFrame, x: str, y: str, unit: str, height: int, log: bool = True, color: str = BLUE) -> go.Figure:
    fig = go.Figure(go.Bar(x=df[x], y=df[y], orientation="h", marker=dict(color=color),
                           hovertemplate="%{y}<br>%{x:,} " + unit + "<extra></extra>"))
    if log:
        fig.update_xaxes(type="log", dtick=1, tickformat="~s")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=INK, size=12))
    style(fig, height)
    return fig.update_layout(bargap=0.55 if len(df) < 6 else 0.35)


def break_gaps(df: pd.DataFrame, x: str, by: str | None, max_gap: pd.Timedelta) -> pd.DataFrame:
    """Insert empty rows where time jumps more than max_gap, so lines break at collection gaps."""
    parts = []
    for _, g in (df.groupby(by) if by else [(None, df)]):
        g = g.sort_values(x)
        jump = g[x].diff() > max_gap
        if jump.any():
            gaps = g.loc[jump, [x]].copy()
            gaps[x] = gaps[x] - pd.Timedelta(seconds=1)
            if by:
                gaps[by] = g[by].iloc[0]
            g = pd.concat([g, gaps]).sort_values(x)
        parts.append(g)
    return pd.concat(parts, ignore_index=True) if parts else df
