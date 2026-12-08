"""LogPulse console - Milestone 1 (explore, parse, patterns, baselines) for BGL and OpenStack.

Run:  streamlit run app/dashboard.py
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from logpulse.config import DATA_PROCESSED, DATASETS  # noqa: E402
from logpulse.ingest import read_raw_lines  # noqa: E402
import m2_pages  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"

# ---- Design tokens ---------------------------------------------------------
# Neutral graphite chrome; colour only for data (blue ramp) and severity (status palette).
INK, INK2, INK3 = "#e6e6e8", "#a3a4a9", "#76777d"
SURFACE2, LINE, LINE2 = "#1d1f23", "#26282c", "#34373c"
GRID, AXIS = "#2a2c30", "#474747"
BLUE = "#338ced"
FONT = "IBM Plex Sans, Segoe UI, system-ui, sans-serif"
SEVERITY = {"Info": "#8a8b90", "Warning": "#fbb315", "Error": "#f18a59", "Fatal / critical": "#dc3c3d"}
# Sequential blue for the dark surface: near-zero recedes into the surface, magnitude gets lighter.
SEQ = [[0, "#18202b"], [0.18, "#0f4a96"], [0.38, "#1b64be"], [0.58, "#338ced"], [0.78, "#6aabf1"], [1, "#cce3fd"]]
LOG_TICKS = dict(tickvals=[0, 1, 2, 3, 4, 5], ticktext=["1", "10", "100", "1k", "10k", "100k"])
PLOT_CONFIG = {"displayModeBar": False}

st.set_page_config(page_title="LogPulse", page_icon=str(STATIC / "mark.svg"), layout="wide")
st.logo(str(STATIC / "logo.svg"), size="large")

CSS = """
<style>
:root {
  --surface:#17181b; --surface-2:#1d1f23; --line:#26282c; --line-2:#34373c;
  --ink:#e6e6e8; --ink-2:#a3a4a9; --ink-3:#76777d; --accent:#338ced;
  --good:#0aac23; --mono:"IBM Plex Mono", Consolas, monospace;
}
.block-container {max-width:1440px; padding:1.5rem 2rem 3rem;}
[data-testid="stHeader"] {border-bottom:1px solid var(--line);}
*:focus-visible {outline:2px solid var(--accent) !important; outline-offset:2px;}
@media (prefers-reduced-motion: reduce) {* {transition:none !important; animation:none !important;}}

/* page header */
.lp-h1 {font-size:1.625rem; font-weight:600; letter-spacing:-0.02em; color:var(--ink); margin:0; line-height:1.2;}
.lp-sub {color:var(--ink-2); font-size:.9375rem; margin:.35rem 0 0; max-width:75ch;}
.lp-meta {display:flex; flex-wrap:wrap; gap:.25rem 1.25rem; margin-top:.6rem; font-family:var(--mono);
          font-size:.78rem; color:var(--ink-3); font-variant-numeric:tabular-nums; margin-bottom:1.25rem;}
.lp-meta b {color:var(--ink-2); font-weight:500;}

/* section label */
.lp-sec {display:flex; align-items:baseline; justify-content:space-between; gap:1rem;
         margin:2rem 0 .75rem; padding-bottom:.5rem; border-bottom:1px solid var(--line);}
.lp-sec .h {font-size:1.0625rem; font-weight:600; color:var(--ink); letter-spacing:-0.01em;}
.lp-sec span {color:var(--ink-3); font-size:.8125rem;}

/* panel heading inside bordered containers */
.lp-ph {font-size:.9375rem; font-weight:500; color:var(--ink); line-height:1.4;}
.lp-pc {font-size:.8125rem; color:var(--ink-3); margin-top:.1rem; line-height:1.4;}

/* agent pipeline */
.lp-pipe {display:grid; grid-template-columns:repeat(6, minmax(0,1fr)); border:1px solid var(--line);
          border-radius:8px; background:var(--surface); margin-top:1.25rem; overflow:hidden;}
.lp-step {padding:.7rem .9rem; border-right:1px solid var(--line); min-width:0;}
.lp-step:last-child {border-right:0;}
.lp-step .n {font-family:var(--mono); font-size:.72rem; color:var(--ink-3);}
.lp-step .t {font-size:.875rem; font-weight:500; color:var(--ink-2); margin-top:.1rem; white-space:nowrap;
             overflow:hidden; text-overflow:ellipsis;}
.lp-step .s {display:flex; align-items:center; gap:.4rem; font-size:.75rem; color:var(--ink-3); margin-top:.3rem;}
.lp-step .s i {width:7px; height:7px; border-radius:50%; border:1.5px solid var(--ink-3); display:inline-block;}
.lp-step.done {box-shadow:inset 0 2px 0 var(--good);}
.lp-step.done .t {color:var(--ink);}
.lp-step.done .s {color:#53c556;}
.lp-step.done .s i {background:var(--good); border-color:var(--good);}
.lp-step.next .s i {border-color:var(--accent);}
.lp-step.next .s {color:var(--ink-2);}

/* KPI strip: one row, one source of truth per number */
.lp-kpis {display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:0; border:1px solid var(--line);
          border-radius:8px; background:var(--surface); margin-top:1rem;}
.lp-kpi {padding:1rem 1.15rem; border-right:1px solid var(--line); min-width:0;}
.lp-kpi:last-child {border-right:0;}
.lp-kpi .l {font-size:.8125rem; color:var(--ink-2);}
.lp-kpi .v {font-size:1.75rem; font-weight:600; color:var(--ink); letter-spacing:-0.02em; line-height:1.2;
            margin-top:.3rem; font-variant-numeric:tabular-nums;}
.lp-kpi .c {font-size:.78rem; color:var(--ink-3); margin-top:.25rem; font-variant-numeric:tabular-nums;}

/* findings */
.lp-finds {display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); column-gap:2.5rem;}
.lp-find {display:grid; grid-template-columns:2rem 1fr; padding:.85rem 0; border-top:1px solid var(--line);}
.lp-find:nth-child(-n+2) {border-top:0; padding-top:.25rem;}
.lp-find .k {font-family:var(--mono); font-size:.78rem; color:var(--ink-3); padding-top:.15rem;}
.lp-find .f {color:var(--ink); font-size:.9375rem; line-height:1.5;}
.lp-find .w {color:var(--ink-2); font-size:.84rem; line-height:1.5; margin-top:.25rem;}
.lp-find .fig {font-weight:600; font-variant-numeric:tabular-nums; color:#ffffff;}

/* trace: raw -> structured -> template */
.lp-step-h {display:flex; align-items:center; gap:.5rem; font-size:.875rem; font-weight:500; color:var(--ink);
            margin-bottom:.5rem;}
.lp-step-h b {font-family:var(--mono); font-size:.72rem; font-weight:500; color:var(--ink-2); border:1px solid var(--line-2);
              border-radius:4px; padding:0 .35rem;}
.lp-code {font-family:var(--mono); font-size:.8rem; line-height:1.55; color:var(--ink); background:var(--surface-2);
          border:1px solid var(--line); border-radius:6px; padding:.75rem .85rem; white-space:pre-wrap; word-break:break-all;}
.lp-code .var {color:#9dc8f7; background:rgba(51,140,237,.14); border-radius:3px; padding:0 .15rem;}
.lp-kv {width:100%; border-collapse:collapse; font-size:.8rem; background:var(--surface-2); border:1px solid var(--line);
        border-radius:6px; overflow:hidden;}
.lp-kv th {text-align:left; font-weight:400; color:var(--ink-3); padding:.32rem .75rem; width:34%;
           border-bottom:1px solid var(--line); white-space:nowrap; vertical-align:top;}
.lp-kv td {font-family:var(--mono); color:var(--ink); padding:.32rem .75rem; border-bottom:1px solid var(--line);
           word-break:break-all; font-variant-numeric:tabular-nums;}
.lp-kv tr:last-child th, .lp-kv tr:last-child td {border-bottom:0;}
.lp-facts {display:flex; flex-wrap:wrap; gap:.4rem 1.5rem; margin-top:.75rem; font-size:.8rem; color:var(--ink-3);}
.lp-facts b {color:var(--ink); font-weight:500; font-variant-numeric:tabular-nums;}
.lp-note {color:var(--ink-2); font-size:.84rem; margin-top:1rem; padding-top:.75rem; border-top:1px solid var(--line);}
.lp-note b {color:var(--ink); font-weight:600;}
.lp-foot {margin-top:3rem; padding-top:.75rem; border-top:1px solid var(--line); color:var(--ink-3); font-size:.78rem;
          display:flex; justify-content:space-between; flex-wrap:wrap; gap:.5rem;}

/* neutral chips in multiselects: colour stays reserved for data */
[data-testid="stMultiSelectTagsContainer"] [data-tag] {background:#26282c !important; color:var(--ink) !important;
  box-shadow:inset 0 0 0 1px #34373c;}
[data-testid="stMultiSelectTagsContainer"] [data-tag] * {color:var(--ink) !important;}
[data-testid="stExpander"] details {border-color:var(--line) !important;}

@media (max-width: 900px) {
  .lp-kpis {grid-template-columns:repeat(2, minmax(0,1fr));}
  .lp-kpi:nth-child(2) {border-right:0;}
  .lp-kpi:nth-child(-n+2) {border-bottom:1px solid var(--line);}
  .lp-pipe {grid-template-columns:repeat(3, minmax(0,1fr));}
  .lp-finds {grid-template-columns:1fr;}
  .lp-find:nth-child(2) {border-top:1px solid var(--line); padding-top:.85rem;}
  .block-container {padding:1rem 1rem 2rem;}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---- Helpers ---------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x))


def style(fig: go.Figure, height: int = 300, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
        margin=dict(l=4, r=8, t=34 if legend else 8, b=4), font=dict(family=FONT, color=INK2, size=12),
        showlegend=legend, title_text="",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text="", font=dict(color=INK2),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=SURFACE2, bordercolor=LINE2, font=dict(color=INK, family=FONT, size=12)),
        bargap=0.3,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK3), title_text="", zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK3), title_text="", zeroline=False)
    return fig


def chart(fig: go.Figure):
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)


def panel_head(title: str, caption: str | None = None):
    st.markdown(f"<div class='lp-ph'>{esc(title)}</div>" + (f"<div class='lp-pc'>{esc(caption)}</div>" if caption else ""),
                unsafe_allow_html=True)


def section(title: str, aside: str = ""):
    st.markdown(f"<div class='lp-sec'><div class='h' role='heading' aria-level='2'>{esc(title)}</div><span>{esc(aside)}</span></div>", unsafe_allow_html=True)


def kpis(items: list[tuple[str, str, str]]):
    cells = "".join(f"<div class='lp-kpi'><div class='l'>{esc(l)}</div><div class='v'>{esc(v)}</div>"
                    f"<div class='c'>{esc(c)}</div></div>" for l, v, c in items)
    st.markdown(f"<div class='lp-kpis'>{cells}</div>", unsafe_allow_html=True)


FIG_RE = re.compile(r"(?<![\w<])(\d[\d,]*(?:\.\d+)?(?:\s?(?:%|x|×|ms))?)")
VAR_RE = re.compile(r"&lt;(\*|[A-Z_]+)&gt;")


def highlight_figures(text: str) -> str:
    return FIG_RE.sub(r"<span class='fig'>\1</span>", esc(text))


def highlight_vars(pattern: str) -> str:
    return VAR_RE.sub(r"<span class='var'>&lt;\1&gt;</span>", esc(pattern))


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
    return pd.concat(parts, ignore_index=True)


def time_bucket(days: float) -> str:
    return "week" if days > 60 else "day" if days > 10 else "hour" if days > 1 else "minute"


def hbar(df: pd.DataFrame, x: str, y: str, unit: str, height: int, log: bool = True) -> go.Figure:
    fig = go.Figure(go.Bar(x=df[x], y=df[y], orientation="h", marker=dict(color=BLUE, cornerradius=3),
                           hovertemplate="%{y}<br>%{x:,} " + unit + "<extra></extra>"))
    if log:
        fig.update_xaxes(type="log", dtick=1, tickformat="~s")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=INK2))
    style(fig, height)
    return fig.update_layout(bargap=0.72) if len(df) < 6 else fig


def heatmap(grid: pd.DataFrame, x, y, hover: str, height: int) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=np.log10(grid.values + 1), x=x, y=y, customdata=grid.values, colorscale=SEQ, xgap=1, ygap=1,
        hovertemplate=hover + "<extra></extra>",
        colorbar=dict(title=dict(text="lines", font=dict(color=INK3)), thickness=8, outlinewidth=0,
                      tickfont=dict(color=INK3), **LOG_TICKS)))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False, tickfont=dict(color=INK2))
    return style(fig, height)


# ---- Data access -----------------------------------------------------------
def folder(k: str) -> Path:
    return DATA_PROCESSED / k


@st.cache_data(show_spinner=False)
def load_json(k: str, name: str) -> dict:
    p = folder(k) / name
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def q(k: str, sql: str) -> pd.DataFrame:
    f = folder(k)
    names = {"events": "events", "templates": "templates", "metrics": "metrics",
             "scores": "window_scores", "instances": "instances"}
    for t, fname in names.items():
        sql = sql.replace("{" + t + "}", f"read_parquet('{(f / f'{fname}.parquet').as_posix()}')")
    return duckdb.sql(sql).df()


@st.cache_resource(show_spinner=False)
def load_offsets(k: str):
    p = folder(k) / "line_offsets.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return z["file_idx"], z["offsets"]


# ---- Pages -----------------------------------------------------------------
def page_overview():
    steps = [("Ingest & parse", "Complete · M1", "done"), ("Log analysis", "Complete · M2", "done"),
             ("Correlation", "Next · M3", "next"), ("Prediction", "Day 2 · M3", ""),
             ("Recommendation", "Day 2 · M3", ""), ("Advisor", "Day 2 · M4", "")]
    cells = "".join(f"<div class='lp-step {c}'><div class='n'>Agent {i}</div><div class='t'>{esc(t)}</div>"
                    f"<div class='s'><i></i>{esc(s)}</div></div>" for i, (t, s, c) in enumerate(steps, 1))
    st.markdown(f"<div class='lp-pipe' role='list' aria-label='Agent pipeline status'>{cells}</div>",
                unsafe_allow_html=True)

    services = [s for s in profile["services"] if s["name"] != "UNKNOWN"]
    ga = parse_eval.get("grouping_accuracy")
    kpis([
        ("Log lines ingested", f"{profile['lines']:,}",
         f"{profile['parse_coverage']:.0%} parsed · {profile['malformed_lines']:,} malformed"),
        ("Event templates", f"{profile['n_templates']:,}", f"{profile['compression_ratio']:,.0f}× compression"),
        ("Parsing accuracy", f"{ga:.1%}" if ga is not None else "–", "Grouping accuracy vs Loghub labels"),
        (f"{ENT_T}s observed", f"{profile['n_entities']:,}",
         f"{profile['n_groups']} {GRP}s · {len(services)} services"),
    ])

    section("What the logs told us", "Derived from the pipeline outputs, reproducible")
    items = []
    for i, f in enumerate(insights.get("findings", []), 1):
        fact, _, why = f.replace("<=", "≤").partition(" - ")
        items.append(f"<div class='lp-find'><div class='k'>{i:02d}</div><div><div class='f'>{highlight_figures(fact)}</div>"
                     + (f"<div class='w'>{esc(why[:1].upper() + why[1:])}</div>" if why else "") + "</div></div>")
    st.markdown(f"<div class='lp-finds'>{''.join(items)}</div>", unsafe_allow_html=True)

    section("Activity", f"{profile['days']:,.1f} days of logs")
    left, right = st.columns([7, 3], gap="medium")
    bucket = time_bucket(profile["days"])
    with left, st.container(border=True):
        panel_head(f"Log lines per {bucket} by severity", "Log scale. Breaks mark collection gaps.")
        vol = q(key, f"""select date_trunc('{bucket}', ts) as t,
                            case when severity = 0 then 'Info' when severity = 1 then 'Warning'
                                 when severity = 2 then 'Error' else 'Fatal / critical' end as severity,
                            count(*) as lines
                         from {{events}} group by 1,2 order by 1""")
        step = pd.Timedelta(f"1{'min' if bucket == 'minute' else bucket[0] if bucket != 'week' else 'W'}")
        vol = break_gaps(vol, "t", "severity", max(MAX_GAP, step * 1.5))
        fig = go.Figure()
        for name, color in SEVERITY.items():
            d = vol[vol["severity"] == name]
            if len(d):
                fig.add_trace(go.Scatter(x=d["t"], y=d["lines"], name=name, mode="lines", connectgaps=False,
                                         line=dict(color=color, width=2),
                                         hovertemplate=name + ": %{y:,} lines<extra></extra>"))
        fig.update_yaxes(type="log", dtick=1, tickformat="~s")
        fig.update_layout(hovermode="x unified")
        chart(style(fig, 330, legend=True))
    with right, st.container(border=True):
        panel_head("Lines per service", "Log scale")
        svc = pd.DataFrame(services).sort_values("count")
        chart(hbar(svc, "count", "name", "lines", 330))

    with st.expander("Ground truth · used only to evaluate, never as a model input"):
        gt = profile["ground_truth"]
        st.markdown(f"<div class='lp-pc' style='margin-bottom:.5rem'><b style='color:#e6e6e8'>{gt['alert_lines']:,}</b> "
                    f"anomalous lines ({gt['alert_share']:.2%}) on <b style='color:#e6e6e8'>"
                    f"{gt.get('alert_entities', 0):,}</b> {esc(ENT)}s.</div>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(gt["alert_categories"]), hide_index=True, width="stretch")


def page_understand():
    tmpl = q(key, """select template_id, pattern, category, count, n_entities, first_seen, last_seen,
                            main_service, main_level, is_key_event from {templates} order by count desc""")
    labels = (tmpl["template_id"] + "  ·  " + tmpl["pattern"].str.slice(0, 110)).tolist()
    first_key = int(np.argmax(tmpl["is_key_event"].to_numpy())) if tmpl["is_key_event"].any() else 0
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    pick = c1.selectbox("Template to trace", range(len(labels)), index=first_key, format_func=lambda i: labels[i],
                        key=f"trace_{key}")
    t = tmpl.iloc[pick]
    rows = q(key, f"""select * exclude (label, is_alert) from {{events}}
                      where template_id = '{t.template_id}' order by ts limit 3""")
    n = len(rows)
    ex = c2.segmented_control("Example", list(range(1, n + 1)), default=1, key=f"ex_{key}_{pick}") or 1
    r = rows.iloc[min(ex, n) - 1]
    offs = load_offsets(key)
    raw = read_raw_lines(list(ds.files), offs[0], offs[1], [int(r.line_id)]).get(int(r.line_id), "") if offs else ""

    show = [c for c in ["ts", "service", "component", "level", "entity", "group", "request_id", "latency_ms",
                        "status_code", "rack", "midplane", "message"] if c in rows.columns and not pd.isna(r[c]) and str(r[c]) not in ("-", "")]
    kv = "".join(f"<tr><th>{esc(c)}</th><td>{esc('–' if pd.isna(r[c]) else r[c])}</td></tr>" for c in show)

    a, b, c = st.columns([1.15, 1.1, 1], gap="medium")
    with a:
        st.markdown(f"<div class='lp-step-h'><b>1</b>Raw line</div><div class='lp-code'>{esc(raw)}</div>",
                    unsafe_allow_html=True)
    with b:
        st.markdown(f"<div class='lp-step-h'><b>2</b>Structured event · PII masked</div>"
                    f"<table class='lp-kv'>{kv}</table>", unsafe_allow_html=True)
    with c:
        st.markdown(f"<div class='lp-step-h'><b>3</b>Event template</div>"
                    f"<div class='lp-code'>{highlight_vars(t.pattern)}</div>"
                    f"<div class='lp-facts'><span>ID <b>{esc(t.template_id)}</b></span>"
                    f"<span>Category <b>{esc(t.category)}</b></span>"
                    f"<span>Occurrences <b>{int(t['count']):,}</b></span>"
                    f"<span>{esc(ENT_T)}s <b>{int(t.n_entities):,}</b></span>"
                    f"<span>Key event <b>{'Yes' if t.is_key_event else 'No'}</b></span></div>"
                    f"<div class='lp-facts'><span>First seen <b>{esc(str(t.first_seen)[:19])}</b></span>"
                    f"<span>Last seen <b>{esc(str(t.last_seen)[:19])}</b></span></div>", unsafe_allow_html=True)

    if parse_eval:
        st.markdown(f"<div class='lp-note'>Parsing quality on Loghub's labelled 2k sample: grouping accuracy "
                    f"<b>{parse_eval['grouping_accuracy']:.2%}</b> ({parse_eval['our_templates']} templates found, "
                    f"{parse_eval['truth_templates']} in the ground truth). Variables are masked "
                    f"(<span class='lp-code' style='padding:0 .3rem;display:inline'><span class='var'>&lt;NUM&gt;</span></span>) "
                    f"before Drain3 clustering and keyword refinement.</div>", unsafe_allow_html=True)


def page_patterns():
    t = q(key, "select * from {templates}")
    total = t["count"].sum()
    kpis([
        ("Templates", f"{len(t):,}", f"{t['category'].nunique()} event categories"),
        ("Key-event templates", f"{int(t['is_key_event'].sum()):,}", "Error-level or failure category"),
        ("Rare templates", f"{int((t['count'] <= 5).sum()):,}", "≤ 5 occurrences · novelty candidates"),
        ("Top-10 coverage", f"{t['count'].nlargest(10).sum() / total:.0%}", "Share of all lines"),
    ])

    section("Where the events are")
    left, right = st.columns([4, 6], gap="medium")
    with left, st.container(border=True):
        panel_head("Lines per event category", "Log scale")
        cat = t.groupby("category", as_index=False)["count"].sum().sort_values("count")
        chart(hbar(cat, "count", "category", "lines", 380))
    with right, st.container(border=True):
        bucket = time_bucket(profile["days"])
        panel_head(f"Key events per {bucket}, by category", "Colour shows line count, log scale")
        key_ev = q(key, f"""select date_trunc('{bucket}', e.ts) as t, t.category, count(*) as lines
                           from {{events}} e join {{templates}} t using (template_id)
                           where t.is_key_event group by 1,2 order by 1""")
        if len(key_ev):
            grid = key_ev.pivot_table(index="category", columns="t", values="lines", aggfunc="sum", fill_value=0)
            grid = grid.loc[grid.sum(axis=1).sort_values().index]
            chart(heatmap(grid, grid.columns, grid.index, "%{y} · %{x}<br>%{customdata:,} lines", 380))
        else:
            st.caption("No key events in this dataset.")

    section("Template catalogue", f"{len(t):,} templates")
    f1, f2, f3 = st.columns([1, 1, 2])
    cats = f1.multiselect("Category", sorted(t["category"].unique()), key=f"cat_{key}")
    svcs = f2.multiselect("Service", sorted(t["main_service"].unique()), key=f"svc_{key}")
    text = f3.text_input("Search pattern", placeholder="e.g. timeout, instance, ciod", key=f"txt_{key}")
    view = t.assign(share=t["count"] / total)
    if cats:
        view = view[view["category"].isin(cats)]
    if svcs:
        view = view[view["main_service"].isin(svcs)]
    if text:
        view = view[view["pattern"].str.contains(text, case=False, na=False, regex=False)]
    st.dataframe(
        view[["template_id", "pattern", "category", "is_key_event", "main_service", "main_level",
              "count", "share", "n_entities", "first_seen", "last_seen"]].sort_values("count", ascending=False),
        hide_index=True, width="stretch", height=420,
        column_config={
            "template_id": st.column_config.TextColumn("ID", width="small"),
            "pattern": st.column_config.TextColumn("Pattern", width="large"),
            "category": "Category", "main_service": "Service", "main_level": "Level",
            "is_key_event": st.column_config.CheckboxColumn("Key event", width="small"),
            "count": st.column_config.NumberColumn("Lines", format="localized"),
            "share": st.column_config.ProgressColumn("Share", format="percent", min_value=0,
                                                     max_value=float(view["share"].max() or 1)),
            "n_entities": st.column_config.NumberColumn(f"{ENT_T}s", format="localized"),
            "first_seen": st.column_config.DatetimeColumn("First seen", format="YYYY-MM-DD HH:mm"),
            "last_seen": st.column_config.DatetimeColumn("Last seen", format="YYYY-MM-DD HH:mm"),
        })


METRIC_LABELS = {
    "volume": "Log volume", "n_error": "Error lines", "n_fatal": "Fatal / critical lines", "error_rate": "Error rate",
    "latency_p95_ms": "Latency p95 (ms)", "latency_p50_ms": "Latency p50 (ms)", "n_http_5xx": "HTTP 5xx",
    "n_http_4xx": "HTTP 4xx", "n_new_templates": "New templates", "n_templates": "Distinct templates",
    "n_entities": "Entities reporting", "cat_crash_dump": "Crash dumps", "cat_memory_error": "Memory errors",
    "cat_network_error": "Network errors", "cat_io_error": "I/O errors", "cat_timeout": "Timeouts",
    "cat_vm_lifecycle": "VM lifecycle events", "cat_api_request": "API requests",
    "res_mem_used_mb": "Host memory used (MB)", "res_disk_used_gb": "Host disk used (GB)",
    "res_vcpu_used": "Host vCPUs used", "cat_hardware": "Hardware health events",
}


def page_metrics():
    cols = q(key, "select * from {metrics} limit 1").columns
    services = q(key, "select distinct service from {metrics} order by 1")["service"].tolist()
    labels = {k: (v if k != "n_entities" else f"{ENT_T}s reporting")
              for k, v in METRIC_LABELS.items() if k in cols}
    c1, c2, c3 = st.columns([1, 2, 1])
    svc = c1.selectbox("Service", services, index=services.index("ALL") if "ALL" in services else 0,
                       format_func=lambda s: "All services" if s == "ALL" else s, key=f"msvc_{key}")
    default = ["volume", "latency_p95_ms"] if "latency_p95_ms" in cols else ["volume", "n_fatal"]
    metrics = c2.multiselect("Metrics", list(labels), default=default, format_func=labels.get, key=f"mm_{key}")
    grans = ({f"{ds.window} (raw)": None, "1 hour": "hour"} if profile["days"] < 10
             else {"1 hour": "hour", "1 day": "day", f"{ds.window} (raw)": None})
    gran = c3.selectbox("Granularity", list(grans), key=f"mg_{key}")
    trunc = grans[gran]

    if metrics:
        agg = ", ".join(f"avg({m}) as {m}" if m == "error_rate" else
                        f"max({m}) as {m}" if m.startswith(("latency", "res_")) else f"sum({m}) as {m}" for m in metrics)
        tcol = f"date_trunc('{trunc}', \"window\")" if trunc else '"window"'
        m = q(key, f"select {tcol} as t, {agg} from {{metrics}} where service = '{svc}' group by 1 order by 1")
        m = break_gaps(m, "t", None, MAX_GAP)
        for i in range(0, len(metrics), 2):  # one chart per metric: never a dual axis
            row = st.columns(2, gap="medium")
            for col, mname in zip(row, metrics[i:i + 2]):
                with col, st.container(border=True):
                    panel_head(labels[mname], f"{'All services' if svc == 'ALL' else svc} · per {gran}")
                    fig = go.Figure(go.Scattergl(x=m["t"], y=m[mname], mode="lines", connectgaps=False,
                                                 line=dict(width=1.6, color=BLUE),
                                                 hovertemplate="%{x}<br>%{y:,.3~f}<extra></extra>"))
                    fig.update_layout(hovermode="x")
                    chart(style(fig, 230))
    else:
        st.caption("Pick at least one metric.")

    section("When and where trouble concentrates")
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        panel_head("Warning-or-worse lines by weekday and hour", "Colour shows line count, log scale")
        hm = q(key, """select dayofweek(ts) as dow, hour(ts) as hour, count(*) as n
                      from {events} where severity >= 1 group by 1,2""")
        days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
        grid = hm.pivot(index="dow", columns="hour", values="n").reindex(range(7)).reindex(columns=range(24)).fillna(0)
        chart(heatmap(grid, list(range(24)), days, "%{y} %{x}:00<br>%{customdata:,} lines", 300))
    with right, st.container(border=True):
        panel_head(f"Top {GRP}s by warning-or-worse lines")
        grp = q(key, """select "group" as g, count(*) as n from {events}
                       where severity >= 1 and "group" not in ('SYSTEM', '-', 'UNKNOWN')
                       group by 1 order by 2 desc limit 15""")
        chart(hbar(grp.sort_values("n"), "n", "g", "lines", 300, log=False))

    with st.expander("Error rate by service (table)"):
        st.dataframe(pd.DataFrame(insights.get("error_rate_by_service", [])), hide_index=True, width="stretch")


# ---- Shell: navigation, dataset control, header ----------------------------
PAGES = {
    "Overview": (page_overview, ":material/space_dashboard:", "overview",
                 "What the logs contain and the early risk signals found while exploring them."),
    "Understand logs": (page_understand, ":material/account_tree:", "understand",
                        "How one raw line becomes a structured, PII-masked event and a reusable template."),
    "Patterns": (page_patterns, ":material/category:", "patterns",
                 "Which event types exist, which matter, and when they occur."),
    "Baselines": (page_metrics, ":material/monitoring:", "baselines",
                  "Per-window metrics the detection agent learns normal behaviour from."),
    "Anomalies": (lambda: m2_pages.page_anomalies(ctx()), ":material/crisis_alert:", "anomalies",
                  "Unusual patterns and error spikes found by the Log Analysis Agent, each with its evidence."),
    "Early warnings": (lambda: m2_pages.page_warnings(ctx()), ":material/notifications_active:", "warnings",
                       "Which signals come before incidents, and how well detection holds up on held-out data."),
    "Summary": (lambda: m2_pages.page_summary(ctx()), ":material/summarize:", "summary",
                "Day 1 in one page: key findings, top anomalies, affected components and what Day 2 receives."),
}


def ctx() -> m2_pages.Ctx:
    c = m2_pages.Ctx()
    c.key, c.folder, c.q, c.style, c.chart = key, folder(key), q, style, chart
    c.panel_head, c.section, c.kpis, c.break_gaps = panel_head, section, kpis, break_gaps
    c.ENT, c.GRP, c.window = ENT, GRP, ds.window
    c.ref_files = tuple(ds.extra.get("reference_files", ()))
    c.INK, c.INK2, c.INK3, c.BLUE = INK, INK2, INK3, BLUE
    return c
nav = st.navigation([st.Page(f, title=t, icon=i, url_path=u, default=(t == "Overview"))
                     for t, (f, i, u, _) in PAGES.items()], position="top")

available = [k for k in DATASETS if (folder(k) / "events.parquet").exists() and not k.endswith("_sample")]
if not available:
    st.error("No processed data found. Run `python -m logpulse.pipeline --all` first.")
    st.stop()
SHORT = {"bgl": "BGL · supercomputer", "openstack": "OpenStack · cloud"}

head_l, head_r = st.columns([3, 1.25], vertical_alignment="top")
with head_r:
    if st.session_state.get("_ds") not in available:
        st.session_state["_ds"] = available[0]
    choice = st.segmented_control("Dataset", available, default=st.session_state["_ds"],
                                  format_func=lambda k: SHORT.get(k, DATASETS[k].title), key="ds_control")
    if choice:
        st.session_state["_ds"] = choice
key = st.session_state["_ds"]

ds = DATASETS[key]
profile = load_json(key, "profile.json")
insights = load_json(key, "insights_m1.json")
parse_eval = load_json(key, "parsing_eval.json")
ENT, GRP = profile.get("entity_name", "entity"), profile.get("group_name", "group")
ENT_T = ENT[:1].upper() + ENT[1:]  # "VM instance", "Node"
MAX_GAP = pd.Timedelta(ds.max_gap)

with head_l:
    st.markdown(
        f"<h1 class='lp-h1'>{esc(nav.title)}</h1><p class='lp-sub'>{esc(PAGES[nav.title][3])}</p>"
        f"<div class='lp-meta'><span><b>{esc(profile['dataset'])}</b></span>"
        f"<span>{esc(profile['time_start'][:16])} → {esc(profile['time_end'][:16])}</span>"
        f"<span>window {esc(ds.window)}</span></div>", unsafe_allow_html=True)

nav.run()

st.markdown("<div class='lp-foot'><span>LogPulse · predictive incident intelligence</span>"
            "<span>Day 1 · Milestones 1 and 2 complete · ground-truth labels are used for evaluation only</span></div>",
            unsafe_allow_html=True)
