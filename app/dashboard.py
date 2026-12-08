"""LogPulse - Day 1 dashboard (Milestone 1: explore and structure, Milestone 2: detect and warn).

Five pages, one question each:
  Overview        What is LogPulse and what did Day 1 achieve?
  Logs            How do raw lines become structured data, and what is normal?
  Anomalies       What looked wrong, and why?
  Early warnings  Can incidents be seen coming?
  Report          Day 1 summary and hand-off to Day 2.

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
import ui  # noqa: E402
import m2_pages  # noqa: E402
import m3_pages  # noqa: E402
import m4_pages  # noqa: E402
import new_pages  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"

st.set_page_config(page_title="LogPulse", page_icon=str(STATIC / "mark.png"), layout="wide")
st.logo(str(STATIC / "logo.png"), size="large")
ui.inject_css()

esc = ui.esc


# ---- Data access -----------------------------------------------------------
def folder(k: str) -> Path:
    return DATA_PROCESSED / k


@st.cache_data(show_spinner=False)
def load_json(k: str, name: str) -> dict:
    p = folder(k) / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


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
    with np.load(p) as z:                          # closes the file, so a new run can replace it
        return z["file_idx"], z["offsets"]


def human(n: float) -> str:
    """4,747,963 -> 4.7 million; 207,820 -> 208k."""
    if n >= 1e6:
        return f"{n / 1e6:.1f} million"
    if n >= 1e4:
        return f"{n / 1e3:.0f}k"
    return f"{n:,.0f}"


# ---- Overview ----------------------------------------------------------------
def page_overview():
    s, rep = load_json(key, "day1_summary.json"), load_json(key, "m2_report.json")
    ev = s.get("evaluation", {})
    inst = ev.get("instances")
    days = profile["days"]
    span = f"{days:,.0f} days" if days >= 2 else f"{days * 24:,.0f} hours"

    ui.hero(f"Results · {SYSTEM}",
            "Finding incidents in system logs before they spread",
            f"LogPulse read {human(profile['lines'])} log lines covering {span} of the {SYSTEM}. "
            "It learns what normal looks like, flags what is not, and shows the evidence for every alert.")

    if inst:
        healthy = inst["test_instances"] - inst["faulty_instances"]
        ui.stats([
            (human(profile["lines"]), "log lines read", f"{profile['n_templates']} distinct event types"),
            (f"{inst['true_positives']} of {inst['faulty_instances']}", "faulty VMs found",
             f"ranked at the top of {inst['test_instances']} VMs"),
            (f"{inst['false_positives']}", "false alarm" + ("" if inst["false_positives"] == 1 else "s"),
             f"among {healthy} healthy VMs"),
        ])
    else:
        w, b, il = ev["window_level"], ev["severity_baseline"], ev["incident_level"]
        fewer = 1 - w["fp"] / b["fp"] if b.get("fp") else 0
        ui.stats([
            (human(profile["lines"]), "log lines read", f"{profile['n_templates']} distinct event types"),
            (f"{il['detected_share']:.0%}", "of incidents flagged",
             f"{il['detected']} of {il['incidents']} on unseen data"),
            (f"{fewer:.0%}", "fewer false alarms", "than alerting on every error line"),
        ])

    ui.section("How LogPulse works", "Day 1 builds the eyes of the system. Day 2 adds reasoning and advice.")
    ui.steps([
        ("1", "Read and structure", "Raw lines become time, service, level and message, grouped into event types.", "done"),
        ("2", "Learn normal", "Per-window baselines for volume, errors, latency and event mix.", "done"),
        ("3", "Detect anomalies", "Four independent signals vote: spikes, new patterns, unusual errors, odd mix.", "done"),
        ("4", "Warn early", "Patterns that appear before incidents, each with its evidence.", "done"),
        ("5", "Correlate, predict, recommend", "Alerts become incidents with a root cause, a risk level and next steps.", "done2"),
        ("6", "Advise", "Answer “why is this happening?” and “what should I do?”.", "done2"),
    ])

    m4_pages.workflow(ctx())

    ui.section("What we learned")
    ui.cards(learned(s, rep, inst))

    ui.section("Explore the results")
    links = [("Logs", "Raw line to structured event, and what normal looks like"),
             ("Anomalies", "What looked wrong, and why"),
             ("Early warnings", "Which signals come before incidents"),
             ("Incidents", "Related alerts as one incident: timeline, root cause, actions"),
             ("Risk & actions", "Incident risk ahead, and what to do about it"),
             ("Advisor", "Replay a moment and ask why, and what to do"),
             ("New logs", "Check logs it has never seen, with what it already learned"),
             ("Report", "Summary and hand-off")]
    for row in (links[:4], links[4:]):
        for col, (title, blurb) in zip(st.columns(4, gap="small"), row):
            with col:
                st.page_link(PAGE_OBJ[title], label=f"{title}  ›")
                st.markdown(f"<div class='lp-linkdesc'>{esc(blurb)}</div>", unsafe_allow_html=True)
        st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)


def learned(s: dict, rep: dict, inst: dict | None) -> list[tuple[str, str]]:
    out = []
    lvs = insights.get("label_vs_severity", {})
    if inst:
        if lvs.get("alerts_that_are_high_severity", 1) == 0:
            out.append(("Errors do not reveal the faults",
                        "None of the faulty VMs logged an error. The faults only show as slow or stalled steps, "
                        "so LogPulse watches how each VM behaves rather than its error count."))
        worst = (s.get("flagged_instances") or [None])[0]
        if worst and worst["evidence"]:
            e = worst["evidence"][0]
            out.append(("Faulty VMs are slow, not loud",
                        f"{e['signal']}: the worst VM took {e['observed']} where healthy VMs take {e['typical']}."))
        if inst.get("median_lead_s"):
            out.append(("The warning comes before the VM finishes",
                        f"LogPulse flags a faulty VM a median {inst['median_lead_s']:.0f} s before its start-up completes."))
    else:
        if "high_severity_lines_that_are_alerts" in lvs:
            out.append(("Error level alone misleads",
                        f"{1 - lvs['high_severity_lines_that_are_alerts']:.0%} of error lines are not part of a real incident. "
                        "Alerting on every error line would mostly create noise."))
        burst = (insights.get("top_burst_windows") or [None])[0]
        if burst:
            out.append(("Incidents arrive as storms",
                        f"The busiest 5-minute window held {burst['error_lines']:,} error lines. "
                        "Failures come in bursts, not as a steady trickle."))
        pre = sorted([p for p in rep.get("precursors", []) if p.get("test_lift")], key=lambda p: -p["test_lift"])
        if pre:
            p = pre[0]
            out.append(("Some failures give notice",
                        f"“{p['pattern']}” makes an incident within {rep['config']['horizon']} "
                        f"{p['test_lift']:.1f}× more likely, about {p['median_lead_min']:.0f} min ahead."))
    return out[:3]


# ---- Logs (Milestone 1) ------------------------------------------------------
FIG_VAR = re.compile(r"&lt;(\*|[A-Z_]+)&gt;")

METRIC_LABELS = {
    "volume": "Log lines", "n_error": "Error lines", "n_fatal": "Fatal lines", "error_rate": "Error rate",
    "latency_p95_ms": "Response time, p95 (ms)", "n_http_5xx": "HTTP 5xx responses", "n_new_templates": "New event types",
    "cat_hardware": "Hardware health events", "cat_network_error": "Network errors", "cat_memory_error": "Memory errors",
    "cat_timeout": "Timeouts", "cat_vm_lifecycle": "VM lifecycle events",
    "res_mem_used_mb": "Host memory used (MB)", "res_disk_used_gb": "Host disk used (GB)", "res_vcpu_used": "Host vCPUs used",
}


def page_logs():
    ga = parse_eval.get("grouping_accuracy")
    ui.hero("Milestone 1 · Explore and structure",
            "From raw text to structured events",
            f"Every line is split into fields and matched to one of {profile['n_templates']} event types. "
            "From those, LogPulse measures what normal looks like.")
    ui.stats([
        (f"{profile['parse_coverage']:.0%}", "of lines parsed", f"{profile['malformed_lines']:,} malformed lines kept aside"),
        (f"{profile['n_templates']}", "event types", f"{profile['compression_ratio']:,.0f}× fewer than raw lines"),
        (f"{ga:.0%}" if ga is not None else "–", "parsing accuracy", "against Loghub’s hand-labelled sample"),
    ])

    # 1. trace one line
    ui.section("One line, three stages", "Personal data such as IPs and user IDs is masked before storage.")
    tmpl = q(key, """select template_id, pattern, category, count, is_key_event
                     from {templates} order by is_key_event desc, count desc""")
    labels = (tmpl["pattern"].str.slice(0, 90) + "  ·  " + tmpl["count"].map("{:,} lines".format)).tolist()
    pick = st.selectbox("Example event type", range(len(labels)), format_func=lambda i: labels[i], key=f"trace_{key}")
    t = tmpl.iloc[pick]
    r = q(key, f"""select * exclude (label, is_alert) from {{events}}
                   where template_id = '{t.template_id}' order by ts limit 1""").iloc[0]
    offs = load_offsets(key)
    raw = read_raw_lines(list(ds.files), offs[0], offs[1], [int(r.line_id)]).get(int(r.line_id), "") if offs else ""
    show = [c for c in ["ts", "service", "component", "level", "entity", "request_id", "latency_ms",
                        "status_code", "message"]
            if c in r.index and not pd.isna(r[c]) and str(r[c]) not in ("-", "")]
    names = {"ts": "time", "entity": ENT, "request_id": "request", "latency_ms": "latency (ms)", "status_code": "status"}
    kv = "".join(f"<tr><th>{esc(names.get(c, c))}</th><td>{esc(r[c])}</td></tr>" for c in show)
    a, b, c = st.columns([1.1, 1.1, 1], gap="medium")
    a.markdown(f"<div class='lp-stage'><span>1</span>Raw line</div><div class='lp-code'>{esc(raw)}</div>",
               unsafe_allow_html=True)
    b.markdown(f"<div class='lp-stage'><span>2</span>Structured fields</div><table class='lp-kv'>{kv}</table>",
               unsafe_allow_html=True)
    pat = FIG_VAR.sub(r"<span class='var'>&lt;\1&gt;</span>", esc(t.pattern))
    c.markdown(f"<div class='lp-stage'><span>3</span>Event type</div><div class='lp-code'>{pat}</div>"
               f"<div class='lp-small'>{esc(t.category.replace('_', ' '))} · seen {int(t['count']):,} times. "
               "Highlighted parts vary from line to line.</div>", unsafe_allow_html=True)

    # 2. what the logs contain
    ui.section("What the logs contain")
    left, right = st.columns([2, 3], gap="large")
    with left:
        ui.chart_title("Lines per event category", "Log scale")
        cat = q(key, "select category, sum(count) n from {templates} group by 1 order by 2")
        cat["category"] = cat["category"].str.replace("_", " ").str.capitalize()
        ui.chart(ui.hbar(cat, "n", "category", "lines", max(220, 26 * len(cat) + 40)))
    with right:
        bucket = "week" if profile["days"] > 60 else "day" if profile["days"] > 10 else "hour" if profile["days"] > 1 else "minute"
        ui.chart_title(f"Lines per {bucket} by severity", "Log scale. Gaps are periods without logs.")
        vol = q(key, f"""select date_trunc('{bucket}', ts) as t,
                            case when severity = 0 then 'Info' when severity = 1 then 'Warning'
                                 when severity = 2 then 'Error' else 'Fatal' end as severity,
                            count(*) as lines from {{events}} group by 1,2 order by 1""")
        step = {"week": "7D", "day": "1D", "hour": "1h", "minute": "1min"}[bucket]
        vol = ui.break_gaps(vol, "t", "severity", max(MAX_GAP, pd.Timedelta(step) * 1.5))
        fig = go.Figure()
        for name, color in ui.LEVEL_LINE.items():
            d = vol[vol["severity"] == name]
            if len(d):
                fig.add_trace(go.Scatter(x=d["t"], y=d["lines"], name=name, mode="lines", connectgaps=False,
                                         line=dict(color=color, width=2),
                                         hovertemplate=name + ": %{y:,} lines<extra></extra>"))
        fig.update_yaxes(type="log", dtick=1, tickformat="~s")
        fig.update_layout(hovermode="x unified")
        ui.chart(ui.style(fig, max(220, 26 * len(cat) + 40), legend=True))

    # 3. baselines
    ui.section("What normal looks like", f"Measured per {ds.window} window. Anomaly detection compares every window "
                                         "against these baselines.")
    cols = q(key, "select * from {metrics} limit 1").columns
    opts = {k: v for k, v in METRIC_LABELS.items() if k in cols}
    default = "latency_p95_ms" if "latency_p95_ms" in opts else "volume"
    c1, _ = st.columns([1, 2])
    m = c1.selectbox("Metric", list(opts), index=list(opts).index(default), format_func=opts.get, key=f"metric_{key}")
    trunc = "hour" if profile["days"] > 10 else None
    agg = "avg" if m == "error_rate" else "max" if m.startswith(("latency", "res_")) else "sum"
    tcol = f"date_trunc('{trunc}', \"window\")" if trunc else '"window"'
    d = q(key, f"select {tcol} as t, {agg}({m}) as v from {{metrics}} where service = 'ALL' group by 1 order by 1")
    d = ui.break_gaps(d, "t", None, MAX_GAP)
    med = float(d["v"].median())
    fig = go.Figure(go.Scattergl(x=d["t"], y=d["v"], mode="lines", connectgaps=False, name=opts[m],
                                 line=dict(width=1.4, color=ui.BLUE), hovertemplate="%{x}<br>%{y:,.3~f}<extra></extra>"))
    fig.add_hline(y=med, line=dict(color=ui.INK2, width=1, dash="dash"),
                  annotation=dict(text=f"typical {med:,.3g}", font=dict(color=ui.INK2, size=11), xanchor="left", x=0))
    logy = med > 0 and float(d["v"].max()) / med > 50
    if logy:
        fig.update_yaxes(type="log", dtick=1, tickformat="~s")
    ui.chart_title(f"{opts[m]} per {trunc or ds.window}",
                   "Dashed line: the typical (median) value." + (" Log scale." if logy else ""))
    ui.chart(ui.style(fig, 260))

    with st.expander(f"All {profile['n_templates']} event types"):
        tt = q(key, "select template_id, pattern, category, main_service, main_level, count, n_entities "
                    "from {templates} order by count desc")
        st.dataframe(tt, hide_index=True, width="stretch", height=380, column_config={
            "template_id": st.column_config.TextColumn("ID", width="small"),
            "pattern": st.column_config.TextColumn("Pattern", width="large"),
            "category": "Category", "main_service": "Service", "main_level": "Level",
            "count": st.column_config.NumberColumn("Lines", format="localized"),
            "n_entities": st.column_config.NumberColumn(f"{ENT_T}s", format="localized")})


# ---- Shell -------------------------------------------------------------------
PAGES = {
    "Overview": (page_overview, "overview"),
    "Logs": (page_logs, "logs"),
    "Anomalies": (lambda: m2_pages.page_anomalies(ctx()), "anomalies"),
    "Early warnings": (lambda: m2_pages.page_warnings(ctx()), "warnings"),
    "Incidents": (lambda: m3_pages.page_incidents(ctx()), "incidents"),
    "Risk & actions": (lambda: m3_pages.page_risk(ctx()), "risk"),
    "Advisor": (lambda: m4_pages.page_advisor(ctx()), "advisor"),
    "New logs": (lambda: new_pages.page_newlogs(ctx()), "newlogs"),
    "Report": (lambda: m2_pages.page_report(ctx()), "report"),
}
PAGE_OBJ = {t: st.Page(f, title=t, url_path=u, default=(t == "Overview")) for t, (f, u) in PAGES.items()}


def ctx() -> m2_pages.Ctx:
    c = m2_pages.Ctx()
    c.key, c.folder, c.q = key, folder(key), q
    c.ENT, c.GRP, c.window, c.system = ENT, GRP, ds.window, SYSTEM
    c.ref_files = tuple(ds.extra.get("reference_files", ()))
    return c


nav = st.navigation(list(PAGE_OBJ.values()), position="top")

available = [k for k in DATASETS if (folder(k) / "events.parquet").exists() and not k.endswith("_sample")]
if not available:
    st.error("No processed data found. Run `python -m logpulse.pipeline --all` first.")
    st.stop()
SYSTEMS = {"bgl": "BGL supercomputer", "openstack": "OpenStack cloud"}

if st.session_state.get("_ds") not in available:
    st.session_state["_ds"] = available[0]
_, right = st.columns([3, 1.2])
with right:
    choice = st.segmented_control("Dataset", available, default=st.session_state["_ds"],
                                  format_func=lambda k: SYSTEMS.get(k, DATASETS[k].title), key="ds_control",
                                  label_visibility="collapsed")
    if choice:
        st.session_state["_ds"] = choice
key = st.session_state["_ds"]

ds = DATASETS[key]
SYSTEM = SYSTEMS.get(key, ds.title)
profile = load_json(key, "profile.json")
insights = load_json(key, "insights_m1.json")
parse_eval = load_json(key, "parsing_eval.json")
ENT, GRP = profile.get("entity_name", "entity"), profile.get("group_name", "group")
ENT_T = ENT[:1].upper() + ENT[1:]
MAX_GAP = pd.Timedelta(ds.max_gap)

nav.run()

ui.footer("LogPulse · Predictive incident intelligence",
          "Incident labels are used only to grade results, never to detect.")
