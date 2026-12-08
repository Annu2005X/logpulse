"""Milestone 2 pages: Anomalies and Early warnings. Imported by dashboard.py, which owns the shell."""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DETECTOR_NAMES = {"spike": "Metric spike", "novelty": "New pattern", "mix": "Event mix", "error": "Unusual error"}
SEV = {"high": ("#dc3c3d", "High"), "medium": ("#f18a59", "Medium"), "low": ("#fbb315", "Low")}

CSS = """
<style>
.lp-badge {display:inline-flex; align-items:center; gap:.4rem; font-size:.8125rem; color:var(--ink); font-weight:500;}
.lp-badge i {width:9px; height:9px; border-radius:2px; display:inline-block;}
.lp-ep-h {display:flex; flex-wrap:wrap; align-items:center; gap:.5rem 1.25rem; margin:.25rem 0 .75rem;}
.lp-ep-h .id {font-family:var(--mono); font-size:.95rem; color:var(--ink); font-weight:500;}
.lp-ep-h .m {font-size:.8125rem; color:var(--ink-3); font-variant-numeric:tabular-nums;}
.lp-explain {background:var(--surface-2); border:1px solid var(--line); border-radius:8px; padding:.85rem 1rem;
             color:var(--ink); font-size:.9375rem; line-height:1.55; max-width:110ch;}
.lp-explain .l {font-size:.75rem; color:var(--ink-3); margin-bottom:.3rem;}
.lp-blk {margin-top:1.1rem;}
.lp-blk .bh {display:flex; justify-content:space-between; font-size:.8125rem; color:var(--ink-2); font-weight:500;
             padding-bottom:.35rem; border-bottom:1px solid var(--line);}
.lp-blk .bh span {color:var(--ink-3); font-weight:400;}
.lp-row {display:grid; grid-template-columns:minmax(0,1fr) auto; gap:1rem; padding:.5rem 0; border-bottom:1px solid var(--line);}
.lp-row .p {font-family:var(--mono); font-size:.78rem; color:var(--ink); line-height:1.45; word-break:break-word;}
.lp-row .s {font-size:.75rem; color:var(--ink-3); margin-top:.15rem;}
.lp-row .r {text-align:right; font-size:.8125rem; color:var(--ink); font-variant-numeric:tabular-nums; white-space:nowrap;}
.lp-row .r span {display:block; font-size:.75rem; color:var(--ink-3);}
.lp-empty {font-size:.8125rem; color:var(--ink-3); padding:.5rem 0;}
.lp-outcome {display:inline-flex; gap:.4rem; align-items:center; font-size:.78rem; color:var(--ink-2);
             border:1px solid var(--line-2); border-radius:999px; padding:.15rem .65rem; margin-top:.75rem;}
.lp-lines {width:100%; border-collapse:collapse; font-family:var(--mono); font-size:.76rem; border:0 !important;}
.lp-lines tr {border:0 !important; background:transparent !important;}
.lp-lines td {padding:.3rem .6rem; border:0 !important; border-bottom:1px solid var(--line) !important; color:var(--ink); vertical-align:top;
              font-variant-numeric:tabular-nums;}
.lp-lines td.t, .lp-lines td.e {color:var(--ink-3); white-space:nowrap;}
.lp-lines td.lv {white-space:nowrap;}
.lp-method {color:var(--ink-2); font-size:.84rem; line-height:1.6; max-width:95ch; margin:0; padding-left:1.1rem;}
.lp-method li {margin:.15rem 0;}
</style>
"""

LEVEL_COLOR = {0: "#8a8b90", 1: "#fbb315", 2: "#f18a59", 3: "#dc3c3d"}


def esc(x) -> str:
    return html.escape(str(x))


def badge(sev: str) -> str:
    color, label = SEV.get(sev, ("#8a8b90", sev.title()))
    return f"<span class='lp-badge'><i style='background:{color}'></i>{label}</span>"


def block(title: str, rows: list[tuple[str, str, str, str]], aside: str = "") -> str:
    """rows: (pattern/main, sub, right value, right sub)"""
    body = "".join(f"<div class='lp-row'><div><div class='p'>{m}</div>" + (f"<div class='s'>{s}</div>" if s else "")
                   + f"</div><div class='r'>{r}" + (f"<span>{rs}</span>" if rs else "") + "</div></div>"
                   for m, s, r, rs in rows) or "<div class='lp-empty'>Nothing notable</div>"
    return f"<div class='lp-blk'><div class='bh'>{esc(title)}<span>{esc(aside)}</span></div>{body}</div>"


def plural(n: int) -> str:
    return f"{n:,} line" + ("" if n == 1 else "s")


def fmt_num(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 10 else f"{x:,.1f}"


@st.cache_data(show_spinner=False)
def load_episodes(path: str) -> list[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []


class Ctx:
    """What the pages need from the shell (set by dashboard.py)."""
    key: str
    folder = None
    q = None
    style = None
    chart = None
    panel_head = None
    section = None
    kpis = None
    break_gaps = None
    ENT: str = "entity"
    GRP: str = "group"
    window: str = "5min"
    ref_files: tuple = ()
    INK = INK2 = INK3 = BLUE = ""


def _ensure_css():
    st.markdown(CSS, unsafe_allow_html=True)


def _report(c: Ctx) -> dict:
    p = c.folder / "m2_report.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _missing():
    st.info("No Milestone 2 output yet. Run `python -m logpulse.agents.log_analysis --all`.")


# ---- Anomalies ---------------------------------------------------------------
def page_anomalies(c: Ctx):
    _ensure_css()
    rep = _report(c)
    if not rep:
        return _missing()
    eps = load_episodes(str(c.folder / "anomalies.json"))
    ev = rep["evaluation"]
    wl, il = ev["window_level"], ev["incident_level"]
    ens, sev = wl["LogPulse ensemble"], wl["Severity: any error or fatal line"]
    inst = rep.get("instances")
    chrono = rep["mode"] == "chronological"
    test_eps = [e for e in eps if e["split"] == "test"]
    counts = pd.Series([e["severity"] for e in test_eps], dtype=object).value_counts()

    if inst:
        c.kpis([
            (f"Faulty {c.ENT}s flagged", f"{inst['true_positives']} of {inst['faulty_instances']}",
             f"Ranked {', '.join(map(str, inst['faulty_ranks']))} of {inst['test_instances']}"),
            ("False alarms", f"{inst['false_positives']}", f"Among {inst['test_instances'] - inst['faulty_instances']} healthy {c.ENT}s"),
            ("Average precision", f"{inst['average_precision']:.2f}", "1.00 means every fault ranked first"),
            ("Window-level episodes", f"{len(eps)}", "System-wide anomalies, all runs"),
        ])
    else:
        c.kpis([
            ("Anomaly episodes", f"{len(test_eps):,}",
             f"Held-out · {counts.get('high', 0)} high · {counts.get('medium', 0)} medium · {counts.get('low', 0)} low"),
            ("Window precision", f"{ens['precision']:.0%}", f"vs {sev['precision']:.0%} alerting on any error line"),
            ("Window recall", f"{ens['recall']:.0%}", f"vs {sev['recall']:.0%} for that severity rule"),
            ("Incidents caught", f"{il['detected']} of {il['incidents']}", f"{il['detected_share']:.0%} of held-out incidents"),
        ])

    if inst:
        _instances_section(c, rep)

    # timeline
    c.section("Anomaly timeline", "Score per window against the alert threshold")
    with st.container(border=True):
        sc = c.q(c.key, 'select min("window") a, max("window") b from {scores}')
        span_days = (sc["b"][0] - sc["a"][0]).total_seconds() / 86400
        bucket = "day" if span_days > 30 else "hour" if span_days > 10 else None
        tcol = f"date_trunc('{bucket}', \"window\")" if bucket else '"window"'
        s = c.q(c.key, f"""select {tcol} as t, max(score) as score, max(gt_has_alert::int) as gt
                           from {{scores}} group by 1 order by 1""")
        c.panel_head("Anomaly score" + (f" · {'daily' if bucket == 'day' else 'hourly'} maximum" if bucket else " · per minute"),
                     "Dashed line: alert threshold set on calibration time. Red ticks: labelled incidents, shown for evaluation only.")
        s = c.break_gaps(s, "t", None, pd.Timedelta("2D") if bucket else pd.Timedelta("30min"))
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=s["t"], y=s["score"], mode="lines", name="Anomaly score", connectgaps=False,
                                   line=dict(color=c.BLUE, width=1.2), hovertemplate="%{x}<br>score %{y:.2f}<extra></extra>"))
        g = s[s["gt"] == 1]
        fig.add_trace(go.Scattergl(x=g["t"], y=np.full(len(g), -0.6), mode="markers", name="Labelled incident (evaluation)",
                                   marker=dict(symbol="line-ns-open", size=9, color="#dc3c3d", line=dict(width=1.5)),
                                   hovertemplate="%{x}<br>labelled incident<extra></extra>"))
        fig.add_hline(y=ev["threshold"], line=dict(color=c.INK2, width=1, dash="dash"))
        if chrono and ev["split"]["test_start"]:
            fig.add_vline(x=pd.Timestamp(ev["split"]["test_start"]), line=dict(color=c.INK3, width=1))
            fig.add_annotation(x=pd.Timestamp(ev["split"]["test_start"]), y=1, yref="paper", text="held-out from here",
                               showarrow=False, xanchor="left", xshift=6, font=dict(color=c.INK3, size=11))
        fig.update_layout(hovermode="closest")
        c.chart(c.style(fig, 280, legend=True))

    # episodes
    c.section("Episodes", "Consecutive flagged windows merged into one episode")
    f1, f2, _ = st.columns([1.4, 1.2, 2])
    sev_pick = f1.segmented_control("Severity", ["high", "medium", "low"], selection_mode="multi",
                                    default=["high", "medium"] if len(eps) > 60 else ["high", "medium", "low"],
                                    format_func=lambda x: SEV[x][1], key=f"sev_{c.key}")
    period = "All"
    if chrono:
        period = f2.segmented_control("Period", ["Held-out", "All"], default="Held-out", key=f"per_{c.key}") or "Held-out"
    view = [e for e in eps if e["severity"] in (sev_pick or []) and (period == "All" or e["split"] == "test")]
    if not view:
        st.caption("No episodes match these filters.")
        return
    view = sorted(view, key=lambda e: e["peak_score"], reverse=True)
    df = pd.DataFrame([{
        "ID": e["id"], "Start": pd.Timestamp(e["start"]),
        "Minutes": (pd.Timestamp(e["end"]) - pd.Timestamp(e["start"])).total_seconds() / 60,
        "Severity": SEV[e["severity"]][1], "Score": e["peak_score"],
        "Signals": ", ".join(DETECTOR_NAMES[d] for d in e["detectors"]) or "Ensemble",
        "Explanation": e["summary"], "Lines": e["lines"],
        "Labelled outcome (eval)": ("Incident" if e["gt_overlap"] else
                                    f"Incident {e['gt_lead_min']:.0f} min later" if e.get("gt_precedes_incident") else "None"),
    } for e in view])
    sel = st.dataframe(df, hide_index=True, width="stretch", height=300, on_select="rerun", selection_mode="single-row",
                       key=f"eptab_{c.key}_{period}_{'-'.join(sev_pick or [])}",
                       column_config={
                           "Start": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
                           "Minutes": st.column_config.NumberColumn(format="%d", width="small"),
                           "Score": st.column_config.NumberColumn(format="%.2f", width="small"),
                           "Explanation": st.column_config.TextColumn(width="large"),
                           "Lines": st.column_config.NumberColumn(format="localized", width="small")})
    rows = sel.selection.rows if sel and sel.selection else []
    ep = view[rows[0]] if rows else view[0]
    st.caption("Select a row to inspect its evidence." if not rows else " ")
    _episode_detail(c, ep, ev["threshold"])


def _episode_detail(c: Ctx, ep: dict, threshold: float):
    start, end = pd.Timestamp(ep["start"]), pd.Timestamp(ep["end"])
    mins = (end - start).total_seconds() / 60
    with st.container(border=True):
        st.markdown(
            f"<div class='lp-ep-h'><span class='id'>{esc(ep['id'])}</span>{badge(ep['severity'])}"
            f"<span class='m'>{start:%Y-%m-%d %H:%M} → {end:%H:%M} · {mins:.0f} min · {ep['lines']:,} lines · "
            f"{ep['error_lines']:,} error lines · score {ep['peak_score']:.2f}</span></div>"
            f"<div class='lp-explain'><div class='l'>Log Analysis Agent · explanation</div>{esc(ep['summary'])}</div>",
            unsafe_allow_html=True)
        left, right = st.columns(2, gap="large")
        ue = [(esc(u["pattern"][:160]), esc(f"{u['template_id']} · {u['category']}"), plural(u["lines"]),
               "never in baseline" if u["baseline_share"] == 0 else f"usually {u['baseline_share']:.2%} of windows")
              for u in ep.get("unusual_errors", [])]
        sp = [(esc(s["label"].capitalize()), "", f"{fmt_num(s['observed'])} vs {fmt_num(s['baseline'])}",
               f"z {s['z']:+.1f}") for s in ep["spikes"]]
        shown = {u["template_id"] for u in ep.get("unusual_errors", [])}   # don't repeat a template in two blocks
        nv = [(esc(n["pattern"][:160]), esc(f"{n['template_id']} · {n['category']}"), plural(n["lines"]),
               "first time ever" if n["new"] else f"seen {n['seen_before']}× before")
              for n in ep["novel_templates"] if n["template_id"] not in shown]
        mx = [(esc(m["pattern"][:160]), esc(m["template_id"]),
               f"{'↑' if m['direction'] == 'surge' else '↓'} {fmt_num(m['observed'])} vs {fmt_num(m['baseline'])}",
               "surge" if m["direction"] == "surge" else "went silent") for m in ep["mix"]]
        with left:
            st.markdown(block("Unusual errors", ue, "rare in the baseline") + block("Metric spikes", sp, "peak window vs baseline"),
                        unsafe_allow_html=True)
        with right:
            scope = [(esc(f"{c.GRP} {g['name']}"), "", plural(g["lines"]), "") for g in ep["top_groups"]]
            scope += [(esc(f"{c.ENT} {g['name']}"), "", plural(g["lines"]), "") for g in ep["top_entities"][:2]]
            st.markdown(block("New or rare patterns", nv) + block("Event mix shifts", mx, "peak window")
                        + block("Where", scope), unsafe_allow_html=True)

        # context chart around the episode
        pad = pd.Timedelta("12h") if pd.Timedelta(c.window) >= pd.Timedelta("5min") else pd.Timedelta("45min")
        s = c.q(c.key, f"""select "window", score, gt_has_alert from {{scores}}
                           where "window" >= '{start - pad}' and "window" < '{end + pad}'
                           order by "window" """)
        st.markdown("<div class='lp-blk'><div class='bh'>Context<span>score around the episode</span></div></div>",
                    unsafe_allow_html=True)
        fig = go.Figure(go.Scatter(x=s["window"], y=s["score"], mode="lines", line=dict(color=c.BLUE, width=1.6),
                                   hovertemplate="%{x}<br>score %{y:.2f}<extra></extra>"))
        fig.add_vrect(x0=start, x1=end, fillcolor="rgba(51,140,237,0.14)", line_width=0)
        fig.add_hline(y=threshold, line=dict(color=c.INK2, width=1, dash="dash"))
        g = s[s["gt_has_alert"]]
        if len(g):
            fig.add_trace(go.Scatter(x=g["window"], y=np.full(len(g), -0.4), mode="markers",
                                     marker=dict(symbol="line-ns-open", size=9, color="#dc3c3d", line=dict(width=1.5)),
                                     hovertemplate="%{x}<br>labelled incident<extra></extra>"))
        c.chart(c.style(fig, 200))

        # sample lines from the peak window
        pk = pd.Timestamp(ep["peak_window"])
        lines = c.q(c.key, f"""select ts, entity, level, severity, message from {{events}}
                               where ts >= '{pk}' and ts < '{pk + pd.Timedelta(c.window)}'
                               order by severity desc, ts limit 8""")
        rows = "".join(
            f"<tr><td class='t'>{r.ts:%H:%M:%S}</td><td class='e'>{esc(r.entity)}</td>"
            f"<td class='lv' style='color:{LEVEL_COLOR.get(int(r.severity), '#8a8b90')}'>{esc(r.level)}</td>"
            f"<td>{esc(str(r.message)[:180])}</td></tr>" for r in lines.itertuples())
        st.markdown(f"<div class='lp-blk'><div class='bh'>Sample lines<span>peak window, most severe first · PII masked</span></div>"
                    f"<table class='lp-lines'>{rows}</table></div>", unsafe_allow_html=True)
        outcome = ("Overlaps a labelled incident" if ep["gt_overlap"] else
                   f"A labelled incident started {ep['gt_lead_min']:.0f} min after this episode began"
                   if ep.get("gt_precedes_incident") else "No labelled incident during or shortly after")
        st.markdown(f"<span class='lp-outcome'>Evaluation · {esc(outcome)}</span>", unsafe_allow_html=True)


# ---- OpenStack instances -----------------------------------------------------
@st.cache_data(show_spinner=False)
def step_profile(events_path: str, ref_files: tuple) -> pd.DataFrame:
    e = pd.read_parquet(events_path, columns=["ts", "entity", "template_id", "file_idx"])
    e = e[e["entity"].notna() & ~e["entity"].isin(["-", ""])].sort_values(["entity", "ts"])
    e["prev"] = e.groupby("entity")["template_id"].shift(1)
    e["gap_s"] = e.groupby("entity")["ts"].diff().dt.total_seconds()
    e["step"] = e["prev"].astype(str) + ">" + e["template_id"].astype(str)
    return e[e["file_idx"].isin(ref_files)].groupby("step")["gap_s"].median()


def _instances_section(c: Ctx, rep: dict):
    c.section(f"{c.ENT.capitalize() if c.ENT.islower() else c.ENT} lifecycles",
              "Each instance judged against the healthy reference runs")
    inst = c.q(c.key, "select * from {instances} where not reference order by score desc")
    top = inst.head(15).copy()
    tab = pd.DataFrame({
        "Instance": top["entity"].str.slice(0, 13) + "…",
        "Score (z)": top["score"].round(1),
        "Lifecycle (s)": top["lifecycle_s"].round(1),
        "Slowest operation (s)": (top["max_latency_ms"] / 1000).round(1),
        "Flagged": top["flag"],
        "Labelled faulty (eval)": top["gt_faulty"].astype(bool),
    })
    left, right = st.columns([5, 6], gap="medium")
    with left:
        sel = st.dataframe(tab, hide_index=True, width="stretch", height=420, on_select="rerun",
                           selection_mode="single-row", key=f"inst_{c.key}",
                           column_config={"Flagged": st.column_config.CheckboxColumn(width="small"),
                                          "Labelled faulty (eval)": st.column_config.CheckboxColumn(width="small")})
    rows = sel.selection.rows if sel and sel.selection else []
    r = top.iloc[rows[0] if rows else 0]
    with right, st.container(border=True):
        ev = json.loads(r["evidence"]) if isinstance(r["evidence"], str) else []
        lead = f" · first warning {r['lead_s']:.0f} s before the lifecycle completed" if pd.notna(r["lead_s"]) else ""
        st.markdown(f"<div class='lp-ep-h'><span class='id'>{esc(r['entity'][:18])}…</span>"
                    f"{badge('high' if r['score'] >= 8 else 'medium' if r['flag'] else 'low')}"
                    f"<span class='m'>score {r['score']:.1f} · {r['lifecycle_s']:.1f} s lifecycle{lead}</span></div>",
                    unsafe_allow_html=True)
        rows_html = [(esc(x["signal"]), esc(x.get("detail", "")), f"{esc(x['observed'])} vs {esc(x['typical'])}", f"z {x['z']:+.1f}")
                     for x in ev]
        st.markdown(block("Evidence", rows_html, "this instance vs healthy runs"), unsafe_allow_html=True)
        # per-step timing vs typical
        steps = c.q(c.key, f"""select ts, template_id from {{events}} where entity = '{r['entity']}' order by ts""")
        tpl = c.q(c.key, "select template_id, pattern from {templates}").set_index("template_id")["pattern"]
        prof = step_profile(str(c.folder / "events.parquet"), tuple(c.ref_files))
        steps["gap_s"] = steps["ts"].diff().dt.total_seconds()
        steps["step"] = steps["template_id"].shift(1).astype(str) + ">" + steps["template_id"].astype(str)
        steps["typical"] = steps["step"].map(prof)
        steps = steps.dropna(subset=["gap_s"])
        steps["label"] = [f"{i + 1:02d} {tpl.get(t, t)[:38]}" for i, t in enumerate(steps["template_id"])]
        st.markdown("<div class='lp-blk'><div class='bh'>Time spent before each step<span>bar: this instance · tick: healthy median</span></div></div>",
                    unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(y=steps["label"], x=steps["gap_s"], orientation="h", name="This instance",
                             marker=dict(color=c.BLUE, cornerradius=2),
                             hovertemplate="%{y}<br>%{x:.1f} s<extra></extra>"))
        fig.add_trace(go.Scatter(y=steps["label"], x=steps["typical"], mode="markers", name="Healthy median",
                                 marker=dict(symbol="line-ns-open", size=14, color=c.INK, line=dict(width=2)),
                                 hovertemplate="%{y}<br>healthy median %{x:.1f} s<extra></extra>"))
        fig.update_yaxes(autorange="reversed", tickfont=dict(family="IBM Plex Mono, monospace", size=10))
        c.chart(c.style(fig, 22 * len(steps) + 60, legend=True))


# ---- Early warnings -----------------------------------------------------------
def page_warnings(c: Ctx):
    _ensure_css()
    rep = _report(c)
    if not rep:
        return _missing()
    ev = rep["evaluation"]
    wl, il, sp = ev["window_level"], ev["incident_level"], ev["split"]
    inst = rep.get("instances")
    chrono = rep["mode"] == "chronological"

    if chrono:
        c.kpis([
            ("Incidents flagged", f"{il['detected_share']:.0%}", f"{il['detected']} of {il['incidents']} held-out incidents"),
            (f"Warned up to {il['horizon']} ahead", f"{il['warned_share']:.0%}",
             f"vs {il['chance_warned_share']:.0%} at random quiet moments"),
            ("Median lead time", f"{il['median_lead_min']:.0f} min" if il["median_lead_min"] else "–", "for incidents warned in advance"),
            ("Precursor patterns", f"{sum(1 for p in rep.get('precursors', []) if (p['test_lift'] or 0) >= 1.5)}",
             "Keep ≥ 1.5× lift on held-out time"),
        ])
    elif inst:
        c.kpis([
            (f"Faulty {c.ENT}s warned", f"{inst['true_positives']} of {inst['faulty_instances']}", "Before their lifecycle completed"),
            ("Median lead", f"{inst['median_lead_s']:.0f} s" if inst["median_lead_s"] else "–", "First warning → lifecycle end"),
            ("False-alarm rate", f"{inst['reference_false_alarm_rate']:.1%}", "On healthy reference runs"),
            ("ROC AUC", f"{inst['roc_auc']:.2f}" if inst.get("roc_auc") else "–", f"{inst['test_instances']} instances scored"),
        ])

    if chrono and rep.get("precursors"):
        c.section("Leading indicators", f"Learned on the first {int(rep['config']['calib_frac'] * 100)}% of the timeline, re-measured on the rest")
        pre = pd.DataFrame(rep["precursors"])
        pre = pre.assign(test_lift=pre["test_lift"].astype(float))
        st.dataframe(
            pre[["pattern", "category", "calib_lift", "test_lift", "median_lead_min", "calib_windows", "test_windows"]],
            hide_index=True, width="stretch",
            column_config={
                "pattern": st.column_config.TextColumn("Pattern seen on a quiet window", width="large"),
                "category": "Category",
                "calib_lift": st.column_config.NumberColumn("Lift · calibration", format="%.1f×"),
                "test_lift": st.column_config.ProgressColumn("Lift · held-out", format="%.1f×", min_value=0,
                                                             max_value=float(max(3.0, pre["test_lift"].max(skipna=True) or 3))),
                "median_lead_min": st.column_config.NumberColumn("Median lead (min)", format="%d"),
                "calib_windows": st.column_config.NumberColumn("Seen · calibration", format="%d"),
                "test_windows": st.column_config.NumberColumn("Seen · held-out", format="%d"),
            })
        st.caption(f"Lift = how much more likely an incident starts within {il['horizon']} after the pattern appears "
                   "on a quiet window, compared with any quiet window. Patterns that are themselves failure lines are excluded.")

    if inst:
        c.section("Warning lead per faulty instance", "Evaluation only: which instances were labelled faulty")
        df = c.q(c.key, """select entity, start, first_warning, "end", lead_s, score from {instances}
                          where gt_faulty and not reference order by score desc""")
        df = df.assign(entity=df["entity"].str.slice(0, 18) + "…")
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"entity": "Instance", "start": st.column_config.DatetimeColumn("Lifecycle start", format="HH:mm:ss"),
                                    "first_warning": st.column_config.DatetimeColumn("First warning", format="HH:mm:ss"),
                                    "end": st.column_config.DatetimeColumn("Lifecycle end", format="HH:mm:ss"),
                                    "lead_s": st.column_config.NumberColumn("Lead (s)", format="%.0f"),
                                    "score": st.column_config.NumberColumn("Score (z)", format="%.1f")})

    c.section("How good is detection?",
              f"{'Held-out' if chrono else 'Abnormal run'} · {sp['test_windows']:,} windows · {sp['test_alert_windows']} with a labelled incident")
    rows = []
    for name, m in wl.items():
        rows.append({"Method": name.replace(" detector alone", " detector only").capitalize() if "detector" in name else name,
                     "Windows flagged": m["flag_rate"], "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                     "Avg. precision": m.get("average_precision", np.nan)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Method": st.column_config.TextColumn(width="large"),
                                "Windows flagged": st.column_config.NumberColumn(format="percent"),
                                "Precision": st.column_config.NumberColumn(format="percent"),
                                "Recall": st.column_config.NumberColumn(format="percent"),
                                "F1": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
                                "Avg. precision": st.column_config.NumberColumn(format="%.2f")})
    if not chrono:
        st.caption("System-wide windows cannot see a few faulty VMs among hundreds; that is why the agent judges each instance "
                   "on its own lifecycle (see Anomalies).")

    with st.expander("Method and guard-rails"):
        st.markdown(
            "<ul class='lp-method'>"
            "<li>Detectors never see labels. Labels are only used to score them, and to learn precursors on calibration time.</li>"
            + ("<li>Chronological split: thresholds and baselines come from the first 30% of the timeline; every number on "
               "this page is measured on the remaining 70%.</li>" if chrono else
               "<li>Baselines come from the two healthy runs Loghub provides; the abnormal run is scored against them.</li>")
            + "<li>Four signals: metric spikes (robust z vs rolling baseline), new or rare templates, unusual event mix "
              "(Isolation Forest) and unusual errors (errors rarely seen in the baseline). Chronic background errors score near zero.</li>"
              "<li>Early warnings only count when raised on a quiet window, and are compared with the same check at random quiet moments.</li>"
              "</ul>", unsafe_allow_html=True)


# ---- Day 1 summary ------------------------------------------------------------
def page_summary(c: Ctx):
    _ensure_css()
    p = c.folder / "day1_summary.json"
    if not p.exists():
        return _missing()
    s = json.loads(p.read_text(encoding="utf-8"))
    md = (c.folder / "day1_summary.md").read_text(encoding="utf-8")
    h, ev = s["headline"], s["evaluation"]
    if ev.get("instances"):
        i = ev["instances"]
        det = ("Faulty instances found", f"{i['true_positives']} of {i['faulty_instances']}", f"{i['false_positives']} false alarm(s) · AP {i['average_precision']:.2f}")
    else:
        w, b = ev["window_level"], ev["severity_baseline"]
        det = ("Detection F1 · held-out", f"{w['f1']:.2f}", f"vs {b['f1']:.2f} alerting on any error line")
    c.kpis([("Log lines analysed", f"{h['lines']:,}", f"{h['templates']} templates · {h['services']} services"),
            ("Anomaly episodes", f"{h['episodes_in_scope']:,}", f"On {h['scope']}"),
            ("Medium or high", f"{h['serious_episodes']:,}", "Need attention"),
            det])
    st.download_button("Download Day 1 report (Markdown)", md, file_name=f"logpulse_day1_{s['dataset']}.md",
                       mime="text/markdown", icon=":material/download:")

    def lst(items):
        return "<ol class='lp-method'>" + "".join(f"<li>{esc(x)}</li>" for x in items) + "</ol>"
    left, right = st.columns(2, gap="large")
    with left:
        c.section("What exploration found")
        st.markdown(lst(s["findings_exploration"]), unsafe_allow_html=True)
    with right:
        c.section("What detection found")
        st.markdown(lst(s["findings_detection"]), unsafe_allow_html=True)

    c.section("Top anomalies", "One row per distinct cause, highest severity first · details on the Anomalies page")
    rows = [(f"{badge(a['severity'])}&nbsp;&nbsp;<span style='font-family:var(--mono)'>{esc(a['id'])}</span>",
             esc(a["summary"]), esc(str(a["start"])[:16]),
             " · ".join(DETECTOR_NAMES[d] for d in a["detectors"])
             + (f"<br>+{a['similar']} similar episode{'s' if a['similar'] != 1 else ''}" if a.get("similar") else ""))
            for a in s["top_anomalies"]]
    st.markdown(block("", rows).replace("class='p'", "class='p' style='font-family:inherit;font-size:.875rem'"),
                unsafe_allow_html=True)

    if s["flagged_instances"]:
        c.section(f"Flagged {c.ENT}s")
        rows = [(esc(i["entity"]), esc("; ".join(f"{e['signal']}: {e['observed']} vs {e['typical']}" for e in i["evidence"])),
                 f"z {i['score']:.1f}", f"{i['lifecycle_s']:.1f} s lifecycle") for i in s["flagged_instances"]]
        st.markdown(block("", rows), unsafe_allow_html=True)

    c.section("Most affected components", "Across medium and high episodes")
    cols = st.columns(3, gap="medium")
    for col, (label, k) in zip(cols, (("Services", "services"), (f"{c.GRP.capitalize()}s", "groups"),
                                      (f"{c.ENT[:1].upper() + c.ENT[1:]}s", "entities"))):
        d = pd.DataFrame(s["affected"].get(k, []))
        with col, st.container(border=True):
            c.panel_head(label, "Episodes involving each")
            if d.empty:
                st.caption("None")
                continue
            d = d.sort_values("episodes")
            fig = go.Figure(go.Bar(x=d["episodes"], y=d["name"].str.slice(0, 22), orientation="h",
                                   marker=dict(color=c.BLUE, cornerradius=3),
                                   customdata=d["lines"], hovertemplate="%{y}<br>%{x} episodes · %{customdata:,} lines<extra></extra>"))
            fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=c.INK2, family="IBM Plex Mono, monospace", size=11))
            c.chart(c.style(fig, 210).update_layout(bargap=0.45))

    if s["leading_indicators"]:
        c.section("Early-warning signals", "Held-out lift of 1.5× or more")
        rows = [(esc(p["pattern"][:150]), esc(p["category"]), f"{p['test_lift']}×", f"~{p['median_lead_min']:.0f} min ahead")
                for p in s["leading_indicators"]]
        st.markdown(block("", rows), unsafe_allow_html=True)

    c.section("Hand-off to Day 2", "What the Correlation, Prediction and Recommendation agents receive")
    hd = pd.DataFrame(s["handoff"])
    st.dataframe(hd[["artefact", "consumer", "use", "rows"]], hide_index=True, width="stretch",
                 column_config={"artefact": st.column_config.TextColumn("Artefact"), "consumer": "Consumer",
                                "use": st.column_config.TextColumn("What it is used for", width="large"),
                                "rows": st.column_config.NumberColumn("Items", format="localized")})
