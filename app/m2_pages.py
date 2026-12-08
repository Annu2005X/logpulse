"""Milestone 2 pages: Anomalies, Early warnings and the Day 1 report. dashboard.py owns the shell."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from ui import esc, md

SIGNALS = {"spike": "metric spike", "novelty": "new pattern", "mix": "unusual event mix", "error": "unusual error"}
QUOTE = re.compile(r"“([^”]+)”")


class Ctx:
    """What the pages need from the shell (filled by dashboard.py)."""
    key: str
    folder = None
    q = None
    ENT: str = "entity"
    GRP: str = "group"
    window: str = "5min"
    system: str = ""
    ref_files: tuple = ()


def _json(c: Ctx, name: str) -> dict | list:
    p = c.folder / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _missing():
    st.info("No Milestone 2 output yet. Run `python -m logpulse.agents.log_analysis --all`.")


def _quotes(text: str) -> str:
    """Escape, then show quoted log patterns in monospace."""
    return QUOTE.sub(r"<span class='lp-q'>\1</span>", esc(text))


def _signals(dets: list[str]) -> str:
    s = ", ".join(SIGNALS[d] for d in dets) or "combined score"
    return s[:1].upper() + s[1:]


def _num(x: float) -> str:
    return "0" if x == 0 else f"{x:,.0f}" if abs(x) >= 10 else f"{x:,.1f}"


def _short(e: str) -> str:
    return e[:8] if len(e) > 20 else e


# ---- Anomalies ---------------------------------------------------------------
def page_anomalies(c: Ctx):
    rep, summ = _json(c, "m2_report.json"), _json(c, "day1_summary.json")
    if not rep:
        return _missing()
    eps = _json(c, "anomalies.json") or []
    ev = rep["evaluation"]
    inst = rep.get("instances")
    chrono = rep["mode"] == "chronological"
    scope = [e for e in eps if e["split"] == "test"] if chrono else eps
    sev = pd.Series([e["severity"] for e in scope], dtype=object).value_counts()

    if inst:
        healthy = inst["test_instances"] - inst["faulty_instances"]
        ui.hero("Milestone 2 · Log Analysis Agent",
                f"{inst['true_positives']} of {inst['faulty_instances']} faulty VMs found among {inst['test_instances']}",
                f"Each VM’s start-up is compared step by step with {inst['reference_instances']:,} VMs from two healthy runs. "
                "The faults never show up as errors, only as slow or stalled steps.")
        ui.stats([
            (f"{inst['true_positives']} of {inst['faulty_instances']}", "faulty VMs found",
             "ranked " + ", ".join(map(str, inst["faulty_ranks"])) + " by anomaly score"),
            (f"{inst['false_positives']}", "false alarm" + ("" if inst["false_positives"] == 1 else "s"),
             f"among {healthy} healthy VMs"),
            (f"{inst['reference_false_alarm_rate']:.1%}", "false alarm rate", "on the healthy reference runs"),
        ])
        _instances(c)
    else:
        il, w, b = ev["incident_level"], ev["window_level"]["LogPulse ensemble"], ev["window_level"]["Severity: any error or fatal line"]
        ui.hero("Milestone 2 · Log Analysis Agent",
                f"{len(scope):,} unusual periods in {ev['split']['test_days']:.0f} days of unseen logs",
                "Each period comes with a plain explanation and the log lines behind it. Thresholds were set on the "
                "first 30% of the timeline; every number here is measured on the rest.")
        ui.stats([
            (f"{il['detected_share']:.0%}", "of incidents flagged", f"{il['detected']} of {il['incidents']} labelled incidents"),
            (f"{w['precision']:.0%}", "of alerts were real", f"vs {b['precision']:.0%} when alerting on any error line"),
            (f"{sev.get('high', 0)}", "high-severity periods", f"plus {sev.get('medium', 0)} medium and {sev.get('low', 0)} low"),
        ])

    if inst:
        ui.section("System-wide view",
                   "The same detectors also watch the whole system minute by minute. A handful of faulty VMs among "
                   "hundreds barely moves these totals, which is why each VM is judged on its own above.")
    else:
        ui.section("When things went wrong",
                   "Anomaly score over time. Above the dashed line LogPulse raises an alert.")
    _timeline(c, ev, chrono)

    top = summ.get("top_anomalies", [])[: (3 if inst else 6)]
    if top:
        ui.section("Top anomalies", "One row per distinct cause, most severe first.")
        rows = "".join(
            f"<div class='lp-item'><div class='when'>{ui.tag(a['severity'])}<br>{esc(str(a['start'])[:16])}</div>"
            f"<div class='what'>{_quotes(a['summary'])}</div>"
            f"<div class='why'>{esc(_signals(a['detectors']))}"
            + (f"<br>+{a['similar']} similar period{'s' if a['similar'] != 1 else ''}" if a.get("similar") else "")
            + "</div></div>" for a in top)
        md(f"<div class='lp-list'>{rows}</div>")

        ui.section("Look closer", "Pick an anomaly to see the evidence behind it.")
        by_id = {e["id"]: e for e in eps}
        ids = [a["id"] for a in top if a["id"] in by_id]
        pick = st.selectbox("Anomaly", ids, key=f"ep_{c.key}", label_visibility="collapsed",
                            format_func=lambda i: f"{i} · {by_id[i]['start'][:16]} · {ui.SEV[by_id[i]['severity']][1]} · "
                                                  f"{by_id[i]['summary'][:80]}…")
        if pick:
            _episode(c, by_id[pick], ev["threshold"])

    with st.expander(f"All {len(scope):,} periods as a table"):
        df = pd.DataFrame([{
            "ID": e["id"], "Start": pd.Timestamp(e["start"]), "Severity": ui.SEV[e["severity"]][1],
            "Explanation": e["summary"], "Signals": _signals(e["detectors"]), "Lines": e["lines"],
            "Graded against labels": ("Incident" if e["gt_overlap"] else
                                      f"Incident {e['gt_lead_min']:.0f} min later" if e.get("gt_precedes_incident") else "No incident"),
        } for e in sorted(scope, key=lambda e: -e["peak_score"])])
        st.dataframe(df, hide_index=True, width="stretch", height=380, column_config={
            "Start": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
            "Explanation": st.column_config.TextColumn(width="large"),
            "Lines": st.column_config.NumberColumn(format="localized")})


def _timeline(c: Ctx, ev: dict, chrono: bool):
    sc = c.q(c.key, 'select min("window") a, max("window") b from {scores}')
    span_days = (sc["b"][0] - sc["a"][0]).total_seconds() / 86400
    bucket = "day" if span_days > 30 else "hour" if span_days > 10 else None
    tcol = f"date_trunc('{bucket}', \"window\")" if bucket else '"window"'
    s = c.q(c.key, f"""select {tcol} as t, max(score) as score, max(gt_has_alert::int) as gt
                       from {{scores}} group by 1 order by 1""")
    s = ui.break_gaps(s, "t", None, pd.Timedelta("2D") if bucket else pd.Timedelta("30min"))
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=s["t"], y=s["score"], mode="lines", name="Anomaly score", connectgaps=False,
                               line=dict(color=ui.BLUE, width=1.4), hovertemplate="%{x}<br>score %{y:.2f}<extra></extra>"))
    g = s[s["gt"] == 1]
    fig.add_trace(go.Scattergl(x=g["t"], y=np.full(len(g), -0.6), mode="markers", name="Labelled incident (for grading)",
                               marker=dict(symbol="line-ns-open", size=10, color=ui.SEV["high"][0], line=dict(width=1.6)),
                               hovertemplate="%{x}<br>labelled incident<extra></extra>"))
    fig.add_hline(y=ev["threshold"], line=dict(color=ui.INK2, width=1, dash="dash"),
                  annotation=dict(text="alert threshold", font=dict(color=ui.INK2, size=11), xanchor="right", x=1))
    if chrono and ev["split"]["test_start"]:
        x0 = pd.Timestamp(ev["split"]["test_start"])
        fig.add_vrect(x0=s["t"].min(), x1=x0, fillcolor=ui.BAND, opacity=0.8, line_width=0, layer="below")
        fig.add_annotation(x=x0, y=1, yref="paper", text="learning period  |  unseen data →", showarrow=False,
                           xanchor="center", yshift=4, font=dict(color=ui.INK3, size=11))
    ui.chart_title("Anomaly score" + (f", {'daily' if bucket == 'day' else 'hourly'} maximum" if bucket else ", per minute"))
    ui.chart(ui.style(fig, 300, legend=True))


def _episode(c: Ctx, ep: dict, threshold: float):
    start, end = pd.Timestamp(ep["start"]), pd.Timestamp(ep["end"])
    mins = max(1, (end - start).total_seconds() / 60)
    md(f"<div style='display:flex;gap:1.25rem;align-items:center;margin-top:.75rem'>{ui.tag(ep['severity'])}"
       f"<span style='color:var(--ink-3);font-size:.9rem'>{start:%d %b %Y, %H:%M} – {end:%H:%M} · {mins:.0f} min · "
       f"{ep['lines']:,} lines</span></div>")
    md(f"<div class='lp-explain'>{_quotes(ep['summary'])}</div>")

    rows = []
    for u in ep.get("unusual_errors", [])[:3]:
        rows.append(("Unusual error", f"<span class='lp-q'>{esc(u['pattern'][:140])}</span>",
                     f"{u['lines']:,} lines", "never seen in normal times" if u["baseline_share"] == 0
                     else f"normally in {u['baseline_share']:.1%} of periods"))
    for s in ep["spikes"][:3]:
        rows.append(("Metric spike", esc(s["label"].capitalize()), _num(s["observed"]), f"typical {_num(s['baseline'])}"))
    shown = {u["template_id"] for u in ep.get("unusual_errors", [])}
    for n in [n for n in ep["novel_templates"] if n["template_id"] not in shown][:2]:
        rows.append(("New pattern" if n["new"] else "Rare pattern", f"<span class='lp-q'>{esc(n['pattern'][:140])}</span>",
                     f"{n['lines']:,} lines", "first time ever" if n["new"] else f"seen {n['seen_before']}× before"))
    for m in ep["mix"][:2]:
        rows.append(("Event mix", f"<span class='lp-q'>{esc(m['pattern'][:140])}</span>",
                     f"{_num(m['observed'])}", f"typical {_num(m['baseline'])}"))
    where = [f"{c.GRP} {g['name']}" for g in ep["top_groups"][:1]] + [f"{c.ENT} {g['name']}" for g in ep["top_entities"][:1]]
    if where:
        rows.append(("Where", esc(" · ".join(where)), "", ""))
    md("<div class='lp-evid'>" + "".join(
        f"<div class='lp-ev'><div class='k'>{k}</div><div class='v'>{v}</div>"
        f"<div class='x'>{x}" + (f" <span>· {y}</span>" if y else "") + "</div></div>" for k, v, x, y in rows) + "</div>")

    left, right = st.columns([1, 1], gap="large")
    with left:
        pad = pd.Timedelta("12h") if pd.Timedelta(c.window) >= pd.Timedelta("5min") else pd.Timedelta("45min")
        s = c.q(c.key, f"""select "window", score from {{scores}}
                           where "window" >= '{start - pad}' and "window" < '{end + pad}' order by "window" """)
        fig = go.Figure(go.Scatter(x=s["window"], y=s["score"], mode="lines", line=dict(color=ui.BLUE, width=1.6),
                                   hovertemplate="%{x}<br>score %{y:.2f}<extra></extra>"))
        fig.add_vrect(x0=start, x1=end + pd.Timedelta(c.window), fillcolor="rgba(0,123,192,0.12)", line_width=0)
        fig.add_hline(y=threshold, line=dict(color=ui.INK2, width=1, dash="dash"))
        ui.chart_title("Score around this period", "Shaded: the flagged period. Dashed: alert threshold.")
        ui.chart(ui.style(fig, 220))
    with right:
        pk = pd.Timestamp(ep["peak_window"])
        lines = c.q(c.key, f"""select ts, level, severity, message from {{events}}
                               where ts >= '{pk}' and ts < '{pk + pd.Timedelta(c.window)}'
                               order by severity desc, ts limit 6""")
        trs = "".join(f"<tr><td class='t'>{r.ts:%H:%M:%S}</td>"
                      f"<td class='lv' style='color:{ui.LEVEL_TEXT.get(int(r.severity), ui.INK2)}'>{esc(r.level)}</td>"
                      f"<td>{esc(str(r.message)[:120])}</td></tr>" for r in lines.itertuples())
        ui.chart_title("Log lines from the peak", "Most severe first. Personal data masked.")
        md(f"<table class='lp-lines'>{trs}</table>")

    outcome = ("this period overlaps a labelled incident." if ep["gt_overlap"] else
               f"a labelled incident started {ep['gt_lead_min']:.0f} min after this period began."
               if ep.get("gt_precedes_incident") else "no labelled incident during or shortly after this period.")
    ui.note(f"<b>Grading only:</b> {esc(outcome)}")


# ---- OpenStack: per-VM view --------------------------------------------------------
@st.cache_data(show_spinner=False)
def step_profile(events_path: str, ref_files: tuple) -> pd.Series:
    e = pd.read_parquet(events_path, columns=["ts", "entity", "template_id", "file_idx"])
    e = e[e["entity"].notna() & ~e["entity"].isin(["-", ""])].sort_values(["entity", "ts"])
    e["prev"] = e.groupby("entity")["template_id"].shift(1)
    e["gap_s"] = e.groupby("entity")["ts"].diff().dt.total_seconds()
    e["step"] = e["prev"].astype(str) + ">" + e["template_id"].astype(str)
    return e[e["file_idx"].isin(ref_files)].groupby("step")["gap_s"].median()


def _instances(c: Ctx):
    ui.section("VMs ranked by how abnormal they are",
               "Top 8 of the abnormal run. “Labelled faulty” is used only to grade the ranking.")
    inst = c.q(c.key, "select * from {instances} where not reference order by score desc")
    top = inst.head(8).copy()

    def why(evj):
        ev = json.loads(evj) if isinstance(evj, str) else []
        return f"{ev[0]['signal']}: {ev[0]['observed']} vs {ev[0]['typical']} normally" if ev else "Within normal range"
    tab = pd.DataFrame({
        "VM": top["entity"].map(_short), "Main reason": top["evidence"].map(why),
        "Score": top["score"].round(1), "Flagged": top["flag"], "Labelled faulty": top["gt_faulty"].astype(bool)})
    st.dataframe(tab, hide_index=True, width="stretch", column_config={
        "Main reason": st.column_config.TextColumn(width="large"),
        "Flagged": st.column_config.CheckboxColumn(width="small"),
        "Labelled faulty": st.column_config.CheckboxColumn(width="small")})

    flagged = top[top["flag"]]
    pick = st.selectbox("Inspect a flagged VM", flagged["entity"].tolist(), format_func=lambda e: f"VM {_short(e)}  ({e})",
                        key=f"vm_{c.key}")
    r = flagged[flagged["entity"] == pick].iloc[0]
    ev = json.loads(r["evidence"]) if isinstance(r["evidence"], str) else []
    md("<div class='lp-evid'>" + "".join(
        f"<div class='lp-ev'><div class='k'>{esc(x['signal'])}</div><div class='v'>{esc(x.get('detail', ''))}</div>"
        f"<div class='x'>{esc(x['observed'])} <span>· normally {esc(x['typical'])}</span></div></div>" for x in ev) + "</div>")

    steps = c.q(c.key, f"select ts, template_id from {{events}} where entity = '{pick}' order by ts")
    tpl = c.q(c.key, "select template_id, pattern from {templates}").set_index("template_id")["pattern"]
    prof = step_profile(str(c.folder / "events.parquet"), tuple(c.ref_files))
    steps["gap_s"] = steps["ts"].diff().dt.total_seconds()
    steps["step"] = steps["template_id"].shift(1).astype(str) + ">" + steps["template_id"].astype(str)
    steps["typical"] = steps["step"].map(prof)
    steps = steps.dropna(subset=["gap_s"])
    steps["label"] = [f"{i + 1:02d} · {tpl.get(t, t)[:42]}" for i, t in enumerate(steps["template_id"])]
    slow = steps["gap_s"] > steps["typical"].fillna(np.inf) * 2 + 1
    fig = go.Figure()
    fig.add_trace(go.Bar(y=steps["label"], x=steps["gap_s"], orientation="h", name="This VM",
                         marker=dict(color=np.where(slow, ui.SEV["high"][0], ui.BLUE)),
                         hovertemplate="%{y}<br>%{x:.1f} s<extra></extra>"))
    fig.add_trace(go.Scatter(y=steps["label"], x=steps["typical"], mode="markers", name="Healthy VMs (median)",
                             marker=dict(symbol="line-ns-open", size=16, color=ui.INK, line=dict(width=2.5)),
                             hovertemplate="%{y}<br>healthy median %{x:.1f} s<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(family=ui.MONO, size=11, color=ui.INK), gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(ticksuffix=" s")
    ui.chart_title("Seconds spent before each start-up step",
                   "Red bars: more than twice as slow as healthy VMs. Black ticks: the healthy median.")
    ui.chart(ui.style(fig, 24 * len(steps) + 70, legend=True))


# ---- Early warnings -----------------------------------------------------------
def page_warnings(c: Ctx):
    rep = _json(c, "m2_report.json")
    if not rep:
        return _missing()
    ev = rep["evaluation"]
    wl, il, sp = ev["window_level"], ev["incident_level"], ev["split"]
    inst = rep.get("instances")
    chrono = rep["mode"] == "chronological"

    if chrono:
        pre = pd.DataFrame(rep.get("precursors", []))
        keep = int((pre["test_lift"].fillna(0) >= 1.5).sum()) if len(pre) else 0
        ui.hero("Milestone 2 · Early-warning signals", "Some incidents can be seen coming",
                f"LogPulse searched the first {int(rep['config']['calib_frac'] * 100)}% of the timeline for log patterns that "
                "appear shortly before incidents, then checked whether they still work on the rest.")
        ui.stats([
            (f"{il['warned_share']:.0%}", "of incidents warned in advance",
             f"up to {il['horizon']} ahead · {il['chance_warned_share']:.0%} by chance"),
            (f"{il['median_lead_min']:.0f} min" if il["median_lead_min"] else "–", "median warning time",
             "for the incidents warned in advance"),
            (f"{keep} of {len(pre)}", "warning patterns hold up", "on unseen data, at 1.5× or more"),
        ])
        if len(pre):
            ui.section("Patterns that come before incidents",
                       f"How much more likely an incident is within {il['horizon']} after the pattern appears during a "
                       "quiet period. 1× is no better than chance.")
            pre = pre.assign(test_lift=pre["test_lift"].astype(float).fillna(0)).sort_values("test_lift")
            good = pre["test_lift"] >= 1.5
            fig = go.Figure(go.Bar(
                y=pre["pattern"].str.slice(0, 52), x=pre["test_lift"], orientation="h",
                marker=dict(color=np.where(good, ui.BLUE, ui.LINE2)),
                text=[f"{x:.1f}×  ·  ~{m:.0f} min ahead" for x, m in zip(pre["test_lift"], pre["median_lead_min"])],
                textposition="outside", textfont=dict(color=ui.INK2, size=12), cliponaxis=False,
                hovertemplate="%{y}<br>%{x:.1f}× more likely<extra></extra>"))
            fig.add_vline(x=1, line=dict(color=ui.INK2, width=1, dash="dash"),
                          annotation=dict(text="chance", font=dict(color=ui.INK2, size=11), yanchor="top", y=0, yshift=-4))
            fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(family=ui.MONO, color=ui.INK, size=11))
            fig.update_xaxes(range=[0, float(pre["test_lift"].max()) * 1.45], ticksuffix="×")
            ui.chart_title("Lift on unseen data", "Blue: holds up at 1.5× or more. Grey: did not hold up.")
            ui.chart(ui.style(fig, 34 * len(pre) + 60).update_layout(bargap=0.4))

        w, b = wl["LogPulse ensemble"], wl["Severity: any error or fatal line"]
        ui.section("Better alerts than “any error line”",
                   f"Measured on {sp['test_windows']:,} unseen {c.window} windows, "
                   f"{sp['test_alert_windows']:,} of which contain a labelled incident.")
        _compare(w, b)
        fewer = 1 - w["fp"] / b["fp"] if b.get("fp") else 0
        ui.note(f"LogPulse raises <b>{fewer:.0%} fewer false alarms</b> ({w['fp']:,} vs {b['fp']:,}) and misses "
                f"{w['fn']} of {w['tp'] + w['fn']:,} incident windows that the error-line rule catches.")
    elif inst:
        ui.hero("Milestone 2 · Early-warning signals", "Faulty VMs are flagged before they finish starting",
                "A warning fires as soon as one start-up step runs abnormally long, without waiting for the VM to finish.")
        ui.stats([
            (f"{inst['true_positives']} of {inst['faulty_instances']}", "faulty VMs warned early",
             "before their start-up completed"),
            (f"{inst['median_lead_s']:.0f} s" if inst["median_lead_s"] else "–", "median warning time",
             "first warning to end of start-up"),
            (f"{inst['reference_false_alarm_rate']:.1%}", "false alarm rate", "on healthy reference runs"),
        ])
        ui.section("When the warning fired", "Grey bar: how long the faulty VM’s start-up took. Diamond: when LogPulse first warned.")
        df = c.q(c.key, """select entity, start, first_warning, "end", lead_s from {instances}
                          where gt_faulty and not reference order by start""")
        df["vm"] = df["entity"].map(lambda e: f"VM {_short(e)}")
        df["dur"] = (df["end"] - df["start"]).dt.total_seconds()
        df["warn"] = (df["first_warning"] - df["start"]).dt.total_seconds()
        fig = go.Figure()
        fig.add_trace(go.Bar(y=df["vm"], x=df["dur"], orientation="h", name="Start-up duration",
                             marker=dict(color=ui.LINE2), hovertemplate="%{y}<br>start-up took %{x:.0f} s<extra></extra>"))
        fig.add_trace(go.Scatter(y=df["vm"], x=df["warn"], mode="markers+text", name="First warning",
                                 marker=dict(color=ui.BLUE, size=14, symbol="diamond"),
                                 text=[f"warned {l:.0f} s before the end" for l in df["lead_s"]],
                                 textposition="top center", textfont=dict(color=ui.INK, size=12),
                                 hovertemplate="%{y}<br>first warning after %{x:.0f} s<extra></extra>"))
        fig.update_yaxes(tickfont=dict(family=ui.MONO, color=ui.INK), gridcolor="rgba(0,0,0,0)")
        fig.update_xaxes(ticksuffix=" s", range=[0, float(df["dur"].max()) * 1.08])
        ui.chart_title("Seconds since each VM’s start-up began")
        ui.chart(ui.style(fig, 80 * len(df) + 80, legend=True).update_layout(bargap=0.55))

        ui.section("Why not alert on the whole system?")
        w = wl["LogPulse ensemble"]
        ui.note(f"Minute-by-minute system totals did not reveal these faults (F1 {w['f1']:.2f} for LogPulse and for "
                "alerting on error lines). Four slow VMs among hundreds barely move the totals, so LogPulse judges each "
                "VM against healthy VMs instead.")

    with st.expander("How this was measured"):
        md("<ul class='lp-ul'>"
           "<li>The detectors never see incident labels. Labels are used only to grade results and, on the learning "
           "period only, to find warning patterns.</li>"
           + ("<li>Thresholds and baselines come from the first 30% of the timeline. Every number on this page is "
              "measured on the remaining 70%.</li>"
              "<li>A warning only counts if it was raised during a quiet period, and it is compared with the same check at "
              "random quiet moments, so leftover alerts from an earlier incident cannot inflate the result.</li>"
              if chrono else
              "<li>Baselines come from the two healthy runs Loghub provides; the abnormal run is scored against them.</li>"
              "<li>VMs cut off at the start or end of a log file are not judged on duration, so truncation is not "
              "mistaken for a fault.</li>")
           + "<li>Four signals: metric spikes, new or rare event types, unusual event mix (Isolation Forest) and errors "
             "that are rare in normal times. Errors that happen all the time score near zero.</li></ul>")
        rows = [{"Method": n, "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                 "Windows flagged": m["flag_rate"]} for n, m in wl.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Method": st.column_config.TextColumn(width="large"),
            "Precision": st.column_config.NumberColumn(format="percent"),
            "Recall": st.column_config.NumberColumn(format="percent"),
            "F1": st.column_config.NumberColumn(format="%.2f"),
            "Windows flagged": st.column_config.NumberColumn(format="percent")})


def _compare(w: dict, b: dict):
    cats = ["Alerts that were real<br>(precision)", "Incident windows caught<br>(recall)", "Overall balance<br>(F1 score)"]
    fig = go.Figure()
    for name, m, color in (("Alert on any error line", b, ui.LINE2), ("LogPulse", w, ui.BLUE)):
        vals = [m["precision"], m["recall"], m["f1"]]
        fig.add_trace(go.Bar(y=cats, x=vals, orientation="h", name=name, marker=dict(color=color),
                             text=[f"{v:.0%}" if i < 2 else f"{v:.2f}" for i, v in enumerate(vals)],
                             textposition="outside", cliponaxis=False, textfont=dict(color=ui.INK, size=12),
                             hovertemplate=name + "<br>%{y}: %{x:.2f}<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.1, legend=dict(traceorder="reversed"))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%", showgrid=False, showticklabels=False)
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", tickfont=dict(color=ui.INK, size=12))
    ui.chart(ui.style(fig, 300, legend=True))


# ---- Report -------------------------------------------------------------------
def page_report(c: Ctx):
    s = _json(c, "day1_summary.json")
    if not s:
        return _missing()
    md_text = (c.folder / "day1_summary.md").read_text(encoding="utf-8")
    import m3_pages
    import m4_pages
    m3_md = "\n\n".join(x for x in (m3_pages.report_markdown(c), m4_pages.report_markdown(c)) if x)
    ui.hero("Report", f"Summary · {c.system}",
            "What we found while exploring the logs, what was detected, how alerts became incidents with a risk "
            "level and next steps, and how the Advisor answers questions.")
    st.write("")
    st.download_button("Download the report (Markdown)", md_text + ("\n\n" + m3_md if m3_md else ""),
                       file_name=f"logpulse_report_{s['dataset']}.md",
                       mime="text/markdown", icon=":material/download:", type="primary")

    def lst(items):
        out = []
        for x in items:
            fact, _, why = x.replace("<=", "≤").partition(" - ")
            out.append(f"<li>{esc(fact)}" + (f" <span style='color:var(--ink-3)'>{esc(why[:1].upper() + why[1:])}</span>"
                                            if why else "") + "</li>")
        return "<ul class='lp-ul'>" + "".join(out) + "</ul>"

    ui.section("Day 1 findings")
    left, right = st.columns(2, gap="large")
    with left:
        ui.chart_title("Exploring the logs")
        md(lst(s["findings_exploration"]))
    with right:
        ui.chart_title("Detecting anomalies")
        md(lst(s["findings_detection"]))

    ui.section("Most affected components", "Number of medium or high anomaly periods each one was part of.")
    cols = st.columns(3, gap="large")
    for col, (label, k) in zip(cols, (("Services", "services"), (f"{c.GRP[:1].upper() + c.GRP[1:]}s", "groups"),
                                      (f"{c.ENT[:1].upper() + c.ENT[1:]}s", "entities"))):
        d = pd.DataFrame(s["affected"].get(k, []))
        with col:
            ui.chart_title(label)
            if d.empty:
                st.caption("None")
                continue
            d = d.sort_values("episodes").tail(5)
            d["name"] = d["name"].map(lambda n: _short(n) if len(n) > 30 else n[-24:])
            fig = ui.hbar(d, "episodes", "name", "periods", 200, log=False)
            fig.update_yaxes(tickfont=dict(family=ui.MONO, size=11, color=ui.INK))
            ui.chart(fig)

    m3_pages.report_section(c, lst)
    m4_pages.report_section(c)

    ui.section("Hand-off from Day 1", "Files the Correlation, Prediction and Recommendation agents start from.")
    hd = pd.DataFrame(s["handoff"])
    st.dataframe(hd[["artefact", "consumer", "use", "rows"]], hide_index=True, width="stretch", column_config={
        "artefact": st.column_config.TextColumn("File"), "consumer": "Used by",
        "use": st.column_config.TextColumn("What for", width="large"),
        "rows": st.column_config.NumberColumn("Items", format="localized")})
    m3_pages.handoff_m4(c)
