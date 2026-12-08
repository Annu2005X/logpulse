"""Milestone 3 pages: Incidents (Correlation Agent) and Risk & actions (Prediction + Recommendation)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from m2_pages import Ctx, _json, _quotes
from ui import esc, md

SEV_RANK = {"high": 0, "medium": 1, "low": 2}
BAND_COLOR = {"High": ui.SEV["high"][0], "Medium": ui.SEV["medium"][0], "Low": ui.LINE2}
STEP_LABEL = {"check": "Check", "fix": "Fix", "prevent": "Prevent"}
KIND_LABEL = {"early warning": "Early warning", "anomaly": "Anomaly", "first error": "First error", "spread": "Spread",
              "peak": "Peak", "recovered": "Recovered", "step": "Step", "stalled step": "Stalled step"}


def _missing():
    st.info("No Milestone 3 output yet. Run `python -m logpulse.agents.correlation --all`, then "
            "`prediction` and `recommendation`.")


def _mins(m: float | None) -> str:
    if m is None:
        return "–"
    return f"{m * 60:.0f} s" if m < 1 else f"{m:.0f} min" if m < 90 else f"{m / 60:.1f} h"


def _actions(c: Ctx) -> dict:
    return {a["incident"]: a for a in (_json(c, "actions.json") or [])}


# ---- Incidents -----------------------------------------------------------------
def page_incidents(c: Ctx):
    rep = _json(c, "correlation_report.json")
    incs = _json(c, "incidents.json") or []
    if not rep or not incs:
        return _missing()
    acts = _actions(c)
    test = [i for i in incs if i["split"] == "test"]
    vm = rep.get("vm_incidents", 0) > 0
    top_path = (rep.get("propagation_hints") or [{}])[0]

    if vm:
        x = rep["vm_cross_service"]
        ui.hero("Milestone 3 · Correlation Agent",
                f"{rep['vm_incidents']} slow VMs followed across services",
                "Each flagged VM is traced through its request IDs from the API to the compute host, so its whole start-up "
                "becomes one incident with one timeline, a root cause and the services involved.")
        ui.stats([
            (f"{x['faulty_followed']} of 4", "faulty VMs traced end to end", f"{rep['vm_incidents']} flagged VMs in total"),
            (f"{len(x['services_linked'])}", "services linked per VM", " → ".join(x["services_linked"])),
            (f"{top_path.get('incidents', 0)}", "incidents went " + top_path.get("path", "–"), "the most common hand-over"),
        ])
    else:
        cr, tb = rep["correlated"], rep["time_only_baseline"]
        ui.hero("Milestone 3 · Correlation Agent",
                f"{rep['episodes_in_scope']} alerts grouped into {cr['incidents']} incidents",
                "Alerts close in time that share a place (rack, node) or a cause (the same unusual error) are merged into "
                "one incident with a single timeline, root cause and context. The rule was chosen on the learning period only.")
        ui.stats([
            (f"{rep['compression']:.2f}×", "fewer items to look at", f"{rep['episodes_in_scope']} alerts → {cr['incidents']} incidents"),
            (f"{cr['same_cause_precision']:.0%}", "of merges share the same cause",
             f"vs {tb['same_cause_precision']:.0%} when merging by time alone"),
            (f"{top_path.get('incidents', 0)}", "incidents spread " + top_path.get("path", "–"), "the most common path between services"),
        ])

    order = sorted(test, key=lambda i: (i["kind"] != "vm", SEV_RANK.get(i["severity"], 3), -i["peak_score"]))
    top = order[:6]
    ui.section("Incidents, most severe first", "Unseen part of the timeline. One row per incident.")
    rows = "".join(
        f"<div class='lp-item'><div class='when'>{ui.tag(i['severity'])}<br>{esc(str(i['start'])[:16])}</div>"
        f"<div class='what'>{_quotes(i['summary'])}</div>"
        f"<div class='why'>{esc(', '.join(s['name'] for s in i['services'][:3]))}<br>"
        f"{i['n_episodes'] or 1} alert{'s' if (i['n_episodes'] or 1) != 1 else ''} · {_mins(i['duration_min'])}</div></div>"
        for i in top)
    md(f"<div class='lp-list'>{rows}</div>")

    ui.section("One incident, end to end",
               "Timeline, root cause and context from the Correlation Agent; risk, actions, confidence, impact and recovery "
               "time from the Prediction and Recommendation Agents.")
    by_id = {i["id"]: i for i in incs}
    ids = [i["id"] for i in order[:40]]
    pick = st.selectbox("Incident", ids, key=f"inc_{c.key}", label_visibility="collapsed",
                        format_func=lambda i: f"{i} · {by_id[i]['start'][:16]} · {ui.SEV[by_id[i]['severity']][1]} · "
                                              f"{by_id[i]['summary'][:80]}…")
    if pick:
        _incident(c, by_id[pick], acts.get(pick))

    with st.expander(f"All {len(test):,} unseen incidents as a table"):
        df = pd.DataFrame([{
            "ID": i["id"], "Start": pd.Timestamp(i["start"]), "Severity": ui.SEV[i["severity"]][1],
            "Category": i["category"].replace("_", " "), "Alerts": i["n_episodes"] or 1, "Minutes": i["duration_min"],
            "Root cause": (i.get("root_cause") or {}).get("pattern", ""),
            "Next best action": (acts.get(i["id"]) or {}).get("next_best_action", {}).get("text", ""),
            "Confidence": (acts.get(i["id"]) or {}).get("confidence", {}).get("level", ""),
            "Labelled cause (grading)": i.get("gt_label") or "–",
        } for i in order])
        st.dataframe(df, hide_index=True, width="stretch", height=380, column_config={
            "Start": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
            "Root cause": st.column_config.TextColumn(width="medium"),
            "Next best action": st.column_config.TextColumn(width="large")})


def _incident(c: Ctx, inc: dict, act: dict | None):
    start, end = pd.Timestamp(inc["start"]), pd.Timestamp(inc["end"])
    md(f"<div style='display:flex;gap:1.25rem;align-items:center;margin-top:.75rem'>{ui.tag(inc['severity'])}"
       f"<span style='color:var(--ink-3);font-size:.9rem'>{start:%d %b %Y, %H:%M} – {end:%H:%M} · "
       f"{_mins(inc['duration_min'])} · {inc['lines']:,} lines · {inc['category'].replace('_', ' ')}</span></div>")
    md(f"<div class='lp-explain'>{_quotes(inc['summary'])}</div>")

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        rc, cx = inc.get("root_cause") or {}, inc.get("context") or {}
        env = cx.get("environment", {})
        rows = [("Root cause", f"<span class='lp-q'>{esc((rc.get('pattern') or '–')[:140])}</span>"),
                ("Why this one", esc(rc.get("why", "–"))),
                ("Where", esc(rc.get("where") or "–")),
                ("Service", esc(cx.get("service") or "–")),
                ("Services involved", esc(" → ".join(cx.get("propagation") or cx.get("services_involved") or []) or "–")),
                ("Environment", esc(" · ".join(f"{k} {v}" for k, v in env.items()) or "–")),
                ("Software version", esc(cx.get("version", "–")))]
        ui.chart_title("Root cause and context")
        md("<div class='lp-evid'>" + "".join(f"<div class='lp-ev' style='grid-template-columns:9.5rem minmax(0,1fr)'>"
                                             f"<div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in rows) + "</div>")
    with right:
        tl = sorted(inc.get("timeline", []), key=lambda t: pd.Timestamp(t["ts"]))
        trs = "".join(f"<tr><td class='t'>{pd.Timestamp(t['ts']):%H:%M:%S}</td>"
                      f"<td class='lv'>{esc(KIND_LABEL.get(t['kind'], t['kind'].title()))}</td>"
                      f"<td>{esc(str(t['text'])[:120])}</td></tr>" for t in tl[:14])
        ui.chart_title("Timeline", f"{len(tl)} steps" + (", first 14 shown" if len(tl) > 14 else ""))
        md(f"<table class='lp-lines'>{trs}</table>")

    if not act:
        return
    ui.chart_title("What to do")
    nba = act["next_best_action"]
    md(f"<div class='lp-explain'><b>Next best action:</b> {esc(nba['text'])}</div>")
    md("<div class='lp-evid'>" + "".join(
        f"<div class='lp-ev' style='grid-template-columns:6rem minmax(0,1fr) auto'><div class='k'>{STEP_LABEL[a['step']]}</div>"
        f"<div class='v'>{esc(a['text'])}</div><div class='x'><span>{esc(a['type'])}</span></div></div>"
        for a in act["actions"]) + "</div>")
    conf, imp, rec = act["confidence"], act["impact"], act["recovery"]
    risk = act.get("risk_before") or {}
    ui.stats([
        (conf["level"], "confidence", conf["reasons"][0]),
        (f"{imp['affected']:,} {imp['unit']}{'s' if imp['affected'] != 1 else ''}", f"impact · {imp['level'].lower()}", imp["text"]),
        (_mins(rec.get("expected_min")), "expected recovery", rec["text"].split(" (from")[0].split(" - ")[-1]),
    ])
    extra = conf["reasons"][1:] + ([f"Risk before the start: {risk['band']}"] if risk.get("band") and
                                    not any("Prediction Agent" in r for r in conf["reasons"]) else [])
    if rec.get("if_still_active"):
        l = next((x for x in rec["if_still_active"] if x["after_min"] >= 15), rec["if_still_active"][0])
        extra.append(f"If still active after {l['after_min']} min, expect about {_mins(l['expected_total_min'])} in total")
    if act["recurrence"]["earlier_same_place"]:
        extra.append(f"Seen {act['recurrence']['earlier_same_place']}× before in the same place "
                     f"(last {act['recurrence']['last'][:16]})")
    md("<ul class='lp-ul'>" + "".join(f"<li>{esc(r[:1].upper() + r[1:])}</li>" for r in extra) + "</ul>")
    lab = inc.get("gt_label")
    ok = act.get("gt_playbook_matches_label")
    ui.note("<b>Grading only:</b> " + (f"labelled cause <b>{esc(lab)}</b>; the chosen playbook "
                                       f"{'matches' if ok else 'does not match'} it." if lab else
                                       "no labelled incident overlaps this one."))


# ---- Risk & actions ------------------------------------------------------------
def page_risk(c: Ctx):
    pr, rr = _json(c, "prediction_report.json"), _json(c, "recommendation_report.json")
    if not pr or not rr:
        return _missing()
    if pr["mode"] == "reference":
        return _risk_vms(c, pr, rr)

    b, rk, conf = pr["bands"], pr["ranking"], rr["confidence"]
    ui.hero("Milestone 3 · Prediction and Recommendation Agents",
            f"Risk of an incident in the next {pr['horizon'].replace('h', ' hours')}",
            "Every quiet 5-minute window gets a risk level with its reasons. The model is retrained every week on past "
            "weeks only. BGL incidents are frequent and abrupt, so the gain is modest, and we show it as measured.")
    ui.stats([
        (f"{b['High']['lift']:.2f}×", "incident rate after High risk",
         f"{b['High']['incident_rate']:.0%} vs {pr['test']['base_rate']:.0%} on average"),
        (f"{rk['LightGBM']['average_precision']:.2f}", "ranking quality (average precision)",
         f"vs {rk['Day 1 anomaly score (M2)']['average_precision']:.2f} Day 1 score, {rk['chance']['average_precision']:.2f} chance"),
        (f"{conf['High']['playbook_matches_label']:.0%}", "High-confidence actions fit the cause",
         f"{conf['High']['labelled']} incidents; vs {conf['Low']['playbook_matches_label']:.0%} for Low confidence "
         f"({conf['Low']['labelled']})"),
    ])

    ui.section("How much risk is there right now", "Pick a week of the unseen period. Shaded: labelled incidents (for grading).")
    _risk_timeline(c)

    left, right = st.columns(2, gap="large")
    with left:
        lv = ["High", "Medium", "Low"]
        fig = go.Figure(go.Bar(x=lv, y=[b[x]["incident_rate"] for x in lv], marker=dict(color=[BAND_COLOR[x] for x in lv]),
                               text=[f"{b[x]['incident_rate']:.0%}" for x in lv], textposition="outside",
                               customdata=[f"{b[x]['share']:.1%}" for x in lv],
                               hovertemplate="%{x} risk<br>%{y:.0%} followed by an incident<br>%{customdata} of quiet time<extra></extra>"))
        fig.add_hline(y=pr["test"]["base_rate"], line=dict(color=ui.INK2, width=1, dash="dash"),
                      annotation=dict(text="average", font=dict(color=ui.INK2, size=11), xanchor="right", x=1))
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        ui.chart_title("Share of windows followed by an incident",
                       f"High = riskiest 1% of last week, Medium = next 4%. Within {pr['horizon']}.")
        ui.chart(ui.style(fig, 260))
    with right:
        pat = pd.DataFrame(pr["risk_patterns"][:6])[::-1]
        fig = ui.hbar(pat, "weight", "label", "average push", 260, log=False)
        fig.update_traces(hovertemplate="%{y}<br>average push %{x:.3f}<extra></extra>")
        ui.chart_title("What pushes the risk up", "Average contribution per feature (SHAP values) on unseen weeks.")
        ui.chart(fig)

    ui.section("Recommended actions",
               "Every incident gets check → fix → prevent steps from a playbook, filled in with its own rack, node or VM. "
               "The playbook text is operator knowledge; which one applies, and the numbers around it, come from the data.")
    left, right = st.columns(2, gap="large")
    with left:
        lv = [x for x in ("High", "Medium", "Low") if conf[x]["playbook_matches_label"] is not None]
        fig = go.Figure(go.Bar(x=lv, y=[conf[x]["playbook_matches_label"] for x in lv], marker=dict(color=ui.BLUE),
                               text=[f"{conf[x]['playbook_matches_label']:.0%} of {conf[x]['labelled']}" for x in lv], textposition="outside",
                               customdata=[conf[x]["labelled"] for x in lv],
                               hovertemplate="%{x} confidence<br>%{y:.0%} fit the labelled cause<br>%{customdata} incidents<extra></extra>"))
        fig.update_yaxes(tickformat=".0%", range=[0, 1.1])
        ui.chart_title("Does confidence mean something?",
                       f"Share of unseen incidents whose playbook fits the labelled cause (overall "
                       f"{rr['playbook_matches_label_overall']:.0%}).")
        ui.chart(ui.style(fig, 260))
    with right:
        _survival(c, rr)

    rb = rr["recovery_backtest"]
    l15 = next((x for x in rb["if_still_active_backtest"] if x["after_min"] >= 15), None)
    ui.note(f"<b>Recovery time:</b> nothing known when an incident starts predicted its length better than one number, so "
            f"LogPulse quotes the usual time and updates it while the incident lasts. {rb['share_within_1_in_10']:.0%} of unseen "
            f"incidents ended within the ‘1 in 10’ time"
            + (f"; for those still active after {l15['after_min']} min the updated estimate was off by "
               f"{l15['error_updated_estimate_min']:.0f} min on average, against {l15['error_first_estimate_min']:.0f} min "
               f"for the first estimate." if l15 else "."))

    with st.expander("How this was measured"):
        m, il = pr["model"], pr["incident_level"]
        md("<ul class='lp-ul'>"
           f"<li><b>Model:</b> {esc(m['type'])}, {m['trees']} trees (chosen on the validation slice), {m['features']} features "
           "computed from the past only. No label is a feature.</li>"
           f"<li><b>Why weekly retraining:</b> {esc(m['why_walk_forward'])}.</li>"
           f"<li><b>Test:</b> last 35% of the timeline, {pr['test']['quiet_windows']:,} quiet windows, "
           f"{pr['test']['incidents']} incidents; each week scored by a model that never saw it.</li>"
           f"<li><b>Bands:</b> {esc(pr['band_cuts']['rule'])}.</li>"
           f"<li><b>Incidents warned:</b> High or Medium came before {il['High or Medium']['share']:.0%} of unseen incidents, "
           f"against {il['High or Medium']['chance_share']:.0%} if the same alerts were slid to random times. "
           "Most BGL incidents give little warning in the logs.</li>"
           f"<li><b>Playbook fit:</b> {esc(rr['label_mapping_note'])}.</li>"
           "</ul>")


def _risk_timeline(c: Ctx):
    risk = pd.read_parquet(c.folder / "risk.parquet", columns=["window", "part", "prob", "band", "gt_incident_within_h"])
    t = risk[risk["part"] == "test"]
    weeks = pd.date_range(t["window"].min().normalize(), t["window"].max(), freq="7D")
    pick = st.select_slider("Week", options=list(weeks), value=weeks[min(3, len(weeks) - 1)], key=f"wk_{c.key}",
                            format_func=lambda d: f"{d:%d %b}", label_visibility="collapsed")
    w = t[(t["window"] >= pick) & (t["window"] < pick + pd.Timedelta("7D"))]
    hourly = w.set_index("window").resample("1h").agg({"prob": "max"}).reset_index()
    inc = c.q(c.key, f"""select date_trunc('hour', "window") t, max(gt_has_alert::int) a from {{scores}}
                        where "window" >= '{pick}' and "window" < '{pick + pd.Timedelta('7D')}' group by 1 order by 1""")
    fig = go.Figure()
    for r in inc[inc["a"] == 1].itertuples():
        fig.add_vrect(x0=r.t, x1=r.t + pd.Timedelta("1h"), fillcolor="rgba(200,0,26,0.10)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=hourly["window"], y=hourly["prob"], mode="lines", line=dict(color=ui.BLUE, width=1.6, shape="hv"),
                             name="Risk", hovertemplate="%{x|%d %b %H:%M}<br>risk %{y:.0%}<extra></extra>"))
    hi = w[w["band"] == "High"]
    fig.add_trace(go.Scatter(x=hi["window"], y=hi["prob"], mode="markers", name="High risk",
                             marker=dict(color=BAND_COLOR["High"], size=8, line=dict(color="#fff", width=1.5)),
                             hovertemplate="%{x|%d %b %H:%M}<br>High risk %{y:.0%}<extra></extra>"))
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    ui.chart_title("Risk of an incident within 2 hours, hourly maximum")
    ui.chart(ui.style(fig, 280, legend=True))


def _survival(c: Ctx, rr: dict):
    acts = list(_actions(c).values())
    tr = np.array([a["actual_duration_min"] for a in acts if a["split"] != "test" and a["kind"] == "system"])
    te = np.array([a["actual_duration_min"] for a in acts if a["split"] == "test" and a["kind"] == "system"])
    xs = np.array([0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240])
    fig = go.Figure()
    for name, d, col, dash in (("Earlier incidents (learned)", tr, ui.BLUE, None), ("Unseen incidents", te, ui.INK3, "dot")):
        if len(d):
            fig.add_trace(go.Scatter(x=xs, y=[(d > x).mean() for x in xs], mode="lines+markers", name=name,
                                     line=dict(color=col, width=2, dash=dash), marker=dict(size=6),
                                     hovertemplate="after %{x} min<br>%{y:.0%} still active<extra></extra>"))
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    fig.update_xaxes(title_text="minutes since the incident started", title_font=dict(size=11, color=ui.INK3))
    ui.chart_title("How long incidents last", "Share still active after N minutes. The learned curve holds on unseen data.")
    ui.chart(ui.style(fig, 260, legend=True))


def _risk_vms(c: Ctx, pr: dict, rr: dict):
    b = pr["bands"]
    ui.hero("Milestone 3 · Prediction and Recommendation Agents",
            f"{b['High']['faulty']} of {b['High']['vms']} High-risk VMs are faulty",
            "Each VM’s start-up is rated against healthy VMs while it is still starting, then given next steps with "
            "confidence, impact and expected recovery time.")
    ui.stats([
        (f"{b['High']['faulty']} of 4", "faulty VMs rated High", f"{b['Medium']['vms']} more rated Medium, none faulty"),
        (f"{pr['healthy_vms_rated_high']:.1%}", "healthy VMs rated High", "on the healthy reference runs"),
        (f"{pr['median_lead_s']:.0f} s", "known before start-up ends", "median, faulty VMs"),
    ])
    risk = pd.read_parquet(c.folder / "risk.parquet")
    acts = {a["where"]: a for a in _actions(c).values() if a["kind"] == "vm"}
    flagged = risk[risk["band"].isin(["High", "Medium"])].sort_values("prob", ascending=False)
    ui.section("Riskiest VMs", "Risk = how unusual the start-up is compared with healthy VMs.")
    rows = []
    for r in flagged.itertuples():
        reasons = json.loads(r.reasons) if isinstance(r.reasons, str) else []
        a = acts.get(r.entity)
        rows.append(
            f"<div class='lp-item'><div class='when'>{ui.tag(r.band.lower())}<br>{esc(str(r.window)[:16])}</div>"
            f"<div class='what'><b>VM {esc(r.entity[:8])}</b>"
            + (" · " + esc("; ".join(f"{x['label'].lower()} {x['value']}" for x in reasons[:2])) if reasons else "")
            + (f"<br><span style='color:var(--ink-2)'>Next: {esc(a['next_best_action']['text'])}</span>" if a else "")
            + f"</div><div class='why'>riskier than {'>99.9%' if r.prob >= 0.999 else f'{r.prob:.1%}'} of healthy VMs"
            + (f"<br>confidence {a['confidence']['level'].lower()}<br>recovery ≈ {_mins(a['recovery']['expected_min'])}" if a else "")
            + f"<br>grading: {'faulty' if r.gt_faulty else 'healthy'}</div></div>")
    md(f"<div class='lp-list'>{''.join(rows)}</div>")
    ui.note("<b>Why no trained model here:</b> " + esc(pr["model"]["why"]) + ". Confidence is capped at Medium "
            "because there are no earlier labelled incidents to check the playbook against.")


# ---- Report additions -------------------------------------------------------------
def _m3_reports(c: Ctx):
    return (_json(c, "correlation_report.json"), _json(c, "prediction_report.json"), _json(c, "recommendation_report.json"))


def report_section(c: Ctx, lst):
    cr, pr, rr = _m3_reports(c)
    if not (cr and pr and rr):
        return
    ui.section("Milestone 3 findings", "Correlate, predict, recommend. All measured on the unseen part of the data.")
    cols = st.columns(3, gap="large")
    for col, (title, rep) in zip(cols, (("Correlation", cr), ("Prediction", pr), ("Recommendation", rr))):
        with col:
            ui.chart_title(title)
            md(lst(rep.get("findings", [])))


def handoff_m4(c: Ctx):
    rows = []
    for f, use in (("incidents.json", "Incident timelines, root cause, services and environment"),
                   ("risk.parquet", "Risk level and reasons per window (BGL) or per VM (OpenStack)"),
                   ("actions.json", "Next best action, confidence, impact and recovery time per incident")):
        p = c.folder / f
        if p.exists():
            n = len(pd.read_parquet(p, columns=["band"])) if f.endswith(".parquet") else len(json.loads(p.read_text(encoding="utf-8")))
            rows.append({"File": f, "Used by": "Advisor (Milestone 4)", "What for": use, "Items": n})
    if rows:
        ui.section("Hand-off to the Advisor", "Files the Milestone 4 Advisor answers questions from.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "What for": st.column_config.TextColumn(width="large"),
            "Items": st.column_config.NumberColumn(format="localized")})


def report_markdown(c: Ctx) -> str:
    cr, pr, rr = _m3_reports(c)
    if not (cr and pr and rr):
        return ""
    out = [f"# Milestone 3: correlate, predict, recommend ({c.system})", ""]
    for title, rep in (("Correlation Agent", cr), ("Prediction Agent", pr), ("Recommendation Agent", rr)):
        out += [f"## {title}", ""] + [f"- {f}" for f in rep.get("findings", [])] + [""]
    out += ["## How it was measured", "",
            f"- Correlation rule: {cr['rule']['link_gap']}, {cr['rule']['requires']}; {cr['rule']['chosen_on']}.",
            f"- Prediction: {pr['model']['type'] if isinstance(pr.get('model'), dict) else ''}.",
            f"- Playbook grading: {rr['label_mapping_note']}.",
            "- Labels are used only as training targets and for grading, never as features.", ""]
    return "\n".join(out)
