"""Milestone 4 page: Advisor (Agent 6) with replay.

Replay puts the operator at one moment of the unseen period. Every panel and every answer uses only
what LogPulse knew at that moment; what happened afterwards is shown only behind the grading reveal.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import ui
from m2_pages import Ctx, _json
from m3_pages import KIND_LABEL, STEP_LABEL, _mins
from ui import esc, md

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from logpulse.agents.advisor import AdvisorAgent  # noqa: E402
import logpulse.run as runner  # noqa: E402

SUGGESTED = ["What is happening right now?", "Why is this happening?", "What should I do?",
             "How long until it recovers?", "What is the risk of an incident in the next 2 hours?",
             "Why is CPU high?", "Which components are most affected?"]
JUMPS = [("−30 min", -30), ("+5 min", 5), ("+30 min", 30), ("+2 h", 120)]


@st.cache_resource(show_spinner="Loading the Advisor…")
def _agent(k: str, stamp: float) -> AdvisorAgent:
    return AdvisorAgent(k)


def _stamp(c: Ctx) -> float:
    p = c.folder / "actions.json"
    return p.stat().st_mtime if p.exists() else 0.0


def page_advisor(c: Ctx):
    if not (c.folder / "actions.json").exists() or not (c.folder / "risk.parquet").exists():
        st.info("No Milestone 3 output yet. Run `python -m logpulse.run --all --skip-pipeline` first.")
        return
    a = _agent(c.key, _stamp(c))
    demo = a.demo_moment()
    tk, hk = f"adv_t_{c.key}", f"adv_chat_{c.key}"
    if tk not in st.session_state:
        st.session_state[tk] = demo
    st.session_state.setdefault(hk, [])

    ui.hero("Milestone 4 · Advisor Agent", "Ask LogPulse, as if it were live",
            "Pick a moment in the unseen part of the log. LogPulse shows only what it knew at that moment and answers "
            "questions from the other agents’ evidence: anomaly scores, incidents, risk and playbooks. Each answer "
            "lists the facts it rests on.")
    st.write("")

    # ---- replay controls ----------------------------------------------------------------
    t = pd.Timestamp(st.session_state[tk])
    cols = st.columns([2.2, 1, 1, 1, 1, 1.4], vertical_alignment="bottom")
    with cols[0]:
        md(f"<div class='lp-ct'>Replay time</div><div style='font-size:1.6rem;font-weight:700'>{t:%d %b %Y, %H:%M}</div>")
    for (label, mins), col in zip(JUMPS, cols[1:5]):
        if col.button(label, key=f"j{mins}_{c.key}", width="stretch"):
            st.session_state[tk] = a.now(t + pd.Timedelta(minutes=mins))
            st.rerun()
    if cols[5].button("Demo moment", key=f"demo_{c.key}", width="stretch", type="primary"):
        st.session_state[tk] = demo
        st.rerun()
    with st.expander("Choose another moment"):
        d1, d2, d3 = st.columns([1, 1, 1], vertical_alignment="bottom")
        day = d1.date_input("Date", t.date(), min_value=a.scores.index.min().date(), max_value=a.end.date(),
                            key=f"d_{c.key}")
        tod = d2.time_input("Time", t.time(), step=300, key=f"tm_{c.key}")
        if d3.button("Go", key=f"go_{c.key}"):
            st.session_state[tk] = a.now(pd.Timestamp.combine(day, tod))
            st.rerun()
        if t < a.test_start:
            st.caption("This moment is in the learning period. The models saw it, so pick a later time for a fair replay.")

    # ---- what LogPulse knew ------------------------------------------------------------
    s = a.system_status(t)
    risk, inc = s["risk_next_2h"], s["open_incident"]
    ui.section(f"What LogPulse knew at {t:%H:%M}", "Nothing after this moment is used here.")
    if risk["kind"] == "per VM":
        hm = risk["high_or_medium"]
        risk_cell = (f"{len(hm)} VM{'s' if len(hm) != 1 else ''}", "rated High or Medium risk",
                     f"of {risk['vms_started_so_far']} VMs started so far")
    else:
        rate = risk.get("band_incident_rate_measured")
        risk_cell = (risk.get("band") or "–", "risk of an incident in the next 2 h",
                     (f"{rate:.0%} of {risk['band']}-rated times were followed by one (average {risk['average_incident_rate']:.0%})"
                      if rate is not None else risk.get("note") or ""))
    ui.stats([
        (f"{s['anomaly_score']:.2f}" if s["anomaly_score"] is not None else "–",
         "anomaly score" + (" · alerting" if s["alerting_now"] else ""),
         f"alert line {s['alert_threshold']:.2f} · {s['alerts_last_hour']} alert window"
         f"{'' if s['alerts_last_hour'] == 1 else 's'} in the last hour"),
        ((inc["id"], f"{inc['severity']} · {inc['category']}", f"in progress for {_mins(inc['duration_min'])}")
         if inc else ("None", "incident in progress",
                      f"last: {s['last_incident']['id']} ({s['last_incident']['category'].replace('_', ' ')}), "
                      f"ended {s['last_incident']['ended']}" if s.get("last_incident") else "")),
        risk_cell,
    ])
    st.write("")

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        if inc:
            steps = inc["steps_so_far"]
            ui.chart_title(f"Incident {inc['id']} so far", f"{len(steps)} latest steps up to {t:%H:%M}")
            md("<table class='lp-lines'>" + "".join(
                f"<tr><td class='t'>{pd.Timestamp(x['ts']):%H:%M:%S}</td>"
                f"<td class='lv'>{esc(KIND_LABEL.get(x['kind'], x['kind'].title()))}</td>"
                f"<td>{esc(x['text'][:120])}</td></tr>" for x in steps) + "</table>")
            rc = inc.get("root_cause") or {}
            if rc.get("pattern"):
                md(f"<div class='lp-explain'><b>Likely root cause:</b> <span class='lp-q'>{esc(rc['pattern'][:140])}</span>"
                   f"{' on ' + esc(rc['where']) if rc.get('where') else ''}</div>")
        else:
            ui.chart_title("No incident in progress")
            md("<div class='lp-explain'>The system looks quiet at this moment. Step forward to see what comes next, "
               "or ask about the risk ahead.</div>")
        sub = "Prediction Agent, strongest factors"
        reasons = risk.get("reasons") or []
        if not reasons and risk.get("high_or_medium"):
            hm = risk["high_or_medium"]
            top = next((v for v in hm if inc and inc.get("where") and v["vm"] in str(inc["where"])), hm[0])
            reasons, sub = top["reasons"], f"Prediction Agent, VM {top['vm'][:8]}… ({top['band']})"
        if reasons:
            ui.chart_title("Why the risk is rated this way", sub)
            md("<ul class='lp-ul'>" + "".join(f"<li>{esc(_reason(r))}</li>" for r in reasons[:4]) + "</ul>")
    with right:
        rec = a.recommend(inc["id"] if inc else None, t) if inc else None
        if rec and rec.get("found"):
            act = a.actions.get(rec["incident"], {})
            ui.chart_title("What to do", f"confidence {act.get('confidence', {}).get('level', '–')}")
            md(f"<div class='lp-explain'><b>Next best action:</b> {esc(rec['next_best_action'])}</div>")
            md("<div class='lp-evid'>" + "".join(
                f"<div class='lp-ev' style='grid-template-columns:6rem minmax(0,1fr)'><div class='k'>{STEP_LABEL[x['step']]}</div>"
                f"<div class='v'>{esc(x['text'])}</div></div>" for x in act.get("actions", [])) + "</div>")
            md(f"<div class='lp-note'><b>Recovery:</b> {esc(rec['recovery_update'] or rec['expected_recovery'])}</div>")
        else:
            ui.chart_title("What to do")
            md("<div class='lp-explain'>No action needed right now. If the risk is High, check the patterns listed "
               "on the left before they turn into an incident.</div>")

    # ---- chat --------------------------------------------------------------------------
    ui.section("Ask LogPulse", "Answers use the replay time above. Try a suggestion or type your own question.")
    claude_ok = AdvisorAgent.claude_available()
    e1, e2 = st.columns([1.3, 3], vertical_alignment="center")
    with e1:
        engine = st.segmented_control("Engine", ["rules", "claude"], default="claude" if claude_ok else "rules",
                                      format_func={"rules": "Rules (offline)", "claude": "Claude"}.get,
                                      key=f"eng_{c.key}", label_visibility="collapsed") or "rules"
    e2.caption("Claude plans which tools to call and words the answer; the rules engine answers offline from the same "
               "tools. " + ("Claude is connected." if claude_ok else
                            "Claude is not configured here (no `anthropic` package or credentials), so questions sent "
                            "to it fall back to the rules engine."))
    sc = st.columns(4)
    picked = None
    for i, q in enumerate(SUGGESTED):
        if sc[i % 4].button(q, key=f"s{i}_{c.key}", width="stretch"):
            picked = q
    typed = st.chat_input("Ask about this moment, e.g. “why are errors high?”", key=f"ci_{c.key}")
    q = typed or picked
    if q:
        hist = [{"role": r, "content": m} for x in st.session_state[hk][-4:] for r, m in
                (("user", x["question"]), ("assistant", x["answer"]))]
        with st.spinner("Thinking…"):
            ans = a.ask(q, t, engine=engine, history=hist).to_dict()
        ans["at"] = f"{t:%d %b %H:%M}"
        st.session_state[hk].append(ans)

    chat = st.session_state[hk]
    if chat and st.button("Clear conversation", key=f"clr_{c.key}"):
        st.session_state[hk] = []
        st.rerun()
    for x in reversed(chat[-8:]):
        with st.chat_message("user"):
            st.markdown(x["question"])
        with st.chat_message("assistant"):
            st.markdown(x["answer"])
            meta = f"as of {x['at']} · engine: {x['engine']}" + (f" · tools: {', '.join(x['tools'])}" if x["tools"] else "")
            st.caption(meta + (f" · {x['note']}" if x.get("note") else ""))
            if x["evidence"]:
                with st.expander(f"Evidence ({len(x['evidence'])})"):
                    md("<div class='lp-evid'>" + "".join(
                        f"<div class='lp-ev' style='grid-template-columns:13rem minmax(0,1fr)'><div class='k'>{esc(e['source'])}</div>"
                        f"<div class='v'>{esc(e['fact'])}</div></div>" for e in x["evidence"]) + "</div>")

    # ---- grading reveal ----------------------------------------------------------------
    with st.expander("What happened next (grading only, not known at the replay time)"):
        _reveal(a, inc, t)

    ev = _json(c, "advisor_eval.json")
    if ev:
        ui.note("<b>Scripted check:</b> " + esc(_eval_line(ev)))


def _reason(r) -> str:
    if isinstance(r, dict):
        return f"{r.get('label') or r.get('feature')}: {r.get('value', '')}".rstrip(": ")
    return str(r)


def _reveal(a: AdvisorAgent, inc: dict | None, t: pd.Timestamp):
    full = a.inc_by_id.get(inc["id"]) if inc else None
    if full is None:
        nxt = [i for i in a.incidents if pd.Timestamp(i["start"]) > t]
        full = min(nxt, key=lambda i: i["start"]) if nxt else None
        if full is None:
            st.write("No later incident in the log.")
            return
        st.write(f"The next incident, {full['id']}, started at {pd.Timestamp(full['start']):%d %b %H:%M} "
                 f"({_mins((pd.Timestamp(full['start']) - t).total_seconds() / 60)} after this moment).")
    md(f"<div class='lp-explain'>{esc(full['summary'])}</div>")
    act = a.actions.get(full["id"], {})
    rows = [("Ended", f"{pd.Timestamp(full['end']):%d %b %H:%M} after {_mins(full['duration_min'])}"),
            ("Labelled cause", full.get("gt_label") or "no labelled incident overlaps it")]
    if act.get("gt_playbook_matches_label") is not None:
        rows.append(("Playbook matched the label", "yes" if act["gt_playbook_matches_label"] else "no"))
    if act.get("recovery", {}).get("expected_min") is not None:
        rows.append(("Recovery estimate at the start", _mins(act["recovery"]["expected_min"])))
    md("<div class='lp-evid'>" + "".join(f"<div class='lp-ev' style='grid-template-columns:13rem minmax(0,1fr)'>"
                                         f"<div class='k'>{esc(k)}</div><div class='v'>{esc(v)}</div></div>"
                                         for k, v in rows) + "</div>")


def _eval_line(ev: dict) -> str:
    n = len(ev.get("answers", []))
    routed = sum(1 for x in ev.get("answers", []) if x.get("routed_ok"))
    evid = sum(1 for x in ev.get("answers", []) if x.get("has_evidence"))
    return (f"{routed} of {n} standard questions went to the right tool and {evid} of {n} answers cite evidence, "
            f"at the demo moment {ev.get('moment', '')[:16]}.")


def _eval_facts(c: Ctx) -> list[str]:
    ev = _json(c, "advisor_eval.json")
    if not ev:
        return []
    return [_eval_line(ev),
            "Questions about data these logs do not have (CPU, temperature) are answered as such, with the closest "
            "real signal." if ev.get("cpu_question_honest") else "The CPU question was not answered honestly; check the Advisor.",
            f"Slowest offline answer: {ev.get('max_seconds', 0):.2f} s. Replay uses only what was known at the chosen moment."]


def report_section(c: Ctx):
    facts = _eval_facts(c)
    if facts:
        ui.section("Milestone 4 · Advisor", "Scripted questions asked at the demo moment, answered offline by the rules engine.")
        md("<ul class='lp-ul'>" + "".join(f"<li>{esc(f)}</li>" for f in facts) + "</ul>")


def report_markdown(c: Ctx) -> str:
    facts = _eval_facts(c)
    return "\n".join([f"# Milestone 4: Advisor ({c.system})", ""] + [f"- {f}" for f in facts]) if facts else ""


# ---- Overview: the agents working together ---------------------------------------------
AGENTS = [
    ("1", "Ingest and parse", "pipeline", "raw log file", "events.parquet"),
    ("2", "Log Analysis", "log_analysis", "events, metrics", "anomalies.json"),
    ("3", "Correlation", "correlation", "anomalies", "incidents.json"),
    ("4", "Prediction", "prediction", "scores, incidents", "risk.parquet"),
    ("5", "Recommendation", "recommendation", "incidents, risk, playbooks", "actions.json"),
    ("6", "Advisor", "advisor", "all of the above", "answers + evidence"),
]


def _counts(c: Ctx) -> dict:
    prof = _json(c, "profile.json") or {}
    anoms, incs, acts = _json(c, "anomalies.json") or [], _json(c, "incidents.json") or [], _json(c, "actions.json") or []
    rp = c.folder / "risk.parquet"
    nrisk = len(pd.read_parquet(rp, columns=["band"])) if rp.exists() else 0
    ev = _json(c, "advisor_eval.json") or {}
    vm = c.key == "openstack"
    return {
        "pipeline": f"{prof.get('lines', 0):,} lines → {prof.get('n_templates', 0)} event types",
        "log_analysis": f"{len(anoms):,} anomaly periods flagged" + (", plus a check of every VM" if vm else ""),
        "correlation": f"{len(incs):,} incidents with timeline and root cause"
                       + (f" ({sum(i['split'] == 'test' for i in incs)} in the unseen part)" if not vm else ""),
        "prediction": f"risk for {nrisk:,} {'VMs' if vm else 'time windows'}",
        "recommendation": f"{len(acts):,} action plans with confidence",
        "advisor": (f"{ev.get('routed_to_expected_tool', 0)} of {ev.get('questions', 0)} test questions answered "
                    "with evidence" if ev else "answers questions"),
    }


def workflow(c: Ctx):
    """Show the six agents handing work to each other (with a live Run button), then one incident through all."""
    if not (c.folder / "actions.json").exists():
        return
    ui.section("How the agents work together",
               "Each agent reads the files the previous one wrote and adds its own. Press Run to watch all six "
               "work on the raw logs; the page updates itself when they finish.")
    running = runner.is_running()
    st.fragment(run_every=1.0 if running else None)(_run_panel)(c)
    _trace(c)


# ---- the Run button and live agent cards -------------------------------------------------
STATE_STYLE = {   # top border colour, label colour
    "waiting": ("var(--line, #d6dadd)", "var(--ink-3)"), "running": ("#007bc0", "#007bc0"),
    "ok": ("#00884a", "#00884a"), "failed": ("#c8001a", "#c8001a"),
    "not run": ("var(--line, #d6dadd)", "var(--ink-3)"), "skipped": ("var(--line, #d6dadd)", "var(--ink-3)"),
}


def _ago(iso: str | None) -> float:
    try:
        return max(0.0, time.time() - datetime.fromisoformat(iso).timestamp())
    except (TypeError, ValueError):
        return 0.0


def _estimate(k: str) -> str:
    log = _live_json("run_log.json")
    if log.get("ok") and log.get("target") == ["--dataset", k] and log.get("seconds"):
        return f"about {_mins(log['seconds'] / 60)}"
    return {"openstack": "about 40 s", "bgl": "about 4 min"}.get(k, "a few minutes")


def _live_json(name: str) -> dict:
    p = runner.LIVE / name
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _launch(k: str) -> bool:
    """Start the orchestrator in its own process (staged, so the live results change only on success)."""
    env = {kk: v for kk, v in os.environ.items() if kk != "LOGPULSE_DATA_DIR"}
    env["PYTHONIOENCODING"] = "utf-8"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    before = runner.read_status().get("started")
    proc = subprocess.Popen([sys.executable, "-m", "logpulse.run", "--dataset", k, "--staged"],
                            cwd=runner.ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=flags)
    for _ in range(60):                       # wait until the new run has claimed the status file (or exited);
        s = runner.read_status()              # a venv python.exe may start the real interpreter as a child, so
        if s.get("state") == "running" and s.get("started") != before:   # match on the run, not the pid
            st.session_state["lp_run_watch"] = s["started"]
            return True
        if proc.poll() is not None:
            return False
        time.sleep(0.25)
    return runner.is_running()


def _run_panel(c: Ctx):
    s = runner.read_status()
    running = runner.is_running(s)
    if s.get("state") == "running" and not running:          # its process died without saying so
        s = {**s, "state": "failed", "finished": s.get("updated"),
             "error": s.get("error") or "The run stopped unexpectedly (its process is no longer running)."}
    watched = st.session_state.get("lp_run_watch")

    # A run this browser was watching has just ended: reload every cached result, once.
    if watched and not running and s.get("started") == watched:
        st.session_state.pop("lp_run_watch")
        st.session_state["lp_run_ended"] = s.get("state")
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun(scope="app")
    if running and watched != s.get("started"):
        st.session_state["lp_run_watch"] = s.get("started")      # started elsewhere (another tab or the terminal)
        st.rerun(scope="app")

    b1, b2 = st.columns([1.25, 3], vertical_alignment="center")
    with b1:
        checking = runner.is_running(_live_json("newlogs_status.json"))
        clicked = st.button(f"Run LogPulse on {c.system.split(' ')[0]}", type="primary", disabled=running or checking,
                            icon=":material/play_arrow:", key=f"run_{c.key}", width="stretch")
    with b2:
        if running:
            on = ", ".join(s.get("target", []))
            st.caption(f"Running on **{on}** for {_ago(s.get('started')):.0f} s. You can keep using the site; "
                       "the current results stay until the new ones are ready.")
        else:
            st.caption(f"Runs all six agents on the raw {c.system} logs ({_estimate(c.key)}). The current results "
                       "stay on screen until every step has succeeded.")
    if checking and not running:
        st.caption("A new-logs check is running; the full run can start when it finishes.")
    if clicked and not running and not checking:
        with st.spinner("Starting the agents…"):
            ok = _launch(c.key)
        if ok:
            st.rerun(scope="app")
        else:
            st.error("The run could not start. Run `python -m logpulse.run --dataset "
                     f"{c.key}` in a terminal to see why.")

    ended = st.session_state.pop("lp_run_ended", None)
    if ended == "done":
        st.success(f"Run finished in {s.get('seconds', 0):.0f} s. Every page now shows the new results.",
                   icon=":material/check_circle:")
    elif ended == "failed" or (not running and s.get("state") == "failed" and _ago(s.get("finished")) < 600):
        st.error("The last run stopped on a failure. The previous results are unchanged.",
                 icon=":material/error:")
        with st.expander("What went wrong"):
            st.code(s.get("error") or "no details", language=None)

    mine = c.key in s.get("target", [])
    live = s.get("steps") if mine and (running or (s.get("state") and _ago(s.get("finished")) < 600)) else None
    steps = {x["step"]: x for x in (live or [])}
    if running and mine:
        done = sum(x["status"] in ("ok", "skipped") for x in steps.values())
        cur = s.get("current") or ""
        label = next((n for _, n, st_, _, _ in AGENTS if st_ == cur), cur)
        st.progress(done / len(AGENTS), text=f"Step {min(done + 1, len(AGENTS))} of {len(AGENTS)}: {label}")
    log = _live_json("run_log.json")
    last = {x["step"]: x.get("seconds") for x in log.get("steps", [])}
    counts = _counts(c)
    cells = []
    for n, name, step, reads, writes in AGENTS:
        x = steps.get(step)
        state = x["status"] if x else None
        border, colour = STATE_STYLE.get(state, ("var(--ink)", "var(--ink-3)"))
        if state == "running":
            tag = f"running… {_ago(s.get('updated')):.0f} s"
        elif state == "ok":
            tag = f"✓ done in {x['seconds']:.0f} s" if x.get("seconds") is not None else "✓ done"
        elif state == "failed":
            tag = "✕ failed"
        elif state:
            tag = state
        else:
            tag = f"last run {last[step]:.0f} s" if last.get(step) else ""
        cells.append(
            f"<div class='lp-card' style='border-top:4px solid {border};padding-top:.75rem'>"
            f"<div style='display:flex;justify-content:space-between;font-size:.8rem;letter-spacing:.04em'>"
            f"<span style='color:var(--ink-3)'>AGENT {n}</span><b style='color:{colour};font-weight:600'>{esc(tag)}</b></div>"
            f"<div class='t'>{esc(name)}</div><div class='d'>{esc(counts[step])}</div>"
            f"<div style='font-family:var(--mono, monospace);font-size:.8rem;color:#007bc0;margin-top:.4rem'>"
            f"{esc(reads)} → {esc(writes)}</div></div>")
    md("<div class='lp-cards'>" + "".join(cells) + "</div>")
    if log.get("started") and not running:
        tg = log.get("target", [])
        scope = "both datasets" if "--all" in tg else (tg[-1] if tg else "")
        st.caption(f"Last run {log['started'].replace('T', ' ')[:16]} on {scope}: "
                   + ("all steps ok" if log.get("ok") else "stopped on a failure")
                   + f" in {log.get('seconds', 0):.0f} s"
                   + (" (Day 1 pipeline reused)" if any(x["status"] == "skipped" for x in log.get("steps", [])) else "")
                   + ". Same as `python -m logpulse.run`.")
    st.write("")


def _trace(c: Ctx):
    a = _agent(c.key, _stamp(c))
    t = a.demo_moment()
    inc = a.system_status(t)["open_incident"]
    if not inc:
        return
    full, act = a.inc_by_id[inc["id"]], a.actions.get(inc["id"], {})
    rc = full.get("root_cause") or {}
    rb = act.get("risk_before") or {}
    vm = full["kind"] == "vm"
    eps = full.get("episodes") or []
    ans = a.ask_rules("Why is this happening?", t).answer.replace("**", "")
    warned = ""
    if rb.get("band") and not vm:
        start = pd.Timestamp(full["start"])
        r = a.risk[(a.risk["window"] >= start - pd.Timedelta("2h")) & (a.risk["window"] < start)]
        hi = r[r["band"] == rb["band"]]
        if len(hi):
            first = pd.Timestamp(hi["window"].min())
            warned = f" First rated {rb['band']} at {first:%H:%M}, {_mins((start - first).total_seconds() / 60)} before it started."
    rows = [
        ("1 · Ingest and parse", f"{full['lines']:,} log lines in this incident were split into fields and grouped "
                                 f"into event types; the first cause is “{rc.get('pattern', '–')[:90]}”."),
        ("2 · Log Analysis", (f"VM {str(rc.get('where') or '')[:8]}… flagged: its start-up steps were slower than on "
                              "healthy VMs, with no error messages at all." if vm else
                              f"Flagged anomaly period {', '.join(eps[:3])} (peak score {full['peak_score']:.2f}); "
                              f"detectors agreeing: {', '.join(full.get('detectors', []))}.")),
        ("3 · Correlation", f"Linked into incident {full['id']}: {full['category'].replace('_', ' ')}, "
                            f"{_mins(full['duration_min'])}, root cause on {rc.get('where') or '–'}."),
        ("4 · Prediction", (f"Rated {rb['band']} risk before it started.{warned}" if rb.get("band") else
                            "No forecast was available before it started.")),
        ("5 · Recommendation", f"{act.get('next_best_action', {}).get('text', '–')} "
                               f"(confidence {act.get('confidence', {}).get('level', '–')})."),
        ("6 · Advisor", f"Asked “Why is this happening?” at {t:%d %b %H:%M}: {ans[:260]}{'…' if len(ans) > 260 else ''}"),
    ]
    ui.chart_title(f"One real incident through all six agents: {full['id']}",
                   "From the unseen part of the log. Open the Advisor page to replay it minute by minute.")
    md("<div class='lp-evid'>" + "".join(
        f"<div class='lp-ev' style='grid-template-columns:11rem minmax(0,1fr)'><div class='k'><b>{esc(k)}</b></div>"
        f"<div class='v'>{esc(v)}</div></div>" for k, v in rows) + "</div>")
