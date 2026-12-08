"""New logs page: check logs LogPulse has never seen, using only what it already learned."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from m2_pages import Ctx
from m3_pages import _incident, _mins
from m4_pages import STATE_STYLE, _ago
from ui import esc, md

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import logpulse.newlogs as nl  # noqa: E402
import logpulse.run as runner  # noqa: E402

UPLOADS = runner.ROOT / "data" / "uploads"
FORMAT_HINT = {
    "bgl": "- 1136304202 2006.01.03 R27-M1-NC-C:J07-U01 2006-01-03-08.03.22.442211 R27-M1-NC-C:J07-U01 RAS KERNEL INFO …",
    "openstack": "nova-compute.log.1.2017-05-14_21:27:09 2017-05-14 19:39:05.255 2931 INFO nova.compute.manager [req-… ] …",
}
ETA = {"bgl": "about 1.5 min", "openstack": "about 20 s"}


def _json(p: Path) -> dict | list:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _busy() -> tuple[bool, dict]:
    s = nl.read_status()
    return runner.is_running(s) or runner.is_running(), s


def page_newlogs(c: Ctx):
    ui.hero("New logs", "Check logs LogPulse has never seen",
            "LogPulse learns from history once. Here it checks new log lines with exactly what it already knows, "
            "without learning again, the way it would run every day in production.")
    st.write("")
    mode = st.segmented_control("Mode", ["full", "quick"], default="full", key="nl_mode",
                                format_func={"full": f"Full check · {c.system}", "quick": "Quick scan · any log"}.get,
                                label_visibility="collapsed") or "full"
    if mode == "quick":
        page_quick()
        return
    out = nl.OUT / c.key
    summ = _json(out / "newlogs_summary.json")
    st.write("")
    _fixed(c, summ)
    ui.section("Choose the logs", "Use the built-in sample or upload a file in the same format.")
    busy, _ = _busy()
    st.fragment(run_every=1.0 if busy else None)(_controls)(c)
    if summ:
        _results(c, out, summ)


def _fixed(c: Ctx, summ: dict):
    live = runner.LIVE / c.key
    m2 = _json(live / "m2_report.json")
    pr = _json(live / "prediction_report.json")
    until = (summ.get("learning_period_until") or "")[:10]
    ref = c.key == "openstack"
    model_line = (f"Saved model, trained on data before {(pr.get('new_logs') or {}).get('model_trained_before', '')[:10] or 'the last week'}"
                  if not ref else "Risk = how unusual a VM is next to the healthy VMs")
    ui.cards([
        ("What normal looks like", ("Learned from the two healthy runs" if ref else
                                    f"Learned from the first 30% of the timeline{' (until ' + until + ')' if until else ''}")
         + f"; alert line {m2.get('evaluation', {}).get('threshold', 0):.2f}. Never moved by new data."),
        ("Known message types", f"{_json(live / 'profile.json').get('n_templates', '–')} types and the warning patterns. "
                                "A message that fits none of them is flagged as a new type."),
        ("Prediction and playbooks", model_line + ". Playbook confidence comes from past incidents only."),
    ])


# ---- choose and run ----------------------------------------------------------------------
def _controls(c: Ctx):
    busy, s = _busy()
    watched = st.session_state.get("nl_watch")
    if s.get("state") == "running" and not runner.is_running(s):
        s = {**s, "state": "failed", "error": s.get("error") or "The check stopped unexpectedly."}
    if watched and not busy and s.get("started") == watched:
        st.session_state.pop("nl_watch")
        st.session_state["nl_ended"] = s.get("state")
        st.cache_data.clear()
        st.rerun(scope="app")

    path, desc = nl.sample_info(c.key)
    src = st.segmented_control("Logs to check", ["sample", "upload"], default="sample", key=f"nl_src_{c.key}",
                               format_func={"sample": "Built-in sample", "upload": "Upload a file"}.get,
                               label_visibility="collapsed", disabled=busy) or "sample"
    file_path = None
    if src == "sample":
        st.caption(f"**Sample:** {desc}.")
    else:
        up = st.file_uploader(f"A {c.system} log file (.log or .txt)", type=["log", "txt"], key=f"nl_up_{c.key}",
                              disabled=busy)
        st.caption("Same format as the original logs, one event per line, for example:  \n`"
                   + FORMAT_HINT[c.key] + "`")
        if up is not None:
            UPLOADS.mkdir(parents=True, exist_ok=True)
            safe = re.sub(r"[^\w.-]", "_", up.name)[-80:]
            file_path = UPLOADS / f"{c.key}_{datetime.now():%Y%m%d_%H%M%S}_{safe}"
    b1, b2 = st.columns([1.25, 3], vertical_alignment="center")
    go_ = b1.button("Check these logs", type="primary", icon=":material/search:", key=f"nl_go_{c.key}",
                    disabled=busy or (src == "upload" and file_path is None), width="stretch")
    b2.caption(f"Runs agents 1–5 on the new lines only ({ETA[c.key]}). Nothing is learned again."
               if not busy else f"Checking for {_ago(s.get('started')):.0f} s…")
    if go_ and not busy:
        if file_path is not None:
            file_path.write_bytes(up.getvalue())
        if _launch(c.key, file_path):
            st.rerun(scope="app")
        else:
            st.error("The check could not start. Run `python -m logpulse.newlogs --dataset "
                     f"{c.key}` in a terminal to see why.")

    ended = st.session_state.pop("nl_ended", None)
    mine = c.key in s.get("target", [])
    if ended == "done":
        st.success(f"Check finished in {s.get('seconds', 0):.0f} s. The results are below.", icon=":material/check_circle:")
    if mine and s.get("state") == "failed" and (ended == "failed" or _ago(s.get("finished")) < 600):
        st.error(s.get("error") or "The check stopped.", icon=":material/error:")
        if "does not look like" in (s.get("error") or ""):
            st.caption("Logs from another system? Choose **Quick scan · any log** at the top of this page.")
    if mine and (busy or _ago(s.get("finished")) < 600) and s.get("steps"):
        _steps(s, busy)


def _launch(k: str, file_path: Path | None) -> bool:
    env = {kk: v for kk, v in os.environ.items() if not kk.startswith("LOGPULSE_")}
    env["PYTHONIOENCODING"] = "utf-8"
    before = nl.read_status().get("started")
    args = [sys.executable, "-m", "logpulse.newlogs", "--dataset", k] + (["--file", str(file_path)] if file_path else [])
    proc = subprocess.Popen(args, cwd=runner.ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(120):                      # the BGL sample is cut from the raw log on first use
        s = nl.read_status()
        if s.get("state") == "running" and s.get("started") != before:
            st.session_state["nl_watch"] = s["started"]
            return True
        if proc.poll() is not None:
            return False
        time.sleep(0.25)
    return False


def _steps(s: dict, busy: bool):
    steps = s["steps"]
    if busy:
        done = sum(x["status"] == "ok" for x in steps)
        cur = next((x["label"] for x in steps if x["status"] == "running"), "publishing the results")
        st.progress(done / len(steps), text=f"Step {min(done + 1, len(steps))} of {len(steps)}: {cur}")
    cells = []
    for i, x in enumerate(steps, 1):
        state = x["status"]
        border, colour = STATE_STYLE.get(state, ("var(--ink)", "var(--ink-3)"))
        tag = (f"running… {_ago(s.get('updated')):.0f} s" if state == "running" else
               f"✓ {x['seconds']:.0f} s" if state == "ok" and x.get("seconds") is not None else
               "✕ failed" if state == "failed" else state)
        cells.append(f"<div class='lp-card' style='border-top:4px solid {border};padding-top:.6rem'>"
                     f"<div style='display:flex;justify-content:space-between;font-size:.8rem'>"
                     f"<span style='color:var(--ink-3)'>STEP {i}</span><b style='color:{colour};font-weight:600'>{esc(tag)}</b>"
                     f"</div><div class='t' style='font-size:1.05rem'>{esc(x['label'])}</div></div>")
    md("<div class='lp-cards'>" + "".join(cells) + "</div>")


# ---- results ---------------------------------------------------------------------------
def _results(c: Ctx, out: Path, s: dict):
    vm = c.key == "openstack"
    t0, t1 = pd.Timestamp(s["new_from"]), pd.Timestamp(s["new_to"])
    ui.section("What LogPulse found", f"{s['source']}. {s['lines']:,} lines from {t0:%d %b %Y %H:%M} to "
                                      f"{t1:%d %b %H:%M}, checked {s['checked_at'].replace('T', ' ')[:16]}.")
    incs_all = _json(out / "incidents.json") or []
    ids = set(s["incidents"])
    incs = [i for i in incs_all if i["id"] in ids]
    acts = {a["incident"]: a for a in (_json(out / "actions.json") or [])}
    sev = s.get("severity", {})
    r = s["risk"]
    ui.stats([
        (f"{len(incs)}", "incident" + ("" if len(incs) == 1 else "s") + " found",
         ", ".join(f"{v} {k}" for k, v in sev.items()) or "nothing unusual"),
        (f"{s['anomaly_periods']}" if not vm else f"{r['high']}",
         "anomaly periods flagged" if not vm else "VMs rated High risk",
         f"{s['windows_flagged']} of {s['windows_scored']} time windows above the alert line" if not vm else
         f"{r['medium']} more rated Medium, of {r['checked']} VMs checked"),
        (f"{r['high']} / {r['medium']}" if not vm else f"{s['message_types']['new type']:,}",
         "windows at High / Medium risk" if not vm else "lines of a new message type",
         (f"first High at {pd.Timestamp(r['first_high']):%d %b %H:%M}" if r.get("first_high") else
          f"of {r['checked']} windows; High = top 1% of the week before") if not vm else
         f"{s['new_types']} new type{'s' if s['new_types'] != 1 else ''}"),
    ])
    mt = s["message_types"]
    tot = max(1, sum(mt.values()))
    st.caption("Message types: " + " · ".join(f"{k} {v / tot:.0%}" for k, v in mt.items())
               + (f". New types, e.g. “{s['new_type_examples'][0][:80]}”" if s.get("new_type_examples") else "") + ".")

    if not vm:
        _timeline(out, s, t0)
    else:
        _vm_table(out)

    if incs:
        ui.chart_title("Incidents in the new logs", "Root cause, timeline and what to do, as LogPulse saw them.")
        pick = st.selectbox("Incident", [i["id"] for i in incs], key=f"nl_inc_{c.key}",
                            format_func=lambda x: next(f"{i['id']} · {pd.Timestamp(i['start']):%d %b %H:%M} · "
                                                       f"{i['severity']} · {i['category'].replace('_', ' ')}"
                                                       for i in incs if i["id"] == x),
                            label_visibility="collapsed")
        inc = next(i for i in incs if i["id"] == pick)
        _incident(c, inc, acts.get(pick))
    else:
        ui.note("No incident in these logs: nothing crossed the alert line for long enough to become one.")

    with st.expander("How good was this check? (grading and consistency)"):
        g = s.get("grade")
        if g:
            st.markdown(f"- **Labels in the file:** {g['labelled']}. LogPulse found **{g['found']} of {g['of']}**, with "
                        f"**{g['false_alarms']}** incident{'s' if g['false_alarms'] != 1 else ''} that match no label. "
                        "Labels were read only for this grade.")
        else:
            st.markdown("- The file has no labels, so this check cannot be graded.")
        same = s.get("same_as_full_run")
        if same:
            ok = same["max_score_difference"] == 0 and same["same_flags"]
            st.markdown(f"- **Consistency:** for the {same['windows']:,} windows the full analysis also covered, the scores "
                        + ("are identical and the same windows are flagged." if ok else
                           f"differ by at most {same['max_score_difference']} (same flags: {same['same_flags']}).")
                        + " The detectors only look backwards, so checking logs later gives the answer LogPulse "
                          "would have given live.")
        st.markdown("- **Kept fixed:** the learning period and alert line, the known message types and warning "
                    "patterns, the prediction model and the playbooks. Nothing above was learned from these logs.")


def _timeline(out: Path, s: dict, t0: pd.Timestamp):
    sc = pd.read_parquet(out / "window_scores.parquet", columns=["window", "score", "flag"])
    sc = sc[sc["window"] >= t0]
    rk = pd.read_parquet(out / "risk.parquet", columns=["window", "band"])
    rk = rk[rk["window"] >= t0]
    if sc.empty:
        return
    line = s["alert_line"]
    ui.chart_title("Anomaly score over the new logs", f"Alert line {line:.2f}, learned on the history. "
                                                      "Dots: moments rated High or Medium risk for the next 2 h.")
    sc = ui.break_gaps(sc, "window", None, pd.Timedelta("30min"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sc["window"], y=sc["score"], mode="lines", line=dict(color=ui.BLUE, width=1.5),
                             name="anomaly score", hovertemplate="%{x|%d %b %H:%M}<br>score %{y:.2f}<extra></extra>"))
    fig.add_hline(y=line, line=dict(color=ui.SEV["high"][0], width=1, dash="dash"))
    top = float(max(sc["score"].max(), line)) * 1.08
    for band, colour in (("Medium", ui.SEV["medium"][0]), ("High", ui.SEV["high"][0])):
        w = rk.loc[rk["band"].eq(band), "window"]
        if len(w):
            fig.add_trace(go.Scatter(x=w, y=[top] * len(w), mode="markers", name=f"{band} risk",
                                     marker=dict(color=colour, size=7, symbol="circle"),
                                     hovertemplate="%{x|%d %b %H:%M}<br>" + band + " risk<extra></extra>"))
    ui.chart(ui.style(fig, 280, legend=True))


def _vm_table(out: Path):
    rk = pd.read_parquet(out / "risk.parquet")
    rk = rk[rk["band"].isin(["High", "Medium"])].sort_values("prob", ascending=False)
    if rk.empty:
        return
    ui.chart_title("VMs that look unusual", "Compared with the healthy VMs only.")
    rows = []
    for r in rk.itertuples():
        why = json.loads(r.reasons) if isinstance(r.reasons, str) else []
        rows.append({"VM": r.entity, "Risk": r.band, "Started": pd.Timestamp(r.window).strftime("%H:%M:%S"),
                     "Why": "; ".join(f"{x['label']}: {x['value']}" for x in why[:2])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Why": st.column_config.TextColumn(width="large")})


# ==== Quick scan: any log file ===================================================================
import logpulse.quickscan as qs  # noqa: E402

LOGHUB = runner.ROOT / "data" / "samples" / "loghub"
LOGHUB_DESC = {
    "Thunderbird_2k.log": "Thunderbird supercomputer (another lab, BGL-like but a different format)",
    "Linux_2k.log": "Linux server system log (syslog)",
    "Apache_2k.log": "Apache web server error log",
    "HDFS_2k.log": "Hadoop HDFS storage",
    "OpenStack_2k.log": "OpenStack, 15 healthy minutes",
    "BGL_2k.log": "BGL, 2,000 lines spread over 7 months",
}


def _fmt_t(t, no_year: bool) -> str:
    return pd.Timestamp(t).strftime("%d %b %H:%M" if no_year else "%d %b %Y %H:%M")


def page_quick():
    ui.cards([
        ("Reads any format", "Finds the time in each line by itself: ISO, syslog, Apache, HDFS, Unix time, BGL. "
                             "Message types are mined with the same method as the full check."),
        ("Learns normal from the file", f"The first {qs.LEARN_SHARE:.0%} of the file's timeline is taken as normal; "
                                        "the rest is checked against it. No history or setup needed."),
        ("Honest limits", "Flags unusual moments only: no incidents, prediction or playbooks (those need the "
                          "system's history). Accuracy is shown only if the file carries labels."),
    ])
    ui.section("Choose the logs", "A Loghub file from another system, or upload any log file (one event per line).")
    src = st.segmented_control("Source", ["loghub", "upload"], default="loghub", key="qs_src",
                               format_func={"loghub": "Loghub files (other systems)", "upload": "Upload a file"}.get,
                               label_visibility="collapsed") or "loghub"
    path, name = None, None
    if src == "loghub":
        files = [f for f in LOGHUB_DESC if (LOGHUB / f).exists()]
        if not files:
            st.info("No Loghub files found in data/samples/loghub.")
        else:
            f = st.selectbox("File", files, key="qs_file", format_func=lambda x: f"{x} · {LOGHUB_DESC[x]}",
                             label_visibility="collapsed")
            path, name = LOGHUB / f, f"Loghub file {f}"
    else:
        up = st.file_uploader("Any log file (.log or .txt)", type=["log", "txt"], key="qs_up")
        if up is not None:
            UPLOADS.mkdir(parents=True, exist_ok=True)
            safe = re.sub(r"[^\w.-]", "_", up.name)[-80:]
            path = UPLOADS / f"any_{datetime.now():%Y%m%d_%H%M%S}_{safe}"
            name = f"Uploaded file {up.name}"
            if st.session_state.get("qs_up_name") != up.name + str(up.size):
                path.write_bytes(up.getvalue())
                st.session_state["qs_up_name"], st.session_state["qs_up_path"] = up.name + str(up.size), str(path)
            path = Path(st.session_state["qs_up_path"])
    b1, b2 = st.columns([1.25, 3], vertical_alignment="center")
    go_ = b1.button("Scan these logs", type="primary", icon=":material/radar:", key="qs_go",
                    disabled=path is None, width="stretch")
    b2.caption("Takes a few seconds. Nothing from the BGL or OpenStack results is changed.")
    if go_ and path is not None:
        with st.spinner("Reading the format, mining message types, learning normal…"):
            try:
                qs.scan(path, name)
                st.session_state["qs_ok"] = True
            except ValueError as e:
                st.session_state["qs_err"] = str(e)
        st.rerun()
    err = st.session_state.pop("qs_err", None)
    if err:
        st.error(err, icon=":material/error:")
    if st.session_state.pop("qs_ok", None):
        st.success("Scan finished. The results are below.", icon=":material/check_circle:")
    s = _json(qs.OUT / "summary.json")
    if s:
        _quick_results(s)


def _quick_results(s: dict):
    ny = s.get("no_year", False)
    ui.section("What the quick scan found",
               f"{s['source']}. {s['lines']:,} lines from {_fmt_t(s['from'], ny)} to {_fmt_t(s['to'], ny)}"
               + (" (the log has no year)" if ny else "") + f". Format detected: {s['format']}.")
    per = s["periods"]
    ui.stats([
        (f"{len(per)}", "unusual period" + ("" if len(per) == 1 else "s"),
         f"{s['windows_flagged']} of {s['windows_checked']} time slices of {s['window']} flagged"),
        (f"{s['problem_lines']:,}", "problem lines in the checked part",
         f"error / fail / denied … ; {s['problem_lines_learning']:,} in the learning part"),
        (f"{s['new_types']}", "message types never seen while learning",
         f"{s['new_problem_types']} of them problem messages; {s['types_learned']} types learned as normal"),
    ])
    w = pd.read_parquet(qs.OUT / "windows.parquet")
    ui.chart_title("Log lines over time", f"Grey = learning part (normal), blue = checked part, red = problem lines. "
                                          f"Shaded = flagged as unusual. One bar = {s['window']}.")
    fig = go.Figure()
    learn = w["learning"]
    fig.add_trace(go.Bar(x=w.loc[learn, "window"], y=w.loc[learn, "lines"], name="lines (learning)",
                         marker_color="#c1c7cc", hovertemplate="%{x}<br>%{y} lines<extra></extra>"))
    fig.add_trace(go.Bar(x=w.loc[~learn, "window"], y=w.loc[~learn, "lines"], name="lines (checked)",
                         marker_color=ui.BLUE, hovertemplate="%{x}<br>%{y} lines<extra></extra>"))
    fig.add_trace(go.Bar(x=w["window"], y=w["problems"], name="problem lines", marker_color=ui.SEV["high"][0],
                         hovertemplate="%{x}<br>%{y} problem lines<extra></extra>"))
    for p in per:
        fig.add_vrect(x0=p["start"], x1=p["end"], fillcolor=ui.SEV["high"][0], opacity=0.10, line_width=0)
    fig.add_vline(x=str(s["learned_until"]), line=dict(color=ui.INK3, width=1, dash="dot"))
    fig.update_layout(barmode="overlay", bargap=0.1)
    if ny:
        fig.update_xaxes(tickformat="%d %b", hoverformat="%d %b %H:%M")
    ui.chart(ui.style(fig, 300, legend=True))

    if per:
        ui.chart_title("Unusual periods", "Why each one was flagged, with example lines (personal data masked).")
        pick = st.selectbox("Period", [p["id"] for p in per], key=f"qs_pick_{s.get('checked_at', '')}", label_visibility="collapsed",
                            format_func=lambda x: next(f"{p['id']} · {_fmt_t(p['start'], ny)} → {_fmt_t(p['end'], ny)}"
                                                       f" · {p['problems']} problem lines" for p in per if p["id"] == x))
        p = next(p for p in per if p["id"] == pick)
        md("<ul>" + "".join(f"<li>{esc(x)}</li>" for x in p["why"]) + "</ul>")
        for e in p["examples"]:
            tag = ("new + problem" if e["new"] and e["problem"] else "new type" if e["new"] else "problem")
            st.caption(f"{_fmt_t(e['time'], ny)} · {tag}")
            st.code(e["line"], language=None, wrap_lines=True)
    else:
        ui.note("Nothing unusual: the checked part looks like the learning part.")

    with st.expander(f"Message types never seen while learning ({s['new_types']})"):
        nt = pd.read_parquet(qs.OUT / "new_types.parquet")
        if nt.empty:
            st.write("None.")
        else:
            nt = nt.assign(first=nt["first"].map(lambda t: _fmt_t(t, ny)), problem=nt["problem"].map({True: "yes", False: ""}))
            st.dataframe(nt[["first", "count", "problem", "pattern"]].rename(columns={
                "first": "First seen", "count": "Lines", "problem": "Problem", "pattern": "Message type"}),
                hide_index=True, width="stretch", column_config={"Message type": st.column_config.TextColumn(width="large")})

    with st.expander("How good is this scan?"):
        g = s.get("grade")
        if g:
            if g["alert_lines"]:
                st.markdown(f"- **Labels in the file:** {g['alert_lines']} alert lines in the checked part; "
                            f"**{g['alert_lines_in_flagged']}** of them fall in a flagged time slice. "
                            "Labels were read only for this grade.")
            else:
                st.markdown("- The file carries labels, but has **no alert lines** in the checked part, so there is "
                            "nothing to grade against (flags here are unusual moments, not confirmed alerts).")
        else:
            st.markdown("- The file has **no labels**, so accuracy cannot be measured. The flags are unusual moments "
                        "worth a look, not confirmed incidents.")
        st.markdown(f"- **Normal** was learned from the first {qs.LEARN_SHARE:.0%} of the timeline only "
                    f"(until {_fmt_t(s['learned_until'], ny)}, {s['learn_lines']:,} lines). Nothing later was used to set it.")
        st.markdown("- For BGL and OpenStack, use **Full check**: agents 1–5, incidents, early warning, playbooks and "
                    "graded accuracy, learned from months of history.")
