"""Agent 6 - Advisor Agent (Milestone 4, slide step 4).

Answers questions such as "Why is CPU high?", "What should I do?", "What is happening right now?"
using evidence from the logs, metrics, incidents, risk predictions and recommended actions.

Design: tools first, language model on top.
  * Tools are plain Python functions over the files the other agents wrote. Each returns facts
    plus the evidence behind them (file, incident ID, numbers).
  * Two answer engines use the same tools:
      1. rules  - an intent router that picks the tools and fills an answer template. Works
                  offline, always; the demo can never fail on it.
      2. claude - Claude chooses the tools and writes the answer, using only what the tools
                  returned. Used only when Anthropic credentials are available; any failure
                  falls back to the rules engine.
  * Grounding: if the data does not exist (e.g. CPU in these datasets) the Advisor says so and
    points to the closest real signal instead of inventing one.
  * Time-aware: every question is answered "as of" a moment, so replaying a past moment only uses
    what LogPulse knew then (anomaly scores, risk and incident steps up to that time).

Run:  python -m logpulse.agents.advisor --dataset bgl --ask "What should I do?"
      python -m logpulse.agents.advisor --all --eval        # scripted question check
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

from ..config import DATASETS, processed

MODEL = "claude-opus-5-5"
BAND_RANK = {"High": 2, "Medium": 1, "Low": 0}
BLANK = {"", "NULL", "None", "nan", "-"}

# metric words people use -> (column in metrics.parquet, label, unit)
METRICS = {
    "latency": ("latency_p95_ms", "API response time (p95)", "ms"),
    "response time": ("latency_p95_ms", "API response time (p95)", "ms"),
    "slow": ("latency_p95_ms", "API response time (p95)", "ms"),
    "error rate": ("error_rate", "error rate", ""),
    "fatal": ("n_fatal", "fatal lines", "lines"),
    "error": ("n_error", "error lines", "lines"),
    "volume": ("volume", "log volume", "lines"),
    "traffic": ("volume", "log volume", "lines"),
    "load": ("volume", "log volume", "lines"),
    "5xx": ("n_http_5xx", "HTTP 5xx responses", "responses"),
    "server error": ("n_http_5xx", "HTTP 5xx responses", "responses"),
    "4xx": ("n_http_4xx", "HTTP 4xx responses", "responses"),
    "memory": ("res_mem_used_mb", "host memory in use", "MB"),
    "ram": ("res_mem_used_mb", "host memory in use", "MB"),
    "disk": ("res_disk_used_gb", "host disk in use", "GB"),
    "vcpu": ("res_vcpu_used", "vCPUs allocated", "vCPUs"),
    "network": ("cat_network_error", "network errors", "lines"),
    "hardware": ("cat_hardware", "hardware health events", "lines"),
    "crash": ("cat_crash_dump", "crash / core-dump lines", "lines"),
    "kernel": ("cat_kernel_exception", "kernel exceptions", "lines"),
    "timeout": ("cat_timeout", "timeouts", "lines"),
}
# words that name data these logs do not contain -> closest real signal per dataset
MISSING = {
    "cpu": {"bgl": "memory", "openstack": "latency"},
    "temperature": {"bgl": "hardware", "openstack": None},
    "power": {"bgl": "hardware", "openstack": None},
}
# BGL has no resource gauges: route resource words to the matching event category there
BGL_ROUTE = {"memory": "cat_memory_error", "ram": "cat_memory_error", "disk": "cat_io_error"}
BGL_LABEL = {"cat_memory_error": ("memory errors", "lines"), "cat_io_error": ("file-system / I/O errors", "lines")}


@dataclass
class Answer:
    question: str
    answer: str
    evidence: list[dict] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    engine: str = "rules"
    note: str = ""

    def to_dict(self) -> dict:
        return {"question": self.question, "answer": self.answer, "evidence": self.evidence,
                "tools": self.tools, "engine": self.engine, "note": self.note}


def _ts(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m-%d %H:%M")


def _num(x: float) -> str:
    x = float(x)
    if abs(x) >= 100:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:,.1f}".removesuffix(".0")
    return f"{x:,.2f}".rstrip("0").rstrip(".") if x else "0"


def _mins(m: float) -> str:
    return f"{m * 60:.0f} s" if m < 1 else f"{m:.0f} min" if m < 90 else f"{m / 60:.1f} h"


class AdvisorAgent:
    name = "Advisor Agent"
    role = "Answers 'why' and 'what should I do' questions from the other agents' evidence."

    def __init__(self, dataset: str):
        self.k = dataset
        self.ds = DATASETS[dataset]
        self.W = pd.Timedelta(self.ds.window)
        rep = json.loads(processed("m2_report.json", dataset).read_text(encoding="utf-8"))
        self.threshold = float(rep["evaluation"]["threshold"])
        self.test_start = pd.Timestamp(rep["evaluation"]["split"]["test_start"])
        self.scores = pd.read_parquet(processed("window_scores.parquet", dataset),
                                      columns=["window", "split", "score", "flag", "n_fired", "spike_score", "novelty_score",
                                               "mix_score", "error_score"]).set_index("window").sort_index()
        self.learn_windows = self.scores.index[self.scores["split"] == "calibration"]
        m = pd.read_parquet(processed("metrics.parquet", dataset))
        self.metrics = m[m["service"] == "ALL"].set_index("window").sort_index()
        self.by_service = m[m["service"] != "ALL"]
        self.incidents = json.loads(processed("incidents.json", dataset).read_text(encoding="utf-8"))
        self.inc_by_id = {i["id"]: i for i in self.incidents}
        self.actions = {a["incident"]: a for a in json.loads(processed("actions.json", dataset).read_text(encoding="utf-8"))}
        self.risk = pd.read_parquet(processed("risk.parquet", dataset))
        self.pred_rep = json.loads(processed("prediction_report.json", dataset).read_text(encoding="utf-8"))
        self.events_path = str(processed("events.parquet", dataset)).replace("\\", "/")
        self.end = self.scores.index.max()

    # ---- helpers -----------------------------------------------------------------------
    def now(self, at=None) -> pd.Timestamp:
        t = pd.Timestamp(at) if at is not None else self.end
        return min(max(t, self.scores.index.min()), self.end)

    def _open_incident(self, t: pd.Timestamp) -> dict | None:
        """The incident in progress at t (system incidents for BGL; VM or system for OpenStack)."""
        cands = [i for i in self.incidents if pd.Timestamp(i["start"]) <= t <= pd.Timestamp(i["end"]) + self.W]
        if not cands:
            return None
        return sorted(cands, key=lambda i: (i["kind"] != "vm", {"high": 0, "medium": 1, "low": 2}[i["severity"]],
                                            -i["peak_score"]))[0]

    def _last_incident(self, t: pd.Timestamp) -> dict | None:
        past = [i for i in self.incidents if pd.Timestamp(i["start"]) <= t]
        return max(past, key=lambda i: i["start"]) if past else None

    def _incident_as_of(self, inc: dict, t: pd.Timestamp) -> dict:
        steps = [s for s in inc.get("timeline", []) if pd.Timestamp(s["ts"]) <= t]
        ended = pd.Timestamp(inc["end"]) + self.W <= t
        return {"id": inc["id"], "kind": inc["kind"], "start": inc["start"],
                "status": "recovered" if ended else "in progress",
                "end": inc["end"] if ended else None,
                "duration_min": inc["duration_min"] if ended else round((t - pd.Timestamp(inc["start"])).total_seconds() / 60, 1),
                "severity": inc["severity"], "category": inc["category"].replace("_", " "),
                "root_cause": inc.get("root_cause"), "where": (inc.get("root_cause") or {}).get("where"),
                "services": [s["name"] for s in inc.get("services", [])][:4],
                "environment": (inc.get("context") or {}).get("environment", {}),
                "spread_path": (inc.get("context") or {}).get("propagation", []),
                "steps_so_far": [{"ts": s["ts"][:19], "kind": s["kind"], "text": s["text"][:160]} for s in steps[-8:]],
                "summary": inc["summary"] if ended else None}

    # ---- tools ---------------------------------------------------------------------------
    def system_status(self, at=None) -> dict:
        """What is happening at a moment: anomaly score vs threshold, open incident, current risk."""
        t = self.now(at)
        w = self.scores.loc[:t].tail(1)
        score = float(w["score"].iat[0]) if len(w) else None
        last_hour = self.scores.loc[t - pd.Timedelta("1h"):t]
        open_inc = self._open_incident(t)
        out = {"time": _ts(t), "anomaly_score": round(score, 3) if score is not None else None,
               "alert_threshold": self.threshold, "alerting_now": bool(score is not None and score >= self.threshold),
               "alerts_last_hour": int(last_hour["flag"].sum()),
               "open_incident": self._incident_as_of(open_inc, t) if open_inc else None,
               "risk_next_2h": self.current_risk(t)}
        if not open_inc:
            last = self._last_incident(t)
            out["last_incident"] = ({"id": last["id"], "start": last["start"][:16], "category": last["category"],
                                     "ended": last["end"][:16]} if last else None)
        return out

    def current_risk(self, at=None) -> dict:
        """Prediction Agent's risk for the next 2 h at a moment (BGL) or the riskiest VMs so far (OpenStack)."""
        t = self.now(at)
        r = self.risk
        if self.k == "openstack":
            seen = r[r["window"] <= t].sort_values("prob", ascending=False)
            flagged = seen[seen["band"].isin(["High", "Medium"])]
            return {"kind": "per VM", "vms_started_so_far": int(len(seen)),
                    "high_or_medium": [{"vm": v.entity, "band": v.band, "riskier_than_healthy": ">99.9%" if v.prob >= 0.999 else f"{v.prob:.1%}",
                                        "reasons": json.loads(v.reasons)[:2]} for v in flagged.head(5).itertuples()]}
        row = r[r["window"] <= t].tail(1)
        if row.empty:
            return {"kind": "next 2 h", "band": None}
        x = row.iloc[0]
        base = self.pred_rep["test"]["base_rate"]
        band = x["band"]
        rate = self.pred_rep["bands"].get(band, {}).get("incident_rate") if band in BAND_RANK else None
        return {"kind": "next 2 h", "window": _ts(x["window"]), "band": band, "probability": round(float(x["prob"]), 3),
                "band_incident_rate_measured": rate, "average_incident_rate": base,
                "reasons": json.loads(x["reasons"]) if isinstance(x["reasons"], str) else [],
                "note": ("an incident is already in progress, so no forecast is made" if band == "Incident ongoing" else
                         "the model runs only on the unseen part of the timeline" if band == "Training period" else "")}

    def explain_metric(self, metric: str, at=None) -> dict:
        """Is a metric above normal at a moment, since when, and what else is going on?"""
        t = self.now(at)
        word = metric.lower().strip()
        miss = next((m for m in MISSING if m in word), None)
        note = None
        if miss:
            closest = MISSING[miss].get(self.k)
            note = f"These logs contain no {miss.upper() if miss == 'cpu' else miss} readings."
            if not closest:
                return {"metric": word, "available": False, "note": note}
            word = closest
        key = next((k for k in sorted(METRICS, key=len, reverse=True) if k in word), None)
        if key is None:
            return {"metric": word, "available": False,
                    "note": f"No metric matches '{metric}'. Known: " + ", ".join(sorted({v[1] for v in METRICS.values()}))}
        col, label, unit = METRICS[key]
        if self.k == "bgl" and key in BGL_ROUTE:
            col = BGL_ROUTE[key]
            label, unit = BGL_LABEL[col]
            note = (note + f" Closest real signal: {label}." if miss else
                    f"BGL logs have no {key} gauge; the closest real signal is {label}.")
        elif miss:
            note += f" Closest real signal: {label}."
        if col not in self.metrics.columns or self.metrics[col].isna().all():
            return {"metric": label, "available": False,
                    "note": (note or "") + f" {label} is not recorded in the {self.ds.title.split(' - ')[0]} logs."}
        s = self.metrics[col].astype(float)
        if col.startswith("latency"):
            s = s.where(s > 0)                      # 0 ms means "no request in this window"
        if s.dropna().nunique() <= 1:
            v = s.dropna().iat[0] if s.notna().any() else 0
            return {"metric": label, "available": False,
                    "note": (note + " " if note else "") + f"{label if label[1:2].isupper() else label[:1].upper() + label[1:]} stays at {_num(v)}"
                            + (f" {unit}" if unit else "") + " for the whole log, so it cannot explain anything."}
        learn = s[s.index.isin(self.learn_windows)].dropna()
        if learn.empty:
            return {"metric": label, "available": False, "note": (note or "") + f" No learning-period baseline for {label}."}
        med, p95 = float(learn.median()), float(learn.quantile(0.95))
        now_s = s.loc[:t].dropna().tail(1)
        if now_s.empty:
            return {"metric": label, "available": True, "note": "no data yet at this time"}
        val, wt = float(now_s.iat[0]), now_s.index[-1]
        recent = s.loc[t - pd.Timedelta("1h"):t].dropna()
        above = recent > p95
        since = None
        if len(above) and above.iat[-1]:
            run = above[::-1].cumprod()
            since = _ts(run[run == 1].index.min())
        out = {"metric": label, "column": col, "unit": unit, "available": True, "time": _ts(wt),
               "value_now": round(val, 2), "typical": round(med, 2), "high_mark_95th": round(p95, 2),
               "ratio_to_typical": round(val / med, 1) if med else None,
               "status": "above normal" if val > p95 else "normal",
               "above_normal_since": since, "max_last_hour": round(float(recent.max()), 2) if len(recent) else None,
               "note": (note or "").strip() or None}
        if self.k == "openstack" and len(self.by_service):
            svc = self.by_service[(self.by_service["window"] <= t) & (self.by_service["window"] > t - pd.Timedelta("15min"))]
            if col in svc.columns and svc[col].notna().any():
                top = svc.groupby("service")[col].max().sort_values(ascending=False)
                out["by_service_last_15min"] = {k2: round(float(v), 2) for k2, v in top.head(3).items()}
        inc = self._open_incident(t)
        out["related_incident"] = self._incident_as_of(inc, t) if inc else None
        return out

    def explain_incident(self, incident_id: str | None = None, at=None) -> dict:
        """Timeline, root cause and context of an incident (default: the open or most recent one)."""
        t = self.now(at)
        inc = self.inc_by_id.get(incident_id) if incident_id else (self._open_incident(t) or self._last_incident(t))
        if not inc:
            return {"found": False, "note": "no incident at or before this time"}
        if pd.Timestamp(inc["start"]) > t:
            return {"found": False, "note": f"{inc['id']} starts after {_ts(t)}; not known yet at this time"}
        d = self._incident_as_of(inc, t)
        d["found"] = True
        d["n_alerts"] = inc["n_episodes"] or 1
        d["lines"] = inc["lines"]
        return d

    def recommend(self, incident_id: str | None = None, at=None) -> dict:
        """Next best action, steps, confidence, impact and expected recovery for an incident."""
        t = self.now(at)
        inc = self.inc_by_id.get(incident_id) if incident_id else (self._open_incident(t) or self._last_incident(t))
        if not inc or pd.Timestamp(inc["start"]) > t:
            return {"found": False, "note": "no incident to act on at this time"}
        a = self.actions.get(inc["id"])
        if not a:
            return {"found": False, "note": f"no recommendation stored for {inc['id']}"}
        ongoing = pd.Timestamp(inc["end"]) + self.W > t
        rec = a["recovery"]
        elapsed = (t - pd.Timestamp(inc["start"])).total_seconds() / 60
        update = None
        if ongoing and rec.get("if_still_active"):
            later = [x for x in rec["if_still_active"] if x["after_min"] <= elapsed]
            if later:
                update = later[-1]
        return {"found": True, "incident": inc["id"], "status": "in progress" if ongoing else "recovered",
                "title": a["title"], "where": a["where"], "next_best_action": a["next_best_action"]["text"],
                "steps": [{"step": s["step"], "text": s["text"]} for s in a["actions"]],
                "confidence": {"level": a["confidence"]["level"], "why": a["confidence"]["reasons"][:3]},
                "impact": a["impact"]["text"], "impact_level": a["impact"]["level"],
                "expected_recovery": rec["text"],
                "recovery_update": (f"still active after {update['after_min']} min: expect about "
                                    f"{_mins(update['expected_total_min'])} in total" if update else None)}

    def top_risks(self, n: int = 5, at=None) -> dict:
        """The riskiest moments in the last 24 h (BGL) or riskiest VMs so far (OpenStack), with reasons."""
        t = self.now(at)
        if self.k == "openstack":
            return self.current_risk(t)
        r = self.risk[(self.risk["window"] <= t) & (self.risk["window"] > t - pd.Timedelta("24h"))
                      & self.risk["band"].isin(["High", "Medium"])]
        r = r.sort_values("prob", ascending=False).head(int(n))
        return {"window": f"24 h up to {_ts(t)}", "count_high": int((r["band"] == "High").sum()),
                "top": [{"time": _ts(x.window), "band": x.band, "probability": round(float(x.prob), 3),
                         "reasons": [y["label"] for y in json.loads(x.reasons)][:3]} for x in r.itertuples()]}

    def search_logs(self, text: str, at=None, hours: float = 2.0, limit: int = 8) -> dict:
        """Log lines containing text in the hours up to a moment (personal data already masked)."""
        t = self.now(at)
        lo = t - pd.Timedelta(hours=float(hours))
        con = duckdb.connect()
        df = con.execute(f"""select ts, service, level, entity, message from read_parquet('{self.events_path}')
                             where ts > ? and ts <= ? and message ilike ? order by severity desc, ts desc limit ?""",
                         [lo.to_pydatetime(), t.to_pydatetime(), f"%{text}%", int(limit)]).df()
        n = con.execute(f"""select count(*) from read_parquet('{self.events_path}')
                            where ts > ? and ts <= ? and message ilike ?""",
                        [lo.to_pydatetime(), t.to_pydatetime(), f"%{text}%"]).fetchone()[0]
        return {"text": text, "from": _ts(lo), "to": _ts(t), "matches": int(n),
                "lines": [{"ts": str(r.ts)[:19], "service": r.service, "level": r.level,
                           "where": None if str(r.entity) in BLANK else str(r.entity), "message": str(r.message)[:200]}
                          for r in df.itertuples()]}

    def most_affected(self, at=None, hours: float = 24.0) -> dict:
        """Which services, racks/components and nodes/VMs appear most in incidents in the last hours."""
        t = self.now(at)
        lo = t - pd.Timedelta(hours=float(hours))
        incs = [i for i in self.incidents if lo <= pd.Timestamp(i["start"]) <= t]
        out = {"window": f"{hours:g} h up to {_ts(t)}", "incidents": len(incs)}
        for key in ("services", "groups", "entities"):
            c: dict[str, int] = {}
            for i in incs:
                for x in i.get(key, [])[:5]:
                    c[x["name"]] = c.get(x["name"], 0) + 1
            out[key] = sorted(c.items(), key=lambda kv: -kv[1])[:5]
        return out

    TOOLS = ("system_status", "current_risk", "explain_metric", "explain_incident", "recommend", "top_risks",
             "search_logs", "most_affected")

    def call(self, name: str, args: dict, at) -> dict:
        if name not in self.TOOLS:
            raise ValueError(f"unknown tool {name}")
        args = {k: v for k, v in (args or {}).items() if v is not None and k != "at"}
        return getattr(self, name)(at=at, **args)

    # ---- engine 1: rules ------------------------------------------------------------------
    def ask_rules(self, q: str, at=None) -> Answer:
        t = self.now(at)
        ql = q.lower()
        inc_id = re.search(r"\bI\d{4}\b", q, re.I)
        inc_id = inc_id.group(0).upper() if inc_id else None
        metric_word = next((w for w in list(MISSING) + sorted(METRICS, key=len, reverse=True) if re.search(rf"\b{re.escape(w)}", ql)), None)
        quoted = re.search(r"[\"“']([^\"”']{3,})[\"”']", q)

        if quoted or re.search(r"\b(search|show|find|grep)\b.*\b(log|line|message)s?\b", ql):
            text = quoted.group(1) if quoted else re.sub(r".*\b(for|with|containing|about)\b\s*", "", ql).strip(" ?.")
            return self._a_search(q, text or "error", t)
        if re.search(r"how long|recover|when will .* (end|stop|be back|over)", ql):
            return self._a_recovery(q, inc_id, t)
        if re.search(r"what should|what do i do|what to do|how (do|can) i fix|fix it|recommend|next step|action", ql):
            return self._a_recommend(q, inc_id, t)
        if metric_word and re.search(r"\bwhy\b|high|spik|up\b|rising|increas|slow|normal|\bis\b", ql):
            return self._a_metric(q, metric_word, t)
        if re.search(r"\b(risk|predict|forecast|coming|next|likely|will .* (fail|break|happen))", ql):
            return self._a_risk(q, t)
        if re.search(r"\bwhich\b|\bwho\b|most affected|hotspot|worst", ql):
            return self._a_affected(q, t)
        if inc_id or re.search(r"\bwhy\b|root cause|cause|what happened|explain|incident|when did", ql):
            return self._a_incident(q, inc_id, t)
        return self._a_status(q, t)

    def _a_status(self, q, t) -> Answer:
        s = self.system_status(t)
        ev = [{"source": "window_scores.parquet", "fact": f"anomaly score {s['anomaly_score']} vs alert line {s['alert_threshold']}"}]
        parts = [f"As of {s['time']}: "]
        if s["open_incident"]:
            o = s["open_incident"]
            parts.append(f"incident {o['id']} is {o['status']} ({o['severity']}, {o['category']}), started {o['start'][:16]}, "
                         f"{_mins(o['duration_min'])} {'so far' if o['status'] == 'in progress' else 'in total'}, "
                         f"first cause on {o['where']}.")
            ev.append({"source": f"incidents.json · {o['id']}", "fact": f"started {o['start'][:16]}, {o['category']}"})
        else:
            parts.append("no incident is in progress.")
            if s.get("last_incident"):
                li = s["last_incident"]
                parts.append(f" The last one was {li['id']} ({li['category'].replace('_', ' ')}), which ended {li['ended']}.")
        parts.append(f" The anomaly score is {s['anomaly_score']} against an alert line of {s['alert_threshold']}"
                     f" ({'alerting' if s['alerting_now'] else 'below the line'}); {s['alerts_last_hour']} alert "
                     f"window{'' if s['alerts_last_hour'] == 1 else 's'} in the last hour.")
        parts.append(" " + self._risk_sentence(s["risk_next_2h"], ev))
        return Answer(q, "".join(parts), ev, ["system_status"])

    def _risk_sentence(self, r: dict, ev: list, t=None) -> str:
        if r.get("kind") == "per VM":
            hv = r["high_or_medium"]
            ev.append({"source": "risk.parquet", "fact": f"{len(hv)} VMs rated High/Medium so far"})
            if not hv:
                return f"None of the {r['vms_started_so_far']} VMs started so far looks risky."
            return (f"{len(hv)} of {r['vms_started_so_far']} VMs started so far look risky; the worst is VM {hv[0]['vm'][:8]} "
                    f"({hv[0]['band']}, riskier than {hv[0]['riskier_than_healthy']} of healthy VMs).")
        band = r.get("band")
        if band not in BAND_RANK:
            inc = self._open_incident(t) if t is not None and band == "Incident ongoing" else None
            if inc:
                rb = (self.actions.get(inc["id"]) or {}).get("risk_before") or {}
                ev.append({"source": f"incidents.json · {inc['id']}",
                           "fact": f"in progress since {inc['start'][:16]} ({inc['category'].replace('_', ' ')})"})
                if rb.get("band"):
                    ev.append({"source": "risk.parquet", "fact": f"{rb['band']} risk in the 2 h before it started"})
                return (f"Incident {inc['id']} ({inc['category'].replace('_', ' ')}) is already in progress, so no new "
                        "forecast is made until it ends."
                        + (f" Before it started, the risk was rated {rb['band']}." if rb.get("band") else ""))
            ev.append({"source": "risk.parquet", "fact": f"no forecast at this time ({r.get('note') or band})"})
            return f"No 2-hour forecast here: {r.get('note') or 'not available'}."
        why = ", ".join(x["label"] for x in r.get("reasons", [])[:2])
        ev.append({"source": "risk.parquet", "fact": f"{band} risk at {r['window']}" + (f" ({why})" if why else "")})
        meas = (f" Windows rated {band} were followed by an incident {r['band_incident_rate_measured']:.0%} of the time, "
                f"vs {r['average_incident_rate']:.0%} on average." if r.get("band_incident_rate_measured") is not None else "")
        return f"Risk of a new incident in the next 2 hours: {band}" + (f", driven by {why}." if why else ".") + meas

    def _a_metric(self, q, word, t) -> Answer:
        m = self.explain_metric(word, t)
        ev, tools = [], ["explain_metric"]
        if not m.get("available"):
            s = self.system_status(t)
            ans = (m.get("note") or "That signal is not in these logs.") + " What is actually unusual right now: "
            ans += f"anomaly score {s['anomaly_score']} vs alert line {s['alert_threshold']}"
            if s["open_incident"]:
                o = s["open_incident"]
                ans += f"; incident {o['id']} ({o['category']}) is {o['status']}, first cause: {(o['root_cause'] or {}).get('pattern', '')[:80]}."
            else:
                ans += "; no incident in progress."
            ev.append({"source": "metrics.parquet", "fact": m.get("note") or "metric not recorded"})
            return Answer(q, ans, ev, tools + ["system_status"])
        pre = (m["note"] + " ") if m.get("note") else ""
        u = f" {m['unit']}" if m["unit"] else ""
        head = (f"{pre}{m['metric'][:1].upper() + m['metric'][1:]} at {m['time']}: {_num(m['value_now'])}{u} "
                f"(typical {_num(m['typical'])}{u}, normal up to {_num(m['high_mark_95th'])}{u})")
        if m["status"] == "above normal":
            ans = head + " - above normal" + (f" since {m['above_normal_since']}" if m.get("above_normal_since") else "") + "."
        else:
            ans = head + f" - within the normal range; the highest in the last hour was {_num(m['max_last_hour'])}{u}."
        ev.append({"source": "metrics.parquet", "fact": f"{m['metric']} {_num(m['value_now'])} vs typical {_num(m['typical'])}"})
        if m.get("by_service_last_15min"):
            top = next(iter(m["by_service_last_15min"].items()))
            ans += f" The highest value in the last 15 min comes from {top[0]} ({_num(top[1])}{u})."
        o = m.get("related_incident")
        if o:
            rc = o.get("root_cause") or {}
            ans += (f" Why: it coincides with incident {o['id']} ({o['severity']}, {o['category']}), which started {o['start'][:16]} "
                    f"with {rc.get('kind', 'an anomaly')} “{(rc.get('pattern') or '')[:80]}” on {o['where']}.")
            ev.append({"source": f"incidents.json · {o['id']}", "fact": rc.get("why", "first anomaly")})
            rec = self.recommend(o["id"], t)
            if rec.get("found"):
                ans += f" Suggested next step: {rec['next_best_action']}"
                ev.append({"source": f"actions.json · {o['id']}", "fact": f"confidence {rec['confidence']['level']}"})
                tools.append("recommend")
        elif m["status"] == "above normal":
            ans += " No correlated incident is open, so this looks like a short spike; keep watching."
        return Answer(q, ans, ev, tools)

    def _a_incident(self, q, inc_id, t) -> Answer:
        d = self.explain_incident(inc_id, t)
        if not d.get("found"):
            return Answer(q, d["note"].capitalize() + ".", [], ["explain_incident"])
        rc = d.get("root_cause") or {}
        env = " · ".join(f"{k} {v}" for k, v in d["environment"].items()) or d.get("where") or "unknown"
        ans = (f"Incident {d['id']} ({d['severity']}, {d['category']}) started {d['start'][:16]} and is {d['status']}"
               + (f" after {_mins(d['duration_min'])}" if d["status"] == "recovered" else f", {_mins(d['duration_min'])} so far") + ". "
               f"Most likely root cause: {rc.get('kind', 'anomaly')} “{(rc.get('pattern') or '')[:100]}” on {env}"
               f" - {rc.get('why', 'the earliest anomaly in the incident')}.")
        if len(d["spread_path"]) > 1:
            ans += f" It spread {' → '.join(d['spread_path'])}."
        steps = [s for s in d["steps_so_far"] if s["kind"] in ("early warning", "first error", "spread", "stalled step", "peak")][:4]
        if steps:
            ans += " Key steps: " + "; ".join(f"{s['ts'][11:19]} " + (s['text'][:70] if s['text'].lower().startswith(s['kind']) else f"{s['kind']}: {s['text'][:70]}") for s in steps) + "."
        ev = [{"source": f"incidents.json · {d['id']}", "fact": f"{d['n_alerts']} alert(s), {d['lines']:,} lines, root cause on {d.get('where')}"}]
        return Answer(q, ans, ev, ["explain_incident"])

    def _a_recommend(self, q, inc_id, t) -> Answer:
        r = self.recommend(inc_id, t)
        if not r.get("found"):
            s = self.system_status(t)
            ev = []
            ans = (r["note"].capitalize() + ". " + self._risk_sentence(s["risk_next_2h"], ev)
                   + " Nothing needs fixing now; keep watching the risk level.")
            return Answer(q, ans, ev, ["recommend", "system_status"])
        ans = (f"For incident {r['incident']} ({r['title'].lower()}, {r['status']}): **{r['next_best_action']}** "
               f"Full plan - check: {r['steps'][0]['text']} Prevent: {r['steps'][2]['text']} "
               f"Confidence: {r['confidence']['level']} ({r['confidence']['why'][0]}). Impact: {r['impact']}. "
               f"Expected recovery: {r['recovery_update'] or r['expected_recovery']}.")
        ev = [{"source": f"actions.json · {r['incident']}", "fact": f"playbook '{r['title']}', confidence {r['confidence']['level']}"},
              {"source": f"incidents.json · {r['incident']}", "fact": f"where: {r['where']}"}]
        return Answer(q, ans, ev, ["recommend"])

    def _a_recovery(self, q, inc_id, t) -> Answer:
        r = self.recommend(inc_id, t)
        if not r.get("found"):
            return Answer(q, r["note"].capitalize() + ", so there is nothing to recover from.", [], ["recommend"])
        d = self.explain_incident(r["incident"], t)
        if r["status"] == "recovered":
            ans = f"Incident {r['incident']} has already recovered after {_mins(d['duration_min'])}."
        else:
            ans = (f"Incident {r['incident']} has been running {_mins(d['duration_min'])}. Expected recovery: "
                   f"{r['recovery_update'] or r['expected_recovery']}. Nothing known at the start predicts the length "
                   "better than past incidents, so this estimate is updated as the incident goes on.")
        ans += f" Fastest way to shorten it: {r['next_best_action']}"
        ev = [{"source": f"actions.json · {r['incident']}", "fact": r["expected_recovery"]}]
        return Answer(q, ans, ev, ["recommend", "explain_incident"])

    def _a_risk(self, q, t) -> Answer:
        ev: list = []
        r = self.current_risk(t)
        ans = f"As of {_ts(t)}: " + self._risk_sentence(r, ev, t)
        tools = ["current_risk"]
        if self.k == "bgl":
            top = self.top_risks(3, t)
            tools.append("top_risks")
            if top["top"]:
                ans += (f" In the last 24 h, {top['count_high']} windows were rated High; the riskiest was {top['top'][0]['time']} "
                        f"({', '.join(top['top'][0]['reasons'][:2])}).")
            ans += (" Note: on unseen BGL data this forecast gives a modest gain - High-risk windows are followed by an incident "
                    f"{self.pred_rep['bands']['High']['lift']}× more often than average.")
        else:
            ans += f" Risk is known a median {self.pred_rep['median_lead_s']:.0f} s before a slow VM finishes starting."
        return Answer(q, ans, ev, tools)

    def _a_affected(self, q, t) -> Answer:
        m = self.most_affected(t, 24 if self.k == "bgl" else 3)
        if not m["incidents"]:
            return Answer(q, f"No incidents in the {m['window']}.", [], ["most_affected"])
        g = "racks" if self.k == "bgl" else "components"
        e = "nodes" if self.k == "bgl" else "VMs / requests"
        fmt = lambda xs: ", ".join(f"{n} ({c})" for n, c in xs[:3]) or "none"
        ans = (f"In the {m['window']} there were {m['incidents']} incidents. Most affected services: {fmt(m['services'])}; "
               f"{g}: {fmt(m['groups'])}; {e}: {fmt(m['entities'])}. Numbers are incident counts.")
        return Answer(q, ans, [{"source": "incidents.json", "fact": f"{m['incidents']} incidents in window"}], ["most_affected"])

    def _a_search(self, q, text, t) -> Answer:
        r = self.search_logs(text, t, hours=6 if self.k == "bgl" else 1)
        if not r["matches"]:
            return Answer(q, f"No log lines containing “{text}” between {r['from']} and {r['to']}.",
                          [{"source": "events.parquet", "fact": f"0 matching lines, {r['from']} to {r['to']}"}], ["search_logs"])
        lines = "; ".join(f"{x['ts'][11:19]} {x['level']} {x['message'][:80]}" for x in r["lines"][:3])
        ans = f"{r['matches']:,} lines contain “{text}” between {r['from']} and {r['to']}. Most severe first: {lines}."
        return Answer(q, ans, [{"source": "events.parquet", "fact": f"{r['matches']} matching lines"}], ["search_logs"])

    # ---- engine 2: Claude (optional) ------------------------------------------------------------
    @staticmethod
    def claude_available() -> bool:
        if os.environ.get("LOGPULSE_ENGINE", "").lower() == "rules":
            return False
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                    or os.environ.get("LOGPULSE_ENGINE", "").lower() == "claude")

    TOOL_SPECS = [
        {"name": "system_status", "description": "What is happening at the current moment: anomaly score vs alert line, "
         "incident in progress (timeline so far, root cause), and the risk of a new incident.",
         "input_schema": {"type": "object", "properties": {}}},
        {"name": "current_risk", "description": "Prediction Agent risk for the next 2 hours (BGL) or riskiest VMs so far "
         "(OpenStack), with the reasons.", "input_schema": {"type": "object", "properties": {}}},
        {"name": "explain_metric", "description": "Whether a metric (e.g. latency, errors, memory, disk, volume, cpu) is above "
         "normal now, since when, and which incident it coincides with. Says clearly if the metric is not in the data.",
         "input_schema": {"type": "object", "properties": {"metric": {"type": "string"}}, "required": ["metric"]}},
        {"name": "explain_incident", "description": "Timeline, root cause and context of an incident. Omit incident_id for the "
         "incident in progress (or the latest one).",
         "input_schema": {"type": "object", "properties": {"incident_id": {"type": "string", "description": "e.g. I0153"}}}},
        {"name": "recommend", "description": "Next best action, check/fix/prevent steps, confidence, impact and expected "
         "recovery time for an incident. Omit incident_id for the incident in progress (or the latest one).",
         "input_schema": {"type": "object", "properties": {"incident_id": {"type": "string"}}}},
        {"name": "top_risks", "description": "Riskiest moments in the last 24 h (BGL) or riskiest VMs (OpenStack).",
         "input_schema": {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 10}}}},
        {"name": "search_logs", "description": "Log lines containing a text in the hours before now (personal data masked).",
         "input_schema": {"type": "object", "properties": {"text": {"type": "string"}, "hours": {"type": "number"}},
                          "required": ["text"]}},
        {"name": "most_affected", "description": "Services, racks/components and nodes/VMs that appear most in recent incidents.",
         "input_schema": {"type": "object", "properties": {"hours": {"type": "number"}}}},
    ]

    def ask_claude(self, q: str, at=None, history: list | None = None) -> Answer:
        import anthropic

        t = self.now(at)
        system = (f"You are the LogPulse Advisor for the {self.ds.title}. The current moment is {_ts(t)}: everything after it "
                  "is unknown. Answer the operator's question using only facts returned by the tools; call a tool before "
                  "stating any number, and cite incident IDs (e.g. I0153) and the numbers you used. If the data does not contain "
                  "what was asked (for example CPU), say so plainly and explain the closest real signal. Be brief: at most "
                  "120 words, plain English, the most useful action first when asked what to do.")
        msgs = list(history or []) + [{"role": "user", "content": q}]
        client = anthropic.Anthropic()
        ev, used = [], []
        for _ in range(6):
            resp = client.beta.messages.create(
                model=MODEL, max_tokens=16000, system=system, tools=self.TOOL_SPECS, messages=msgs,
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            if resp.stop_reason == "refusal":
                raise RuntimeError("model declined")
            if resp.stop_reason != "tool_use":
                text = "".join(b.text for b in resp.content if b.type == "text").strip()
                return Answer(q, text, ev, used, engine="claude")
            msgs.append({"role": "assistant", "content": resp.content})
            results = []
            for b in resp.content:
                if b.type != "tool_use":
                    continue
                try:
                    out = self.call(b.name, dict(b.input), t)
                    used.append(b.name)
                    ev.append({"source": f"tool · {b.name}", "fact": json.dumps(b.input) if b.input else "(no arguments)"})
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(out, default=str)[:12000]})
                except Exception as e:  # report the failure to the model instead of dropping the call
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": f"Error: {e}", "is_error": True})
            msgs.append({"role": "user", "content": results})
        raise RuntimeError("too many tool rounds")

    def ask(self, q: str, at=None, engine: str = "auto", history: list | None = None) -> Answer:
        if engine == "claude" or (engine == "auto" and self.claude_available()):
            try:
                return self.ask_claude(q, at, history)
            except Exception as e:
                a = self.ask_rules(q, at)
                a.note = f"Claude unavailable ({type(e).__name__}); answered by the rules engine."
                return a
        return self.ask_rules(q, at)

    # ---- evaluation ------------------------------------------------------------------------
    def demo_moment(self) -> pd.Timestamp:
        """A moment in the unseen period inside a severe incident that had a High risk warning before it."""
        acts = [a for a in self.actions.values() if a["split"] == "test"]
        if self.pred_rep.get("mode") == "chronological":
            t0 = pd.Timestamp(self.pred_rep["test"]["from"])
            acts = [a for a in acts if pd.Timestamp(a["start"]) >= t0 + pd.Timedelta("2h")]
        # Prefer an incident the Prediction Agent warned about (High), then the most severe and most confidently
        # handled one. Chosen without labels, so the demo is not picked by whether the playbook was right.
        sev = {"high": 0, "medium": 1, "low": 2}
        conf = {"High": 0, "Medium": 1, "Low": 2}
        a = min(acts, key=lambda a: ((a.get("risk_before") or {}).get("band") != "High", sev[a["severity"]],
                                     conf.get(a["confidence"]["level"], 3), a["start"]))
        inc = self.inc_by_id[a["incident"]]
        t = pd.Timestamp(inc["start"]) + min(pd.Timedelta(minutes=10), (pd.Timestamp(inc["end"]) - pd.Timestamp(inc["start"])) / 2)
        return t.floor("s")

    QUESTIONS = [
        ("What is happening right now?", ["system_status"]),
        ("Why is CPU high?", ["explain_metric"]),
        ("What should I do?", ["recommend"]),
        ("Why is this happening?", ["explain_incident"]),
        ("Why are errors high?", ["explain_metric"]),
        ("Is latency normal?", ["explain_metric"]),
        ("Is memory high?", ["explain_metric"]),
        ("What is the risk of an incident in the next 2 hours?", ["current_risk"]),
        ("Which components are most affected?", ["most_affected"]),
        ("When did this incident start?", ["explain_incident"]),
        ("Show log lines containing 'error'", ["search_logs"]),
        ("How long until it recovers?", ["recommend"]),
    ]

    def evaluate(self, engine: str = "rules") -> dict:
        t = self.demo_moment()
        rows = []
        for q, expect in self.QUESTIONS:
            t0 = time.perf_counter()
            a = self.ask(q, t, engine=engine)
            tool_out = json.dumps([self.call(n, {}, t) if n not in ("explain_metric", "search_logs") else {}
                                   for n in set(a.tools)], default=str)
            nums = [n for n in re.findall(r"\d[\d,]*\.?\d*", a.answer) if len(n.replace(",", "")) >= 2]
            rows.append({"question": q, "engine": a.engine, "tools": a.tools, "expected_tool": expect[0],
                         "routed_ok": expect[0] in a.tools, "has_evidence": bool(a.evidence),
                         "honest_missing_data": ("no cpu" in a.answer.lower() or "no CPU" in a.answer) if "CPU" in q else None,
                         "numbers_in_answer": len(nums), "seconds": round(time.perf_counter() - t0, 2),
                         "answer": a.answer})
        ok = sum(r["routed_ok"] for r in rows)
        rep = {"agent": self.name, "dataset": self.k, "engine": engine, "moment": _ts(t), "questions": len(rows),
               "routed_to_expected_tool": ok, "with_evidence": sum(r["has_evidence"] for r in rows),
               "cpu_question_honest": next(r["honest_missing_data"] for r in rows if "CPU" in r["question"]),
               "max_seconds": max(r["seconds"] for r in rows), "answers": rows}
        processed("advisor_eval.json", self.k).write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return rep


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bgl", "openstack"], default="bgl")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--ask", help="a question")
    ap.add_argument("--at", help="answer as of this time (default: the demo moment)")
    ap.add_argument("--engine", choices=["auto", "rules", "claude"], default="auto")
    ap.add_argument("--eval", action="store_true", help="run the scripted questions")
    a = ap.parse_args()
    for key in (["bgl", "openstack"] if a.all else [a.dataset]):
        adv = AdvisorAgent(key)
        print(f"\n{adv.name} - {adv.ds.title}")
        if a.ask:
            ans = adv.ask(a.ask, a.at or adv.demo_moment(), engine=a.engine)
            print(f"[{ans.engine}] {ans.answer}\n  evidence: {ans.evidence}\n  {ans.note}")
        if a.eval or not a.ask:
            r = adv.evaluate()
            print(f"  moment {r['moment']}: {r['routed_to_expected_tool']}/{r['questions']} routed to the expected tool, "
                  f"{r['with_evidence']}/{r['questions']} with evidence, CPU answered honestly: {r['cpu_question_honest']}, "
                  f"slowest {r['max_seconds']} s")
