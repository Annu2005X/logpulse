"""Day 1 summary and Day 2 hand-off (step 5: summarize and share insights).

Writes day1_summary.json (for the dashboard and the Day 2 agents) and day1_summary.md
(a shareable report) into data/processed/<dataset>/.
"""
from __future__ import annotations

import json
from collections import Counter

import pandas as pd

from .config import DATASETS, processed

SEV_RANK = {"high": 0, "medium": 1, "low": 2}


def _load(key: str, name: str):
    p = processed(name, key)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def signature(e: dict) -> str:
    """What makes an episode distinct: its leading unusual error, new pattern or mix shift."""
    if e.get("unusual_errors"):
        return e["unusual_errors"][0]["template_id"]
    if e.get("spikes"):         # same order as the explanation, so equal explanations group together
        sp = next((x for x in e["spikes"] if x["metric"] != "volume"), e["spikes"][0])
        return "spike:" + sp["metric"] + (":down" if sp["observed"] < sp["baseline"] else ":up")
    for field in ("novel_templates", "mix"):
        if e.get(field):
            return e[field][0]["template_id"]
    return e["id"]


def _rows(key: str, name: str) -> int | None:
    p = processed(name, key)
    if not p.exists():
        return None
    import pyarrow.parquet as pq
    return pq.ParquetFile(p).metadata.num_rows


def affected_components(episodes: list[dict], k: int = 5) -> dict:
    """Which services / groups / entities show up most across medium and high episodes."""
    out = {}
    for field in ("top_services", "top_groups", "top_entities"):
        eps, lines = Counter(), Counter()
        for e in episodes:
            for item in e.get(field, [])[:3]:
                eps[item["name"]] += 1
                lines[item["name"]] += item["lines"]
        out[field.replace("top_", "")] = [{"name": n, "episodes": c, "lines": lines[n]} for n, c in eps.most_common(k)]
    return out


def build(key: str) -> dict:
    ds = DATASETS[key]
    profile, m1 = _load(key, "profile.json"), _load(key, "insights_m1.json")
    rep, episodes = _load(key, "m2_report.json"), _load(key, "anomalies.json") or []
    chrono = rep.get("mode") == "chronological"
    scope = [e for e in episodes if e["split"] == "test"] if chrono else episodes
    serious = [e for e in scope if e["severity"] in ("high", "medium")]
    # one row per distinct cause: a recurring error should not fill the whole list
    groups: dict[str, list[dict]] = {}
    for e in sorted(serious, key=lambda e: (SEV_RANK[e["severity"]], -e["peak_score"])):
        groups.setdefault(signature(e), []).append(e)
    top = []
    for sig, members in list(groups.items())[:8]:
        lead = dict(members[0])
        lead["similar"] = len(members) - 1
        top.append(lead)

    flagged_instances = []
    p = processed("instances.parquet", key)
    if p.exists():
        inst = pd.read_parquet(p)
        f = inst[inst["flag"] & ~inst["reference"]].sort_values("score", ascending=False)
        flagged_instances = [{"entity": r.entity, "score": round(float(r.score), 1),
                              "lifecycle_s": round(float(r.lifecycle_s), 1),
                              "evidence": json.loads(r.evidence)[:2]} for r in f.itertuples()]

    ev = rep.get("evaluation", {})
    summary = {
        "dataset": key, "title": ds.title, "entity_name": ds.entity_name, "group_name": ds.group_name,
        "period": {"start": profile.get("time_start"), "end": profile.get("time_end"), "days": profile.get("days")},
        "headline": {
            "lines": profile.get("lines"), "templates": profile.get("n_templates"),
            "services": len([s for s in profile.get("services", []) if s["name"] != "UNKNOWN"]),
            "episodes_in_scope": len(scope), "serious_episodes": len(serious),
            "scope": "held-out time" if chrono else "all runs",
        },
        "findings_exploration": m1.get("findings", []),
        "findings_detection": rep.get("findings", []),
        "top_anomalies": [{k: e[k] for k in ("id", "start", "end", "severity", "peak_score", "detectors", "summary",
                                             "top_services", "top_groups", "top_entities", "similar")} for e in top],
        "affected": affected_components(serious),
        "flagged_instances": flagged_instances,
        "leading_indicators": [p for p in rep.get("precursors", []) if (p.get("test_lift") or 0) >= 1.5],
        "evaluation": {"window_level": ev.get("window_level", {}).get("LogPulse ensemble"),
                       "severity_baseline": ev.get("window_level", {}).get("Severity: any error or fatal line"),
                       "incident_level": ev.get("incident_level"), "instances": rep.get("instances")},
        "handoff": [
            {"artefact": "anomalies.json", "rows": len(episodes), "consumer": "Correlation agent",
             "use": "Episodes with time, scope and evidence: link anomalies across services, racks and nodes into one incident timeline"},
            {"artefact": "window_scores.parquet", "rows": _rows(key, "window_scores.parquet"), "consumer": "Prediction agent",
             "use": "Per-window detector scores (spike, novelty, mix, unusual error) as features for predicting incidents ahead"},
            {"artefact": "m2_report.json · precursors", "rows": len(rep.get("precursors", [])), "consumer": "Prediction agent",
             "use": "Leading-indicator templates with measured lift and lead time"},
            {"artefact": "metrics.parquet", "rows": _rows(key, "metrics.parquet"), "consumer": "Prediction agent",
             "use": "Per-service baselines (volume, errors, latency, resource usage, categories)"},
            {"artefact": "anomalies.json · evidence", "rows": len(serious), "consumer": "Recommendation agent",
             "use": "Categories and affected components per episode: map to playbooks and similar past incidents"},
        ] + ([{"artefact": "instances.parquet", "rows": len(flagged_instances), "consumer": "Correlation and Recommendation agents",
               "use": f"Flagged {ds.entity_name}s with lifecycle evidence (slow step, slow operation)"}] if flagged_instances else []),
    }
    return summary


def to_markdown(s: dict) -> str:
    L = [f"# LogPulse · Day 1 summary · {s['title']}", "",
         f"Period {str(s['period']['start'])[:16]} → {str(s['period']['end'])[:16]} ({s['period']['days']} days). "
         f"{s['headline']['lines']:,} lines, {s['headline']['templates']} templates, {s['headline']['services']} services. "
         f"{s['headline']['episodes_in_scope']} anomaly episodes on {s['headline']['scope']}, "
         f"{s['headline']['serious_episodes']} of them medium or high.", "",
         "## What exploration found", *[f"- {f}" for f in s["findings_exploration"]], "",
         "## What detection found", *[f"- {f}" for f in s["findings_detection"]], ""]
    if s["top_anomalies"]:
        L += ["## Top anomalies", "", "| ID | Start | Severity | Explanation |", "|---|---|---|---|"]
        L += [f"| {a['id']} | {str(a['start'])[:16]} | {a['severity']} | {a['summary'].replace('|', '/')}"
              + (f" _(+{a['similar']} similar episodes)_" if a.get("similar") else "") + " |" for a in s["top_anomalies"]]
        L.append("")
    if s["flagged_instances"]:
        L += [f"## Flagged {s['entity_name']}s", ""]
        for i in s["flagged_instances"]:
            ev = "; ".join(f"{e['signal']} {e['observed']} vs {e['typical']}" for e in i["evidence"])
            L.append(f"- `{i['entity']}` · score {i['score']} · {ev}")
        L.append("")
    a = s["affected"]
    L += ["## Most affected components (medium and high episodes)", ""]
    for label, key in (("Services", "services"), (s["group_name"].capitalize() + "s", "groups"),
                       (s["entity_name"].capitalize() + "s", "entities")):
        if a.get(key):
            L.append(f"- **{label}:** " + ", ".join(f"{x['name']} ({x['episodes']} episodes)" for x in a[key]))
    L.append("")
    if s["leading_indicators"]:
        L += ["## Early-warning signals (held-out lift ≥ 1.5×)", "", "| Pattern | Held-out lift | Median lead |", "|---|---|---|"]
        L += [f"| {p['pattern'][:90].replace('|', '/')} | {p['test_lift']}× | {p['median_lead_min']:.0f} min |" for p in s["leading_indicators"]]
        L.append("")
    L += ["## Hand-off to Day 2", "", "| Artefact | Consumer | Use |", "|---|---|---|"]
    L += [f"| {h['artefact']} | {h['consumer']} | {h['use']} |" for h in s["handoff"]]
    L += ["", "_Ground-truth labels were used only to evaluate; detectors never see them._", ""]
    return "\n".join(L)


def write(key: str) -> dict:
    s = build(key)
    processed("day1_summary.json", key).write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
    processed("day1_summary.md", key).write_text(to_markdown(s), encoding="utf-8")
    return s


if __name__ == "__main__":
    for k in ("bgl", "openstack"):
        write(k)
        print("wrote", processed("day1_summary.md", k))
