"""Agent 3 - Correlation Agent (Milestone 3, slide step 1).

Input : anomaly episodes (anomalies.json), per-VM results (instances.parquet), events and
        early-warning patterns from the Log Analysis Agent.
Output: incidents.json - related anomalies grouped into one incident, each with
        context (service, environment, dependency path), a root-cause candidate and an
        ordered event timeline; correlation_report.json - how well the grouping works.

Grouping rule (fixed in advance, not tuned on test data):
  two episodes belong to the same incident when they are close in time
  (gap <= LINK_WINDOWS windows) AND share scope (rack / node / module / VM) or cause
  (same unusual error, same new pattern, same event category).
OpenStack VM incidents follow one VM across services through its request IDs.

Labels are only read to grade the grouping (fields prefixed gt_), never to form it.

Run:  python -m logpulse.agents.correlation --dataset bgl | openstack | --all
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import Counter

import numpy as np
import pandas as pd

from ..config import DATASETS, processed
from ..detect import config_for

LINK_WINDOWS = 12          # 60 min on BGL (5 min windows), 12 min on OpenStack (1 min windows)
MAX_TIMELINE = 24
SEV_RANK = {"low": 0, "medium": 1, "high": 2}
VERSION_NOTE = "not recorded in this dataset"
BLANK = {"-", "", "NULL", "NONE", "NAN", "UNKNOWN", "SYSTEM"}


def _where(x) -> str | None:
    s = str(x)
    return None if s.upper() in BLANK else s


# ---- helpers -------------------------------------------------------------------
def _names(items: list[dict], k: int = 3) -> set[str]:
    return {x["name"] for x in items[:k]}


def _signature(ep: dict) -> set[str]:
    sig = {f"T:{u['template_id']}" for u in ep.get("unusual_errors", [])[:3]}
    sig |= {f"T:{n['template_id']}" for n in ep.get("novel_templates", [])[:3] if n.get("new")}
    cats = [u["category"] for u in ep.get("unusual_errors", [])] + [n["category"] for n in ep.get("novel_templates", [])]
    sig |= {f"C:{c}" for c in cats if c not in ("other", None)}
    return sig


def _scope(ep: dict) -> set[str]:
    return {f"G:{g}" for g in _names(ep.get("top_groups", []))} | {f"E:{e}" for e in _names(ep.get("top_entities", []), 2)}


def _add_counts(acc: Counter, items: list[dict]):
    for x in items:
        acc[x["name"]] += x["lines"]


def group_episodes(eps: list[dict], window: str, require_shared: bool = True) -> list[list[int]]:
    """Greedy time-ordered linking. Returns lists of episode indices (each list = one incident)."""
    gap = pd.Timedelta(window) * LINK_WINDOWS
    open_inc: list[dict] = []
    groups: list[list[int]] = []
    for i, ep in enumerate(eps):
        start = pd.Timestamp(ep["start"])
        scope, sig = _scope(ep), _signature(ep)
        best, best_overlap = None, 0
        for inc in open_inc:
            if start - inc["end"] > gap:
                continue
            overlap = len(scope & inc["scope"]) * 2 + len(sig & inc["sig"])
            if not require_shared:
                overlap = max(overlap, 1)
            if overlap > best_overlap:
                best, best_overlap = inc, overlap
        if best is None:
            best = {"members": [], "scope": set(), "sig": set(), "end": pd.Timestamp(ep["end"])}
            open_inc.append(best)
            groups.append(best["members"])
        best["members"].append(i)
        best["scope"] |= scope
        best["sig"] |= sig
        best["end"] = max(best["end"], pd.Timestamp(ep["end"]))
        open_inc = [o for o in open_inc if start - o["end"] <= gap * 4]   # forget long-closed incidents
    return groups


# ---- agent ---------------------------------------------------------------------
class CorrelationAgent:
    name = "Correlation Agent"
    role = ("Groups related anomalies across services and time into incidents, adds context "
            "(where, which service, dependency path) and builds an ordered event timeline.")

    def __init__(self, dataset: str):
        self.ds = DATASETS[dataset]
        self.cfg = config_for(self.ds)
        self.k = dataset

    def _load(self):
        k = self.k
        self.eps = sorted(json.loads(processed("anomalies.json", k).read_text(encoding="utf-8")), key=lambda e: e["start"])
        self.report = json.loads(processed("m2_report.json", k).read_text(encoding="utf-8"))
        cols = ["ts", "service", "component", "level", "severity", "entity", "group", "template_id", "category",
                "message", "request_id", "file_idx", "is_alert", "label"]
        ev = pd.read_parquet(processed("events.parquet", k))
        keep = [c for c in cols + ["rack", "midplane", "nodecard"] if c in ev.columns]
        self.events = ev[keep].sort_values("ts", kind="stable").reset_index(drop=True)
        self.ts = self.events["ts"].to_numpy()
        self.tpl = pd.read_parquet(processed("templates.parquet", k)).set_index("template_id")
        p = processed("instances.parquet", k)
        self.inst = pd.read_parquet(p) if p.exists() else None
        self.precursors = {p["template_id"]: p for p in self.report.get("precursors", [])}

    def _slice(self, a: pd.Timestamp, b: pd.Timestamp) -> pd.DataFrame:
        lo, hi = np.searchsorted(self.ts, np.datetime64(a)), np.searchsorted(self.ts, np.datetime64(b))
        return self.events.iloc[lo:hi]

    # -- window-level incidents ---------------------------------------------------
    def _incident(self, n: int, members: list[dict]) -> dict:
        start = min(pd.Timestamp(e["start"]) for e in members)
        end = max(pd.Timestamp(e["end"]) for e in members)
        peak = max(members, key=lambda e: e["peak_score"])
        svc, grp, ent = Counter(), Counter(), Counter()
        for e in members:
            _add_counts(svc, e["top_services"]); _add_counts(grp, e["top_groups"]); _add_counts(ent, e["top_entities"])
        ev = self._slice(start, end)
        err = ev[ev["severity"] >= 2]

        # category: from the evidence first, then from error lines
        cats = Counter(u["category"] for e in members for u in e.get("unusual_errors", []))
        cats.update(n["category"] for e in members for n in e.get("novel_templates", []))
        cats.pop("other", None)
        if not cats and len(err):
            cats.update(err.loc[err["category"] != "other", "category"].value_counts().head(3).to_dict())
        category = cats.most_common(1)[0][0] if cats else "other"

        root = self._root_cause(members, ev)
        ctx = self._context(root, ev, err, svc)
        timeline, precursor = self._timeline(members, start, end, ev, err)
        gt_labels = ev.loc[ev["is_alert"], "label"].value_counts()
        inc = {
            "id": f"I{n:04d}", "kind": "system", "start": start, "end": end,
            "duration_min": round((end - start).total_seconds() / 60, 1),
            "split": members[-1]["split"], "severity": max((e["severity"] for e in members), key=SEV_RANK.get),
            "peak_score": peak["peak_score"], "n_episodes": len(members), "episodes": [e["id"] for e in members],
            "detectors": sorted({d for e in members for d in e["detectors"]}),
            "category": category, "lines": int(len(ev)), "error_lines": int(len(err)),
            "services": [{"name": k, "lines": v} for k, v in svc.most_common(4)],
            "groups": [{"name": k, "lines": v} for k, v in grp.most_common(5)],
            "entities": [{"name": k, "lines": v} for k, v in ent.most_common(5)],
            "root_cause": root, "context": ctx, "precursor": precursor, "timeline": timeline,
            # grading only
            "gt_overlap": any(e["gt_overlap"] for e in members),
            "gt_label": gt_labels.index[0] if len(gt_labels) else None,
        }
        inc["summary"] = self._summary(inc)
        return inc

    def _root_cause(self, members: list[dict], ev: pd.DataFrame) -> dict:
        first = members[0]
        where = (first["top_entities"][:1] or first["top_groups"][:1] or [{"name": None}])[0]["name"]
        if first.get("unusual_errors"):
            u = first["unusual_errors"][0]
            hit = ev[ev["template_id"] == u["template_id"]]
            r = hit.iloc[0] if len(hit) else None
            return {"episode": first["id"], "kind": "unusual error", "template_id": u["template_id"],
                    "pattern": u["pattern"], "category": u["category"],
                    "time": r["ts"] if r is not None else first["start"],
                    "where": (_where(r["entity"]) or where) if r is not None else where,
                    "service": str(r["service"]) if r is not None else None,
                    "why": "the earliest anomaly in this incident, and an error that is rare in normal times"}
        if first.get("novel_templates"):
            n = first["novel_templates"][0]
            return {"episode": first["id"], "kind": "new pattern", "template_id": n["template_id"],
                    "pattern": n["pattern"], "category": n["category"], "time": first["start"], "where": where,
                    "service": (first["top_services"][:1] or [{"name": None}])[0]["name"],
                    "why": "the earliest anomaly in this incident, and a message rarely or never seen before"}
        s = (first["spikes"] or [{}])[0]
        return {"episode": first["id"], "kind": "metric spike", "template_id": None,
                "pattern": s.get("label", "event mix change"), "category": None, "time": first["start"], "where": where,
                "service": (first["top_services"][:1] or [{"name": None}])[0]["name"],
                "why": "the earliest anomaly in this incident"}

    def _context(self, root: dict, ev: pd.DataFrame, err: pd.DataFrame, svc: Counter) -> dict:
        ent = root.get("where")
        row = ev[ev["entity"].astype(str) == str(ent)].head(1)
        env = {}
        if "rack" in ev.columns and len(row):
            r = row.iloc[0]
            env = {"rack": r.get("rack"), "midplane": r.get("midplane"), "node card": r.get("nodecard"), "node": ent}
            path = [f"rack {r.get('rack')}", f"midplane {r.get('midplane')}", f"node card {r.get('nodecard')}", f"node {ent}"]
        elif len(row):
            r = row.iloc[0]
            env = {"module": r.get("group"), "run": f"log file {int(r['file_idx'])}", "process": None}
            path = [str(r.get("service")), str(r.get("group"))]
        else:
            path = []
        env = {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)) for k, v in env.items()}
        # order in which services first reported errors = observed propagation
        order = err.drop_duplicates("service")["service"].astype(str).tolist() if len(err) else [n for n, _ in svc.most_common(3)]
        return {"service": (root.get("service") or (svc.most_common(1)[0][0] if svc else None)),
                "services_involved": [n for n, _ in svc.most_common(4)],
                "environment": env, "dependency_path": [p for p in path if "None" not in p],
                "propagation": order[:5], "version": VERSION_NOTE}

    def _timeline(self, members, start, end, ev, err) -> tuple[list[dict], dict | None]:
        H = pd.Timedelta(self.cfg.horizon)
        out, precursor = [], None
        before = self._slice(start - H, start)
        hits = before[before["template_id"].isin(self.precursors)].drop_duplicates("template_id")
        for r in hits.head(2).itertuples():
            p = self.precursors[r.template_id]
            lead = (start - r.ts).total_seconds() / 60
            held = (p.get("test_lift") or 0) >= 1.5
            out.append({"ts": r.ts, "kind": "early warning", "source": str(r.service),
                        "text": f"Warning pattern “{p['pattern'][:70]}” on {r.entity} ({lead:.0f} min before)"
                                + ("" if held else " · did not hold up on unseen data")})
            if precursor is None or held:
                precursor = {"template_id": r.template_id, "pattern": p["pattern"], "time": r.ts,
                             "lead_min": round(lead, 1), "held_up": held, "lift": p.get("test_lift")}
        for e in members:
            out.append({"ts": pd.Timestamp(e["start"]), "kind": "anomaly", "source": e["id"],
                        "severity": e["severity"], "text": e["summary"][:180]})
        seen_err = set()
        for e in members:
            for u in e.get("unusual_errors", [])[:2]:
                if u["template_id"] in seen_err:
                    continue
                seen_err.add(u["template_id"])
                hit = ev[ev["template_id"] == u["template_id"]].head(1)
                if len(hit):
                    r = hit.iloc[0]
                    on = _where(r["entity"]) or _where(r["group"]) or str(r["service"])
                    out.append({"ts": r["ts"], "kind": "first error", "source": str(r["service"]),
                                "text": f"First “{u['pattern'][:70]}” on {on}"})
        if len(err):
            by_group = err[~err["group"].astype(str).isin(["-", "", "SYSTEM", "UNKNOWN"])].drop_duplicates("group")
            for r in by_group.iloc[1:5].itertuples():
                out.append({"ts": r.ts, "kind": "spread", "source": str(r.service),
                            "text": f"Errors reach {self.ds.group_name} {r.group} ({r.entity})"})
        peak = max(members, key=lambda e: e["peak_score"])
        out.append({"ts": pd.Timestamp(peak["peak_window"]), "kind": "peak", "source": peak["id"],
                    "text": f"Peak: anomaly score {peak['peak_score']:.1f}"})
        out.append({"ts": end, "kind": "recovered", "source": "", "text": "Score back below the alert threshold"})
        out.sort(key=lambda x: x["ts"])
        return out[:MAX_TIMELINE], precursor

    def _summary(self, inc: dict) -> str:
        rc, ctx = inc["root_cause"], inc["context"]
        where = f" on {rc['where']}" if rc.get("where") else ""
        text = (f"{inc['n_episodes']} related anomal{'y' if inc['n_episodes'] == 1 else 'ies'} over "
                f"{inc['duration_min']:.0f} min, category {inc['category'].replace('_', ' ')}. "
                f"Started with {rc['kind']} “{str(rc['pattern'])[:70]}”{where}")
        if len(ctx["propagation"]) > 1:
            text += f", then spread to {', '.join(ctx['propagation'][1:3])}"
        text += "."
        if inc["precursor"]:
            p = inc["precursor"]
            text += f" A warning pattern appeared {p['lead_min']:.0f} min earlier."
        return text

    # -- OpenStack: follow each flagged VM across services ------------------------------
    def _vm_incidents(self, n0: int) -> list[dict]:
        if self.inst is None:
            return []
        ev = self.events
        rid_lines = ev.groupby("request_id")["entity"].agg(["size", "nunique"])
        specific = set(rid_lines[(rid_lines["size"] <= 300) & (rid_lines["nunique"] <= 2)].index) - {"-", ""}
        ref = ev[ev["file_idx"].isin(self.ds.extra["reference_files"])]
        ref = ref[ref["entity"].notna() & ~ref["entity"].isin(["-", ""])]
        ref = ref.assign(prev=ref.groupby("entity")["template_id"].shift(1), gap=ref.groupby("entity")["ts"].diff().dt.total_seconds())
        step_med = ref.groupby([ref["prev"].astype(str) + ">" + ref["template_id"].astype(str)])["gap"].median()

        out = []
        flagged = self.inst[self.inst["flag"] & ~self.inst["reference"]].sort_values("start")
        for j, r in enumerate(flagged.itertuples(), n0):
            vm = r.entity
            own = ev[ev["entity"] == vm]
            rids = set(own["request_id"].dropna()) & specific
            linked = ev[(ev["entity"] == vm) | ev["request_id"].isin(rids)].sort_values("ts")
            evid = json.loads(r.evidence) if isinstance(r.evidence, str) else []
            tl = []
            prev_t, prev_tpl = None, None
            for x in linked.itertuples():
                step = f"{prev_tpl}>{x.template_id}"
                gap = (x.ts - prev_t).total_seconds() if prev_t is not None else None
                typical = step_med.get(step)
                slow = gap is not None and typical is not None and gap > max(2 * typical, typical + 5)
                if x.template_id != prev_tpl or slow or x.service != "nova-compute":
                    text = self.tpl.at[x.template_id, "pattern"][:80] if x.template_id in self.tpl.index else str(x.message)[:80]
                    item = {"ts": x.ts, "kind": "stalled step" if slow else "step", "source": str(x.service), "text": text}
                    if slow:
                        item["text"] += f" · waited {gap:.1f} s (healthy VMs: {typical:.1f} s)"
                    tl.append(item)
                prev_t, prev_tpl = x.ts, x.template_id
            if pd.notna(r.first_warning):
                tl.append({"ts": pd.Timestamp(r.first_warning), "kind": "early warning", "source": "LogPulse",
                           "text": f"First warning, {r.lead_s:.0f} s before the start-up finished"})
            tl.sort(key=lambda x: x["ts"])
            if len(tl) > MAX_TIMELINE:   # keep API calls, stalls and warnings; thin out routine steps
                key = [t for t in tl if t["kind"] != "step" or t["source"] != "nova-compute"]
                rest = [t for t in tl if t not in key]
                tl = sorted(key + rest[: max(0, MAX_TIMELINE - len(key))], key=lambda x: x["ts"])
            services = linked["service"].astype(str).value_counts()
            order = linked.drop_duplicates("service")["service"].astype(str).tolist()
            stall = next((e for e in evid if e["signal"] == "Stalled lifecycle step"), evid[0] if evid else None)
            related = [e["id"] for e in self.eps
                       if pd.Timestamp(e["start"]) <= pd.Timestamp(r.end) and pd.Timestamp(e["end"]) >= pd.Timestamp(r.start)]
            inc = {
                "id": f"I{j:04d}", "kind": "vm", "start": pd.Timestamp(r.start), "end": pd.Timestamp(r.end),
                "duration_min": round(r.lifecycle_s / 60, 2), "split": "test",
                "severity": "high" if r.score >= 8 else "medium", "peak_score": round(float(r.score), 1),
                "n_episodes": len(related), "episodes": related, "detectors": ["per-VM lifecycle"],
                "category": "vm_lifecycle", "lines": int(len(linked)), "error_lines": int((linked["severity"] >= 2).sum()),
                "services": [{"name": k, "lines": int(v)} for k, v in services.items()],
                "groups": [{"name": g, "lines": int(c)} for g, c in linked["group"].astype(str).value_counts().head(4).items()],
                "entities": [{"name": vm, "lines": int(len(own))}],
                "root_cause": {"episode": None, "kind": "stalled step" if stall and stall["signal"] == "Stalled lifecycle step" else "slow operation",
                               "template_id": None, "pattern": (stall or {}).get("detail", "slow start-up"),
                               "category": "vm_lifecycle", "time": pd.Timestamp(r.first_warning) if pd.notna(r.first_warning) else pd.Timestamp(r.start),
                               "where": vm, "service": "nova-compute",
                               "why": (f"{stall['signal']}: {stall['observed']} vs {stall['typical']} on healthy VMs" if stall else "")},
                "context": {"service": "nova-compute", "services_involved": list(services.index),
                            "environment": {"VM": vm, "run": f"log file {int(r.file_idx)}",
                                            "request IDs": str(len(rids))},
                            "dependency_path": order, "propagation": order, "version": VERSION_NOTE},
                "precursor": None, "timeline": tl,
                "evidence": evid,
                "gt_overlap": bool(r.gt_faulty), "gt_label": "faulty VM" if r.gt_faulty else None,
            }
            inc["summary"] = (f"VM {vm[:8]} took {r.lifecycle_s:.0f} s to start. {inc['root_cause']['why']}. "
                              f"Followed across {', '.join(order)} through {len(rids)} request ID"
                              f"{'' if len(rids) == 1 else 's'}; no error lines were logged.")
            out.append(inc)
        return out

    # -- grading -----------------------------------------------------------------------
    def _episode_labels(self) -> list[str | None]:
        labs = []
        for e in self.eps:
            ev = self._slice(pd.Timestamp(e["start"]), pd.Timestamp(e["end"]))
            a = ev.loc[ev["is_alert"], "label"]
            labs.append(a.value_counts().index[0] if len(a) else None)
        return labs

    def _grade(self, groups: list[list[int]], labels: list, scope_idx: set[int]) -> dict:
        pairs_same = pairs = 0
        multi = 0
        for g in groups:
            g = [i for i in g if i in scope_idx]
            if len(g) > 1:
                multi += 1
            lab = [labels[i] for i in g if labels[i]]
            for a, b in itertools.combinations(lab, 2):
                pairs += 1
                pairs_same += a == b
        n_inc = sum(1 for g in groups if any(i in scope_idx for i in g))
        return {"incidents": n_inc, "multi_episode_incidents": multi,
                "same_cause_pairs": pairs, "same_cause_precision": round(pairs_same / pairs, 3) if pairs else None}

    # -- run ---------------------------------------------------------------------------
    def run(self) -> dict:
        t0 = time.perf_counter()
        say = lambda m: print(f"  [{time.perf_counter() - t0:6.1f}s] {m}", flush=True)
        print(f"\n{self.name} - {self.ds.title}")
        self._load()
        say(f"loaded {len(self.eps)} episodes, {len(self.events):,} events")

        groups = group_episodes(self.eps, self.ds.window)
        incidents = [self._incident(n, [self.eps[i] for i in g]) for n, g in enumerate(groups, 1)]
        say(f"grouped {len(self.eps)} episodes into {len(incidents)} incidents")
        vm = self._vm_incidents(len(incidents) + 1)
        if vm:
            say(f"followed {len(vm)} flagged VMs across services")
        incidents += vm

        # grading (labels read here only)
        labels = self._episode_labels()
        scope = {i for i, e in enumerate(self.eps) if e["split"] == "test"}
        time_only = group_episodes(self.eps, self.ds.window, require_shared=False)
        test_eps = len(scope)
        rep = {
            "agent": self.name, "dataset": self.k,
            "rule": {"link_gap": f"{LINK_WINDOWS} windows ({(pd.Timedelta(self.ds.window) * LINK_WINDOWS).total_seconds() / 60:.0f} min)",
                     "chosen_on": ("BGL learning period only: 12 windows (60 min) gave the highest same-cause precision "
                                   "among 30-240 min; the same 12-window rule is reused for OpenStack"),
                     "requires": "shared scope (group/entity) or shared cause (unusual error, new pattern, category)"},
            "episodes_in_scope": test_eps,
            "correlated": self._grade(groups, labels, scope),
            "time_only_baseline": self._grade(time_only, labels, scope),
            "vm_incidents": len(vm),
        }
        if vm:
            rep["vm_cross_service"] = {
                "faulty_followed": sum(1 for v in vm if v["gt_overlap"]),
                "services_linked": sorted({s for v in vm for s in v["context"]["services_involved"]}),
            }
        c = rep["correlated"]
        rep["compression"] = round(test_eps / c["incidents"], 2) if c["incidents"] else None
        # observed propagation between services (learned on calibration-period incidents only)
        trans = Counter()
        for inc in incidents:
            if inc["kind"] == "system" and inc["split"] == "calibration":
                p = inc["context"]["propagation"]
                trans.update(f"{a} → {b}" for a, b in zip(p, p[1:]))
        rep["propagation_hints"] = [{"path": k, "incidents": v} for k, v in trans.most_common(6)]
        rep["findings"] = self._findings(rep)

        processed("incidents.json", self.k).write_text(json.dumps(incidents, indent=1, default=str), encoding="utf-8")
        processed("correlation_report.json", self.k).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
        say("saved incidents.json, correlation_report.json")
        for f in rep["findings"]:
            print("   -", f)
        return rep

    def _findings(self, rep: dict) -> list[str]:
        c, b = rep["correlated"], rep["time_only_baseline"]
        out = [f"{rep['episodes_in_scope']} anomaly episodes became {c['incidents']} incidents "
               f"({rep['compression']}× fewer items to look at)." if c["incidents"] < rep["episodes_in_scope"] else
               f"The {rep['episodes_in_scope']} system-wide anomaly episodes are unrelated, so none were merged."]
        if c["same_cause_precision"] is not None and b["same_cause_precision"] is not None:
            out.append(f"Episodes merged into one incident share the same labelled cause "
                       f"{c['same_cause_precision']:.0%} of the time, vs {b['same_cause_precision']:.0%} when merging by time alone "
                       f"({c['same_cause_pairs']} vs {b['same_cause_pairs']} merged pairs).")
        if rep.get("vm_cross_service"):
            v = rep["vm_cross_service"]
            out.append(f"{rep['vm_incidents']} flagged VMs followed across {', '.join(v['services_linked'])} through their "
                       f"request IDs; {v['faulty_followed']} of them are the labelled faulty VMs.")
        if rep["propagation_hints"]:
            out.append("Most common propagation between services: "
                       + "; ".join(f"{h['path']} ({h['incidents']})" for h in rep["propagation_hints"][:3]) + ".")
        return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bgl", "openstack"], default="bgl")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for key in (["bgl", "openstack"] if a.all else [a.dataset]):
        CorrelationAgent(key).run()
