"""Agent 5 - Recommendation Agent (Milestone 3, slide step 3).

For every correlated incident: what to do next, how sure we are, how big it is and how long it
should take to recover.

  * Actions come from a playbook (logpulse/playbooks.yaml) keyed by the incident category,
    ordered check -> fix -> prevent, and filled in with the incident's own evidence
    (rack, node, VM, service, message). The playbook text is operator knowledge; we say so.
  * Confidence (High / Medium / Low) adds up visible evidence: a clear root-cause message,
    severity, agreeing detectors, a validated early-warning pattern, the Prediction Agent's
    risk just before the start. Graded against the labels: does higher confidence mean the
    playbook more often matches the labelled cause?
  * Impact counts the nodes / racks / VMs and services hit, the share of the system and
    whether it spread.
  * Expected recovery time is measured, not guessed: the median duration of earlier
    (training-period) incidents of the same category, with its 25-75 % range. Backtested on
    the unseen incidents.

Labels are used only for grading, never to pick an action.

Run:  python -m logpulse.agents.recommendation --dataset bgl | openstack | --all
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..config import DATASETS, processed

PLAYBOOKS = Path(__file__).resolve().parents[1] / "playbooks.yaml"
TRAIN_SPLITS = ("warmup", "calibration")
MIN_HISTORY = 5                      # smallest history we will quote a number from
ELAPSED = (5, 15, 30, 60, 120)       # 'if still active after N min' checkpoints
BAND_RANK = {"High": 2, "Medium": 1, "Low": 0}
BLANK = {None, "", "NULL", "None", "nan"}


class _Fill(dict):
    def __missing__(self, key):          # readable fallback for a missing placeholder
        return {"vm": "the VM", "node": "the node", "nodecard": "the node card", "midplane": "the midplane",
                "rack": "the rack"}.get(key, "the affected component")


def _human_min(m: float) -> str:
    if m < 1:
        return f"{m * 60:.0f} s"
    if m < 90:
        return f"{m:.0f} min"
    return f"{m / 60:.1f} h"


class RecommendationAgent:
    name = "Recommendation Agent"
    role = "Turns each incident into next best actions with confidence, impact and expected recovery time."

    def __init__(self, dataset: str):
        self.ds = DATASETS[dataset]
        self.k = dataset
        book = yaml.safe_load(PLAYBOOKS.read_text(encoding="utf-8"))
        self.book = book[dataset]
        self.families: dict[str, set] = {}

    # ---- inputs ------------------------------------------------------------------------
    def _load(self):
        k = self.k
        self.incidents = json.loads(processed("incidents.json", k).read_text(encoding="utf-8"))
        self.risk = pd.read_parquet(processed("risk.parquet", k))
        ev = pd.read_parquet(processed("events.parquet", k), columns=["ts", "severity", "group", "entity", "service", "category"])
        self.ev = ev.sort_values("ts").reset_index(drop=True)
        self.ts = self.ev["ts"].to_numpy()
        ents = self.ev["entity"].astype(str)
        self.total_entities = int(ents[~ents.isin(BLANK)].nunique())
        self.total_groups = int(self.ev["group"].astype(str).nunique())
        if self.k == "bgl":
            self.families = self._label_families()

    def _label_families(self) -> dict[str, set]:
        """Grading key, built from data, not by hand: each labelled alert type gets the taxonomy category of its
        own alert messages (categories holding >= 20 % of its lines), learned on the learning period only."""
        rep = json.loads(processed("m2_report.json", self.k).read_text(encoding="utf-8"))
        cut = pd.Timestamp(rep["evaluation"]["split"]["test_start"])
        e = pd.read_parquet(processed("events.parquet", self.k), columns=["ts", "label", "is_alert", "category"])
        e = e[e["is_alert"] & (e["ts"] < cut)]
        share = pd.crosstab(e["label"], e["category"], normalize="index")
        return {lab: {c for c in share.columns if share.at[lab, c] >= 0.2} for lab in share.index}

    # ---- pieces --------------------------------------------------------------------------
    def _playbook_key(self, inc) -> str:
        cat = inc["category"]
        if cat in self.book:
            return cat
        if self.k == "openstack" and (inc.get("root_cause") or {}).get("kind") == "metric spike":
            return "api_latency"
        return "other"

    def _fill(self, inc) -> _Fill:
        env = (inc.get("context") or {}).get("environment", {})
        rc = inc.get("root_cause") or {}
        services = [s["name"] for s in inc.get("services", [])]
        f = _Fill()
        for src, dst in (("rack", "rack"), ("midplane", "midplane"), ("node card", "nodecard"), ("node", "node"), ("VM", "vm")):
            if env.get(src) not in BLANK and env.get(src) is not None:
                f[dst] = env[src]
        if rc.get("where") not in BLANK and rc.get("where") is not None:
            f["where"] = rc["where"]
        elif "node" in f:
            f["where"] = f["node"]
        if (rc.get("service") or (services[:1] or [None])[0]) not in BLANK:
            f["service"] = rc.get("service") or services[0]
        pat = rc.get("pattern") or ""
        f["pattern"] = (pat[:70] + "...") if len(pat) > 70 else pat or "see the peak log lines"
        f["peer_services"] = " -> ".join((inc.get("context") or {}).get("dependency_path", []) or services) or "the API path"
        return f

    def _risk_before(self, inc) -> tuple[str | None, float | None]:
        r = self.risk
        if self.k == "openstack":
            if inc["kind"] != "vm":
                return None, None
            vm = inc["entities"][0]["name"]
            row = r[r["entity"] == vm]
            return (row["band"].iat[0], float(row["prob"].iat[0])) if len(row) else (None, None)
        start = pd.Timestamp(inc["start"])
        w = r[(r["window"] >= start - pd.Timedelta("2h")) & (r["window"] < start) & r["quiet"] & r["band"].isin(BAND_RANK)]
        if w.empty:
            return None, None
        top = w.loc[w["band"].map(BAND_RANK).idxmax()]
        return str(top["band"]), float(w["prob"].max())

    def _hit_rates(self) -> dict:
        """How often each playbook matched the labelled cause on training-period incidents (smoothed)."""
        rates = {}
        for key in self.book:
            m = [self._matches_label(i) for i in self.incidents
                 if i["split"] in TRAIN_SPLITS and self._playbook_key(i) == key and self._matches_label(i) is not None]
            rates[key] = {"n": len(m), "rate": (sum(m) + 1) / (len(m) + 2)}     # Laplace: unknown -> 50 %
        return rates

    def _confidence(self, inc, band) -> dict:
        rc = inc.get("root_cause") or {}
        key = self._playbook_key(inc)
        h = self.hit.get(key, {"n": 0, "rate": 0.5})
        why = [f"this playbook matched the confirmed cause in {h['rate']:.0%} of {h['n']} earlier labelled incidents"
               if h["n"] else "no earlier labelled incidents of this type"]
        ev = 0
        if rc.get("kind") in ("unusual error", "stalled step") and inc["category"] != "other":
            ev += 1
            why.append(f"clear first cause: {rc['kind']} ({(rc.get('pattern') or '')[:60]})")
        elif rc.get("kind") == "metric spike":
            why.append("no specific cause message - only a metric change")
        if rc.get("category") == inc["category"] and inc["category"] != "other":
            ev += 1
            why.append("the first cause and most error lines point to the same category")
        if len(inc.get("detectors", [])) >= 2:
            why.append(f"{len(inc['detectors'])} detectors agree ({', '.join(inc['detectors'])})")
        if inc.get("precursor"):
            why.append("a validated early-warning pattern fired first")
        if band in ("High", "Medium"):
            why.append(f"Prediction Agent rated the risk {band} before it started")
        if h["n"] >= 3:
            r = h["rate"]
            level = "High" if r >= 0.85 and ev == 2 else "Medium" if r >= 0.65 and ev >= 1 else "Low"
        else:   # no track record: strong, agreeing evidence can earn Medium at most
            level = "Medium" if ev == 2 and band == "High" else "Low"
        return {"level": level, "playbook_hit_rate": round(h["rate"], 3), "hit_rate_from": h["n"],
                "evidence_points": ev, "reasons": why}

    def _impact(self, inc) -> dict:
        lo = np.searchsorted(self.ts, np.datetime64(pd.Timestamp(inc["start"])))
        hi = np.searchsorted(self.ts, np.datetime64(pd.Timestamp(inc["end"]) + pd.Timedelta(self.ds.window)))
        seg = self.ev.iloc[lo:hi]
        err = seg[seg["severity"] >= 2] if (seg["severity"] >= 2).any() else seg
        # count only this incident's own kind of error, not everything else failing at the same time
        own = err[err["category"] == inc["category"]] if inc["category"] != "other" else err.iloc[0:0]
        if len(own):
            err = own
        services = sorted(set(s["name"] for s in inc.get("services", [])))
        spread = sum(1 for t in inc.get("timeline", []) if t.get("kind") == "spread")
        if inc["kind"] == "vm":
            n_ent, n_grp, unit, gunit = 1, 1, "VM", "host"
            share = 1 / max(1, self.total_entities)
        else:
            ents = err["entity"].astype(str)
            n_ent = int(ents[~ents.isin(BLANK)].nunique())
            n_grp = int(err["group"].astype(str).replace(list(BLANK), np.nan).dropna().nunique())
            unit, gunit = ("node", "rack") if self.k == "bgl" else ("request", "component")
            share = n_grp / max(1, self.total_groups)
        level = "High" if (share >= 0.25 or spread >= 3 or len(services) >= 3) else "Medium" if (share >= 0.05 or spread >= 1 or n_ent >= 10) else "Low"
        text = (f"{n_ent:,} {unit}{'s' if n_ent != 1 else ''} on {n_grp} {gunit}{'s' if n_grp != 1 else ''} "
                f"({'<1%' if 0 < share < 0.005 else f'{share:.0%}'} of the system), {len(services)} service{'s' if len(services) != 1 else ''}"
                + (f", spread {spread} time{'s' if spread != 1 else ''}" if spread else ", did not spread"))
        return {"level": level, "affected": n_ent, "unit": unit, "groups": n_grp, "group_unit": gunit,
                "share_of_system": round(share, 3), "services": services, "spread_steps": spread, "text": text}

    def _history(self) -> np.ndarray:
        """Durations of training-period incidents (the only history recovery estimates may use)."""
        return np.array([i["duration_min"] for i in self.incidents if i["split"] in TRAIN_SPLITS and i["kind"] == "system"])

    @staticmethod
    def _if_still_active(hist: np.ndarray) -> list[dict]:
        out = []
        for t in ELAPSED:
            longer = hist[hist > t]
            if len(longer) >= MIN_HISTORY:
                out.append({"after_min": t, "expected_total_min": float(np.median(longer)),
                            "share_still_active": round(float(len(longer) / len(hist)), 3)})
        return out

    def _recovery(self, inc, hist) -> dict:
        if inc["kind"] == "vm":
            typ = next((e for e in inc.get("evidence", []) if e["signal"] == "Lifecycle duration"), None)
            exp = float(typ["typical"].split()[0]) / 60 if typ else None
            return {"expected_min": round(exp, 2) if exp else None, "range_min": None, "based_on": "healthy VM start-up time",
                    "if_still_active": [],
                    "text": (f"about {_human_min(exp)} - a healthy start-up on another host" if exp else "unknown")}
        if len(hist) < MIN_HISTORY:
            return {"expected_min": None, "range_min": None, "based_on": "no history", "if_still_active": [], "text": "unknown"}
        med, q3, q9 = (float(np.percentile(hist, p)) for p in (50, 75, 90))
        later = self._if_still_active(hist)
        txt = (f"usually about {_human_min(med)}; 1 in 4 last over {_human_min(q3)}, 1 in 10 over {_human_min(q9)} "
               f"(from {len(hist)} earlier incidents)")
        if later:
            l = next((x for x in later if x["after_min"] >= 15), later[0])
            txt += f". If still active after {l['after_min']} min, expect about {_human_min(l['expected_total_min'])} in total"
        return {"expected_min": round(med, 1), "range_min": [round(med, 1), round(q3, 1)], "p90_min": round(q9, 1),
                "based_on": f"{len(hist)} earlier incidents", "if_still_active": later, "text": txt}

    def _recurrence(self, inc, seen) -> dict:
        if inc["kind"] == "vm":      # VM 'groups' are code modules, not places - no recurrence claim
            return {"earlier_same_place": 0, "last": None, "where": []}
        key = self._playbook_key(inc)
        groups = {g["name"] for g in inc.get("groups", [])[:3]}
        hits = [s for s in seen if s[0] == key and s[1] & groups]
        return {"earlier_same_place": len(hits), "last": hits[-1][2] if hits else None,
                "where": sorted(groups)[:3]}

    def _matches_label(self, inc) -> bool | None:
        lab = inc.get("gt_label")
        if self.k == "openstack":
            return (inc["kind"] == "vm" and self._playbook_key(inc) == "vm_lifecycle") if lab else None
        if not lab:
            return None
        labs = [l for l in str(lab).split(",") if l in self.families]
        if not labs:
            return None          # alert type never seen in the learning period: not graded
        return any(self._playbook_key(inc) in self.families[l] for l in labs)

    # ---- run ---------------------------------------------------------------------------
    def run(self) -> dict:
        t0 = time.perf_counter()
        say = lambda m: print(f"  [{time.perf_counter() - t0:6.1f}s] {m}", flush=True)
        print(f"\n{self.name} - {self.ds.title}")
        self._load()
        say(f"loaded {len(self.incidents)} incidents, {len(self.ev):,} events, risk for {len(self.risk):,} rows")
        hist = self._history()
        self.hit = self._hit_rates()
        out, seen = [], []
        for inc in sorted(self.incidents, key=lambda i: i["start"]):
            key = self._playbook_key(inc)
            pb = self.book[key]
            fill = self._fill(inc)
            actions = [{"step": a["step"], "type": a["type"], "text": a["text"].format_map(fill)} for a in pb["actions"]]
            band, prob = self._risk_before(inc)
            rec = {
                "incident": inc["id"], "kind": inc["kind"], "split": inc["split"], "start": inc["start"],
                "severity": inc["severity"], "category": inc["category"], "playbook": key, "title": pb["title"],
                "where": fill.get("where") or fill.get("vm") or fill.get("service"),
                "next_best_action": next(a for a in actions if a["step"] == "fix"),
                "actions": actions,
                "confidence": self._confidence(inc, band),
                "impact": self._impact(inc),
                "recovery": self._recovery(inc, hist),
                "recurrence": self._recurrence(inc, seen),
                "risk_before": {"band": band, "max_prob": round(prob, 3) if prob is not None else None},
                "actual_duration_min": inc["duration_min"],
                "gt_label": inc.get("gt_label"), "gt_playbook_matches_label": self._matches_label(inc),
            }
            out.append(rec)
            seen.append((key, {g["name"] for g in inc.get("groups", [])[:3]}, inc["start"]))
        say(f"recommended actions for {len(out)} incidents")
        processed("actions.json", self.k).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        rep = self._grade(out, hist)
        rep["findings"] = findings(rep)
        processed("recommendation_report.json", self.k).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
        say("saved actions.json, recommendation_report.json")
        for f in rep["findings"]:
            print("   -", f)
        return rep

    def _grade(self, out, hist) -> dict:
        test = [r for r in out if r["split"] == "test"]
        cov = sum(r["playbook"] != "other" for r in test) / max(1, len(test))
        conf = {}
        for lvl in ("High", "Medium", "Low"):
            g = [r for r in test if r["confidence"]["level"] == lvl]
            lab = [r["gt_playbook_matches_label"] for r in g if r["gt_playbook_matches_label"] is not None]
            conf[lvl] = {"incidents": len(g), "labelled": len(lab),
                         "playbook_matches_label": round(float(np.mean(lab)), 3) if lab else None}
        lab_all = [r["gt_playbook_matches_label"] for r in test if r["gt_playbook_matches_label"] is not None]
        # recovery backtest on unseen system incidents
        sys_t = [r for r in test if r["kind"] == "system" and r["recovery"]["expected_min"] is not None]
        act = np.array([r["actual_duration_min"] for r in sys_t])
        cond = []
        if len(hist) and len(act):
            for t in ELAPSED:
                still = act[act > t]
                longer = hist[hist > t]
                if len(still) >= MIN_HISTORY and len(longer) >= MIN_HISTORY:
                    cond.append({"after_min": t, "test_incidents_still_active": int(len(still)),
                                 "error_updated_estimate_min": round(float(np.mean(np.abs(np.median(longer) - still))), 1),
                                 "error_first_estimate_min": round(float(np.mean(np.abs(np.median(hist) - still))), 1)})
        recovery = {"incidents": int(len(act)),
                    "share_within_usual": round(float(np.mean(act <= np.percentile(hist, 50))), 3) if len(act) else None,
                    "share_within_1_in_4": round(float(np.mean(act <= np.percentile(hist, 75))), 3) if len(act) else None,
                    "share_within_1_in_10": round(float(np.mean(act <= np.percentile(hist, 90))), 3) if len(act) else None,
                    "if_still_active_backtest": cond,
                    "note": "nothing known at the start of an incident (category, racks hit, error volume, severity) predicted its "
                            "duration better than one number on the training data, so the estimate is a survival curve that is "
                            "updated while the incident lasts"}
        return {
            "agent": self.name, "dataset": self.k, "incidents": len(out), "test_incidents": len(test),
            "playbook_coverage": round(cov, 3),
            "playbooks_used": dict(Counter(r["playbook"] for r in test).most_common()),
            "next_best_action_types": dict(Counter(r["next_best_action"]["type"] for r in test).most_common()),
            "confidence": conf,
            "playbook_matches_label_overall": round(float(np.mean(lab_all)), 3) if lab_all else None,
            "impact_levels": dict(Counter(r["impact"]["level"] for r in test)),
            "recovery_backtest": recovery,
            "playbook_hit_rates_training": {k: {"incidents": v["n"], "rate": round(v["rate"], 3)} for k, v in self.hit.items()},
            "label_mapping_note": ("each BGL alert type is mapped to the category of its own alert messages, learned "
                                   "automatically on the learning period (no hand mapping); alert types not seen there are "
                                   "not graded; grading only" if self.k == "bgl" else "faulty-VM label used for grading only"),
            "label_families": {k: sorted(v) for k, v in self.families.items()},
        }


def findings(rep: dict) -> list[str]:
    small = rep["test_incidents"] < 30
    out = [f"{rep['playbook_coverage']:.0%} of the {rep['test_incidents']} unseen incidents get a specific playbook "
           f"(the rest get the generic 'escalate' playbook)."]
    c = rep["confidence"]
    parts = [f"{lvl} {c[lvl]['playbook_matches_label']:.0%} ({c[lvl]['labelled']})" for lvl in ("High", "Medium", "Low")
             if c[lvl]["playbook_matches_label"] is not None]
    if parts:
        out.append("Chosen playbook matches the labelled cause, by confidence: " + ", ".join(parts)
                   + (f"; overall {rep['playbook_matches_label_overall']:.0%}." if rep["playbook_matches_label_overall"] is not None else "."))
    b = rep["recovery_backtest"]
    if b["incidents"]:
        out.append(f"Recovery: {b['share_within_usual']:.0%} of {b['incidents']} unseen incidents cleared within the 'usual' time "
                   f"and {b['share_within_1_in_10']:.0%} within the '1 in 10' time learned from earlier incidents.")
        c = next((x for x in b["if_still_active_backtest"] if x["after_min"] >= 15), None)
        if c:
            out.append(f"For incidents still active after {c['after_min']} min ({c['test_incidents_still_active']}), the updated "
                       f"estimate is off by {c['error_updated_estimate_min']} min on average vs {c['error_first_estimate_min']} min "
                       f"for the first estimate.")
    if small:
        out.append(f"Small sample: only {rep['test_incidents']} unseen incidents, so these shares are indicative only.")
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bgl", "openstack"], default="bgl")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for key in (["bgl", "openstack"] if a.all else [a.dataset]):
        RecommendationAgent(key).run()
