"""Agent 2 - Log Analysis Agent (Milestone 2).

Input : events / templates / metrics produced by the Ingest & Parse agent (Milestone 1).
Output: anomaly episodes with evidence, per-window scores, early-warning signals and an
        honest evaluation report - the contract the Correlation and Prediction agents build on.

Run:  python -m logpulse.agents.log_analysis --dataset bgl | openstack | --all
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from ..config import DATASETS, processed
from ..detect import DETECTOR_LABELS, build_episodes, config_for, detect
from ..early_warning import evaluate, incidents, precursors
from .. import summary
from ..instances import instance_analysis


class LogAnalysisAgent:
    name = "Log Analysis Agent"
    role = ("Learns each system's normal behaviour without labels, flags unusual patterns and error spikes, "
            "and backs every alert with evidence: which signal moved, by how much, where, and what preceded it.")

    def __init__(self, dataset: str):
        self.ds = DATASETS[dataset]
        self.cfg = config_for(self.ds)

    def _load(self):
        k = self.ds.key
        self.events = pd.read_parquet(processed("events.parquet", k))
        self.templates = pd.read_parquet(processed("templates.parquet", k))
        self.metrics = pd.read_parquet(processed("metrics.parquet", k))

    def run(self) -> dict:
        t0 = time.perf_counter()
        say = lambda msg: print(f"  [{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)
        print(f"\n{self.name} - {self.ds.title}  (mode: {self.cfg.mode})")
        self._load()
        say(f"loaded {len(self.events):,} events")

        det = detect(self.metrics, self.events, self.templates, self.ds, self.cfg)
        say(f"scored {len(det.scores):,} windows, threshold {det.threshold:.2f}, flagged {int(det.scores['flag'].sum()):,}")

        episodes = build_episodes(det, self.events, self.templates, self.cfg, self.ds.entity_name, self.ds.group_name)
        H = pd.Timedelta(self.cfg.horizon)
        inc = incidents(det.scores, self.cfg)
        starts = pd.Series([a for a, _ in inc])
        for ep in episodes:     # evaluation-only annotation: did a real incident follow?
            after = starts[(starts > ep["start"]) & (starts <= ep["end"] + H)]
            ep["gt_precedes_incident"] = bool(len(after)) and not ep["gt_overlap"]
            ep["gt_lead_min"] = round((after.iloc[0] - ep["start"]).total_seconds() / 60, 1) if len(after) else None
        say(f"built {len(episodes):,} anomaly episodes with evidence")

        report = {"agent": self.name, "dataset": self.ds.key, "mode": self.cfg.mode,
                  "config": {k: v for k, v in vars(self.cfg).items()},
                  "detectors": DETECTOR_LABELS, "episodes": len(episodes)}
        report["evaluation"] = evaluate(det, self.cfg)
        say("evaluated against held-out ground truth")
        if self.cfg.mode == "chronological":
            report["precursors"] = precursors(det, self.templates, self.cfg)
            say(f"mined {len(report['precursors'])} precursor templates (calibration) and re-tested them")
        inst = None
        if self.ds.extra.get("reference_files"):
            inst, report["instances"] = instance_analysis(self.events, self.templates, self.ds.extra["reference_files"])
            say(f"scored {len(inst):,} {self.ds.entity_name}s")
        report["findings"] = findings(report, episodes, self.ds)

        k = self.ds.key
        det.scores.to_parquet(processed("window_scores.parquet", k), index=False)
        processed("anomalies.json", k).write_text(json.dumps(episodes, indent=1, default=str))
        processed("m2_report.json", k).write_text(json.dumps(report, indent=2, default=str))
        if inst is not None:
            inst.assign(evidence=inst["evidence"].map(json.dumps)).to_parquet(processed("instances.parquet", k), index=False)
        say("saved window_scores.parquet, anomalies.json, m2_report.json")
        summary.write(k)
        say("wrote day1_summary.md / .json (findings, top anomalies, affected components, Day 2 hand-off)")
        for f in report["findings"]:
            print("   -", f)
        return report


def _pct(x) -> str:
    return f"{x:.0%}" if x is not None else "n/a"


def findings(report: dict, episodes: list[dict], ds) -> list[str]:
    out = []
    ev = report["evaluation"]
    wl, il = ev["window_level"], ev["incident_level"]
    ens = wl["LogPulse ensemble"]
    sev = next(v for k, v in wl.items() if k.startswith("Severity: any"))
    if report["mode"] == "chronological" and ev["split"]["test_alert_windows"]:
        out.append(f"On {ev['split']['test_days']:.0f} days of held-out time the ensemble flags {_pct(ens['flag_rate'])} of windows "
                   f"with precision {_pct(ens['precision'])} and recall {_pct(ens['recall'])} (F1 {ens['f1']:.2f}); "
                   f"alerting on any error line gives precision {_pct(sev['precision'])} at {_pct(sev['flag_rate'])} of windows "
                   f"(F1 {sev['f1']:.2f}).")
        if il["incidents"]:
            out.append(f"{il['detected']} of {il['incidents']} incidents ({_pct(il['detected_share'])}) were flagged; "
                       f"{_pct(il['warned_share'])} got a warning up to {il['horizon']} before they started "
                       f"(median lead {il['median_lead_min']} min) vs {_pct(il['chance_warned_share'])} for random quiet moments.")
        if il.get("warning_lift"):
            out.append(f"A flag on a quiet window is followed by an incident within {il['horizon']} "
                       f"{_pct(il['warning_precision'])} of the time - {il['warning_lift']}x the base rate.")
    pre = report.get("precursors") or []
    tested = [p for p in pre if p["test_lift"] is not None]
    held = [p for p in tested if p["test_lift"] >= 1.5]
    if tested:
        best = max(tested, key=lambda p: p["test_lift"])
        out.append(f"Early-warning patterns: {len(held)} of {len(tested)} precursors learned on calibration time keep a lift of "
                   f"1.5x or more on held-out time; strongest: “{best['pattern'][:70]}” - incident within "
                   f"{report['config']['horizon']} {best['test_lift']}x more likely, median {best['median_lead_min']:.0f} min ahead.")
    if report["mode"] == "reference" and ev["split"]["test_alert_windows"]:
        out.append(f"System-wide window metrics do not reveal these faults (ensemble F1 {ens['f1']:.2f}, "
                   f"severity F1 {sev['f1']:.2f}): {report.get('instances', {}).get('faulty_instances', 'a few')} faulty "
                   f"{ds.entity_name}s among hundreds barely move the totals, so the agent also judges every "
                   f"{ds.entity_name} on its own lifecycle.")
    inst = report.get("instances")
    if inst:
        out.append(f"{inst['true_positives']} of {inst['faulty_instances']} faulty {ds.entity_name}s flagged with "
                   f"{inst['false_positives']} false alarms among {inst['test_instances']} instances "
                   f"(faulty ranks {inst['faulty_ranks']}, average precision {inst['average_precision']}); "
                   f"healthy reference runs false-alarm on {inst['reference_false_alarm_rate']:.1%} of instances.")
        if inst.get("median_lead_s") is not None:
            out.append(f"The first warning fires a median {inst['median_lead_s']:.0f} s before a faulty instance's lifecycle completes.")
    if episodes:
        sev_counts = pd.Series([e["severity"] for e in episodes]).value_counts().to_dict()
        out.append(f"{len(episodes)} anomaly episodes in total: {sev_counts.get('high', 0)} high, "
                   f"{sev_counts.get('medium', 0)} medium, {sev_counts.get('low', 0)} low.")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bgl", "openstack"], default="bgl")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for key in (["bgl", "openstack"] if a.all else [a.dataset]):
        LogAnalysisAgent(key).run()
