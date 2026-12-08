"""Milestone 2 - entity-level detection (OpenStack VM instances).

OpenStack faults are labelled per VM instance, so the Log Analysis Agent also scores each
instance's lifecycle against the healthy reference runs:

  lifecycle   time from first to last log line of the instance
  latency     slowest API request touching the instance, vs requests of the same template
  stall       longest gap between two consecutive lifecycle steps, vs the same step pair
  shape       number of log lines / distinct steps (missing or repeated steps)

Robust z-scores (median / MAD of the reference population) keep every signal explainable:
"this step took 31 s; healthy instances take 0.4 s". The first moment any signal crosses
z >= 4 is the instance's early-warning time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Z_FLAG = 4.0


def _robust(ref: pd.Series, floor: float) -> tuple[float, float]:
    med = float(ref.median())
    mad = float((ref - med).abs().median()) * 1.4826
    return med, max(mad, floor)


def instance_analysis(events: pd.DataFrame, templates: pd.DataFrame, reference_files: tuple[int, ...]) -> tuple[pd.DataFrame, dict]:
    tpl = templates.set_index("template_id")["pattern"]
    e = events[events["entity"].notna() & ~events["entity"].isin(["-", ""])].sort_values(["entity", "ts"]).copy()
    e["is_ref"] = e["file_idx"].isin(reference_files)
    ref_inst = set(e.loc[e["is_ref"], "entity"])

    # event-level latency z per template
    lat = e[e["latency_ms"].notna()]
    lat_stats = lat[lat["entity"].isin(ref_inst)].groupby("template_id")["latency_ms"].apply(lambda s: _robust(s, 200.0))
    e["lat_z"] = np.nan
    for t, (med, sig) in lat_stats.items():
        msk = (e["template_id"] == t) & e["latency_ms"].notna()
        e.loc[msk, "lat_z"] = (e.loc[msk, "latency_ms"] - med) / sig

    # step gaps per transition
    e["prev_tpl"] = e.groupby("entity")["template_id"].shift(1)
    e["gap_s"] = e.groupby("entity")["ts"].diff().dt.total_seconds()
    e["step"] = e["prev_tpl"].astype(str) + ">" + e["template_id"].astype(str)
    ref_steps = e[e["entity"].isin(ref_inst) & e["gap_s"].notna()]
    step_stats = ref_steps.groupby("step")["gap_s"].agg(["median", lambda s: (s - s.median()).abs().median() * 1.4826, "size"])
    step_stats.columns = ["med", "mad", "n"]
    step_stats = step_stats[step_stats["n"] >= 20]
    e = e.join(step_stats[["med", "mad"]], on="step")
    e["gap_z"] = (e["gap_s"] - e["med"]) / e["mad"].clip(lower=1.0)

    g = e.groupby("entity")
    inst = pd.DataFrame({
        "file_idx": g["file_idx"].first(), "reference": g["is_ref"].first(),
        "start": g["ts"].min(), "end": g["ts"].max(), "lines": g.size(),
        "steps": g["template_id"].nunique(),
        "lifecycle_s": (g["ts"].max() - g["ts"].min()).dt.total_seconds(),
        "max_latency_ms": g["latency_ms"].max(), "lat_z": g["lat_z"].max(), "gap_z": g["gap_z"].max(),
        "gt_faulty": g["is_alert"].max(),   # evaluation only
    })
    refi = inst[inst["reference"]]
    for col, floor in [("lifecycle_s", 1.0), ("lines", 1.0), ("steps", 1.0)]:
        med, sig = _robust(refi[col], floor)
        inst[f"{col}_med"] = med
        inst[f"{col}_z"] = (inst[col] - med) / sig
    inst["shape_z"] = np.maximum(inst["lines_z"].abs(), inst["steps_z"].abs())
    # An instance cut off by the start or end of a log file is incomplete, not anomalous: a live
    # system would wait for it to finish. Shape and duration are not judged for those.
    bounds = e.groupby("file_idx")["ts"].agg(["min", "max"])
    margin = pd.Timedelta(seconds=60)
    fmin, fmax = inst["file_idx"].map(bounds["min"]), inst["file_idx"].map(bounds["max"])
    inst["complete"] = (inst["start"] > fmin + margin) & (inst["end"] < fmax - margin)
    inst.loc[~inst["complete"], ["shape_z", "lifecycle_s_z"]] = 0.0
    sig_cols = {"lifecycle_s_z": "Lifecycle duration", "lat_z": "Slow operation",
                "gap_z": "Stalled lifecycle step", "shape_z": "Missing or repeated steps"}
    inst["score"] = inst[list(sig_cols)].clip(lower=0).max(axis=1).fillna(0)
    inst["flag"] = inst["score"] >= Z_FLAG

    # evidence + first warning time for flagged instances
    worst_step = e.loc[e["gap_z"].notna()].sort_values("gap_z").groupby("entity").tail(1).set_index("entity")
    worst_lat = e.loc[e["lat_z"].notna()].sort_values("lat_z").groupby("entity").tail(1).set_index("entity")
    trigger = e[(e["gap_z"] >= Z_FLAG) | (e["lat_z"] >= Z_FLAG)].groupby("entity")["ts"].min()
    inst["first_warning"] = inst.index.map(trigger)
    life_trigger = inst["start"] + pd.to_timedelta(inst["lifecycle_s_med"] + Z_FLAG * max(_robust(refi["lifecycle_s"], 1.0)[1], 1.0), unit="s")
    late = inst["lifecycle_s_z"] >= Z_FLAG
    inst.loc[late, "first_warning"] = inst.loc[late, ["first_warning"]].assign(lt=life_trigger[late]).min(axis=1)
    inst["lead_s"] = (inst["end"] - inst["first_warning"]).dt.total_seconds()

    evidence = {}
    for ent in inst.index[inst["flag"]]:
        r = inst.loc[ent]
        ev = []
        if r["lifecycle_s_z"] >= 3:
            ev.append({"signal": sig_cols["lifecycle_s_z"], "observed": f"{r['lifecycle_s']:.1f} s",
                       "typical": f"{r['lifecycle_s_med']:.1f} s", "z": round(float(r["lifecycle_s_z"]), 1)})
        if pd.notna(r["lat_z"]) and r["lat_z"] >= 3 and ent in worst_lat.index:
            w = worst_lat.loc[ent]
            med = lat_stats[w["template_id"]][0]
            ev.append({"signal": sig_cols["lat_z"], "observed": f"{w['latency_ms'] / 1000:.1f} s",
                       "typical": f"{med / 1000:.1f} s", "z": round(float(r["lat_z"]), 1),
                       "detail": tpl.get(w["template_id"], "")[:90]})
        if pd.notna(r["gap_z"]) and r["gap_z"] >= 3 and ent in worst_step.index:
            w = worst_step.loc[ent]
            a, b = str(w["prev_tpl"]), str(w["template_id"])
            ev.append({"signal": sig_cols["gap_z"], "observed": f"{w['gap_s']:.1f} s", "typical": f"{w['med']:.1f} s",
                       "z": round(float(r["gap_z"]), 1),
                       "detail": f"{tpl.get(a, a)[:45]}  →  {tpl.get(b, b)[:45]}"})
        if r["shape_z"] >= 3:
            ev.append({"signal": sig_cols["shape_z"], "observed": f"{int(r['lines'])} lines, {int(r['steps'])} steps",
                       "typical": f"{r['lines_med']:.0f} lines, {r['steps_med']:.0f} steps", "z": round(float(r["shape_z"]), 1)})
        evidence[ent] = sorted(ev, key=lambda x: -x["z"])

    test = inst[~inst["reference"]]
    fault = test["gt_faulty"].astype(bool)
    ranks = test["score"].rank(ascending=False, method="min")
    k = int(fault.sum())
    tp = int((test["flag"] & fault).sum())
    fp = int((test["flag"] & ~fault).sum())
    from sklearn.metrics import average_precision_score, roc_auc_score
    summary = {
        "reference_instances": int(len(refi)), "test_instances": int(len(test)), "faulty_instances": k,
        "flag_threshold_z": Z_FLAG, "flagged": int(test["flag"].sum()), "true_positives": tp, "false_positives": fp,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None, "recall": round(tp / k, 3) if k else None,
        "faulty_ranks": sorted(int(x) for x in ranks[fault]),
        "precision_at_k": round(float(fault[ranks <= k].mean()), 3) if k else None,
        "average_precision": round(float(average_precision_score(fault, test["score"])), 3) if k else None,
        "roc_auc": round(float(roc_auc_score(fault, test["score"])), 3) if k and k < len(test) else None,
        "reference_false_alarm_rate": round(float(inst.loc[inst["reference"], "flag"].mean()), 4),
        "median_lead_s": round(float(test.loc[test["flag"] & fault, "lead_s"].median()), 1) if tp else None,
    }
    inst["evidence"] = inst.index.map(lambda x: evidence.get(x, []))
    return inst.reset_index(names="entity"), summary
