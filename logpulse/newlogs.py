"""Check new logs with what LogPulse already learned - nothing is learned again.

    python -m logpulse.newlogs --dataset bgl                      # the built-in sample (unseen days)
    python -m logpulse.newlogs --dataset openstack --file my.log  # any log file in the same format

How it stays honest
-------------------
* History = every line LogPulse already processed that comes *before* the new logs (BGL), or the
  healthy reference runs (OpenStack). The new lines are appended after it, like a live stream.
* Kept fixed: the learning period that defines "normal" and the alert line (pinned, so new data can
  never move it), the known message types, the warning patterns, the saved prediction model, the
  playbooks and their hit rates. The detectors only ever look backwards, so a new window is scored
  exactly as it would have been the moment it arrived.
* Messages are matched to the known message types; anything that matches none becomes a NEW type,
  which the "new or rare pattern" detector treats as a warning sign.
* Labels in the file (BGL has them, uploads usually not) are used for the optional grade only.

The work happens in data/processed/newlogs/_work/<dataset>/ and is published to
data/processed/newlogs/<dataset>/ only when every step succeeded. Progress: newlogs_status.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_LIVE, DATA_RAW, DATASETS, ROOT
from .ingest import load_dataset, parse_line
from .metrics import build_metrics
from .taxonomy import tag_templates
from .templates import mask_variables
from . import run as runner

OUT = DATA_LIVE / "newlogs"
WORK = OUT / "_work"
STATUS = DATA_LIVE / "newlogs_status.json"
SAMPLES = ROOT / "data" / "samples"
BGL_SAMPLE_FROM = pd.Timestamp("2006-01-02 00:00:00")
NEW_FILE_IDX = {"bgl": 1, "openstack": 2}     # never a reference file index
STEPS = [("read", "Read and parse"), ("match", "Match message types"), ("detect", "Detect anomalies"),
         ("correlate", "Group into incidents"), ("predict", "Predict risk"), ("recommend", "Recommend actions")]


# ---- samples -------------------------------------------------------------------------------
def sample_info(k: str) -> tuple[Path, str]:
    if k == "openstack":
        return (DATA_RAW / "openstack" / "openstack_abnormal.log",
                "OpenStack run with injected faults, checked against the two healthy runs only")
    return SAMPLES / "bgl_2006-01-02_to_01-04.log", \
        "BGL, 2-4 Jan 2006: the last 2.5 days, never seen by the saved prediction model"


def ensure_sample(k: str) -> Path:
    path, _ = sample_info(k)
    if path.exists():
        return path
    SAMPLES.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(DATA_LIVE / k / "events.parquet", columns=["ts", "line_id"])
    first = int(ev.loc[ev["ts"] >= BGL_SAMPLE_FROM, "line_id"].min())
    with np.load(DATA_LIVE / k / "line_offsets.npz") as z:
        off = int(z["offsets"][first])
    keep = []
    with open(DATASETS[k].files[0], "rb") as fh:
        fh.seek(off)
        for raw in fh:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            rec = parse_line(line)
            ts = pd.to_datetime(rec["time_str"], format="%Y-%m-%d-%H.%M.%S.%f", errors="coerce")
            if pd.notna(ts) and ts >= BGL_SAMPLE_FROM:
                keep.append(line)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(keep) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


# ---- status --------------------------------------------------------------------------------
def read_status() -> dict:
    try:
        return json.loads(STATUS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write(st: dict):
    runner.write_status(st, STATUS)


# ---- step 1-2: read the new file and match its message types -------------------------------
def read_new(k: str, path: Path) -> pd.DataFrame:
    ds = DATASETS[k]
    ev = load_dataset(ds, [path])
    if ev.empty:
        raise ValueError("The file is empty.")
    bad = float(ev["malformed"].mean())
    ev = ev[ev["ts"].notna()]
    if bad > 0.5 or ev.empty:
        raise ValueError(f"This does not look like {ds.title.split(' - ')[0]} logs: {bad:.0%} of the lines could not be "
                         "read in that format.")
    ev["file_idx"] = NEW_FILE_IDX[k]
    return ev.sort_values("ts", kind="stable").reset_index(drop=True)


def history(k: str, new: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """What LogPulse already knew when the new logs begin."""
    ev = pd.read_parquet(DATA_LIVE / k / "events.parquet")
    ref = DATASETS[k].extra.get("reference_files")
    if ref:                                           # OpenStack: the healthy reference runs
        hist = ev[ev["file_idx"].isin(ref)].reset_index(drop=True)
        vms = set(new["entity"].dropna())
        if not vms:
            raise ValueError("No VM lines ([instance: ...]) found in this file, so there is nothing to check.")
        known = vms & set(hist["entity"].dropna())
        if len(known) > len(vms) / 2:                 # mostly a copy of the reference logs (a few shared ids are normal)
            raise ValueError(f"{len(known)} of the {len(vms)} VMs in this file are already in the healthy reference runs "
                             "LogPulse learned from, so these logs are not new. Use logs from a different run.")
        return hist, None
    t0 = new["ts"].min().floor(DATASETS[k].window)
    from .detect import calib_cut, config_for
    live_w = pd.read_parquet(DATA_LIVE / k / "window_scores.parquet", columns=["window"])["window"]
    cut = calib_cut(live_w, config_for(DATASETS[k]))
    if t0 <= cut:
        raise ValueError(f"These logs start on {t0:%Y-%m-%d %H:%M}, inside the period LogPulse learned from "
                         f"(up to {cut:%Y-%m-%d %H:%M}), so they are not new. Use logs from after that.")
    return ev[ev["ts"] < t0].reset_index(drop=True), t0


def match_types(hist: pd.DataFrame, new: pd.DataFrame, live_tpl: pd.DataFrame) -> tuple[pd.Series, dict, dict]:
    """Known message -> its type; same masked shape -> its type; fits a known pattern -> that type; else NEW."""
    known = hist.drop_duplicates("message")[["message", "template_id"]]
    by_msg = dict(zip(known["message"], known["template_id"]))
    by_mask = {}
    for m, t in by_msg.items():
        by_mask.setdefault(mask_variables(m), t)
    pats = live_tpl[live_tpl["template_id"].isin(set(hist["template_id"]))][["template_id", "pattern"]]
    by_len: dict[int, list[tuple[str, list[str]]]] = {}
    for t, p in pats.itertuples(index=False):
        toks = (p or "").split()
        by_len.setdefault(len(toks), []).append((t, toks))

    def fits(toks: list[str]) -> str | None:
        for t, p in by_len.get(len(toks), []):
            if all(a == "<*>" or a == b for a, b in zip(p, toks)):
                return t
        return None

    out, how, new_pat = {}, {"known message": 0, "same shape": 0, "fits a known pattern": 0, "new type": 0}, {}
    for msg, n in new["message"].value_counts().items():
        if msg in by_msg:
            out[msg], kind = by_msg[msg], "known message"
        else:
            mk = mask_variables(msg)
            if mk in by_mask:
                out[msg], kind = by_mask[mk], "same shape"
            elif (t := fits((mk if mk.strip() else "<EMPTY>").split())):
                out[msg], kind = t, "fits a known pattern"
            else:
                if mk not in new_pat:
                    new_pat[mk] = f"N{len(new_pat) + 1:04d}"
                out[msg], kind = new_pat[mk], "new type"
        how[kind] += int(n)
    return new["message"].map(out), how, {v: k for k, v in new_pat.items()}


def build_templates(ev: pd.DataFrame, live_tpl: pd.DataFrame, new_patterns: dict) -> pd.DataFrame:
    g = ev.groupby("template_id", sort=False)
    t = pd.DataFrame({"count": g.size(), "first_seen": g["ts"].min(), "last_seen": g["ts"].max(),
                      "max_severity": g["severity"].max(), "alert_share": g["is_alert"].mean()})
    live = live_tpl.set_index("template_id")
    for col in ("n_services", "main_service", "main_level", "n_entities", "example", "pattern"):
        t[col] = t.index.map(live[col]) if col in live else None
    newids = [i for i in t.index if i in new_patterns]
    if newids:
        sub = ev[ev["template_id"].isin(newids)].groupby("template_id")
        t.loc[newids, "n_services"] = sub["service"].nunique()
        t.loc[newids, "main_service"] = sub["service"].agg(lambda s: s.value_counts().index[0])
        t.loc[newids, "main_level"] = sub["level"].agg(lambda s: s.value_counts().index[0])
        t.loc[newids, "n_entities"] = sub["entity"].nunique()
        t.loc[newids, "example"] = sub["message"].first()
        t.loc[newids, "pattern"] = [new_patterns[i] for i in newids]
    t = tag_templates(t.reset_index().rename(columns={"index": "template_id"}))
    return t.sort_values("count", ascending=False).reset_index(drop=True)


# ---- step 5 (BGL): the saved prediction model, applied without retraining -------------------
def frozen_predict(k: str, t0: str):
    """Runs inside the work folder (LOGPULSE_DATA_DIR): score the new windows with the saved model."""
    import lightgbm as lgb
    from .agents.prediction import FEATURES, HIGH_Q, MEDIUM_Q, STEP, PredictionAgent, _fmt
    from .config import processed
    t0 = pd.Timestamp(t0)
    agent = PredictionAgent(k)
    df = agent.features()
    X = df[list(FEATURES)]
    model = lgb.Booster(model_file=str(DATA_LIVE / k / "prediction_model.txt"))
    live_risk = pd.read_parquet(DATA_LIVE / k / "risk.parquet")
    new = (df["window"] >= t0).to_numpy()
    prob = model.predict(X[new])
    contrib = model.predict(X[new], pred_contrib=True)[:, :-1]
    ref = (df["quiet"] & (df["window"] >= t0 - STEP) & (df["window"] < t0)).to_numpy()
    ref_p = model.predict(X[ref]) if ref.any() else prob
    hi, med = float(np.quantile(ref_p, HIGH_Q)), float(np.quantile(ref_p, MEDIUM_Q))
    names = list(FEATURES)
    rows = df[new].copy()
    rows["prob"] = prob
    rows["band"] = np.where(prob >= hi, "High", np.where(prob >= med, "Medium", "Low"))
    rows["part"] = "new"
    reasons = []
    for i in range(len(rows)):
        if rows["band"].iat[i] not in ("High", "Medium"):
            reasons.append("[]")
            continue
        order = np.argsort(-contrib[i])[:3]
        xi = X[new].iloc[i]
        reasons.append(json.dumps([{"feature": names[j], "label": FEATURES[names[j]], "value": _fmt(names[j], float(xi.iat[j])),
                                    "push": round(float(contrib[i, j]), 3)} for j in order if contrib[i, j] > 0]))
    rows["reasons"] = reasons
    rows["m2_flag"] = rows["m2_flag"].astype(bool)
    rows = rows.rename(columns={"y": "gt_incident_within_h"})
    keep = [c for c in live_risk.columns if c in rows.columns]
    out = pd.concat([live_risk[live_risk["window"] < t0], rows[keep]], ignore_index=True)
    out.to_parquet(processed("risk.parquet", k), index=False)

    # When did the saved model stop learning? (its training data ends 2 h before its week began)
    valid0 = live_risk.loc[live_risk["part"].eq("valid"), "window"].min()
    weeks = math.floor((live_risk["window"].max() - valid0) / STEP)
    trained_before = valid0 + weeks * STEP - pd.Timedelta(agent.cfg.horizon)
    rep = json.loads((DATA_LIVE / k / "prediction_report.json").read_text(encoding="utf-8"))
    rep["new_logs"] = {"from": str(t0), "model_trained_before": str(trained_before), "model_saw_new_period": bool(t0 < trained_before),
                       "high_cut": hi, "medium_cut": med,
                       "rule": "the saved model, not retrained; High/Medium = riskier than 99%/95% of the week before the new logs"}
    processed("prediction_report.json", k).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    shutil.copy2(DATA_LIVE / k / "prediction_model.txt", processed("prediction_model.txt", k))


# ---- summary for the dashboard ---------------------------------------------------------------
def summarize(k: str, work: Path, meta: dict) -> dict:
    t0 = pd.Timestamp(meta["new_from"])
    scores = pd.read_parquet(work / "window_scores.parquet")
    eps = json.loads((work / "anomalies.json").read_text(encoding="utf-8"))
    incs = json.loads((work / "incidents.json").read_text(encoding="utf-8"))
    acts = {a["incident"]: a for a in json.loads((work / "actions.json").read_text(encoding="utf-8"))}
    risk = pd.read_parquet(work / "risk.parquet")
    vm = k == "openstack"
    if vm:
        new_inc = [i for i in incs if i["kind"] == "vm"]
        new_eps = [e for e in eps if pd.Timestamp(e["start"]) >= t0]
        r = risk if "band" in risk.columns else pd.DataFrame({"band": pd.Series(dtype=str)})
        high = r[r["band"].eq("High")]
        risk_s = {"high": int(len(high)), "medium": int(r["band"].eq("Medium").sum()), "unit": "VMs", "checked": int(len(r))}
    else:
        new_eps = [e for e in eps if pd.Timestamp(e["start"]) >= t0]
        new_inc = [i for i in incs if pd.Timestamp(i["start"]) >= t0]
        r = risk[risk["window"] >= t0]
        risk_s = {"high": int(r["band"].eq("High").sum()), "medium": int(r["band"].eq("Medium").sum()),
                  "unit": "time windows", "checked": int(len(r)),
                  "first_high": str(r.loc[r["band"].eq("High"), "window"].min()) if r["band"].eq("High").any() else None}
    sw = scores[scores["window"] >= t0] if not vm else scores[scores["window"].isin(pd.to_datetime(meta.get("new_windows", [])))]
    out = {**meta, "dataset": k, "anomaly_periods": len(new_eps), "incidents": [i["id"] for i in new_inc],
           "severity": pd.Series([i["severity"] for i in new_inc]).value_counts().to_dict() if new_inc else {},
           "with_actions": sum(1 for i in new_inc if i["id"] in acts), "risk": risk_s,
           "alert_line": float(json.loads((work / "m2_report.json").read_text(encoding="utf-8"))["evaluation"]["threshold"]),
           "windows_scored": int(len(sw)), "windows_flagged": int(sw["flag"].sum()) if len(sw) else 0}
    # Consistency check: where the full analysis already covered these windows, the scores must be the same
    # (the detectors only look backwards, so checking new logs later gives the answer it would have given live).
    live_s = DATA_LIVE / k / "window_scores.parquet"
    if live_s.exists() and len(sw):
        ls = pd.read_parquet(live_s, columns=["window", "score", "flag"]).set_index("window")
        j = sw.set_index("window")[["score", "flag"]].join(ls, how="inner", rsuffix="_full")
        if len(j):
            out["same_as_full_run"] = {"windows": int(len(j)),
                                       "max_score_difference": round(float((j["score"] - j["score_full"]).abs().max()), 6),
                                       "same_flags": bool((j["flag"] == j["flag_full"]).all())}
    # Grade only if the new file carries labels (BGL lines do; uploads usually not).
    if meta.get("labelled_lines"):
        if vm:
            faulty = [i for i in new_inc if i.get("gt_overlap")]
            out["grade"] = {"labelled": f"{meta['labelled_vms']} faulty VMs", "found": len(faulty), "of": meta["labelled_vms"],
                            "false_alarms": len(new_inc) - len(faulty)}
        else:
            from .detect import config_for
            from .early_warning import incidents as gt_periods
            periods = [(a, b) for a, b in gt_periods(sw, config_for(DATASETS[k])) if a >= t0]
            found = sum(1 for a, b in periods if any(pd.Timestamp(i["start"]) <= b and pd.Timestamp(i["end"]) >= a for i in new_inc))
            out["grade"] = {"labelled": f"{len(periods)} labelled incident period{'s' if len(periods) != 1 else ''}",
                            "found": found, "of": len(periods),
                            "false_alarms": sum(1 for i in new_inc if not i.get("gt_overlap"))}
    return out


# ---- the run -------------------------------------------------------------------------------------
def _sub(args: list[str], env: dict) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env)


def check(k: str, path: Path, source: str) -> dict:
    status = {"state": "running", "target": [k], "started": runner._now(), "pid": os.getpid(), "source": source,
              "steps": [{"step": s, "label": l, "status": "waiting", "seconds": None} for s, l in STEPS], "error": None}
    _write(status)
    work = WORK / k
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    def step(i: int, fn):
        status["steps"][i]["status"] = "running"
        status["current"] = STEPS[i][0]
        _write(status)
        t = time.perf_counter()
        res = fn()
        status["steps"][i].update(status="ok", seconds=round(time.perf_counter() - t, 1))
        _write(status)
        return res

    t_all = time.perf_counter()
    try:
        new = step(0, lambda: read_new(k, path))
        live_tpl = pd.read_parquet(DATA_LIVE / k / "templates.parquet")

        def _match():
            hist, t0 = history(k, new)
            new["template_id"], how, new_pat = match_types(hist, new, live_tpl)
            if hist["line_id"].size:
                new["line_id"] = new["line_id"] + int(hist["line_id"].max()) + 1
            ev = pd.concat([hist, new], ignore_index=True).sort_values("ts", kind="stable").reset_index(drop=True)
            tpl = build_templates(ev, live_tpl, new_pat)
            m = tpl.set_index("template_id")
            ev["category"] = ev["template_id"].map(m["category"])
            ev["is_key_event"] = ev["template_id"].map(m["is_key_event"])
            ds = DATASETS[k]
            if t0 is None:
                metrics = build_metrics(ev, tpl, ds.window, ds.max_gap)
            else:   # history windows are unchanged by later lines: reuse them, compute only the new ones
                live_m = pd.read_parquet(DATA_LIVE / k / "metrics.parquet")
                hist_m = live_m[live_m["window"] < t0]
                nm = build_metrics(ev[ev["ts"] >= t0], tpl, ds.window, ds.max_gap)
                nm["segment"] = nm["segment"] + int(hist_m["segment"].max()) + 1
                metrics = pd.concat([hist_m, nm], ignore_index=True)
                floats = [c for c in metrics.columns if c.startswith(("latency_", "res_")) or c == "error_rate"]
                ints = [c for c in metrics.columns if c not in floats + ["window", "service", "gt_has_alert", "segment"]]
                metrics[ints] = metrics[ints].fillna(0).astype("int32")
                metrics["gt_has_alert"] = metrics["gt_has_alert"].fillna(False).astype(bool)
                metrics["error_rate"] = metrics["error_rate"].fillna(0.0)
                metrics = metrics.sort_values(["window", "service"], ignore_index=True)
            ev.to_parquet(work / "events.parquet", index=False)
            tpl.to_parquet(work / "templates.parquet", index=False)
            metrics.to_parquet(work / "metrics.parquet", index=False)
            for f in ("profile.json", "insights_m1.json", "parsing_eval.json"):
                if (DATA_LIVE / k / f).exists():
                    shutil.copy2(DATA_LIVE / k / f, work / f)
            return t0, how, new_pat

        t0, how, new_pat = step(1, _match)
        env = {kk: v for kk, v in os.environ.items() if not kk.startswith("LOGPULSE_")}
        env.update(PYTHONIOENCODING="utf-8", LOGPULSE_DATA_DIR=str(WORK))
        if t0 is not None:                       # keep the learning period exactly where it was
            from .detect import calib_cut, config_for
            live_w = pd.read_parquet(DATA_LIVE / k / "window_scores.parquet", columns=["window"])["window"]
            env["LOGPULSE_CALIB_UNTIL"] = str(calib_cut(live_w, config_for(DATASETS[k])))
            if t0 <= pd.Timestamp(env["LOGPULSE_CALIB_UNTIL"]):
                raise ValueError("These logs start inside the learning period, so they are not new to LogPulse. "
                                 f"Use logs from after {env['LOGPULSE_CALIB_UNTIL'][:16]}.")

        def _agent(args):
            p = _sub(args, env)
            if p.returncode:
                raise RuntimeError(f"{args[0]} failed:\n" + (p.stderr or p.stdout)[-1500:])

        step(2, lambda: _agent(["logpulse.agents.log_analysis", "--dataset", k]))
        step(3, lambda: _agent(["logpulse.agents.correlation", "--dataset", k]))
        if t0 is not None:
            step(4, lambda: _agent(["logpulse.newlogs", "--frozen-predict", "--dataset", k, "--since", str(t0)]))
        else:
            step(4, lambda: _agent(["logpulse.agents.prediction", "--dataset", k]))
        step(5, lambda: _agent(["logpulse.agents.recommendation", "--dataset", k]))

        new_from = new["ts"].min() if t0 is None else t0
        meta = {"source": source, "file": path.name, "lines": int(len(new)), "new_from": str(new_from),
                "new_to": str(new["ts"].max()), "message_types": how, "new_types": len(new_pat),
                "new_type_examples": [p for p in list(new_pat.values())[:5]],
                "labelled_lines": int(new["is_alert"].sum()),
                "learning_period_until": env.get("LOGPULSE_CALIB_UNTIL"), "checked_at": runner._now()}
        if t0 is None:
            meta["new_windows"] = [str(w) for w in new["ts"].dt.floor(DATASETS[k].window).unique()]
            meta["labelled_vms"] = int(new.loc[new["is_alert"], "entity"].nunique())
        summ = summarize(k, work, meta)
        (work / "newlogs_summary.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")

        status["current"] = "publishing"
        _write(status)
        dest = OUT / k
        shutil.rmtree(dest, ignore_errors=True)
        runner.copy_tree(work, dest)
        shutil.rmtree(WORK, ignore_errors=True)
        status.update(state="done", finished=runner._now(), seconds=round(time.perf_counter() - t_all, 1), current=None)
        _write(status)
        return summ
    except Exception as e:
        for s in status["steps"]:
            if s["status"] == "running":
                s["status"] = "failed"
            elif s["status"] == "waiting":
                s["status"] = "not run"
        msg = str(e) if isinstance(e, (ValueError, RuntimeError)) else f"{type(e).__name__}: {e}"
        status.update(state="failed", finished=runner._now(), error=msg, current=None)
        _write(status)
        shutil.rmtree(WORK, ignore_errors=True)
        raise


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bgl", "openstack"], default="bgl")
    ap.add_argument("--file", help="a log file in the dataset's format (default: the built-in sample)")
    ap.add_argument("--frozen-predict", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--since", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.frozen_predict:
        frozen_predict(a.dataset, a.since)
        return 0
    if runner.is_running(read_status()) or runner.is_running():
        print("A LogPulse run or check is already in progress.")
        return 2
    if a.file:
        path, source = Path(a.file), f"Uploaded file {Path(a.file).name}"
    else:
        path, source = ensure_sample(a.dataset), sample_info(a.dataset)[1]
    print(f"Checking {path.name} with what LogPulse already learned ({a.dataset}) ...", flush=True)
    try:
        s = check(a.dataset, path, source)
    except (ValueError, RuntimeError) as e:
        print(f"Stopped: {e}")
        return 1
    print(json.dumps({k: v for k, v in s.items() if k not in ("new_windows",)}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
