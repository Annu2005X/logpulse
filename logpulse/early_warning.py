"""Milestone 2 - evaluation and early-warning analysis.

Everything here reads ground truth, so it lives apart from the detectors:
  * evaluate()       window- and incident-level scores on held-out time, against baselines
  * lead_times()     how long before each incident the detector first fired, vs chance
  * precursors()     templates that precede incidents - learned on calibration time,
                     verified on held-out time (the honest test of an early-warning claim)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

from .detect import DETECTORS, Detection, DetectConfig, fired_mask, merge_runs


def _prf(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "flag_rate": round(float(pred.mean()), 4), "tp": tp, "fp": fp, "fn": fn}


def incidents(scores: pd.DataFrame, cfg: DetectConfig) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Ground-truth incidents: alert windows merged like detector episodes."""
    return merge_runs(scores.loc[scores["gt_has_alert"], "window"], cfg.window, cfg.merge_gap)


def evaluate(det: Detection, cfg: DetectConfig) -> dict:
    s = det.scores
    test = s["split"].eq("test").to_numpy()
    truth = s["gt_has_alert"].to_numpy()[test]
    q = cfg.flag_quantile
    calib = s["split"].eq("calibration")
    sev = s["n_error_fatal"]
    sev_thr = float(np.quantile(sev[calib], q))
    rows = {
        "LogPulse ensemble": s["flag"].to_numpy()[test],
        **{f"{d} detector alone": (fired_mask(s, d) if d == "error" else s[f"{d}_pct"] >= q).to_numpy()[test]
           for d in DETECTORS},
        "Severity: any error or fatal line": (sev > 0).to_numpy()[test],
        f"Severity: error count above calibration p{int(q * 100)}": (sev > sev_thr).to_numpy()[test],
    }
    window_level = {k: _prf(v, truth) for k, v in rows.items()}
    # threshold-free ranking quality (average precision): how well each score orders windows
    if truth.any():
        window_level["LogPulse ensemble"]["average_precision"] = round(float(average_precision_score(truth, s["score"].to_numpy()[test])), 3)
        window_level["Severity: any error or fatal line"]["average_precision"] = round(
            float(average_precision_score(truth, sev.to_numpy()[test])), 3)

    # incident level
    H, W = pd.Timedelta(cfg.horizon), pd.Timedelta(cfg.window)
    t_lo = s.loc[test, "window"].min() if test.any() else None
    inc = [(a, b) for a, b in incidents(s, cfg) if t_lo is not None and a >= t_lo]
    flags = s.loc[s["flag"], "window"].to_numpy()
    # an early warning must come from a quiet window - not the tail of a previous incident
    quiet_flags = s.loc[s["flag"] & ~s["gt_has_alert"], "window"].to_numpy()
    detected = early = 0
    leads = []
    for a, b in inc:
        lo = np.searchsorted(flags, np.datetime64(a - H))
        hi = np.searchsorted(flags, np.datetime64(b))
        if hi > lo:
            detected += 1
        pre = quiet_flags[np.searchsorted(quiet_flags, np.datetime64(a - H)):np.searchsorted(quiet_flags, np.datetime64(a))]
        if len(pre):
            early += 1
            leads.append((a - pd.Timestamp(pre[0])).total_seconds() / 60)
    # chance: same question asked at quiet moments with no incident nearby
    gt_w = s.loc[s["gt_has_alert"], "window"].to_numpy()
    quiet = s.loc[test & ~s["gt_has_alert"].to_numpy(), "window"]
    if len(gt_w) and len(quiet):
        nxt = np.searchsorted(gt_w, quiet.to_numpy())
        prv = nxt - 1
        far_next = np.where(nxt < len(gt_w), gt_w[np.minimum(nxt, len(gt_w) - 1)] - quiet.to_numpy(), np.timedelta64(10**9, "s"))
        far_prev = np.where(prv >= 0, quiet.to_numpy() - gt_w[np.maximum(prv, 0)], np.timedelta64(10**9, "s"))
        anchors = quiet[(far_next > np.timedelta64(H * 2)) & (far_prev > np.timedelta64(H * 2))]
    else:
        anchors = quiet
    anchors = anchors.sample(min(3000, len(anchors)), random_state=0) if len(anchors) else anchors
    chance_hits = sum(np.searchsorted(quiet_flags, np.datetime64(t)) > np.searchsorted(quiet_flags, np.datetime64(t - H))
                      for t in anchors)
    chance = chance_hits / len(anchors) if len(anchors) else None

    # warning precision: a flag on a quiet window, followed by an incident within the horizon
    starts = np.array([np.datetime64(a) for a, _ in incidents(s, cfg)])
    qmask = test & ~s["gt_has_alert"].to_numpy()
    qw = s.loc[qmask, "window"].to_numpy()
    if len(starts) and len(qw):
        nx = np.searchsorted(starts, qw, side="right")
        ok = nx < len(starts)
        followed = np.zeros(len(qw), bool)
        followed[ok] = (starts[nx[ok]] - qw[ok]) <= np.timedelta64(H)
        qflag = s.loc[qmask, "flag"].to_numpy()
        warn_prec = float(followed[qflag].mean()) if qflag.any() else None
        base_rate = float(followed.mean())
    else:
        warn_prec = base_rate = None

    test_days = float(s.loc[test, "window"].nunique() * W / pd.Timedelta("1D")) if test.any() else 0.0
    return {
        "split": {"calibration_windows": int(calib.sum()), "test_windows": int(test.sum()),
                  "test_start": str(t_lo) if t_lo is not None else None, "test_days": round(test_days, 1),
                  "test_alert_windows": int(truth.sum())},
        "threshold": round(det.threshold, 3),
        "window_level": window_level,
        "incident_level": {
            "incidents": len(inc), "detected": detected,
            "detected_share": round(detected / len(inc), 3) if inc else None,
            "warned_before_start": early,
            "warned_share": round(early / len(inc), 3) if inc else None,
            "median_lead_min": round(float(np.median(leads)), 1) if leads else None,
            "horizon": cfg.horizon,
            "chance_warned_share": round(chance, 3) if chance is not None else None,
            "warning_precision": round(warn_prec, 3) if warn_prec is not None else None,
            "warning_base_rate": round(base_rate, 4) if base_rate is not None else None,
            "warning_lift": round(warn_prec / base_rate, 1) if warn_prec and base_rate else None,
        },
    }


def precursors(det: Detection, templates: pd.DataFrame, cfg: DetectConfig, min_support: int = 8,
               top: int = 12) -> list[dict]:
    """Templates whose appearance on a quiet window is followed by an incident within the horizon.

    Learned on calibration time only; each one is then re-measured on held-out test time.
    Templates that are themselves mostly alert lines are excluded - a precursor must come
    before the failure, not be the failure.
    """
    s = det.scores
    starts = np.array([np.datetime64(a) for a, _ in incidents(s, cfg)])
    if not len(starts):
        return []
    H = np.timedelta64(pd.Timedelta(cfg.horizon))
    split = s.set_index("window")["split"]
    alert_w = set(s.loc[s["gt_has_alert"], "window"])
    w = det.wtc.copy()
    w["split"] = w["window"].map(split)
    w = w[w["split"].isin(["calibration", "test"])]

    calib_alert_share = (w[w["split"] == "calibration"].groupby("template_id", observed=True)[["n", "n_alert"]].sum()
                         .pipe(lambda d: d["n_alert"] / d["n"]))
    quiet = s[~s["gt_has_alert"] & s["split"].isin(["calibration", "test"])][["window", "split"]].copy()
    nx = np.searchsorted(starts, quiet["window"].to_numpy(), side="right")
    ok = nx < len(starts)
    lead = np.full(len(quiet), np.timedelta64("NaT"), dtype="timedelta64[ns]")
    lead[ok] = starts[nx[ok]] - quiet["window"].to_numpy()[ok]
    quiet["followed"] = lead <= H
    quiet["lead_min"] = pd.to_timedelta(lead).total_seconds() / 60
    base = quiet.groupby("split")["followed"].mean()

    wq = w[~w["window"].isin(alert_w)].merge(quiet[["window", "followed", "lead_min"]], on="window")
    g = wq.groupby(["split", "template_id"], observed=True).agg(
        windows=("followed", "size"), hits=("followed", "sum"),
        lead=("lead_min", lambda x: float(np.nanmedian(x[x <= pd.Timedelta(cfg.horizon).total_seconds() / 60]))
              if (x <= pd.Timedelta(cfg.horizon).total_seconds() / 60).any() else np.nan))
    cal = g.loc["calibration"] if "calibration" in g.index.get_level_values(0) else pd.DataFrame()
    tst = g.loc["test"] if "test" in g.index.get_level_values(0) else pd.DataFrame()
    if cal.empty:
        return []
    cal = cal[(cal["windows"] >= min_support) & (cal["hits"] >= 3)]
    cal = cal[cal.index.map(lambda t: calib_alert_share.get(t, 0) < 0.05)]
    # Wilson lower bound keeps a 3-of-3 fluke below a 40-of-60 pattern
    n, k, z = cal["windows"], cal["hits"], 1.96
    ph = k / n
    lb = (ph + z * z / (2 * n) - z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    cal = cal.assign(rate=ph, lift_lb=lb / base.get("calibration", np.nan), lift=ph / base.get("calibration", np.nan))
    cal = cal[cal["lift_lb"] > 1].sort_values("lift_lb", ascending=False).head(top)
    tpl = templates.set_index("template_id")
    out = []
    for t, r in cal.iterrows():
        tr = tst.loc[t] if t in tst.index else None
        test_rate = float(tr["hits"] / tr["windows"]) if tr is not None and tr["windows"] else None
        out.append({
            "template_id": t, "pattern": tpl.at[t, "pattern"], "category": tpl.at[t, "category"],
            "calib_windows": int(r["windows"]), "calib_hits": int(r["hits"]),
            "calib_rate": round(float(r["rate"]), 3), "calib_lift": round(float(r["lift"]), 1),
            "median_lead_min": round(float(r["lead"]), 0) if pd.notna(r["lead"]) else None,
            "test_windows": int(tr["windows"]) if tr is not None else 0,
            "test_rate": round(test_rate, 3) if test_rate is not None else None,
            "test_lift": round(test_rate / base["test"], 1) if test_rate is not None and base.get("test") else None,
        })
    return out


def base_rates(det: Detection, cfg: DetectConfig) -> dict:
    s = det.scores
    return {"horizon": cfg.horizon, "incidents_total": len(incidents(s, cfg))}
