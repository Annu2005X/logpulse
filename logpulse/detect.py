"""Milestone 2 - detection core used by the Log Analysis Agent.

Three unsupervised detectors score every time window; none of them sees labels.

  spike    robust z-score of each metric against its baseline (error spikes, volume drops)
  novelty  lines from templates that are new or rare relative to history (unusual patterns)
  mix      Isolation Forest on the window's template-count vector (unusual combinations,
           including templates that go silent)

  error    how unusual the window's error templates are: -log10 of the share of baseline
           windows in which that error template normally appears. Chronic background errors
           score ~0; an error the system rarely produces scores high.

The behaviour detectors are calibrated to percentiles on calibration windows and turned into
"surprise" (-log10 tail probability, averaged). The final score adds the error surprise -
both are in log10 units. Windows above the calibration quantile are flagged, merged into
episodes and annotated with evidence.

Two baseline modes:
  chronological  baselines come from the past only (rolling history; continuous learning)
  reference      baselines come from known-good runs (e.g. a healthy release)
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

DETECTORS = ("spike", "novelty", "mix", "error")
BEHAVIOUR = ("spike", "novelty", "mix")
DETECTOR_LABELS = {"spike": "Metric spike", "novelty": "New or rare pattern", "mix": "Unusual event mix",
                   "error": "Unusual error"}

METRIC_LABELS = {
    "volume": "log volume", "n_warning": "warning lines", "n_error": "error lines", "n_fatal": "fatal lines",
    "n_entities": "active entities", "n_http_4xx": "HTTP 4xx", "n_http_5xx": "HTTP 5xx",
    "latency_p95_ms": "latency p95 (ms)", "latency_p50_ms": "latency p50 (ms)",
    "res_mem_used_mb": "host memory used (MB)", "res_disk_used_gb": "host disk used (GB)",
    "res_vcpu_used": "host vCPUs used",
}


@dataclass
class DetectConfig:
    window: str
    mode: str                    # "chronological" | "reference"
    history: int                 # rolling baseline length in windows (chronological mode)
    calib_frac: float = 0.3      # chronological: first share of the timeline used for calibration
    flag_quantile: float = 0.98  # flag windows above this calibration quantile
    rare_prior: int = 10         # a template seen fewer times than this before is "rare"
    top_k: int = 60              # templates in the mix vector
    merge_gap: int = 3           # flagged windows closer than this many windows form one episode
    sigma_floor: float = 0.5     # minimum robust sigma in log1p space
    horizon: str = "2h"          # early-warning horizon
    calib_until: str | None = None   # pin the end of the learning period (checking new logs must not move it)


def config_for(ds) -> DetectConfig:
    w = pd.Timedelta(ds.window)
    if ds.extra.get("reference_files"):
        return DetectConfig(window=ds.window, mode="reference", history=0, horizon="10min", merge_gap=2)
    return DetectConfig(window=ds.window, mode="chronological", history=int(pd.Timedelta("1D") / w),
                        calib_until=os.environ.get("LOGPULSE_CALIB_UNTIL") or None)


def calib_cut(windows: pd.Series, cfg: DetectConfig) -> pd.Timestamp:
    if cfg.calib_until:
        return pd.Timestamp(cfg.calib_until)
    return windows.min() + (windows.max() - windows.min()) * cfg.calib_frac


# ---- inputs -----------------------------------------------------------------
def window_template_counts(events: pd.DataFrame, window: str) -> pd.DataFrame:
    df = pd.DataFrame({"window": events["ts"].dt.floor(window), "template_id": events["template_id"],
                       "a": events["is_alert"].astype("int32")})
    return (df.groupby(["window", "template_id"], observed=True)
              .agg(n=("a", "size"), n_alert=("a", "sum")).reset_index()
              .sort_values(["window", "template_id"], ignore_index=True))


def calibration_mask(windows: pd.Series, events: pd.DataFrame, ds, cfg: DetectConfig) -> np.ndarray:
    if cfg.mode == "reference":
        ref = events.loc[events["file_idx"].isin(ds.extra["reference_files"]), "ts"].dt.floor(cfg.window).unique()
        return windows.isin(ref).to_numpy()
    cut = calib_cut(windows, cfg)
    burn_in = windows.iloc[min(cfg.history, len(windows) - 1)]   # skip warm-up: everything is "new" at the start
    return ((windows <= cut) & (windows >= burn_in)).to_numpy()


def split_labels(windows: pd.Series, calib: np.ndarray, cfg: DetectConfig) -> np.ndarray:
    """calibration | test | warmup. Test is strictly later than calibration in chronological mode."""
    lab = np.where(calib, "calibration", "warmup").astype(object)
    if cfg.mode == "reference":
        lab[~calib] = "test"
    else:
        lab[(windows > calib_cut(windows, cfg)).to_numpy()] = "test"
    return lab


def spike_metrics(m: pd.DataFrame) -> list[str]:
    cols = [c for c in METRIC_LABELS if c in m.columns]
    cols += [c for c in m.columns if c.startswith("cat_") and m[c].sum() > 0]
    return [c for c in cols if m[c].notna().any() and m[c].fillna(0).sum() > 0]


# ---- detectors --------------------------------------------------------------
def spike_detector(m: pd.DataFrame, calib: np.ndarray, cfg: DetectConfig):
    cols = spike_metrics(m)
    x = np.log1p(m[cols].astype("float64").clip(lower=0))
    if cfg.mode == "chronological":
        hist = x.shift(1).rolling(cfg.history, min_periods=max(12, cfg.history // 4))
        med, q1, q3 = hist.median(), hist.quantile(0.25), hist.quantile(0.75)
    else:
        ref = x[calib]
        med = pd.DataFrame([ref.median()] * len(x), index=x.index)
        q1 = pd.DataFrame([ref.quantile(0.25)] * len(x), index=x.index)
        q3 = pd.DataFrame([ref.quantile(0.75)] * len(x), index=x.index)
    sigma = ((q3 - q1) / 1.349).clip(lower=cfg.sigma_floor)
    z = (x - med) / sigma
    score = z.clip(lower=0).max(axis=1)
    if "volume" in z:                       # a sudden silence is a signal too
        score = np.maximum(score, (-z["volume"]).clip(lower=0))
    return score.fillna(0).to_numpy(), z, np.expm1(med), m[cols].astype("float64")


def novelty_detector(wtc: pd.DataFrame, windows: pd.Series, calib: np.ndarray, cfg: DetectConfig):
    w = wtc.copy()
    if cfg.mode == "chronological":
        w["prior"] = w.groupby("template_id", observed=True)["n"].cumsum() - w["n"]
    else:
        ref_w = set(windows[calib])
        ref_counts = w[w["window"].isin(ref_w)].groupby("template_id", observed=True)["n"].sum()
        w["prior"] = w["template_id"].map(ref_counts).fillna(0)
    w["is_rare"] = w["prior"] < cfg.rare_prior
    w["is_new"] = w["prior"] == 0
    rare = w[w["is_rare"]]
    per = rare.groupby("window").agg(rare_lines=("n", "sum"), new_templates=("is_new", "sum"))
    per = per.reindex(windows).fillna(0)
    score = np.log1p(per["rare_lines"].to_numpy()) + per["new_templates"].to_numpy()
    return score, rare[["window", "template_id", "n", "prior", "is_new"]]


def error_detector(wtc: pd.DataFrame, windows: pd.Series, calib: np.ndarray, error_templates: set):
    """Max surprise over the error templates present in each window (0 when there are none)."""
    calib_w = set(windows[calib])
    err = wtc[wtc["template_id"].isin(error_templates)]
    chron = err[err["window"].isin(calib_w)].groupby("template_id", observed=True)["window"].nunique() / max(len(calib_w), 1)
    err = err.assign(chronicity=err["template_id"].map(chron).fillna(0.0))
    err["surprise"] = -np.log10(err["chronicity"] + 1 / (len(calib_w) + 1))
    score = err.groupby("window")["surprise"].max().reindex(windows).fillna(0.0).to_numpy()
    return score, err[["window", "template_id", "n", "chronicity", "surprise"]]


def mix_detector(wtc: pd.DataFrame, windows: pd.Series, calib: np.ndarray, cfg: DetectConfig):
    calib_w = set(windows[calib])
    top = (wtc[wtc["window"].isin(calib_w)].groupby("template_id", observed=True)["n"].sum()
           .sort_values(ascending=False).head(cfg.top_k).index)
    sub = wtc[wtc["template_id"].isin(top)]
    X = (sub.pivot_table(index="window", columns="template_id", values="n", aggfunc="sum", fill_value=0, observed=True)
            .reindex(index=windows, columns=top, fill_value=0))
    obs = X.astype("float32").reset_index(drop=True)
    X = np.log1p(obs)
    Xc = X[calib]
    iso = IsolationForest(n_estimators=200, max_samples=min(4096, len(Xc)), random_state=0).fit(Xc.to_numpy())
    score = -iso.score_samples(X.to_numpy())
    med = Xc.median()
    sigma = ((Xc.quantile(0.75) - Xc.quantile(0.25)) / 1.349).clip(lower=cfg.sigma_floor)
    dev = (X - med) / sigma
    return score, dev, np.expm1(med), obs


# ---- ensemble ---------------------------------------------------------------
def percentile(calib_scores: np.ndarray, scores: np.ndarray) -> np.ndarray:
    ref = np.sort(calib_scores)
    return np.searchsorted(ref, scores, side="right") / len(ref)


def surprise(p: np.ndarray, n_calib: int) -> np.ndarray:
    return -np.log10(np.clip(1 - p, 1 / (n_calib + 1), 1))


@dataclass
class Detection:
    scores: pd.DataFrame      # one row per window: raw scores, percentiles, ensemble, flag
    threshold: float
    spike_z: pd.DataFrame       # rows aligned with `scores`
    spike_base: pd.DataFrame
    spike_obs: pd.DataFrame
    mix_dev: pd.DataFrame
    mix_base: pd.Series
    mix_obs: pd.DataFrame
    rare: pd.DataFrame
    errors: pd.DataFrame        # error templates per window with chronicity / surprise
    wtc: pd.DataFrame           # window x template counts (with alert counts, for evaluation only)


def detect(metrics: pd.DataFrame, events: pd.DataFrame, templates: pd.DataFrame, ds, cfg: DetectConfig) -> Detection:
    m = metrics[metrics["service"] == "ALL"].sort_values("window").reset_index(drop=True)
    windows = m["window"]
    calib = calibration_mask(windows, events, ds, cfg)
    wtc = window_template_counts(events, cfg.window)

    raw = {}
    raw["spike"], z, base, obs = spike_detector(m, calib, cfg)
    raw["novelty"], rare = novelty_detector(wtc, windows, calib, cfg)
    raw["mix"], dev, mix_base, mix_obs = mix_detector(wtc, windows, calib, cfg)
    error_templates = set(templates.loc[templates["max_severity"] >= 2, "template_id"])
    raw["error"], errors = error_detector(wtc, windows, calib, error_templates)

    out = pd.DataFrame({"window": windows, "segment": m["segment"], "split": split_labels(windows, calib, cfg),
                        "volume": m["volume"], "n_error_fatal": m["n_error"] + m["n_fatal"],
                        "gt_has_alert": m["gt_has_alert"].astype(bool), "gt_n_alerts": m["gt_n_alerts"]})
    n_cal = int(calib.sum())
    surp = []
    for d in DETECTORS:
        out[f"{d}_score"] = raw[d]
        out[f"{d}_pct"] = percentile(raw[d][calib], raw[d])
        if d in BEHAVIOUR:
            surp.append(surprise(out[f"{d}_pct"].to_numpy(), n_cal))
    out["behaviour_score"] = np.mean(surp, axis=0)
    out["score"] = out["behaviour_score"] + out["error_score"]
    threshold = float(np.quantile(out.loc[calib, "score"], cfg.flag_quantile))
    out["flag"] = out["score"] >= threshold
    out["n_fired"] = sum(fired_mask(out, d).astype(int) for d in DETECTORS)
    return Detection(out, threshold, z, base, obs, dev, mix_base, mix_obs, rare, errors, wtc)


def fired_mask(df: pd.DataFrame, d: str) -> pd.Series:
    """A detector 'fires' at its calibration p99; the error detector when the error template
    appears in fewer than 1% of baseline windows (surprise >= 2)."""
    return df["error_score"] >= 2.0 if d == "error" else df[f"{d}_pct"] >= 0.99


# ---- episodes & evidence ----------------------------------------------------
def merge_runs(times: pd.Series, window: str, gap: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Merge sorted window starts into [start, end) runs when closer than `gap` windows."""
    if times.empty:
        return []
    w = pd.Timedelta(window)
    t = times.sort_values().reset_index(drop=True)
    breaks = t.diff() > w * gap
    runs = []
    for _, g in t.groupby(breaks.cumsum()):
        runs.append((g.iloc[0], g.iloc[-1] + w))
    return runs


def _scope(ev: pd.DataFrame, col: str, k: int = 3) -> list[dict]:
    s = ev[col].dropna().astype(str)
    s = s[~s.str.upper().isin(["-", "", "UNKNOWN", "SYSTEM", "NULL", "NONE", "NAN"])]
    return [{"name": n, "lines": int(c)} for n, c in s.value_counts().head(k).items()]


def build_episodes(det: Detection, events: pd.DataFrame, templates: pd.DataFrame, cfg: DetectConfig,
                   entity_name: str, group_name: str) -> list[dict]:
    s = det.scores
    tpl = templates.set_index("template_id")
    runs = merge_runs(s.loc[s["flag"], "window"], cfg.window, cfg.merge_gap)
    ts = events["ts"].to_numpy()
    episodes = []
    for i, (start, end) in enumerate(runs, 1):
        inside = s[(s["window"] >= start) & (s["window"] < end)]
        flagged = inside[inside["flag"]]
        peak_i = flagged["score"].idxmax()
        peak = s.loc[peak_i]
        fired = [d for d in DETECTORS if fired_mask(flagged, d).any()]

        # spike evidence at the peak window
        zrow = det.spike_z.loc[peak_i].dropna().sort_values(ascending=False)
        spikes = []
        for metric, zv in zrow.items():
            if abs(zv) < 3 or len(spikes) >= 4:
                continue
            obs = float(det.spike_obs.at[peak_i, metric])
            spikes.append({"metric": metric, "label": METRIC_LABELS.get(metric, metric.replace("cat_", "").replace("_", " ").replace("vm ", "VM ").replace("api ", "API ").capitalize().replace("Vm ", "VM ").replace("Api ", "API ") + " events"),
                           "observed": round(obs, 1), "baseline": round(float(det.spike_base.loc[peak_i, metric]), 1),
                           "z": round(float(zv), 1)})
        vol_z = det.spike_z.loc[peak_i].get("volume", np.nan)
        if pd.notna(vol_z) and vol_z <= -3:
            spikes.append({"metric": "volume", "label": "log volume (drop)", "z": round(float(vol_z), 1),
                           "observed": round(float(det.spike_obs.at[peak_i, "volume"]), 1),
                           "baseline": round(float(det.spike_base.loc[peak_i, "volume"]), 1)})

        # novel / rare templates during the episode
        r = det.rare[(det.rare["window"] >= start) & (det.rare["window"] < end)]
        r = r.groupby("template_id", observed=True).agg(lines=("n", "sum"), prior=("prior", "min"),
                                                         new=("is_new", "max")).reset_index()
        r = r.sort_values(["new", "lines"], ascending=False).head(5)
        novel = [{"template_id": t, "pattern": tpl.at[t, "pattern"], "category": tpl.at[t, "category"],
                  "lines": int(n), "seen_before": int(p), "new": bool(nw)}
                 for t, n, p, nw in r[["template_id", "lines", "prior", "new"]].itertuples(index=False)]

        # unusual error templates during the episode
        er = det.errors[(det.errors["window"] >= start) & (det.errors["window"] < end)]
        er = (er.groupby("template_id", observed=True).agg(lines=("n", "sum"), chronicity=("chronicity", "first"),
                                                            surprise=("surprise", "first"))
                .reset_index().sort_values(["surprise", "lines"], ascending=False))
        unusual_errors = [{"template_id": t, "pattern": tpl.at[t, "pattern"], "category": tpl.at[t, "category"],
                           "lines": int(n), "baseline_share": round(float(c), 5), "surprise": round(float(sp), 2)}
                          for t, n, c, sp in er[er["surprise"] >= 2][["template_id", "lines", "chronicity", "surprise"]]
                          .head(5).itertuples(index=False)]

        # mix deviations at the peak window
        drow = det.mix_dev.loc[peak_i]
        mix = []
        for t in drow.abs().sort_values(ascending=False).head(6).index:
            if abs(drow[t]) < 3 or len(mix) >= 3:
                continue
            mix.append({"template_id": t, "pattern": tpl.at[t, "pattern"],
                        "direction": "surge" if drow[t] > 0 else "silent",
                        "observed": round(float(det.mix_obs.at[peak_i, t]), 1),
                        "baseline": round(float(det.mix_base[t]), 1), "z": round(float(drow[t]), 1)})

        # scope from the raw events in the episode
        lo, hi = np.searchsorted(ts, np.datetime64(start)), np.searchsorted(ts, np.datetime64(end))
        ev = events.iloc[lo:hi]
        sev = ev["severity"].value_counts().to_dict() if len(ev) else {}
        ep = {
            "id": f"A{i:04d}", "start": start, "end": end, "n_windows": int(len(inside)),
            "n_flagged": int(len(flagged)), "peak_window": peak.window, "peak_score": round(float(peak.score), 2),
            "severity": "high" if peak.score >= det.threshold * 1.6 or len(fired) >= 3 else
                        "medium" if peak.score >= det.threshold * 1.25 or len(fired) >= 2 else "low",
            "detectors": fired, "split": str(inside["split"].iloc[-1]),
            "lines": int(len(ev)), "error_lines": int(sum(v for k, v in sev.items() if k >= 2)),
            "unusual_errors": unusual_errors, "spikes": spikes, "novel_templates": novel, "mix": mix,
            "top_entities": _scope(ev, "entity"), "top_groups": _scope(ev, "group"),
            "top_services": _scope(ev, "service"),
            # evaluation only - never used by the detectors
            "gt_overlap": bool(inside["gt_has_alert"].any()),
        }
        ep["summary"] = summarize(ep, entity_name, group_name)
        episodes.append(ep)
    return episodes


def _lines(n: int) -> str:
    return f"{n:,} line" + ("" if n == 1 else "s")


def summarize(ep: dict, entity_name: str, group_name: str) -> str:
    """One-paragraph explanation built only from the episode's evidence."""
    parts = []
    if ep.get("unusual_errors"):
        u = ep["unusual_errors"][0]
        share = u["baseline_share"]
        how = "never seen in the baseline" if share == 0 else f"normally in {share:.2%} of windows"
        parts.append(f"unusual error “{u['pattern'][:70]}” ({_lines(u['lines'])}, {how})")
    if ep["spikes"]:   # lead with the most specific spike; raw volume only if nothing else moved
        s = next((x for x in ep["spikes"] if x["metric"] != "volume"), ep["spikes"][0])
        verb = "dropped to" if s["observed"] < s["baseline"] else "reached"
        parts.append(f"{s['label']} {verb} {s['observed']:,.0f} against a typical {s['baseline']:,.0f}")
    if ep["novel_templates"] and len(parts) < 2:
        n = ep["novel_templates"][0]
        what = "a never-seen pattern" if n["new"] else f"a rare pattern (seen {n['seen_before']}x before)"
        parts.append(f"{what} appeared: “{n['pattern'][:70]}” ({_lines(n['lines'])})")
    if ep["mix"] and len(parts) < 2:
        x = ep["mix"][0]
        verb = "surged" if x["direction"] == "surge" else "went silent"
        parts.append(f"“{x['pattern'][:60]}” {verb}")
    body = "; ".join(parts) if parts else "the event mix deviated from its baseline"
    text = body[:1].upper() + body[1:] + "."
    if ep["top_groups"]:
        text += f" Most lines came from {group_name} {ep['top_groups'][0]['name']}"
        if ep["top_entities"]:
            text += f"; most affected {entity_name}: {ep['top_entities'][0]['name']}"
        text += "."
    return text
