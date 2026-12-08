"""Step 5 - dataset profile and Milestone-1 insights (exploration findings).

Dataset-agnostic: findings are generated from the common schema, with the
dataset's own vocabulary (node/rack for BGL, VM instance/module for OpenStack).
"""
from __future__ import annotations

import pandas as pd

from .config import Dataset

_NO_ENTITY = {"-", "NULL", "UNKNOWN_LOCATION", "UNKNOWN", "SYSTEM", ""}


def _top(series: pd.Series, n: int = 10) -> list[dict]:
    vc = series.value_counts().head(n)
    total = len(series)
    return [{"name": str(k), "count": int(v), "share": round(v / total, 4)} for k, v in vc.items()]


def build_profile(events: pd.DataFrame, templates: pd.DataFrame, metrics: pd.DataFrame, ds: Dataset) -> dict:
    n = len(events)
    ts_min, ts_max = events["ts"].min(), events["ts"].max()
    singletons = int((templates["count"] == 1).sum())
    ent = events.loc[~events["entity"].isin(_NO_ENTITY), "entity"]
    grp = events.loc[~events["group"].isin(_NO_ENTITY), "group"]
    lat = events["latency_ms"].dropna()
    return {
        "dataset": ds.title,
        "dataset_key": ds.key,
        "notes": ds.notes,
        "entity_name": ds.entity_name,
        "group_name": ds.group_name,
        "window": ds.window,
        "lines": int(n),
        "malformed_lines": int(events["malformed"].sum()),
        "time_start": str(ts_min),
        "time_end": str(ts_max),
        "days": round((ts_max - ts_min).total_seconds() / 86400, 2),
        "services": _top(events["service"], 20),
        "levels": _top(events["level"], 10),
        "n_entities": int(ent.nunique()),
        "n_groups": int(grp.nunique()),
        "n_templates": int(len(templates)),
        "parse_coverage": round((n - singletons) / n, 4),
        "compression_ratio": round(n / len(templates), 1),
        "n_windows": int(metrics["window"].nunique()),
        "latency": ({"samples": int(len(lat)), "p50_ms": round(float(lat.median()), 1),
                     "p95_ms": round(float(lat.quantile(0.95)), 1), "max_ms": round(float(lat.max()), 1)}
                    if len(lat) else None),
        "ground_truth": {
            "alert_lines": int(events["is_alert"].sum()),
            "alert_share": round(float(events["is_alert"].mean()), 4),
            "alert_categories": _top(events.loc[events["is_alert"], "label"], 15),
            "alert_entities": int(events.loc[events["is_alert"], "entity"].nunique()),
        },
    }


def _service_finding(err_by_svc: pd.DataFrame, events: pd.DataFrame) -> str:
    known = err_by_svc.drop(index=["UNKNOWN"], errors="ignore")
    only_err = known.index[(known["error_rate"] >= 0.999) & (known["volume"] > 0)].tolist()
    mixed = known[(known["error_rate"] < 0.999) & (known["volume"] >= 1000)]
    share = events["service"].value_counts(normalize=True)
    parts = []
    if only_err:
        parts.append(f"{', '.join(only_err)} log only at error level or above (every line is a failure report)")
    if len(mixed) and mixed["error_rate"].iloc[0] > 0:
        parts.append(f"among mixed-severity services {mixed.index[0]} is most error-prone "
                     f"({mixed['error_rate'].iloc[0]:.1%} error lines)")
    parts.append(f"{share.index[0]} dominates volume with {share.iloc[0]:.1%} of all lines")
    text = "; ".join(parts) + "."
    return text[0].upper() + text[1:]


def build_insights(events: pd.DataFrame, templates: pd.DataFrame, metrics: pd.DataFrame, ds: Dataset) -> dict:
    """Auto-generated, evidence-backed findings from exploration."""
    t = templates
    allm = metrics[metrics["service"] == "ALL"].set_index("window")
    svc = metrics[metrics["service"] != "ALL"]

    key = t[t["is_key_event"]]
    key_by_cat = key.groupby("category")["count"].sum().sort_values(ascending=False)

    err_by_svc = svc.groupby("service")[["volume", "n_error", "n_fatal"]].sum()
    err_by_svc["error_rate"] = (err_by_svc["n_error"] + err_by_svc["n_fatal"]) / err_by_svc["volume"].clip(lower=1)
    err_by_svc = err_by_svc.sort_values("error_rate", ascending=False)

    errs = allm["n_error"] + allm["n_fatal"]
    active = errs[errs > 0]
    burst_windows = errs.sort_values(ascending=False).head(5)

    bad = events[events["severity"] >= 2]
    top_groups = _top(bad.loc[~bad["group"].isin(_NO_ENTITY), "group"], 5)
    top_entities = _top(bad.loc[~bad["entity"].isin(_NO_ENTITY), "entity"], 5)

    # Is ground truth just "severity is high"? (justifies a learned, multi-signal approach)
    high = events["severity"] >= 2
    alerts = events["is_alert"]
    high_that_are_alerts = float(alerts[high].mean()) if high.any() else 0.0
    alerts_that_are_high = float(high[alerts].mean()) if alerts.any() else 0.0
    pure = float(((t["alert_share"] == 0) | (t["alert_share"] == 1)).mean())

    findings = [
        f"{len(events):,} log lines collapse into {len(t):,} templates "
        f"({len(events) / len(t):,.0f}x compression) - the system speaks a small, learnable vocabulary.",
        f"Top 10 templates cover {t['count'].head(10).sum() / len(events):.1%} of all lines; "
        f"{int((t['count'] <= 5).sum())} templates are rare (<=5 occurrences) - rare templates are prime novelty signals.",
        _service_finding(err_by_svc, events),
    ]
    if len(active):
        peak, med = int(errs.max()), max(int(active.median()), 1)
        if peak >= 5 * med:
            findings.append(
                f"Errors are bursty: the peak {ds.window} window has {peak:,} error lines vs a median of {med:,} "
                f"in active windows - incidents arrive as storms, not trickles.")
        else:
            findings.append(
                f"Errors are rare: only {int(errs.sum()):,} error-level lines in {len(active):,} of "
                f"{len(errs):,} windows - failures here hide in INFO-level behaviour, not in error counts.")
    if alerts.any():
        false_alarm = 1 - high_that_are_alerts
        missed = 1 - alerts_that_are_high
        if missed > 0.5 and false_alarm > 0.5:
            findings.append(
                f"Severity is blind here: {missed:.1%} of anomalous lines are logged below ERROR, and "
                f"{false_alarm:.1%} of ERROR-or-worse lines are not anomalies - severity filters both miss the "
                f"faults and raise false alarms, so LogPulse must learn behavioural signals (latency, sequences, rates).")
        elif missed > false_alarm:
            findings.append(
                f"Severity alone misses the faults: {missed:.1%} of anomalous lines are logged below ERROR level - "
                f"an error-level filter would miss them, so LogPulse must learn behavioural signals.")
        else:
            findings.append(
                f"Severity alone over-alerts: {false_alarm:.1%} of error-or-worse lines are NOT real anomalies - "
                f"alerting on severity would be mostly false alarms, so LogPulse must learn multi-signal patterns.")
    findings.append(f"{pure:.1%} of templates are purely normal or purely anomalous - templates are a strong "
                    f"signal for detection.")
    if top_groups:
        findings.append(f"Error hotspot: {ds.group_name} {top_groups[0]['name']} produces the most error lines "
                        f"({top_groups[0]['share']:.1%} of errors).")
    lat = events["latency_ms"].dropna()
    if len(lat):
        lat_ok = events.loc[~alerts, "latency_ms"].dropna()
        lat_bad = events.loc[alerts, "latency_ms"].dropna()
        msg = (f"Latency is available on {len(lat):,} lines: p50 {lat.median():,.0f} ms, p95 "
               f"{lat.quantile(0.95):,.0f} ms")
        if len(lat_bad) and len(lat_ok):
            msg += (f"; requests on faulty {ds.entity_name}s have p95 {lat_bad.quantile(0.95):,.0f} ms vs "
                    f"{lat_ok.quantile(0.95):,.0f} ms normally")
        findings.append(msg + " - a direct early-warning signal.")

    return {
        "findings": findings,
        "key_events_by_category": {k: int(v) for k, v in key_by_cat.items()},
        "error_rate_by_service": [
            {"service": s, "volume": int(r.volume), "errors": int(r.n_error + r.n_fatal),
             "error_rate": round(float(r.error_rate), 4)}
            for s, r in err_by_svc.iterrows()
        ],
        "top_burst_windows": [{"window": str(w), "error_lines": int(v)} for w, v in burst_windows.items()],
        "top_error_groups": top_groups,
        "top_error_entities": top_entities,
        "label_vs_severity": {
            "high_severity_lines_that_are_alerts": round(high_that_are_alerts, 4),
            "alerts_that_are_high_severity": round(alerts_that_are_high, 4),
        },
        "pure_template_share": round(pure, 4),
    }
