"""Step 4 - baseline metrics per service per time window (dataset-agnostic).

Output feeds Day-1 anomaly detection and Day-2 prediction. Columns prefixed
``gt_`` are ground truth and must NEVER be used as features (evaluation only).
"""
from __future__ import annotations

import pandas as pd

from .taxonomy import CATEGORIES

CAT_COLS = [f"cat_{c}" for c in CATEGORIES if c != "other"]


def _segments(active: pd.DatetimeIndex, window: str, max_gap: str) -> pd.DataFrame:
    """Contiguous collection segments: system-wide silence > max_gap splits segments."""
    active = active.sort_values()
    new_seg = active.to_series().diff() > pd.Timedelta(max_gap)
    seg_id = new_seg.cumsum().to_numpy()
    rows = []
    for s in pd.unique(seg_id):
        w = active[seg_id == s]
        rows.append(pd.DataFrame({"window": pd.date_range(w.min(), w.max(), freq=window), "segment": int(s)}))
    return pd.concat(rows, ignore_index=True)


# Resource usage reported inside log messages (OpenStack resource tracker: host usage at each claim).
RESOURCE_RE = {
    "res_mem_used_mb": r"Total memory: [\d.]+ MB, used: ([\d.]+) MB",
    "res_disk_used_gb": r"Total disk: [\d.]+ GB, used: ([\d.]+) GB",
    "res_vcpu_used": r"Total vcpu: [\d.]+ VCPU, used: ([\d.]+) VCPU",
}


def resource_usage(events: pd.DataFrame) -> pd.DataFrame:
    """Numeric resource readings found in messages; empty columns when a dataset has none."""
    out = pd.DataFrame(index=events.index, columns=list(RESOURCE_RE), dtype="float64")
    cand = events["message"].str.contains("used: ", regex=False, na=False)
    msg = events.loc[cand, "message"]
    for col, rx in RESOURCE_RE.items():
        out.loc[cand, col] = msg.str.extract(rx, expand=False).astype("float64")
    return out


def build_metrics(events: pd.DataFrame, templates: pd.DataFrame, window: str, max_gap: str = "1D") -> pd.DataFrame:
    cols = ["ts", "service", "severity", "entity", "group", "template_id", "is_alert", "latency_ms", "status_code"]
    e = events[cols].copy()
    res = resource_usage(events)
    res_cols = [c for c in res.columns if res[c].notna().any()]
    e[res_cols] = res[res_cols]
    e["window"] = e["ts"].dt.floor(window)

    tpl = templates.set_index("template_id")
    e["category"] = e["template_id"].map(tpl["category"]).fillna("other")
    e["is_new_template"] = e["ts"].eq(e["template_id"].map(tpl["first_seen"]))
    e["is_warning"] = e["severity"] == 1
    e["is_error"] = e["severity"] == 2
    e["is_fatal"] = e["severity"] == 3
    status = e["status_code"].astype("float32")
    e["is_http_4xx"] = status.between(400, 499)
    e["is_http_5xx"] = status.between(500, 599)
    has_latency = e["latency_ms"].notna().any()

    # Duplicate rows as service="ALL" for a system-wide view.
    e = pd.concat([e, e.assign(service="ALL")], ignore_index=True)

    g = e.groupby(["window", "service"], observed=True)
    m = pd.DataFrame({
        "volume": g.size(),
        "n_warning": g["is_warning"].sum(),
        "n_error": g["is_error"].sum(),
        "n_fatal": g["is_fatal"].sum(),
        "n_templates": g["template_id"].nunique(),
        "n_new_templates": g["is_new_template"].sum(),
        "n_entities": g["entity"].nunique(),
        "n_groups": g["group"].nunique(),
        "n_http_4xx": g["is_http_4xx"].sum(),
        "n_http_5xx": g["is_http_5xx"].sum(),
        "gt_n_alerts": g["is_alert"].sum(),
    })
    if has_latency:
        m["latency_p50_ms"] = g["latency_ms"].median()
        m["latency_p95_ms"] = g["latency_ms"].quantile(0.95)
        m["n_latency_samples"] = g["latency_ms"].count()
    for c in res_cols:          # peak usage reported in the window
        m[c] = g[c].max()

    cats = (e.groupby(["window", "service", "category"], observed=True).size()
              .unstack("category", fill_value=0))
    cats.columns = [f"cat_{c}" for c in cats.columns]
    m = m.join(cats)

    # Complete grid inside each collection segment: silence is information (a service
    # going quiet matters), but a gap in log collection is not data and is excluded.
    segs = _segments(pd.DatetimeIndex(e["window"].unique()), window, max_gap)
    services = sorted(e["service"].unique())
    full_idx = pd.MultiIndex.from_product([segs["window"], services], names=["window", "service"])
    m = m.reindex(full_idx)

    for col in CAT_COLS:
        if col not in m:
            m[col] = 0
    float_cols = [c for c in ("latency_p50_ms", "latency_p95_ms", *res_cols) if c in m]
    count_cols = [c for c in m.columns if c not in float_cols]
    m[count_cols] = m[count_cols].fillna(0).astype("int32")
    m["error_rate"] = ((m["n_error"] + m["n_fatal"]) / m["volume"].where(m["volume"] > 0)).fillna(0.0)
    m["gt_has_alert"] = m["gt_n_alerts"] > 0
    m = m.reset_index()
    m["segment"] = m["window"].map(segs.set_index("window")["segment"]).astype("int16")
    return m
