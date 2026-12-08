"""Milestone 1 pipeline: ingest -> parse -> categorize -> metrics -> profile.

Usage:
    python -m logpulse.pipeline --dataset bgl          # full BGL (4.7M lines)
    python -m logpulse.pipeline --dataset openstack    # OpenStack (208k lines)
    python -m logpulse.pipeline --dataset bgl_sample   # BGL 2k sample
    python -m logpulse.pipeline --all                  # everything
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .config import DATASETS, processed
from .ingest import line_offsets, load_dataset
from .metrics import build_metrics
from .profile import build_insights, build_profile
from .taxonomy import tag_templates
from .templates import mine_templates


def _step(name: str, t0: float) -> None:
    print(f"  [{time.perf_counter() - t0:6.1f}s] {name}", flush=True)


def run(key: str) -> dict:
    ds = DATASETS[key]
    print(f"\nLogPulse M1 pipeline - {ds.title}")
    t0 = time.perf_counter()

    events = load_dataset(ds)
    fidx, offs = line_offsets(list(ds.files))
    np.savez(processed("line_offsets.npz", key), file_idx=fidx, offsets=offs)
    _step(f"ingested {len(events):,} lines", t0)

    events["template_id"], templates = mine_templates(events)
    _step(f"mined {len(templates):,} templates", t0)

    templates = tag_templates(templates)
    tpl = templates.set_index("template_id")
    events["category"] = events["template_id"].map(tpl["category"])
    events["is_key_event"] = events["template_id"].map(tpl["is_key_event"])
    _step("tagged key-event categories", t0)

    metrics = build_metrics(events, templates, ds.window, ds.max_gap)
    _step(f"built metrics: {len(metrics):,} rows ({ds.window} windows)", t0)

    profile = build_profile(events, templates, metrics, ds)
    insights = build_insights(events, templates, metrics, ds)
    _step("profiled dataset", t0)

    events.to_parquet(processed("events.parquet", key), index=False)
    templates.to_parquet(processed("templates.parquet", key), index=False)
    metrics.to_parquet(processed("metrics.parquet", key), index=False)
    processed("profile.json", key).write_text(json.dumps(profile, indent=2, default=str))
    processed("insights_m1.json", key).write_text(json.dumps(insights, indent=2, default=str))
    _step(f"saved artefacts to {processed('', key)}", t0)

    print("Key findings:")
    for f in insights["findings"]:
        print(" -", f)
    return profile


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), default="bgl")
    ap.add_argument("--all", action="store_true", help="run every dataset")
    args = ap.parse_args()
    for k in (DATASETS if args.all else [args.dataset]):
        run(k)
