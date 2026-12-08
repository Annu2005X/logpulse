"""Parsing accuracy vs Loghub ground-truth templates (the *_2k samples).

Grouping Accuracy (GA), the standard log-parsing metric (Zhu et al., ICSE-SEIP
2019): a line is correct if the set of lines grouped with it by our parser is
exactly the set grouped with it in the ground truth.

Usage: python -m logpulse.evaluate_parsing   (evaluates every dataset with ground truth)
"""
from __future__ import annotations

import json

import pandas as pd

from .config import DATASETS, processed
from .ingest import load_dataset
from .templates import mine_templates


def grouping_accuracy(truth: pd.Series, pred: pd.Series) -> float:
    df = pd.DataFrame({"t": truth.values, "p": pred.values})
    truth_sizes = df["t"].value_counts()
    correct = 0
    for _, grp in df.groupby("p"):
        ids = grp["t"].unique()
        if len(ids) == 1 and truth_sizes[ids[0]] == len(grp):
            correct += len(grp)
    return correct / len(df)


def evaluate(key: str) -> dict | None:
    ds = DATASETS[key]
    if not ds.structured_2k or not ds.structured_2k.exists():
        return None
    events = load_dataset(ds, [ds.sample_2k]).sort_values("line_id").reset_index(drop=True)
    tid, _ = mine_templates(events)
    truth = pd.read_csv(ds.structured_2k)["EventId"]
    result = {
        "dataset": f"{ds.sample_2k.name} (Loghub ground truth)",
        "lines": len(events),
        "truth_templates": int(truth.nunique()),
        "our_templates": int(tid.nunique()),
        "grouping_accuracy": round(grouping_accuracy(truth, tid), 4),
    }
    processed("parsing_eval.json", key).write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    for k in DATASETS:
        r = evaluate(k)
        if r:
            print(k, json.dumps(r))
