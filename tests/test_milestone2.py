"""Milestone 2 unit tests: detector building blocks on small synthetic data."""
import numpy as np
import pandas as pd

from logpulse.detect import error_detector, merge_runs, percentile, surprise
from logpulse.instances import instance_analysis


def test_merge_runs_joins_close_windows_and_splits_far_ones():
    t = pd.Series(pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:05", "2024-01-01 00:15", "2024-01-01 02:00"]))
    runs = merge_runs(t, "5min", gap=3)
    assert len(runs) == 2
    assert runs[0] == (pd.Timestamp("2024-01-01 00:00"), pd.Timestamp("2024-01-01 00:20"))
    assert runs[1][0] == pd.Timestamp("2024-01-01 02:00")


def test_percentile_and_surprise_are_monotonic():
    calib = np.arange(100, dtype=float)
    p = percentile(calib, np.array([-1.0, 50.0, 99.0, 1000.0]))
    assert list(p) == [0.0, 0.51, 1.0, 1.0]
    s = surprise(p, 100)
    assert np.all(np.diff(s) >= 0) and s[-1] <= -np.log10(1 / 101) + 1e-9


def test_error_detector_scores_chronic_errors_low_and_rare_errors_high():
    windows = pd.Series(pd.date_range("2024-01-01", periods=100, freq="5min"))
    calib = np.zeros(100, bool); calib[:80] = True
    rows = [{"window": w, "template_id": "T_CHRONIC", "n": 3, "n_alert": 0} for w in windows]      # every window
    rows += [{"window": windows[90], "template_id": "T_RARE", "n": 1, "n_alert": 1}]               # never in baseline
    wtc = pd.DataFrame(rows)
    score, errs = error_detector(wtc, windows, calib, {"T_CHRONIC", "T_RARE"})
    assert score[10] < 0.1                       # chronic background error -> ~0
    assert score[90] > 1.9                       # unseen error -> ~log10(81)
    assert errs.loc[errs["template_id"] == "T_RARE", "chronicity"].iloc[0] == 0


def _instance_events():
    rows, line = [], 0
    def lifecycle(ent, t0, file_idx, slow=0.0):
        nonlocal line
        steps = [("T1", 0.0), ("T2", 1.0), ("T3", 2.0 + slow), ("T4", 3.0 + slow)]
        for tpl, dt in steps:
            rows.append({"line_id": line, "ts": t0 + pd.Timedelta(seconds=dt), "entity": ent, "template_id": tpl,
                         "file_idx": file_idx, "latency_ms": np.nan, "is_alert": ent == "bad"})
            line += 1
    base = pd.Timestamp("2024-01-01")
    lifecycle("edge", base, 0)                                    # starts at the file boundary
    for i in range(60):
        lifecycle(f"ref{i}", base + pd.Timedelta(minutes=2 + i), 0)
    lifecycle("tail", base + pd.Timedelta(minutes=70), 0)           # keeps file 0 open past the last ref
    t1 = base + pd.Timedelta(days=1)
    lifecycle("open", t1, 1)
    for i in range(20):
        lifecycle(f"ok{i}", t1 + pd.Timedelta(minutes=2 + i), 1)
    lifecycle("bad", t1 + pd.Timedelta(minutes=30), 1, slow=40.0)  # stalls 40 s between T2 and T3
    lifecycle("close", t1 + pd.Timedelta(minutes=40), 1)
    tpls = pd.DataFrame({"template_id": ["T1", "T2", "T3", "T4"], "pattern": ["a", "b", "c", "d"]})
    return pd.DataFrame(rows), tpls


def test_instance_detector_flags_stalled_lifecycle_with_step_evidence():
    events, tpls = _instance_events()
    inst, summary = instance_analysis(events, tpls, reference_files=(0,))
    bad = inst.set_index("entity").loc["bad"]
    assert bad["flag"]
    signals = {e["signal"] for e in bad["evidence"]}
    assert "Stalled lifecycle step" in signals and "Lifecycle duration" in signals
    assert summary["true_positives"] == 1 and summary["faulty_ranks"] == [1]


def test_instance_cut_by_file_boundary_is_not_judged_on_shape():
    events, tpls = _instance_events()
    events = events[~((events["entity"] == "edge") & events["template_id"].isin(["T3", "T4"]))]  # truncated
    inst, _ = instance_analysis(events, tpls, reference_files=(0,))
    edge = inst.set_index("entity").loc["edge"]
    assert not edge["complete"] and not edge["flag"]
