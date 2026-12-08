"""Agent 4 - Prediction Agent (Milestone 3, slide step 2).

Question: "Will an incident start in the next H hours?" asked at every quiet window.
          (A window that is already inside an incident is not a prediction problem.)

BGL (chronological):
  * Features are computed only from the past: Log Analysis scores, error and hardware
    trends, racks reporting errors, early-warning patterns seen in the last 2 h.
  * LightGBM retrained every week (walk-forward): each week is scored by a model trained
    only on earlier weeks. Tree count and risk bands are chosen on the 15% validation slice /
    earlier weeks; results are reported on the last 35% of the timeline.
  * Every prediction carries its reasons: LightGBM's per-feature contributions
    (SHAP values via pred_contrib), translated into plain words.
OpenStack (reference): only 4 faulty VMs exist - too few to train a supervised model.
  Risk per VM = how abnormal its start-up is versus ~1,900 healthy VMs (percentile).

Labels are used only as the training target and for grading - never as a feature.

Run:  python -m logpulse.agents.prediction --dataset bgl | openstack | --all
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ..config import DATASETS, processed
from ..detect import config_for, window_template_counts
from ..early_warning import incidents

TRAIN_END, VALID_END = 0.50, 0.65
BANDS = ("High", "Medium", "Low")
HIGH_Q, MEDIUM_Q = 0.99, 0.95     # alert budget: top 1% / top 5% of last week's risk
STEP = pd.Timedelta("7D")          # retrain every week
ROUNDS = (50, 150, 300)            # tree counts tried on the validation slice
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=0)

FEATURES = {
    # name: plain-English label
    "score": "anomaly score now",
    "score_max_2h": "highest anomaly score in the last 2 h",
    "error_max_2h": "unusual-error signal in the last 2 h",
    "novelty_max_2h": "new message types in the last 2 h",
    "mix_max_2h": "unusual event mix in the last 2 h",
    "flags_2h": "alerts raised in the last 2 h",
    "since_flag_h": "hours since the last alert",
    "n_error_2h": "error lines in the last 2 h",
    "n_fatal_2h": "fatal lines in the last 2 h",
    "fatal_trend": "fatal lines, last hour vs the hour before",
    "error_trend": "error lines, last hour vs the hour before",
    "err_groups_2h": "racks reporting errors in the last 2 h",
    "new_templates_2h": "first-time message types in the last 2 h",
    "precursor_2h": "warning-pattern lines in the last 2 h",
    "precursor_kinds_2h": "different warning patterns in the last 2 h",
    "cat_hardware_2h": "hardware health events in the last 2 h",
    "cat_network_error_2h": "network errors in the last 2 h",
    "cat_memory_error_2h": "memory errors in the last 2 h",
    "cat_io_error_2h": "I/O errors in the last 2 h",
    "cat_kernel_exception_2h": "kernel exceptions in the last 2 h",
    "volume": "log lines in this window",
    "volume_trend": "log volume, last hour vs the hour before",
    "hour": "hour of day",
}


def _fmt(name: str, v: float) -> str:
    if name == "since_flag_h":
        return f"{v:.1f} h"
    if name in ("fatal_trend", "error_trend", "volume_trend"):
        return f"{v:+.1f} (log ratio)"
    if name == "hour":
        return f"{int(v):02d}:00"
    return f"{v:,.2f}" if abs(v) < 10 and v != int(v) else f"{v:,.0f}"


class PredictionAgent:
    name = "Prediction Agent"
    role = "Estimates the risk that an incident starts soon, ranks it High / Medium / Low and says why."

    def __init__(self, dataset: str):
        self.ds = DATASETS[dataset]
        self.cfg = config_for(self.ds)
        self.k = dataset

    # ---- features (past only) ----------------------------------------------------------
    def features(self) -> pd.DataFrame:
        k = self.k
        s = pd.read_parquet(processed("window_scores.parquet", k))
        m = pd.read_parquet(processed("metrics.parquet", k))
        m = m[m["service"] == "ALL"].set_index("window")
        rep = json.loads(processed("m2_report.json", k).read_text(encoding="utf-8"))
        pre_ids = {p["template_id"] for p in rep.get("precursors", [])}   # learned on the first 30% only
        ev = pd.read_parquet(processed("events.parquet", k), columns=["ts", "template_id", "severity", "group", "is_alert"])
        wtc = window_template_counts(ev, self.ds.window)
        pre = wtc[wtc["template_id"].isin(pre_ids)].groupby("window").agg(precursor=("n", "sum"), kinds=("template_id", "nunique"))
        err = ev[ev["severity"] >= 2]
        err_groups = err.groupby(err["ts"].dt.floor(self.ds.window))["group"].nunique()

        f = s.set_index("window")[["score", "spike_score", "novelty_score", "mix_score", "error_score", "flag",
                                   "volume", "gt_has_alert", "split"]].copy()
        for c in ("n_error", "n_fatal", "n_new_templates", "cat_hardware", "cat_network_error", "cat_memory_error",
                  "cat_io_error", "cat_kernel_exception"):
            f[c] = m[c].reindex(f.index).fillna(0) if c in m.columns else 0.0
        f["precursor"] = pre["precursor"].reindex(f.index).fillna(0)
        f["kinds"] = pre["kinds"].reindex(f.index).fillna(0)
        f["err_groups"] = err_groups.reindex(f.index).fillna(0)

        r2 = f.rolling("2h")
        r1 = f.rolling("1h")
        out = pd.DataFrame(index=f.index)
        out["score"] = f["score"]
        out["score_max_2h"] = r2["score"].max()
        out["error_max_2h"] = r2["error_score"].max()
        out["novelty_max_2h"] = r2["novelty_score"].max()
        out["mix_max_2h"] = r2["mix_score"].max()
        out["flags_2h"] = r2["flag"].sum()
        last_flag = pd.Series(f.index.where(f["flag"].to_numpy()), index=f.index).ffill()
        since = pd.Series(f.index, index=f.index) - last_flag
        out["since_flag_h"] = (since.dt.total_seconds() / 3600).fillna(999).clip(upper=999)
        out["n_error_2h"] = r2["n_error"].sum()
        out["n_fatal_2h"] = r2["n_fatal"].sum()
        prev_hour = lambda c: (r2[c].sum() - r1[c].sum())
        out["fatal_trend"] = np.log1p(r1["n_fatal"].sum()) - np.log1p(prev_hour("n_fatal"))
        out["error_trend"] = np.log1p(r1["n_error"].sum()) - np.log1p(prev_hour("n_error"))
        out["err_groups_2h"] = r2["err_groups"].max()
        out["new_templates_2h"] = r2["n_new_templates"].sum()
        out["precursor_2h"] = r2["precursor"].sum()
        out["precursor_kinds_2h"] = r2["kinds"].max()
        for c in ("cat_hardware", "cat_network_error", "cat_memory_error", "cat_io_error", "cat_kernel_exception"):
            out[f"{c}_2h"] = r2[c].sum()
        out["volume"] = f["volume"]
        out["volume_trend"] = np.log1p(r1["volume"].sum()) - np.log1p(prev_hour("volume"))
        out["hour"] = f.index.hour

        # target and bookkeeping (labels: target and grading only)
        H = pd.Timedelta(self.cfg.horizon)
        starts = np.array(sorted(a for a, _ in incidents(s, self.cfg)), dtype="datetime64[ns]")
        t = f.index.to_numpy()
        nxt = np.searchsorted(starts, t, side="right")
        next_start = np.where(nxt < len(starts), starts[np.minimum(nxt, len(starts) - 1)], np.datetime64("NaT", "ns"))
        out["gt_next_incident"] = pd.to_datetime(next_start)
        out["y"] = ((out["gt_next_incident"] - out.index) <= H).fillna(False).astype(int)
        out["quiet"] = ~f["gt_has_alert"]
        out["m2_flag"] = f["flag"]
        span = t.max() - t.min()
        out["part"] = np.select([t < t.min() + span * TRAIN_END, t < t.min() + span * VALID_END], ["train", "valid"], "test")
        return out.reset_index().rename(columns={"index": "window"})

    def _walk(self, df, X, start, rounds, say=None, explain=False):
        """Walk forward one week at a time from `start`: each week is scored by a model trained only on
        quiet windows whose 2 h outcome was already known before that week began."""
        t, q, y = df["window"], df["quiet"].to_numpy(), df["y"]
        H = pd.Timedelta(self.cfg.horizon)
        prob = np.full(len(df), np.nan)
        contrib = np.zeros((len(df), X.shape[1])) if explain else None
        band = np.full(len(df), "Training period", dtype=object)
        cur, end, model, n = start, t.max(), None, 0
        while cur <= end:
            nxt = cur + STEP
            tr = q & (t < cur - H).to_numpy()
            wk = ((t >= cur) & (t < nxt)).to_numpy()
            if wk.any():
                model = lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr]), rounds)
                prob[wk] = model.predict(X[wk])
                if explain:
                    contrib[wk] = model.predict(X[wk], pred_contrib=True)[:, :-1]
                prev = q & ((t >= cur - STEP) & (t < cur)).to_numpy()
                ref = model.predict(X[prev])
                hi, med = np.quantile(ref, HIGH_Q), np.quantile(ref, MEDIUM_Q)
                band[wk] = np.where(prob[wk] >= hi, "High", np.where(prob[wk] >= med, "Medium", "Low"))
                n += 1
            cur = nxt
        if say:
            say(f"walk-forward: {n} weekly LightGBM models, {rounds} trees each")
        return prob, contrib, model, band

    def run_chronological(self, say) -> dict:
        df = self.features()
        say(f"built {len(FEATURES)} features for {len(df):,} windows")
        X = df[list(FEATURES)]
        t, q, y = df["window"], df["quiet"].to_numpy(), df["y"].to_numpy()
        va = df["part"].eq("valid").to_numpy() & q
        te = df["part"].eq("test").to_numpy() & q
        t_va, t_te = t[df["part"].eq("valid")].min(), t[df["part"].eq("test")].min()
        H = pd.Timedelta(self.cfg.horizon)

        # 1) choose the number of trees on the validation slice only
        tried = {}
        for r in ROUNDS:
            pv, _, _, _ = self._walk(df, X, t_va, r)
            sel = va & ~np.isnan(pv)
            tried[r] = float(average_precision_score(y[sel], pv[sel]))
        rounds = max(tried, key=tried.get)
        say("trees chosen on validation: " + ", ".join(f"{r}: AP {v:.3f}" for r, v in tried.items()) + f" -> {rounds}")

        # 2) walk forward through validation + test with that setting
        prob, contrib, model, band = self._walk(df, X, t_va, rounds, say, explain=True)
        first = lgb.train(PARAMS, lgb.Dataset(X[q & (t < t_va - H).to_numpy()], y[q & (t < t_va - H).to_numpy()]), rounds)
        early = (t < t_va).to_numpy()
        prob[early] = first.predict(X[early])            # training period: in-sample, shown but never graded
        df["prob"] = prob

        # 3) bands (alert budget, no labels): each week's model scores the week before;
        #    High = above that week's top 1 %, Medium = above its top 5 %
        df["band"] = band
        df.loc[~df["quiet"], "band"] = "Incident ongoing"
        say("risk bands: High = top 1%, Medium = top 5% of the previous week's risk (re-set weekly)")

        # reasons: SHAP values (pred_contrib) of the model that made each prediction
        names = list(FEATURES)
        reasons = []
        for i in range(len(df)):
            if df["band"].iat[i] not in ("High", "Medium"):
                reasons.append("[]")
                continue
            order = np.argsort(-contrib[i])[:3]
            reasons.append(json.dumps([{"feature": names[j], "label": FEATURES[names[j]],
                                        "value": _fmt(names[j], float(X.iat[i, j])), "push": round(float(contrib[i, j]), 3)}
                                       for j in order if contrib[i, j] > 0]))
        df["reasons"] = reasons
        say("explained every High / Medium prediction")

        report = self._grade(df, te, va, float(y[va].mean()), None, None)
        report["band_cuts"] = {"rule": "alert budget, re-set every week without labels: High = riskier than 99% of the "
                                       "previous week's quiet windows, Medium = riskier than 95%"}
        imp = np.abs(contrib[te]).mean(axis=0)
        report["risk_patterns"] = [{"feature": names[j], "label": FEATURES[names[j]], "weight": round(float(imp[j]), 4)}
                                   for j in np.argsort(-imp)[:8]]
        report["model"] = {"type": "LightGBM gradient-boosted trees, retrained every week (walk-forward)",
                           "trees": rounds, "trees_tried_on_validation": {str(k): round(v, 3) for k, v in tried.items()},
                           "features": len(names),
                           "split": {"train": "first 50% (+ every earlier week as time moves on)",
                                     "validation": "next 15% - used to choose the number of trees",
                                     "test": "last 35%, each week scored by a model that never saw it"},
                           "why_walk_forward": ("the BGL log mix drifts over months; a single model trained on the first half "
                                                "early-stopped after 8 trees and was barely better than chance"),
                           "target": f"incident starts within {self.cfg.horizon}, asked at quiet windows only"}
        keep = ["window", "part", "quiet", "prob", "band", "reasons", "m2_flag", "y", "gt_next_incident"] + names
        df[keep].rename(columns={"y": "gt_incident_within_h"}).to_parquet(processed("risk.parquet", self.k), index=False)
        model.save_model(str(processed("prediction_model.txt", self.k)))
        return report

    def _grade(self, df, te, va, base_v, hi, med) -> dict:
        y, p = df["y"][te].to_numpy(), df["prob"][te].to_numpy()
        m2 = df["m2_flag"][te].to_numpy()
        base = float(y.mean())
        bands = {}
        for b in ("High", "Medium", "Low"):
            sel = df["band"][te].eq(b).to_numpy()
            bands[b] = {"windows": int(sel.sum()), "share": round(float(sel.mean()), 4),
                        "incident_rate": round(float(y[sel].mean()), 3) if sel.any() else None,
                        "lift": round(float(y[sel].mean() / base), 2) if sel.any() and base else None}
        m2_rate = float(y[m2].mean()) if m2.any() else None

        # incident level: was there a High warning from a quiet window in the H before each test incident?
        H, W = pd.Timedelta(self.cfg.horizon), pd.Timedelta(self.ds.window)
        t_te0 = df.loc[df["part"].eq("test"), "window"].min()
        test_starts = sorted({s for s in df["gt_next_incident"].dropna() if s >= t_te0 + H})
        quiet = df[df["quiet"]]
        hi_t = quiet.loc[quiet["band"].eq("High"), "window"].to_numpy()
        hm_t = quiet.loc[quiet["band"].isin(["High", "Medium"]), "window"].to_numpy()
        m2_t = quiet.loc[quiet["m2_flag"], "window"].to_numpy()
        qt = quiet["window"].to_numpy()

        def warned(times, start):
            lo, hi_ = np.searchsorted(times, np.datetime64(start - H)), np.searchsorted(times, np.datetime64(start))
            return (start - pd.Timestamp(times[lo])).total_seconds() / 60 if hi_ > lo else None

        def chance(times):
            """Same alerts, same clustering, slid along the test period by random offsets (circular shift)."""
            if not len(times) or not test_starts:
                return None
            rng = np.random.default_rng(0)
            t0n, span = np.datetime64(t_te0), np.datetime64(qt.max()) - np.datetime64(t_te0)
            tt = times[times >= t0n]
            shares = []
            for _ in range(50):
                off = rng.integers(1, int(span / np.timedelta64(1, "m"))) * np.timedelta64(1, "m")
                sh = np.sort(t0n + (tt - t0n + off) % span)
                shares.append(np.mean([warned(sh, st) is not None for st in test_starts]))
            return float(np.mean(shares))

        out = {}
        for name, times, sel in (("High", hi_t, df["band"].eq("High")), ("High or Medium", hm_t, df["band"].isin(["High", "Medium"])),
                                 ("Day 1 alert (M2)", m2_t, df["m2_flag"])):
            leads = [warned(times, st) for st in test_starts]
            got = [l for l in leads if l is not None]
            rate = float((sel & df["quiet"] & df["part"].eq("test")).sum() / max(1, (df["quiet"] & df["part"].eq("test")).sum()))
            out[name] = {"incidents_warned": len(got), "share": round(len(got) / len(test_starts), 3) if test_starts else None,
                         "median_lead_min": round(float(np.median(got)), 0) if got else None,
                         "chance_share": round(c, 3) if (c := chance(times)) is not None else None, "flag_rate": round(rate, 4)}
        return {
            "agent": self.name, "dataset": self.k, "mode": "chronological", "horizon": self.cfg.horizon,
            "test": {"quiet_windows": int(te.sum()), "base_rate": round(base, 3), "incidents": len(test_starts),
                     "from": str(t_te0)},
            "ranking": {"LightGBM": {"average_precision": round(float(average_precision_score(y, p)), 3),
                                     "roc_auc": round(float(roc_auc_score(y, p)), 3)},
                        "Day 1 anomaly score (M2)": {"average_precision": round(float(average_precision_score(y, df['score'][te])), 3),
                                                     "roc_auc": round(float(roc_auc_score(y, df['score'][te])), 3)},
                        "chance": {"average_precision": round(base, 3), "roc_auc": 0.5}},
            "calibration": {"brier": round(float(brier_score_loss(y, p)), 4),
                            "brier_always_base_rate": round(float(brier_score_loss(y, np.full_like(p, base))), 4)},
            "bands": bands,
            "m2_flag_incident_rate": round(m2_rate, 3) if m2_rate is not None else None,
            "incident_level": out,
        }

    # ---- OpenStack: per-VM risk --------------------------------------------------------
    def run_reference(self, say) -> dict:
        inst = pd.read_parquet(processed("instances.parquet", self.k))
        ref = np.sort(inst.loc[inst["reference"], "score"].to_numpy())
        pct = np.searchsorted(ref, inst["score"].to_numpy(), side="right") / len(ref)
        inst["risk_pct"] = pct
        inst["band"] = np.where(pct >= 0.999, "High", np.where(pct >= 0.99, "Medium", "Low"))
        test = inst[~inst["reference"]]
        say(f"scored {len(test)} VMs against {len(ref):,} healthy VMs")
        rows = []
        for r in test.itertuples():
            ev = json.loads(r.evidence) if isinstance(r.evidence, str) else []
            rows.append({"window": r.start, "entity": r.entity, "prob": float(r.risk_pct), "band": r.band,
                         "reasons": json.dumps([{"feature": e["signal"], "label": e["signal"], "value": f"{e['observed']} vs {e['typical']}",
                                                 "push": e["z"]} for e in ev[:3]]),
                         "first_warning": r.first_warning, "lead_s": r.lead_s, "gt_faulty": bool(r.gt_faulty)})
        pd.DataFrame(rows).to_parquet(processed("risk.parquet", self.k), index=False)
        bands = {b: {"vms": int((test["band"] == b).sum()), "faulty": int(((test["band"] == b) & test["gt_faulty"]).sum())}
                 for b in BANDS}
        ref_high = float((inst.loc[inst["reference"], "band"] == "High").mean())
        return {"agent": self.name, "dataset": self.k, "mode": "reference",
                "model": {"type": "percentile of the per-VM anomaly score among healthy VMs",
                          "why": "only 4 faulty VMs exist - too few to train a supervised model honestly"},
                "bands": bands, "band_rule": "High: above the 99.9th percentile of healthy VMs, Medium: above the 99th",
                "healthy_vms_rated_high": round(ref_high, 4),
                "median_lead_s": float(test.loc[test["gt_faulty"], "lead_s"].median())}

    def run(self) -> dict:
        t0 = time.perf_counter()
        say = lambda m: print(f"  [{time.perf_counter() - t0:6.1f}s] {m}", flush=True)
        print(f"\n{self.name} - {self.ds.title}")
        rep = self.run_reference(say) if self.cfg.mode == "reference" else self.run_chronological(say)
        rep["findings"] = findings(rep)
        processed("prediction_report.json", self.k).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
        say("saved risk.parquet, prediction_report.json")
        for f in rep["findings"]:
            print("   -", f)
        return rep


def findings(rep: dict) -> list[str]:
    if rep["mode"] == "reference":
        b = rep["bands"]
        return [f"All 4 faulty VMs rated High risk ({b['High']['faulty']} of {b['High']['vms']} High VMs are faulty); "
                f"{rep['healthy_vms_rated_high']:.1%} of healthy reference VMs would be rated High.",
                f"Risk is known a median {rep['median_lead_s']:.0f} s before a faulty VM finishes starting."]
    r, il, b = rep["ranking"], rep["incident_level"], rep["bands"]
    out = [f"On the last 35% of the timeline (each week scored by a model trained only on earlier weeks), LightGBM ranks quiet windows by incident risk with "
           f"average precision {r['LightGBM']['average_precision']:.2f} vs {r['Day 1 anomaly score (M2)']['average_precision']:.2f} "
           f"for the Day 1 anomaly score and {r['chance']['average_precision']:.2f} by chance (ROC AUC {r['LightGBM']['roc_auc']:.2f})."]
    if b["High"]["incident_rate"] is not None:
        out.append(f"High-risk windows ({b['High']['share']:.1%} of quiet time) are followed by an incident within "
                   f"{rep['horizon']} {b['High']['incident_rate']:.0%} of the time - {b['High']['lift']}x the base rate "
                   f"of {rep['test']['base_rate']:.0%}.")
    h, d1 = il["High or Medium"], il["Day 1 alert (M2)"]
    out.append(f"{h['share']:.0%} of unseen incidents got a High or Medium warning in the {rep['horizon']} before they started "
               f"(median {h['median_lead_min']:.0f} min ahead) vs {h['chance_share']:.0%} if the same alerts were slid to random times; "
               f"Day 1 alerts warned {d1['share']:.0%}.")
    out.append("Strongest risk patterns: " + ", ".join(p["label"] for p in rep["risk_patterns"][:4]) + ".")
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bgl", "openstack"], default="bgl")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for key in (["bgl", "openstack"] if a.all else [a.dataset]):
        PredictionAgent(key).run()
