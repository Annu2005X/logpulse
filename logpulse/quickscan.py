"""Quick scan: anomaly check for ANY log file, with no setup.

Unlike the full LogPulse check (BGL / OpenStack, where the format and "normal" were learned
from months of history), here nothing is known in advance, so:

1. Time   - the timestamp format is detected from the lines themselves (ISO, syslog, Apache,
            Unix seconds, HDFS, BGL).
2. Types  - message types are mined with the same Drain method as the main pipeline.
3. Normal - learned from the FIRST 30% of the file only; the rest is checked against it.
4. Flags  - bursts of problem lines, never-seen problem messages, sudden volume jumps or silence.

Honest limits: no prediction, no incidents, and no accuracy number unless the file carries
labels (BGL / Thunderbird style lines start with "-" for normal or an alert tag).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_LIVE
from .pii import mask_pii
from .templates import mine_templates

OUT = DATA_LIVE / "quickscan"
LEARN_SHARE = 0.30
MAX_LINES = 300_000
_MON = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
NO_YEAR = 2000          # syslog lines carry no year; a leap year keeps "Feb 29" valid


def _ts_iso(m):
    return pd.Timestamp(f"{m[1]} {m[2].replace(',', '.')}")


def _ts_bgl(m):
    return pd.Timestamp(f"{m[1]}-{m[2]}-{m[3]} {m[4]}:{m[5]}:{m[6]}")


def _ts_epoch(m):
    return pd.Timestamp(int(m[1]), unit="s")


def _ts_apache(m):
    return pd.Timestamp(year=int(m[4]), month=_MON[m[1].lower()], day=int(m[2])) + pd.Timedelta(m[3])


def _ts_hdfs(m):
    d, t = m[1], m[2]
    return pd.Timestamp(year=2000 + int(d[:2]), month=int(d[2:4]), day=int(d[4:]),
                        hour=int(t[:2]), minute=int(t[2:4]), second=int(t[4:]))


def _ts_syslog(m):
    return pd.Timestamp(year=NO_YEAR, month=_MON[m[1].lower()], day=int(m[2])) + pd.Timedelta(m[3])


# (name, example, regex, to-timestamp). Tried in this order; the one that reads most lines wins.
FORMATS = [
    ("Unix seconds (BGL / Thunderbird style)", "- 1131566461 2005.11.09 dn228 …",
     re.compile(r"^(?:\S+\s+)?(\d{10})\s"), _ts_epoch),
    ("BGL time", "2005-06-03-15.42.50.675872", re.compile(r"(\d{4})-(\d{2})-(\d{2})-(\d{2})\.(\d{2})\.(\d{2})"), _ts_bgl),
    ("ISO date-time", "2017-05-14 19:39:01.445",
     re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)"), _ts_iso),
    ("Apache", "[Sun Dec 04 04:47:44 2005]",
     re.compile(r"\[(?:\w{3} )?(\w{3}) +(\d{1,2}) (\d{2}:\d{2}:\d{2}) (\d{4})\]"), _ts_apache),
    ("HDFS", "081109 203615", re.compile(r"^(\d{6}) (\d{6})\b"), _ts_hdfs),
    ("Syslog (no year)", "Jun 14 15:16:01",
     re.compile(r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) +(\d{1,2}) (\d{2}:\d{2}:\d{2})", re.I), _ts_syslog),
]
PROBLEM = re.compile(r"\b(?:fatal|panic|crit(?:ical)?|severe|error|err|fail(?:ed|ure|s)?|exception|denied|refused|"
                     r"timed? ?out|abort(?:ed)?|unable|cannot|can't|corrupt(?:ed)?|segfault|killed)\b", re.I)
WARN = re.compile(r"\bwarn(?:ing)?\b", re.I)
_LABEL = re.compile(r"^(-|[A-Z][A-Z_]{2,})\s+\d{10}\s")
NICE = ["10s", "30s", "1min", "5min", "15min", "30min", "1h", "3h", "6h", "12h", "1D", "7D"]


# ---- 1. read ------------------------------------------------------------------------------
def detect_format(lines: list[str]):
    sample = lines[:500]
    best, hits = None, 0
    for f in FORMATS:
        n = sum(1 for s in sample if f[2].search(s))
        if n > hits:
            best, hits = f, n
    if best is None or hits < 0.5 * len(sample):
        raise ValueError("Could not find a time in most of these lines, so this does not look like a log file "
                         "(one event per line, each with a date and time).")
    return best


_BGL_T = re.compile(r"(\d{4})-(\d{2})-(\d{2})-(\d{2})\.(\d{2})\.(\d{2})")
_SYS_T = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) +(\d{1,2}) (\d{2}:\d{2}:\d{2})\b")


def _local_time(ev: pd.DataFrame, name: str) -> tuple[pd.Series, str]:
    """Unix seconds are UTC, but these lines also print the machine's local time. Use the same
    offset for every line (median over the first 200 lines, rounded to 15 min) so times match the text."""
    offs = []
    for ts, line in ev[["ts", "line"]].head(200).itertuples(index=False):
        m = _BGL_T.search(line)
        try:
            if m:
                local = _ts_bgl(m)
            elif (m := _SYS_T.search(line)):
                local = pd.Timestamp(year=ts.year, month=_MON[m[1].lower()], day=int(m[2])) + pd.Timedelta(m[3])
            else:
                continue
        except (ValueError, KeyError):
            continue
        offs.append((local - ts).total_seconds())
    if len(offs) < 20:
        return ev["ts"], name
    off = pd.Timedelta(minutes=round(float(np.median(offs)) / 900) * 15)
    if abs(off) > pd.Timedelta("14h"):
        return ev["ts"], name
    return ev["ts"] + off, "Unix seconds + the local time printed in each line (BGL / Thunderbird style)"


def read_any(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = Path(path).read_bytes()[:200_000_000].decode("utf-8", errors="replace").splitlines()
    lines = [s for s in raw if s.strip()][:MAX_LINES]
    if not lines:
        raise ValueError("The file is empty.")
    name, example, rx, conv = detect_format(lines)
    rows, bad = [], 0
    labelled = sum(1 for s in lines[:500] if _LABEL.match(s)) > 0.9 * min(500, len(lines))
    for s in lines:
        m = rx.search(s)
        if not m:
            bad += 1
            continue
        try:
            ts = conv(m)
        except (ValueError, KeyError, OverflowError):
            bad += 1
            continue
        msg = s[m.end():].strip(" \t]:-|")
        if not msg:
            msg = s[:m.start()].strip()
        lab = s.split(None, 1)[0] if labelled else None
        rows.append((ts, msg, s, lab))
    ev = pd.DataFrame(rows, columns=["ts", "message", "line", "label"])
    if conv is _ts_epoch:
        ev["ts"], name = _local_time(ev, name)
    ev = ev.sort_values("ts", kind="stable").reset_index(drop=True)
    ev["problem"] = ev["message"].str.contains(PROBLEM)
    ev["warning"] = ~ev["problem"] & ev["message"].str.contains(WARN)
    ev["is_alert"] = ev["label"].ne("-") if labelled else False
    info = {"format": name, "format_example": example, "lines": len(lines), "unreadable": bad,
            "labelled": labelled, "no_year": name.startswith("Syslog")}
    return ev, info


# ---- 2-4. learn normal from the first part, check the rest ---------------------------------
def pick_window(span: pd.Timedelta) -> str:
    for w in NICE:
        if span / pd.Timedelta(w) <= 120:
            return w
    return NICE[-1]


def scan(path: Path, source: str | None = None) -> dict:
    ev, info = read_any(path)
    if len(ev) < 200:
        raise ValueError(f"Only {len(ev)} readable lines: too few to learn what normal looks like (need 200+).")
    span = ev["ts"].max() - ev["ts"].min()
    if span < pd.Timedelta("2min"):
        raise ValueError("All lines fall within two minutes: too short to compare normal with the rest.")
    win = pick_window(span)

    # message types (same Drain miner as the main pipeline)
    tmp = ev.assign(service="", severity=np.where(ev["problem"], 3, np.where(ev["warning"], 2, 1)),
                    level="", entity=None)
    ev["type"], tpl = mine_templates(tmp)
    patt = tpl.set_index("template_id")["pattern"]

    ev["window"] = ev["ts"].dt.floor(win)
    all_w = pd.date_range(ev["window"].min(), ev["window"].max(), freq=win)
    n_learn = max(5, int(round(len(all_w) * LEARN_SHARE)))
    if len(all_w) - n_learn < 3:
        raise ValueError("The file is too short to split into a learning part and a part to check.")
    learn_until = all_w[n_learn]                      # windows before this = normal
    learn = ev[ev["ts"] < learn_until]
    known = set(learn["type"])
    first_seen = ev.groupby("type")["ts"].min()
    ev["new_type"] = ~ev["type"].isin(known)

    g = ev.groupby("window")
    w = pd.DataFrame({"lines": g.size(), "problems": g["problem"].sum(), "warnings": g["warning"].sum(),
                      "alerts": g["is_alert"].sum()}).reindex(all_w, fill_value=0)
    w.index.name = "window"
    nt = ev[ev["new_type"]].drop_duplicates("type").groupby("window")["type"].agg(list)
    w["new_types"] = nt.reindex(all_w).apply(lambda x: x if isinstance(x, list) else [])
    w["learning"] = w.index < learn_until

    base = w[w["learning"]]

    def robust(col):
        med = float(base[col].median())
        mad = float((base[col] - med).abs().median()) * 1.4826
        return med, mad

    lm, lmad = robust("lines")
    pm, pmad = robust("problems")
    p_top = float(base["problems"].max())
    l_top = float(base["lines"].max())
    problem_types = set(ev.loc[ev["problem"], "type"])
    sig = []                                          # per window: {signal kind: value}
    for t, r in w.iterrows():
        k = {}
        if not r["learning"]:
            if r["problems"] >= 3 and r["problems"] > pm + 5 * (pmad + 1) and r["problems"] > p_top:
                k["burst"] = int(r["problems"])
            newp = [x for x in r["new_types"] if x in problem_types]
            if newp:
                k["new_problem"] = len(newp)
            elif len(r["new_types"]) >= 3:
                k["new"] = len(r["new_types"])
            if r["lines"] > lm + 5 * (lmad + 1) and r["lines"] > 2 * max(lm, 1) and r["lines"] > l_top:
                k["volume"] = int(r["lines"])
            if r["lines"] == 0 and lm >= 10 and base["lines"].min() > 0:
                k["silence"] = 1
        sig.append(k)

    def describe(k: dict) -> list[str]:
        out = []
        if "burst" in k:
            out.append(f"burst of problem lines (up to {k['burst']} per {win}; usually {pm:.0f}, at most {p_top:.0f} while learning)")
        if "new_problem" in k:
            out.append(f"{k['new_problem']} problem message type{'s' if k['new_problem'] > 1 else ''} never seen while learning")
        if "new" in k:
            out.append(f"{k['new']} message types never seen while learning")
        if "volume" in k:
            out.append(f"volume jump (up to {k['volume']} lines per {win}; usually {lm:.0f})")
        if "silence" in k:
            out.append(f"silence (no lines; usually {lm:.0f} per {win})")
        return out

    w["why"] = [describe(k) for k in sig]
    w["flag"] = w["why"].map(bool)

    # merge flagged windows into anomaly periods (a 1-window gap is still the same period)
    periods, cur = [], None
    step = pd.Timedelta(win)
    for (t, r), k in zip(w.iterrows(), sig):
        if not k:
            continue
        if cur and t - cur["end"] <= 2 * step:
            cur["end"] = t
            for kk, v in k.items():
                cur["k"][kk] = (cur["k"].get(kk, 0) + v) if kk in ("new_problem", "new") else max(cur["k"].get(kk, 0), v)
        else:
            cur = {"start": t, "end": t, "k": dict(k)}
            periods.append(cur)
    for p in periods:
        p["why"] = describe(p["k"])
    out_periods = []
    for i, p in enumerate(periods, 1):
        e = ev[(ev["window"] >= p["start"]) & (ev["window"] <= p["end"])]
        pick = pd.concat([e[e["new_type"] & e["problem"]], e[e["problem"]], e[e["new_type"]]]).drop_duplicates("type")
        ex = [{"time": str(x.ts), "type": x.type, "pattern": mask_pii(str(patt.get(x.type, ""))),
               "line": mask_pii(x.message)[:240], "new": bool(x.new_type), "problem": bool(x.problem)}
              for x in pick.head(4).itertuples()]
        out_periods.append({"id": f"Q{i:03d}", "start": str(p["start"]), "end": str(p["end"] + step), "why": p["why"],
                            "lines": int(len(e)), "problems": int(e["problem"].sum()),
                            "alerts": int(e["is_alert"].sum()), "examples": ex})

    newtab = (ev[ev["new_type"]].groupby("type").agg(first=("ts", "min"), count=("ts", "size"),
                                                    problem=("problem", "any"), example=("message", "first"))
              .reset_index().sort_values("first"))
    newtab["pattern"] = newtab["type"].map(patt).map(lambda s: mask_pii(str(s)))
    newtab["example"] = newtab["example"].map(lambda s: mask_pii(s)[:200])

    checked = ev[ev["ts"] >= learn_until]
    summ = {**info, "source": source or Path(path).name, "file": Path(path).name,
            "checked_at": pd.Timestamp.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "from": str(ev["ts"].min()), "to": str(ev["ts"].max()), "window": win,
            "learned_until": str(learn_until), "learn_lines": int(len(learn)), "checked_lines": int(len(checked)),
            "types": int(ev["type"].nunique()), "types_learned": len(known),
            "new_types": int(len(newtab)), "new_problem_types": int(newtab["problem"].sum()),
            "problem_lines": int(checked["problem"].sum()), "problem_lines_learning": int(learn["problem"].sum()),
            "windows_checked": int((~w["learning"]).sum()), "windows_flagged": int(w["flag"].sum()),
            "periods": out_periods}
    if info["labelled"]:                                # grade only with real labels in the file
        al = checked[checked["is_alert"]]
        inside = al["window"].isin(w.index[w["flag"]]).sum() if len(al) else 0
        summ["grade"] = {"alert_lines": int(len(al)), "alert_lines_in_flagged": int(inside),
                         "alert_lines_learning": int(learn["is_alert"].sum()),
                         "flagged_windows_with_alerts": int((w["flag"] & (w["alerts"] > 0)).sum())}
    _save(summ, w, newtab)
    return summ


def _save(summ: dict, w: pd.DataFrame, newtab: pd.DataFrame):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "summary.json.tmp"
    w2 = w.reset_index()
    w2["new_types"] = w2["new_types"].map(len)
    w2["why"] = w2["why"].map("; ".join)
    w2.to_parquet(OUT / "windows.parquet", index=False)
    newtab.to_parquet(OUT / "new_types.parquet", index=False)
    tmp.write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    tmp.replace(OUT / "summary.json")


def main() -> int:
    import argparse
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Quick anomaly scan of any log file")
    ap.add_argument("file")
    a = ap.parse_args()
    try:
        s = scan(Path(a.file))
    except ValueError as e:
        print(f"Stopped: {e}")
        return 1
    print(json.dumps({k: v for k, v in s.items() if k != "periods"}, indent=2, default=str))
    for p in s["periods"]:
        print(p["id"], p["start"], "→", p["end"], "|", "; ".join(p["why"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
