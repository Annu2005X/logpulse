"""Agent 1 / step 1 - ingest raw logs into ONE common event schema.

Every dataset has its own adapter; all adapters emit the same columns, so the
rest of LogPulse (templates, metrics, detection, prediction) is dataset-agnostic.

Common schema
-------------
line_id, file_idx, ts, service, component, level, severity, entity, group,
message, label, is_alert, malformed, latency_ms, status_code, request_id
(+ dataset-specific extras, e.g. BGL rack/midplane/nodecard)

``label`` / ``is_alert`` are GROUND TRUTH: evaluation only, never features.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LEVEL_SEVERITY, Dataset
from .pii import mask_pii

COMMON_COLUMNS = ["line_id", "file_idx", "ts", "service", "component", "level", "severity",
                  "entity", "group", "message", "label", "is_alert", "malformed",
                  "latency_ms", "status_code", "request_id"]


# --------------------------------------------------------------------------- raw access
def line_offsets(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """(file index, byte offset) of every line across files - instant raw-line lookup."""
    file_idx, offsets = [], []
    for fi, path in enumerate(paths):
        pos = 0
        with open(path, "rb") as fh:
            for line in fh:
                file_idx.append(fi)
                offsets.append(pos)
                pos += len(line)
    return np.asarray(file_idx, dtype=np.int8), np.asarray(offsets, dtype=np.int64)


def read_raw_lines(paths: list[Path], file_idx: np.ndarray, offsets: np.ndarray, line_ids) -> dict[int, str]:
    out = {}
    handles = {}
    try:
        for i in line_ids:
            fi = int(file_idx[i])
            if fi not in handles:
                handles[fi] = open(paths[fi], "rb")
            fh = handles[fi]
            fh.seek(int(offsets[i]))
            out[i] = fh.readline().decode("utf-8", errors="replace").rstrip("\r\n")
    finally:
        for fh in handles.values():
            fh.close()
    return out


def _iter_lines(paths: list[Path]):
    line_id = 0
    for fi, path in enumerate(paths):
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                yield line_id, fi, line.rstrip("\r\n")
                line_id += 1


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Shared normalization: severity, PII masking, column order, time order."""
    df["severity"] = df["level"].map(LEVEL_SEVERITY).fillna(1).astype("int8")
    uniq = df["message"].unique()
    masked = {m: mask_pii(m) for m in uniq}
    df["message"] = df["message"].map(masked)
    for col in ("latency_ms",):
        if col not in df:
            df[col] = np.nan
    for col in ("status_code",):
        if col not in df:
            df[col] = pd.array([pd.NA] * len(df), dtype="Int16")
    if "request_id" not in df:
        df["request_id"] = None
    extras = [c for c in df.columns if c not in COMMON_COLUMNS]
    df = df[COMMON_COLUMNS + extras]
    return df.sort_values(["ts", "line_id"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- BGL adapter
# label unix_ts date node time [node_repeat] type component level message...
BGL_RE = re.compile(
    r"^(?P<label>\S+) (?P<unix>\d+) (?P<date>\S+) (?P<node>\S+) (?P<time>\S+) "
    r"(?:(?P<node2>\S+) )?(?P<type>RAS|NULL) (?P<component>\S+) (?P<level>\S+) ?(?P<message>.*)$"
)
BGL_COMPONENTS = {"KERNEL", "APP", "MMCS", "DISCOVERY", "HARDWARE", "MONITOR",
                  "LINKCARD", "BGLMASTER", "CMCS", "SERV_NET"}
NODE_RE = re.compile(r"^(R\d{2})(?:-(M\d))?(?:-(N\w))?")


def _location(node: str) -> tuple[str, str, str]:
    """(rack, midplane, nodecard) from a BGL location like R02-M1-N0-C:J12-U11."""
    m = NODE_RE.match(node)
    if not m:
        return "SYSTEM", "SYSTEM", "SYSTEM"
    rack, mid, card = m.groups()
    midplane = f"{rack}-{mid}" if mid else rack
    nodecard = f"{midplane}-{card}" if card else midplane
    return rack, midplane, nodecard


def parse_line(line: str) -> dict:
    """Parse one BGL line (kept under this name for tests/backwards compatibility)."""
    m = BGL_RE.match(line)
    if m:
        d = m.groupdict()
        component, level = d["component"], d["level"]
        malformed = component not in BGL_COMPONENTS or level not in LEVEL_SEVERITY
        return {
            "label": d["label"], "unix_ts": int(d["unix"]), "time_str": d["time"], "node": d["node"],
            "component": component if not malformed else "UNKNOWN",
            "level": level if level in LEVEL_SEVERITY else "UNKNOWN",
            "message": d["message"] if not malformed else f"{component} {level} {d['message']}".strip(),
            "malformed": malformed,
        }
    parts = line.split(" ", 2)
    unix = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    return {"label": parts[0] if parts else "-", "unix_ts": unix, "time_str": "", "node": "UNKNOWN",
            "component": "UNKNOWN", "level": "UNKNOWN",
            "message": parts[2] if len(parts) > 2 else line, "malformed": True}


def load_bgl(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for line_id, fi, line in _iter_lines(paths):
        rec = parse_line(line)
        rec["line_id"], rec["file_idx"] = line_id, fi
        rows.append(rec)
    df = pd.DataFrame(rows)
    ts = pd.to_datetime(df["time_str"], format="%Y-%m-%d-%H.%M.%S.%f", errors="coerce")
    df["ts"] = ts.fillna(pd.to_datetime(df["unix_ts"], unit="s"))
    loc = {n: _location(n) for n in df["node"].unique()}
    df["rack"] = df["node"].map(lambda n: loc[n][0])
    df["midplane"] = df["node"].map(lambda n: loc[n][1])
    df["nodecard"] = df["node"].map(lambda n: loc[n][2])
    df["service"] = df["component"]          # BGL: the emitting component is the service
    df["entity"] = df["node"]
    df["group"] = df["rack"]
    df["is_alert"] = df["label"] != "-"
    df = df.drop(columns=["time_str", "unix_ts", "node"])
    return finalize(df)


# --------------------------------------------------------------------------- OpenStack adapter
# <logfile> <date> <time> <pid> <level> <module> [<request context>] <message>
OS_RE = re.compile(
    r"^(?P<file>\S+) (?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}:\d{2}:\d{2}\.\d+) (?P<pid>\d+) "
    r"(?P<level>[A-Z]+) (?P<module>\S+)(?: (?:\[(?P<ctx>[^\]]*)\] ?)?(?P<message>.*))?$"
)
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
OS_INSTANCE_RE = re.compile(rf"\[instance: ({UUID})\]|/servers/({UUID})")
OS_HTTP_RE = re.compile(r"status: (\d{3}) len: \d+ time: ([\d.]+)")
OS_TOOK_RE = re.compile(r"[Tt]ook ([\d.]+) seconds")
OS_SERVICE_RE = re.compile(r"^(nova-[a-z]+)")


def _os_labels(path: Path | None) -> set[str]:
    if not path or not path.exists():
        return set()
    return set(re.findall(UUID, path.read_text()))


def parse_openstack_line(line: str) -> dict:
    m = OS_RE.match(line)
    if not m:
        return {"ts_str": "", "service": "UNKNOWN", "component": "UNKNOWN", "level": "UNKNOWN",
                "message": line, "malformed": True, "request_id": None, "pid": ""}
    d = m.groupdict()
    svc = OS_SERVICE_RE.match(d["file"])
    ctx = (d["ctx"] or "").split()
    return {
        "ts_str": f"{d['date']} {d['time']}",
        "service": svc.group(1) if svc else "UNKNOWN",
        "component": d["module"],
        "level": d["level"] if d["level"] in LEVEL_SEVERITY else "UNKNOWN",
        "message": d["message"] or "",
        "malformed": False,
        "request_id": ctx[0] if ctx and ctx[0].startswith("req-") else None,
        "pid": d["pid"],
    }


def load_openstack(paths: list[Path], labels_path: Path | None = None) -> pd.DataFrame:
    rows = []
    for line_id, fi, line in _iter_lines(paths):
        rec = parse_openstack_line(line)
        rec["line_id"], rec["file_idx"] = line_id, fi
        rows.append(rec)
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts_str"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    df = df.drop(columns=["ts_str"])

    msg = df["message"]
    inst = msg.str.extract(OS_INSTANCE_RE)
    df["entity"] = inst[0].fillna(inst[1]).fillna("-")
    http = msg.str.extract(OS_HTTP_RE)
    df["status_code"] = pd.to_numeric(http[0], errors="coerce").astype("Int16")
    took = pd.to_numeric(msg.str.extract(OS_TOOK_RE)[0], errors="coerce")
    df["latency_ms"] = (pd.to_numeric(http[1], errors="coerce").fillna(took) * 1000).astype("float32")
    df["group"] = df["component"]

    anomalous = _os_labels(labels_path)
    df["is_alert"] = df["entity"].isin(anomalous)
    df["label"] = np.where(df["is_alert"], "INJECTED_FAULT", "-")
    df["pid"] = df["pid"].astype(str)
    return finalize(df)


# --------------------------------------------------------------------------- dispatch
def load_dataset(ds: Dataset, files: list[Path] | None = None) -> pd.DataFrame:
    files = list(files or ds.files)
    if ds.adapter == "bgl":
        return load_bgl(files)
    if ds.adapter == "openstack":
        return load_openstack(files, ds.extra.get("labels"))
    raise ValueError(f"unknown adapter {ds.adapter}")
