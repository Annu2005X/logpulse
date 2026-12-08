"""Central configuration for LogPulse."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_LIVE = ROOT / "data" / "processed"
# A run started from the dashboard writes to a staging folder first (LOGPULSE_DATA_DIR) and
# only replaces the live results when every step succeeded.
DATA_PROCESSED = Path(os.environ["LOGPULSE_DATA_DIR"]) if os.environ.get("LOGPULSE_DATA_DIR") else DATA_LIVE

# Known vocabularies (anything else is flagged as malformed but kept).
LEVEL_SEVERITY = {
    "DEBUG": 0,
    "INFO": 0,
    "WARNING": 1,
    "WARN": 1,
    "ERROR": 2,
    "SEVERE": 2,
    "FAILURE": 3,
    "FATAL": 3,
    "CRITICAL": 3,
}

# Drain3 settings (Loghub benchmark defaults: depth 4, similarity 0.5).
DRAIN_SIM_TH = 0.5
DRAIN_DEPTH = 4
DRAIN_MAX_CHILDREN = 100


@dataclass(frozen=True)
class Dataset:
    key: str
    title: str
    adapter: str                    # "bgl" | "openstack"
    files: tuple[Path, ...]         # raw files, read in order
    window: str                     # metrics aggregation window
    entity_name: str                # what an "entity" is (node, VM instance)
    group_name: str                 # what a "group" is (rack, module)
    max_gap: str = "1D"             # system-wide silence longer than this = collection gap, not data
    structured_2k: Path | None = None   # Loghub ground-truth templates for parsing eval
    sample_2k: Path | None = None
    notes: str = ""
    extra: dict = field(default_factory=dict)


DATASETS: dict[str, Dataset] = {
    "bgl": Dataset(
        key="bgl", title="BGL - Blue Gene/L supercomputer (4.7M lines)", adapter="bgl",
        files=(DATA_RAW / "BGL.log",), window="5min",
        entity_name="node", group_name="rack",
        structured_2k=DATA_RAW / "BGL_2k.log_structured.csv", sample_2k=DATA_RAW / "BGL_2k.log",
        notes="Infrastructure logs, 214 days, line-level alert labels. Primary dataset for prediction.",
    ),
    "bgl_sample": Dataset(
        key="bgl_sample", title="BGL 2k sample", adapter="bgl",
        files=(DATA_RAW / "BGL_2k.log",), window="5min",
        entity_name="node", group_name="rack",
        notes="2,000-line sample for quick checks.",
    ),
    "openstack": Dataset(
        key="openstack", title="OpenStack - cloud platform (208k lines)", adapter="openstack",
        files=(DATA_RAW / "openstack" / "openstack_normal1.log",
               DATA_RAW / "openstack" / "openstack_normal2.log",
               DATA_RAW / "openstack" / "openstack_abnormal.log"),
        window="1min", entity_name="VM instance", group_name="module", max_gap="30min",
        structured_2k=DATA_RAW / "openstack" / "OpenStack_2k.log_structured.csv",
        sample_2k=DATA_RAW / "openstack" / "OpenStack_2k.log",
        notes="Cloud services (nova-api/compute/scheduler) with latency and HTTP status; "
              "faults injected into 4 VM instances.",
        # M2: the two healthy runs Loghub provides act as the "known-good release" baseline;
        # the abnormal run is scored against it (labels are never used to fit detectors).
        extra={"labels": DATA_RAW / "openstack" / "anomaly_labels.txt", "reference_files": (0, 1)},
    ),
}


def processed(name: str, dataset: str) -> Path:
    """Path of a processed artefact for a dataset."""
    folder = DATA_PROCESSED / dataset
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name
