"""Agent 1 / step 3 - key-event taxonomy.

Each *template* (not each line) is tagged once with a category, so tagging is
cheap and consistent. Rules are transparent and auditable; an LLM tagger can be
plugged in later for templates the rules leave as ``other``.
"""
from __future__ import annotations

import re

import pandas as pd

# (category, regex) - first match wins, most specific first.
CATEGORY_RULES: list[tuple[str, re.Pattern]] = [
    # Periodic statistics - informational, not incidents.
    ("telemetry", re.compile(r"total interrupts|microseconds spent|microseconds was the maximum|statistics", re.I)),
    # Crash artefacts: core files and the register dumps emitted after a crash.
    ("crash_dump", re.compile(
        r"generating core|core files?|core dump|register|^iar |\bdear\b|^lr:|^(?:<NUM>|<HEX>):|"
        r"problem state|auxiliary processor|store operation|wait state enable|^machine |^debug |^disable |"
        r"general purpose|special purpose", re.I)),
    # Service API traffic (e.g. OpenStack nova-api HTTP access lines).
    ("api_request", re.compile(r"\bHTTP_(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\b|\"(?:GET|POST|PUT|PATCH|DELETE|HEAD) |"
                               r"\bstatus: <NUM>", re.I)),
    # Stack traces and command failures (e.g. Python tracebacks in OpenStack).
    ("software_error", re.compile(r"traceback|^File <\*> line|^raise |exception thrown|^Exit code|^Stdout|^Stderr|"
                                  r"^task\(|^self\.|= self\.|^\w+ = |^disk_path\)", re.I)),
    ("timeout", re.compile(r"timed? ?out|timeout|time-out|not respond", re.I)),
    # Capacity / resource accounting reports - informational, but a saturation signal.
    ("capacity", re.compile(r"^Total (?:memory|disk|vcpu|usable)|limit: <NUM>|limit not specified|phys_ram|"
                            r"resource view|compute resources|Attempting claim", re.I)),
    # Cloud VM lifecycle (spawn, claim, deallocate, hypervisor/libvirt housekeeping).
    ("vm_lifecycle", re.compile(r"spawn|\binstance\b|claim|deallocat|hypervisor|libvirt|base file|"
                                r"vm (?:started|stopped|paused|resumed)|lifecycle|compute host|resource tracker|"
                                r"vcpu|image cache|^image <UUID>|creating image|swap file|deletion of|"
                                r"instance sync|synced instances|compute_service record|usage audit", re.I)),
    ("job_kill", re.compile(r"\bkill|killed|terminat|abort", re.I)),
    ("restart", re.compile(r"restart|reboot|\bboot|starting|started|shutdown|shut down|reset", re.I)),
    ("software_error", re.compile(r"assert|internal error|segmentation|null pointer|exception in|stack", re.I)),
    ("memory_error", re.compile(r"parity|\becc\b|ddr|cache|tlb|memory|machine check|storage|alignment|double-hummer|\bCE sym", re.I)),
    ("network_error", re.compile(r"socket|torus|link|ethernet|network|connection|communication|tree|receiver|transmit|idoproxy", re.I)),
    ("io_error", re.compile(r"\bmount|nfs|file ?system|i/o|\bdisk|lustre|ciod|read|write|\bfile\b", re.I)),
    ("hardware", re.compile(r"power|fan|temperature|voltage|hardware|node ?card|service ?action|midplane|clock|serdes|"
                            r"bit steering|ido chip|ecid|processor card|detected and corrected", re.I)),
    ("kernel_exception", re.compile(r"exception|interrupt|panic|instruction|program|floating|illegal|segment", re.I)),
    ("auth", re.compile(r"auth|login|permission|denied|password|token|identity", re.I)),
]

CATEGORIES = list(dict.fromkeys(c for c, _ in CATEGORY_RULES)) + ["other"]


def categorize(pattern: str) -> str:
    for cat, rx in CATEGORY_RULES:
        if rx.search(pattern):
            return cat
    return "other"


def tag_templates(templates: pd.DataFrame) -> pd.DataFrame:
    t = templates.copy()
    t["category"] = t["pattern"].fillna("").map(categorize)
    # A key event = anything at ERROR level or above, or an operationally
    # important category even when logged as INFO/WARNING.
    important = {"timeout", "job_kill", "restart", "crash_dump", "software_error"}
    t["is_key_event"] = (t["max_severity"] >= 2) | t["category"].isin(important)
    return t
