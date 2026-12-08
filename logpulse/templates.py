"""Agent 1 / step 2 - template mining with Drain3 + keyword refinement.

1. Variables (ids, numbers, hex, locations, IPs) are masked first, then only the
   *unique* masked messages are fed to Drain3 - 4.7M BGL lines mine in seconds.
2. Keyword refinement: Drain merges messages that differ by one word
   ("VM Started" / "VM Paused", "GET" / "DELETE"). Those words carry meaning, so
   a wildcard position whose values are only a few plain words is split back out.
   Numbers and ids stay wildcards.
"""
from __future__ import annotations

import re

import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

from .config import DRAIN_DEPTH, DRAIN_MAX_CHILDREN, DRAIN_SIM_TH

# Order matters: most specific first.
VAR_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:req-)?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"), "<UUID>"),
    (re.compile(r"/[\w./-]*[0-9a-f]{16,}[\w./-]*"), "<PATH>"),
    (re.compile(r"\bR\d{2}(?:-M\d)?(?:-N\w)?(?:-[CIJLS][:\w-]*)?\b"), "<LOC>"),
    (re.compile(r"<IP>|\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    # long hex words that contain at least one letter (pure digits stay <NUM>)
    (re.compile(r"\b(?=[0-9a-fA-F]*[a-fA-F])(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{8,}\b"), "<HEX>"),
    (re.compile(r"(?<![\w<])[-+]?\d+(?:\.\d+)?(?![\w>])"), "<NUM>"),
]
# BGL pads some messages with dots: "illegal instruction......0"
_DOT_PAD = re.compile(r"\.{2,}")
# Leading entity tag ("[instance: <uuid>] ...") - the entity is already its own column.
_ENTITY_PREFIX = re.compile(r"^\[(?:instance|req|request|node)[:\s][^\]]*\]\s*", re.I)
# "GET /path HTTP/1.1" -> keep the method as a word, mask the path.
_HTTP = re.compile(r'"(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS) (\S+) (HTTP/[\d.]+)"')
_IP_LIST = re.compile(r"<IP>(?:\s*,\s*<IP>)+")

# Keyword refinement settings.
_WORD = re.compile(r"^[A-Za-z_]+[:,.;]?$")
MAX_KEYWORD_VALUES = 12


def mask_variables(msg: str) -> str:
    msg = _ENTITY_PREFIX.sub("", msg)
    msg = _DOT_PAD.sub(" ", msg)
    msg = _HTTP.sub(lambda m: f"HTTP_{m.group(1)} <PATH> {m.group(3)}", msg)
    for pattern, repl in VAR_RULES:
        msg = pattern.sub(repl, msg)
    return _IP_LIST.sub("<IP>", msg)


def _refine(miner: TemplateMiner, cluster_of: dict[str, int]) -> tuple[dict[str, tuple], dict[tuple, str]]:
    """Split Drain clusters on wildcard positions that only hold a few plain words."""
    templates = {c.cluster_id: list(c.log_template_tokens) for c in miner.drain.clusters}
    members: dict[int, list[str]] = {}
    for msg, cid in cluster_of.items():
        members.setdefault(cid, []).append(msg)

    key_of: dict[str, tuple] = {}
    pattern_of: dict[tuple, str] = {}
    for cid, msgs in members.items():
        tpl = templates[cid]
        toks = {m: (m if m.strip() else "<EMPTY>").split() for m in msgs}
        same_len = [m for m in msgs if len(toks[m]) == len(tpl)]
        split_pos = []
        for i, t in enumerate(tpl):
            if t != "<*>" or not same_len:
                continue
            vals = {toks[m][i] for m in same_len}
            if 1 < len(vals) <= MAX_KEYWORD_VALUES and all(_WORD.match(v) for v in vals):
                split_pos.append(i)
        for m in msgs:
            if split_pos and len(toks[m]) == len(tpl):
                key = (cid, tuple(toks[m][i] for i in split_pos))
                pat = list(tpl)
                for i in split_pos:
                    pat[i] = toks[m][i]
            else:
                key, pat = (cid, ()), tpl
            key_of[m] = key
            pattern_of.setdefault(key, " ".join(pat))
    return key_of, pattern_of


def _miner() -> TemplateMiner:
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = DRAIN_SIM_TH
    cfg.drain_depth = DRAIN_DEPTH
    cfg.drain_max_children = DRAIN_MAX_CHILDREN
    cfg.parametrize_numeric_tokens = True
    cfg.masking_instructions = []  # masking already done by mask_variables
    cfg.profiling_enabled = False
    return TemplateMiner(config=cfg)


def mine_templates(events: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Return (template_id per event, templates table)."""
    masked = events["message"].map(_cached_mask(events["message"]))
    # Feed unique masked messages in order of first appearance.
    order = masked.drop_duplicates()
    miner = _miner()
    cluster_of: dict[str, int] = {}
    for m in order:
        res = miner.add_log_message(m if m.strip() else "<EMPTY>")
        cluster_of[m] = res["cluster_id"]

    key_of, pattern_of = _refine(miner, cluster_of)
    keys = masked.map(key_of)
    # Stable, readable ids ordered by first appearance: T0001, T0002, ...
    first_order = pd.unique(keys)
    id_map = {k: f"T{i + 1:04d}" for i, k in enumerate(first_order)}
    template_id = keys.map(id_map)
    patterns = {id_map[k]: pattern_of[k] for k in first_order}
    g = events.assign(template_id=template_id).groupby("template_id", sort=False)
    templates = pd.DataFrame({
        "count": g.size(),
        "first_seen": g["ts"].min(),
        "last_seen": g["ts"].max(),
        "n_services": g["service"].nunique(),
        "main_service": g["service"].agg(lambda s: s.value_counts().index[0]),
        "max_severity": g["severity"].max(),
        "main_level": g["level"].agg(lambda s: s.value_counts().index[0]),
        "n_entities": g["entity"].nunique(),
        "alert_share": g["is_alert"].mean(),  # evaluation/insight only
        "example": g["message"].first(),
    })
    templates["pattern"] = templates.index.map(patterns)
    templates = templates.reset_index().sort_values("count", ascending=False).reset_index(drop=True)
    return template_id, templates


def _cached_mask(messages: pd.Series) -> dict:
    return {m: mask_variables(m) for m in messages.unique()}
