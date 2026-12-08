"""Milestone 3 tests: correlation linking, label hygiene in prediction, playbook filling."""
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from logpulse.agents.correlation import group_episodes
from logpulse.agents.prediction import FEATURES
from logpulse.agents.recommendation import PLAYBOOKS, RecommendationAgent, _Fill, _human_min


def _ep(i, start, groups, tmpl):
    return {"id": f"A{i:04d}", "start": start, "end": start, "top_groups": [{"name": g, "lines": 1} for g in groups],
            "top_entities": [], "unusual_errors": [{"template_id": tmpl, "category": None}], "novel_templates": [], "category": None}


def test_close_and_related_episodes_are_linked():
    eps = [_ep(1, "2005-06-01 00:00", ["R01"], "T1"), _ep(2, "2005-06-01 00:20", ["R01"], "T1")]
    assert len(group_episodes(eps, "5min")) == 1


def test_far_apart_episodes_stay_separate():
    eps = [_ep(1, "2005-06-01 00:00", ["R01"], "T1"), _ep(2, "2005-06-01 05:00", ["R01"], "T1")]
    assert len(group_episodes(eps, "5min")) == 2


def test_close_but_unrelated_episodes_stay_separate():
    eps = [_ep(1, "2005-06-01 00:00", ["R01"], "T1"), _ep(2, "2005-06-01 00:10", ["R50"], "T9")]
    assert len(group_episodes(eps, "5min")) == 2


def test_no_label_is_a_prediction_feature():
    assert not any(k.startswith("gt_") or k in ("label", "is_alert", "y") for k in FEATURES)


def test_every_playbook_has_check_fix_prevent():
    book = yaml.safe_load(PLAYBOOKS.read_text(encoding="utf-8"))
    for ds in ("bgl", "openstack"):
        assert "other" in book[ds]
        for key, pb in book[ds].items():
            assert [a["step"] for a in pb["actions"]] == ["check", "fix", "prevent"], key


def test_playbook_text_fills_and_falls_back():
    f = _Fill(rack="R23", node="R23-M1-N8-I:J18-U11")
    assert "{rack}".format_map(f) == "R23"
    assert "{midplane}".format_map(f) == "the midplane"


def test_playbook_key_routes_unknown_category_to_other():
    a = RecommendationAgent.__new__(RecommendationAgent)
    a.k, a.book = "bgl", {"network_error": {}, "other": {}}
    assert a._playbook_key({"category": "network_error"}) == "network_error"
    assert a._playbook_key({"category": "telemetry"}) == "other"


def test_human_minutes():
    assert _human_min(0.5) == "30 s" and _human_min(20) == "20 min" and _human_min(120) == "2.0 h"
