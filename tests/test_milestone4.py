"""Milestone 4 tests: Advisor routing, honesty about missing data, and no peeking past the replay time.

These run on the processed outputs; they are skipped when the pipeline has not been run.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from logpulse.agents.advisor import AdvisorAgent  # noqa: E402
from logpulse.config import DATA_PROCESSED  # noqa: E402


def _agent(k):
    if not (DATA_PROCESSED / k / "actions.json").exists():
        pytest.skip(f"no Milestone 3 output for {k}")
    return AdvisorAgent(k)


@pytest.fixture(scope="module")
def bgl():
    return _agent("bgl")


@pytest.fixture(scope="module")
def openstack():
    return _agent("openstack")


@pytest.mark.parametrize("q, tool", AdvisorAgent.QUESTIONS)
def test_questions_route_to_the_right_tool(bgl, q, tool):
    a = bgl.ask_rules(q, bgl.demo_moment())
    assert tool[0] in a.tools
    assert a.evidence, "every answer cites at least one fact"


def test_cpu_is_admitted_missing_on_both_systems(bgl, openstack):
    for ag in (bgl, openstack):
        a = ag.ask_rules("Why is CPU high?", ag.demo_moment())
        assert "no CPU readings" in a.answer


def test_constant_gauge_is_not_used_as_evidence(openstack):
    m = openstack.explain_metric("memory", openstack.demo_moment())
    assert m["available"] is False and "cannot explain" in m["note"]


def test_demo_moment_is_in_the_unseen_period(bgl, openstack):
    for ag in (bgl, openstack):
        assert ag.demo_moment() >= ag.test_start


def test_no_peeking_before_an_incident_starts(bgl):
    inc = next(i for i in bgl.incidents if i["split"] == "test")
    before = pd.Timestamp(inc["start"]) - pd.Timedelta("1min")
    s = bgl.system_status(before)
    assert not s["open_incident"] or s["open_incident"]["id"] != inc["id"]
    assert bgl.recommend(inc["id"], before)["found"] is False


def test_incident_in_progress_hides_its_end(bgl):
    t = bgl.demo_moment()
    inc = bgl.system_status(t)["open_incident"]
    assert inc and inc["status"] == "in progress"
    assert inc["end"] is None and inc["summary"] is None
    assert all(pd.Timestamp(s["ts"]) <= t for s in inc["steps_so_far"])


def test_log_search_stays_before_the_replay_time(bgl):
    t = bgl.demo_moment()
    r = bgl.search_logs("error", t, hours=2)
    assert all(pd.Timestamp(x["ts"]) <= t for x in r["lines"])


def test_claude_engine_falls_back_to_rules_without_credentials(bgl, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("LOGPULSE_ENGINE", raising=False)
    a = bgl.ask("What should I do?", bgl.demo_moment(), engine="auto")
    assert a.engine == "rules" and a.answer


# ---- orchestrator: a failed dashboard run must not touch the live results ----------------
def _fake_run(tmp_path, monkeypatch, steps):
    import logpulse.run as run
    live = tmp_path / "processed"
    (live / "openstack").mkdir(parents=True)
    (live / "openstack" / "actions.json").write_text("old", encoding="utf-8")
    monkeypatch.setattr(run, "LIVE", live)
    monkeypatch.setattr(run, "STAGING", live / "_staging")
    monkeypatch.setattr(run, "STATUS", live / "run_status.json")
    monkeypatch.setattr(run, "STEPS", steps)
    monkeypatch.setattr(sys, "argv", ["run", "--dataset", "openstack", "--staged"])
    code = run.main()
    return run, live, code


def test_failed_staged_run_keeps_live_results(tmp_path, monkeypatch):
    run, live, code = _fake_run(tmp_path, monkeypatch, [("broken", "logpulse.no_such_module", [])])
    assert code == 1
    assert (live / "openstack" / "actions.json").read_text(encoding="utf-8") == "old"
    st = run.read_status()
    assert st["state"] == "failed" and st["error"] and not run.is_running(st)
    assert not (live / "_staging").exists()


def test_successful_staged_run_publishes(tmp_path, monkeypatch):
    run, live, code = _fake_run(tmp_path, monkeypatch, [("noop", "json.tool", ["--help"])])
    assert code == 0 and run.read_status()["state"] == "done"
    assert (live / "openstack" / "actions.json").exists()


def test_dead_process_is_not_reported_as_running():
    import logpulse.run as run
    st = {"state": "running", "pid": 999999, "updated": run._now()}
    assert not run.is_running(st)


# ---- checking new logs: frozen knowledge ---------------------------------------------------
def test_learning_period_can_be_pinned(monkeypatch):
    from logpulse.config import DATASETS
    from logpulse.detect import calib_cut, config_for
    w = pd.Series(pd.date_range("2005-01-01", periods=100, freq="D"))
    assert calib_cut(w, config_for(DATASETS["bgl"])) == w.min() + (w.max() - w.min()) * 0.3
    monkeypatch.setenv("LOGPULSE_CALIB_UNTIL", "2005-01-10")
    assert calib_cut(w, config_for(DATASETS["bgl"])) == pd.Timestamp("2005-01-10")


def test_new_messages_match_known_types_or_become_new():
    from logpulse.newlogs import match_types
    hist = pd.DataFrame({"message": ["disk failure on node 12", "job 7 finished"], "template_id": ["T0001", "T0002"]})
    tpl = pd.DataFrame({"template_id": ["T0001", "T0002"], "pattern": ["disk failure on node <NUM>", "job <*> finished"]})
    new = pd.DataFrame({"message": ["disk failure on node 12", "disk failure on node 99", "job abc finished",
                                    "fan speed critical"]})
    ids, how, new_pat = match_types(hist, new, tpl)
    assert list(ids[:3]) == ["T0001", "T0001", "T0002"]
    assert ids.iloc[3].startswith("N") and how["new type"] == 1 and len(new_pat) == 1


def test_wrong_format_is_refused(tmp_path):
    from logpulse.newlogs import read_new
    f = tmp_path / "notes.log"
    f.write_text("hello world\nthis is not a log\n" * 20, encoding="utf-8")
    with pytest.raises(ValueError, match="does not look like"):
        read_new("bgl", f)
