"""Quick scan of any log: format detection, refusal of non-logs, and finding an injected burst."""
import pandas as pd
import pytest

import logpulse.quickscan as qs


@pytest.mark.parametrize("line, fmt", [
    ("- 1131566461 2005.11.09 dn228 Nov 9 12:01:01 dn228/dn228 crond(pam_unix)[2915]: session closed", "Unix"),
    ("2017-05-14 19:39:01.445 25746 INFO nova.osapi_compute.wsgi.server status: 200", "ISO"),
    ("[Sun Dec 04 04:47:44 2005] [notice] workerEnv.init() ok /etc/httpd/conf/workers2.properties", "Apache"),
    ("081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 terminating", "HDFS"),
    ("Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure; logname= uid=0", "Syslog"),
])
def test_detects_format(line, fmt):
    assert qs.detect_format([line] * 10)[0].startswith(fmt)


def test_refuses_text_without_times():
    with pytest.raises(ValueError, match="does not look like a log"):
        qs.detect_format(["hello world", "this is a shopping list", "milk, eggs"] * 20)


def test_finds_injected_burst_and_learns_only_from_the_start(tmp_path, monkeypatch):
    monkeypatch.setattr(qs, "OUT", tmp_path / "out")
    t0 = pd.Timestamp("2024-03-01 00:00")
    lines = [f"{t0 + pd.Timedelta(minutes=m):%Y-%m-%d %H:%M:%S} INFO request {m} served ok" for m in range(600)]
    burst = t0 + pd.Timedelta(hours=8)
    lines += [f"{burst + pd.Timedelta(seconds=s):%Y-%m-%d %H:%M:%S} ERROR disk sda failure on write {s}" for s in range(40)]
    f = tmp_path / "app.log"
    f.write_text("\n".join(lines), encoding="utf-8")
    s = qs.scan(f)
    assert s["format"] == "ISO date-time"
    assert pd.Timestamp(s["learned_until"]) < burst
    hit = [p for p in s["periods"] if pd.Timestamp(p["start"]) <= burst < pd.Timestamp(p["end"])]
    assert hit, s["periods"]
    assert any("problem" in w for w in hit[0]["why"])
    assert "grade" not in s                     # no labels in the file, so no accuracy claimed
