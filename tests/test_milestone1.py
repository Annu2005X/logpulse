"""Milestone 1 unit tests: parsing edge cases, PII masking, templates, taxonomy."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from logpulse.ingest import _location, parse_line
from logpulse.pii import mask_pii
from logpulse.taxonomy import categorize
from logpulse.templates import mask_variables


def test_normal_line():
    r = parse_line("- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 "
                   "R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected")
    assert r["label"] == "-" and r["component"] == "KERNEL" and r["level"] == "INFO"
    assert r["message"] == "instruction cache parity error corrected" and not r["malformed"]


def test_alert_line_without_node_repeat():
    r = parse_line("- 1119415930 2005.06.21 - 2005-06-21-21.52.10.214285 RAS KERNEL FATAL Kill job 20251 timed out. Block freed.")
    assert r["node"] == "-" and r["level"] == "FATAL" and r["message"].startswith("Kill job")


def test_empty_message():
    r = parse_line("- 1120866514 2005.07.08 R02-M1-N8-C:J13-U01 2005-07-08-16.48.34.004234 R02-M1-N8-C:J13-U01 RAS KERNEL FATAL")
    assert r["message"] == "" and not r["malformed"]


def test_null_type_line():
    r = parse_line("- 1118245845 2005.06.08 UNKNOWN_LOCATION 2005-06-08-08.50.45.053194 UNKNOWN_LOCATION "
                   "NULL HARDWARE WARNING EndServiceAction 219 performed upon R33-M1-ND by root")
    assert r["component"] == "HARDWARE" and r["level"] == "WARNING"


def test_garbage_line_is_kept_and_flagged():
    r = parse_line("garbage \x00\x01 line")
    assert r["malformed"] and r["component"] == "UNKNOWN"


def test_location_hierarchy():
    assert _location("R02-M1-N0-C:J12-U11") == ("R02", "R02-M1", "R02-M1-N0")
    assert _location("NULL") == ("SYSTEM", "SYSTEM", "SYSTEM")


def test_pii_masking():
    assert mask_pii("performed upon R33-M1-ND by root") == "performed upon R33-M1-ND by <USER>"
    assert "<IP>" in mask_pii("socket to 172.16.96.116:33569 closed")
    assert "<EMAIL>" in mask_pii("mail admin@bosch.com")
    # no false positive in the middle of a sentence
    assert mask_pii("data store interrupt caused by dcbf....0") == "data store interrupt caused by dcbf....0"


def test_variable_masking():
    assert mask_variables("63543 double-hummer alignment exceptions") == "<NUM> double-hummer alignment exceptions"
    assert mask_variables("illegal instruction......0") == "illegal instruction <NUM>"
    assert "<HEX>" in mask_variables("dcr 0x0185")
    assert "<LOC>" in mask_variables("node R02-M1-N0-C:J12-U11 down")


def test_taxonomy():
    assert categorize("instruction cache parity error corrected") == "memory_error"
    assert categorize("Kill job <NUM> timed out. Block freed.") == "timeout"
    assert categorize("generating core.<NUM>") == "crash_dump"
    assert categorize("idoproxydb hit ASSERT condition") == "software_error"


# ---------------------------------------------------------------- OpenStack adapter
from logpulse.ingest import parse_openstack_line  # noqa: E402

OS_API = ('nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server '
          '[req-38101a0b-2096-447d-96ea-a692162415ae 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] '
          '10.11.10.1 "GET /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829')


def test_openstack_line():
    r = parse_openstack_line(OS_API)
    assert r["service"] == "nova-api" and r["level"] == "INFO"
    assert r["component"] == "nova.osapi_compute.wsgi.server"
    assert r["request_id"] == "req-38101a0b-2096-447d-96ea-a692162415ae"
    assert r["message"].startswith('10.11.10.1 "GET')


def test_openstack_masking_and_template_text():
    msg = mask_pii(parse_openstack_line(OS_API)["message"])
    assert "54fadb412c4e40cdbaed9335e4c35a9e" not in msg and "<ACCOUNT>" in msg and "<IP>" in msg
    assert mask_variables(msg) == "<IP> HTTP_GET <PATH> HTTP/<NUM> status: <NUM> len: <NUM> time: <NUM>"
    assert mask_variables("[instance: 0f079bdd-4117-4f6a-8b49-f3fb720b483c] VM Paused (Lifecycle Event)") == \
        "VM Paused (Lifecycle Event)"


def test_openstack_taxonomy():
    assert categorize('<IP> HTTP_GET <PATH> HTTP/<NUM>" status: <NUM>') == "api_request"
    assert categorize("Took <NUM> seconds to spawn the instance on the hypervisor.") == "vm_lifecycle"
