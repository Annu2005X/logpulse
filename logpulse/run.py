"""LogPulse orchestrator: run every agent in order, end to end.

    python -m logpulse.run --all                # everything, both datasets
    python -m logpulse.run --dataset openstack  # one dataset (about 40 s)
    python -m logpulse.run --dataset bgl --skip-pipeline
    python -m logpulse.run --dataset openstack --staged   # what the dashboard's Run button uses

Order (each step reads only what the previous steps wrote):
  1. pipeline        ingest -> parse -> metrics -> detect -> early warning   (Day 1)
  2. log_analysis    Agent 2: findings in plain words                         (Day 1)
  3. correlation     Agent 3: anomalies -> incidents, root cause              (Day 2)
  4. prediction      Agent 4: risk of an incident in the next 2 h             (Day 2)
  5. recommendation  Agent 5: actions, confidence, recovery time              (Day 2)
  6. advisor         Agent 6: scripted questions, graded                      (Day 2)

Each step runs in its own process (same Python), so a failure stops the run with a clear message.
Progress goes to data/processed/run_status.json (read by the dashboard) and timings to run_log.json.

--staged writes every output to data/processed/_staging/ first and copies it over the live results
only when all steps succeeded, so a failed run never leaves the dashboard half-updated.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "data" / "processed"
STAGING = LIVE / "_staging"
STATUS = LIVE / "run_status.json"
STALE_AFTER_S = 20 * 60          # a "running" status older than this is treated as dead
STEPS = [
    ("pipeline", "logpulse.pipeline", []),
    ("log_analysis", "logpulse.agents.log_analysis", []),
    ("correlation", "logpulse.agents.correlation", []),
    ("prediction", "logpulse.agents.prediction", []),
    ("recommendation", "logpulse.agents.recommendation", []),
    ("advisor", "logpulse.agents.advisor", ["--eval"]),
]
DATASET_KEYS = ["bgl", "openstack"]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_status() -> dict:
    try:
        return json.loads(STATUS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":                      # os.kill(pid, 0) would terminate the process on Windows
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259                          # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def is_running(st: dict | None = None) -> bool:
    st = read_status() if st is None else st
    if st.get("state") != "running" or not _pid_alive(st.get("pid")):
        return False
    try:
        age = time.time() - datetime.fromisoformat(st["updated"]).timestamp()
    except (KeyError, ValueError):
        return False
    return age < STALE_AFTER_S


def write_status(st: dict, path: Path | None = None):
    path = path or STATUS
    st["updated"] = _now()
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
    for i in range(20):                     # atomic swap; Windows refuses it while a reader has the file open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (i + 1))
    tmp.unlink(missing_ok=True)             # status is best effort: never let it kill the run


def _write_status(st: dict):
    write_status(st, STATUS)


def copy_tree(src: Path, dst: Path, retries: int = 5):
    """Copy every file of src over dst (Windows may briefly lock a file the dashboard is reading)."""
    for f in src.rglob("*"):
        if f.is_dir():
            continue
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        for i in range(retries):
            try:
                shutil.copy2(f, out)
                break
            except PermissionError:
                if i == retries - 1:
                    raise
                time.sleep(0.5 * (i + 1))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        return _main()
    except Exception as e:                  # record any crash, so the dashboard never waits on a dead run
        st = read_status()
        if st.get("pid") == os.getpid() and st.get("state") == "running":
            st.update(state="failed", finished=_now(), current=None,
                      error=f"The run stopped unexpectedly: {type(e).__name__}: {e}")
            _write_status(st)
        shutil.rmtree(STAGING, ignore_errors=True)
        raise


def _main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASET_KEYS, default="bgl")
    ap.add_argument("--all", action="store_true", help="run both datasets")
    ap.add_argument("--skip-pipeline", action="store_true",
                    help="reuse the Day 1 parsed data (the slowest step)")
    ap.add_argument("--staged", action="store_true",
                    help="write to a staging folder; replace the live results only if every step succeeds")
    ap.add_argument("--quiet", action="store_true", help="hide each step's output")
    a = ap.parse_args()

    other = {}
    try:
        other = json.loads((LIVE / "newlogs_status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if is_running() or is_running(other):
        print("Another LogPulse run or new-logs check is in progress; not starting a second one.")
        return 2

    keys = DATASET_KEYS if a.all else [a.dataset]
    target = ["--all"] if a.all else ["--dataset", a.dataset]
    quiet = a.quiet or a.staged
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    status = {"state": "running", "target": keys, "started": _now(), "pid": os.getpid(), "staged": a.staged,
              "steps": [{"step": n, "status": "skipped" if (n == "pipeline" and a.skip_pipeline) else "waiting",
                         "seconds": None} for n, _, _ in STEPS], "error": None}
    _write_status(status)

    if a.staged:                                # start from a copy so --skip-pipeline still has its inputs
        shutil.rmtree(STAGING, ignore_errors=True)
        for k in keys:
            if (LIVE / k).exists():
                shutil.copytree(LIVE / k, STAGING / k)
        env["LOGPULSE_DATA_DIR"] = str(STAGING)

    log = {"started": status["started"], "target": target, "staged": a.staged, "steps": []}
    total = time.perf_counter()
    failed = None
    for i, (name, module, extra) in enumerate(STEPS):
        if status["steps"][i]["status"] == "skipped":
            log["steps"].append({"step": name, "status": "skipped"})
            print(f"-- {name}: skipped")
            continue
        status["steps"][i]["status"] = "running"
        status["current"] = name
        _write_status(status)
        print(f"== {name} ({module})", flush=True)
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, "-m", module, *target, *extra], cwd=ROOT,
                           capture_output=quiet, text=True, encoding="utf-8", errors="replace", env=env)
        secs = round(time.perf_counter() - t0, 1)
        ok = p.returncode == 0
        status["steps"][i].update(status="ok" if ok else "failed", seconds=secs)
        log["steps"].append({"step": name, "status": "ok" if ok else "failed", "seconds": secs})
        print(f"   {name}: {'ok' if ok else 'FAILED'} in {secs} s", flush=True)
        if not ok:
            failed = name
            tail = ((p.stderr or "") + (p.stdout or ""))[-1500:] if quiet else "see the terminal output"
            status["error"] = f"{name} failed (exit code {p.returncode}).\n{tail}".strip()
            if quiet:
                print(tail)
            for s in status["steps"][i + 1:]:
                s["status"] = "not run"
            break
        _write_status(status)

    if a.staged:
        if failed is None:
            status["current"] = "publishing results"
            _write_status(status)
            try:
                for k in keys:
                    copy_tree(STAGING / k, LIVE / k)
            except OSError as e:
                failed = "publish"
                status["error"] = f"Could not replace the live results: {e}"
        shutil.rmtree(STAGING, ignore_errors=True)

    log["seconds"] = round(time.perf_counter() - total, 1)
    log["ok"] = failed is None
    (LIVE / "run_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    status.update(state="done" if failed is None else "failed", finished=_now(), seconds=log["seconds"], current=None)
    _write_status(status)
    print(f"\nLogPulse run {'complete' if failed is None else 'stopped'} in {log['seconds']} s"
          + ("" if failed is None else " - the live results were left unchanged" if a.staged else ""))
    return 0 if failed is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
