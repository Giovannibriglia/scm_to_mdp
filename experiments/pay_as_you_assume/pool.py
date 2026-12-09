"""Runs of the experiments as subprocesses: in parallel, each under a time limit and a memory limit.

A run is one command that prints JSON lines. `run_limited` starts it, watches its memory once a second and
kills it when a limit is passed. `run_jobs` runs many of them, WORKERS at a time, and appends the JSON lines
of each finished run to a file, so a stopped batch can be started again (the drivers skip what is saved).

Environment variables: PAYA_WORKERS (parallel runs, default 5), PAYA_TIMEOUT (seconds, default 900),
PAYA_MEMORY_GB (default 8).
"""

import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

WORKERS = int(os.environ.get("PAYA_WORKERS", 5))
TIMEOUT = float(os.environ.get("PAYA_TIMEOUT", 900))
MEMORY_GB = float(os.environ.get("PAYA_MEMORY_GB", 8.0))
_WRITE = threading.Lock()


def memory_gb(pid: int) -> float:
    """Resident memory of a process and its children, in GB (0 if it has ended)."""
    try:
        process = psutil.Process(pid)
        return sum(p.memory_info().rss for p in [process, *process.children(recursive=True)]) / 1e9
    except psutil.Error:
        return 0.0


def run_limited(cmd: list, timeout: float = TIMEOUT, limit_gb: float = MEMORY_GB) -> tuple[list, str | None]:
    """(the JSON lines the command printed, why it failed or None)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    start, why = time.time(), None
    while proc.poll() is None:
        time.sleep(1.0)
        if memory_gb(proc.pid) > limit_gb:
            why = f"memory limit ({limit_gb:g} GB)"
        elif time.time() - start > timeout:
            why = f"time limit ({timeout:g} s)"
        if why:
            proc.kill()
            break
    out, err = proc.communicate()
    lines = [x for x in out.splitlines() if x.startswith("{")]
    if why is None and (proc.returncode or not lines):
        why = err[-1500:] or "no output"
    return lines, why


def run_jobs(jobs: list, out: Path, timeout: float = TIMEOUT, limit_gb: float = MEMORY_GB) -> None:
    """jobs: (label, command, record) per run. A finished run appends its JSON lines to `out`; a failed one
    appends {**record, "error": why} if a record is given (so the failure is on file), else nothing."""
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} runs, {WORKERS} at a time, each within {timeout:g} s and {limit_gb:g} GB", flush=True)

    def one(job):
        label, cmd, record = job
        start = time.time()
        lines, why = run_limited([str(x) for x in cmd], timeout, limit_gb)
        if why is not None:
            lines = [json.dumps({**record, "error": why})] if record is not None else []
        with _WRITE:
            if lines:
                with out.open("a") as f:
                    f.write("\n".join(lines) + "\n")
        print(label, (why or f"{time.time() - start:.0f} s")[:80], flush=True)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, jobs))
