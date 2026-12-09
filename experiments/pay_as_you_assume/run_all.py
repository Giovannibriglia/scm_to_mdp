"""Every run on Simao & Spaan's protocol (run_one.py), each in its own process, in parallel, with a time
limit and a memory limit. Results are appended to outputs/pay_as_you_assume/runs.jsonl; runs already there
are skipped.
Seeds go first to last, so a partial file is a complete comparison on fewer seeds."""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

OUT = Path("outputs/pay_as_you_assume/runs.jsonl")
WORKERS, TIMEOUT, MEMORY_GB = 5, 900, 8.0
MAIN = ("SysAdmin 9", "Stock Trading 3x2", "Taxi")
SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
RUNS = [
    (d, n, s, g)
    for s in range(SEEDS)
    for n in SIZES
    for d in MAIN
    for g in ("merged", "spibb", "oracle", "lagonly", "slvariant", "safe")
]
RUNS += [(d, 10_000, s, "sens") for s in range(5) for d in MAIN[:2]]


def done() -> set:
    if not OUT.exists():
        return set()
    rows = map(json.loads, OUT.read_text().splitlines())  # a run that hit a limit is tried again
    return {(r["domain"], r["transitions"], r["seed"], r["group"]) for r in rows if "error" not in r}


def run(job):
    d, n, s, g = job
    cmd = [sys.executable, str(Path(__file__).with_name("run_one.py")), d, str(n), str(s), g]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    start, why = time.time(), None
    while proc.poll() is None:
        time.sleep(1.0)
        try:
            rss = psutil.Process(proc.pid).memory_info().rss / 1e9
        except psutil.Error:
            rss = 0.0
        if rss > MEMORY_GB:
            why = f"memory limit ({MEMORY_GB} GB)"
        elif time.time() - start > TIMEOUT:
            why = f"time limit ({TIMEOUT} s)"
        if why:
            proc.kill()
            break
    out, err = proc.communicate()
    line = [x for x in out.splitlines() if x.startswith("{")]
    base = {"domain": d, "transitions": n, "seed": s, "group": g}
    rec = json.loads(line[-1]) if line and why is None else {**base, "error": why or err[-1500:]}
    with OUT.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(d, n, s, g, rec.get("error", f"{rec.get('seconds', 0):.0f}s")[:80], flush=True)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    todo = [j for j in RUNS if j not in done()]
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(run, todo))
    print("all done")
