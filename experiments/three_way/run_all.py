"""Every run of the three-way comparison, each in its own process, in parallel, with a time limit and a memory
limit (the process is killed when its resident memory passes the limit). Results are appended to
outputs/three_way/runs.jsonl; runs already there are skipped."""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

OUT = Path("outputs/three_way/runs_curve.jsonl")
WORKERS, TIMEOUT, MEMORY_GB = 6, 600, 8.0
MAIN = ("SysAdmin 9", "Stock Trading 3x2", "Taxi")
RUNS = [(d, n, s, g) for d in MAIN for n, seeds in ((1_000, 5), (3_000, 5), (10_000, 5), (30_000, 5), (100_000, 5)) for s in range(seeds)
        for g in ("ours", "schnitzer", "spibb")]  # fmt: skip
RUNS += [
    (d, n, s, g)
    for g in ("plus", "hybrid", "screen", "merged")
    for d in MAIN
    for n in (1_000, 3_000, 10_000, 30_000, 100_000)
    for s in range(5)
]
RUNS += [
    (d, 20_000, s, "solvers")
    for d in ("SysAdmin 4", "SysAdmin 5", "Coffee", "Stock Trading 2x2")
    for s in range(5)
]


def done() -> set:
    if not OUT.exists():
        return set()
    return {
        (r["domain"], r["transitions"], r["seed"], r["group"])
        for r in map(json.loads, OUT.read_text().splitlines())
    }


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
    todo.sort(
        key=lambda j: (
            j[3] not in ("ours", "plus", "hybrid", "screen", "merged"),
            -j[1],
            j[0] != "SysAdmin 9",
        )
    )  # the slowest first
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(run, todo))
    print("all done")
