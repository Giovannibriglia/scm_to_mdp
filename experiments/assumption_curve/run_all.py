"""Every validation run, each in its own process, in parallel; results appended to
outputs/assumption_curve/runs.jsonl (runs already there are skipped)."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("outputs/assumption_curve/runs.jsonl")
WORKERS, TIMEOUT = 6, 1200
RUNS = [
    (d, n, s, "none")
    for d in ("SysAdmin 5", "Coffee", "Chemistry")
    for n in (10_000, 100_000)
    for s in range(5)
]
RUNS += [("Chemistry", 100_000, s, "300000") for s in range(5)]  # planning budget of 300 kB beyond the data


def done() -> set:
    if not OUT.exists():
        return set()
    return {
        (r["domain"], r["transitions"], r["seed"], r["budget"])
        for r in map(json.loads, OUT.read_text().splitlines())
    }


def run(job):
    d, n, s, b = job
    cmd = [sys.executable, str(Path(__file__).with_name("run_one.py")), d, str(n), str(s), b]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
        line = [x for x in out.stdout.splitlines() if x.startswith("{")]
        rec = (
            json.loads(line[-1])
            if line
            else {"domain": d, "transitions": n, "seed": s, "budget": b, "error": out.stderr[-2000:]}
        )
    except subprocess.TimeoutExpired:
        rec = {"domain": d, "transitions": n, "seed": s, "budget": b, "error": f"timeout {TIMEOUT}s"}
    with OUT.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(d, n, s, b, "error" if "error" in rec else f"{rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    todo = [j for j in RUNS if j not in done()]
    todo.sort(key=lambda j: (j[0] != "Chemistry", -j[1]))  # the slowest first
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(run, todo))
    print("all done")
