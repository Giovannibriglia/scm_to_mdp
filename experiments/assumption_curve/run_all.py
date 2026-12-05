"""Every validation run, each in its own process, in parallel; results appended to
outputs/assumption_curve/runs.jsonl (runs already there are skipped)."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORKERS, TIMEOUT = 6, 1200
SETS = {
    "main": [(d, n, s, "none", "random") for d in ("SysAdmin 5", "Coffee", "Chemistry") for n in (10_000, 100_000) for s in range(5)]
    + [("Chemistry", 100_000, s, "300000", "random") for s in range(5)],  # planning budget of 300 kB beyond the data
    "new domains": [
        (d, n, s, "none", "random")
        for d in ("Taxi", "FrozenLake 4x4", "Sepsis medium", "Drone 4", "Stock Trading 2x2", "Aircraft 3x3")
        for n in (10_000, 100_000)
        for s in range(5)
    ]
    + [(d, 100_000, s, "none", logger) for d, logger in (("SysAdmin 5", "repair_broken"), ("Sepsis medium", "diabetes_aware")) for s in range(5)],
}
SET = sys.argv[1] if len(sys.argv) > 1 else "main"
RUNS = SETS[SET]
OUT = Path("outputs/assumption_curve/runs.jsonl" if SET == "main" else "outputs/assumption_curve/runs_new_domains.jsonl")


def done() -> set:
    if not OUT.exists():
        return set()
    return {
        (r["domain"], r["transitions"], r["seed"], r["budget"], r.get("logger", "random"))
        for r in map(json.loads, OUT.read_text().splitlines())
    }


def run(job):
    d, n, s, b, logger = job
    cmd = [sys.executable, str(Path(__file__).with_name("run_one.py")), d, str(n), str(s), b, logger]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
        line = [x for x in out.stdout.splitlines() if x.startswith("{")]
        rec = (
            json.loads(line[-1])
            if line
            else {"domain": d, "transitions": n, "seed": s, "budget": b, "logger": logger, "error": out.stderr[-2000:]}
        )
    except subprocess.TimeoutExpired:
        rec = {"domain": d, "transitions": n, "seed": s, "budget": b, "logger": logger, "error": f"timeout {TIMEOUT}s"}
    with OUT.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(d, n, s, b, logger, "error" if "error" in rec else f"{rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    todo = [j for j in RUNS if j not in done()]
    todo.sort(key=lambda j: (j[0] != "Chemistry", -j[1]))  # the slowest first
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(run, todo))
    print("all done")
