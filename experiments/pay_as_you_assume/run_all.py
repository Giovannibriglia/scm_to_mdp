"""Every run on Simao & Spaan's protocol (run_one.py), each in its own process, in parallel, with a time
limit and a memory limit (pool.py). Results are appended to outputs/pay_as_you_assume/runs.jsonl; runs
already there are skipped. Seeds go first to last, so a partial file is a complete comparison on fewer seeds."""

import json
import sys
from pathlib import Path

from pool import run_jobs

OUT = Path("outputs/pay_as_you_assume/runs.jsonl")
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


if __name__ == "__main__":
    finished, script = done(), Path(__file__).with_name("run_one.py")
    jobs = [
        (f"{d} {n} {s} {g}", [sys.executable, script, d, n, s, g],
         {"domain": d, "transitions": n, "seed": s, "group": g})
        for d, n, s, g in RUNS
        if (d, n, s, g) not in finished
    ]  # fmt: skip
    run_jobs(jobs, OUT)
