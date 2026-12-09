"""The further domains (protocol.EXTRA): our method and the oracle with the true graph, each run in its own
process, in parallel, with a time limit and a memory limit (pool.py). Results are appended to
outputs/pay_as_you_assume/extra.jsonl; runs already there are skipped. Seeds go first to last and sizes
small to large, so a partial file is a complete comparison on fewer seeds.

    python experiments/pay_as_you_assume/run_extra.py [seeds = 5] [largest size = 30000]
"""

import json
import sys
from pathlib import Path

from pool import run_jobs
from protocol import EXTRA

OUT = Path("outputs/pay_as_you_assume/extra.jsonl")
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
LARGEST = int(float(sys.argv[2])) if len(sys.argv) > 2 else 30_000
SIZES = [n for n in (1_000, 3_000, 10_000, 30_000, 100_000) if n <= LARGEST]
GROUPS = ("ours", "oracle")
RUNS = [(d, n, s, g) for s in range(SEEDS) for n in SIZES for d in EXTRA for g in GROUPS]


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
