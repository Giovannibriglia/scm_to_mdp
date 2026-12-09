"""The two checks of the paper's appendix, each run in its own process, in parallel, with a time limit and a
memory limit (pool.py). Results are appended to
outputs/pay_as_you_assume/; runs already there are skipped.

    stress.jsonl        stress_no_upper_bound.py: 1,000, 10,000 and 100,000 transitions, 10 seeds each
    sample_size.jsonl   sample_size_check.py: the pooled rule at 8 sizes (40 seeds), the pair rule at 5 (10)

    python experiments/pay_as_you_assume/run_checks.py
"""

import json
import sys
from pathlib import Path

from pool import run_jobs

HERE, OUT = Path(__file__).parent, Path("outputs/pay_as_you_assume")
STRESS = [(n, seed) for n in (1_000, 10_000, 100_000) for seed in range(10)]
POOLED = [(n, "pooled", s) for n in (300, 600, 1_000, 2_000, 3_000, 6_000, 10_000, 30_000) for s in range(40)]
PAIR = [(n, "pair", s) for n in (1_000, 2_000, 3_000, 6_000, 10_000) for s in range(10)]


def rows(name: str) -> list:
    path = OUT / name
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


if __name__ == "__main__":
    done = {(r["transitions"], r["seed"]) for r in rows("stress.jsonl")}
    jobs = [("stress_no_upper_bound.py", job, "stress.jsonl") for job in STRESS if job not in done]
    done = {(r["transitions"], r["mode"], r["seed"]) for r in rows("sample_size.jsonl")}
    jobs += [
        ("sample_size_check.py", (n, mode, seed, 1), "sample_size.jsonl")
        for n, mode, seed in POOLED + PAIR
        if (n, mode, seed) not in done
    ]
    for name in ("stress.jsonl", "sample_size.jsonl"):
        todo = [(f"{s} {args}", [sys.executable, HERE / s, *args], None) for s, args, n in jobs if n == name]
        run_jobs(todo, OUT / name)
