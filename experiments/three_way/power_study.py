"""Empirical power of the lower bound and of the edge labels of assumption_curve.discovery.learn_structure,
next to the prediction of the power theorem (the pair of a gamma-witness rejects when w(N_c) + w(N_c') < gamma).

Model: 6 binary state variables and one binary action variable (7 inputs). Every target i has two parents,
itself and its left neighbour, and P(x'_i = 1 | parents) = 0.5 + gamma/2 * s_self + gamma/2 * s_neighbour
(s = +1 for value 1, -1 for value 0), clipped to [0.02, 0.98]: each parent's effect, the other fixed, is gamma.
Rows are i.i.d.: inputs uniform, next values from the model.

Per run (one JSON line in outputs/three_way/power.jsonl): the share of targets with lower bound == 2, the share
of true edges with a certified label, whether any label is wrong (a non-parent certified with no assumption or at
a k >= 2, a parent excluded at a k >= 2, a lower bound above 2), seconds. The first line of the file holds the
theorem's prediction: the smallest count per cell N* with 2 * w(N*, alpha(B)) < gamma, for B of size 3 (the two
parents and one more input) and for B = the parents (size 2), where w(N, alpha) is the largest width of
level.confidence_interval at N visits. "needed_count_half" is the same with w(N*, alpha) < gamma: what is needed
when the observed frequencies sit at the true probabilities (two half-widths instead of two widths).

    uv run python experiments/three_way/power_study.py [seeds] [seeds at the largest n]
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from scm_to_mdp.assumption_curve.discovery import Transitions, learn_structure
from scm_to_mdp.assumption_curve.level import Level, confidence_interval

N_STATE, N_ACTION, DELTA, MAX_BOUND = 6, 1, 0.05, 3
D = N_STATE + N_ACTION
CARDS = (2,) * D
GAMMAS = (0.05, 0.1, 0.2, 0.4)
SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
OUT = Path(__file__).resolve().parents[2] / "outputs" / "three_way" / "power.jsonl"


def parents(i: int) -> tuple[int, int]:
    return (i, (i - 1) % N_STATE)


def sample(gamma: float, n: int, seed: int) -> Transitions:
    rng = np.random.default_rng([seed, n, round(gamma * 1000)])
    X = rng.integers(0, 2, size=(n, D))
    sign = 2 * X[:, :N_STATE] - 1
    p = np.clip(0.5 + gamma / 2 * sign + gamma / 2 * np.roll(sign, 1, axis=1), 0.02, 0.98)
    T = (rng.random((n, N_STATE)) < p).astype(np.int64)
    return Transitions(X, CARDS, T, N_STATE)


def width(N: int, log_alpha: float) -> float:
    """w(N, alpha): the largest width over the number of successes. Exhaustive for N <= 2000; above, the
    maximum is at N / 2 (checked exhaustively up to N = 10^4 for alpha = 1e-3, 1e-6, 1e-10)."""
    k = np.arange(N + 1) if N <= 2000 else np.array([N // 2, (N + 1) // 2])
    lo, hi = confidence_interval(k, np.full(len(k), N), log_alpha)
    return float((hi - lo).max())


def needed_count(gamma: float, log_alpha: float) -> int:
    """The smallest N with 2 * w(N, alpha) < gamma (w is decreasing in N on the range used)."""
    high = 1
    while 2 * width(high, log_alpha) >= gamma:
        high *= 2
    low = high // 2
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if 2 * width(mid, log_alpha) < gamma else (mid, high)
    return high


def prediction() -> dict:
    level = Level(list(CARDS), [2] * N_STATE, DELTA)
    out = {"kind": "prediction", "delta": DELTA, "alpha": {}, "needed_count": {}, "needed_count_half": {}}
    for size in (1, 2, 3):
        log_alpha = level.log_alpha(tuple(range(size)))
        out["alpha"][size] = math.exp(log_alpha)
        out["needed_count"][size] = {str(g): needed_count(g, log_alpha) for g in GAMMAS}
        out["needed_count_half"][size] = {str(g): needed_count(2 * g, log_alpha) for g in GAMMAS}
    return out


def one_run(gamma: float, n: int, seed: int) -> dict:
    data = sample(gamma, n, seed)
    start = time.perf_counter()
    structures, _, _ = learn_structure(data, max_bound=MAX_BOUND, delta=DELTA)
    seconds = time.perf_counter() - start
    exact = edges = edges_no_assumption = under_false_bound = 0
    wrong = []
    for i, s in enumerate(structures):
        pa = set(parents(i))
        exact += s.lower_bound == len(pa)
        if s.lower_bound is None or s.lower_bound > len(pa):
            wrong.append([i, "lower bound", s.lower_bound])
        for x in range(D):
            certified = s.labels[x] != "possible"
            # a claim "if at most k parents" with k < |Pa| is conditional on a false bound: not an error
            if x in pa:
                edges += certified
                edges_no_assumption += s.labels[x] == "no assumption"
                if s.excluded.get(x, -1) >= len(pa):
                    wrong.append([i, "parent excluded", x, s.excluded[x]])
                elif x in s.excluded:
                    under_false_bound += 1
            elif s.labels[x] == "no assumption" or s.largest_certified_k.get(x, -1) >= len(pa):
                wrong.append([i, "non-parent certified", x, s.labels[x]])
            elif certified:
                under_false_bound += 1
    return {
        "kind": "run",
        "gamma": gamma,
        "n": n,
        "seed": seed,
        "share_exact_lower_bound": exact / N_STATE,
        "lower_bounds": [s.lower_bound for s in structures],
        "share_edges_labelled": edges / (2 * N_STATE),
        "share_edges_no_assumption": edges_no_assumption / (2 * N_STATE),
        "wrong": wrong,
        "any_wrong": bool(wrong),
        "claims_under_false_bound": under_false_bound,
        "pairs": sum(s.pairs for s in structures),
        "count_per_cell_size3": n / 8,
        "seconds": round(seconds, 3),
    }


def main(seeds: int, seeds_largest: int) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        f.write(json.dumps(prediction()) + "\n")
        f.flush()
        for gamma in GAMMAS:
            for n in SIZES:
                for seed in range(seeds_largest if n == SIZES[-1] else seeds):
                    f.write(json.dumps(one_run(gamma, n, seed)) + "\n")
                    f.flush()
    rows = [json.loads(line) for line in OUT.read_text().splitlines()]
    runs = [r for r in rows[1:]]
    print("needed count per cell:", rows[0]["needed_count"], "half:", rows[0]["needed_count_half"])
    print("share of targets with lower bound == 2 | share of true edges labelled   (rows gamma, columns n)")
    for gamma in GAMMAS:
        cells = []
        for n in SIZES:
            sel = [r for r in runs if r["gamma"] == gamma and r["n"] == n]
            cells.append(
                f"{np.mean([r['share_exact_lower_bound'] for r in sel]):.2f}|"
                f"{np.mean([r['share_edges_labelled'] for r in sel]):.2f}"
            )
        print(f"gamma={gamma:<5}", "  ".join(cells))
    print("any wrong label:", any(r["any_wrong"] for r in runs), " seconds:", sum(r["seconds"] for r in runs))


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    main(seeds, int(sys.argv[2]) if len(sys.argv) > 2 else seeds)
