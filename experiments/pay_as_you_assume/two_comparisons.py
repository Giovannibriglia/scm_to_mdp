"""Two comparisons on the protocol of the paper (protocol.py), both on the same logged data of each run.

1. What the tests gain: our intervals against the same hull with NO set rejected, under the same bounds.
       ours                  certified_parents.fit, HullIntervals (as in the paper)
       none rejected         the same intervals and levels, every candidate set kept
       none rejected, all budget   the hull over every set of exactly k_i inputs, with delta spent on the
                             cells of one set per variable and on the cells of all inputs (half each). Without
                             tests, no statement about other sets is needed. It is valid for ONE vector of
                             bounds fixed before the data: the best case for this baseline. At our default
                             bounds, which depend on the data, it has no guarantee.
   Bounds: the true in-degrees (a true assumption, the same for every arm), and our defaults; also our
   value with no bound. A variable with more than K parents gets no bound.
2. The pair rule against Ost & Takahashi (baselines/ost_takahashi.py): the inputs each certifies as
   parents and the lower bound on the in-degree, at delta = 0.05 for all variables together; and the parent
   sets returned by their two-step estimator (5 inputs proposed; alpha = C log n as in their Section 4, over
   a grid of C).

    python experiments/pay_as_you_assume/two_comparisons.py run "SysAdmin 9" 10000 0
    python experiments/pay_as_you_assume/two_comparisons.py all [seeds = 10]
Output: outputs/pay_as_you_assume/two_comparisons.jsonl
"""

import dataclasses
import json
import math
import sys
import time
from pathlib import Path

OUT = Path("outputs/pay_as_you_assume/two_comparisons.jsonl")
SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0)  # C in alpha = C log(n)
EVERY = 10**6  # no cap on the number of sets in a hull


def no_rejection(structure):
    """The same discovery with every candidate set kept (and so no lower bound)."""
    D = len(structure.data.inputs)
    everything = {k: [((), tuple(range(D)))] for k in range(structure.max_bound + 1)}
    return dataclasses.replace(
        structure,
        structures=[dataclasses.replace(s, lower_bound=0, blocks=everything) for s in structure.structures],
    )


def all_budget(structure, intervals, kappa):
    """FactorBounds of the hull over every set of k_i inputs, delta on that hull and on the full cells."""
    import itertools

    from scm_to_mdp.scm_learning.confidence_sequence import OwnCellsLevel
    from scm_to_mdp.scm_learning.hull_intervals import FactorModel, cell_table, kappa_label

    T, D = structure.transitions, len(structure.data.inputs)
    level = OwnCellsLevel(list(T.cards), T.target_cards, structure.delta / 2)
    groups = []
    for i, k in enumerate(kappa):
        sets = [] if k is None else [list(itertools.combinations(range(D), k))]
        groups.append([
            [cell_table(T, i, Q, level, structure.cache, intervals.bank.dense_cells) for Q in g]
            for g in (*sets, [tuple(range(D))])
        ])  # fmt: skip
    return intervals._bounds(FactorModel(groups, tuple(range(T.n_state))), {"kappa": kappa_label(kappa)})


def compare_hulls(ctx, structure) -> list:
    import protocol as p

    from scm_to_mdp.discovery.pair_rule import block_summary
    from scm_to_mdp.scm_learning.hull_intervals import HullIntervals, kappa_label

    data, K = ctx["data"], structure.max_bound
    D = len(data.inputs)
    degree = [len(ctx["parents"][v]) for v in data.state_vars]
    true = tuple(None if d > K else d for d in degree)
    ours, none = HullIntervals(structure), HullIntervals(no_rejection(structure), most_sets=EVERY)
    out = []

    def add(bounds_name, kappa, arm, made):
        bounds, empty = made
        got = p.robust_arm(ctx, arm, bounds)
        holds = all(k is None or k >= d for k, d in zip(kappa, degree, strict=True))
        out.append(
            {
                "bounds": bounds_name,
                "kappa": kappa_label(kappa),
                "assumption holds": holds,
                "empty": empty,
                **got,
            }
        )

    for name in ("true", "default"):
        kappa = true if name == "true" else structure.default
        if name == "default" and kappa == true:
            out += [{**a, "bounds": "default"} for a in out]
            break
        # a true bound below L_i would be an error of the tests (probability <= delta): reported, not hidden
        if any(k is not None and (f is None or k < f) for k, f in zip(kappa, structure.floors, strict=True)):
            out.append({"bounds": name, "kappa": kappa_label(kappa), "arm": "ours", "refuted": True})
        else:
            add(name, kappa, "ours", ours.bounds(kappa))
        add(name, kappa, "none rejected", none.bounds(kappa))
        add(name, kappa, "none rejected, all budget", all_budget(structure, ours, kappa))
    add("no bound", (None,) * len(true), "ours", ours.bounds((None,) * len(true)))
    sets = [
        None if k is None or f is None else [block_summary(s.blocks[k], k, D)["count"], math.comb(D, k)]
        for s, k, f in zip(structure.structures, true, structure.floors, strict=True)
    ]
    return out, sets


def compare_parents(ctx, structure) -> list:
    import numpy as np

    from scm_to_mdp.baselines import ost_takahashi as ot

    data, T = ctx["data"], structure.transitions
    X, cards, n = np.asarray(T.inputs, np.int64), list(T.cards), len(T.inputs)
    sure = ot.certified_alpha(n, cards, T.target_cards, structure.delta)
    out = []
    for i, v in enumerate(data.state_vars):
        y, r = np.asarray(T.next_values[:, i], np.int64), T.target_cards[i]
        pair, half = structure.pair_result[0][i], n // 2
        proposal = ot.forward(X[:half], y[:half], cards, r, 5)
        cut = lambda a: ot.pcp(X[half:], y[half:], cards, r, proposal, a)  # noqa: B023, E731
        out.append({
            "parents": [data.inputs.index(x) for x in ctx["parents"][v]],
            "pair certified": list(pair.certified_no_assumption), "pair lower": pair.lower_bound,
            "lower": structure.floors[i], "default set": list(structure.info[i].get("indices", ())) or None,
            "pcp": list(ot.pcp(X, y, cards, r, range(len(cards)), sure)), "proposal": list(proposal),
            "fsc": {str(C): list(cut(C * math.log(n))) for C in GRID},
        })  # fmt: skip
    return out


def run(domain: str, n: int, seed: int) -> None:
    import protocol as p

    from scm_to_mdp.discovery import certified_parents

    ctx = p.setup(domain, n, seed)
    t0 = time.perf_counter()
    structure = certified_parents.fit(ctx["data"], p.DELTA)
    seconds = time.perf_counter() - t0
    variables = compare_parents(ctx, structure)
    arms, sets = compare_hulls(ctx, structure)
    print(json.dumps({"domain": domain, "transitions": n, "seed": seed, "K": structure.max_bound,
                      **{k: ctx[k] for k in ("optimum", "logger", "random")}, "arms": arms,
                      "kept and all sets at the true bound": sets, "variables": variables,
                      "inputs": len(ctx["data"].inputs), "fit seconds": seconds,
                      "seconds": time.perf_counter() - t0}))  # fmt: skip


def run_all(seeds: int) -> None:
    from pool import run_jobs
    from protocol import EXTRA, MAIN

    done = set()
    if OUT.exists():
        rows = map(json.loads, OUT.read_text().splitlines())
        done = {(r["domain"], r["transitions"], r["seed"]) for r in rows if "error" not in r}
    jobs = [
        (
            f"{d} {n} {s}",
            [sys.executable, __file__, "run", d, n, s],
            {"domain": d, "transitions": n, "seed": s},
        )
        for s in range(seeds)
        for n in SIZES
        for d in (*MAIN, *EXTRA)
        if (d, n, s) not in done
    ]
    run_jobs(jobs, OUT, timeout=2400)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(float(sys.argv[3])), int(sys.argv[4]))
    else:
        run_all(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
