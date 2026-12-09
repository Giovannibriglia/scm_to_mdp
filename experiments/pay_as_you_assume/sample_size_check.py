"""A check of the sample-size statements by simulation, on the system of their worked example: 10 binary
inputs drawn independently and uniformly, 9 targets, each with 4 parents; the probability of a target being
1 is 0.1 + 0.2 * (number of its parents that are 1), so each parent changes it by 0.2 in every context.
Largest tested size 5, delta = 0.05. Modes: "pooled" (the pooled test's lower bound and the recommended
bound, per target) and "pair" (the pair tests' lower bound). Prints one JSON line per repetition."""

import json
import sys
import time

import numpy as np

from scm_to_mdp.discovery.pair_rule import Transitions, learn_structure
from scm_to_mdp.discovery.pooled_rule import default_set, pooled_rule
from scm_to_mdp.scm_learning.confidence_sequence import unspent_share

D, TARGETS, Q, K, DELTA = 10, 9, 4, 5, 0.05
PARENTS = [tuple(sorted((i + j) % D for j in range(Q))) for i in range(TARGETS)]


def sample(n: int, rng) -> Transitions:
    X = rng.integers(0, 2, (n, D))
    p = np.stack([0.1 + 0.2 * X[:, list(pa)].sum(1) for pa in PARENTS], axis=1)
    Y = (rng.random((n, TARGETS)) < p).astype(np.int64)
    return Transitions(X, (2,) * D, Y, TARGETS)


if __name__ == "__main__":
    n, mode, first, reps = int(float(sys.argv[1])), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    for seed in range(first, first + reps):
        data = sample(n, np.random.default_rng(seed))
        t0 = time.perf_counter()
        out = {"transitions": n, "mode": mode, "seed": seed}
        if mode == "pooled":
            alpha = DELTA * unspent_share(D) / 2 / TARGETS
            lower, size, contains, rejected = [], [], [], 0
            for i, pa in enumerate(PARENTS):
                res = pooled_rule(data, i, K, alpha)
                rejected += pa not in res["kept"][Q]
                L = res["lower_bound"]
                start = max(res["kept"][L], key=lambda A: res["scores"](A)[0])
                chosen, _, _ = default_set(res["scores"], start, K)
                lower.append(L)
                size.append(len(chosen))
                contains.append(set(pa) <= set(chosen))
            out |= {"lower": lower, "recommended": size, "contains": contains, "true set rejected": rejected}
        else:
            structures, _, _ = learn_structure(data, K, DELTA)
            out |= {"lower": [s.lower_bound for s in structures]}
        out["seconds"] = time.perf_counter() - t0
        print(json.dumps(out), flush=True)
