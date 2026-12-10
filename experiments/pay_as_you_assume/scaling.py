"""How the learning step scales: the parents and the probability intervals, without planning.

Nothing here lists the 2^N states. Data: SysAdmin with N machines (two neighbours each: 4 parents per
variable), actions drawn uniformly, episodes of 40 steps from "all up". Three ways to grow:
    machines      N machines, N next-state variables, N + 1 actions
    together      N variables whose parents act only together (3 parents): without a reboot x_i' = 1 with
                  probability 0.8 if x_i differs from x_(i+1), else 0.2; a reboot of i sets it to 1 (0.95)
    irrelevant    8 machines, and N - 8 further inputs that no machine depends on (two-state chains)
Every method answers the same questions: the parents of each variable, and P(X_i' = 1 | s, a) at 1,000 pairs
(s, a) of fresh logs ("logger") and at 1,000 pairs drawn uniformly from all pairs ("uniform"). A row is one
pair and one variable. For each precision eps we report the share of rows
    resolved      the interval has half-width <= eps (no truth needed)
    right         the midpoint, or the estimate, is within eps of the truth
    wrong         resolved, but not right
    pairs         resolved for every variable of the pair
next to "shown", the share of all pairs that occur in the log. For our method, "why" splits the rows of the
first 8 variables at eps = 0.1, in this order: the cell of the true parents is not in the log ("not logged");
the log leaves the row open under k even without noise ("ambiguous"); the true parents would not resolve it
either ("few samples"); they would, our method does not ("unknown parents"); resolved. Each run is a process
on one thread, within a time and a memory limit.

    both, K       our method (pair rule and pooled rule), largest set size K, default bounds
    pooled, K     our method with the pooled rule only
    oracle        the true parents given: only the intervals
    table         no structure: every variable depends on all inputs; only the intervals
    ceiling, k    not a learner: what the logged pairs would determine under the bound k if their laws were
                  known without noise (identified.py), for the first 8 variables
    lasso         lag-only DYNOTEARS (discovery/dynotears.py), intervals on its graph
    strehl        the structure learner of SL-SPIBB (baselines/spibb.sl_factor), given the true in-degree,
                  asked at these pairs only; it returns estimates, no parents and no intervals
    ost           Ost & Takahashi's two-step estimator (5 inputs proposed), intervals on its result

    python experiments/pay_as_you_assume/scaling.py run machines 16 10000 0 "both, 5"
    python experiments/pay_as_you_assume/scaling.py all [seeds = 3]
Output: outputs/pay_as_you_assume/scaling.jsonl. For each method, size of data and seed, N grows until a limit
is hit; larger N are then not tried.
"""

import json
import math
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

OUT = Path("outputs/pay_as_you_assume/scaling.jsonl")
DELTA, CORE, QUERIES, HORIZON = 0.05, 8, 1_000, 40
SIZES = (10_000, 100_000)
KINDS = ("machines", "together", "irrelevant")
GRID = (8, 12, 16, 20, 24, 32, 48, 60)  # at most 62 inputs: identified.py codes a set as a 64-bit integer
MOST_SETS = 5_000  # sets in a hull; our default of 64 made the intervals trivial with few data
METHODS = (
    "oracle",
    "table",
    "ceiling, 4",
    "ceiling, 5",
    "lasso",
    "ost",
    "pooled, 5",
    "both, 4",
    "both, 5",
    "strehl",
)
WHY = ("not logged", "ambiguous", "few samples", "unknown parents", "resolved")
EPS = (0.05, 0.1, 0.15, 0.2, 0.3)
TIMEOUT, MEMORY_GB = 600, 8
OST_C = 0.02  # alpha = C log n in the second step of Ost & Takahashi


def structure(kind: str, N: int):
    """(n, next_law, parents): the number of variables, the function (states [m, N], actions [m]) ->
    P(next = 1) [m, n], and the true parents of every variable (the action is input N)."""
    from scm_to_mdp.envs.sysadmin import neighbours, p_up

    n = CORE if kind == "irrelevant" else N
    if kind == "together":

        def law(s, a):
            p = np.where(s != np.roll(s, -1, axis=1), 0.8, 0.2)
            return np.where(a[:, None] == np.arange(1, n + 1), 0.95, p)

        return n, law, [tuple(sorted({i, (i + 1) % n, N})) for i in range(n)]
    near = neighbours(n, "bidirectional")

    def law(s, a):
        down = np.stack([(s[:, near[i]] == 0).any(1) for i in range(n)], 1)
        return p_up(s[:, :n], down, a[:, None] == np.arange(1, n + 1))

    return n, law, [tuple(sorted({i, *near[i], N})) for i in range(n)]


def simulate(kind: str, N: int, T: int, seed: int):
    """(inputs [T, N + 1] with the action last, next values [T, n], P(next = 1) [T, n])."""
    rng, (n, law, _) = np.random.default_rng(seed), structure(kind, N)
    runs = -(-T // HORIZON)
    s, extra = np.ones((runs, n), np.int64), rng.integers(0, 2, (runs, N - n))
    X, Y, P = [], [], []
    for _ in range(HORIZON):
        a = rng.integers(0, n + 1, runs)
        p = law(s, a)
        X.append(np.c_[s, extra, a])
        s = (rng.random((runs, n)) < p).astype(np.int64)
        Y.append(s)
        P.append(p)
        extra = np.where(rng.random(extra.shape) < 0.9, extra, 1 - extra)
    return np.concatenate(X)[:T], np.concatenate(Y)[:T], np.concatenate(P)[:T]


def uniform_pairs(kind: str, N: int, seed: int):
    """(pairs [QUERIES, N + 1], P(next = 1) [QUERIES, n]): states and actions drawn uniformly."""
    rng, (n, law, _) = np.random.default_rng(20_000 + seed), structure(kind, N)
    s, a = rng.integers(0, 2, (QUERIES, N)), rng.integers(0, n + 1, QUERIES)
    return np.c_[s, a], law(s, a)


def _code(values: np.ndarray) -> np.ndarray:
    """One integer per row (the action, the last column, may have many values; the others have two)."""
    return values @ (np.int64(1) << np.r_[np.arange(7, 6 + values.shape[1]), 0])


def shares(truth, lo=None, hi=None, mid=None, known=None) -> dict:
    """The shares of rows of the module docstring, for intervals (lo, hi) or estimates (mid, known)."""
    out = {}
    if lo is not None:
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        out["inside"] = float(((lo <= truth + 1e-9) & (truth <= hi + 1e-9)).mean())
        out["width"] = float(2 * half.mean())
        out["resolved"] = [float((half <= e + 1e-9).mean()) for e in EPS]
        out["pairs"] = [float((half <= e + 1e-9).all(1).mean()) for e in EPS]
        out["wrong"] = [float(((half <= e + 1e-9) & (np.abs(mid - truth) > e + 1e-9)).mean()) for e in EPS]
        known = np.ones(truth.shape, bool)
    else:
        out["known"], out["known pairs"] = float(known.mean()), float(known.all(1).mean())
        out["wrong"] = [float((known & (np.abs(mid - truth) > e + 1e-9)).mean()) for e in EPS]
    out["right"] = [float((known & (np.abs(mid - truth) <= e + 1e-9)).mean()) for e in EPS]
    return out


def learned_intervals(T, sets, queries):
    """(lo, hi) [queries, n] of P(next = 1) with the parents of variable i taken to be sets[i]."""
    from scm_to_mdp.scm_learning.confidence_sequence import IntervalCache, OwnCellsLevel
    from scm_to_mdp.scm_learning.hull_intervals import cell_table

    level, cache = OwnCellsLevel(list(T.cards), T.target_cards, DELTA), IntervalCache()
    got = [cell_table(T, i, Q, level, cache, 4096).lookup(queries) for i, Q in enumerate(sets)]
    return np.stack([lo[:, 1] for lo, _ in got], 1), np.stack([hi[:, 1] for _, hi in got], 1)


def run(kind: str, N: int, T: int, seed: int, method: str) -> None:
    import pandas as pd
    from identified import ambiguity

    from scm_to_mdp.discovery.pair_rule import Transitions

    X, Y, P = simulate(kind, N, T, seed)
    fresh, uniform = simulate(kind, N, QUERIES, 10_000 + seed), uniform_pairs(kind, N, seed)
    Q, truth = np.concatenate([fresh[0], uniform[0]]), np.concatenate([fresh[2], uniform[1]])
    part = {"logger": slice(0, QUERIES), "uniform": slice(QUERIES, None)}
    n, D = Y.shape[1], N + 1
    states = [f"m{i}" for i in range(n)]
    names = [*states, *(f"z{i}" for i in range(N - n)), "reboot"]
    cards = (2,) * N + (n + 1,)
    frame = pd.DataFrame(np.c_[X, Y], columns=[*names, *(v + "'" for v in states)])
    data = SimpleNamespace(df=frame, inputs=names, state_vars=states, next_vars=[v + "'" for v in states],
                           action_vars=["reboot"], cards=dict(zip(names, cards, strict=True)))  # fmt: skip
    log = Transitions(X, cards, Y, n, tuple(names))
    true = structure(kind, N)[2]
    name, K = method.split(",")[0], int(method.split(",")[1]) if "," in method else None
    distinct = len(np.unique(X, axis=0))
    out = {"distinct rows": distinct, "shown": distinct / (2.0**N * (n + 1))}
    sets = lo = hi = None
    t0 = time.perf_counter()
    if name in ("both", "pooled"):
        from scm_to_mdp.discovery import certified_parents
        from scm_to_mdp.scm_learning.hull_intervals import HullIntervals

        def ask(bounds):
            factors, empty = bank.model(bounds).at(Q)
            found = np.stack([a[:, 1] for a, _ in factors], 1), np.stack([b[:, 1] for _, b in factors], 1)
            return *found, int(np.sum(empty))

        fitted = certified_parents.fit(data, DELTA, max_bound=K, pair=name == "both")
        out["structure seconds"] = time.perf_counter() - t0
        sets = [tuple(x.get("indices", ())) for x in fitted.info]
        bank = HullIntervals(fitted, most_sets=MOST_SETS).bank
        lo, hi, empty = ask(fitted.default)
        out["seconds"] = time.perf_counter() - t0
        out |= {"floors": list(fitted.floors), "default": list(fitted.default), "empty": empty, "by k": {}}
        if None not in fitted.floors:  # the same rows under every declared bound (one k for all variables)
            few = range(min(n, CORE))
            best_lo, best_hi = learned_intervals(log, true, Q)
            for k in range(max(fitted.floors), K + 1):
                a, b, _ = ask((k,) * n)
                out["by k"][k] = {w: shares(truth[q], a[q], b[q]) for w, q in part.items()}
                if k < len(true[0]):
                    continue
                left = np.stack([ambiguity(X, P[:, i], cards, k, Q)[0] for i in few], 1)
                seen = np.stack([np.isin(_code(Q[:, true[i]]), _code(X[:, true[i]])) for i in few], 1)
                tests = [
                    ~seen,
                    left > 0.1 + 1e-9,
                    (best_hi - best_lo)[:, few] > 0.2 + 1e-9,
                    (b - a)[:, few] > 0.2 + 1e-9,
                ]
                first = np.select(tests, range(4), 4)
                for w, q in part.items():
                    out["by k"][k][w]["why"] = {c: float((first[q] == j).mean()) for j, c in enumerate(WHY)}
    elif name == "ceiling":
        got = [ambiguity(X, P[:, i], cards, K, Q) for i in range(min(n, CORE))]
        half = np.stack([h for h, _ in got], 1)
        out["possible sets"] = [c for _, c in got]
        out |= {w: {"resolved": [float((half[q] <= e + 1e-9).mean()) for e in EPS],
                    "determined": float((half[q] <= 1e-9).mean())} for w, q in part.items()}  # fmt: skip
    elif name == "strehl":
        from scm_to_mdp.baselines.spibb import sl_factor

        mid, known = np.zeros(truth.shape), np.zeros(truth.shape, bool)
        for a in range(n + 1):
            rows, asked = X[:, -1] == a, Q[:, -1] == a
            for i in range(n):
                logged = X[rows][:, : D - 1], Y[rows][:, i]
                p, ok = sl_factor(Q[asked][:, : D - 1], *logged, [2] * N, 2, 3, 10, 0.2, True)
                mid[asked, i], known[asked, i] = p[:, 1], ok
        out |= {w: shares(truth[q], mid=mid[q], known=known[q]) for w, q in part.items()}
    else:
        if name == "oracle":
            sets = true
        elif name == "table":
            sets = [tuple(range(D))] * n
        elif name == "lasso":
            from scm_to_mdp.discovery import dynotears

            edges = dynotears.fit(data, same_step=False).directed
            sets = [tuple(j for j, x in enumerate(names) if (x, v + "'") in edges) for v in states]
        else:
            from scm_to_mdp.baselines import ost_takahashi as ot

            half, alpha = T // 2, OST_C * math.log(T)
            propose = [ot.forward(X[:half], Y[:half, i], cards, 2, 5) for i in range(n)]
            sets = [
                tuple(sorted(ot.pcp(X[half:], Y[half:, i], cards, 2, S, alpha)))
                for i, S in enumerate(propose)
            ]
        out["structure seconds"] = time.perf_counter() - t0
        lo, hi = learned_intervals(log, sets, Q)
    out.setdefault("seconds", time.perf_counter() - t0)
    if sets is not None:
        out["exact"] = float(np.mean([set(a) == set(b) for a, b in zip(sets, true, strict=True)]))
        out["no parent missed"] = float(np.mean([set(b) <= set(a) for a, b in zip(sets, true, strict=True)]))
        out |= {w: shares(truth[q], lo[q], hi[q]) for w, q in part.items()}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
    print(json.dumps({"kind": kind, "N": N, "inputs": D, "transitions": T, "seed": seed, "method": method,
                      "peak GB": peak, **out}))  # fmt: skip


def run_all(seeds: int) -> None:
    from pool import WORKERS, run_limited

    done = {}
    if OUT.exists():
        for r in map(json.loads, OUT.read_text().splitlines()):
            done[r["kind"], r["N"], r["transitions"], r["seed"], r["method"]] = "limit" in r
    OUT.parent.mkdir(parents=True, exist_ok=True)

    def chain(job):
        kind, T, seed, method = job
        for N in GRID:
            key = (kind, N, T, seed, method)
            if key not in done:
                command = [sys.executable, __file__, "run", kind, str(N), str(T), str(seed), method]
                lines, why = run_limited(command, TIMEOUT, MEMORY_GB)
                if why is not None:
                    head = {"kind": kind, "N": N, "transitions": T, "seed": seed, "method": method}
                    lines = [json.dumps({**head, "limit": why})]
                with OUT.open("a") as f:
                    f.write("\n".join(lines) + "\n")
                print(*key, (why or "ok")[:80], flush=True)
                done[key] = why is not None
            if done[key]:
                return

    jobs = [(k, T, s, m) for s in range(seeds) for k in KINDS for T in SIZES for m in METHODS]
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(chain, jobs))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    else:
        run_all(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
