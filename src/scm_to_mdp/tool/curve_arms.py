"""The assumption-curve method as arms of the pipeline: an adapter from the pipeline's Dataset to the method,
from the method's intervals to FactorBounds (so every existing solver applies), the time split of the
logged episodes, and the two combinations with Schnitzer, Abate, Parker (AAAI 2026) parameter learning.

    ours(kappa)      our intervals at the vector of bounds kappa (assumption_curve.FactorBank), all data, delta
    fed(kappa set)   discovery on the FIRST episodes (part A, a fraction `frac`), then Clopper-Pearson for the
                     union of the kept parent sets over every reported kappa, on the remaining episodes (part B),
                     at the level of those tables only (scm_learning/nbn_intervals.py, n_candidates = 1)
    combined         the intersection of ours (at delta / 2) and fed (at delta / 2): two valid sets, one event
                     each, so the intersection holds with probability >= 1 - delta (Bonferroni; Cai & Low 2004)

The split is by time (part A = the first episodes): valid also for a logger that adapts across episodes, since
part B's structure is then fixed by A (honest_inference_claude, 2026-12-05). Part B's intervals must hold at
random visit counts: nbn_intervals' trajectory union over counts does. Solvers: "box" (interval arithmetic:
compilation/product_bounds.py + solving/robust_vi.py), "mccormick" and "exact" (solving/factored_robust_vi.py),
and "recursive" (assumption_curve/planner.py). This module only adapts; it changes no existing arm.
"""

import dataclasses
import math

import numpy as np

from scm_to_mdp.assumption_curve.curve import RewardModel, _reduce_reward
from scm_to_mdp.assumption_curve.discovery import Transitions, block_summary, learn_structure
from scm_to_mdp.assumption_curve.intervals import FactorBank
from scm_to_mdp.assumption_curve.planner import robust_vi as recursive_vi
from scm_to_mdp.assumption_curve.safe_improvement import certify, improve_on_logger
from scm_to_mdp.compilation import product_bounds
from scm_to_mdp.core import Dataset, FactorBounds, Graph, Solution
from scm_to_mdp.scm_learning import nbn_intervals
from scm_to_mdp.solving import factored_robust_vi, robust_vi

SOLVERS = ("box", "mccormick", "exact", "recursive")


# ---- data -------------------------------------------------------------------------------------------------
def to_transitions(data: Dataset) -> Transitions:
    cards = tuple(data.cards[x] for x in data.inputs)
    return Transitions(data.df[data.inputs].to_numpy(), cards, data.df[data.next_vars].to_numpy(), len(data.state_vars),
                       tuple(data.inputs))  # fmt: skip


def to_reward(data: Dataset) -> RewardModel:
    r = data.reward
    return RewardModel.from_tables(r.R, r.r_next, r.terminal, data.state_cards, data.actions)


def split_episodes(data: Dataset, frac: float) -> tuple[Dataset, Dataset]:
    """(A, B): A = the first ceil(frac * episodes) episodes in time, B = the rest. Every state and action of the
    full data is kept in both (so their bounds share one grid)."""
    if not 0 < frac < 1:
        raise ValueError("frac must be in (0, 1)")
    episodes = data.df.index.get_level_values(0)
    order = np.unique(episodes)  # episodes are numbered in the order they were logged
    cut = order[: math.ceil(frac * len(order))]
    in_a = np.isin(episodes, cut)
    return dataclasses.replace(data, df=data.df[in_a]), dataclasses.replace(data, df=data.df[~in_a])


# ---- our intervals as FactorBounds ------------------------------------------------------------------------
@dataclasses.dataclass
class CurveFit:
    """Discovery and the interval tables of one dataset, shared by every vector of bounds."""

    data: Dataset
    structures: list
    bank: FactorBank
    delta: float

    @property
    def floors(self) -> list:
        return [s.lower_bound for s in self.structures]

    def rows(self) -> np.ndarray:
        """[S * K, D]: every (state, action) of the data's grid, as input values."""
        S, K = len(self.data.B), len(self.data.actions)
        rows = np.zeros((S * K, len(self.data.inputs)), np.int64)
        rows[:, : len(self.data.state_vars)] = np.repeat(self.data.B, K, axis=0)
        rows[:, len(self.data.state_vars) :] = np.tile(self.data.actions, (S, 1))
        return rows

    def parents(self, kappa) -> dict:
        """Per state variable, the union of the kept parent sets at its bound (all inputs if None), by name."""
        D, out = len(self.data.inputs), {}
        for v, s, k in zip(self.data.state_vars, self.structures, kappa, strict=True):
            inputs = range(D) if k is None else sorted(block_summary(s.blocks[k], k, D)["union"])
            out[v] = tuple(self.data.inputs[z] for z in inputs)
        return out


def fit(data: Dataset, delta: float, max_bound: int | None = None, extensions=None) -> CurveFit:
    """extensions: assumption_curve.Extensions (None: the reference method)."""
    transitions = to_transitions(data)
    D = len(transitions.cards)
    max_bound = min(D - 1, 5) if max_bound is None else max_bound
    if extensions is None or not extensions.tight_intervals:
        structures, level, cache = learn_structure(transitions, max_bound, delta)
        return CurveFit(data, structures, FactorBank(transitions, structures, level, cache), delta)
    first, _ = extensions.split(delta, D)
    structures, level, cache = learn_structure(transitions, max_bound, first)
    tight = extensions.tight_level(transitions, delta)
    return CurveFit(
        data, structures, FactorBank(transitions, structures, level, cache, tight_level=tight), delta
    )


def bounds_at(curve: CurveFit, kappa) -> tuple[FactorBounds, int]:
    """FactorBounds of the vector kappa over the data's (state, action) grid, and the number of empty rows
    (an empty intersection refutes kappa on the event; such rows get [0, 1])."""
    data = curve.data
    S, K, n, C = len(data.B), len(data.actions), len(data.state_vars), max(data.state_cards)
    factors, empty = curve.bank.model(kappa).at(curve.rows())
    lo, hi = np.zeros((S * K, n, C)), np.zeros((S * K, n, C))
    for i, (a, b) in enumerate(factors):
        lo[:, i, : a.shape[1]], hi[:, i, : b.shape[1]] = a, b
    info = {"kappa": json_kappa(kappa), "empty_rows": int(sum(empty))}
    return FactorBounds(
        lo.reshape(S, K, n, C), hi.reshape(S, K, n, C), data.state_cards, data.B, data.reward, info=info
    ), int(sum(empty))


def json_kappa(kappa) -> str:
    return "-".join("inf" if k is None else str(k) for k in kappa)


# ---- the combinations ---------------------------------------------------------------------------------------
def fed_bounds(
    data: Dataset,
    kappas,
    delta: float,
    frac: float = 0.5,
    max_bound: int | None = None,
    interval: str = "time_uniform",
    curve_a: CurveFit | None = None,
):
    """Discovery on part A, then per-graph intervals on part B (graph_bounds, at delta) for the union over the
    vectors of bounds of the kept parent sets: one structure covering every reported vector. kappas: a list of
    vectors, or a function of the CurveFit on A returning one (e.g. its lower bounds: chosen from A only).
    The discovery on A needs no level of its own: B's guarantee is conditional on the graph, and holds if the
    graph contains the true parents (true when every |Pa_i| <= k_i, on A's event; delta here is B's level and
    the level of A's discovery). Returns (FactorBounds, graph, CurveFit on A)."""
    part_a, part_b = split_episodes(data, frac)
    curve_a = fit(part_a, delta, max_bound) if curve_a is None else curve_a
    kappas = kappas(curve_a) if callable(kappas) else kappas
    union = {v: set() for v in data.state_vars}
    for kappa in kappas:
        for v, ps in curve_a.parents(kappa).items():
            union[v] |= set(ps)
    parents = {v: tuple(x for x in data.inputs if x in union[v]) for v in data.state_vars}
    return graph_bounds(part_b, parents, delta, interval), Graph(parents=parents), curve_a


INTERVALS = ("cp_fixed", "cp_union", "time_uniform")


def graph_bounds(data: Dataset, parents: dict, delta: float, interval: str = "cp_fixed") -> FactorBounds:
    """Per-factor intervals for a GIVEN graph (parents: state variable -> input names), as Schnitzer, Abate,
    Parker (AAAI 2026, Sec. 4): counts per (parent configuration, next value), delta split over the U unknown
    probabilities of that graph. interval:
        "cp_fixed"      Clopper-Pearson at delta / U, delta / (2U) per tail: the paper's construction (exact for
                        counts fixed in advance; with counts that depend on the data it is the paper's claim)
        "cp_union"      the pipeline's learner (scm_learning/nbn_intervals.py): Clopper-Pearson with a union
                        over the visit counts, valid at random counts
        "time_uniform"  the confidence sequence of assumption_curve/level.py at delta / U: valid at random counts
    A configuration never visited gets the whole simplex. Valid only if the graph contains the true parents."""
    from scipy.stats import beta

    from scm_to_mdp.assumption_curve.level import confidence_interval, target_values

    if interval == "cp_union":
        graph = Graph(parents={v: tuple(parents[v]) for v in data.state_vars})
        return nbn_intervals.learn(data, graph, delta=delta, n_candidates=1)
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {INTERVALS}")
    X, T = data.df[data.inputs].to_numpy(), data.df[data.next_vars].to_numpy()
    cards_in = [data.cards[x] for x in data.inputs]
    S, K, n, C = len(data.B), len(data.actions), len(data.state_vars), max(data.state_cards)
    grid = np.zeros((S * K, len(data.inputs)), np.int64)
    grid[:, :n] = np.repeat(data.B, K, axis=0)
    grid[:, n:] = np.tile(data.actions, (S, 1))
    columns = [[data.inputs.index(x) for x in parents[v]] for v in data.state_vars]
    sizes = [math.prod(cards_in[z] for z in cols) for cols in columns]
    values = [list(range(c)) if interval == "cp_fixed" else target_values(c) for c in data.state_cards]
    unknown = sum(size * len(vals) for size, vals in zip(sizes, values, strict=True))
    lo, hi = np.zeros((S * K, n, C)), np.zeros((S * K, n, C))
    for i, (cols, size, card) in enumerate(zip(columns, sizes, data.state_cards, strict=True)):
        cell, at = np.zeros(len(X), np.int64), np.zeros(len(grid), np.int64)
        for z in cols:
            cell, at = cell * cards_in[z] + X[:, z], at * cards_in[z] + grid[:, z]
        visits = np.bincount(cell, minlength=size)
        for v in values[i]:
            k = np.bincount(cell, weights=(T[:, i] == v), minlength=size)
            if interval == "cp_fixed":
                tail = delta / unknown / 2
                with np.errstate(invalid="ignore"):
                    low = np.where(k > 0, beta.ppf(tail, k, visits - k + 1), 0.0)
                    high = np.where(k < visits, beta.ppf(1 - tail, k + 1, visits - k), 1.0)
                low, high = np.where(visits > 0, low, 0.0), np.where(visits > 0, high, 1.0)
            else:
                low, high = confidence_interval(k, visits, math.log(delta / unknown))
            lo[:, i, v], hi[:, i, v] = low[at], high[at]
        if card == 2 and interval == "time_uniform":
            lo[:, i, 0], hi[:, i, 0] = 1 - hi[:, i, 1], 1 - lo[:, i, 1]
    info = {"interval": interval, "unknown_probabilities": unknown}
    shape = (S, K, n, C)
    return FactorBounds(
        lo.reshape(shape), hi.reshape(shape), data.state_cards, data.B, data.reward, info=info
    )


def intersect(a: FactorBounds, b: FactorBounds) -> tuple[FactorBounds, int]:
    """The intersection of two interval models of the same grid; rows where it is empty (possible only off the
    joint event) get [0, 1]. Returns (bounds, number of empty (s, a, factor) rows)."""
    lo, hi = np.maximum(a.lo, b.lo), np.minimum(a.hi, b.hi)
    cards = a.cards
    bad = np.zeros(lo.shape[:3], bool)
    for i, c in enumerate(cards):
        l, h = lo[:, :, i, :c], hi[:, :, i, :c]
        bad[:, :, i] = (l > h + 1e-12).any(-1) | (l.sum(-1) > 1 + 1e-9) | (h.sum(-1) < 1 - 1e-9)
    lo[bad], hi[bad] = 0.0, 1.0
    for i, c in enumerate(cards):  # padding values stay 0
        lo[:, :, i, c:], hi[:, :, i, c:] = 0.0, 0.0
    return dataclasses.replace(a, lo=lo, hi=hi, info={**a.info, "intersected": True}), int(bad.sum())


# ---- solvers ------------------------------------------------------------------------------------------------
def certify_policy(bounds: FactorBounds, data: Dataset, solution: Solution, gamma: float) -> np.ndarray:
    """A lower bound per state on the value of the policy of `solution` under `bounds`."""
    S, K = bounds.lo.shape[:2]
    probs = solution.probs if solution.probs is not None else np.eye(K)[np.asarray(solution.pi)]
    return _recursive(bounds, data, gamma, policy=probs).V


def fit_merged(
    data: Dataset,
    delta: float,
    max_bound: int | None = None,
    level: float = 0.05,
    pair: bool = True,
    pooled: bool = True,
    tight: bool = True,
    pair_result=None,
):
    """The merged method (2026-12-08). Discovery: the pair tests (event E, budget delta as in the reference)
    and the pooled test (event E3); a parent set is kept if neither rejects it. Parameters: the reference
    intervals and the tight ones (event E2). E2 and E3 share the part of delta that E leaves unspent, so
    everything holds with probability >= 1 - delta. Returns (the fit, the recommended vector of bounds,
    information per variable). The recommended bounds are an assumption, not a finding.
    Ablations: pair=False drops the pair tests, pooled=False the pooled test, tight=False the tight
    intervals; the budgets stay the same, so an ablation never gains budget."""
    import itertools

    from scm_to_mdp.assumption_curve.discovery import TargetStructure
    from scm_to_mdp.assumption_curve.level import IntervalCache, Level, OwnCellsLevel, unspent_share
    from scm_to_mdp.assumption_curve.pooled import SetScores, pooled_test, recommend

    T = to_transitions(data)
    D = len(T.cards)
    K = min(D - 1, 5) if max_bound is None else max_bound
    spare = delta * unspent_share(D)
    if pair:  # pair_result: (structures, level, cache) of an earlier call on the same data, K and delta
        pair_result = pair_result or learn_structure(T, K, delta)
        structures, ref_level, cache = pair_result
    else:  # no pair test: every set is kept by it
        ref_level, cache = Level(list(T.cards), T.target_cards, delta), IntervalCache()
        everything = {k: [((), tuple(range(D)))] for k in range(K + 1)}
        structures = [TargetStructure(0, everything, (), {}) for _ in range(T.n_state)]
    merged, kappa, info = [], [], []
    for i, s in enumerate(structures):
        if pooled:
            res = pooled_test(T, i, K, spare / 2 / T.n_state)
        else:  # no pooled test: every set is kept by it (the scores still serve the recommended bound)
            every = {k: list(itertools.combinations(range(D), k)) for k in range(K + 1)}
            res = {"kept": every, "scores": SetScores(T, i), "lower_bound": 0}
        blocks, lower = {}, None
        for k in range(K + 1):
            pair_blocks = s.blocks.get(k) or []
            sets = [
                A for A in res["kept"][k]
                if any(set(P) <= set(A) and set(A) - set(P) <= set(R) for P, R in pair_blocks)
            ]  # fmt: skip
            blocks[k] = [(A, ()) for A in sets]
            if sets and lower is None:
                lower = k
        merged.append(dataclasses.replace(s, lower_bound=lower, blocks=blocks))
        if lower is None:
            kappa.append(None)
            info.append({"pair": s.lower_bound, "pooled": res["lower_bound"], "lower": None, "k": None})
            continue
        start = max((A for A, _ in blocks[lower]), key=lambda A: res["scores"](A)[0])
        chosen, steps, untested = recommend(res["scores"], start, K, level)
        kappa.append(len(chosen))
        info.append({"pair": s.lower_bound, "pooled": res["lower_bound"], "lower": lower, "k": len(chosen),
                     "set": [data.inputs[z] for z in chosen], "indices": chosen, "untested": untested})  # fmt: skip
    tight_level = OwnCellsLevel(list(T.cards), T.target_cards, spare / 2) if tight else None
    bank = FactorBank(T, merged, ref_level, cache, tight_level=tight_level)
    fit_result = CurveFit(data, merged, bank, delta)
    fit_result.pair_result = pair_result  # reusable by an ablation on the same data
    return fit_result, tuple(kappa), info


def bounds_of_sets(curve: CurveFit, sets) -> tuple[FactorBounds, int]:
    """FactorBounds under the assumption "the parents of variable i are inside sets[i]" (None: no
    assumption for that variable): the cells of that set, intersected with the cells of all inputs. Both
    are covered by the reference event, whatever the sets and however they were chosen."""
    from scm_to_mdp.assumption_curve.intervals import FactorModel

    data, bank = curve.data, curve.bank
    groups = [
        ([[bank._table(i, tuple(Q))]] if Q is not None else []) + [[bank.full(i)]] for i, Q in enumerate(sets)
    ]
    S, K, n, C = len(data.B), len(data.actions), len(data.state_vars), max(data.state_cards)
    factors, empty = FactorModel(groups, tuple(range(n))).at(curve.rows())
    lo, hi = np.zeros((S * K, n, C)), np.zeros((S * K, n, C))
    for i, (a, b) in enumerate(factors):
        lo[:, i, : a.shape[1]], hi[:, i, : b.shape[1]] = a, b
    return FactorBounds(
        lo.reshape(S, K, n, C), hi.reshape(S, K, n, C), data.state_cards, data.B, data.reward, info={}
    ), int(sum(empty))


def solve_from_logger(bounds: FactorBounds, data: Dataset, logger, gamma: float, rounds: int = 8) -> Solution:
    """A policy never worse than the known logging policy `logger` [S, K] (when the bounds hold), and a
    lower bound on its value."""
    return _recursive(bounds, data, gamma, logger=logger, rounds=rounds)


def solve(bounds: FactorBounds, data: Dataset, solver: str, gamma: float) -> Solution:
    """A robust policy and a lower bound on its value (Solution.V) with one of SOLVERS."""
    if solver == "box":
        return robust_vi.solve(product_bounds.compile(bounds), gamma)
    if solver in ("mccormick", "exact"):
        return factored_robust_vi.solve(
            bounds, gamma, method="mccormick" if solver == "mccormick" else "vertex"
        )
    if solver == "recursive":
        return _recursive(bounds, data, gamma)
    raise ValueError(f"solver must be one of {SOLVERS}")


def _recursive(
    bounds: FactorBounds, data: Dataset, gamma: float, logger=None, rounds: int = 8, policy=None
) -> Solution:
    """logger None: the robust policy. logger [S, K]: the policy that improves on that known logging policy
    wherever the intervals certify it (assumption_curve/safe_improvement.py)."""
    S, K, n, _ = bounds.lo.shape
    cards = list(bounds.cards)
    reward = to_reward(data)
    _, R, r0, r1 = _reduce_reward(reward, list(range(n)))
    states = bounds.B
    pos = list(reward.scope)
    leaf0 = (r0[tuple(states[:, p] for p in pos)] if pos else np.full(S, float(r0))).reshape(S)
    leaf1 = (r1[tuple(states[:, p] for p in pos)] if pos else np.full(S, float(r1))).reshape(S)

    def intervals_of(block):
        return [
            [(bounds.lo[block, a, i, :c], bounds.hi[block, a, i, :c]) for i, c in enumerate(cards)]
            for a in range(K)
        ]

    def reward_of(block):
        sv = states[block]
        return (R[tuple(sv[:, p] for p in pos)] if pos else np.broadcast_to(R, (len(block), K))).reshape(
            len(block), K
        )

    def leaf_of(V):
        return np.minimum(leaf0 + gamma * V, leaf1)

    if policy is not None:  # the certificate of a given policy [S, K] under these bounds
        return Solution(certify(policy, cards, intervals_of, reward_of, leaf_of, gamma), policy.argmax(1))
    if logger is not None:
        out = improve_on_logger(logger, cards, intervals_of, reward_of, leaf_of, gamma, rounds=rounds)
        return Solution(out["bound"], out["probs"].argmax(1), probs=out["probs"], iterations=out["rounds"])
    out = recursive_vi(S, K, cards, intervals_of, reward_of, leaf_of, gamma, tolerance=1e-6)
    return Solution(out["bound"], out["policy"], iterations=out["iterations"])
