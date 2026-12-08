"""How settled a bound is: the largest effect a further input could still have without the tests seeing it.

For a target i, a set S of inputs and an input j outside S, take the cells of S + {j}. Two cells that agree
on S and differ in j, each with at least `min_visits` transitions, are a compared pair. On the event of
level.py the average probability of each cell lies in its interval, so the two averages differ by at most

    u(c, c') = max(hi_c - lo_c', hi_c' - lo_c).

gamma_hat(S) is the largest u over the values of the target, the inputs j outside S and the compared pairs.
Statement (on the event, for any S, min_visits chosen after the data): outside S, no input shifts the
average probability by gamma_hat(S) or more between compared contexts. Hence, IF every parent missing from
a set shows, on some compared pair, a shift of at least gamma (a declared condition: no weaker parents, none
that act only in uncovered contexts, none whose effects cancel within the cells), THEN gamma_hat(S) < gamma
implies that S contains every parent. The condition cannot be checked from the data: with no minimum effect
there is no upper bound on the number of parents (Lu, Neykov & Liu 2017, Thm 3.1). For a family of kept sets
the certificate is the MINIMUM over the family. Definition and proof: honest_inference_claude, 2026-12-08
(its own reasoning, not from a paper).
"""

import numpy as np

from scm_to_mdp.assumption_curve.discovery import Transitions
from scm_to_mdp.assumption_curve.level import IntervalCache, target_values


def _largest_gap(lo: np.ndarray, hi: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Per context (row): max over pairs of DIFFERENT usable cells (columns) of hi_c - lo_c'; -inf if fewer
    than two usable cells."""
    top = np.where(ok, hi, -np.inf)
    low = np.where(ok, lo, np.inf)
    first = top.argmax(1)
    rows = np.arange(len(top))
    best_hi = top[rows, first]
    others = low.copy()
    others[rows, first] = np.inf  # the lowest lo among the other cells
    gap = best_hi - others.min(1)
    second = top.copy()
    second[rows, first] = -np.inf  # or: the second highest hi against the lowest lo of all
    gap = np.maximum(gap, second.max(1) - low.min(1))
    return np.where(ok.sum(1) >= 2, gap, -np.inf)


def detectable_effect(
    data: Transitions, i: int, S, level, cache: IntervalCache, min_visits: int = 20
) -> dict:
    """gamma_hat(S) for target i: {"gamma": the bound (1.0 if nothing can be compared), "per_input": {j:
    its bound, or None if no pair of j can be compared}, "coverage": the smallest share over j of the logged
    transitions that lie in a compared cell}."""
    X, cards = np.asarray(data.inputs, np.int64), list(data.cards)
    S = tuple(sorted(S))
    n = len(X)
    context = np.zeros(n, np.int64)
    if S:
        _, context = np.unique(X[:, list(S)], axis=0, return_inverse=True)
        context = np.ravel(context)
    n_contexts = int(context.max()) + 1 if n else 1
    values = target_values(data.target_cards[i])
    per_input, coverage = {}, 1.0
    for j in range(len(cards)):
        if j in S:
            continue
        log_alpha = level.log_alpha(tuple(sorted((*S, j))))
        cell = context * cards[j] + X[:, j]
        visits = np.bincount(cell, minlength=n_contexts * cards[j]).reshape(n_contexts, cards[j])
        ok = visits >= min_visits
        compared = ok & (ok.sum(1, keepdims=True) >= 2)
        coverage = min(coverage, float(visits[compared].sum() / max(n, 1)))
        worst = -np.inf
        for v in values:
            hits = np.bincount(cell, weights=(data.next_values[:, i] == v), minlength=n_contexts * cards[j])
            lo, hi = cache(hits.round().astype(np.int64), visits.reshape(-1), log_alpha)
            gaps = _largest_gap(lo.reshape(visits.shape), hi.reshape(visits.shape), ok)
            worst = max(worst, float(gaps.max()))
        per_input[j] = None if worst == -np.inf else min(worst, 1.0)
    known = [g for g in per_input.values() if g is not None]
    gamma = 1.0 if len(known) < len(per_input) or not per_input else max(known)
    if not per_input:  # S is every input: nothing is outside
        gamma, coverage = 0.0, 1.0
    return {"set": S, "gamma": gamma, "per_input": per_input, "coverage": coverage}


def settledness(data: Transitions, i: int, sets, level, cache: IntervalCache, min_visits: int = 20) -> dict:
    """The certificate of a family of kept sets: the member with the smallest gamma_hat."""
    best = None
    for S in sets:
        out = detectable_effect(data, i, S, level, cache, min_visits)
        if best is None or out["gamma"] < best["gamma"]:
            best = out
    return best
