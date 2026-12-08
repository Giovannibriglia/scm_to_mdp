"""A pooled test of candidate parent sets, and a recommended bound (steps S2-S3). DRAFT under review.

Certified part (event E3). For a target and a set Q of inputs, with n(c, v) the transitions of cell c of Q
whose next value is v:
    log ML(Q) = sum_c sum_v n(c, v) log(n(c, v) / n(c))                 the maximum likelihood "parents in Q"
    log BD(Q) = sum_c [lgamma(V/2) - lgamma(n(c) + V/2) + sum_v (lgamma(n(c, v) + 1/2) - lgamma(1/2))]
the second being the Krichevsky-Trofimov marginal likelihood: a product of one-step-ahead predictions, each
made from the past only. The numerator N = sum_Q w(Q) BD(Q) mixes the sets of the family with weights fixed
before the data. A set A is rejected when log N - log ML(A) >= log(1 / alpha). If A contains the parents,
ML(A) is at least the true likelihood, so N / ML(A) is at most a nonnegative supermartingale that starts at
1 (the logger's part cancels in the conditional likelihood), and by Ville's inequality no such A is ever
rejected, with probability >= 1 - alpha: one event for all sets, no union over them (the running-MLE test
of Wasserman, Ramdas & Balakrishnan 2020, Thm 9, with a mixture numerator).

Recommended bound (an assumption, never certified): forward selection from a kept set by a liberal
likelihood-ratio test of one more input.
"""

import itertools
import math

import numpy as np
from scipy.special import gammaln
from scipy.stats import chi2

from scm_to_mdp.assumption_curve.discovery import Transitions


class SetScores:
    """log ML, log BD and the degrees of freedom of every set asked, for one target; cached."""

    def __init__(self, data: Transitions, i: int):
        self.X = np.asarray(data.inputs, np.int64)
        self.cards = list(data.cards)
        self.V = int(data.target_cards[i])
        self.y = np.asarray(data.next_values[:, i], np.int64)
        self._memo = {}

    def counts(self, Q) -> np.ndarray:
        """[visited cells of Q, V]."""
        Q = tuple(sorted(Q))
        if not Q:
            return np.bincount(self.y, minlength=self.V)[None, :].astype(float)
        if math.prod(self.cards[z] for z in Q) < 2**62:
            cell = np.zeros(len(self.X), np.int64)
            for z in Q:
                cell = cell * self.cards[z] + self.X[:, z]
            _, cell = np.unique(cell, return_inverse=True)
        else:
            _, cell = np.unique(self.X[:, list(Q)], axis=0, return_inverse=True)
        cell = np.ravel(cell)
        m = int(cell.max()) + 1 if len(cell) else 1
        return np.bincount(cell * self.V + self.y, minlength=m * self.V).reshape(m, self.V).astype(float)

    def __call__(self, Q) -> tuple[float, float, int]:
        """(log ML, log BD, visited cells) of the set Q."""
        Q = tuple(sorted(Q))
        if Q not in self._memo:
            n = self.counts(Q)
            total = n.sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                ml = float(np.where(n > 0, n * (np.log(n) - np.log(total)[:, None]), 0.0).sum())
            bd = float(
                (gammaln(self.V / 2) - gammaln(total + self.V / 2)).sum()
                + (gammaln(n + 0.5) - gammaln(0.5)).sum()
            )
            self._memo[Q] = (ml, bd, len(n))
        return self._memo[Q]


def pooled_test(data: Transitions, i: int, max_bound: int, alpha: float) -> dict:
    """The pooled test of target i. The family of the numerator is every set of 1 to max_bound + 1 inputs
    (a set of size <= k can never refute "at most k parents": BD(Q) <= ML(Q) <= ML(A) for Q inside A), with
    weights w(Q) = 1 / (sizes * C(D, |Q|)). max_bound, alpha and the declared domains must be fixed before
    the data. Returns {"log_numerator", "threshold", "lower_bound": the smallest k such that some set of
    size k is not rejected (None if every size up to max_bound is refuted), "kept": {k: the sets of size k
    not rejected}, "scores"}."""
    D = len(data.cards)
    top = min(D, max_bound + 1)
    scores = SetScores(data, i)
    terms = []
    for s in range(1, top + 1):
        log_w = -math.log(top) - math.log(math.comb(D, s))
        terms += [log_w + scores(Q)[1] for Q in itertools.combinations(range(D), s)]
    log_n = float(np.logaddexp.reduce(terms)) if terms else -math.inf
    threshold = math.log(1 / alpha)
    kept, lower = {}, None
    for k in range(max_bound + 1):
        kept[k] = [A for A in itertools.combinations(range(D), k) if log_n - scores(A)[0] < threshold]
        if kept[k] and lower is None:
            lower = k
    return {
        "log_numerator": log_n,
        "threshold": threshold,
        "lower_bound": lower,
        "kept": kept,
        "scores": scores,
    }


def _step(scores: SetScores, S: tuple, extra: tuple) -> tuple[float, int, float]:
    """The likelihood-ratio test of adding the inputs `extra` to S: (G2, df, p-value). df sums, over the
    visited cells c of S, (values of the target seen in c - 1) * (cells of S + extra inside c - 1): the
    usual adjustment for zero counts."""
    X, y = scores.X, scores.y
    ml, _, _ = scores(S)
    ml_new, _, _ = scores((*S, *extra))
    if S:
        _, cell = np.unique(X[:, list(S)], axis=0, return_inverse=True)
        cell = np.ravel(cell)
    else:
        cell = np.zeros(len(X), np.int64)
    m = int(cell.max()) + 1 if len(cell) else 1
    seen = np.zeros(m, np.int64)
    for v in range(scores.V):
        seen += np.bincount(cell[y == v], minlength=m) > 0
    fine = np.unique(np.column_stack([cell, X[:, list(extra)]]), axis=0)
    parts = np.bincount(fine[:, 0], minlength=m)
    df = int((np.maximum(seen - 1, 0) * np.maximum(parts - 1, 0)).sum())
    g2 = 2 * (ml_new - ml)
    return g2, df, (float(chi2.sf(g2, df)) if df > 0 else 1.0)


def recommend(scores: SetScores, start, max_bound: int, level: float = 0.05) -> tuple[tuple, list, int]:
    """Forward selection from the set `start`. At each step the input with the smallest p-value of the
    likelihood-ratio test given the current set is added if p <= level / (candidates left): once the set
    contains the parents every candidate is a true null, so the chance of ever adding a further input is
    about `level`. When no single input passes, one pass over pairs of inputs at level / (number of pairs)
    looks for parents that act only together. No backward step (it could only lower the size). Returns
    (the set, the steps [(inputs, G2, df, p)], the candidates that could not be tested at the last step
    for lack of cells with two values: with any of those the size is not supported by the data).
    The result is an assumption to plan under, never a finding (structure_learning_claude, 2026-12-08)."""
    S, steps, untested = tuple(sorted(start)), [], 0
    while len(S) < max_bound:
        rest = [j for j in range(len(scores.cards)) if j not in S]
        tried = [((j,), *_step(scores, S, (j,))) for j in rest]
        untested = sum(t[2] == 0 for t in tried)
        best = min(tried, key=lambda t: t[3], default=None)
        passed = best is not None and best[3] <= level / len(rest)
        if not passed and len(S) + 2 <= max_bound and len(rest) >= 2:
            pairs = [(pair, *_step(scores, S, pair)) for pair in itertools.combinations(rest, 2)]
            best = min(pairs, key=lambda t: t[3])
            passed = best[3] <= level / len(pairs)
        if not passed:
            break
        S = tuple(sorted((*S, *best[0])))
        steps.append(best)
    return S, steps, untested
