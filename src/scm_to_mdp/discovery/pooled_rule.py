"""The pooled rule: a pooled likelihood test of candidate parent sets, and the default bound (steps S2-S3
of the certified learner).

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

Default bound (an assumption, never certified): forward selection from a kept set by a liberal
likelihood-ratio test of one more input.
"""

import itertools
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import gammaln
from scipy.stats import chi2

from scm_to_mdp.discovery.pair_rule import Transitions, merge_rows


class FamilyScores:
    """log ML and log BD of every set of at most `top` inputs, for every target. Each set is counted once, on
    the distinct input rows, for all targets together: with M distinct rows, D inputs and n targets the
    cost is about (number of sets) * M * n, and it does not grow with the number of transitions once every
    input row has been seen. sets: in order of size, then lexicographic; log_ml, log_bd: [sets, n]."""

    def __init__(self, data: Transitions, top: int):
        self.cards, self.V = list(data.cards), [int(c) for c in data.target_cards]
        self.X, _, row = merge_rows(np.asarray(data.inputs, np.int64))
        y = np.asarray(data.next_values, np.int64)
        M, T = len(self.X), len(y)
        # hits[i]: [M, V_i], the transitions of every distinct input row with every value of target i
        self.hits = [
            np.bincount(row * V + y[:, i], minlength=M * V).reshape(M, V).astype(float)
            for i, V in enumerate(self.V)
        ]
        stacked = np.concatenate(self.hits, axis=1)
        self._first = np.r_[0, np.cumsum(self.V)]
        n = np.arange(T + 1, dtype=float)
        self._nlogn = n * np.log(np.maximum(n, 1.0))
        self._half = gammaln(n + 0.5) - gammaln(0.5)
        self._start = {V: gammaln(V / 2) - gammaln(n + V / 2) for V in set(self.V)}
        D, self.top = len(self.cards), min(top, len(self.cards))
        self.sets, ml, bd = [()], [], []
        self._score(stacked.sum(0, keepdims=True), [0], ml, bd)
        for size in range(1, self.top + 1):
            for prefix in itertools.combinations(range(D), size - 1):
                later = range(prefix[-1] + 1 if prefix else 0, D)
                if not later:
                    continue
                code, cells = np.zeros(M, np.int64), 1
                for z in prefix:
                    code, cells = code * self.cards[z] + self.X[:, z], cells * self.cards[z]
                    if cells > 4 * M + 1024:  # number the cells that occur only
                        seen, code = np.unique(code, return_inverse=True)
                        code, cells = np.ravel(code), len(seen)
                # the cells of prefix + {j} for every later j, side by side; one sparse product counts all
                columns, starts, total = np.empty((M, len(later)), np.int64), [], 0
                for at, j in enumerate(later):
                    columns[:, at] = code * self.cards[j] + self.X[:, j] + total
                    starts.append(total)
                    total += cells * self.cards[j]
                ones = np.ones(columns.size)
                where = csr_matrix((ones, columns.ravel(), np.arange(M + 1) * len(later)), shape=(M, total))
                self._score(where.T @ stacked, starts, ml, bd)
                self.sets += [(*prefix, j) for j in later]
        self.log_ml, self.log_bd = np.concatenate(ml), np.concatenate(bd)
        self.row_of = {Q: r for r, Q in enumerate(self.sets)}

    def _score(self, counts: np.ndarray, starts: list, ml: list, bd: list) -> None:
        """Append log ML and log BD per set (its cells start at starts[set]) and target; counts [cells,
        values of all targets]. A cell with no transitions adds 0 to both."""
        counts = counts.astype(np.int64)
        visits = counts[:, : self.V[0]].sum(1)
        a, b = np.empty((len(starts), len(self.V))), np.empty((len(starts), len(self.V)))
        nlogn, half = self._nlogn[counts], self._half[counts]
        total = self._nlogn[visits]
        start = {V: table[visits] for V, table in self._start.items()}
        for i, V in enumerate(self.V):
            own = slice(self._first[i], self._first[i + 1])
            a[:, i] = np.add.reduceat(nlogn[:, own].sum(1) - total, starts)
            b[:, i] = np.add.reduceat(half[:, own].sum(1) + start[V], starts)
        ml.append(a)
        bd.append(b)


class SetScores:
    """log ML and log BD of every set asked, for one target; from a FamilyScores when it holds the set."""

    def __init__(self, data: Transitions, i: int, family: FamilyScores | None = None):
        self.cards, self.V, self.i, self.family = list(data.cards), int(data.target_cards[i]), i, family
        if family is None:
            self.X, _, row = merge_rows(np.asarray(data.inputs, np.int64))
            y, M = np.asarray(data.next_values[:, i], np.int64), len(self.X)
            self.hits = np.bincount(row * self.V + y, minlength=M * self.V).reshape(M, self.V).astype(float)
        else:
            self.X, self.hits = family.X, family.hits[i]
        self._memo = {}

    def counts(self, Q) -> np.ndarray:
        """[visited cells of Q, V]."""
        Q = tuple(sorted(Q))
        if not Q:
            return self.hits.sum(0, keepdims=True)
        if math.prod(self.cards[z] for z in Q) < 2**62:
            cell = np.zeros(len(self.X), np.int64)
            for z in Q:
                cell = cell * self.cards[z] + self.X[:, z]
            _, cell = np.unique(cell, return_inverse=True)
        else:
            _, cell = np.unique(self.X[:, list(Q)], axis=0, return_inverse=True)
        cell = np.ravel(cell)
        m = int(cell.max()) + 1 if len(cell) else 1
        return np.stack([np.bincount(cell, weights=self.hits[:, v], minlength=m) for v in range(self.V)], 1)

    def __call__(self, Q) -> tuple[float, float]:
        """(log ML, log BD) of the set Q."""
        Q = tuple(sorted(Q))
        if self.family is not None and Q in self.family.row_of:
            r = self.family.row_of[Q]
            return float(self.family.log_ml[r, self.i]), float(self.family.log_bd[r, self.i])
        if Q not in self._memo:
            n = self.counts(Q)
            total = n.sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                ml = float(np.where(n > 0, n * (np.log(n) - np.log(total)[:, None]), 0.0).sum())
            bd = float(
                (gammaln(self.V / 2) - gammaln(total + self.V / 2)).sum()
                + (gammaln(n + 0.5) - gammaln(0.5)).sum()
            )
            self._memo[Q] = (ml, bd)
        return self._memo[Q]


def pooled_rule(
    data: Transitions, i: int, max_bound: int, alpha: float, family: FamilyScores | None = None
) -> dict:
    """The pooled test of target i. The family of the numerator is every set of 1 to max_bound + 1 inputs
    (a set of size <= k can never refute "at most k parents": BD(Q) <= ML(Q) <= ML(A) for Q inside A), with
    weights w(Q) = 1 / (sizes * C(D, |Q|)). max_bound, alpha and the declared domains must be fixed before
    the data. Returns {"log_numerator", "threshold", "lower_bound": the smallest k such that some set of
    size k is not rejected (None if every size up to max_bound is refuted), "kept": {k: the sets of size k
    not rejected}, "scores"}. family: FamilyScores(data, max_bound + 1), shared by the targets."""
    D = len(data.cards)
    top = min(D, max_bound + 1)
    family = FamilyScores(data, top) if family is None else family
    if family.top != top:
        raise ValueError(f"the scores hold the sets of up to {family.top} inputs, not {top}")
    scores = SetScores(data, i, family)
    sizes = np.array([len(Q) for Q in family.sets])
    log_w = np.array([0.0] + [-math.log(top) - math.log(math.comb(D, s)) for s in range(1, top + 1)])
    terms = (log_w[sizes] + family.log_bd[:, i])[sizes > 0]
    log_n = float(np.logaddexp.reduce(terms)) if len(terms) else -math.inf
    threshold = math.log(1 / alpha)
    passed = log_n - family.log_ml[:, i] < threshold
    kept, lower = {}, None
    for k in range(max_bound + 1):
        kept[k] = [family.sets[r] for r in np.flatnonzero(passed & (sizes == k))]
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
    """The likelihood-ratio test of adding the inputs `extra` to S: (G2, df, log p-value: the log
    keeps very small p-values apart, where the p-value itself underflows to 0). df sums, over the
    visited cells c of S, (values of the target seen in c - 1) * (cells of S + extra inside c - 1): the
    usual adjustment for zero counts."""
    X = scores.X
    ml, _ = scores(S)
    ml_new, _ = scores((*S, *extra))
    if S:
        _, cell = np.unique(X[:, list(S)], axis=0, return_inverse=True)
        cell = np.ravel(cell)
    else:
        cell = np.zeros(len(X), np.int64)
    m = int(cell.max()) + 1 if len(cell) else 1
    seen = np.zeros(m, np.int64)
    for v in range(scores.V):
        seen += np.bincount(cell, weights=scores.hits[:, v], minlength=m) > 0
    fine = np.unique(np.column_stack([cell, X[:, list(extra)]]), axis=0)
    parts = np.bincount(fine[:, 0], minlength=m)
    df = int((np.maximum(seen - 1, 0) * np.maximum(parts - 1, 0)).sum())
    g2 = 2 * (ml_new - ml)
    return g2, df, (float(chi2.logsf(g2, df)) if df > 0 else 0.0)


def default_set(scores: SetScores, start, max_bound: int, level: float = 0.05) -> tuple[tuple, list, int]:
    """Forward selection from the set `start`. At each step the input with the smallest p-value of the
    likelihood-ratio test given the current set is added if p <= level / (candidates left). When no single
    input passes, one pass over pairs of inputs at level / (number of pairs) looks for parents that act
    only together. Once the set contains the parents every candidate is a true null, so the chance of
    adding a further input at a step is at most about twice `level`. No backward step (it could only lower
    the size). Returns (the set, the steps [(inputs, G2, df, log p)], the inputs outside the final set
    that cannot be tested against it for lack of cells with two values: with any of those the size is not
    supported by the data). The result is an assumption to plan under, never a finding
    (structure_learning_claude, 2026-12-08)."""
    S, steps = tuple(sorted(start)), []
    n_inputs = len(scores.cards)
    while len(S) < max_bound:
        rest = [j for j in range(n_inputs) if j not in S]
        tried = [((j,), *_step(scores, S, (j,))) for j in rest]
        best = min(tried, key=lambda t: (t[3], -t[1]), default=None)  # ties: the larger statistic
        passed = best is not None and best[3] <= math.log(level / len(rest))
        if not passed and len(S) + 2 <= max_bound and len(rest) >= 2:
            pairs = [(pair, *_step(scores, S, pair)) for pair in itertools.combinations(rest, 2)]
            best = min(pairs, key=lambda t: (t[3], -t[1]))
            passed = best[3] <= math.log(level / len(pairs))
        if not passed:
            break
        S = tuple(sorted((*S, *best[0])))
        steps.append(best)
    untested = sum(_step(scores, S, (j,))[1] == 0 for j in range(n_inputs) if j not in S)
    return S, steps, untested
