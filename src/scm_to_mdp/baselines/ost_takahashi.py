"""The lag estimators of Ost & Takahashi (Sparse Markov models for high-dimensional inference, JMLR 24,
2023, arXiv:2202.08007), used as parent-set estimators: a "lag" is an input, a "past" a configuration of
the inputs, and the symbol X_0 a next-state variable.

    pcp   their PCP estimator (Eq. 11-13): input j of S is selected when two configurations of S that differ
          only in j have empirical next-value distributions further apart (total variation) than
          s(x) + s(y). With probability >= 1 - delta no input outside the parents is selected if S contains
          the parents (their Theorem 1, item 1), at a fixed number of transitions.
    fsc   their Algorithm 1 (Forward Stepwise and Cut): the first half of the transitions proposes `size`
          inputs greedily (the score of their Eq. 24-25 and 66), the second half keeps those that pass pcp
          on the proposed set. The "nothing wrong selected" statement needs a proposal that contains the
          parents, which their Theorem 2 gives under a minimum effect.

Differences from the paper, all in its favour or neutral: items of the alphabet may have different
numbers of values; `certified_alpha` uses the event of their proof (the deviation bound Eq. 44 at every
visited configuration, shared by every input) rather than the sum over inputs of Theorem 1, and counts at
most as many visited configurations as exist. eps = 0.1 and mu = 0.5 are the values of their Section 4.
"""

import itertools
import math

import numpy as np

EPS, MU = 0.1, 0.5
PSI = math.exp(MU) - MU - 1


def certified_alpha(T: int, cards, target_cards, delta: float) -> float:
    """The smallest alpha at which, for all targets together, every visited configuration of all inputs
    satisfies the deviation bound of their Eq. 44 with probability >= 1 - delta."""
    visited = min(T, math.prod(cards))

    def failure(a):
        steps = math.ceil(math.log(MU * T / a + 2) / math.log(1 + EPS))
        return sum(4 * r for r in target_cards) * steps * visited * math.exp(-a)

    lo, hi = 1e-3, 1.0
    while failure(hi) > delta:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if failure(mid) <= delta else (mid, hi)
    return hi


def _counts(X, y, r: int, S):
    """(visited configurations of S [u, |S|], counts [u, r])."""
    if not len(S):
        return np.zeros((1, 0), np.int64), np.bincount(y, minlength=r)[None].astype(float)
    configs, at = np.unique(X[:, list(S)], axis=0, return_inverse=True)
    at = np.ravel(at)
    return configs, np.bincount(at * r + y, minlength=len(configs) * r).reshape(-1, r).astype(float)


def pcp(X, y, cards, r: int, S, alpha: float) -> tuple:
    """The inputs of S selected by the pairwise comparisons (their Eq. 13)."""
    S = tuple(S)
    if not S or not len(y):
        return ()
    configs, n = _counts(X, y, r, S)
    N = n.sum(1)
    p = n / N[:, None]
    noise = np.sqrt(alpha * (1 + EPS) / (2 * N)) * np.sqrt(
        MU / (MU - PSI) * p + (alpha / (MU - PSI) / N)[:, None]
    ).sum(1) + alpha * r / (6 * N)
    out = []
    for at, j in enumerate(S):
        rest = np.delete(configs, at, axis=1)
        group = (
            np.ravel(np.unique(rest, axis=0, return_inverse=True)[1])
            if rest.shape[1]
            else np.zeros(len(N), int)
        )
        table = np.full((group.max() + 1, cards[j]), -1)
        table[group, configs[:, at]] = np.arange(len(N))
        for b, c in itertools.combinations(range(cards[j]), 2):
            both = (table[:, b] >= 0) & (table[:, c] >= 0)
            x, z = table[both, b], table[both, c]
            if (np.abs(p[x] - p[z]).sum(1) / 2 >= noise[x] + noise[z]).any():
                out.append(j)
                break
    return tuple(out)


def influence(X, y, cards, r: int, S, j: int) -> float:
    """Their average conditional influence of input j given S, on the empirical law (Eq. 24-25, 66)."""
    configs, n = _counts(X, y, r, (*S, j))
    rest = configs[:, :-1]
    group = (
        np.ravel(np.unique(rest, axis=0, return_inverse=True)[1]) if rest.shape[1] else np.zeros(len(n), int)
    )
    cube = np.zeros((group.max() + 1, cards[j], r))
    cube[group, configs[:, -1]] = n
    N = cube.sum(2)
    p = cube / np.maximum(N, 1)[:, :, None]
    total = 0.0
    for b, c in itertools.combinations(range(cards[j]), 2):
        d = np.abs(p[:, b] - p[:, c]).sum(1) / 2
        total += 2 * (N[:, b] * N[:, c] * d / N.sum(1)).sum()
    return float(total / len(y))


def forward(X, y, cards, r: int, size: int) -> tuple:
    """The Forward Stepwise step: `size` inputs, each the most influential given the earlier ones."""
    S = ()
    while len(S) < min(size, len(cards)):
        rest = [j for j in range(len(cards)) if j not in S]
        S = (*S, max(rest, key=lambda j: influence(X, y, cards, r, S, j)))
    return S
