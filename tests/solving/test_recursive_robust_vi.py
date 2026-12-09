"""The recursive robust planner (solving/recursive_robust_vi.py)."""

import itertools
import math

import numpy as np
import pytest

from scm_to_mdp.solving import recursive_robust_vi as pl
from scm_to_mdp.solving.recursive_robust_vi import RewardModel, reduce_reward


def _random_intervals(rng, m, c):
    p = rng.dirichlet(np.ones(c), size=m)
    lo, hi = np.clip(p - rng.uniform(0, 0.3, (m, c)), 0, 1), np.clip(p + rng.uniform(0, 0.3, (m, c)), 0, 1)
    if c == 2:
        lo[:, 0], hi[:, 0] = 1 - hi[:, 1], 1 - lo[:, 1]
    return lo, hi


def _vertices(lo, hi):
    out = []
    for perm in itertools.permutations(range(len(lo))):
        p, rest = lo.copy(), 1 - lo.sum()
        for j in perm:
            add = min(hi[j] - lo[j], max(rest, 0.0))
            p[j] += add
            rest -= add
        out.append(p)
    return out


@pytest.mark.parametrize("cards", [[2, 2], [3, 2], [2, 3, 3], [4, 2]])
def test_backup_fast_equals_plain_and_is_below_the_exact_minimum(cards):
    rng = np.random.default_rng(0)
    S, m = math.prod(cards), 40
    W = rng.normal(size=S)
    factors = [_random_intervals(rng, m, c) for c in cards]
    for maximise in (False, True):
        fast, _ = pl.backup(W, cards, pl.compress(factors, m), maximise)
        plain = np.broadcast_to(W.reshape(1, *cards), (m, *cards))
        for j in range(len(cards) - 1, -1, -1):
            plain, _ = pl._inner(plain, *factors[j], maximise)
        assert np.allclose(fast, plain.reshape(m), atol=1e-12)
    low, _ = pl.backup(W, cards, pl.compress(factors, m), False)
    for r in range(5):
        vertex_sets = [_vertices(f[0][r], f[1][r]) for f in factors]  # nature's choices per factor
        best = min(
            float(np.array([np.prod(z) for z in itertools.product(*vs)]) @ W)
            for vs in itertools.product(*vertex_sets)
        )
        assert low[r] <= best + 1e-9


def test_robust_vi_lower_bound_is_below_the_true_value():
    rng = np.random.default_rng(3)
    cards, A, gamma = [2, 3], 2, 0.9
    S = math.prod(cards)
    true = [[rng.dirichlet(np.ones(c), size=(S, A)) for c in cards]]
    R = rng.uniform(0, 1, (S, A))
    lo = [np.clip(t - 0.05, 0, 1) for t in true[0]]
    hi = [np.clip(t + 0.05, 0, 1) for t in true[0]]
    for i, c in enumerate(cards):
        if c == 2:
            lo[i][..., 0], hi[i][..., 0] = 1 - hi[i][..., 1], 1 - lo[i][..., 1]

    def intervals_of(states):
        return [[(lo[i][states, a], hi[i][states, a]) for i in range(len(cards))] for a in range(A)]

    out = pl.robust_vi(S, A, cards, intervals_of, lambda s: R[s], lambda V: gamma * V, gamma, tolerance=1e-8)
    P = np.einsum("sai,saj->saij", true[0][0], true[0][1]).reshape(S, A, S)
    pi = out["policy"]
    V = np.linalg.solve(np.eye(S) - gamma * P[np.arange(S), pi], R[np.arange(S), pi])
    assert (out["bound"] <= V + 1e-9).all()


def test_warm_start_keeps_the_bound_valid():
    rng = np.random.default_rng(5)
    cards, A, gamma = [2, 2], 2, 0.9
    S = 4
    p1 = [rng.uniform(0.1, 0.9, (S, A)) for _ in cards]
    R = rng.uniform(0, 1, (S, A))

    def intervals_of(states):
        return [
            [
                (
                    np.stack([1 - p[states, a] - 0.05, p[states, a] - 0.05], 1).clip(0, 1),
                    np.stack([1 - p[states, a] + 0.05, p[states, a] + 0.05], 1).clip(0, 1),
                )
                for p in p1
            ]
            for a in range(A)
        ]

    exact = pl.robust_vi(
        S, A, cards, intervals_of, lambda s: R[s], lambda V: gamma * V, gamma, tolerance=1e-10
    )
    for start in (np.full(S, 100.0), np.full(S, -100.0)):
        warm = pl.robust_vi(
            S, A, cards, intervals_of, lambda s: R[s], lambda V: gamma * V, gamma, tolerance=1e-3, start=start
        )
        assert (warm["bound"] <= exact["bound"] + 1e-6).all()


def test_reward_scope_is_the_smallest():
    cards = [2, 3, 2]
    S, A = math.prod(cards), 2
    states = np.stack(np.unravel_index(np.arange(S), cards), 1)
    R = np.repeat((states[:, 1] == 2).astype(float)[:, None], A, axis=1)
    r = RewardModel.from_tables(R, np.zeros(S), np.zeros(S, bool), cards, np.arange(A)[:, None])
    assert r.scope == (1,) and r.action_reward.shape == (3, A)


def test_optimistic_reward_uses_block_maxima():
    cards, S = [2, 2], 4
    R = np.arange(S, dtype=float)[:, None]
    r = RewardModel.from_tables(
        R, np.arange(S, dtype=float), np.zeros(S, bool), cards, np.zeros((1, 1), np.int64)
    )
    _, low, r0_low, _ = reduce_reward(r, [0], optimistic=False)
    _, high, r0_high, _ = reduce_reward(r, [0], optimistic=True)
    assert (low <= high).all() and (r0_low <= r0_high).all() and (low != high).any()
