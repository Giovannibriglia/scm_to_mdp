import itertools
import math

import numpy as np

from scm_to_mdp.baselines import ost_takahashi as ot


def _data(T, rng, effect=0.4):
    X = rng.integers(0, 2, (T, 4))
    X[:, 3] = rng.integers(0, 3, T)
    p = 0.3 + effect * (X[:, 0] ^ (X[:, 3] == 2))
    return X, (rng.random(T) < p).astype(int), (2, 2, 2, 3)


def test_pcp_equals_a_direct_evaluation_of_their_equations():
    X, y, cards = _data(400, np.random.default_rng(0))
    for alpha in (0.2, 1.0, 4.0):
        for S in ((0, 1, 2, 3), (0, 3), (1,)):

            def stats(x, S=S, alpha=alpha):
                rows = (X[:, list(S)] == x).all(1)
                N = rows.sum()
                if not N:
                    return None
                p = np.array([(y[rows] == a).mean() for a in (0, 1)])
                psi = math.exp(0.5) - 1.5
                s = math.sqrt(alpha * 1.1 / (2 * N)) * sum(
                    math.sqrt(0.5 / (0.5 - psi) * q + alpha / (0.5 - psi) / N) for q in p
                ) + alpha * 2 / (6 * N)  # fmt: skip
                return p, s

            got = []
            for at, j in enumerate(S):
                for x in itertools.product(*[range(cards[i]) for i in S]):
                    for v in range(cards[j]):
                        z = (*x[:at], v, *x[at + 1 :])
                        a, b = stats(x), stats(z)
                        if v != x[at] and a and b and abs(a[0] - b[0]).sum() / 2 >= a[1] + b[1]:
                            got.append(j)
            assert set(ot.pcp(X, y, cards, 2, S, alpha)) == set(got)


def test_influence_equals_its_definition():
    X, y, cards = _data(300, np.random.default_rng(1))
    total = 0.0
    for x in range(2):
        in_x = X[:, 1] == x
        for b in range(3):
            for c in range(3):
                B, C = in_x & (X[:, 3] == b), in_x & (X[:, 3] == c)
                if B.any() and C.any():
                    w = B.sum() * C.sum() / in_x.sum() ** 2
                    total += in_x.mean() * w * abs(y[B].mean() - y[C].mean())
    assert abs(ot.influence(X, y, cards, 2, (1,), 3) - total) < 1e-12


def test_certified_level_selects_no_non_parent_and_finds_strong_parents():
    rng, wrong, found = np.random.default_rng(2), 0, 0
    alpha = ot.certified_alpha(20_000, (2, 2, 2, 3), [2], 0.05)
    for _ in range(40):
        X, y, cards = _data(20_000, rng)
        S = set(ot.pcp(X, y, cards, 2, range(4), alpha))
        wrong += bool(S - {0, 3})
        found += S == {0, 3}
        assert set(ot.forward(X, y, cards, 2, 2)) <= {0, 1, 2, 3}
    assert wrong == 0 and found == 40
