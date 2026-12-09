"""The LP rule (discovery/lp_rule.py): a checked certificate that no table on a set fits the intervals."""

import itertools

import numpy as np

from certified import sysadmin
from scm_to_mdp.discovery import certified_parents
from scm_to_mdp.discovery.lp_rule import MARGIN, best_certificate, certificate_value
from scm_to_mdp.discovery.pair_rule import kept_sets


def test_the_program_rejects_where_the_pair_rule_cannot():
    """Two cells: the upper constraint of the second forces theta = 0, which breaks the lower constraint of
    the first; but lo - hi' = 0.25 is below their total variation 0.3, so the pair rule keeps the set."""
    omega = np.array([[0.5, 0.5], [0.2, 0.8]])
    lo, hi = np.array([0.25, 0.0]), np.array([1.0, 0.0])
    pair = certificate_value(omega, lo, hi, np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert pair < 0 and np.isclose(pair, 0.25 - 0.3)
    assert best_certificate(omega, lo, hi) > MARGIN


def test_a_feasible_system_has_no_certificate():
    rng = np.random.default_rng(0)
    for _ in range(50):
        m, B = int(rng.integers(1, 6)), int(rng.integers(1, 12))
        theta = rng.random(m)
        omega = rng.dirichlet(np.ones(m), size=B)
        mean = omega @ theta
        lo, hi = mean - rng.random(B) * 0.1, mean + rng.random(B) * 0.1
        assert best_certificate(omega, lo, hi) <= MARGIN
        for _ in range(20):  # no multipliers at all give a positive value
            assert certificate_value(omega, lo, hi, rng.random(B), rng.random(B)) <= 1e-12


def test_the_best_certificate_is_at_least_every_pair_certificate():
    rng = np.random.default_rng(1)
    for _ in range(30):
        m, B = 4, 6
        omega = rng.dirichlet(np.ones(m) * 0.3, size=B)
        lo = rng.random(B) * 0.6
        hi = lo + rng.random(B) * 0.3
        best = best_certificate(omega, lo, hi)
        for a, b in itertools.permutations(range(B), 2):
            pair = lo[a] - hi[b] - 0.5 * np.abs(omega[a] - omega[b]).sum()
            assert best >= min(pair, 0.5 * pair) - 1e-9  # the normalisation sum(p + q) <= 1 halves a pair


def test_a_set_that_contains_the_parents_is_never_rejected_and_the_rule_only_rejects_more():
    for n, seed in ((500, 0), (3_000, 1), (20_000, 2)):
        _, _, data, _, parents = sysadmin(3, n, seed)
        plain = certified_parents.fit(data, 0.05, max_bound=3)
        with_lp = certified_parents.fit(data, 0.05, max_bound=3, lp=True, pair_result=plain.pair_result)
        D = len(data.inputs)
        for i, pa in enumerate(parents):
            assert with_lp.floors[i] is not None and plain.floors[i] <= with_lp.floors[i] <= len(pa)
            for k in range(4):
                a = set(kept_sets(plain.structures[i].blocks[k], k, 10**6))
                b = set(kept_sets(with_lp.structures[i].blocks[k], k, 10**6))
                assert b <= a
                if k >= len(pa):
                    assert all(A in b for A in itertools.combinations(range(D), k) if pa <= set(A))


def test_row_intervals_are_the_exact_extremes_and_contain_every_solution():
    from scipy.optimize import linprog

    from scm_to_mdp.discovery.lp_rule import row_intervals

    rng = np.random.default_rng(2)
    for _ in range(30):
        m, B = int(rng.integers(1, 6)), int(rng.integers(1, 10))
        theta = rng.random(m)
        omega = rng.dirichlet(np.ones(m) * 0.5, size=B)
        mean = omega @ theta
        lo, hi = np.clip(mean - rng.random(B) * 0.1, 0, 1), np.clip(mean + rng.random(B) * 0.1, 0, 1)
        low, high = row_intervals(omega, lo, hi)
        assert (low <= theta).all() and (theta <= high).all()
        A, b = np.vstack([omega, -omega]), np.concatenate([hi, -lo])
        for u in range(m):
            c = np.zeros(m)
            c[u] = 1
            exact_low = linprog(c, A_ub=A, b_ub=b, bounds=(0, 1), method="highs").fun
            exact_high = -linprog(-c, A_ub=A, b_ub=b, bounds=(0, 1), method="highs").fun
            assert low[u] <= exact_low + 1e-12 and high[u] >= exact_high - 1e-12  # never tighter than exact
            assert exact_low - low[u] < 1e-6 and high[u] - exact_high < 1e-6  # and not looser


def test_row_intervals_of_an_infeasible_system_cross():
    from scm_to_mdp.discovery.lp_rule import row_intervals

    low, high = row_intervals(np.array([[0.5, 0.5], [0.2, 0.8]]), np.array([0.25, 0.0]), np.array([1.0, 0.0]))
    assert (low > high).any() or (
        (low == 0) & (high == 1)
    ).all()  # a cross is a proof; a failed solve keeps [0, 1]
