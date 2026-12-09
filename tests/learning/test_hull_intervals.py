"""The intervals of the certified learner under a vector of bounds (scm_learning/hull_intervals.py)."""

import itertools

import numpy as np
import pytest

from certified import sysadmin
from scm_to_mdp.discovery import certified_parents
from scm_to_mdp.scm_learning import graph_intervals, hull_intervals
from scm_to_mdp.scm_learning.hull_intervals import CellTable, HullIntervals


def _truth(env, truth, data):
    S, K = len(data.B), len(data.actions)
    p = env.next_distributions(np.repeat(data.B, K, axis=0), np.tile(truth.actions_of(data), S))
    return p.reshape(S, K, len(data.state_vars), -1)


def _inside(bounds, p) -> bool:
    c = p.shape[-1]
    return bool(((bounds.lo[..., :c] <= p + 1e-9) & (p <= bounds.hi[..., :c] + 1e-9)).all())


def test_coarse_table_is_the_hull():
    rng = np.random.default_rng(0)
    cards = [2, 3, 2]
    lo = rng.uniform(0, 0.5, (2, 2, 3, 2))
    hi = lo + rng.uniform(0, 0.5, lo.shape)
    table = CellTable((0, 1, 2), cards, lo, hi)
    coarse = table.reduce([1])
    rows = np.array(list(itertools.product(range(2), range(3), range(2))))
    clo, chi = coarse.lookup(rows)
    flo, fhi = table.lookup(rows)
    assert (clo <= flo + 1e-15).all() and (chi >= fhi - 1e-15).all()
    sparse = CellTable((0, 1, 2), cards, lo.reshape(2, -1), hi.reshape(2, -1), rows)
    slo, shi = sparse.reduce([1]).lookup(rows)
    assert np.allclose(slo, clo) and np.allclose(shi, chi)


def test_empty_sparse_table_gives_everything():
    t = CellTable((0, 1), [2, 2], np.zeros((2, 0)), np.ones((2, 0)), np.zeros((0, 2), np.int64))
    lo, hi = t.lookup(np.array([[0, 1], [1, 1]]))
    assert (lo == 0).all() and (hi == 1).all()


@pytest.mark.parametrize("n, seed", [(500, 0), (5_000, 1), (20_000, 5)])
def test_the_intervals_contain_the_truth_when_the_bounds_hold(n, seed):
    env, truth, data, _, parents = sysadmin(3, n, seed)
    s = certified_parents.fit(data, 0.05, max_bound=3)
    p = _truth(env, truth, data)
    true_k = tuple(max(f, len(pa)) for f, pa in zip(s.floors, parents, strict=True))
    for tight in (False, True):
        H = HullIntervals(s, tight=tight)
        for kappa in (true_k, (3,) * len(true_k), (None,) * len(true_k)):
            bounds, empty = H.bounds(kappa)
            assert empty == 0 and _inside(bounds, p)


def test_a_weaker_bound_gives_a_wider_interval():
    _, _, data, _, _ = sysadmin(3, 5_000, 0)
    s = certified_parents.fit(data, 0.05, max_bound=3)
    H = HullIntervals(s)
    n = len(s.floors)
    for i in range(n):
        previous = None
        for k in [*range(s.floors[i], 4), None]:
            kappa = [None] * n
            kappa[i] = k
            bounds, _ = H.bounds(kappa)
            lo, hi = bounds.lo[:, :, i], bounds.hi[:, :, i]
            if previous is not None:  # J_i(k - 1) inside J_i(k)
                assert (lo <= previous[0] + 1e-12).all() and (hi >= previous[1] - 1e-12).all()
            previous = (lo, hi)


def test_the_second_intervals_only_shrink():
    _, _, data, _, _ = sysadmin(3, 5_000, 0)
    s = certified_parents.fit(data, 0.05, max_bound=3)
    plain, tight = HullIntervals(s, tight=False), HullIntervals(s, tight=True)
    for kappa in (tuple(s.floors), (3,) * len(s.floors), (None,) * len(s.floors)):
        a, _ = plain.bounds(kappa)
        b, empty = tight.bounds(kappa)
        assert empty == 0
        assert (b.lo >= a.lo - 1e-12).all() and (b.hi <= a.hi + 1e-12).all()


def test_a_bound_above_the_largest_tested_size_is_refused():
    _, _, data, _, _ = sysadmin(3, 2_000, 0)
    s = certified_parents.fit(data, 0.05, max_bound=2)
    H = HullIntervals(s)
    with pytest.raises(ValueError, match="largest size tested"):
        H.bounds((3,) * len(s.floors))
    H.bounds((None,) * len(s.floors))


def test_learn_reads_the_vector_of_bounds():
    _, _, data, _, _ = sysadmin(3, 3_000, 1)
    s = certified_parents.fit(data, 0.05, max_bound=3)
    H = HullIntervals(s)
    n = len(s.floors)
    cases = {
        "default": s.default,
        "none": (None,) * n,
        3: tuple(max(f, 3) for f in s.floors),
        tuple(s.floors): tuple(s.floors),
    }
    for given, kappa in cases.items():
        got, want = hull_intervals.learn(data, s, kappa=given), H.bounds(kappa)[0]
        assert np.array_equal(got.lo, want.lo) and np.array_equal(got.hi, want.hi)
        assert got.info["kappa"] == hull_intervals.kappa_label(kappa)
    with pytest.raises(ValueError, match="refuted"):
        hull_intervals.learn(data, s, kappa=tuple(f - 1 for f in s.floors))
    with pytest.raises(ValueError):
        hull_intervals.learn(data, s, kappa=(1,))


def test_intervals_of_given_sets_contain_the_truth_when_the_sets_contain_the_parents():
    env, truth, data, _, parents = sysadmin(3, 5_000, 2)
    s = certified_parents.fit(data, 0.05, max_bound=3)
    bounds, empty = HullIntervals(s).bounds_of_sets([tuple(sorted(pa)) for pa in parents])
    assert empty == 0 and _inside(bounds, _truth(env, truth, data))


@pytest.mark.parametrize("interval", graph_intervals.INTERVALS)
def test_graph_intervals_contain_the_truth_on_the_true_graph(interval):
    env, truth, data, _, _ = sysadmin(3, 6_000, 0)
    parents = {v: tuple(x for x in data.inputs if x in truth.true_parents[v]) for v in data.state_vars}
    assert _inside(graph_intervals.learn(data, parents, 0.05, interval), _truth(env, truth, data))


@pytest.mark.parametrize("n, seed", [(2_000, 0), (10_000, 1)])
def test_lp_row_intervals_contain_the_truth_and_only_shrink(n, seed):
    env, truth, data, _, parents = sysadmin(3, n, seed)
    structure = certified_parents.fit(data, 0.05, max_bound=3)
    kappa = tuple(len(pa) for pa in parents)
    plain, _ = HullIntervals(structure).bounds(kappa)
    tighter, empty = HullIntervals(structure, lp_rows=True).bounds(kappa)
    assert empty == 0 and _inside(tighter, _truth(env, truth, data))
    assert (tighter.lo >= plain.lo - 1e-12).all() and (tighter.hi <= plain.hi + 1e-12).all()
