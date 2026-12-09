"""The confidence level of every cell and the time-uniform interval (scm_learning/confidence_sequence.py)."""

import itertools
import math

import numpy as np
import pytest

from scm_to_mdp.scm_learning.confidence_sequence import (
    IntervalCache,
    Level,
    OwnCellsLevel,
    confidence_interval,
    size_weight,
    target_values,
    unspent_share,
)


@pytest.mark.parametrize(
    "cards, targets", [([2, 2, 2], [2, 2]), ([3, 2, 4, 2], [3, 2, 2]), ([2] * 6 + [5], [2] * 6)]
)
def test_level_sums_to_at_most_delta(cards, targets):
    level, delta = Level(cards, targets, 0.05), 0.05
    total = 0.0
    for s in range(len(cards) + 1):
        for Q in itertools.combinations(range(len(cards)), s):
            total += math.exp(level.log_alpha(Q)) * math.prod(cards[j] for j in Q) * level.n_values
    assert total <= delta * (1 + 1e-12)


def test_level_is_never_worse_than_twice_the_uniform_split():
    cards, targets = [2] * 8, [2] * 8
    level = Level(cards, targets, 0.05)
    uniform = math.log(0.05) - math.log(level.n_values) - sum(math.log1p(c) for c in cards)
    for s in range(9):
        assert level.log_alpha(tuple(range(s))) >= uniform - math.log(2) - 1e-12


def test_cache_equals_fresh_computation():
    cache = IntervalCache()
    k, n = np.array([0, 3, 7, 3]), np.array([10, 10, 9, 10])
    lo, hi = cache(k, n, -8.0)
    lo2, hi2 = confidence_interval(k, n, -8.0)
    assert np.array_equal(lo, lo2) and np.array_equal(hi, hi2)
    assert lo[1] == lo[3] and hi[1] == hi[3]


def test_interval_contains_the_frequency_and_unvisited_is_everything():
    lo, hi = confidence_interval(np.array([30, 0]), np.array([100, 0]), math.log(1e-3))
    assert lo[0] < 0.3 < hi[0] and (lo[1], hi[1]) == (0.0, 1.0)


def test_target_values():
    assert target_values(2) == [1] and target_values(3) == [0, 1, 2]


@pytest.mark.parametrize("D", [1, 4, 10, 30])
def test_the_unspent_share_is_what_the_reference_level_leaves(D):
    spent = 0.5 * sum(size_weight(s) for s in range(D + 1)) + 0.5
    assert unspent_share(D) > 0
    assert spent + unspent_share(D) == pytest.approx(1.0)


def test_the_second_event_costs_its_budget_for_any_true_parent_sets():
    cards, targets, budget = [3, 2, 4, 2], [3, 2, 2], 0.01
    level = OwnCellsLevel(cards, targets, budget)
    for parent_sets in ([(0,), (1, 2), ()], [(0, 1, 2, 3)] * 3, [(), (), ()]):
        total = 0.0
        for card, Pa in zip(targets, parent_sets, strict=True):
            values = 1 if card == 2 else card
            total += values * math.prod(cards[j] for j in Pa) * math.exp(level.log_alpha(Pa))
        assert total == pytest.approx(budget)


def test_the_second_level_is_cheaper_for_the_parent_sets_of_a_larger_problem():
    """Ten inputs, four parents: the cells of the true set cost several nats less than at the reference
    level (with few inputs the reference level is already the cheaper one, and the extension changes
    nothing)."""
    cards, targets = [2] * 9 + [10], [2] * 9
    reference = Level(cards, targets, 0.05)
    tight = OwnCellsLevel(cards, targets, 0.05 * unspent_share(len(cards)))
    assert tight.log_alpha((0, 1, 2, 3)) - reference.log_alpha((0, 1, 2, 3)) > 5
