# ruff: noqa: B023, E501
"""The optional extensions (assumption_curve/extensions.py): off by default and identical to the reference
when off; when on, never looser than the reference at the same budget of the reference event."""

import itertools
import math

import numpy as np
import pytest
from test_assumption_curve import _sysadmin

from scm_to_mdp.assumption_curve import Extensions, assumption_curve, learn_structure
from scm_to_mdp.assumption_curve.intervals import FactorBank
from scm_to_mdp.assumption_curve.level import Level, OwnCellsLevel, size_weight, unspent_share


def _rows(meta, data, cards):
    rows = np.zeros((len(meta.B) * len(meta.actions), len(data.cards)), np.int64)
    rows[:, : len(cards)] = np.repeat(meta.B, len(meta.actions), axis=0)
    rows[:, len(cards) :] = np.tile(meta.actions, (len(meta.B), 1))
    return rows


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


def test_off_is_the_reference():
    _, _, _, data, reward, _, _ = _sysadmin(3, 3_000, 1)
    kwargs = dict(discount=0.9, max_bound=3, optimistic=False)
    plain = assumption_curve(data, reward, **kwargs)
    off = assumption_curve(data, reward, extensions=Extensions(), **kwargs)
    assert plain.floors == off.floors
    assert [p.bounds for p in plain.points] == [p.bounds for p in off.points]
    for a, b in zip(plain.points, off.points, strict=True):
        assert np.array_equal(a.lower, b.lower) and np.array_equal(a.policy, b.policy)


def test_with_the_unspent_budget_the_structure_is_the_reference_and_intervals_only_shrink():
    _, truth, meta, data, _, parents, cards = _sysadmin(3, 5_000, 0)
    structures, level, cache = learn_structure(data, 3)
    ext = Extensions(tight_intervals=True)
    first, second = ext.split(0.05, len(data.cards))
    assert first == 0.05 and second == pytest.approx(0.05 * unspent_share(len(data.cards)))
    reference = FactorBank(data, structures, level, cache)
    tight = FactorBank(data, structures, level, cache, tight_level=ext.tight_level(data, 0.05))
    rows = _rows(meta, data, cards)
    floors = [s.lower_bound for s in structures]
    for kappa in (floors, [3] * len(cards), [None] * len(cards)):
        a, _ = reference.model(kappa).at(rows)
        b, empty = tight.model(kappa).at(rows)
        assert sum(empty) == 0
        for (lo0, hi0), (lo1, hi1) in zip(a, b, strict=True):
            assert (lo1 >= lo0 - 1e-12).all() and (hi1 <= hi0 + 1e-12).all()


def test_the_second_level_is_cheaper_for_the_parent_sets_of_a_larger_problem():
    """Ten inputs, four parents: the cells of the true set cost several nats less than at the reference
    level (with few inputs the reference level is already the cheaper one, and the extension changes
    nothing)."""
    cards, targets = [2] * 9 + [10], [2] * 9
    reference = Level(cards, targets, 0.05)
    tight = OwnCellsLevel(cards, targets, 0.05 * unspent_share(len(cards)))
    assert tight.log_alpha((0, 1, 2, 3)) - reference.log_alpha((0, 1, 2, 3)) > 5


def test_a_given_share_moves_budget_from_the_reference_event():
    ext = Extensions(tight_intervals=True, tight_share=0.1)
    assert ext.split(0.05, 7) == pytest.approx((0.045, 0.005))
    assert Extensions().split(0.05, 7) == (0.05, 0.0)
    with pytest.raises(ValueError):
        Extensions(tight_intervals=True, tight_share=1.5)
    assert isinstance(Level([2, 2], [2], 0.045), Level)


def test_tight_intervals_contain_the_truth_and_the_value_is_not_lower():
    env, truth, meta, data, reward, _, cards = _sysadmin(3, 5_000, 3)
    kwargs = dict(discount=0.9, max_bound=3, optimistic=False)
    plain = assumption_curve(data, reward, **kwargs)
    tight = assumption_curve(data, reward, extensions=Extensions(tight_intervals=True), **kwargs)
    assert plain.floors == tight.floors
    a, b = plain.value_at(tuple(plain.floors)), tight.value_at(tuple(tight.floors))
    assert b.mean_lower >= a.mean_lower - 1e-6


def test_the_improved_policy_is_never_worse_than_the_logger_in_any_state():
    from scm_to_mdp.assumption_curve.safe_improvement import improve_on_logger
    from scm_to_mdp.solving import value_iteration

    for n, seed in ((300, 0), (3_000, 1), (20_000, 2)):
        env, truth, meta, data, reward, _, cards = _sysadmin(3, n, seed)
        rng = np.random.default_rng(seed)
        logger = rng.dirichlet(np.ones(len(meta.actions)), size=len(meta.B))
        structures, level, cache = learn_structure(data, 3)
        bank = FactorBank(data, structures, level, cache)
        rows = _rows(meta, data, cards)
        S, K = len(meta.B), len(meta.actions)
        P = env.P[:, truth.actions_of(meta)]
        base = value_iteration.policy_value(P, meta.reward, logger, 0.9)
        for kappa in ([s.lower_bound for s in structures], [None] * len(cards)):
            factors, _ = bank.model(kappa).at(rows)

            def intervals_of(block, factors=factors):
                return [[(lo.reshape(S, K, -1)[block, a], hi.reshape(S, K, -1)[block, a]) for lo, hi in factors]
                        for a in range(K)]  # fmt: skip

            out = improve_on_logger(
                logger, list(cards), intervals_of, lambda b: meta.reward.R[b],
                lambda V: meta.reward.backup(V, 0.9), 0.9,
            )  # fmt: skip
            true = value_iteration.policy_value(P, meta.reward, out["probs"], 0.9)
            assert (true >= base - 1e-8).all()
            assert (out["bound"] <= true + 1e-6).all()


def test_gamma_hat_is_small_for_the_true_parents_and_large_when_one_is_missing():
    from scm_to_mdp.assumption_curve.level import IntervalCache
    from scm_to_mdp.assumption_curve.tightness import _largest_gap, detectable_effect

    _, truth, _, data, _, parents, _ = _sysadmin(3, 20_000, 0)
    level, cache = Level(list(data.cards), data.target_cards, 0.05), IntervalCache()
    for i in range(data.n_state):
        true = tuple(sorted(parents[i]))
        full = detectable_effect(data, i, true, level, cache)
        dropped = detectable_effect(data, i, true[1:], level, cache)
        assert dropped["per_input"][true[0]] > full["gamma"]
        assert 0 <= full["coverage"] <= 1
    # brute force of the largest gap between different cells
    rng = np.random.default_rng(0)
    lo, hi = rng.random((50, 4)) * 0.5, 0.5 + rng.random((50, 4)) * 0.5
    ok = rng.random((50, 4)) < 0.7
    fast = _largest_gap(lo, hi, ok)
    for r in range(50):
        cells = np.flatnonzero(ok[r])
        slow = max((hi[r, a] - lo[r, b] for a in cells for b in cells if a != b), default=-np.inf)
        assert fast[r] == pytest.approx(slow)


def test_the_pooled_numerator_is_a_product_of_predictions_made_from_the_past():
    from scm_to_mdp.assumption_curve.pooled import SetScores

    _, _, _, data, _, _, _ = _sysadmin(3, 400, 4)
    scores = SetScores(data, 0)
    X, y, V = scores.X, scores.y, scores.V
    for Q in [(), (0,), (1, 3), (0, 1, 2, 3)]:
        seen, total = {}, 0.0
        for t in range(len(X)):  # Krichevsky-Trofimov: (count of this value so far + 1/2) / (visits + V/2)
            n = seen.setdefault(tuple(X[t, list(Q)]), np.zeros(V))
            total += math.log((n[y[t]] + 0.5) / (n.sum() + V / 2))
            n[y[t]] += 1
        ml, bd, _ = scores(Q)
        assert bd == pytest.approx(total)
        assert bd <= ml + 1e-9


def test_the_pooled_test_keeps_every_set_that_contains_the_parents():
    from scm_to_mdp.assumption_curve.pooled import pooled_test, recommend

    exact = 0
    for n, seed in ((500, 0), (3_000, 1), (20_000, 2)):
        _, _, _, data, _, parents, _ = _sysadmin(3, n, seed)
        for i in range(data.n_state):
            res = pooled_test(data, i, 3, 0.001)
            L = res["lower_bound"]
            assert L is not None and L <= len(parents[i])
            for k, sets in res["kept"].items():
                supersets = [A for A in itertools.combinations(range(4), k) if parents[i] <= set(A)]
                assert all(A in sets for A in supersets)
            start = max(res["kept"][L], key=lambda A: res["scores"](A)[0])
            chosen, _, _ = recommend(res["scores"], start, 3)
            assert set(start) <= set(chosen) and len(chosen) <= 3
            exact += n == 20_000 and L == len(parents[i])
    assert exact > 0


def test_a_bound_above_the_largest_tested_size_is_refused():
    _, _, _, data, _, _, cards = _sysadmin(3, 2_000, 0)
    structures, level, cache = learn_structure(data, 2)
    bank = FactorBank(data, structures, level, cache)
    with pytest.raises(ValueError, match="largest size tested"):
        bank.model([3] * len(cards))
    bank.model([None] * len(cards))


def test_the_logger_safe_step_moves_a_poor_logger_and_stays_above_it():
    """A uniformly random logger with many transitions: the step must move probability (the other test of
    this step never does), and the result must still be at least the logger in every state."""
    from scm_to_mdp.assumption_curve.safe_improvement import improve_on_logger
    from scm_to_mdp.solving import value_iteration

    env, truth, meta, data, _, _, cards = _sysadmin(3, 40_000, 1)
    S, K = len(meta.B), len(meta.actions)
    logger = np.full((S, K), 1 / K)
    structures, level, cache = learn_structure(data, 3)
    bank = FactorBank(data, structures, level, cache)
    factors, _ = bank.model([s.lower_bound for s in structures]).at(_rows(meta, data, cards))

    def intervals_of(block):
        return [
            [(lo.reshape(S, K, -1)[block, a], hi.reshape(S, K, -1)[block, a]) for lo, hi in factors]
            for a in range(K)
        ]

    out = improve_on_logger(
        logger,
        list(cards),
        intervals_of,
        lambda b: meta.reward.R[b],
        lambda V: meta.reward.backup(V, 0.5),
        0.5,
    )
    assert out["moved"] > 0.1 and out["rounds"] >= 1
    P = env.P[:, truth.actions_of(meta)]
    base = value_iteration.policy_value(P, meta.reward, logger, 0.5)
    true = value_iteration.policy_value(P, meta.reward, out["probs"], 0.5)
    assert (true >= base - 1e-8).all() and true.mean() > base.mean() + 0.1
    assert (out["bound"] <= true + 1e-6).all()


def test_tight_intervals_contain_the_true_probabilities():
    env, truth, meta, data, _, parents, cards = _sysadmin(3, 20_000, 5)
    structures, level, cache = learn_structure(data, 3)
    assert all(s.lower_bound == len(pa) for s, pa in zip(structures, parents, strict=True))
    ext = Extensions(tight_intervals=True)
    bank = FactorBank(data, structures, level, cache, tight_level=ext.tight_level(data, 0.05))
    rows = _rows(meta, data, cards)
    S, K = len(meta.B), len(meta.actions)
    true = env.next_distributions(np.repeat(meta.B, K, axis=0), np.tile(truth.actions_of(meta), S))
    factors, empty = bank.model([s.lower_bound for s in structures]).at(rows)
    assert sum(empty) == 0
    for i, (lo, hi) in enumerate(factors):
        p = true[:, i, : lo.shape[1]]
        assert (lo <= p + 1e-9).all() and (p <= hi + 1e-9).all()


def test_recommend_separates_very_small_p_values():
    """Two inputs with p-values that both underflow to 0: the one with the larger statistic must be taken
    (the parent), not the one with the smaller index (its noisy copy)."""
    from scm_to_mdp.assumption_curve import Transitions
    from scm_to_mdp.assumption_curve.pooled import SetScores, recommend

    rng = np.random.default_rng(0)
    n = 200_000
    x2 = rng.integers(0, 2, n)
    x0 = np.where(rng.random(n) < 0.97, x2, 1 - x2)
    x1 = rng.integers(0, 2, n)
    y = np.where(rng.random(n) < 0.95, x2, 1 - x2)
    data = Transitions(np.column_stack([x0, x1, x2]), (2, 2, 2), y[:, None], 1)
    chosen, _, _ = recommend(SetScores(data, 0), (), 1)
    assert chosen == (2,)
