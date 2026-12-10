"""Discovery of the certified learner: the pair rule, the pooled rule and their combination
(discovery/pair_rule.py, pooled_rule.py, certified_parents.py)."""

import itertools
import math

import numpy as np
import pytest

from certified import sysadmin
from scm_to_mdp.discovery import certified_parents
from scm_to_mdp.discovery.pair_rule import (
    Pair,
    Transitions,
    block_summary,
    kept_blocks,
    kept_sets,
    learn_structure,
)
from scm_to_mdp.discovery.pooled_rule import FamilyScores, SetScores, default_set, pooled_rule

# ---- the exact search for kept sets ------------------------------------------------------------


class _DownSet:
    """A fake pair: rejects exactly the subsets of one of its facets (a down-set)."""

    def __init__(self, facets):
        self.facets = [frozenset(f) for f in facets]

    def rejects(self, P):
        return any(set(P) <= f for f in self.facets)


@pytest.mark.parametrize("seed", range(6))
def test_kept_blocks_equal_brute_force(seed):
    rng = np.random.default_rng(seed)
    D = 7
    pairs = [
        _DownSet([rng.choice(D, size=rng.integers(1, 6), replace=False)]) for _ in range(rng.integers(1, 8))
    ]
    for k in range(D + 1):
        brute = {P for P in itertools.combinations(range(D), k) if not any(t.rejects(P) for t in pairs)}
        blocks = kept_blocks(k, pairs, D)
        found = set(kept_sets(blocks, k, 10**6))
        assert found == brute
        s = block_summary(blocks, k, D)
        assert s["count"] == len(brute)
        if brute:
            assert s["intersection"] == set.intersection(*map(set, brute))
            assert s["union"] == set.union(*map(set, brute))


# ---- the pair rule ------------------------------------------------------------------------------


def test_discovery_finds_the_parents_and_never_a_wrong_label():
    *_, data, parents = sysadmin(3, 20_000, 0)
    structures, _, _ = learn_structure(data, 3)
    for s, tp in zip(structures, parents, strict=True):
        assert s.lower_bound is not None and s.lower_bound <= len(tp)
        for x, label in s.labels.items():
            if label == "no assumption" or (label != "possible" and int(label.split()[3]) >= len(tp)):
                assert x in tp


def test_rows_in_another_order_give_the_same_structure():
    *_, data, _ = sysadmin(3, 5_000, 1)
    order = np.random.default_rng(0).permutation(len(data.inputs))
    shuffled = Transitions(data.inputs[order], data.cards, data.next_values[order], data.n_state)
    a, _, _ = learn_structure(data, 2)
    b, _, _ = learn_structure(shuffled, 2)
    assert [s.lower_bound for s in a] == [s.lower_bound for s in b]
    assert [s.labels for s in a] == [s.labels for s in b]


def test_max_bound_equal_to_the_number_of_inputs_is_refused():
    *_, data, _ = sysadmin(3, 2_000, 0)
    with pytest.raises(ValueError):
        learn_structure(data, len(data.cards))


def test_parents_that_act_only_together_are_found():
    """Referee 2026-12-05: an XOR of two parents among 20 inputs was missed by one-input refinement."""
    hits = 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        X = rng.integers(0, 2, (20_000, 20))
        p = np.where(X[:, 18] ^ X[:, 19], 0.8, 0.2)
        T = (rng.random(20_000) < p).astype(int)[:, None]
        data = Transitions(X, tuple([2] * 20), T, 1)
        s = learn_structure(data, 3)[0][0]
        assert s.lower_bound is not None and s.lower_bound <= 2
        assert all(
            x in (18, 19)
            for x, lab in s.labels.items()
            if lab != "possible" and lab != "if at most 1 parents"
        )
        hits += s.lower_bound == 2
    assert hits >= 2


# ---- the pooled rule and the default bound ------------------------------------------------------


def test_the_pooled_numerator_is_a_product_of_predictions_made_from_the_past():
    *_, data, _ = sysadmin(3, 400, 4)
    scores = SetScores(data, 0)
    X, y, V = np.asarray(data.inputs), np.asarray(data.next_values[:, 0]), scores.V
    for Q in [(), (0,), (1, 3), (0, 1, 2, 3)]:
        seen, total = {}, 0.0
        for t in range(len(X)):  # Krichevsky-Trofimov: (count of this value so far + 1/2) / (visits + V/2)
            n = seen.setdefault(tuple(X[t, list(Q)]), np.zeros(V))
            total += math.log((n[y[t]] + 0.5) / (n.sum() + V / 2))
            n[y[t]] += 1
        ml, bd = scores(Q)
        assert bd == pytest.approx(total)
        assert bd <= ml + 1e-9


def test_the_shared_scores_equal_the_scores_of_one_set_at_a_time():
    rng = np.random.default_rng(5)
    cards = (3, 2, 4, 2, 5)  # inputs and targets with different numbers of values
    X = np.stack([rng.integers(0, c, 700) for c in cards], axis=1)
    Y = np.stack([(X[:, 0] + rng.integers(0, 2, 700)) % 3, rng.integers(0, 2, 700)], axis=1)
    data = Transitions(X, cards, Y, 2)
    family = FamilyScores(data, 4)
    assert family.sets == [Q for s in range(5) for Q in itertools.combinations(range(5), s)]
    for i in range(2):
        alone = SetScores(data, i)
        for r, Q in enumerate(family.sets):
            assert (family.log_ml[r, i], family.log_bd[r, i]) == pytest.approx(alone(Q), abs=1e-8)


def test_the_spread_of_a_pair_equals_its_definition():
    rng = np.random.default_rng(6)
    cards = (2, 3, 4, 2, 7, 9)
    for _ in range(50):
        rows = [
            np.unique(np.stack([rng.integers(0, c, 12) for c in cards], axis=1), axis=0) for _ in range(2)
        ]
        weights = [rng.dirichlet(np.ones(len(r))) for r in rows]
        pair = Pair(0.5, rows[0], weights[0], rows[1], weights[1])
        P = tuple(np.flatnonzero(rng.random(6) < 0.6))
        shares = [{}, {}]
        for side, r, w in zip(shares, rows, weights, strict=True):
            for x, p in zip(r[:, list(P)].tolist(), w, strict=True):
                side[tuple(x)] = side.get(tuple(x), 0.0) + p
        cells = set(shares[0]) | set(shares[1])
        tv = sum(abs(shares[0].get(c, 0) - shares[1].get(c, 0)) for c in cells) / 2
        assert pair.spread(P) == pytest.approx(tv)


def test_the_pooled_rule_keeps_every_set_that_contains_the_parents():
    exact = 0
    for n, seed in ((500, 0), (3_000, 1), (20_000, 2)):
        *_, data, parents = sysadmin(3, n, seed)
        for i in range(data.n_state):
            res = pooled_rule(data, i, 3, 0.001)
            L = res["lower_bound"]
            assert L is not None and L <= len(parents[i])
            for k, sets in res["kept"].items():
                supersets = [A for A in itertools.combinations(range(4), k) if parents[i] <= set(A)]
                assert all(A in sets for A in supersets)
            start = max(res["kept"][L], key=lambda A: res["scores"](A)[0])
            chosen, _, _ = default_set(res["scores"], start, 3)
            assert set(start) <= set(chosen) and len(chosen) <= 3
            exact += n == 20_000 and L == len(parents[i])
    assert exact > 0


def test_the_default_set_separates_very_small_p_values():
    """Two inputs with p-values that both underflow to 0: the one with the larger statistic must be taken
    (the parent), not the one with the smaller index (its noisy copy)."""
    rng = np.random.default_rng(0)
    n = 200_000
    x2 = rng.integers(0, 2, n)
    x0 = np.where(rng.random(n) < 0.97, x2, 1 - x2)
    x1 = rng.integers(0, 2, n)
    y = np.where(rng.random(n) < 0.95, x2, 1 - x2)
    data = Transitions(np.column_stack([x0, x1, x2]), (2, 2, 2), y[:, None], 1)
    chosen, _, _ = default_set(SetScores(data, 0), (), 1)
    assert chosen == (2,)


# ---- both rules together -----------------------------------------------------------------------------------
def test_a_set_that_contains_the_parents_is_never_rejected_and_the_lower_bound_is_sound():
    for n, seed in ((500, 0), (3_000, 1), (20_000, 2)):
        _, _, data, _, parents = sysadmin(3, n, seed)
        s = certified_parents.fit(data, 0.05, max_bound=3)
        for i, (st, pa) in enumerate(zip(s.structures, parents, strict=True)):
            assert s.floors[i] is not None and s.floors[i] <= len(pa)
            for k in range(len(pa), 4):
                kept = set(kept_sets(st.blocks[k], k, 10**6))
                supersets = [A for A in itertools.combinations(range(len(data.inputs)), k) if pa <= set(A)]
                assert all(A in kept for A in supersets)
            assert s.default[i] is None or s.floors[i] <= s.default[i] <= 3


def test_the_union_of_the_kept_sets_contains_the_parents_when_the_bound_holds():
    _, truth, data, _, parents = sysadmin(3, 5_000, 3)
    s = certified_parents.fit(data, 0.05, max_bound=3)
    kappa = tuple(max(f, len(pa)) for f, pa in zip(s.floors, parents, strict=True))  # a true assumption
    graph = s.parents(kappa)
    for v in data.state_vars:
        assert set(truth.true_parents[v]) & set(data.inputs) <= set(graph[v])


def test_dropping_a_rule_keeps_more_sets():
    *_, data, _, _ = sysadmin(3, 5_000, 4)
    both = certified_parents.fit(data, 0.05, max_bound=3)
    for kw in ({"pooled": False, "pair_result": both.pair_result}, {"pair": False}):
        one = certified_parents.fit(data, 0.05, max_bound=3, **kw)
        assert all(a <= b for a, b in zip(one.floors, both.floors, strict=True))
        for a, b in zip(one.structures, both.structures, strict=True):
            for k in range(4):
                assert set(kept_sets(b.blocks[k], k, 10**6)) <= set(kept_sets(a.blocks[k], k, 10**6))
