"""Unit tests of the assumption-curve method (fast, deterministic). Coverage by simulation and the memory
estimate at scale are notebook experiments (value_vs_k_general.ipynb)."""

import itertools
import math

import numpy as np
import pytest

from scm_to_mdp.assumption_curve import RewardModel, Transitions, assumption_curve, learn_structure
from scm_to_mdp.assumption_curve import budget as bud
from scm_to_mdp.assumption_curve import planner as pl
from scm_to_mdp.assumption_curve.discovery import block_summary, kept_blocks, kept_sets
from scm_to_mdp.assumption_curve.intervals import CellTable
from scm_to_mdp.assumption_curve.level import IntervalCache, Level, confidence_interval, target_values
from scm_to_mdp.envs import SysAdmin
from scm_to_mdp.solving import value_iteration


# ---- level -------------------------------------------------------------------------------------------------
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


# ---- the exact search for kept sets ------------------------------------------------------------------------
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


# ---- planner ----------------------------------------------------------------------------------------------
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


# ---- intervals -------------------------------------------------------------------------------------------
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


# ---- discovery and the whole method ---------------------------------------------------------------------
def _sysadmin(machines, n, seed):
    env = SysAdmin(machines, 0)
    truth = env.ground_truth()
    env.rng = np.random.default_rng(10_000)
    meta = truth.learner_spec.read(env.sample(100, 20, "random"))
    env.rng = np.random.default_rng(seed)
    d = truth.learner_spec.read(env.sample(n // 20, 20, "random"))
    data = Transitions(
        d.df[d.inputs].to_numpy(),
        tuple(d.cards[x] for x in d.inputs),
        d.df[d.next_vars].to_numpy(),
        len(d.state_vars),
    )
    cards = [d.cards[v] for v in d.state_vars]
    reward = RewardModel.from_tables(
        meta.reward.R, meta.reward.r_next, meta.reward.terminal, cards, meta.actions
    )
    parents = [{d.inputs.index(x) for x in truth.true_parents[v]} for v in d.state_vars]
    return env, truth, meta, data, reward, parents, cards


def test_discovery_finds_the_parents_and_never_a_wrong_label():
    _, _, _, data, _, parents, _ = _sysadmin(3, 20_000, 0)
    structures, _, _ = learn_structure(data, 3)
    for s, tp in zip(structures, parents, strict=True):
        assert s.lower_bound is not None and s.lower_bound <= len(tp)
        for x, label in s.labels.items():
            if label == "no assumption" or (label != "possible" and int(label.split()[3]) >= len(tp)):
                assert x in tp


def test_rows_in_another_order_give_the_same_structure():
    _, _, _, data, _, _, _ = _sysadmin(3, 5_000, 1)
    order = np.random.default_rng(0).permutation(len(data.inputs))
    shuffled = Transitions(data.inputs[order], data.cards, data.next_values[order], data.n_state)
    a, _, _ = learn_structure(data, 2)
    b, _, _ = learn_structure(shuffled, 2)
    assert [s.lower_bound for s in a] == [s.lower_bound for s in b]
    assert [s.labels for s in a] == [s.labels for s in b]


@pytest.mark.parametrize("budget", [None, "tight"])
def test_the_guaranteed_value_is_below_the_true_value(budget):
    env, truth, meta, data, reward, _, cards = _sysadmin(3, 5_000, 2)
    total = (
        None
        if budget is None
        else bud.discovery_bytes(len(data.inputs), len(data.cards), data.n_state) + 3_000
    )
    res = assumption_curve(
        data, reward, discount=0.9, max_bound=3, memory_budget_bytes=total, optimistic=False
    )
    P = env.P[:, truth.actions_of(meta)]
    checked = 0
    for p in res.points:
        if not p.valid:
            continue
        pi = p.policy[p.abstract_state(meta.B, cards)]
        true = value_iteration.policy_value(P, meta.reward, pi, 0.9)
        assert (p.lower[p.abstract_state(meta.B, cards)] <= true + 1e-6).all()
        checked += 1
    assert checked >= 1
    if budget == "tight":
        assert any(len(p.kept_state) < len(cards) for p in res.points if p.valid)


def test_reward_scope_is_the_smallest():
    cards = [2, 3, 2]
    S, A = math.prod(cards), 2
    states = np.stack(np.unravel_index(np.arange(S), cards), 1)
    R = np.repeat((states[:, 1] == 2).astype(float)[:, None], A, axis=1)
    r = RewardModel.from_tables(R, np.zeros(S), np.zeros(S, bool), cards, np.arange(A)[:, None])
    assert r.scope == (1,) and r.action_reward.shape == (3, A)


def test_target_values():
    assert target_values(2) == [1] and target_values(3) == [0, 1, 2]


# ---- regressions from the referee report (2026-12-05) -----------------------------------------------
def test_max_bound_equal_to_the_number_of_inputs_is_refused():
    _, _, _, data, _, _, _ = _sysadmin(3, 2_000, 0)
    with pytest.raises(ValueError):
        learn_structure(data, len(data.cards))


def test_an_action_outside_its_domain_is_refused():
    _, _, _, data, reward, _, _ = _sysadmin(3, 2_000, 0)
    bad = RewardModel(
        reward.scope, reward.action_reward, reward.arrival_reward, reward.terminal, reward.actions - 1
    )
    with pytest.raises(ValueError):
        assumption_curve(data, bad, max_bound=2)


def test_empty_sparse_table_gives_everything():
    t = CellTable((0, 1), [2, 2], np.zeros((2, 0)), np.ones((2, 0)), np.zeros((0, 2), np.int64))
    lo, hi = t.lookup(np.array([[0, 1], [1, 1]]))
    assert (lo == 0).all() and (hi == 1).all()


def test_optimistic_reward_uses_block_maxima():
    from scm_to_mdp.assumption_curve.curve import _reduce_reward

    cards, S = [2, 2], 4
    R = np.arange(S, dtype=float)[:, None]
    r = RewardModel.from_tables(
        R, np.arange(S, dtype=float), np.zeros(S, bool), cards, np.zeros((1, 1), np.int64)
    )
    _, low, r0_low, _ = _reduce_reward(r, [0], optimistic=False)
    _, high, r0_high, _ = _reduce_reward(r, [0], optimistic=True)
    assert (low <= high).all() and (r0_low <= r0_high).all() and (low != high).any()


# ---- a bound per variable (2026-12-05) ---------------------------------------------------------------------
def _curve(machines=3, n=5_000, seed=2):
    env, truth, meta, data, reward, parents, cards = _sysadmin(machines, n, seed)
    res = assumption_curve(data, reward, discount=0.9, max_bound=3, optimistic=False)
    return env, truth, meta, data, reward, parents, cards, res


def test_nested_intervals_shrink_as_the_bound_tightens():
    from scm_to_mdp.assumption_curve.intervals import FactorBank

    _, _, meta, data, _, _, cards = _sysadmin(3, 5_000, 0)
    structures, level, cache = learn_structure(data, 3)
    bank = FactorBank(data, structures, level, cache)
    rows = np.zeros((len(meta.B) * len(meta.actions), len(data.cards)), np.int64)
    rows[:, : len(cards)] = np.repeat(meta.B, len(meta.actions), axis=0)
    rows[:, len(cards) :] = np.tile(meta.actions, (len(meta.B), 1))
    L = [s.lower_bound for s in structures]
    for i in range(len(cards)):
        previous = None
        for k in [*range(L[i], 4), None]:
            kappa = [None] * len(cards)
            kappa[i] = k
            (lo, hi) = bank.model(kappa).at(rows)[0][i]
            if previous is not None:  # J_i(k - 1) inside J_i(k): a weaker bound, a wider interval
                assert (lo <= previous[0] + 1e-12).all() and (hi >= previous[1] - 1e-12).all()
            previous = (lo, hi)


def test_every_vector_is_sound_and_values_fall_along_a_chain():
    env, truth, meta, data, reward, parents, cards, res = _curve()
    P = env.P[:, truth.actions_of(meta)]
    for p in res.points:
        if not p.valid or not all(
            k is None or k >= len(par) for k, par in zip(p.bounds, parents, strict=True)
        ):
            continue
        ab = p.abstract_state(meta.B, cards)
        true = value_iteration.policy_value(P, meta.reward, p.policy[ab], 0.9)
        assert (p.lower[ab] <= true + 1e-6).all()
    base = res.points[0].bounds
    chain = [res.value_at((k,) + base[1:]) for k in range(base[0], 4)]
    chain.append(res.value_at((None,) + base[1:]))
    means = [p.mean_lower for p in chain if p.valid]
    assert all(a >= b - 1e-3 for a, b in zip(means, means[1:], strict=False))  # up to the stopping tolerance


def test_refuted_bounds_are_not_offered_and_brackets_name_their_policy():
    *_, res = _curve()
    below = tuple(max(0, f - 1) for f in res.floors)
    point = res.value_at(below)
    assert not point.valid and point.notes
    guard = res.guaranteed_for(tuple(f for f in res.floors))
    assert guard is not None and guard.valid
    assert all(b is None or (a is not None and a <= b) for a, b in zip(res.floors, guard.bounds, strict=True))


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


def test_a_floor_refuted_at_the_cap_becomes_no_assumption(monkeypatch):
    """Referee 2026-12-05: a variable refuted (empty intervals) at every k must end with floor None, and the
    rest of the curve must still be computed from the other variables."""
    from scm_to_mdp.assumption_curve import curve as cv

    real = cv._plan

    def fake(model, *args, **kwargs):
        low, high, empty = real(model, *args, **kwargs)
        bounded = 0 in model.kept_state and len(model.groups[model.kept_state.index(0)]) > 1
        if bounded:  # variable 0 is "refuted" whenever it has a bound (only the all-inputs cell otherwise)
            empty = [7 if z == 0 else e for z, e in zip(model.kept_state, empty, strict=True)]
        return low, high, empty

    monkeypatch.setattr(cv, "_plan", fake)
    _, _, _, data, reward, _, _ = _sysadmin(3, 3_000, 0)
    res = assumption_curve(data, reward, discount=0.9, max_bound=3, optimistic=False)
    assert res.floors[0] is None
    offered = [p for p in res.points if p.valid]
    assert offered and all(p.bounds[0] is None for p in offered)


def test_tighter_vectors_are_not_worse_under_a_budget():
    """Referee 2026-12-05: nested intervals make tighter vectors larger; under a budget they must not lose
    more state variables than a weaker vector because of that."""
    _, _, _, data, reward, _, _ = _sysadmin(3, 3_000, 1)
    total = bud.discovery_bytes(len(data.inputs), len(data.cards), data.n_state) + 9_000
    res = assumption_curve(
        data, reward, discount=0.9, max_bound=3, memory_budget_bytes=total, optimistic=False
    )
    tight = res.points[0]
    weaker = res.value_at(tuple(None for _ in tight.bounds))
    if tight.valid and weaker.valid:
        assert len(tight.kept_state) >= len(weaker.kept_state)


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
