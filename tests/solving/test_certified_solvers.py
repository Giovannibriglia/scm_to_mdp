"""The solvers on the certified learner's intervals: the recursive planner against the others, the logger
mode (solving/logger_safe.py) and planning within a memory budget (solving/memory_budget.py)."""

import numpy as np
import pytest

from certified import sysadmin
from scm_to_mdp.compilation import product_bounds
from scm_to_mdp.discovery import certified_parents
from scm_to_mdp.scm_learning import hull_intervals
from scm_to_mdp.solving import (
    factored_robust_vi,
    logger_safe,
    memory_budget,
    recursive_robust_vi,
    robust_vi,
    value_iteration,
)


def _setting(n, seed, gamma=0.9):
    env, truth, data, T, parents = sysadmin(3, n, seed)
    s = certified_parents.fit(data, 0.05, max_bound=3)
    P = env.P[:, truth.actions_of(data)]
    true_k = tuple(max(f, len(pa)) for f, pa in zip(s.floors, parents, strict=True))
    return data, s, P, true_k


def test_solvers_are_ordered_and_sound():
    data, s, P, true_k = _setting(6_000, 0)
    bounds = hull_intervals.learn(data, s, kappa=true_k)
    V = {
        "box": robust_vi.solve(product_bounds.compile(bounds), 0.9),
        "mccormick": factored_robust_vi.solve(bounds, 0.9, method="mccormick"),
        "exact": factored_robust_vi.solve(bounds, 0.9, method="vertex"),
        "recursive": recursive_robust_vi.solve(bounds, 0.9),
    }
    for sol in V.values():
        true = value_iteration.policy_value(P, data.reward, sol.pi, 0.9)
        assert (sol.V <= true + 1e-5).all()
    V = {k: v.V for k, v in V.items()}
    assert (V["box"] <= V["mccormick"] + 1e-5).all() and (V["mccormick"] <= V["exact"] + 1e-5).all()
    assert (V["recursive"] <= V["exact"] + 1e-4).all() and (V["box"] <= V["recursive"] + 1e-4).all()


@pytest.mark.parametrize("n, seed", [(300, 0), (3_000, 1), (20_000, 2)])
def test_the_logger_mode_is_never_worse_than_the_logger_in_any_state(n, seed):
    data, s, P, true_k = _setting(n, seed)
    S, K = len(data.B), len(data.actions)
    logger = np.random.default_rng(seed).dirichlet(np.ones(K), size=S)
    base = value_iteration.policy_value(P, data.reward, logger, 0.9)
    for kappa in (true_k, "none"):
        bounds = hull_intervals.learn(data, s, kappa=kappa)
        sol = logger_safe.solve(bounds, 0.9, logger)
        true = value_iteration.policy_value(P, data.reward, sol.probs, 0.9)
        assert (true >= base - 1e-8).all()
        assert (sol.V <= true + 1e-6).all()
        assert (logger_safe.certificate(bounds, 0.9, sol) <= true + 1e-6).all()


def test_the_logger_mode_moves_a_poor_logger_and_stays_above_it():
    """A uniformly random logger with many transitions: the step must move probability, and the result
    must still be at least the logger in every state."""
    data, s, P, true_k = _setting(40_000, 1)
    S, K = len(data.B), len(data.actions)
    logger = np.full((S, K), 1 / K)
    sol = logger_safe.solve(hull_intervals.learn(data, s, kappa=true_k), 0.5, logger)
    base = value_iteration.policy_value(P, data.reward, logger, 0.5)
    true = value_iteration.policy_value(P, data.reward, sol.probs, 0.5)
    assert sol.iterations >= 1 and np.abs(sol.probs - logger).sum(1).mean() / 2 > 0.1
    assert (true >= base - 1e-8).all() and true.mean() > base.mean() + 0.1
    assert (sol.V <= true + 1e-6).all()


# ---- the memory budget (optional, off by default) ----------------------------------------------------------
def _fixed(s) -> int:
    T = s.transitions
    return memory_budget.discovery_bytes(len(T.inputs), len(T.cards), T.n_state)


def test_without_a_budget_learn_returns_the_whole_grid():
    data, s, _, true_k = _setting(3_000, 2)
    assert hasattr(hull_intervals.learn(data, s, kappa=true_k), "lo")
    lazy = hull_intervals.learn(data, s, kappa=true_k, memory_budget_bytes=10**9)
    assert isinstance(lazy, hull_intervals.LazyBounds) and lazy.kappa == true_k


def test_a_large_budget_drops_nothing_and_stays_sound():
    data, s, P, true_k = _setting(5_000, 2)
    lazy = hull_intervals.learn(data, s, kappa=true_k, memory_budget_bytes=10**9)
    out = memory_budget.plan(lazy, 0.9)
    assert not any("memory budget" in note for note in out.notes)
    sol = recursive_robust_vi.solve(lazy, 0.9)
    true = value_iteration.policy_value(P, data.reward, sol.pi, 0.9)
    assert (sol.V <= true + 1e-6).all()


@pytest.mark.parametrize("room", [3_000, 9_000])
def test_a_tight_budget_drops_state_variables_and_stays_sound(room):
    data, s, P, true_k = _setting(5_000, 2)
    for kappa in (true_k, (None,) * len(true_k)):
        lazy = hull_intervals.learn(data, s, kappa=kappa, memory_budget_bytes=_fixed(s) + room)
        out = memory_budget.plan(lazy, 0.9)
        sol = recursive_robust_vi.solve(lazy, 0.9)
        true = value_iteration.policy_value(P, data.reward, sol.pi, 0.9)
        assert (sol.V <= true + 1e-6).all()
        if room == 3_000:
            assert len(out.kept_state) < len(data.state_vars)
            assert any("memory budget" in note for note in out.notes)


def test_a_tighter_vector_does_not_lose_more_state_variables_under_a_budget():
    """Nested intervals make tighter vectors larger; under a budget they must not lose more state variables
    than a weaker vector because of that."""
    data, s, _, _ = _setting(3_000, 1)
    budget = _fixed(s) + 9_000
    kept = {}
    for name, kappa in (("tight", tuple(s.floors)), ("none", (None,) * len(s.floors))):
        lazy = hull_intervals.learn(data, s, kappa=kappa, memory_budget_bytes=budget)
        kept[name] = len(memory_budget.plan(lazy, 0.9).kept_state)
    assert kept["tight"] >= kept["none"]


def test_a_budget_below_the_data_is_refused():
    data, s, _, true_k = _setting(3_000, 1)
    lazy = hull_intervals.learn(data, s, kappa=true_k, memory_budget_bytes=_fixed(s) - 1)
    with pytest.raises(MemoryError):
        memory_budget.plan(lazy, 0.9)
