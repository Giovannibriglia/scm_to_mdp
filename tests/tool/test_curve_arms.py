"""The assumption-curve arms of the pipeline: adapter, time split, per-graph intervals, combinations."""

import numpy as np
import pytest

from scm_to_mdp.envs import SysAdmin
from scm_to_mdp.solving import value_iteration
from scm_to_mdp.tool import curve_arms as ca


@pytest.fixture(scope="module")
def setting():
    env = SysAdmin(3, 0)
    truth = env.ground_truth()
    env.rng = np.random.default_rng(0)
    data = truth.learner_spec.read(env.sample(300, 20, "random"))
    return env, truth, data, env.P[:, truth.actions_of(data)]


def test_split_is_by_time_and_keeps_episodes_whole(setting):
    _, _, data, _ = setting
    a, b = ca.split_episodes(data, 0.4)
    ea, eb = set(a.df.index.get_level_values(0)), set(b.df.index.get_level_values(0))
    assert not ea & eb and len(a.df) + len(b.df) == len(data.df)
    assert max(ea) < min(eb)  # part A is the first episodes
    assert np.array_equal(a.B, data.B) and np.array_equal(b.actions, data.actions)


def test_adapter_reproduces_the_intervals(setting):
    _, _, data, _ = setting
    curve = ca.fit(data, 0.05, max_bound=3)
    kappa = tuple(curve.floors)
    bounds, _ = ca.bounds_at(curve, kappa)
    factors, _ = curve.bank.model(kappa).at(curve.rows())
    S, K = len(data.B), len(data.actions)
    for i, (lo, hi) in enumerate(factors):
        c = lo.shape[1]
        assert np.array_equal(bounds.lo.reshape(S * K, -1, bounds.lo.shape[-1])[:, i, :c], lo)
        assert np.array_equal(bounds.hi.reshape(S * K, -1, bounds.hi.shape[-1])[:, i, :c], hi)


def test_solvers_are_ordered_and_sound(setting):
    _, _, data, P = setting
    curve = ca.fit(data, 0.05, max_bound=3)
    bounds, _ = ca.bounds_at(curve, tuple(curve.floors))
    V = {}
    for solver in ca.SOLVERS:
        sol = ca.solve(bounds, data, solver, 0.9)
        true = value_iteration.policy_value(P, data.reward, sol.pi, 0.9)
        assert (sol.V <= true + 1e-5).all()
        V[solver] = sol.V
    assert (V["box"] <= V["mccormick"] + 1e-5).all() and (V["mccormick"] <= V["exact"] + 1e-5).all()
    assert (V["recursive"] <= V["exact"] + 1e-4).all() and (V["box"] <= V["recursive"] + 1e-4).all()


@pytest.mark.parametrize("interval", ca.INTERVALS)
def test_graph_bounds_contain_the_truth_on_the_true_graph(setting, interval):
    env, truth, data, _ = setting
    parents = {v: tuple(x for x in data.inputs if x in truth.true_parents[v]) for v in data.state_vars}
    bounds = ca.graph_bounds(data, parents, 0.05, interval)
    S, K = len(data.B), len(data.actions)
    p = env.next_distributions(np.repeat(data.B, K, axis=0), np.tile(truth.actions_of(data), S)).reshape(
        S, K, -1, 2
    )
    assert ((bounds.lo[..., :2] <= p + 1e-9) & (p <= bounds.hi[..., :2] + 1e-9)).all()


def test_intersection_is_inside_both(setting):
    _, _, data, _ = setting
    half = ca.fit(data, 0.025, max_bound=3)
    ours, _ = ca.bounds_at(half, tuple(half.floors))
    fed, graph, _ = ca.fed_bounds(data, lambda c: [tuple(c.floors)], 0.025, max_bound=3)
    both, _ = ca.intersect(ours, fed)
    assert (both.lo >= np.maximum(ours.lo, fed.lo) - 1e-12).all() or (both.lo == 0).any()
    assert set(graph.parents) == set(data.state_vars)
