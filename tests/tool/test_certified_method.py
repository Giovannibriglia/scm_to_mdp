"""The certified learner (Pay as You Assume) as a method of the pipeline (tool/methods.py)."""

import numpy as np
import pytest

from scm_to_mdp.envs import SysAdmin
from scm_to_mdp.solving import value_iteration
from scm_to_mdp.tool import methods as mt
from scm_to_mdp.tool.methods import Method


@pytest.fixture(scope="module")
def setting():
    env = SysAdmin(3, 0)
    truth = env.ground_truth()
    env.rng = np.random.default_rng(0)
    data = truth.learner_spec.read(env.sample(300, 20, "random"))
    return env, truth, data, env.P[:, truth.actions_of(data)]


def test_the_method_is_ours_and_carries_a_guarantee():
    m = Method("certified", "recursive_robust_vi")
    assert m.role == "ours" and m.guarantee and "certified" not in mt.BASELINES
    assert not Method("certified", "best_mdp_vi").guarantee


def test_wrong_choices_are_refused():
    with pytest.raises(ValueError):
        Method("certified", "recursive_robust_vi", discovery="bic")
    with pytest.raises(ValueError):
        Method("certified", "recursive_robust_vi", learning_options={"unknown": 1})
    with pytest.raises(ValueError):
        Method("certified", "box_robust_vi", learning_options={"memory_budget_bytes": 10**9})
    with pytest.raises(ValueError):
        Method("causal", "recursive_robust_vi", discovery="bic", selection="bic_best")


@pytest.mark.parametrize("solver", ["recursive_robust_vi", "box_robust_vi", "mccormick_robust_vi"])
def test_learn_and_solve_give_a_sound_lower_bound(setting, solver):
    _, _, data, P = setting
    method = Method("certified", solver, discovery_options={"max_bound": 3}, learning_options={"kappa": 3})
    result = mt.solve(mt.learn(data, method), data, 0.9)
    assert result.ok and result.info["kappa"] == "3-3-3"
    assert set(result.graph.parents) == set(data.state_vars)
    true = value_iteration.policy_value(P, data.reward, result.solution.pi, 0.9)
    assert (result.solution.V <= true + 1e-5).all()


def test_one_discovery_serves_every_vector_of_bounds(setting):
    _, _, data, P = setting
    shared, values = {}, {}
    for kappa in (3, "default", "none"):
        method = Method(
            "certified", "recursive_robust_vi", discovery_options={"max_bound": 3},
            learning_options={"kappa": kappa},
        )  # fmt: skip
        result = mt.solve(mt.learn(data, method, shared=shared), data, 0.9)
        assert result.ok
        values[kappa] = result.solution.V
    assert len([k for k in shared if k[0] == "certified_parents"]) == 1
    assert (values["none"] <= values[3] + 1e-4).all()  # no assumption: a wider set, a lower promise


def test_a_memory_budget_goes_through_the_registry(setting):
    _, _, data, P = setting
    method = Method(
        "certified", "recursive_robust_vi", discovery_options={"max_bound": 3},
        learning_options={"kappa": "none", "memory_budget_bytes": 10**9},
    )  # fmt: skip
    result = mt.solve(mt.learn(data, method), data, 0.9)
    assert result.ok and result.info["memory_budget_bytes"] == 10**9
    true = value_iteration.policy_value(P, data.reward, result.solution.pi, 0.9)
    assert (result.solution.V <= true + 1e-5).all()
