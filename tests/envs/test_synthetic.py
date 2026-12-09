"""The synthetic factored MDPs (envs/synthetic.py): the model is a product of the declared tables."""

import numpy as np
import pytest

from scm_to_mdp.envs.synthetic import TableFMDP

FAMILIES = [
    lambda: TableFMDP.random(seed=0),
    lambda: TableFMDP.random(n=5, max_parents=3, seed=3),
    lambda: TableFMDP.distractors(0),
    lambda: TableFMDP.distractors(2),
    TableFMDP.hard,
]


@pytest.mark.parametrize("make", FAMILIES)
def test_the_model_is_a_distribution_and_every_declared_parent_matters(make):
    env = make()
    assert np.allclose(env.P.sum(-1), 1)
    S, A = len(env.B), env.n_actions
    states, actions = np.repeat(env.B, A, axis=0), np.tile(np.arange(A), S)
    q = env.next_distributions(states, actions)[:, :, 1]
    inputs = np.column_stack([states, actions])
    for i, parents in enumerate(env.parents):
        for j in range(inputs.shape[1]):
            others = np.delete(inputs, j, axis=1)
            _, group = np.unique(others, axis=0, return_inverse=True)
            spread = np.zeros(group.max() + 1)
            np.maximum.at(spread, np.ravel(group), q[:, i])
            low = np.ones(group.max() + 1)
            np.minimum.at(low, np.ravel(group), q[:, i])
            matters = bool((spread - low > 1e-12).any())
            assert matters == (j in parents), (i, j)


def test_the_families_have_the_structure_they_describe():
    hard = TableFMDP.hard()
    assert hard.true_parents()["x0"] == ("x1", "x2") and hard.true_parents()["x3"] == ("x2",)
    q = hard.next_distributions(hard.B, np.zeros(len(hard.B), np.int64))[:, 0, 1]
    for parent in (1, 2):  # the XOR: averaged over the other parent, neither moves x0
        assert np.isclose(q[hard.B[:, parent] == 0].mean(), q[hard.B[:, parent] == 1].mean())
    wide = TableFMDP.distractors(4)
    assert len(wide.state_vars) == 9 and all(len(wide.true_parents()[f"x{j}"]) == 1 for j in range(5, 9))
    assert all(len(wide.true_parents()[f"x{j}"]) == 3 for j in range(5))
    degrees = [len(p) for p in TableFMDP.random(seed=0).parents]
    assert min(degrees) >= 1 and max(degrees) <= 4


def test_sampling_follows_the_tables():
    env = TableFMDP.distractors(0)
    df = env.sample(400, 25, "random")
    up = df[(df["x0"] == 1) & (df["x4"] == 1) & (df["a"] == 0)]["x0'"].mean()
    assert abs(up - 0.9) < 0.05
