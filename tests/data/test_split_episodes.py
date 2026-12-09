import numpy as np

from scm_to_mdp.data import split_episodes
from scm_to_mdp.envs import SysAdmin


def test_split_is_by_time_and_keeps_episodes_whole():
    env = SysAdmin(3, 0)
    truth = env.ground_truth()
    env.rng = np.random.default_rng(0)
    data = truth.learner_spec.read(env.sample(300, 20, "random"))
    a, b = split_episodes(data, 0.4)
    ea, eb = set(a.df.index.get_level_values(0)), set(b.df.index.get_level_values(0))
    assert not ea & eb and len(a.df) + len(b.df) == len(data.df)
    assert max(ea) < min(eb)  # part A is the first episodes
    assert np.array_equal(a.B, data.B) and np.array_equal(b.actions, data.actions)
