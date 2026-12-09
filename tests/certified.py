"""Shared set-up of the tests of the certified learner (Pay as You Assume)."""

import numpy as np

from scm_to_mdp.discovery.certified_parents import to_transitions
from scm_to_mdp.envs import SysAdmin


def sysadmin(machines, n, seed):
    """(env, truth, data, transitions, true parents per state variable as input indices)."""
    env = SysAdmin(machines, 0)
    truth = env.ground_truth()
    env.rng = np.random.default_rng(seed)
    data = truth.learner_spec.read(env.sample(n // 20, 20, "random"))
    parents = [{data.inputs.index(x) for x in truth.true_parents[v]} for v in data.state_vars]
    return env, truth, data, to_transitions(data), parents
