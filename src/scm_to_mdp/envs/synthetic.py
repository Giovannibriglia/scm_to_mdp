"""Synthetic factored MDPs with a chosen structure, for the experiments on structure learning (ours).

Every state variable is 0/1 and there is one action variable `a` with n_actions values. The next value of
variable i is 1 with a probability read from a table over the values of its parents (state variables and
possibly the action). Nothing is hidden and the next values are independent given (state, action), so the
true 2-slice graph is exactly the list of parents. The reward is the number of "goal" variables that are 1,
at every step; episodes start in a uniform state and never end.

Three families (the classmethods), each built from a seed:

    random(n, max_parents)   in-degrees drawn uniformly from 1..max_parents, parents at random, tables
                             uniform in [0.1, 0.9] (after Hallak, Schnitzler, Mann & Mannor, ICML 2015,
                             random FMDPs). Every variable keeps itself or the action among its parents
                             with probability 1/2 each, so that actions matter.
    distractors(k)           5 relevant variables in a ring, each with parents (itself, its left neighbour,
                             the action), plus k irrelevant variables that only follow themselves: the
                             number of inputs grows, the task does not.
    hard()                   six variables with the cases that the literature calls hard:
                               x0  a noisy XOR of x1 and x2: neither parent shows alone
                               x1, x2  follow themselves and the action
                               x3  copies x2 (a non-parent of x4 that moves with its parent x2)
                               x4  follows x2 and the action
                               x5  a weak parent: x0 moves its probability by 0.05 only
"""

import numpy as np

from scm_to_mdp.core import Reward
from scm_to_mdp.envs.base import Env


class TableFMDP(Env):
    """parents[i]: indices into the inputs (state variables 0..n-1, then the action = n), sorted.
    tables[i]: P(x_i' = 1) for every configuration of those parents, in mixed radix (first parent most
    significant). goals: the state variables counted by the reward."""

    def __init__(self, parents: list, tables: list, goals: list, n_actions: int, seed: int = 0):
        self.n = len(parents)
        self.parents = [tuple(sorted(p)) for p in parents]
        self.tables = [np.asarray(t, float) for t in tables]
        self.goals, self.n_actions = list(goals), n_actions
        self.rng = np.random.default_rng(seed)
        self.state_vars = [f"x{i}" for i in range(self.n)]
        self.action_vars = ["a"]
        self.cards = dict.fromkeys(self.state_vars, 2) | {"a": n_actions}
        self.policies = {"random": lambda states, rng: rng.integers(0, n_actions, len(states))}
        sizes = [2] * self.n + [n_actions]
        for p, t in zip(self.parents, self.tables, strict=True):
            if len(t) != int(np.prod([sizes[j] for j in p])):
                raise ValueError("a table must have one entry per configuration of its parents")
        self.build_model()

    def next_distributions(self, states, actions):
        inputs = np.column_stack([states, actions])
        sizes = [2] * self.n + [self.n_actions]
        q = np.zeros((len(states), self.n))
        for i, (p, t) in enumerate(zip(self.parents, self.tables, strict=True)):
            cell = np.zeros(len(states), np.int64)
            for j in p:
                cell = cell * sizes[j] + inputs[:, j]
            q[:, i] = t[cell]
        return np.stack([1 - q, q], axis=-1)

    def action_columns(self, actions):
        return np.asarray(actions)[:, None]

    def reward(self, B, actions):
        value = B[:, self.goals].sum(1).astype(float)
        return Reward.immediate(np.repeat(value[:, None], len(actions), axis=1))

    def start_distribution(self):
        return np.full(len(self.B), 1 / len(self.B))

    def true_parents(self):
        inputs = self.state_vars + self.action_vars
        return {v: tuple(inputs[j] for j in p) for v, p in zip(self.state_vars, self.parents, strict=True)}

    # ---- the three families ---------------------------------------------------------------------
    @classmethod
    def random(cls, n: int = 9, max_parents: int = 4, n_actions: int = 3, seed: int = 0) -> "TableFMDP":
        rng = np.random.default_rng(seed)
        parents, tables = [], []
        for i in range(n):
            size = int(rng.integers(1, max_parents + 1))
            forced = [j for j in (i, n) if rng.random() < 0.5][:size]
            rest = [j for j in range(n + 1) if j not in forced]
            chosen = sorted(forced + [int(j) for j in rng.choice(rest, size - len(forced), replace=False)])
            cells = int(np.prod([n_actions if j == n else 2 for j in chosen]))
            parents.append(chosen)
            tables.append(rng.uniform(0.1, 0.9, cells))
        return cls(parents, tables, list(range(n)), n_actions, seed)

    @classmethod
    def distractors(cls, k: int = 0, relevant: int = 5, seed: int = 0) -> "TableFMDP":
        n, n_actions = relevant + k, relevant + 1
        parents, tables = [], []
        for i in range(relevant):  # (left neighbour, itself, action): the action a = i + 1 repairs x_i
            left = (i - 1) % relevant
            order = sorted([left, i])
            table = np.zeros((2, 2, n_actions))
            for u in range(2):
                for v in range(2):
                    mine, other = (v, u) if order == [left, i] else (u, v)
                    table[u, v, :] = 0.05 if mine == 0 else (0.9 if other == 1 else 0.6)
                    table[u, v, i + 1] = 0.95
            parents.append([*order, n])
            tables.append(table.ravel())
        for j in range(relevant, n):  # irrelevant: a slow coin that follows itself
            parents.append([j])
            tables.append([0.3, 0.7])
        return cls(parents, tables, list(range(relevant)), n_actions, seed)

    @classmethod
    def hard(cls, seed: int = 0) -> "TableFMDP":
        n, A = 6, 3  # actions: 0 nothing, 1 pushes x1 up, 2 pushes x2 up
        xor = [0.1, 0.9, 0.9, 0.1]  # parents (x1, x2)
        x1 = np.array([[0.2, 0.9, 0.2], [0.8, 0.95, 0.8]]).ravel()  # parents (x1, a)
        x2 = np.array([[0.2, 0.2, 0.9], [0.8, 0.8, 0.95]]).ravel()  # parents (x2, a)
        x3 = [0.05, 0.95]  # parent x2: x3 moves with x2
        x4 = np.array([[0.2, 0.3, 0.1], [0.7, 0.8, 0.6]]).ravel()  # parents (x2, a)
        x5 = np.array([[0.2, 0.7], [0.25, 0.75]]).ravel()  # parents (x0, x5): x0 adds 0.05
        parents = [[1, 2], [1, n], [2, n], [2], [2, n], [0, 5]]
        return cls(parents, [xor, x1, x2, x3, x4, x5], [0, 4, 5], A, seed)
