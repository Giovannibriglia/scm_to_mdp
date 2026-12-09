"""Planning within a memory budget (optional; off by default).

The default path writes the intervals of the whole (state, action) grid (a FactorBounds) and plans on every
state. When that does not fit, scm_learning/hull_intervals.learn(..., memory_budget_bytes=B) returns a
LazyBounds and `solve` here plans within B bytes:

1. state variables that cannot reach the reward are dropped (only the all-inputs interval widens);
2. if the planner still does not fit, the intervals are no longer intersected with those of weaker bounds;
3. then state variables are dropped one at a time, farthest from the reward first. A dropped variable's
   values are merged: every kept factor takes the HULL of its intervals over them and the reward its block
   minimum (Mathiesen thesis Def. 9.3, Props. 9.2-9.3; Badings thesis Thm 5.23). This is post-processing of
   valid intervals, so the guarantee is kept and only gets looser.

Memory is the worst case from the declared domains alone, before the data (mathiesen_claude and
schnitzer_claude, 2026-12-05). Planning: value arrays over the kept state space, the reward leaves, the
per-set interval tables, and the working memory of a chunk of states (chunk x |S| numbers for the
recursive bound).
"""

import math
from dataclasses import dataclass, field

import numpy as np

from scm_to_mdp.core import Solution
from scm_to_mdp.discovery.pair_rule import block_summary
from scm_to_mdp.solving.recursive_robust_vi import RewardModel, reduce_reward, robust_vi

FLOAT = 8


def available_bytes(share: float = 0.8) -> int:
    """The memory the process can use: a share of the RAM available now."""
    import psutil

    return int(psutil.virtual_memory().available * share)


def discovery_bytes(n: int, n_inputs: int, n_state: int) -> int:
    """Fixed part of discovery: data, the per-input numberings and about a dozen arrays of length n."""
    return int(n * (n_inputs + n_state) * FLOAT + n_inputs * n * FLOAT + 12 * n * FLOAT)


def planning_bytes(
    state_cards: list[int], n_actions: int, table_bytes: int, chunk: int, cache_intervals: bool
) -> int:
    """Worst case of the planner for the given (kept) state variables."""
    S = math.prod(state_cards) if state_cards else 1
    per_row = 2 * sum(state_cards) * FLOAT
    values = 6 * S * FLOAT  # V, V_new, policy, W and the two reward leaves
    rows = (S if cache_intervals else min(chunk, S)) * n_actions
    work = min(chunk, S) * S * FLOAT * 6  # the broadcast W and the sort buffers of one action
    return int(values + rows * (per_row + FLOAT) + work + table_bytes)


def plan_chunk(
    state_cards: list[int], n_actions: int, table_bytes: int, budget: int
) -> tuple[int, bool] | None:
    """(chunk, cache the intervals?) that fit the budget, largest first; None if even one state does not."""
    S = math.prod(state_cards) if state_cards else 1
    for cache in (True, False):
        chunk = 1 << max(0, int(math.log2(max(S, 1))))
        while chunk >= 1:
            if planning_bytes(state_cards, n_actions, table_bytes, chunk, cache) <= budget:
                return chunk, cache
            chunk //= 2
    return None


def ancestors(scope, parents: dict) -> set:
    """State variables from which the scope can be reached in the graph parents[i] (state inputs only)."""
    seen, stack = set(scope), list(scope)
    while stack:
        for p in parents.get(stack.pop(), ()):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def drop_order(scope, parents: dict, kept, cards) -> list[int]:
    """The order in which to drop more state variables: farthest from the reward scope first (by the number
    of edges in the possible graph), larger domains first among equals; the scope itself last."""
    distance, frontier, d = {z: 0 for z in scope}, list(scope), 0
    while frontier:
        d += 1
        nxt = []
        for z in frontier:
            for p in parents.get(z, ()):
                if p not in distance:
                    distance[p] = d
                    nxt.append(p)
        frontier = nxt
    return sorted(kept, key=lambda z: (-distance.get(z, np.inf) if z in distance else -1e9, -cards[z]))


# ---- planning on the kept state variables --------------------------------------------------------
def _plan(
    model,
    reward: RewardModel,
    cards,
    n_state,
    discount,
    tolerance,
    chunk,
    cache,
    optimistic,
    start=(None, None),
):
    kept = list(model.kept_state)
    kcards = [cards[z] for z in kept]
    S, A = math.prod(kcards) if kcards else 1, len(reward.actions)
    D = len(cards)
    scope_pos = [kept.index(z) for z in reward.scope if z in set(kept)]

    def decode(states):
        return (
            np.stack(np.unravel_index(states, kcards), axis=1)
            if kcards
            else np.zeros((len(states), 0), np.int64)
        )

    def on_scope(table, states_values):  # index a table over keep_scope by the kept-state values
        return (
            table[tuple(states_values[:, p] for p in scope_pos)]
            if scope_pos
            else np.broadcast_to(table, (len(states_values),) + table.shape)
        )

    all_values = decode(np.arange(S))
    empty, counted = [0] * len(kept), set()

    def intervals_of(states):
        sv = decode(states)
        rows = np.zeros((len(states), D), np.int64)
        rows[:, kept] = sv
        per_action, bad_here = [], [0] * len(kept)
        for a in range(A):
            rows[:, n_state:] = reward.actions[a]
            factors, bad = model.at(rows)
            bad_here = [x + y for x, y in zip(bad_here, bad, strict=True)]
            per_action.append(factors)
        if int(states[0]) not in counted:  # count each chunk once, even when recomputed every sweep
            counted.add(int(states[0]))
            empty[:] = [x + y for x, y in zip(empty, bad_here, strict=True)]
        return per_action

    def run(maximise: bool):
        _, R, r0, r1 = reduce_reward(reward, kept, optimistic=maximise)
        leaf0, leaf1 = on_scope(r0, all_values).reshape(S), on_scope(r1, all_values).reshape(S)
        combine = np.maximum if maximise else np.minimum

        def reward_of(states):
            return on_scope(R, decode(states)).reshape(len(states), A)

        def leaf(V):
            return combine(leaf0 + discount * V, leaf1)

        return robust_vi(
            S,
            A,
            kcards,
            intervals_of,
            reward_of,
            leaf,
            discount,
            tolerance,
            chunk,
            maximise=maximise,
            cache_intervals=cache,
            start=start[1] if maximise else start[0],
        )

    low = run(False)
    return low, run(True) if optimistic else None, list(empty)


@dataclass
class CoarsePlan:
    """The plan of one vector of bounds within the budget. kept_state: the state variables kept; lower,
    policy: per abstract state (a value of the kept variables, C order); notes: what was dropped and why."""

    kappa: tuple
    kept_state: tuple
    lower: np.ndarray
    policy: np.ndarray
    upper: np.ndarray | None = None  # optimistic value on the same model (shows the looseness)
    iterations: int = 0
    empty_intervals: dict = field(default_factory=dict)  # variable -> rows with an empty interval
    notes: list = field(default_factory=list)

    def abstract_state(self, state_values: np.ndarray, state_cards: list[int]) -> np.ndarray:
        """The abstract state (row of `lower`, `policy`) of concrete states [m, n_state]."""
        kept = list(self.kept_state)
        if not kept:
            return np.zeros(len(state_values), np.int64)
        return np.ravel_multi_index(tuple(state_values[:, j] for j in kept), [state_cards[j] for j in kept])


def plan(lazy, gamma: float, tolerance: float = 1e-4, optimistic: bool = False) -> CoarsePlan:
    """Plan the vector of bounds of `lazy` (hull_intervals.LazyBounds) within its budget (module docstring).
    Rows with an empty interval refute the vector on the event: they are reported in empty_intervals."""
    intervals, kappa = lazy.intervals, tuple(lazy.kappa)
    structure, bank = intervals.structure, intervals.bank
    data, T = structure.data, structure.transitions
    cards, n_state, D = list(T.cards), T.n_state, len(T.cards)
    r = lazy.reward
    reward = RewardModel.from_tables(r.R, r.r_next, r.terminal, data.state_cards, data.actions)
    fixed = discovery_bytes(len(T.inputs), D, n_state)
    if fixed > lazy.memory_budget_bytes:
        raise MemoryError(
            f"the data alone need about {fixed / 1e9:.2f} GB; the budget is"
            f" {lazy.memory_budget_bytes / 1e9:.2f} GB"
        )
    room = lazy.memory_budget_bytes - fixed
    notes = []
    model = bank.model(kappa)
    parents = {
        i: tuple(
            z
            for z in (range(D) if k is None else block_summary(s.blocks[k], k, D)["union"])
            if z < n_state
        )
        for i, (s, k) in enumerate(zip(structure.structures, kappa, strict=True))
    }
    kept = sorted(ancestors(set(reward.scope), parents))
    if len(kept) < n_state:
        notes.append(
            f"dropped {n_state - len(kept)} state variables that cannot reach the reward (only the"
            " all-inputs interval widens)"
        )
    order = drop_order(reward.scope, parents, kept, cards)
    nested = True
    while True:
        coarse = model.coarsen(kept)
        fit = plan_chunk([cards[z] for z in kept], len(reward.actions), coarse.nbytes, room)
        if fit is not None or not kept:
            break
        if nested:  # cheaper than dropping a state variable: intersect fewer (still valid) tables
            nested, model = False, bank.model(kappa, nested=False)
            notes.append("memory budget: intervals not intersected with weaker bounds")
            continue
        z = order.pop(0)
        kept.remove(z)
        notes.append(f"memory budget: dropped state variable {z} (hull of the intervals)")
    if fit is None:
        notes.append("memory budget: even the model with no state variable does not fit; run anyway")
    chunk, cache_rows = fit if fit is not None else (1, False)
    low, high, empty = _plan(
        coarse, reward, cards, n_state, gamma, tolerance, chunk, cache_rows, optimistic
    )
    return CoarsePlan(
        kappa,
        tuple(kept),
        low["bound"],
        low["policy"],
        high["bound"] if high else None,
        low["iterations"],
        {z: e for z, e in zip(kept, empty, strict=True) if e},
        notes,
    )


def solve(lazy, gamma: float, tolerance: float = 1e-6) -> Solution:
    """The plan within the budget as a Solution over every state of the data's grid: a state gets the
    value and the action of its abstract state. A vector refuted by empty intervals is an error."""
    out = plan(lazy, gamma, tolerance)
    if out.empty_intervals:
        raise ValueError(
            f"empty intervals for the variables {sorted(out.empty_intervals)}: on the event, the vector of"
            f" bounds {out.kappa} is refuted"
        )
    data = lazy.intervals.structure.data
    row = out.abstract_state(data.B, data.state_cards)
    return Solution(out.lower[row], out.policy[row], iterations=out.iterations)
