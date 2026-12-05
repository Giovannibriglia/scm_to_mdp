"""The entry point: structure, intervals and a guaranteed value for every assumed bound k, on one event."""

import math
import time
from dataclasses import dataclass, field

import numpy as np

from scm_to_mdp.assumption_curve import budget as bud
from scm_to_mdp.assumption_curve.discovery import TargetStructure, Transitions, block_summary, learn_structure
from scm_to_mdp.assumption_curve.intervals import FactorModel
from scm_to_mdp.assumption_curve.planner import robust_vi


@dataclass(frozen=True)
class RewardModel:
    """The reward as tables over its scope (the state variables it and the terminal flag depend on):
    action_reward [cards of scope..., A], arrival_reward and terminal [cards of scope...]; actions [A, number
    of action inputs], the values of the action inputs of every action."""

    scope: tuple
    action_reward: np.ndarray
    arrival_reward: np.ndarray
    terminal: np.ndarray
    actions: np.ndarray

    @classmethod
    def from_tables(cls, R, r_next, terminal, state_cards, actions) -> "RewardModel":
        """From full tables R [S, A], r_next [S], terminal [S] (states in C order): the smallest scope."""
        n, A = len(state_cards), R.shape[1]
        R, r_next, terminal = (
            R.reshape(*state_cards, A),
            r_next.reshape(state_cards),
            terminal.reshape(state_cards),
        )
        scope = tuple(
            j
            for j in range(n)
            if any(
                not np.array_equal(t, np.take(t, [0], axis=j).repeat(state_cards[j], axis=j))
                for t in (R, r_next, terminal.astype(float))
            )
        )
        drop = tuple(j for j in range(n) if j not in scope)

        def take(t):
            return t[tuple(0 if j in drop else slice(None) for j in range(n))]

        return cls(
            scope, take(R), take(r_next), take(terminal).astype(bool), np.asarray(actions).reshape(A, -1)
        )


@dataclass
class ValuePoint:
    """The guarantee at one bound k (None: no assumption). Valid only if no variable is known to have more
    than k parents (k >= every lower bound)."""

    bound: int | None
    valid: bool
    kept_state: tuple = ()
    lower: np.ndarray | None = None  # per abstract state: a lower bound on the value of `policy`
    upper: np.ndarray | None = None  # optimistic value on the same model (shows the looseness)
    policy: np.ndarray | None = None  # per abstract state: an action index
    iterations: int = 0
    empty_intervals: int = 0
    seconds: float = 0.0
    notes: list = field(default_factory=list)

    @property
    def mean_lower(self) -> float:
        return float(self.lower.mean()) if self.lower is not None else float("nan")

    def abstract_state(self, state_values: np.ndarray, state_cards: list[int]) -> np.ndarray:
        """The abstract state (row of `lower`, `policy`) of concrete states, given by their values
        [m, n_state]."""
        kept = list(self.kept_state)
        if not kept:
            return np.zeros(len(state_values), np.int64)
        return np.ravel_multi_index(tuple(state_values[:, j] for j in kept), [state_cards[j] for j in kept])


@dataclass
class CurveResult:
    structures: list[TargetStructure]
    max_bound: int
    points: list[ValuePoint]
    memory_budget_bytes: int
    seconds: float

    @property
    def lower_bounds(self) -> list:
        return [s.lower_bound for s in self.structures]


def _possible_parents(structures, k, n_state, D) -> dict:
    out = {}
    for i, s in enumerate(structures):
        inputs = set(range(D)) if k is None else block_summary(s.blocks[k], k, D)["union"]
        out[i] = tuple(z for z in inputs if z < n_state)
    return out


def _reduce_reward(reward: RewardModel, kept, optimistic: bool = False):
    """Block minimum (maximum if optimistic) over the dropped scope variables: R [kept scope cards..., A];
    the two leaves r0 (non-terminal arrivals) and r1 (terminal arrivals), +-inf where no member is of that
    kind. The leaf is W = min(r0 + gamma V, r1) (max for the optimistic value)."""
    axes = tuple(i for i, z in enumerate(reward.scope) if z not in set(kept))
    keep_scope = tuple(z for z in reward.scope if z in set(kept))
    reduce, none = (np.max, -np.inf) if optimistic else (np.min, np.inf)
    R = reduce(reward.action_reward, axis=axes) if axes else reward.action_reward
    r0 = np.where(reward.terminal, none, reward.arrival_reward)
    r1 = np.where(reward.terminal, reward.arrival_reward, none)
    if axes:
        r0, r1 = reduce(r0, axis=axes), reduce(r1, axis=axes)
    return keep_scope, R, r0, r1


def _plan(
    model: FactorModel, reward: RewardModel, cards, n_state, discount, tolerance, chunk, cache, optimistic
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
    empty, counted = [0], set()

    def intervals_of(states):
        sv = decode(states)
        rows = np.zeros((len(states), D), np.int64)
        rows[:, kept] = sv
        per_action, bad_here = [], 0
        for a in range(A):
            rows[:, n_state:] = reward.actions[a]
            factors, bad = model.at(rows)
            bad_here += bad
            per_action.append(factors)
        if int(states[0]) not in counted:  # count each chunk once, even when recomputed every sweep
            counted.add(int(states[0]))
            empty[0] += bad_here
        return per_action

    def run(maximise: bool):
        _, R, r0, r1 = _reduce_reward(reward, kept, optimistic=maximise)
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
        )

    low = run(False)
    return low, run(True) if optimistic else None, empty[0]


def assumption_curve(
    data: Transitions,
    reward: RewardModel,
    *,
    discount: float = 0.95,
    delta: float = 0.05,
    max_bound: int | None = None,
    memory_budget_bytes: int | None = None,
    tolerance: float = 1e-4,
    optimistic: bool = True,
    most_sets: int = 64,
) -> CurveResult:
    """Lower bounds on the number of parents, edge labels, and for every bound k = 0..max_bound (and with no
    assumption) a robust policy with a lower bound on its value that holds if every state variable has at
    most k parents. Everything holds together with probability >= 1 - delta, at any number of transitions.
    memory_budget_bytes None: a share of the available RAM. When the planner does not fit, state variables
    are dropped (hull of the intervals, block minimum of the reward): the bound stays valid, only looser."""
    start = time.perf_counter()
    cards, D, n_state = list(data.cards), len(data.cards), data.n_state
    if not 0 < discount < 1:
        raise ValueError("discount must be in (0, 1)")
    if reward.actions.shape[1] != D - n_state:
        raise ValueError("reward.actions needs one column per action input")
    if (reward.actions < 0).any() or (reward.actions >= np.asarray(cards[n_state:])).any():
        raise ValueError("an action value outside its declared domain")
    total = memory_budget_bytes if memory_budget_bytes is not None else bud.available_bytes()
    fixed = bud.discovery_bytes(len(data.inputs), D, n_state)
    if fixed > total:
        raise MemoryError(
            f"the data alone need about {fixed / 1e9:.2f} GB; the budget is {total / 1e9:.2f} GB"
        )
    max_bound = min(D - 1, 5) if max_bound is None else max_bound
    memo = max(1e6, 0.2 * (total - fixed))  # capped stores: full stores only lower power
    structures, level, cache = learn_structure(data, max_bound, delta, memo_bytes=memo, pair_bytes=memo)
    lowers = [s.lower_bound for s in structures]
    points = []
    for k in [*range(max_bound + 1), None]:
        t0 = time.perf_counter()
        valid = k is None or all(L is not None and L <= k for L in lowers)
        point = ValuePoint(k, valid)
        if valid:
            model = FactorModel.build(data, structures, k, level, cache, most_sets)
            parents = _possible_parents(structures, k, n_state, D)
            needed = bud.ancestors(set(reward.scope), parents)
            kept = sorted(needed)
            if len(kept) < n_state:
                point.notes.append(
                    f"dropped {n_state - len(kept)} state variables that cannot reach the reward (only the"
                    " all-inputs interval widens)"
                )
            order = bud.drop_order(reward.scope, parents, kept, cards)
            while True:
                coarse = model.coarsen(kept)
                fit = bud.plan_chunk(
                    [cards[z] for z in kept], len(reward.actions), coarse.nbytes, total - fixed
                )
                if fit is not None or not kept:
                    break
                z = order.pop(0)
                kept.remove(z)
                point.notes.append(f"memory budget: dropped state variable {z} (hull of the intervals)")
            chunk, cache_rows = fit if fit is not None else (1, False)
            if fit is None:
                point.notes.append(
                    "memory budget: even the model with no state variable does not fit; run anyway"
                )
            low, high, empty = _plan(
                coarse, reward, cards, n_state, discount, tolerance, chunk, cache_rows, optimistic
            )
            point.kept_state, point.iterations, point.empty_intervals = tuple(kept), low["iterations"], empty
            if empty:  # on the event an empty interval cannot happen when the bound is true: k is refuted
                point.valid = False
                point.notes.append(
                    f"{empty} empty intervals: no kernel with at most {k} parents fits the data"
                    if k is not None
                    else f"{empty} empty intervals with no assumption: the 1 - delta event failed"
                )
            else:
                point.lower, point.policy = low["bound"], low["policy"]
                point.upper = high["bound"] if high else None
        point.seconds = time.perf_counter() - t0
        points.append(point)
    return CurveResult(structures, max_bound, points, total, time.perf_counter() - start)
