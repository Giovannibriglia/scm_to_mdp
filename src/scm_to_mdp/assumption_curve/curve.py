"""The entry point: structure, intervals and a guaranteed value for every assumed bound k, on one event."""

import math
import time
from dataclasses import dataclass, field

import numpy as np

from scm_to_mdp.assumption_curve import budget as bud
from scm_to_mdp.assumption_curve.discovery import TargetStructure, Transitions, block_summary, learn_structure
from scm_to_mdp.assumption_curve.extensions import Extensions
from scm_to_mdp.assumption_curve.intervals import FactorBank, FactorModel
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
    """The guarantee for one vector of bounds: bounds[i] = k_i (None: no assumption on variable i). If every
    state variable i has at most k_i parents, `policy` has value at least `lower` in every state (on the event
    of probability >= 1 - delta). Offered (valid) only if the data refute no k_i: "valid" means NOT REFUTED,
    not true. The tightest vector uses the lower bounds L_i themselves, the assumption most likely to be
    false."""

    bounds: tuple
    valid: bool
    role: str = ""
    kept_state: tuple = ()
    lower: np.ndarray | None = None  # per abstract state: a lower bound on the value of `policy`
    upper: np.ndarray | None = None  # optimistic value on the same model (shows the looseness)
    policy: np.ndarray | None = None  # per abstract state: an action index
    iterations: int = 0
    empty_intervals: dict = field(default_factory=dict)  # variable -> rows with an empty interval
    seconds: float = 0.0
    notes: list = field(default_factory=list)

    @property
    def bound(self):
        """The common bound if every variable has the same one (None: no assumption), else "mixed"."""
        values = set(self.bounds)
        return next(iter(values)) if len(values) == 1 else "mixed"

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


def _weaker_or_equal(a, b) -> bool:
    """Is the assumption "k_i = b_i" implied by "k_i = a_i"? (None, no assumption, is the weakest.)"""
    return b is None or (a is not None and a <= b)


@dataclass
class CurveResult:
    """Lower bounds and labels per variable, and the guarantees computed so far, all on one event.
    `value_at(kappa)` computes any other vector of bounds; `guaranteed_for(kappa)` returns the best computed
    guarantee that holds under kappa (from a vector whose assumption kappa implies), naming its policy."""

    structures: list[TargetStructure]
    max_bound: int
    points: list[ValuePoint]
    floors: list  # per variable: the smallest bound not refuted (None: more than max_bound parents)
    memory_budget_bytes: int
    seconds: float
    _planner: object = None

    @property
    def lower_bounds(self) -> list:
        return [s.lower_bound for s in self.structures]

    def value_at(self, kappa, role: str = "requested") -> ValuePoint:
        point = self._planner.plan(tuple(kappa), role)
        if point not in self.points:
            self.points.append(point)
        return point

    def guaranteed_for(self, kappa) -> ValuePoint | None:
        """The computed, offered point with the largest mean guarantee among those whose assumption is implied
        by kappa (every k'_i >= k_i). Its value is a guarantee for ITS policy under kappa; None if none."""
        kappa = tuple(kappa)
        found = [
            p
            for p in self.points
            if p.valid
            and self._planner.refuted(p.bounds) is None  # refutations found after the point was computed
            and all(_weaker_or_equal(a, b) for a, b in zip(kappa, p.bounds, strict=True))
        ]
        return max(found, key=lambda p: p.mean_lower, default=None)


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
    model: FactorModel,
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
            start=start[1] if maximise else start[0],
        )

    low = run(False)
    return low, run(True) if optimistic else None, list(empty)


class _Planner:
    """Plans vectors of bounds on demand, with a cache and warm starts."""

    def __init__(
        self, data, reward, structures, bank, floors, max_bound, discount, tolerance, optimistic, room
    ):
        self.data, self.reward, self.structures, self.bank = data, reward, structures, bank
        self.floors, self.max_bound = floors, max_bound
        self.discount, self.tolerance, self.optimistic, self.room = discount, tolerance, optimistic, room
        self.cache, self.warm = {}, {}

    def _nearest(self, kappa, kept) -> tuple:
        """Warm starts from the computed vector closest to kappa (same kept states): any start keeps the
        bound valid; a close one saves iterations."""
        far = self.max_bound + 2

        def distance(other):
            return sum(
                abs((far if a is None else a) - (far if b is None else b))
                for a, b in zip(kappa, other, strict=True)
            )

        candidates = self.warm.get(kept, [])
        if not candidates:
            return None, None
        _, low, high = min(candidates, key=lambda c: distance(c[0]))
        return low, high

    def _withdraw_refuted(self):
        """After a floor rises, points computed earlier whose bounds are now refuted are withdrawn."""
        for point in self.cache.values():
            reason = self.refuted(point.bounds)
            if point.valid and reason is not None:
                point.valid = False
                point.notes.append(f"withdrawn later: {reason}")

    def refuted(self, kappa) -> str | None:
        for i, (k, f) in enumerate(zip(kappa, self.floors, strict=True)):
            if k is None:
                continue
            if f is None or k < f:
                return f"variable {i}: at most {k} parents is refuted by the data"
            if k > self.max_bound:
                return f"variable {i}: {k} is above the largest bound computed ({self.max_bound})"
        return None

    def plan(self, kappa: tuple, role: str) -> ValuePoint:
        if len(kappa) != self.data.n_state:
            raise ValueError(f"a vector of bounds needs one entry per state variable ({self.data.n_state})")
        if kappa in self.cache:
            return self.cache[kappa]
        t0 = time.perf_counter()
        cards, n_state, D = list(self.data.cards), self.data.n_state, len(self.data.cards)
        point = ValuePoint(kappa, True, role)
        reason = self.refuted(kappa)
        if reason is not None:
            point.valid = False
            point.notes.append(reason)
            self.cache[kappa] = point
            return point
        model = self.bank.model(kappa)
        parents = {
            i: tuple(
                z
                for z in (range(D) if k is None else block_summary(s.blocks[k], k, D)["union"])
                if z < n_state
            )
            for i, (s, k) in enumerate(zip(self.structures, kappa, strict=True))
        }
        kept = sorted(bud.ancestors(set(self.reward.scope), parents))
        if len(kept) < n_state:
            point.notes.append(
                f"dropped {n_state - len(kept)} state variables that cannot reach the reward (only the"
                " all-inputs interval widens)"
            )
        order = bud.drop_order(self.reward.scope, parents, kept, cards)
        nested = True
        while True:
            coarse = model.coarsen(kept)
            fit = bud.plan_chunk([cards[z] for z in kept], len(self.reward.actions), coarse.nbytes, self.room)
            if fit is not None or not kept:
                break
            if nested:  # cheaper than dropping a state variable: intersect fewer (still valid) tables
                nested, model = False, self.bank.model(kappa, nested=False)
                point.notes.append("memory budget: intervals not intersected with weaker bounds")
                continue
            z = order.pop(0)
            kept.remove(z)
            point.notes.append(f"memory budget: dropped state variable {z} (hull of the intervals)")
        if fit is None:
            point.notes.append(
                "memory budget: even the model with no state variable does not fit; run anyway"
            )
        chunk, cache_rows = fit if fit is not None else (1, False)
        start = self._nearest(kappa, tuple(kept))
        low, high, empty = _plan(
            coarse,
            self.reward,
            cards,
            n_state,
            self.discount,
            self.tolerance,
            chunk,
            cache_rows,
            self.optimistic,
            start,
        )
        point.kept_state, point.iterations = tuple(kept), low["iterations"]
        point.empty_intervals = {z: e for z, e in zip(kept, empty, strict=True) if e}
        if point.empty_intervals:  # on the event impossible under kappa: these bounds are refuted
            point.valid = False
            for z in point.empty_intervals:
                if kappa[z] is not None:
                    raised = kappa[z] + 1
                    self.floors[z] = None if raised > self.max_bound else max(self.floors[z], raised)
                    point.notes.append(
                        f"variable {z}: at most {kappa[z]} parents is refuted (empty intervals)"
                    )
                    self._withdraw_refuted()
                else:
                    point.notes.append(f"variable {z}: empty intervals with no assumption: the event failed")
        else:
            point.lower, point.policy = low["bound"], low["policy"]
            point.upper = high["bound"] if high else None
            self.warm.setdefault(tuple(kept), []).append((kappa, low["V"], high["V"] if high else None))
        point.seconds = time.perf_counter() - t0
        self.cache[kappa] = point
        return point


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
    max_plans: int | None = None,
    extensions: Extensions | None = None,
) -> CurveResult:
    """Lower bounds on the number of parents of every state variable, edge labels, and robust policies with
    lower bounds on their values for vectors of assumed bounds (k_1, ..., k_n), each valid if every variable
    i has at most k_i parents. Everything holds together with probability >= 1 - delta, at any number of
    transitions, so the vector may be chosen after seeing the results; `value_at` computes any other vector.
    Computed by default (algorithm_claude, 2026-12-05): the tightest vector the data allow, no assumption
    anywhere, the global curve (one k with per-variable floors), each variable alone without assumption, and
    the intermediate bounds of the variables whose assumption matters (up to max_plans plans).
    memory_budget_bytes None: a share of the available RAM; when the planner does not fit, state variables
    are dropped (hull of the intervals, block minimum of the reward): valid, only looser."""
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
    max_plans = 4 * n_state + 12 if max_plans is None else max_plans
    memo = max(1e6, 0.2 * (total - fixed))  # capped stores: full stores only lower power
    if extensions is None or not extensions.tight_intervals:  # the reference path, untouched
        structures, level, cache = learn_structure(data, max_bound, delta, memo_bytes=memo, pair_bytes=memo)
        bank = FactorBank(data, structures, level, cache, most_sets)
    else:
        first, _ = extensions.split(delta, D)
        structures, level, cache = learn_structure(data, max_bound, first, memo_bytes=memo, pair_bytes=memo)
        bank = FactorBank(
            data, structures, level, cache, most_sets, tight_level=extensions.tight_level(data, delta)
        )
    floors = [s.lower_bound for s in structures]
    planner = _Planner(
        data, reward, structures, bank, floors, max_bound, discount, tolerance, optimistic, total - fixed
    )
    result = CurveResult(structures, max_bound, [], floors, total, 0.0, planner)

    def tightest():
        return tuple(f for f in floors)  # None where more than max_bound parents: no assumption there

    # 1. the tightest vector (refuting a bound by empty intervals raises that floor; retry)
    for _ in range(n_state * (max_bound + 1) + 1):
        best = result.value_at(tightest(), "tightest")
        if best.valid or not best.empty_intervals:
            break
    # 2. no assumption anywhere
    result.value_at((None,) * n_state, "no assumption")
    # 3. the global curve: one k, with per-variable floors
    known = [f for f in floors if f is not None]
    for k in range(min(known, default=max_bound), max_bound + 1):
        kappa = tuple(None if f is None else max(f, k) for f in floors)
        result.value_at(kappa, f"global k = {k}")
    # 4. each variable alone without assumption, from the tightest vector
    base = tightest()
    drops = {}
    for i in range(n_state):
        if base[i] is None or len(result.points) >= max_plans:
            continue
        relaxed = result.value_at(base[:i] + (None,) + base[i + 1 :], f"variable {i} without assumption")
        here = result.value_at(base, "tightest")
        if relaxed.valid and here.valid:
            drops[i] = here.mean_lower - relaxed.mean_lower
    # 5. intermediate bounds of the variables whose assumption matters most
    threshold = 10 * tolerance / (1 - discount)
    base = tightest()  # floors may have risen in steps 3-4
    for i in sorted(drops, key=lambda j: -drops[j]):
        if drops[i] <= threshold:
            break
        if base[i] is None:
            continue
        for k in range(base[i] + 1, max_bound + 1):
            if len(result.points) >= max_plans:
                break
            result.value_at(base[:i] + (k,) + base[i + 1 :], f"variable {i} at most {k} parents")
    result.seconds = time.perf_counter() - start
    return result
