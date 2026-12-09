"""Recursive robust value iteration on a factored interval MDP, nature minimising (steps S7-S8).

The inner problem min over the product of the factor intervals of E[W(s')] is bounded from below by
Mathiesen's recursive bound (thesis eq. 9.18, Lemma 9.1): the factors are eliminated last first; for every
prefix of values, nature picks the distribution of the eliminated factor inside its interval, by sorting
(O-maximisation, thesis §8.4, pp. 106-109, here minimising). Nature may thus react to the values already
summed out: a larger, rectangular set, so the result is a lower bound. Each step is monotone and shifts with
constants, so the robust operator of a fixed policy is a gamma-contraction; stopping at
||V_{t+1} - V_t|| = step and reporting V_{t+1} - gamma/(1-gamma) * step gives a lower bound on the robust
value of the greedy policy (V_{t+1} = T_pi V_t), hence on its true value when the true kernel is inside the
product (mathiesen_claude, 2026-12-05).

Rewards: Q(s, a) = R(s, a) + E[W(s')], W(s') = r_next(s') + gamma * V(s') * (1 - terminal(s')) (core.Reward).
"""

from dataclasses import dataclass

import numpy as np

from scm_to_mdp.core import FactorBounds, Solution


def _inner(w: np.ndarray, lo: np.ndarray, hi: np.ndarray, maximise: bool) -> tuple[np.ndarray, int]:
    """min (or max) of p . w over {lo <= p <= hi, sum p = 1}, along the last axis. w [m, ..., c]; lo, hi
    [m, c] (broadcast over the middle axes). An empty interval set (off the event) gives min (max) of w."""
    shape = (lo.shape[0],) + (1,) * (w.ndim - 2) + (lo.shape[1],)
    lo, hi = lo.reshape(shape), hi.reshape(shape)
    sign = -1.0 if maximise else 1.0
    if w.shape[-1] == 2:
        w0, w1 = w[..., 0], w[..., 1]
        p1 = np.where(
            sign * (w1 - w0) > 0, lo[..., 1], hi[..., 1]
        )  # nature puts as little mass as allowed on the better value
        out = w0 + (w1 - w0) * p1
        bad = (lo[..., 1] > hi[..., 1] + 1e-12) | (lo[..., 0] > hi[..., 0] + 1e-12)
    else:
        ws = sign * w
        order = np.argsort(ws, axis=-1, kind="stable")
        lo_b, hi_b = np.broadcast_to(lo, w.shape), np.broadcast_to(hi, w.shape)
        w_sorted = np.take_along_axis(w, order, -1)
        gap = np.take_along_axis(hi_b - lo_b, order, -1)
        remaining = 1.0 - lo_b.sum(-1, keepdims=True)
        add = np.clip(remaining - (np.cumsum(gap, -1) - gap), 0.0, gap)
        out = (lo_b * w).sum(-1) + (add * w_sorted).sum(-1)
        bad = (lo.sum(-1) > 1 + 1e-9) | (hi.sum(-1) < 1 - 1e-9)
        bad = np.broadcast_to(bad, out.shape)
    n_bad = int(np.count_nonzero(bad))
    if n_bad:
        out = np.where(bad, w.max(-1) if maximise else w.min(-1), out)
    return out, n_bad


def _first_step(w: np.ndarray, lo: np.ndarray, hi: np.ndarray, maximise: bool) -> tuple[np.ndarray, int]:
    """The first elimination, where W is the same for every row: w [T, c] (T prefixes), lo, hi [u, c].
    The sorting order depends on the prefix only, and there are at most c! orders: for each order the added
    mass is a [u, c] array, and the values are matrix products. Same result as _inner, much faster."""
    sign = -1.0 if maximise else 1.0
    order = np.argsort(sign * w, axis=1, kind="stable")
    perms, group = np.unique(order, axis=0, return_inverse=True)
    group = np.ravel(group)
    out = lo @ w.T  # [u, T]: the mass every row must give
    remaining = 1.0 - lo.sum(1, keepdims=True)
    gap = hi - lo
    for g, perm in enumerate(perms):
        cols = np.flatnonzero(group == g)
        gp = gap[:, perm]
        add = np.clip(remaining - (np.cumsum(gp, 1) - gp), 0.0, gp)  # the rest, best value for nature first
        out[:, cols] += add @ w[cols][:, perm].T
    bad = (lo.sum(1) > 1 + 1e-9) | (hi.sum(1) < 1 - 1e-9) | (gap < -1e-12).any(1)
    if bad.any():
        out[bad] = (w.max(1) if maximise else w.min(1))[None, :]
    return out, int(bad.sum())


def compress(factors: list[tuple], m: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows with identical intervals (all factors) share one computation: (unique rows [u, sum 2 c_i], row ->
    unique row [m])."""
    if not factors:
        return np.zeros((1, 0)), np.zeros(m, np.int64)
    key = np.concatenate(
        [np.concatenate([np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)], axis=1) for lo, hi in factors], axis=1
    )  # inside [0, 1]: the backup is then monotone and a contraction (mathiesen_claude, 2026-12-08)
    if not np.isfinite(key).all():
        raise ValueError("an interval end is not finite")
    unique, back = np.unique(key, axis=0, return_inverse=True)
    return unique, np.ravel(back)


def backup(
    W: np.ndarray, cards: list[int], compressed: tuple, maximise: bool = False
) -> tuple[np.ndarray, int]:
    """For m rows: the recursive bound of E[W(s')] (nature minimising, or maximising). W [S] over the next
    states in C order (first variable most significant); compressed: the output of compress() for the rows'
    factor intervals (lo, hi) [m, c_i], one pair per state variable."""
    unique, back = compressed
    if not cards:
        return np.full(len(back), float(W.reshape(-1)[0])), 0
    u = len(unique)
    widths = [2 * c for c in cards]
    starts = np.cumsum([0] + widths)
    last = len(cards) - 1
    block = unique[:, starts[last] : starts[last + 1]]
    current, total_bad = _first_step(
        W.reshape(-1, cards[last]), block[:, : cards[last]], block[:, cards[last] :], maximise
    )
    current = current.reshape(u, *cards[:last])
    for j in range(last - 1, -1, -1):
        block = unique[:, starts[j] : starts[j + 1]]
        lo, hi = block[:, : cards[j]], block[:, cards[j] :]
        current, n_bad = _inner(current, lo, hi, maximise)
        total_bad += n_bad
    return current.reshape(u)[back], total_bad


def robust_vi(
    n_states: int,
    n_actions: int,
    cards: list[int],
    intervals_of,
    reward_of,
    leaf_of,
    discount: float,
    tolerance: float = 1e-4,
    chunk: int = 4096,
    maximise: bool = False,
    max_iterations: int = 100_000,
    cache_intervals: bool = True,
    start: np.ndarray | None = None,
) -> dict:
    """Robust value iteration. intervals_of(states) -> per action a list over factors of (lo, hi)
    [len(states),
    c_i]; reward_of(states) -> R [len(states), n_actions]; leaf_of(V) -> W [n_states]. Returns the lower
    (with maximise=False) bound per state, the greedy policy, the iterations, the empty-interval count and
    the last iterate V (a warm start for a neighbouring model). `start`: any initial V; the reported bound
    stays valid whatever it is, since V_{t+1} = T_pi V_t and T_pi is a gamma-contraction (mathiesen_claude,
    2026-12-05)."""
    V = np.zeros(n_states) if start is None else np.array(start, float)
    states = np.arange(n_states)
    cached = {}
    bad = 0
    for iteration in range(1, max_iterations + 1):  # noqa: B007 (reported after the loop)
        W = leaf_of(V)
        V_new, policy = np.empty(n_states), np.empty(n_states, np.int64)
        for s0 in range(0, n_states, chunk):
            block = states[s0 : s0 + chunk]
            if s0 in cached:
                per_action, R = cached[s0]
            else:
                per_action = [compress(f, len(block)) for f in intervals_of(block)]
                R = reward_of(block)
                if cache_intervals:  # within the budget: computed once, kept for every sweep
                    cached[s0] = (per_action, R)
            Q = np.empty((len(block), n_actions))
            for a in range(n_actions):
                b, n_bad = backup(W, cards, per_action[a], maximise)
                Q[:, a] = R[:, a] + b
                bad = max(bad, n_bad)
            V_new[block], policy[block] = Q.max(1), Q.argmax(1)
        step = float(np.abs(V_new - V).max())
        V = V_new
        if step < tolerance:
            break
    sign = -1.0 if maximise else 1.0
    margin = 1e-9 * (1.0 + float(np.abs(V).max()))  # rounding of the last sweep, kept on the safe side
    return {
        "bound": V - sign * (discount / (1 - discount) * step + margin),
        "policy": policy,
        "iterations": iteration,
        "empty": bad,
        "V": V,
    }


# ---- the reward over its scope -------------------------------------------------------------------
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


def reduce_reward(reward: RewardModel, kept, optimistic: bool = False):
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


# ---- the pipeline's interface: FactorBounds -> Solution ------------------------------------------
def callbacks(bounds: FactorBounds, gamma: float):
    """(intervals_of, reward_of, leaf_of) of robust_vi for the intervals of the whole (state, action) grid."""
    S, K, n, _ = bounds.lo.shape
    cards = list(bounds.cards)
    r = bounds.reward
    reward = RewardModel.from_tables(r.R, r.r_next, r.terminal, cards, np.arange(K))
    _, R, r0, r1 = reduce_reward(reward, list(range(n)))
    states = bounds.B
    pos = list(reward.scope)
    leaf0 = (r0[tuple(states[:, p] for p in pos)] if pos else np.full(S, float(r0))).reshape(S)
    leaf1 = (r1[tuple(states[:, p] for p in pos)] if pos else np.full(S, float(r1))).reshape(S)

    def intervals_of(block):
        return [
            [(bounds.lo[block, a, i, :c], bounds.hi[block, a, i, :c]) for i, c in enumerate(cards)]
            for a in range(K)
        ]

    def reward_of(block):
        sv = states[block]
        return (R[tuple(sv[:, p] for p in pos)] if pos else np.broadcast_to(R, (len(block), K))).reshape(
            len(block), K
        )

    def leaf_of(V):
        return np.minimum(leaf0 + gamma * V, leaf1)

    return intervals_of, reward_of, leaf_of


def solve(bounds, gamma: float, tolerance: float = 1e-6) -> Solution:
    """A robust policy and a lower bound on its value in every state (Solution.V), valid when the true
    factors are inside the intervals. bounds: a FactorBounds, or the LazyBounds that
    scm_learning/hull_intervals.learn returns under a memory budget (then solving/memory_budget.py plans,
    dropping state variables when the planner does not fit: valid, only looser)."""
    if not isinstance(bounds, FactorBounds):
        from scm_to_mdp.solving import memory_budget

        return memory_budget.solve(bounds, gamma, tolerance)
    S, K = bounds.lo.shape[:2]
    out = robust_vi(S, K, list(bounds.cards), *callbacks(bounds, gamma), gamma, tolerance=tolerance)
    return Solution(out["bound"], out["policy"], iterations=out["iterations"])
