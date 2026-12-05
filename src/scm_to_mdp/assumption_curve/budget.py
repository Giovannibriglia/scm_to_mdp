"""Memory budget: worst-case bytes from the declared domains alone, before the data (mathiesen_claude and
schnitzer_claude, 2026-12-05), and the safe coarsening used when the budget is too small.

Discovery: the data (inputs, next values, one numbering per input of "all other inputs"), a few arrays of the
length of the data, plus two capped stores (cell intervals, pairs) that can only lower power when full.
Planning (per bound k): value arrays over the (kept) state space, the reward leaves, the per-set interval
tables, and the working memory of a chunk of states: chunk x |S| numbers for the recursive bound.
"""

import math

import numpy as np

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
