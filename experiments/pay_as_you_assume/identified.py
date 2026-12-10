"""How much of the transition law a log determines (simulation only: it uses the true law).

A "row" is one input x (state and action) and one next-state variable i; its law is P(x_i' | x). Suppose the
law of every LOGGED input were known without noise. Under a declared bound k, a set S of k inputs is still
possible for variable i if, among the logged inputs, the law of x_i' depends on x only through x[S]. An
unseen row then follows from the log if, for every possible S, the cell x[S] was logged and all these cells
give the same law. `ambiguity` returns the half-width of what is left open: 0 if the row is determined, 1/2
(nothing known) if a possible set has no data at x. No method that is right for every table with at most
k parents can do better than this from the same log, whatever its sample size in each cell.

Sets with fewer than k inputs need no separate check: each is contained in a possible set of size k whose
cells are finer.
"""

import itertools

import numpy as np


def _codes(X: np.ndarray, cards, S) -> np.ndarray:
    code = np.zeros(len(X), np.int64)
    for z in S:
        code = code * cards[z] + X[:, z]
    return code


def possible_sets(X: np.ndarray, p: np.ndarray, cards, k: int, tol: float = 1e-9) -> list[tuple[int, ...]]:
    """The sets of k inputs through which p [rows] factorises on the distinct logged rows X [rows, D].
    Search: test a set exactly; if it fails, it yields two rows with different laws that agree on it, and
    every set on which they agree is dropped at once."""
    D = X.shape[1]
    sets = np.array(list(itertools.combinations(range(D), min(k, D))), np.int64).reshape(-1, min(k, D))
    masks = (np.int64(1) << sets).sum(1) if sets.shape[1] else np.zeros(1, np.int64)
    alive, found = np.ones(len(sets), bool), []
    powers = np.int64(1) << np.arange(D, dtype=np.int64)
    for c in range(len(sets)):
        if not alive[c]:
            continue
        S = tuple(int(z) for z in sets[c])
        _, cell = np.unique(_codes(X, cards, S), return_inverse=True)
        top, low = np.full(cell.max() + 1, -np.inf), np.full(cell.max() + 1, np.inf)
        np.maximum.at(top, cell, p)
        np.minimum.at(low, cell, p)
        worst = int(np.argmax(top - low))
        if top[worst] - low[worst] <= tol:
            found.append(S)
            continue
        members = np.flatnonzero(cell == worst)
        first = members[np.argmax(p[members])]
        other = members[p[members] < p[first] - tol]
        differ = X[other] != X[first]
        pair = int((differ[np.argmin(differ.sum(1))] * powers).sum())
        alive &= (masks & pair) != 0
    return found


def ambiguity(X: np.ndarray, p: np.ndarray, cards, k: int, queries: np.ndarray) -> tuple[np.ndarray, int]:
    """([queries] half-width of P(x_i' = 1 | query) left open by the log under the bound k, number of
    possible sets). With no possible set the log refutes k, and the half-widths are nan.
    X [T, D]: logged inputs (repetitions allowed); p [T]: the true P(x_i' = 1 | X)."""
    X, first = np.unique(X, axis=0, return_index=True)
    p = p[first]
    sets = possible_sets(X, p, cards, k)
    if not sets:
        return np.full(len(queries), np.nan), 0
    low, top = np.ones(len(queries)), np.zeros(len(queries))
    for S in sets:
        cells, at = np.unique(_codes(X, cards, S), return_index=True)
        code = _codes(queries, cards, S)
        where = np.minimum(np.searchsorted(cells, code), len(cells) - 1)
        seen = cells[where] == code
        value = p[at[where]]
        low = np.minimum(low, np.where(seen, value, 0.0))
        top = np.maximum(top, np.where(seen, value, 1.0))
    return (top - low) / 2, len(sets)
