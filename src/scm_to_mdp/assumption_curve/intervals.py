"""Per-factor intervals for every state-action row, at an assumed bound k or with no assumption (step S4).

Every interval below holds on the event of level.py, so any combination of them that keeps the truth
inside also holds there:
- if the target has at most k parents, some kept set of size k contains them, and the cell of that set holds
  transitions with ONE probability: the HULL over the kept sets contains the truth;
- the union U of the kept sets contains the parents too, so the interval of the U-cell contains the truth;
- the cell of ALL inputs contains the parents with no assumption.
The interval of a row is therefore hull(kept sets) ∩ U-cell ∩ all-inputs cell (only the last one with no
assumption). A coarse model that drops some state variables takes, for every kept factor, the hull over the
dropped values (Mathiesen thesis Def. 9.3, Props. 9.2-9.3; Badings thesis Thm 5.23): post-processing of
valid intervals, so the choice of what to drop may depend on the data.

Tables are kept per set of inputs (dense, or sparse when the set has more cells than the data can visit);
intervals are looked up per chunk of rows and never stored for the whole state space.
"""

import math

import numpy as np

from scm_to_mdp.assumption_curve.discovery import Transitions, kept_sets
from scm_to_mdp.assumption_curve.level import IntervalCache, Level, target_values


def _void(rows: np.ndarray) -> np.ndarray:
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    return rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).ravel()


class CellTable:
    """lo, hi [values, cells] of one target for the cells of the inputs Q. Dense: cells in mixed radix over
    Q (lo, hi [values, *cards of Q]); sparse: only the visited configurations (others are [0, 1])."""

    def __init__(self, Q, cards, lo, hi, configs=None):
        self.Q, self.cards, self.lo, self.hi, self.configs = tuple(Q), list(cards), lo, hi, configs
        if configs is not None:
            order = np.argsort(_void(configs), kind="stable")
            self.configs, self.lo, self.hi = configs[order], lo[:, order], hi[:, order]
            self._keys = _void(self.configs)

    @property
    def nbytes(self) -> int:
        return self.lo.nbytes + self.hi.nbytes + (0 if self.configs is None else self.configs.nbytes)

    def lookup(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """lo, hi [m, values] for rows given by their values on (a superset of) Q: values [m, D], indexed
        by input."""
        if self.configs is None:
            if not self.Q:  # one cell for every row
                return np.broadcast_to(self.lo, (len(values), len(self.lo))), np.broadcast_to(
                    self.hi, (len(values), len(self.hi))
                )
            idx = tuple(values[:, z] for z in self.Q)
            return np.moveaxis(self.lo[(slice(None), *idx)], 0, -1), np.moveaxis(
                self.hi[(slice(None), *idx)], 0, -1
            )
        if not len(self._keys):  # nothing visited: [0, 1] everywhere
            width = self.lo.shape[0]
            return np.zeros((len(values), width)), np.ones((len(values), width))
        keys = _void(values[:, list(self.Q)])
        at = np.clip(np.searchsorted(self._keys, keys), 0, len(self._keys) - 1)
        found = self._keys[at] == keys if len(self._keys) else np.zeros(len(keys), bool)
        lo = np.where(found[:, None], self.lo[:, at].T, 0.0)
        hi = np.where(found[:, None], self.hi[:, at].T, 1.0)
        return lo, hi

    def reduce(self, dropped) -> "CellTable":
        """The hull over every value of the dropped inputs in Q (a coarse table over the rest of Q)."""
        drop = [z for z in self.Q if z in set(dropped)]
        if not drop:
            return self
        keep = tuple(z for z in self.Q if z not in set(drop))
        if self.configs is None:
            axes = tuple(1 + self.Q.index(z) for z in drop)
            return CellTable(keep, self.cards, self.lo.min(axis=axes), self.hi.max(axis=axes))
        block = math.prod(self.cards[z] for z in drop)
        projected = self.configs[:, [self.Q.index(z) for z in keep]]
        if not keep:
            full = len(self.configs) >= block
            lo = self.lo.min(1, keepdims=True) if full else np.zeros((self.lo.shape[0], 1))
            hi = self.hi.max(1, keepdims=True) if full else np.ones((self.hi.shape[0], 1))
            return CellTable((), self.cards, lo.reshape(-1), hi.reshape(-1))
        uniq, back, count = np.unique(_void(projected), return_inverse=True, return_counts=True)
        back = np.ravel(back)
        lo = np.full((self.lo.shape[0], len(uniq)), np.inf)
        hi = np.full((self.hi.shape[0], len(uniq)), -np.inf)
        for v in range(self.lo.shape[0]):
            np.minimum.at(lo[v], back, self.lo[v])
            np.maximum.at(hi[v], back, self.hi[v])
        partial = count < block  # an unvisited member: the hull is [0, 1]
        lo[:, partial], hi[:, partial] = 0.0, 1.0
        first = np.unique(back, return_index=True)[1]
        return CellTable(keep, self.cards, lo, hi, projected[first])


def cell_table(
    data: Transitions, i: int, Q, level: Level, cache: IntervalCache, dense_cells: int
) -> CellTable:
    """The intervals of target i for the cells of Q, at the level of Q; both values of a binary target."""
    X, cards, card = np.asarray(data.inputs, np.int64), list(data.cards), data.target_cards[i]
    Q = tuple(sorted(Q))
    values = target_values(card)
    size = math.prod(cards[z] for z in Q)
    log_alpha = level.log_alpha(Q)
    if size <= dense_cells:
        cell = np.zeros(len(X), np.int64)
        for z in Q:
            cell = cell * cards[z] + X[:, z]
        configs = None
    else:
        configs, cell = np.unique(X[:, list(Q)], axis=0, return_inverse=True)
        cell, size = np.ravel(cell), len(configs)
    visits = np.bincount(cell, minlength=size)
    successes = np.stack(
        [np.bincount(cell, weights=(data.next_values[:, i] == v), minlength=size) for v in values]
    )
    lo_v, hi_v = cache(
        successes.round().astype(np.int64), np.broadcast_to(visits, successes.shape), log_alpha
    )
    lo, hi = np.zeros((card, size)), np.ones((card, size))
    if card == 2:
        lo[1], hi[1], lo[0], hi[0] = lo_v[0], hi_v[0], 1 - hi_v[0], 1 - lo_v[0]
    else:
        lo[:], hi[:] = lo_v, hi_v
    if configs is None:
        shape = [cards[z] for z in Q]
        return CellTable(Q, cards, lo.reshape(card, *shape), hi.reshape(card, *shape))
    return CellTable(Q, cards, lo, hi, configs)


class FactorModel:
    """The interval of every factor at one bound k (k None: no assumption), possibly coarsened."""

    def __init__(self, hulls: list[list[CellTable]], singles: list[list[CellTable]], kept_state: tuple):
        self.hulls, self.singles, self.kept_state = hulls, singles, tuple(kept_state)

    @classmethod
    def build(cls, data, structures, k, level, cache, most_sets: int = 64, dense_cells: int | None = None):
        D = len(data.cards)
        dense_cells = dense_cells if dense_cells is not None else 4 * len(data.inputs) + 4096
        hulls, singles = [], []
        everything = tuple(range(D))
        for i, s in enumerate(structures):
            full = cell_table(data, i, everything, level, cache, dense_cells)
            if k is None:
                hulls.append([])
                singles.append([full])
                continue
            sets = kept_sets(s.blocks[k], k, most_sets)
            union = sorted({z for P, A in s.blocks[k] for z in (*P, *(A if k > len(P) else ()))})
            hulls.append(
                [] if sets is None else [cell_table(data, i, P, level, cache, dense_cells) for P in sets]
            )
            singles.append([cell_table(data, i, union, level, cache, dense_cells), full])
        return cls(hulls, singles, tuple(range(data.n_state)))

    def coarsen(self, kept_state) -> "FactorModel":
        """Drop the state variables not in kept_state: hull over their values; their own factors go."""
        kept = tuple(sorted(kept_state))
        dropped = [z for z in self.kept_state if z not in kept]
        hulls = [[t.reduce(dropped) for t in self.hulls[i]] for i in kept]
        singles = [[t.reduce(dropped) for t in self.singles[i]] for i in kept]
        return FactorModel(hulls, singles, kept)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for group in (*self.hulls, *self.singles) for t in group)

    def at(self, values: np.ndarray) -> tuple[list, int]:
        """For rows given by their input values [m, D]: per kept factor (lo, hi) [m, values], and the number
        of
        rows where the combined interval is empty (possible only off the event; then the hull is used)."""
        out, empty = [], 0
        for group, single in zip(self.hulls, self.singles, strict=True):
            looked = [t.lookup(values) for t in group]
            if looked:
                lo = np.min([a for a, _ in looked], axis=0)
                hi = np.max([b for _, b in looked], axis=0)
            else:
                lo, hi = None, None
            for t in single:
                a, b = t.lookup(values)
                lo = a if lo is None else np.maximum(lo, a)
                hi = b if hi is None else np.minimum(hi, b)
            bad = (lo > hi + 1e-12).any(1) | (lo.sum(1) > 1 + 1e-9) | (hi.sum(1) < 1 - 1e-9)
            if bad.any():
                lo, hi = np.array(lo), np.array(hi)  # writable copies
                empty += int(bad.sum())
                lo[bad], hi[bad] = 0.0, 1.0  # nothing valid is known there: the whole simplex
            out.append((lo, hi))
        return out, empty
