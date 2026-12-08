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
    """The interval of every kept factor, possibly coarsened. For factor i, groups[i] is a list of groups of
    tables: within a group the hull (the parents are inside ONE of the group's sets), across groups the
    intersection (every group holds on the event under the assumption of the vector)."""

    def __init__(self, groups: list[list[list[CellTable]]], kept_state: tuple):
        self.groups, self.kept_state = groups, tuple(kept_state)

    @classmethod
    def build(cls, data, structures, k, level, cache, most_sets: int = 64, dense_cells: int | None = None):
        """The same bound k for every variable (k None: no assumption), without nesting."""
        bank = FactorBank(data, structures, level, cache, most_sets, dense_cells)
        return bank.model([k] * data.n_state, nested=False)

    def coarsen(self, kept_state) -> "FactorModel":
        """Drop the state variables not in kept_state: hull over their values; their own factors go."""
        kept = tuple(sorted(kept_state))
        dropped = [z for z in self.kept_state if z not in kept]
        position = {z: j for j, z in enumerate(self.kept_state)}
        groups = [[[t.reduce(dropped) for t in g] for g in self.groups[position[i]]] for i in kept]
        return FactorModel(groups, kept)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for factor in self.groups for g in factor for t in g)

    def at(self, values: np.ndarray) -> tuple[list, list]:
        """For rows given by their input values [m, D]: per kept factor (lo, hi) [m, values], and per kept
        factor
        the number of rows where the intersection is empty. On the event that is impossible when the vector's
        assumption holds, so an empty row refutes it; the row gets the whole simplex meanwhile."""
        out, empty = [], []
        for factor in self.groups:
            lo = hi = None
            for g in factor:
                looked = [t.lookup(values) for t in g]
                a = np.min([x for x, _ in looked], axis=0)
                b = np.max([y for _, y in looked], axis=0)
                lo = a if lo is None else np.maximum(lo, a)
                hi = b if hi is None else np.minimum(hi, b)
            bad = (lo > hi + 1e-12).any(1) | (lo.sum(1) > 1 + 1e-9) | (hi.sum(1) < 1 - 1e-9)
            if bad.any():
                lo, hi = np.array(lo), np.array(hi)  # writable copies
                lo[bad], hi[bad] = 0.0, 1.0
            empty.append(int(bad.sum()))
            out.append((lo, hi))
        return out, empty


class FactorBank:
    """The tables of every variable at every bound, built once and shared by every vector of bounds.
    I_i(k) = hull over the kept sets of size k ∩ the cell of their union ∩ the cell of all inputs; with no
    assumption, the cell of all inputs. Nested: J_i(k) = ∩ over k' >= k (and no assumption) of I_i(k'): each
    holds on the event when |Pa_i| <= k, so J_i(k) does, and J_i(k) ⊆ J_i(k + 1)."""

    def __init__(
        self,
        data,
        structures,
        level,
        cache,
        most_sets: int = 64,
        dense_cells: int | None = None,
        tight_level=None,
    ):
        self.data, self.structures, self.level, self.cache = data, structures, level, cache
        self.most_sets, self.tight_level, self._tight = most_sets, tight_level, {}
        self.dense_cells = dense_cells if dense_cells is not None else 4 * len(data.inputs) + 4096
        self.max_bound = max(s.blocks and max(s.blocks) or 0 for s in structures)
        self._groups, self._full = {}, {}

    def _table(self, i, Q) -> CellTable:
        return cell_table(self.data, i, Q, self.level, self.cache, self.dense_cells)

    def full(self, i) -> CellTable:
        if i not in self._full:
            self._full[i] = self._table(i, tuple(range(len(self.data.cards))))
        return self._full[i]

    def groups(self, i, k) -> list[list[CellTable]]:
        """The groups of I_i(k) without the all-inputs cell (added once by `model`)."""
        if k is None:
            return []
        if (i, k) not in self._groups:
            s = self.structures[i]
            if not s.blocks.get(k):
                raise ValueError(f"no parent set of size {k} survives for variable {i}: the bound is refuted")
            sets = kept_sets(s.blocks[k], k, self.most_sets)
            union = sorted({z for P, A in s.blocks[k] for z in (*P, *(A if k > len(P) else ()))})
            out = [[self._table(i, union)]]
            if sets is not None:
                out.insert(0, [self._table(i, P) for P in sets])
            self._groups[(i, k)] = out
        return self._groups[(i, k)]

    def tight_group(self, i, k) -> list[CellTable] | None:
        """extensions.py, tight_intervals: the tables, at the level of E2, of the kept sets of EVERY size
        from the lower bound to k (the true set is one of them if |Pa_i| <= k). None if there are more
        than most_sets: no group then, since a part of the family would not be a valid hull."""
        if (i, k) not in self._tight:
            s, sets = self.structures[i], []
            for size in range(s.lower_bound, k + 1):
                more = kept_sets(s.blocks.get(size) or [], size, self.most_sets - len(sets))
                if more is None:
                    sets = None
                    break
                sets += more
            self._tight[(i, k)] = sets and [
                cell_table(self.data, i, P, self.tight_level, self.cache, self.dense_cells) for P in sets
            ]
        return self._tight[(i, k)] or None

    def model(self, kappa, nested: bool = True) -> FactorModel:
        """The factor intervals of the vector kappa (k_i or None per state variable)."""
        out = []
        for i, k in enumerate(kappa):
            if k is not None and k > self.max_bound:
                raise ValueError(
                    f"variable {i}: the bound {k} is above the largest size tested ({self.max_bound}); "
                    "no kept sets exist for it, so no interval is valid under it. Use None (no assumption)."
                )
            ks = [k] if not nested or k is None else list(range(k, self.max_bound + 1))
            factor = [g for kk in ks for g in self.groups(i, kk)]
            if self.tight_level is not None and k is not None and self.structures[i].lower_bound is not None:
                tight = self.tight_group(i, k)
                if tight:
                    factor.append(tight)
            out.append(factor + [[self.full(i)]])
        return FactorModel(out, tuple(range(self.data.n_state)))
