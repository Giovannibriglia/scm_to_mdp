"""The LP rule: a candidate parent set is rejected when no table on its cells fits the intervals (steps S2-S3
of the certified learner; optional, off by default).

The program. Take a target (one next-state variable and one of its values) and a candidate set Z of inputs.
If the parents are inside Z there is a table theta on the cells of Z, theta_u in [0, 1]. A cell b of any set
of inputs Q spreads its transitions over the cells of Z with shares omega_b(u) = N(b and u) / N(b), so the
average probability of b is omega_b . theta, and on the event of scm_learning/confidence_sequence.py

    lo_b <= omega_b . theta <= hi_b      for every cell b of every set Q,      0 <= theta <= 1.

Z is rejected when this system has no solution. A set that contains the parents is never rejected on the
event, whatever cells are used and however they were chosen: the true table solves the system. The event
is the pair rule's, so the LP rule costs no confidence.

The certificate. A solver's word is not a proof, so a set is rejected only with a certificate that is
checked directly. For any p, q >= 0 (one pair of multipliers per cell), with c = sum_b (p_b - q_b) omega_b,
every solution satisfies  sum_b p_b lo_b - sum_b q_b hi_b <= c . theta <= sum_u max(c_u, 0). So

    F(p, q) = sum_b p_b lo_b - sum_b q_b hi_b - sum_u max(c_u, 0) > 0

proves that there is no solution, for ANY p, q >= 0 (Farkas: Boyd & Vandenberghe 2004, Sec. 5.8.3, with the
multipliers of the box eliminated). The best certificate is itself a linear program (maximise F with
sum(p + q) <= 1); its solution is then re-evaluated in plain arithmetic and the set is rejected only if F
exceeds a margin. The pair rule is the certificate with p = one cell, q = another (F = lo_b - hi_b' - TV).

Row intervals. If the parents are inside Z, the true row of cell u is theta_u of a solution, so
[min theta_u, max theta_u] over the solutions contains it: two more linear programs per cell. They are made
safe in the same way: for any p, q >= 0, weak duality gives

    theta_u >= sum_b p_b lo_b - sum_b q_b hi_b + sum_v min(0, (e_u - c)_v),

and the mirror bound from above (Boyd & Vandenberghe 2004, Sec. 5.5.1: a dual feasible point certifies a
bound however it was found). The solver only proposes p and q; the bound is recomputed directly.

The cells used for a set Z (any choice is valid; this one is cheap and covers the pair rule's refinements):
every set of at most `small` inputs, Z plus one input, and Z with one input swapped for another.
"""

import itertools

import highspy
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from scm_to_mdp.discovery.pair_rule import Transitions
from scm_to_mdp.scm_learning.confidence_sequence import IntervalCache, Level, target_values

MARGIN = 1e-9  # a certificate must exceed this (it is a sum of a few thousand products of numbers in [0, 1])


def certificate_value(omega, lo: np.ndarray, hi: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    """F(p, q) of the module docstring, for multipliers clipped at 0. Positive: the system is infeasible."""
    p, q = np.maximum(p, 0.0), np.maximum(q, 0.0)
    c = np.asarray(omega.T @ (p - q)).ravel()
    return float(p @ lo - q @ hi - np.maximum(c, 0.0).sum())


def best_certificate(omega, lo: np.ndarray, hi: np.ndarray) -> float:
    """The largest F(p, q) over p, q >= 0 with sum(p + q) <= 1, found by a linear program and re-evaluated
    directly. omega [B, m]: the shares of B cells over the m cells of the candidate set (rows sum to 1)."""
    omega = sparse.csr_matrix(omega)
    B, m = omega.shape
    if B == 0:
        return 0.0
    # variables (p [B], q [B], s [m]) >= 0; minimise -lo.p + hi.q + 1.s; omega^T (p - q) - s <= 0; sum <= 1
    cost = np.concatenate([-lo, hi, np.ones(m)])
    link = sparse.hstack([omega.T, -omega.T, -sparse.identity(m)], format="csr")
    total = sparse.csr_matrix(np.concatenate([np.ones(2 * B), np.zeros(m)])[None, :])
    res = linprog(
        cost,
        A_ub=sparse.vstack([link, total], format="csr"),
        b_ub=np.concatenate([np.zeros(m), [1.0]]),
        bounds=(0, None),
        method="highs",
    )
    if res.x is None:
        return 0.0  # no certificate: the set is kept
    return certificate_value(omega, lo, hi, res.x[:B], res.x[B : 2 * B])


class _Cells:
    """The cells of the sets of inputs of one target value: intervals, and the cell of every transition."""

    def __init__(self, data: Transitions, i: int, value: int, level: Level, cache: IntervalCache):
        self.X = np.asarray(data.inputs, np.int64)
        self.hit = np.asarray(data.next_values[:, i] == value, float)
        self.cards, self.level, self.cache, self._memo = list(data.cards), level, cache, {}

    def of(self, Q: tuple) -> tuple:
        """(cell of every transition [n], lo [cells], hi [cells]) for the visited cells of Q."""
        if Q not in self._memo:
            if Q:
                _, cell = np.unique(self.X[:, list(Q)], axis=0, return_inverse=True)
                cell = np.ravel(cell)
            else:
                cell = np.zeros(len(self.X), np.int64)
            visits = np.bincount(cell)
            hits = np.bincount(cell, weights=self.hit).round().astype(np.int64)
            lo, hi = self.cache(hits, visits, self.level.log_alpha(Q))
            self._memo[Q] = (cell, lo, hi)
        return self._memo[Q]


def constraint_sets(Z: tuple, D: int, small: int = 2) -> list:
    """The sets of inputs whose cells constrain the table on Z (module docstring), each once."""
    rest = [y for y in range(D) if y not in Z]
    sets = {Q for s in range(min(small, D) + 1) for Q in itertools.combinations(range(D), s)}
    sets |= {tuple(sorted((*Z, y))) for y in rest}
    sets |= {tuple(sorted((*(x for x in Z if x != z), y))) for z in Z for y in rest}
    return sorted(sets, key=lambda Q: (len(Q), Q))


def system(cells: _Cells, Z: tuple, D: int, small: int = 2):
    """(omega [B, m] sparse, lo [B], hi [B]) of the program of Z: its informative cells; None if none."""
    z_cell, _, _ = cells.of(tuple(Z))
    m = int(z_cell.max()) + 1
    rows, lows, highs = [], [], []
    for Q in constraint_sets(tuple(Z), D, small):
        cell, lo, hi = cells.of(Q)
        informative = (lo > 0) | (hi < 1)
        if not informative.any():
            continue
        B = len(lo)
        joint = sparse.coo_matrix((np.ones(len(cell)), (cell, z_cell)), shape=(B, m)).tocsr()  # N(b and u)
        share = sparse.diags(1.0 / np.asarray(joint.sum(axis=1)).ravel()) @ joint
        rows.append(share[informative])
        lows.append(lo[informative])
        highs.append(hi[informative])
    if not rows:
        return None
    return sparse.vstack(rows, format="csr"), np.concatenate(lows), np.concatenate(highs)


def rejects(cells: _Cells, Z: tuple, D: int, small: int = 2) -> bool:
    """Does the linear program of Z (one target value) have a checked certificate of infeasibility?"""
    program = system(cells, Z, D, small)
    return program is not None and best_certificate(*program) > MARGIN


def certified_bound(omega, lo: np.ndarray, hi: np.ndarray, u: int, sign: int, dual: np.ndarray) -> float:
    """A checked lower bound on sign * theta_u from the row duals of a solver, read in both sign
    conventions (either is valid: any nonnegative multipliers certify). The margin grows with the size of
    the multipliers, which the solver does not normalise, so rounding in the sums stays below it."""
    best = -np.inf
    for p, q in (
        (np.maximum(dual, 0.0), np.maximum(-dual, 0.0)),
        (np.maximum(-dual, 0.0), np.maximum(dual, 0.0)),
    ):
        rest = -np.asarray(omega.T @ (p - q)).ravel()
        rest[u] += sign
        margin = MARGIN * max(1.0, float(p.sum() + q.sum()))
        best = max(best, float(p @ lo - q @ hi + np.minimum(rest, 0.0).sum()) - margin)
    return best


def row_intervals(omega, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Checked [min theta_u, max theta_u] for every u over the solutions of lo <= omega theta <= hi,
    0 <= theta <= 1. One model, re-solved from the last basis for each cell and direction. A cell whose
    solve fails keeps [0, 1]; low > high for some cell proves that there is no solution."""
    omega = sparse.csc_matrix(omega)
    B, m = omega.shape
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = m, B
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = np.zeros(m), np.zeros(m), np.ones(m)
    lp.row_lower_, lp.row_upper_ = np.asarray(lo, float), np.asarray(hi, float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = omega.indptr, omega.indices, omega.data
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    for option, value in (("presolve", "off"), ("solver", "simplex"), ("threads", 1)):
        solver.setOptionValue(option, value)  # re-solves start from the last basis: about 100 times faster
    solver.passModel(lp)
    low, high = np.zeros(m), np.ones(m)
    rows = omega.tocsr()
    for u in range(m):
        for sign in (1, -1):
            solver.changeColCost(u, float(sign))
            solver.run()
            if solver.getModelStatus() == highspy.HighsModelStatus.kOptimal:
                dual = np.asarray(solver.getSolution().row_dual, float)
                bound = certified_bound(rows, lo, hi, u, sign, dual)
                if sign == 1:
                    low[u] = max(low[u], bound)
                else:
                    high[u] = min(high[u], -bound)
        solver.changeColCost(u, 0.0)
    return low, high


def tighten(data: Transitions, i: int, table, level: Level, cache: IntervalCache, small: int = 2,
            most_cells: int = 256, memo: dict | None = None):  # fmt: skip
    """The table of a kept set (scm_learning/hull_intervals.CellTable) intersected with the row intervals
    of its program. Valid when the parents are inside the set, like the table itself. A row that comes out
    empty proves that they are not: it gets lo = inf, hi = -inf, so a hull over kept sets skips it."""
    from scm_to_mdp.scm_learning.hull_intervals import CellTable, _void

    Z, D, card = table.Q, len(data.cards), data.target_cards[i]
    memo = {} if memo is None else memo  # the cells of the small sets, shared by the sets of a target
    configs = np.unique(np.asarray(data.inputs, np.int64)[:, list(Z)], axis=0) if Z else np.zeros((1, 0), int)
    if len(configs) > most_cells:
        return table
    dense = table.configs is None
    lo, hi = table.lo.reshape(card, -1).copy(), table.hi.reshape(card, -1).copy()
    if dense:
        at = np.zeros(len(configs), np.int64)
        for j, z in enumerate(Z):
            at = at * data.cards[z] + configs[:, j]
    else:
        keys = _void(configs)
        at = np.searchsorted(table._keys, keys)
        if len(at) != len(table._keys) or (table._keys[at] != keys).any():
            return table  # the table was not built from these data: leave it as it is
    for v in target_values(card):
        if (i, v) not in memo:
            memo[(i, v)] = _Cells(data, i, v, level, cache)
        program = system(memo[(i, v)], Z, D, small)
        if program is None:
            continue
        low, high = row_intervals(*program)
        lo[v, at], hi[v, at] = np.maximum(lo[v, at], low), np.minimum(hi[v, at], high)
        if card == 2:
            lo[0, at], hi[0, at] = 1 - hi[1, at], 1 - lo[1, at]
    empty = (lo > hi).any(axis=0)
    lo[:, empty], hi[:, empty] = np.inf, -np.inf
    if dense:
        return CellTable(Z, table.cards, lo.reshape(table.lo.shape), hi.reshape(table.hi.shape))
    return CellTable(Z, table.cards, lo, hi, table.configs)


def lp_rule(
    data: Transitions,
    i: int,
    sets: list,
    level: Level,
    cache: IntervalCache,
    small: int = 2,
    most_cells: int = 4096,
) -> list:
    """The sets of `sets` (candidate parent sets of target i) that the LP rule does not reject. A set with
    more than most_cells cells is kept untested (keeping a set is always valid)."""
    D = len(data.cards)
    testers = [_Cells(data, i, v, level, cache) for v in target_values(data.target_cards[i])]
    kept = []
    for Z in sets:
        cells_of_z = int(np.prod([data.cards[z] for z in Z])) if Z else 1
        if cells_of_z > most_cells or not any(rejects(t, tuple(Z), D, small) for t in testers):
            kept.append(Z)
    return kept
