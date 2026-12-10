"""The pair rule: discovery with no assumed bound (steps S2-S3 of the certified learner). For every target:
the parent sets the data do not reject at every size k = 0..K, the lower bound L on the number of parents,
and a label for every edge. "The event" below is the one of scm_learning/confidence_sequence.py.

The test (notebooks/history: order_model_discrete, Statement 3; scaling_cd, Statement 5). If the parents of a
target are inside a set P, the average probability of a cell c is a mixture of the conditionals given the
cells of P, weighted by how c's transitions spread over the cells of P. So two cells c, c' with
lo_c - hi_c' > TV_P(c, c') (the total variation between their spreads) prove that the parents are NOT inside
P. On the event no superset of the parents is ever rejected, whatever pairs are tried and however they
were chosen from the data.

A pair rejects every P with TV_P < separation, and TV_P can only grow when inputs are added to P: the
rejected sets form a down-set, the kept sets an up-set. All sizes k use ONE pool of pairs per target, so a
set kept at size k has all its supersets kept at k + 1, and L (the first k with a kept set) is well defined.

Pairs come from three sources: (1) a greedy proposal of inputs, as in the guided run of scaling_cd; (2)
refinement: for a member M of a kept family, cells of M + {y} that agree on M and differ in y (these have
TV_M = 0, the strongest test of M); (3) the chain of general_cd that certifies an input with no assumption.
The kept families are found by an exact search that never lists all C(D, k) sets (facet branching, advised
by algorithm_claude, 2026-12-05): it returns blocks (P, A): every set P + R with R a subset of A of size
k - |P| is kept, and no other set is.
"""

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from scm_to_mdp.scm_learning.confidence_sequence import IntervalCache, Level, target_values


@dataclass(frozen=True)
class Transitions:
    """Logged transitions, all discrete. inputs [n, D]: the state variables at t (the first n_state columns),
    then the action variables; next_values [n, n_state]: the state variables at t + 1, in the same order."""

    inputs: np.ndarray
    cards: tuple
    next_values: np.ndarray
    n_state: int
    names: tuple | None = None

    def __post_init__(self):
        X, T = np.asarray(self.inputs), np.asarray(self.next_values)
        if X.ndim != 2 or T.ndim != 2 or len(X) != len(T):
            raise ValueError("inputs [n, D] and next_values [n, n_state] with the same n")
        if X.shape[1] != len(self.cards) or T.shape[1] != self.n_state or self.n_state > len(self.cards):
            raise ValueError("one card per input column, and next_values has the n_state state columns")
        if (X < 0).any() or (X >= np.asarray(self.cards)).any():
            raise ValueError("an input value outside its declared domain")
        if (T < 0).any() or (T >= np.asarray(self.cards[: self.n_state])).any():
            raise ValueError("a next value outside its declared domain")

    @property
    def target_cards(self) -> list[int]:
        return list(self.cards[: self.n_state])


@dataclass(frozen=True)
class Pair:
    """Two cells with separated intervals: the distinct input rows of each cell with their weights."""

    separation: float
    rows1: np.ndarray  # [u1, D] distinct input configurations of cell 1
    weights1: np.ndarray  # [u1] share of the cell's transitions
    rows2: np.ndarray
    weights2: np.ndarray
    _columns: dict = field(default_factory=dict, repr=False, compare=False)

    def _column(self, z: int) -> tuple[np.ndarray, int]:
        """Input z of the rows of both cells, and the number of values to allow for it."""
        if z not in self._columns:
            column = np.concatenate([self.rows1[:, z], self.rows2[:, z]]).astype(np.int64)
            self._columns[z] = column, int(column.max()) + 1
        return self._columns[z]

    def spread(self, P) -> float:
        """TV_P: total variation between how the two cells spread over the cells of P."""
        if not P:
            return 0.0
        u1, joint, size = len(self.rows1), 0, 1
        for z in P:  # the cell of P of every row, as one integer (no sorting)
            column, card = self._column(z)
            joint, size = joint * card + column, size * card
        if size > 64 * len(joint) + 4096:
            if size >= 2**62:  # the integers would overflow: compare the rows themselves
                both = np.concatenate([self.rows1[:, list(P)], self.rows2[:, list(P)]])
                _, joint = np.unique(both, axis=0, return_inverse=True)
            else:
                _, joint = np.unique(joint, return_inverse=True)
            joint = np.ravel(joint)
            size = int(joint.max()) + 1
        a = np.bincount(joint[:u1], weights=self.weights1, minlength=size)
        b = np.bincount(joint[u1:], weights=self.weights2, minlength=size)
        return float(np.abs(a - b).sum() / 2)

    def rejects(self, P) -> bool:
        return self.spread(P) < self.separation - 1e-12


@dataclass
class TargetStructure:
    """What the data say about the parents of one target, on the event."""

    lower_bound: int | None  # L: "at most L - 1 parents" is refuted; None: every size up to K is refuted
    blocks: dict  # k -> list of (P, A): the kept sets of size k (module docstring)
    certified_no_assumption: tuple  # inputs certified with no bound
    labels: dict  # input -> "no assumption" | "if at most k parents" | "possible"
    largest_certified_k: dict = field(default_factory=dict)  # input -> largest k at which certified
    excluded: dict = field(default_factory=dict)  # input -> largest k at which it is in no kept set
    pairs: int = 0
    pool_full: bool = False  # True if the memory cap stopped new pairs (results valid, power lower)


def merge_rows(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the distinct rows, how often each occurs, the distinct row of every row). Every count of this module
    is a sum over rows, so it is the same on the distinct rows with their multiplicities."""
    rows, back, times = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    return rows, times, np.ravel(back)


def cell_index(X: np.ndarray, cards, Q, n_rows: int | None = None) -> tuple[np.ndarray, int]:
    """(cell of every row, number of cells) for the inputs Q; numbered compactly (only the cells that occur)
    when the product of their sizes is too large for one integer or much larger than the number of rows
    (n_rows: that number before merge_rows)."""
    size = math.prod(cards[z] for z in Q)
    if size < 2**62 and size <= 4 * (len(X) if n_rows is None else n_rows) + 1024:
        cell = np.zeros(len(X), np.int64)
        for z in Q:
            cell = cell * cards[z] + X[:, z]
        return cell, size
    _, cell = np.unique(X[:, list(Q)], axis=0, return_inverse=True)
    cell = np.ravel(cell)
    return cell, int(cell.max()) + 1 if len(cell) else 0


class _Target:
    """The data of one target and the cell intervals computed for it (memo bounded in bytes): the distinct
    input rows X, how often each occurs (times) and the transitions of each with every target value (hits)."""

    def __init__(self, X, times, cards, hits, level: Level, cache: IntervalCache, memo_bytes: float):
        self.X, self.times, self.cards, self.hits = X, times, cards, hits
        self.level, self.cache, self.n_rows = level, cache, int(times.sum())
        self.memo, self.memo_bytes, self.used = {}, memo_bytes, 0

    def stats(self, Q) -> tuple:
        """(cell of every row, visits [cells], lo [values, cells], hi [values, cells]) for the set Q."""
        Q = tuple(sorted(Q))
        cell, size = cell_index(self.X, self.cards, Q, self.n_rows)
        if Q in self.memo:
            return (cell, *self.memo[Q])
        visits = np.bincount(cell, weights=self.times, minlength=size).astype(np.int64)
        successes = np.stack(
            [np.bincount(cell, weights=self.hits[:, v], minlength=size) for v in range(self.hits.shape[1])]
        )
        lo, hi = self.cache(
            successes.round().astype(np.int64),
            np.broadcast_to(visits, successes.shape),
            self.level.log_alpha(Q),
        )
        entry = (visits, lo, hi)
        cost = visits.nbytes + lo.nbytes + hi.nbytes
        if self.used + cost <= self.memo_bytes:
            self.memo[Q], self.used = entry, self.used + cost
        return (cell, *entry)

    def make_pair(self, cell, c1: int, c2: int, separation: float) -> Pair:
        def side(c):
            inside = cell == c
            return self.X[inside], self.times[inside] / self.times[inside].sum()

        r1, w1 = side(c1)
        r2, w2 = side(c2)
        return Pair(separation, r1, w1, r2, w2)

    def pairs_differing_in(self, x: int, others, top: int) -> list[Pair]:
        """The `top` pairs of cells of others + {x} that agree on `others`, differ in x and have the largest
        separation (over the target's values)."""
        Q = tuple(sorted(set(others) | {x}))
        cell, visits, lo, hi = self.stats(Q)
        if len(visits) != math.prod(self.cards[z] for z in Q):  # compact numbering: rebuild per context
            return self._pairs_compact(x, others, cell, visits, lo, hi, top)
        shape, at = [self.cards[z] for z in Q], Q.index(x)

        def move(a):  # [..., cells of Q] -> [..., contexts (cells of Q without x), values of x]
            moved = np.moveaxis(a.reshape(*a.shape[:-1], *shape), a.ndim - 1 + at, -1)
            return moved.reshape(*a.shape[:-1], -1, self.cards[x])

        cells = np.arange(len(visits))
        v_by, lo_by, hi_by, id_by = move(visits), move(lo), move(hi), move(cells)
        lo_by = np.where(v_by > 0, lo_by, -1.0)
        hi_by = np.where(v_by > 0, hi_by, 2.0)
        found = []
        for v in range(lo_by.shape[0]):
            high, low = lo_by[v].argmax(1), hi_by[v].argmin(1)
            g = np.arange(len(high))
            separation = lo_by[v][g, high] - hi_by[v][g, low]
            for j in np.flatnonzero(separation > 0):
                found.append((float(separation[j]), int(id_by[j, high[j]]), int(id_by[j, low[j]])))
        found.sort(reverse=True)
        return [self.make_pair(cell, c1, c2, s) for s, c1, c2 in found[:top]]

    def pairs_agreeing_on(self, M, other, top: int) -> list[Pair]:
        """The best-separated pairs of cells of M + other that agree on M (they may differ in several inputs
        of `other`). With other = a kept set that contains the parents, this is the witness of the power
        theorem: it rejects M when M misses parents with a large enough effect, also when they act only
        together (structure_learning_claude, 2026-12-05, after the superset tests of Strehl et al. 2007 and
        Rosenberg & Mansour 2021)."""
        Q = tuple(sorted(set(M) | set(other)))
        cell, visits, lo, hi = self.stats(Q)
        return self._pairs_compact(None, M, cell, visits, lo, hi, top)

    def _pairs_compact(self, x, others, cell, visits, lo, hi, top):
        context, _ = cell_index(self.X, self.cards, tuple(sorted(others)), self.n_rows)
        found = []
        # the cells of Q that occur, with their context; two cells in one context differ in x
        first = np.unique(cell, return_index=True)[1]
        ctx_of = context[first]
        ids = cell[first]
        for v in range(lo.shape[0]):
            best = {}
            for c, g in zip(ids.tolist(), ctx_of.tolist(), strict=True):
                if visits[c] == 0:
                    continue
                b = best.setdefault(g, [-1.0, None, 2.0, None])
                if lo[v, c] > b[0]:
                    b[0], b[1] = lo[v, c], c
                if hi[v, c] < b[2]:
                    b[2], b[3] = hi[v, c], c
            for b in best.values():
                if b[0] - b[2] > 0 and b[1] != b[3]:
                    found.append((float(b[0] - b[2]), b[1], b[3]))
        found.sort(reverse=True)
        return [self.make_pair(cell, c1, c2, s) for s, c1, c2 in found[:top]]


def _greedy_order(target: _Target, length: int) -> list[int]:
    """Inputs in the order a greedy fit picks them (largest between-cell sum of squares, summed over
    values)."""
    chosen, D = [], len(target.cards)
    for _ in range(min(length, D)):
        best, best_score = None, -np.inf
        for z in range(D):
            if z in chosen:
                continue
            cell, size = cell_index(target.X, target.cards, chosen + [z], target.n_rows)
            visits = np.bincount(cell, weights=target.times, minlength=size)
            seen = visits > 0
            score = sum(
                (np.bincount(cell, weights=target.hits[:, v], minlength=size)[seen] ** 2 / visits[seen]).sum()
                for v in range(target.hits.shape[1])
            )
            if score > best_score:
                best, best_score = z, score
        chosen.append(best)
    return chosen


def kept_blocks(
    k: int, pairs: list[Pair], D: int, exclude=(), order=None, limit: int | None = None
) -> list[tuple]:
    """Every set of k inputs (avoiding `exclude`) rejected by no pair, as blocks (P, A): all P + R, R a subset
    of A of size k - |P|. Exact (facet branching; the blocks are disjoint and cover the kept sets).
    limit: stop after that many blocks (then the list is a subset; used only to pick refinement targets)."""
    order = list(range(D)) if order is None else list(order)
    rank = {z: i for i, z in enumerate(order)}
    stack = [((), tuple(z for z in order if z not in set(exclude)))]
    blocks, recent = [], None
    while stack:
        P, allowed = stack.pop()
        if len(P) + len(allowed) < k or len(P) > k:
            continue
        hit = None
        if recent is not None and recent.rejects(P):
            hit = recent
        else:
            for t in pairs:
                if t.rejects(P):
                    hit = t
                    break
        if hit is None:
            blocks.append((P, allowed))
            if limit is not None and len(blocks) >= limit:
                break
            continue
        recent = hit
        if len(P) == k:
            continue
        F = set(P)
        for y in allowed:  # grow P to a larger set the same pair still rejects
            if hit.rejects(tuple(sorted(F | {y}))):
                F.add(y)
        branch = [y for y in allowed if y not in F]
        done = set()
        for y in branch:
            child = tuple(sorted(P + (y,), key=rank.__getitem__))
            rest = tuple(z for z in allowed if z != y and z not in done)
            stack.append((child, rest))
            done.add(y)
    return blocks


def block_summary(blocks: list[tuple], k: int, D: int) -> dict:
    """Number of kept sets, their intersection and their union, from the blocks."""
    count, inter, union = 0, set(range(D)), set()
    for P, A in blocks:
        r = k - len(P)
        count += math.comb(len(A), r)
        members_all = set(P) | (set(A) if r == len(A) else set())
        inter &= members_all
        union |= set(P) | (set(A) if r >= 1 else set())
    return {"count": count, "intersection": inter if blocks else set(), "union": union}


def kept_sets(blocks: list[tuple], k: int, most: int):
    """The kept sets themselves, or None if there are more than `most`."""
    out = []
    for P, A in blocks:
        r = k - len(P)
        if math.comb(len(A), r) + len(out) > most:
            return None
        out += [tuple(sorted(P + R)) for R in itertools.combinations(A, r)]
    return out


def _chain(target: _Target, x: int, rest_id: np.ndarray, order: list[int]) -> Pair | None:
    """general_cd's certificate with no bound: a pair of cells of {x} + order[:j] that agree on order[:j],
    differ in x, and are separated by more than their spread over ALL other inputs. Cells are tried along
    the chain j = 0, 1, ...; it stops when no context has two values of x with enough visits to separate."""
    X, cards = target.X, target.cards
    for j in range(len(order) + 1):
        Q = tuple(sorted(order[:j] + [x]))
        smallest = target.cache.smallest_separable(target.level.log_alpha(Q))
        context, _ = cell_index(X, cards, tuple(sorted(order[:j])), target.n_rows)
        _, context = np.unique(context, return_inverse=True)
        context = np.ravel(context)
        cell = context * cards[x] + X[:, x]
        visits = np.bincount(cell, weights=target.times, minlength=(int(context.max()) + 1) * cards[x])
        visits = visits.astype(np.int64).reshape(-1, cards[x])
        second = np.sort(visits, axis=1)[:, -2] if cards[x] > 1 else np.zeros(len(visits), np.int64)
        usable = np.flatnonzero(second >= smallest)
        if len(usable) == 0:
            return None
        n_cells = visits[usable].reshape(-1)
        successes = np.stack(
            [
                np.bincount(cell, weights=target.hits[:, v], minlength=visits.size)[
                    (usable[:, None] * cards[x] + np.arange(cards[x])).ravel()
                ]
                for v in range(target.hits.shape[1])
            ]
        )
        lo, hi = target.cache(
            successes.round().astype(np.int64),
            np.broadcast_to(n_cells, successes.shape),
            target.level.log_alpha(Q),
        )
        lo = np.where(n_cells > 0, lo, -1.0).reshape(lo.shape[0], len(usable), cards[x])
        hi = np.where(n_cells > 0, hi, 2.0).reshape(hi.shape[0], len(usable), cards[x])
        candidates = []
        for v in range(lo.shape[0]):
            high, low = lo[v].argmax(1), hi[v].argmin(1)
            sep = lo[v][np.arange(len(usable)), high] - hi[v][np.arange(len(usable)), low]
            for g in np.argsort(-sep)[:3]:
                if sep[g] > 0:
                    candidates.append(
                        (
                            float(sep[g]),
                            int(usable[g] * cards[x] + high[g]),
                            int(usable[g] * cards[x] + low[g]),
                        )
                    )
        for s, c1, c2 in sorted(candidates, reverse=True)[:3]:
            in1, in2 = cell == c1, cell == c2
            a, b, times1, times2 = rest_id[in1], rest_id[in2], target.times[in1], target.times[in2]
            _, joint = np.unique(np.concatenate([a, b]), return_inverse=True)
            joint = np.ravel(joint)
            size = int(joint.max()) + 1
            tv = (
                np.abs(
                    np.bincount(joint[: len(a)], weights=times1, minlength=size) / times1.sum()
                    - np.bincount(joint[len(a) :], weights=times2, minlength=size) / times2.sum()
                ).sum()
                / 2
            )
            if tv < s - 1e-12:
                return target.make_pair(cell, c1, c2, s)
    return None


def _association_order(X, times, cards, x: int) -> list[int]:
    """The other inputs, most associated with x first (mutual information in the data)."""
    n, out = int(times.sum()), []
    px = np.bincount(X[:, x], weights=times, minlength=cards[x]) / n
    for z in range(len(cards)):
        if z == x:
            continue
        joint = (
            np.bincount(X[:, x] * cards[z] + X[:, z], weights=times, minlength=cards[x] * cards[z]).reshape(
                cards[x], cards[z]
            )
            / n
        )
        pz = joint.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            info = np.nansum(joint * np.log(joint / np.outer(px, pz)))
        out.append((-info, z))
    return [z for _, z in sorted(out)]


def learn_structure(
    data: Transitions,
    max_bound: int,
    delta: float = 0.05,
    memo_bytes: float = 2e8,
    pair_bytes: float = 2e8,
    rounds: int = 8,
    representatives: int = 8,
    cross: int = 4,
) -> tuple[list[TargetStructure], Level, IntervalCache]:
    """For every target: kept parent sets for k = 0..max_bound, the lower bound L, and the labels, all on the
    event (probability >= 1 - delta for all targets together, at any number of transitions)."""
    cards, D = list(data.cards), len(data.cards)
    X, times, row = merge_rows(np.asarray(data.inputs, np.int64))
    if not 0 <= max_bound <= D - 1:  # at k = D no set avoids x, so "in every kept set" would prove nothing
        raise ValueError(f"max_bound must be in 0..{D - 1} (the number of inputs minus one)")
    level, cache = Level(cards, data.target_cards, delta), IntervalCache()
    rest_ids = {}
    for x in range(D):
        rid, _ = cell_index(X, cards, tuple(z for z in range(D) if z != x), len(row))
        rest_ids[x] = np.ravel(np.unique(rid, return_inverse=True)[1])
    orders = {x: _association_order(X, times, cards, x) for x in range(D)}
    out = []
    for i, card in enumerate(data.target_cards):
        hits = np.stack(
            [
                np.bincount(row[data.next_values[:, i] == v], minlength=len(X)).astype(float)
                for v in target_values(card)
            ],
            axis=1,
        )
        target = _Target(X, times, cards, hits, level, cache, memo_bytes)
        pairs, no_assumption = _CappedPool(pair_bytes / len(data.target_cards)), []
        for x in range(D):  # (3) the chain: certificates with no bound, and strong pairs for every k
            p = _chain(target, x, rest_ids[x], orders[x])
            if p is not None:
                pairs.append(p, force=True)
                no_assumption.append(x)
        greedy = _greedy_order(target, min(max_bound + 1, D))
        for k in range(max_bound + 1):
            proposal = greedy[
                : min(k + 1, D)
            ]  # (1) the first k + 1 greedy inputs: every size-k set misses one
            for x in proposal:
                rest = [z for z in proposal if z != x]
                for size in range(min(k, len(rest)) + 1):
                    for others in itertools.combinations(rest, size):
                        pairs.extend(target.pairs_differing_in(x, others, top=2))
            for _ in range(rounds):  # (2) refinement on members of the kept family
                blocks = kept_blocks(
                    k,
                    pairs,
                    D,
                    order=greedy + [z for z in range(D) if z not in greedy],
                    limit=representatives,
                )
                added = 0
                for P, A in blocks:
                    M = tuple(P) + tuple(A[: k - len(P)])
                    for y in range(D):
                        if y in M:
                            continue
                        for p in target.pairs_differing_in(y, M, top=1):
                            if p.rejects(M):
                                pairs.append(p)
                                added += 1
                if added == 0:  # last resort: refine each member against the union with another member
                    members = [tuple(P) + tuple(A[: k - len(P)]) for P, A in blocks[:cross]] + [tuple(greedy)]
                    for M in members[:-1]:
                        for other in members:
                            if set(other) <= set(M):
                                continue
                            for p in target.pairs_agreeing_on(M, other, top=1):
                                if p.rejects(M):
                                    pairs.append(p)
                                    added += 1
                if added == 0:  # then every pair of further inputs (parents that act only together)
                    for M in members[:-1]:
                        rest = [z for z in range(D) if z not in M]
                        for other in itertools.combinations(rest, 2):
                            for p in target.pairs_agreeing_on(M, other, top=1):
                                if p.rejects(M):
                                    pairs.append(p)
                                    added += 1
                if added == 0:
                    break
        out.append(_summarise(list(pairs), D, max_bound, no_assumption))
        out[-1].pool_full = pairs.full
    return out, level, cache


class _CappedPool(list):
    """The pairs of one target, up to a number of bytes; past it new pairs are not stored (less power,
    never a wrong rejection). Chain pairs (certificates) are always stored."""

    def __init__(self, cap: float):
        super().__init__()
        self.cap, self.used, self.full = cap, 0, False

    def append(self, p, force: bool = False):
        cost = p.rows1.nbytes + p.rows2.nbytes + p.weights1.nbytes + p.weights2.nbytes
        if self.used + cost > self.cap and not force:
            self.full = True
            return
        self.used += cost
        super().append(p)

    def extend(self, ps):
        for p in ps:
            self.append(p)


def _summarise(pairs: list[Pair], D: int, max_bound: int, no_assumption: list[int]) -> TargetStructure:
    blocks, lower = {}, None
    for k in range(max_bound + 1):
        blocks[k] = kept_blocks(k, pairs, D)
        if lower is None and blocks[k]:
            lower = k
    largest, excluded = {}, {}
    for k in range(lower if lower is not None else max_bound + 1, max_bound + 1):
        s = block_summary(blocks[k], k, D)
        for x in range(D):
            if x in s["intersection"]:
                largest[x] = k
            if x not in s["union"]:
                excluded[x] = k
    labels = {}
    for x in range(D):
        if x in no_assumption:
            labels[x] = "no assumption"
        elif x in largest:
            labels[x] = f"if at most {largest[x]} parents"
        else:
            labels[x] = "possible"
    return TargetStructure(lower, blocks, tuple(no_assumption), labels, largest, excluded, len(pairs))
