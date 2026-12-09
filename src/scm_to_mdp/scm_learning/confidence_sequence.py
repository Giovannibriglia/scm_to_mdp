"""The confidence level of every cell, and the time-uniform interval (steps S3-S4 of the certified learner).

One event of probability at least 1 - delta covers every interval the method ever uses: for every set Q of
inputs (all sizes), every cell of Q (an assignment of values to Q) and every (target, value), the interval
of the average probability of that value over the transitions that fell in the cell. The budget delta is
split by a weighted union bound fixed before the data (Langford 2005, Thm 4.1, p. 286; Howard et al. 2021,
Thm 1): a cell of a set Q of size s gets

    alpha(Q) = delta / V * [ 1/2 * w_s / (C(D, s) * cells(Q))  +  1/2 / prod_j (1 + c_j) ],

with V the number of (target, value) pairs (one value for a binary target), cells(Q) = prod_{j in Q} c_j and
w_s = 6 / (pi^2 (s + 1)^2). Summed over every cell of every set, each half is at most delta / 2. The first
half favours small sets (and charges each input its own number of values); the second is the uniform split
over all cells of all sets, so no set is ever charged more than twice what that split would charge.

The interval is a confidence sequence: valid at every number of transitions at once (any stopping rule,
offline or online), for the AVERAGE of success probabilities that may differ and depend on the past
(notebooks/history/order_model_discrete.ipynb, Statement 4: Ville's inequality on a 60-point mixture of
exponential supermartingales, with Hoeffding's (1963) concavity step).
"""

import math

import numpy as np

LAMBDAS = np.r_[-np.geomspace(0.002, 8.0, 30), np.geomspace(0.002, 8.0, 30)]  # fixed in advance


def target_values(card: int) -> list[int]:
    """The values of a target that get an interval: one for a binary target (the other is its complement)."""
    return [1] if card == 2 else list(range(card))


def size_weight(size: int) -> float:
    """w_s = 6 / (pi^2 (s + 1)^2): sums to 1 over s = 0, 1, 2, ..."""
    return 6.0 / (math.pi**2 * (size + 1) ** 2)


class Level:
    """log alpha(Q) for every set of inputs Q (module docstring)."""

    def __init__(self, cards: list[int], target_cards: list[int], delta: float):
        if not 0 < delta < 1:
            raise ValueError(f"delta must be in (0, 1), not {delta}")
        if any(c < 1 for c in cards) or any(c < 2 for c in target_cards):
            raise ValueError("every input needs at least 1 value and every target at least 2")
        self.cards, self.delta = list(cards), delta
        self.n_values = sum(len(target_values(c)) for c in target_cards)
        self._log_uniform = math.log(0.5) - sum(math.log1p(c) for c in cards)

    def log_alpha(self, Q) -> float:
        s, D = len(Q), len(self.cards)
        log_choose = math.lgamma(D + 1) - math.lgamma(s + 1) - math.lgamma(D - s + 1)
        log_by_size = (
            math.log(0.5) + math.log(size_weight(s)) - log_choose - sum(math.log(self.cards[j]) for j in Q)
        )
        return (
            math.log(self.delta)
            - math.log(self.n_values)
            + float(np.logaddexp(log_by_size, self._log_uniform))
        )


def unspent_share(n_inputs: int) -> float:
    """The share of delta that `Level` never spends: its first half sums to 1/2 * sum_{s <= D} w_s < 1/2
    because the weights w_s sum to 1 only over all s = 0, 1, 2, ...; the rest, 1/2 * sum_{s > D} w_s, is
    free (about 0.026 for D = 10)."""
    return 0.5 * (1.0 - sum(size_weight(s) for s in range(n_inputs + 1)))


class OwnCellsLevel:
    """The level of the second event E2 (the second intervals of hull_intervals.py): for every target, the
    intervals of the cells of its TRUE parent set hold, each at budget / (V * cells(Pa)). The true set is
    unknown but fixed, so the level of a set Q, log(budget / (V * cells(Q))), is fixed before the data,
    and the failure probabilities summed over the targets, their values and the cells of their own parent
    sets are at most `budget`. No union over candidate sets (as in invariant causal prediction, Peters,
    Buhlmann & Meinshausen 2016, Thm 1)."""

    def __init__(self, cards: list[int], target_cards: list[int], budget: float):
        if not 0 < budget < 1:
            raise ValueError(f"the budget must be in (0, 1), not {budget}")
        self.cards, self.delta = list(cards), budget
        self.n_values = sum(len(target_values(c)) for c in target_cards)

    def log_alpha(self, Q) -> float:
        return math.log(self.delta) - math.log(self.n_values) - sum(math.log(self.cards[j]) for j in Q)


def confidence_interval(successes, visits, log_alpha: float, iterations: int = 50):
    """(lo, hi) for the average success probability of `visits` transitions with `successes` successes, valid
    for every number of transitions at once with probability >= 1 - exp(log_alpha). Ends found by bisection
    and always kept on the outer side; [0, 1] for an unvisited cell."""
    k, n = np.broadcast_arrays(np.asarray(successes, float), np.asarray(visits, float))
    lam = LAMBDAS.reshape(-1, *[1] * k.ndim)
    grow = np.expm1(LAMBDAS).reshape(-1, *[1] * k.ndim)
    threshold = math.log(len(LAMBDAS)) - log_alpha

    def inside(p):  # log of the mixture, computed around its largest term
        z = lam * k - n * np.log1p(p * grow)
        top = z.max(axis=0)
        return top + np.log(np.exp(z - top).sum(axis=0)) < threshold

    mode = np.where(n > 0, k / np.maximum(n, 1), 0.5)
    lo_in, lo_out, hi_in, hi_out = mode.copy(), np.zeros_like(mode), mode.copy(), np.ones_like(mode)
    for _ in range(iterations):
        for inner, outer in ((lo_in, lo_out), (hi_in, hi_out)):
            mid = (inner + outer) / 2
            ok = inside(mid)
            inner[ok], outer[~ok] = mid[ok], mid[~ok]
    return np.where(n > 0, lo_out, 0.0), np.where(n > 0, hi_out, 1.0)


class IntervalCache:
    """confidence_interval computed once per (level, successes, visits) met. Passed around, never global."""

    def __init__(self):
        self._tables: dict[float, dict[int, tuple[float, float]]] = {}

    def __call__(self, successes, visits, log_alpha: float):
        k, n = np.asarray(successes, np.int64), np.asarray(visits, np.int64)
        if n.size and (n.max() >= 2**31 or k.max() >= 2**31):
            raise ValueError("a cell with 2^32 transitions or more: the cache key would overflow")
        table = self._tables.setdefault(round(log_alpha, 9), {})
        keys = k * (1 << 32) + n
        unique, back = np.unique(keys, return_inverse=True)
        missing = [u for u in unique.tolist() if u not in table]
        if missing:
            m = np.array(missing, np.int64)
            lo, hi = confidence_interval(m >> 32, m & 0xFFFFFFFF, log_alpha)
            table.update(zip(missing, zip(lo.tolist(), hi.tolist(), strict=True), strict=True))
        ends = np.array([table[u] for u in unique.tolist()], float).reshape(-1, 2)
        flat = back.ravel()
        return ends[flat, 0].reshape(k.shape), ends[flat, 1].reshape(k.shape)

    def smallest_separable(self, log_alpha: float) -> int:
        """The smallest n at which a cell with n successes out of n is separated from one with 0 out of n.
        Monotone in n, so found by doubling and bisection. Used only to stop searches (power, not
        validity)."""

        def separated(n: int) -> bool:
            lo, _ = self(np.array([n]), np.array([n]), log_alpha)
            _, hi = self(np.array([0]), np.array([n]), log_alpha)
            return bool(lo[0] > hi[0])

        high = 1
        while not separated(high):
            high *= 2
            if high > 2**31:
                raise ValueError("no cell size separates at this level")
        low = high // 2
        while high - low > 1:
            mid = (low + high) // 2
            low, high = (low, mid) if separated(mid) else (mid, high)
        return high
