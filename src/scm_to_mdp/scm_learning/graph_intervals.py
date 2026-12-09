"""Per-factor intervals for a GIVEN graph (step S4), as Schnitzer, Abate, Parker (AAAI 2026, Sec. 4): counts
per (parent configuration, next value), delta split over the U unknown probabilities of that graph. Valid
only if the graph contains the true parents. Used for the references and baselines that learn or are given
one graph (the true graph, lag-only DYNOTEARS)."""

import math

import numpy as np

from scm_to_mdp.core import Dataset, FactorBounds, Graph
from scm_to_mdp.scm_learning import nbn_intervals
from scm_to_mdp.scm_learning.confidence_sequence import confidence_interval, target_values

INTERVALS = ("cp_fixed", "cp_union", "time_uniform")


def learn(data: Dataset, parents: dict, delta: float = 0.05, interval: str = "cp_fixed") -> FactorBounds:
    """parents: state variable -> input names. interval:
        "cp_fixed"      Clopper-Pearson at delta / U, delta / (2U) per tail: the paper's construction (exact
                        for counts fixed in advance; with counts that depend on the data it is the
                        paper's claim)
        "cp_union"      the pipeline's learner (scm_learning/nbn_intervals.py): Clopper-Pearson with a union
                        over the visit counts, valid at random counts
        "time_uniform"  the confidence sequence of confidence_sequence.py at delta / U: valid at random counts
    A configuration never visited gets the whole simplex."""
    from scipy.stats import beta

    if interval == "cp_union":
        graph = Graph(parents={v: tuple(parents[v]) for v in data.state_vars})
        return nbn_intervals.learn(data, graph, delta=delta, n_candidates=1)
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {INTERVALS}")
    X, T = data.df[data.inputs].to_numpy(), data.df[data.next_vars].to_numpy()
    cards_in = [data.cards[x] for x in data.inputs]
    S, K, n, C = len(data.B), len(data.actions), len(data.state_vars), max(data.state_cards)
    grid = np.zeros((S * K, len(data.inputs)), np.int64)
    grid[:, :n] = np.repeat(data.B, K, axis=0)
    grid[:, n:] = np.tile(data.actions, (S, 1))
    columns = [[data.inputs.index(x) for x in parents[v]] for v in data.state_vars]
    sizes = [math.prod(cards_in[z] for z in cols) for cols in columns]
    values = [list(range(c)) if interval == "cp_fixed" else target_values(c) for c in data.state_cards]
    unknown = sum(size * len(vals) for size, vals in zip(sizes, values, strict=True))
    lo, hi = np.zeros((S * K, n, C)), np.zeros((S * K, n, C))
    for i, (cols, size, card) in enumerate(zip(columns, sizes, data.state_cards, strict=True)):
        cell, at = np.zeros(len(X), np.int64), np.zeros(len(grid), np.int64)
        for z in cols:
            cell, at = cell * cards_in[z] + X[:, z], at * cards_in[z] + grid[:, z]
        visits = np.bincount(cell, minlength=size)
        for v in values[i]:
            k = np.bincount(cell, weights=(T[:, i] == v), minlength=size)
            if interval == "cp_fixed":
                tail = delta / unknown / 2
                with np.errstate(invalid="ignore"):
                    low = np.where(k > 0, beta.ppf(tail, k, visits - k + 1), 0.0)
                    high = np.where(k < visits, beta.ppf(1 - tail, k + 1, visits - k), 1.0)
                low, high = np.where(visits > 0, low, 0.0), np.where(visits > 0, high, 1.0)
            else:
                low, high = confidence_interval(k, visits, math.log(delta / unknown))
            lo[:, i, v], hi[:, i, v] = low[at], high[at]
        if card == 2 and interval == "time_uniform":
            lo[:, i, 0], hi[:, i, 0] = 1 - hi[:, i, 1], 1 - lo[:, i, 1]
    info = {"interval": interval, "unknown_probabilities": unknown}
    shape = (S, K, n, C)
    return FactorBounds(
        lo.reshape(shape), hi.reshape(shape), data.state_cards, data.B, data.reward, info=info
    )
