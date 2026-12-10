"""Certified parents (steps S2-S3 of the certified learner, "Pay as You Assume").

For every next-state variable X_i' the data give, with probability at least 1 - delta for all variables
together and at any number of transitions:

    kept sets    for every size k = 0..K, the candidate parent sets that neither rule rejects. A set that
                 contains the true parents is never rejected.
    L_i          the smallest size with a kept set: X_i' has at least L_i parents (certified).

The data cannot give an upper bound: every set that contains the parents is kept, however large. So the
user states one, k_i, per variable ("X_i' has at most k_i parents"). `default` is a value for each k_i
picked by a heuristic significance test (pooled_rule.default_set). It is an assumption, never a finding.

Two rules reject a candidate set, each on its own event:
    pair rule     discovery/pair_rule.py     two cells whose intervals are too far apart for the set
    pooled rule   discovery/pooled_rule.py   a sequential likelihood-ratio test of the set against a mixture
A third, optional rule (lp=True) works on the pair rule's event and so costs no confidence:
    LP rule       discovery/lp_rule.py       no table on the set fits the intervals (a linear program);
                                             the pair rule is its certificate with two cells
The pair rule spends delta as scm_learning/confidence_sequence.Level does; that level leaves a share of
delta unspent (confidence_sequence.unspent_share), which the pooled rule and the second intervals of
scm_learning/hull_intervals.py share. So everything holds together with probability >= 1 - delta.

Step S4 (the intervals of the tables under a vector of bounds) is scm_learning/hull_intervals.py.
"""

import dataclasses
import itertools
from dataclasses import dataclass

from scm_to_mdp.core import Dataset
from scm_to_mdp.discovery.lp_rule import lp_rule
from scm_to_mdp.discovery.pair_rule import TargetStructure, Transitions, block_summary, learn_structure
from scm_to_mdp.discovery.pooled_rule import FamilyScores, SetScores, default_set, pooled_rule
from scm_to_mdp.scm_learning.confidence_sequence import IntervalCache, Level, unspent_share


def to_transitions(data: Dataset) -> Transitions:
    """The pipeline's Dataset as plain arrays: inputs (state, then action variables) and next values."""
    cards = tuple(data.cards[x] for x in data.inputs)
    return Transitions(
        data.df[data.inputs].to_numpy(),
        cards,
        data.df[data.next_vars].to_numpy(),
        len(data.state_vars),
        tuple(data.inputs),
    )


@dataclass
class CertifiedParents:
    """What discovery returns. Per state variable i: structures[i].blocks[k] the kept sets of size k,
    floors[i] = L_i, default[i] the default bound k_i (None: no set of size <= K is kept, so no assumption
    is offered) and info[i] how they were found."""

    data: Dataset
    transitions: Transitions
    structures: list[TargetStructure]
    level: Level  # the level of the pair rule's event
    cache: IntervalCache
    delta: float
    default: tuple
    info: list
    pair_result: tuple | None = None  # reusable by another call on the same data, K and delta

    @property
    def floors(self) -> list:
        """L_i per state variable (None: every size up to K is rejected)."""
        return [s.lower_bound for s in self.structures]

    @property
    def max_bound(self) -> int:
        """K, the largest size tested."""
        return max(s.blocks and max(s.blocks) or 0 for s in self.structures)

    def parents(self, kappa) -> dict:
        """Per state variable, the union of the kept sets at its bound (all inputs if None), by name. It
        contains the true parents when the bound holds."""
        D, out = len(self.data.inputs), {}
        for v, s, k in zip(self.data.state_vars, self.structures, kappa, strict=True):
            inputs = range(D) if k is None else sorted(block_summary(s.blocks[k], k, D)["union"])
            out[v] = tuple(self.data.inputs[z] for z in inputs)
        return out


def fit(
    data: Dataset,
    delta: float = 0.05,
    max_bound: int | None = None,
    level: float = 0.05,
    pair: bool = True,
    pooled: bool = True,
    lp: bool = False,
    pair_result=None,
    store_bytes: float = 2e8,
) -> CertifiedParents:
    """Kept parent sets, lower bounds and default bounds of every state variable (module docstring).
    max_bound: K, the largest set size tested (None: min(inputs - 1, 5)). level: the significance level of
    the heuristic that picks the default bounds. pair=False or pooled=False drops one rule (an ablation; the
    budgets stay the same, so an ablation never gains budget). lp=True also applies the LP rule to the sets
    that the other rules keep (slower; it can only reject more). pair_result: CertifiedParents.pair_result of
    an earlier call on the same data, K and delta. store_bytes: the cap of each of the pair rule's two
    stores (cell intervals, pairs); a full store only lowers power."""
    T = to_transitions(data)
    D = len(T.cards)
    K = min(D - 1, 5) if max_bound is None else max_bound
    spare = delta * unspent_share(D)
    if pair:
        pair_result = pair_result or learn_structure(
            T, K, delta, memo_bytes=store_bytes, pair_bytes=store_bytes
        )
        structures, pair_level, cache = pair_result
    else:  # no pair rule: every set is kept by it
        pair_level, cache = Level(list(T.cards), T.target_cards, delta), IntervalCache()
        everything = {k: [((), tuple(range(D)))] for k in range(K + 1)}
        structures = [TargetStructure(0, everything, (), {}) for _ in range(T.n_state)]
    family = FamilyScores(T, min(D, K + 1)) if pooled else None
    merged, default, info = [], [], []
    for i, s in enumerate(structures):
        if pooled:
            res = pooled_rule(T, i, K, spare / 2 / T.n_state, family)
        else:  # no pooled rule: every set is kept by it (the scores still serve the default bound)
            every = {k: list(itertools.combinations(range(D), k)) for k in range(K + 1)}
            res = {"kept": every, "scores": SetScores(T, i), "lower_bound": 0}
        blocks, lower = {}, None
        for k in range(K + 1):
            pair_blocks = s.blocks.get(k) or []
            sets = [
                A for A in res["kept"][k]
                if any(set(P) <= set(A) and set(A) - set(P) <= set(R) for P, R in pair_blocks)
            ]  # fmt: skip
            if lp and sets:
                sets = lp_rule(T, i, sets, pair_level, cache)
            blocks[k] = [(A, ()) for A in sets]
            if sets and lower is None:
                lower = k
        merged.append(dataclasses.replace(s, lower_bound=lower, blocks=blocks))
        if lower is None:
            default.append(None)
            info.append({"pair": s.lower_bound, "pooled": res["lower_bound"], "lower": None, "k": None})
            continue
        start = max((A for A, _ in blocks[lower]), key=lambda A: res["scores"](A)[0])
        chosen, _, untested = default_set(res["scores"], start, K, level)
        default.append(len(chosen))
        info.append(
            {
                "pair": s.lower_bound,
                "pooled": res["lower_bound"],
                "lower": lower,
                "k": len(chosen),
                "set": [data.inputs[z] for z in chosen],
                "indices": chosen,
                "untested": untested,
            }
        )
    return CertifiedParents(data, T, merged, pair_level, cache, delta, tuple(default), info, pair_result)
