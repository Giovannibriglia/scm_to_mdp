"""Optional additions to the assumption curve. All are off by default: with `Extensions()` (or None) every
result is the one of the reference version (git tag assumption-curve-v1).

tight_intervals. A second event E2 of probability >= 1 - delta_2: the intervals of the cells of each
target's TRUE parent set hold at level delta_2 / (V * cells(Pa_i)) (level.OwnCellsLevel). On E (the event of
level.py) the true set is never rejected, so it is among the kept sets of size |Pa_i|; hence, if
|Pa_i| <= k, the HULL of the E2-level intervals over the kept sets of every size up to k contains the truth
on E and E2 together. The hull is intersected with the reference intervals. Only hulls over a family that
contains the true set may use E2-level intervals: never a single data-chosen set. Proof and review:
honest_inference_claude and structure_learning_claude, 2026-12-06.

tight_share. None: delta_2 is the part of delta that the reference level leaves unspent
(level.unspent_share), so E keeps the whole of its budget and no reference output changes; everything then
holds with probability >= 1 - delta. A number in (0, 1): delta_2 = share * delta and E gets the rest, so
the reference intervals widen slightly.

Both options must be fixed before the data. With the extension on, every statement of the method (bounds
refuted by empty intervals, valid points, values) holds on E and E2 together. With tight_share None the
reference run and the extended run share E, so reporting both is free; with a share, choosing between two
runs after seeing them costs up to delta * (1 + share). Refereed by honest_inference_claude, 2026-12-06.
"""

from dataclasses import dataclass

from scm_to_mdp.assumption_curve.level import OwnCellsLevel, unspent_share


@dataclass(frozen=True)
class Extensions:
    tight_intervals: bool = False
    tight_share: float | None = None

    def __post_init__(self):
        if self.tight_share is not None and not 0 < self.tight_share < 1:
            raise ValueError("tight_share must be in (0, 1) or None")

    def split(self, delta: float, n_inputs: int) -> tuple[float, float]:
        """(the budget of the reference event E, the budget of E2)."""
        if not self.tight_intervals:
            return delta, 0.0
        if self.tight_share is None:
            return delta, delta * unspent_share(n_inputs)
        return delta * (1 - self.tight_share), delta * self.tight_share

    def tight_level(self, data, delta: float):
        _, second = self.split(delta, len(data.cards))
        return OwnCellsLevel(list(data.cards), data.target_cards, second) if second > 0 else None
