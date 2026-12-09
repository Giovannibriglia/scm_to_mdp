"""Optional: a policy that is never worse than a KNOWN logging policy, on the method's event (step S8).

The setting of safe policy improvement (Laroche, Trichelair & Tachet des Combes 2019; Simao & Spaan 2019):
the logging policy pi_b is given. With the factor intervals of a vector of bounds kappa (or of no
assumption), on the event of scm_learning/confidence_sequence.py and under the assumption of kappa:

1. Robust evaluation of pi_b with nature minimising and maximising gives V_lo <= V^{pi_b} <= V_hi, and
   Q_lo(s, a) <= Q^{pi_b}(s, a) <= Q_hi(s, a) (one more backup of V_lo and V_hi).
2. In every state, the probability that pi_b gives to an action a with Q_hi(s, a) <= Q_lo(s, a*) is moved to
   a* = argmax_a Q_lo(s, a). The new policy pi satisfies sum_a pi(a | s) Q^{pi_b}(s, a) >= V^{pi_b}(s) in
   every state, i.e. T^pi V^{pi_b} >= V^{pi_b}; applying the monotone operator T^pi again and again gives
   V^pi(s) >= V^{pi_b}(s) in every state (the step of the policy-iteration proof in Agarwal, Jiang, Kakade
   & Sun, Lemma 1.13, which holds for a stochastic pi and for the reward-on-arrival backup used here).
   No count threshold and no slack: where the data are thin nothing is certified and pi copies pi_b.
3. Steps 1-2 are repeated from pi (a known policy too). The event constrains the model only, so every round
   holds on it, and the chain V^{pi_r} >= ... >= V^{pi_1} >= V^{pi_b} holds in every state.

The returned lower bound is the robust value of the last policy: an absolute certificate as well.
Proposed by structure_learning_claude and refereed by agarwal_claude (2026-12-06); the argument is ours,
not from a paper. The reward must be known exactly.
"""

import numpy as np

from scm_to_mdp.core import FactorBounds, Solution
from scm_to_mdp.solving.recursive_robust_vi import backup, callbacks, compress


def _action_values(W, cards, per_block, rewards, n_states, n_actions, chunk, maximise):
    Q = np.empty((n_states, n_actions))
    for (s0, per_action), R in zip(per_block, rewards, strict=True):
        for a in range(n_actions):
            b, _ = backup(W, cards, per_action[a], maximise)
            Q[s0 : s0 + len(b), a] = R[:, a] + b
    return Q


def evaluate(probs, cards, per_block, rewards, leaf_of, discount, maximise, tolerance, max_iterations):
    """Robust evaluation of the stochastic policy probs [S, K]: (a valid bound on its value per state, the
    matching bound on its action values)."""
    S, K = probs.shape
    V, step = np.zeros(S), np.inf
    for _ in range(max_iterations):
        Q = _action_values(leaf_of(V), cards, per_block, rewards, S, K, None, maximise)
        new = (probs * Q).sum(1)
        step, V = float(np.abs(new - V).max()), new
        if step < tolerance:
            break
    sign = -1.0 if maximise else 1.0
    margin = 1e-9 * (1.0 + float(np.abs(V).max()))  # rounding of the last sweep, on the safe side
    bound = V - sign * (discount / (1 - discount) * step + margin)
    return bound, _action_values(leaf_of(bound), cards, per_block, rewards, S, K, None, maximise)


def certify(probs, cards, intervals_of, reward_of, leaf_of, discount, tolerance=1e-6, chunk=4096):
    """A lower bound per state on the value of the policy probs [S, K] under the given intervals (robust
    evaluation, nature minimising): the certificate of a policy that was planned under other intervals."""
    S = len(probs)
    blocks = [np.arange(s0, min(s0 + chunk, S)) for s0 in range(0, S, chunk)]
    per_block = [(int(b[0]), [compress(f, len(b)) for f in intervals_of(b)]) for b in blocks]
    rewards = [reward_of(b) for b in blocks]
    bound, _ = evaluate(probs, cards, per_block, rewards, leaf_of, discount, False, tolerance, 100_000)
    return bound


def improve_on_logger(
    logger: np.ndarray,
    cards: list[int],
    intervals_of,
    reward_of,
    leaf_of,
    discount: float,
    rounds: int = 8,
    tolerance: float = 1e-6,
    chunk: int = 4096,
    max_iterations: int = 100_000,
) -> dict:
    """logger [S, K]: the known logging policy. intervals_of, reward_of, leaf_of as in
    recursive_robust_vi.robust_vi. Returns {"probs": the improved policy, "bound": a lower bound on its
    value per state, "moved": the share of the logger's probability moved in the first round, "rounds":
    the rounds that changed it}."""
    probs = np.array(logger, float)
    S, K = probs.shape
    if not np.allclose(probs.sum(1), 1) or (probs < 0).any():
        raise ValueError("the logging policy needs one probability distribution per state")
    blocks = [np.arange(s0, min(s0 + chunk, S)) for s0 in range(0, S, chunk)]
    per_block = [(int(b[0]), [compress(f, len(b)) for f in intervals_of(b)]) for b in blocks]
    rewards = [reward_of(b) for b in blocks]
    args = (cards, per_block, rewards, leaf_of, discount)
    moved, used = None, 0
    for _ in range(rounds):
        _, q_lo = evaluate(probs, *args, False, tolerance, max_iterations)
        _, q_hi = evaluate(probs, *args, True, tolerance, max_iterations)
        best = q_lo.argmax(1)
        certified = q_hi <= q_lo[np.arange(S), best][:, None]  # actions certainly not better than the best
        certified[np.arange(S), best] = False
        mass = (probs * certified).sum(1)
        if moved is None:
            moved = float(mass.mean())
        if mass.max() <= 1e-12:
            break
        probs = np.where(certified, 0.0, probs)
        probs[np.arange(S), best] += mass
        used += 1
    bound, _ = evaluate(probs, *args, False, tolerance, max_iterations)
    return {"probs": probs, "bound": bound, "moved": moved or 0.0, "rounds": used}


# ---- the pipeline's interface --------------------------------------------------------------------
def solve(bounds: FactorBounds, gamma: float, logger: np.ndarray, rounds: int = 8) -> Solution:
    """A policy never worse than the known logging policy `logger` [S, K] in any state (when the true factors
    are inside the intervals), and a lower bound on its value."""
    out = improve_on_logger(logger, list(bounds.cards), *callbacks(bounds, gamma), gamma, rounds=rounds)
    return Solution(out["bound"], out["probs"].argmax(1), probs=out["probs"], iterations=out["rounds"])


def certificate(bounds: FactorBounds, gamma: float, solution: Solution) -> np.ndarray:
    """A lower bound per state on the value of the policy of `solution` under `bounds`."""
    K = bounds.lo.shape[1]
    probs = solution.probs if solution.probs is not None else np.eye(K)[np.asarray(solution.pi)]
    return certify(probs, list(bounds.cards), *callbacks(bounds, gamma), gamma)
