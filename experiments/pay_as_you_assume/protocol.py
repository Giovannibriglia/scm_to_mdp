"""The protocol of the paper's experiments (Pay as You Assume), shared by every script of this folder.

It is Simao & Spaan's (IJCAI 2019, Sec. 5): discount 0.99; the logging policy pi_b(a | s) proportional to
exp(Q*(s, a) / tau), tau = 2 (Taxi, Stock Trading) and 3 (SysAdmin); their horizons and their Table 1
parameters. Deviations that remain (structure_learning_claude's audit, 2026-12-08): values are computed
exactly (theirs: the mean of 1,000 sampled returns); batches are given in transitions (trajectories =
transitions / horizon); at least two episodes are logged; our Stock Trading has 7 actions (Strehl et al.
2007 describe 4).

Every arm is evaluated at the start distribution: its certified number ("promise"), the true value of its
policy and the return of the first `horizon` steps (their evaluation).
"""

import time

import numpy as np

from scm_to_mdp.envs.chemistry import Chemistry
from scm_to_mdp.envs.coffee import Coffee
from scm_to_mdp.envs.drone import Drone
from scm_to_mdp.envs.frozen_lake import FrozenLake
from scm_to_mdp.envs.sepsis import Sepsis
from scm_to_mdp.envs.stock_trading import StockTrading
from scm_to_mdp.envs.synthetic import TableFMDP
from scm_to_mdp.envs.sysadmin import SysAdmin
from scm_to_mdp.envs.taxi import Taxi
from scm_to_mdp.solving import recursive_robust_vi, value_iteration

GAMMA, DELTA = 0.99, 0.05
# domain -> (environment, horizon, SL-SPIBB's m and eps and flat SPIBB's m: Simao & Spaan, Table 1)
DOMAINS = {
    "SysAdmin 9": (lambda: SysAdmin(9, 0, topology="bidirectional"), 40, 10, 0.2, 100),
    "Stock Trading 3x2": (lambda: StockTrading(3, 2, 0), 40, 20, 0.3, 10),
    "Taxi": (lambda: Taxi("deterministic", 0), 200, 20, 0.01, 10),
}
TAU = {"SysAdmin 9": 3.0, "Stock Trading 3x2": 2.0, "Taxi": 2.0}  # the temperature of the logging policy
MAIN = tuple(DOMAINS)  # Simao & Spaan's three domains

# The further domains (ours; none has a hidden variable, so the next values are independent given the
# inputs). Same tuple; SL-SPIBB's parameters are SysAdmin's. Their logging policy is half the softmax at
# tau = 2 and half uniform (UNIFORM_SHARE), so that every action is logged in domains with many actions.
VITALS = ("hr", "sysbp", "o2")
VITALS = ("hr", "sysbp", "o2")
EXTRA = {
    "Coffee + snack": (lambda: Coffee("coffee+snack", 0), 40),
    "Chemistry 6": (lambda: Chemistry(1.0, 0, n_objects=6, n_colours=3, max_parents=2), 40),
    "Sepsis 3": (lambda: Sepsis("custom", 0, vitals=VITALS, diabetes=True, hide_diabetes=False), 40),
    "Frozen Lake 4x4, 2 agents": (lambda: FrozenLake("4x4", 2, 0, slippery=True, axes="independent"), 100),
    "Drone 3x3, 2 drones": (lambda: Drone(3, 2, 0), 100),
    "Random FMDP 0": (lambda: TableFMDP.random(seed=0), 40),
    "Random FMDP 1": (lambda: TableFMDP.random(seed=1), 40),
    "Random FMDP 2": (lambda: TableFMDP.random(seed=2), 40),
    "Distractors 0": (lambda: TableFMDP.distractors(0), 40),
    "Distractors 2": (lambda: TableFMDP.distractors(2), 40),
    "Distractors 4": (lambda: TableFMDP.distractors(4), 40),
    "Hard cases": (lambda: TableFMDP.hard(), 40),
}  # fmt: skip
DOMAINS |= {name: (make, horizon, 10, 0.2, 100) for name, (make, horizon) in EXTRA.items()}
TAU |= dict.fromkeys(EXTRA, 2.0)
UNIFORM_SHARE = dict.fromkeys(MAIN, 0.0) | dict.fromkeys(EXTRA, 0.5)


def horizon_value(P, reward, policy, horizon: int) -> np.ndarray:
    """The expected discounted return of the first `horizon` steps, per state (their evaluation)."""
    probs = policy if policy.ndim == 2 else np.eye(P.shape[1])[policy]
    R = (probs * reward.R).sum(1) if reward.R.ndim == 2 else reward.R
    Ppi = (probs[:, :, None] * P).sum(1)
    V = np.zeros(len(P))
    for _ in range(horizon):
        V = (probs * (reward.R + P @ reward.backup(V, GAMMA))).sum(1)
    del R, Ppi
    return V


def setup(domain: str, n: int, seed: int):
    make, horizon, *_ = DOMAINS[domain]
    env = make()
    truth = env.ground_truth()
    env.rng = np.random.default_rng(10_000)
    meta = truth.learner_spec.read(env.sample(200, 20, "random"))
    env_actions = truth.actions_of(meta)
    P = env.P[:, env_actions]
    best = value_iteration.solve(P, meta.reward, GAMMA)
    Q = meta.reward.R + P @ meta.reward.backup(best.V, GAMMA)
    logits = (Q - Q.max(axis=1, keepdims=True)) / TAU[domain]
    pi_b = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    share = UNIFORM_SHARE[domain]
    pi_b = (1 - share) * pi_b + share / pi_b.shape[1]
    table = np.zeros((len(meta.B), env.n_actions))
    table[:, env_actions] = pi_b
    env.rng = np.random.default_rng(seed)
    data = truth.learner_spec.read(env.sample(max(n // horizon, 2), horizon, table))
    if not (np.array_equal(data.B, meta.B) and np.array_equal(data.actions, meta.actions)):
        raise RuntimeError("the logged data do not contain every action of the domain")
    S, K = len(data.B), len(data.actions)
    true_factors = env.next_distributions(np.repeat(data.B, K, axis=0), np.tile(env_actions, S))
    parents = {v: tuple(x for x in data.inputs if x in truth.true_parents[v]) for v in data.state_vars}
    uniform = np.full(pi_b.shape, 1 / K)
    value = lambda pol: float(truth.start @ value_iteration.policy_value(P, data.reward, pol, GAMMA))  # noqa: E731
    ret = lambda pol: float(truth.start @ horizon_value(P, data.reward, pol, horizon))  # noqa: E731
    return {"env": env, "truth": truth, "data": data, "P": P, "pi_b": pi_b, "parents": parents,
            "true_factors": true_factors.reshape(S, K, len(data.state_vars), -1), "start": truth.start,
            "horizon": horizon, "optimum": float(truth.start @ best.V), "random": value(uniform),
            "logger": value(pi_b), "optimum return": ret(best.pi), "random return": ret(uniform),
            "logger return": ret(pi_b)}  # fmt: skip


def evaluate(ctx, solution, certified: bool) -> dict:
    data, P = ctx["data"], ctx["P"]
    policy = solution.probs if solution.probs is not None else solution.pi
    true = value_iteration.policy_value(P, data.reward, policy, GAMMA)
    acting = ~data.reward.terminal.astype(bool)
    out = {"promise": float(ctx["start"] @ solution.V), "true value": float(ctx["start"] @ true),
           "worse than logger": bool(ctx["start"] @ true < ctx["logger"] - 1e-9),
           "held": bool((solution.V[acting] <= true[acting] + 1e-6).all())}  # fmt: skip
    if certified:
        out["sound at start"] = bool(out["promise"] <= out["true value"] + 1e-6)
        out["sound in acting states"] = bool((solution.V[acting] <= true[acting] + 1e-6).all())
    return out


def coverage(ctx, bounds) -> dict:
    cards, t = ctx["data"].state_cards, ctx["true_factors"]
    inside, width = [], []
    for i, c in enumerate(cards):
        lo, hi, p = bounds.lo[:, :, i, :c], bounds.hi[:, :, i, :c], t[:, :, i, :c]
        inside.append(((lo <= p + 1e-9) & (p <= hi + 1e-9)).all(-1))
        width.append((hi - lo).mean())
    inside = np.stack(inside, -1)
    return {
        "truth inside": bool(inside.all()),
        "rows outside": float(1 - inside.mean()),
        "width": float(np.mean(width)),
    }


def returns(ctx, solution) -> dict:
    policy = solution.probs if solution.probs is not None else solution.pi
    got = float(ctx["start"] @ horizon_value(ctx["P"], ctx["data"].reward, policy, ctx["horizon"]))
    return {"return": got, "return below the logger": bool(got < ctx["logger return"] - 1e-9)}


def robust_arm(ctx, name, bounds, **extra) -> dict:
    """One arm: the robust policy of `bounds` (the recursive planner), its promise, true value and return."""
    t0 = time.perf_counter()
    solution = recursive_robust_vi.solve(bounds, GAMMA)
    return {"arm": name, **evaluate(ctx, solution, True), **returns(ctx, solution), **coverage(ctx, bounds),
            "solve seconds": time.perf_counter() - t0, **extra}  # fmt: skip
