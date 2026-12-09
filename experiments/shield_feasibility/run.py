"""shield_feasibility: how small a failure threshold could a causal shield promise? (S8, S9; exploratory)

A shield lets a model-free learner plan for the reward and uses the learned interval model only to
block unsafe actions. The robust budget shield of Hamel-De le Court, Badings, Abate, Belardinelli,
Fabiano, "Robust Shielding for Safe Reinforcement Learning" (arXiv:2606.00270, 2026; Def. 6-7,
Thm 1 and 3) needs a function beta with beta = 1 on the failure states and

    min_a max_{P in set(s, a)} E_P[beta(s')] <= beta(s)        elsewhere,

and it can promise "the run fails with probability <= p" only for p >= beta(start). This script
computes that smallest threshold on the box interval MDP of the TRUE graph (S4 Clopper-Pearson
intervals at delta = DELTA, S7 box), with the failure states KNOWN (robustness.failure_states: a
terminal state that pays less than the best terminal state), for a uniform logger and one seed:

    beta_below      the least fixed point, by value iteration from 0 (nature maximises the failure
                    probability, the agent minimises it); an under-estimate until it has converged
    beta_above      the same iteration from 1: every iterate is a sound upper bound; equal to
                    beta_below when both have converged
    beta_H          the same within H steps (a bounded horizon)
    true            the smallest failure probability under the true observed kernel
    closure         the variables the failure label reads, closed under the true parents: the
                    states a graph-derived safety abstraction would keep (all of them in Sepsis
                    and Drone, so these domains show no abstraction gain)

What it does NOT do: build the shield, learn the failure label or the reward, restrict the model
to the closure, or run a model-free learner. The numbers are a feasibility check, not a result of
the paper. Printed, nothing is written to disk.

    .venv/bin/python experiments/shield_feasibility/run.py          # about 3 minutes
    SMOKE=1 .venv/bin/python experiments/shield_feasibility/run.py  # Sepsis, 3 vitals, 1,000 transitions
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/: domains.py

import domains  # noqa: E402

from scm_to_mdp.compilation import product_bounds  # noqa: E402
from scm_to_mdp.core import Graph  # noqa: E402
from scm_to_mdp.data import first_transitions  # noqa: E402
from scm_to_mdp.robustness import failure_states  # noqa: E402
from scm_to_mdp.scm_learning import nbn_intervals  # noqa: E402
from scm_to_mdp.solving.robust_vi import Nature  # noqa: E402
from scm_to_mdp.tool.grid import Policy, collect_with  # noqa: E402

DELTA = 0.05  # confidence of the interval sets, as in clear27
HORIZON = 50  # the bounded horizon of beta_H
SEED = 0
SMOKE = os.environ.get("SMOKE") == "1"
CASES = (("sepsis", 3, "observed"),) if SMOKE else (
    ("sepsis", 3, "observed"), ("sepsis", 4, "observed"), ("drone", "4-1", "gust"), ("drone", "6-1", "gust"),
)  # fmt: skip
N_TRANSITIONS = (1_000,) if SMOKE else (1_000, 10_000, 100_000)


def reach(step, failure: np.ndarray, terminal: np.ndarray, start: float, sweeps: int = 20_000,
          tol: float = 1e-10) -> tuple[np.ndarray, int]:  # fmt: skip
    """([S] the fixed point of f = 1 on failure, 0 on the other terminal states, min_a step(f) elsewhere,
    iterated from the constant `start`; the sweeps it took). step(f) is [S, K]: nature's E[f(s')]."""
    f = np.where(failure, 1.0, np.where(terminal, 0.0, start))
    done = 0
    for _ in range(sweeps):
        g = np.where(failure, 1.0, np.where(terminal, 0.0, step(f).min(1)))
        change, f, done = np.abs(g - f).max(), g, done + 1
        if change < tol:
            break
    return f, done


def closure(parents: dict, seeds: list[str], state_vars: set[str]) -> set[str]:
    """The state variables in `seeds` and all their ancestors among the state variables."""
    kept, todo = set(), list(seeds)
    while todo:
        v = todo.pop()
        if v not in kept:
            kept.add(v)
            todo += [p.rstrip("'") for p in parents[v] if p.rstrip("'") in state_vars]
    return kept


def label_reads(B: np.ndarray, failure: np.ndarray, state_vars: list[str]) -> list[str]:
    """The variables whose value changes whether some state is a failure state."""
    reads = []
    for i, v in enumerate(state_vars):
        rest = [tuple(np.delete(b, i)) for b in B]
        if len(set(zip(rest, failure, strict=True))) > len(set(rest)):
            reads.append(v)
    return reads


def main() -> None:
    warnings.filterwarnings("ignore")
    for name, size, knob in CASES:
        d = domains.DOMAINS[name]
        env = d.make_env(size, knob, SEED)
        truth = env.ground_truth()
        spec = truth.learner_spec
        table = collect_with(Policy("uniform"), d.gamma, d.horizon, env, max(N_TRANSITIONS))
        full = spec.read(table)
        parents = truth.parents_in(full)
        failure = failure_states(full.reward)
        terminal = np.asarray(full.reward.terminal, dtype=bool)
        reads = label_reads(full.B, failure, full.state_vars)
        kept = closure(parents, reads, set(full.state_vars))
        start = np.bincount(truth.observed_index(), weights=truth.start, minlength=len(full.B))
        kernel = truth.observed_kernel()[:, truth.actions_of(full)]  # [S, K, S] the true observed kernel
        true, _ = reach(kernel.__matmul__, failure, terminal, 0.0)
        sizes = f"{len(full.B)} states, {int(failure.sum())} failure states"
        kept_share = f"closure {len(kept)}/{len(full.state_vars)} variables"
        print(f"\n{name} {size}: {sizes}; the label reads {reads}; {kept_share}; true {start @ true:.4f}")
        for n in N_TRANSITIONS:
            data = spec.read(first_transitions(table, n))
            mdp = product_bounds.compile(nbn_intervals.learn(data, Graph(parents), delta=DELTA))
            worst = Nature(mdp, "cooperative")  # nature maximises the failure probability
            below, k_below = reach(worst.expectation, failure, terminal, 0.0)
            above, k_above = reach(worst.expectation, failure, terminal, 1.0)
            within = np.where(failure, 1.0, 0.0)
            for _ in range(HORIZON):
                within = np.where(failure, 1.0, np.where(terminal, 0.0, worst.expectation(within).min(1)))
            print(f"  n = {n:>7}: beta_below {start @ below:.4f} ({k_below} sweeps), beta_above "
                  f"{start @ above:.4f} ({k_above}), beta_{HORIZON} {start @ within:.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
