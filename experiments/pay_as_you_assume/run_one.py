"""One run of the paper's comparison (Pay as You Assume) on the protocol of protocol.py: one domain, number
of transitions, seed and group of arms, all on the same logged data. Prints one JSON line. The in-degree d
given to SL-SPIBB is the true one (their paper does not state it), and so is the logging policy.

Groups (one process each):
    merged   our method (discovery/certified_parents.py, scm_learning/hull_intervals.py) at the default
             bounds, and its ablations on the same data: without the second intervals, pair rule only,
             pooled rule only. ("merged", "recommended" and "tests" are the names of the saved records.)
    spibb    Simao & Spaan's SL-SPIBB given the true in-degree and the true logger, with the rule of their
             Sec. 5.2 ("configurations observed at least once") and with the strict rule; the same with the
             estimated logger; Factored SPIBB on the true graph and flat SPIBB (true logger)
    oracle   per-graph intervals on the true graph (Schnitzer, Abate & Parker 2026 style), robust policy
    sens     our method with other test levels and other largest tested sizes
    safe     our logger mode (solving/logger_safe.py)
    lagonly  the route of F. Madaleno's note: lag-only DYNOTEARS on a first batch, per-graph intervals on a
             second batch; and the same learner with intervals on the same data
"""

import dataclasses
import json
import resource
import sys
import time

import numpy as np
from protocol import DELTA, DOMAINS, GAMMA, evaluate, horizon_value, returns, robust_arm, setup

from scm_to_mdp.baselines import spibb
from scm_to_mdp.data import split_episodes
from scm_to_mdp.discovery import certified_parents
from scm_to_mdp.scm_learning import graph_intervals
from scm_to_mdp.scm_learning.hull_intervals import HullIntervals, kappa_label
from scm_to_mdp.solving import logger_safe, value_iteration


def group_merged(ctx, level: float = 0.05, max_bound=None, ablations: bool = True):
    data, parents = ctx["data"], ctx["parents"]
    true_k = tuple(len(parents[v]) for v in data.state_vars)
    names = [set(parents[v]) for v in data.state_vars]
    arms, info = [], {"true in-degrees": list(true_k)}

    def add(name, structure, seconds, tight=True):
        kappa, per_variable, floors = structure.default, structure.info, structure.floors
        bounds, empty = HullIntervals(structure, tight=tight).bounds(kappa)
        holds = all(k is None or k >= t for k, t in zip(kappa, true_k, strict=True))
        inside = [
            None if "set" not in x else t <= set(x["set"]) for x, t in zip(per_variable, names, strict=True)
        ]
        arms.append(robust_arm(ctx, name, bounds, kappa=kappa_label(kappa), empty=empty, **{
            "assumption holds": holds, "floors": list(floors), "recommended": list(kappa),
            "floors exact": [f == t for f, t in zip(floors, true_k, strict=True)],
            "floors above the truth": int(sum(f is not None and f > t for f, t in zip(floors, true_k, strict=True))),
            "pair lower bounds": [x["pair"] for x in per_variable],
            "pooled lower bounds": [x["pooled"] for x in per_variable],
            "recommended set contains the true parents": inside, "discovery seconds": seconds}))  # fmt: skip

    t0 = time.perf_counter()
    structure = certified_parents.fit(data, DELTA, max_bound=max_bound, level=level)
    full_seconds = time.perf_counter() - t0
    add("merged", structure, full_seconds)
    if ablations:
        add("merged, no tight intervals", structure, full_seconds, tight=False)
        t0 = time.perf_counter()
        other = certified_parents.fit(data, DELTA, max_bound=max_bound, level=level, pooled=False,
                                      pair_result=structure.pair_result)  # fmt: skip
        add("merged, pair tests only", other, full_seconds + time.perf_counter() - t0)
        t0 = time.perf_counter()
        other = certified_parents.fit(data, DELTA, max_bound=max_bound, level=level, pair=False)
        add("merged, pooled test only", other, time.perf_counter() - t0)
    return arms, info


def group_spibb(ctx, domain: str):
    data, parents = ctx["data"], ctx["parents"]
    _, _, m_sl, eps, m_flat = DOMAINS[domain]
    n = len(data.state_vars)
    d_true = max(sum(x in data.state_vars for x in ps) for ps in parents.values())
    arms = []

    def add(name, model, seconds, true_logger=True):
        if true_logger:
            model = dataclasses.replace(model, behaviour=ctx["pi_b"])
        t0 = time.perf_counter()
        solution = spibb.solve(model, GAMMA)
        arms.append({"arm": name, **evaluate(ctx, solution, False), **returns(ctx, solution),
                     "bootstrapped share": float(model.bootstrapped.mean()),
                     "model seconds": seconds, "solve seconds": time.perf_counter() - t0})  # fmt: skip

    rules = ((True, "observed configurations"), (False, "strict counts"))
    if len(data.df) > 40_000:  # the largest size: one structure learner only (each takes minutes there)
        rules = rules[:1]
    for observed, label in rules:
        t0 = time.perf_counter()
        model = spibb.sl_model(
            data, d=min(d_true, n), m=m_sl, eps=eps, behaviour="mle", observed_only=observed
        )
        seconds = time.perf_counter() - t0
        add(f"SL-SPIBB, true logger ({label})", model, seconds)
        add(f"SL-SPIBB, estimated logger ({label})", model, seconds, true_logger=False)
    t0 = time.perf_counter()
    add("Factored SPIBB, true graph, true logger", spibb.factored_model(data, parents, m=m_sl, behaviour="mle"),
        time.perf_counter() - t0)  # fmt: skip
    t0 = time.perf_counter()
    add(
        "flat SPIBB, true logger", spibb.flat_model(data, m=m_flat, behaviour="mle"), time.perf_counter() - t0
    )
    return arms, {"d given": d_true}


def group_slvariant(ctx, domain: str):
    """Their SL-SPIBB with one change, made because our copy as written falls below the logger on SysAdmin
    with much data while their Figure 2 does not: a (state, action) pair the structure learner cannot settle
    keeps the flat estimate of its row (as Factored and flat SPIBB do for their own unknown pairs), where
    their Algorithm 3 makes it absorbing. The policy still copies the logger on those pairs."""
    data, parents = ctx["data"], ctx["parents"]
    _, _, m_sl, eps, m_flat = DOMAINS[domain]
    d_true = max(sum(x in data.state_vars for x in ps) for ps in parents.values())
    t0 = time.perf_counter()
    model = spibb.sl_model(data, d=min(d_true, len(data.state_vars)), m=m_sl, eps=eps, behaviour="mle",
                           observed_only=True)  # fmt: skip
    flat = spibb.flat_model(data, m=m_flat, behaviour="mle")
    P = np.where(model.bootstrapped[:, :, None], flat.P, model.P)
    model = dataclasses.replace(model, P=P, behaviour=ctx["pi_b"])
    seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    solution = spibb.solve(model, GAMMA)
    arm = {"arm": "SL-SPIBB, true logger, unknown pairs keep the flat estimate", **evaluate(ctx, solution, False),
           **returns(ctx, solution), "bootstrapped share": float(model.bootstrapped.mean()),
           "model seconds": seconds, "solve seconds": time.perf_counter() - t0}  # fmt: skip
    return [arm], {"d given": d_true}


def group_safe(ctx):
    """Our logger mode: discovery by the pooled test (the ablation shows the pair tests add little), the
    intervals at the recommended bounds and with no assumption, then the policy that moves away from the
    TRUE logger only where the intervals certify it (solving/logger_safe.py)."""
    data, parents = ctx["data"], ctx["parents"]
    true_k = tuple(len(parents[v]) for v in data.state_vars)
    structure = certified_parents.fit(data, DELTA, pair=False)
    intervals, kappa = HullIntervals(structure), structure.default
    base = horizon_value(ctx["P"], data.reward, ctx["pi_b"], ctx["horizon"])
    exact = value_iteration.policy_value(ctx["P"], data.reward, ctx["pi_b"], GAMMA)
    arms = []
    for name, vector in (("recommended bounds", kappa), ("no assumption", (None,) * len(kappa))):
        bounds, _ = intervals.bounds(vector)
        t0 = time.perf_counter()
        solution = logger_safe.solve(bounds, GAMMA, ctx["pi_b"], rounds=2)
        true = value_iteration.policy_value(ctx["P"], data.reward, solution.probs, GAMMA)
        got = horizon_value(ctx["P"], data.reward, solution.probs, ctx["horizon"])
        holds = all(k is None or k >= t for k, t in zip(vector, true_k, strict=True))
        arms.append({"arm": f"merged, logger mode ({name})", **evaluate(ctx, solution, True),
                     **returns(ctx, solution), "assumption holds": holds, "kappa": kappa_label(vector),
                     "value below the logger in some state": bool((true < exact - 1e-6).any()),
                     "return below the logger in some state": bool((got < base - 1e-6).any()),
                     "probability moved": float(np.abs(solution.probs - ctx["pi_b"]).sum(1).mean() / 2),
                     "solve seconds": time.perf_counter() - t0})  # fmt: skip
    return arms, {}


def group_oracle(ctx):
    bounds = graph_intervals.learn(ctx["data"], ctx["parents"], DELTA, "cp_fixed")
    return [
        robust_arm(ctx, "per-graph intervals, true graph (oracle)", bounds, **{"assumption holds": True})
    ], {}


def group_lagonly(ctx):
    """The route of F. Madaleno's note on lag-only DYNOTEARS (a lasso per next-state variable, then a
    threshold; Sec. 4 of the note): the graph from a first batch, per-graph intervals from an independent
    second batch, delta / 2 each. Here the batches are the first and the second half of the episodes, the
    estimator is the pipeline's DYNOTEARS without same-step edges with its default penalty and threshold
    (discovery/dynotears.py; the note's penalty needs a noise scale and a minimum edge strength that these
    discrete domains do not give), and the intervals are valid at random visit counts. The note's theorem
    assumes a linear model with independent samples, which these domains do not satisfy: the arm shows the
    route, not the theorem. Also: the same graph learner with intervals on the same data (no split)."""
    from scm_to_mdp.discovery import dynotears
    from scm_to_mdp.selection import bic_best

    data, parents = ctx["data"], ctx["parents"]
    arms = []

    def graph_of(batch):
        learned = bic_best.select(dynotears.fit(batch, same_step=False), batch).parents
        return {v: tuple(x for x in data.inputs if x in learned[v]) for v in data.state_vars}

    def add(name, graph, bounds, seconds):
        missed = sum(len(set(parents[v]) - set(graph[v])) for v in data.state_vars)
        extra = sum(len(set(graph[v]) - set(parents[v])) for v in data.state_vars)
        arms.append(robust_arm(ctx, name, bounds, **{"assumption holds": missed == 0, "missed edges": missed,
                                                     "extra edges": extra, "discovery seconds": seconds}))  # fmt: skip

    t0 = time.perf_counter()
    first, second = split_episodes(data, 0.5)
    graph = graph_of(first)
    seconds = time.perf_counter() - t0
    add(
        "lag-only DYNOTEARS, two batches",
        graph,
        graph_intervals.learn(second, graph, DELTA / 2, "time_uniform"),
        seconds,
    )
    t0 = time.perf_counter()
    graph = graph_of(data)
    seconds = time.perf_counter() - t0
    add(
        "lag-only DYNOTEARS, same data", graph, graph_intervals.learn(data, graph, DELTA, "cp_fixed"), seconds
    )
    return arms, {}


def group_sens(ctx):
    arms = []
    for level in (0.01, 0.2):
        got, _ = group_merged(ctx, level=level, ablations=False)
        arms += [{**a, "arm": f"merged, level {level}"} for a in got]
    for cap in (3, 4):
        got, _ = group_merged(ctx, max_bound=cap, ablations=False)
        arms += [{**a, "arm": f"merged, largest size {cap}"} for a in got]
    return arms, {}


def main(domain: str, n: int, seed: int, group: str):
    ctx = setup(domain, n, seed)
    t0 = time.perf_counter()
    if group in ("spibb", "slvariant"):
        arms, info = {"spibb": group_spibb, "slvariant": group_slvariant}[group](ctx, domain)
    else:
        arms, info = {
            "merged": group_merged,
            "ours": lambda ctx: group_merged(ctx, ablations=False),
            "oracle": group_oracle,
            "sens": group_sens,
            "lagonly": group_lagonly,
            "safe": group_safe,
        }[group](ctx)
    keys = ("optimum", "logger", "random", "optimum return", "logger return", "random return", "horizon")
    record = {"domain": domain, "transitions": n, "logged": len(ctx["data"].df), "seed": seed, "group": group,
              "arms": arms, **{k: ctx[k] for k in keys}, "states": len(ctx["data"].B),
              "seconds": time.perf_counter() - t0,
              "peak MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3),
              **info}  # fmt: skip
    print(json.dumps(record))


if __name__ == "__main__":
    main(sys.argv[1], int(float(sys.argv[2])), int(sys.argv[3]), sys.argv[4])
