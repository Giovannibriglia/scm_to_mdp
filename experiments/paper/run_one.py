"""One run of the comparison on Simao & Spaan's protocol (IJCAI 2019, Sec. 5): discount 0.99; the logging
policy pi_b(a | s) proportional to exp(Q*(s, a) / tau), tau = 2 (Taxi, Stock Trading) and 3 (SysAdmin);
their horizons; their Table 1 parameters; the TRUE logging policy given to their method. Prints one JSON
line. Deviations from their paper that remain (structure_learning_claude's audit, 2026-12-08): values are
computed exactly (theirs: the mean of 1,000 sampled returns); batches are given in transitions (trajectories
= transitions / horizon); at least two episodes are logged; our Stock Trading has 7 actions (Strehl et al.
2007 describe 4); the in-degree d given to their method is the true one (their paper does not state it).

Groups (one process each):
    merged   our method (tool/curve_arms.fit_merged) at the recommended bounds, and its ablations on the
             same data: without the tight intervals, pair tests only, pooled test only
    spibb    Simao & Spaan's SL-SPIBB given the true in-degree and the true logger, with the rule of their
             Sec. 5.2 ("configurations observed at least once") and with the strict rule; the same with the
             estimated logger; Factored SPIBB on the true graph and flat SPIBB (true logger)
    oracle   per-graph intervals on the true graph (Schnitzer, Abate & Parker 2026 style), robust policy
    sens     our method with other test levels and other largest tested sizes
    lagonly  the route of F. Madaleno's note: lag-only DYNOTEARS on a first batch, per-graph intervals on a
             second batch; and the same learner with intervals on the same data
"""

import dataclasses
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "three_way"))
import run_one as ro  # noqa: E402

from scm_to_mdp.assumption_curve.intervals import FactorBank  # noqa: E402
from scm_to_mdp.baselines import spibb  # noqa: E402
from scm_to_mdp.solving import value_iteration  # noqa: E402
from scm_to_mdp.tool import curve_arms as ca  # noqa: E402

GAMMA, DELTA = 0.99, 0.05
ro.GAMMA = GAMMA
TAU = {"SysAdmin 9": 3.0, "Stock Trading 3x2": 2.0, "Taxi": 2.0}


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
    make, horizon, *_ = ro.DOMAINS[domain]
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


def returns(ctx, solution) -> dict:
    policy = solution.probs if solution.probs is not None else solution.pi
    got = float(ctx["start"] @ horizon_value(ctx["P"], ctx["data"].reward, policy, ctx["horizon"]))
    return {"return": got, "return below the logger": bool(got < ctx["logger return"] - 1e-9)}


def robust_arm(ctx, name, bounds, **extra) -> dict:
    t0 = time.perf_counter()
    solution = ca.solve(bounds, ctx["data"], "recursive", GAMMA)
    return {"arm": name, **ro.evaluate(ctx, solution, True), **returns(ctx, solution), **ro.coverage(ctx, bounds),
            "solve seconds": time.perf_counter() - t0, **extra}  # fmt: skip


def group_merged(ctx, level: float = 0.05, max_bound=None, ablations: bool = True):
    data, parents = ctx["data"], ctx["parents"]
    true_k = tuple(len(parents[v]) for v in data.state_vars)
    names = [set(parents[v]) for v in data.state_vars]
    arms, info = [], {"true in-degrees": list(true_k)}

    def add(name, curve, kappa, per_variable, seconds, bank=None):
        if bank is not None:
            curve = dataclasses.replace(curve, bank=bank)
        bounds, empty = ca.bounds_at(curve, kappa)
        holds = all(k is None or k >= t for k, t in zip(kappa, true_k, strict=True))
        inside = [
            None if "set" not in x else t <= set(x["set"]) for x, t in zip(per_variable, names, strict=True)
        ]
        arms.append(robust_arm(ctx, name, bounds, kappa=ca.json_kappa(kappa), empty=empty, **{
            "assumption holds": holds, "floors": list(curve.floors), "recommended": list(kappa),
            "floors exact": [f == t for f, t in zip(curve.floors, true_k, strict=True)],
            "floors above the truth": int(sum(f is not None and f > t for f, t in zip(curve.floors, true_k, strict=True))),
            "pair lower bounds": [x["pair"] for x in per_variable],
            "pooled lower bounds": [x["pooled"] for x in per_variable],
            "recommended set contains the true parents": inside, "discovery seconds": seconds}))  # fmt: skip

    t0 = time.perf_counter()
    curve, kappa, per_variable = ca.fit_merged(data, DELTA, max_bound=max_bound, level=level)
    full_seconds = time.perf_counter() - t0
    add("merged", curve, kappa, per_variable, full_seconds)
    if ablations:
        plain = FactorBank(curve.bank.data, curve.structures, curve.bank.level, curve.bank.cache)
        add("merged, no tight intervals", curve, kappa, per_variable, full_seconds, bank=plain)
        t0 = time.perf_counter()
        other, k2, pv2 = ca.fit_merged(data, DELTA, max_bound=max_bound, level=level, pooled=False,
                                       pair_result=curve.pair_result)  # fmt: skip
        add("merged, pair tests only", other, k2, pv2, full_seconds + time.perf_counter() - t0)
        t0 = time.perf_counter()
        other, k3, pv3 = ca.fit_merged(data, DELTA, max_bound=max_bound, level=level, pair=False)
        add("merged, pooled test only", other, k3, pv3, time.perf_counter() - t0)
    return arms, info


def group_spibb(ctx, domain: str):
    data, parents = ctx["data"], ctx["parents"]
    _, _, m_sl, eps, m_flat = ro.DOMAINS[domain]
    n = len(data.state_vars)
    d_true = max(sum(x in data.state_vars for x in ps) for ps in parents.values())
    arms = []

    def add(name, model, seconds, true_logger=True):
        if true_logger:
            model = dataclasses.replace(model, behaviour=ctx["pi_b"])
        t0 = time.perf_counter()
        solution = spibb.solve(model, GAMMA)
        arms.append({"arm": name, **ro.evaluate(ctx, solution, False), **returns(ctx, solution),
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
    _, _, m_sl, eps, m_flat = ro.DOMAINS[domain]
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
    arm = {"arm": "SL-SPIBB, true logger, unknown pairs keep the flat estimate", **ro.evaluate(ctx, solution, False),
           **returns(ctx, solution), "bootstrapped share": float(model.bootstrapped.mean()),
           "model seconds": seconds, "solve seconds": time.perf_counter() - t0}  # fmt: skip
    return [arm], {"d given": d_true}


def group_safe(ctx):
    """Our logger mode: discovery by the pooled test (the ablation shows the pair tests add little), the
    intervals at the recommended bounds and with no assumption, then the policy that moves away from the
    TRUE logger only where the intervals certify it (assumption_curve/safe_improvement.py)."""
    data, parents = ctx["data"], ctx["parents"]
    true_k = tuple(len(parents[v]) for v in data.state_vars)
    curve, kappa, _ = ca.fit_merged(data, DELTA, pair=False)
    base = horizon_value(ctx["P"], data.reward, ctx["pi_b"], ctx["horizon"])
    exact = value_iteration.policy_value(ctx["P"], data.reward, ctx["pi_b"], GAMMA)
    arms = []
    for name, vector in (("recommended bounds", kappa), ("no assumption", (None,) * len(kappa))):
        bounds, _ = ca.bounds_at(curve, vector)
        t0 = time.perf_counter()
        solution = ca.solve_from_logger(bounds, data, ctx["pi_b"], GAMMA, rounds=2)
        true = value_iteration.policy_value(ctx["P"], data.reward, solution.probs, GAMMA)
        got = horizon_value(ctx["P"], data.reward, solution.probs, ctx["horizon"])
        holds = all(k is None or k >= t for k, t in zip(vector, true_k, strict=True))
        arms.append({"arm": f"merged, logger mode ({name})", **ro.evaluate(ctx, solution, True),
                     **returns(ctx, solution), "assumption holds": holds, "kappa": ca.json_kappa(vector),
                     "value below the logger in some state": bool((true < exact - 1e-6).any()),
                     "return below the logger in some state": bool((got < base - 1e-6).any()),
                     "probability moved": float(np.abs(solution.probs - ctx["pi_b"]).sum(1).mean() / 2),
                     "solve seconds": time.perf_counter() - t0})  # fmt: skip
    return arms, {}


def group_oracle(ctx):
    bounds = ca.graph_bounds(ctx["data"], ctx["parents"], DELTA, "cp_fixed")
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
    first, second = ca.split_episodes(data, 0.5)
    graph = graph_of(first)
    seconds = time.perf_counter() - t0
    add(
        "lag-only DYNOTEARS, two batches",
        graph,
        ca.graph_bounds(second, graph, DELTA / 2, "time_uniform"),
        seconds,
    )
    t0 = time.perf_counter()
    graph = graph_of(data)
    seconds = time.perf_counter() - t0
    add("lag-only DYNOTEARS, same data", graph, ca.graph_bounds(data, graph, DELTA, "cp_fixed"), seconds)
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
