"""One run of the three-way comparison (Simao & Spaan 2019; Schnitzer, Abate, Parker 2026; the assumption curve):
one domain, number of transitions, seed and arm group, all on the same logged data. Prints one JSON line.

Data: episodes from the start distribution, logged by a softmax policy over the optimal action values (as Simao
& Spaan, Sec. 5: a good stochastic baseline), horizon per domain. Everything is evaluated at the start
distribution: the certified number of an arm ("promise"), the true value of its policy, the logger's value.

Groups (one process each):
    ours       the assumption curve: tightest vector (lower bounds), the true in-degrees (oracle), no assumption;
               "fed" (discovery on the first half of the episodes, per-graph intervals on the second half) and
               "combined" (ours at delta / 2 intersected with fed at delta / 2)
    schnitzer  per-graph intervals (tool/curve_arms.graph_bounds) on the true graph (oracle), the DYNOTEARS
               graph, the true graph minus one parent per variable, and the full graph
    spibb      SL-SPIBB (Simao & Spaan, IJCAI 2019) with d = true - 1, true, true + 1 and all state variables;
               Factored SPIBB on the true graph (oracle); flat SPIBB
    plus       the assumption curve with its extensions: tight intervals; the policy that improves on the known
               logger where certified (tightest vector, no assumption, and d = the largest true in-degree)
    solvers    (small domains) our tightest and no-assumption intervals solved by box, McCormick, exact, recursive
"""

import dataclasses
import json
import resource
import sys
import time

import numpy as np

from scm_to_mdp.baselines import spibb
from scm_to_mdp.discovery import dynotears
from scm_to_mdp.envs.coffee import Coffee
from scm_to_mdp.envs.stock_trading import StockTrading
from scm_to_mdp.envs.sysadmin import SysAdmin
from scm_to_mdp.envs.taxi import Taxi
from scm_to_mdp.selection import bic_best
from scm_to_mdp.solving import value_iteration
from scm_to_mdp.tool import curve_arms as ca

DELTA, GAMMA, TEMPERATURE = 0.05, 0.95, 1.0
WIDTHS = (0.5, 1.0)  # group "hybrid": the largest summed interval width of a pair that is not copied
COMBINATIONS = False  # the fed and combined arms (section 3 of the notebook used True, at 20,000 and 100,000)
# domain -> (environment, horizon, SL-SPIBB's m and eps and flat SPIBB's m: Simao & Spaan, Table 1)
DOMAINS = {
    "SysAdmin 9": (lambda: SysAdmin(9, 0, topology="bidirectional"), 40, 10, 0.2, 100),
    "Stock Trading 3x2": (lambda: StockTrading(3, 2, 0), 40, 20, 0.3, 10),
    "Taxi": (lambda: Taxi("deterministic", 0), 200, 20, 0.01, 10),
    "SysAdmin 4": (lambda: SysAdmin(4, 0), 40, 10, 0.2, 100),
    "SysAdmin 5": (lambda: SysAdmin(5, 0), 40, 10, 0.2, 100),
    "Coffee": (lambda: Coffee("coffee", 0), 40, 10, 0.2, 100),
    "Stock Trading 2x2": (lambda: StockTrading(2, 2, 0), 40, 20, 0.3, 10),
}


def setup(domain: str, n: int, seed: int):
    make, horizon, *_ = DOMAINS[domain]
    env = make()
    truth = env.ground_truth()
    env.rng = np.random.default_rng(10_000)
    meta = truth.learner_spec.read(env.sample(200, 20, "random"))  # states, actions, reward only
    env_actions = truth.actions_of(meta)
    P = env.P[:, env_actions]  # [S, K, S]
    best = value_iteration.solve(P, meta.reward, GAMMA)
    Q = meta.reward.R + P @ meta.reward.backup(best.V, GAMMA)  # [S, K]
    scale = TEMPERATURE * max(float(Q.std(axis=1).mean()), 1e-9)
    logits = (Q - Q.max(axis=1, keepdims=True)) / scale
    pi_b = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)  # [S, K]: the logger
    table = np.zeros((len(meta.B), env.n_actions))
    table[:, env_actions] = pi_b
    env.rng = np.random.default_rng(seed)
    data = truth.learner_spec.read(env.sample(max(n // horizon, 2), horizon, table))
    if not (np.array_equal(data.B, meta.B) and np.array_equal(data.actions, meta.actions)):
        raise RuntimeError("the logged data do not contain every action of the domain")
    S, K = len(data.B), len(data.actions)
    true_factors = env.next_distributions(np.repeat(data.B, K, axis=0), np.tile(env_actions, S))
    parents = {v: tuple(x for x in data.inputs if x in truth.true_parents[v]) for v in data.state_vars}
    return {"env": env, "truth": truth, "data": data, "P": P, "pi_b": pi_b, "parents": parents,
            "true_factors": true_factors.reshape(S, K, len(data.state_vars), -1), "start": truth.start,
            "optimum": float(truth.start @ best.V),
            "random": float(truth.start @ value_iteration.policy_value(P, data.reward, np.full(pi_b.shape, 1 / pi_b.shape[1]), GAMMA)),
            "logger": float(truth.start @ value_iteration.policy_value(P, data.reward, pi_b, GAMMA))}  # fmt: skip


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


def interval_arm(ctx, name: str, bounds, solver: str = "recursive", **extra) -> dict:
    t0 = time.perf_counter()
    solution = ca.solve(bounds, ctx["data"], solver, GAMMA)
    return {"arm": name, "solver": solver, **evaluate(ctx, solution, True), **coverage(ctx, bounds),
            "solve seconds": time.perf_counter() - t0, **extra}  # fmt: skip


def group_ours(ctx) -> list:
    data, parents = ctx["data"], ctx["parents"]
    true_k = tuple(len(parents[v]) for v in data.state_vars)
    arms, t0 = [], time.perf_counter()
    curve = ca.fit(data, DELTA)
    seconds = time.perf_counter() - t0
    floors = tuple(curve.floors)
    info = {"floors": list(floors), "true in-degrees": list(true_k), "discovery seconds": seconds}
    reachable = all(f is not None and f <= k for f, k in zip(floors, true_k, strict=True))
    vectors = {"ours: tightest (lower bounds)": floors, "ours: no assumption": (None,) * len(floors)}
    if all(k <= curve.bank.max_bound for k in true_k) and reachable:
        vectors["ours: true in-degrees (oracle)"] = true_k
    for name, kappa in vectors.items():
        bounds, empty = ca.bounds_at(curve, kappa)
        holds = all(k is None or k >= t for k, t in zip(kappa, true_k, strict=True))
        arms.append(
            interval_arm(
                ctx, name, bounds, kappa=ca.json_kappa(kappa), **{"assumption holds": holds, "empty": empty}
            )
        )
    if COMBINATIONS:  # two more discoveries per run; off in the sweep over data sizes
        # the combinations: discovery on the first half of the episodes; the vector is chosen from that half only
        t0 = time.perf_counter()
        chosen = {}

        def lower_bounds_of_a(curve_a):
            chosen["kappa"] = tuple(curve_a.floors)
            return [chosen["kappa"]]

        fed, graph, curve_a = ca.fed_bounds(data, lower_bounds_of_a, DELTA / 2, interval="time_uniform")
        kappa_a = chosen["kappa"]
        contains = all(set(parents[v]) <= set(graph.parents[v]) for v in data.state_vars)
        extra = {
            "kappa": ca.json_kappa(kappa_a),
            "assumption holds": contains,
            "graph contains the true parents": contains,
        }
        arms.append(
            interval_arm(
                ctx, "fed: our structure (first half) + per-graph intervals (second half)", fed, **extra
            )
        )
        half = ca.fit(data, DELTA / 2)
        usable = all(
            f is not None and (k is None or k >= f) for f, k in zip(half.floors, kappa_a, strict=True)
        )
        kappa_c = kappa_a if usable else tuple(half.floors)
        ours_half, _ = ca.bounds_at(half, kappa_c)
        combined, empty = ca.intersect(ours_half, fed)
        holds = contains and all(k is None or k >= t for k, t in zip(kappa_c, true_k, strict=True))
        arms.append(interval_arm(ctx, "combined: ours ∩ fed (delta / 2 each)", combined, kappa=ca.json_kappa(kappa_c),
                                 **{"assumption holds": holds, "empty": empty}))  # fmt: skip
        info["combination seconds"] = time.perf_counter() - t0
    # the learned graph (union of the kept parent sets at the tightest vector) with per-graph intervals on ALL
    # the data, at the level of that graph only: no split, so the level ignores that the graph was selected
    graph = curve.parents(floors)
    contains = all(set(parents[v]) <= set(graph[v]) for v in data.state_vars)
    for kind in ("cp_fixed", "time_uniform"):
        bounds = ca.graph_bounds(data, graph, DELTA, kind)
        arms.append(interval_arm(ctx, "our graph + per-graph intervals, all data (no split)", bounds, interval=kind,
                                 **{"assumption holds": contains, "graph contains the true parents": contains,
                                    "graph edges": sum(len(ps) for ps in graph.values())}))  # fmt: skip
    return arms, info


def group_plus(ctx) -> list:
    """The assumption curve with the extensions (assumption_curve/extensions.py, safe_improvement.py): the
    tight intervals (budget: the unspent share of delta, so discovery is the reference one), and the policy
    that improves on the known logging policy only where the intervals certify it. Vectors: the tightest,
    no assumption, and one bound d = the largest true in-degree for every variable (the input of Simao &
    Spaan). The logger: the true one (their assumption), and for the tightest vector its estimate too."""
    from scm_to_mdp.assumption_curve import Extensions

    data, parents, P = ctx["data"], ctx["parents"], ctx["P"]
    true_k = tuple(len(parents[v]) for v in data.state_vars)
    t0 = time.perf_counter()
    curve = ca.fit(data, DELTA, extensions=Extensions(tight_intervals=True))
    floors = tuple(curve.floors)
    info = {
        "floors": list(floors),
        "true in-degrees": list(true_k),
        "discovery seconds": time.perf_counter() - t0,
    }
    vectors = {"tightest (lower bounds)": floors, "no assumption": (None,) * len(floors)}
    d = max(true_k)
    if d <= curve.bank.max_bound and all(f is not None and f <= d for f in floors):
        vectors["d = the largest true in-degree"] = (d,) * len(floors)
    base = value_iteration.policy_value(P, data.reward, ctx["pi_b"], GAMMA)
    estimate = spibb.baseline_policy(data, "mle")
    arms = []
    for name, kappa in vectors.items():
        bounds, empty = ca.bounds_at(curve, kappa)
        holds = all(k is None or k >= t for k, t in zip(kappa, true_k, strict=True))
        extra = {"kappa": ca.json_kappa(kappa), "assumption holds": holds, "empty": empty}
        arms.append(interval_arm(ctx, f"ours+: {name}", bounds, **extra))
        loggers = {"known logger": ctx["pi_b"]}
        if name.startswith("tightest"):
            loggers["estimated logger"] = estimate
        for which, logger in loggers.items():
            t0 = time.perf_counter()
            solution = ca.solve_from_logger(bounds, data, logger, GAMMA, rounds=4)
            true = value_iteration.policy_value(P, data.reward, solution.probs, GAMMA)
            arms.append({"arm": f"ours+ from the {which}: {name}", **evaluate(ctx, solution, True), **extra,
                         "below the logger in some state": bool((true < base - 1e-7).any()),
                         "rounds": solution.iterations,
                         "changed": float(np.abs(solution.probs - logger).sum(1).mean() / 2),
                         "solve seconds": time.perf_counter() - t0})  # fmt: skip
    return arms, info


def group_hybrid(ctx, domain: str) -> list:
    """Simao & Spaan's planning (Pi_b-SPIBB, the estimated logger, their count threshold m) on OUR learned
    structure: the union of the kept parent sets at the tightest vector. No in-degree is given. A second
    variant replaces the count threshold by our intervals: a (state, action) pair is copied from the logger
    when the widths of its factor intervals sum to more than WIDTH."""
    from scm_to_mdp.assumption_curve import Extensions

    data, parents = ctx["data"], ctx["parents"]
    _, _, m_sl, _, _ = DOMAINS[domain]
    t0 = time.perf_counter()
    curve = ca.fit(data, DELTA, extensions=Extensions(tight_intervals=True))
    floors = tuple(curve.floors)
    graph = curve.parents(floors)
    contains = all(set(parents[v]) <= set(graph[v]) for v in data.state_vars)
    info = {"floors": list(floors), "discovery seconds": time.perf_counter() - t0,
            "graph edges": sum(len(ps) for ps in graph.values())}  # fmt: skip
    arms = []

    def add(name, model):
        t0 = time.perf_counter()
        solution = spibb.solve(model, GAMMA)
        arms.append({"arm": name, **evaluate(ctx, solution, False), "graph contains the true parents": contains,
                     "assumption holds": contains, "bootstrapped share": float(model.bootstrapped.mean()),
                     "solve seconds": time.perf_counter() - t0})  # fmt: skip

    model = spibb.factored_model(data, graph, m=m_sl, behaviour="mle")
    add("ours + SPIBB planning: our graph, count threshold", model)
    bounds, _ = ca.bounds_at(curve, floors)
    width = (bounds.hi - bounds.lo).max(-1).sum(-1)  # [S, K]: the widest value of every factor, summed
    for limit in WIDTHS:
        wide = dataclasses.replace(model, bootstrapped=width > limit)
        add(f"ours + SPIBB planning: our graph, interval width <= {limit}", wide)
    return arms, info


def group_screen(ctx) -> list:
    """One recommended vector of bounds: k_i = max(our lower bound, the number of parents a screening method
    finds). The screening method is DYNOTEARS with BIC, on the same data: free, because the method's event
    covers every vector at once (structure_learning_claude, 2026-12-07). The certificate stays conditional
    on k. Also reported: whether our tests refute the screened parent set itself (then it misses a parent)."""
    from scm_to_mdp.assumption_curve import Extensions

    data, parents = ctx["data"], ctx["parents"]
    true_k = tuple(len(parents[v]) for v in data.state_vars)
    t0 = time.perf_counter()
    curve = ca.fit(data, DELTA, extensions=Extensions(tight_intervals=True))
    floors = tuple(curve.floors)
    seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    learned = bic_best.select(dynotears.fit(data, same_step=False), data).parents
    screened = [tuple(z for z, x in enumerate(data.inputs) if x in learned[v]) for v in data.state_vars]
    cap = curve.bank.max_bound
    kappa, refuted = [], []
    for i, (f, S) in enumerate(zip(floors, screened, strict=True)):
        k = None if f is None else max(f, len(S))
        kappa.append(None if k is None or k > cap else k)
        blocks = curve.structures[i].blocks.get(len(S)) if len(S) <= cap else None
        kept = blocks is not None and any(set(P) <= set(S) and set(S) - set(P) <= set(A) for P, A in blocks)
        refuted.append(None if blocks is None else not kept)
    kappa = tuple(kappa)
    info = {"floors": list(floors), "true in-degrees": list(true_k), "screened sizes": [len(S) for S in screened],
            "screened set refuted": refuted, "discovery seconds": seconds,
            "screening seconds": time.perf_counter() - t0,
            "screened contains the true parents": [
                set(parents[v]) <= {data.inputs[z] for z in S}
                for v, S in zip(data.state_vars, screened, strict=True)
            ]}  # fmt: skip
    arms = []
    for name, vector in (("ours++: k = max(lower bound, screening size)", kappa),):
        bounds, empty = ca.bounds_at(curve, vector)
        holds = all(k is None or k >= t for k, t in zip(vector, true_k, strict=True))
        exact = all(k == t for k, t in zip(vector, true_k, strict=True))
        arms.append(interval_arm(ctx, name, bounds, kappa=ca.json_kappa(vector),
                                 **{"assumption holds": holds, "k equals the true in-degrees": exact, "empty": empty}))  # fmt: skip
    return arms, info


def group_merged(ctx) -> list:
    """The merged method (tool/curve_arms.fit_merged): certified lower bounds from the pair tests and the
    pooled test; recommended bounds from our own liberal tests; the robust policy at the recommended
    bounds, with its certificate under them and its certificate with no assumption."""
    data, parents = ctx["data"], ctx["parents"]
    true_k = tuple(len(parents[v]) for v in data.state_vars)
    t0 = time.perf_counter()
    curve, kappa, per_variable = ca.fit_merged(data, DELTA)
    floors = tuple(curve.floors)
    names = [set(parents[v]) for v in data.state_vars]
    info = {"floors": list(floors), "true in-degrees": list(true_k), "recommended": list(kappa),
            "pair lower bounds": [x["pair"] for x in per_variable],
            "pooled lower bounds": [x["pooled"] for x in per_variable],
            "untested": [x.get("untested") for x in per_variable],
            "recommended set contains the true parents": [
                None if "set" not in x else t <= set(x["set"]) for x, t in zip(per_variable, names, strict=True)
            ],
            "discovery seconds": time.perf_counter() - t0}  # fmt: skip
    none = (None,) * len(floors)
    free, _ = ca.bounds_at(curve, none)
    arms = []
    sets = [x.get("indices") for x in per_variable]
    inside = all(
        x is not False for x in info["recommended set contains the true parents"]
    )  # None: no assumption
    for name, vector in (
        ("merged: recommended k", kappa),
        ("merged: recommended sets", None),
        ("merged: certified lower bounds", floors),
    ):
        if vector is None:  # the assumption names the sets, not only their sizes
            bounds, empty = ca.bounds_of_sets(curve, sets)
            holds, exact, vector = inside, False, kappa
        else:
            bounds, empty = ca.bounds_at(curve, vector)
            holds = all(k is None or k >= t for k, t in zip(vector, true_k, strict=True))
            exact = all(k == t for k, t in zip(vector, true_k, strict=True))
        t1 = time.perf_counter()
        solution = ca.solve(bounds, data, "recursive", GAMMA)
        unconditional = ca.certify_policy(free, data, solution, GAMMA)
        arms.append({"arm": name, "solver": "recursive", **evaluate(ctx, solution, True), **coverage(ctx, bounds),
                     "certified with no assumption": float(ctx["start"] @ unconditional),
                     "kappa": ca.json_kappa(vector), "assumption holds": holds,
                     "k equals the true in-degrees": exact, "empty": empty,
                     "solve seconds": time.perf_counter() - t1})  # fmt: skip
    return arms, info


def group_schnitzer(ctx) -> list:
    data, parents = ctx["data"], ctx["parents"]
    t0 = time.perf_counter()
    learned = bic_best.select(dynotears.fit(data, same_step=False), data).parents
    dyno = {v: tuple(x for x in data.inputs if x in learned[v]) for v in data.state_vars}
    dyno_seconds = time.perf_counter() - t0
    minus = {v: tuple(x for x in ps if x != next((y for y in ps if y != v and y in data.state_vars), None))
             for v, ps in parents.items()}  # fmt: skip
    graphs = {"true graph (oracle)": parents, "DYNOTEARS graph": dyno, "true graph minus one parent": minus,
              "full graph (all inputs)": {v: tuple(data.inputs) for v in data.state_vars}}  # fmt: skip
    arms = []
    for name, graph in graphs.items():
        missed = sum(len(set(parents[v]) - set(graph[v])) for v in data.state_vars)
        kinds = ca.INTERVALS if name == "true graph (oracle)" else ("cp_fixed",)
        for kind in kinds:
            bounds = ca.graph_bounds(data, graph, DELTA, kind)
            arms.append(interval_arm(ctx, f"Schnitzer et al.: {name}", bounds, interval=kind,
                                     **{"assumption holds": missed == 0, "missed edges": missed}))  # fmt: skip
    return arms, {"dynotears seconds": dyno_seconds}


def group_spibb(ctx, domain: str) -> list:
    data, parents = ctx["data"], ctx["parents"]
    _, _, m_sl, eps, m_flat = DOMAINS[domain]
    n = len(data.state_vars)
    d_true = max(sum(x in data.state_vars for x in ps) for ps in parents.values())
    arms = []

    def add(name, model, **extra):
        t0 = time.perf_counter()
        solution = spibb.solve(model, GAMMA)
        arms.append({"arm": name, **evaluate(ctx, solution, False), "bootstrapped share": float(model.bootstrapped.mean()),
                     "solve seconds": time.perf_counter() - t0, **extra})  # fmt: skip

    for d in sorted({max(d_true - 1, 1), d_true, min(d_true + 1, n), n}):
        label = (
            "all state variables"
            if d == n
            else ("true" if d == d_true else ("true - 1" if d < d_true else "true + 1"))
        )
        t0 = time.perf_counter()
        model = spibb.sl_model(data, d=d, m=m_sl, eps=eps, behaviour="mle")
        add(
            f"SL-SPIBB, d = {label}",
            model,
            d=d,
            **{"assumption holds": d >= d_true, "model seconds": time.perf_counter() - t0},
        )
    add(
        "Factored SPIBB, true graph (oracle)",
        spibb.factored_model(data, parents, m=m_sl, behaviour="mle"),
        **{"assumption holds": True},
    )
    add("flat SPIBB", spibb.flat_model(data, m=m_flat, behaviour="mle"), **{"assumption holds": True})
    return arms, {"d true": d_true}


def group_solvers(ctx) -> list:
    data = ctx["data"]
    curve = ca.fit(data, DELTA)
    floors = tuple(curve.floors)
    arms = []
    for name, kappa in (("tightest", floors), ("no assumption", (None,) * len(floors))):
        bounds, _ = ca.bounds_at(curve, kappa)
        for solver in ca.SOLVERS:
            arms.append(interval_arm(ctx, f"ours: {name}", bounds, solver=solver, kappa=ca.json_kappa(kappa)))
    return arms, {"floors": list(floors)}


def main(domain: str, n: int, seed: int, group: str):
    ctx = setup(domain, n, seed)
    t0 = time.perf_counter()
    arms, info = (
        {
            "ours": group_ours,
            "plus": group_plus,
            "screen": group_screen,
            "merged": group_merged,
            "schnitzer": group_schnitzer,
            "solvers": group_solvers,
        }[group](ctx)
        if group not in ("spibb", "hybrid")
        else {"spibb": group_spibb, "hybrid": group_hybrid}[group](ctx, domain)
    )
    record = {"domain": domain, "transitions": n, "logged": len(ctx["data"].df), "seed": seed, "group": group, "arms": arms,
              "optimum": ctx["optimum"], "logger": ctx["logger"], "random": ctx["random"], "states": len(ctx["data"].B), "seconds": time.perf_counter() - t0,
              "peak MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3), **info}  # fmt: skip
    print(json.dumps(record))


if __name__ == "__main__":
    main(sys.argv[1], int(float(sys.argv[2])), int(sys.argv[3]), sys.argv[4])
