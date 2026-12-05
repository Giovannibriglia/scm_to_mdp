"""One validation run of the assumption curve (one domain, number of transitions, seed, budget), with the
two baselines on the same transitions; prints one JSON line. Used by run_all.py (one process per run)."""

import json
import math
import resource
import sys
import time

import numpy as np

from scm_to_mdp.assumption_curve import RewardModel, Transitions, assumption_curve
from scm_to_mdp.assumption_curve import budget as bud
from scm_to_mdp.assumption_curve import curve as cv
from scm_to_mdp.assumption_curve.level import confidence_interval, target_values
from scm_to_mdp.assumption_curve.planner import robust_vi
from scm_to_mdp.core import Graph
from scm_to_mdp.discovery import dynotears
from scm_to_mdp.envs.chemistry import Chemistry
from scm_to_mdp.envs.coffee import Coffee
from scm_to_mdp.envs.sysadmin import SysAdmin
from scm_to_mdp.envs.aircraft import Aircraft
from scm_to_mdp.envs.drone import Drone
from scm_to_mdp.envs.frozen_lake import FrozenLake
from scm_to_mdp.envs.sepsis import Sepsis
from scm_to_mdp.envs.stock_trading import StockTrading
from scm_to_mdp.envs.taxi import Taxi
from scm_to_mdp.scm_learning import nbn_intervals
from scm_to_mdp.selection import bic_best
from scm_to_mdp.solving import value_iteration

DELTA, GAMMA = 0.05, 0.95
DOMAINS = {
    "SysAdmin 5": lambda: SysAdmin(5, 0),
    "Coffee": lambda: Coffee("coffee", 0),
    "Chemistry": lambda: Chemistry(seed=0),
    "Taxi": lambda: Taxi("deterministic", 0),
    "FrozenLake 4x4": lambda: FrozenLake("4x4", 1, 0),
    "Sepsis medium": lambda: Sepsis("medium", 0),
    "Drone 4": lambda: Drone(4, 1, 0),
    "Stock Trading 2x2": lambda: StockTrading(2, 2, 0),
    "Aircraft 3x3": lambda: Aircraft(3, 3, 0),
}


def setup(domain: str, n: int, seed: int, logger: str = "random"):
    env = DOMAINS[domain]()
    truth = env.ground_truth()
    env.rng = np.random.default_rng(10_000)
    meta = truth.learner_spec.read(env.sample(200, 20, "random"))  # names, states, actions, reward only
    env.rng = np.random.default_rng(seed)
    d = truth.learner_spec.read(env.sample(n // 20, 20, logger))
    cards_in = tuple(d.cards[x] for x in d.inputs)
    data = Transitions(
        d.df[d.inputs].to_numpy(), cards_in, d.df[d.next_vars].to_numpy(), len(d.state_vars), tuple(d.inputs)
    )
    cards = [d.cards[v] for v in d.state_vars]
    states = np.stack(np.unravel_index(np.arange(len(meta.B)), cards), 1)
    assert np.array_equal(meta.B, states), "states must be in C order"
    reward = RewardModel.from_tables(
        meta.reward.R, meta.reward.r_next, meta.reward.terminal, cards, meta.actions
    )
    S, A = len(meta.B), len(meta.actions)
    rows = np.zeros((S * A, len(cards_in)), np.int64)
    rows[:, : len(cards)] = np.repeat(meta.B, A, axis=0)
    rows[:, len(cards) :] = np.tile(meta.actions, (S, 1))
    true_factors = env.next_distributions(np.repeat(meta.B, A, axis=0), np.tile(truth.actions_of(meta), S))
    P = env.P[:, truth.actions_of(meta)]
    parents = [{d.inputs.index(x) for x in truth.true_parents[v]} for v in d.state_vars]
    return env, truth, meta, d, data, reward, cards, rows, true_factors, P, parents


def plan_rows(lo, hi, reward, cards, S, A):
    """The same robust planner on per-row intervals lo, hi [S*A, n, C] (for the baselines)."""
    model_cards = list(cards)
    _, R, r0, r1 = cv._reduce_reward(reward, list(range(len(cards))))
    states = np.stack(np.unravel_index(np.arange(S), cards), 1)

    def on_scope(table, sv):
        idx = [list(range(len(cards))).index(z) for z in reward.scope]
        return (
            table[tuple(sv[:, p] for p in idx)] if idx else np.broadcast_to(table, (len(sv),) + table.shape)
        )

    leaf0, leaf1 = on_scope(r0, states).reshape(S), on_scope(r1, states).reshape(S)
    lo3, hi3 = lo.reshape(S, A, len(cards), -1), hi.reshape(S, A, len(cards), -1)

    def intervals_of(block):
        return [[(lo3[block, a, i, :c], hi3[block, a, i, :c]) for i, c in enumerate(cards)] for a in range(A)]

    def reward_of(block):
        return on_scope(R, states[block]).reshape(len(block), A)

    out = robust_vi(
        S, A, model_cards, intervals_of, reward_of, lambda V: np.minimum(leaf0 + GAMMA * V, leaf1), GAMMA
    )
    return out["bound"], out["policy"]


def evaluate(policy, lower, meta, P):
    true = value_iteration.policy_value(P, meta.reward, policy, GAMMA)
    return {
        "guaranteed": float(lower.mean()),
        "true value": float(true.mean()),
        "sound": bool((lower <= true + 1e-6).all()),
    }


def inside(lo, hi, true_factors, cards):
    ok = True
    for i, c in enumerate(cards):
        t = true_factors[:, i, :c]
        ok &= bool(((lo[:, i, :c] <= t + 1e-9) & (t <= hi[:, i, :c] + 1e-9)).all())
    return ok


def baselines(d, data, reward, cards, rows, true_factors, P, meta, parents):
    S, A = len(meta.B), len(meta.actions)
    t0 = time.perf_counter()
    graph = bic_best.select(dynotears.fit(d, same_step=False), d).parents
    chosen = {i: tuple(x for x in d.inputs if x in graph[v]) for i, v in enumerate(d.state_vars)}
    discovery = time.perf_counter() - t0
    found = [{d.inputs.index(x) for x in chosen[i]} for i in range(len(cards))]
    graph_report = {
        "missed": sum(len(p - f) for p, f in zip(parents, found, strict=True)),
        "extra": sum(len(f - p) for p, f in zip(parents, found, strict=True)),
    }
    out = {}
    # CLeaR pipeline S4: Clopper-Pearson on the chosen graph, union bound over every subset of the inputs
    t0 = time.perf_counter()
    bounds = nbn_intervals.learn(
        d,
        Graph(parents={v: chosen[i] for i, v in enumerate(d.state_vars)}),
        delta=DELTA,
        n_candidates="inputs",
    )
    lo, hi = bounds.lo.reshape(S * A, len(cards), -1), bounds.hi.reshape(S * A, len(cards), -1)
    lower, pi = plan_rows(lo, hi, reward, cards, S, A)
    out["CLeaR pipeline"] = {
        **evaluate(pi, lower, meta, P),
        **graph_report,
        "truth inside": inside(lo, hi, true_factors, cards),
        "width": float(np.mean([(hi[:, i, :c] - lo[:, i, :c]).mean() for i, c in enumerate(cards)])),
        "seconds": discovery + time.perf_counter() - t0,
    }
    # DYNOTEARS + our interval, at a level that counts only the chosen tables (no post-selection correction)
    t0 = time.perf_counter()
    X, T = np.asarray(data.inputs, np.int64), np.asarray(data.next_values)
    tables = sum(
        len(target_values(c)) * math.prod(data.cards[z] for z in found[i]) for i, c in enumerate(cards)
    )
    log_alpha = math.log(DELTA / tables)
    C = max(cards)
    lo, hi = np.zeros((S * A, len(cards), C)), np.ones((S * A, len(cards), C))
    for i, c in enumerate(cards):
        Q = sorted(found[i])
        cell = np.zeros(len(X), np.int64)
        at = np.zeros(len(rows), np.int64)
        for z in Q:
            cell, at = cell * data.cards[z] + X[:, z], at * data.cards[z] + rows[:, z]
        size = math.prod(data.cards[z] for z in Q)
        visits = np.bincount(cell, minlength=size)
        for v in target_values(c):
            l, h = confidence_interval(
                np.bincount(cell, weights=(T[:, i] == v), minlength=size), visits, log_alpha
            )
            lo[:, i, v], hi[:, i, v] = l[at], h[at]
        if c == 2:
            lo[:, i, 0], hi[:, i, 0] = 1 - hi[:, i, 1], 1 - lo[:, i, 1]
    lower, pi = plan_rows(lo, hi, reward, cards, S, A)
    out["DYNOTEARS + interval"] = {
        **evaluate(pi, lower, meta, P),
        **graph_report,
        "truth inside": inside(lo, hi, true_factors, cards),
        "width": float(np.mean([(hi[:, i, :c] - lo[:, i, :c]).mean() for i, c in enumerate(cards)])),
        "seconds": discovery + time.perf_counter() - t0,
    }
    return out


def main(domain: str, n: int, seed: int, budget: str, logger: str = "random"):
    env, truth, meta, d, data, reward, cards, rows, true_factors, P, parents = setup(domain, n, seed, logger)
    S = len(meta.B)
    total = (
        None
        if budget == "none"
        else bud.discovery_bytes(len(data.inputs), len(data.cards), data.n_state) + int(float(budget))
    )
    t0 = time.perf_counter()
    res = assumption_curve(
        data, reward, discount=GAMMA, delta=DELTA, memory_budget_bytes=total
    )
    seconds = time.perf_counter() - t0
    record = {
        "domain": domain,
        "transitions": n,
        "seed": seed,
        "budget": budget,
        "logger": logger,
        "transitions logged": len(data.inputs),
        "seconds": seconds,
        "lower bounds": res.lower_bounds,
        "in-degrees": [len(p) for p in parents],
        "points": [],
        "labels": {},
    }
    wrong = 0
    counts = {}
    for i, s in enumerate(res.structures):
        for x, label in s.labels.items():
            if label == "possible":
                continue
            k = None if label == "no assumption" else int(label.split()[3])
            if x not in parents[i] and (k is None or k >= len(parents[i])):
                wrong += 1
            key = (
                label
                if k is None
                else (
                    "if at most k parents" if k >= len(parents[i]) else "if at most k parents (k below truth)"
                )
            )
            counts[key] = counts.get(key, 0) + 1
    record["labels"] = counts
    record["wrong labels"] = wrong
    record["true edges"] = sum(len(p) for p in parents)
    record["L wrong"] = sum(
        L is not None and L > len(p) for L, p in zip(res.lower_bounds, parents, strict=True)
    )
    for p in res.points:
        entry = {
            "role": p.role,
            "bounds": list(p.bounds),
            "k": p.bound if p.bound != "mixed" else "mixed",
            "valid": p.valid,
            "assumption holds": all(
                k is None or k >= len(par) for k, par in zip(p.bounds, parents, strict=True)
            ),
        }
        if p.valid:
            ab = p.abstract_state(meta.B, cards)
            entry |= evaluate(p.policy[ab], p.lower[ab], meta, P)
            entry["optimistic"] = float(p.upper[ab].mean()) if p.upper is not None else None
            entry["kept state"] = len(p.kept_state)
            entry["seconds"] = p.seconds
            entry["iterations"] = p.iterations
            if len(p.kept_state) == len(cards):  # intervals on the concrete rows: do they contain the truth?
                factors, _ = res._planner.bank.model(p.bounds).at(rows)
                C = max(cards)
                lo, hi = np.zeros((len(rows), len(cards), C)), np.ones((len(rows), len(cards), C))
                for i, (l, h) in enumerate(factors):
                    lo[:, i, : l.shape[1]], hi[:, i, : h.shape[1]] = l, h
                entry["truth inside"] = inside(lo, hi, true_factors, cards)
                entry["width"] = float(
                    np.mean([(hi[:, i, :c] - lo[:, i, :c]).mean() for i, c in enumerate(cards)])
                )
        record["points"].append(entry)
    record["floors"] = list(res.floors)
    record["optimum"] = float(value_iteration.solve(P, meta.reward, GAMMA).V.mean())
    if budget == "none":
        record["baselines"] = baselines(d, data, reward, cards, rows, true_factors, P, meta, parents)
    record["peak MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1e6 if sys.platform == "darwin" else 1e3
    )
    record["states"] = S
    print(json.dumps(record))


if __name__ == "__main__":
    main(sys.argv[1], int(float(sys.argv[2])), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "none",
         sys.argv[5] if len(sys.argv) > 5 else "random")
