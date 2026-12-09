"""Shared code of the notebooks two_models_1_update.ipynb and two_models_2_model_checking.ipynb.

Two environments (SysAdmin before and after a change of dynamics), the model the pipeline learns
from one dataset (S1-S7), the test of which mechanisms changed, and the update of an old model
from new data. The notebooks hold the experiments and the figures.
"""

import dataclasses
import itertools
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from nbn.structure import HypothesisSet
from scipy import stats

from scm_to_mdp.compilation import product_bounds
from scm_to_mdp.core import NEXT_MARK, Dataset, FactorBounds, Graph, IntervalMDP
from scm_to_mdp.discovery import bic_search
from scm_to_mdp.discovery.bic_search import bic, feasible_rows
from scm_to_mdp.envs.chemistry import Chemistry
from scm_to_mdp.envs.coffee import Coffee
from scm_to_mdp.envs.sysadmin import SysAdmin
from scm_to_mdp.scm_learning import nbn_intervals, nbn_point
from scm_to_mdp.selection import bic_best
from scm_to_mdp.solving import robust_vi, value_iteration

N_TRANSITIONS = {"A": 20_000, "B": 5_000}  # B is the newer, smaller dataset
MAX_PARENTS = 4  # the largest parent set the discovery scores
DELTA = 0.05  # all intervals of one model hold together with probability >= 1 - DELTA
ALPHA = 0.05  # all false alarms of the change test together
GAMMA = 0.95  # discount
COLOUR = {"A": "#0072B2", "B": "#D55E00"}  # blue, vermilion (Okabe & Ito)
ROOT = Path(__file__).resolve().parents[2]  # the repository
FIGURES = ROOT / "outputs" / "two_models"


def show(fig, name: str):
    # Save the figure as PDF (vector) and PNG; the notebook displays it.
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=400, bbox_inches="tight")


# ---------------------------------------------------------------- the two environments (S0)


class DriftedSysAdmin(SysAdmin):
    # Environment B: SysAdmin with a worn machine and one new cable.

    worn, wear = 1, 0.25  # machine 1: P(up) is multiplied by 1 - wear unless it is repaired
    damage = 0.50  # the cable's target: P(up) is multiplied by 1 - damage when the cable's source is down

    @property
    def cable(self) -> tuple[int, int]:
        # (source, target): from the last machine to the one before it
        return self.n - 1, self.n - 2

    def next_distributions(self, states, actions):
        p_up = super().next_distributions(states, actions)[..., 1]  # [E, n]
        repaired = actions[:, None] == np.arange(self.n) + 1  # [E, n]
        source, target = self.cable
        source_down = states[:, source] == 0
        p_up[:, self.worn] *= np.where(repaired[:, self.worn], 1.0, 1 - self.wear)
        p_up[:, target] *= np.where(source_down & ~repaired[:, target], 1 - self.damage, 1.0)
        return np.stack([1 - p_up, p_up], axis=-1)

    def true_parents(self):
        parents = {v: set(pa) for v, pa in super().true_parents().items()}
        parents[f"m{self.cable[1]}"].add(f"m{self.cable[0]}")
        inputs = self.state_vars + self.action_vars
        return {v: tuple(x for x in inputs if x in parents[v]) for v in self.state_vars}


def make_envs(n_machines: int) -> dict:
    # the same seed gives both environments the same (hidden) meaning of the action values
    return {"A": SysAdmin(n_machines, seed=0), "B": DriftedSysAdmin(n_machines, seed=0)}


# ---------------------------------------------------------------- from data to a model (S1 -> S7)


@dataclass(frozen=True)
class Model:
    # What the pipeline learns from one dataset: a CBN and the MDP it defines.
    data: Dataset
    graph: Graph  # CBN: the parents of every next-state variable
    point: FactorBounds  # CBN: the estimated tables (posterior means)
    intervals: FactorBounds  # CBN: an interval around every table entry
    mdp: IntervalMDP  # MDP: P(s' | s, a), exact (L == U)
    imdp: IntervalMDP  # interval MDP: L <= P(s' | s, a) <= U
    seconds: dict  # time spent in every step


@contextmanager
def timed(seconds: dict, step: str):
    start = time.perf_counter()
    yield
    seconds[step] = time.perf_counter() - start


def collect(env, n_transitions: int, seed: int, horizon: int = 50) -> pd.DataFrame:
    # S1: transitions logged by a uniformly random policy.
    env.rng = np.random.default_rng(seed)
    episodes = n_transitions // horizon + 1
    return env.sample(episodes, horizon, policy="random").iloc[:n_transitions]


def learn_model(env, table: pd.DataFrame) -> Model:
    seconds = {}
    data = env.spec().read(table)  # S1: the table and what the learner is told about it
    with timed(seconds, "discovery"):
        candidates = bic_search.fit(data, max_parents=MAX_PARENTS)  # S2: parent sets, scored by BIC
        graph = bic_best.select(candidates, data)  # S3: the best graph
    with timed(seconds, "parameters"):
        point = nbn_point.learn(data, graph)  # S4: tables
        intervals = nbn_intervals.learn(data, graph, delta=DELTA, n_candidates="inputs")  # S4: intervals
    with timed(seconds, "compilation"):
        mdp, imdp = product_bounds.exact(point), product_bounds.compile(intervals)  # S7
    return Model(data, graph, point, intervals, mdp, imdp, seconds)


def learn_model_from_inputs(env, table: pd.DataFrame) -> Model:
    # As learn_model, with the search the update uses: every parent is a variable of the step before.
    seconds = {}
    data = env.spec().read(table)
    with timed(seconds, "discovery"):
        graph = Graph({v: best_parents(data, v, all_parent_sets(data)) for v in data.state_vars})
    with timed(seconds, "parameters"):
        point = nbn_point.learn(data, graph)
        intervals = nbn_intervals.learn(data, graph, delta=DELTA, n_candidates="inputs")
    with timed(seconds, "compilation"):
        mdp, imdp = product_bounds.exact(point), product_bounds.compile(intervals)
    return Model(data, graph, point, intervals, mdp, imdp, seconds)


def learn_models(envs: dict) -> dict:
    # One model per environment, each from its own data.
    tables = {
        name: collect(env, N_TRANSITIONS[name], seed) for seed, (name, env) in enumerate(envs.items(), 1)
    }
    return {name: learn_model(envs[name], tables[name]) for name in envs}


def edges(parents: dict) -> set:
    return {(p, v) for v, pa in parents.items() for p in pa}


def kernel_of(env, model: Model) -> np.ndarray:
    return env.P[:, env.ground_truth().actions_of(model.data)]


def holds(model: Model, P: np.ndarray) -> bool:
    return bool(((model.imdp.L <= P + 1e-12) & (P <= model.imdp.U + 1e-12)).all())


# ---------------------------------------------------------------- planning (S8)


def backup(P: np.ndarray, reward, V: np.ndarray) -> np.ndarray:
    # Q[s, a] = r(s, a) + gamma * sum_s' P(s' | s, a) V(s')
    return reward.R + P @ reward.backup(V, GAMMA)


def policy_iteration(P: np.ndarray, reward, policy: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    # Improve a policy until no action is better. Returns the policy and its value after every
    # evaluation (one linear solve each).
    values, states = [], np.arange(len(policy))
    while True:
        values.append(value_iteration.policy_value(P, reward, policy, GAMMA))
        Q = backup(P, reward, values[-1])
        improves = Q.max(1) > Q[states, policy] + 1e-9
        if not improves.any():
            return policy, values
        policy = np.where(improves, Q.argmax(1), policy)


def value_iteration_from(
    P: np.ndarray, reward, start: np.ndarray, tol: float = 1e-8
) -> tuple[np.ndarray, int]:
    # Value iteration started from a given value function: (the optimal value [S], the number of sweeps).
    # It stops like value_iteration.solve: when no state changes by more than tol * (1 - gamma) / gamma.
    V, sweeps = start, 0
    while True:
        new = backup(P, reward, V).max(1)
        sweeps += 1
        if np.abs(new - V).max() < tol * (1 - GAMMA) / GAMMA:
            return new, sweeps
        V = new


def value_bracket(model: Model, policy: np.ndarray) -> np.ndarray:
    # [S, 2] bounds on the value of a policy that hold for every kernel inside the model's intervals.
    one_hot = np.eye(model.imdp.L.shape[1])[policy]
    return np.stack(
        [robust_vi.evaluate(model.imdp, one_hot, GAMMA, nature=n) for n in ("adversarial", "cooperative")], 1
    )


def fastest(run, repeats: int = 5) -> float:
    # The shortest of several timings of run(), in seconds.
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return min(times)


# ---------------------------------------------------------------- step 1: which mechanisms changed


def change_p_values(old: Dataset, new: Dataset, graph: Graph) -> np.ndarray:
    # [n] per mechanism: is P(x' | parents) the same in the old and in the new data?
    # The invariance test of Briglia et al. (2026), X_i independent of the data source given Pa(i), for
    # discrete variables: one G-test of "source x next value" per parent configuration, added up.
    p_values = []
    for variable in old.state_vars:
        parents = list(graph.parents[variable])
        shape = [old.cards[p] for p in parents]
        counts = np.zeros((int(np.prod(shape)), 2, old.cards[variable]))  # [configuration, source, value]
        for source, data in enumerate((old, new)):
            configuration = np.ravel_multi_index(data.df[parents].values.T, shape) if parents else 0
            np.add.at(counts, (configuration, source, data.df[variable + NEXT_MARK].values), 1)
        rows, columns, total = (
            counts.sum(2, keepdims=True),
            counts.sum(1, keepdims=True),
            counts.sum((1, 2), keepdims=True),
        )
        expected = rows * columns / np.maximum(total, 1)
        statistic = 2 * np.sum(
            counts * np.log(np.where(counts > 0, counts / np.maximum(expected, 1e-300), 1))
        )
        freedom = (((rows[:, :, 0] > 0).sum(1) - 1).clip(0) * ((columns[:, 0] > 0).sum(1) - 1).clip(0)).sum()
        p_values.append(stats.chi2.sf(statistic, max(freedom, 1)))
    return np.array(p_values)


def changed_mechanisms(old: Dataset, new: Dataset, graph: Graph) -> np.ndarray:
    # [n] True where the test rejects "unchanged"; all false alarms together have probability about ALPHA.
    return change_p_values(old, new, graph) < ALPHA / len(old.state_vars)


# ---------------------------------------------------------------- step 2: the update of an old model


def best_parents(data: Dataset, variable: str, candidates: list[tuple[str, ...]]) -> tuple[str, ...]:
    # The candidate parent set of one next-state variable with the best BIC (the rule of S2-S3).
    target = variable + NEXT_MARK
    candidates = [tuple(x for x in data.inputs if x in c) for c in candidates]  # in table order
    counts = HypothesisSet(data.variables, {target: candidates}).counts(data.tensors())
    rows = {c: feasible_rows(c, data.cards, data.action_vars, data.actions) for c in candidates}
    return max(candidates, key=lambda c: bic(counts[(target, c)].numpy(), rows[c]))


def all_parent_sets(data: Dataset) -> list[tuple[str, ...]]:
    return [c for k in range(MAX_PARENTS + 1) for c in itertools.combinations(data.inputs, k)]


def merge(old: FactorBounds, new: FactorBounds, changed: np.ndarray) -> FactorBounds:
    # The factors of new where changed, those of old elsewhere.
    mask = changed[None, None, :, None]
    return dataclasses.replace(new, lo=np.where(mask, new.lo, old.lo), hi=np.where(mask, new.hi, old.hi))


def grown_parent_sets(data: Dataset, parents: tuple[str, ...], added: int = 2) -> list[tuple[str, ...]]:
    # The old parents plus up to `added` new ones: a change may add parents, the old ones stay.
    others = [x for x in data.inputs if x not in parents]
    return [(*parents, *extra) for k in range(added + 1) for extra in itertools.combinations(others, k)]


def update_model(
    old: Model, env, table: pd.DataFrame, flagged: np.ndarray | None = None, keep_parents: bool = False
) -> tuple[Model, np.ndarray]:
    # Step 2. The model of the changed system from the old model and the new data, and what changed.
    seconds = {}
    data = env.spec().read(table)
    with timed(seconds, "test"):  # flagged given: skip the test and learn those mechanisms again
        changed = (
            changed_mechanisms(old.data, data, old.graph) if flagged is None else np.asarray(flagged, bool)
        )
    with timed(seconds, "discovery"):  # new parents, for the changed mechanisms only
        again = {
            v: best_parents(
                data,
                v,
                grown_parent_sets(data, old.graph.parents[v]) if keep_parents else all_parent_sets(data),
            )
            for v, c in zip(data.state_vars, changed, strict=True)
            if c
        }
        graph = Graph(dict(old.graph.parents) | again)
    with timed(seconds, "parameters"):  # changed: the new data only; unchanged: old and new data together
        both = dataclasses.replace(old.data, df=pd.concat([old.data.df, data.df], ignore_index=True))
        point = merge(nbn_point.learn(both, graph), nbn_point.learn(data, graph), changed)
        intervals = merge(
            nbn_intervals.learn(both, graph, delta=DELTA, n_candidates="inputs"),
            nbn_intervals.learn(data, graph, delta=DELTA, n_candidates="inputs"),
            changed,
        )
    with timed(seconds, "compilation"):
        mdp, imdp = product_bounds.exact(point), product_bounds.compile(intervals)
    return Model(data, graph, point, intervals, mdp, imdp, seconds), changed


# ---------------------------------------------------------------- distances between two models


def clock(run) -> tuple:
    start = time.perf_counter()
    result = run()
    return result, time.perf_counter() - start


def mechanism_couplings(a: Model, b: Model) -> list:
    # For every variable j: its shared-noise coupling as a table over (parents in A, parents in B, action,
    # next value in A, next value in B), and one label per axis of that table.
    n, K = len(a.data.state_vars), a.mdp.L.shape[1]
    couplings = []
    for j, variable in enumerate(a.data.state_vars):
        tables, labels = [], []
        for side, model in enumerate((a, b)):
            keep = [
                i for i, x in enumerate(model.data.state_vars) if x in model.graph.parents[variable] or i == j
            ]
            table = model.point.lo[:, :, j, :].reshape(*model.data.state_cards, K, -1)
            tables.append(
                table[tuple(slice(None) if i in keep else 0 for i in range(n))]
            )  # [parents..., K, value]
            labels.append([side * n + i for i in keep])
        p = tables[0].reshape(*tables[0].shape[:-2], *(1,) * len(labels[1]), K, -1, 1)
        q = tables[1].reshape(*(1,) * len(labels[0]), *tables[1].shape[:-2], K, 1, -1)
        upper_p, upper_q = np.cumsum(p, -2), np.cumsum(q, -1)
        joint = np.clip(np.minimum(upper_p, upper_q) - np.maximum(upper_p - p, upper_q - q), 0.0, None)
        couplings.append((joint, labels[0] + labels[1] + [4 * n, 2 * n + j, 3 * n + j]))
    return couplings


def interval_tables(model: Model, j: int) -> tuple:
    # P(x_j' = 1 | parents, action) as lower and upper tables [parents..., K], and the parents' positions.
    n, K = len(model.data.state_vars), model.mdp.L.shape[1]
    keep = [
        i
        for i, x in enumerate(model.data.state_vars)
        if x in model.graph.parents[model.data.state_vars[j]] or i == j
    ]
    cut = tuple(slice(None) if i in keep else 0 for i in range(n))
    lo, hi = (
        bound[:, :, j, 1].reshape(*model.data.state_cards, K)[cut]
        for bound in (model.intervals.lo, model.intervals.hi)
    )
    return lo, hi, keep


def coupling_of(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    # [..., x, y] the shared-noise coupling of two up-probabilities p (in A) and q (in B).
    both, either = np.minimum(p, q), np.maximum(p, q)
    return np.stack([np.stack([1 - either, q - both], -1), np.stack([p - both, both], -1)], -2)


def credal_couplings(a: Model, b: Model, unchanged: np.ndarray) -> list:
    # For every variable j: the couplings nature can choose from, and one label per axis (as in Section 3).
    # The choices are the end points of the two intervals, and the end points of the part they share (p = q).
    n = len(a.data.state_vars)
    couplings = []
    for j in range(n):
        (lo_a, hi_a, pa_a), (lo_b, hi_b, pa_b) = interval_tables(a, j), interval_tables(b, j)
        tied = (
            bool(unchanged[j])
            and pa_a == pa_b
            and bool((np.maximum(lo_a, lo_b) <= np.minimum(hi_a, hi_b)).all())
        )
        if tied:  # one mechanism: one table, inside both intervals
            lo_a = lo_b = np.maximum(lo_a, lo_b)
            hi_a = hi_b = np.minimum(hi_a, hi_b)
        in_a, in_b = lo_a.shape[:-1] + (1,) * len(pa_b) + lo_a.shape[-1:], (1,) * len(pa_a) + lo_b.shape
        lo_a, hi_a, lo_b, hi_b = np.broadcast_arrays(
            lo_a.reshape(in_a), hi_a.reshape(in_a), lo_b.reshape(in_b), hi_b.reshape(in_b)
        )
        low, high = np.maximum(lo_a, lo_b), np.minimum(hi_a, hi_b)  # the part the two intervals share
        shared = low <= high
        choices = [
            (lo_a, lo_b),
            (lo_a, hi_b),
            (hi_a, lo_b),
            (hi_a, hi_b),
            (np.where(shared, low, lo_a), np.where(shared, low, lo_b)),
            (np.where(shared, high, hi_a), np.where(shared, high, hi_b)),
        ]
        if tied:  # same parent values on both sides: the same table entry, so p = q
            grid = np.indices(lo_a.shape[:-1])
            same_entry = np.all([grid[i] == grid[len(pa_a) + i] for i in range(len(pa_a))], axis=0)[..., None]
            choices = [
                (np.where(same_entry, end, p), np.where(same_entry, end, q))
                for end, pairs in ((low, choices[:3]), (high, choices[3:]))
                for p, q in pairs
            ]
        labels = pa_a + [n + i for i in pa_b] + [4 * n, 2 * n + j, 3 * n + j]
        couplings.append(([coupling_of(p, q) for p, q in choices], labels))
    return couplings


def one_sided_distance(
    a: Model, b: Model, reward, couplings: list, sign: int, tol: float = 1e-4
) -> np.ndarray:
    # [S] an upper bound on sign * (V_A*(s) - V_B*(s)): the recursion of Section 2 without the absolute value,
    # with nature choosing the worst coupling of every mechanism, one mechanism at a time.
    n, cards, (S, K) = len(a.data.state_vars), a.data.state_cards, a.mdp.L.shape[:2]
    reward_gap = sign * (reward.R[:, None, :] - reward.R[None, :, :])
    d = np.zeros((S, S))
    while True:
        expected, labels = d.reshape(cards + cards), list(range(2 * n, 4 * n))
        for j, (choices, joint_labels) in enumerate(couplings):
            keep = sorted((set(labels) | set(joint_labels)) - {2 * n + j, 3 * n + j})
            expected = np.maximum.reduce(
                [np.einsum(expected, labels, joint, joint_labels, keep) for joint in choices]
            )
            labels = keep
        new = (reward_gap + GAMMA * expected.reshape(S, S, K)).max(2)
        if np.abs(new - d).max() < tol:
            return new.diagonal() + GAMMA / (1 - GAMMA) * tol
        d = new


def network_backup(model: Model, V: np.ndarray, nature: str) -> np.ndarray:
    # Q[s, a] = r(s, a) + gamma * E[V(s')] with the worst ("adversarial") or best ("cooperative") kernel
    # inside the network's intervals: nature picks an end point of every mechanism's interval, one
    # mechanism at a time.
    n, cards, (S, K), reward = (
        len(model.data.state_vars),
        model.data.state_cards,
        model.mdp.L.shape[:2],
        model.data.reward,
    )
    pick = np.minimum if nature == "adversarial" else np.maximum
    expected, labels = reward.backup(V, GAMMA).reshape(cards), list(range(n, 2 * n))
    for j in range(n):
        lo, hi, parents = interval_tables(model, j)
        table_labels = parents + [2 * n, n + j]
        keep = sorted((set(labels) | set(table_labels)) - {n + j})
        choices = [
            np.einsum(expected, labels, np.stack([1 - p, p], -1), table_labels, keep) for p in (lo, hi)
        ]
        expected, labels = pick.reduce(choices), keep
    return reward.R + expected.reshape(S, K)


def network_bracket(
    model: Model,
    nature: str,
    policy: np.ndarray | None = None,
    start: np.ndarray | None = None,
    count: bool = False,
):
    # [S] robust value iteration on the network itself. A bound on the value for every kernel inside the
    # intervals: below it for the "adversarial" nature, above it for the "cooperative" one.
    # policy None: the best value over all policies. policy [S]: the value of that policy.
    # start: the first guess (zero if not given). count: also return the number of sweeps.
    S = model.mdp.L.shape[0]
    V, sweeps = np.zeros(S) if start is None else start, 0
    while True:
        Q = network_backup(model, V, nature)
        new = Q.max(1) if policy is None else Q[np.arange(S), policy]
        sweeps += 1
        step = np.abs(new - V).max()
        if step < 1e-6:
            bound = new + (-1 if nature == "adversarial" else 1) * GAMMA / (1 - GAMMA) * step
            return (bound, sweeps) if count else bound
        V = new


def robust_policy_iteration(model: Model, policy: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    # Policy iteration against the worst nature, started from a given policy: (the robust policy, its
    # lower bound [S], the number of rounds). Each round evaluates the policy against the worst nature
    # and switches to the actions that are better against it.
    rounds, states = 0, np.arange(len(policy))
    while True:
        lower = network_bracket(model, "adversarial", policy)
        rounds += 1
        Q = network_backup(model, lower, "adversarial")
        better = Q.max(1) > Q[states, policy] + 1e-5
        if not better.any():
            return policy, lower, rounds
        policy = np.where(better, Q.argmax(1), policy)


def bracket_difference(lower_a, upper_a, lower_b, upper_b) -> np.ndarray:
    # [S, 2] from brackets on V_A* and V_B*: V_A* - V_B* at most, V_B* - V_A* at most.
    return np.stack([upper_a - lower_b, upper_b - lower_a], 1)


def interval_simulation_lemma(a: Model, b: Model) -> np.ndarray:
    # [S, 2] the simulation lemma with intervals: gamma / (1 - gamma) * (largest total variation between
    # a kernel of A and a kernel of B) * (largest spread of V_A*). The same number for every state.
    apart = np.maximum(a.intervals.hi - b.intervals.lo, b.intervals.hi - a.intervals.lo)[..., 1].clip(
        0, 1
    )  # [S, K, n]
    total_variation = 1 - np.prod(1 - apart, axis=-1)  # two products of mechanisms differ at most this often
    spread = network_bracket(a, "cooperative").max() - network_bracket(a, "adversarial").min()
    return np.full((a.mdp.L.shape[0], 2), GAMMA / (1 - GAMMA) * total_variation.max() * spread)


def change_bounds(a: Model, b: Model, changed: np.ndarray) -> tuple[dict, dict]:
    # For every method: [S, 2] how much the change can cost (V_A* - V_B* at most) and gain (V_B* - V_A* at
    # most) from every state, and the seconds the method took.
    reward, no_tie = a.data.reward, np.zeros(len(changed), bool)

    def shared_noise(make_couplings) -> np.ndarray:
        couplings = make_couplings()
        return np.stack([one_sided_distance(a, b, reward, couplings, sign) for sign in (+1, -1)], 1)

    methods = {
        "tables only: shared noise (no guarantee for the real systems)": lambda: shared_noise(
            lambda: [([joint], labels) for joint, labels in mechanism_couplings(a, b)]
        ),
        "simulation lemma with intervals": lambda: interval_simulation_lemma(a, b),
        "interval MDPs: difference of the brackets": lambda: bracket_difference(
            *(
                robust_vi.solve(m.imdp, GAMMA, nature=nature).V
                for m in (a, b)
                for nature in ("adversarial", "cooperative")
            )
        ),
        "credal network: difference of the brackets": lambda: bracket_difference(
            *(network_bracket(m, nature) for m in (a, b) for nature in ("adversarial", "cooperative"))
        ),
        "credal network: shared noise": lambda: shared_noise(lambda: credal_couplings(a, b, no_tie)),
        "credal network: shared noise, unchanged mechanisms tied": lambda: shared_noise(
            lambda: credal_couplings(a, b, ~changed)
        ),
    }
    results = {name: clock(run) for name, run in methods.items()}
    return {name: bound for name, (bound, _) in results.items()}, {
        name: seconds for name, (_, seconds) in results.items()
    }


def change_trial(n_machines: int, n_new: int, seed: int) -> list[dict]:
    # One network, one amount of new data, one seed: every method against the true change of value.
    env = make_envs(n_machines)
    a = learn_model(env["A"], collect(env["A"], N_TRANSITIONS["A"], seed=10 * seed + 1))
    b, flagged = update_model(a, env["B"], collect(env["B"], n_new, seed=10 * seed + 2))
    bounds, seconds = change_bounds(a, b, flagged)
    reward = a.data.reward
    truth = (
        value_iteration.solve(kernel_of(env["A"], a), reward, GAMMA).V
        - value_iteration.solve(kernel_of(env["B"], b), reward, GAMMA).V
    )
    return [
        {
            "machines": n_machines,
            "new transitions": n_new,
            "seed": seed,
            "method": name,
            "costs at most": bound[:, 0].max(),
            "gains at most": bound[:, 1].max(),
            "width": bound[:, 0].max() + bound[:, 1].max(),
            "holds": bool(((-bound[:, 1] <= truth + 1e-6) & (truth <= bound[:, 0] + 1e-6)).all()),
            "seconds": seconds[name],
            "true change": truth.max(),
            "no information": 2
            * (reward.R.max() - reward.R.min())
            / (1 - GAMMA),  # the width any model allows
        }
        for name, bound in bounds.items()
    ]


# ---------------------------------------------------------------- other domains with a change


def drifted(base, worn: int, cable: tuple[int, int], when: int = 0, wear: float = 0.25, damage: float = 0.50):
    # A changed version of an environment with two-valued variables, with the same two kinds of change as
    # DriftedSysAdmin. Variable `worn`: P(1) is multiplied by 1 - wear (new probabilities, same parents).
    # Variable cable[1]: P(1) is multiplied by 1 - damage while variable cable[0] has the value `when`
    # (a new parent).
    class Drifted(base):
        def next_distributions(self, states, actions):
            p_one = super().next_distributions(states, actions)[..., 1].copy()  # [E, n]
            p_one[:, worn] *= 1 - wear
            p_one[:, cable[1]] *= np.where(states[:, cable[0]] == when, 1 - damage, 1.0)
            return np.stack([1 - p_one, p_one], axis=-1)

        def true_parents(self):
            parents = {v: set(pa) for v, pa in super().true_parents().items()}
            parents[self.state_vars[cable[1]]].add(self.state_vars[cable[0]])
            inputs = self.state_vars + self.action_vars
            return {v: tuple(x for x in inputs if x in parents[v]) for v in self.state_vars}

    Drifted.worn, Drifted.cable = worn, cable
    return Drifted


def coffee_envs() -> dict:
    # The coffee robot (64 states). Changed: the user's coffee is delivered or kept less often (new
    # probabilities), and without the umbrella the robot gets or keeps its coffee half as often (umbrella
    # is a new parent of hrc). Chosen among such changes as one after which the old policy loses value.
    names = Coffee("coffee", seed=0).state_vars
    changed = drifted(Coffee, worn=names.index("huc"), cable=(names.index("umbrella"), names.index("hrc")))
    return {"A": Coffee("coffee", seed=0), "B": changed("coffee", seed=0)}


def chemistry_envs(n_objects: int = 6) -> dict:
    # Chemistry with two colours (2^n states) and a random reaction graph. Changed: object 1 takes
    # colour 1 less often, and the first object with at most 2 parents gets a new parent (the first
    # object that is not one already).
    make = dict(n_objects=n_objects, n_colours=2, seed=0)
    before = Chemistry(**make)
    names, parents = before.state_vars, before.true_parents()
    target = next(i for i, v in enumerate(names) if i != 1 and len(parents[v]) <= 3)
    source = next(j for j, v in enumerate(names) if j != target and v not in parents[names[target]])
    return {"A": before, "B": drifted(Chemistry, worn=1, cable=(source, target))(**make)}


DOMAINS = {
    "SysAdmin, 6 machines": lambda: make_envs(6),
    "Coffee robot": coffee_envs,
    "Chemistry, 6 objects": chemistry_envs,
}


# ---------------------------------------------------------------- guarantees after a change, and baselines


def flat_intervals(data: Dataset, delta: float = DELTA) -> IntervalMDP:
    # The interval MDP with no structure: one Clopper-Pearson interval for every P(s' | s, a), from the
    # visits of (s, a) alone. delta is split over all entries, so all intervals hold together with
    # probability >= 1 - delta. A pair (s, a) never visited gets [0, 1].
    S, K = len(data.B), len(data.actions)
    counts = np.zeros((S, K, S))
    state = data.state_index(data.df[data.state_vars].values)
    after = data.state_index(data.df[data.next_vars].values)
    np.add.at(counts, (state, data.action_index(), after), 1)
    visits = np.broadcast_to(counts.sum(2, keepdims=True), counts.shape)
    tail = delta / counts.size / 2
    with np.errstate(invalid="ignore"):
        lo = np.where(counts > 0, stats.beta.ppf(tail, counts, visits - counts + 1), 0.0)
        hi = np.where(counts < visits, stats.beta.ppf(1 - tail, counts + 1, visits - counts), 1.0)
    return IntervalMDP(np.nan_to_num(lo, nan=0.0), np.nan_to_num(hi, nan=1.0), data.reward)


def worst_case_actions(model: Model, lower: np.ndarray) -> np.ndarray:
    # The actions that are best against the worst kernel inside the network's intervals.
    return network_backup(model, lower, "adversarial").argmax(1)


def guarantee_trial(envs: dict, n_old: int, n_new: int, seed: int, keep_parents: bool = False) -> list[dict]:
    # One run of the update on one domain, and every way to certify a policy for the changed system.
    # One row per way: its lower bound, the true value of its policy, and whether the bound holds.
    old_model = learn_model_from_inputs(envs["A"], collect(envs["A"], n_old, seed=10 * seed + 1))
    table = collect(envs["B"], n_new, seed=10 * seed + 2)
    n, reward = len(old_model.data.state_vars), old_model.data.reward
    old = value_iteration.solve(old_model.mdp.L, reward, GAMMA)

    updated, flagged = update_model(
        old_model, envs["B"], table, keep_parents=keep_parents
    )  # the test decides what to pool
    new_only, _ = update_model(
        old_model, envs["B"], table, flagged=np.ones(n, bool), keep_parents=keep_parents
    )  # nothing pooled
    all_pooled, _ = update_model(old_model, envs["B"], table, flagged=np.zeros(n, bool))  # no test at all
    both = dataclasses.replace(
        old_model.data, df=pd.concat([old_model.data.df, updated.data.df], ignore_index=True)
    )

    policy, rounds = policy_iteration(updated.mdp.L, reward, old.pi)
    robust_lower = network_bracket(updated, "adversarial")
    robust = worst_case_actions(updated, robust_lower)
    flat_new = robust_vi.solve(flat_intervals(updated.data), GAMMA)
    flat_both = robust_vi.solve(flat_intervals(both), GAMMA)
    no_test_lower = network_bracket(all_pooled, "adversarial")

    P = kernel_of(envs["B"], updated)  # the true changed system
    best = value_iteration.solve(P, reward, GAMMA).V
    truly = np.isin(np.arange(n), [envs["B"].worn, envs["B"].cable[1]])
    true_edges = edges(envs["B"].true_parents())
    ways = {
        "update, improved policy, pooled intervals": (
            policy,
            network_bracket(updated, "adversarial", policy),
        ),
        "update, improved policy, new-data intervals": (
            policy,
            network_bracket(new_only, "adversarial", policy),
        ),
        "update, robust policy, pooled intervals": (robust, robust_lower),
        "update, robust policy, new-data intervals": (
            robust,
            network_bracket(new_only, "adversarial", robust),
        ),
        "no test: all data pooled, network": (worst_case_actions(all_pooled, no_test_lower), no_test_lower),
        "no structure: new data only": (flat_new.pi, flat_new.V),
        "no structure: all data pooled": (flat_both.pi, flat_both.V),
    }
    shared = {
        "new transitions": n_new,
        "seed": seed,
        "changed mechanisms missed": int((truly & ~flagged).sum()),
        "unchanged mechanisms flagged": int((~truly & flagged).sum()),
        "true edges missed, update": len(true_edges - edges(updated.graph.parents)),
        "true edges missed, new data only": len(true_edges - edges(new_only.graph.parents)),
        "linear systems solved": len(rounds),
        "best value": best.mean(),
        "value of the old policy": value_iteration.policy_value(P, reward, old.pi, GAMMA).mean(),
    }
    rows = []
    for way, (way_policy, lower) in ways.items():
        value = value_iteration.policy_value(P, reward, way_policy, GAMMA)
        rows.append(
            shared
            | {
                "way": way,
                "lower bound": lower.mean(),
                "true value": value.mean(),
                "bound holds": bool((lower <= value + 1e-6).all()),
            }
        )
    return rows
