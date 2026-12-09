"""Part 1 of the tool: learn a model from data (S2-S7), then solve it (S8).

A Method names one choice per step. The learner is one of:

    "causal"     S2 discovery -> S3 selection -> S4 parameter learning -> a factored interval MDP
                 discovery: "bic" | "pcmci+" | "ges" | "dynotears" | "oracle" (the true graph, given)
                            | "full" (the full factored graph: every slice-t input a parent of every
                            x_i', no same-step edge; discovery/full_factored.py)
                            | "sparse" (x_i and its own action variables only: discovery/sparse.py;
                            discovery_options {"actions": "all" | "by_index"})
                            | a control graph (discovery/controls.py: "logger_markov", "random_matched",
                            "plus_one"; built from the truth by the sweep and given like the oracle's)
                 selection: "bic_best" | "given" (for the oracle and the controls)
    "flat_rmdp"  baseline: one interval per (s, a, s'), no structure      -> an interval MDP
    "flat_mdp"   baseline: the plug-in MDP from counts, no guarantee      -> an exact MDP (L == U)
    "difarl"     baseline: DiFaRL's action groups, model-free, no guarantee -> action groups
    "offline_dqn", "offline_cql"
                 baselines: offline deep Q-learning on the logged data (baselines/offline_q.py),
                 model-free, no guarantee; nothing to learn before the solver, which trains
    "spibb", "sl_spibb"
                 baselines: safe policy improvement over the (estimated) behaviour policy, flat
                 (Laroche et al.) or with structure learning (Simao & Spaan; baselines/spibb.py)
    "factored_spibb"
                 reference: Factored SPIBB (Simao & Spaan, AAAI 2019), the factored model on a GIVEN
                 graph (discovery "oracle", selection "given": the true graph), solved like SPIBB
    "focus"      baseline: FOCUS's CI-test structure + a MOPO-penalised factored model (discrete
                 version, baselines/focus.py) -> an exact MDP with a penalised reward
    "oracle"     not a learner: the true observed MDP (baselines/true_model.py), exact (L == U, for
                 "vi") or within +-tol (for "robust_vi"); the sweep gives it the true kernel

and the solver one of (which ones fit which learner: SOLVERS_FOR):

    "box_robust_vi"     relax the factored set to its box (Schnitzer et al.'s IA), then robust VI
    "vertex_robust_vi"  exact robust VI over the factored set (0/1 state variables only)
    "robust_vi"         robust VI on an interval MDP (solver_options nature="cooperative": the optimistic
                        mirror, an upper bound and no guarantee; the default "adversarial" is the promise)
    "vi"                value iteration on an exact MDP
    "fqi"               DiFaRL's decomposed fitted Q iteration (uses the data again)
    "greedy_q"          train the Q-network on the data (step "training"), then its greedy policy
    "spibb"             Pi_b-SPIBB policy iteration (a stochastic policy)

Every step runs either in this process (limits=None) or in its own process with a memory and time
limit (Limits). A step that fails stops the method: Result.status says how ("memout", "timeout",
"error") and Result.failed_step where.
"""

import dataclasses
import inspect
import math
import time
import warnings
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np

from scm_to_mdp.baselines import difarl, flat_mdp, flat_rmdp, focus, offline_q, spibb, true_model
from scm_to_mdp.compilation import product_bounds
from scm_to_mdp.core import (
    NEXT_MARK,
    ActionGroups,
    Dataset,
    FactorBounds,
    Graph,
    IntervalMDP,
    NotApplicable,
    Reward,
    Solution,
)
from scm_to_mdp.scm_learning import nbn_intervals, nbn_point
from scm_to_mdp.selection import bic_best, given
from scm_to_mdp.solving import (
    factored_robust_vi,
    nature_mdp,
    recursive_robust_vi,
    robust_vi,
    value_iteration,
    vertex_robust_vi,
)
from scm_to_mdp.utils.limits import run_limited

LEARNERS = (
    "causal",
    "flat_rmdp",
    "flat_mdp",
    "difarl",
    "offline_dqn",
    "offline_cql",
    "spibb",
    "sl_spibb",
    "focus",
    "factored_spibb",
    "kwik",
    "certified",
    "oracle",
)
# neither ours nor the oracle
BASELINES = tuple(x for x in LEARNERS if x not in ("causal", "kwik", "certified", "oracle"))
OFFLINE_Q = ("offline_dqn", "offline_cql")
POINT_ALPHA = 1.0  # X -> MDP: Laplace (Dirichlet(1) posterior mean; scm_learning/nbn_point.py)
WIDEN_K = 2  # BIC -> IMDP (hull / padded): inputs added to every family (scm_learning/nbn_intervals.py)
CQL_ALPHA = 0.1  # offline CQL's penalty weight (baselines/offline_q.py says how it was chosen)
GIVEN_GRAPHS = ("oracle", "logger_markov", "random_matched", "plus_one")  # graphs given, not discovered
FIXED_GRAPHS = ("full", "sparse")  # graphs fixed in advance, no discovery (baselines)
DISCOVERY = ("bic", "pcmci+", "ges", "dynotears", "consistency") + FIXED_GRAPHS + GIVEN_GRAPHS
SELECTION = {"bic_best": bic_best.select, "given": given.select}
KWIK_DISCOVERY = (
    "strehl",
    "met_rmax",
    "consistency_sets",
)  # discovery/kwik_structure.py: Strehl et al. 2007, Met-Rmax
KWIK_MODES = ("s4", "kwik", "point", "spibb")  # kwik_learn
# Schnitzer, Abate, Parker (AAAI 2026): interval arithmetic (box), McCormick, exact (vertex products); and
# value iteration on nature's MDP at the robust ("worst") or optimistic ("best") fixed point (nature_mdp)
SET_SOLVERS = ("box_robust_vi", "mccormick_robust_vi", "exact_robust_vi", "worst_mdp_vi", "best_mdp_vi")
SOLVERS_FOR = {
    "causal": (
        "box_robust_vi",
        "vertex_robust_vi",
        "mccormick_robust_vi",
        "exact_robust_vi",
        "worst_mdp_vi",
        "best_mdp_vi",
        "vi",
    ),  # fmt: skip
    "kwik": SET_SOLVERS + ("vi", "spibb"),
    # "Pay as You Assume": discovery/certified_parents.py + scm_learning/hull_intervals.py
    "certified": SET_SOLVERS + ("recursive_robust_vi",),
    "flat_rmdp": ("robust_vi", "worst_mdp_vi", "best_mdp_vi"),  # nature's MDP of the joint set
    "flat_mdp": ("vi", "robust_vi"),
    "difarl": ("fqi",),
    "offline_dqn": ("greedy_q",),
    "offline_cql": ("greedy_q",),
    "spibb": ("spibb",),
    "sl_spibb": ("spibb",),
    "focus": ("vi",),
    "factored_spibb": ("spibb",),
    "oracle": ("vi", "robust_vi"),
}
ROBUST_SOLVERS = (
    "box_robust_vi",
    "vertex_robust_vi",
    "mccormick_robust_vi",
    "exact_robust_vi",
    "robust_vi",
    "recursive_robust_vi",  # solving/recursive_robust_vi.py (Mathiesen's recursive bound)
)
STEPS = ("discovery", "selection", "learning", "relax", "training", "solve")  # every step a method can have
STOPPED = ("timeout", "memout")
# Method names before 2026-10-26: the robust arms are interval MDPs, so "-> RMDP" became "-> IMDP" (and the
# per-(s,a) product reference a factored IMDP). sweep.read_results renames older rows on reading.
RENAMED = {
    "flat RMDP": "flat IMDP",
    "true graph -> RMDP (per-(s,a) product)": "true graph -> factored IMDP (per-(s,a) product)",
    **{
        f"{x} -> RMDP{tail}": f"{x} -> IMDP{tail}"
        for x in (
            "BIC",
            "PCMCI+",
            "GES",
            "DYNOTEARS",
            "true graph",
            "oracle",
            "logger-Markov graph",
            "random matched graph",
            "true graph + 1",
        )  # fmt: skip
        for tail in ("", " (hull)", " (padded)")
    },
}


def discovery_function(name: str):
    """fit(dataset, ...) -> Candidates of a discovery method (heavy libraries imported on use)."""
    if name == "bic":
        from scm_to_mdp.discovery import bic_search

        return bic_search.fit
    if name == "pcmci+":
        from scm_to_mdp.discovery import pcmci_plus

        return pcmci_plus.fit
    if name == "ges":
        from scm_to_mdp.discovery import ges

        return ges.fit
    if name == "dynotears":
        from scm_to_mdp.discovery import dynotears

        return dynotears.fit
    if name == "full":
        from scm_to_mdp.discovery import full_factored

        return full_factored.fit
    if name in KWIK_DISCOVERY:
        from scm_to_mdp.discovery import kwik_structure

        if name == "consistency_sets":  # the consistency family as a structure (survivors per factor, action)
            from scm_to_mdp.discovery import consistency_family

            return consistency_family.structure
        return kwik_structure.strehl_sl if name == "strehl" else kwik_structure.met_rmax
    if name == "sparse":
        from scm_to_mdp.discovery import sparse

        return sparse.fit
    if name == "consistency":
        from scm_to_mdp.discovery import consistency_family

        return consistency_family.fit
    from scm_to_mdp.discovery import oracle

    return oracle.fit


def _check_options(fn, options: dict, n_inputs: int, what: str):
    """Raise ValueError for an option that fn does not take (fn's first n_inputs are its inputs)."""
    allowed = list(inspect.signature(fn).parameters)[n_inputs:]
    unknown = sorted(set(options) - set(allowed))
    if unknown:
        raise ValueError(f"{what}: unknown options {unknown}; allowed: {allowed}")


# ==========================================================================================
# The choice of a method
# ==========================================================================================
@dataclass(frozen=True)
class Method:
    """One choice per step. Example:
        Method("causal", discovery="pcmci+", selection="bic_best", solver="box_robust_vi",
               discovery_options={"alpha": 0.01}, learning_options={"delta": 0.05})
    Options go to the function of their step (unknown names are an error)."""

    learner: str
    solver: str
    discovery: str | None = None
    selection: str | None = None
    discovery_options: dict = field(default_factory=dict)
    learning_options: dict = field(default_factory=dict)
    solver_options: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.learner not in LEARNERS:
            raise ValueError(f"learner must be one of {LEARNERS}, not {self.learner!r}")
        if self.solver not in SOLVERS_FOR[self.learner]:
            raise ValueError(f"learner {self.learner!r} is solved with one of {SOLVERS_FOR[self.learner]}")
        if self.learner == "causal":
            if self.discovery not in DISCOVERY:
                raise ValueError(f"the causal learner needs discovery in {DISCOVERY}")
            if self.selection not in SELECTION:
                raise ValueError(f"the causal learner needs selection in {list(SELECTION)}")
            if (self.discovery in GIVEN_GRAPHS + FIXED_GRAPHS) != (self.selection == "given"):
                raise ValueError(
                    f"selection 'given' goes with the given graphs {GIVEN_GRAPHS} and the fixed graphs"
                    f" {FIXED_GRAPHS}, and only with them"
                )
            if self.discovery not in GIVEN_GRAPHS:
                _check_options(discovery_function(self.discovery), self.discovery_options, 1, "discovery")
            _check_options(causal_learner(self).learn, self.learning_options, 2, "learning")
        elif (
            self.learner == "factored_spibb"
        ):  # on the true graph (Simao & Spaan, AAAI 2019) or a learned one
            if self.discovery not in DISCOVERY or self.selection not in SELECTION:
                raise ValueError(
                    f"factored_spibb needs discovery in {DISCOVERY} and selection in {list(SELECTION)}"
                )
            if (self.discovery in GIVEN_GRAPHS + FIXED_GRAPHS) != (self.selection == "given"):
                raise ValueError(
                    "selection 'given' goes with the given and the fixed graphs, and only with them"
                )
            if self.discovery not in GIVEN_GRAPHS:
                _check_options(discovery_function(self.discovery), self.discovery_options, 1, "discovery")
            _check_options(spibb.factored_model, self.learning_options, 2, "learning (Factored SPIBB)")
        elif self.learner == "kwik":
            if self.discovery not in KWIK_DISCOVERY or self.selection is not None:
                raise ValueError(f"the kwik learner needs discovery in {KWIK_DISCOVERY} and no selection")
            _check_options(discovery_function(self.discovery), self.discovery_options, 1, "discovery")
            _check_options(kwik_learn, self.learning_options, 2, "learning (KWIK)")
            mode = self.learning_options.get("mode", "s4")
            fits = {"s4": SET_SOLVERS, "kwik": SET_SOLVERS, "point": ("vi",), "spibb": ("spibb",)}
            if mode not in KWIK_MODES or self.solver not in fits[mode]:
                raise ValueError(f"kwik mode {mode!r} is solved with one of {fits.get(mode)}")
        elif self.learner == "certified":
            from scm_to_mdp.discovery import certified_parents
            from scm_to_mdp.scm_learning import hull_intervals

            if self.discovery is not None or self.selection is not None:
                raise ValueError("the certified learner has its own discovery and no selection to choose")
            _check_options(certified_parents.fit, self.discovery_options, 1, "discovery (certified parents)")
            _check_options(hull_intervals.learn, self.learning_options, 2, "learning (hull intervals)")
            budget = self.learning_options.get("memory_budget_bytes") is not None
            if budget and self.solver != "recursive_robust_vi":
                raise ValueError("a memory budget is planned with the solver 'recursive_robust_vi' only")
        else:
            if self.discovery is not None or self.selection is not None:
                raise ValueError(f"learner {self.learner!r} has no discovery or selection to choose")
            if self.learner == "difarl":
                _check_options(difarl.groups, self.discovery_options, 1, "discovery (DiFaRL groups)")
            elif self.discovery_options:
                raise ValueError(f"learner {self.learner!r} takes no discovery options")
            learn_fn = {
                "flat_rmdp": flat_rmdp.learn,
                "flat_mdp": flat_mdp.learn,
                "spibb": spibb.flat_model,
                "sl_spibb": spibb.sl_model,
                "oracle": true_model.model,
            }.get(self.learner)
            if self.learner == "focus":
                learn_fn = focus.penalised_mdp
                _check_options(learn_fn, self.learning_options, 2, "learning (FOCUS)")
                learn_fn = None
            if learn_fn is not None:
                n_inputs = 2 if self.learner == "oracle" else 1
                _check_options(learn_fn, self.learning_options, n_inputs, "learning")
            elif self.learning_options and self.learner != "focus":
                raise ValueError(f"{self.learner} takes no learning options (its options are solver options)")
            exact = self.learning_options.get("tol", 0) == 0
            if self.learner == "oracle" and (self.solver == "vi") != exact:
                raise ValueError(
                    "the oracle is solved with 'vi' when tol = 0 and with 'robust_vi' when tol > 0"
                )
        solver_fn = {
            "box_robust_vi": robust_vi.solve,
            "vertex_robust_vi": vertex_robust_vi.solve,
            "robust_vi": robust_vi.solve,
            "vi": value_iteration.solve,
        }.get(self.solver)
        if solver_fn is not None:
            _check_options(solver_fn, self.solver_options, 3 if self.solver == "vi" else 2, "solver")
        elif self.solver in ("mccormick_robust_vi", "exact_robust_vi"):
            _check_options(factored_robust_vi.solve, self.solver_options, 4, "solver (Schnitzer et al.)")
        elif self.solver == "recursive_robust_vi":
            _check_options(recursive_robust_vi.solve, self.solver_options, 2, "solver (recursive bound)")
        elif self.solver in ("worst_mdp_vi", "best_mdp_vi"):
            _check_options(nature_mdp.solve, self.solver_options, 2, "solver (nature's MDP)")
            if "choice" in self.solver_options:
                raise ValueError("the choice is the solver's name: worst_mdp_vi or best_mdp_vi")
        elif self.solver == "spibb":
            _check_options(spibb.solve, self.solver_options, 2, "solver (SPIBB)")
        elif self.solver == "greedy_q":
            _check_options(offline_q.learn, self.solver_options, 2, "solver (offline Q-learning)")
            if self.learner == "offline_dqn" and "cql_alpha" in self.solver_options:
                raise ValueError("offline DQN has no CQL penalty (use learner 'offline_cql')")
        else:
            _check_options(difarl.fqi, self.solver_options, 3, "solver (FQI)")

    @property
    def role(self) -> str:
        """ "baseline" (no causal structure learned), "reference" (given the true graph: true graph ->
        IMDP, true graph -> MDP), "control" (given a wrong graph of a known kind: discovery/controls.py)
        or "ours"; "oracle": the true observed MDP given to the solver. The fixed graphs (no discovery:
        full-fact -> IMDP / MDP, sparse -> IMDP / MDP) are baselines."""
        if self.learner == "oracle":
            return "oracle"
        if self.learner == "factored_spibb":  # a baseline on a fixed graph; given the true graph: a reference
            if self.discovery == "oracle":
                return "reference"
            return "baseline" if self.discovery in FIXED_GRAPHS else "ours"
        if self.learner in ("kwik", "certified"):
            return "ours"
        if self.learner in BASELINES or self.discovery in FIXED_GRAPHS:
            return "baseline"
        if self.discovery == "oracle":
            return "reference"
        return "control" if self.discovery in GIVEN_GRAPHS else "ours"

    @property
    def guarantee(self) -> bool:
        """Whether the method's promise is meant as a lower bound on the true value (for "causal":
        when the selected graph contains the true parents; for "certified": when every state variable i
        has at most k_i parents, the assumed vector of bounds)."""
        adversarial = self.solver_options.get("nature", "adversarial") == "adversarial"  # robust_vi
        return (
            self.solver in ROBUST_SOLVERS
            and self.learner in ("causal", "kwik", "certified", "flat_rmdp", "oracle")
            and adversarial
        )

    def describe(self) -> dict:
        return {
            "learner": self.learner,
            "discovery": self.discovery,
            "selection": self.selection,
            "solver": self.solver,
            "role": self.role,
            "guarantee": self.guarantee,
        }


@dataclass(frozen=True)
class Limits:
    """Memory limit of every step (GB) and time limits (seconds) of some steps, by step name."""

    mem_gb: float = 8.0
    timeout_s: dict = field(
        default_factory=lambda: {"discovery": 60.0, "selection": 60.0, "learning": 60.0, "solve": 60.0}
    )


# ==========================================================================================
# What a method produced
# ==========================================================================================
@dataclass
class Result:
    method: Method
    status: str = "ok"  # "ok", or how the failed step stopped: "memout", "timeout", "error", "not_applicable"
    failed_step: str | None = None
    error: str | None = None
    steps: dict = field(default_factory=dict)  # step -> {"status", "seconds", "gb"}
    graph: Graph | None = None  # causal learner: the selected graph (S3)
    model: Any = None  # FactorBounds | IntervalMDP | ActionGroups (the learned model)
    solution: Solution | None = None  # after solve(): the policy and its promise
    info: dict = field(default_factory=dict)  # e.g. size of the graph class, DiFaRL's groups

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def row(self) -> dict:
        """Flat record of this result (one row of results.csv, without the evaluation)."""
        row = {**self.method.describe(), "status": self.status, "failed_step": self.failed_step}
        row["error"] = self.error
        for name in STEPS:
            if name in self.steps:
                for key, value in self.steps[name].items():
                    row[f"{name}_{'s' if key == 'seconds' else key}"] = value
        return {**row, **self.info}


def _run_step(result: Result, name: str, fn, x, limits: Limits | None):
    """fn(x) as step `name` of result; returns its output, or None when the step failed."""
    if limits is None:
        start = time.monotonic()
        try:
            value, status = fn(x), "ok"
        except MemoryError:
            value, status = None, "memout"
        except NotApplicable as err:  # not an error: the method does not apply to this model
            value, status = str(err), "not_applicable"
        except Exception as err:  # noqa: BLE001 - reported in the result, and as a warning
            value, status = repr(err), "error"
        seconds, gb = time.monotonic() - start, math.nan
    else:
        start = "spawn" if name == "training" else "fork"  # a network trains in a fresh process (limits.py)
        out = run_limited(
            fn, x, mem_gb=limits.mem_gb, timeout_s=limits.timeout_s.get(name), start_method=start
        )
        value, status, seconds, gb = out.value, out.status, out.seconds, out.peak_gb
    result.steps[name] = {"status": status, "seconds": seconds, "gb": gb}
    if status == "ok":
        return value
    result.status, result.failed_step = status, name
    if status == "not_applicable":
        result.error = value  # why (no warning: an expected outcome)
    if status == "error":
        result.error = value
        warnings.warn(f"step {name} failed: {value}", stacklevel=3)
    return None


# ==========================================================================================
# Learning (S2-S7) and solving (S8)
# ==========================================================================================
def kwik_learn(data: Dataset, structure, mode: str = "s4", hull: str = "accepted", delta: float = 0.05,
               behaviour: str = "mle"):  # fmt: skip
    """S4 of the kwik learner (scm_learning/kwik_intervals.py, baselines/spibb.kwik_model): "s4" our
    Clopper-Pearson sets with a hull over the candidates; "kwik" the learner's own predictions +- its
    accuracy; "point" its predictions with HALT for "don't know" (value iteration); "spibb" Factored
    Pi_b-SPIBB with the "don't know" pairs bootstrapped."""
    from scm_to_mdp.scm_learning import kwik_intervals

    if mode == "s4":
        return kwik_intervals.learn(data, structure, delta, hull)
    if mode == "kwik":
        return kwik_intervals.kwik_bounds(data, structure)
    if mode == "point":
        return kwik_intervals.kwik_point(data, structure)
    if mode == "spibb":
        return spibb.kwik_model(data, structure, behaviour)
    raise ValueError(f"mode must be one of {KWIK_MODES}, not {mode!r}")


def without_same_step(parents: dict) -> dict:
    """The slice-t parents only (Factored SPIBB's model has no same-step arcs: Simao & Spaan, Eq. 3)."""
    return {v: tuple(p for p in pa if not p.endswith(NEXT_MARK)) for v, pa in parents.items()}


def causal_learner(method: Method):
    """S4 of the causal learner: interval sets (nbn_intervals) for the robust solvers, point estimates
    (nbn_point, no guarantee) for value iteration ("X -> MDP")."""
    return nbn_point if method.solver == "vi" else nbn_intervals


def learning_steps(
    data: Dataset, method: Method, true_parents: dict | None = None, seed: int = 0, kernel=None
) -> list:
    """The steps of method's learner as (name, function of the previous output). seed: the run's seed,
    for the learners that draw random numbers (FOCUS's bootstrap ensemble) unless an option sets it.
    kernel: the oracle's true observed kernel on the data's action vectors [S, K, S] (tool/sweep.py)."""
    m = method
    if m.learner == "oracle":
        if kernel is None:
            raise ValueError("the oracle needs the true observed kernel (tool/sweep.py gives it)")
        return [("learning", lambda d: true_model.model(kernel, d, **m.learning_options))]
    if m.learner == "causal":
        if m.discovery in GIVEN_GRAPHS:
            if true_parents is None:
                raise ValueError(f"discovery {m.discovery!r} needs its graph as true_parents (tool/sweep.py)")
            discover = discovery_function("oracle")
            first = ("discovery", lambda d: discover(d, true_parents))
        else:
            discover = discovery_function(m.discovery)
            first = ("discovery", lambda d: discover(d, **m.discovery_options))
        select = SELECTION[m.selection]
        return [
            first,
            ("selection", lambda candidates: select(candidates, data)),
            ("learning", lambda graph: causal_learner(m).learn(data, graph, **m.learning_options)),
        ]
    if m.learner == "flat_rmdp":
        return [("learning", lambda d: flat_rmdp.learn(d, **m.learning_options))]
    if m.learner == "flat_mdp":
        return [("learning", lambda d: flat_mdp.learn(d, **m.learning_options))]
    if m.learner in OFFLINE_Q:
        return []  # model-free: the solver trains on the data
    if m.learner == "spibb":
        return [("learning", lambda d: spibb.flat_model(d, **m.learning_options))]
    if m.learner == "sl_spibb":
        return [("learning", lambda d: spibb.sl_model(d, **m.learning_options))]
    if m.learner == "factored_spibb":
        if m.discovery in GIVEN_GRAPHS:
            if true_parents is None:
                raise ValueError(f"discovery {m.discovery!r} needs its graph as true_parents (tool/sweep.py)")
            discover = discovery_function("oracle")
            first = ("discovery", lambda d: discover(d, true_parents))
        else:
            discover = discovery_function(m.discovery)
            first = ("discovery", lambda d: discover(d, **m.discovery_options))
        select = SELECTION[m.selection]
        return [
            first,
            ("selection", lambda candidates: select(candidates, data)),
            (
                "learning",
                lambda graph: spibb.factored_model(
                    data, without_same_step(graph.parents), **m.learning_options
                ),
            ),  # fmt: skip
        ]
    if m.learner == "kwik":
        discover = discovery_function(m.discovery)
        return [
            ("discovery", lambda d: discover(d, **m.discovery_options)),
            ("learning", lambda structure: kwik_learn(data, structure, **m.learning_options)),
        ]
    if m.learner == "certified":
        from scm_to_mdp.discovery import certified_parents
        from scm_to_mdp.scm_learning import hull_intervals

        return [
            ("discovery", lambda d: certified_parents.fit(d, **m.discovery_options)),
            ("learning", lambda structure: hull_intervals.learn(data, structure, **m.learning_options)),
        ]
    if m.learner == "focus":
        options = {"seed": seed, **m.learning_options}
        return [
            ("discovery", focus.discover),
            ("learning", lambda graph: focus.penalised_mdp(data, graph, **options)),
        ]
    return [("discovery", lambda d: ActionGroups(difarl.groups(d, **m.discovery_options)))]


def solver_steps(data: Dataset, method: Method, gamma: float, seed: int = 0) -> list:
    """The steps of method's solver as (name, function of the learned model). seed: the run's seed,
    for the solvers that draw random numbers (offline DQN / CQL) unless an option sets it."""
    opts = method.solver_options
    if method.solver == "box_robust_vi":
        return [("relax", product_bounds.compile), ("solve", lambda mdp: robust_vi.solve(mdp, gamma, **opts))]
    if method.solver == "vertex_robust_vi":
        return [("solve", lambda bounds: vertex_robust_vi.solve(bounds, gamma, **opts))]
    if method.solver in ("mccormick_robust_vi", "exact_robust_vi"):
        how = "mccormick" if method.solver == "mccormick_robust_vi" else "vertex"
        return [("solve", lambda bounds: factored_robust_vi.solve(bounds, gamma, how, **opts))]
    if method.solver == "recursive_robust_vi":
        return [("solve", lambda bounds: recursive_robust_vi.solve(bounds, gamma, **opts))]
    if method.solver in ("worst_mdp_vi", "best_mdp_vi"):
        choice = "worst" if method.solver == "worst_mdp_vi" else "best"
        return [("solve", lambda bounds: nature_mdp.solve(bounds, gamma, choice=choice, **opts))]
    if method.solver == "robust_vi":
        return [("solve", lambda mdp: robust_vi.solve(mdp, gamma, **opts))]
    if method.solver == "vi":

        def vi(mdp):
            if not np.array_equal(mdp.L, mdp.U):
                raise ValueError("solver 'vi' needs an exact MDP (L == U)")
            return value_iteration.solve(mdp.L, mdp.reward, gamma, **opts)

        compile_first = [("relax", product_bounds.exact)] if method.learner == "causal" else []
        if method.learner == "kwik":  # the KWIK predictions' product, HALT for "don't know"
            from scm_to_mdp.scm_learning import kwik_intervals

            compile_first = [("relax", lambda bounds: kwik_intervals.exact_with_halt(bounds, gamma))]
        return compile_first + [("solve", vi)]  # causal: the factor estimates' product, an exact MDP
    if method.solver == "spibb":
        return [("solve", lambda model: spibb.solve(model, gamma, **opts))]
    if method.solver == "greedy_q":
        alpha = {"cql_alpha": CQL_ALPHA} if method.learner == "offline_cql" else {}
        return [
            # partial: picklable, the training runs in a new process
            ("training", partial(_train_q, data, gamma, {"seed": seed} | alpha | opts)),
            ("solve", offline_q.greedy),
        ]
    return [("solve", lambda groups: difarl.fqi(data, groups.groups, gamma, **opts))]


def _train_q(data: Dataset, gamma: float, options: dict, _model=None):
    return offline_q.learn(data, gamma, **options)


SHARED_STEPS = ("discovery", "selection")


def _graph_view(x, data: Dataset):
    """result.graph of a learned structure: a Graph as is; a KwikStructure as the union of the candidates
    it used (KwikStructure.parents; for the structure metrics, the coverage of the learned graph and the
    saved models) with its share of "don't know"."""
    if x is None or isinstance(x, Graph):
        return x
    if hasattr(x, "floors"):  # CertifiedParents: the union of the kept sets at the default bounds
        label = lambda ks: "-".join("inf" if k is None else str(k) for k in ks)  # noqa: E731
        report = {"certified_lower_bounds": label(x.floors), "default_bounds": label(x.default)}
        return Graph(x.parents(x.default), report=report)
    known = [f.known.mean() for f in x.factors.values()]
    params = {f"kwik_{k}": v for k, v in x.params.items()}  # k, m, m_sub, eps(1), D, delta, accuracy
    return Graph(x.parents(data), report={"kwik_dont_know": float(1 - np.mean(known)), **params})


def _shared_key(method: Method):
    """Methods with the same discovery and selection (on the same data) share their graph: the causal
    learner and Factored SPIBB on a graph (one discovery for every compilation of it), and the kwik
    learner's structure (one per discovery and its options, for every S4 mode), and the certified
    learner's kept sets (one discovery for every vector of bounds)."""
    if method.learner == "certified":
        return ("certified_parents", tuple(sorted(method.discovery_options.items())), None)
    if method.learner not in ("causal", "factored_spibb", "kwik"):
        return None
    return (method.discovery, tuple(sorted(method.discovery_options.items())), method.selection)


def learn(
    data: Dataset,
    method: Method,
    limits: Limits | None = None,
    true_parents: dict | None = None,
    seed: int = 0,
    shared: dict | None = None,
    kernel=None,
) -> Result:
    """Learn a model from the data. true_parents: the graph of a given-graph discovery (the oracle's true
    parents, or a control graph); seed (the run's
    seed) only by learners that draw random numbers. shared: a dict kept across the methods of one
    dataset (tool/sweep.py): the first causal method with a given discovery and selection runs them and
    stores the graph (or how they stopped) and their step records; the others reuse it, so e.g.
    BIC -> IMDP, BIC -> IMDP (hull) and BIC -> MDP run BIC once and report the same discovery time.
    kernel: the oracle's true observed kernel (learning_steps)."""
    result, x = Result(method), data
    steps = learning_steps(data, method, true_parents, seed, kernel)
    if not steps:
        return result  # model-free: nothing before the solver
    key = _shared_key(method) if shared is not None else None
    if key is not None and key in shared:
        entry = shared[key]
        result.steps.update({name: dict(record) for name, record in entry["steps"].items()})
        result.info.update(entry["info"])
        if entry["graph"] is None:  # discovery or selection stopped: so does this method
            result.status, result.failed_step, result.error = (
                entry["status"],
                entry["failed_step"],
                entry["error"],
            )
            return result
        x = entry["graph"]
        result.graph = _graph_view(x, data)
        if result.graph is not None:
            result.info.update(result.graph.report)
        steps = [(name, step) for name, step in steps if name not in SHARED_STEPS]
    last_shared = [name for name, _ in steps if name in SHARED_STEPS][-1:] or [None]
    for name, step in steps:
        x = _run_step(result, name, step, x, limits)
        if (
            key is not None
            and key not in shared
            and name in SHARED_STEPS
            and (x is None or name == last_shared[0])
        ):
            graph = x if x is not None else None  # a Graph (causal, Factored SPIBB) or a KwikStructure
            shared[key] = {
                "steps": {s: dict(result.steps[s]) for s in SHARED_STEPS if s in result.steps},
                "info": dict(result.info) | (dict(getattr(graph, "report", {})) if graph is not None else {}),
                "graph": graph,
                "status": result.status,
                "failed_step": result.failed_step,
                "error": result.error,
            }
        if x is None:
            return result
        if isinstance(x, Graph):
            result.graph = x
            result.info.update(x.report)
        if name == "discovery" and method.learner in (
            "kwik",
            "certified",
        ):  # the structure goes on; a Graph view is kept
            result.graph = _graph_view(x, data)
            result.info.update(result.graph.report)
        if isinstance(x, ActionGroups):
            result.info["groups"] = len(x.groups)
        if isinstance(x, FactorBounds) or hasattr(x, "memory_budget_bytes"):  # or a LazyBounds
            result.info.update({k: v for k, v in x.info.items() if not k.startswith("_")})  # "_": internal
    result.model = x
    return result


RELAXATION_OF = {"box_robust_vi": "ia", "mccormick_robust_vi": "mccormick", "exact_robust_vi": "exact",
                 "robust_vi": "ia"}  # fmt: skip  # the robust solvers whose fixed point a worst MDP can reuse


def _robust_key(method: Method):
    """The key of a robust solve that "MDP (worst, <relaxation>)" of the same learner, graph and sets can
    reuse (the same learning: the IMDP arm of that relaxation), or None."""
    if method.solver == "worst_mdp_vi":
        relaxation = method.solver_options.get("relaxation", "ia")
    elif (
        method.solver in RELAXATION_OF and method.solver_options.get("nature", "adversarial") == "adversarial"
    ):
        if method.learner == "oracle" or (method.solver == "robust_vi" and method.learner != "flat_rmdp"):
            return None
        relaxation = RELAXATION_OF[method.solver]
    else:
        return None
    if method.learner == "flat_rmdp":
        relaxation = "ia"  # one factor: the three relaxations are the same set
    options = lambda d: tuple(sorted((k, repr(v)) for k, v in d.items()))  # noqa: E731
    return ("robust V", method.learner, method.discovery, options(method.discovery_options), method.selection,
            options(method.learning_options), relaxation)  # fmt: skip


def solve(
    result: Result,
    data: Dataset,
    gamma: float,
    limits: Limits | None = None,
    seed: int = 0,
    shared: dict | None = None,
) -> Result:
    """Solve the learned model: result.solution is the policy and its promise (in place). seed (the
    run's seed) is used only by solvers that draw random numbers. shared (the dict of tool/sweep.py for one
    dataset): an IMDP arm stores its robust value (or how its solve stopped), and the worst MDP of the same
    learning and relaxation reuses it: nature's kernel at that value (one inner problem per (s, a)) and
    value iteration, instead of the robust iteration again; when the IMDP arm stopped, the worst MDP stops
    in the same way (its own solve is that same iteration). Without an entry it solves on its own."""
    if not result.ok:
        return result
    method = result.method
    key = _robust_key(method) if shared is not None else None
    if key is not None and method.solver == "worst_mdp_vi" and key in shared:
        entry = shared[key]
        if isinstance(entry, dict):  # the IMDP arm's solve stopped
            result.status, result.failed_step = entry["status"], "solve"
            result.error = f"the IMDP arm's solve of the same set stopped ({entry['status']})"
            result.steps["solve"] = {"status": entry["status"], "seconds": 0.0, "gb": math.nan}
            result.info["solve_reused"] = "IMDP"
            return result
        relaxation = method.solver_options.get("relaxation", "ia")
        step = partial(nature_mdp.solve, gamma=gamma, relaxation=relaxation, choice="worst", V=entry)
        x = _run_step(result, "solve", step, result.model, limits)
        if x is None:
            return result
        result.solution = x
        result.info |= {
            "solve_reused": "IMDP",
            "solve_iterations": x.iterations,
            "solve_iteration_s": x.iteration_s,
        }
        return result
    x = result.model
    for name, step in solver_steps(data, result.method, gamma, seed):
        x = _run_step(result, name, step, x, limits)
        if x is None:
            if key is not None and method.solver != "worst_mdp_vi" and result.status in STOPPED:
                shared.setdefault(key, {"status": result.status})  # the worst MDP stops the same way
            return result
        if isinstance(x, offline_q.QTable):
            result.model = x  # what was learned: the Q-table (kept and saved)
    result.solution = x
    if getattr(x, "iterations", None) is not None:  # value iteration: its sweeps and their mean time
        result.info |= {"solve_iterations": x.iterations, "solve_iteration_s": x.iteration_s}
    if key is not None and method.solver != "worst_mdp_vi" and key not in shared:
        shared[key] = np.asarray(x.V, dtype=float)  # the robust value, for the worst MDP of this set
    return result


# ---- another reward on the same model (reward transfer, S9) -----------------------------------------
MODEL_FREE = ("offline_dqn", "offline_cql", "difarl")  # no model to re-plan: their policy is kept


def with_reward(model, reward: Reward):
    """The learned model with another reward (the dynamics, sets or estimates untouched). FOCUS's
    uncertainty penalty is re-applied on the new reward's scale."""
    if isinstance(model, IntervalMDP) and "penalty" in model.info:
        step = reward.R[:, :, None] + reward.r_next[None, None, :]
        scale = float(step.max() - step.min()) or 1.0
        reward = Reward(reward.R - scale * model.info["penalty"], reward.r_next, reward.terminal)
    return dataclasses.replace(model, reward=reward)


def replan(
    result: Result, data: Dataset, gamma: float, limits: Limits | None = None, seed: int = 0
) -> Result:
    """result under the reward carried by data (the same transitions, another reward), without
    re-learning: a model-based method re-solves its learned model; a model-free one (MODEL_FREE)
    keeps its policy and has no promise for this reward (V = NaN)."""
    if not result.ok or result.solution is None:
        return result
    if result.method.learner in MODEL_FREE:
        out = Result(result.method, graph=result.graph, info=dict(result.info), model=result.model)
        old = result.solution
        out.solution = Solution(np.full_like(old.V, np.nan, dtype=float), old.pi, old.probs)
        return out
    out = Result(
        result.method,
        graph=result.graph,
        info=dict(result.info),
        model=with_reward(result.model, data.reward),
    )
    return solve(out, data, gamma, limits, seed)


def oracle_methods(tol: float = true_model.TOL) -> dict[str, Method]:
    """The oracle of every grid: the true observed MDP, exact (-> MDP, value iteration) and within
    +-tol (-> RMDP, robust value iteration; baselines/true_model.py)."""
    return {
        "oracle -> IMDP": Method("oracle", "robust_vi", learning_options={"tol": tol}),
        "oracle -> MDP": Method("oracle", "vi"),
    }


def standard_methods(
    max_parents: int | None = 3,
    delta: float = 0.05,
    exact: bool = True,
    deep: bool = False,
    state_parents: int = 3,
    spibb_options: dict | None = None,
    sl_spibb_options: dict | None = None,
    factored_spibb_options: dict | None = None,
    sparse_actions: str = "all",
) -> dict[str, Method]:
    """Every named method (experiments/exp1 and exp2 pick theirs in their protocol.py):
    ours (BIC / PCMCI+ / GES / DYNOTEARS -> IMDP; BIC -> IMDP with hull or padded families; the same
    four discoveries -> MDP, point estimates and value iteration, with true graph -> MDP), the references
    (true graph -> IMDP with the box relaxation of our robust arms; with `exact`, for 0/1 state
    variables, also true graph -> factored IMDP (per-(s,a) product): robust VI over the products of the factor
    intervals, Schnitzer et al.'s exact solver, which is exact per (s, a) but still lets nature choose
    every (s, a) independently; the pair measures what the box costs), the controls (given wrong
    graphs of a known kind, discovery/controls.py: logger-Markov graph, random matched graph, true
    graph + 1, each -> IMDP with the box), the full factored graph (full-fact -> IMDP / MDP: every
    slice-t input a parent of every next-state variable, no discovery), the sparse graph (sparse ->
    IMDP / MDP: each x_i' gets x_i and its own action variables, `sparse_actions` "all" | "by_index",
    discovery/sparse.py) and the baselines (flat IMDP,
    flat MDP, DiFaRL, flat SPIBB, SL-SPIBB with candidate parent sets of `state_parents` state
    variables, FOCUS; with `deep`, also offline DQN and offline CQL) and Factored SPIBB on the true
    graph (a reference: its structure is given, Simao & Spaan, AAAI 2019). Every baseline uses the
    defaults of its module in baselines/."""
    causal = {"selection": "bic_best", "learning_options": {"delta": delta}}
    oracle = {"discovery": "oracle", "selection": "given", "learning_options": {"delta": delta}}
    methods = {
        "BIC -> IMDP": Method(
            "causal",
            "box_robust_vi",
            discovery="bic",
            discovery_options={"max_parents": max_parents},
            **causal,
        ),
        "PCMCI+ -> IMDP": Method(
            "causal", "box_robust_vi", discovery="pcmci+", discovery_options={"alpha": 0.01}, **causal
        ),
        "GES -> IMDP": Method("causal", "box_robust_vi", discovery="ges", **causal),
        "DYNOTEARS -> IMDP": Method("causal", "box_robust_vi", discovery="dynotears", **causal),
        # BIC's graph, with each family widened by the WIDEN_K inputs that BIC ranks next
        # (scm_learning/nbn_intervals.py): the hull over the families, or one padded family
        **{
            f"BIC -> IMDP ({label})": Method(
                "causal",
                "box_robust_vi",
                discovery="bic",
                discovery_options={"max_parents": max_parents},
                selection="bic_best",
                learning_options={"delta": delta, "widen": widen, "k": WIDEN_K},
            )
            for label, widen in (("hull", "hull"), ("padded", "pad"))
        },
        # the references: the true graph given, with the exact product set (Schnitzer et al.'s exact
        # solver, 0/1 variables; else the box relaxation, as our arms) or with point estimates and VI
        "true graph -> IMDP": Method("causal", "box_robust_vi", **oracle),
        # no discovery: the full factored graph, given (discovery/full_factored.py)
        "full-fact -> IMDP": Method("causal", "box_robust_vi", **(oracle | {"discovery": "full"})),
        # no discovery: x_i and its own actions only (discovery/sparse.py)
        "sparse -> IMDP": Method(
            "causal",
            "box_robust_vi",
            **(oracle | {"discovery": "sparse", "discovery_options": {"actions": sparse_actions}}),
        ),
        **(
            {
                "true graph -> factored IMDP (per-(s,a) product)": Method(
                    "causal", "vertex_robust_vi", **oracle
                )
            }
            if exact
            else {}
        ),
        # the controls: wrong graphs of a known kind, learned and solved as the true graph
        **{
            label: Method("causal", "box_robust_vi", **(oracle | {"discovery": control}))
            for label, control in (
                ("logger-Markov graph -> IMDP", "logger_markov"),
                ("random matched graph -> IMDP", "random_matched"),
                ("true graph + 1 -> IMDP", "plus_one"),
            )
        },
        # certainty equivalence: the same discovery and selection, point estimates (nbn_point,
        # Laplace), value iteration; no guarantee. "true graph -> MDP" is their reference.
        "BIC -> MDP": Method(
            "causal",
            "vi",
            discovery="bic",
            discovery_options={"max_parents": max_parents},
            selection="bic_best",
            learning_options={"alpha": POINT_ALPHA},
        ),
        "PCMCI+ -> MDP": Method(
            "causal",
            "vi",
            discovery="pcmci+",
            discovery_options={"alpha": 0.01},
            selection="bic_best",
            learning_options={"alpha": POINT_ALPHA},
        ),
        "GES -> MDP": Method(
            "causal", "vi", discovery="ges", selection="bic_best", learning_options={"alpha": POINT_ALPHA}
        ),
        "DYNOTEARS -> MDP": Method(
            "causal",
            "vi",
            discovery="dynotears",
            selection="bic_best",
            learning_options={"alpha": POINT_ALPHA},
        ),
        "true graph -> MDP": Method(
            "causal", "vi", discovery="oracle", selection="given", learning_options={"alpha": POINT_ALPHA}
        ),  # fmt: skip
        "full-fact -> MDP": Method(
            "causal", "vi", discovery="full", selection="given", learning_options={"alpha": POINT_ALPHA}
        ),  # fmt: skip
        "sparse -> MDP": Method(
            "causal",
            "vi",
            discovery="sparse",
            discovery_options={"actions": sparse_actions},
            selection="given",
            learning_options={"alpha": POINT_ALPHA},
        ),
        "flat IMDP": Method("flat_rmdp", "robust_vi", learning_options={"delta": delta}),
        "flat MDP": Method("flat_mdp", "vi"),
        "DiFaRL": Method(
            "difarl", "fqi", discovery_options={"p_threshold": 0.005}, solver_options={"max_iter": 30}
        ),
    }
    # SPIBB's count threshold m, SL-SPIBB's eps and the baseline policy (baselines/spibb.py)
    methods["flat SPIBB"] = Method("spibb", "spibb", learning_options=dict(spibb_options or {}))
    methods["Factored SPIBB (true graph)"] = Method(
        "factored_spibb", "spibb", discovery="oracle", selection="given",
        learning_options=dict(factored_spibb_options or {}),
    )  # fmt: skip
    methods["SL-SPIBB"] = Method(
        "sl_spibb", "spibb", learning_options={"d": state_parents, **(sl_spibb_options or {})}
    )
    methods["FOCUS"] = Method("focus", "vi")
    if deep:
        methods["offline DQN"] = Method("offline_dqn", "greedy_q")
        methods["offline CQL"] = Method("offline_cql", "greedy_q")
    return methods
