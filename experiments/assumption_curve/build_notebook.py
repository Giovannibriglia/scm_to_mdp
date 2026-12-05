"""Builds assumption_curve.ipynb (the notebook imports the package; the validation runs are read from
outputs/assumption_curve/runs.jsonl, written by run_all.py). Text placeholders are filled after the runs."""

import json
import sys

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})


md(r"""
# The assumption curve: a guarantee for every assumed bound on the number of parents

**What this notebook does.** It defines one method for any discrete factored MDP learned from logged transitions, offline or online, and tests it. The method takes **no bound** from the user. It returns, all on **one event of probability at least $1-\delta$**:

1. for every state variable, a **lower bound $L_i$** on its number of parents (the data refute every smaller number);
2. for every edge, a **label**: *certified with no assumption*, *certified if at most $k$ parents*, or *possible*;
3. for every assumed bound $k$ (and with no assumption), a **robust policy and a lower bound on its value**, valid if every variable has at most $k$ parents.

The user picks $k$ after seeing the curve: since everything holds on one event, the choice is free. Bounds below some $L_i$ are refuted and not offered. A **memory budget** can be given (default: the RAM available); if the planner does not fit, state variables are dropped and the guarantee stays valid, only looser.

SUMMARY_PLACEHOLDER
""")

md(r"""
## 1. How it works

| Step | What | Why it is valid | Source |
|---|---|---|---|
| Level | a cell of a set $Q$ of $s$ inputs gets $\alpha(Q)=\frac{\delta}{V}\big[\tfrac12\tfrac{w_s}{\binom Ds\,\mathrm{cells}(Q)}+\tfrac12\tfrac{1}{\prod_j(1+c_j)}\big]$, $w_s=\tfrac{6}{\pi^2(s+1)^2}$ | a weighted union bound fixed before the data; the sum over every cell of every set is at most $\delta$ | Langford 2005, Thm 4.1; Howard et al. 2021, Thm 1 |
| Interval | a time-uniform interval for the average probability of a cell | Ville's inequality on a mixture; valid at every number of transitions | `order_model_discrete`, Statement 4 |
| Test | two cells $c,c'$ reject a parent set $P$ if $\mathrm{lo}_c-\mathrm{hi}_{c'}>\mathrm{TV}_P(c,c')$ | if the parents are inside $P$, a cell's average is a mixture of $P$'s conditionals | `order_model_discrete`, Statement 3 |
| Kept sets per $k$ | one pool of tests per variable for all $k$; an exact search returns the untested-surviving sets as blocks, without listing all $\binom Dk$ sets | rejection is downward closed, so kept sets are upward closed | algorithm_claude (facet branching) |
| Lower bound, labels | $L_i$ = first $k$ with a kept set; $x$ certified at $k$ if in every kept set; *no assumption* if "all inputs but $x$" is rejected | on the event no superset of the parents is ever rejected | `general_cd`, Statement 6 |
| Intervals at $k$ | hull over kept sets ∩ the cell of their union ∩ the cell of all inputs | each of the three contains the truth on the event (if at most $k$ parents) | ours |
| Planner | robust value iteration; inner minimum by the recursive bound, factor by factor (sorting), any number of values; reported value $V_{t+1}-\frac{\gamma}{1-\gamma}\,\mathrm{step}$ | a lower bound on the value of the greedy policy for every kernel in the product of intervals | Mathiesen thesis eq. 9.18, Lemma 9.1 |
| Memory budget | worst case from the domains before the data; if too small, drop state variables (hull of the intervals, block minimum of the reward), first those that cannot reach the reward | a hull of valid intervals is valid; the coarse model simulates the concrete one | Mathiesen thesis Def. 9.3, Prop. 9.3; Badings thesis Thm 5.23 |

The code is the package `scm_to_mdp.assumption_curve` (unit tests in `tests/assumption_curve`); the validation runs are `experiments/assumption_curve/run_all.py`, one process per run.
""")

md("## 2. Using it")

code(r'''
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scm_to_mdp.assumption_curve import RewardModel, Transitions, assumption_curve
from scm_to_mdp.envs.sysadmin import SysAdmin
from scm_to_mdp.plotting.style import setup

%matplotlib inline
import matplotlib.pyplot as plt

setup()
plt.rcParams.update({"figure.dpi": 130, "axes.grid": False})
FIGURES = Path("outputs/assumption_curve")
FIGURES.mkdir(parents=True, exist_ok=True)
''')

code(r'''
# data: 10,000 transitions of a uniformly random logger on a SysAdmin ring of 5 machines
env = SysAdmin(5, 0)
truth = env.ground_truth()
env.rng = np.random.default_rng(0)
d = truth.learner_spec.read(env.sample(500, 20, "random"))
data = Transitions(d.df[d.inputs].to_numpy(), tuple(d.cards[x] for x in d.inputs), d.df[d.next_vars].to_numpy(), n_state=len(d.state_vars), names=tuple(d.inputs))
cards = [d.cards[v] for v in d.state_vars]
reward = RewardModel.from_tables(d.reward.R, d.reward.r_next, d.reward.terminal, cards, d.actions)

start = time.perf_counter()
result = assumption_curve(data, reward, discount=0.95, delta=0.05)  # no bound, no budget: the defaults
print(f"{time.perf_counter() - start:.1f} s; lower bounds on the number of parents: {result.lower_bounds}")
labels = pd.DataFrame({d.state_vars[i]: {d.inputs[x]: lab for x, lab in s.labels.items()} for i, s in enumerate(result.structures)}).T
display(labels.style.set_caption("label of every edge (row: next-state variable, column: input)"))
display(pd.DataFrame([{"k": "no assumption" if p.bound is None else p.bound, "offered": p.valid,
                       "guaranteed value (mean over states)": p.mean_lower if p.valid else None,
                       "optimistic value": float(p.upper.mean()) if p.valid else None} for p in result.points])
        .set_index("k").style.set_caption("the curve: one guarantee per assumed bound").format(precision=2, na_rep="refuted"))
''')

md("## 3. Validation: SysAdmin 5, Coffee, Chemistry (5 seeds, 10,000 and 100,000 transitions)")

code(r'''
runs = [json.loads(line) for line in Path("outputs/assumption_curve/runs.jsonl").read_text().splitlines()]
errors = [r for r in runs if "error" in r]
runs = [r for r in runs if "error" not in r]
print(f"{len(runs)} runs, {len(errors)} errors")
main = [r for r in runs if r["budget"] == "none"]
structure = pd.DataFrame([{"domain": r["domain"], "transitions": r["transitions"], "seed": r["seed"],
                           "true edges": r["true edges"], "wrong labels": r["wrong labels"], "lower bound above the truth": r["L wrong"],
                           "lower bound = in-degree (share)": np.mean([L == t for L, t in zip(r["lower bounds"], r["in-degrees"])]),
                           **{f"edges: {k}": v for k, v in r["labels"].items()}} for r in main]).fillna(0)
display(structure.groupby(["domain", "transitions"]).mean(numeric_only=True).drop(columns="seed")
        .style.set_caption("structure (mean over 5 seeds); a wrong label or a lower bound above the truth would be a failure").format(precision=2))
''')

code(r'''
rows = []
for r in main:
    for p in r["points"]:
        if p["valid"]:
            rows.append({"domain": r["domain"], "transitions": r["transitions"], "seed": r["seed"], "k": "none" if p["k"] is None else p["k"],
                         "guaranteed": p["guaranteed"], "true value": p["true value"], "optimistic": p["optimistic"], "sound": p["sound"],
                         "truth inside": p.get("truth inside"), "width": p.get("width"), "optimum": r["optimum"]})
curve = pd.DataFrame(rows)
print("every guaranteed value below the true value of its policy, in every state:", bool(curve["sound"].all()))
print("every interval contains the truth:", bool(curve["truth inside"].all()))
display(curve.groupby(["domain", "transitions", "k"])[["guaranteed", "true value", "optimistic", "width", "optimum"]].mean()
        .style.set_caption("the curve (mean over 5 seeds); k offered only where no variable is known to have more parents").format(precision=2))
''')

code(r'''
base = pd.DataFrame([{"domain": r["domain"], "transitions": r["transitions"], "seed": r["seed"], "method": m, **v}
                     for r in main for m, v in r["baselines"].items()])
display(base.groupby(["domain", "transitions", "method"])[["missed", "extra", "guaranteed", "true value", "width", "seconds"]].mean()
        .join(base.groupby(["domain", "transitions", "method"])[["truth inside", "sound"]].mean())
        .style.set_caption("baselines (mean over 5 seeds; 'truth inside', 'sound': share of runs)").format(precision=2))
''')

code(r'''
domains = ["SysAdmin 5", "Coffee", "Chemistry"]
colours = {10_000: "#E69F00", 100_000: "#0072B2"}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, dom in zip(axes, domains):
    part = curve[curve.domain == dom]
    ks = sorted({k for k in part.k if k != "none"})
    xs = {k: i for i, k in enumerate(ks + ["none"])}
    for n, colour in colours.items():
        sub = part[part.transitions == n]
        g = sub.groupby("k")[["guaranteed", "true value"]].agg(["mean", "min", "max"])
        order = [k for k in ks + ["none"] if k in g.index]
        x = [xs[k] for k in order]
        ax.plot(x, g.loc[order, ("guaranteed", "mean")], marker="o", ms=4, lw=1.5, color=colour, label=f"{n:,}: guaranteed")
        ax.fill_between(x, g.loc[order, ("guaranteed", "min")], g.loc[order, ("guaranteed", "max")], color=colour, alpha=0.15, lw=0)
        ax.plot(x, g.loc[order, ("true value", "mean")], ls="--", lw=1, color=colour, label=f"{n:,}: true value of the policy")
        b = base[(base.domain == dom) & (base.transitions == n)].groupby("method")["guaranteed"].mean()
        ax.axhline(b["CLeaR pipeline"], color=colour, lw=1.2, ls=(0, (1, 1.5)), label=f"{n:,}: CLeaR pipeline" if dom == domains[0] else None)
        ax.axhline(b["DYNOTEARS + interval"], color=colour, lw=1, ls="-.", alpha=0.8, label=f"{n:,}: DYNOTEARS + interval" if dom == domains[0] else None)
    ax.axhline(part["optimum"].iloc[0], color="0.4", lw=0.8, ls=":")
    ax.set_xticks(list(xs.values()))
    ax.set_xticklabels([str(k) for k in ks] + ["no\nassumption"], fontsize=7)
    ax.set_xlabel("assumed bound k on the number of parents")
    ax.set_title(f"{dom} (optimum {part['optimum'].iloc[0]:.1f}; smaller k refuted)", fontsize=8)
axes[0].set_ylabel("value (mean over states)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout()
fig.savefig(FIGURES / "curves.png", dpi=300, bbox_inches="tight")
plt.show()
''')

md("**Reading** READING_PLACEHOLDER")

md("## 4. Time and memory")

code(r'''
cost = pd.DataFrame([{"domain": r["domain"], "transitions": r["transitions"], "states": r["states"], "seconds (whole curve)": r["seconds"], "peak MB": r["peak MB"],
                      "seconds per point": np.mean([p["seconds"] for p in r["points"] if p["valid"]])} for r in main])
display(cost.groupby(["domain", "transitions"]).mean().style.set_caption("our method: discovery + every point of the curve, mean over 5 seeds").format(precision=1))
''')

md("## 5. A memory budget too small for the planner (Chemistry, 100,000 transitions)")

code(r'''
tight = [r for r in runs if r["budget"] != "none"]
rows = []
for r in tight + [r for r in main if r["domain"] == "Chemistry" and r["transitions"] == 100_000]:
    for p in r["points"]:
        if p["valid"]:
            rows.append({"budget beyond the data": "300 kB" if r["budget"] != "none" else "none (all RAM)", "k": "none" if p["k"] is None else p["k"],
                         "state variables kept": p["kept state"], "guaranteed": p["guaranteed"], "true value": p["true value"], "sound": p["sound"]})
budget = pd.DataFrame(rows)
display(budget.groupby(["budget beyond the data", "k"]).agg({"state variables kept": "mean", "guaranteed": "mean", "true value": "mean", "sound": "all"})
        .style.set_caption("same data, two budgets (mean over 5 seeds)").format(precision=2))
''')

md("**Reading** BUDGET_PLACEHOLDER")

md("## 6. Referee report\n\nREFEREE_PLACEHOLDER")

md("## 7. Limits\n\nLIMITS_PLACEHOLDER")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"
json.dump(nb, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(len(cells), "cells")
