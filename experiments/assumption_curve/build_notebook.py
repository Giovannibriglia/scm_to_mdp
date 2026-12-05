"""Builds assumption_curve.ipynb (the notebook imports the package; the validation runs are read from
outputs/assumption_curve/runs.jsonl, written by run_all.py). Text placeholders are filled after the runs."""

import json
import sys

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True),
        }
    )


md(r"""
# The assumption curve: a guarantee for every assumed bound on the number of parents, per variable

**What this notebook does.** It defines one method for any discrete factored MDP learned from logged transitions, offline or online, and tests it. The method takes **no bound** from the user. It returns, all on **one event of probability at least $1-\delta$**:

1. for every state variable, a **lower bound $L_i$** on its number of parents (the data refute every smaller number);
2. for every edge, a **label**: *certified with no assumption*, *certified if at most $k$ parents*, or *possible*;
3. for every **vector of assumed bounds** $\kappa=(k_1,\dots,k_n)$ ($k_i$ for variable $i$, or no assumption), a **robust policy and a lower bound on its value**, valid if every variable $i$ has at most $k_i$ parents.

The user picks the vector after seeing the results: since everything holds on one event, the choice is free. Bounds below $L_i$ are refuted and not offered. Computed by default: the tightest vector $(L_1,\dots,L_n)$, no assumption anywhere, a global curve (one $k$ with per-variable floors $\max(L_i,k)$), each variable alone without assumption, and the intermediate bounds of the variables whose assumption matters; any other vector on demand (`result.value_at(kappa)`). A **memory budget** can be given (default: the RAM available); if the planner does not fit, state variables are dropped and the guarantee stays valid, only looser.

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
| A bound per variable | factor $i$ uses its interval at $k_i$, nested: $J_i(k)=\bigcap_{k'\ge k}I_i(k')\cap$ all-inputs cell | each $I_i(k')$ holds when $\lvert\mathrm{Pa}_i\rvert\le k\le k'$; nested intervals make the value fall as any $k_i$ grows; an empty intersection refutes $k_i$ | honest_inference_claude, mathiesen_claude |
| Which vectors | tightest; no assumption; global curve with floors; each variable relaxed alone; intermediate bounds where the drop exceeds the tolerance; at most $4n+12$ plans; warm starts from the nearest computed vector | any start keeps the reported bound valid; a guarantee for an uncomputed vector comes only from a computed vector whose assumption it implies, for that vector's policy | algorithm_claude, mathiesen_claude |
| Planner | robust value iteration; inner minimum by the recursive bound, factor by factor (sorting), any number of values; reported value $V_{t+1}-\frac{\gamma}{1-\gamma}\,\mathrm{step}$ | a lower bound on the value of the greedy policy for every kernel in the product of intervals | Mathiesen thesis eq. 9.18, Lemma 9.1 |
| Memory budget | worst case from the domains before the data; if too small, drop state variables (hull of the intervals, block minimum of the reward), first those that cannot reach the reward | a hull of valid intervals is valid; the coarse model simulates the concrete one | Mathiesen thesis Def. 9.3, Prop. 9.3; Badings thesis Thm 5.23 |

The code is the package `scm_to_mdp.assumption_curve` (unit tests in `tests/assumption_curve`); the validation runs are `experiments/assumption_curve/run_all.py`, one process per run.
""")

md("## 2. Using it")

code(r"""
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
""")

code(r"""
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
show = lambda b: "-".join("∞" if k is None else str(k) for k in b)
display(pd.DataFrame([{"vector (k per machine; ∞: no assumption)": show(p.bounds), "role": p.role, "offered": p.valid,
                       "guaranteed value (mean over states)": p.mean_lower if p.valid else None,
                       "optimistic value": float(p.upper.mean()) if p.valid else None} for p in result.points])
        .set_index("vector (k per machine; ∞: no assumption)").style.set_caption("guarantees computed by default").format(precision=2, na_rep="refuted"))
mine = (3, 3, 4, None, 3)  # any other vector, on demand
p = result.value_at(mine)
print(f"value_at{mine}: guaranteed {p.mean_lower:.2f}")
q = result.guaranteed_for((3, 3, 4, 4, 3))  # without planning: the best computed vector implied by it
print(f"guaranteed_for (3, 3, 4, 4, 3): {q.mean_lower:.2f}, by the policy of {show(q.bounds)} ({q.role})")
""")

md("## 3. Validation: SysAdmin 5, Coffee, Chemistry (5 seeds, 10,000 and 100,000 transitions)")

code(r"""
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
""")

code(r'''
def global_k(r, p):
    """The k of a point of the global curve (bounds max(L_i, k)), "none", or None if it is not on it."""
    if all(b is None for b in p["bounds"]):
        return "none"
    known = [f for f in r["floors"] if f is not None]
    for k in range(min(known), 6):
        if p["bounds"] == [None if f is None else max(f, k) for f in r["floors"]]:
            return k
    return None


rows = []
for r in main:
    for p in r["points"]:
        if p["valid"]:
            rows.append({"domain": r["domain"], "transitions": r["transitions"], "seed": r["seed"], "role": p["role"], "k": global_k(r, p),
                         "uniform": len(set(map(str, p["bounds"]))) == 1, "assumption holds": p["assumption holds"],
                         "guaranteed": p["guaranteed"], "true value": p["true value"], "optimistic": p["optimistic"], "sound": p["sound"],
                         "truth inside": p.get("truth inside"), "width": p.get("width"), "optimum": r["optimum"]})
points = pd.DataFrame(rows)
print(f"{len(points)} offered vectors; assumption true for all of them: {bool(points['assumption holds'].all())}")
print("every guaranteed value below the true value of its policy, in every state:", bool(points["sound"].all()))
print("every interval contains the truth:", bool(points["truth inside"].all()))
curve = points[points.k.notna()].copy()
curve["k"] = curve["k"].astype(str)
display(curve.groupby(["domain", "transitions", "k"])[["guaranteed", "true value", "optimistic", "width", "optimum"]].mean()
        .style.set_caption("the global curve with per-variable floors, k_i = max(L_i, k) (mean over 5 seeds)").format(precision=2))
''')

code(r"""
base = pd.DataFrame([{"domain": r["domain"], "transitions": r["transitions"], "seed": r["seed"], "method": m, **v}
                     for r in main for m, v in r["baselines"].items()])
display(base.groupby(["domain", "transitions", "method"])[["missed", "extra", "guaranteed", "true value", "width", "seconds"]].mean()
        .join(base.groupby(["domain", "transitions", "method"])[["truth inside", "sound"]].mean())
        .style.set_caption("baselines (mean over 5 seeds; 'truth inside', 'sound': share of runs)").format(precision=2))
""")

code(r"""
domains = ["SysAdmin 5", "Coffee", "Chemistry"]
colours = {10_000: "#E69F00", 100_000: "#0072B2"}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, dom in zip(axes, domains):
    part = curve[curve.domain == dom]
    ks = sorted({k for k in part.k if k != "none"}, key=int)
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
    ax.set_xlabel("global bound k (each variable: max(its lower bound, k))")
    first_uniform = max(f for f in main[[r["domain"] for r in main].index(dom)]["floors"] if f is not None)
    if str(first_uniform) in xs:
        ax.axvline(xs[str(first_uniform)], color="0.6", lw=0.8, ls=":")
        ax.text(xs[str(first_uniform)], ax.get_ylim()[0], " one k for all\n variables\n starts here", fontsize=6, color="0.4", va="bottom")
    ax.set_title(f"{dom} (optimum {part['optimum'].iloc[0]:.1f})", fontsize=8)
axes[0].set_ylabel("value (mean over states)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout()
fig.savefig(FIGURES / "curves.png", dpi=300, bbox_inches="tight")
plt.show()
""")

md("**Reading** READING_PLACEHOLDER")

md("## 4. A bound per variable")

code(r"""
from scm_to_mdp.envs.chemistry import Chemistry
from scm_to_mdp.envs.coffee import Coffee

names = {"SysAdmin 5": SysAdmin(5, 0).state_vars, "Coffee": Coffee("coffee", 0).state_vars, "Chemistry": Chemistry(seed=0).state_vars}
compare = []
for r in main:
    pts = {p["role"]: p for p in r["points"] if p["valid"]}
    uniform = [p for p in r["points"] if p["valid"] and len(set(map(str, p["bounds"]))) == 1 and p["bounds"][0] is not None]
    first_uniform = min(uniform, key=lambda p: p["bounds"][0]) if uniform else None
    compare.append({"domain": r["domain"], "transitions": r["transitions"], "seed": r["seed"],
                    "lower bounds L": "-".join(map(str, r["floors"])),
                    "tightest vector (L_1..L_n)": pts["tightest"]["guaranteed"],
                    "one k for all (smallest offered)": first_uniform["guaranteed"] if first_uniform else np.nan,
                    "no assumption": pts["no assumption"]["guaranteed"], "optimum": r["optimum"],
                    "vectors computed": len(r["points"])})
compare = pd.DataFrame(compare)
display(compare.groupby(["domain", "transitions"]).agg({"lower bounds L": "first", "tightest vector (L_1..L_n)": "mean",
        "one k for all (smallest offered)": "mean", "no assumption": "mean", "optimum": "mean", "vectors computed": "mean"})
        .style.set_caption("what a bound per variable buys (mean over 5 seeds)").format(precision=2))

cost = []
for r in main:
    if r["transitions"] != 100_000:
        continue
    pts = {p["role"]: p for p in r["points"] if p["valid"]}
    for i, name in enumerate(names[r["domain"]]):
        relaxed = pts.get(f"variable {i} without assumption")
        if relaxed is not None:
            cost.append({"domain": r["domain"], "variable": name, "drop": pts["tightest"]["guaranteed"] - relaxed["guaranteed"]})
cost = pd.DataFrame(cost)
fig, axes = plt.subplots(1, 3, figsize=(13, 2.8))
for ax, dom in zip(axes, domains):
    c = cost[cost.domain == dom].groupby("variable", sort=False)["drop"].mean()
    ax.bar(range(len(c)), c.values, color="#0072B2")
    ax.set_xticks(range(len(c)))
    ax.set_xticklabels(c.index, fontsize=7, rotation=30)
    ax.set_title(f"{dom}: value lost if one variable's bound is dropped", fontsize=8)
axes[0].set_ylabel("guaranteed value lost\n(tightest − that variable without assumption)", fontsize=7)
fig.tight_layout()
fig.savefig(FIGURES / "per_variable.png", dpi=300, bbox_inches="tight")
plt.show()
""")

md("**Reading** PERVAR_PLACEHOLDER")

md("## 5. Time and memory")

code(r"""
timing = pd.DataFrame([{"domain": r["domain"], "transitions": r["transitions"], "states": r["states"], "seconds (everything)": r["seconds"], "peak MB": r["peak MB"],
                        "vectors": len(r["points"]), "seconds per vector": np.mean([p["seconds"] for p in r["points"] if p["valid"]])} for r in main])
display(timing.groupby(["domain", "transitions"]).mean().style.set_caption("our method: discovery + every vector computed by default, mean over 5 seeds").format(precision=1))
""")

md("## 6. A memory budget too small for the planner (Chemistry, 100,000 transitions)")

code(r"""
tight = [r for r in runs if r["budget"] != "none"]
rows = []
for r in tight + [r for r in main if r["domain"] == "Chemistry" and r["transitions"] == 100_000]:
    for p in r["points"]:
        if p["valid"] and p["role"] in ("tightest", "no assumption"):
            rows.append({"budget beyond the data": "300 kB" if r["budget"] != "none" else "none (all RAM)", "k": p["role"],
                         "state variables kept": p["kept state"], "guaranteed": p["guaranteed"], "true value": p["true value"], "sound": p["sound"]})
budget = pd.DataFrame(rows)
display(budget.groupby(["budget beyond the data", "k"]).agg({"state variables kept": "mean", "guaranteed": "mean", "true value": "mean", "sound": "all"})
        .style.set_caption("same data, two budgets (mean over 5 seeds)").format(precision=2))
""")

md("**Reading** BUDGET_PLACEHOLDER")

md("## 7. Referee reports\n\nREFEREE_PLACEHOLDER")

md("## 8. Limits\n\nLIMITS_PLACEHOLDER")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"
json.dump(nb, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(len(cells), "cells")
