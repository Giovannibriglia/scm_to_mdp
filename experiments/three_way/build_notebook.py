"""Builds three_way_comparison.ipynb from outputs/three_way/runs.jsonl and power.jsonl (run_all.py,
power_study.py). The text placeholders are filled after the runs."""

import json
import sys

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})  # fmt: skip


md(r"""
# Three methods on the same logged data: Simão & Spaan, Schnitzer et al., and the assumption curve

**What this notebook does.** It compares, on the same logged transitions:

| Method | What it needs | What it promises |
|---|---|---|
| **SL-SPIBB** (Simão & Spaan, IJCAI 2019) | a maximum in-degree $d$ and the logging policy | with high probability, a policy not much worse than the logger (a relative guarantee) |
| **Robust factored MDP learning** (Schnitzer, Abate & Parker, AAAI 2026) | the graph | a certified lower bound on the value of its robust policy |
| **The assumption curve** (ours, `assumption_curve.ipynb`) | nothing: no graph, no bound | lower bounds on every in-degree, and a certified value for every vector of assumed bounds |

It also tests two combinations (our structure feeding per-graph parameter learning, after a split of the data in time), four solvers on our intervals (box, McCormick, exact, and our recursive bound), and a power theorem for our lower bounds.

SUMMARY_PLACEHOLDER
""")

md(r"""
## 1. Setup

- **Domains** (as Simão & Spaan, Sec. 5): SysAdmin with 9 machines in a bidirectional ring (512 states, 10 actions, in-degree 4), Stock Trading with 3 sectors of 2 stocks (512 states, 7 actions, in-degree 2), Taxi (500 states, 6 actions, in-degrees 1 to 5). Smaller domains for the solver comparison (SysAdmin 4 and 5, Coffee, Stock Trading 2×2).
- **Logger**: a softmax policy over the optimal action values (a good, stochastic baseline, as in their paper); episodes from the start distribution, horizon 40 (200 for Taxi). 20,000 transitions (10 seeds) and 100,000 (5 seeds). Discount 0.95.
- **Reported at the start distribution**: the number each method certifies or estimates ("promise"), the true value of its policy, the logger's value, the optimum.
- **Arms.** *Ours*: tightest vector (the lower bounds), the true in-degrees (oracle), no assumption; *fed*: discovery on the first half of the episodes, per-graph intervals on the second half; *combined*: ours ∩ fed, $\delta/2$ each. *Schnitzer et al.*: per-graph intervals on the true graph (oracle), the DYNOTEARS graph, the true graph minus one parent per variable, the full graph; three interval constructions on the true graph (Clopper–Pearson at fixed $n$ as published; Clopper–Pearson with a union over counts; our time-uniform interval). *Simão & Spaan*: SL-SPIBB with $d$ = true − 1, true, true + 1, all state variables (their tuned parameters, Table 1); Factored SPIBB on the true graph (oracle); flat SPIBB.
- All interval arms use the same planner (our recursive bound), so only the intervals differ; section 4 swaps the planner.
- Runs: `experiments/three_way/run_all.py` (one process per run, 6 in parallel, limits 40 min and 8 GB); code of the arms: `scm_to_mdp/tool/curve_arms.py`.
""")

code(r"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scm_to_mdp.plotting.style import setup

%matplotlib inline
import matplotlib.pyplot as plt

setup()
plt.rcParams.update({"figure.dpi": 130, "axes.grid": False})
FIGURES = Path("outputs/three_way")
runs = [json.loads(line) for line in (FIGURES / "runs_curve.jsonl").read_text().splitlines()]
errors = [r for r in runs if "error" in r]
runs = [r for r in runs if "error" not in r]
print(f"{len(runs)} runs, {len(errors)} errors or limits")
rows = []
for r in runs:
    for a in r["arms"]:
        rows.append({"domain": r["domain"], "transitions": r["transitions"], "seed": r["seed"], "group": r["group"],
                     "optimum": r["optimum"], "logger": r["logger"], "random": r.get("random", np.nan), **a})
arms = pd.DataFrame(rows)
MAIN = ["SysAdmin 9", "Stock Trading 3x2", "Taxi"]
main = arms[arms.domain.isin(MAIN) & (arms.group != "solvers")].copy()
per_graph = main["interval"].notna() & ((main.group == "schnitzer") | main["arm"].str.startswith("our graph"))
main["label"] = main["arm"] + np.where(per_graph, " [" + main["interval"].fillna("") + "]", "")
""")

md("""
## 2. The results in two figures (as in the CLeaR paper)

Conventions of the paper: the **normalised value** is (V − V_random) / (V* − V_random) at the start distribution, so 0 is the uniformly random policy and 1 the optimum; a line is the mean over 5 seeds and the band a 95% t-interval; "held" is the share of runs in which the number a method reports is at most the true value of its policy in every state where the agent acts.
""")

code(r"""
from scipy import stats

LINES = [  # label in the data, legend, colour, marker, line style
    ("ours: tightest (lower bounds)", "ours: tightest vector", "#0072B2", "o", "-"),
    ("ours: no assumption", "ours: no assumption", "#56B4E9", "s", "-"),
    ("our graph + per-graph intervals, all data (no split) [cp_fixed]", "our graph + Schnitzer et al. learning, all data", "#009E73", "D", "-"),
    ("Schnitzer et al.: true graph (oracle) [cp_fixed]", "Schnitzer et al., true graph (oracle)", "#555555", "^", "--"),
    ("Schnitzer et al.: DYNOTEARS graph [cp_fixed]", "Schnitzer et al., DYNOTEARS graph (the CLeaR pipeline's route)", "#E69F00", "v", "-"),
    ("Schnitzer et al.: full graph (all inputs) [cp_fixed]", "Schnitzer et al., full graph", "#F0E442", "<", "-"),
    ("SL-SPIBB, d = true", "SL-SPIBB, d true (Simão & Spaan)", "#CC79A7", "P", "-"),
    ("flat SPIBB", "flat SPIBB", "#882255", "X", "-"),
]
main["norm value"] = (main["true value"] - main["random"]) / (main["optimum"] - main["random"])
main["norm promise"] = (main["promise"] - main["random"]) / (main["optimum"] - main["random"])
main["held %"] = 100 * main["held"].astype(float)


def cell_stats(frame, column):
    g = frame.groupby("transitions")[column].agg(["mean", "std", "count"])
    half = stats.t.ppf(0.975, (g["count"] - 1).clip(lower=1)) * g["std"].fillna(0) / np.sqrt(g["count"])
    return g.index.to_numpy(), g["mean"].to_numpy(), (g["mean"] - half).to_numpy(), (g["mean"] + half).to_numpy()


def paper_figure(rows, name):
    fig, axes = plt.subplots(len(rows), 3, figsize=(9.6, 2.5 * len(rows)), sharex=True, sharey="row", squeeze=False)
    handles = []
    for label, legend, colour, marker, ls in LINES:
        for j, domain in enumerate(MAIN):
            sub = main[(main.domain == domain) & (main.label == label)]
            if sub.empty:
                continue
            for i, (column, _, _) in enumerate(rows):
                x, mean, lo, hi = cell_stats(sub, column)
                axes[i, j].fill_between(x, lo, hi, color=colour, alpha=0.15, lw=0)
                line, = axes[i, j].plot(x, mean, color=colour, lw=1.3, marker=marker, ms=3.6, mec="white", mew=0.5, ls=ls, label=legend)
        handles.append(line)
    for j, domain in enumerate(MAIN):
        axes[0, j].set_title(domain, pad=4)
        for i, (column, ylabel, limits) in enumerate(rows):
            ax = axes[i, j]
            ax.set_xscale("log")
            ax.set_xticks([1e3, 1e4, 1e5])
            if limits:
                ax.set_ylim(*limits)
            ax.axhline(100 * 0.95 if column == "held %" else 0, color="0.6", lw=0.6, ls=":")
            if j == 0:
                ax.set_ylabel(ylabel)
        axes[-1, j].set_xlabel("transitions")
    fig.tight_layout(w_pad=1.0, h_pad=0.9)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, handlelength=2.6, columnspacing=1.4, borderaxespad=0, fontsize=7)
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.show()


paper_figure([("norm value", "normalised value", (-1.15, 1.08)), ("held %", "reported value held (% of runs)", (-4, 104))], "value_and_held")
paper_figure([("norm promise", "normalised reported value", (-1.15, 1.3))], "reported_value")
""")

md("**Reading** PAPERFIG_PLACEHOLDER")

md("## 3. The comparison in numbers")

code(r"""
def table(domain):
    part = main[main.domain == domain]
    g = part.groupby(["transitions", "group", "label"], sort=False)
    out = g.agg(promise=("promise", "mean"), true_value=("true value", "mean"), assumption_true=("assumption holds", "mean"),
                sound=("sound at start", "mean"), sound_acting=("sound in acting states", "mean"),
                truth_inside=("truth inside", "mean"), width=("width", "mean"), worse_than_logger=("worse than logger", "mean"))
    r = part.iloc[0]
    return out.style.set_caption(f"{domain}: optimum {r['optimum']:.2f}, logger {r['logger']:.2f} (means over seeds; "
                                 "the last six columns are shares of runs; – : not applicable)").format(precision=2, na_rep="–")


for domain in MAIN:
    display(table(domain))
""")

code(r"""
SHOW = [("ours: tightest (lower bounds)", "ours: tightest", "#0072B2"), ("ours: no assumption", "ours: no assumption", "#56B4E9"),
        ("combined: ours ∩ fed (delta / 2 each)", "ours ∩ fed", "#009E73"),
        ("Schnitzer et al.: true graph (oracle) [cp_fixed]", "Schnitzer: true graph (oracle)", "#999999"),
        ("Schnitzer et al.: DYNOTEARS graph [cp_fixed]", "Schnitzer: DYNOTEARS graph", "#E69F00"),
        ("Schnitzer et al.: true graph minus one parent [cp_fixed]", "Schnitzer: one parent missing", "#D55E00"),
        ("Schnitzer et al.: full graph (all inputs) [cp_fixed]", "Schnitzer: full graph", "#F0E442"),
        ("SL-SPIBB, d = true", "SL-SPIBB, d true", "#CC79A7"), ("SL-SPIBB, d = true - 1", "SL-SPIBB, d too small", "#882255"),
        ("SL-SPIBB, d = all state variables", "SL-SPIBB, d = all", "#AA4499")]
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharey="col")
for col, domain in enumerate(MAIN):
    for row, n in enumerate((10_000, 100_000)):
        ax = axes[row, col]
        part = main[(main.domain == domain) & (main.transitions == n)]
        names, y = [], 0
        for label, short, colour in SHOW:
            sub = part[part.label == label]
            if sub.empty:
                continue
            promise, true = sub["promise"].mean(), sub["true value"].mean()
            certified = sub["group"].iloc[0] != "spibb"
            wrong = certified and (sub["sound at start"].mean() < 1 or sub["truth inside"].mean() < 1)
            ax.barh(y, true, color=colour, alpha=0.35, height=0.7)
            ax.plot([promise, promise], [y - 0.35, y + 0.35], color="k" if certified else "0.5", lw=2, ls="-" if certified else ":")
            if wrong:
                ax.text(max(promise, true), y, " ✗", va="center", fontsize=9, color="#D55E00")
            names.append(short)
            y += 1
        ax.axvline(part["optimum"].iloc[0], color="0.3", lw=0.8, ls=":")
        ax.axvline(part["logger"].iloc[0], color="0.3", lw=0.8, ls="--")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names if col == 0 else [], fontsize=7)
        ax.invert_yaxis()
        lo = min(part["logger"].iloc[0], part[part.label.isin([s[0] for s in SHOW])]["promise"].quantile(0.1)) - 2
        ax.set_xlim(max(lo, part["optimum"].iloc[0] - 4 * abs(part["optimum"].iloc[0] - part["logger"].iloc[0]) - 30), None)
        ax.set_title(f"{domain}, {n:,} transitions", fontsize=8)
fig.text(0.5, 0.01, "bar: true value of the method's policy at the start;  black tick: its certified lower bound;  grey dotted tick: SPIBB's own estimate (not a bound);  "
         "dotted line: optimum;  dashed line: logger;  ✗: intervals miss the truth or the certificate is violated in some run", ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIGURES / "comparison.png", dpi=300, bbox_inches="tight")
plt.show()
""")

md("**Reading** COMPARISON_PLACEHOLDER")

md("## 3. Interval constructions and the combinations")

code(r"""
pick = ["ours: tightest (lower bounds)", "fed: our structure (first half) + per-graph intervals (second half)", "combined: ours ∩ fed (delta / 2 each)",
        "Schnitzer et al.: true graph (oracle) [cp_fixed]", "Schnitzer et al.: true graph (oracle) [time_uniform]", "Schnitzer et al.: true graph (oracle) [cp_union]"]
t = main[main.label.isin(pick)].groupby(["domain", "transitions", "label"], sort=False).agg(
    width=("width", "mean"), promise=("promise", "mean"), assumption_true=("assumption holds", "mean"), truth_inside=("truth inside", "mean"))
display(t.style.set_caption("same planner, different intervals (means over seeds; the last two columns are shares of runs)").format(precision=3))
ours = pd.DataFrame([{"domain": r["domain"], "transitions": r["transitions"], "lower bounds": "-".join(map(str, r["floors"])),
                      "true in-degrees": "-".join(map(str, r["true in-degrees"])), "exact": r["floors"] == r["true in-degrees"],
                      "discovery seconds": r["discovery seconds"], "peak MB": r["peak MB"]} for r in runs if r["group"] == "ours"])
display(ours.groupby(["domain", "transitions"]).agg({"lower bounds": "first", "true in-degrees": "first", "exact": "mean", "discovery seconds": "mean", "peak MB": "mean"})
        .style.set_caption("our lower bounds on the in-degrees (seed 0 shown; 'exact': share of runs where all equal the truth)").format(precision=2))
""")

md("**Reading** INTERVALS_PLACEHOLDER")

md("## 4. Four solvers on our intervals")

code(r"""
sol = arms[arms.group == "solvers"].copy()
sol["vector"] = sol["arm"].str.replace("ours: ", "")
wide = sol.pivot_table(index=["domain", "vector", "seed"], columns="solver", values="promise")
seconds = sol.pivot_table(index=["domain", "vector"], columns="solver", values="solve seconds", aggfunc="mean")
gap = pd.DataFrame({s: (wide["exact"] - wide[s]) / wide["exact"].abs().clip(lower=1e-9) for s in ("box", "mccormick", "recursive")})
summary = pd.concat({"certified value at the start": wide.groupby(["domain", "vector"]).mean()[["box", "mccormick", "recursive", "exact"]],
                     "gap to exact, |V_exact − V| / |V_exact|": gap.groupby(["domain", "vector"]).mean(),
                     "seconds": seconds[["box", "mccormick", "recursive", "exact"]]}, axis=1)
display(summary.style.set_caption("our intervals solved four ways (20,000 transitions, 5 seeds)").format(precision=3))
print("every solver's value is a valid lower bound in every run:", bool(sol["sound at start"].all()))
""")

md("**Reading** SOLVERS_PLACEHOLDER")

md(r"""
## 5. A power theorem for the lower bounds

**Setting.** Target $i$ has parent set $\mathrm{Pa}$ ($q$ parents, minimal). $E$ is the event of probability at least $1-\delta$ on which every interval of every cell of every set of inputs holds at all times. $w(N,\alpha)$ is the largest width of our interval at $N$ visits and level $\alpha$ (a deterministic function). A pair of cells $c,c'$ rejects a candidate set $A$ when $\mathrm{lo}_c-\mathrm{hi}_{c'}>\mathrm{TV}_A(c,c')$.

**Theorem 1 (power; deterministic on $E$).** Let $A$ be any set of inputs, $Q\supseteq\mathrm{Pa}$, $c,c'$ two cells of $Q$ and $v$ a value. On $E$, at any time, if
$$p_c(v)-p_{c'}(v)\;>\;w(N_c,\alpha(Q))+w(N_{c'},\alpha(Q))+\mathrm{TV}_A(c,c'),$$
the pair rejects $A$. In particular, if $c,c'$ agree on $A$ (then $\mathrm{TV}_A=0$) and differ by $\gamma$ with $w(N_c)+w(N_{c'})<\gamma$.

*Proof.* Cells of $Q\supseteq\mathrm{Pa}$ hold transitions with one probability, which lies in the cell's interval on $E$; so $\mathrm{lo}_c\ge p_c-w(N_c)$ and $\mathrm{hi}_{c'}\le p_{c'}+w(N_{c'})$, and $\mathrm{lo}_c-\mathrm{hi}_{c'}>\mathrm{TV}_A$. ∎

**Corollary 1 (exact lower bound and certificates).** Let $S\subseteq\mathrm{Pa}$ be the parents $j$ such that every set $A\not\ni j$ of at most $K$ inputs has a tested pair satisfying Theorem 1. On $E$, every kept set of size at most $K$ contains $S$, so $L_i\ge|S|$. If $S=\mathrm{Pa}$ and $q\le K\le D-1$: $L_i=q$, the kept sets of size $k\ge q$ are exactly the supersets of $\mathrm{Pa}$, and every parent (and no other input) is certified at every such $k$. Validity and power hold on the same event.

**Corollary 2 (rate).** $w(N,\alpha)\le1.42\sqrt{\log(60/\alpha)/N}$ for $10\le N\le 2\cdot10^{6}\log(60/\alpha)$ (checked numerically; the grid of 60 values of $\lambda$ gives no $\log\log N$ term in this range, and a floor of about $5\cdot10^{-4}$ beyond it, so effects below $10^{-3}$ are never certified). So a gap $\gamma$ is detected once both cells have about $8\log(60/\alpha(Q))/\gamma^2$ visits, with $\log(1/\alpha(Q))\le\log(2V/\delta)+\log\binom{D}{|Q|}+\sum_{j\in Q}\log c_j+2\log(|Q|+1)$.

**Lower bound (one hidden parent).** With $D$ uniform binary inputs, a binary target and $T$ transitions: any procedure that certifies some input with probability at most $\delta$ when there is no parent, and certifies the parent with probability at least $1-\beta$ when one of the $D$ inputs is a parent of effect $g$, needs $Tg^2\ge\log(1+D(1-\beta-\delta)^2)$ (mixture $\chi^2$ argument, as Cai & Guo 2017, Lemma 1; Lu, Neykov & Liu 2017, Lemma S.3). So the rate $\sqrt{\log D/N}$ is optimal up to constants for one parent. For several unknown parents the factor $\log\binom Dq$ is necessary, but a per-cell lower bound is open.

**Relation to prior work.** Corollary 1 is the finite-sample analogue of Lu, Neykov & Liu (2017, Thm 4.6) and Carpentier & Verzelen (2019, Cor. 3), on the same event that gives validity, conditional on the realised visit counts (an adaptive logger may never visit the cells). The condition cannot be checked from data.

**What the search tests.** The corollary needs the witness pair to be among those tested. The search refines each kept set with one more input; when that adds nothing, with the union with other kept sets and the greedy proposal, and with every pair of further inputs (this last step was added after the referee's counterexample: two parents acting as an XOR among 20 inputs were missed in 4 of 6 seeds; a test now covers it). Parents that act only in groups of three or more beyond a kept set may still be missed: a matter of power, never of validity.

*Reviewed by two experts (honest_inference, structure_learning) and one referee, 2026-12-05.*
""")

code(r"""
lines = [json.loads(line) for line in (FIGURES / "power.jsonl").read_text().splitlines()]
prediction = next(x for x in lines if x.get("kind") == "prediction")
power = pd.DataFrame([x for x in lines if x.get("kind") == "run"])
print("runs:", len(power), "; any wrong label:", bool(power["any_wrong"].any()))
exact = power.pivot_table(index="gamma", columns="n", values="share_exact_lower_bound")
display(exact.style.set_caption("share of targets whose lower bound equals the true in-degree (2), by effect γ and transitions n").format(precision=2))
fig, ax = plt.subplots(figsize=(6, 3.4))
for gamma, colour in zip(sorted(power.gamma.unique()), ["#D55E00", "#E69F00", "#0072B2", "#009E73"]):
    g = power[power.gamma == gamma].groupby("n")["share_exact_lower_bound"].mean()
    ax.plot(g.index, g.values, marker="o", ms=4, color=colour, label=f"γ = {gamma}")
    need = 8 * prediction["needed_count"]["3"][str(gamma)]
    ax.axvline(need, color=colour, lw=0.8, ls=":")
ax.set_xscale("log")
ax.set_xlabel("transitions n")
ax.set_ylabel("share of lower bounds equal to the in-degree")
ax.legend(frameon=False, fontsize=7)
ax.set_title("power of the lower bound (dotted: the n at which Theorem 1 guarantees it)", fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "power.png", dpi=300, bbox_inches="tight")
plt.show()
""")

md("**Reading** POWER_PLACEHOLDER")

md("## 6. Where each method is better, and limits\n\nVERDICT_PLACEHOLDER")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}  # fmt: skip
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"
json.dump(nb, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(len(cells), "cells")
