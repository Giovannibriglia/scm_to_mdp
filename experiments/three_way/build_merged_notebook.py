"""Builds merged_method.ipynb from outputs/three_way/runs_curve.jsonl (run_all.py): the merged method
(pair tests + pooled test, recommended bounds, tight intervals) against the other methods."""

import json
import sys

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})  # fmt: skip


md(r"""
# The merged method: certified lower bounds, recommended bounds, one policy

**What this notebook shows.** One method that learns a factored MDP from logged transitions with no graph, no in-degree and no external discovery algorithm, compared on the same data with Simão & Spaan (IJCAI 2019), with per-graph interval learning in the style of Schnitzer, Abate & Parker (AAAI 2026), and with the previous version of our method (`assumption_curve.ipynb`, git tag `assumption-curve-v1`).

**The method, in five steps** (code: `scm_to_mdp/assumption_curve/` and `scm_to_mdp/tool/curve_arms.fit_merged`):

| Step | What it does | Status of the result |
|---|---|---|
| 1. Pair tests | two cells that differ more than a candidate parent set allows reject that set | certified (event $E$) |
| 2. Pooled test | one likelihood ratio per variable: a mixture of predictions made from the past, against the best fit of each candidate set | certified (event $E_3$) |
| 3. Lower bound $L_i$ | the smallest size with a parent set that neither test rejects | certified: variable $i$ has at least $L_i$ parents |
| 4. Recommended bound $k_i \ge L_i$ | from the best kept set, add inputs while a likelihood-ratio test still finds dependence | an **assumption**, never a finding |
| 5. Intervals and policy | intervals at $k_i$ (hull over the kept sets, plus tight intervals, event $E_2$); robust value iteration | valid if every variable has at most $k_i$ parents |

All certified statements hold together with probability at least $1-\delta$ ($\delta = 0.05$): $E_2$ and $E_3$ only use the part of $\delta$ that the reference event leaves unspent. A bound "at most $k$ parents" cannot be certified from data by any method (Lu, Neykov & Liu 2017), so the certificate of the policy is conditional on the recommended bounds; the notebook reports how often they were true.

**Main results** (75 runs of the merged method, rerun after the code review of 2026-12-08 with identical results; 545 runs in all, none failed).

- **Policy.** From 3,000 transitions the merged method is within a few points of the oracle that is given the true graph on SysAdmin 9 and Stock Trading, and it is ahead of Simão & Spaan's method in 14 of 15 cells (the exception: SysAdmin 9 with 1,000 transitions).
- **Certificate.** The certified value was at most the true value in 74 of 75 runs. The recommended bounds were true in 50 of 75 runs: in every SysAdmin 9 and Stock Trading run from 3,000 transitions on, and in few Taxi runs.
- **Discovery.** No certified lower bound was ever above the truth. With the pooled test the lower bounds on SysAdmin 9 are exact from 30,000 transitions (100,000 with the pair tests alone).
- **Weak points.** Very little data (1,000 transitions), and a variable that depends on every input (Taxi).
""")

md(r"""
## 1. Setup

- **Domains** (as Simão & Spaan, Sec. 5): SysAdmin with 9 machines in a bidirectional ring (512 states, 10 actions, 4 parents per variable), Stock Trading with 3 sectors of 2 stocks (512 states, 7 actions, 2 parents), Taxi (500 states, 6 actions, 1 to 5 parents).
- **Logger**: a softmax policy over the optimal action values; episodes from the start distribution. Sizes 1,000 to 100,000 transitions, 5 seeds each. Discount 0.95.
- **Reported at the start distribution**: the true value of the returned policy and the value the method certifies.
- **Lines.** *Merged*: this method, robust policy at the recommended bounds. *Previous version*: robust policy at the smallest bounds the pair tests had not refuted. *Simão & Spaan*: SL-SPIBB given the true maximum in-degree (on Taxi: all state variables as possible parents) and an estimate of the logger. *True graph (oracle)*: per-graph intervals on the true graph. *DYNOTEARS graph*: the same on a learned graph, with no guarantee on the graph.
- Runs: `experiments/three_way/run_all.py` (one process per run, 6 in parallel, limits 10 minutes and 8 GB).
- **Caveat.** This is our protocol, not Simão & Spaan's (they use discount 0.99 and 50 runs), and our copy of their method has not been audited against their figures.
""")

code(r"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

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
MAIN = ["SysAdmin 9", "Stock Trading 3x2", "Taxi"]
SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
rows = []
for r in runs:
    if r["domain"] not in MAIN:
        continue
    for a in r["arms"]:
        label = a["arm"] + (f" [{a['interval']}]" if "interval" in a else "")
        rows.append({"domain": r["domain"], "transitions": r["transitions"], "seed": r["seed"], "group": r["group"],
                     "optimum": r["optimum"], "logger": r["logger"], "random": r["random"], "label": label, **a})
arms = pd.DataFrame(rows)
scale = arms["optimum"] - arms["random"]
arms["norm value"] = (arms["true value"] - arms["random"]) / scale
arms["norm certified"] = (arms["promise"] - arms["random"]) / scale
arms["norm logger"] = (arms["logger"] - arms["random"]) / scale
arms["held %"] = 100 * arms["held"].astype(float)
merged = pd.DataFrame([r for r in runs if r["group"] == "merged"])
print(len(merged), "runs of the merged method")
""")

md("""
## 2. Value of the policy and validity of the certificate

The **normalised value** is (V − V_random) / (V* − V_random) at the start distribution: 0 is the uniformly random policy, 1 the optimum. A line is the mean over 5 seeds, the band a 95% t-interval. The dotted grey line is the logger. "Held" is the share of runs in which the reported value is at most the true value of the policy in every state where the agent acts.
""")

code(r"""
LINES = [  # label in the data, legend, colour, marker, line style
    ("merged: recommended k", "merged method (ours)", "#0072B2", "o", "-"),
    ("ours: tightest (lower bounds)", "previous version (ours)", "#56B4E9", "s", "-"),
    ("SL-SPIBB, d = true", "Simão & Spaan, true in-degree given", "#CC79A7", "P", "-"),
    ("SL-SPIBB, d = all state variables", "Simão & Spaan, all variables possible", "#882255", "X", "-"),
    ("Schnitzer et al.: true graph (oracle) [cp_fixed]", "per-graph intervals, true graph (oracle)", "#555555", "^", "--"),
    ("Schnitzer et al.: DYNOTEARS graph [cp_fixed]", "per-graph intervals, DYNOTEARS graph", "#E69F00", "v", "-"),
]


def cell_stats(frame, column):
    g = frame.groupby("transitions")[column].agg(["mean", "std", "count"])
    half = stats.t.ppf(0.975, (g["count"] - 1).clip(lower=1)) * g["std"].fillna(0) / np.sqrt(g["count"])
    return g.index.to_numpy(), g["mean"].to_numpy(), (g["mean"] - half).to_numpy(), (g["mean"] + half).to_numpy()


def figure(panels, name, titles=MAIN, lines=LINES):
    fig, axes = plt.subplots(len(panels), 3, figsize=(9.6, 2.5 * len(panels)), sharex=True, sharey="row", squeeze=False)
    handles = []
    for label, legend, colour, marker, ls in lines:
        line = None
        for j, domain in enumerate(MAIN):
            sub = arms[(arms.domain == domain) & (arms.label == label)]
            if sub.empty:
                continue
            for i, (column, _, _) in enumerate(panels):
                if column == "norm certified" and label.startswith("SL-SPIBB"):
                    continue  # that method does not certify a value
                x, mean, lo, hi = cell_stats(sub, column)
                axes[i, j].fill_between(x, lo, hi, color=colour, alpha=0.15, lw=0)
                line, = axes[i, j].plot(x, mean, color=colour, lw=1.3, marker=marker, ms=3.6, mec="white", mew=0.5, ls=ls, label=legend)
        if line is not None:
            handles.append(line)
    for j, domain in enumerate(MAIN):
        axes[0, j].set_title(titles[j], pad=4)
        for i, (column, ylabel, limits) in enumerate(panels):
            ax = axes[i, j]
            ax.set_xscale("log")
            ax.set_xticks([1e3, 1e4, 1e5])
            if limits:
                ax.set_ylim(*limits)
            if column == "held %":
                ax.axhline(95, color="0.6", lw=0.6, ls=":")
            elif column == "norm value":
                ax.axhline(arms[arms.domain == domain]["norm logger"].mean(), color="0.5", lw=0.8, ls=":")
            if j == 0:
                ax.set_ylabel(ylabel)
        axes[-1, j].set_xlabel("transitions")
    fig.tight_layout(w_pad=1.0, h_pad=0.9)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, handlelength=2.6, columnspacing=1.4, borderaxespad=0, fontsize=7)
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.show()


figure([("norm value", "normalised value", (-0.35, 1.08)), ("held %", "reported value held (% of runs)", (-4, 104))], "merged_value_and_held")
""")

md(r"""
**Reading.** The merged method (dark blue) follows the oracle (grey, dashed) from 3,000 transitions on SysAdmin 9 and Stock Trading, where the previous version (light blue) stayed near 85 on SysAdmin 9 until 100,000 transitions. On Taxi the two versions are close. Simão & Spaan's method (pink, purple) stays near the logger (dotted) and improves slowly. The plug-in with a DYNOTEARS graph (orange) has high values on two domains, but its reported value held in only 50 of 75 runs, and on Taxi it stays far from the optimum. With 1,000 transitions the merged method is below the logger on SysAdmin 9 (71.6 against 82.6): the recommended bounds ask for cells of four or five parents that are almost empty, and the robust policy becomes cautious.
""")

md("""
## 3. The certified value

The value each interval method certifies for its own policy, on the same normalised scale. Simão & Spaan's method does not certify a value, so it is not shown.
""")

code(r"""
CERTIFYING = [line for line in LINES if not line[0].startswith("SL-SPIBB")]
figure([("norm certified", "normalised certified value", (-1.3, 1.05))], "merged_certified", lines=CERTIFYING)
# the same two figures with generic titles, for write-ups that must not name the domains
generic = ["Domain A (4 parents)", "Domain B (2 parents)", "Domain C (1 to 5 parents)"]
plt.ioff()
figure([("norm value", "normalised value", (-0.35, 1.08)), ("norm certified", "normalised certified value", (-1.6, 1.05))], "merged_generic", titles=generic)
plt.close("all")
plt.ion()
""")

md(r"""
**Reading.** The certified value of the merged method is below the oracle's, as expected: it must cover every parent set of the recommended size that the tests have not rejected, where the oracle knows the set. The gap closes with the data (SysAdmin 9 at 100,000 transitions: 67.1 against 74.0; Stock Trading: 19.3 against 21.2). The previous version certified more at small sizes on SysAdmin 9 (53.0 against 28.7 at 10,000), but under bounds that were false there; the merged method's certificate is the one under a true assumption.
""")

md("## 4. The comparison in numbers")

code(r"""
SHOW = {
    "merged: recommended k": "merged method (ours)",
    "ours: tightest (lower bounds)": "previous version (ours)",
    "SL-SPIBB, d = true": "Simão & Spaan, true in-degree given",
    "SL-SPIBB, d = all state variables": "Simão & Spaan, all variables possible",
    "Schnitzer et al.: true graph (oracle) [cp_fixed]": "true graph (oracle)",
    "Schnitzer et al.: DYNOTEARS graph [cp_fixed]": "DYNOTEARS graph",
}


def table(domain, column, digits=1):
    part = arms[(arms.domain == domain) & arms.label.isin(SHOW)]
    out = part.pivot_table(index="label", columns="transitions", values=column, aggfunc="mean").reindex(list(SHOW)).rename(index=SHOW)
    out.columns = [f"{c:,}" for c in out.columns]
    return out.round(digits)


for domain in MAIN:
    first = arms[arms.domain == domain].iloc[0]
    print(f"{domain}: logger {first['logger']:.1f}, optimum {first['optimum']:.1f}")
    display(pd.concat({"true value of the policy": table(domain, "true value"), "certified value": table(domain, "promise")}, axis=1))
""")

code(r"""
def counts(label):
    part = arms[arms.label == label]
    out = {"runs": len(part)}
    for domain, short in zip(MAIN, ["SysAdmin 9", "Stock Trading", "Taxi"]):
        out[f"value, {short}"] = round(part[part.domain == domain]["norm value"].mean(), 2)
    out["runs below the logger"] = int(part["worse than logger"].sum())
    certifies = not label.startswith("SL-SPIBB")
    out["certificate held"] = int(part["held"].sum()) if certifies else "no certificate"
    known = part["assumption holds"].dropna()
    out["assumption true"] = f"{int(known.astype(bool).sum())}/{len(known)}" if certifies else "—"
    return out


overall = pd.DataFrame({name: counts(label) for label, name in SHOW.items()}).T
overall
""")

md(r"""
**Reading.** "Assumption true" counts the runs in which what the method assumed was true: for the merged method, every variable has at most its recommended number of parents; for a per-graph method, the graph contains every true parent. The merged method's certificate held in 74 of 75 runs although its assumption was true in only 50: on Taxi the certified value is close to the lowest possible value, so it holds even under a false bound. That is an observation, not a guarantee. Simão & Spaan's method is run with an estimate of the logger, which is one reason it falls below the true logger; see the caveat in section 1.
""")

md("""
## 5. Discovery: lower bounds and recommended bounds

Per domain and number of transitions, averaged over the state variables and the 5 seeds: the certified lower bound from the pair tests alone, from the pooled test alone, and from both; the recommended bound; the true number of parents. Then the share of variables whose certified lower bound is exact, and the share whose recommended bound is at least the truth (the assumption the certificate needs).
""")

code(r"""
LARGEST = {"SysAdmin 9": 5, "Stock Trading 3x2": 5, "Taxi": 4}  # the largest bound tested: min(inputs - 1, 5)


def discovery(domain):
    out = {}
    for n in SIZES:
        part = merged[(merged.domain == domain) & (merged.transitions == n)]
        cap = LARGEST[domain] + 1  # every tested size refuted: more parents than the largest tested size
        num = lambda column: np.array([[cap if x is None else x for x in row] for row in part[column]], float)
        truth, floors, rec = num("true in-degrees"), num("floors"), num("recommended")
        out[f"{n:,}"] = {
            "true parents": truth.mean(),
            "lower bound, pair tests": num("pair lower bounds").mean(),
            "lower bound, pooled test": num("pooled lower bounds").mean(),
            "lower bound, both (certified)": floors.mean(),
            "recommended bound": rec.mean(),
            "lower bound exact (% of variables)": 100 * (floors == truth).mean(),
            "recommended ≥ truth (% of variables)": 100 * (rec >= truth).mean(),
            "certified lower bound above the truth (count)": int((floors > truth).sum()),
            "discovery seconds": part["discovery seconds"].mean(),
        }
    return pd.DataFrame(out).round(2)


for domain in MAIN:
    print(domain)
    display(discovery(domain))
""")

md(r"""
**Reading.**

- **Certified lower bounds.** Never above the truth (last-but-one row: zero everywhere). On SysAdmin 9 the pooled test reaches the truth at 30,000 transitions, the pair tests at 100,000; on Taxi the pair tests are the stronger ones at large sizes, so the two tests complement each other.
- **Recommended bounds.** On SysAdmin 9 they cover the truth for every variable from 3,000 transitions (82% of the variables at 1,000), and they over-select slightly (4.1 to 4.4 for 4 parents). On Stock Trading they cover the truth at every size. On Taxi one variable depends on all five inputs, more than the largest size tested (4), so its bound cannot be right below 100,000 transitions, where every tested size is refuted and the method uses no assumption for it.
- **Time.** Discovery takes seconds to under four minutes; almost all of it is the pair-test search. The pooled test alone takes under 10 seconds.
""")

md(r"""
## 6. Where the method is strong, where it is weak

| | Merged method |
|---|---|
| **Needs** | logged transitions, the declared domains, the reward. No graph, no in-degree, no logger, no external discovery algorithm. |
| **Certified** | the lower bounds on the number of parents; the edges; every interval and the value of the policy **if** the recommended bounds are true |
| **Strong** | from a few thousand transitions on domains with moderate in-degree: a policy close to the one an oracle with the true graph gets, and a certificate under an assumption that was true in every such run |
| **Weak** | very little data (the policy can fall below the logger); variables with more parents than the largest tested size; the certified value is well below the true value; the certificate with no assumption at all (computed for the same policy, not shown) is too loose to be useful at these sizes |
| **Not claimed** | that the recommended bounds are true: no method can certify that. That it dominates Simão & Spaan's method under their own protocol: not run yet. |

Also built and tested, not part of this comparison: a policy that is never worse than a known logger in any state (`assumption_curve/safe_improvement.py`). In our runs it was never below the logger and almost never moved away from it.
""")

md(r"""
## 7. The guarantee, stated in full

Audited against the code on 2026-12-08 (statistics, planner and an independent code review; one defect found and fixed: a bound above the largest tested size is now refused).

**Assumptions.**

- **(A1) Data.** For every time $t$ and variable $i$: $P(X'_{t,i} = v \mid \text{past}, X_t) = p_i(v \mid X_{t,\mathrm{Pa}_i})$. So the dynamics are Markov and time-homogeneous, and the logging policy (and the episode resets) see nothing that predicts $X'_t$ beyond $X_t$; the logger may otherwise depend on the whole past.
- **(A2) Parents.** $\mathrm{Pa}_i$ is a fixed set of inputs of minimum size on which $p_i$ depends (unique when $p_i$ is defined on the whole declared product domain). No faithfulness and no minimum effect are assumed.
- **(A3) Fixed before the data.** The declared finite domains, $\delta$, the largest tested size $K \le D-1$, the 60 values of $\lambda$, the weights of the union bound and of the pooled test.
- **(A4) For the policy only.** The next-state variables are independent given $(s, a)$; the reward is known.

**Theorem.** Under (A1)–(A3), three events $E$, $E_2$, $E_3$ hold together with probability at least $1-\delta$, at every number of transitions at once. On them:

1. **Lower bounds.** For every variable, $L_i \le |\mathrm{Pa}_i|$ (and if every size up to $K$ is refuted, $|\mathrm{Pa}_i| > K$).
2. **Every vector of bounds.** Under (A4), for every vector $\kappa = (k_i)$ with $k_i \in \{L_i, \dots, K\}$ or "no assumption", chosen in any way, including from the same data: if $|\mathrm{Pa}_i| \le k_i$ for every $i$ with a bound, then every true transition probability lies in its interval, and $V^{\pi_\kappa}(s) \ge V_\kappa(s)$ in every state $s$.
3. **Named sets.** On $E$ alone: for every choice of sets $(Q_i)$, if $\mathrm{Pa}_i \subseteq Q_i$ for every $i$, the intervals of the cells of $Q_i$ contain the truth.

The statement is conditional: it does **not** say that the recommended bounds are true, and $P(V^{\pi} \ge V) \ge 1 - \delta$ without the condition would be false.

**Why it holds, in four lines.**

- $E$: one time-uniform interval per cell of every set of inputs, with a union bound fixed before the data (Ville's inequality; Howard et al. 2021; Langford 2005). On $E$ the pair test never rejects a set that contains the parents.
- $E_3$: for a set $A \supseteq \mathrm{Pa}_i$ the best fit of $A$ is at least the true likelihood, so the pooled statistic is below one nonnegative supermartingale that starts at 1, for all such $A$ at once (the running-likelihood-ratio test of Wasserman, Ramdas & Balakrishnan 2020, Thm 9, with a mixture numerator; the extension from independent data to adaptive loggers, through the conditional likelihood, is ours).
- $E_2$: the intervals of the cells of the true parent set at a level that counts those cells only; the true set is fixed, so no union over candidate sets is needed, and on $E \cap E_3$ it is one of the kept sets, so a hull over the kept sets contains the truth (the argument of invariant causal prediction, Peters, Bühlmann & Meinshausen 2016, Thm 1).
- The events do not depend on $\kappa$, and on them "assumption ⇒ certificate" holds for every $\kappa$; the planner returns a lower bound on the value of its policy over the product of the factor intervals (the recursive bound of Mathiesen's thesis, Lemma 9.1; the stopping rule is a contraction argument).

**Budget.** $E$ spends $\delta\,(\tfrac12\sum_{s \le D} w_s + \tfrac12) < \delta$; $E_2$ and $E_3$ share the rest equally.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}  # fmt: skip
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"
json.dump(nb, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(len(cells), "cells")
