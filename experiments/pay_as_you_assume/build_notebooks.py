"""Builds the three notebooks of the paper experiments (notebooks/pay_as_you_assume/) from
outputs/pay_as_you_assume/: comparison_their_protocol.ipynb (runs.jsonl: our method, Simao & Spaan's, the oracle, the lag-only DYNOTEARS route), ablations.ipynb and
robustness.ipynb (stress.jsonl, sample_size.jsonl, the sensitivity runs, run times). The readings are in
readings.json next to this file (written after looking at the numbers)."""

import json
import sys
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parents[2] / "notebooks" / "pay_as_you_assume"
READINGS = json.loads(Path(__file__).with_name("readings.json").read_text())


class Notebook:
    def __init__(self):
        self.cells = []

    def md(self, s):
        for key, text in READINGS.items():
            s = s.replace(key, text)
        self.cells.append(
            {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}
        )

    def code(self, s):
        self.cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": s.strip("\n").splitlines(keepends=True)})  # fmt: skip

    def write(self, path):
        for i, c in enumerate(self.cells):
            c["id"] = f"cell-{i:02d}"
        meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"}}  # fmt: skip
        json.dump({"cells": self.cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5},
                  open(path, "w"), indent=1, ensure_ascii=False)  # fmt: skip
        print(path, len(self.cells), "cells")


PRELUDE = r"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scm_to_mdp.plotting.style import setup

%matplotlib inline
import matplotlib.pyplot as plt

setup()
plt.rcParams.update({"figure.dpi": 130, "axes.grid": False})
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())  # the repository
OUT = ROOT / "outputs/pay_as_you_assume"
runs = [json.loads(line) for line in (OUT / "runs.jsonl").read_text().splitlines()]
errors = [r for r in runs if "error" in r]
runs = [r for r in runs if "error" not in r]
MAIN = ["SysAdmin 9", "Stock Trading 3x2", "Taxi"]
SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
complete = [s for s in sorted({r["seed"] for r in runs}) if all(
    any(r["seed"] == s and r["group"] == g and r["domain"] == d and r["transitions"] == n for r in runs)
    for g in GROUPS for d in MAIN for n in SIZES)]
print(f"{len(runs)} runs, {len(errors)} errors or limits; seeds complete for {GROUPS}: {len(complete)}")
rows = []
for r in runs:
    if r["seed"] not in complete or r["group"] not in (*GROUPS, *EXTRA):
        continue
    for a in r["arms"]:
        keep = {k: r[k] for k in ("domain", "transitions", "seed", "group", "optimum", "logger", "random",
                                  "optimum return", "logger return", "random return", "horizon")}
        rows.append({**keep, **a})
arms = pd.DataFrame(rows)
arms["trajectories"] = arms["transitions"] // arms["horizon"]
span = arms["optimum"] - arms["random"]
arms["norm certified"] = (arms["promise"] - arms["random"]) / span
arms["held %"] = 100 * arms["held"].astype(float)


def summary(frame, column, how="mean", digits=1):
    out = frame.pivot_table(index="arm", columns="transitions", values=column, aggfunc=how)
    out.columns = [f"{c:,}" for c in out.columns]
    return out.round(digits)


def curves(lines, column, ylabel, name, reference=None, limits=None):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7), sharex=True)
    handles = []
    for label, legend, colour, marker, ls in lines:
        line = None
        for j, domain in enumerate(MAIN):
            sub = arms[(arms.domain == domain) & (arms.arm == label)]
            if sub.empty:
                continue
            g = sub.groupby("transitions")[column]
            x, mean = g.mean().index.to_numpy(), g.mean().to_numpy()
            axes[j].fill_between(x, g.quantile(0.1).to_numpy(), g.quantile(0.9).to_numpy(), color=colour, alpha=0.15, lw=0)
            line, = axes[j].plot(x, mean, color=colour, lw=1.3, marker=marker, ms=3.6, mec="white", mew=0.5, ls=ls, label=legend)
        if line is not None:
            handles.append(line)
    for j, domain in enumerate(MAIN):
        part = arms[arms.domain == domain]
        axes[j].set_title(domain, pad=4)
        axes[j].set_xscale("log")
        axes[j].set_xticks([1e3, 1e4, 1e5])
        axes[j].set_xlabel("transitions")
        if reference:
            for key, style in reference.items():
                axes[j].axhline(part[key].mean(), color="0.5", lw=0.8, ls=style)
        if limits:
            axes[j].set_ylim(*limits)
    axes[0].set_ylabel(ylabel)
    fig.tight_layout(w_pad=1.0)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, handlelength=2.6, columnspacing=1.4, borderaxespad=0, fontsize=7)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.show()
"""

# ------------------------------------------------------------------------------------------------ comparison
nb = Notebook()
nb.md(r"""
# The merged method on Simão & Spaan's protocol

**What this notebook does.** It compares our method with Simão & Spaan's SL-SPIBB (IJCAI 2019) under *their* protocol and with the inputs their algorithm takes, after an audit of our copy of their method against their paper. It also shows an oracle that is given the true graph, and the route of F. Madaleno's note (lag-only DYNOTEARS, then per-graph intervals).

COMPARISON_SUMMARY
""")
nb.md(r"""
## 1. Protocol, and what the audit changed

**Their protocol (Sec. 5 of their paper), used here.** Discount 0.99. Logging policy $\pi_b(a \mid s) \propto \exp(Q^*(s,a)/\tau)$ with $\tau = 2$ (Taxi, Stock Trading) and $\tau = 3$ (SysAdmin). SysAdmin with 9 machines in a bidirectional ring (horizon 40), Stock Trading with 3 sectors of 2 stocks (horizon 40), Taxi (horizon 200). Their Table 1 parameters. The **return** reported below is their measure: the expected discounted return over the horizon, from the start distribution.

**What the audit of our copy found (structure_learning_claude, 2026-12-08), and what we changed.**

| Deviation of our earlier runs | Effect | Now |
|---|---|---|
| their method received the logger *estimated* from the data; their Algorithm 3 takes the true $\pi_b$ | the main reason it fell below the logger | it receives the true logger; the estimated one is shown as a separate line |
| conditions (4)–(5) asked for $m$ visits of *every* configuration; their Sec. 5.2 uses "configurations that have been observed at least once" | slower improvement | their rule is the main line; the strict one is shown up to 30,000 transitions |
| discount 0.95; a logger temperature scaled by the spread of $Q^*$ | not their setting | 0.99; $\tau = 2, 3$ on raw $Q^*$ |

**Deviations that remain.** Returns are computed exactly (theirs: the mean of 1,000 sampled returns). Sizes are in transitions (trajectories = transitions / horizon); at least two episodes are logged. Our Stock Trading has 7 actions (the source they cite describes 4). Their paper does not state the in-degree $d$ given to their method: we give the true one. "Basic RL" (no safety) is not run. Number of seeds: see the first output.

**Methods.**

| Line | Given | Guarantee stated by its authors |
|---|---|---|
| merged (ours) | nothing | certified lower bounds on the parents; a certified value if the recommended bounds are true |
| SL-SPIBB, true logger | the in-degree, the logger | not much worse than the logger (their theorem; their experiments use tuned parameters) |
| SL-SPIBB, true logger, variant | the in-degree, the logger | as above; unsettled pairs keep the flat estimate of their row (their Algorithm 3 makes them absorbing): see section 2 |
| SL-SPIBB, estimated logger | the in-degree | none against the true logger |
| merged, logger mode (ours) | the logger | never below the logger in any state if the recommended bounds are true; moves away from the logger only where certified |
| Factored SPIBB, true graph | the graph, the logger | as above |
| flat SPIBB | the logger | as above |
| per-graph intervals, true graph (oracle) | the graph | a certified value |
| lag-only DYNOTEARS, two batches | nothing | a certified value if the learned graph contains the true parents |
| lag-only DYNOTEARS, same data | nothing | none on the graph |
""")
nb.code('GROUPS, EXTRA = ("merged", "spibb", "oracle"), ("lagonly", "slvariant", "safe")\n' + PRELUDE)
nb.md(r"""
## 2. Does our setting reproduce theirs?

Their Figure 2 shows, read by eye: Taxi baseline ≈ −26 and plateau ≈ +8; SysAdmin baseline ≈ 112 and plateau ≈ 148; Stock Trading baseline ≈ 22 and plateau ≈ 45.
""")
nb.code(r"""
theirs = {"SysAdmin 9": (112, 148), "Stock Trading 3x2": (22, 45), "Taxi": (-26, 8)}
check = arms.groupby("domain")[["logger return", "optimum return"]].mean().reindex(MAIN).round(1)
check["their baseline (by eye)"] = [theirs[d][0] for d in MAIN]
check["their plateau (by eye)"] = [theirs[d][1] for d in MAIN]
check
""")
nb.md("**Reading.** AUDIT_READING")
nb.md("""
## 3. Return of the learned policy

Mean over the seeds; the band is the 10% to 90% range. Dotted: the logging policy. Dashed: the optimum.
""")
nb.code(r"""
LINES = [
    ("merged", "merged (ours)", "#0072B2", "o", "-"),
    ("SL-SPIBB, true logger (observed configurations)", "SL-SPIBB, true logger (Simão & Spaan)", "#CC79A7", "P", "-"),
    ("SL-SPIBB, true logger, unknown pairs keep the flat estimate", "SL-SPIBB, true logger, variant (estimate kept on unsettled pairs)", "#AA4499", "h", "--"),
    ("SL-SPIBB, estimated logger (observed configurations)", "SL-SPIBB, estimated logger", "#882255", "X", ":"),
    ("merged, logger mode (recommended bounds)", "merged, logger mode (ours)", "#56B4E9", "o", "--"),
    ("Factored SPIBB, true graph, true logger", "Factored SPIBB, true graph (oracle)", "#999999", "s", "--"),
    ("flat SPIBB, true logger", "flat SPIBB", "#F0E442", "<", "-"),
    ("per-graph intervals, true graph (oracle)", "per-graph intervals, true graph (oracle)", "#555555", "^", "--"),
    ("lag-only DYNOTEARS, two batches", "lag-only DYNOTEARS, two batches", "#E69F00", "v", "-"),
    ("lag-only DYNOTEARS, same data", "lag-only DYNOTEARS, same data", "#D55E00", "D", ":"),
]
curves(LINES, "return", "return over the horizon", "comparison_return", reference={"logger return": ":", "optimum return": "--"})
""")
nb.code(r"""
NAMES = {label: legend for label, legend, *_ in LINES}
shown = arms[arms.arm.isin(NAMES)].assign(arm=lambda f: f.arm.map(NAMES))
order = [legend for _, legend, *_ in LINES]
for domain in MAIN:
    part = shown[shown.domain == domain]
    print(f"{domain}: logger {part['logger return'].mean():.1f}, optimum {part['optimum return'].mean():.1f}")
    display(summary(part, "return").reindex(order))
""")
nb.md("**Reading.** RETURN_READING")
nb.md("## 4. Safety and validity, counted over all runs")
nb.code(r"""
def counts(part):
    certifies = part.name in ("merged (ours)", "merged, logger mode (ours)", "per-graph intervals, true graph (oracle)",
                                         "lag-only DYNOTEARS, two batches", "lag-only DYNOTEARS, same data")
    known = part["assumption holds"].dropna() if "assumption holds" in part else pd.Series(dtype=float)
    return pd.Series({
        "runs": len(part),
        "return below the logger": int(part["return below the logger"].sum()),
        "below the logger by more than 1% of the range": int(((part["logger return"] - part["return"]) > 0.01 * (part["optimum return"] - part["random return"])).sum()),
        "certified value held": f"{int(part['held'].sum())}/{len(part)}" if certifies else "no certificate",
        "assumption true": f"{int(known.astype(bool).sum())}/{len(known)}" if certifies and len(known) else "—",
    })


shown.groupby("arm").apply(counts, include_groups=False).reindex(order)
""")
nb.code(r"""
below = shown.assign(below=shown["return below the logger"].astype(int)).pivot_table(
    index="arm", columns=["domain", "transitions"], values="below", aggfunc="sum").reindex(order)
below
""")
nb.md("**Reading.** SAFETY_READING")
nb.md("""
## 5. The certified value

For the methods that certify a value (infinite-horizon discounted value at the start distribution, normalised: 0 = random policy, 1 = optimum).
""")
nb.code(r"""
CERT = [line for line in LINES if line[0] in ("merged", "per-graph intervals, true graph (oracle)", "lag-only DYNOTEARS, two batches", "lag-only DYNOTEARS, same data")]
curves(CERT, "norm certified", "normalised certified value", "comparison_certified", limits=(-2.5, 1.05))
for domain in MAIN:
    part = shown[(shown.domain == domain) & shown.arm.isin([c[1] for c in CERT])]
    print(domain, f"(optimum {part['optimum'].mean():.1f}, logger {part['logger'].mean():.1f})")
    display(summary(part, "promise").reindex([c[1] for c in CERT]))
""")
nb.md("**Reading.** CERTIFIED_READING")
nb.md("## 6. What can and cannot be claimed\n\nCOMPARISON_VERDICT")
nb.write(NOTEBOOKS / "comparison_their_protocol.ipynb")

# ------------------------------------------------------------------------------------------------- ablations
nb = Notebook()
nb.md(r"""
# Ablations of the merged method

**What this notebook does.** The merged method combines known techniques, so the evidence that the combination matters is what each part adds. On the same data and seeds as `comparison_their_protocol.ipynb` (Simão & Spaan's protocol), it compares the full method with three reduced versions:

| Version | Pair tests | Pooled test | Tight intervals |
|---|---|---|---|
| merged | yes | yes | yes |
| no tight intervals | yes | yes | no |
| pair tests only | yes | no | yes |
| pooled test only | no | yes | yes |

The confidence budgets are the same in all four, so a reduced version never gains budget.

ABLATION_SUMMARY
""")
nb.code('GROUPS, EXTRA = ("merged",), ()\n' + PRELUDE)
nb.md("## 1. Discovery: certified lower bounds and recommended bounds")
nb.code(r"""
ORDER = ["merged", "merged, no tight intervals", "merged, pair tests only", "merged, pooled test only"]
LARGEST = {"SysAdmin 9": 5, "Stock Trading 3x2": 5, "Taxi": 4}
ab = arms[arms.arm.isin(ORDER)].copy()
truth = {"SysAdmin 9": [4] * 9, "Stock Trading 3x2": [2] * 9, "Taxi": [3, 2, 5, 1]}


def share(row, column, test):
    cap = LARGEST[row["domain"]] + 1
    got = [cap if x is None else x for x in row[column]]
    return 100 * np.mean([test(g, t) for g, t in zip(got, truth[row["domain"]])])


ab["lower bound exact (%)"] = ab.apply(share, axis=1, args=("floors", lambda g, t: g == t))
ab["recommended ≥ truth (%)"] = ab.apply(share, axis=1, args=("recommended", lambda g, t: g >= t))
ab["mean recommended − truth"] = ab.apply(lambda r: np.mean([(LARGEST[r["domain"]] + 1 if x is None else x) - t for x, t in zip(r["recommended"], truth[r["domain"]])]), axis=1)
print("certified lower bounds above the truth, all runs:", int(ab["floors above the truth"].sum()))
for domain in MAIN:
    part = ab[ab.domain == domain]
    print(domain)
    display(pd.concat({c: summary(part, c).reindex(ORDER) for c in ("lower bound exact (%)", "recommended ≥ truth (%)")}, axis=1))
""")
nb.md("**Reading.** ABLATION_DISCOVERY")
nb.md("## 2. Policy and certificate")
nb.code(r"""
LINES = [
    ("merged", "merged", "#0072B2", "o", "-"),
    ("merged, no tight intervals", "no tight intervals", "#56B4E9", "s", "-"),
    ("merged, pair tests only", "pair tests only", "#E69F00", "v", "-"),
    ("merged, pooled test only", "pooled test only", "#009E73", "D", "-"),
]
curves(LINES, "return", "return over the horizon", "ablation_return", reference={"logger return": ":", "optimum return": "--"})
curves(LINES, "norm certified", "normalised certified value", "ablation_certified", limits=(-2.5, 1.05))
for domain in MAIN:
    part = ab[ab.domain == domain]
    print(domain)
    display(pd.concat({"return": summary(part, "return").reindex(ORDER), "certified value": summary(part, "promise").reindex(ORDER)}, axis=1))
""")
nb.code(r"""
def counts(part):
    return pd.Series({"runs": len(part), "assumption true": int(part["assumption holds"].astype(bool).sum()),
                      "certified value held": int(part["held"].sum()),
                      "return below the logger": int(part["return below the logger"].sum())})


ab.groupby("arm").apply(counts, include_groups=False).reindex(ORDER)
""")
nb.md("**Reading.** ABLATION_POLICY")
nb.md("## 3. Time of discovery (seconds)")
nb.code(r"""
for domain in MAIN:
    print(domain)
    display(summary(ab[ab.domain == domain], "discovery seconds").reindex(["merged", "merged, pair tests only", "merged, pooled test only"]))
""")
nb.md("**Reading.** ABLATION_TIME")
nb.write(NOTEBOOKS / "ablations.ipynb")

# ------------------------------------------------------------------------------------------------ robustness
nb = Notebook()
nb.md(r"""
# Robustness of the merged method

**What this notebook does.** Four checks: (1) a stress test for "no upper bound on the number of parents"; (2) sample-size statements in the style of a "no missed edge" result, with a simulation; (3) sensitivity to the two settings of the recommended bound; (4) run times.

ROBUST_SUMMARY
""")
nb.code('GROUPS, EXTRA = ("merged",), ()\n' + PRELUDE)
nb.md(r"""
## 1. Stress test: no upper bound on the number of parents

The hardness example of Guo & Brunskill (2017, Sec. 4), made concrete (`experiments/pay_as_you_assume/stress_no_upper_bound.py`). Five binary features; feature $i$ depends on itself, on every earlier feature and on feature 5 (a toggle), so the numbers of parents are 2, 3, 4, 5 and 5. A feature can switch on only when every earlier one is on; it does so often when the toggle is on and rarely when it is off; the toggle is on in about 8% of the logged transitions. One action variable has no effect. A method that is given a small in-degree cannot be right here. Discovery only, 10 seeds per size.
""")
nb.code(r"""
stress = pd.DataFrame([json.loads(line) for line in (OUT / "stress.jsonl").read_text().splitlines()])
TRUE = stress["true"].iloc[0]
num = lambda col: np.array([[6 if x is None else x for x in row] for row in col], float)
table = {}
for n, part in stress.groupby("transitions"):
    floors, rec = num(part["floors"]), num(part["recommended"])
    table[f"{n:,}"] = {
        "runs": len(part),
        "certified lower bounds (mean per variable)": np.round(floors.mean(0), 1).tolist(),
        "  from the pair tests alone": np.round(num(part["pair"]).mean(0), 1).tolist(),
        "  from the pooled test alone": np.round(num(part["pooled"]).mean(0), 1).tolist(),
        "recommended bounds (mean per variable)": np.round(rec.mean(0), 1).tolist(),
        "runs with every lower bound exact": int((floors == TRUE).all(1).sum()),
        "runs with every recommended bound ≥ truth": int((rec >= TRUE).all(1).sum()),
        "certified lower bounds above the truth": int(part["above the truth"].sum()),
        "seconds": round(part["seconds"].mean(), 1),
    }
print("true numbers of parents:", TRUE)
pd.DataFrame(table)
""")
nb.md("**Reading.** STRESS_READING")
nb.md(r"""
## 2. How much data is enough? Sample-size statements

Our main guarantee asks for no declared quantity and is conditional on the recommended bounds. A different kind of statement says when the method must succeed, if the user declares how strong the effects are and how well the data cover the contexts. The model is F. Madaleno's unpublished note on lag-only DYNOTEARS (a lasso with a threshold): under a minimum edge strength and informative sampling, above a stated sample size the learned graph misses no true edge. The statements below are the analogue for our method. They were drafted and refereed by two experts (honest_inference_claude, agarwal_claude, 2026-12-08); the derivations are ours, not from a paper.

**Setting.** One target with $V$ values and parents $\mathrm{Pa}$, $q = |\mathrm{Pa}| \le K$; $D$ inputs; $\mathrm{cells}(Q)$ the number of value combinations of a set $Q$; any adaptive logger. $H^2(P, Q) = 1 - \sum_y \sqrt{P_y Q_y}$ is the squared Hellinger distance.

**Declared gap and coverage.** For a set $A$ that does not contain the parents, the realised gap is
$$h_n(A) = \frac1n \min_{\theta} \sum_{(a, b)} n_{ab}\, H^2\big(p_b,\, \theta_a\big),$$
the sum over the joint cells $(a, b)$ of $A \cup \mathrm{Pa}$, $n_{ab}$ their visits, $p_b$ the true row of the parent cell $b$, $\theta$ a table on the cells of $A$. If every joint cell has at least $m$ visits, $n\,h_n(A) \ge m \cdot \mathrm{cells}(A \setminus \mathrm{Pa}) \cdot g(A \cap \mathrm{Pa})$, with $g(B) = \sum_{a'} \min_q \sum_{b \subset a'} H^2(p_b, q)$. Coverage must be on the *joint* cells: a logger that makes a non-parent move with a missing parent hides that parent.

**Lemma (deviation).** With probability at least $1 - \beta$, for every set $A$ of a family $F$ fixed in advance,
$$\log P_{\text{true}} - \log \mathrm{ML}(A) \;\ge\; 2n\,h_n(A) - \mathrm{cells}(A)(V-1)\log\!\Big(1 + \frac{n}{2\,\mathrm{cells}(A)}\Big) - 2\,\mathrm{cells}(A)\log V - 2\log\frac{|F|}{\beta}.$$
*Proof idea.* For a fixed table, $\exp(\tfrac12 \sum_t \log(\theta/p) + \sum_t H_t^2)$ is a nonnegative supermartingale under any logger; mix over tables with a Dirichlet(½) prior and apply Ville's inequality. *One step is checked numerically, not proved:* the regret of that mixture at non-integer counts is at most $\frac{V-1}{2}\log(1+m) + \log V$ (verified for $V = 2..5$ and totals from 0.01 to $10^6$).

**T1 (pooled test: the lower bound is exact).** If for every set $A$ of $q - 1$ inputs
$$2n\,h_n(A) \ge R_{\mathrm{Pa}} + \log\big((K+1)\tbinom{D}{q}\big) + \log\tfrac{1}{\alpha_3} + \mathrm{cells}(A)(V-1)\log\!\Big(1 + \tfrac{n}{2\,\mathrm{cells}(A)}\Big) + 2\,\mathrm{cells}(A)\log V + 2\log\tfrac{\binom{D}{q-1}}{\beta},$$
with $R_{\mathrm{Pa}} = \mathrm{cells}(\mathrm{Pa})\big[\tfrac{V-1}{2}\log\tfrac{n}{\mathrm{cells}(\mathrm{Pa})} + \log V\big]$, then with probability at least $1 - \beta$ the pooled test rejects every set of fewer than $q$ inputs, so the certified lower bound equals $q$.

**T2 (pair tests).** Two cells whose true probabilities differ by $\gamma$ more than their spread allows reject the candidate set as soon as each has $N > 8.07\,\log(60/\alpha(Q))\,/\,(\gamma - \mathrm{TV})^2$ visits (for $N \le 2\cdot10^6 \log(60/\alpha)$, the range where the width of our interval was verified to be at most $1.42\sqrt{\log(60/\alpha)/N}$). If every step enters a cell with probability at least $p_{\min}$, all $m$ cells have $N$ visits once $n\,p_{\min} \ge N + \ell + \sqrt{\ell^2 + 2N\ell}$, $\ell = \log(m/\beta)$.

**T3 (the last missing parent is added).** When one parent is missing from the current set, the statistic of the recommended-bound rule is at least the right-hand side of the lemma; under the condition of T1 it passes the rule's cutoff. For earlier steps we only have an approximation (a noncentral chi-square), which explains why the recommended bound is right with less data but is not a guarantee. Parents that act only in groups of three or more are not covered.

**Corollary (the certificate without a condition on the in-degree).** The recommended bound is never below the certified lower bound, because the selection starts from a kept set of that size and only adds inputs. So under the conditions of T1 for every variable, with probability at least $1 - \delta - \sum_i \beta_i$: every lower bound is exact, every recommended bound is at least the true number of parents, and the certificate of the policy holds. It is still conditional on the declared gap and coverage, which cannot be checked from data: with no minimum effect, no method can bound the number of parents from above (Lu, Neykov & Liu 2017). *This last step is our own argument and has not been refereed.*

**Against the lasso result.** There the sample size grows with (parents) × log(variables), because a linear model shares strength across contexts. Ours has the same unavoidable term $q \log D + \log(1/\alpha)$, plus a term in the number of contexts of the parents: tables share nothing across contexts.

### Simulation on the worked example

Ten binary inputs drawn independently and uniformly; 9 targets with 4 parents each; $P(X' = 1) = 0.1 + 0.2 \times$ (number of parents equal to 1). $K = 5$, $\delta = 0.05$. For this system the worst gap is $h = 0.00604$ and T1 asks for about 14,000 transitions (16,000 with the realised coverage); T2 asks for 3,712 visits per cell, about 63,000 transitions.
""")
nb.code(r"""
sim = pd.DataFrame([json.loads(line) for line in (OUT / "sample_size.jsonl").read_text().splitlines()])
sim = sim.drop_duplicates(["mode", "transitions", "seed"])
out = {}
for (mode, n), part in sim.groupby(["mode", "transitions"]):
    L = np.array(part["lower"].tolist())
    row = {"runs": len(part), "lower bound exact, all 9 targets (% of runs)": 100 * (L == 4).all(1).mean(),
           "lower bound exact (% of targets)": 100 * (L == 4).mean(), "lower bounds above the truth": int((L > 4).sum())}
    if mode == "pooled":
        k = np.array(part["recommended"].tolist())
        row |= {"recommended ≥ truth, all 9 targets (% of runs)": 100 * (k >= 4).all(1).mean(),
                "mean recommended bound": k.mean(), "true parent set rejected": int(part["true set rejected"].sum())}
    out[(mode, f"{n:,}")] = row
table = pd.DataFrame(out).T.round(2)
display(table)
fig, ax = plt.subplots(figsize=(5.4, 3.0))
for mode, column, label, colour in (("pooled", "lower bound exact, all 9 targets (% of runs)", "pooled test: lower bounds exact", "#009E73"),
                                    ("pair", "lower bound exact, all 9 targets (% of runs)", "pair tests: lower bounds exact", "#E69F00"),
                                    ("pooled", "recommended ≥ truth, all 9 targets (% of runs)", "recommended bounds ≥ truth", "#0072B2")):
    if mode not in table.index.get_level_values(0):
        continue
    part = table.loc[mode]
    ax.plot([int(x.replace(",", "")) for x in part.index], part[column], marker="o", ms=3.5, color=colour, label=label)
for x, label, colour in ((14_000, "T1", "#009E73"), (63_000, "T2", "#E69F00")):
    ax.axvline(x, color=colour, ls="--", lw=0.9)
    ax.text(x * 1.05, 6, f"sufficient size, {label}", rotation=90, fontsize=6.5, color=colour, va="bottom")
ax.set_xscale("log"); ax.set_xlabel("transitions"); ax.set_ylabel("% of runs"); ax.legend(fontsize=7, loc="center left")
fig.tight_layout(); fig.savefig(OUT / "sample_size.png", dpi=300); fig.savefig(OUT / "sample_size.pdf"); plt.show()
""")
nb.md("**Reading.** SAMPLE_READING")
nb.md("""
## 3. Sensitivity of the recommended bound

Two settings enter the recommended bound: the level of its test (default 0.05) and the largest tested size $K$ (default 5). SysAdmin 9 and Stock Trading at 10,000 transitions, 5 seeds, Simão & Spaan's protocol.
""")
nb.code(r"""
sens = pd.DataFrame([{**{k: r[k] for k in ("domain", "seed", "optimum return", "logger return")}, **a}
                     for r in runs if r["group"] == "sens" for a in r["arms"]])
base = arms[(arms.arm == "merged") & (arms.transitions == 10_000) & arms.domain.isin(MAIN[:2])].assign(arm="merged, level 0.05, largest size 5 (default)")
if sens.empty:
    print("the sensitivity runs are not finished")
else:
    both = pd.concat([base, sens])
    truth = {"SysAdmin 9": 4, "Stock Trading 3x2": 2}
    both["mean recommended bound"] = both["recommended"].map(lambda v: np.mean([6 if x is None else x for x in v]))
    both["assumption true (%)"] = 100 * both["assumption holds"].astype(float)
    cols = ["return", "promise", "mean recommended bound", "assumption true (%)"]
    display(both.groupby(["domain", "arm"])[cols].mean().round(2).rename(columns={"promise": "certified value"}))
""")
nb.md("**Reading.** SENS_READING")
nb.md("## 4. Run times (seconds, mean over the seeds)")
nb.code(r"""
m = arms[arms.arm == "merged"]
for domain in MAIN:
    part = m[m.domain == domain]
    table = pd.DataFrame({"discovery (pair tests + pooled test)": part.groupby("transitions")["discovery seconds"].mean(),
                          "planning (discount 0.99)": part.groupby("transitions")["solve seconds"].mean()}).T
    table.columns = [f"{c:,}" for c in table.columns]
    print(domain); display(table.round(1))
sp = [{"domain": r["domain"], "transitions": r["transitions"], **a} for r in runs if r["group"] == "spibb" for a in r["arms"] if a["arm"].startswith("SL-SPIBB, true logger (observed")]
if sp:
    print("Simão & Spaan's structure learner, model building (their rule):")
    display(pd.DataFrame(sp).pivot_table(index="domain", columns="transitions", values="model seconds").round(1))
""")
nb.md("**Reading.** TIME_READING")
nb.write(sys.argv[1] if len(sys.argv) > 1 else NOTEBOOKS / "robustness.ipynb")
