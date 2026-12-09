"""Pay as You Assume: the figures of the CLeaR experiments (experiments/clear27/plot.py), from our runs.

    .venv/bin/python experiments/pay_as_you_assume/plot.py            # every group
    .venv/bin/python experiments/pay_as_you_assume/plot.py extra      # one group: standard, extra or all

Input:  outputs/pay_as_you_assume/runs.jsonl   the three standard domains, with the baselines (run_all.py)
        outputs/pay_as_you_assume/extra.jsonl  the twelve further domains (run_extra.py)
Output: outputs/pay_as_you_assume/figures/<group>/paper/...   the pooled figures of clear27 (same code, same
                                                              definitions: see the top of its plot.py)
        outputs/pay_as_you_assume/figures/<group>/by_domain/  two figures of ours, a panel per domain:
                                                              value (true value and promise) and structure
        outputs/pay_as_you_assume/figures/<group>/data/       the numbers of every figure
The figures can be drawn while the runs go on: they use the runs saved so far.

Conventions (those of clear27): normalised value = (V - V_random) / (V* - V_random); an instance is a
(domain, seed) at a number of transitions; "solved" = normalised true value >= 0.9; "reliable" = the value
the method reported is at most the true value of its policy (from the start; "in every state": the column
`held` of a run). A run that failed or hit the time or memory limit is neither, and stays in the count.
"""

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("clear27_plot", HERE.parent / "clear27" / "plot.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

RUNS = Path("outputs/pay_as_you_assume")
OURS = "certified"  # the name of ours in the registry of clear27 (a graph source: its interval MDP)
NAMES = {OURS: "Pay as You Assume (ours)", "DYNOTEARS": "lag-only DYNOTEARS", "true graph": "True graph"}
ARMS = {  # the arm of a run -> its method in the figures
    "merged": OURS,
    "per-graph intervals, true graph (oracle)": "true graph",
    "lag-only DYNOTEARS, same data": "DYNOTEARS",
    "SL-SPIBB, true logger (observed configurations)": "SL-SPIBB",
    "flat SPIBB, true logger": "flat SPIBB",
}
FAMILIES = {"Random FMDP": "random FMDPs", "Distractors": "distractors", "Hard cases": "hard cases"}
COLOURS = [C.BLUE, C.GOLD, C.WINE, C.TEAL]
POOLED = [
    "vs_baselines/solved_vs_transitions", "vs_baselines/reliable_vs_transitions",
    "vs_baselines/reliable_everywhere_vs_transitions", "solved_and_reliable",
    "solved_and_reliable_everywhere", "tradeoff", "tradeoff_pareto", "solved_and_tradeoff",
    "reported_vs_true_selected",
]  # fmt: skip

# ours in the registry of clear27: its blue diamond; lag-only DYNOTEARS takes the red square
C.METHODS |= {OURS: C.METHODS["DYNOTEARS"], "DYNOTEARS": C.METHODS["PCMCI+"]}
C.GRAPHS.append(OURS)
C.OWN_COLOUR.pop("DYNOTEARS MDP", None)
C.SETS = {"paper": [OURS]}
C.DISCOVERY = {}
for family_of_figures in (C.VS_BASELINES, C.TRADEOFF):  # lag-only DYNOTEARS: a baseline here
    family_of_figures.insert(family_of_figures.index(C.OURS) + 1, "DYNOTEARS")
C.PAIR_PANELS = {"a": C.VS_BASELINES, "b": C.TRADEOFF}
C.REPORTED_SELECTED = ["true graph", OURS, "DYNOTEARS", "SL-SPIBB", "flat SPIBB"]
_label = C.label_of
C.label_of = lambda method, ours: NAMES.get(method) or _label(method, ours)


def load(file: Path) -> pd.DataFrame:
    """One row per run, arm and method of ARMS; a run that failed: a row per method of its group, not ok."""
    rows, groups = [], {}
    for line in file.read_text().splitlines() if file.exists() else []:
        r = json.loads(line)
        key = {"domain": r["domain"], "seed": r["seed"], "n_transitions": r["transitions"]}
        if "error" in r:
            rows += [{**key, "group": r["group"], "ok": False}]
            continue
        span = r["optimum"] - r["random"]
        groups.setdefault(r["group"], set())
        for a in r["arms"]:
            if a["arm"] not in ARMS:
                continue
            groups[r["group"]].add(ARMS[a["arm"]])
            rows.append({
                **key, "group": r["group"], "method": ARMS[a["arm"]], "ok": True,
                "optimality": (a["true value"] - r["random"]) / span,
                "reported": (a["promise"] - r["random"]) / span, "safe": a["held"],
                "seconds": r["seconds"], "width": a.get("width"), "inside": a.get("truth inside"),
                "floors exact": np.mean(a["floors exact"]) if "floors exact" in a else np.nan,
                "holds": a.get("assumption holds"), "above": a.get("floors above the truth"),
            })  # fmt: skip
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    failed = d[~d["ok"]].drop(columns="method")
    failed = failed.merge(pd.DataFrame([(g, m) for g, ms in groups.items() for m in ms],
                                       columns=["group", "method"]), on="group")  # fmt: skip
    d = pd.concat([d[d["ok"]], failed], ignore_index=True)  # a run tried again: its finished row is kept
    d = d.drop_duplicates(["domain", "seed", "n_transitions", "method"], keep="first")
    d["true_value"] = d["optimality"]
    return d


def family(domain: str) -> str:
    return next((name for start, name in FAMILIES.items() if domain.startswith(start)), "benchmarks")


def pooled(d: pd.DataFrame, out: Path, colour_by) -> None:
    """The pooled figures of clear27; `size` keeps the domain, and `domain` what colours reported_vs_true."""
    t = d.assign(size=d["domain"], domain=d["domain"].map(colour_by), safe=d["safe"].eq(True))
    names = list(dict.fromkeys(t["domain"]))
    C.DOMAIN_COLOURS = dict(zip(names, COLOURS, strict=False))
    C.DOMAIN_NAMES = {n: n for n in names}
    C.pooled_figures(t, out, only=POOLED)


def by_domain(d: pd.DataFrame, out: Path) -> None:
    """A panel per domain. value: the normalised true value (line) and the value reported (dashed) of each
    method against the transitions, mean over the seeds that finished. structure (ours): the share of the
    variables whose certified lower bound L_i is exact, and of the runs where the default k_i hold."""
    domains = list(dict.fromkeys(d["domain"]))
    cols = min(4, len(domains))
    rows = -(-len(domains) // cols)
    ok = d[d["ok"]]
    methods = [m for m in dict.fromkeys(ARMS.values()) if m in set(ok["method"])]
    with C.mpl.rc_context(C.PAPER_STYLE):
        for name in ("value", "structure"):
            fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.1 * rows + 0.6), squeeze=False,
                                     sharex=True, sharey=True)  # fmt: skip
            for ax, domain in zip(axes.flat, domains, strict=False):
                at = ok[ok["domain"] == domain]
                if name == "value":
                    for m in methods:
                        s = at[at["method"] == m].groupby("n_transitions")[["optimality", "reported"]].mean()
                        style = C.method_line(m, [OURS], ms=3)
                        ax.plot(s.index, s["optimality"].clip(lower=-0.1), **style)
                        ax.plot(s.index, s["reported"].clip(lower=-0.1), **(style | {"ls": "--", "lw": 0.9,
                                "marker": None, "label": None}))  # fmt: skip
                    ax.set_ylim(-0.12, 1.05)
                else:
                    s = at[at["method"] == OURS].groupby("n_transitions")[["floors exact", "holds"]].mean()
                    ax.plot(s.index, 100 * s["floors exact"], color=C.BLUE, marker="D", ms=3,
                            label="variables with exact $L_i$ (%)")  # fmt: skip
                    ax.plot(s.index, 100 * s["holds"].astype(float), color=C.CORAL, marker="s", ms=3, ls="--",
                            label="runs where the default $k_i$ hold (%)")  # fmt: skip
                    ax.set_ylim(-4, 104)
                ax.set_xscale("log")
                ax.set_title(domain, fontsize=8)
            for ax in axes.flat[len(domains) :]:
                ax.set_visible(False)
            fig.supxlabel("transitions", fontsize=8, y=0.075)
            fig.supylabel("normalised value (dashed: reported)" if name == "value" else "%", fontsize=8)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.tight_layout(rect=(0, 0.07, 1, 1))
            fig.legend(
                handles, labels, loc="lower center", ncol=len(handles), fontsize=7.8, bbox_to_anchor=(0.5, 0)
            )
            columns = ["domain", "method", "n_transitions"]
            data = ok.groupby(columns)[["optimality", "reported", "floors exact", "holds", "width"]].mean()
            C.save_to(out, "by_domain", fig, name, data.reset_index())


def table(d: pd.DataFrame, out: Path) -> None:
    """The numbers of the group: per domain, method and transitions, the runs and their means."""
    reliable = d["ok"] & (d["reported"] <= d["true_value"] + 1e-9)
    d = d.assign(
        solved=d["optimality"].fillna(-np.inf) >= C.THRESHOLD, reliable=reliable, held=d["safe"].eq(True)
    )
    columns = ["solved", "reliable", "held", "ok", "optimality", "reported", "floors exact", "holds", "above",
               "inside", "width", "seconds"]  # fmt: skip
    for c in ("holds", "inside"):
        d[c] = d[c].astype(float)
    t = d.groupby(["domain", "method", "n_transitions"])[columns].mean()
    t.insert(0, "runs", d.groupby(["domain", "method", "n_transitions"]).size())
    (out / "data").mkdir(parents=True, exist_ok=True)
    t.reset_index().to_csv(out / "data" / "summary.csv", index=False)


if __name__ == "__main__":
    wanted = sys.argv[1:] or ["standard", "extra", "all"]
    standard, extra = load(RUNS / "runs.jsonl"), load(RUNS / "extra.jsonl")
    groups = {
        "standard": (standard, lambda name: name),
        "extra": (extra, family),
        "all": (pd.concat([standard, extra], ignore_index=True), lambda name: FAMILIES and (
            "standard" if name in set(standard.get("domain", [])) else family(name))),
    }  # fmt: skip
    for group in wanted:
        d, colour_by = groups[group]
        if d.empty:
            print(f"{group}: no run yet")
            continue
        out = RUNS / "figures" / group
        print(f"{group}: {len(d):,} rows")
        pooled(d, out, colour_by)
        by_domain(d, out)
        table(d, out)
