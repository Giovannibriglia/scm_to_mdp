"""The figures and the numbers of the scaling study (scaling.py).

    python experiments/pay_as_you_assume/scaling_plot.py

Input:  outputs/pay_as_you_assume/scaling.jsonl
Output: outputs/pay_as_you_assume/figures/scaling/
        scaling.pdf   top: learning time against the number of variables (a cross: the limit was hit);
                      bottom: the share of all rows known within EPS and correctly so: the interval has
                      half-width <= EPS and its midpoint is within EPS of the truth
        reasons.pdf   why a row stays open for our method (SysAdmin, every bound set to the true one)
        scaling.csv   the numbers of both, and memory, for every method and size of data
A row is one (state, action) pair, drawn uniformly from all pairs, and one next-state variable. Every point
is the mean over the seeds; a method has a point only where every seed finished.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = Path("outputs/pay_as_you_assume/scaling.jsonl")
OUT = Path("outputs/pay_as_you_assume/figures/scaling")
EPS_LIST, EPS, TIMEOUT = (0.05, 0.1, 0.15, 0.2, 0.3), 0.1, 600  # EPS_LIST, TIMEOUT: as in scaling.py
KINDS = {
    "machines": "SysAdmin: more machines\n(4 parents each)",
    "together": "Parents that act only together\n(3 parents each)",
    "irrelevant": "8 machines, more irrelevant inputs\n(4 parents each)",
}
STYLE = {  # method -> (label, colour, marker)
    "both, 4": ("ours", "#257de0", "D"),
    "lasso": ("lag-only DYNOTEARS", "#f47230", "s"),
    "ost": ("Ost and Takahashi", "#00b894", "^"),
    "strehl": ("SL learner (true in-degree given)", "#f2a600", "v"),
}
REASONS = {
    "few samples": ("too few samples even if the parents were known", "#c2c2c2"),
    "unknown parents": ("parents not known exactly", "#84b9f3"),
    "resolved": ("known within 0.1", "#1b64be"),
}
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK, "text.color": INK, "xtick.color": SOFT,
    "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "pdf.fonttype": 42,
})  # fmt: skip


def load() -> pd.DataFrame:
    """One row per run; `resolved`, `wrong`, `known` = resolved and not wrong: shares of the uniform rows at
    EPS. (The field `right` of scaling.py also counts midpoints of wide intervals, so it is not used.)"""
    e, rows = EPS_LIST.index(EPS), []
    for r in map(json.loads, RUNS.read_text().splitlines()):
        row = {c: r[c] for c in ("kind", "N", "transitions", "seed", "method")} | {"limit": r.get("limit")}
        if "limit" not in r:
            u = r["uniform"]
            row |= {"seconds": r["seconds"], "peak GB": r["peak GB"], "shown": r["shown"]}
            row |= {c: u[c][e] for c in ("resolved", "wrong") if c in u}
            if "resolved" in row:
                row["known"] = row["resolved"] - row.get("wrong", 0)
            row |= {"inside": u.get("inside")} | {c: r.get(c) for c in ("exact", "no parent missed")}
        rows.append(row)
    return pd.DataFrame(rows)


def mean_over_seeds(runs: pd.DataFrame) -> pd.DataFrame:
    by = ["kind", "transitions", "method", "N"]
    stopped = runs.groupby(by)["limit"].agg(lambda x: next((v for v in x if isinstance(v, str)), None))
    numbers = [c for c in runs.columns if c not in (*by, "seed", "limit")]
    table = runs.astype({c: float for c in numbers}).groupby(by)[numbers].mean()
    table.loc[stopped.notna()] = np.nan
    return table.join(stopped).reset_index()


def scaling(table: pd.DataFrame, T: int) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.3), sharex=True, sharey="row")
    for j, (kind, title) in enumerate(KINDS.items()):
        top, low = axes[:, j]
        part = table[(table.kind == kind) & (table.transitions == T)]
        for method, (label, colour, marker) in STYLE.items():
            m = part[part.method == method].sort_values("N")
            ok, look = m[m.limit.isna()], {"color": colour, "lw": 1.6, "ms": 4.5}
            top.plot(ok.N, ok.seconds, marker=marker, label=label, **look)
            for N in m[m.limit.notna()].N:
                last = ok.iloc[-1]
                top.plot([last.N, N], [last.seconds, TIMEOUT], ls=":", color=colour, lw=1.2)
                top.plot(N, TIMEOUT, marker="x", color=colour, ms=6, mew=1.8, clip_on=False, zorder=5)
            if method != "strehl":
                low.plot(ok.N, 100 * ok.known, marker=marker, **look)
        oracle, every = (part[part.method == m].sort_values("N") for m in ("oracle", "table"))
        low.plot(oracle.N, 100 * oracle.known, color=INK, lw=1.2, ls="--", label="true parents given")
        low.plot(every.N, 100 * every.shown, color=SOFT, lw=1.2, ls=":", label="pairs that occur in the log")
        ceiling = part[part.method == "ceiling, 4"].sort_values("N")
        low.plot(ceiling.N, 100 * ceiling.resolved, color="#d0d0d0", lw=5, zorder=0,
                 label="determined by the log without noise (at most 4 parents)")  # fmt: skip
        top.set(yscale="log", ylim=(0.1, 1500), title=title)
        top.axhline(TIMEOUT, color="#c2c2c2", lw=0.8, zorder=0)
        low.set(ylim=(-3, 106), xlabel="number of variables $N$", xticks=(8, 16, 24, 32, 48, 60))
    axes[0, 0].set_ylabel("learning time (s)")
    axes[1, 0].set_ylabel("% of all rows known\nwithin 0.1, correctly")
    axes[0, 0].text(61, 760, "limit: 600 s", ha="right", va="bottom", color=SOFT, fontsize=7)
    for k, ax in enumerate(axes[:, 0]):
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, (1.0, 0.075)[k]), ncol=4 - k,
                   frameon=False, columnspacing=1.4, handlelength=2.2)  # fmt: skip
    fig.subplots_adjust(left=0.09, right=0.99, top=0.85, bottom=0.17, hspace=0.12, wspace=0.07)
    return fig


def reasons(kind: str, k: int) -> tuple[plt.Figure, pd.DataFrame]:
    rows = []
    for r in map(json.loads, RUNS.read_text().splitlines()):
        if r["kind"] == kind and r["method"] == "both, 4" and str(k) in r.get("by k", {}):
            rows.append({"T": r["transitions"], "N": r["N"], **r["by k"][str(k)]["uniform"]["why"]})
    why = pd.DataFrame(rows).groupby(["T", "N"]).mean()
    assert (why[["not logged", "ambiguous"]].to_numpy() < 5e-4).all(), "two more reasons to draw"
    sizes = sorted(why.index.unique("T"))
    count = [len(why.loc[T]) for T in sizes]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.3), sharey=True, width_ratios=count)
    for ax, T in zip(axes, sizes, strict=True):
        part, base = why.loc[T], 0
        for reason in ("resolved", "unknown parents", "few samples"):
            label, colour = REASONS[reason]
            share = 100 * part[reason].to_numpy()
            ax.bar(range(len(part)), share, 0.68, bottom=base, color=colour, ec="white", lw=1, label=label)
            for x, (b, s) in enumerate(zip(np.broadcast_to(base, share.shape), share, strict=True)):
                if s >= 8:
                    ink = "white" if reason == "resolved" else INK
                    ax.text(x, b + s / 2, f"{s:.0f}", ha="center", va="center", fontsize=7, color=ink)
            base = base + share
        ax.set(xticks=range(len(part)), xticklabels=part.index, ylim=(0, 100))
        ax.set(xlabel="number of variables $N$", title=f"{T:,} transitions")
        ax.grid(False)
    axes[0].set_ylabel("% of all rows")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, columnspacing=1, handlelength=1)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.78, bottom=0.18, wspace=0.06)
    return fig, why


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    table = mean_over_seeds(load())
    table.round(4).to_csv(OUT / "scaling.csv", index=False)
    scaling(table, 100_000).savefig(OUT / "scaling.pdf")
    scaling(table, 10_000).savefig(OUT / "scaling_10000.pdf")
    fig, why = reasons("machines", 4)
    fig.savefig(OUT / "reasons.pdf")
    why.round(4).to_csv(OUT / "reasons.csv")
