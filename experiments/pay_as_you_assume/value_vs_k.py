"""The certified value as a function of the assumed bound k (paper figure with k on the x-axis).

One fit of the merged method per (domain, transitions, seed) on Simao & Spaan's protocol (run_one.setup),
then one robust policy per common bound k = 0..K and for "no bound". Variable i gets max(L_i, k), with L_i
its certified lower bound; a variable with no lower bound (more than K parents) keeps "no bound". Everything
is on the same event, so no extra confidence is paid for the sweep (Theorem 1 holds for every vector).

    python experiments/pay_as_you_assume/value_vs_k.py run "SysAdmin 9" 10000 0     one JSON line
    python experiments/pay_as_you_assume/value_vs_k.py all [seeds]                  every run, appended to the output
    python experiments/pay_as_you_assume/value_vs_k.py plot                         outputs/pay_as_you_assume/value_vs_k.pdf
"""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("outputs/pay_as_you_assume/value_vs_k.jsonl")
MAIN = ("SysAdmin 9", "Stock Trading 3x2", "Taxi")
TITLES = ("Domain A (4 parents each)", "Domain B (2 parents each)", "Domain C (1 to 5 parents)")
SIZES = (10_000, 100_000)
WORKERS, TIMEOUT = 5, 1800


def run(domain: str, n: int, seed: int) -> None:
    import protocol as p

    from scm_to_mdp.discovery import certified_parents
    from scm_to_mdp.scm_learning.hull_intervals import HullIntervals, kappa_label

    ctx = p.setup(domain, n, seed)
    data, parents = ctx["data"], ctx["parents"]
    true_k = [len(parents[v]) for v in data.state_vars]
    t0 = time.perf_counter()
    structure = certified_parents.fit(data, p.DELTA)
    intervals, recommended = HullIntervals(structure), structure.default
    fit_seconds = time.perf_counter() - t0
    floors = list(structure.floors)
    K = structure.max_bound
    points = []
    for k in [*range(K + 1), None]:
        kappa = tuple(None if (f is None or k is None) else max(f, k) for f in floors)
        if k is not None and points and points[-1]["kappa"] == kappa_label(kappa):
            points[-1]["k"].append(k)  # below every lower bound: the same vector
            continue
        bounds, empty = intervals.bounds(kappa)
        arm = p.robust_arm(ctx, "k", bounds)
        holds = all(b is None or b >= t for b, t in zip(kappa, true_k, strict=True))
        points.append({"k": [k], "kappa": kappa_label(kappa), "assumption holds": holds, "empty": empty,
                       **{x: arm[x] for x in ("promise", "true value", "held", "return")},
                       "width": arm.get("width")})  # fmt: skip
    print(json.dumps({"domain": domain, "transitions": n, "seed": seed, "K": K, "floors": floors,
                      "true in-degrees": true_k, "recommended": list(recommended), "points": points,
                      "optimum": ctx["optimum"], "random": ctx["random"], "logger": ctx["logger"],
                      "fit seconds": fit_seconds}))  # fmt: skip


def run_all(seeds: int) -> None:
    done = set()
    if OUT.exists():
        done = {
            (r["domain"], r["transitions"], r["seed"]) for r in map(json.loads, OUT.read_text().splitlines())
        }
    jobs = [(d, n, s) for s in range(seeds) for n in SIZES for d in MAIN if (d, n, s) not in done]

    def one(job):
        d, n, s = job
        cmd = [sys.executable, __file__, "run", d, str(n), str(s)]
        try:
            got = subprocess.run(
                cmd, capture_output=True, text=True, timeout=TIMEOUT, cwd=Path(__file__).parent
            )
        except subprocess.TimeoutExpired:
            return print("timeout", job, flush=True)
        if got.returncode:
            return print("failed", job, got.stderr[-600:], flush=True)
        with OUT.open("a") as f:
            f.write(got.stdout.strip().splitlines()[-1] + "\n")
        print("done", job, flush=True)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, jobs))


def plot() -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    from scm_to_mdp.plotting.style import setup

    setup()
    plt.rcParams.update(
        {
            "axes.grid": False,
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
        }
    )
    rows = [json.loads(line) for line in OUT.read_text().splitlines()]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.15), sharey=True)
    colours = {10_000: "#E69F00", 100_000: "#0072B2"}
    floor = -1.6  # values below are drawn at the floor
    for ax, domain, title in zip(axes, MAIN, TITLES, strict=True):
        K = max(r["K"] for r in rows if r["domain"] == domain)
        xs = np.array([*range(K + 1), K + 1])  # the last position is "no bound"
        false_at = np.zeros(len(xs), bool)
        for n in SIZES:
            runs = [r for r in rows if r["domain"] == domain and r["transitions"] == n]
            if not runs:
                continue
            cert, true = np.full((len(runs), len(xs)), np.nan), np.full((len(runs), len(xs)), np.nan)
            for j, r in enumerate(runs):
                scale = lambda v, r=r: (v - r["random"]) / (r["optimum"] - r["random"])  # noqa: E731
                for pt in r["points"]:
                    for k in pt["k"]:
                        x = K + 1 if k is None else k
                        cert[j, x], true[j, x] = scale(pt["promise"]), scale(pt["true value"])
                        false_at[x] |= not pt["assumption holds"]
            cert, true = np.maximum(cert, floor), np.maximum(true, floor)
            c = colours[n]
            ax.fill_between(
                xs, np.nanquantile(cert, 0.1, 0), np.nanquantile(cert, 0.9, 0), color=c, alpha=0.15, lw=0
            )
            ax.plot(xs, np.nanmean(cert, 0), color=c, marker="o", ms=3.2, lw=1.4, label=f"certified value, {n:,} transitions")  # fmt: skip
            ax.plot(xs, np.nanmean(true, 0), color=c, ls="--", lw=1.0, marker="x", ms=3.2, label=f"true value of the same policy, {n:,} transitions")  # fmt: skip
        for x in xs[false_at]:
            ax.axvspan(x - 0.5, x + 0.5, color="0.88", lw=0, zorder=0)
        if false_at.any():
            ax.text(xs[false_at].mean(), floor + 0.05, "assumption false", ha="center", va="bottom", fontsize=7, color="0.3")  # fmt: skip
        ax.axhline(1.0, color="0.4", lw=0.7, ls=":")
        ax.set_xticks(xs)
        ax.set_xticklabels([*map(str, range(K + 1)), "no\nbound"])
        ax.set_xlim(-0.5, K + 1.5)
        ax.set_ylim(floor - 0.05, 1.12)
        ax.set_title(title, pad=4)
        ax.set_xlabel("assumed bound $k$")
    axes[0].set_ylabel("normalised value\n(0 = random, 1 = optimum)")
    found = {}
    for ax in axes:
        found.update(dict(zip(*ax.get_legend_handles_labels()[::-1], strict=True)))
    labels, handles = list(found), list(found.values())
    fig.tight_layout(w_pad=1.0)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        fontsize=7.5,
        borderaxespad=0,
        handlelength=2.4,
        columnspacing=1.2,
    )
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(float(sys.argv[3])), int(sys.argv[4]))
    elif sys.argv[1] == "all":
        run_all(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    else:
        plot()
