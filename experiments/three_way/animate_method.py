"""An animated walk through the assumption curve. The labels are generic (inputs X1, X2, X3, an action A); every
number drawn is computed on a real small instance (SysAdmin, 3 machines) by scm_to_mdp.assumption_curve. Output: outputs/three_way/method.gif and method_storyboard.png.

    uv run python experiments/three_way/animate_method.py

Scenes: 1 logged transitions -> 2 cells and time-uniform intervals -> 3 a pair of cells rejects parent sets ->
4 kept parent sets per size k, the lower bound -> 5 edge labels -> 6 interval model and robust policy ->
7 the guaranteed value for every assumed bound. The look follows the figures of Badings' thesis (2025): a
left-to-right pipeline of rounded boxes, circles for states, intervals on the transitions, a muted palette
with one accent colour per role (PALETTE)."""

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: F401

from scm_to_mdp.assumption_curve import RewardModel, Transitions, assumption_curve
from scm_to_mdp.assumption_curve.discovery import kept_sets
from scm_to_mdp.assumption_curve.level import Level, confidence_interval
from scm_to_mdp.envs.sysadmin import SysAdmin

# after the figures of Badings' thesis (Figs 1.3, 5.2, 6.8, 12.7): light blue = given / input, peach = our steps,
# thin black outlines, maroon accent, green check and red cross for outcomes
PALETTE = {"ink": "#111111", "muted": "#7A7A7A", "box": "#C9DCEE", "active": "#F2CDB8", "edge": "#111111", "data": "#1F77B4",
           "certified": "#2E8B57", "conditional": "#D98E2B", "possible": "#B5B5B5", "rejected": "#C0392B",
           "accent": "#9B2D20", "fill": "#C9DCEE", "grid": "#D9D9D9"}  # fmt: skip
STEPS = [
    "logged\ndata",
    "cells and\nintervals",
    "pair\ntest",
    "kept sets,\nlower bound",
    "edge\nlabels",
    "interval\nmodel",
    "value for\nevery k",
]
OUT = Path("outputs/three_way")
GENERIC = ["X1", "X2", "X3", "A"]  # generic names: the animation is not about one domain
HOLD, FPS = 22, 10  # frames per scene, frames per second


def compute():
    env = SysAdmin(3, 0)
    truth = env.ground_truth()
    env.rng = np.random.default_rng(0)
    d = truth.learner_spec.read(env.sample(400, 20, "random"))
    X, T = d.df[d.inputs].to_numpy(), d.df[d.next_vars].to_numpy()
    cards = tuple(d.cards[x] for x in d.inputs)
    data = Transitions(X, cards, T, len(d.state_vars), tuple(d.inputs))
    reward = RewardModel.from_tables(d.reward.R, d.reward.r_next, d.reward.terminal, d.state_cards, d.actions)
    result = assumption_curve(data, reward, discount=0.9, max_bound=3)
    # the interval of two cells that differ in one parent of machine 0 (itself), as the data arrive
    level = Level(list(cards), data.target_cards, 0.05)
    target, x = 0, 0
    log_alpha = level.log_alpha((x,))
    sizes = np.unique(np.geomspace(20, len(X), HOLD).astype(int))
    track = []
    for n in sizes:
        row = []
        for value in (1, 0):
            cell = X[:n, x] == value
            row.append(
                confidence_interval(
                    np.array([(T[:n, target][cell] == 1).sum()]), np.array([cell.sum()]), log_alpha
                )
            )
        track.append((n, row))
    D = len(cards)
    s = result.structures[target]
    kept = {k: kept_sets(s.blocks[k], k, 10**6) for k in range(4)}
    parents = [{d.inputs.index(p) for p in truth.true_parents[v]} for v in d.state_vars]
    points = [(p.role, p.bounds, p.valid, p.mean_lower if p.valid else None) for p in result.points]
    curve = [(k, next((v for r, b, ok, v in points if ok and b == tuple(k if k is not None else None for _ in b)), None))
             for k in (0, 1, 2, 3, None)]  # fmt: skip
    optimum = float(
        np.mean(
            __import__("scm_to_mdp.solving.value_iteration", fromlist=["solve"])
            .solve(env.P[:, truth.actions_of(d)], d.reward, 0.9)
            .V
        )
    )
    return {"d": d, "X": X, "T": T, "track": track, "kept": kept, "D": D, "structure": s, "result": result,
            "parents": parents, "curve": curve, "optimum": optimum, "names": GENERIC[: len(d.inputs)],
            "next": [f"X{i + 1}'" for i in range(len(d.state_vars))]}  # fmt: skip


def pipeline(ax, active: int):
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, name in enumerate(STEPS):
        on = i == active
        box = FancyBboxPatch((i + 0.08, 0.12), 0.84, 0.76, boxstyle="round,pad=0.02,rounding_size=0.12",
                             fc=PALETTE["active"] if on else PALETTE["box"], ec=PALETTE["edge"], lw=1.1 if on else 0.6)  # fmt: skip
        ax.add_patch(box)
        ax.text(
            i + 0.5,
            0.5,
            f"({i + 1}) {name}",
            ha="center",
            va="center",
            fontsize=7.5,
            color=PALETTE["ink"],
            weight="bold" if on else "normal",
        )
        if i < len(STEPS) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (i + 0.93, 0.5),
                    (i + 1.07, 0.5),
                    arrowstyle="-|>",
                    mutation_scale=8,
                    color=PALETTE["edge"],
                    lw=0.8,
                )
            )


def state(ax, xy, text, fc, w=0.13, h=0.11, fontsize=8):
    """A state as in the thesis: a small rounded rectangle with a thin black outline."""
    ax.add_patch(
        FancyBboxPatch(
            (xy[0] - w / 2, xy[1] - h / 2),
            w,
            h,
            boxstyle="round,pad=0.005,rounding_size=0.025",
            fc=fc,
            ec=PALETTE["edge"],
            lw=0.7,
        )
    )
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fontsize)


def caption(ax, text, y=-0.04):
    ax.figure.text(0.5, 0.045, text, ha="center", va="center", fontsize=9, color=PALETTE["ink"], wrap=True)


def scene_data(ax, c, t):
    ax.axis("off")
    names = c["names"] + c["next"]
    rows = 4 + int(8 * t)
    for j, name in enumerate(names):
        ax.text(
            0.1 + 0.13 * j,
            0.93,
            name,
            ha="center",
            fontsize=9,
            weight="bold",
            color=PALETTE["data"] if j < len(c["names"]) else PALETTE["certified"],
        )
    for r in range(rows):
        vals = list(c["X"][r]) + list(c["T"][r])
        for j, v in enumerate(vals):
            ax.text(0.1 + 0.13 * j, 0.85 - 0.065 * r, str(v), ha="center", fontsize=9, color=PALETTE["ink"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.plot([0.555, 0.555], [0.05, 0.97], color=PALETTE["muted"], lw=0.8)
    caption(
        ax,
        f"{len(c['X']):,} logged transitions: state and action at t (blue), state at t+1 (green). Any logger; no graph given.",
    )


def scene_intervals(ax, c, t):
    i = min(int(t * len(c["track"])), len(c["track"]) - 1)
    n, row = c["track"][i]
    for y, (lo, hi), label, colour in (
        (1, row[0], "cell X1 = 1", PALETTE["certified"]),
        (0, row[1], "cell X1 = 0", PALETTE["rejected"]),
    ):
        ax.plot([lo[0], hi[0]], [y, y], color=colour, lw=6, solid_capstyle="butt")
        ax.text(-0.02, y, label, ha="right", va="center", fontsize=9)
        ax.text(
            (lo[0] + hi[0]) / 2,
            y + 0.22,
            f"[{lo[0]:.2f}, {hi[0]:.2f}]",
            ha="center",
            fontsize=8,
            color=colour,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, 1.7)
    ax.set_yticks([])
    ax.set_xlabel("P(X1' = 1) in the cell")
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"after {n:,} transitions", fontsize=9, color=PALETTE["muted"])
    caption(
        ax,
        "A cell = transitions that share some input values. Each cell gets an interval that is valid at every data size at once.",
    )


def scene_pair(ax, c, t):
    _, row = c["track"][-1]
    (lo1, hi1), (lo0, hi0) = row
    ax.plot([lo1[0], hi1[0]], [1, 1], color=PALETTE["certified"], lw=6, solid_capstyle="butt")
    ax.plot([lo0[0], hi0[0]], [0, 0], color=PALETTE["rejected"], lw=6, solid_capstyle="butt")
    if t > 0.3:
        ax.annotate(
            "",
            xy=(lo1[0], 0.5),
            xytext=(hi0[0], 0.5),
            arrowprops=dict(arrowstyle="<->", color=PALETTE["ink"], lw=1),
        )
        ax.text((lo1[0] + hi0[0]) / 2, 0.58, f"separated by {lo1[0] - hi0[0]:.2f}", ha="center", fontsize=9)
    if t > 0.6:
        ax.text(
            0.5,
            -0.45,
            "✗  every parent set WITHOUT X1 is rejected",
            ha="center",
            fontsize=10,
            color=PALETTE["rejected"],
            weight="bold",
            family="DejaVu Sans",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.7, 1.5)
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("P(X1' = 1) in the cell")
    caption(
        ax,
        "The pair test: two cells that differ only in X1 have separated intervals, so X1 must be a parent. No faithfulness, no minimum effect.",
    )


def scene_sets(ax, c, t):
    ax.axis("off")
    D, names = c["D"], c["names"]
    shown = int(t * 4) + 1
    for k in range(min(shown, 4)):
        sets = list(itertools.combinations(range(D), k))
        kept = set(c["kept"][k] or [])
        for j, P in enumerate(sets):
            x = (j + 0.5) / len(sets)
            ok = tuple(P) in kept
            ax.text(
                x,
                0.88 - 0.25 * k,
                "{" + ", ".join(names[z] for z in P) + "}" if P else "{ }",
                ha="center",
                fontsize=9 if k < 2 else 7.5,
                color=PALETTE["certified"] if ok else PALETTE["possible"],
                weight="bold" if ok else "normal",
            )
        ax.text(-0.03, 0.88 - 0.25 * k, f"k = {k}", ha="right", fontsize=9)
    L = c["structure"].lower_bound
    if shown >= 4:
        ax.text(
            0.5,
            0.02,
            f"✓  first size with a surviving set: lower bound L = {L} (the true number of parents is {len(c['parents'][0])})",
            ha="center",
            fontsize=9.5,
            color=PALETTE["certified"],
            weight="bold",
            family="DejaVu Sans",
        )
    caption(
        ax,
        "Parent sets of X1' by size k: grey = rejected by some pair of cells, green = kept. The data refute every k below L.",
    )


def scene_labels(ax, c, t):
    ax.axis("off")
    d, names = c["d"], c["names"]
    n = len(d.state_vars)
    left = {z: (0.2, 0.85 - 0.22 * z) for z in range(len(names))}
    right = {i: (0.8, 0.85 - 0.22 * i) for i in range(n)}
    for z, (x, y) in left.items():
        state(ax, (x, y), names[z], PALETTE["fill"])
    for i, (x, y) in right.items():
        state(ax, (x, y), c["next"][i], PALETTE["active"])
    edges = [(z, i, s.labels[z]) for i, s in enumerate(c["result"].structures) for z in range(len(names))]
    for z, i, label in edges[: int(t * len(edges)) + 1]:
        style = {
            "no assumption": (PALETTE["certified"], "-", 1.6),
            "possible": (PALETTE["possible"], ":", 0.7),
        }.get(label, (PALETTE["conditional"], "--", 1.3))
        ax.add_patch(
            FancyArrowPatch(
                (left[z][0] + 0.067, left[z][1]),
                (right[i][0] - 0.067, right[i][1]),
                arrowstyle="-|>",
                mutation_scale=7,
                color=style[0],
                ls=style[1],
                lw=style[2],
            )
        )
    for j, (text, colour, ls) in enumerate(
        (
            ("certified, no assumption", PALETTE["certified"], "-"),
            ("certified if at most k parents", PALETTE["conditional"], "--"),
            ("possible", PALETTE["possible"], ":"),
        )
    ):
        ax.plot([0.33, 0.39], [0.04 + 0.06 * j] * 2, color=colour, ls=ls, lw=1.5)
        ax.text(0.41, 0.04 + 0.06 * j, text, fontsize=8, va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    caption(
        ax,
        "Every edge gets a label. A certified edge is a true parent with probability at least 1 − δ, for all edges together.",
    )


def scene_model(ax, c, t):
    ax.axis("off")
    pos = {"s": (0.15, 0.5), "a": (0.42, 0.5), "u": (0.8, 0.78), "v": (0.8, 0.22)}
    state(ax, pos["s"], "s", PALETTE["fill"], fontsize=11)
    ax.add_patch(Circle(pos["a"], 0.018, fc=PALETTE["ink"], ec=PALETTE["ink"]))
    ax.text(pos["a"][0], pos["a"][1] - 0.08, "action a", ha="center", fontsize=8)
    ax.add_patch(FancyArrowPatch((0.22, 0.5), (0.40, 0.5), arrowstyle="-", color=PALETTE["edge"], lw=1))
    _, row = c["track"][-1]
    (lo1, hi1), _ = row
    for key, label, interval in (
        ("u", "X1' = 1", (lo1[0], hi1[0])),
        ("v", "X1' = 0", (1 - hi1[0], 1 - lo1[0])),
    ):
        state(ax, pos[key], label, PALETTE["active"], w=0.16)
        ax.add_patch(
            FancyArrowPatch(
                pos["a"],
                (pos[key][0] - 0.085, pos[key][1]),
                arrowstyle="-|>",
                mutation_scale=9,
                color=PALETTE["edge"],
                lw=1,
            )
        )
        if t > 0.3:
            ax.text(
                (pos["a"][0] + pos[key][0]) / 2,
                (pos["a"][1] + pos[key][1]) / 2 + 0.07,
                f"[{interval[0]:.2f}, {interval[1]:.2f}]",
                ha="center",
                fontsize=9,
                color=PALETTE["accent"],
            )
    if t > 0.6:
        ax.text(
            0.5,
            0.02,
            "robust policy: best action against the worst probabilities inside the intervals",
            ha="center",
            fontsize=9.5,
            color=PALETTE["ink"],
            weight="bold",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    caption(
        ax,
        "Each factor's interval = hull over the kept parent sets. The product of the factors is an interval model; planning on it gives a certified value.",
    )


def scene_curve(ax, c, t):
    ks = [k for k, _ in c["curve"]]
    xs = list(range(len(ks)))
    values = [v for _, v in c["curve"]]
    L = max(s.lower_bound for s in c["result"].structures)
    ax.axvspan(-0.5, L - 0.5, color="#F2F2F2", lw=0)
    ax.text(
        (L - 1) / 2,
        c["optimum"] * 0.5,
        "refuted\nby the data",
        ha="center",
        fontsize=8,
        color=PALETTE["muted"],
    )
    shown = [(x, v) for x, v in zip(xs, values, strict=True) if v is not None][: int(t * 4) + 1]
    if shown:
        ax.plot([x for x, _ in shown], [v for _, v in shown], color=PALETTE["data"], marker="o", lw=1.6, ms=5)
        for x, v in shown:
            ax.text(x, v + 0.03 * c["optimum"], f"{v:.1f}", ha="center", fontsize=8, color=PALETTE["accent"])
    ax.grid(axis="y", color=PALETTE["grid"], ls="--", lw=0.6)
    ax.axhline(c["optimum"], color=PALETTE["muted"], lw=0.8, ls=":")
    ax.text(
        len(ks) - 0.6, c["optimum"], "optimum", ha="right", va="bottom", fontsize=8, color=PALETTE["muted"]
    )
    ax.set_xticks(xs)
    ax.set_xticklabels([str(k) if k is not None else "no\nassumption" for k in ks], fontsize=8)
    ax.set_xlim(-0.5, len(ks) - 0.5)
    ax.set_ylim(0, c["optimum"] * 1.12)
    ax.set_xlabel("assumed bound k on the number of parents")
    ax.set_ylabel("guaranteed value")
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    caption(
        ax,
        "One certified value per assumed bound, all on the same event: choose the bound AFTER seeing what each assumption buys.",
    )


SCENES = [scene_data, scene_intervals, scene_pair, scene_sets, scene_labels, scene_model, scene_curve]


def draw(fig, c, scene: int, t: float):
    fig.clear()
    top = fig.add_axes([0.03, 0.86, 0.94, 0.11])
    pipeline(top, scene)
    ax = fig.add_axes([0.16, 0.24, 0.7, 0.54])
    SCENES[scene](ax, c, t)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "axes.grid": False})
    c = compute()
    fig = plt.figure(figsize=(8.6, 4.8), dpi=110)
    frames = [(s, f / (HOLD - 1)) for s in range(len(SCENES)) for f in range(HOLD)] + [
        (len(SCENES) - 1, 1.0)
    ] * HOLD
    anim = animation.FuncAnimation(fig, lambda fr: draw(fig, c, *fr), frames=frames, interval=1000 / FPS)
    anim.save(OUT / "method.gif", writer=animation.PillowWriter(fps=FPS))
    board = plt.figure(figsize=(8.6 * 2, 4.8 * 4), dpi=80)
    for s in range(len(SCENES)):
        sub = board.add_subplot(4, 2, s + 1)
        sub.axis("off")
        draw(fig, c, s, 1.0)
        fig.canvas.draw()
        sub.imshow(np.asarray(fig.canvas.buffer_rgba()))
    board.tight_layout()
    board.savefig(OUT / "method_storyboard.png", dpi=80)
    print("written", OUT / "method.gif", OUT / "method_storyboard.png")


if __name__ == "__main__":
    main()
