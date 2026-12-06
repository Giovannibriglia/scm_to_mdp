"""A paper figure for the causal discovery + parameter learning part of the assumption curve (no planning),
in TikZ. The labels are generic (inputs X1, X2, X3 and an action A; next-state variable X1'); the numbers are
computed on a small instance (SysAdmin with 3 machines) only to draw real intervals.

    uv run python experiments/three_way/discovery_figure.py   # outputs/three_way/discovery_figure.{tex,pdf,png}

Six panels, left to right and top to bottom: (1) logged transitions; (2) cells and their time-uniform intervals;
(3) the test: a candidate parent set is rejected when no table fits the cells' intervals (two bands that do not
meet); (4) the parent sets by size k, kept or rejected, and the lower bound L; (5) the output graph with a label
per edge; (6) the learned parameters: an interval per cell of the kept parent set, with the true value."""

import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from geometry_figure import band, path  # noqa: E402

from scm_to_mdp.assumption_curve import Transitions, learn_structure  # noqa: E402
from scm_to_mdp.assumption_curve.discovery import kept_sets  # noqa: E402
from scm_to_mdp.assumption_curve.level import confidence_interval  # noqa: E402
from scm_to_mdp.envs.sysadmin import SysAdmin  # noqa: E402

OUT = Path("outputs/three_way")
SIDE = 3.4
TEX = {
    "m0": "X_1",
    "m1": "X_2",
    "m2": "X_3",
    "reboot": "A",
}  # generic names: the figure is not about one domain


def compute():
    env = SysAdmin(3, 0)
    truth = env.ground_truth()
    env.rng = np.random.default_rng(0)
    d = truth.learner_spec.read(env.sample(400, 20, "random"))
    X, T = d.df[d.inputs].to_numpy(), d.df[d.next_vars].to_numpy()
    cards = tuple(d.cards[x] for x in d.inputs)
    data = Transitions(X, cards, T, len(d.state_vars), tuple(d.inputs))
    structures, level, _ = learn_structure(data, 3)
    hit = T[:, 0] == 1

    def interval(mask, Q):
        lo, hi = confidence_interval(np.array([hit[mask].sum()]), np.array([mask.sum()]), level.log_alpha(Q))
        return float(lo[0]), float(hi[0]), int(mask.sum())

    cells = [(v, *interval(X[:, 0] == v, (0,))) for v in (1, 0)]
    bands = []
    for value in (0, 1):
        mask = X[:, 0] == value
        w = (float((X[mask, 1] == 0).mean()), float((X[mask, 1] == 1).mean()))
        bands.append((w, *interval(mask, (0,))[:2], value))
    s = structures[0]
    D = len(cards)
    kept = {k: set(kept_sets(s.blocks[k], k, 10**6) or []) for k in range(4)}
    # parameters: the cells of the kept set {m0, m2, reboot} with their intervals and the true probability
    P = sorted(next(iter(kept[3])))
    S, K = len(d.B), len(d.actions)
    true = env.next_distributions(np.repeat(d.B, K, axis=0), np.tile(truth.actions_of(d), S))[:, 0, 1]
    grid = np.column_stack([np.repeat(d.B, K, axis=0), np.tile(d.actions, (S, 1))])
    rows = []
    for values in itertools.product(*(range(cards[z]) for z in P)):
        mask = np.all(X[:, P] == values, axis=1)
        at = np.all(grid[:, P] == values, axis=1)
        rows.append((values, *interval(mask, tuple(P)), float(true[at].mean()), float(np.ptp(true[at]))))
    return {"X": X, "T": T, "names": list(d.inputs), "state": list(d.state_vars), "cells": cells, "bands": bands, "kept": kept,
            "D": D, "L": s.lower_bound, "structures": structures, "P": P, "rows": rows, "n": len(X)}  # fmt: skip


def tikz(c) -> str:
    names = [TEX[x] for x in c["names"]]
    t = [r"\documentclass[border=4pt]{standalone}", r"\usepackage[T1]{fontenc}", r"\usepackage{libertine}", r"\usepackage[libertine]{newtxmath}",
         r"\usepackage{tikz}", r"\usetikzlibrary{arrows.meta,positioning,calc}",
         r"\definecolor{given}{HTML}{C9DCEE}\definecolor{ours}{HTML}{F2CDB8}\definecolor{kept}{HTML}{2E8B57}\definecolor{rejected}{HTML}{C0392B}"
         r"\definecolor{accent}{HTML}{9B2D20}\definecolor{band0}{HTML}{C0392B}\definecolor{band1}{HTML}{1F77B4}\definecolor{cond}{HTML}{D98E2B}",
         r"\begin{document}", r"\begin{tikzpicture}[font=\small, lab/.style={font=\scriptsize, align=center, text=black!75},"
         r" panel/.style={draw, rounded corners=4pt, line width=0.5pt, minimum width=6.1cm, minimum height=5.3cm},"
         r" head/.style={draw, rounded corners=3pt, line width=0.5pt, fill=#1, font=\small\bfseries, inner sep=3pt},"
         r" flow/.style={-{Stealth[length=6pt]}, line width=0.7pt}, st/.style={draw, rounded corners=2pt, line width=0.4pt, minimum width=0.85cm, minimum height=0.5cm, font=\scriptsize}]"]  # fmt: skip
    W, H = 6.9, 6.2
    titles = ["Logged transitions", "Cells and intervals", "Test of a candidate parent set", "Parent sets kept, lower bound",
              "Output: a label per edge", "Output: an interval per parameter"]  # fmt: skip
    for i, title in enumerate(titles):
        x, y = (i % 3) * W, -(i // 3) * H
        t.append(rf"\node[panel] (p{i}) at ({x},{y}) {{}};")
        t.append(
            rf"\node[head={'given' if i == 0 else 'ours'}, anchor=west] at ($(p{i}.north west)+(0.2,0)$) {{({i + 1}) {title}}};"
        )
    for a, b in ((0, 1), (1, 2), (3, 4), (4, 5)):
        t.append(rf"\draw[flow] (p{a}.east) -- (p{b}.west);")
    t.append(r"\draw[flow, rounded corners=6pt] (p2.south) -- ++(0,-0.38) -| (p3.north);")

    def scope(i, dx=0.0, dy=0.0):
        x, y = (i % 3) * W, -(i // 3) * H
        t.append(rf"\begin{{scope}}[shift={{({x - 3.05 + dx:.2f},{y - 2.65 + dy:.2f})}}]")

    # (1) data
    scope(0)
    cols = names + [r"X_1'", r"X_2'", r"X_3'"]
    for j, name in enumerate(cols):
        colour = "band1" if j < len(names) else "kept"
        t.append(
            rf"\node[text={colour}!80!black] at ({0.55 + 0.78 * j:.2f},4.25) {{$\boldsymbol{{{name}}}$}};"
        )
    for r in range(8):
        for j, v in enumerate(list(c["X"][r]) + list(c["T"][r])):
            t.append(rf"\node[lab] at ({0.55 + 0.78 * j:.2f},{3.8 - 0.4 * r:.2f}) {{{v}}};")
    t.append(r"\draw[black!40, line width=0.4pt] (3.28,0.85) -- (3.28,4.45);")
    count = f"{c['n']:,}".replace(",", "{,}")
    t.append(rf"\node[lab] at (3.05,0.45) {{$n={count}$ transitions, any logger; no graph given}};")
    t.append(
        r"\node[lab] at (1.7,4.75) {state and action at $t$}; \node[lab] at (4.5,4.75) {state at $t{+}1$};"
    )
    t.append(r"\end{scope}")
    # (2) intervals
    scope(1, 0.9, 0.3)
    t.append(r"\draw[line width=0.5pt] (0,0.6) -- (4.4,0.6);")
    for v in (0, 0.5, 1):
        t.append(rf"\draw (4.4*{v},0.6) -- ++(0,-0.08) node[lab, below] {{{v:g}}};")
    t.append(r"\node[lab] at (2.2,-0.05) {$P(X_1'{=}1)$ in the cell};")
    for (value, lo, hi, n), y, colour in zip(c["cells"], (2.45, 1.15), ("band1", "band0"), strict=True):
        t.append(rf"\draw[{colour}, line width=5pt] ({4.4 * lo:.3f},{y}) -- ({4.4 * hi:.3f},{y});")
        t.append(
            rf"\node[lab, text={colour}!80!black] at ({4.4 * (lo + hi) / 2:.3f},{y + 0.38}) {{$[{lo:.2f},{hi:.2f}]$}};"
        )
        visits = f"{n:,}".replace(",", "{,}")
        t.append(
            rf"\node[lab, anchor=west] at (-0.75,{y + 0.8}) {{cell $X_1{{=}}{value}$ (${visits}$ visits)}};"
        )
    t.append(
        r"\node[lab, align=center] at (2.2,4.0) {a cell = transitions sharing some input values;\\its interval holds at every $n$ (level $\alpha(Q)$)};"
    )
    t.append(r"\end{scope}")
    # (3) the test
    scope(2, 1.55, 1.45)
    t.append(rf"\draw[line width=0.5pt] (0,0) rectangle ({SIDE},{SIDE});")
    for v in (0, 1):
        t.append(rf"\node[lab, below] at ({SIDE * v},0) {{{v}}}; \node[lab, left] at (0,{SIDE * v}) {{{v}}};")
    t.append(
        rf"\node[lab, below=2pt] at ({SIDE / 2},0) {{$\theta_0=P(X_1'{{=}}1\mid X_2{{=}}0)$}}; \node[lab, rotate=90] at (-0.35,{SIDE / 2}) {{$\theta_1=P(X_1'{{=}}1\mid X_2{{=}}1)$}};"
    )
    for (w, lo, hi, value), colour in zip(c["bands"], ("band0", "band1"), strict=True):
        poly = band(w, lo, hi)
        t.append(rf"\fill[{colour}, opacity=0.45] {path(poly)};")
        cx, cy = np.mean([p[0] for p in poly]), np.mean([p[1] for p in poly])
        t.append(
            rf"\node[lab, text={colour}!80!black, fill=white, fill opacity=0.8, text opacity=1, inner sep=1pt] at ({SIDE * cx:.2f},{SIDE * cy:.2f}) {{cell $X_1{{=}}{value}$}};"
        )
    t.append(
        rf"\node[lab, text=rejected, align=center] at ({SIDE / 2},-0.95) {{candidate $\{{X_2\}}$: no table $\theta$ fits\\both cells $\Rightarrow$ \textbf{{rejected}}}};"
    )
    t.append(r"\end{scope}")
    # (4) lattice
    scope(3)
    for k in range(4):
        sets = list(itertools.combinations(range(c["D"]), k))
        y = 4.3 - 0.95 * k
        t.append(rf"\node[lab, anchor=west] at (0.0,{y}) {{$k={k}$}};")
        for j, P in enumerate(sets):
            x = 0.85 + (j + 0.5) * 5.2 / len(sets)
            text = r"\{" + ",".join(names[z] for z in P) + r"\}" if P else r"\emptyset"
            if tuple(P) in c["kept"][k]:
                t.append(
                    rf"\node[font=\scriptsize, text=kept, draw=kept, rounded corners=2pt, inner sep=2pt, line width=0.6pt] at ({x:.2f},{y}) {{$\boldsymbol{{{text}}}$}};"
                )
            else:
                size = r"\tiny" if k >= 2 else r"\scriptsize"
                t.append(rf"\node[font={size}, text=black!35] at ({x:.2f},{y}) {{$\displaystyle {text}$}};")
    t.append(
        rf"\node[lab, align=center] at (3.05,0.55) {{grey: rejected by some pair of cells; \textcolor{{kept}}{{green: kept}}.\\[1pt] Every $k<{c['L']}$ is refuted: \textbf{{lower bound}} $L={c['L']}$}};"
    )
    t.append(r"\end{scope}")
    # (5) labelled graph
    scope(4)
    for z, name in enumerate(names):
        t.append(rf"\node[st, fill=given] (in{z}) at (1.2,{4.6 - 0.9 * z:.2f}) {{${name}$}};")
    for i in range(len(c["state"])):
        t.append(rf"\node[st, fill=ours] (out{i}) at (4.9,{4.6 - 0.9 * i - 0.45:.2f}) {{$X_{i + 1}'$}};")
    for i, s in enumerate(c["structures"]):
        for z in range(len(names)):
            label = s.labels[z]
            style = {
                "no assumption": "kept, line width=0.9pt",
                "possible": "black!25, line width=0.3pt, densely dotted",
            }.get(label, "cond, line width=0.8pt, dashed")
            t.append(rf"\draw[-{{Stealth[length=4pt]}}, {style}] (in{z}.east) -- (out{i}.west);")
    t.append(
        r"\draw[kept, line width=0.9pt] (0.5,1.0) -- ++(0.5,0) node[lab, right, text=black!75] {certified, no assumption};"
    )
    t.append(
        r"\draw[cond, line width=0.8pt, dashed] (0.5,0.67) -- ++(0.5,0) node[lab, right, text=black!75] {certified if at most $k$ parents};"
    )
    t.append(
        r"\draw[black!35, line width=0.4pt, densely dotted] (0.5,0.34) -- ++(0.5,0) node[lab, right, text=black!75] {possible (not excluded)};"
    )
    t.append(r"\end{scope}")
    # (6) parameters
    scope(5, 0.0, 0.0)
    P = c["P"]
    head = ",".join(names[z] for z in P)
    t.append(
        rf"\node[lab, anchor=west] at (0.15,4.75) {{cell $({head})$}}; \node[lab] at (4.15,4.75) {{interval of $P(X_1'{{=}}1)$ and \textcolor{{accent}}{{truth}}}};"
    )
    shown = [r for r in c["rows"] if r[3] > 0][:9]
    for j, (values, lo, hi, n, true, spread) in enumerate(shown):
        y = 4.3 - 0.45 * j
        t.append(rf"\node[lab, anchor=west] at (0.35,{y:.2f}) {{$({','.join(map(str, values))})$}};")
        x0, x1 = 2.2, 5.9
        t.append(rf"\draw[black!25, line width=0.3pt] ({x0},{y:.2f}) -- ({x1},{y:.2f});")
        t.append(
            rf"\draw[band1, line width=3.5pt] ({x0 + (x1 - x0) * lo:.3f},{y:.2f}) -- ({x0 + (x1 - x0) * hi:.3f},{y:.2f});"
        )
        t.append(rf"\fill[accent] ({x0 + (x1 - x0) * true:.3f},{y:.2f}) circle (1.3pt);")
    t.append(r"\node[lab] at (2.2,0.22) {0}; \node[lab] at (5.9,0.22) {1};")
    t.append(r"\node[lab, align=center] at (3.05,-0.02) {};")
    t.append(r"\end{scope}")
    t.append(
        rf"\node[lab, align=center] at ({W},{-H - 3.25}) {{Everything in (2)--(6) holds together with probability at least $1-\delta$, at every number of transitions; "
        r"no faithfulness, no minimum effect, no bound on the number of parents.};"
    )
    t += [r"\end{tikzpicture}", r"\end{document}"]
    return "\n".join(t)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = compute()
    (OUT / "discovery_figure.tex").write_text(tikz(c))
    run = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "discovery_figure.tex"],
        cwd=OUT,
        capture_output=True,
        text=True,
    )
    if run.returncode:
        print(
            "\n".join(
                line for line in run.stdout.splitlines() if line.startswith("!") or line.startswith("l.")
            )[:1500]
        )
        raise SystemExit(1)
    subprocess.run(
        ["pdftocairo", "-png", "-r", "150", "-singlefile", "discovery_figure.pdf", "discovery_figure"],
        cwd=OUT,
        check=True,
    )
    for extra in ("discovery_figure.aux", "discovery_figure.log"):
        (OUT / extra).unlink(missing_ok=True)
    print("written; kept set", c["P"], "L", c["L"], "rows", len(c["rows"]))


if __name__ == "__main__":
    main()
