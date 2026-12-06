"""The paper figure of the assumption curve: the pipeline (top) and the convex sets behind it (bottom), drawn in
TikZ. The labels are generic (inputs X1, X2, X3, an action A; next-state variables X1', X2'); the numbers are
computed by scm_to_mdp.assumption_curve on a small instance (SysAdmin with 3 machines) only to draw real sets.

    uv run python experiments/three_way/geometry_figure.py     # writes outputs/three_way/method_figure.{tex,pdf,png}

Bottom panels, for the next-state variable m0':
 (a) the consistency polytope of a WRONG candidate parent set {m1}: tables theta = (P(m0'=1 | m1=0), P(m0'=1 | m1=1))
     in the unit square; every observed cell c gives a band lo_c <= w_c . theta <= hi_c (w_c: how c's transitions
     spread over the cells of the candidate). The two cells of {m0} give two bands that do not meet: the linear
     programme is infeasible, the set is rejected. The pair test is this two-band certificate.
 (b) the same for the TRUE parent set, projected on two of its cells: the bands are axis-parallel (each cell of the
     set is itself observed), so the polytope is a box and is never empty on the confidence event.
 (c) planning: the product of two factor intervals is a rectangle in (p_1, p_2); the expected next value is
     bilinear there, so nature's worst case is at a corner.
The style follows the figures of Badings' thesis (rounded boxes, light blue = given, peach = ours, Libertine)."""

import subprocess
from pathlib import Path

import numpy as np

from scm_to_mdp.assumption_curve import RewardModel, Transitions, assumption_curve
from scm_to_mdp.assumption_curve.level import Level, confidence_interval
from scm_to_mdp.envs.sysadmin import SysAdmin

OUT = Path("outputs/three_way")
SIDE = 3.4  # cm: the side of a unit square


def clip(polygon, a, b, c):
    """The part of a convex polygon with a x + b y <= c (Sutherland-Hodgman)."""
    out = []
    for i, p in enumerate(polygon):
        q = polygon[(i + 1) % len(polygon)]
        fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def band(w, lo, hi):
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    return clip(clip(square, w[0], w[1], hi), -w[0], -w[1], -lo)


def path(polygon):
    return " -- ".join(f"({SIDE * x:.3f},{SIDE * y:.3f})" for x, y in polygon) + " -- cycle"


def compute():
    env = SysAdmin(3, 0)
    truth = env.ground_truth()
    env.rng = np.random.default_rng(0)
    d = truth.learner_spec.read(env.sample(400, 20, "random"))
    X, T = d.df[d.inputs].to_numpy(), d.df[d.next_vars].to_numpy()
    cards = tuple(d.cards[x] for x in d.inputs)
    data = Transitions(X, cards, T, len(d.state_vars), tuple(d.inputs))
    level = Level(list(cards), data.target_cards, 0.05)
    hit = T[:, 0] == 1

    def interval(mask, Q):
        lo, hi = confidence_interval(np.array([hit[mask].sum()]), np.array([mask.sum()]), level.log_alpha(Q))
        return float(lo[0]), float(hi[0])

    # (a) candidate {m1}: the cells m0 = 0 and m0 = 1 as bands over theta = (theta_{m1=0}, theta_{m1=1})
    bands = []
    for value in (0, 1):
        mask = X[:, 0] == value
        w = (float((X[mask, 1] == 0).mean()), float((X[mask, 1] == 1).mean()))
        bands.append((w, *interval(mask, (0,)), value))
    own = [interval(X[:, 1] == v, (1,)) for v in (0, 1)]  # the candidate's own cells: axis-parallel bands
    # (b) the true parent set {m0, m2, reboot}: two of its cells (m0 = 0 / 1, with m2 = 1 and reboot = none)
    true_cells = [interval((X[:, 0] == v) & (X[:, 2] == 1) & (X[:, 3] == 0), (0, 2, 3)) for v in (0, 1)]
    # (c) two factor intervals at one state-action, and a bilinear objective from the certified values
    reward = RewardModel.from_tables(d.reward.R, d.reward.r_next, d.reward.terminal, d.state_cards, d.actions)
    result = assumption_curve(data, reward, discount=0.9, max_bound=3, max_plans=1)
    point = result.points[0]
    W = (d.reward.r_next + 0.9 * point.lower).reshape(2, 2, 2)  # next value by (m0', m1', m2')
    row = np.array([[1, 1, 1, 0]])  # all machines up, no reboot
    factors, _ = result._planner.bank.model(point.bounds).at(row)
    (l1, h1), (l2, h2), (l3, h3) = [(float(lo[0, 1]), float(hi[0, 1])) for lo, hi in factors]
    p3 = l3  # nature's choice for the third factor (the value increases with every machine)
    G = W[:, :, 0] * (1 - p3) + W[:, :, 1] * p3  # [m0', m1']

    def g(p1, p2):
        return (
            G[0, 0] * (1 - p1) * (1 - p2)
            + G[0, 1] * (1 - p1) * p2
            + G[1, 0] * p1 * (1 - p2)
            + G[1, 1] * p1 * p2
        )

    return {"bands": bands, "own": own, "true": true_cells, "rect": (l1, h1, l2, h2), "g": g,
            "floors": result.lower_bounds, "kappa": point.bounds, "value": point.mean_lower}  # fmt: skip


def tikz(c) -> str:
    blue, peach, green, red = "given", "ours", "kept", "rejected"
    steps = [("Logged\\\\transitions", blue), ("Cells and\\\\intervals", peach), ("Reject\\\\parent sets", peach),
             ("Kept sets, lower\\\\bound $L_i$, labels", peach), ("Interval\\\\model", peach), ("Robust policy,\\\\value $V_\\kappa$", peach)]  # fmt: skip
    edges = [
        "time-uniform,\\\\level $\\alpha(Q)$",
        "pair test /\\\\linear programme",
        "for every $k$",
        "hull over\\\\kept sets",
        "robust value\\\\iteration",
    ]
    t = [r"\documentclass[border=4pt]{standalone}", r"\usepackage[T1]{fontenc}", r"\usepackage{libertine}", r"\usepackage[libertine]{newtxmath}",
         r"\usepackage{tikz}", r"\usetikzlibrary{arrows.meta,positioning,patterns,calc}",
         r"\definecolor{given}{HTML}{C9DCEE}\definecolor{ours}{HTML}{F2CDB8}\definecolor{kept}{HTML}{2E8B57}\definecolor{rejected}{HTML}{C0392B}"
         r"\definecolor{accent}{HTML}{9B2D20}\definecolor{band0}{HTML}{C0392B}\definecolor{band1}{HTML}{1F77B4}",
         r"\begin{document}", r"\begin{tikzpicture}[font=\small, stage/.style={draw, rounded corners=3pt, line width=0.5pt, align=center, minimum height=1.05cm, minimum width=2.25cm, inner sep=3pt},"
         r" flow/.style={-{Stealth[length=5pt]}, line width=0.5pt}, lab/.style={font=\scriptsize, align=center, text=black!70}]"]  # fmt: skip
    for i, (text, colour) in enumerate(steps):
        t.append(rf"\node[stage, fill={colour}] (s{i}) at ({i * 4.3:.2f},0) {{\textbf{{({i + 1})}} {text}}};")
    for i, text in enumerate(edges):
        t.append(rf"\draw[flow] (s{i}) -- node[lab, above=1pt, font=\scriptsize] {{{text}}} (s{i + 1});")
    t.append(r"\node[lab, below=2pt of s0] {any logger, no graph};")
    t.append(r"\node[lab, below=2pt of s5] {valid if $|\mathrm{Pa}_i|\le k_i$ for all $i$};")
    t.append(
        r"\draw[line width=0.4pt] ($(s1.south west)+(0,-0.55)$) -- node[lab, below=3pt] {all on one event of probability $\ge 1-\delta$, at every number of transitions} ($(s5.south east)+(0,-0.55)$);"
    )
    t.append(
        r"\draw[line width=0.4pt] ($(s1.south west)+(0,-0.45)$) -- ($(s1.south west)+(0,-0.55)$) ($(s5.south east)+(0,-0.45)$) -- ($(s5.south east)+(0,-0.55)$);"
    )

    def frame(x0, title, xlabel, ylabel):
        t.append(rf"\begin{{scope}}[shift={{({x0},-6.7)}}]")
        t.append(rf"\node[anchor=south, align=center] at ({SIDE / 2},{SIDE + 0.15}) {{{title}}};")
        t.append(rf"\draw[line width=0.5pt] (0,0) rectangle ({SIDE},{SIDE});")
        for v in (0, 0.5, 1):
            t.append(
                rf"\node[lab, below] at ({SIDE * v},0) {{{v:g}}}; \node[lab, left] at (0,{SIDE * v}) {{{v:g}}};"
            )
        t.append(
            rf"\node[lab, below=10pt] at ({SIDE / 2},0) {{{xlabel}}}; \node[lab, rotate=90] at (-0.85,{SIDE / 2}) {{{ylabel}}};"
        )

    # (a) a wrong candidate: two bands that do not meet
    frame(
        1.8,
        r"\textbf{(a)} candidate $\{X_2\}$: \textcolor{rejected}{rejected}",
        r"$\theta_0=P(X_1'{=}1\mid X_2{=}0)$",
        r"$\theta_1=P(X_1'{=}1\mid X_2{=}1)$",
    )
    for (w, lo, hi, value), colour in zip(c["bands"], ("band0", "band1"), strict=True):
        poly = band(w, lo, hi)
        t.append(rf"\fill[{colour}, opacity=0.45] {path(poly)};")
        cx, cy = np.mean([p[0] for p in poly]), np.mean([p[1] for p in poly])
        t.append(
            rf"\node[lab, text={colour}!80!black, fill=white, fill opacity=0.75, text opacity=1, inner sep=1pt] at ({SIDE * cx:.2f},{SIDE * cy:.2f}) {{cell $X_1{{=}}{value}$: $[{lo:.2f},{hi:.2f}]$}};"
        )
    t.append(
        rf"\node[lab, text=rejected, align=center] at ({SIDE / 2},-1.35) {{no table $\theta$ fits both cells:\\the programme is infeasible}};"
    )
    t.append(r"\end{scope}")
    # (b) the true set: a box
    frame(
        9.1,
        r"\textbf{(b)} true parents $\{X_1,X_3,A\}$: \textcolor{kept}{kept}",
        r"$\theta$ of the cell $X_1{=}0$",
        r"$\theta$ of the cell $X_1{=}1$",
    )
    (lo0, hi0), (lo1, hi1) = c["true"]
    t.append(rf"\fill[band0, opacity=0.25] ({SIDE * lo0:.3f},0) rectangle ({SIDE * hi0:.3f},{SIDE});")
    t.append(rf"\fill[band1, opacity=0.25] (0,{SIDE * lo1:.3f}) rectangle ({SIDE},{SIDE * hi1:.3f});")
    t.append(
        rf"\draw[kept, line width=0.9pt, fill=kept, fill opacity=0.45] ({SIDE * lo0:.3f},{SIDE * lo1:.3f}) rectangle ({SIDE * hi0:.3f},{SIDE * hi1:.3f});"
    )
    t.append(
        rf"\node[lab, text=kept, align=center] at ({SIDE / 2},-1.35) {{each cell is its own band: a box,\\never empty on the event}};"
    )
    t.append(r"\end{scope}")
    # (c) the product of two factor intervals and the bilinear objective
    l1, h1, l2, h2 = c["rect"]
    frame(
        16.4,
        r"\textbf{(c)} planning: nature's worst case",
        r"$p_1=P(X_1'{=}1\mid s,a)$",
        r"$p_2=P(X_2'{=}1\mid s,a)$",
    )
    g = c["g"]
    corners = [(l1, l2), (h1, l2), (h1, h2), (l1, h2)]
    values = [g(*p) for p in corners]
    lo_v, hi_v = min(g(0, 0), g(1, 1), g(0, 1), g(1, 0)), max(g(0, 0), g(1, 1), g(0, 1), g(1, 0))
    for level in np.linspace(lo_v, hi_v, 9)[1:-1]:
        pts = []
        for p1 in np.linspace(0, 1, 60):
            a0 = g(p1, 0)
            slope = g(p1, 1) - a0
            if abs(slope) > 1e-9 and 0 <= (level - a0) / slope <= 1:
                pts.append((p1, (level - a0) / slope))
        if len(pts) > 1:
            t.append(
                r"\draw[black!30, line width=0.3pt] "
                + " -- ".join(f"({SIDE * x:.3f},{SIDE * y:.3f})" for x, y in pts)
                + ";"
            )
    t.append(
        rf"\draw[accent, line width=0.9pt, fill=ours, fill opacity=0.7] ({SIDE * l1:.3f},{SIDE * l2:.3f}) rectangle ({SIDE * h1:.3f},{SIDE * h2:.3f});"
    )
    worst = corners[int(np.argmin(values))]
    t.append(rf"\fill[accent] ({SIDE * worst[0]:.3f},{SIDE * worst[1]:.3f}) circle (2pt);")
    t.append(
        rf"\node[lab, text=accent, anchor=north east] at ({SIDE * worst[0]:.3f},{SIDE * worst[1]:.3f}) {{worst case\\(a corner)}};"
    )
    t.append(rf"\node[lab, anchor=south west] at (0.05,0.05) {{level curves of $\mathbb{{E}}[W(s')]$}};")
    t.append(
        rf"\node[lab, align=center] at ({SIDE / 2},-1.35) {{product of two factor intervals:\\the expected value is bilinear}};"
    )
    t.append(r"\end{scope}")
    t += [r"\end{tikzpicture}", r"\end{document}"]
    return "\n".join(t)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = compute()
    (OUT / "method_figure.tex").write_text(tikz(c))
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "method_figure.tex"],
        cwd=OUT,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["pdftocairo", "-png", "-r", "170", "-singlefile", "method_figure.pdf", "method_figure"],
        cwd=OUT,
        check=True,
    )
    for extra in ("method_figure.aux", "method_figure.log"):
        (OUT / extra).unlink(missing_ok=True)
    print(
        "bands (a):",
        [(tuple(round(x, 2) for x in w), round(lo, 2), round(hi, 2)) for w, lo, hi, _ in c["bands"]],
    )
    print(
        "box (b):",
        [tuple(round(x, 2) for x in iv) for iv in c["true"]],
        "rectangle (c):",
        tuple(round(x, 2) for x in c["rect"]),
    )


if __name__ == "__main__":
    main()
