# ruff: noqa: E501, B023
"""The tables of two_comparisons.py: what rejecting sets gains, and the pair rule against Ost & Takahashi.

    python experiments/pay_as_you_assume/two_comparisons_tables.py [first seeds = all]

Values are normalised per run (0 = uniform random policy, 1 = optimum), averaged over the seeds of a domain,
then over domains, so every domain counts the same. The constant C of their two-step estimator is the one that
returns the exact parent set most often in hindsight, per sample size: a choice in its favour.
"""

import json
import sys
from collections import defaultdict

import numpy as np
from two_comparisons import GRID, OUT, SIZES

MAIN = ("SysAdmin 9", "Stock Trading 3x2", "Taxi")


def by_domain(rows, f) -> float:
    """Mean over domains of the mean over runs of f(run); runs where f is None are left out."""
    groups = defaultdict(list)
    for r in rows:
        x = f(r)
        if x is not None:
            groups[r["domain"]].append(x)
    return float(np.mean([np.mean(v) for v in groups.values()])) if groups else float("nan")


def arm(r, bounds, name):
    return next((a for a in r["arms"] if a["bounds"] == bounds and a["arm"] == name and "promise" in a), None)


def scaled(r, a):
    return None if a is None else (a["promise"] - r["random"]) / (r["optimum"] - r["random"])


def hulls(rows) -> None:
    arms = (("true", "ours"), ("true", "none rejected"), ("true", "none rejected, all budget"), ("no bound", "ours"),
            ("default", "ours"), ("default", "none rejected"), ("default", "none rejected, all budget"))  # fmt: skip
    for title, f in (("certified value", scaled), ("mean width", lambda r, a: a and a["width"])):
        print(f"\n{title}: bounds | arm | " + " ".join(f"{n:>8,}" for n in SIZES))
        for b, name in arms:
            line = [
                by_domain([r for r in rows if r["transitions"] == n], lambda r: f(r, arm(r, b, name)))
                for n in SIZES
            ]
            print(f"{b:9s} {name:27s}" + " ".join(f"{x:8.2f}" for x in line))
    print(
        "\nper domain, 10,000 and 100,000 transitions, true bounds: ours | none | none, all budget | no bound"
    )
    for d in dict.fromkeys(r["domain"] for r in rows):
        out = []
        for n in (10_000, 100_000):
            some = [r for r in rows if r["domain"] == d and r["transitions"] == n]
            out.append(
                " ".join(f"{by_domain(some, lambda r: scaled(r, arm(r, b, a))):6.2f}" for b, a in arms[:4])
            )
        print(f"{d:27s}", " || ".join(out))
    for b in ("true", "default"):
        pairs = [
            (arm(r, b, "ours"), arm(r, b, "none rejected, all budget"), arm(r, b, "none rejected"), r)
            for r in rows
        ]
        pairs = [(scaled(r, x), scaled(r, y), scaled(r, z)) for x, y, z, r in pairs if x and y and z]
        more = [x - max(y, z) for x, y, z in pairs]
        print(f"{b}: runs {len(pairs)}; ours higher (by > 0.01) in {sum(m > 0.01 for m in more)}, lower in {sum(m < -0.01 for m in more)}")  # fmt: skip
    for b, name in arms:
        got = [a for r in rows if (a := arm(r, b, name))]
        true = [a for a in got if a["assumption holds"]]
        print(f"{b:9s} {name:27s} assumption true {len(true)}/{len(got)}; of these, some interval misses the truth "
              f"{sum(not a['truth inside'] for a in true)}, certified value not a lower bound {sum(not a['held'] for a in true)}")  # fmt: skip
    print("true bounds refuted (an error of the tests):", sum(bool(a.get("refuted")) for r in rows for a in r["arms"] if a["bounds"] == "true"))  # fmt: skip
    kept = lambda r: np.mean([x[0] / x[1] for x in r["kept and all sets at the true bound"] if x])  # noqa: E731
    print("share of the sets of the true size that are kept:", *(f"{by_domain([r for r in rows if r['transitions'] == n], kept):.2f}" for n in SIZES))  # fmt: skip


def parents(rows) -> None:
    def share(f):  # of the parents of all variables of a run
        return lambda r: sum(f(v) for v in r["variables"]) / sum(len(v["parents"]) for v in r["variables"])

    def exact(f):
        return lambda r: np.mean([set(f(v) or ()) == set(v["parents"]) for v in r["variables"]])

    found = lambda key: share(lambda v: len(set(v[key]) & set(v["parents"])))  # noqa: E731
    best = {}
    for n in SIZES:
        some = [r for r in rows if r["transitions"] == n]
        best[n] = max(GRID, key=lambda C: by_domain(some, exact(lambda v: v["fsc"][str(C)])))
    lines = {
        "certified parents, pair rule": lambda n: found("pair certified"),
        "certified parents, Ost-Takahashi": lambda n: found("pcp"),
        "lower bound / in-degree, pair rule": lambda n: share(lambda v: v["pair lower"] if v["pair lower"] is not None else v["K"] + 1),
        "lower bound / in-degree, both rules": lambda n: share(lambda v: v["lower"] if v["lower"] is not None else v["K"] + 1),
        "lower bound / in-degree, Ost-Takahashi": lambda n: share(lambda v: len(v["pcp"])),
        "exact parent set, our default": lambda n: exact(lambda v: v["default set"]),
        "exact parent set, theirs, two steps": lambda n: exact(lambda v: v["fsc"][str(best[n])]),
        "no parent missed, our default": lambda n: lambda r: np.mean([set(v["parents"]) <= set(v["default set"] or range(99)) for v in r["variables"]]),
        "no parent missed, theirs, two steps": lambda n: lambda r: np.mean([set(v["parents"]) <= set(v["fsc"][str(best[n])]) for v in r["variables"]]),
        "no parent missed, their proposal": lambda n: lambda r: np.mean([set(v["parents"]) <= set(v["proposal"]) for v in r["variables"]]),
    }  # fmt: skip
    for name, group in (("all", rows), ("paper's three", [r for r in rows if r["domain"] in MAIN])):
        print(f"\n{name}: " + " ".join(f"{n:>8,}" for n in SIZES))
        for label, f in lines.items():
            print(f"{label:40s}" + " ".join(f"{by_domain([r for r in group if r['transitions'] == n], f(n)):8.2f}" for n in SIZES))  # fmt: skip
    print("C chosen in hindsight:", best)
    for key in ("pair certified", "pcp"):
        wrong = sum(bool(set(v[key]) - set(v["parents"])) for r in rows for v in r["variables"])
        print(
            key, "variables with a non-parent certified:", wrong, "of", sum(len(r["variables"]) for r in rows)
        )
    above = sum((v["K"] + 1 if v["pair lower"] is None else v["pair lower"]) > len(v["parents"]) for r in rows for v in r["variables"])  # fmt: skip
    print("pair lower bound above the in-degree:", above)


if __name__ == "__main__":
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    failed = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    for r in rows:
        for v in r["variables"]:
            v["K"] = r["K"]
    if len(sys.argv) > 1:
        rows = [r for r in rows if r["seed"] < int(sys.argv[1])]
    print(len(rows), "runs;", len(failed), "failed:", {(r["domain"], r["transitions"]) for r in failed})
    hulls(rows)
    parents(rows)
