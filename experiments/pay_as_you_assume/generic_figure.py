"""The results figure for write-ups that must not name the domains: outputs/pay_as_you_assume/results_generic.pdf.
Top: return of the learned policy (0 = random policy, 1 = optimum; dotted = the logging policy).
Bottom: the value each interval method certifies, on the same kind of scale."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scm_to_mdp.plotting.style import setup

setup()
plt.rcParams.update({"axes.grid": False})
OUT = Path("outputs/pay_as_you_assume")
MAIN = ["SysAdmin 9", "Stock Trading 3x2", "Taxi"]
TITLES = ["Domain A (4 parents)", "Domain B (2 parents)", "Domain C (1 to 5 parents)"]
rows, seen = [], set()
for line in (OUT / "runs.jsonl").read_text().splitlines():
    r = json.loads(line)
    key = (r["domain"], r["transitions"], r["seed"], r["group"])
    if "error" in r or key in seen or r["domain"] not in MAIN:
        continue
    seen.add(key)
    for a in r["arms"]:
        rows.append({"domain": r["domain"], "transitions": r["transitions"], "arm": a["arm"],
                     "return": (a["return"] - r["random return"]) / (r["optimum return"] - r["random return"]),
                     "logger": (r["logger return"] - r["random return"]) / (r["optimum return"] - r["random return"]),
                     "certified": (a["promise"] - r["random"]) / (r["optimum"] - r["random"])})  # fmt: skip
arms = pd.DataFrame(rows)
LINES = [
    ("merged", "ours", "#0072B2", "o", "-"),
    ("merged, logger mode (recommended bounds)", "ours, logger mode", "#56B4E9", "o", "--"),
    ("SL-SPIBB, true logger (observed configurations)", "Simão & Spaan, as printed", "#CC79A7", "P", "-"),
    (
        "SL-SPIBB, true logger, unknown pairs keep the flat estimate",
        "Simão & Spaan, variant",
        "#AA4499",
        "h",
        "--",
    ),
    (
        "per-graph intervals, true graph (oracle)",
        "intervals on the true graph (oracle)",
        "#555555",
        "^",
        "--",
    ),
    (
        "lag-only DYNOTEARS, same data",
        "intervals on a learned graph (lag-only DYNOTEARS)",
        "#E69F00",
        "v",
        "-",
    ),
]
CERTIFYING = {"merged", "per-graph intervals, true graph (oracle)", "lag-only DYNOTEARS, same data"}
fig, axes = plt.subplots(2, 3, figsize=(9.6, 4.6), sharex=True, sharey="row")
handles = []
for label, legend, colour, marker, ls in LINES:
    line = None
    for j, domain in enumerate(MAIN):
        sub = arms[(arms.domain == domain) & (arms.arm == label)]
        for i, column in enumerate(("return", "certified")):
            if column == "certified" and label not in CERTIFYING:
                continue
            g = sub.groupby("transitions")[column]
            x = g.mean().index.to_numpy()
            axes[i, j].fill_between(x, g.quantile(0.1), g.quantile(0.9), color=colour, alpha=0.15, lw=0)
            got, = axes[i, j].plot(x, g.mean(), color=colour, lw=1.3, marker=marker, ms=3.6, mec="white", mew=0.5, ls=ls, label=legend)  # fmt: skip
            line = line or got
    handles.append(line)
for j, domain in enumerate(MAIN):
    axes[0, j].set_title(TITLES[j], pad=4)
    axes[0, j].axhline(arms[arms.domain == domain]["logger"].mean(), color="0.45", lw=0.8, ls=":")
    for i in range(2):
        axes[i, j].set_xscale("log")
        axes[i, j].set_xticks([1e3, 1e4, 1e5])
    axes[1, j].set_xlabel("transitions")
axes[0, 0].set_ylabel("normalised return")
axes[1, 0].set_ylabel("normalised certified value")
axes[0, 0].set_ylim(-0.85, 1.08)
axes[1, 0].set_ylim(-1.6, 1.08)
fig.tight_layout(w_pad=1.0, h_pad=0.9)
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, handlelength=2.6, columnspacing=1.4, borderaxespad=0, fontsize=7)  # fmt: skip
fig.savefig(OUT / "results_generic.pdf", bbox_inches="tight")
fig.savefig(OUT / "results_generic.png", dpi=200, bbox_inches="tight")
print(arms.groupby(["domain", "arm"])["return"].min().round(2).to_string()[:1500])
