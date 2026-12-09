"""A stress test for "no upper bound on the number of parents": the hardness example of Guo & Brunskill
(2017, Sec. 4), made concrete. Five binary features; feature i depends on itself, on every earlier feature
and on feature 5 (a toggle), so the numbers of parents are 2, 3, 4, 5 and 5. Feature i can switch on only
when every earlier feature is on; it does so often when the toggle is on and rarely when it is off; the
toggle itself can switch on only when the four others are on. So the contexts that reveal the toggle's
effect are rare, and a method that is given a small in-degree cannot be right. One action variable with two
values has no effect. Discovery only (no planning): the certified lower bounds, the recommended bounds, and
whether any certified bound is above the truth. Prints one JSON line per (transitions, seed)."""

import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scm_to_mdp.discovery import certified_parents

N_FEATURES, HORIZON, DELTA = 5, 50, 0.05
TRUE = [2, 3, 4, 5, 5]
ON = {0: 0.15, 1: 0.8}  # chance of switching on, by the toggle
OFF = {0: 0.10, 1: 0.02}  # chance of switching off, by the toggle


def step(state: np.ndarray, rng) -> np.ndarray:
    toggle, new = int(state[4]), state.copy()
    for i in range(N_FEATURES):
        ready = bool(state[:i].all())  # every earlier feature is on
        if i == 4:
            p_on = 0.5 if ready else 0.0
            p = (1 - 0.05) if state[4] else p_on
        else:
            p = (1 - OFF[toggle]) if state[i] else (ON[toggle] if ready else 0.0)
        new[i] = rng.random() < p
    return new


def sample(n: int, seed: int) -> SimpleNamespace:
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n:
        state = np.zeros(N_FEATURES, np.int64)
        for _ in range(HORIZON):
            action = int(rng.integers(0, 2))
            nxt = step(state, rng)
            rows.append([*state, action, *nxt])
            state = nxt
    names = [f"f{i + 1}" for i in range(N_FEATURES)]
    nxt_names = [f"{v}_next" for v in names]
    df = pd.DataFrame(rows[:n], columns=[*names, "a", *nxt_names])
    cards = dict.fromkeys([*names, "a", *nxt_names], 2)
    return SimpleNamespace(df=df, inputs=[*names, "a"], next_vars=nxt_names, state_vars=names, cards=cards)


if __name__ == "__main__":
    n, seed = int(float(sys.argv[1])), int(sys.argv[2])
    data = sample(n, seed)
    t0 = time.perf_counter()
    structure = certified_parents.fit(data, DELTA)
    kappa, info, floors = structure.default, structure.info, structure.floors
    parents = [{f"f{j + 1}" for j in range(i + 1)} | {"f5"} for i in range(N_FEATURES)]
    print(json.dumps({
        "transitions": n, "seed": seed, "true": TRUE, "floors": list(floors), "recommended": list(kappa),
        "pair": [x["pair"] for x in info], "pooled": [x["pooled"] for x in info],
        "above the truth": int(sum(f is not None and f > t for f, t in zip(floors, TRUE, strict=True))),
        "recommended set contains the parents": [None if "set" not in x else p <= set(x["set"]) for x, p in zip(info, parents, strict=True)],
        "share of rows with the toggle on": float(data.df["f5"].mean()), "seconds": time.perf_counter() - t0}))  # fmt: skip
