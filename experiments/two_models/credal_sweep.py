"""Certified bounds on the change of value between two learned networks (notebook
two_models_2_model_checking.ipynb, Section 6): rings of 2 to 7 machines, three amounts of new
data, 5 seeds. Writes outputs/two_models/credal_sweep.csv, one row per (run, method).

    uv run python experiments/two_models/credal_sweep.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notebooks" / "two_models"))  # two_models.py is next to the notebooks

from two_models import change_trial  # noqa: E402

MACHINES = range(2, 8)
NEW_TRANSITIONS = (5_000, 20_000, 50_000)
SEEDS = range(5)
WORKERS = 4  # the reported times are measured with this many runs side by side


def run(setting: tuple) -> list[dict]:
    rows = change_trial(*setting)
    print(setting, flush=True)
    return rows


if __name__ == "__main__":
    settings = [(n, amount, seed) for n in reversed(MACHINES) for amount in NEW_TRANSITIONS for seed in SEEDS]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [row for trial in pool.map(run, settings) for row in trial]
    out = ROOT / "outputs" / "two_models" / "credal_sweep.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} rows -> {out}")
