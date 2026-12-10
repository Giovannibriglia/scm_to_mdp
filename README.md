# Causal Model-Based Reinforcement Learning through Interval MDPs

From offline rollouts, the pipeline learns a causal graph of the dynamics, bounds its conditional probability tables with confidence intervals, compiles an interval MDP and returns a policy with a lower bound on its value.

![The pipeline, Figure 1 of the paper](assets/pipeline.png)

## Layout

| Folder | Content |
|---|---|
| `src/scm_to_mdp/` | The pipeline, one package per step: `envs/` (S0), `discovery/` (S2), `selection/` (S3), `scm_learning/` (S4), `compilation/` (S7), `solving/` (S8), `baselines/`, and `tool/` (methods, grids, reports). |
| `experiments/clear27/` | The experiments of this paper. |
| `experiments/pay_as_you_assume/` | The experiments of the short paper "Pay as You Assume" (see below). |
| `experiments/two_models/`, `experiments/shield_feasibility/` | Exploratory studies. |
| `notebooks/` | Notebooks, with their own `README.md`. |
| `tests/` | One folder per package. |

Results go to `results/` and `outputs/`; neither is tracked.

## Installation

The code needs Python 3.12 and [uv](https://docs.astral.sh/uv/) (`pip install --user uv`).

```bash
uv sync --extra discovery
.venv/bin/python -m pytest -q
```

The first command builds the environment from `uv.lock`. The second runs the tests, in about 2 minutes. We tested the code on macOS (arm64) and Linux (x86_64).

## Computational constraints

Each step of a run has its own limits: 600 s for causal discovery, learning and training, 300 s to compile the interval MDP, 400 s to solve it, and 6 GB of memory. A run that exceeds a limit counts as neither solved nor reliable. The scripts run as many jobs in parallel as the memory allows at 6 GB each; `SCM_TO_MDP_WORKERS=N` sets the number of jobs.

We ran the experiments on a server with two Intel Xeon Gold 6248 CPUs (40 cores), 125 GiB of RAM and an NVIDIA A40 GPU. Only offline DQN and CQL use the GPU.

## Reproducing the experiments

Run the commands from the root of the repository. Results go to `results/clear27/` and figures to `outputs/clear27/`.

### Main experiments

```bash
.venv/bin/python experiments/clear27/run_pool.py sysadmin drone sepsis
.venv/bin/python experiments/clear27/plot.py sysadmin drone sepsis all_domains
```

### Reward ablation

```bash
bash experiments/clear27/ablations/ablation_rewards/run_all.sh
.venv/bin/python experiments/clear27/ablations/ablation_rewards/plot.py --domain all_domains
```

### Same-step ablation

```bash
bash experiments/clear27/ablations/ablation_same_step/run_all.sh
.venv/bin/python experiments/clear27/ablations/ablation_same_step/plot.py
```

### KWIK thresholds ablation

```bash
bash experiments/clear27/ablations/ablation_kwik_thresholds/run_all.sh
.venv/bin/python experiments/clear27/ablations/ablation_kwik_thresholds/plot.py
```

### Box against exact set ablation

```bash
bash experiments/clear27/ablations/ablation_box_exact/run_all.sh
.venv/bin/python experiments/clear27/ablations/ablation_box_exact/plot.py
```

## Pay as You Assume

The short paper learns the parents of every next-state variable and the intervals of its table with a guarantee that is conditional on one stated assumption per variable: "variable $i$ has at most $k_i$ parents". The data certify a lower bound $L_i$; the $k_i$ are assumed.

| Step | Module |
|---|---|
| Parents kept or rejected, $L_i$, default $k_i$ | `discovery/certified_parents.py` (rules: `pair_rule.py`, `pooled_rule.py`) |
| The linear-program test of a parent set, with a checked certificate and the row intervals of that program (both optional, off by default: `fit(..., lp=True)`, `learn(..., lp_rows=True)`) | `discovery/lp_rule.py` |
| Intervals of the tables for a vector $(k_1, \dots, k_n)$ | `scm_learning/hull_intervals.py` (levels: `confidence_sequence.py`) |
| Robust policy and its certified value | `solving/recursive_robust_vi.py` |
| Never worse than a known logging policy (optional) | `solving/logger_safe.py` |
| Planning within a memory budget (optional, off by default) | `solving/memory_budget.py` |

### Use it

```python
from scm_to_mdp.tool.methods import Method, learn, solve

method = Method("certified", "recursive_robust_vi", learning_options={"kappa": "default"})
result = solve(learn(data, method), data, gamma=0.99)   # data: a scm_to_mdp.core.Dataset
result.solution.V                                       # a lower bound on the value, per state
```

`kappa` is `"default"`, `"none"` (no assumption), one integer for every variable, or one entry per variable. The bound in `result.solution.V` holds with probability at least $1 - \delta$ if the assumption is true. Add `"memory_budget_bytes": B` to `learning_options` to plan within `B` bytes.

### Reproduce the paper

Run the commands from the root of the repository. Every script skips the runs already saved in `outputs/pay_as_you_assume/`, so a stopped command can be started again.

```bash
.venv/bin/python experiments/pay_as_you_assume/run_all.py          # the comparison: 3 domains, 5 sizes, 20 seeds
.venv/bin/python experiments/pay_as_you_assume/value_vs_k.py all   # the certified value against k
.venv/bin/python experiments/pay_as_you_assume/run_checks.py       # the stress test and the sample-size check
.venv/bin/python experiments/pay_as_you_assume/two_comparisons.py all 5   # no set rejected; the test of Ost and Takahashi (5 seeds)
PAYA_WORKERS=4 .venv/bin/python experiments/pay_as_you_assume/scaling.py all 3   # learning time up to 60 variables (3 seeds, hours; own limits)
```

Runs go through `experiments/pay_as_you_assume/pool.py`: in parallel (`PAYA_WORKERS`, default 5), each stopped after `PAYA_TIMEOUT` seconds (default 900) or above `PAYA_MEMORY_GB` (default 8). A stopped run is recorded with its reason.

Then the figures and the notebooks:

```bash
.venv/bin/python experiments/pay_as_you_assume/value_vs_k.py plot
.venv/bin/python experiments/pay_as_you_assume/generic_figure.py
.venv/bin/python experiments/pay_as_you_assume/two_comparisons_tables.py 5
.venv/bin/python experiments/pay_as_you_assume/scaling_plot.py
.venv/bin/python experiments/pay_as_you_assume/build_notebooks.py
```

Each script runs 5 processes at a time; a run stops after 900 s or 8 GB (`run_all.py`). To try one run: `.venv/bin/python experiments/pay_as_you_assume/run_one.py "Taxi" 10000 0 merged`.
