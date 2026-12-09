# Notebooks

Install the notebook kernel with `uv sync --extra discovery --extra notebooks`.

| Folder | Content | Runs with the current code |
|---|---|---|
| `pay_as_you_assume/` | The results of the short paper: the comparison on Simão & Spaan's protocol, the ablations, and the robustness checks. They read `outputs/pay_as_you_assume/`. | Yes |
| `two_models/` | A model before and after a change of dynamics: update and model checking. `two_models.py` holds their shared code. | Yes |
| `history/` | Earlier studies that led to the method. Kept as they were run, with their outputs. | Not guaranteed |

## `pay_as_you_assume/`

The three notebooks are written by `experiments/pay_as_you_assume/build_notebooks.py`. Change that script, not the notebooks. The results they read are made by the commands in the main `README.md`.

## `history/`

These notebooks are records. Their file paths assume the root of the repository as the working directory. `assumption_curve.ipynb`, `merged_method.ipynb` and `three_way_comparison.ipynb` use code that was later reorganised; to run them, check out the tag `pre-cleanup-2026-12-09`.

| Notebook | Subject |
|---|---|
| `order_model_discrete`, `scaling_cd`, `general_cd` | The statements behind the pair rule and the confidence sequence. |
| `robust_structure_learning`, `lasso_no_missed_edge`, `combined_linear_confidence` | Studies of structure learning with a guarantee. |
| `assumption_curve`, `value_vs_k` | The first version of the method (one curve of certified values against $k$). |
| `three_way_comparison`, `merged_method` | The comparison that led to the merged method of the paper. |
