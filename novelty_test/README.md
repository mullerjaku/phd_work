# Novelty-only baseline in the unified engine

`engine_novelty.py` is a copy of `ablation/engine.py` with one extra variant, `novelty_only`,
which reproduces `novelty_goal_change.py` (the novelty-only system of the thesis) inside the unified engine.
It therefore uses the same protocol, seeds, goal sequence, rotation and logging (including wall
collisions) as Full engine, SAC+HER and TD-MPC2. `ablation/` is not modified.

Differences from `full` (as in the diff `engine_goal_change.py` -> `novelty_goal_change.py`), marked `# NOVELTY` in the code:
- exploration mode scores candidates by novelty instead of RND curiosity,
- exploration-path mode uses novelty only (no utility-model ensemble, no frustration),
- the novelty memory is updated in both exploration and exploration-path modes,
- no RND training and no learned world-model switching (predefined linear model only),
- no utility-model type selection: the UM is always Linear Regression (model 0), as in all
  `novelty_goal_change.py` logs (`data_novelty/nov_*.txt`, model column = 0).

Check: with `--variant full` the copy gives epoch logs identical to `ablation/engine.py`.

## Running (from the repository root, in the same Python environment as the ablation study)

```bash
python novelty_test/run_novelty.py --quick       # 1 short run (check, ~10 s)
python novelty_test/run_novelty.py               # goal, wm, combined x seeds 0-19 (60 runs)
python novelty_test/analyze_novelty.py           # metrics vs Full engine + LaTeX rows for Table 15
```

Results: `novelty_test/results/<scenario>/novelty_only/seed_XXX/{epochs.csv, meta.json, stdout.txt}`.
The runner is resumable (finished runs are skipped).

## Other fixed utility models

`--variant` selects the fixed UM of the novelty-only baseline (default `novelty_only`):

| variant | fixed UM | suffix |
|---|---|---|
| `novelty_only` | Linear Regression | – |
| `novelty_only_svr` | SVR (RBF) | `_svr` |
| `novelty_only_gb` | Gradient Boosting | `_gb` |
| `novelty_only_mlp` | MLP | `_mlp` |

```bash
python novelty_test/run_novelty.py --variant novelty_only_gb --scenarios goal
python novelty_test/analyze_novelty.py --variant novelty_only_gb
```
