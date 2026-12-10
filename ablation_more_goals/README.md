# Ablation with three goals (interest and competence)

The original simulation has only one goal, so goal selection by interest or competence has nothing to decide. This folder adds **three goals (A, B, C)** and compares the full engine with the `no_interest` and `no_competence` variants. The original `ablation/` stays unchanged.

## Running (from the repository root)

```bash
# 1) visual check: MuJoCo window, goals as coloured spheres (the selected goal is larger and marked with *)
python ablation_more_goals/engine_mg.py --variant full --seed 0 --out ablation_more_goals/render_test --render --set epochs=40 change_epoch=20

# 2) quick test: 3 variants x 2 seeds, 60 epochs, change at epoch 30 -> ablation_more_goals/quick/
python ablation_more_goals/run_mg.py --quick --workers 6
python ablation_more_goals/analyze_mg.py --results ablation_more_goals/quick

# 3) full run: 3 variants x 20 seeds, 200 epochs, change at epoch 100 -> ablation_more_goals/results/
python ablation_more_goals/run_mg.py --workers 8                         # goal scenario
python ablation_more_goals/analyze_mg.py                                 # -> results/analysis/

python ablation_more_goals/run_mg.py --scenarios wm --workers 8          # WM-change scenario
python ablation_more_goals/analyze_mg.py --scenario wm                   # -> results/analysis_wm/

python ablation_more_goals/run_mg.py --scenarios combined --workers 8    # both at once
python ablation_more_goals/analyze_mg.py --scenario combined             # -> results/analysis_combined/
```

## Environment

| Goal | Position [m] | Colour |
|---|---|---|
| A | (1.45, 0.95, 0.55), free space front right | blue |
| B | (1.13, 0.92, 0.58), left of the walls | green |
| C | (1.30, 1.05, 0.62), further forward | orange |

- **`goal` scenario (default):** at the change epoch **goal A moves behind the wall** to (1.425, 0.475, 0.575), into the same region as in the original study. Interest should redirect training to the goal that got worse (as in Fig. 8 of the paper).
- **`wm` scenario:** at the change epoch the actions are rotated by 170–180° around a random axis, the same as in `ablation/engine.py` (the same rotation for the same seed). The goals stay in place.
- **`combined` scenario:** goal A moves behind the wall and the actions are rotated at the same time.
- **`none` scenario:** no change.
- The goals are virtual: reaching is computed from a distance < 0.05. In the window they are drawn by `draw_targets()`, and the red FetchReach sphere shows the currently selected goal.

## What changes compared to `ablation/engine.py`

1. **Perception** has 5 dimensions: `[d_A, d_B, d_C, d_glass, reached]`.
2. **Goal identity** is determined as in the original code, i.e. by which dimension is < 0.05.
3. In the exploration-path and improvement modes an epoch is successful **only when the robot reaches the selected goal**.
4. **Switching between exploration (goal discovery) and learning** uses the weights of the original `engine_goal_change.py`: `x_exploration` = 60, `x_improvement` = 40, `choose_motivation` = softmax with scale 10. After every exploration epoch without a new goal, 10 is moved from `x_exploration` to `x_improvement`. In `engine_goal_change.py` this choice was overridden by the rule "if a goal exists, always improvement", so further goals would never be discovered. Here the override is kept only for the case when no goal is known. The current `x_exploration` is logged in `epochs.csv`.

## Variants

| Variant | Goal selection | When the utility model is trained |
|---|---|---|
| `full` | interest (novelty + competence + diversification), ε-greedy | by the competence change ΔC |
| `no_interest` | random | by ΔC |
| `no_competence` | random | after 10 successful paths |

## Metrics (`analyze_mg.py`)

- `all_goals_epoch`: the epoch when all three goals are known
- `sel_entropy`: balance of goal selection (log2 3 = 1.58 is perfectly balanced)
- `sel_A_after`: share of selections of goal A in the 20 epochs after the change (is attention redirected to the goal that got worse?)
- `succ_A_after`, `rec_A`: success rate on A after the change and the number of epochs until 3 consecutive successes on A
- `succ_all_after`, `steps_after`: overall performance after the change

Figures: `fig_selection` (share of selections of each goal over time), `fig_success_goals` (success rate on each goal) and `fig_steps`.
