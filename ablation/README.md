# Ablation study

Code for the ablation study of the motivational engine. The engine is a unified port of `engine_goal_change.py` (goal change) and `engine_wm_change.py` (world-model change). In each variant one component of the motivational engine is switched off. The original scripts and the classes in `classes/` are not modified.

## Running

The dependencies are the same as for the original scripts: `gymnasium`, `gymnasium-robotics`, `mujoco`, `torch`, `scikit-learn`, `joblib`, `scipy`, `matplotlib`. Run everything from the repository root.

```bash
# 1) quick test (2 seeds, 30 epochs, change at epoch 15) -> ablation_quick/
python ablation/run_ablation.py --quick
python ablation/analyze.py --results ablation_quick

# 2) full study: 8 variants x 3 scenarios x 20 seeds = 480 runs -> ablation_results/
python ablation/run_ablation.py --workers 8
python ablation/analyze.py
```

- The runner is **resumable**. After an interruption (Ctrl+C, sleep) just run the same command again: finished runs are skipped and failed ones are repeated.
- The length of one `--quick` run (printed as `min`) gives an estimate of the total time. A full run has 200 epochs instead of 30, and there are about 480 / workers runs.
- The simulation runs headless (`render_mode=None`).
- A single run by hand: `python ablation/engine.py --scenario wm --variant full --seed 0 --out /tmp/test`.
- A subset of runs: `--scenarios wm --variants full no_wm_switch --seeds 0-9`.

## Experimental design (same as in the paper)

200 epochs, the change happens at epoch 100, 20 runs. The seed also fixes the axis and angle of the rotation, so the variants are compared on the same change (paired design).

| Scenario | Change at epoch 100 |
|---|---|
| `goal` | the goal moves behind the wall: [1.40–1.45, 0.45–0.50, 0.55–0.60] |
| `wm` | actions are rotated by 170–180° around a random 3D axis |
| `combined` | both at the same time |

| Variant | What is removed |
|---|---|
| `full` | nothing (complete engine) |
| `no_curiosity` | exploration scores candidates randomly instead of with RND curiosity |
| `no_frustration` | the novelty/UM weights are fixed at 0.3/0.7 and frustration does not change them |
| `no_interest` | the goal is selected randomly instead of by interest |
| `no_competence` | the UM is trained after a fixed number of successes (10) instead of by ΔC; the goal is selected randomly |
| `no_um_selection` | the UM type is chosen randomly instead of by the gradient score (Eq. 17–19) |
| `no_um_ensemble` | the exploration-path mode uses novelty only, without the ensemble term (mean − std) |
| `no_wm_switch` | the learned WM is never activated; the predefined linear model stays in use |

**Note:** the simulation has only one goal, so goal selection (`no_interest`) has nothing to influence and the result is almost identical to `full`. This is a legitimate result, but the effect of interest is better shown by the real robot with 2 goals (Fig. 8) and by `ablation_more_goals/`. The `no_competence` variant was therefore added: it removes competence where it actually acts in the simulation, i.e. in scheduling skill training.

## Metrics (`analyze.py`)

| Metric | Meaning |
|---|---|
| `recovery_epochs` | number of epochs after the change until the rolling median (5 epochs) returns to ≤ max(1.5·pre, pre+5). If this never happens, the value is censored at 100. |
| `adapt_cost` | mean steps per episode after the change (area under the curve) |
| `degradation` | peak of the rolling median after the change minus the performance before the change |
| `final_steps`, `post_success` | performance at the end of the run and the share of successful episodes after the change |
| `discovery_epoch` | epoch of the first discovery of the goal (exploration efficiency) |
| `collisions_post` | executed motions that entered the wall volume (AABB), i.e. safety |
| `unfiltered_post` | steps in which no candidate passed the filter and the original fallback executed a random **unfiltered** action |
| `latency_ms` | decision time per step (generating and scoring 1000 candidates) |

Statistics: each variant is compared with `full` using the Mann–Whitney U test with Holm correction across variants. The effect size is given by Cliff's δ.

Outputs are written to `ablation_results/analysis/`:

- `table_ablation.tex`, `report.md`, `summary.csv`, `stats.csv`, `per_run_metrics.csv`
- figures `fig_curves_<scenario>`, `fig_summary`, `fig_wm_error` and `fig_collisions` in PDF and PNG

## Sensitivity analysis

Any parameter from `engine.DEFAULTS` can be overridden with `--set`. Put each setting into its own folder:

```bash
for e in 0.1 0.3 0.5; do
  python ablation/run_ablation.py --variants full --set epsilon=$e --out ablation_sens/epsilon_$e
done
python ablation/analyze.py --results ablation_sens/epsilon_0.1
```

Candidates for sensitivity analysis: `epsilon`, `PT`, `frust_window`, `fixed_w_nov`/`fixed_w_um`, `dc_high`, `wm_delta`, `reach_tol`, `n_candidates`.

## Deviations from the original code

The decision logic is ported line by line. Only the following points differ (marked `# DEVIATION` in the code):

1. Candidates are scored in a batch (one model call for all 1000 candidates). The resulting scores are the same, the computation is just much faster. The collision check with a vectorised slab test gives the same results as `hit_the_glass_3d` on 5000 random segments.
2. Each run has its own data folder (`Goals.txt`, `Data.json`, `models/`, ...), so runs can execute in parallel.
3. `full` includes world-model switching in all scenarios, as the architecture is described in the paper. `engine_goal_change.py` (goal scenario) had no WM switching.
4. After switching to the learned WM, the geometric filter uses the true rotation (as `engine_wm_change.py` does), but only when the rotation is actually active.
5. Fixed crashes: `data_and_usg` without data, the ensemble without training data and `learned_goals_list` after a goal is forgotten. Any fallback choices are counted in the `fallbacks` column.

## Differences between the code and the paper

- **Interest:** the paper gives w = (0.5, 0.25, 0.1) and Int = w1·Nov **−** w2·ΔC + w3·(1−Div) with softmax + ε selection (Eq. 12). The code uses (0.5, 0.5, 0.1), **+**ΔC and argmax with ε-greedy.
- **Frustration:** the paper gives initial weights 0.3/0.7, the code starts at 0.0/1.0.
- **WM switching:** default `wm_trigger=episode_errors`, as described in the paper: the predefined model is replaced by the learned one when its prediction error exceeds `wm_delta = 0.05` in more than half of the steps of an episode (`EPOCH_STEPS / 2 = 100`), as in `engine_wm_change.py`. Alternatives: `--set wm_trigger=error_window` (sliding window of `wm_window` steps) and `--set wm_trigger=failure` (earlier version: switch after a failed episode).
- **Safety:** the collision filter is not model-independent. Before the switch it uses the linear prediction, which is wrong after the rotation, and after the switch the ground-truth rotation (oracle). If no candidate passes, a random unfiltered action is executed. The `collisions_post` and `unfiltered_post` metrics quantify this.
- The original scripts run 500 epochs with the change at epoch 150, the paper uses 200/100. The engine uses 200/100.

## Tests

`ablation/tests/` contains a kinematic stand-in for FetchReach and numpy stand-ins for the torch modules. They are used **only** to check that the code goes through all paths; their numbers have no meaning:

```bash
ABL_MOCK=1 python ablation/run_ablation.py --quick --workers 2
```
