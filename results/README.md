# Full results

Complete results of the simulation experiments (FetchReach with walls, perturbation at epoch 100,
200 epochs, 20 runs per method/variant and condition, all with the prediction-error
world-model switch described in the paper). The paper reports a summary of these values
in Tables "Adaptation after the perturbation" (`tab:adaptation_summary`) and "Contribution of the
components" (`tab:ablation_summary`).

All values are **medians over the 20 runs, with interquartile ranges (25th–75th percentiles) in
brackets**. Machine-readable versions: [`adaptation_full.csv`](adaptation_full.csv) and
[`component_analysis_full.csv`](component_analysis_full.csv) (empty cells = not applicable).

## Metrics

Each metric is first computed per run, then summarized over runs.

| Metric | Definition |
|---|---|
| Success, first 20 episodes (%) | Share of successful episodes in epochs 100–119 |
| Post-change success (%) | Share of successful episodes in epochs 100–199 |
| Recovered runs | Runs that reach five consecutive successful episodes after the perturbation |
| Recovery time (epochs) | Epochs from the perturbation to the first of five consecutive successful episodes, over the recovered runs only |
| Final length (steps) | Median steps per episode over the last 20 epochs (180–199) |
| Steps before / after change | Mean steps per episode over epochs 1–99 / 100–199 |

An episode is successful when the end effector reaches the goal within 0.05 m; an unsuccessful
episode lasts 200 steps.

## 1. Adaptation results (architecture vs. baselines)

| Condition | Method | Success, first 20 episodes (%) | Post-change success (%) | Recovered runs | Recovery time (epochs) | Final length (steps) |
|---|---|---|---|---|---|---|
| Goal relocation | Full architecture | 95 [90–100] | 99 [94–100] | 20/20 | 1 [0–3] | 14 [13–14] |
| | Fixed reaching controller | 0 [0–0] | 0 [0–0] | 0/20 | – | 200 [200–200] |
| | Novelty-only | 75 [59–86] | 94 [78–97] | 20/20 | 6 [2–11] | 13 [13–14] |
| | SAC+HER | 28 [4–65] | 64 [43–86] | 17/20 | 12 [5–34] | 19 [16–48] |
| | TD-MPC2 | 78 [64–85] | 92 [87–94] | 20/20 | 6 [4–9] | 13 [13–14] |
| Mapping change | Full architecture | 75 [64–85] | 93 [87–97] | 20/20 | 4 [2–10] | 6 [5–6] |
| | Fixed reaching controller | 0 [0–5] | 2 [1–4] | 0/20 | – | 200 [200–200] |
| | SAC+HER | 0 [0–5] | 2 [2–4] | 0/20 | – | 200 [200–200] |
| | TD-MPC2 | 0 [0–5] | 23 [18–27] | 10/20 | 82 [63–86] | 88 [20–159] |
| Combined change | Full architecture | 75 [70–86] | 94 [91–96] | 20/20 | 4 [2–9] | 16 [15–17] |
| | Fixed reaching controller | 0 [0–0] | 0 [0–0] | 0/20 | – | 200 [200–200] |
| | SAC+HER | 0 [0–0] | 0 [0–2] | 3/20 | 48 [47–58] | 200 [200–200] |
| | TD-MPC2 | 30 [19–50] | 84 [79–88] | 20/20 | 14 [11–19] | 16 [14–19] |

The novelty-only baseline is evaluated under goal relocation only. Its runs come from the earlier
novelty-based system, in which the goal was relocated at epoch 150; epochs 100–149 are removed so that
the change is aligned with epoch 100. The full architecture uses the
world-model switch described in the paper (prediction error of the predefined model above
δ = 0.05 in more than half of the steps of an episode).

## 2. Component-analysis results (ablations)

| Condition | Variant | Steps before change | Steps after change | Post-change success (%) | Recovered runs | Recovery time (epochs) |
|---|---|---|---|---|---|---|
| Goal relocation | Full architecture | 7 [5–14] | 17 [13–26] | 99 [94–100] | 20/20 | 1 [0–3] |
|  | Random initial exploration | 20 [16–34] | 39 [15–71] | 90 [76–99] | 20/20 | 3 [0–9] |
|  | Fixed novelty–utility weights | 6 [5–8] | 17 [14–27] | 99 [93–100] | 19/20 | 0 [0–4] |
|  | Random UM selection | 8 [6–10] | 14 [14–24] | 100 [96–100] | 20/20 | 0 [0–1] |
|  | No ensemble utility | 67 [49–71] | 137 [103–144] | 58 [52–74] | 20/20 | 27 [6–45] |
|  | Linear regression only | 6 [5–6] | 14 [14–46] | 100 [89–100] | 20/20 | 0 [0–3] |
|  | SVR only | 14 [10–26] | 39 [24–54] | 90 [85–96] | 19/20 | 3 [1–8] |
|  | MLP only | 10 [8–13] | 18 [14–27] | 98 [94–100] | 20/20 | 2 [0–6] |
|  | Gradient boosting only | 11 [9–18] | 60 [51–67] | 83 [81–88] | 20/20 | 16 [8–21] |
| Mapping change | Full architecture | 7 [5–14] | 20 [13–35] | 93 [87–97] | 20/20 | 4 [2–10] |
|  | Random initial exploration | 20 [16–34] | 28 [18–45] | 90 [81–94] | 20/20 | 9 [5–17] |
|  | Fixed novelty–utility weights | 6 [5–8] | 18 [11–42] | 94 [83–98] | 20/20 | 6 [2–18] |
|  | Random UM selection | 8 [6–10] | 14 [12–18] | 96 [96–98] | 20/20 | 2 [2–7] |
|  | No ensemble utility | 67 [49–71] | 86 [79–90] | 66 [64–69] | 17/20 | 13 [3–35] |
|  | Fixed predefined WM | 7 [5–14] | 197 [196–199] | 4 [3–5] | 0/20 | – |

The single-model-class variants (linear regression, SVR, MLP, gradient boosting only) are evaluated
under goal relocation only; the fixed-WM variant is evaluated under the mapping change only.

## 3. Unfiltered fallback actions of the full architecture

When no candidate action passes the safety filter, the architecture executes an unfiltered random
action (see the paper, section on safety). Number of such actions per run (median [IQR] over 20 runs),
split by the phase of the run; the switch is the first epoch in which the learned world model is active.

| Condition | Total per run | Before the change (epochs 0–99) | Between change and switch | After the switch | Share between change and switch (all runs) |
|---|---|---|---|---|---|
| Goal relocation | 4.5 [3–23] | 0 [0–0] | – (no switch; after the change: 4 [3–23]) | – | – (98 % after the change) |
| Mapping change | 306.5 [174–711] | 0 [0–0] | 306.5 [174–711] | 0 [0–0] | 100 % |
| Combined change | 261.5 [180–598] | 0 [0–0] | 233.5 [174–587] | 12 [7–21] | 97 % |

Computed from the column `empty_steps` of the per-run logs (`epochs.csv`) and the column
`wm_active` for the switch.

