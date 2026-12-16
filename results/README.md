# Full results

Complete results of the simulation experiments (FetchReach with walls, perturbation at epoch 100,
200 epochs, 20 runs per method/variant and condition). The paper reports a summary of these values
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

The novelty-only baseline is evaluated under goal relocation only. The full architecture uses the
world-model switch described in the paper (prediction error of the predefined model above
δ = 0.05 in more than half of the steps of an episode).

## 2. Component-analysis results (ablations)

| Condition | Variant | Steps before change | Steps after change | Post-change success (%) | Recovered runs | Recovery time (epochs) |
|---|---|---|---|---|---|---|
| Goal relocation | Full architecture | 8 [5–13] | 19 [14–41] | 99 [92–100] | 20/20 | 0 [0–6] |
| | Random initial exploration | 23 [17–36] | 24 [18–34] | 98 [92–100] | 19/20 | 3 [0–6] |
| | Fixed novelty–utility weights | 6 [5–9] | 17 [14–30] | 100 [93–100] | 20/20 | 0 [0–3] |
| | Random UM selection | 8 [6–11] | 20 [15–24] | 99 [97–100] | 20/20 | 1 [0–3] |
| | No ensemble utility | 85 [72–88] | 120 [98–135] | 69 [61–79] | 19/20 | 29 [19–40] |
| | Linear regression only | 6 [5–6] | 15 [14–21] | 100 [99–100] | 20/20 | 0 [0–2] |
| | SVR only | 11 [8–18] | 21 [18–42] | 99 [92–99] | 20/20 | 1 [1–2] |
| | MLP only | 9 [7–13] | 26 [18–40] | 98 [96–100] | 20/20 | 1 [0–2] |
| | Gradient boosting only | 15 [11–31] | 82 [70–94] | 77 [70–81] | 20/20 | 18 [12–28] |
| Mapping change | Full architecture | 8 [5–13] | 13 [9–20] | 97 [93–99] | 20/20 | 2 [1–4] |
| | Random initial exploration | 23 [17–36] | 11 [10–12] | 98 [97–99] | 20/20 | 2 [1–3] |
| | Fixed novelty–utility weights | 6 [5–9] | 11 [10–14] | 98 [97–99] | 20/20 | 2 [1–4] |
| | Random UM selection | 8 [6–11] | 10 [8–13] | 98 [97–99] | 20/20 | 1 [1–2] |
| | No ensemble utility | 85 [72–88] | 78 [59–86] | 70 [66–78] | 20/20 | 25 [12–59] |
| | Fixed predefined WM | 7 [5–14] | 197 [196–199] | 4 [3–5] | 0/20 | – |

The single-model-class variants (linear regression, SVR, MLP, gradient boosting only) are evaluated
under goal relocation only; the fixed-WM variant is evaluated under the mapping change only.

The component analysis was run with an earlier version of the world-model switch, triggered by task
failures instead of prediction errors. All variants in this table, including the reference full
architecture, use this version, so the comparison between them is unaffected; the full-architecture
row therefore differs from the one in Section 1.
