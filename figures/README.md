# Figure scripts

Scripts for the result figures of the IJRR paper. Each script is self-contained: the logged data
it plots (steps per episode, prediction errors, etc.) are embedded in the file, so it only needs
`numpy` and `matplotlib` and does not run the simulator. The figures are saved in the directory
from which the script is run.

```bash
cd figures
python plot_4.py        # -> comparison_all.pdf / .png
```

| Script | Figure in the paper | Output |
|---|---|---|
| `plot_3.py` | Fig. 3, prediction error of the two world models (sensorimotor-mapping change) | `deviation_plot.png/.pdf` |
| `plot_4.py` | Fig. 4, comparison with the baselines (goal relocation, mapping change, combined change) | `comparison_all.png/.pdf` |
| `plot_5.py` | Fig. 5, real robot: architecture vs. fixed reaching controller | `plot_fanuc_new.png/.pdf` |
| `plot_6.py` | Fig. 6, component analysis (ablations) | `ablation_all.png/.pdf` |
| `plot_7.py` | Fig. 7, multi-goal experiment | `multigoal_zoom.png/.pdf` |
| `plot_8.py` | Fig. 8, internal dynamics in a single real-robot run (curiosity, competence improvement, interest) | `plot_fanuc_curiosity_2`, `plot_interest_competence`, `plot_interest_interest` (.png/.pdf) |

All simulation runs use the prediction-error world-model switch described in the paper
(`wm_trigger = "episode_errors"` in `ablation/engine.py` and `ablation_more_goals/engine_mg.py`).
The data were copied unchanged from the per-run logs (`epochs.csv`) produced by the runners in
`ablation/`, `ablation_more_goals/`, `sac/`, `td_mpc2/`, `fixed_controller/` and `novelty_test/`;
the header of each script names the source folders. The full numerical results are in
[`../results/`](../results/README.md).
