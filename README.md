# Intrinsically motivated open-ended learning for robot reaching

Code for the PhD research of Jakub Müller on an **intrinsic motivational engine** for a robot arm
(curiosity, novelty, frustration, interest, competence, utility models and a learned world model).
The robot autonomously discovers goals, learns to reach them and adapts when the environment changes,
either through a **goal change** (the goal moves behind a wall) or a **sensorimotor/world-model change**
(the action mapping is rotated).

The simulation uses **FetchReach-v4** (gymnasium-robotics, MuJoCo) with physical walls added to the scene.

## Repository structure

| Path | Content |
|---|---|
| `classes/` | Components of the motivational engine: curiosity (RND), novelty, effectance, competence, utility models and their ensemble/entropy, world model, goal manager |
| `ijcr.py`, `ijcr_wm.py` | Original engine scripts: goal-change and world-model-change scenarios |
| `ijcr_nov.py`, `ijcr_wm_nov.py` | Novelty-only versions of the original scripts |
| `ablation/` | Unified, parametrised engine and the ablation study (8 variants x 3 scenarios x 20 seeds), see [`ablation/README.md`](ablation/README.md) |
| `ablation_more_goals/` | Ablation with three goals (effect of interest and competence), see [`ablation_more_goals/README.md`](ablation_more_goals/README.md) |
| `novelty_test/` | Novelty-only baseline in the unified engine, see [`novelty_test/README.md`](novelty_test/README.md) |
| `sac/` | Model-free RL baselines: SAC + RND and SAC + HER, see [`sac/README.md`](sac/README.md) |
| `td_mpc2/` | Model-based RL baseline TD-MPC2 (official code vendored in `tdmpc2_official/`), see [`td_mpc2/README.md`](td_mpc2/README.md) |
| `fixed_controller/` | Classical fixed reaching controller (no learning) |
| `assets/fetch/` | Modified FetchReach MuJoCo XML files with the walls |
| `install_walls.py` | Installs the XML files with walls into the installed gymnasium-robotics package |

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# required: install the scene with walls into gymnasium-robotics
python install_walls.py          # copies assets/fetch/*.xml (originals kept as *.xml.orig) and checks them
python install_walls.py --check  # check only
```

`gym.make("FetchReach-v4")` loads the XML from the installed package, so without this step the walls are missing.

TD-MPC2 needs extra packages, see [`td_mpc2/README.md`](td_mpc2/README.md).

## Quick start

All commands are run from the repository root.

```bash
# original engine (goal change / world-model change)
python ijcr.py
python ijcr_wm.py

# ablation study: quick test, then the full study
python ablation/run_ablation.py --quick
python ablation/analyze.py --results ablation_quick
python ablation/run_ablation.py --workers 8
python ablation/analyze.py

# baselines
python sac/run_sac.py --quick
python td_mpc2/run_tdmpc2.py --quick
python fixed_controller/fixed_controller.py --all --workers 4
python novelty_test/run_novelty.py --quick
```

All runners are resumable: finished runs are skipped when the same command is started again.

## Experimental protocol

200 epochs (max 200 steps each), the change happens at epoch 100, 20 seeds per configuration.
The seed also fixes the goal sequence and the rotation, so all methods are compared on the same changes.

| Scenario | Change at epoch 100 |
|---|---|
| `goal` | the goal moves behind the wall |
| `wm` | actions are rotated by 170-180 deg around a random 3D axis |
| `combined` | both at the same time |

Each run writes `epochs.csv` and `meta.json` into its own output folder.
Generated results, data and figures are not part of the repository (see `.gitignore`).

## Third-party code

`td_mpc2/tdmpc2_official/` contains the official TD-MPC2 implementation
(Hansen, Su & Wang, ICLR 2024) under its own license (`td_mpc2/tdmpc2_official/LICENSE`),
with small device patches described in `PATCHES.md`.
