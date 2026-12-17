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
| `engine_goal_change.py` | Motivational engine in simulation, goal-change scenario (the goal moves behind a wall) |
| `engine_wm_change.py` | Motivational engine in simulation, world-model-change scenario (the action mapping is rotated) |
| `novelty_goal_change.py` | Novelty-only baseline, goal-change scenario |
| `fanuc.py` | Motivational engine on a real FANUC robot arm (via `fanucpy`) |
| `ablation/` | Unified, parametrised engine (all three scenarios, including `combined`) and the ablation study (8 variants x 3 scenarios x 20 seeds), see [`ablation/README.md`](ablation/README.md) |
| `ablation_more_goals/` | Ablation with three goals (effect of interest and competence), see [`ablation_more_goals/README.md`](ablation_more_goals/README.md) |
| `novelty_test/` | Novelty-only baseline in the unified engine, see [`novelty_test/README.md`](novelty_test/README.md) |
| `sac/` | Model-free RL baselines: SAC + RND and SAC + HER, see [`sac/README.md`](sac/README.md) |
| `td_mpc2/` | Model-based RL baseline TD-MPC2 (official code vendored in `tdmpc2_official/`), see [`td_mpc2/README.md`](td_mpc2/README.md) |
| `fixed_controller/` | Classical fixed reaching controller (no learning) |
| `assets/fetch/` | Modified FetchReach MuJoCo XML files with the walls |
| `install_walls.py` | Installs the XML files with walls into the installed gymnasium-robotics package |
| `figures/` | Self-contained scripts for the result figures of the paper (data embedded), see [`figures/README.md`](figures/README.md) |
| `results/` | Full results of the simulation experiments (adaptation and component analysis, medians with interquartile ranges), see [`results/README.md`](results/README.md) |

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

`fanuc.py` additionally needs `pip install fanucpy` and a FANUC controller reachable over the network (see the next section).

## Quick start

All commands are run from the repository root.

```bash
# motivational engine in simulation (goal change / world-model change)
python engine_goal_change.py
python engine_wm_change.py

# combined scenario (goal change + world-model change at once) runs in the unified engine
python ablation/engine.py --scenario combined --variant full --seed 0 --out runs/combined/seed_000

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

## Real robot (FANUC)

`fanuc.py` runs the same motivational engine on a physical FANUC arm instead of the MuJoCo simulation.
The robot is controlled with [`fanucpy`](https://github.com/torayeff/fanucpy); poses, the workspace limits
and the obstacle boxes are given in the robot base frame in millimetres.

```bash
pip install fanucpy
python fanuc.py
```

Before running it, set the controller address in `main()` (`host`, `port`) and check that the workspace limits,
obstacle boxes and object positions match your cell. The environment change happens after 50 repetitions
and the run stops after 250.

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
