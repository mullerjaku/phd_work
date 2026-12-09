# TD-MPC2 baseline

Model-based RL baseline suggested for the revision: **TD-MPC2** (Hansen, Su & Wang, ICLR 2024),
a latent world model with MPPI planning. Official code is in `tdmpc2_official/`, unchanged
except for device patches (`tdmpc2_official/PATCHES.md`). Results go only into this folder.

## Variant and reward

There is one variant, `tdmpc2`. Like SAC + HER, it has the goal coordinates in the observation
(`[pos_n, prev_pos_n, goal_n]`, 9-D). The reward is exactly that of **Meta-World reach /
reach-wall (reward v2)**. The original TD-MPC2 paper evaluated on these tasks
(Meta-World source: `metaworld/envs/sawyer_reach_wall_v3.py`, `metaworld/utils/reward_utils.py`):

```
reward = 10 * tolerance(||gripper - goal||, bounds=(0, 0.05),
                        margin=||gripper at epoch start - goal||, sigmoid="long_tail")
```

- The reward is 10 within 5 cm of the goal (the same threshold as `reach_tol`). At the starting distance it is 1.
- There is no penalty for the shield (`r_shield_tdmpc2 = 0`), because Meta-World has none. `--set r_shield_tdmpc2=-1` switches it on.
- Reaching the goal ends the epoch, the same as for the engine and SAC (steps per epoch stay comparable).
  For TD-MPC2 the end is **not terminal** (`episodic=False`), as in Meta-World. With a positive reward,
  a terminal state at the goal would teach the agent to avoid the goal.

Everything else follows the engine / SAC protocol: the same FetchReach with walls, 200 epochs × max 200 steps,
the change at epoch 100, the same goal sequence and rotation for each seed, and the same `epochs.csv`.

TD-MPC2 settings are the official defaults: horizon 3, MPPI 512 samples / 6 iterations / 64 elites /
24 policy trajectories, batch 256, lr 3e-4, `episodic=False`, discount from episode length
(200 → 0.975), `seed_steps = 1000` random steps, then 1000 pretraining updates, then one update
per step. The only exception is **`model_size=1`** (1M parameters, the paper uses 5M), because CPU runs are slow.
`--set model_size=5` switches to the paper size.

## Libraries

Needed in addition to the SAC environment (numpy, gymnasium, gymnasium-robotics, mujoco, matplotlib):

```bash
pip install "torch>=2.5" tensordict==0.8.3 torchrl==0.8.1
python td_mpc2/check_install.py        # versions + one planning step and one update on random data
```
(Official versions: torch 2.7.1, tensordict 0.8.3, torchrl 0.8.1. torch < 2.5 does not work because of `torch.nn.Buffer`.)
hydra, omegaconf and wandb are **not** needed.

Device: CPU by default. On a Mac you can try `TDMPC2_DEVICE=mps` (Apple GPU); `TDMPC2_THREADS=4` allows more CPU threads for one run.

## Running (from the repository root)

```bash
# 0) protocol only, without torch (random actions)
python td_mpc2/run_tdmpc2.py --quick --policy random --out td_mpc2/quick_random

# 1) one run with a window
python td_mpc2/tdmpc2_run.py --scenario goal --seed 0 --out td_mpc2/render --render --set epochs=30 change_epoch=15

# 2) quick test: 3 scenarios, seed 0, 30 epochs, change at 15 -> td_mpc2/quick/
python td_mpc2/run_tdmpc2.py --quick --workers 3

# 2b) goal change only, seed 0, full 200 epochs, change at 100 -> td_mpc2/quick_goal/
python td_mpc2/run_tdmpc2.py --quick-goal

# 3) full run: 3 scenarios x 20 seeds -> td_mpc2/results/
python td_mpc2/run_tdmpc2.py --workers 4
```

Each run writes `log.txt` with progress every 10 epochs. The first ~5 epochs are random actions
(seed_steps = 1000 steps), followed by a pause for the 1000 pretraining updates.
