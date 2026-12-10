# SAC + RND baseline

Model-free RL baseline (Soft Actor-Critic with RND curiosity) built to have **the same protocol and the same information** as the motivational engine. It provides a comparison with recent deep RL and with intrinsic motivation in deep RL.

## Running (from the repository root)

```bash
pip install stable-baselines3        # the only additional dependency

python sac/run_sac.py --quick        # quick test: 2 seeds, 30 epochs -> sac/sac_quick/
python sac/run_sac.py --workers 8    # 2 variants x 3 scenarios x 20 seeds -> sac/sac_results/
```

Results are written to `sac/sac_results/<scenario>/<variant>/seed_xxx/` (the quick test to `sac/sac_quick/`). The `ablation/` folder is not modified. The runner is resumable, the same as `run_ablation.py`.

## What is the same as in the engine

| | Motivational engine | SAC + RND |
|---|---|---|
| Environment | FetchReach-v4 with physical walls (`assets/fetch/`) | the same, created by `ablation.engine.make_env` |
| Episode | 1 epoch, max. 200 steps | the same (199 actions; 200 is logged on failure) |
| Goals | random position in each epoch | **the same goal sequence** for the same seed |
| Change at epoch 100 | goal moves behind the wall, action rotation, or both | the same, **the same rotation** for the same seed |
| Perception | [d_goal, d_glass, reached] | the same (+ gripper position, see below) |
| Goal coordinates | no | no |
| Reward | none, only effectance (the "reached" event) | sparse: −1 per step, 0 when the goal is reached (the episode ends) |
| Intrinsic motivation | RND, novelty, frustration, ... | RND (the same `RNDModule` class) with the same input |
| Interaction budget | 200 epochs, online learning | the same |
| Safety filter | candidates that cross a wall or leave the workspace are not selected | the same test; the action is not executed and gets reward −1 |
| Metrics | steps, success rate, wall penetrations, ... | the same `epochs.csv` format (+ `blocked` column) |

## Variants

- `sac_rnd`: learns online for all 200 epochs. This is the adaptive RL baseline.
- `sac_rnd_frozen`: learns only until epoch 100, then the policy is frozen and deterministic. It corresponds to a "pre-trained controller" in the style of Moon et al. (2026), which does not keep learning after the change.

## Differences from the engine

1. **Gripper position in the input (`obs=pos+perception`).** The engine knows its position because the world model needs it to predict the next states. The direction of motion also cannot be derived from distances alone, so SAC receives the gripper position (normalised to the workspace) and the last 3 perception frames, from which it can infer the direction to the goal. The strict variant with distances only: `--set obs=perception`.
2. **Prospection.** The engine evaluates the perception of *hypothetical* future positions (1000 candidates through the world model). Model-free SAC does not have this ability by design. This is a difference in architecture, not in information, and it is a legitimate part of the comparison.
3. **The safety filter is the same as in the engine.** An action whose segment from the end effector to the predicted point (position + action · dt) crosses a wall, or whose point lies outside the workspace, is **not executed**. The step is used up, the robot stays in place and the action gets the worst reward (`r_block` = −1, without the RND bonus), so SAC learns not to propose it. The prediction uses the **true action mapping** (`safety_filter=oracle`, default): after the WM change the rotation is taken into account in the test, so an action into the wall is detected correctly even after the change. The agent does not know about the rotation, it only gets −1 for an action into the wall. This is stricter than the engine, which used the inaccurate linear prediction after the change until the WM switch. The `linear` option assumes the unrotated action like the engine before the switch, `none` turns the filter off. If the robot is already outside the workspace, only the wall is checked so that it can return (the engine handles this with an unfiltered fallback action). The number of blocked actions is in the `blocked` column of `epochs.csv`.
4. **Hyperparameters** are the stable-baselines3 defaults (gamma = 0.98 as in RL Zoo for Fetch, `learning_starts` = 1000 steps). The RND bonus is normalised by a running standard deviation, weight β = 0.01. (A first version with reward +1 for the goal and β = 0.1 learned to avoid the goal, because reaching it stopped the flow of positive RND bonus.) Everything can be changed with `--set`, e.g. `--set beta_rnd=0.05 learning_starts=500`.

### Blocked actions: `block_mode`

- `shield` (default): when the proposed action leads into a wall or outside the workspace, the **closest admissible action** among 1000 random candidates is executed (similar to the engine, which always executes an admissible candidate) and the agent additionally gets the penalty `r_shield` = −1. The robot therefore cannot get stuck at the wall.
- `stay` (original behaviour, used in earlier runs): the action is not executed and the robot stays in place. The policy then often keeps proposing the same blocked action and the robot gets stuck at the wall (after the rotation up to 160 of 200 steps per epoch).
- For SAC + HER the penalty is stored with the transition (`copy_info_dict=True`), so it also applies to relabelled goals.

## Testing

The protocol and logging can be checked on a mock environment with a random policy:

```bash
ABL_MOCK=1 python sac/run_sac.py --quick --policy random
```

Run `--quick` first; any error is reported in `sac/sac_quick/<scenario>/sac_rnd/seed_000/log.txt`.
