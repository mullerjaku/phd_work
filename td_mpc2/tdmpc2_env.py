"""
Environment for the TD-MPC2 baseline.

Same protocol as the engine / SAC baselines (AblationReachEnv: FetchReach with physical
walls, epochs of max 200 steps, goal sequence, change at change_epoch, action rotation,
safety shield, logging to epochs.csv). Only the observation and the reward differ.

Observation: [pos_n, prev_pos_n, goal_n]  (9-D, normalised to the workspace limits)
             -> GOAL COORDINATES are given to the agent (privileged, as for SAC + HER).

Reward: exactly the reward of the Meta-World reach / reach-wall tasks (reward function
version v2), on which TD-MPC2 was benchmarked in the original paper (Hansen et al., 2024).
Meta-World source: metaworld/envs/sawyer_reach_wall_v3.py, compute_reward (v2 branch):

    tcp_to_target = ||tcp - target||
    margin        = ||hand_init_pos - target||        (gripper position at the start of the epoch)
    in_place      = tolerance(tcp_to_target, bounds=(0, 0.05), margin=margin, sigmoid="long_tail")
    reward        = 10 * in_place                     in [0, 10]; 10 within 5 cm of the goal

No shield penalty by default (r_shield_tdmpc2 = 0): Meta-World has no such term.

Episode end: reaching the goal ends the epoch (same protocol and step count as the other
methods), but it is passed to TD-MPC2 as a non-terminal end (terminated = False,
episodic = False), exactly as in Meta-World where an episode never terminates on success.
With a positive reward a terminal goal state would teach the agent to AVOID the goal
(it would lose the future 10 / step), so this is the consistent treatment.
"""
import numpy as np

from sac.env_wrapper import AblationReachEnv, spaces, LIMITS_MIN, LIMITS_MAX

_TARGET_RADIUS = 0.05             # Meta-World reach: success / tolerance radius (same as reach_tol)
_DEFAULT_VALUE_AT_MARGIN = 0.1    # metaworld/utils/reward_utils.py


def tolerance_long_tail(x, bounds=(0.0, _TARGET_RADIUS), margin=0.0, value_at_margin=_DEFAULT_VALUE_AT_MARGIN):
    """metaworld reward_utils.tolerance(..., sigmoid='long_tail') for a scalar x."""
    lower, upper = bounds
    in_bounds = lower <= x <= upper
    if margin == 0:
        return 1.0 if in_bounds else 0.0
    if in_bounds:
        return 1.0
    d = (lower - x if x < lower else x - upper) / margin
    scale = np.sqrt(1.0 / value_at_margin - 1.0)
    return float(1.0 / ((d * scale) ** 2 + 1.0))


def metaworld_reach_reward(pos, goal, hand_init_pos):
    """Meta-World reach / reach-wall reward (v2): 10 * tolerance(distance)."""
    tcp_to_target = float(np.linalg.norm(pos - goal))
    margin = float(np.linalg.norm(hand_init_pos - goal))
    return 10.0 * tolerance_long_tail(tcp_to_target, bounds=(0.0, _TARGET_RADIUS), margin=margin)


class TDMPC2ReachEnv(AblationReachEnv):
    def __init__(self, scenario, seed, cfg, csv_path, variant="tdmpc2"):
        cfg = dict(cfg)
        cfg["beta_rnd"] = 0.0                  # no intrinsic reward
        cfg.setdefault("obs", "pos+perception")
        cfg.setdefault("frame_stack", 1)
        super().__init__(scenario, seed, cfg, csv_path, variant=variant)
        self._prev = None
        self.hand_init_pos = None
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(9,), dtype=np.float32)

    @staticmethod
    def _norm(p):
        return (p - LIMITS_MIN) / (LIMITS_MAX - LIMITS_MIN)

    def _obs(self):
        prev = self._prev if self._prev is not None else self.pos
        return np.concatenate([self._norm(self.pos), self._norm(prev), self._norm(self.goal)]).astype(np.float32)

    def reset(self, seed=None, options=None):
        self._prev = None
        obs, info = super().reset(seed=seed, options=options)
        self.hand_init_pos = self.pos.copy()   # Meta-World: margin = initial hand-to-goal distance
        return obs, info

    def step(self, action):
        self._prev = self.pos.copy()
        obs, _, reached, truncated, info = super().step(action)
        r = metaworld_reach_reward(self.pos, self.goal, self.hand_init_pos)
        if info.get("blocked"):
            r += self.cfg.get("r_shield_tdmpc2", 0.0)
        info["reached"] = bool(reached)
        info["terminated"] = False             # Meta-World semantics, see module docstring
        return obs, float(r), bool(reached), bool(truncated), info
