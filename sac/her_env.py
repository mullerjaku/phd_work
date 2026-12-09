"""
Goal-conditioned version of the ablation environment for SAC + HER.

Same protocol as AblationReachEnv (same FetchReach with physical walls, epochs, goal
sequence, change at change_epoch, rotation, safety filter, logging), but the agent gets
the standard goal-conditioned observation used by HER:

    observation   : normalised gripper position + previous gripper position (velocity proxy)
    achieved_goal : gripper position [m]
    desired_goal  : GOAL COORDINATES [m]   <- privileged, the engine does not get them
    reward        : sparse, -1 per step, 0 when ||achieved - desired|| < reach_tol

Reaching the goal ends the epoch as in the engine, but it is reported to SB3 as a
*truncation* (time-out), not a termination: HER relabels transitions with other goals,
and a "done" flag that belongs to the original goal would be wrong for relabeled goals.
"""
import numpy as np

from sac.env_wrapper import AblationReachEnv, spaces, LIMITS_MIN, LIMITS_MAX


class HerReachEnv(AblationReachEnv):
    def __init__(self, scenario, seed, cfg, csv_path, variant="sac_her"):
        cfg = dict(cfg)
        cfg["beta_rnd"] = 0.0          # no intrinsic reward: HER rewards must be recomputable
        cfg.setdefault("obs", "pos+perception")
        cfg.setdefault("frame_stack", 1)
        super().__init__(scenario, seed, cfg, csv_path, variant=variant)
        self._prev = None
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(low=-5.0, high=5.0, shape=(6,), dtype=np.float32),
            "achieved_goal": spaces.Box(low=-5.0, high=5.0, shape=(3,), dtype=np.float32),
            "desired_goal": spaces.Box(low=-5.0, high=5.0, shape=(3,), dtype=np.float32),
        }) if hasattr(spaces, "Dict") else None

    # ------------------------------------------------------------------ HER interface
    def compute_reward(self, achieved_goal, desired_goal, info):
        d = np.linalg.norm(np.asarray(achieved_goal) - np.asarray(desired_goal), axis=-1)
        r = -(d >= self.cfg["reach_tol"]).astype(np.float32)
        # shield penalty (independent of the goal, so it stays valid for relabeled goals)
        if isinstance(info, dict):
            infos = [info]
        else:
            infos = list(np.atleast_1d(info)) if info is not None else []
        if len(infos) == np.size(r):
            pen = np.array([self.cfg["r_shield"] if (isinstance(i, dict) and i.get("blocked")) else 0.0
                            for i in infos], dtype=np.float32).reshape(np.shape(r))
            r = r + pen
        return r

    def _obs(self):
        pos_n = (self.pos - LIMITS_MIN) / (LIMITS_MAX - LIMITS_MIN)
        prev = self._prev if self._prev is not None else self.pos
        prev_n = (prev - LIMITS_MIN) / (LIMITS_MAX - LIMITS_MIN)
        return {
            "observation": np.concatenate([pos_n, prev_n]).astype(np.float32),
            "achieved_goal": self.pos.astype(np.float32).copy(),
            "desired_goal": self.goal.astype(np.float32).copy(),
        }

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        self._prev = None
        obs, info = super().reset(seed=seed, options=options)
        return obs, info

    def step(self, action):
        self._prev = self.pos.copy()
        obs, _, reached, truncated, info = super().step(action)
        reward = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"], info))
        if reached:  # keep the reported reward consistent with the effectance test
            reward = 0.0 + (self.cfg["r_shield"] if info.get("blocked") else 0.0)
        # epoch ends on success, reported as a time-out (see module docstring)
        return obs, reward, False, bool(truncated or reached), info
