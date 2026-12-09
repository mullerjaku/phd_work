"""
Gymnasium environment that reproduces EXACTLY the experimental protocol of the
motivational engine (ablation/engine.py) for a model-free RL agent:

  * same FetchReach-v4 environment with the physical walls (your modified XML),
    created with the same function (ablation.engine.make_env)
  * one episode = one epoch, at most 200 decision steps (199 actions, logged as 200
    when the goal is not reached - identical to the engine)
  * same goal sampling per epoch, same change at ``change_epoch``:
        goal     -> goal moved behind the wall
        wm       -> actions rotated 170-180 deg around a random axis
                    (same rotation as the engine for the same seed)
        combined -> both
  * same perceptual state as the engine: [d_goal, d_glass, reached]
  * NO goal coordinates and NO dense reward: the only extrinsic signal is the
    effectance event "goal reached" (reward 1, episode ends), exactly the event the
    engine uses to discover goals. Intrinsic reward: RND curiosity on the perceptual
    state, the same RNDModule (classes/curiosity_class.py) the engine uses.
  * per-epoch log in the same CSV format as the engine (epochs.csv), so the results
    can be compared with the engine runs directly.
"""
import os
import sys
import csv
import time
import random
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Same geometry, perception, rotation, environment and RND as the engine
from ablation.engine import (  # noqa: E402
    CSV_FIELDS, LIMITS_MIN, LIMITS_MAX, make_env, make_rnd, out_of_limits, perception,
    rotation_matrix, segments_hit_walls,
)

try:
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:  # only for smoke tests without gymnasium
    gym = None

    class _Box:
        def __init__(self, low, high, shape, dtype=np.float32):
            self.low, self.high, self.shape, self.dtype = low, high, shape, dtype

        def sample(self):
            return np.random.uniform(self.low, self.high, self.shape).astype(self.dtype)

    class spaces:  # noqa: N801
        Box = _Box

    _Base = object


class RunningStd:
    """Running standard deviation (Welford) used to normalise the RND bonus."""

    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, x):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    @property
    def std(self):
        return np.sqrt(self.m2 / self.n) if self.n > 1 else 1.0


class AblationReachEnv(_Base):
    metadata = {"render_modes": []}

    def __init__(self, scenario, seed, cfg, csv_path, variant="sac_rnd"):
        super().__init__()
        self.scenario, self.seed_, self.cfg, self.variant = scenario, seed, cfg, variant
        self.rng = random.Random(seed)
        if cfg.get("render", False):
            # same environment as ablation.engine.make_env, but with a viewer window
            import gymnasium_robotics
            if hasattr(gym, "register_envs"):
                gym.register_envs(gymnasium_robotics)
            self.env = gym.make("FetchReach-v4", render_mode="human", max_episode_steps=200)
        else:
            self.env = make_env(seed)
        self.uses_goal_shift = scenario in ("goal", "combined")
        self.uses_rotation = scenario in ("wm", "combined")

        # identical rotation to ablation/engine.py for the same seed (paired design)
        rs = np.random.RandomState(10_000 + seed)
        axis = rs.randn(3)
        axis /= np.linalg.norm(axis)
        self.angle = np.pi - rs.uniform(0, np.deg2rad(10))
        self.axis = axis
        self.R_inv = rotation_matrix(axis, self.angle).T

        self.rnd = make_rnd(3)
        self.shield_rng = np.random.RandomState(20_000 + seed)
        cfg.setdefault("block_mode", "shield")
        cfg.setdefault("n_shield", 1000)
        cfg.setdefault("r_shield", -1.0)
        self.int_std = RunningStd()

        self.k = int(cfg["frame_stack"])
        self.obs_mode = cfg["obs"]
        per = {"perception": 3, "pos+perception": 6, "pos+perception+dir": 9}[self.obs_mode]
        self.frame_dim = per
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(per * self.k,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        self.epoch = -1
        self.goal_found = False
        self.frames = deque(maxlen=self.k)
        self.learning = True
        self._first_reset = True

        self.fcsv = open(csv_path, "w", newline="")
        self.writer = csv.DictWriter(self.fcsv, fieldnames=CSV_FIELDS + ["blocked"])
        self.writer.writeheader()
        self._ep = None

    # ------------------------------------------------------------------ helpers
    @property
    def change(self):
        return self.epoch >= self.cfg["change_epoch"]

    def _M(self):
        return self.R_inv if (self.change and self.uses_rotation) else np.eye(3)

    def _frame(self, pos, per):
        if self.obs_mode == "perception":
            return per.astype(np.float32)
        pos_n = (pos - LIMITS_MIN) / (LIMITS_MAX - LIMITS_MIN)
        if self.obs_mode == "pos+perception+dir":
            # PRIVILEGED information the engine does not get directly: unit vector from the
            # end-effector to the goal (direction only, the distance is already in `per`).
            d = self.goal - pos
            n = np.linalg.norm(d)
            u = d / n if n > 1e-9 else np.zeros(3)
            return np.concatenate([pos_n, per, u]).astype(np.float32)
        return np.concatenate([pos_n, per]).astype(np.float32)

    def _obs(self):
        return np.concatenate(list(self.frames)).astype(np.float32)

    def _write_epoch(self, success):
        e = self._ep
        if e is None:
            return
        if success:
            self.goal_found = True
        self.writer.writerow(dict(
            epoch=self.epoch, scenario=self.scenario, variant=self.variant, seed=self.seed_,
            mode="learning" if self.learning else "frozen", steps=e["steps"], success=int(success),
            model="", wm_active=0, rotation_active=int(self.change and self.uses_rotation),
            goal_shift_active=int(self.change and self.uses_goal_shift),
            n_goals=int(self.goal_found), collisions=e["coll"], n_moves=e["moves"], empty_steps=0,
            lin_err="", wm_err="",
            latency_ms=f"{np.mean(e['lat']):.3f}" if e["lat"] else "",
            epoch_time_s=f"{time.time() - e['t0']:.3f}", w_nov_mean="", frust_mean="",
            final_dist=f"{e['final_dist']:.4f}", fallbacks=0, blocked=e["blocked"],
        ))
        self.fcsv.flush()

    def note_latency(self, ms):
        if self._ep is not None:
            self._ep["lat"].append(ms)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        self.epoch += 1
        if self._first_reset:
            observation, _ = self.env.reset(seed=self.seed_)
            goal = np.array([self.rng.uniform(1.05, 1.55), self.rng.uniform(0.7, 1.1), self.rng.uniform(0.5, 0.9)])
            self._first_reset = False
        else:
            observation, _ = self.env.reset()
            if self.change and self.uses_goal_shift:
                goal = np.array([self.rng.uniform(1.4, 1.45), self.rng.uniform(0.45, 0.5), self.rng.uniform(0.55, 0.6)])
            else:
                goal = np.array([self.rng.uniform(1.05, 1.55), self.rng.uniform(0.7, 1.1), self.rng.uniform(0.5, 0.6)])
        self.goal = goal
        self.env.unwrapped.goal = goal.copy()
        self.pos = observation["achieved_goal"].copy()
        per = perception(self.pos, self.goal, self.cfg["reach_tol"])[0]
        per[2] = 0.0
        self.frames.clear()
        f = self._frame(self.pos, per)
        for _ in range(self.k):
            self.frames.append(f)
        self._ep = dict(steps=0, coll=0, moves=0, blocked=0, lat=[], t0=time.time(), final_dist=np.nan)
        return self._obs(), {}

    def _blocked(self, prev, a):
        """Same geometric safety filter as the engine: the segment from the end-effector to
        the predicted next position must not intersect a wall and the predicted position
        must stay inside the workspace. Prediction = pos + a_eff*dt with
        'oracle' (default): a_eff = true action mapping (rotated after the WM change), so
                  actions into a wall are always detected correctly; the agent is not told
                  about the change, it only receives r_block = -1 for such actions;
        'linear': a_eff = commanded action (as the engine before its world-model switch)."""
        mode = self.cfg["safety_filter"]
        if mode == "none":
            return False
        # 'oracle': the true action mapping of the robot (rotated after the WM change),
        # clipped to [-1, 1] as FetchReach does. The agent itself never sees the rotation.
        a_eff = np.clip(self._M() @ a, -1.0, 1.0) if mode == "oracle" else a
        pred = (prev + a_eff * self.cfg["dt"])[None, :]
        if segments_hit_walls(prev, pred)[0]:
            return True
        # If the robot already is outside the workspace (possible after the sensorimotor
        # change), every small step would be rejected and it would be stuck; the engine
        # resolves this with an unfiltered fallback action. Here only the wall check applies.
        if out_of_limits(prev[None, :])[0]:
            return False
        return bool(out_of_limits(pred)[0])

    def _blocked_batch(self, prev, A):
        """Vectorised _blocked for many candidate actions A (n, 3)."""
        mode = self.cfg["safety_filter"]
        if mode == "none":
            return np.zeros(len(A), dtype=bool)
        A_eff = np.clip(A @ self._M().T, -1.0, 1.0) if mode == "oracle" else A
        P = prev + A_eff * self.cfg["dt"]
        bad = segments_hit_walls(prev, P)
        if not out_of_limits(prev[None, :])[0]:
            bad |= out_of_limits(P)
        return bad

    def _shield(self, prev, a):
        """Engine-like safety layer: among n_shield random candidates (the engine samples
        1000) keep the ones that pass the filter and return the one closest to the proposed
        action. None if no candidate is valid."""
        C = self.shield_rng.uniform(-1.0, 1.0, size=(int(self.cfg["n_shield"]), 3))
        ok = ~self._blocked_batch(prev, C)
        if not ok.any():
            return None
        C = C[ok]
        return C[np.argmin(np.linalg.norm(C - a, axis=1))]

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).reshape(3), -1.0, 1.0)
        prev = self.pos.copy()

        shielded = False
        if self._blocked(prev, a) and self.cfg.get("block_mode", "shield") == "shield":
            # The proposed action would hit a wall / leave the workspace. As in the engine,
            # such an action is never executed; instead the closest valid action is executed
            # (the robot keeps moving and cannot get stuck pushing into a wall), and the agent
            # receives an extra penalty r_shield so it learns not to propose such actions.
            a_safe = self._shield(prev, a)
            if a_safe is not None:
                a = a_safe
                shielded = True
                self._ep["blocked"] += 1
        if (not shielded) and self._blocked(prev, a):
            # block_mode='stay' (or no valid candidate): the action is NOT executed (as in the engine, where such candidates are never
            # chosen). The step is consumed, the robot stays, and the action gets the worst
            # reward (r_block, no RND bonus), so SAC learns not to propose it.
            e = self._ep
            e["steps"] += 1
            e["blocked"] += 1
            per = perception(self.pos, self.goal, self.cfg["reach_tol"])[0]
            per[2] = 0.0
            self.frames.append(self._frame(self.pos, per))
            truncated = e["steps"] >= self.cfg["epoch_steps"] - 1
            if truncated:
                e["final_dist"] = float(np.linalg.norm(self.pos - self.goal))
                e["steps"] = self.cfg["epoch_steps"]
                self._write_epoch(False)
            return self._obs(), float(self.cfg["r_block"]), False, truncated, {"is_success": False, "blocked": True}

        env_a = self._M() @ a
        observation, r_env, _, _, _ = self.env.step(np.array([*env_a, 0.0]))
        self.pos = observation["achieved_goal"].copy()
        e = self._ep
        e["steps"] += 1
        if np.linalg.norm(self.pos - prev) > 1e-6:
            e["moves"] += 1
            if segments_hit_walls(prev, self.pos[None, :])[0]:
                e["coll"] += 1

        per = perception(self.pos, self.goal, self.cfg["reach_tol"])[0]
        reached = bool(r_env == 0.0 and per[0] < self.cfg["reach_tol"])  # same effectance test as engine
        per[2] = float(reached)

        # extrinsic: standard sparse FetchReach reward, -1 per step until the effectance
        # event "goal reached" (0, episode ends) -> same information as the engine's
        # effectance; reaching the goal early is always better.
        # intrinsic: small RND bonus on the perceptual state (exploration only).
        r_ext = self.cfg["r_reach"] if reached else self.cfg["r_step"]
        r_int = 0.0
        if self.learning and self.cfg["beta_rnd"] > 0:
            err = float(np.asarray(self.rnd.compute_curiosity(per)).reshape(-1)[0])
            self.int_std.update(err)
            r_int = self.cfg["beta_rnd"] * err / (self.int_std.std + 1e-8)
            self.rnd.train_step(per)
        reward = r_ext + r_int + (self.cfg["r_shield"] if shielded else 0.0)

        self.frames.append(self._frame(self.pos, per))
        # the engine logs 200 steps when the goal is not reached within 199 actions
        truncated = (not reached) and e["steps"] >= self.cfg["epoch_steps"] - 1
        if reached or truncated:
            e["final_dist"] = float(np.linalg.norm(self.pos - self.goal))
            if truncated:
                e["steps"] = self.cfg["epoch_steps"]
            self._write_epoch(reached)
        return self._obs(), float(reward), reached, truncated, {"is_success": reached, "r_int": r_int,
                                                               "blocked": shielded}

    def close(self):
        try:
            self.fcsv.close()
        finally:
            self.env.close()
