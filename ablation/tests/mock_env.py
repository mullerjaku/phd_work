"""Kinematic stand-in for FetchReach-v4 used ONLY for smoke tests (no MuJoCo needed).
Mocap-like behaviour: the gripper moves by ~0.05*action per step, reward 0 when d<0.05."""
import numpy as np


class MockFetchReach:
    INIT = np.array([1.3419, 0.7491, 0.5347])
    LO = np.array([1.0, 0.3, 0.42])
    HI = np.array([1.65, 1.2, 1.0])

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.goal = self.INIT.copy()
        self.pos = self.INIT.copy()

    @property
    def unwrapped(self):
        return self

    def _obs(self):
        return {"observation": np.r_[self.pos, np.zeros(7)], "achieved_goal": self.pos.copy(),
                "desired_goal": self.goal.copy()}

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.pos = self.INIT + self.rng.normal(0, 1e-4, 3)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action[:3], dtype=float), -1, 1)
        self.pos = np.clip(self.pos + 0.05 * 0.8 * a + self.rng.normal(0, 2e-4, 3), self.LO, self.HI)
        reward = 0.0 if np.linalg.norm(self.pos - self.goal) < 0.05 else -1.0
        return self._obs(), reward, False, False, {}

    def close(self):
        pass
