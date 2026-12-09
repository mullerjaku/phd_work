"""Thin adapters around the torch-based modules (RND curiosity, learned world model).

The engine only talks to these two classes, so that the original modules in
``classes/`` stay untouched and candidate evaluation can be batched
(one forward pass for all 1000 candidates instead of 1000 single passes).
"""
import numpy as np
import torch
import torch.nn as nn

from classes.curiosity_class import RNDModule
from classes.world_model_class import WorldModel


def seed_torch(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def make_rnd(input_size):
    """Same module as in engine_goal_change.py (RND, D=128, Adam lr=1e-3)."""
    return RNDModule(input_size=input_size)


class LearnedWM:
    """Learned forward model s_{t+1} = WM(s_t, a_t), trained online at every executed step
    (identical set-up to engine_wm_change.py: Adam lr=3e-4, wd=1e-5, MSE on normalised coordinates)."""

    def __init__(self, limits_min, limits_max):
        self.device = torch.device("cpu")
        self.model = WorldModel().to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=3e-4, weight_decay=1e-5)
        self.crit = nn.MSELoss()
        self.lo = np.asarray(limits_min, dtype=float)
        self.hi = np.asarray(limits_max, dtype=float)

    def _norm(self, p):
        return (np.asarray(p, dtype=float) - self.lo) / (self.hi - self.lo)

    def predict(self, pos, actions):
        """pos: (3,), actions: (n,3) -> predicted positions (n,3) in world coordinates."""
        actions = np.atleast_2d(actions)
        s = torch.tensor(np.repeat(self._norm(pos)[None, :], len(actions), axis=0), dtype=torch.float32)
        a = torch.tensor(actions, dtype=torch.float32)
        with torch.no_grad():
            out = self.model(s, a).cpu().numpy()
        return out * (self.hi - self.lo) + self.lo

    def train_step(self, pos, action, new_pos):
        s = torch.tensor(self._norm(pos), dtype=torch.float32).unsqueeze(0)
        a = torch.tensor(np.asarray(action, dtype=float), dtype=torch.float32).unsqueeze(0)
        s1 = torch.tensor(self._norm(new_pos), dtype=torch.float32).unsqueeze(0)
        pred = self.model(s, a)
        loss = self.crit(pred, s1)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss.item())
