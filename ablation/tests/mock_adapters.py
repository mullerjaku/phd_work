"""Numpy stand-ins for the torch modules, used ONLY for smoke tests."""
import numpy as np


def seed_torch(seed):
    pass


class _RND:
    def __init__(self, input_size, out=128, lr=1e-2):
        rng = np.random.default_rng(int(np.random.randint(1 << 30)))
        self.Wt = rng.normal(0, 1, (input_size, out))
        self.W1 = rng.normal(0, 0.3, (input_size, 64)); self.b1 = np.zeros(64)
        self.W2 = rng.normal(0, 0.3, (64, out)); self.b2 = np.zeros(out)
        self.lr = lr

    def compute_curiosity(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        h = np.maximum(0, x @ self.W1 + self.b1)
        return ((h @ self.W2 + self.b2 - x @ self.Wt) ** 2).mean(axis=1)

    def train_step(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        z = x @ self.W1 + self.b1; h = np.maximum(0, z)
        err = (h @ self.W2 + self.b2) - x @ self.Wt
        g = 2 * err / err.size
        gW2 = h.T @ g; gb2 = g.sum(0)
        gh = g @ self.W2.T * (z > 0)
        self.W2 -= self.lr * gW2; self.b2 -= self.lr * gb2
        self.W1 -= self.lr * (x.T @ gh); self.b1 -= self.lr * gh.sum(0)
        return float((err ** 2).mean())


def make_rnd(input_size):
    return _RND(input_size)


class LearnedWM:
    def __init__(self, limits_min, limits_max, lr=0.05):
        self.lo = np.asarray(limits_min, float); self.hi = np.asarray(limits_max, float)
        self.A = np.zeros((7, 3)); self.lr = lr

    def _f(self, s, a):
        return np.column_stack([s, a, np.ones(len(a))])

    def predict(self, pos, actions):
        actions = np.atleast_2d(actions)
        s = np.repeat(((np.asarray(pos) - self.lo) / (self.hi - self.lo))[None], len(actions), 0)
        out = np.clip(s + self._f(s, actions) @ self.A, 0, 1)
        return out * (self.hi - self.lo) + self.lo

    def train_step(self, pos, action, new_pos):
        s = ((np.asarray(pos) - self.lo) / (self.hi - self.lo))[None]
        s1 = ((np.asarray(new_pos) - self.lo) / (self.hi - self.lo))[None]
        f = self._f(s, np.asarray(action, float)[None])
        err = s + f @ self.A - s1
        self.A -= self.lr * f.T @ err
        return float((err ** 2).mean())
