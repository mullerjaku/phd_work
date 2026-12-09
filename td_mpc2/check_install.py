"""
Checks the libraries needed by TD-MPC2 and runs one planning step + one update on random data
(no MuJoCo needed).   python td_mpc2/check_install.py
"""
import os
import sys
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "tdmpc2_official"))

NEED = {"torch": "2.5", "tensordict": "0.8", "torchrl": "0.8", "numpy": "", "gymnasium": "",
        "gymnasium_robotics": "", "mujoco": "", "matplotlib": ""}
missing = []
for mod, minv in NEED.items():
    try:
        m = importlib.import_module(mod)
        print(f"  OK   {mod:20s} {getattr(m, '__version__', '?'):12s} (need >= {minv or 'any'})")
    except Exception as e:
        missing.append(mod)
        print(f"  MISS {mod:20s} {type(e).__name__}: {e}")
if missing:
    sys.exit(f"\nMissing: {' '.join(missing)}  -> see td_mpc2/README.md")

import time
import torch
from tensordict.tensordict import TensorDict
from td_mpc2.tdmpc2_run import DEFAULTS, make_tdmpc2_cfg
from common.buffer import Buffer
from tdmpc2 import TDMPC2

cfg = dict(DEFAULTS, epochs=2, seed_steps=10)
tcfg = make_tdmpc2_cfg(cfg, seed=0)
agent, buf = TDMPC2(tcfg), Buffer(tcfg)
print("device:", agent.device, "| params: %.2fM" % (sum(p.numel() for p in agent.model.parameters()) / 1e6))
for ep in range(3):  # three fake episodes of 50 steps
    T = 51
    a = torch.rand(T, 3) * 2 - 1
    a[0] = float("nan")
    r = -torch.rand(T)
    r[0] = float("nan")
    term = torch.zeros(T)
    term[0] = float("nan")
    term[-1] = 1.0
    buf.add(TensorDict(obs=torch.rand(T, 9), action=a, reward=r, terminated=term, batch_size=(T,)))
t = time.perf_counter()
act = agent.act(torch.rand(9), t0=True)
t_act = time.perf_counter() - t
t = time.perf_counter()
info = agent.update(buf)
t_upd = time.perf_counter() - t
print(f"act -> {act.numpy().round(3)}  ({t_act*1000:.0f} ms, first call)")
print(f"update OK ({t_upd*1000:.0f} ms, first call), keys: {sorted(info.keys())[:5]} ...")
print("TD-MPC2 is ready.")
