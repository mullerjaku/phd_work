"""
Speed benchmark of TD-MPC2 on this machine: time of one action (MPPI planning) and one
update, on random data (no MuJoCo). Use it to choose device / threads / planning size.

    python td_mpc2/bench_speed.py                                  # official settings, CPU, 1 thread
    python td_mpc2/bench_speed.py --threads 4
    python td_mpc2/bench_speed.py --device mps
    python td_mpc2/bench_speed.py --samples 256 --iterations 4     # smaller planning (deviation from official)
    python td_mpc2/bench_speed.py --compile                        # torch.compile (may fail on macOS CPU)
"""
import os
import sys
import time
import argparse

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--samples", type=int, default=512)
ap.add_argument("--iterations", type=int, default=6)
ap.add_argument("--model-size", type=int, default=1)
ap.add_argument("--compile", action="store_true")
ap.add_argument("--n", type=int, default=30, help="timed repetitions")
ap.add_argument("--no-mpc", action="store_true", help="act with the policy prior only (no MPPI planning)")
ap.add_argument("--json", action="store_true", help="print one JSON line (used by bench_sweep.py)")
args = ap.parse_args()
os.environ["TDMPC2_DEVICE"] = args.device

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "tdmpc2_official"))

import torch  # noqa: E402
from tensordict.tensordict import TensorDict  # noqa: E402
from td_mpc2.tdmpc2_run import DEFAULTS, make_tdmpc2_cfg  # noqa: E402
from common.buffer import Buffer  # noqa: E402
from tdmpc2 import TDMPC2  # noqa: E402

torch.set_num_threads(args.threads)
cfg = dict(DEFAULTS, epochs=50, num_samples=args.samples, iterations=args.iterations,
           num_elites=min(64, args.samples // 4), model_size=args.model_size, compile=args.compile, mpc=not args.no_mpc)
tcfg = make_tdmpc2_cfg(cfg, seed=0)
agent, buf = TDMPC2(tcfg), Buffer(tcfg)
for _ in range(20):
    T = 101
    a = torch.rand(T, 3) * 2 - 1
    r = -torch.rand(T)
    term = torch.zeros(T)
    a[0] = r[0] = term[0] = float("nan")
    buf.add(TensorDict(obs=torch.rand(T, 9), action=a, reward=r, terminated=term, batch_size=(T,)))


def timeit(fn, n):
    for _ in range(3):           # warm-up (and compilation)
        fn()
    if args.device == "mps":
        torch.mps.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    if args.device == "mps":
        torch.mps.synchronize()
    return (time.perf_counter() - t) / n * 1000


obs = torch.rand(9)
t_act = timeit(lambda: agent.act(obs, t0=False), args.n)
t_upd = timeit(lambda: agent.update(buf), args.n)
per_step = t_act + t_upd
if args.json:
    import json
    print("JSON " + json.dumps(dict(act_ms=t_act, update_ms=t_upd, step_ms=per_step)))
    sys.exit(0)
print(f"device={args.device} threads={args.threads} samples={args.samples} iterations={args.iterations} "
      f"model_size={args.model_size} compile={args.compile}")
print(f"  act    {t_act:7.1f} ms")
print(f"  update {t_upd:7.1f} ms")
print(f"  -> one failed epoch (199 steps) ~ {199 * per_step / 1000:5.1f} s, "
      f"200 epochs of failures ~ {200 * 199 * per_step / 3600e3:4.1f} h (upper bound)")
