"""
Fixed reaching controller (classical industrial-robot baseline), simulated with the same
protocol as the engine and the RL baselines (FetchReach with walls, 200 epochs x max 200 steps,
change at epoch 100, same goal sequence and rotation per seed, same safety layer, same logging).

Controller (no learning, no adaptation):
    a_t = clip((g - p_t) / step_scale, -1, 1),      step_scale = 0.05 m
i.e. a Cartesian straight-line servo towards the target, using the NOMINAL action mapping of the
workcell (FetchReach moves the end effector by 0.05 m * a per step). It receives the target
coordinates every epoch (best case for a classical controller: the target position is given,
as by a vision system), but its kinematic mapping and its motion strategy never change.
Requested actions that violate the wall / workspace constraints are handled by the same safety
layer as for the RL baselines (closest admissible action among 1000 random candidates).

    python fixed_controller/fixed_controller.py --all --workers 4          # 3 scenarios x 20 seeds
    python fixed_controller/fixed_controller.py --scenario goal --seed 0   # one run
    python fixed_controller/fixed_controller.py --scenario goal --seed 0 --render

Output: fixed_controller/results/<scenario>/fixed/seed_XXX/{epochs.csv, meta.json}
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import json
import time
import random
import argparse
import traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SCENARIOS = ["goal", "wm", "combined"]
DEFAULTS = dict(
    # protocol (identical to ablation/engine.py, sac_her.py, tdmpc2_run.py)
    epochs=200, change_epoch=100, epoch_steps=200, reach_tol=0.05, wm_delta=0.05,
    r_step=-1.0, r_reach=0.0, r_block=-1.0, safety_filter="oracle", dt=0.04,
    block_mode="shield", n_shield=1000, r_shield=-1.0,
    # controller
    step_scale=0.05,       # FetchReach: end-effector displacement per step = 0.05 m * action
)


def run(scenario, seed, outdir, cfg):
    from sac.env_wrapper import AblationReachEnv

    random.seed(seed)
    np.random.seed(seed)
    cfg = dict(cfg)
    cfg.update(obs="pos+perception", frame_stack=1, beta_rnd=0.0)
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    env = AblationReachEnv(scenario, seed, cfg, os.path.join(outdir, "epochs.csv"), variant="fixed")
    env.learning = False
    E = cfg["epochs"]
    env.reset()
    while env.epoch < E:
        ts = time.perf_counter()
        a = np.clip((env.goal - env.pos) / cfg["step_scale"], -1.0, 1.0)   # nominal mapping, never updated
        env.note_latency((time.perf_counter() - ts) * 1000.0)
        _, _, reached, truncated, _ = env.step(a)
        if reached or truncated:
            env.reset()
    env.close()
    return dict(runtime_s=time.time() - t0, rotation_axis=env.axis.tolist(),
                rotation_angle_deg=float(np.rad2deg(env.angle)), policy="fixed_servo")


def one(scenario, seed, out_root, cfg, render=False):
    outdir = os.path.join(out_root, scenario, "fixed", f"seed_{seed:03d}")
    cfg = dict(cfg, render=bool(render))
    meta = dict(scenario=scenario, variant="fixed", seed=seed, cfg=cfg, status="running",
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(outdir, exist_ok=True)
    meta_path = os.path.join(outdir, "meta.json")
    json.dump(meta, open(meta_path, "w"), indent=2)
    try:
        meta.update(run(scenario, seed, outdir, cfg), status="done")
    except Exception:
        meta.update(status="error", traceback=traceback.format_exc())
        print(meta["traceback"], file=sys.stderr)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(meta, open(meta_path, "w"), indent=2)
    return scenario, seed, meta["status"], meta.get("runtime_s", 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="all scenarios and seeds 0-19")
    ap.add_argument("--scenario", choices=SCENARIOS, default="goal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="0-19", help="with --all")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise SystemExit(f"Unknown parameter {k}")
        cfg[k] = v if isinstance(cfg[k], str) else json.loads(v)

    if not args.all:
        print(one(args.scenario, args.seed, args.out, cfg, args.render))
        return
    a, b = (int(x) for x in args.seeds.split("-"))
    jobs = [(sc, s) for sc in SCENARIOS for s in range(a, b + 1)]
    print(f"{len(jobs)} runs -> {args.out} (workers={args.workers})", flush=True)
    failed = 0
    # 'spawn': fresh worker processes (forked workers hung on MetaCentrum)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(one, sc, s, args.out, cfg) for sc, s in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            sc, s, st, rt = f.result()
            failed += st != "done"
            print(f"[{k:3d}/{len(jobs)}] {st:5s} {sc:8s} seed={s:2d} {rt:6.1f}s", flush=True)
    print(f"Finished, {failed} failed.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
