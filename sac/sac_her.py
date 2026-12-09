"""
SAC + HER baseline (goal-conditioned RL with privileged goal coordinates).

    python sac/sac_her.py --scenario wm --seed 0 --out sac/sac_results_her/wm/sac_her/seed_000
    python sac/sac_her.py --scenario combined --seed 0 --out sac/sac_render_her --render

Variants
    sac_her         learns online during all 200 epochs
    sac_her_frozen  learns during epochs 0..change_epoch-1, then the policy is frozen

Protocol identical to the engine / SAC + RND (env, walls, safety filter, goal sequence,
change, rotation, logging). Differences to SAC + RND: the agent gets the GOAL
COORDINATES (desired_goal) and Hindsight Experience Replay (Andrychowicz et al. 2017),
no RND. Hyperparameters follow RL Zoo for FetchReach (SAC + HER).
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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ablation.engine import SCENARIOS  # noqa: E402

VARIANTS = {
    "sac_her": "SAC + HER with goal coordinates, online learning during the whole run",
    "sac_her_frozen": "SAC + HER with goal coordinates, policy frozen after the change epoch",
}

DEFAULTS = dict(
    # protocol (identical to ablation/engine.py and sac_rnd.py)
    epochs=200, change_epoch=100, epoch_steps=200, reach_tol=0.05, wm_delta=0.05,
    # reward / safety filter (same as sac_rnd.py)
    r_step=-1.0, r_reach=0.0, r_block=-1.0, safety_filter="oracle", dt=0.04,
    # what happens with a blocked action: 'shield' = execute the closest valid action
    # (engine-like, robot never stuck) + extra penalty r_shield; 'stay' = not executed, robot stays
    block_mode="shield", n_shield=1000, r_shield=-1.0,
    # HER
    n_sampled_goal=4, goal_selection_strategy="future",
    # SAC (RL Zoo, FetchReach SAC+HER)
    learning_rate=1e-3, buffer_size=1_000_000, batch_size=256, tau=0.005, gamma=0.95,
    learning_starts=1000, train_freq=1, gradient_steps=1, ent_coef="auto", net_arch=[64, 64],
)


def run(scenario, variant, seed, outdir, cfg, policy="sac"):
    from sac.her_env import HerReachEnv

    random.seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    env = HerReachEnv(scenario, seed, cfg, os.path.join(outdir, "epochs.csv"), variant=variant)
    E, C = cfg["epochs"], cfg["change_epoch"]

    if policy == "random":  # smoke test of the protocol without stable-baselines3
        env.reset()
        while env.epoch < E:
            _, _, term, trunc, _ = env.step(np.random.uniform(-1, 1, 3))
            if term or trunc:
                env.reset()
        env.close()
        return dict(runtime_s=time.time() - t0, policy="random")

    import torch
    from stable_baselines3 import SAC, HerReplayBuffer
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    venv = DummyVecEnv([lambda: env])
    stop_at = {"epoch": C if variant.endswith("_frozen") else E}

    class EpochStop(BaseCallback):
        def _on_step(self):
            t = time.perf_counter()
            self.model.predict(self.locals["new_obs"], deterministic=False)
            env.note_latency((time.perf_counter() - t) * 1000.0)
            return env.epoch < stop_at["epoch"]

    model = SAC(
        "MultiInputPolicy", venv, seed=seed, verbose=0, device="cpu",
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=cfg["n_sampled_goal"],
                                  goal_selection_strategy=cfg["goal_selection_strategy"],
                                  copy_info_dict=True),  # needed for the shield penalty
        learning_rate=cfg["learning_rate"], buffer_size=cfg["buffer_size"], batch_size=cfg["batch_size"],
        tau=cfg["tau"], gamma=cfg["gamma"], learning_starts=cfg["learning_starts"],
        train_freq=cfg["train_freq"], gradient_steps=cfg["gradient_steps"], ent_coef=cfg["ent_coef"],
        policy_kwargs=dict(net_arch=list(cfg["net_arch"])),
    )
    model.learn(total_timesteps=E * cfg["epoch_steps"] + 10, callback=EpochStop())

    if variant.endswith("_frozen") and env.epoch < E:
        env.learning = False
        obs = model._last_obs
        while env.epoch < E:
            t = time.perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            env.note_latency((time.perf_counter() - t) * 1000.0)
            obs, _, _, _ = venv.step(action)

    venv.close()
    return dict(runtime_s=time.time() - t0, rotation_axis=env.axis.tolist(),
                rotation_angle_deg=float(np.rad2deg(env.angle)), policy="sac_her")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True, choices=list(SCENARIOS))
    ap.add_argument("--variant", default="sac_her", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", default="sac", choices=["sac", "random"],
                    help="'random' only tests the protocol/logging without stable-baselines3")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--render", action="store_true", help="show the MuJoCo window (single runs only)")
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise SystemExit(f"Unknown parameter {k}")
        cfg[k] = v if isinstance(cfg[k], str) else json.loads(v)
    cfg["render"] = bool(args.render)

    os.makedirs(args.out, exist_ok=True)
    meta = dict(scenario=args.scenario, variant=args.variant, seed=args.seed, cfg=cfg, status="running",
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    meta_path = os.path.join(args.out, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    try:
        meta.update(run(args.scenario, args.variant, args.seed, args.out, cfg, args.policy), status="done")
    except Exception:
        meta.update(status="error", traceback=traceback.format_exc())
        print(meta["traceback"], file=sys.stderr)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    sys.exit(0 if meta["status"] == "done" else 1)


if __name__ == "__main__":
    main()
