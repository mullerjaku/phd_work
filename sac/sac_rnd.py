"""
SAC + RND baseline with the SAME information as the motivational engine.

    python sac/sac_rnd.py --scenario wm --seed 0 --out sac/sac_results/wm/sac_rnd/seed_000
    python sac/sac_rnd.py --scenario goal --seed 0 --variant sac_rnd_frozen --out ...
    python sac/sac_rnd.py --scenario combined --seed 0 --out sac/sac_render --render   # with viewer

Variants
    sac_rnd         learns online during all 200 epochs (adaptive RL baseline)
    sac_rnd_frozen  learns during epochs 0..change_epoch-1, then the policy is frozen
                    (no further learning after the change - "pre-trained controller"
                    in the spirit of Moon et al. 2026)

What the agent gets (same as the engine, see env_wrapper.py):
    observation : perceptual state [d_goal, d_glass, reached] (+ gripper position, see --set obs=)
                  stacked over the last k steps (default k=3)
    reward      : -1 per step, 0 when the goal is reached (effectance event, episode ends)
                  + beta * normalised RND prediction error of the perceptual state
    no goal coordinates, no dense distance reward, no knowledge of the change.

Requires: stable-baselines3 (pip install stable-baselines3) + the engine's dependencies.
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

from sac.env_wrapper import AblationReachEnv  # noqa: E402
from ablation.engine import SCENARIOS  # noqa: E402

VARIANTS = {
    "sac_rnd": "SAC + RND, online learning during the whole run",
    "sac_rnd_frozen": "SAC + RND, policy frozen after the change epoch",
    "sac_rnd_dir": "SAC + RND + direction to the goal in the observation, online learning",
    "sac_rnd_dir_frozen": "SAC + RND + direction to the goal, policy frozen after the change epoch",
}
DIR_VARIANTS = ("sac_rnd_dir", "sac_rnd_dir_frozen")

DEFAULTS = dict(
    # protocol (identical to ablation/engine.py)
    epochs=200, change_epoch=100, epoch_steps=200, reach_tol=0.05, wm_delta=0.05,
    # observation
    obs="pos+perception",   # 'pos+perception' (gripper position + perception) | 'perception'
    frame_stack=3,
    # reward
    r_step=-1.0, r_reach=0.0,   # sparse FetchReach reward: -1 per step, 0 when the goal is reached
    r_block=-1.0,               # reward of an action rejected by the safety filter (worst step reward)
    # safety filter (same as the engine): reject actions whose segment end-effector -> predicted
    # point crosses a wall or leaves the workspace. 'linear' | 'oracle' | 'none'
    safety_filter="oracle", dt=0.04,  # oracle: walls detected with the true (possibly rotated) mapping
    # what happens with a blocked action: 'shield' = execute the closest valid action
    # (engine-like, robot never stuck) + extra penalty r_shield; 'stay' = not executed, robot stays
    block_mode="shield", n_shield=1000, r_shield=-1.0,
    beta_rnd=0.01,              # small RND bonus (v1 used +1/0 with beta=0.1 -> agent avoided the goal)
    # SAC (stable-baselines3 defaults unless noted)
    learning_rate=3e-4, buffer_size=1_000_000, batch_size=256, tau=0.005, gamma=0.98,  # gamma as in RL Zoo for Fetch
    learning_starts=1000, train_freq=1, gradient_steps=1, ent_coef="auto", net_arch=[256, 256],
)


def run(scenario, variant, seed, outdir, cfg, policy="sac"):
    random.seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    if variant in DIR_VARIANTS:
        cfg["obs"] = "pos+perception+dir"
    csv_path = os.path.join(outdir, "epochs.csv")
    env = AblationReachEnv(scenario, seed, cfg, csv_path, variant=variant)
    E, C = cfg["epochs"], cfg["change_epoch"]

    if policy == "random":  # smoke test of the protocol without stable-baselines3
        obs, _ = env.reset()
        while env.epoch < E:
            obs, r, term, trunc, _ = env.step(env.action_space.sample())
            if term or trunc:
                obs, _ = env.reset()
        env.close()
        return dict(runtime_s=time.time() - t0, policy="random")

    import torch
    from stable_baselines3 import SAC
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
        "MlpPolicy", venv, seed=seed, verbose=0, device="cpu",
        learning_rate=cfg["learning_rate"], buffer_size=cfg["buffer_size"], batch_size=cfg["batch_size"],
        tau=cfg["tau"], gamma=cfg["gamma"], learning_starts=cfg["learning_starts"],
        train_freq=cfg["train_freq"], gradient_steps=cfg["gradient_steps"], ent_coef=cfg["ent_coef"],
        policy_kwargs=dict(net_arch=list(cfg["net_arch"])),
    )
    max_steps = E * cfg["epoch_steps"] + 10
    model.learn(total_timesteps=max_steps, callback=EpochStop())

    if variant.endswith("_frozen") and env.epoch < E:
        # no more learning: deterministic policy, no RND updates
        env.learning = False
        obs = model._last_obs
        while env.epoch < E:
            t = time.perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            env.note_latency((time.perf_counter() - t) * 1000.0)
            obs, _, _, _ = venv.step(action)

    venv.close()
    return dict(runtime_s=time.time() - t0, rotation_axis=env.axis.tolist(),
                rotation_angle_deg=float(np.rad2deg(env.angle)), policy="sac")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True, choices=list(SCENARIOS))
    ap.add_argument("--variant", default="sac_rnd", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", default="sac", choices=["sac", "random"],
                    help="'random' only tests the protocol/logging without stable-baselines3")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--render", action="store_true",
                    help="show the MuJoCo simulation window (slower; use for a single run, not with run_sac.py)")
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
