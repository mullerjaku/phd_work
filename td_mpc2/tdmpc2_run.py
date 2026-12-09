"""
TD-MPC2 baseline (Hansen, Su & Wang, ICLR 2024): latent world model + MPPI planning.
The official implementation is vendored in td_mpc2/tdmpc2_official (device patches only).

    python td_mpc2/tdmpc2_run.py --scenario goal --seed 0 --out td_mpc2/test
    python td_mpc2/tdmpc2_run.py --scenario wm --seed 0 --out td_mpc2/render --render
    TDMPC2_DEVICE=mps python td_mpc2/tdmpc2_run.py ...      # Apple GPU (default: cpu)

One variant, 'tdmpc2': goal coordinates in the observation (as SAC + HER) and exactly the
reward of Meta-World reach / reach-wall (v2), the benchmark TD-MPC2 was evaluated on:
    reward = 10 * tolerance(||gripper - goal||, bounds=(0, 0.05),
                            margin=||gripper_at_epoch_start - goal||, sigmoid='long_tail')
Reaching the goal ends the epoch, but is non-terminal for TD-MPC2 (episodic=False),
as in Meta-World (see tdmpc2_env.py).

Protocol identical to the engine / SAC baselines (env, walls, shield, goal sequence,
change, rotation, logging). Training loop = official trainer/online_trainer.py:
random actions for the first seed_steps steps, then seed_steps pretraining updates,
then one update per environment step.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import json
import time
import random
import argparse
import dataclasses
import traceback
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OFFICIAL = os.path.join(HERE, "tdmpc2_official")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ablation.engine import SCENARIOS  # noqa: E402

VARIANTS = {
    "tdmpc2": "TD-MPC2, Meta-World reach reward, goal coordinates, online learning",
}

DEFAULTS = dict(
    # protocol (identical to ablation/engine.py, sac_rnd.py, sac_her.py)
    epochs=200, change_epoch=100, epoch_steps=200, reach_tol=0.05, wm_delta=0.05,
    r_step=-1.0, r_reach=0.0, r_block=-1.0, safety_filter="oracle", dt=0.04,
    block_mode="shield", n_shield=1000, r_shield=-1.0,
    r_shield_tdmpc2=0.0,   # Meta-World reward has no penalty term; set e.g. -1 to penalise shielded actions
    # TD-MPC2
    model_size=1,          # 1 / 5 / 19 / 48 / 317 M parameters (paper default 5; 1 is much faster on CPU)
    seed_steps=1000,       # official: max(1000, 5 * episode_length) = 1000
    horizon=3, num_samples=512, iterations=6, num_elites=64, num_pi_trajs=24,  # official MPPI settings
    batch_size=256, mpc=True, compile=False,
)

# official config.yaml defaults (training / architecture); model_size overrides the sizes
OFFICIAL_CFG = dict(
    obs="state", episodic=False, batch_size=256, reward_coef=0.1, value_coef=0.1, termination_coef=1,
    consistency_coef=20, rho=0.5, lr=3e-4, enc_lr_scale=0.3, grad_clip_norm=20, tau=0.01,
    discount_denom=5, discount_min=0.95, discount_max=0.995, buffer_size=1_000_000,
    mpc=True, iterations=6, num_samples=512, num_elites=64, num_pi_trajs=24, horizon=3,
    min_std=0.05, max_std=2, temperature=0.5, log_std_min=-10, log_std_max=2, entropy_coef=1e-4,
    num_bins=101, vmin=-10, vmax=10, num_enc_layers=2, enc_dim=256, num_channels=32, mlp_dim=512,
    latent_dim=512, task_dim=0, num_q=5, dropout=0.01, simnorm_dim=8, compile=False, seed=1,
    multitask=False,
)


def make_tdmpc2_cfg(cfg, seed):
    """Replacement of the official hydra parser (common/parser.py), same logic."""
    from common import MODEL_SIZE

    c = dict(OFFICIAL_CFG)
    for k in ("horizon", "num_samples", "iterations", "num_elites", "num_pi_trajs", "batch_size", "mpc", "compile"):
        c[k] = cfg[k]
    for k, v in MODEL_SIZE[int(cfg["model_size"])].items():
        c[k] = v
    c.update(
        model_size=int(cfg["model_size"]), seed=seed, task="fetchreach-walls", tasks=["fetchreach-walls"],
        obs_shape={"state": (9,)}, action_dim=3, episode_length=int(cfg["epoch_steps"]),
        seed_steps=int(cfg["seed_steps"]), steps=int(cfg["epochs"]) * int(cfg["epoch_steps"]),
        bin_size=(c["vmax"] - c["vmin"]) / (c["num_bins"] - 1),
    )
    fields = [(k, Any, dataclasses.field(default_factory=lambda v=v: v)) for k, v in c.items()]
    Config = dataclasses.make_dataclass("Config", fields)
    Config.get = lambda self, key, default=None: getattr(self, key, default)
    return Config()


def run(scenario, variant, seed, outdir, cfg, policy="tdmpc2"):
    cfg = dict(cfg)
    from td_mpc2.tdmpc2_env import TDMPC2ReachEnv

    random.seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    env = TDMPC2ReachEnv(scenario, seed, cfg, os.path.join(outdir, "epochs.csv"), variant=variant)
    E, C = cfg["epochs"], cfg["change_epoch"]

    if policy == "random":  # smoke test of the protocol without torch / TD-MPC2
        env.reset()
        rewards = []
        while env.epoch < E:
            _, r, term, trunc, _ = env.step(np.random.uniform(-1, 1, 3))
            rewards.append(r)
            if term or trunc:
                env.reset()
        env.close()
        return dict(runtime_s=time.time() - t0, policy="random", reward="metaworld_reach_v2",
                    mean_reward=float(np.mean(rewards)))

    if OFFICIAL not in sys.path:
        sys.path.insert(0, OFFICIAL)
    import torch
    from tensordict.tensordict import TensorDict
    from common.seed import set_seed
    from common.buffer import Buffer
    from tdmpc2 import TDMPC2

    torch.set_num_threads(int(os.environ.get("TDMPC2_THREADS", "1")))
    set_seed(seed)
    tcfg = make_tdmpc2_cfg(cfg, seed)
    agent = TDMPC2(tcfg)
    buffer = Buffer(tcfg)

    def to_td(obs, action=None, reward=None, terminated=None):
        obs = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        action = torch.full((3,), float("nan")) if action is None else action
        reward = torch.tensor(float("nan")) if reward is None else torch.tensor(float(reward))
        terminated = torch.tensor(float("nan")) if terminated is None else torch.tensor(float(terminated))
        return TensorDict(obs=obs, action=action.unsqueeze(0), reward=reward.unsqueeze(0),
                          terminated=terminated.unsqueeze(0), batch_size=(1,))

    step, pretrained, n_updates, n_skipped = 0, False, 0, 0
    obs, _ = env.reset()
    tds = [to_td(obs)]
    while env.epoch < E:
        learning = True
        # ---- act
        if step < tcfg.seed_steps:
            action = torch.from_numpy(np.random.uniform(-1, 1, 3).astype(np.float32))
        else:
            ts = time.perf_counter()
            action = agent.act(torch.as_tensor(obs, dtype=torch.float32), t0=len(tds) == 1,
                               eval_mode=not learning)
            env.note_latency((time.perf_counter() - ts) * 1000.0)
        obs, reward, terminated, truncated, info = env.step(action.numpy())
        tds.append(to_td(obs, action, reward, info["terminated"]))  # always False (Meta-World semantics)
        step += 1

        # ---- update (as online_trainer: seed_steps pretraining updates, then 1 per step)
        if learning and step >= tcfg.seed_steps and buffer.num_eps > 0:
            n = tcfg.seed_steps if not pretrained else 1
            if not pretrained:
                print(f"[{variant} seed {seed}] pretraining on seed data ({n} updates)...", flush=True)
            pretrained = True
            for _ in range(n):
                agent.update(buffer)
            n_updates += n

        # ---- end of epoch
        if terminated or truncated:
            if learning:
                # SliceSampler(strict_length=True) needs horizon+1 consecutive entries
                if len(tds) >= tcfg.horizon + 2:
                    buffer.add(torch.cat(tds))
                else:
                    n_skipped += 1
            obs, _ = env.reset()
            tds = [to_td(obs)]
            if env.epoch % 10 == 0:
                print(f"[{variant} seed {seed}] epoch {env.epoch}/{E}  env steps {step}  "
                      f"updates {n_updates}  {time.time() - t0:.0f}s", flush=True)
    env.close()
    return dict(runtime_s=time.time() - t0, policy="tdmpc2", reward="metaworld_reach_v2",
                env_steps=step, updates=n_updates, skipped_short_episodes=n_skipped,
                discount=float(agent.discount), device=str(agent.device),
                rotation_axis=env.axis.tolist(), rotation_angle_deg=float(np.rad2deg(env.angle)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True, choices=list(SCENARIOS))
    ap.add_argument("--variant", default="tdmpc2", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", default="tdmpc2", choices=["tdmpc2", "random"],
                    help="'random' only tests the protocol/logging without torch")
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
