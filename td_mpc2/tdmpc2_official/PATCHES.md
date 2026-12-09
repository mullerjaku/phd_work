# Vendored TD-MPC2

Source: https://github.com/nicklashansen/tdmpc2, commit 332f19e4aba4bffe2dc736f45ea7f7bdc585903a (MIT license, see LICENSE).
Copied files: `tdmpc2.py`, `common/{__init__,buffer,init,layers,math,scale,seed,world_model}.py`.
The algorithm is NOT modified. All patches are marked `# PATCH` and only concern the device:

1. `tdmpc2.py`, `common/buffer.py`, `common/scale.py`: device from env var `TDMPC2_DEVICE`
   (default `cpu`; `cuda` or `mps` possible) instead of hard-coded `cuda:0`.
2. `tdmpc2.py`: Adam `capturable=True` only on CUDA (otherwise an error on CPU).
3. `tdmpc2.py`: `torch.compiler.cudagraph_mark_step_begin()` only when `cfg.compile=True`.
4. `common/buffer.py`: `torch.cuda.mem_get_info()` only on CUDA (replay buffer then lives in CPU memory).

Not copied: hydra config parser, logger (wandb), trainers, envs. The config and the online
training loop are reimplemented in `td_mpc2/tdmpc2_run.py` (same logic as `trainer/online_trainer.py`).
