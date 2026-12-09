"""
Run the TD-MPC2 baseline (Meta-World reach reward) for all scenarios and seeds in parallel
(resumable: finished runs are skipped). Results go only to td_mpc2/.

    python td_mpc2/run_tdmpc2.py --quick --workers 3          # 3 scenarios x 1 seed, 30 epochs -> td_mpc2/quick/
    python td_mpc2/run_tdmpc2.py --workers 4                  # 3 scenarios x 20 seeds -> td_mpc2/results/
    python td_mpc2/run_tdmpc2.py --scenarios wm --seeds 0-9
    python td_mpc2/run_tdmpc2.py --quick --policy random      # protocol test without torch
    python td_mpc2/run_tdmpc2.py --quick-goal                 # goal change only, seed 0, full 200 epochs (change 100) -> td_mpc2/quick_goal/
"""
import os
import sys
import json
import time
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from ablation.engine import SCENARIOS  # noqa: E402
from td_mpc2.tdmpc2_run import VARIANTS  # noqa: E402


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def status_of(run_dir):
    try:
        with open(os.path.join(run_dir, "meta.json")) as f:
            return json.load(f).get("status")
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--variants", nargs="+", default=["tdmpc2"], choices=list(VARIANTS))
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="overrides passed to every run (see tdmpc2_run.DEFAULTS)")
    ap.add_argument("--quick", action="store_true",
                    help="quick test: seed 0, 30 epochs, change at 15, output td_mpc2/quick/")
    ap.add_argument("--quick-goal", action="store_true",
                    help="one test of the goal position change: seed 0, full protocol (200 epochs, change at 100), "
                         "output td_mpc2/quick_goal/")
    ap.add_argument("--policy", default="tdmpc2", choices=["tdmpc2", "random"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    overrides = list(args.set)
    if args.quick:
        args.seeds = "0" if args.seeds == "0-19" else args.seeds
        overrides = ["epochs=30", "change_epoch=15"] + overrides
    if args.quick_goal:
        args.scenarios = ["goal"]
        args.seeds = "0" if args.seeds == "0-19" else args.seeds
    if args.out is None:
        args.out = os.path.join(HERE, "quick" if args.quick else "quick_goal" if args.quick_goal else "results")

    jobs = [(sc, var, seed, os.path.join(args.out, sc, var, f"seed_{seed:03d}"))
            for sc in args.scenarios for var in args.variants for seed in parse_seeds(args.seeds)]
    jobs = [j for j in jobs if status_of(j[3]) != "done"]
    print(f"{len(jobs)} runs to do -> {args.out}  (workers={args.workers})")
    if args.dry_run or not jobs:
        for j in jobs[:20]:
            print("  ", j)
        return

    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[v] = "1"
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")

    def launch(job):
        sc, var, seed, run_dir = job
        os.makedirs(run_dir, exist_ok=True)
        cmd = [sys.executable, os.path.join(HERE, "tdmpc2_run.py"), "--scenario", sc, "--variant", var,
               "--seed", str(seed), "--out", run_dir, "--policy", args.policy]
        if overrides:
            cmd += ["--set"] + overrides
        t0 = time.time()
        with open(os.path.join(run_dir, "log.txt"), "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=run_dir)
        return job, rc, time.time() - t0

    t_start, done, failed = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(launch, j) for j in jobs]
        try:
            for fut in as_completed(futures):
                (sc, var, seed, run_dir), rc, dur = fut.result()
                done += 1
                failed += rc != 0
                elapsed = time.time() - t_start
                eta = elapsed / done * (len(jobs) - done)
                print(f"[{done:4d}/{len(jobs)}] {'OK ' if rc == 0 else 'ERR'} {sc:8s} {var:20s} seed={seed:3d} "
                      f"{dur/60:5.1f} min | elapsed {elapsed/3600:5.2f} h | ETA {eta/3600:5.2f} h", flush=True)
        except KeyboardInterrupt:
            print("Interrupted - finished runs are kept, rerun the same command to resume.")
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    print(f"Finished: {done - failed} ok, {failed} failed. Failed runs: see <run>/log.txt and meta.json")


if __name__ == "__main__":
    main()
