"""
Run the multi-goal experiment (interest / competence) in parallel, resumable.

    python ablation_more_goals/run_mg.py --quick               # 2 seeds, 60 epochs -> ablation_more_goals/quick/
    python ablation_more_goals/run_mg.py --workers 8           # 3 variants x 20 seeds -> ablation_more_goals/results/
    python ablation_more_goals/run_mg.py --variants full no_interest --seeds 0-9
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

from ablation_more_goals.engine_mg import SCENARIOS  # noqa: E402
VARIANTS = ["full", "no_interest", "no_competence"]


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
    meta = os.path.join(run_dir, "meta.json")
    if not os.path.exists(meta):
        return None
    try:
        with open(meta) as f:
            return json.load(f).get("status")
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--scenarios", nargs="+", default=["goal"], choices=list(SCENARIOS))
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="parameter overrides passed to every run (see engine.DEFAULTS)")
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 seeds, 60 epochs, change at 30, output to ablation_more_goals/quick/")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    overrides = list(args.set)
    if args.quick:
        args.seeds = "0-1"
        overrides = ["epochs=60", "change_epoch=30"] + overrides
        if args.out == os.path.join(HERE, "results"):
            args.out = os.path.join(HERE, "quick")

    jobs = []
    for sc in args.scenarios:
        for var in args.variants:
            for seed in parse_seeds(args.seeds):
                run_dir = os.path.join(args.out, sc, var, f"seed_{seed:03d}")
                if status_of(run_dir) == "done":
                    continue
                jobs.append((sc, var, seed, run_dir))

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
        cmd = [sys.executable, os.path.join(HERE, "engine_mg.py"), "--scenario", sc, "--variant", var,
               "--seed", str(seed), "--out", run_dir]
        if overrides:
            cmd += ["--set"] + overrides
        t0 = time.time()
        with open(os.path.join(run_dir, "log.txt"), "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=run_dir)
        return job, rc, time.time() - t0

    t_start = time.time()
    done = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(launch, j) for j in jobs]
        try:
            for fut in as_completed(futures):
                (sc, var, seed, run_dir), rc, dur = fut.result()
                done += 1
                failed += rc != 0
                elapsed = time.time() - t_start
                eta = elapsed / done * (len(jobs) - done)
                flag = "OK " if rc == 0 else "ERR"
                print(f"[{done:4d}/{len(jobs)}] {flag} {sc:8s} {var:16s} seed={seed:3d} "
                      f"{dur/60:5.1f} min | elapsed {elapsed/3600:5.2f} h | ETA {eta/3600:5.2f} h", flush=True)
        except KeyboardInterrupt:
            print("Interrupted - finished runs are kept, rerun the same command to resume.")
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    print(f"Finished: {done - failed} ok, {failed} failed. Failed runs: see <run>/log.txt and meta.json")


if __name__ == "__main__":
    main()
