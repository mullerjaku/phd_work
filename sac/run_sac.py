"""
Run the SAC + RND baseline for all scenarios and seeds in parallel (resumable).
Results go to sac/sac_results/ (quick test: sac/sac_quick/); the ablation folder is not touched.

    python sac/run_sac.py --quick                 # smoke test: 2 seeds, 30 epochs -> sac/sac_quick/
    python sac/run_sac.py --workers 8             # 2 variants x 3 scenarios x 20 seeds -> sac/sac_results/
    python sac/run_sac.py --variants sac_rnd --scenarios combined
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
from sac.sac_rnd import VARIANTS as RND_VARIANTS  # noqa: E402
from sac.sac_her import VARIANTS as HER_VARIANTS  # noqa: E402

VARIANTS = {**RND_VARIANTS, **HER_VARIANTS}


def script_for(variant):
    return "sac_her.py" if variant.startswith("sac_her") else "sac_rnd.py"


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
    ap.add_argument("--out", default=os.path.join(HERE, "sac_results"))
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--variants", nargs="+", default=["sac_rnd", "sac_rnd_frozen"], choices=list(VARIANTS))
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="parameter overrides passed to every run (see engine.DEFAULTS)")
    ap.add_argument("--quick", action="store_true",
                    help="tiny smoke test: 2 seeds, 30 epochs, change at 15, output to sac/sac_quick/")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--policy", default="sac", choices=["sac", "random"],
                    help="'random' only tests protocol and logging (no stable-baselines3 needed)")
    args = ap.parse_args()

    overrides = list(args.set)
    if args.quick:
        args.seeds = "0-1"
        overrides = ["epochs=30", "change_epoch=15"] + overrides
        if args.out == os.path.join(HERE, "sac_results"):
            args.out = os.path.join(HERE, "sac_quick")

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
        cmd = [sys.executable, os.path.join(HERE, script_for(var)), "--scenario", sc, "--variant", var,
               "--seed", str(seed), "--out", run_dir]
        cmd += ["--policy", args.policy]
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
