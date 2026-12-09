"""
Run the novelty-only baseline in the unified engine (3 scenarios x 20 seeds, parallel, resumable).

    python novelty_test/run_novelty.py                    # all: goal, wm, combined, seeds 0-19
    python novelty_test/run_novelty.py --workers 4
    python novelty_test/run_novelty.py --scenarios goal --seeds 0-4
    python novelty_test/run_novelty.py --variant novelty_only_svr --scenarios goal   # fixed SVR UM
    python novelty_test/run_novelty.py --quick            # 1 run, 30 epochs, change at 15 (check)

Output: novelty_test/results/<scenario>/novelty_only/seed_XXX/{epochs.csv, meta.json}
(same layout as ablation_results/, so the same analysis scripts can be used).
Finished runs (status "done") are skipped; failed runs are retried.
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
ENGINE = os.path.join(HERE, "engine_novelty.py")


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def done(outdir):
    try:
        with open(os.path.join(outdir, "meta.json")) as f:
            return json.load(f).get("status") == "done"
    except Exception:
        return False


def run_one(scenario, seed, outroot, extra, variant):
    out = os.path.join(outroot, scenario, variant, f"seed_{seed:03d}")
    if done(out):
        return scenario, seed, "skip", 0.0
    os.makedirs(out, exist_ok=True)
    t = time.time()
    cmd = [sys.executable, ENGINE, "--scenario", scenario, "--variant", variant,
           "--seed", str(seed), "--out", out] + (["--set", *extra] if extra else [])
    with open(os.path.join(out, "stdout.txt"), "w") as log:
        r = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return scenario, seed, "done" if r.returncode == 0 else "ERROR", time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=["goal", "wm", "combined"])
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--variant", default="novelty_only", choices=["novelty_only", "novelty_only_svr", "novelty_only_gb", "novelty_only_mlp"],
                    help="fixed UM: novelty_only = Linear Regression, _svr = SVR, _gb = Gradient Boosting, _mlp = MLP")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    extra = []
    if args.quick:
        args.scenarios, args.seeds, args.out = ["goal"], "0", os.path.join(HERE, "quick")
        extra = ["epochs=30", "change_epoch=15"]
    jobs = [(sc, sd) for sc in args.scenarios for sd in parse_seeds(args.seeds)]
    print(f"{args.variant}: {len(jobs)} runs, {args.workers} workers -> {args.out}")
    t0, n_err = time.time(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, sc, sd, args.out, extra, args.variant) for sc, sd in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            sc, sd, st, dt = f.result()
            n_err += st == "ERROR"
            print(f"[{i}/{len(jobs)}] {sc:8s} seed {sd:2d}  {st:5s} {dt:6.1f} s")
    print(f"finished in {(time.time() - t0) / 60:.1f} min, errors: {n_err}")
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()
