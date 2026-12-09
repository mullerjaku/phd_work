"""
Speed tests of TD-MPC2 settings on this machine. Each setting runs bench_speed.py in its own
process (random data, no MuJoCo). The output is a table: time of one action, one update and one
step, and an estimate of the full run (3 scenarios x 20 seeds).

    python td_mpc2/bench_sweep.py              # all tests (~5-10 min)
    python td_mpc2/bench_sweep.py --part A     # A = official settings: device / threads / compile
    python td_mpc2/bench_sweep.py --part B     # B = parallel runs (workers) with the best setting from A
    python td_mpc2/bench_sweep.py --part C     # C = smaller planning (NOT the official setting, for comparison)

Results also go to td_mpc2/bench_results.csv.
"""
import os
import re
import sys
import csv
import json
import time
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "bench_speed.py")
STEPS_PER_RUN = 19_000     # env steps of one 200-epoch run (measured in the quick-goal test: 18-19k)
N_RUNS = 60                # 3 scenarios x 20 seeds


def run_one(args, env_extra=None, n=30, timeout=600):
    env = dict(os.environ)
    env.update(env_extra or {})
    cmd = [sys.executable, BENCH, "--json", "--n", str(n)] + args
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    m = re.search(r"^JSON (.*)$", out.stdout, re.M)
    if not m:
        err = (out.stderr or out.stdout).strip().splitlines()
        return None, err[-1][:120] if err else "no output"
    return json.loads(m.group(1)), ""


def run_parallel(k, args, n=30, timeout=900):
    """k identical processes at once -> mean per-process step time."""
    env = dict(os.environ)
    cmd = [sys.executable, BENCH, "--json", "--n", str(n)] + args
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
             for _ in range(k)]
    res = []
    for p in procs:
        try:
            so, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            continue
        m = re.search(r"^JSON (.*)$", so, re.M)
        if m:
            res.append(json.loads(m.group(1)))
    if not res:
        return None
    return {key: sum(r[key] for r in res) / len(res) for key in res[0]}


def estimate(step_ms, workers):
    run_h = STEPS_PER_RUN * step_ms / 3.6e6
    return run_h, run_h * N_RUNS / workers


ROWS = []


def report(part, name, r, workers=1, note=""):
    if r is None:
        print(f"  {name:42s}  FAILED  {note}")
        ROWS.append(dict(part=part, setting=name, workers=workers, note=note))
        return
    run_h, all_h = estimate(r["step_ms"], workers)
    print(f"  {name:42s} act {r['act_ms']:7.1f} ms  update {r['update_ms']:6.1f} ms  step {r['step_ms']:7.1f} ms"
          f"  | 1 run ~{run_h:4.1f} h | 60 runs ~{all_h / 24:4.1f} days ({workers} workers) {note}", flush=True)
    ROWS.append(dict(part=part, setting=name, workers=workers, act_ms=round(r["act_ms"], 1),
                     update_ms=round(r["update_ms"], 1), step_ms=round(r["step_ms"], 1),
                     run_h=round(run_h, 2), all_runs_days=round(all_h / 24, 2), note=note))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["A", "B", "C", "all"], default="all")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    t0 = time.time()
    best = ("cpu, 1 thread", ["--device", "cpu", "--threads", "1"], 1e9)

    if args.part in ("A", "all"):
        print("\nA) Official settings (512 samples, 6 iterations, model 1M), one run at a time")
        tests = [
            ("cpu, 1 thread (current default)", ["--device", "cpu", "--threads", "1"]),
            ("cpu, 2 threads", ["--device", "cpu", "--threads", "2"]),
            ("cpu, 4 threads", ["--device", "cpu", "--threads", "4"]),
            ("mps (Apple GPU)", ["--device", "mps", "--threads", "1"]),
            ("cpu, 1 thread, torch.compile", ["--device", "cpu", "--threads", "1", "--compile"]),
            ("cpu, 4 threads, torch.compile", ["--device", "cpu", "--threads", "4", "--compile"]),
            ("mps, torch.compile", ["--device", "mps", "--threads", "1", "--compile"]),
        ]
        for name, a in tests:
            r, err = run_one(a, n=args.n)
            report("A", name, r, note=err)
            if r and r["step_ms"] < best[2]:
                best = (name, a, r["step_ms"])
        print(f"  -> fastest official setting: {best[0]}")

    if args.part in ("B", "all"):
        name, a, _ = best
        threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 1
        print(f"\nB) Parallel runs with '{name}' (all runs of the experiment are independent)")
        for k in (1, 2, 3, 4, 6):
            if a[1] == "cpu" and k * threads > 10:
                continue
            r = run_parallel(k, a, n=args.n)
            report("B", f"{name}, {k} at once", r, workers=k)
        if a[1] != "cpu" or threads > 1:
            print("  (same with cpu, 1 thread for comparison)")
            for k in (2, 4):
                r = run_parallel(k, ["--device", "cpu", "--threads", "1"], n=args.n)
                report("B", f"cpu, 1 thread, {k} at once", r, workers=k)

    if args.part in ("C", "all"):
        name, a, _ = best
        print(f"\nC) Smaller planning with '{name}'  (deviates from the official TD-MPC2 settings!)")
        for label, extra in [("256 samples, 6 iterations", ["--samples", "256"]),
                             ("512 samples, 4 iterations", ["--iterations", "4"]),
                             ("256 samples, 4 iterations", ["--samples", "256", "--iterations", "4"]),
                             ("128 samples, 3 iterations", ["--samples", "128", "--iterations", "3"]),
                             ("no planning (policy prior only)", ["--no-mpc"]),
                             ("model 5M (paper size), official planning", ["--model-size", "5"])]:
            r, err = run_one(a + extra, n=args.n)
            report("C", label, r, note=err)

    out = os.path.join(HERE, "bench_results.csv")
    keys = ["part", "setting", "workers", "act_ms", "update_ms", "step_ms", "run_h", "all_runs_days", "note"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(ROWS)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Table saved to {out}")
    print("Estimates assume ~19k environment steps per run (fewer when the agent succeeds quickly).")


if __name__ == "__main__":
    main()
