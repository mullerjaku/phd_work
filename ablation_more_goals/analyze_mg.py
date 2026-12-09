"""
Analysis of the multi-goal experiment (interest / competence ablation).

    python ablation_more_goals/analyze_mg.py                       # results/
    python ablation_more_goals/analyze_mg.py --results ablation_more_goals/quick
    python ablation_more_goals/analyze_mg.py --scenario wm          # -> results/analysis_wm/

Outputs (in <results>/analysis):
    summary.csv / report.md     per-variant metrics (median [IQR] over seeds) + Mann-Whitney vs full
    fig_selection.png/.pdf      share of epochs in which each target was selected (moving window)
    fig_success_goals.png/.pdf  success rate per target when it was selected (moving window)
    fig_steps.png/.pdf          steps per epoch (median + IQR) for all variants

Metrics per run (change at epoch C):
    all_goals_epoch   first epoch in which all three targets are known goals
    sel_entropy       entropy of the goal selection (log2(3) = perfectly balanced)
    sel_A_after       share of selections of target A in the 20 epochs after the change
                      (does the agent redirect its attention to the goal that became hard?)
    succ_A_after      success rate on A when selected, epochs C..end
    rec_A             epochs after C until A is reached in 3 consecutive selections (censored)
    succ_all_after    success rate of all non-exploration epochs after C
    steps_after       mean steps per epoch after C
"""
import os
import csv
import json
import glob
import argparse
from collections import defaultdict

import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["full", "no_interest", "no_competence"]
LABELS = {"full": "Full engine", "no_interest": "w/o interest", "no_competence": "w/o competence"}
VCOL = {"full": "#0072B2", "no_interest": "#E69F00", "no_competence": "#009E73"}   # blue / orange / green
VLS = {"full": "-", "no_interest": (0, (5, 2)), "no_competence": (0, (6, 2, 1.5, 2))}
TARGETS = ["A", "B", "C"]
CHANGE_LABEL = {"goal": "Goal position change", "wm": "WM change", "combined": "Combined change",
                "none": "Epoch 100"}
TCOL = {"A": "#1a73d9", "B": "#1fb34d", "C": "#e68c1a"}
plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "legend.fontsize": 10})


def load(results, scenario):
    runs = defaultdict(list)
    for meta_path in sorted(glob.glob(os.path.join(results, "*", "*", "seed_*", "meta.json"))):
        meta = json.load(open(meta_path))
        if meta.get("status") != "done":
            continue
        rows = list(csv.DictReader(open(os.path.join(os.path.dirname(meta_path), "epochs.csv"))))
        if meta.get("scenario", "goal") != scenario:
            continue
        runs[meta["variant"]].append(dict(meta=meta, rows=rows))
    return runs


def moving(x, w):
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    for k in range(len(x)):
        seg = x[max(0, k - w + 1):k + 1]
        seg = seg[~np.isnan(seg)]
        out[k] = seg.mean() if len(seg) else np.nan
    return out


def run_metrics(run):
    rows, C = run["rows"], int(run["meta"]["cfg"]["change_epoch"])
    E = len(rows)
    allk = next((int(r["epoch"]) for r in rows if len(r["goals_known"]) == 3), E)
    sel = [r["sel_target"] for r in rows if r["sel_target"]]
    cnt = np.array([sel.count(t) for t in TARGETS], float)
    pr = cnt / cnt.sum() if cnt.sum() else np.zeros(3)
    ent = float(-(pr[pr > 0] * np.log2(pr[pr > 0])).sum())
    after20 = [r["sel_target"] for r in rows[C:C + 20] if r["sel_target"]]
    sel_A_after = after20.count("A") / len(after20) if after20 else np.nan
    a_rows = [r for r in rows[C:] if r["sel_target"] == "A"]
    succ_A = np.mean([int(r["success"]) for r in a_rows]) if a_rows else np.nan
    rec = E - C
    streak = 0
    for r in rows[C:]:
        if r["sel_target"] == "A":
            streak = streak + 1 if r["success"] == "1" else 0
            if streak >= 3:
                rec = int(r["epoch"]) - C
                break
    na = [r for r in rows[C:] if r["mode"] != "exploration"]
    return dict(variant=run["meta"]["variant"], seed=run["meta"]["seed"], all_goals_epoch=allk,
                sel_entropy=ent, sel_A_after=sel_A_after, succ_A_after=succ_A, rec_A=rec,
                succ_all_after=np.mean([int(r["success"]) for r in na]) if na else np.nan,
                steps_after=np.mean([float(r["steps"]) for r in rows[C:]]))


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=400, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--scenario", default="goal", choices=["goal", "wm", "combined", "none"])
    args = ap.parse_args()
    out = os.path.join(args.results, "analysis" if args.scenario == "goal" else f"analysis_{args.scenario}")
    os.makedirs(out, exist_ok=True)
    runs = load(args.results, args.scenario)
    variants = [v for v in VARIANTS if runs.get(v)]
    if not variants:
        raise SystemExit("no finished runs")
    C = int(runs[variants[0]][0]["meta"]["cfg"]["change_epoch"])

    # ---------------- metrics + statistics
    M = {v: [run_metrics(r) for r in runs[v]] for v in variants}
    keys = ["all_goals_epoch", "sel_entropy", "sel_A_after", "succ_A_after", "rec_A", "succ_all_after", "steps_after"]
    rows, rep = [], ["# Multi-goal experiment (interest / competence)", "",
                     "| Variant | n | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for v in variants:
        line = [LABELS[v], str(len(M[v]))]
        row = dict(variant=v, n=len(M[v]))
        for k in keys:
            x = np.array([m[k] for m in M[v]], float)
            x = x[~np.isnan(x)]
            med, q1, q3 = (np.median(x), np.percentile(x, 25), np.percentile(x, 75)) if len(x) else (np.nan,) * 3
            row[f"{k}_median"], row[f"{k}_q1"], row[f"{k}_q3"] = med, q1, q3
            cell = f"{med:.2f} [{q1:.2f}-{q3:.2f}]"
            if v != "full" and "full" in M and len(x):
                b = np.array([m[k] for m in M["full"]], float)
                b = b[~np.isnan(b)]
                if len(b) and not (np.all(x == x[0]) and np.all(b == x[0])):
                    pval = mannwhitneyu(x, b, alternative="two-sided").pvalue
                    row[f"{k}_p"] = pval
                    cell += "*" if pval < 0.05 else ""
            line.append(cell)
        rows.append(row)
        rep.append("| " + " | ".join(line) + " |")
    rep += ["", "* p < 0.05 vs. full (Mann-Whitney U, uncorrected)"]
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: (k != "variant", k)))
        w.writeheader()
        w.writerows(rows)
    open(os.path.join(out, "report.md"), "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))

    # ---------------- selection share and per-goal success
    for kind in ("selection", "success_goals"):
        fig, axes = plt.subplots(1, len(variants), figsize=(5.2 * len(variants), 3.6), sharey=True, squeeze=False)
        for ax, v in zip(axes[0], variants):
            E = min(len(r["rows"]) for r in runs[v])
            for t in TARGETS:
                if kind == "selection":
                    S = np.array([[1.0 if r["sel_target"] == t else (0.0 if r["sel_target"] else np.nan)
                                   for r in run["rows"][:E]] for run in runs[v]])
                else:
                    S = np.array([[float(r["success"]) if r["sel_target"] == t else np.nan
                                   for r in run["rows"][:E]] for run in runs[v]])
                with np.errstate(all="ignore"):
                    y = np.nanmean(S, axis=0)
                ax.plot(np.arange(E), moving(y, args.window), color=TCOL[t], lw=1.8, label=f"target {t}")
            ax.axvline(C, color="grey", ls=":", lw=1)
            ax.set_title(LABELS[v])
            ax.set_xlabel("Epochs")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.3)
        axes[0, 0].set_ylabel("Share of selections" if kind == "selection" else "Success rate when selected")
        axes[0, -1].legend(loc="center right", frameon=True, framealpha=0.9)
        fig.tight_layout()
        save(fig, out, f"fig_{kind}")

    # ---------------- steps (same style as the other paper figures)
    fig, ax = plt.subplots(figsize=(12, 8))
    for v in variants:
        E = min(len(r["rows"]) for r in runs[v])
        S = np.array([[float(r["steps"]) for r in run["rows"][:E]] for run in runs[v]])
        x = np.arange(E)
        ax.fill_between(x, np.percentile(S, 25, 0), np.percentile(S, 75, 0), color=VCOL[v], alpha=0.12, lw=0)
        ax.plot(x, np.median(S, 0), color=VCOL[v], ls=VLS[v], lw=2.2, label=LABELS[v])
    ax.axvline(C, color="black", ls=":", lw=1.5, alpha=0.6)
    ax.text(C, 210, CHANGE_LABEL[args.scenario], fontsize=16, ha="center", va="bottom")
    ax.set_xlim(0, E)
    ax.set_ylim(0, 205)
    ax.set_xticks(np.arange(0, E + 1, 25))
    ax.set_yticks(np.arange(0, 201, 25))
    ax.tick_params(axis="both", labelsize=16)
    ax.set_xlabel("Epochs", fontsize=16)
    ax.set_ylabel("Steps", fontsize=16)
    ax.grid(alpha=0.3)
    ax.legend(loc="center right", fontsize=16, frameon=True, framealpha=0.9, edgecolor="#cccccc", handlelength=3.0)
    fig.tight_layout()
    save(fig, out, "fig_steps")
    print(f"\nOutputs in {out}")


if __name__ == "__main__":
    main()
