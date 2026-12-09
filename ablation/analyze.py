"""
Aggregate the ablation runs: resilience metrics, statistics and paper-ready figures.

    python ablation/analyze.py                       # reads ablation_results/
    python ablation/analyze.py --results ablation_quick --out ablation_quick/analysis

Outputs (in --out, default <results>/analysis):
    per_run_metrics.csv   one row per run with all metrics
    summary.csv           median [IQR] per scenario x variant
    stats.csv             each ablation vs. full: Mann-Whitney U, Holm-corrected p, Cliff's delta
    table_ablation.tex    LaTeX table for the paper
    report.md             human-readable summary
    fig_curves_<scenario>.pdf/.png, fig_summary.pdf/.png, fig_wm_error.pdf/.png, fig_collisions.pdf/.png

Resilience metrics (computed per run, change at epoch C, run length E):
    discovery_epoch  first epoch in which a goal was discovered (exploration efficiency)
    pre_steps        median steps/episode in the 20 epochs before C (nominal performance)
    peak_steps       maximum of the 5-epoch rolling median after C (performance drop)
    degradation      peak_steps - pre_steps
    recovery_epochs  epochs after C until the 5-epoch rolling median returns to
                     <= max(1.5*pre_steps, pre_steps + 5); censored at E-C if never
    adapt_cost       mean steps/episode over epochs C..E-1 (area under the post-change curve)
    final_steps      median steps/episode in the last 20 epochs (asymptotic performance)
    post_success     fraction of post-change episodes that reached the goal
    collisions_post  executed motions entering a wall volume after C (safety)
    unfiltered_post  steps after C where no candidate passed the safety filter and the
                     original fallback executed a random, unfiltered action
    latency_ms       mean decision latency (candidate generation + evaluation) per step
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
ROOT = os.path.dirname(HERE)

VARIANT_ORDER = ["full", "no_curiosity", "no_frustration", "no_interest", "no_competence",
                 "no_um_selection", "no_um_ensemble", "no_wm_switch"]
LABELS = {
    "full": "Full engine", "no_curiosity": "w/o curiosity", "no_frustration": "w/o frustration",
    "no_interest": "w/o interest", "no_competence": "w/o competence", "no_um_selection": "w/o UM selection",
    "no_um_ensemble": "w/o UM ensemble", "no_wm_switch": "w/o WM switching",
}
SCEN_ORDER = ["goal", "wm", "combined"]
SCEN_LABELS = {"goal": "Goal position change", "wm": "World-model change", "combined": "Combined change"}
COLORS = {
    "full": "#222222", "no_curiosity": "#1f77b4", "no_frustration": "#ff7f0e", "no_interest": "#8c564b",
    "no_competence": "#9467bd", "no_um_selection": "#2ca02c", "no_um_ensemble": "#d62728",
    "no_wm_switch": "#17becf",
}
METRICS = [  # (key, label, lower_is_better)
    ("recovery_epochs", "Recovery time [epochs]", True),
    ("adapt_cost", "Adaptation cost [mean steps after change]", True),
    ("final_steps", "Final steps/episode", True),
    ("post_success", "Post-change success rate", False),
    ("degradation", "Performance drop [steps]", True),
    ("discovery_epoch", "First goal discovery [epoch]", True),
    ("collisions_post", "Wall-volume entries after change", True),
    ("unfiltered_post", "Unfiltered fallback actions after change", True),
    ("pre_steps", "Pre-change steps/episode", True),
    ("latency_ms", "Decision latency [ms]", True),
]

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "figure.dpi": 110})


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def rolling_median(x, w=5):
    if len(x) < w:
        return np.array([np.median(x)]) if len(x) else np.array([])
    return np.array([np.median(x[k:k + w]) for k in range(len(x) - w + 1)])


def load_runs(results):
    runs, problems = [], []
    for meta_path in sorted(glob.glob(os.path.join(results, "*", "*", "seed_*", "meta.json"))):
        run_dir = os.path.dirname(meta_path)
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("status") != "done":
            problems.append((run_dir, meta.get("status")))
            continue
        with open(os.path.join(run_dir, "epochs.csv")) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            problems.append((run_dir, "empty"))
            continue
        col = lambda k: np.array([fnum(r.get(k)) for r in rows])  # noqa: E731
        runs.append(dict(
            scenario=meta["scenario"], variant=meta["variant"], seed=meta["seed"], cfg=meta["cfg"],
            steps=col("steps"), success=col("success"), collisions=col("collisions"), empty=col("empty_steps"),
            lin_err=col("lin_err"), wm_err=col("wm_err"), latency=col("latency_ms"),
            wm_active=col("wm_active"), n_goals=col("n_goals"),
            mode=np.array([r["mode"] for r in rows]), runtime=meta.get("runtime_s", np.nan),
        ))
    return runs, problems


def run_metrics(r):
    C = int(r["cfg"]["change_epoch"])
    s = r["steps"]
    E = len(s)
    pre = s[max(0, C - 20):C]
    post = s[C:]
    pre_steps = float(np.median(pre)) if len(pre) else np.nan
    rm = rolling_median(post, 5)
    thr = min(max(1.5 * pre_steps, pre_steps + 5), int(r["cfg"]["epoch_steps"]) - 1)
    rec_idx = np.where(rm <= thr)[0]
    recovered = len(rec_idx) > 0
    disc = np.where(r["n_goals"] >= 1)[0]
    switch = np.where(r["wm_active"][C:] >= 1)[0]
    return dict(
        scenario=r["scenario"], variant=r["variant"], seed=r["seed"], epochs=E, change_epoch=C,
        discovery_epoch=int(disc[0]) if len(disc) else E,
        pre_steps=pre_steps,
        peak_steps=float(rm.max()) if len(rm) else np.nan,
        degradation=float(rm.max() - pre_steps) if len(rm) else np.nan,
        recovery_epochs=int(rec_idx[0]) if recovered else len(post),
        recovered=int(recovered),
        adapt_cost=float(np.mean(post)) if len(post) else np.nan,
        final_steps=float(np.median(s[-20:])),
        post_success=float(np.mean(r["success"][C:])) if len(post) else np.nan,
        collisions_pre=int(np.nansum(r["collisions"][:C])),
        collisions_post=int(np.nansum(r["collisions"][C:])),
        unfiltered_post=int(np.nansum(r["empty"][C:])),
        latency_ms=float(np.nanmean(r["latency"])),
        wm_switch_epoch=int(switch[0]) if len(switch) else -1,
        runtime_min=float(r["runtime"]) / 60.0,
    )


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(np.where(ok, p, np.inf))
    m = ok.sum()
    running = 0.0
    for rank, k in enumerate(idx[:m]):
        running = max(running, min(1.0, (m - rank) * p[k]))
        out[k] = running
    return out


def med_iqr(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    return float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))


def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def savefig(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)


# ------------------------------------------------------------------------------------------
def plot_curves(groups, scenarios, variants, out, smooth):
    for sc in scenarios:
        abls = [v for v in variants if v != "full" and (sc, v) in groups]
        if not abls or (sc, "full") not in groups:
            continue
        ncol = 4 if len(abls) > 4 else len(abls)
        nrow = int(np.ceil(len(abls) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.6 * nrow), sharex=True, sharey=True,
                                 squeeze=False)
        for ax, v in zip(axes.flat, abls):
            for vv, lw, z in (("full", 2.2, 3), (v, 1.8, 2)):
                S = np.array([r["steps"] for r in groups[(sc, vv)]])
                if smooth > 1:
                    kern = np.ones(smooth) / smooth
                    S = np.array([np.convolve(row, kern, mode="same") for row in S])
                x = np.arange(S.shape[1])
                med, q1, q3 = np.median(S, 0), np.percentile(S, 25, 0), np.percentile(S, 75, 0)
                ax.plot(x, med, color=COLORS[vv], lw=lw, label=LABELS[vv], zorder=z)
                ax.fill_between(x, q1, q3, color=COLORS[vv], alpha=0.18, lw=0, zorder=z - 1)
            C = groups[(sc, "full")][0]["cfg"]["change_epoch"]
            ax.axvline(C, color="grey", ls="--", lw=1)
            ax.set_title(LABELS[v])
            ax.set_ylim(0, 205)
            ax.grid(alpha=0.3)
            ax.legend(loc="upper left", frameon=False)
        for ax in axes.flat[len(abls):]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("Epoch")
        for ax in axes[:, 0]:
            ax.set_ylabel("Steps to goal")
        n = len(groups[(sc, "full")])
        fig.suptitle(f"{SCEN_LABELS[sc]} - median and IQR over {n} runs", fontsize=15)
        fig.tight_layout()
        savefig(fig, out, f"fig_curves_{sc}")


def plot_summary(metrics, scenarios, variants, out):
    keys = [("adapt_cost", "Adaptation cost\n[mean steps after change]"),
            ("recovery_epochs", "Recovery time [epochs]")]
    fig, axes = plt.subplots(len(keys), len(scenarios), figsize=(5.2 * len(scenarios), 4.2 * len(keys)),
                             squeeze=False)
    for j, sc in enumerate(scenarios):
        for i, (k, lab) in enumerate(keys):
            ax = axes[i, j]
            data, cols, names = [], [], []
            for v in variants:
                vals = [m[k] for m in metrics if m["scenario"] == sc and m["variant"] == v]
                if vals:
                    data.append(vals)
                    cols.append(COLORS[v])
                    names.append(LABELS[v].replace("w/o ", "-"))
            if not data:
                continue
            bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops=dict(color="black", lw=1.5))
            for patch, c in zip(bp["boxes"], cols):
                patch.set_facecolor(c)
                patch.set_alpha(0.55)
            ax.set_xticks(range(1, len(names) + 1))
            ax.set_xticklabels(names, rotation=40, ha="right")
            ax.grid(axis="y", alpha=0.3)
            if i == 0:
                ax.set_title(SCEN_LABELS[sc])
            if j == 0:
                ax.set_ylabel(lab)
    fig.tight_layout()
    savefig(fig, out, "fig_summary")


def plot_wm_error(groups, out):
    sc = "wm" if (("wm", "full") in groups) else ("combined" if ("combined", "full") in groups else None)
    if sc is None:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for v, ls in (("full", "-"), ("no_wm_switch", "--")):
        if (sc, v) not in groups:
            continue
        L = np.array([r["lin_err"] for r in groups[(sc, v)]])
        W = np.array([r["wm_err"] for r in groups[(sc, v)]])
        x = np.arange(L.shape[1])
        if v == "full":
            ax.plot(x, np.nanmedian(L, 0), color="#1f77b4", lw=1.8, label="Predefined WM")
            ax.plot(x, np.nanmedian(W, 0), color="#ff7f0e", lw=1.8, label="Learned WM")
            ax.fill_between(x, np.nanpercentile(W, 25, 0), np.nanpercentile(W, 75, 0), color="#ff7f0e", alpha=0.2)
    C = groups[(sc, "full")][0]["cfg"]["change_epoch"]
    delta = groups[(sc, "full")][0]["cfg"]["wm_delta"]
    ax.axvline(C, color="grey", ls="--", lw=1)
    ax.axhline(delta, color="red", ls=":", lw=1, label=f"tolerance $\\delta$={delta}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Prediction error [m]")
    ax.set_title(f"{SCEN_LABELS[sc]}: world-model prediction error (median over runs)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    savefig(fig, out, "fig_wm_error")


def plot_collisions(metrics, scenarios, variants, out):
    fig, ax = plt.subplots(figsize=(1.2 * len(variants) * len(scenarios) / 2 + 4, 4.2))
    width = 0.8 / max(1, len(variants))
    for i, v in enumerate(variants):
        meds, lo, hi = [], [], []
        for sc in scenarios:
            m, q1, q3 = med_iqr([x["collisions_post"] for x in metrics if x["scenario"] == sc and x["variant"] == v])
            meds.append(m)
            lo.append(m - q1 if not np.isnan(m) else 0)
            hi.append(q3 - m if not np.isnan(m) else 0)
        xs = np.arange(len(scenarios)) + (i - len(variants) / 2 + 0.5) * width
        ax.bar(xs, meds, width, yerr=[lo, hi], color=COLORS[v], alpha=0.8, label=LABELS[v], capsize=2)
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels([SCEN_LABELS[s] for s in scenarios])
    ax.set_ylabel("Wall-volume entries after change\n(median, IQR)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12), loc="upper center")
    fig.tight_layout()
    savefig(fig, out, "fig_collisions")


# ------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(ROOT, "ablation_results"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--smooth", type=int, default=1, help="moving-average window for learning curves")
    args = ap.parse_args()
    out = args.out or os.path.join(args.results, "analysis")
    os.makedirs(out, exist_ok=True)

    runs, problems = load_runs(args.results)
    if not runs:
        raise SystemExit(f"No finished runs found in {args.results}")
    groups = defaultdict(list)
    for r in runs:
        groups[(r["scenario"], r["variant"])].append(r)
    scenarios = [s for s in SCEN_ORDER if any(k[0] == s for k in groups)]
    variants = [v for v in VARIANT_ORDER if any(k[1] == v for k in groups)]

    metrics = [run_metrics(r) for r in runs]
    write_csv(os.path.join(out, "per_run_metrics.csv"), metrics)

    # ---- summary ----
    summary = []
    for sc in scenarios:
        for v in variants:
            ms = [m for m in metrics if m["scenario"] == sc and m["variant"] == v]
            if not ms:
                continue
            row = dict(scenario=sc, variant=v, n=len(ms), recovered_frac=np.mean([m["recovered"] for m in ms]))
            for k, _, _ in METRICS:
                med, q1, q3 = med_iqr([m[k] for m in ms])
                row[f"{k}_median"], row[f"{k}_q1"], row[f"{k}_q3"] = med, q1, q3
            summary.append(row)
    write_csv(os.path.join(out, "summary.csv"), summary)

    # ---- statistics vs full ----
    stats = []
    for sc in scenarios:
        base = [m for m in metrics if m["scenario"] == sc and m["variant"] == "full"]
        if not base:
            continue
        for k, _, lower in METRICS:
            block = []
            for v in variants:
                if v == "full":
                    continue
                other = [m for m in metrics if m["scenario"] == sc and m["variant"] == v]
                if not other:
                    continue
                a = np.array([m[k] for m in other], float)
                b = np.array([m[k] for m in base], float)
                a, b = a[~np.isnan(a)], b[~np.isnan(b)]
                if len(a) and len(b) and not (np.all(a == a[0]) and np.all(b == a[0])):
                    p = mannwhitneyu(a, b, alternative="two-sided").pvalue
                else:
                    p = np.nan
                block.append(dict(scenario=sc, metric=k, variant=v, n_ablation=len(a), n_full=len(b),
                                  median_ablation=np.median(a) if len(a) else np.nan,
                                  median_full=np.median(b) if len(b) else np.nan,
                                  p_value=p, cliffs_delta=cliffs_delta(a, b),
                                  ablation_worse=None))
            for row, ph in zip(block, holm([b_["p_value"] for b_ in block])):
                row["p_holm"] = ph
                d = row["cliffs_delta"]
                row["ablation_worse"] = (d > 0) if lower else (d < 0)
            stats.extend(block)
    write_csv(os.path.join(out, "stats.csv"), stats)

    # ---- LaTeX table ----
    def cell(sc, v, k, fmt="{:.0f}"):
        row = next((s for s in summary if s["scenario"] == sc and s["variant"] == v), None)
        if row is None or np.isnan(row[f"{k}_median"]):
            return "--"
        txt = (fmt + " [" + fmt + ", " + fmt + "]").format(row[f"{k}_median"], row[f"{k}_q1"], row[f"{k}_q3"])
        st = next((s for s in stats if s["scenario"] == sc and s["variant"] == v and s["metric"] == k), None)
        if st is not None and not np.isnan(st["p_holm"]):
            txt += "$^{**}$" if st["p_holm"] < 0.01 else ("$^{*}$" if st["p_holm"] < 0.05 else "")
        return txt

    cols = [("recovery_epochs", "Recovery [ep.]", "{:.0f}"), ("adapt_cost", "Adapt. cost [steps]", "{:.1f}"),
            ("final_steps", "Final [steps]", "{:.1f}"), ("post_success", "Success", "{:.2f}"),
            ("collisions_post", "Wall entries", "{:.0f}")]
    lines = [r"\begin{table*}[t]", r"\centering\small",
             r"\caption{Ablation study (median [IQR] over runs). Significance vs.\ the full engine: "
             r"Mann--Whitney U, Holm-corrected; $^{*}p<0.05$, $^{**}p<0.01$.}",
             r"\label{tab:ablation}", r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
             "Scenario & Variant & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
    for sc in scenarios:
        first = True
        for v in variants:
            if not any(s["scenario"] == sc and s["variant"] == v for s in summary):
                continue
            lab = SCEN_LABELS[sc] if first else ""
            first = False
            lines.append(f"{lab} & {LABELS[v]} & " + " & ".join(cell(sc, v, k, f) for k, _, f in cols) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    with open(os.path.join(out, "table_ablation.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- figures ----
    plot_curves(groups, scenarios, variants, out, args.smooth)
    plot_summary(metrics, scenarios, variants, out)
    plot_wm_error(groups, out)
    plot_collisions(metrics, scenarios, variants, out)

    # ---- markdown report ----
    rep = ["# Ablation study - summary", "",
           f"Runs loaded: {len(runs)}; failed/unfinished: {len(problems)}", ""]
    for d, st in problems[:30]:
        rep.append(f"- not used: `{os.path.relpath(d, args.results)}` ({st})")
    for sc in scenarios:
        rep += ["", f"## {SCEN_LABELS[sc]}", "",
                "| Variant | n | Recovered | Recovery [ep] | Adapt. cost | Final steps | Success | Discovery [ep] | Wall entries | Unfiltered | Latency [ms] |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in summary:
            if s["scenario"] != sc:
                continue
            f_ = lambda k, fmt="{:.1f}": (fmt.format(s[f"{k}_median"]) + " [" + fmt.format(s[f"{k}_q1"])  # noqa: E731
                                           + "-" + fmt.format(s[f"{k}_q3"]) + "]")
            rep.append(f"| {LABELS[s['variant']]} | {s['n']} | {s['recovered_frac']:.0%} | {f_('recovery_epochs', '{:.0f}')} | "
                       f"{f_('adapt_cost')} | {f_('final_steps')} | {f_('post_success', '{:.2f}')} | "
                       f"{f_('discovery_epoch', '{:.0f}')} | {f_('collisions_post', '{:.0f}')} | "
                       f"{f_('unfiltered_post', '{:.0f}')} | {f_('latency_ms', '{:.2f}')} |")
        sig = [s for s in stats if s["scenario"] == sc and not np.isnan(s["p_holm"]) and s["p_holm"] < 0.05]
        if sig:
            rep += ["", "Significant differences vs. full (Holm p<0.05):", ""]
            for s in sig:
                arrow = "worse" if s["ablation_worse"] else "better"
                rep.append(f"- {LABELS[s['variant']]} / {s['metric']}: {s['median_ablation']:.2f} vs "
                           f"{s['median_full']:.2f} (p={s['p_holm']:.3g}, delta={s['cliffs_delta']:+.2f}, {arrow})")
    rt = [m["runtime_min"] for m in metrics]
    rep += ["", f"Mean runtime per run: {np.nanmean(rt):.1f} min"]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"\nAll outputs written to {out}")


if __name__ == "__main__":
    main()
