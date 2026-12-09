"""
Metrics of the novelty-only baseline vs Full engine (same definitions as Table 15 of the thesis).

    python novelty_test/analyze_novelty.py                              # novelty_only (Linear Regression UM)
    python novelty_test/analyze_novelty.py --variant novelty_only_svr   # fixed SVR UM

Novelty-only: novelty_test/results/<scenario>/novelty_only/seed_*/epochs.csv
Full engine : ablation_results/<scenario>/full/seed_*/epochs.csv      (paired seeds)

K0 / Kinf : median over the last 10 epochs before the change / of the experiment (median curve)
Ta        : first j after the change with median curve <= (1+theta)*Kinf for m=10 epochs
Ca        : sum(median - Kinf) over epochs jz .. jz+Ta  (theta = 0.1)
E_po      : share of epochs with steps >= Kmax in the 50 epochs after the change
E_u       : the same in the last 10 epochs
E_po_coll : share of epochs that failed OR had a wall collision in the 50 epochs after the change
Figures   : novelty_{goal,mapping,combined}.png/.pdf in this folder - median steps per episode
            with 25th-75th percentile band over 20 runs, Novelty-only with Full engine as
            reference, same style as figures/comparison_*.png (plot_comparison.py).
Tests     : one-sided Mann-Whitney U (normal approximation with tie correction), Full < Novelty,
            on steps and failed epochs per run in the 50 epochs after the change.
"""
import os
import csv
import argparse
import glob
import math
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KMAX, M, WIN = 200, 10, 50


def load(pattern):
    S, F, C = [], [], []
    for d in sorted(glob.glob(pattern)):
        rows = list(csv.DictReader(open(os.path.join(d, "epochs.csv"))))
        S.append([float(r["steps"]) for r in rows])
        F.append([int(r["success"]) == 0 for r in rows])
        C.append([int(r["collisions"] or 0) > 0 for r in rows])
    return np.array(S), np.array(F), np.array(C)


def ta(med, z, kinf, theta):
    for j in range(z, len(med) - M + 1):
        if np.all(med[j:j + M] <= (1 + theta) * kinf):
            return j - z
    return None


def metrics(S, F, C, z):
    med = np.median(S, axis=0)
    k0, kinf = np.median(med[z - 10:z]), np.median(med[-10:])
    t1, t2 = ta(med, z, kinf, 0.1), ta(med, z, kinf, 0.2)
    ca = float(np.sum(med[z:z + t1 + 1] - kinf)) if t1 is not None else None
    fail = S >= KMAX
    return dict(K0=k0, Kinf=kinf, rho=kinf / k0, Ta01=t1, Ta02=t2, Ca=ca,
                Epo=100 * fail[:, z:z + WIN].mean(), Eu=100 * fail[:, -10:].mean(),
                Epo_coll=100 * (F | C)[:, z:z + WIN].mean())


# same colours / line styles / style as plot_comparison.py
FULL = ("Full engine", "#0072B2", "-", 5)
NOVELTY = ("Novelty-only", "#009E73", (0, (3, 1.2, 1, 1.2, 1, 1.2)), 4)
FIGNAMES = {"goal": "novelty_goal", "wm": "novelty_mapping", "combined": "novelty_combined"}
STYLE = {
    "font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 10.5, "axes.linewidth": 0.9, "grid.color": "#b0b0b0", "grid.linewidth": 0.6,
    "grid.alpha": 0.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
}


def band(ax, S, label, color, ls, z):
    x = np.arange(S.shape[1])
    ax.fill_between(x, np.percentile(S, 25, 0), np.percentile(S, 75, 0), color=color, alpha=0.15, lw=0, zorder=z - 1)
    ax.plot(x, np.median(S, 0), color=color, ls=ls, lw=1.7, label=label, zorder=z)


def plot(sc, S_full, S_nov, z=100, suffix=""):
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    if len(S_full):
        band(ax, S_full, *FULL)
    band(ax, S_nov, *NOVELTY)
    ax.axvline(z, color="black", ls=":", lw=1.3, alpha=0.7, zorder=1)
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 205)
    ax.set_xticks(np.arange(0, 201, 50))
    ax.set_yticks(np.arange(0, 201, 50))
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Steps per episode")
    ax.grid(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02, 1.0, 0.2), mode="expand", ncol=2,
              frameon=False, handlelength=2.4, columnspacing=0.8, borderaxespad=0.0)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"{FIGNAMES[sc]}{suffix}.{ext}"), dpi=400)
    plt.close(fig)
    print(f"  saved {os.path.join(HERE, FIGNAMES[sc])}{suffix}.png/.pdf")


def mwu_less(a, b):
    """One-sided Mann-Whitney U test, H1: a < b. Returns U(a) and p (normal approx., tie-corrected)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    allv = np.concatenate([a, b])
    order = allv.argsort()
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    _, cnt = np.unique(allv, return_counts=True)
    n = n1 + n2
    sigma = math.sqrt(n1 * n2 / 12 * ((n + 1) - (cnt ** 3 - cnt).sum() / (n * (n - 1))))
    zval = (u - n1 * n2 / 2 + 0.5) / sigma if sigma > 0 else 0.0
    return u, 0.5 * math.erfc(-zval / math.sqrt(2))


def pfmt(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def fmt(v, d=1):
    if v is None:
        return "–"
    return f"{v:.{d}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="novelty_only", choices=["novelty_only", "novelty_only_svr", "novelty_only_gb", "novelty_only_mlp"])
    variant = ap.parse_args().variant
    suffix = "" if variant == "novelty_only" else "_" + variant.split("_")[-1]   # _svr, _gb, _mlp
    print(f"variant: {variant}")
    names = {"goal": "Změna polohy cíle", "wm": "Změna zobrazení", "combined": "Kombinovaná změna"}
    for sc in ("goal", "wm", "combined"):
        N = load(os.path.join(HERE, "results", sc, variant, "seed_*"))
        P = load(os.path.join(ROOT, "ablation_results", sc, "full", "seed_*"))
        if len(N[0]) == 0:
            print(f"\n{sc}: no {variant} results yet")
            continue
        z = 100
        print(f"\n=== {sc}  ({variant}: {len(N[0])} runs, full: {len(P[0])} runs) ===")
        for lab, (S, F, C) in (("full", P), ("novelty_only", N)):
            m = metrics(S, F, C, z)
            print(f"  {lab:13s} " + "  ".join(f"{k}={fmt(v, 2) if isinstance(v, float) else v}" for k, v in m.items()))
        sp, sn = P[0][:, z:z + WIN].sum(1), N[0][:, z:z + WIN].sum(1)
        fp, fn = (P[0][:, z:z + WIN] >= KMAX).sum(1), (N[0][:, z:z + WIN] >= KMAX).sum(1)
        u1, p1 = mwu_less(sp, sn)
        u2, p2 = mwu_less(fp, fn)
        print(f"  steps/run (median) full {np.median(sp):.0f} vs novelty {np.median(sn):.0f}:  U={u1:.1f}, {pfmt(p1)}")
        print(f"  failed/run (median) full {np.median(fp):.1f} vs novelty {np.median(fn):.1f}:  U={u2:.1f}, {pfmt(p2)}")
        plot(sc, P[0], N[0], z, suffix)
        m = metrics(*N, z)
        inf = m["Kinf"] >= KMAX
        row = [names[sc], "pouze novost", fmt(m["K0"]), fmt(m["Kinf"]), "–" if inf else fmt(m["rho"], 2),
               "$\\infty$" if inf else (str(m["Ta01"]) if m["Ta01"] is not None else "–"),
               "$\\infty$" if inf else (str(m["Ta02"]) if m["Ta02"] is not None else "–"),
               "–" if (inf or m["Ca"] is None) else f"{m['Ca']:.0f}",
               fmt(m["Epo"]) + " \\%", fmt(m["Eu"]) + " \\%", fmt(m["Epo_coll"]) + " \\%"]
        print("  LaTeX: " + " & ".join(row) + " \\\\")


if __name__ == "__main__":
    main()
