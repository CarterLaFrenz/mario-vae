# Makes result figures from results/*.csv and models/*_history.json
# Run with python plots.py and it saves figures/*.png

import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = "results"
MODEL_DIR = "models"
FIG_DIR = "figures"
T_VALUES = [round(i / 10, 1) for i in range(11)]

# Colors in a fixed order, one per series, from a colorblind safe palette
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
BETA_COLORS = [BLUE, ORANGE, AQUA]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlecolor": TEXT, "axes.titlesize": 11,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def read_csv(name):
    with open(os.path.join(RESULTS, name)) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def both_ends_playable(rows):
    """Keep only (model, pair) runs whose decoded ends at t of 0 and t of 1 are playable."""
    ends = defaultdict(lambda: 1.0)
    for r in rows:
        if r["t"] in (0.0, 1.0):
            ends[(r["beta"], r["seed"], r["pair"])] *= r["playable"]
    return [r for r in rows if ends[(r["beta"], r["seed"], r["pair"])] == 1.0]


def per_seed_rate(rows, beta, t, test, group="all"):
    """Percent of rows passing test(r), with one value per seed."""
    out = []
    for seed in sorted({r["seed"] for r in rows}):
        sel = [r for r in rows if r["beta"] == beta and r["seed"] == seed and r["t"] == t
               and (group == "all" or r["pair_type"] == group)]
        if sel:
            out.append(100 * np.mean([test(r) for r in sel]))
    return out


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name))
    plt.close(fig)
    print("saved", os.path.join(FIG_DIR, name))


def plot_playable_vs_t(rows):
    """H1: percent playable along the interpolation, with one panel per pair group."""
    rows = both_ends_playable(rows)
    betas = sorted({r["beta"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, group, title in zip(axes, ["all", "same", "cross"],
                                ["All pairs", "Same-type pairs", "Cross-type pairs"]):
        for beta, color in zip(betas, BETA_COLORS):
            vals = [per_seed_rate(rows, beta, t, lambda r: r["playable"], group) for t in T_VALUES]
            mean = np.array([np.mean(v) for v in vals])
            std = np.array([np.std(v) for v in vals])
            ax.plot(T_VALUES, mean, color=color, lw=2, marker="o", ms=4, label=f"β = {beta:g}")
            ax.fill_between(T_VALUES, mean - std, mean + std, color=color, alpha=0.18, lw=0)
        ax.set_title(title)
        ax.set_xlabel("interpolation position t")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[0].set_ylabel("% playable")
    axes[0].legend(loc="lower left")
    fig.suptitle("Playability along the interpolation (pairs with both ends playable; band = ±1 std over seeds)",
                 color=TEXT, fontsize=11, y=1.02)
    save(fig, "playable_vs_t.png")


def plot_dip_depth(rows):
    """H2: dip depth is 100 minus the percent playable at t of 0.5, per beta and pair group."""
    rows = both_ends_playable(rows)
    betas = sorted({r["beta"] for r in rows})
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    x = np.arange(len(betas))
    for k, (group, color, label) in enumerate([("same", BLUE, "Same-type"), ("cross", ORANGE, "Cross-type")]):
        means, stds = [], []
        for beta in betas:
            dip = [100 - v for v in per_seed_rate(rows, beta, 0.5, lambda r: r["playable"], group)]
            means.append(np.mean(dip))
            stds.append(np.std(dip))
        ax.errorbar(x + (k - 0.5) * 0.15, means, yerr=stds, fmt="o", ms=8, color=color,
                    capsize=4, lw=2, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([f"β = {b:g}" for b in betas])
    ax.set_ylabel("dip depth (percentage points)")
    ax.set_title("Midpoint dip by β (error bars = ±1 std over seeds)")
    ax.set_ylim(bottom=-1)  # a little room so a dip of zero isn't cut off
    ax.legend()
    save(fig, "dip_depth.png")


def plot_tradeoff(variety_rows, test_rows):
    """H2 tradeoff: variety and nonempty accuracy against beta, in two panels instead of two axes."""
    betas = sorted({r["beta"] for r in variety_rows})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    panels = [(variety_rows, "variety", "variety (fraction of tiles differing)", "Variety of random samples"),
              (test_rows, "acc_nonempty", "non-empty tile accuracy", "Test reconstruction (non-empty tiles)")]
    for ax, (rows, key, ylabel, title) in zip(axes, panels):
        means = [np.mean([r[key] for r in rows if r["beta"] == b]) for b in betas]
        stds = [np.std([r[key] for r in rows if r["beta"] == b]) for b in betas]
        ax.errorbar(range(len(betas)), means, yerr=stds, fmt="o-", ms=8, color=BLUE, lw=2, capsize=4)
        ax.set_xticks(range(len(betas)))
        ax.set_xticklabels([f"β = {b:g}" for b in betas])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(bottom=0)
    save(fig, "tradeoff.png")


def plot_failures_vs_t(rows):
    """Exploratory: which failure types show up along the interpolation."""
    rows = both_ends_playable(rows)
    betas = sorted({r["beta"] for r in rows})
    kinds = [
        ("gap too wide", lambda r: r["blocker"] == "gap_too_wide", BLUE),
        ("too high", lambda r: r["blocker"] == "too_high", ORANGE),
        ("no start", lambda r: r["reason"] == "no_start", AQUA),
        ("no goal", lambda r: r["reason"] == "no_goal", YELLOW),
        ("broken pipe", lambda r: r["structure"] != "", MAGENTA),
    ]
    fig, axes = plt.subplots(1, len(betas), figsize=(4 * len(betas), 3.6), sharey=True, squeeze=False)
    for ax, beta in zip(axes[0], betas):
        for label, test, color in kinds:
            mean = [np.mean(per_seed_rate(rows, beta, t, test)) for t in T_VALUES]
            ax.plot(T_VALUES, mean, color=color, lw=2, marker="o", ms=4, label=label)
        ax.set_title(f"β = {beta:g}")
        ax.set_xlabel("interpolation position t")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[0][0].set_ylabel("% of decoded levels")
    axes[0][-1].legend(loc="upper right")
    fig.suptitle("Failure types along the interpolation (pairs with both ends playable; mean over seeds)",
                 color=TEXT, fontsize=11, y=1.02)
    save(fig, "failures_vs_t.png")


def plot_training():
    """Val loss and val KL per epoch, averaged over seeds. A KL near zero means posterior collapse."""
    hist = defaultdict(list)
    for path in glob.glob(os.path.join(MODEL_DIR, "*_history.json")):
        beta = float(os.path.basename(path).split("_")[0][4:])
        with open(path) as f:
            hist[beta].append(json.load(f))
    betas = sorted(hist)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, key, title in zip(axes, ["val_loss", "val_kl"], ["Validation loss", "Validation KL"]):
        for beta, color in zip(betas, BETA_COLORS):
            n = min(len(h) for h in hist[beta])
            vals = np.array([[e[key] for e in h[:n]] for h in hist[beta]])
            ax.plot(range(1, n + 1), vals.mean(0), color=color, lw=2, label=f"β = {beta:g}")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylim(bottom=0)
    axes[0].legend()
    save(fig, "training_curves.png")


def print_summary(rows):
    """Numbers to quote in the report."""
    kept = both_ends_playable(rows)
    print("\nPairs kept (both ends playable), per beta and seed:")
    for beta in sorted({r["beta"] for r in rows}):
        for seed in sorted({r["seed"] for r in rows}):
            n = len({r["pair"] for r in kept if r["beta"] == beta and r["seed"] == seed})
            total = len({r["pair"] for r in rows if r["beta"] == beta and r["seed"] == seed})
            print(f"  beta {beta:g} seed {seed:g}: {n} of {total}")

    # Which pairs survive the filter? If a beta drops most sky pairs, its curve
    # is measured on easier pairs, which is a selection effect.
    print("\nKept pairs by type (summed over seeds), and how many involve sky level 6-3:")
    for beta in sorted({r["beta"] for r in rows}):
        for ptype in ["same", "cross"]:
            k0 = [r for r in kept if r["beta"] == beta and r["pair_type"] == ptype and r["t"] == 0.0]
            a0 = [r for r in rows if r["beta"] == beta and r["pair_type"] == ptype and r["t"] == 0.0]
            sky_k = sum("6-3" in r["level_a"] or "6-3" in r["level_b"] for r in k0)
            sky_a = sum("6-3" in r["level_a"] or "6-3" in r["level_b"] for r in a0)
            print(f"  beta {beta:g} {ptype:<5}: kept {len(k0)} of {len(a0)}, "
                  f"with 6-3: {sky_k} of {sky_a}")


if __name__ == "__main__":
    rows = read_csv("interp_rows.csv")
    plot_playable_vs_t(rows)
    plot_dip_depth(rows)
    plot_tradeoff(read_csv("variety.csv"), read_csv("test_metrics.csv"))
    plot_failures_vs_t(rows)
    plot_training()
    print_summary(rows)