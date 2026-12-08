# Gallery of interpolation strips, random samples, reconstructions, and t-SNE inputs.
# Run python gallery.py to save figures/gallery_*.png and results/latents_*.npz.
# Then run python tsne.py to save figures/tsne_*.png. That is kept separate because
# sklearn and torch in one process can crash on Mac, since both load their own OpenMP.

import glob
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from checker import check
from structure import structure_labels
from interpolate import load_model, to_onehot, interpolate_pair, LEVEL_TYPE, T_VALUES
from plots import save, both_ends_playable, read_csv, ORANGE, TEXT, TEXT2

NPZ = "mario_windows.npz"
MODEL_DIR = "models"
N_EXAMPLES = 3     # number of interpolation examples to draw
GALLERY_SEED = 0   # which seed's models to draw

# One flat color per tile class, in the same order as CLASSES
TILE_COLORS = ["#cfe6fb", "#8a5a2b", "#c8643c", "#f2b705",
               "#1f9d3a", "#1f9d3a", "#2fbf4f", "#2fbf4f"]
TILE_CMAP = ListedColormap(TILE_COLORS)


def draw(ax, grid, title=None, color=TEXT):
    ax.imshow(grid, cmap=TILE_CMAP, vmin=0, vmax=len(TILE_COLORS) - 1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, color=color)


def verdict(grid):
    """Short label for a level, either OK or the failure reason."""
    r = check(grid)
    pipes = structure_labels(grid)
    if r["playable"]:
        text = "OK"
    else:
        text = r["blocker"] or r["reason"]
    if pipes:
        text += " + pipe"
    return text, r["playable"]


def models_for_seed(seed):
    out = []
    for path in sorted(glob.glob(os.path.join(MODEL_DIR, "*.pt"))):
        vae, beta, s = load_model(path)
        if s == seed:
            out.append((beta, vae))
    return sorted(out, key=lambda m: m[0])


def pick_examples(rows, n=N_EXAMPLES):
    """Cross type pairs where the lowest beta model fails at the midpoint
    while both ends are playable, plus one same type pair that stays playable."""
    kept = both_ends_playable(rows)
    low = min(r["beta"] for r in kept)
    mid_fail = [r for r in kept if r["beta"] == low and r["seed"] == GALLERY_SEED
                and r["t"] == 0.5 and r["pair_type"] == "cross" and r["playable"] == 0]
    clean = [r for r in kept if r["beta"] == low and r["seed"] == GALLERY_SEED
             and r["t"] == 0.5 and r["pair_type"] == "same" and r["playable"] == 1]
    picks = mid_fail[:n - 1] + clean[:1]
    return [(r["level_a"], int(r["col_a"]), r["level_b"], int(r["col_b"]), r["pair_type"]) for r in picks]


def window_lookup():
    d = np.load(NPZ)
    table = {}
    for split in ["train", "val", "test"]:
        for x, lv, c in zip(d[f"{split}_x"], d[f"{split}_level"], d[f"{split}_col"]):
            table[(str(lv), int(c))] = x
    return table, d


def gallery_interpolations(models, rows, windows):
    """One figure per example pair, with a row for each beta and a column for each t."""
    for k, (la, ca, lb, cb, ptype) in enumerate(pick_examples(rows)):
        a, b = windows[(la, ca)], windows[(lb, cb)]
        fig, axes = plt.subplots(len(models) + 1, len(T_VALUES),
                                 figsize=(1.55 * len(T_VALUES), 1.05 * (len(models) + 1)))
        # The top row shows the real windows at the ends
        for j, ax in enumerate(axes[0]):
            ax.axis("off")
        draw(axes[0][0], a, f"real A\n{la} @{ca}")
        draw(axes[0][-1], b, f"real B\n{lb} @{cb}")
        for i, (beta, vae) in enumerate(models, start=1):
            _, grids = interpolate_pair(vae, a, b)
            for j, (t, g) in enumerate(zip(T_VALUES, grids)):
                text, ok = verdict(g)
                draw(axes[i][j], g, f"t={t}  {text}", TEXT if ok else ORANGE)
            axes[i][0].set_ylabel(f"β = {beta:g}", fontsize=9, color=TEXT2, rotation=0,
                                  ha="right", va="center")
        fig.suptitle(f"Interpolation example {k + 1} ({ptype}-type pair). Orange title = fails the checker.",
                     color=TEXT, fontsize=10)
        fig.tight_layout()
        save(fig, f"gallery_interp_{k + 1}.png")


@torch.no_grad()
def gallery_samples(models, n=8):
    """Random z drawn from N(0, I) and decoded, with one row per beta."""
    fig, axes = plt.subplots(len(models), n, figsize=(1.9 * n, 1.25 * len(models)), squeeze=False)
    g = torch.Generator().manual_seed(0)
    for i, (beta, vae) in enumerate(models):
        z = torch.randn(n, vae.latent_dim, generator=g)
        grids = vae.decode(z).argmax(1).numpy()
        for j, grid in enumerate(grids):
            text, ok = verdict(grid)
            draw(axes[i][j], grid, text, TEXT if ok else ORANGE)
        axes[i][0].set_ylabel(f"β = {beta:g}", fontsize=9, color=TEXT2, rotation=0, ha="right", va="center")
    fig.suptitle("Random samples from the prior", color=TEXT, fontsize=10)
    fig.tight_layout()
    save(fig, "gallery_samples.png")


@torch.no_grad()
def gallery_reconstructions(models, d, n=6):
    """Test windows in the top row, followed by each beta's reconstruction."""
    x = d["test_x"]
    idx = np.linspace(0, len(x) - 1, n).astype(int)
    fig, axes = plt.subplots(len(models) + 1, n, figsize=(1.9 * n, 1.25 * (len(models) + 1)), squeeze=False)
    for j, i in enumerate(idx):
        draw(axes[0][j], x[i], f"{d['test_level'][i]} @{d['test_col'][i]}")
    axes[0][0].set_ylabel("real", fontsize=9, color=TEXT2, rotation=0, ha="right", va="center")
    for r, (beta, vae) in enumerate(models, start=1):
        mu, _ = vae.encode(to_onehot(x[idx]))
        grids = vae.decode(mu).argmax(1).numpy()
        for j, grid in enumerate(grids):
            draw(axes[r][j], grid)
        axes[r][0].set_ylabel(f"β = {beta:g}", fontsize=9, color=TEXT2, rotation=0, ha="right", va="center")
    fig.suptitle("Test windows and their reconstructions", color=TEXT, fontsize=10)
    fig.tight_layout()
    save(fig, "gallery_reconstructions.png")


@torch.no_grad()
def save_latents(models, d):
    """Save mu for every window along with its level type, for tsne.py."""
    xs, types = [], []
    for split in ["train", "val", "test"]:
        xs.append(d[f"{split}_x"])
        types += [LEVEL_TYPE[str(lv)] for lv in d[f"{split}_level"]]
    x = np.concatenate(xs)
    os.makedirs("results", exist_ok=True)
    for beta, vae in models:
        mu, _ = vae.encode(to_onehot(x))
        path = os.path.join("results", f"latents_beta{beta:g}.npz")
        np.savez(path, mu=mu.numpy(), types=np.array(types), beta=beta, seed=GALLERY_SEED)
        print("saved", path)


if __name__ == "__main__":
    models = models_for_seed(GALLERY_SEED)
    windows, d = window_lookup()
    rows = read_csv("interp_rows.csv")
    gallery_interpolations(models, rows, windows)
    gallery_samples(models)
    gallery_reconstructions(models, d)
    save_latents(models, d)