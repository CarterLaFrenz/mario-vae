# t-SNE of the latent means saved by gallery.py
# Run python tsne.py after gallery.py. It saves figures/tsne_beta*.png.
# There is no torch import here on purpose, since sklearn and torch in one process can crash on Mac.

import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from plots import save, BLUE, ORANGE, AQUA


def main():
    paths = sorted(glob.glob(os.path.join("results", "latents_beta*.npz")))
    if not paths:
        print("no latents found, run gallery.py first")
    for path in paths:
        d = np.load(path)
        beta, seed = float(d["beta"]), int(d["seed"])
        emb = TSNE(n_components=2, perplexity=30, random_state=0, init="pca").fit_transform(d["mu"])

        fig, ax = plt.subplots(figsize=(5, 4.2))
        for t, color in zip(["overworld", "underground", "sky"], [BLUE, ORANGE, AQUA]):
            m = d["types"] == t
            ax.scatter(emb[m, 0], emb[m, 1], s=10, color=color, label=t,
                       edgecolors="white", linewidths=0.4)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t-SNE of latent means (β = {beta:g}, seed {seed})")
        ax.legend(markerscale=1.8)
        save(fig, f"tsne_beta{beta:g}.png")


if __name__ == "__main__":
    main()
