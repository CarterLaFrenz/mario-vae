# Test set reconstruction accuracy for every trained model.
# Run with python evaluate.py. It saves results/test_metrics.csv and prints a table.

import csv
import glob
import os

import numpy as np
from torch.utils.data import DataLoader

from dataset import MarioDataset
from interpolate import load_model
from train import eval_epoch
from tiles import EMPTY

NPZ = "mario_windows.npz"
MODEL_DIR = "models"
OUT_DIR = "results"


def main():
    test = MarioDataset(NPZ, "test")
    loader = DataLoader(test, batch_size=256)

    # Baseline that predicts empty everywhere
    sky = (test.ids == EMPTY).float().mean().item()
    print(f"all-sky baseline accuracy on test: {sky:.3f}\n")

    rows = []
    for path in sorted(glob.glob(os.path.join(MODEL_DIR, "*.pt"))):
        vae, beta, seed = load_model(path)
        m = eval_epoch(vae, loader, "cpu", beta)
        rows.append({"beta": beta, "seed": seed, **{k: round(v, 4) for k, v in m.items()}})

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "test_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("beta   acc            non-empty acc  kl")
    for beta in sorted({r["beta"] for r in rows}):
        sel = [r for r in rows if r["beta"] == beta]
        acc = [r["acc"] for r in sel]
        ne = [r["acc_nonempty"] for r in sel]
        kl = [r["kl"] for r in sel]
        print(f"{beta:<6} {np.mean(acc):.3f} ± {np.std(acc):.3f}  "
              f"{np.mean(ne):.3f} ± {np.std(ne):.3f}  {np.mean(kl):5.1f} ± {np.std(kl):.1f}")
    print(f"\n(target: acc >= 0.90; all-sky baseline is {sky:.3f})")


if __name__ == "__main__":
    main()
