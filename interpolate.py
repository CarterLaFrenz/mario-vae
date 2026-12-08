# Interpolation experiment
#
# First, pick pairs of playable test windows using a fixed seed, so every model sees
# the same pairs. Same type pairs come from the same level type and share no columns,
# meaning their starts are at least 28 apart. Cross type pairs come from two different
# level types.
# Second, for each trained model, encode A and B using mu, then decode points along
# the straight line between them for t from 0 to 1 in steps of 0.1. Run the checker
# and the structure check on each output.
# Third, save one row for each model, pair, and t to a CSV so any analysis can be redone later.
#
# Run with python interpolate.py and it uses every model in models/

import csv
import glob
import os

import numpy as np
import torch

from checker import check
from structure import structure_labels
from model import VAE
from data import WIDTH
from tiles import EMPTY, NUM_CLASSES

NPZ = "mario_windows.npz"
MODEL_DIR = "models"
OUT_DIR = "results"
PAIRS_PER_TYPE = 150
PAIR_SEED = 0
T_VALUES = [round(i / 10, 1) for i in range(11)]

LEVEL_TYPE = {
    "mario-1-1": "overworld", "mario-2-1": "overworld", "mario-3-1": "overworld",
    "mario-4-1": "overworld", "mario-5-1": "overworld", "mario-6-1": "overworld",
    "mario-6-2": "overworld", "mario-7-1": "overworld", "mario-8-1": "overworld",
    "mario-1-2": "underground", "mario-4-2": "underground",
    "mario-1-3": "sky", "mario-3-3": "sky", "mario-5-3": "sky", "mario-6-3": "sky",
}


def load_test():
    d = np.load(NPZ)
    return d["test_x"], d["test_level"], d["test_col"]


def make_pairs(x, levels, cols, n_per_type=PAIRS_PER_TYPE, seed=PAIR_SEED):
    """Return list of (i, j, pair_type) using only playable windows."""
    rng = np.random.default_rng(seed)
    ok = [i for i in range(len(x)) if check(x[i])["playable"]]
    types = np.array([LEVEL_TYPE[lv] for lv in levels])

    # The key is the sorted pair so there are no duplicates. The value is the pair in the random order it was drawn.
    same, cross = {}, {}
    while len(same) < n_per_type or len(cross) < n_per_type:
        i, j = rng.choice(ok, size=2, replace=False)
        key = (min(i, j), max(i, j))
        if types[i] == types[j]:
            # no shared columns if they come from the same level
            if levels[i] == levels[j] and abs(int(cols[i]) - int(cols[j])) < WIDTH:
                continue
            if len(same) < n_per_type:
                same[key] = (i, j)
        elif len(cross) < n_per_type:
            cross[key] = (i, j)

    pairs = [(i, j, "same") for i, j in same.values()]
    pairs += [(i, j, "cross") for i, j in cross.values()]
    return pairs


def load_model(path):
    ck = torch.load(path, map_location="cpu")
    vae = VAE(ck["latent_dim"])
    vae.load_state_dict(ck["state_dict"])
    vae.eval()
    return vae, ck["beta"], ck["seed"]


def to_onehot(grids):
    """Turn (N, 14, 28) ids into an (N, 8, 14, 28) float tensor."""
    ids = torch.from_numpy(np.asarray(grids)).long()
    return torch.nn.functional.one_hot(ids, NUM_CLASSES).permute(0, 3, 1, 2).float()


@torch.no_grad()
def interpolate_pair(vae, a, b):
    """Return the latent distance and a list of decoded grids, one for each t."""
    mu, _ = vae.encode(to_onehot([a, b]))
    za, zb = mu[0], mu[1]
    zs = torch.stack([(1 - t) * za + t * zb for t in T_VALUES])
    grids = vae.decode(zs).argmax(dim=1).numpy()
    return (za - zb).norm().item(), grids


@torch.no_grad()
def variety(vae, n=200, seed=0):
    """Mean fraction of tiles that differ between pairs of random samples."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, vae.latent_dim, generator=g)
    grids = vae.decode(z).argmax(dim=1).numpy().reshape(n, -1)
    diffs = [(grids[i] != grids[j]).mean() for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(diffs))


def run(model_paths):
    x, levels, cols = load_test()
    pairs = make_pairs(x, levels, cols)
    print(f"{len(pairs)} pairs ({sum(p[2] == 'same' for p in pairs)} same, "
          f"{sum(p[2] == 'cross' for p in pairs)} cross)")

    os.makedirs(OUT_DIR, exist_ok=True)
    rows, var_rows = [], []
    for path in model_paths:
        vae, beta, seed = load_model(path)
        var_rows.append({"beta": beta, "seed": seed, "variety": variety(vae)})
        for pid, (i, j, ptype) in enumerate(pairs):
            dist, grids = interpolate_pair(vae, x[i], x[j])
            for t, g in zip(T_VALUES, grids):
                r = check(g)
                rows.append({
                    "beta": beta, "seed": seed, "pair": pid, "pair_type": ptype,
                    "level_a": levels[i], "col_a": int(cols[i]),
                    "level_b": levels[j], "col_b": int(cols[j]),
                    "latent_dist": round(dist, 3), "t": t,
                    "playable": int(r["playable"]), "reason": r["reason"] or "",
                    "blocker": r["blocker"] or "",
                    "structure": ";".join(structure_labels(g)),
                    "non_empty": int((g != EMPTY).sum()),
                })
        print(f"done beta {beta} seed {seed}")

    write_csv(os.path.join(OUT_DIR, "interp_rows.csv"), rows)
    write_csv(os.path.join(OUT_DIR, "variety.csv"), var_rows)
    return rows, var_rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows, both_ends_playable=False):
    """Print percent playable at each t, per beta and pair group, as the mean and std over seeds.

    When both_ends_playable is True (the main result), keep only pairs whose decoded
    ends at t of 0 and t of 1 are playable for that model, meaning we are really
    interpolating between two playable levels. When it is False (the supporting check),
    keep every pair.
    """
    keep = rows
    if both_ends_playable:
        ends = {}
        for r in rows:
            if r["t"] in (0.0, 1.0):
                key = (r["beta"], r["seed"], r["pair"])
                ends[key] = ends.get(key, 1) * r["playable"]
        keep = [r for r in rows if ends[(r["beta"], r["seed"], r["pair"])]]
        for beta in sorted({r["beta"] for r in rows}):
            kept = [k for k, v in ends.items() if k[0] == beta and v]
            total = [k for k in ends if k[0] == beta]
            print(f"beta {beta}: kept {len(kept)} of {len(total)} (model, pair) runs")

    print("\n% playable by t" + ("  (both ends playable)" if both_ends_playable else ""))
    print("beta  group  " + " ".join(f"{t:>9}" for t in T_VALUES))
    for beta in sorted({r["beta"] for r in keep}):
        for group in ["all", "same", "cross"]:
            line = []
            for t in T_VALUES:
                per_seed = []
                for seed in sorted({r["seed"] for r in keep}):
                    sel = [r["playable"] for r in keep if r["beta"] == beta and r["seed"] == seed
                           and r["t"] == t and (group == "all" or r["pair_type"] == group)]
                    if sel:
                        per_seed.append(100 * np.mean(sel))
                line.append(f"{np.mean(per_seed):4.0f}±{np.std(per_seed):<3.0f}" if per_seed else "      -  ")
            print(f"{beta:<5} {group:<6} " + " ".join(line))


if __name__ == "__main__":
    paths = sorted(glob.glob(os.path.join(MODEL_DIR, "*.pt")))
    rows, var_rows = run(paths)
    # Main result: H1 taken literally, with both decoded ends playable
    summarize(rows, both_ends_playable=True)
    # Supporting check: every pair, including endpoint reconstruction errors
    summarize(rows)
    print("\nvariety (fraction of tiles that differ between random samples):")
    for v in var_rows:
        print(f"  beta {v['beta']} seed {v['seed']}: {v['variety']:.3f}")
