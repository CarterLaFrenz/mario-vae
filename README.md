# Mario VAE: does latent interpolation stay playable?

Train a VAE on Super Mario Bros. levels (VGLC), interpolate between pairs of real
level windows in latent space, and check whether the blended levels can still be beaten.
Main experiment: how β (the KL weight) changes the playability dip at the midpoint.

## Setup

```
git clone https://github.com/TheVGLC/TheVGLC.git
pip install torch numpy matplotlib scikit-learn
```

The `TheVGLC` folder must sit next to these scripts (`data.py` reads
`TheVGLC/Super Mario Bros/Processed`).

## Run order

| Step | Command | Output |
|---|---|---|
| 1. Build the dataset | `python data.py` | `mario_windows.npz` |
| 2. Check parser + checker | `python tests.py` | 14/14 should pass |
| 3. Train all 9 models | `python train.py --sweep` | `models/*.pt`, `models/*_history.json` |
| 4. Test accuracy | `python evaluate.py` | `results/test_metrics.csv` |
| 5. Interpolation experiment | `python interpolate.py` | `results/interp_rows.csv`, `results/variety.csv` |
| 6. Result plots | `python plots.py` | `figures/*.png` |
| 7. Gallery + t-SNE | `python gallery.py` | `figures/gallery_*.png`, `figures/tsne_*.png` |

Steps 4–7 need step 3 to have finished. Steps 6–7 need steps 4–5.

## Files

| File | What it does |
|---|---|
| `tiles.py` | Tile vocabulary: raw VGLC tiles merged into 8 classes |
| `data.py` | Load, merge, text ↔ grid ↔ one-hot, split by level, cut 14×28 windows (stride 2) |
| `checker.py` | Playability: BFS over standable cells, box jump (5 up, 7 across) with up-across-down path |
| `structure.py` | Broken-pipe labels: unpaired, no top, floating |
| `tests.py` | Round trip, merge counts, split leakage, checker on real + broken levels |
| `model.py` | Conv VAE, 32-d latent, about 600K parameters |
| `dataset.py` | PyTorch dataset of (one-hot, ids) pairs |
| `ELBO.py` | Categorical NLL (summed over cells) + β·KL |
| `train.py` | Training loop; keeps the best-validation checkpoint |
| `evaluate.py` | Test reconstruction accuracy, non-empty accuracy, all-sky baseline |
| `interpolate.py` | 150 same-type + 150 cross-type test pairs, 11 steps each, checker on every output |
| `plots.py` | Playability vs t, dip depth, variety/accuracy trade-off, failure types, training curves |
| `gallery.py` | Interpolation strips, random samples, reconstructions, t-SNE |

## Design choices

- **Split by level:** test = 5-1, 4-2, 6-3 (one per level type); val = 2-1, 3-3; train = the rest.
- **Tiles:** enemies and coins become empty; cannons become ground; the two question-block tiles are merged; the four pipe pieces are kept so the structure check works.
- **Checker:** calibrated on real windows as the smallest box where every window outside the lift levels passes. Known limitations: it ignores enemies, the lift levels (1-3, 3-3, 4-2, 5-3, 6-3) have moving platforms that aren't in the data, and the box allows 5 up and 7 across in one jump, so beatable rates run slightly high.
- **Main result:** only pairs whose decoded endpoints (t = 0 and t = 1) are both playable, matching H1's "between two playable levels". The all-pairs view is printed as a supporting check.
- **Dip depth:** 100 − % playable at t = 0.5, for the pairs with both ends playable.
