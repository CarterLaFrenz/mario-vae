# Train one VAE (one beta, one seed) and keep the checkpoint with the best val loss.
# Run one model with python train.py with the beta and seed flags, for example beta 1 and seed 0.
# Run with the sweep flag to do all 9 runs, which is betas 0.5, 1, and 4 times seeds 0, 1, and 2.

import argparse
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from ELBO import ELBO
from model import VAE, LATENT_DIM
from dataset import MarioDataset
from tiles import EMPTY

NPZ = "mario_windows.npz"
OUT_DIR = "models"
EPOCHS = 250
BATCH = 64
LR = 1e-3


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_epoch(vae, loader, optimizer, device, beta):
    vae.train()
    total_loss = 0.0
    # add the batch loss
    batch_losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits, mu, logvar, _ = vae(x)
        loss, _, _ = ELBO(y, logits, mu, logvar, beta)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        # append the loss
        batch_losses.append(loss.item())
    return total_loss / len(loader), batch_losses


@torch.no_grad()
def eval_epoch(vae, loader, device, beta):
    """Loss parts and tile accuracy. Uses mu without sampling so results are repeatable."""
    vae.eval()
    loss_sum = nll_sum = kl_sum = 0.0
    correct = total = 0
    correct_ne = total_ne = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        mu, logvar = vae.encode(x)
        logits = vae.decode(mu)
        loss, nll, kl = ELBO(y, logits, mu, logvar, beta)
        n = x.size(0)
        loss_sum += loss.item() * n
        nll_sum += nll.item() * n
        kl_sum += kl.item() * n

        # accuracy over all tiles and over nonempty tiles only
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
        ne = y != EMPTY
        correct_ne += ((pred == y) & ne).sum().item()
        total_ne += ne.sum().item()

    n = len(loader.dataset)
    return {"loss": loss_sum / n, "nll": nll_sum / n, "kl": kl_sum / n,
            "acc": correct / total, "acc_nonempty": correct_ne / total_ne}


def train_run(beta, seed, epochs=EPOCHS, npz=NPZ, out_dir=OUT_DIR, verbose=True):
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader = DataLoader(MarioDataset(npz, "train"), batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(MarioDataset(npz, "val"), batch_size=BATCH)

    vae = VAE(LATENT_DIM).to(device)
    optimizer = torch.optim.Adam(vae.parameters(), lr=LR)

    os.makedirs(out_dir, exist_ok=True)
    name = f"beta{beta}_seed{seed}"
    best_val = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, _ = train_epoch(vae, train_loader, optimizer, device, beta)
        val = eval_epoch(vae, val_loader, device, beta)
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items()}})

        # keep the best val checkpoint
        if val["loss"] < best_val:
            best_val = val["loss"]
            torch.save({"state_dict": vae.state_dict(), "beta": beta, "seed": seed,
                        "epoch": epoch, "latent_dim": LATENT_DIM},
                       os.path.join(out_dir, name + ".pt"))

        if verbose and (epoch % 25 == 0 or epoch == 1):
            print(f"{name} ep {epoch:3d} | train {train_loss:7.2f} | val {val['loss']:7.2f} "
                  f"(nll {val['nll']:6.2f}, kl {val['kl']:5.2f}) | "
                  f"acc {val['acc']:.3f}, non-empty {val['acc_nonempty']:.3f}")

    with open(os.path.join(out_dir, name + "_history.json"), "w") as f:
        json.dump(history, f)
    best = min(history, key=lambda h: h["val_loss"])
    print(f"{name} best epoch {best['epoch']}: val loss {best['val_loss']:.2f}, "
          f"acc {best['val_acc']:.3f}, non-empty {best['val_acc_nonempty']:.3f}")
    return history


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()

    if args.sweep:
        for beta in [0.5, 1.0, 4.0]:
            for seed in [0, 1, 2]:
                train_run(beta, seed, args.epochs)
    else:
        train_run(args.beta, args.seed, args.epochs)
