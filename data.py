# Load VGLC levels, merge tiles, convert between text, grid, and one hot, and cut windows

import os
import numpy as np
from tiles import MERGE, CHAR_TO_ID, ID_TO_CHAR, NUM_CLASSES

LEVEL_DIR = "TheVGLC/Super Mario Bros/Processed"
WIDTH = 28
STRIDE = 2

# Split by whole level. One of each level type in test.
TEST_LEVELS = ["mario-5-1", "mario-4-2", "mario-6-3"]  # overworld, underground, sky
VAL_LEVELS = ["mario-2-1", "mario-3-3"]                # overworld, sky
# Everything else is used for training

# Levels with moving lifts that the text files don't contain.
# Real windows here can fail the checker; that's a known data limitation.
LIFT_LEVELS = ["mario-1-3", "mario-3-3", "mario-4-2", "mario-5-3", "mario-6-3"]


def load_level(path):
    """Read a level file as a list of strings (one per row)."""
    with open(path) as f:
        return f.read().splitlines()


def merge_text(rows):
    """Replace each raw tile with its merged tile."""
    return ["".join(MERGE[ch] for ch in row) for row in rows]


def text_to_grid(rows):
    """Turn merged text into a 2D array of class ids with shape (14, W)."""
    return np.array([[CHAR_TO_ID[ch] for ch in row] for row in rows], dtype=np.int64)


def grid_to_text(grid):
    """Turn a 2D array of class ids back into a list of strings."""
    return ["".join(ID_TO_CHAR[int(i)] for i in row) for row in grid]


def grid_to_onehot(grid):
    """Turn (H, W) ids into (C, H, W) one hot floats. Channels come first for PyTorch conv."""
    return np.eye(NUM_CLASSES, dtype=np.float32)[grid].transpose(2, 0, 1)


def onehot_to_grid(onehot):
    """Turn (C, H, W) one hot or probabilities into (H, W) ids by taking the argmax over classes."""
    return onehot.argmax(axis=0)


def cut_windows(grid, width=WIDTH, stride=STRIDE):
    """Slide a window across the level. Returns list of (start_col, window)."""
    out = []
    for x in range(0, grid.shape[1] - width + 1, stride):
        out.append((x, grid[:, x:x + width]))
    return out


def load_all_levels(level_dir=LEVEL_DIR):
    """Return {level_name: merged grid} for every level file."""
    levels = {}
    for name in sorted(os.listdir(level_dir)):
        if name.endswith(".txt"):
            rows = merge_text(load_level(os.path.join(level_dir, name)))
            levels[name[:-4]] = text_to_grid(rows)
    return levels


def split_of(level_name):
    if level_name in TEST_LEVELS:
        return "test"
    if level_name in VAL_LEVELS:
        return "val"
    return "train"


def build_dataset(level_dir=LEVEL_DIR, width=WIDTH, stride=STRIDE):
    """Split levels first, then cut windows inside each split.

    Returns a dict keyed by split. Each split holds the window ids in "x", the level
    names in "level", and the start columns in "col". Keeping the level name and start
    column lets us trace any window back to its source.
    """
    data = {s: {"x": [], "level": [], "col": []} for s in ["train", "val", "test"]}
    for name, grid in load_all_levels(level_dir).items():
        s = split_of(name)
        for x, win in cut_windows(grid, width, stride):
            data[s]["x"].append(win)
            data[s]["level"].append(name)
            data[s]["col"].append(x)
    for s in data:
        data[s]["x"] = np.stack(data[s]["x"])
        data[s]["level"] = np.array(data[s]["level"])
        data[s]["col"] = np.array(data[s]["col"])
    return data


def save_dataset(data, path="mario_windows.npz"):
    flat = {}
    for s, d in data.items():
        for k, v in d.items():
            flat[f"{s}_{k}"] = v
    np.savez(path, **flat)


if __name__ == "__main__":
    data = build_dataset()
    for s, d in data.items():
        print(s, d["x"].shape, "levels:", sorted(set(d["level"])))
    save_dataset(data)
    print("saved mario_windows.npz")
