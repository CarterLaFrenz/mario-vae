# Run with python tests.py
# Stage 1 tests the parser and dataset. Stage 2 tests the checker and structure check.

import os
from collections import Counter
import numpy as np

from tiles import MERGE, CLASSES, CHAR_TO_ID
from data import (LEVEL_DIR, LIFT_LEVELS, load_level, merge_text, text_to_grid,
                  grid_to_text, grid_to_onehot, onehot_to_grid, cut_windows,
                  load_all_levels, build_dataset)
from checker import check
from structure import structure_labels

E, X, S = CHAR_TO_ID["-"], CHAR_TO_ID["X"], CHAR_TO_ID["S"]
TL, TR, BL, BR = (CHAR_TO_ID[c] for c in "<>[]")


def raw_levels():
    out = {}
    for name in sorted(os.listdir(LEVEL_DIR)):
        if name.endswith(".txt"):
            out[name[:-4]] = load_level(os.path.join(LEVEL_DIR, name))
    return out


# Stage 1

def test_tiles_match_legend():
    # Every tile in the data must be in our merge table, and vice versa
    seen = set("".join("".join(rows) for rows in raw_levels().values()))
    assert seen == set(MERGE), f"data tiles {seen} != merge table {set(MERGE)}"


def test_levels_shape():
    for name, rows in raw_levels().items():
        assert len(rows) == 14, name
        assert len(set(len(r) for r in rows)) == 1, f"{name} has ragged rows"


def test_round_trip():
    # Going from merged text to grid to one hot and back to grid and text must give the same thing
    for name, rows in raw_levels().items():
        merged = merge_text(rows)
        grid = text_to_grid(merged)
        back = grid_to_text(onehot_to_grid(grid_to_onehot(grid)))
        assert back == merged, f"round trip failed on {name}"
        for x, win in cut_windows(grid):
            assert grid_to_text(onehot_to_grid(grid_to_onehot(win))) == \
                [r[x:x + win.shape[1]] for r in merged], f"{name} window {x}"


def test_merge_counts():
    # Each merged class count must equal the sum of the raw tiles mapped into it
    raw = Counter()
    merged = Counter()
    for rows in raw_levels().values():
        raw.update("".join(rows))
        merged.update("".join(merge_text(rows)))
    for cls in CLASSES:
        expected = sum(n for ch, n in raw.items() if MERGE[ch] == cls)
        assert merged[cls] == expected, f"{cls}: {merged[cls]} != {expected}"
    assert sum(merged.values()) == sum(raw.values())


def test_split_no_leak():
    data = build_dataset()
    sets = {s: set(d["level"]) for s, d in data.items()}
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])
    # Every window traces back to its exact spot in the source level
    levels = load_all_levels()
    for d in data.values():
        for win, name, col in zip(d["x"], d["level"], d["col"]):
            assert np.array_equal(win, levels[name][:, col:col + win.shape[1]])


# Stage 2 helpers

def flat(width=28):
    """Flat ground along the bottom row."""
    g = np.full((14, width), E)
    g[13, :] = X
    return g


def pipe(g, col, height):
    """Put a pipe standing on the ground, `height` tiles tall."""
    top = 13 - height
    g[top, col], g[top, col + 1] = TL, TR
    for r in range(top + 1, 13):
        g[r, col], g[r, col + 1] = BL, BR


# Stage 2 checker tests

def test_real_windows():
    levels = load_all_levels()
    reasons = Counter()
    bad = []
    for name, grid in levels.items():
        for x, win in cut_windows(grid):
            r = check(win)
            reasons[r["reason"] or "playable"] += 1
            if r["reason"] == "unreachable" and name not in LIFT_LEVELS:
                bad.append((name, x, r))
    print("  real windows:", dict(reasons))
    assert not bad, f"real windows fail outside lift levels: {bad[:5]}"


def test_gap_width():
    g = flat()
    g[13, 10:16] = E                       # 6 wide gap, so the jump is 7 across
    assert check(g)["playable"]
    g[13, 10:17] = E                       # 7 wide gap, so the jump is 8 across
    r = check(g)
    assert not r["playable"] and r["blocker"] == "gap_too_wide", r


def test_removed_ground():
    g = flat()
    g[13, 3:25] = E                        # most of the floor gone
    assert not check(g)["playable"]


def test_wall_height():
    g = flat()
    g[8:13, 12] = X                        # 5 tall, so reachable
    assert check(g)["playable"]
    g[7, 12] = X                           # 6 tall, so too high
    r = check(g)
    assert not r["playable"] and r["blocker"] == "too_high", r


def test_ceiling_blocks_jump():
    g = flat()
    g[10:13, 14:] = X                      # 3 tall step up
    assert check(g)["playable"]
    g[0:12, :14] = S                       # 1 tall tunnel with a solid ceiling down to row 11
    assert not check(g)["playable"]


def test_no_jumping_through_walls():
    # Thin 2 wide pipe taller than Mario can jump, ground on both sides.
    # A plain box would let him pass through it.
    g = flat()
    pipe(g, 12, 8)
    assert not check(g)["playable"]


def test_no_start_no_goal():
    g = flat()
    g[13, 0:2] = E
    assert check(g)["reason"] == "no_start"
    g = flat()
    g[13, 26:] = E
    assert check(g)["reason"] == "no_goal"


# Stage 2 structure tests

def test_real_pipes_clean():
    for name, grid in load_all_levels().items():
        for x, win in cut_windows(grid):
            assert structure_labels(win) == [], f"{name} window {x}"


def test_broken_pipes():
    g = flat(); pipe(g, 10, 3)
    assert structure_labels(g) == []
    g = flat(); pipe(g, 10, 3); g[11, 11] = E              # missing right body piece
    assert "pipe_unpaired" in structure_labels(g)
    g = flat(); pipe(g, 10, 3); g[10, 10:12] = E           # top removed
    assert "pipe_no_top" in structure_labels(g)
    g = flat(); pipe(g, 10, 3); g[13, 10:12] = E           # nothing under it
    assert "pipe_floating" in structure_labels(g)
    g = flat(); pipe(g, 26, 2)
    assert structure_labels(g[:, :27]) == []               # pipe cut by window edge is fine


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except AssertionError as e:
            failed += 1
            print("FAIL", name, "-", e)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
