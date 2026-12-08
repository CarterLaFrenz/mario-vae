# Structure check that labels broken pipes.
#
# pipe_unpaired means a left piece without its right piece, or a right without its left.
# pipe_no_top means a pipe body with nothing pipe shaped above it.
# pipe_floating means the bottom of a pipe is not resting on a solid tile.
# Pieces cut off by the window edge are fine, so edge columns and rows are skipped.

from tiles import CHAR_TO_ID

TL, TR = CHAR_TO_ID["<"], CHAR_TO_ID[">"]
BL, BR = CHAR_TO_ID["["], CHAR_TO_ID["]"]
GROUND_IDS = {CHAR_TO_ID["X"], CHAR_TO_ID["S"], CHAR_TO_ID["?"]}

PAIR_RIGHT = {TL: TR, BL: BR}   # maps a left piece to the right piece it needs
PAIR_LEFT = {TR: TL, BR: BL}    # maps a right piece to the left piece it needs
ABOVE_OK = {BL: {TL, BL}, BR: {TR, BR}}  # what may sit above a body piece
PIPE_IDS = {TL, TR, BL, BR}


def check_structure(grid):
    """Return a list of (label, row, col) problems. An empty list means the window is clean."""
    H, W = grid.shape
    problems = []
    for r in range(H):
        for c in range(W):
            t = int(grid[r, c])
            if t not in PIPE_IDS:
                continue

            # Left and right pairing. Skip it if the partner would be off the window.
            if t in PAIR_RIGHT and c + 1 < W and grid[r, c + 1] != PAIR_RIGHT[t]:
                problems.append(("pipe_unpaired", r, c))
            if t in PAIR_LEFT and c - 1 >= 0 and grid[r, c - 1] != PAIR_LEFT[t]:
                problems.append(("pipe_unpaired", r, c))

            # Body pieces need a top or more body above them
            if t in ABOVE_OK and r - 1 >= 0 and int(grid[r - 1, c]) not in ABOVE_OK[t]:
                problems.append(("pipe_no_top", r, c))

            # Lowest pipe piece in this column must sit on ground
            if r + 1 < H:
                below = int(grid[r + 1, c])
                if below not in PIPE_IDS and below not in GROUND_IDS:
                    problems.append(("pipe_floating", r, c))
    return problems


def structure_labels(grid):
    """Just the set of labels, handy for counting failure types."""
    return sorted({label for label, _, _ in check_structure(grid)})
