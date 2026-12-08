# Playability checker. It runs a BFS over the cells Mario can stand on.
#
# Jump rule: from (r, c), Mario can reach (r2, c2) if all of these hold.
# c2 is at most MAX_ACROSS columns away.
# r2 is at most MAX_UP rows higher. Any amount lower is fine.
# There is some peak row pk where column c is clear from r up to pk (going up and
# checking the ceiling), row pk is clear from c to c2 (going across), and column c2
# is clear from pk down to r2 (coming down).
# Walking and falling are just short jumps with the peak at the takeoff row.
# Enemies are already merged into empty. Mario needs one tile of headroom, as small Mario.

from collections import deque
from tiles import EMPTY, SOLID_IDS

# Calibrated on real windows. This is the smallest box where every window outside the
# lift levels passes (see tests.py). Known limit: it allows 5 up and 7 across
# in one jump, which real Mario can't do, so beatable rates run slightly high.
MAX_UP = 5
MAX_ACROSS = 7


def is_standable(grid, r, c):
    """Empty cell with something solid right under it."""
    H = grid.shape[0]
    if grid[r, c] != EMPTY or r + 1 >= H:
        return False
    return int(grid[r + 1, c]) in SOLID_IDS


def col_clear(grid, c, top, bottom):
    """True if column c is empty from row top to row bottom (inclusive)."""
    return all(grid[r, c] == EMPTY for r in range(top, bottom + 1))


def row_clear(grid, r, c1, c2):
    """True if row r is empty from c1 to c2 (inclusive, either order)."""
    lo, hi = min(c1, c2), max(c1, c2)
    return all(grid[r, c] == EMPTY for c in range(lo, hi + 1))


def can_jump(grid, r, c, r2, c2, max_up):
    # The peak must be at least as high as both ends and at most max_up above takeoff
    highest_peak = max(r - max_up, 0)
    for pk in range(min(r, r2), highest_peak - 1, -1):
        if not col_clear(grid, c, pk, r):
            break  # hit a ceiling, so going higher won't help
        if row_clear(grid, pk, c, c2) and col_clear(grid, c2, pk, r2):
            return True
    return False


def neighbors(grid, r, c, max_up, max_across):
    H, W = grid.shape
    for c2 in range(max(c - max_across, 0), min(c + max_across, W - 1) + 1):
        if c2 == c:
            continue
        for r2 in range(max(r - max_up, 0), H):
            if is_standable(grid, r2, c2) and can_jump(grid, r, c, r2, c2, max_up):
                yield r2, c2


def check(grid, max_up=MAX_UP, max_across=MAX_ACROSS):
    """Return a dict with playable, reason, furthest column reached, and blocker."""
    H, W = grid.shape
    starts = [(r, 0) for r in range(H) if is_standable(grid, r, 0)]
    goals = [(r, W - 1) for r in range(H) if is_standable(grid, r, W - 1)]

    if not starts:
        return {"playable": False, "reason": "no_start", "furthest": 0, "blocker": None}
    if not goals:
        return {"playable": False, "reason": "no_goal", "furthest": None, "blocker": None}

    # BFS from every start cell at once
    seen = set(starts)
    queue = deque(starts)
    while queue:
        r, c = queue.popleft()
        if c == W - 1:
            return {"playable": True, "reason": None, "furthest": W - 1, "blocker": None}
        for nxt in neighbors(grid, r, c, max_up, max_across):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)

    # Not reached, so figure out what blocked the furthest point
    furthest = max(c for _, c in seen)
    ahead = range(furthest + 1, min(furthest + max_across, W - 1) + 1)
    has_ground_ahead = any(is_standable(grid, r, c) for c in ahead for r in range(H))
    blocker = "too_high" if has_ground_ahead else "gap_too_wide"
    return {"playable": False, "reason": "unreachable", "furthest": furthest, "blocker": blocker}
