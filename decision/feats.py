"""Per-step features fed to the Choice head.

The model only sees a 5x5 window, so without a trace of where it has been it cannot tell
"I just came from there" from "that way is unexplored" and oscillates between two cells.
These features give it a minimal memory: how often each neighbouring cell was entered,
plus the remaining step budget and the goal delta.
"""
from __future__ import annotations

DIRS = ((0, 1), (-1, 0), (1, 0), (0, -1))


def make_feats(position, goal, size: int, visited: dict[tuple[int, int], int] | None,
               remaining: int, budget: int) -> list[float]:
    gd_r = (goal[0] - position[0]) / size
    gd_c = (goal[1] - position[1]) / size
    rem = max(0.0, min(1.0, remaining / budget))
    counts = []
    for dr, dc in DIRS:
        nxt = (position[0] + dr, position[1] + dc)
        counts.append(min(1.0, (visited or {}).get(nxt, 0) / 4.0))
    return [gd_r, gd_c, rem] + counts


FEAT_DIM = 7
