"""Belief-map planner: turn the model's 24-cell occupancy predictions into a cost map.

The v1 controller only used the four adjacent cells and hard thresholds.  This planner
uses the full 5x5 window, keeps a running probability of "is this cell a wall", and runs
Dijkstra where unknown cells are *expensive* instead of free.  That makes the agent
prefer confirmed corridors and explore deliberately rather than gamble on unchecked ones.
"""
from __future__ import annotations

import heapq

DIRS = ((0, 1), (-1, 0), (1, 0), (0, -1))
UNKNOWN_WALL_P = 0.5
WALL_COST = 3.0       # extra cost multiplier for a cell believed to be a wall
WALL_COST_HIGH = 8.0  # cost of a cell the model is confident is a wall (still passable)
UNKNOWN_COST = 1.5    # extra cost for a cell we have not seen yet


def update_belief(wall_p: dict[tuple[int, int], float], position: tuple[int, int],
                  offsets, cell_probs, size: int) -> None:
    """cell_probs[i] = P(traversable) for offsets[i]; store P(wall) for every in-bounds cell.

    Predictions are *decayed* before being merged: a single wrong "wall" prediction must
    not permanently close a real corridor, otherwise the planner can box itself in.
    """
    ar, ac = position
    for (dr, dc), p_free in zip(offsets, cell_probs):
        r, c = ar + dr, ac + dc
        if not (0 <= r < size and 0 <= c < size):
            continue
        p_wall = 1.0 - float(p_free)
        prev = wall_p.get((r, c), UNKNOWN_WALL_P)
        wall_p[(r, c)] = max(prev * 0.85, p_wall)


def cell_cost(p_wall: float) -> float:
    """Never infinite: a suspected wall is expensive but still traversable.

    Returning ``inf`` would let one wrong prediction disconnect the goal and force the
    controller into a blind fallback; a high-but-finite cost lets the planner route
    around suspicion while still preferring confirmed corridors.
    """
    if p_wall >= 0.8:
        return WALL_COST_HIGH
    return 1.0 + UNKNOWN_COST * abs(p_wall - 0.5) * 2.0 + WALL_COST * p_wall


def plan_step(start, goal, size, wall_p, max_expand: int = 4096):
    """Dijkstra over the belief map; returns the first cell to step to (or None)."""
    dist = {start: 0.0}
    prev = {start: None}
    heap = [(0.0, start)]
    expanded = 0
    while heap and expanded < max_expand:
        d, cur = heapq.heappop(heap)
        if cur == goal:
            break
        if d > dist.get(cur, float("inf")):
            continue
        expanded += 1
        for dr, dc in DIRS:
            nxt = (cur[0] + dr, cur[1] + dc)
            if not (0 <= nxt[0] < size and 0 <= nxt[1] < size):
                continue
            cost = cell_cost(wall_p.get(nxt, UNKNOWN_WALL_P))
            if cost == float("inf"):
                continue
            nd = d + cost
            if nd < dist.get(nxt, float("inf")):
                dist[nxt] = nd
                prev[nxt] = cur
                heapq.heappush(heap, (nd, nxt))
    if goal not in prev:
        return None
    step = goal
    while prev[step] is not None and prev[step] != start:
        step = prev[step]
    return step
