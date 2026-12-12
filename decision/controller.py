"""Turn safety probabilities into an action, and score the risk of a situation.

The dataset only supervises "can I move in this direction" (four booleans); it does
not supervise which direction to pick.  Choice is therefore composed: mask the
directions the model believes are blocked, then prefer the legal move that reduces
Manhattan distance to the goal, with epsilon-greedy exploration.
"""
from __future__ import annotations

import random

DIR_DELTAS = ((0, 1), (-1, 0), (1, 0), (0, -1))  # east, north, south, west


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def choose(
    safety_probs: list[float],
    position: tuple[int, int],
    goal: tuple[int, int],
    rng: random.Random | None = None,
    epsilon: float = 0.1,
) -> tuple[int, dict]:
    """Return ``(action, info)``; info carries the candidate distribution and reason."""
    rng = rng or random.Random()
    legal = [i for i, p in enumerate(safety_probs) if p >= 0.5]
    candidates = legal if legal else list(range(4))

    if legal and rng.random() < epsilon:
        action = rng.choice(legal)
        return action, {"candidates": candidates, "reason": "explore", "legal": legal}

    def score(a: int) -> tuple[int, float]:
        dr, dc = DIR_DELTAS[a]
        nxt = (position[0] + dr, position[1] + dc)
        # prefer moves that get closer, then higher safety
        return (manhattan(nxt, goal), -safety_probs[a])

    action = min(candidates, key=score)
    return action, {"candidates": candidates, "reason": "goal", "legal": legal}


def risk_level(safety_probs: list[float], n_levels: int = 5) -> int:
    """0 = safe, n_levels-1 = boxed in. Derived from the worst direction."""
    worst = 1.0 - min(safety_probs)
    level = int(round(worst * (n_levels - 1)))
    return max(0, min(n_levels - 1, level))
