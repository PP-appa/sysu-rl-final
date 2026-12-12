"""Tiny maze environment whose observation matches the NanoJev Maze state format.

The dataset stores, for every state, a 5x5 local window rendered as ASCII and four
boolean questions (is the cell to the east/north/south/west free?).  This module
rebuilds the full maze from ``metadata.environment_state`` so the same renderer can
be used for training, evaluation and (later) PPO rollouts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

DIRECTIONS = ("clear_east", "clear_north", "clear_south", "clear_west")
# (row delta, col delta) for each direction, in the same order as DIRECTIONS
DELTAS = ((0, 1), (-1, 0), (1, 0), (0, -1))
WINDOW = 5


@dataclass
class MazeEnv:
    size: int
    walls: set[tuple[int, int]]
    goal: tuple[int, int]
    position: tuple[int, int]
    seed: int = 0
    steps: int = 0
    done: bool = False
    reached: bool = False
    history: list[tuple[int, int]] = field(default_factory=list)

    @classmethod
    def from_state(cls, env_state: dict) -> "MazeEnv":
        """Build from the ``metadata.environment_state`` block stored in the dataset."""
        return cls(
            size=int(env_state["size"]),
            walls={tuple(w) for w in env_state["walls"]},
            goal=tuple(env_state["goal"]),
            position=tuple(env_state["position"]),
            seed=int(env_state.get("seed", 0)),
        )

    # ---------- queries ----------
    def inside(self, pos: tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self.size and 0 <= c < self.size

    def is_free(self, pos: tuple[int, int]) -> bool:
        return self.inside(pos) and pos not in self.walls

    def clear_mask(self) -> list[bool]:
        """True for each direction that a one-cell move would succeed."""
        return [self.is_free(self.target(d)) for d in range(4)]

    def target(self, action: int) -> tuple[int, int]:
        dr, dc = DELTAS[action]
        return (self.position[0] + dr, self.position[1] + dc)

    # ---------- rendering ----------
    def render_window(self) -> list[str]:
        """ASCII 5x5 window centred on the agent: '#' wall, '.' open, 'A' agent, 'X' outside."""
        ar, ac = self.position
        rows = []
        for dr in range(-(WINDOW // 2), WINDOW // 2 + 1):
            line = []
            for dc in range(-(WINDOW // 2), WINDOW // 2 + 1):
                pos = (ar + dr, ac + dc)
                if not self.inside(pos):
                    line.append("X")
                elif pos == self.position:
                    line.append("A")
                elif pos in self.walls:
                    line.append("#")
                else:
                    line.append(".")
            rows.append("".join(line))
        return rows

    def state_text(self) -> str:
        """The exact prompt prefix used by the NanoJev Maze subset."""
        head = (
            f"Agent coordinate: ({self.position[0]},{self.position[1]}); zero-based row and column. "
            "Rows increase south; columns increase east. The local window is centered on A. "
            "'#': wall; '.': open; 'A': agent; 'X': outside.\nLocal map:\n"
        )
        return head + "\n".join(self.render_window())

    # ---------- dynamics ----------
    def step(self, action: int) -> tuple[bool, bool]:
        """Move one cell. Returns ``(moved, reached_goal)``."""
        if self.done:
            return False, self.reached
        self.steps += 1
        nxt = self.target(action)
        moved = self.is_free(nxt)
        if moved:
            self.position = nxt
            self.history.append(self.position)
        self.reached = self.position == self.goal
        self.done = self.reached
        return moved, self.reached

    def reward(self, moved: bool, reached: bool) -> float:
        """Sparse-ish reward used by PPO: goal +1, wall -0.5, small step cost."""
        if reached:
            return 1.0
        if not moved:
            return -0.5
        return -0.01


def load_envs(records: Iterable[dict]) -> list[MazeEnv]:
    return [MazeEnv.from_state(r["metadata"]["environment_state"]) for r in records]
