"""Integrity tests for the bundled local Maze data and ``decision.maze_env``.

Only the Python standard library is used so the file can be executed on CPU without
loading model weights or PyTorch.  Run from the repository root::

    python -m unittest tests.test_maze_integrity -v
    python -m unittest discover -s tests -p "test_maze_integrity.py" -v

The geometry checks below re-implement BFS and the 5x5 renderer from the raw JSONL
records instead of calling the production helpers.  The same helpers are then compared
with the published labels and with ``MazeEnv`` so a change in either side is noticed.
"""
from __future__ import annotations

import json
import sys
import unittest
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision.maze_env import DIRECTIONS, WINDOW, MazeEnv  # noqa: E402

DATA_DIR = ROOT / "data" / "local_maze_v1"
SPLITS = ("train", "dev", "test", "calibration", "ood")
# (row delta, col delta) in the order of decision.maze_env.DIRECTIONS
DELTAS = ((0, 1), (-1, 0), (1, 0), (0, -1))

# Protocol numbers documented in README.md / results/final/summary.json.  The test split
# has 44 states and the evaluation budget is 120 steps; an oracle BFS walker only
# reaches 38 of the 44 within that budget (the remaining 6 are larger 32x32 mazes).
TEST_STATE_COUNT = 44
TEST_STEP_BUDGET = 120
TEST_STATES_WITHIN_BUDGET = 38
# Total shortest-path length of the 38 states solved within 120 steps.  oracle_80.json
# and oracle_120.json report the same 38 successes with averages 32.2272727 and
# 37.6818182 over 44 states; both imply 32.2272727*44 - 6*80 == 37.6818182*44 - 6*120
# == 938 shortest-path steps for those states.
TEST_WITHIN_BUDGET_STEP_SUM = 938

_SPLIT_CACHE: dict[str, list[dict]] = {}


def load_split(split: str) -> list[dict]:
    """Read one JSONL split; blank lines are ignored."""
    if split not in _SPLIT_CACHE:
        path = DATA_DIR / f"{split}.jsonl"
        rows: list[dict] = []
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:  # pragma: no cover - failure path
                    raise AssertionError(f"{path.name}:{line_no}: invalid JSON: {exc}") from exc
        _SPLIT_CACHE[split] = rows
    return _SPLIT_CACHE[split]


def env_state(row: dict) -> dict:
    return row["metadata"]["environment_state"]


def walls_of(state: dict) -> set[tuple[int, int]]:
    return {tuple(wall) for wall in state["walls"]}


def maze_label(state: dict) -> str:
    return f"{state.get('size')}x{state.get('size')} at {state['position']}"


def bfs_path(state: dict) -> list[tuple[int, int]] | None:
    """Independent BFS over the true walls; returns cells from position to goal."""
    size = int(state["size"])
    walls = walls_of(state)
    start = tuple(state["position"])
    goal = tuple(state["goal"])
    if start == goal:
        return [start]
    previous: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    queue: deque[tuple[int, int]] = deque([start])
    while queue:
        current = queue.popleft()
        for dr, dc in DELTAS:
            nxt = (current[0] + dr, current[1] + dc)
            if not (0 <= nxt[0] < size and 0 <= nxt[1] < size):
                continue
            if nxt in walls or nxt in previous:
                continue
            previous[nxt] = current
            if nxt == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(previous[path[-1]])
                path.reverse()
                return path
            queue.append(nxt)
    return None


def render_expected_window(state: dict) -> list[str]:
    """Independent implementation of the 5x5 ASCII observation."""
    size = int(state["size"])
    walls = walls_of(state)
    position = tuple(state["position"])
    half = WINDOW // 2
    rows: list[str] = []
    for dr in range(-half, half + 1):
        chars: list[str] = []
        for dc in range(-half, half + 1):
            cell = (position[0] + dr, position[1] + dc)
            if not (0 <= cell[0] < size and 0 <= cell[1] < size):
                chars.append("X")
            elif cell == position:
                chars.append("A")
            elif cell in walls:
                chars.append("#")
            else:
                chars.append(".")
        rows.append("".join(chars))
    return rows


def map_geometry(state: dict) -> tuple[int, frozenset[tuple[int, int]]]:
    return int(state["size"]), frozenset(walls_of(state))


def task_geometry(state: dict) -> tuple[int, frozenset[tuple[int, int]], tuple[int, int]]:
    return int(state["size"]), frozenset(walls_of(state)), tuple(state["goal"])


class MazeDataIntegrityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = {split: load_split(split) for split in SPLITS}
        cls.manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))

    def test_every_split_is_present_and_well_formed(self) -> None:
        self.assertEqual(len(self.rows), len(SPLITS))
        for split in SPLITS:
            rows = self.rows[split]
            self.assertGreater(len(rows), 0, split)
            self.assertEqual(
                len(rows),
                self.manifest["outputs"][split]["rows"],
                f"{split}: JSONL row count disagrees with manifest.json",
            )
            for row in rows:
                self.assertIn("id", row)
                self.assertIn("metadata", row)
                self.assertIn("questions", row)
                self.assertIn("gold", row)
                state = env_state(row)
                self.assertEqual(row["family_id"], "scaled_maze")
                self.assertEqual(row["metadata"]["format_version"], "local_maze_geometry_v1")
                self.assertEqual(int(row["metadata"]["window_size"]), WINDOW)
                # The renderer used by the environment must use the data's window size.
                self.assertEqual(state["game"], "scaled_maze")
                self.assertEqual(set(row["gold"]), set(DIRECTIONS))

    def test_state_ids_are_unique_across_splits(self) -> None:
        for field_name, extractor in (
            ("row id", lambda row: row["id"]),
            ("source_state_id", lambda row: row["metadata"]["source_state_id"]),
        ):
            seen: dict[str, str] = {}
            for split in SPLITS:
                for row in self.rows[split]:
                    value = extractor(row)
                    if value in seen:
                        self.fail(
                            f"{field_name} {value!r} appears in both {seen[value]} and {split}"
                        )
                    seen[value] = split

    def test_source_groups_are_disjoint_across_splits(self) -> None:
        # Many states share one source group, so duplicates *within* a split are
        # expected; only reuse of a group by another split is an overlap.
        groups = {
            split: {row["metadata"]["source_group_id"] for row in self.rows[split]}
            for split in SPLITS
        }
        for i, left in enumerate(SPLITS):
            for right in SPLITS[i + 1 :]:
                shared = groups[left] & groups[right]
                self.assertFalse(
                    shared,
                    f"source groups shared by {left} and {right}: {sorted(shared)}",
                )

    def test_maze_layouts_do_not_overlap_across_splits(self) -> None:
        """No wall layout (size + wall cells) may be reused by another split."""
        seen: dict[tuple[int, frozenset[tuple[int, int]]], str] = {}
        for split in SPLITS:
            current: set[tuple[int, frozenset[tuple[int, int]]]] = set()
            for row in self.rows[split]:
                signature = map_geometry(env_state(row))
                reuse = seen.get(signature)
                self.assertIsNone(
                    reuse,
                    f"maze wall layout reused by {reuse} and {split}",
                )
                current.add(signature)
            for signature in current:
                seen[signature] = split

    def test_maze_tasks_do_not_overlap_across_splits(self) -> None:
        """No (size, walls, goal) task may be reused by another split."""
        seen: dict[tuple[int, frozenset[tuple[int, int]], tuple[int, int]], str] = {}
        for split in SPLITS:
            current: set[tuple[int, frozenset[tuple[int, int]], tuple[int, int]]] = set()
            for row in self.rows[split]:
                signature = task_geometry(env_state(row))
                reuse = seen.get(signature)
                self.assertIsNone(
                    reuse,
                    f"maze task reused by {reuse} and {split}",
                )
                current.add(signature)
            for signature in current:
                seen[signature] = split

    def test_geometry_is_valid_for_every_state(self) -> None:
        for split in SPLITS:
            for row in self.rows[split]:
                state = env_state(row)
                size = int(state["size"])
                walls = walls_of(state)
                position = tuple(state["position"])
                goal = tuple(state["goal"])
                context = f"{split}:{row['id']}"
                self.assertGreater(size, 0, context)
                self.assertEqual(len(walls), len(state["walls"]), f"{context}: duplicate wall")
                for wall in walls:
                    self.assertTrue(
                        0 <= wall[0] < size and 0 <= wall[1] < size,
                        f"{context}: wall {wall} outside {size}x{size}",
                    )
                for label, cell in (("position", position), ("goal", goal)):
                    self.assertTrue(
                        0 <= cell[0] < size and 0 <= cell[1] < size,
                        f"{context}: {label} {cell} outside {size}x{size}",
                    )
                    self.assertNotIn(cell, walls, f"{context}: {label} {cell} is a wall")

    def test_every_goal_is_reachable_from_its_position(self) -> None:
        unreachable: list[str] = []
        for split in SPLITS:
            for row in self.rows[split]:
                state = env_state(row)
                if bfs_path(state) is None:
                    unreachable.append(f"{split}:{row['id']} {maze_label(state)}")
        self.assertFalse(unreachable, "unreachable states:\n" + "\n".join(unreachable))

    def test_labels_match_geometry_and_environment(self) -> None:
        """gold == the four one-cell passability checks == MazeEnv.clear_mask()."""
        for split in SPLITS:
            for row in self.rows[split]:
                state = env_state(row)
                env = MazeEnv.from_state(state)
                expected = [bool(row["gold"][direction]) for direction in DIRECTIONS]
                self.assertEqual(
                    env.clear_mask(),
                    expected,
                    f"{split}:{row['id']}: clear_mask does not match gold",
                )
                # The gold answers must also follow from the raw geometry, not just
                # from the environment implementation.
                for direction, delta in zip(DIRECTIONS, DELTAS):
                    target = (
                        int(state["position"][0]) + delta[0],
                        int(state["position"][1]) + delta[1],
                    )
                    size = int(state["size"])
                    walls = walls_of(state)
                    geometric = (
                        0 <= target[0] < size
                        and 0 <= target[1] < size
                        and target not in walls
                    )
                    self.assertEqual(
                        geometric,
                        bool(row["gold"][direction]),
                        f"{split}:{row['id']}: gold[{direction}] disagrees with geometry",
                    )


class TestSplitBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rows = load_split("test")
        cls.cases: list[tuple[dict, list[tuple[int, int]] | None]] = [
            (row, bfs_path(env_state(row))) for row in rows
        ]

    def test_test_split_size_and_reachability(self) -> None:
        self.assertEqual(len(self.cases), TEST_STATE_COUNT)
        self.assertTrue(
            all(path is not None for _, path in self.cases),
            "test split contains a state whose goal cannot be reached",
        )

    def test_documented_120_step_budget(self) -> None:
        paths = [(row, path) for row, path in self.cases if path is not None]
        within = [(row, path) for row, path in paths if len(path) - 1 <= TEST_STEP_BUDGET]
        beyond = [(row, path) for row, path in paths if len(path) - 1 > TEST_STEP_BUDGET]
        self.assertEqual(len(within), TEST_STATES_WITHIN_BUDGET)
        self.assertEqual(len(beyond), TEST_STATE_COUNT - TEST_STATES_WITHIN_BUDGET)
        self.assertEqual(
            sum(len(path) - 1 for _, path in within),
            TEST_WITHIN_BUDGET_STEP_SUM,
        )
        # README/results report the oracle ceiling by size.  Only 32x32 states fall
        # outside the 120-step budget; all 8x8 and 16x16 states are solved.
        self.assertEqual(len([r for r, _ in paths if int(env_state(r)["size"]) == 32]), 16)
        self.assertEqual(
            {int(env_state(row)["size"]) for row, _ in beyond},
            {32},
        )

    def test_120_step_cap_matches_bfs_simulation(self) -> None:
        """Simulate the cap with MazeEnv itself, not just distance arithmetic."""
        for row, path in self.cases:
            self.assertIsNotNone(path)
            assert path is not None  # for type checkers; validated above
            state = env_state(row)
            distance = len(path) - 1
            env = MazeEnv.from_state(state)
            steps = min(distance, TEST_STEP_BUDGET)
            for cell in path[1 : steps + 1]:
                delta = (
                    cell[0] - env.position[0],
                    cell[1] - env.position[1],
                )
                self.assertIn(delta, DELTAS, f"{row['id']}: non-adjacent BFS step")
                env.step(DELTAS.index(delta))
            if distance <= TEST_STEP_BUDGET:
                self.assertTrue(env.reached, f"{row['id']}: should reach goal within cap")
                self.assertTrue(env.done, f"{row['id']}: should be terminal after goal")
                self.assertEqual(env.steps, distance, row["id"])
                self.assertEqual(env.position, tuple(state["goal"]), row["id"])
            else:
                self.assertFalse(env.reached, f"{row['id']}: unexpectedly reached goal")
                self.assertFalse(env.done, f"{row['id']}: unexpectedly terminal")
                self.assertEqual(env.steps, TEST_STEP_BUDGET, row["id"])
                self.assertEqual(env.position, path[TEST_STEP_BUDGET], row["id"])


class MazeEnvDynamicsTest(unittest.TestCase):
    def test_legal_move_updates_position_steps_and_history(self) -> None:
        env = MazeEnv(size=3, walls=set(), goal=(2, 2), position=(0, 0), seed=7)
        moved, reached = env.step(0)  # east
        self.assertTrue(moved)
        self.assertFalse(reached)
        self.assertEqual(env.position, (0, 1))
        self.assertEqual(env.steps, 1)
        self.assertEqual(env.history, [(0, 1)])
        self.assertFalse(env.done)
        self.assertFalse(env.reached)

    def test_wall_collision_is_a_step_but_not_a_move(self) -> None:
        walls = {(0, 1), (1, 0), (1, 2), (2, 1)}
        env = MazeEnv(size=3, walls=walls, goal=(0, 0), position=(1, 1), seed=11)
        self.assertEqual(env.clear_mask(), [False, False, False, False])
        for action in range(4):
            moved, reached = env.step(action)
            self.assertFalse(moved)
            self.assertFalse(reached)
            self.assertFalse(env.done)
            self.assertEqual(env.position, (1, 1))
        self.assertEqual(env.steps, 4)
        self.assertEqual(env.history, [])
        self.assertFalse(env.reached)

    def test_out_of_bounds_target_is_blocked(self) -> None:
        env = MazeEnv(size=3, walls=set(), goal=(2, 2), position=(0, 0), seed=3)
        # north and west leave the maze; east and south are free
        self.assertEqual(env.clear_mask(), [True, False, True, False])
        moved_north, _ = env.step(1)
        moved_west, _ = env.step(3)
        self.assertFalse(moved_north)
        self.assertFalse(moved_west)
        self.assertEqual(env.position, (0, 0))
        self.assertEqual(env.steps, 2)
        self.assertFalse(env.is_free((-1, 0)))
        self.assertFalse(env.is_free((0, -1)))
        self.assertFalse(env.is_free((3, 3)))

    def test_reaching_goal_terminates_and_freezes_the_episode(self) -> None:
        env = MazeEnv(size=2, walls=set(), goal=(1, 1), position=(0, 0), seed=5)
        moved, reached = env.step(0)  # east -> (0, 1)
        self.assertTrue(moved)
        self.assertFalse(reached)
        self.assertFalse(env.done)
        moved, reached = env.step(2)  # south -> goal
        self.assertTrue(moved)
        self.assertTrue(reached)
        self.assertTrue(env.reached)
        self.assertTrue(env.done)
        self.assertEqual(env.position, (1, 1))
        self.assertEqual(env.steps, 2)
        self.assertEqual(env.history, [(0, 1), (1, 1)])

        # After termination, even a legal action must not change state or step count.
        moved, reached = env.step(3)  # west is legal but the episode is over
        self.assertFalse(moved)
        self.assertTrue(reached)
        self.assertEqual(env.position, (1, 1))
        self.assertEqual(env.steps, 2)
        self.assertEqual(env.history, [(0, 1), (1, 1)])

    def test_reward_values(self) -> None:
        env = MazeEnv(size=2, walls=set(), goal=(1, 1), position=(0, 0))
        self.assertEqual(env.reward(True, True), 1.0)
        self.assertEqual(env.reward(False, True), 1.0)
        self.assertEqual(env.reward(False, False), -0.5)
        self.assertEqual(env.reward(True, False), -0.01)

    def test_observation_window_at_top_left_boundary(self) -> None:
        env = MazeEnv(size=2, walls={(1, 1)}, goal=(1, 0), position=(0, 0))
        self.assertEqual(
            env.render_window(),
            [
                "XXXXX",
                "XXXXX",
                "XXA.X",
                "XX.#X",
                "XXXXX",
            ],
        )
        window = [line for line in env.render_window()]
        self.assertEqual(len(window), WINDOW)
        self.assertTrue(all(len(line) == WINDOW for line in window))
        self.assertEqual(window[WINDOW // 2][WINDOW // 2], "A")

    def test_observation_boundaries_for_every_data_state(self) -> None:
        for split in SPLITS:
            for row in load_split(split):
                state = env_state(row)
                env = MazeEnv.from_state(state)
                expected = render_expected_window(state)
                window = env.render_window()
                self.assertEqual(window, expected, f"{split}:{row['id']}")
                self.assertEqual(len(window), WINDOW)
                self.assertTrue(all(len(line) == WINDOW for line in window))
                self.assertEqual(window[WINDOW // 2][WINDOW // 2], "A")
                flattened = "".join(window)
                self.assertEqual(flattened.count("A"), 1)
                self.assertTrue(set(flattened) <= {"#", ".", "A", "X"})
                # A 5x5 window can only show as many cells as lie inside the maze.
                inside = sum(
                    1
                    for dr in range(-(WINDOW // 2), WINDOW // 2 + 1)
                    for dc in range(-(WINDOW // 2), WINDOW // 2 + 1)
                    if env.inside((env.position[0] + dr, env.position[1] + dc))
                )
                self.assertEqual(flattened.count("X"), WINDOW * WINDOW - inside)

    def test_state_text_contains_coordinates_and_rendered_map(self) -> None:
        env = MazeEnv(size=2, walls={(1, 1)}, goal=(1, 0), position=(0, 0))
        lines = env.state_text().splitlines()
        self.assertEqual(len(lines), WINDOW + 2)
        self.assertTrue(lines[0].startswith("Agent coordinate: (0,0);"))
        self.assertEqual(lines[1], "Local map:")
        self.assertEqual(lines[2:], env.render_window())


if __name__ == "__main__":
    unittest.main()
