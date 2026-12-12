"""Generate the three supervision signals for the decision model.

Choice : BFS optimal first action on the *true* map.
Noul   : P(reach goal within B steps) estimated by rolling out the reference policy.
Score  : per-action risk = P(shortest-path distance does not decrease within k steps).

Reference policy (``ref-v1``) is an oracle-greedy walker: it uses the true walls (only
during label generation) and walks towards the goal with 10% random exploration.  It is
model-free, so labels stay reproducible even as the network is retrained; the trade-off
is documented in docs/DECISION_OUTPUTS.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decision.data import load_rows  # noqa: E402
from decision.maze_env import MazeEnv, load_envs  # noqa: E402

DIRS = ((0, 1), (-1, 0), (1, 0), (0, -1))
B_BUDGET = 80
K_SAMPLES = 20
K_HORIZON = 5
LEVELS = 5


def bfs_path(env: MazeEnv):
    """BFS from current position to goal over true free cells; returns list of cells."""
    start, goal = env.position, env.goal
    prev = {start: None}
    q = collections.deque([start])
    while q:
        cur = q.popleft()
        if cur == goal:
            break
        for dr, dc in DIRS:
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in prev or not env.is_free(nxt):
                continue
            prev[nxt] = cur
            q.append(nxt)
    if goal not in prev:
        return None
    path = [goal]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    path.reverse()
    return path


def build_dist_map(env: MazeEnv) -> dict[tuple[int, int], int]:
    """BFS from the goal over true free cells: distance-to-goal lookup in O(1)."""
    dist = {env.goal: 0}
    q = collections.deque([env.goal])
    while q:
        cur = q.popleft()
        for dr, dc in DIRS:
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in dist or not env.is_free(nxt):
                continue
            dist[nxt] = dist[cur] + 1
            q.append(nxt)
    return dist


def bfs_distance(env: MazeEnv, pos=None) -> int:
    start = pos or env.position
    seen = {start: 0}
    q = collections.deque([start])
    while q:
        cur = q.popleft()
        if cur == env.goal:
            return seen[cur]
        for dr, dc in DIRS:
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in seen or not env.is_free(nxt):
                continue
            seen[nxt] = seen[cur] + 1
            q.append(nxt)
    return 10 ** 6


def first_action(env: MazeEnv, path) -> int:
    if not path or len(path) < 2:
        return -1
    delta = (path[1][0] - env.position[0], path[1][1] - env.position[1])
    return DIRS.index(delta)


def oracle_greedy_action(env: MazeEnv, rng: random.Random, dist_map: dict, epsilon: float = 0.1) -> int:
    legal = [i for i in range(4) if env.is_free(env.target(i))]
    if not legal:
        return 0
    if rng.random() < epsilon:
        return rng.choice(legal)

    def score(i):
        dr, dc = DIRS[i]
        nxt = (env.position[0] + dr, env.position[1] + dc)
        return (dist_map.get(nxt, 10 ** 6), -i)

    return min(legal, key=score)


def rollout_success(env: MazeEnv, rng: random.Random, budget: int, dist_map: dict) -> bool:
    env = MazeEnv(env.size, set(env.walls), env.goal, env.position, env.seed)
    for _ in range(budget):
        a = oracle_greedy_action(env, rng, dist_map)
        _, reached = env.step(a)
        if reached:
            return True
    return False


def score_label(env: MazeEnv, action: int, rng: random.Random, dist_map: dict) -> float:
    """P(no progress within K_HORIZON steps | first action = action, then careless play).

    The continuation policy here is *random legal moves* rather than the greedy reference:
    with a near-optimal continuation almost every action makes progress, so the risk label
    collapses to ~0 and carries no information.  Random continuation asks "how bad can it
    get if I take this action and then act carelessly", which has real variance.
    """
    bad = 0
    for _ in range(K_SAMPLES):
        e = MazeEnv(env.size, set(env.walls), env.goal, env.position, env.seed)
        d0 = dist_map.get(e.position, 10 ** 6)
        moved, reached = e.step(action)
        progressed = reached or (moved and dist_map.get(e.position, 10 ** 6) < d0)
        for _ in range(K_HORIZON - 1):
            if progressed or e.done:
                break
            legal = [i for i in range(4) if e.is_free(e.target(i))]
            e.step(rng.choice(legal) if legal else 0)
            if dist_map.get(e.position, 10 ** 6) < d0:
                progressed = True
                break
        if not progressed:
            bad += 1
    return bad / K_SAMPLES


def to_level(p: float) -> int:
    edges = (0.1, 0.3, 0.6, 0.9)
    for i, e in enumerate(edges):
        if p < e:
            return i
    return LEVELS - 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/local_maze_v1")
    ap.add_argument("--out_dir", default="data/labels")
    ap.add_argument("--budget", type=int, default=B_BUDGET)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    rng = random.Random(0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "dev", "test", "ood"):
        rows = load_envs(load_rows(Path(args.data_dir) / f"{split}.jsonl"))
        if args.limit:
            rows = rows[: args.limit]
        records = []
        for i, env in enumerate(rows):
            dist_map = build_dist_map(env)
            path = bfs_path(env)
            choice = first_action(env, path)
            noul = sum(rollout_success(env, rng, args.budget, dist_map) for _ in range(K_SAMPLES)) / K_SAMPLES
            scores = []
            for a in range(4):
                p = score_label(env, a, rng, dist_map)
                scores.append({"p_bad": round(p, 3), "level": to_level(p)})
            records.append({
                "i": i,
                "size": env.size,
                "position": list(env.position),
                "goal": list(env.goal),
                "choice": choice,
                "noul": round(noul, 3),
                "score": scores,
                "distance": dist_map.get(env.position, -1),
            })
            if i % 20 == 0:
                print(f"[{split}] {i}/{len(rows)} dist={records[-1]['distance']} noul={noul:.2f}", flush=True)
        (out_dir / f"{split}.json").write_text(
            json.dumps(records, ensure_ascii=False), encoding="utf-8")
        solved = sum(1 for r in records if r["choice"] >= 0) / max(len(records), 1)
        print(f"[{split}] n={len(records)} solvable={solved:.3f}", flush=True)


if __name__ == "__main__":
    main()
