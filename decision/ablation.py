"""Compare controllers on the same trained checkpoint (ablation helper).

Variants
--------
greedy   : walk towards the goal, 10% epsilon exploration        (baseline)
memory   : + risk threshold on passability + no-revisit memory   (improved)
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision.controller import choose  # noqa: E402
from decision.data import WINDOW_OFFSETS, load_rows  # noqa: E402
from decision.planner import plan_step, update_belief  # noqa: E402
from decision.maze_env import MazeEnv, load_envs  # noqa: E402
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402
from decision.sft import build_tokenizer  # noqa: E402


@torch.no_grad()
def model_probs(model, tokenizer, text: str, device):
    """Return (per-direction passability, per-cell window occupancy)."""
    enc = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    out = model(enc["input_ids"].to(device), enc["attention_mask"].to(device),
                torch.zeros(1, 7, device=device))
    safety = torch.sigmoid(out["safety_logits"])[0].tolist()
    if "cell_logits" in out:
        cells = torch.sigmoid(out["cell_logits"])[0].tolist()
    else:
        cells = [0.5] * 24
    return safety, cells


@torch.no_grad()
def safety_probs_for(model, tokenizer, text: str, device) -> list[float]:
    return model_probs(model, tokenizer, text, device)[0]


DIRS = ((0, 1), (-1, 0), (1, 0), (0, -1))


def bfs_next_step(start, goal, size, wall_guess, free_seen):
    """Shortest path on the *known* map; unknown cells are treated as free.

    Returns the first step to take, or None when the goal is unreachable on the map
    built so far. ``wall_guess`` holds cells the model predicted as blocked,
    ``free_seen`` holds cells already visited.
    """
    def passable(pos):
        r, c = pos
        if not (0 <= r < size and 0 <= c < size):
            return False
        return pos not in wall_guess
    prev = {start: None}
    queue = collections.deque([start])
    while queue:
        cur = queue.popleft()
        if cur == goal:
            break
        for dr, dc in DIRS:
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in prev or not passable(nxt):
                continue
            prev[nxt] = cur
            queue.append(nxt)
    if goal not in prev:
        return None
    step = goal
    while prev[step] is not None and prev[step] != start:
        step = prev[step]
    return step


def run_episode(model, tokenizer, env: MazeEnv, device, variant: str, rng: random.Random,
                max_steps: int = 300, epsilon: float = 0.1) -> dict:
    env = MazeEnv(env.size, set(env.walls), env.goal, env.position, env.seed)
    visited: dict[tuple[int, int], int] = {}
    wall_guess: set[tuple[int, int]] = set()
    wall_p: dict[tuple[int, int], float] = {}
    threshold = 0.7 if variant != "greedy" else 0.5
    for _ in range(max_steps):
        if variant == "random":
            env.step(rng.randrange(4))
            if env.reached:
                break
            continue
        if variant == "oracle":
            # upper bound: BFS on the ground-truth walls, no model involved
            target = bfs_next_step(env.position, env.goal, env.size, set(env.walls), set())
            if target is None:
                break
            delta = (target[0] - env.position[0], target[1] - env.position[1])
            _, reached = env.step(DIRS.index(delta))
            if reached:
                break
            continue
        probs, cells = model_probs(model, tokenizer, env.state_text(), device)
        if variant == "plan2":
            # belief map from the full 5x5 window + cost-aware Dijkstra
            update_belief(wall_p, env.position, WINDOW_OFFSETS, cells, env.size)
            target = plan_step(env.position, env.goal, env.size, wall_p)
            action = None
            if target is not None:
                delta = (target[0] - env.position[0], target[1] - env.position[1])
                if delta in DIRS:
                    action = DIRS.index(delta)
            if action is None:
                action, _ = choose(probs, env.position, env.goal, rng, epsilon,
                                   risk_threshold=0.5, visited=visited)
        elif variant == "plan":
            for d, (dr, dc) in enumerate(DIRS):
                nxt = (env.position[0] + dr, env.position[1] + dc)
                if probs[d] <= 0.3:
                    wall_guess.add(nxt)
                elif probs[d] >= 0.7:
                    wall_guess.discard(nxt)
            target = bfs_next_step(env.position, env.goal, env.size, wall_guess, set(visited))
            action = None
            if target is not None:
                delta = (target[0] - env.position[0], target[1] - env.position[1])
                if delta in DIRS:
                    action = DIRS.index(delta)
            if action is None:
                action, _ = choose(probs, env.position, env.goal, rng, epsilon,
                                   risk_threshold=0.5, visited=visited)
        else:
            action, _ = choose(probs, env.position, env.goal, rng, epsilon,
                               risk_threshold=threshold,
                               visited=visited if variant == "memory" else None)
        visited[env.position] = visited.get(env.position, 0) + 1
        moved, reached = env.step(action)
        if not moved:
            wall_guess.add(env.target(action))
        if reached:
            break
    return {"reached": env.reached, "steps": env.steps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/decision_sft.pt")
    ap.add_argument("--data_dir", default="data/local_maze_v1")
    ap.add_argument("--weights", default="weights/minimind2-small")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--episodes", type=int, default=44)
    ap.add_argument("--split", default="test")
    ap.add_argument("--variants", nargs="+", default=["oracle", "random", "greedy", "memory", "plan", "plan2"])
    ap.add_argument("--max_steps", type=int, default=300,
                    help="step budget per episode; 6 of the 44 test mazes need >80 steps on the shortest path")
    ap.add_argument("--json_out", default="results/controller_ablation.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    tokenizer = build_tokenizer(args.weights)
    config = build_config(args.weights)
    model = DecisionModel(config).to(device)
    load_backbone(model, args.weights)
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
    model.eval()

    envs = load_envs(load_rows(Path(args.data_dir) / f"{args.split}.jsonl"))[: args.episodes]
    report = {}
    for variant in args.variants:
        for seed in (0, 1, 2):
            rng = random.Random(seed)
            results = [run_episode(model, tokenizer, env, device, variant, rng, args.max_steps) for env in envs]
            success = sum(r["reached"] for r in results) / max(len(results), 1)
            by_size: dict[int, list[int]] = {}
            for env, res in zip(envs, results):
                by_size.setdefault(env.size, []).append(int(res["reached"]))
            report.setdefault(variant, []).append({
                "seed": seed,
                "success_rate": success,
                "avg_steps": sum(r["steps"] for r in results) / max(len(results), 1),
                "by_size": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_size.items())},
            })
    print(json.dumps(report, ensure_ascii=False, indent=2))
    out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


