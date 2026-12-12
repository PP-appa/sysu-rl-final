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
from decision.data import load_rows  # noqa: E402
from decision.maze_env import MazeEnv, load_envs  # noqa: E402
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402
from decision.sft import build_tokenizer  # noqa: E402


@torch.no_grad()
def safety_probs_for(model, tokenizer, text: str, device) -> list[float]:
    enc = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    out = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
    return torch.sigmoid(out["safety_logits"])[0].tolist()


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
                max_steps: int = 80, epsilon: float = 0.1) -> dict:
    env = MazeEnv(env.size, set(env.walls), env.goal, env.position, env.seed)
    visited: dict[tuple[int, int], int] = {}
    wall_guess: set[tuple[int, int]] = set()
    threshold = 0.7 if variant != "greedy" else 0.5
    for _ in range(max_steps):
        if variant == "random":
            env.step(rng.randrange(4))
            if env.reached:
                break
            continue
        probs = safety_probs_for(model, tokenizer, env.state_text(), device)
        if variant == "plan":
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
    ap.add_argument("--max_steps", type=int, default=80)
    ap.add_argument("--json_out", default="results/controller_ablation.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    tokenizer = build_tokenizer(args.weights)
    config = build_config(args.weights)
    model = DecisionModel(config).to(device)
    load_backbone(model, args.weights)
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
    model.eval()

    envs = load_envs(load_rows(Path(args.data_dir) / "test.jsonl"))[: args.episodes]
    report = {}
    for variant in ("random", "greedy", "memory", "plan"):
        for seed in (0, 1, 2):
            rng = random.Random(seed)
            results = [run_episode(model, tokenizer, env, device, variant, rng, args.max_steps) for env in envs]
            success = sum(r["reached"] for r in results) / max(len(results), 1)
            report.setdefault(variant, []).append({
                "seed": seed,
                "success_rate": success,
                "avg_steps": sum(r["steps"] for r in results) / max(len(results), 1),
            })
    print(json.dumps(report, ensure_ascii=False, indent=2))
    out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
