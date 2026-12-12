"""Decode the three heads into an action: model preference + belief-map lookahead.

Pure Choice argmax is myopic (it loops between two cells).  This decoder keeps the model
in charge of *preference* but lets a cheap belief map supply the long-range information
the 5x5 view cannot: known walls come from bumps, unknown cells are planned through at a
higher cost, and the risk head vetoes dangerous moves.
"""
from __future__ import annotations

import argparse
import collections
import heapq
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision.data import load_rows  # noqa: E402
from decision.feats import make_feats  # noqa: E402
from decision.maze_env import MazeEnv, load_envs  # noqa: E402
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402
from decision.train3 import build_tokenizer, expected_level  # noqa: E402

DIRS = ((0, 1), (-1, 0), (1, 0), (0, -1))


def plan_dist(start, goal, size, known_walls, extra_blocked=()):
    """Dijkstra on the belief map: known walls are expensive, unknown cells cost 1.5."""
    blocked = set(known_walls) | set(extra_blocked)
    dist = {start: 0.0}
    pq = [(0.0, start)]
    while pq:
        d, cur = heapq.heappop(pq)
        if cur == goal:
            return d
        if d > dist.get(cur, 1e9):
            continue
        for dr, dc in DIRS:
            nxt = (cur[0] + dr, cur[1] + dc)
            if not (0 <= nxt[0] < size and 0 <= nxt[1] < size):
                continue
            step = 8.0 if nxt in blocked else 1.0
            nd = d + step
            if nd < dist.get(nxt, 1e9):
                dist[nxt] = nd
                heapq.heappush(pq, (nd, nxt))
    return 1e9


@torch.no_grad()
def choose(model, tok, env, device, visited, known_walls, remaining, budget,
           alpha=1.0, beta=2.0, gamma=0.3):
    enc = tok(env.state_text(), truncation=True, max_length=256, return_tensors="pt")
    feats = make_feats(env.position, env.goal, env.size, visited, remaining, budget)
    f = torch.tensor([feats], device=device)
    out = model(enc["input_ids"].to(device), enc["attention_mask"].to(device), f)
    logp = torch.log_softmax(out["choice_logits"][0], -1).cpu().tolist()
    risk = expected_level(out["score_logits"])[0].cpu().tolist()
    safety = torch.sigmoid(out["safety_logits"][0]).cpu().tolist()

    best, best_score = 0, -1e9
    for a in range(4):
        if safety[a] < 0.4:
            continue
        dr, dc = DIRS[a]
        nxt = (env.position[0] + dr, env.position[1] + dc)
        d = plan_dist(nxt, env.goal, env.size, known_walls)
        score = alpha * logp[a] - 0.05 * d - beta * risk[a] - gamma * min(3, visited.get(nxt, 0))
        if score > best_score:
            best, best_score = a, score
    return best


def run_episode(model, tok, env, device, max_steps=80, **kw):
    env = MazeEnv(env.size, set(env.walls), env.goal, env.position, env.seed)
    visited: dict[tuple[int, int], int] = {}
    known_walls: set[tuple[int, int]] = set()
    for t in range(max_steps):
        a = choose(model, tok, env, device, visited, known_walls, max_steps - t, max_steps, **kw)
        visited[env.position] = visited.get(env.position, 0) + 1
        target = env.target(a)
        moved, reached = env.step(a)
        if not moved:
            known_walls.add(target)
        if reached:
            break
    return {"reached": env.reached, "steps": env.steps, "size": env.size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/heads_ppo.pt")
    ap.add_argument("--data_dir", default="data/local_maze_v1")
    ap.add_argument("--weights", default="weights/minimind2-small")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_steps", type=int, default=80)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.3)
    ap.add_argument("--json_out", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    tok = build_tokenizer(args.weights)
    cfg = build_config(args.weights)
    model = DecisionModel(cfg).to(device)
    load_backbone(model, args.weights)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=False)["model"])
    model.eval()

    envs = load_envs(load_rows(Path(args.data_dir) / f"{args.split}.jsonl"))
    res = [run_episode(model, tok, e, device, args.max_steps,
                       alpha=args.alpha, beta=args.beta, gamma=args.gamma) for e in envs]
    by_size = {}
    for r in res:
        by_size.setdefault(r["size"], []).append(int(r["reached"]))
    report = {"split": args.split, "success": round(sum(r["reached"] for r in res) / max(len(res), 1), 4),
              "avg_steps": round(sum(r["steps"] for r in res) / max(len(res), 1), 1),
              "by_size": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_size.items())},
              "alpha": args.alpha, "beta": args.beta, "gamma": args.gamma}
    print(json.dumps(report, ensure_ascii=False))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
