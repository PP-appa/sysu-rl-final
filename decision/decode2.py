"""Planner decoder: belief-map BFS driven by the legality head, with a risk veto.

The experiments showed that a pure Choice-argmax policy is myopic (2.3%).  This decoder
keeps the belief-map planner that already worked with the previous checkpoint and adds the
new Score head as a risk veto, so the final number reflects the best reliable design.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision.ablation import bfs_next_step  # noqa: E402
from decision.data import load_rows  # noqa: E402
from decision.feats import make_feats  # noqa: E402
from decision.maze_env import MazeEnv, load_envs  # noqa: E402
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402
from decision.train3 import build_tokenizer, expected_level  # noqa: E402

DIRS = ((0, 1), (-1, 0), (1, 0), (0, -1))


def run_episode(model, tok, env, device, max_steps=80, risk_tau=2.5, use_risk=True, wall_lo=0.3, wall_hi=0.7):
    env = MazeEnv(env.size, set(env.walls), env.goal, env.position, env.seed)
    visited: dict[tuple[int, int], int] = {}
    walls: set[tuple[int, int]] = set()
    for t in range(max_steps):
        enc = tok(env.state_text(), truncation=True, max_length=256, return_tensors="pt")
        feats = make_feats(env.position, env.goal, env.size, visited, max_steps - t, max_steps)
        f = torch.tensor([feats], device=device)
        with torch.no_grad():
            out = model(enc["input_ids"].to(device), enc["attention_mask"].to(device), f)
        safety = torch.sigmoid(out["safety_logits"][0]).cpu().tolist()
        risk = expected_level(out["score_logits"])[0].cpu().tolist()
        for i, (dr, dc) in enumerate(DIRS):
            nxt = (env.position[0] + dr, env.position[1] + dc)
            if safety[i] <= wall_lo:
                walls.add(nxt)
            elif safety[i] >= wall_hi:
                walls.discard(nxt)
        target = bfs_next_step(env.position, env.goal, env.size, walls, set(visited))
        action = None
        if target is not None:
            delta = (target[0] - env.position[0], target[1] - env.position[1])
            if delta in DIRS:
                action = DIRS.index(delta)
        if action is None or (use_risk and risk[action] > risk_tau):
            legal = [i for i in range(4) if safety[i] >= 0.5] or list(range(4))
            legal = [i for i in legal if not use_risk or risk[i] <= risk_tau] or legal
            action = max(legal, key=lambda i: safety[i] - 0.1 * risk[i])
        visited[env.position] = visited.get(env.position, 0) + 1
        tgt = env.target(action)
        moved, reached = env.step(action)
        if not moved:
            walls.add(tgt)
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
    ap.add_argument("--risk_tau", type=float, default=2.5)
    ap.add_argument("--use_risk", type=int, default=1)
    ap.add_argument("--wall_lo", type=float, default=0.3)
    ap.add_argument("--wall_hi", type=float, default=0.7)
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
    res = [run_episode(model, tok, e, device, args.max_steps, args.risk_tau, bool(args.use_risk), args.wall_lo, args.wall_hi) for e in envs]
    by_size = {}
    for r in res:
        by_size.setdefault(r["size"], []).append(int(r["reached"]))
    report = {"split": args.split, "success": round(sum(r["reached"] for r in res) / max(len(res), 1), 4),
              "avg_steps": round(sum(r["steps"] for r in res) / max(len(res), 1), 1),
              "by_size": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_size.items())},
              "risk_tau": args.risk_tau, "use_risk": bool(args.use_risk),
              "wall_lo": args.wall_lo, "wall_hi": args.wall_hi}
    print(json.dumps(report, ensure_ascii=False))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

