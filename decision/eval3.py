"""Evaluate the decision model end to end: Choice argmax walks the maze."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision.data import load_rows  # noqa: E402
from decision.maze_env import MazeEnv, load_envs  # noqa: E402
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402
from decision.feats import make_feats  # noqa: E402
from decision.train3 import build_tokenizer  # noqa: E402


@torch.no_grad()
def act(model, tok, env: MazeEnv, device, visited, remaining, budget, use_safety_mask: bool = False,
        risk_beta: float = 0.0, prev_pos=None, no_backtrack: bool = False, visited_bonus: float = 0.0):
    enc = tok(env.state_text(), truncation=True, max_length=256, return_tensors="pt")
    feats = make_feats(env.position, env.goal, env.size, visited, remaining, budget)
    delta = torch.tensor([feats], dtype=torch.float32, device=device)
    out = model(enc["input_ids"].to(device), enc["attention_mask"].to(device), delta)
    logits = out["choice_logits"][0]
    if risk_beta:
        risk = torch.softmax(out["score_logits"][0], dim=-1) * torch.arange(5, device=device)
        logits = logits - risk_beta * risk.sum(-1)
    if use_safety_mask:
        mask = (torch.sigmoid(out["safety_logits"][0]) >= 0.5)
        if mask.any():
            logits = logits.masked_fill(~mask, -1e9)
    if no_backtrack and prev_pos is not None:
        back = None
        for i, (dr, dc) in enumerate(((0, 1), (-1, 0), (1, 0), (0, -1))):
            if (env.position[0] + dr, env.position[1] + dc) == prev_pos:
                back = i
        if back is not None and not bool(torch.isinf(logits).all()):
            masked = logits.clone()
            masked[back] = -1e9
            if torch.isfinite(masked).any():
                logits = masked
    if visited_bonus:
        bonus = []
        for i, (dr, dc) in enumerate(((0, 1), (-1, 0), (1, 0), (0, -1))):
            nxt = (env.position[0] + dr, env.position[1] + dc)
            bonus.append(-visited_bonus * min(3, visited.get(nxt, 0)))
        logits = logits + torch.tensor(bonus, device=logits.device)
    return int(logits.argmax().item())


def run_episode(model, tok, env: MazeEnv, device, max_steps=80, use_safety_mask=False, risk_beta=0.0,
                no_backtrack=False, visited_bonus=0.0):
    env = MazeEnv(env.size, set(env.walls), env.goal, env.position, env.seed)
    visited: dict[tuple[int, int], int] = {}
    prev = None
    for t in range(max_steps):
        cur = env.position
        a = act(model, tok, env, device, visited, max_steps - t, max_steps, use_safety_mask, risk_beta,
                prev, no_backtrack, visited_bonus)
        visited[env.position] = visited.get(env.position, 0) + 1
        _, reached = env.step(a)
        prev = cur
        if reached:
            break
    return {"reached": env.reached, "steps": env.steps, "size": env.size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/heads.pt")
    ap.add_argument("--data_dir", default="data/local_maze_v1")
    ap.add_argument("--weights", default="weights/minimind2-small")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_steps", type=int, default=80)
    ap.add_argument("--safety_mask", type=int, default=0)
    ap.add_argument("--risk_beta", type=float, default=0.0)
    ap.add_argument("--no_backtrack", type=int, default=0)
    ap.add_argument("--visited_bonus", type=float, default=0.0)
    ap.add_argument("--json_out", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    tok = build_tokenizer(args.weights)
    cfg = build_config(args.weights)
    model = DecisionModel(cfg).to(device)
    load_backbone(model, args.weights)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()

    envs = load_envs(load_rows(Path(args.data_dir) / f"{args.split}.jsonl"))
    res = [run_episode(model, tok, e, device, args.max_steps, bool(args.safety_mask), args.risk_beta,
                       bool(args.no_backtrack), args.visited_bonus) for e in envs]
    by_size = {}
    for r in res:
        by_size.setdefault(r["size"], []).append(int(r["reached"]))
    report = {
        "split": args.split,
        "success": round(sum(r["reached"] for r in res) / max(len(res), 1), 4),
        "avg_steps": round(sum(r["steps"] for r in res) / max(len(res), 1), 1),
        "by_size": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_size.items())},
        "safety_mask": bool(args.safety_mask),
        "risk_beta": args.risk_beta,
        "no_backtrack": bool(args.no_backtrack),
    }
    print(json.dumps(report, ensure_ascii=False))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()



