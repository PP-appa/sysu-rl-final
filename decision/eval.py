"""Evaluate a trained decision model: per-direction accuracy and maze episodes."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision.controller import choose, risk_level  # noqa: E402
from decision.data import MazeStateDataset, collate, load_rows  # noqa: E402
from decision.maze_env import MazeEnv, load_envs  # noqa: E402
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402
from decision.sft import build_tokenizer, evaluate  # noqa: E402


@torch.no_grad()
def safety_for_text(model, tokenizer, text: str, device) -> list[float]:
    enc = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    out = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
    return torch.sigmoid(out["safety_logits"])[0].tolist()


def run_episode(model, tokenizer, env: MazeEnv, device, max_steps: int = 60, epsilon: float = 0.1,
                rng: random.Random | None = None) -> dict:
    rng = rng or random.Random(0)
    env = MazeEnv(env.size, set(env.walls), env.goal, env.position, env.seed)
    for _ in range(max_steps):
        probs = safety_for_text(model, tokenizer, env.state_text(), device)
        action, info = choose(probs, env.position, env.goal, rng, epsilon)
        moved, reached = env.step(action)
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
    ap.add_argument("--json_out", default="", help="optional path to dump metrics as JSON")
    args = ap.parse_args()

    device = torch.device(args.device)
    tokenizer = build_tokenizer(args.weights)
    payload = torch.load(args.ckpt, map_location=device)
    config = build_config(args.weights)
    model = DecisionModel(config).to(device)
    # rebuild the same architecture the checkpoint was saved with (QK-norm may be Identity)
    load_backbone(model, args.weights)
    model.load_state_dict(payload["model"])
    model.eval()

    reports = {}
    for split in ("train", "dev", "test", "ood"):
        ds = MazeStateDataset(Path(args.data_dir) / f"{split}.jsonl", tokenizer, 256)
        loader = DataLoader(ds, batch_size=16, shuffle=False,
                            collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
        reports[split] = evaluate(model, loader, device)

    envs = load_envs(load_rows(Path(args.data_dir) / "test.jsonl"))
    results = [run_episode(model, tokenizer, env, device) for env in envs[: args.episodes]]
    success = sum(r["reached"] for r in results) / max(len(results), 1)
    avg_steps = sum(r["steps"] for r in results) / max(len(results), 1)
    reports["episodes"] = {"success_rate": success, "avg_steps": avg_steps, "n": len(results)}
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
