"""DAgger round for the Choice head.

The behaviour policy visits states that are not in the original dataset, so the BFS
teacher's labels there fix the covariate shift that makes the pure-cloning policy loop
between two cells. Each round: roll out -> label visited states with BFS -> retrain the
heads on the union of the original data and the new states.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision.data import DIRECTIONS, load_rows  # noqa: E402
from decision.feats import make_feats  # noqa: E402`nfrom decision.feats import make_feats  # noqa: E402
from decision.labels import bfs_path  # noqa: E402
from decision.maze_env import MazeEnv, load_envs  # noqa: E402
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402
from decision.train3 import DecisionDataset, build_tokenizer, collate, expected_level, evaluate  # noqa: E402


def teacher_action(env: MazeEnv) -> int:
    path = bfs_path(env)
    if not path or len(path) < 2:
        return -1
    delta = (path[1][0] - env.position[0], path[1][1] - env.position[1])
    return ((0, 1), (-1, 0), (1, 0), (0, -1)).index(delta)


@torch.no_grad()
def rollout_and_label(model, tok, env, device, max_steps=80, epsilon=0.1, rng=None):
    import random
    rng = rng or random.Random(0)
    env = MazeEnv(env.size, set(env.walls), env.goal, env.position, env.seed)
    visited: dict[tuple[int, int], int] = {}
    samples = []
    for t in range(max_steps):
        enc = tok(env.state_text(), truncation=True, max_length=256, return_tensors="pt")
        feats = make_feats(env.position, env.goal, env.size, visited, max_steps - t, max_steps)
        delta = torch.tensor([feats], device=device)
        out = model(enc["input_ids"].to(device), enc["attention_mask"].to(device), delta)
        probs = torch.softmax(out["choice_logits"][0], -1)
        a = int(torch.multinomial(probs, 1).item()) if rng.random() < epsilon else int(probs.argmax())
        samples.append({
            "ids": enc["input_ids"][0].tolist(),
            "delta": delta[0].tolist(),
            "choice": teacher_action(env),
            "safety": [1.0 if env.is_free(env.target(i)) else 0.0 for i in range(4)],
        })
        _, reached = env.step(a)
        visited[env.position] = visited.get(env.position, 0) + 1
        if reached:
            break
    return samples


class SampleDataset(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.s = samples

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        x = self.s[i]
        return {"ids": x["ids"], "choice": x["choice"], "delta": x["delta"],
                "safety": x["safety"], "len": len(x["ids"]),
                "noul": 1.0, "score": [0.0, 0.0, 0.0, 0.0]}


def dagger_collate(batch, pad_id):
    m = max(b["len"] for b in batch)
    ids = torch.full((len(batch), m), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), m), dtype=torch.long)
    for i, b in enumerate(batch):
        t = torch.tensor(b["ids"], dtype=torch.long)
        ids[i, : len(t)] = t
        mask[i, : len(t)] = 1
    return {"ids": ids, "mask": mask,
            "choice": torch.tensor([b["choice"] for b in batch], dtype=torch.long),
            "delta": torch.tensor([b["delta"] for b in batch], dtype=torch.float32),
            "safety": torch.tensor([b["safety"] for b in batch], dtype=torch.float32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/heads.pt")
    ap.add_argument("--data_dir", default="data/local_maze_v1")
    ap.add_argument("--label_dir", default="data/labels")
    ap.add_argument("--weights", default="weights/minimind2-small")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--envs", type=int, default=144)
    ap.add_argument("--train_steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="out/heads_dagger.pt")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    tok = build_tokenizer(args.weights)
    cfg = build_config(args.weights)
    model = DecisionModel(cfg).to(device)
    load_backbone(model, args.weights)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=False)["model"])

    train_envs = load_envs(load_rows(Path(args.data_dir) / "train.jsonl"))[: args.envs]
    agg = []
    for rnd in range(args.rounds):
        model.eval()
        new = []
        for i, env in enumerate(train_envs):
            new += rollout_and_label(model, tok, env, device)
        agg += new
        print(f"[dagger] round={rnd} new={len(new)} total={len(agg)}", flush=True)

        base = DecisionDataset(Path(args.data_dir), Path(args.label_dir), "train", tok)
        ds = torch.utils.data.ConcatDataset([base, SampleDataset(new)])
        dl = DataLoader(ds, batch_size=16, shuffle=True,
                        collate_fn=lambda b: collate(b, tok.pad_token_id))
        opt = torch.optim.AdamW(model.heads.parameters(), lr=args.lr)
        step = 0
        while step < args.train_steps:
            for b in dl:
                ids, mask = b["ids"].to(device), b["mask"].to(device)
                delta = b["delta"].to(device)
                out = model(ids, mask, delta)
                loss = F.cross_entropy(out["choice_logits"], b["choice"].to(device)) \
                    + 0.2 * F.binary_cross_entropy_with_logits(out["safety_logits"], b["safety"].to(device))
                opt.zero_grad(); loss.backward(); opt.step()
                step += 1
                if step % 50 == 0:
                    print(f"[dagger] round={rnd} step={step} loss={loss.item():.4f}", flush=True)
                if step >= args.train_steps:
                    break

    dev_dl = DataLoader(DecisionDataset(Path(args.data_dir), Path(args.label_dir), "dev", tok),
                        batch_size=32, shuffle=False, collate_fn=lambda b: collate(b, tok.pad_token_id))
    test_dl = DataLoader(DecisionDataset(Path(args.data_dir), Path(args.label_dir), "test", tok),
                         batch_size=32, shuffle=False, collate_fn=lambda b: collate(b, tok.pad_token_id))
    metrics = {"dev": evaluate(model, dev_dl, device), "test": evaluate(model, test_dl, device),
               "rounds": args.rounds, "new_samples": len(agg)}
    print("[eval] " + json.dumps(metrics, ensure_ascii=False))
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "metrics": metrics}, args.out)
    Path("results/screening/dagger.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


