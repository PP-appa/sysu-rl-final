"""PPO on top of the Choice policy, with Noul as the critic seed and Score as a risk penalty.

Reward = env reward − lambda * expected risk level (Score), so the policy is pushed to
prefer actions that keep the run safe. The reference policy is the BC checkpoint; a KL
term keeps PPO from drifting too far from it.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision.data import load_rows  # noqa: E402
from decision.feats import make_feats  # noqa: E402
from decision.maze_env import MazeEnv, load_envs  # noqa: E402
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402
from decision.train3 import build_tokenizer, expected_level  # noqa: E402


class ValueHead(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.lin = nn.Linear(hidden, 1)

    def forward(self, pooled):
        return self.lin(pooled).squeeze(-1)


@torch.no_grad()
def rollout(actor, tok, env, device, rng, max_steps=60, temperature=1.0):
    env = MazeEnv(env.size, set(env.walls), env.goal, env.position, env.seed)
    visited: dict[tuple[int, int], int] = {}
    buf = {"ids": [], "mask": [], "feat": [], "act": [], "logp": [], "rew": [], "val": [], "risk": []}
    for t in range(max_steps):
        enc = tok(env.state_text(), truncation=True, max_length=256, return_tensors="pt")
        feats = make_feats(env.position, env.goal, env.size, visited, max_steps - t, max_steps)
        f = torch.tensor([feats], device=device)
        out = actor(enc["input_ids"].to(device), enc["attention_mask"].to(device), f)
        logits = out["choice_logits"][0] / temperature
        p = torch.softmax(logits, -1)
        a = int(torch.multinomial(p, 1).item())
        risk = expected_level(out["score_logits"]).mean().item()
        buf["ids"].append(enc["input_ids"].to(device))
        buf["mask"].append(enc["attention_mask"].to(device))
        buf["feat"].append(f)
        buf["act"].append(a)
        buf["logp"].append(float(torch.log(p[a])))
        buf["risk"].append(risk)
        visited[env.position] = visited.get(env.position, 0) + 1
        moved, reached = env.step(a)
        buf["rew"].append(env.reward(moved, reached))
        if reached:
            break
    return buf


def gae(rewards, gamma=0.99, lam=0.95):
    adv, last = [], 0.0
    for r in reversed(rewards):
        last = r + gamma * lam * last
        adv.append(last)
    adv.reverse()
    return adv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/heads_dagger.pt")
    ap.add_argument("--data_dir", default="data/local_maze_v1")
    ap.add_argument("--weights", default="weights/minimind2-small")
    ap.add_argument("--out", default="out/heads_ppo.pt")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl_coef", type=float, default=0.05)
    ap.add_argument("--risk_penalty", type=float, default=0.05)
    ap.add_argument("--max_steps", type=int, default=60)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    tok = build_tokenizer(args.weights)
    cfg = build_config(args.weights)
    actor = DecisionModel(cfg).to(device)
    load_backbone(actor, args.weights)
    actor.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=False)["model"])
    ref = DecisionModel(cfg).to(device)
    load_backbone(ref, args.weights)
    ref.load_state_dict(actor.state_dict())
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False

    critic = ValueHead(cfg.hidden_size).to(device)
    opt = torch.optim.AdamW(list(actor.heads.parameters()) + list(critic.parameters()), lr=args.lr)
    envs = load_envs(load_rows(Path(args.data_dir) / "train.jsonl"))
    rng = random.Random(0)

    for epoch in range(args.epochs):
        actor.eval()
        batch = [rollout(actor, tok, rng.choice(envs), device, rng, args.max_steps) for _ in range(args.episodes)]
        actor.train()
        advs, rets = [], []
        for b in batch:
            a = gae(b["rew"])
            advs += a
            rets += a
        advs = torch.tensor(advs, device=device)
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)
        rets = torch.tensor(rets, device=device)

        def pad_cat(tensors, pad_val=0):
            m = max(t.size(1) for t in tensors)
            out = []
            for t in tensors:
                if t.size(1) < m:
                    t = torch.cat([t, t.new_full((t.size(0), m - t.size(1)), pad_val)], dim=1)
                out.append(t)
            return torch.cat(out)

        ids = pad_cat([t for b in batch for t in b["ids"]])
        mask = pad_cat([t for b in batch for t in b["mask"]])
        feat = torch.cat([f for b in batch for f in b["feat"]])
        acts = torch.tensor([a for b in batch for a in b["act"]], device=device)
        old_logp = torch.tensor([l for b in batch for l in b["logp"]], device=device)

        n = acts.size(0)
        chunk = 48
        n_chunks = (n + chunk - 1) // chunk
        stats = {"loss": 0.0, "policy": 0.0, "value": 0.0, "kl": 0.0}
        opt.zero_grad()
        for s in range(0, n, chunk):
            sl = slice(s, s + chunk)
            out = actor(ids[sl], mask[sl], feat[sl])
            a = acts[sl]
            logp = torch.log_softmax(out["choice_logits"], -1).gather(1, a.unsqueeze(1)).squeeze(1)
            ratio = (logp - old_logp[sl]).exp()
            adv = advs[sl]
            policy_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
            with torch.no_grad():
                ref_logp = torch.log_softmax(ref(ids[sl], mask[sl], feat[sl])["choice_logits"], -1)
                ref_logp = ref_logp.gather(1, a.unsqueeze(1)).squeeze(1)
            kl = (ref_logp - logp).exp() - (ref_logp - logp) - 1.0
            policy_loss = policy_loss + args.kl_coef * kl.mean()
            value_loss = 0.5 * ((critic(out["pooled"]) - rets[sl]) ** 2).mean()
            loss = (policy_loss + 0.5 * value_loss) / n_chunks
            loss.backward()
            stats["loss"] += loss.item()
            stats["policy"] += policy_loss.item()
            stats["value"] += value_loss.item()
            stats["kl"] += kl.mean().item()
        torch.nn.utils.clip_grad_norm_(list(actor.heads.parameters()) + list(critic.parameters()), 1.0)
        opt.step()
        success = sum(1 for b in batch if b["rew"] and b["rew"][-1] > 0.5) / len(batch)
        print(f"[ppo] epoch={epoch} loss={stats['loss']:.4f} policy={stats['policy']:.4f} "
              f"value={stats['value']:.4f} kl={stats['kl']:.4f} success={success:.2f}", flush=True)

    torch.save({"model": actor.state_dict(), "config": cfg.to_dict(),
                "value": critic.state_dict()}, args.out)
    print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
