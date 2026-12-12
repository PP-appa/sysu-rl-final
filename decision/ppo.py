"""PPO fine-tuning on decision steps (the token sequence is replaced by maze steps).

Differences from the upstream token-level PPO (see minimind/trainer/train_ppo.py):

* one "action" = one direction, not one token; there is no generation loop;
* the reward comes from the maze environment, not from a reward model;
* GAE runs over decision steps T (an episode), not over response tokens.

Kept from upstream: old log-prob anchoring, ratio clipping, KL to the reference model,
clipped value loss and advantage normalisation.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision.controller import choose  # noqa: E402
from decision.data import load_rows  # noqa: E402
from decision.maze_env import MazeEnv, load_envs  # noqa: E402
from decision.controller import manhattan  # noqa: E402
from decision.model import DecisionModel, build_config, load_backbone  # noqa: E402
from decision.sft import build_tokenizer  # noqa: E402

N_LEVELS = 5


def logp_of(chosen_logits: torch.Tensor, actions: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Log-probability of the chosen action under a masked softmax over candidates."""
    logits = chosen_logits.masked_fill(masks <= 0, -1e9)
    logp = torch.log_softmax(logits, dim=-1)
    return logp.gather(1, actions.unsqueeze(1)).squeeze(1)


@torch.no_grad()
def rollout_episode(model, tokenizer, env: MazeEnv, device, rng: random.Random,
                    max_steps: int = 40, temperature: float = 1.0,
                    shaping: bool = False, gamma: float = 0.99,
                    reward_scale: float = 0.2) -> dict:
    env = MazeEnv(env.size, set(env.walls), env.goal, env.position, env.seed)
    states, masks, acts, cand_masks, rewards, old_logps, old_values = [], [], [], [], [], [], []
    for _ in range(max_steps):
        text = env.state_text()
        enc = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
        ids, attn = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        out = model(ids, attn)
        probs = torch.sigmoid(out["safety_logits"])[0].tolist()
        legal = [i for i, p in enumerate(probs) if p >= 0.5]
        cand = torch.zeros(4, device=device)
        cand[legal if legal else list(range(4))] = 1.0
        logits = out["safety_logits"][0].masked_fill(cand <= 0, -1e9) / temperature
        action = torch.distributions.Categorical(logits=logits).sample().item()
        prev_pos = env.position
        moved, reached = env.step(action)
        reward = env.reward(moved, reached)
        if shaping:
            # potential-based shaping: Phi(s) = -normalised distance to goal.
            # r' = r + gamma*Phi(s') - Phi(s) provably keeps the optimal policy unchanged.
            scale = max(1.0, 2.0 * env.size)
            phi_next = -manhattan(env.position, env.goal) / scale
            phi_prev = -manhattan(prev_pos, env.goal) / scale
            reward += gamma * phi_next - phi_prev
        reward *= reward_scale
        states.append(ids)
        masks.append(attn)
        acts.append(action)
        cand_masks.append(cand)
        rewards.append(reward)
        old_logps.append(logp_of(out["safety_logits"], torch.tensor([action], device=device), cand.unsqueeze(0)).item())
        old_values.append(out["value"].item())
        if env.done:
            break
    return {"states": states, "masks": masks, "actions": acts, "cand_masks": cand_masks,
            "rewards": rewards, "old_logps": old_logps, "old_values": old_values,
            "reached": env.reached, "steps": env.steps}


def pad_stack(tensors: list[torch.Tensor], pad_value: int = 0) -> torch.Tensor:
    """Right-pad each [1, L] tensor to the batch max length, then concatenate."""
    max_len = max(t.size(1) for t in tensors)
    padded = []
    for t in tensors:
        if t.size(1) < max_len:
            fill = t.new_full((t.size(0), max_len - t.size(1)), pad_value)
            t = torch.cat([t, fill], dim=1)
        padded.append(t)
    return torch.cat(padded)


def gae(rewards, values, gamma=0.99, lam=0.95) -> tuple[list[float], list[float]]:
    """Backward pass over decision steps, same recursion as upstream GAE."""
    adv, last = [], 0.0
    for t in reversed(range(len(rewards))):
        next_value = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        last = delta + gamma * lam * last
        adv.append(last)
    adv.reverse()
    returns = [a + v for a, v in zip(adv, values)]
    return adv, returns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/decision_sft.pt")
    ap.add_argument("--init", choices=["sft", "scratch"], default="sft",
                    help="sft = start from the supervised heads; scratch = random heads (PPO-only baseline)")
    ap.add_argument("--data_dir", default="data/local_maze_v1")
    ap.add_argument("--weights", default="weights/minimind2-small")
    ap.add_argument("--out", default="out/decision_ppo.pt")
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl_coef", type=float, default=0.01)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--critic", choices=["learned", "mc"], default="learned",
                    help="mc = replace the learned critic with Monte-Carlo returns (oracle-critic probe)")
    ap.add_argument("--reward_scale", type=float, default=0.2, help="multiply all rewards to keep value targets in a learnable range")
    ap.add_argument("--max_steps", type=int, default=40)
    ap.add_argument("--shaping", choices=["none", "potential"], default="none",
                    help="potential-based reward shaping with Phi(s) = -distance to goal")
    ap.add_argument("--update_chunk", type=int, default=64, help="frames per forward pass during the update")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    tokenizer = build_tokenizer(args.weights)
    config = build_config(args.weights)

    model = DecisionModel(config).to(device)
    load_backbone(model, args.weights)  # rebuild the same architecture (QK-norm may be Identity)
    if args.init == "sft":
        model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
        print(f"[init] heads initialised from {args.ckpt}")
    else:
        print("[init] heads randomly initialised (PPO-only baseline)")
    ref = DecisionModel(config).to(device)
    load_backbone(ref, args.weights)
    ref.load_state_dict(model.state_dict())
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False

    envs = load_envs(load_rows(Path(args.data_dir) / "train.jsonl"))
    # Only the heads are optimised: 576 SFT states cannot carry a full-backbone PPO run,
    # and freezing the backbone keeps the safety head from drifting away from its labels.
    for p in model.backbone.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    rng = random.Random(0)

    for epoch in range(args.epochs):
        model.train()
        batch = []
        for _ in range(args.episodes):
            batch.append(rollout_episode(model, tokenizer, rng.choice(envs), device, rng,
                                         args.max_steps, shaping=args.shaping == "potential", reward_scale=args.reward_scale))

        states = [s for ep in batch for s in ep["states"]]
        masks = [m for ep in batch for m in ep["masks"]]
        acts = torch.tensor([a for ep in batch for a in ep["actions"]], device=device)
        cands = torch.stack([c for ep in batch for c in ep["cand_masks"]])
        old_logps = torch.tensor([l for ep in batch for l in ep["old_logps"]], device=device)
        old_values = torch.tensor([v for ep in batch for v in ep["old_values"]], device=device)

        advs, rets = [], []
        if args.critic == "mc":
            # Oracle-critic probe: throw away the learned value head and use discounted
            # Monte-Carlo returns as both return target and advantage baseline.
            for ep in batch:
                g, per_step = 0.0, []
                for r in reversed(ep["rewards"]):
                    g = r + 0.99 * g
                    per_step.append(g)
                per_step.reverse()
                rets += per_step
                advs += per_step
        else:
            for ep in batch:
                a, r = gae(ep["rewards"], ep["old_values"])
                advs += a
                rets += r
        advs = torch.tensor(advs, device=device)
        rets = torch.tensor(rets, device=device)
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        # ---- critic diagnostics: is the value head telling steps apart at all? ----
        vals = torch.tensor([v for ep in batch for v in ep["old_values"]], device=device)
        per_ep_std = []
        for ep in batch:
            v = torch.tensor(ep["old_values"], device=device)
            per_ep_std.append(float(v.std(unbiased=False)) if v.numel() > 1 else 0.0)
        ret_var = float(rets.var(unbiased=False))
        explained = float(1 - ((rets - vals).var(unbiased=False) / ret_var)) if ret_var > 0 else 0.0
        diag = {
            "epoch": epoch,
            "value_mean": float(vals.mean()),
            "value_std_overall": float(vals.std(unbiased=False)),
            "value_std_within_episode": float(sum(per_ep_std) / max(len(per_ep_std), 1)),
            "return_mean": float(rets.mean()),
            "explained_variance": explained,
            "rollout_success": float(sum(ep["reached"] for ep in batch) / max(len(batch), 1)),
            "shaping": args.shaping,
            "init": args.init,
        }
        with open("results/ppo_diag.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(diag) + "\n")
        print("[diag] " + json.dumps(diag))

        ids = pad_stack(states)
        attn = pad_stack(masks)

        # The rollout buffer can hold hundreds of frames; forward them in chunks so an
        # 8 GB card does not run out of memory. Gradients accumulate over chunks.
        opt.zero_grad()
        chunk = max(1, args.update_chunk)
        n = ids.size(0)
        stats = {"loss": 0.0, "policy": 0.0, "value": 0.0, "kl": 0.0}
        for start in range(0, n, chunk):
            sl = slice(start, start + chunk)
            out = model(ids[sl], attn[sl])
            with torch.no_grad():
                ref_out = ref(ids[sl], attn[sl])
            a, c, old_lp = acts[sl], cands[sl], old_logps[sl]
            adv, ret = advs[sl], rets[sl]

            new_logp = logp_of(out["safety_logits"], a, c)
            log_ratio = new_logp - old_lp
            ratio = log_ratio.exp()
            policy_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()

            ref_logp = logp_of(ref_out["safety_logits"], a, c)
            kl = (ref_logp - new_logp).exp() - (ref_logp - new_logp) - 1.0
            policy_loss = policy_loss + args.kl_coef * kl.mean()

            value_loss = 0.5 * ((out["value"] - ret) ** 2).mean()
            if args.critic == "mc":
                value_loss = value_loss * 0.0  # oracle-critic probe: value head is not used
            loss = (policy_loss + args.vf_coef * value_loss) / max(1, (n + chunk - 1) // chunk)
            loss.backward()

            stats["loss"] += loss.item()
            stats["policy"] += policy_loss.item()
            stats["value"] += value_loss.item()
            stats["kl"] += kl.mean().item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        success = sum(ep["reached"] for ep in batch) / max(len(batch), 1)
        print(f"[ppo] epoch={epoch} loss={stats['loss']:.4f} policy={stats['policy']:.4f} "
              f"value={stats['value']:.4f} kl={stats['kl']:.4f} success={success:.2f}")

    # greedy evaluation after training
    model.eval()
    with torch.no_grad():
        results = [rollout_episode(model, tokenizer, env, device, rng, args.max_steps, temperature=0.01)
                   for env in load_envs(load_rows(Path(args.data_dir) / "test.jsonl"))[:44]]
    success = sum(r["reached"] for r in results) / max(len(results), 1)
    print("[ppo] eval " + json.dumps({"success_rate": success,
                                       "avg_steps": sum(r["steps"] for r in results) / max(len(results), 1)}))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config.to_dict()}, args.out)


if __name__ == "__main__":
    main()

