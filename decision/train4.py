"""Train a MiniMind legality probe, imitate shortest moves, then learn online."""

import argparse
import copy
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from decision.cache4 import OUT
from decision.world4 import World, Episode, EncoderTable, BIG

T = torch.from_numpy
VARIANTS = [
    "base",
    "novelty",
    "progress",
    "shaped",
    "no_memory",
    "unclipped",
    "mc",
    "no_bc",
    "path_ppo",
]


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        # Shared candidate scorer. A frozen MiniMind probe supplies feature 0.
        self.actor = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 1))
        self.memory = nn.Linear(3, 1, bias=False)
        nn.init.zeros_(self.memory.weight)
        # Critic sees only observations and context, never BFS distances.
        self.critic = nn.Sequential(nn.Linear(40, 64), nn.Tanh(), nn.Linear(64, 1))

    # Actor 的候选打分对四个方向共享参数，记忆由 PPO 或专家历史学习。
    def logits(self, x):
        return (self.actor(x[:, :, :6]) + self.memory(x[:, :, 6:])).squeeze(-1)

    def forward(self, x, ctx):
        return self.logits(x), self.critic(torch.cat([x.flatten(1), ctx], 1)).squeeze(
            -1
        )


def probe(table, w):
    assert w.split == "train"
    public = w.emb[w.start]
    idx = np.r_[public, w.emb[w.cells]]
    labels = np.vstack([w.gold, w.free[w.cells[:, None] + w.delta]])
    h = T(table.x)
    mean = h[idx].mean(0)
    sd = h[idx].std(0).clamp_min(1e-5)
    z = ((h - mean) / sd).clamp(-6, 6)
    model = nn.Sequential(nn.Linear(z.shape[1], 96), nn.GELU(), nn.Linear(96, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    y = T(labels.astype(np.float32))
    # First fit the actual public gold answers. Continue on train-only simulated windows.
    for stop, epochs in [(len(public), 60), (len(idx), 10)]:
        for _ in range(epochs):
            for b in torch.randperm(stop).split(512):
                loss = F.binary_cross_entropy_with_logits(
                    model(z[idx[b.numpy()]]), y[b]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            print(
                "Probe",
                stop,
                float(((model(z[public]) > 0) == y[: len(public)]).float().mean()),
            )
    with torch.no_grad():
        return model(z).numpy(), dict(mean=mean, sd=sd, model=model.state_dict())


def imitate(net, w):
    assert w.split == "train"
    p = w.cells[(w.dist[w.cells] > 0) & (w.dist[w.cells] < BIG)]
    y = T(w.teacher(p).astype(np.float32))
    y /= y.sum(-1, keepdim=True)
    x = T(w.static[p])
    opt = torch.optim.AdamW(net.actor.parameters(), lr=0.008)
    for _ in range(15):
        for b in torch.randperm(len(p)).split(1024):
            loss = F.cross_entropy(net.actor(x[b]).squeeze(-1), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()


def path_imitation(net, w):
    # Stronger BC control. Fit the memory branch to histories on expert paths.
    assert w.split == "train"
    ep = Episode(w, 120)
    xs, ys = [], []
    for t in range(120):
        active = ~ep.solved
        if not active.any():
            break
        y = w.teacher(ep.p)
        xs.append(ep.obs(t)[0][active])
        ys.append(y[active])
        ep.move(y.argmax(-1))
    x = T(np.concatenate(xs))
    y = T(np.concatenate(ys)).float()
    y /= y.sum(-1, keepdim=True)
    opt = torch.optim.AdamW(net.memory.parameters(), lr=0.05)
    with torch.no_grad():
        prior = net.actor(x[:, :, :6])
    for _ in range(100):
        loss = F.cross_entropy((prior + net.memory(x[:, :, 6:])).squeeze(-1), y)
        opt.zero_grad()
        loss.backward()
        opt.step()


def gae(rewards, values, continues, gamma=0.99, lam=0.95):
    # Finite-horizon task. Both goal and budget expiry are terminal.
    # GAE 用 TD 残差反向递推。到达终点后，不能把填充步的奖励传回有效轨迹。
    adv = torch.zeros_like(values)
    last = 0.0
    for t in reversed(range(len(values))):
        nxt = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * continues[t] * nxt - values[t]
        last = delta + gamma * lam * continues[t] * last
        adv[t] = last
    return adv, adv + values


@torch.no_grad()
def collect(net, w, budget, variant, risk_table=None):
    assert w.split == "train"
    ep = Episode(w, budget)
    rows = []
    for t in range(budget):
        x, c = map(T, ep.obs(t))
        logits, v = net(x, c)
        lp = logits.log_softmax(-1)
        a = torch.multinomial(lp.exp(), 1)
        active, bump, fresh = ep.move(a[:, 0].numpy())
        r = ep.solved * 1.0 - 0.01 - 0.2 * bump
        if risk_table is not None:
            r -= 0.05 * risk_table[ep.prev, a[:, 0].numpy()]
        if variant in ("shaped", "novelty"):
            r += 0.035 * fresh
        if variant in ("shaped", "progress"):
            r += 0.025 * (w.manhattan[ep.prev] - w.manhattan[ep.p])
        rows.append(
            (
                x,
                c,
                a[:, 0],
                lp.gather(1, a)[:, 0],
                v,
                T(r.astype(np.float32)),
                T(~ep.solved),
                T(active),
            )
        )
        if ep.solved.all():
            break
    x, c, a, old, v, r, cont, valid = map(torch.stack, zip(*rows))
    adv, ret = gae(r, v, cont.float(), lam=1.0 if variant == "mc" else 0.95)
    batch = [i[valid] for i in (x, c, a, old, adv, ret)]
    return batch, float(ep.solved.mean())


def update(net, opt, batch, variant):
    x, c, a, old, adv, ret = batch
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = []
    # Reuse the same on-policy batch for four epochs. Old probabilities stay fixed.
    for _ in range(4):
        for i in torch.randperm(len(a)).split(1024):
            logits, v = net(x[i], c[i])
            lp = logits.log_softmax(-1)
            ratio = (lp.gather(1, a[i, None])[:, 0] - old[i]).exp()
            # PPO Clip 取两个目标的下界，正优势与负优势的截断方向不同。
            surrogate = torch.minimum(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i])
            if variant == "unclipped":
                surrogate = ratio * adv[i]
            entropy = -(lp.exp() * lp).sum(-1).mean()
            value = F.mse_loss(v, ret[i])
            loss = -surrogate.mean() + 0.5 * value - 0.005 * entropy
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            stats.append(
                [
                    loss.item(),
                    value.item(),
                    entropy.item(),
                    ((ratio - 1).abs() > 0.2).float().mean().item(),
                ]
            )
    return dict(
        zip(
            ("loss", "value_mse", "entropy", "clip_fraction"),
            np.mean(stats, 0).tolist(),
        )
    )


@torch.no_grad()
def evaluate(net, w, budget=120):
    ep = Episode(w, budget)
    for t in range(budget):
        ep.move(net.logits(T(ep.obs(t)[0])).argmax(1).numpy())
        if ep.solved.all():
            break
    return dict(success=ep.solved.mean(), steps=ep.steps.mean(), bumps=ep.bumps.mean())


def risk_cost(tr, seed):
    # Frozen Score estimate at a fresh 120-step horizon. Calibration never enters
    # PPO training: use only raw probabilities learned on train, not calibrated logits.
    from decision.heads4 import heads

    p = tr.cells
    c = np.stack(
        [tr.manhattan[p] / 50, np.ones(len(p)), tr.size[p // tr.stride] / 50], 1
    ).astype(np.float32)
    cost = np.zeros_like(tr.safety)
    cost[p] = 4 * heads(seed).predict(tr.static[p], c, False)[:, 1:]
    return cost


def train(seed, table, tr, dev, updates, variants, folder=""):
    torch.manual_seed(seed)
    logits, probe_state = probe(table, tr)
    tr.attach(logits)
    dev.attach(logits)
    bc = Policy()
    init = copy.deepcopy(bc)
    imitate(bc, tr)
    save = OUT / folder / f"s{seed}"
    save.mkdir(parents=True, exist_ok=True)
    torch.save(probe_state, save / "probe.pt")
    torch.save(bc.state_dict(), save / "bc.pt")
    baseline = evaluate(bc, dev)
    print(
        seed,
        "BC dev",
        baseline,
        "accuracy",
        ((dev.safety[dev.start] > 0) == dev.gold).mean(),
    )
    for variant in variants:
        torch.manual_seed(1000 + seed)
        net = copy.deepcopy(init if variant == "no_bc" else bc)
        if variant == "path_ppo":
            path_imitation(net, tr)
            torch.save(net.state_dict(), save / "path_bc.pt")
        if variant == "no_memory":
            net.memory.requires_grad_(False)
        opt = torch.optim.AdamW(
            [
                dict(params=net.actor.parameters(), lr=0.002),
                dict(params=net.memory.parameters(), lr=0.045),
                dict(params=net.critic.parameters(), lr=0.004),
            ]
        )
        cost = risk_cost(tr, seed) if variant == "risk_ppo" else None
        history = [dict(update=0, dev=evaluate(net, dev))]
        for i in range(1, updates + 1):
            batch, succ = collect(net, tr, 120, variant, cost)
            stats = update(net, opt, batch, variant)
            result = evaluate(net, dev)
            history.append(
                dict(update=i, dev=result, train_sample=succ, n=len(batch[0]), **stats)
            )
            if i % 5 == 0 or i == 1:
                print(
                    seed,
                    variant,
                    i,
                    round(succ, 3),
                    result,
                    net.memory.weight.detach().numpy().round(2),
                    flush=True,
                )
        torch.save(net.state_dict(), save / f"{variant}.pt")
        (save / f"{variant}.json").write_text(
            json.dumps(history, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS + ["risk_ppo"], default=VARIANTS
    )
    parser.add_argument(
        "--encoder",
        choices=["features", "local", "random", "random_local"],
        default="features",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    table = EncoderTable(args.encoder)
    tr, dev = [World(s, table) for s in ("train", "dev")]
    for seed in args.seeds:
        train(
            seed,
            table,
            tr,
            dev,
            args.updates,
            args.variants,
            "" if args.encoder == "features" else args.encoder,
        )
