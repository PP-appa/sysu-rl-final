"""Matched online imitation controls. Teacher labels never choose rollout actions."""

import argparse
import copy
import json
import torch
from torch.nn import functional as F
from decision.cache4 import OUT
from decision.world4 import World, EncoderTable, Episode
from decision.decode4 import load
from decision.train4 import T, evaluate, collect, update


@torch.no_grad()
def gather(net, w):
    assert w.split == "train"
    ep = Episode(w, 120)
    xs, ys = [], []
    for t in range(120):
        active = ~ep.solved
        if not active.any():
            break
        x = T(ep.obs(t)[0])
        a = torch.multinomial(net.logits(x).softmax(-1), 1)
        # DAgger asks the teacher on visited states, including off-path states.
        y = T(w.teacher(ep.p[active])).float()
        assert (y.sum(1) > 0).all()
        xs.append(x[active])
        ys.append(y / y.sum(1, keepdim=True))
        ep.move(a[:, 0].numpy())
    return torch.cat(xs), torch.cat(ys), ep.solved.mean()


def imitate(net, tr, dev, seed, aggregate):
    torch.manual_seed(1000 + seed)
    opt = torch.optim.AdamW(
        [
            dict(params=net.actor.parameters(), lr=0.002),
            dict(params=net.memory.parameters(), lr=0.045),
        ]
    )
    pool_x, pool_y = [], []
    history = []
    for i in range(1, 31):
        x, y, succ = gather(net, tr)
        n = len(x)
        if not aggregate:
            pool_x.clear()
            pool_y.clear()
        pool_x.append(x)
        pool_y.append(y)
        states, targets = torch.cat(pool_x), torch.cat(pool_y)
        # Hold the sampled update budget at four passes over n, even as the pool grows.
        for _ in range(4):
            for idx in torch.randperm(len(states))[:n].split(1024):
                loss = F.cross_entropy(net.logits(states[idx]), targets[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        history.append(
            dict(
                update=i,
                train_sample=succ,
                dev=evaluate(net, dev),
                n=n,
                pool=len(states),
                ce=loss.item(),
            )
        )
    return history


def experiment(seed, tr, dev, table):
    root = OUT / f"s{seed}"
    bc = load(seed, "bc", table, tr)
    load(seed, "bc", table, dev)
    for name in ["online_bc", "dagger"]:
        net = copy.deepcopy(bc)
        history = imitate(net, tr, dev, seed, name == "dagger")
        torch.save(net.state_dict(), root / f"{name}.pt")
        (root / f"{name}.history").write_text(json.dumps(history), encoding="utf8")
        print(name, seed, history[-1], flush=True)
    torch.manual_seed(1000 + seed)
    opt = torch.optim.AdamW(
        [
            dict(params=net.actor.parameters(), lr=0.002),
            dict(params=net.memory.parameters(), lr=0.045),
            dict(params=net.critic.parameters(), lr=0.004),
        ]
    )
    history = [dict(update=0, dev=evaluate(net, dev))]
    for i in range(1, 31):
        batch, succ = collect(net, tr, 120, "base")
        stats = update(net, opt, batch, "base")
        history.append(
            dict(
                update=i,
                dev=evaluate(net, dev),
                train_sample=succ,
                n=len(batch[0]),
                **stats,
            )
        )
    torch.save(net.state_dict(), root / "dagger_ppo.pt")
    (root / "dagger_ppo.json").write_text(json.dumps(history), encoding="utf8")
    print("dagger_ppo", seed, history[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    table = EncoderTable()
    tr, dev = [World(s, table) for s in ("train", "dev")]
    for seed in args.seeds:
        experiment(seed, tr, dev, table)
