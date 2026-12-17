"""Second PPO experiment: decide when to pay for a partial-map BFS."""

import argparse
import json
import numpy as np
import torch
from torch import nn
from decision.train4 import gae, update, T
from decision.world4 import World, Episode, EncoderTable
from decision.decode4 import Map, load, summary
from decision.heads4 import heads
from decision.cache4 import OUT

VARIANTS = ["router", "free_plan", "no_noul", "no_score", "no_aux", "cost1", "cost2"]


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(14, 32), nn.Tanh(), nn.Linear(32, 2))
        self.critic = nn.Sequential(nn.Linear(14, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, x, c):
        f = torch.cat([x, c], 1)
        return self.actor(f), self.critic(f).squeeze(-1)


def inputs(w, ep, x, c, aux, logits, variant):
    best = logits.argmax(1)
    chosen = x[ep.idx, best]
    # Observable adjacent cells, not BFS costs or future observations.
    legal = w.free[ep.p[:, None] + w.delta]
    n = aux[:, 0].copy()
    risk = aux[ep.idx, 1 + best].copy()
    if variant in ("no_noul", "no_aux"):
        n[:] = 0
    if variant in ("no_score", "no_aux"):
        risk[:] = 0
    feats = np.stack(
        [
            n,
            risk,
            chosen[:, 0],
            chosen[:, 1],
            chosen[:, 6],
            chosen[:, 8],
            legal.sum(1) / 4,
            legal[ep.idx, best],
            (legal & (x[:, :, 6] == 0)).sum(1) / 4,
            T(logits).softmax(1).amax(1).numpy(),
        ],
        1,
    )
    return T(feats.astype(np.float32)), T(c)


@torch.no_grad()
def episode(
    w, net, aux, router, variant="router", budget=120, train=False, seed=0, rate=None
):
    ep = Episode(w, budget)
    planner = Map(w)
    banned = np.zeros((w.n, w.stride, 4), bool)
    ep.plans = np.zeros(w.n, int)
    ep.veto = np.zeros(w.n, int)
    ep.triggers = []
    buf = []
    rng = np.random.default_rng(seed)
    for t in range(budget):
        x, c = ep.obs(t)
        logits = net.logits(T(x)).numpy()
        logits[banned[ep.idx, ep.p % w.stride]] = -1000
        pred = aux.predict(x, c, False)
        obs, ctx = inputs(w, ep, x, c, pred, logits, variant)
        pi, v = router(obs, ctx)
        lp = pi.log_softmax(1)
        if train:
            a = torch.multinomial(lp.exp(), 1)
            trigger = a[:, 0].numpy().astype(bool)
        elif rate is not None:
            trigger = rng.random(w.n) < rate
        elif variant == "branch":
            trigger = w.free[ep.p[:, None] + w.delta].sum(1) >= 2
        elif variant == "revisit":
            trigger = c[:, 3] > 0
        elif variant == "uncertain":
            trigger = pred[:, 0] < 0.75
        else:
            trigger = pi.argmax(1).numpy().astype(bool)
        # This is the first point where a plan is requested. Only triggered
        # mazes call BFS. Every controller observes and remembers the same window.
        ep.triggers.append(trigger)
        hints = planner.hints(ep, trigger)
        move = (logits + 20 * hints).argmax(1)
        active, bump, _ = ep.move(move)
        ep.plans += trigger & active
        m = active & bump
        banned[ep.idx[m], ep.prev[m] % w.stride, move[m]] = True
        if train:
            reward = ep.solved * 1.0 - 0.01 - 0.20 * bump
            cost = {"free_plan": 0.0, "cost1": 0.001, "cost2": 0.002}.get(
                variant, 0.004
            )
            reward -= cost * trigger
            buf.append(
                (
                    obs,
                    ctx,
                    a[:, 0],
                    lp.gather(1, a)[:, 0],
                    v,
                    T(reward.astype(np.float32)),
                    T(~ep.solved),
                    T(active),
                )
            )
        if ep.solved.all():
            break
    if not train:
        return ep
    obs, ctx, a, old, v, r, cont, valid = map(torch.stack, zip(*buf))
    adv, ret = gae(r, v, cont.float())
    return ep, [item[valid] for item in (obs, ctx, a, old, adv, ret)]


def train_one(seed, variant, tr, dev, net, aux):
    torch.manual_seed(2000 + seed)
    model = Router()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    history = []
    for i in range(1, 31):
        ep, batch = episode(tr, net, aux, model, variant, train=True)
        stats = update(model, opt, batch, variant)
        if i % 5 == 0 or i == 1:
            val = summary(episode(dev, net, aux, model, variant))
            print(
                seed,
                variant,
                i,
                round(val["success"], 4),
                round(val["plans"], 2),
                round(val["spl"], 4),
                flush=True,
            )
        else:
            val = None
        history.append(dict(update=i, train=summary(ep), dev=val, **stats))
    root = OUT / f"s{seed}"
    torch.save(model.state_dict(), root / f"{variant}.pt")
    (root / f"{variant}.json").write_text(
        json.dumps(history, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    table = EncoderTable()
    tr, dev = [World(s, table) for s in ("train", "dev")]
    for s in args.seeds:
        net = load(s, "path_bc", table, tr)
        load(s, "path_bc", table, dev)
        for variant in args.variants:
            train_one(s, variant, tr, dev, net, heads(s))
