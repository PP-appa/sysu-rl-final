"""Inference interventions. Unknown cells remain traversable until observed."""

import numpy as np
import torch
from numba import njit
from decision.train4 import Policy, T
from decision.cache4 import OUT
from decision.world4 import Episode


@njit(cache=True)
def optimistic(walls, p, g, delta):
    # Reverse BFS on observed walls only. Return every shortest first action.
    seen = walls.copy()
    q = np.empty(len(walls), np.int64)
    d = np.full(len(walls), 999999, np.int64)
    q[0] = g
    d[g] = 0
    seen[g] = True
    start = 0
    stop = 1
    while start < stop:
        cur = q[start]
        start += 1
        if cur == p:
            break
        for a in delta:
            nb = cur + a
            if not seen[nb]:
                seen[nb] = True
                d[nb] = d[cur] + 1
                q[stop] = nb
                stop += 1
    return d[p + delta] == d[p] - 1


class Map:
    def __init__(self, w):
        self.wall = np.ones((w.n, w.w, w.w), bool)
        for i, size in enumerate(w.size):
            self.wall[i, 2 : size + 2, 2 : size + 2] = False
        self.wall = self.wall.reshape(w.n, -1)
        self.window = np.array(
            [r * w.w + c for r in range(-2, 3) for c in range(-2, 3)]
        )

    def hints(self, ep, trigger):
        w = ep.world
        p = ep.p % w.stride
        self.wall[ep.idx[:, None], p[:, None] + self.window] = ~w.free[
            ep.p[:, None] + self.window
        ]
        hints = np.zeros((w.n, 4), bool)
        for i in np.flatnonzero(~ep.solved & trigger):
            hints[i] = optimistic(self.wall[i], p[i], w.goal[i] % w.stride, w.delta)
        return hints


def load(seed, name, table, w, folder=""):
    root = OUT / folder / f"s{seed}"
    probe = torch.load(root / "probe.pt", map_location="cpu", weights_only=True)
    z = ((T(table.x) - probe["mean"]) / probe["sd"]).clamp(-6, 6)
    model = torch.nn.Sequential(
        torch.nn.Linear(512, 96), torch.nn.GELU(), torch.nn.Linear(96, 4)
    )
    model.load_state_dict(probe["model"])
    with torch.no_grad():
        w.attach(model(z).numpy())
    return policy(seed, name, folder)


def policy(seed, name, folder=""):
    net = Policy()
    net.load_state_dict(
        torch.load(
            OUT / folder / f"s{seed}" / f"{name}.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    return net.eval()


@torch.no_grad()
def run(
    w,
    net,
    budget=120,
    seed=0,
    rule=None,
    plan=0,
    guard=False,
    memory=True,
    feedback=False,
    exact=False,
    blind=False,
    sample=False,
    trace=False,
    heads=None,
    noul=None,
    risk=None,
    calibrated=True,
):
    ep = Episode(w, budget)
    planner = Map(w) if plan else None
    rng = np.random.default_rng(seed)
    banned = np.zeros((w.n, w.stride, 4), bool)
    ep.trace = []
    ep.plans = np.zeros(w.n, int)
    ep.veto = np.zeros(w.n, int)
    if noul is not None or risk is not None:
        assert heads is not None
    for t in range(budget):
        x, c = ep.obs(t)
        if not memory:
            x[:, :, 6:] = 0
        if blind:
            x[:, :, 0] = 0
        if exact:
            x[:, :, 0] = np.where(w.free[ep.p[:, None] + w.delta], 1, -1)
        if rule == "oracle":
            logits = w.teacher(ep.p).astype(float)
        elif rule == "random":
            logits = rng.random((w.n, 4))
        elif rule == "greedy":
            logits = x[:, :, 1].copy()
        elif rule == "least":
            logits = x[:, :, 1] - 20 * x[:, :, 7]
        elif rule == "map":
            logits = np.zeros((w.n, 4))
        else:
            logits = net.logits(T(x)).numpy()
        if heads is not None:
            aux = heads.predict(x, c, calibrated)
            if t == 0:
                ep.aux = aux
        if plan:
            trigger = aux[:, 0] < noul if noul is not None else np.ones(w.n, bool)
            ep.plans += trigger & ~ep.solved
            hints = planner.hints(ep, trigger)
            logits += plan * hints
        if guard:
            # High predicted collision risk. If every candidate fails, retain the original choice.
            unsafe = w.safety[ep.p] < 0
            logits -= 100 * (unsafe & ~unsafe.all(1, keepdims=True))
        if rule in ("greedy", "least", "map"):
            logits[~w.free[ep.p[:, None] + w.delta]] = -1000
        if feedback:
            logits[banned[ep.idx, ep.p % w.stride]] = -1000
        if risk is not None:
            # Never force a previously confirmed wall, or veto every remaining option.
            viable = logits > -900
            safe = (aux[:, 1:] <= risk) & viable
            veto = (~safe) & safe.any(1, keepdims=True)
            ep.veto += veto[ep.idx, logits.argmax(1)] & ~ep.solved
            logits[veto] = -1000
        probs = torch.softmax(T(logits), -1).numpy()
        a = (
            (probs.cumsum(-1) < rng.random((w.n, 1))).sum(1).clip(0, 3)
            if sample
            else logits.argmax(-1)
        )
        if t == 0:
            ep.choice = probs
        if trace:
            ep.trace.append((~ep.solved, x, c, probs, ep.p.copy()))
        active, bump, _ = ep.move(a)
        if feedback:
            m = active & bump
            banned[ep.idx[m], ep.prev[m] % w.stride, a[m]] = True
        if ep.solved.all():
            break
    return ep


def summary(ep):
    w = ep.world
    dist = w.dist[w.start]
    return dict(
        success=ep.solved.mean(),
        steps=ep.steps.mean(),
        bumps=ep.bumps.mean(),
        plans=ep.plans.mean(),
        veto=ep.veto.mean(),
        spl=(ep.solved * dist / np.maximum(ep.steps, dist)).mean(),
    )
