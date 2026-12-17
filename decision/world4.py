"""Batched MazeEnv equivalent. Separate simulator state, visible features and teacher."""

import numpy as np
from collections import deque
from decision.cache4 import OUT, key, records
from decision.maze_env import DELTAS, DIRECTIONS

D = np.array(DELTAS)
BIG = 1000000


def distances(env):
    # Privileged geometry for teacher targets, evaluation upper bound and SPL ONLY.
    d = {env.goal: 0}
    q = deque([env.goal])
    while q:
        r, c = q.popleft()
        for dr, dc in DELTAS:
            p = (r + dr, c + dc)
            if p not in d and env.is_free(p):
                d[p] = d[r, c] + 1
                q.append(p)
    return d


class EncoderTable:
    def __init__(self, name="features"):
        with np.load(OUT / f"{name}.npz") as data:
            self.x = data["x"]
            self.index = {k: i for i, k in enumerate(data["keys"])}


class World:
    def __init__(self, split, table, custom=None):
        self.split = split
        rows, envs = zip(*(records(split) if custom is None else custom))
        self.ids = [r["id"] for r in rows]
        self.envs = envs
        self.n = len(rows)
        self.size = np.array([e.size for e in envs])
        self.gold = np.array([[r["gold"][a] for a in DIRECTIONS] for r in rows])
        self.w = int(self.size.max()) + 4
        self.stride = self.w**2
        self.offset = np.arange(self.n) * self.stride
        self.delta = D[:, 0] * self.w + D[:, 1]
        self.start = self.offset + np.array([self.pos(e.position) for e in envs])
        self.goal = self.offset + np.array([self.pos(e.goal) for e in envs])
        length = self.n * self.stride
        self.free = np.zeros(length, bool)
        self.emb = np.zeros(length, int)
        self.dist = np.full(length, BIG, int)
        for off, e in zip(self.offset, envs):
            start = e.position
            dist = distances(e)
            for r in range(e.size):
                for c in range(e.size):
                    if e.is_free((r, c)):
                        e.position = (r, c)
                        p = off + self.pos(e.position)
                        self.free[p] = True
                        self.emb[p] = table.index[key(e)]
                        self.dist[p] = dist.get(e.position, BIG)
            e.position = start
        assert np.array_equal(self.free[self.start[:, None] + self.delta], self.gold)
        self.cells = np.flatnonzero(self.free)
        # All probes below lie inside the current 5x5 window.
        p = self.cells
        near = p[:, None] + self.delta
        goal = self.goal[p // self.stride]
        dr = (goal // self.w - p // self.w)[:, None]
        dc = (goal % self.w - p % self.w)[:, None]
        self.manhattan = np.zeros(length, int)
        self.manhattan[p] = (abs(dr) + abs(dc)).ravel()
        along = dr * D[:, 0] + dc * D[:, 1]
        exits = self.free[near[:, :, None] + self.delta].sum(-1) - 1
        self.static = np.zeros((length, 4, 6), np.float32)
        self.static[p, :, 1] = np.where(along > 0, 1, -1)
        self.static[p, :, 2] = along / (abs(dr) + abs(dc) + 1)
        self.static[p, :, 3] = near == goal[:, None]
        self.static[p, :, 4] = exits == 0
        self.static[p, :, 5] = exits / 3
        self.safety = None

    def pos(self, rc):
        return (rc[0] + 2) * self.w + rc[1] + 2

    def attach(self, logits):
        self.safety = logits[self.emb]
        self.static[:, :, 0] = np.clip(self.safety, -8, 8) / 8

    def teacher(self, p):
        return self.dist[p[:, None] + self.delta] == self.dist[p, None] - 1

    def step(self, p, a):
        nxt = p + self.delta[a]
        return np.where(self.free[nxt], nxt, p)


class Episode:
    def __init__(self, world, budget):
        self.world = world
        self.budget = budget
        self.p = world.start.copy()
        self.idx = np.arange(world.n)
        self.visits = np.zeros((world.n, world.stride), np.int32)
        self.prev = self.p.copy()
        self.steps = np.zeros(world.n, int)
        self.bumps = np.zeros(world.n, int)
        self.solved = self.p == world.goal
        self.actions = []

    def obs(self, t):
        w = self.world
        p = self.p
        near = p[:, None] + w.delta
        counts = self.visits[self.idx[:, None], near % w.stride]
        x = np.empty((w.n, 4, 9), np.float32)
        x[:, :, :6] = w.static[p]
        x[:, :, 6] = counts > 0
        x[:, :, 7] = np.minimum(counts, 5) / 5
        x[:, :, 8] = near == self.prev[:, None]
        context = np.stack(
            [
                w.manhattan[p] / 50,
                (self.budget - t) / 120 * np.ones(w.n),
                w.size / 50,
                self.visits[self.idx, p % w.stride].clip(0, 5) / 5,
            ],
            1,
        )
        return x, context.astype(np.float32)

    def move(self, a):
        w = self.world
        active = ~self.solved
        self.actions.append(a.copy())
        self.visits[self.idx, self.p % w.stride] += active
        nxt = np.where(active, w.step(self.p, a), self.p)
        bump = nxt == self.p
        fresh = self.visits[self.idx, nxt % w.stride] == 0
        self.steps += active
        self.bumps += active & bump
        self.prev, self.p = self.p, nxt
        self.solved = nxt == w.goal
        return active, bump, fresh
