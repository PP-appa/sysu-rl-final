"""Generate Noul and Score soft targets. No full-map distance enters reference actions."""

import numpy as np
from numba import njit
from decision.cache4 import OUT, SPLITS
from decision.world4 import World, EncoderTable


@njit(cache=True)
def simulate(start, goal, budget, delta, free, dist, md, stride, k, seed):
    np.random.seed(seed)
    visits = np.zeros(stride, np.int32)
    last = np.zeros(stride, np.int64)
    labels = np.zeros((len(start), 5))
    trial = 0
    for i, p0 in enumerate(start):
        for task in range(5):
            for _ in range(k):
                trial += 1
                p = p0
                limit = budget[i] if task == 0 else min(5, budget[i])
                good = False
                for t in range(limit):
                    loc = p % stride
                    if last[loc] != trial:
                        visits[loc] = 0
                        last[loc] = trial
                    visits[loc] += 1
                    if t == 0 and task > 0:
                        nxt = p + delta[task - 1]
                        if free[nxt]:
                            p = nxt
                    else:
                        # ref-v4: prefer least visited legal neighbours, then smaller
                        # Manhattan distance. Break ties randomly, 10% uniform exploration.
                        explore = np.random.random() < 0.1
                        best = 1e9
                        chosen = p
                        for d in delta:
                            nxt = p + d
                            if not free[nxt]:
                                continue
                            j = nxt % stride
                            count = visits[j] if last[j] == trial else 0
                            cost = np.random.random()
                            if not explore:
                                cost += count * 200 + md[nxt]
                            if cost < best:
                                chosen = nxt
                                best = cost
                        p = chosen
                    if p == goal[i] or (task > 0 and dist[p] < dist[p0]):
                        good = True
                        break
                labels[i, task] += good if task == 0 else not good
    return (labels / k).astype(np.float32)


def generate(w, budget, seed):
    p = w.start.copy()
    b = np.full(w.n, budget)
    if w.split == "train":
        rng = np.random.default_rng(seed)
        # Additional positions from training maps only, with varying remaining budgets.
        for i in range(20):
            candidates = w.cells[(w.dist[w.cells] > 0) & (w.dist[w.cells] < 1000000)]
            extra = rng.choice(candidates, w.n)
            p = np.r_[p, extra]
            b = np.r_[
                b, rng.integers(1, budget + 1, w.n) if i % 2 else np.full(w.n, budget)
            ]
    y = simulate(
        p,
        w.goal[p // w.stride],
        b,
        w.delta,
        w.free,
        w.dist,
        w.manhattan,
        w.stride,
        20,
        seed,
    )
    np.savez(OUT / f"{w.split}_{budget}.npz", p=p, b=b, y=y)
    print(w.split, budget, len(p), y.mean(0), flush=True)


if __name__ == "__main__":
    table = EncoderTable()
    for i, s in enumerate(SPLITS):
        w = World(s, table)
        generate(w, 120, 340 + i)
        if s != "train":
            generate(w, 80, 440 + i)
