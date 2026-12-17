"""Time warm batched CPU evaluation. Excludes model loading and feature extraction."""

from time import perf_counter
import numpy as np
import torch
import pandas as pd
from decision.world4 import EncoderTable, World
from decision.route_eval4 import heads, load, get_router, episode, RESULT
from decision.decode4 import run


def main():
    torch.set_num_threads(1)
    tab = EncoderTable()
    rng = np.random.default_rng(83)
    rows = []
    for split in ("test", "ood"):
        w = World(split, tab)
        for seed in range(5):
            net = load(seed, "path_bc", tab, w)
            aux = heads(seed)
            router = get_router(seed, "cost2")
            jobs = {
                "always": lambda: run(w, net, feedback=True, plan=20),
                "never": lambda: run(w, net, feedback=True),
                "cost2": lambda: episode(w, net, aux, router, variant="cost2"),
                "always_same_loop": lambda: episode(w, net, aux, router, rate=1.0),
            }
            for job in jobs.values():
                job()
            for rep in range(5):
                for name in rng.permutation(list(jobs)):
                    start = perf_counter()
                    ep = jobs[name]()
                    elapsed = perf_counter() - start
                    rows.append(
                        dict(
                            split=split,
                            seed=seed,
                            method=name,
                            rep=rep,
                            batch_ms=1000 * elapsed,
                            steps=ep.steps.sum(),
                            bfs=ep.plans.sum(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(RESULT / "timing.csv", index=False)
    print(df.groupby(["split", "method"]).batch_ms.median())


if __name__ == "__main__":
    main()
