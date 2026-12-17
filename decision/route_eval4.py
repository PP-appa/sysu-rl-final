"""Compare learned and fixed schedulers on identical path-BC checkpoints."""

import numpy as np
import pandas as pd
import torch
from decision.router4 import Router, episode, VARIANTS
from decision.decode4 import load
from decision.heads4 import heads
from decision.world4 import EncoderTable, World
from decision.eval4 import episodes, RESULT
from decision.cache4 import OUT


def get_router(seed, name):
    router = Router()
    router.load_state_dict(
        torch.load(
            OUT / f"s{seed}" / f"{name}.pt", map_location="cpu", weights_only=True
        )
    )
    return router.eval()


def main():
    torch.set_num_threads(1)
    table = EncoderTable()
    dev_rate = {}
    for split in ("dev", "test", "ood"):
        w = World(split, table)
        rows = []
        for seed in range(5):
            net = load(seed, "path_bc", table, w)
            aux = heads(seed)
            for name in VARIANTS + [
                "never",
                "always",
                "random_rate",
                "random_cost2",
                "branch",
                "revisit",
                "uncertain",
            ]:
                router = get_router(seed, name if name in VARIANTS else "router")
                rate = {
                    "never": 0.0,
                    "always": 1.0,
                    "random_rate": dev_rate.get((seed, "router")),
                    "random_cost2": dev_rate.get((seed, "cost2")),
                }.get(name)
                ep = episode(w, net, aux, router, variant=name, seed=seed, rate=rate)
                if split == "dev" and name in ("router", "cost2"):
                    dev_rate[seed, name] = ep.plans.sum() / ep.steps.sum()
                for row, triggers in zip(
                    episodes(w, ep, seed, name), np.stack(ep.triggers, 1)
                ):
                    row["triggers"] = "".join(
                        map(str, triggers[: row["steps"]].astype(int))
                    )
                    row["fixed_rate"] = rate
                    rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(RESULT / f"routes_{split}.csv", index=False)
        print(
            split,
            df.groupby("method")[["success", "steps", "plans", "spl"]]
            .mean()
            .round(4)
            .to_string(),
            flush=True,
        )


if __name__ == "__main__":
    main()
