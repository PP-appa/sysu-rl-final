"""Development only. Rank fixed update-30 policies without touching test."""

from decision.world4 import World, EncoderTable
from decision.decode4 import run, load, policy, summary
from decision.train4 import VARIANTS
import torch
import csv
from pathlib import Path

if __name__ == "__main__":
    torch.set_num_threads(1)
    table = EncoderTable()
    w = World("dev", table)
    out = Path("results/v4")
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for s in range(5):
        load(s, "bc", table, w)
        for name in ["bc"] + VARIANTS:
            net = policy(s, name)
            configs = [(0, False, False)]
            if name in ["bc", "base", "shaped", "progress", "novelty"]:
                configs += [
                    (p, g, True) for p in [0, 2, 5, 10, 20] for g in [False, True]
                ]
            for plan, guard, feedback in configs:
                ep = run(w, net, plan=plan, guard=guard, feedback=feedback)
                rows.append(
                    dict(
                        name=name,
                        plan=plan,
                        guard=guard,
                        feedback=feedback,
                        seed=s,
                        **summary(ep)
                    )
                )
    with (out / "dev_grid.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import pandas as pd

    means = (
        pd.DataFrame(rows)
        .groupby(["name", "plan", "guard", "feedback"])
        .mean()
        .drop(columns="seed")
    )
    print(means.round(4).to_string())
    print("Rules")
    for rule in ["greedy", "least", "map", "oracle"]:
        print(rule, summary(run(w, None, rule=rule, plan=1 if rule == "map" else 0)))
