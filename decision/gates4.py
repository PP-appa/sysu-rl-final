"""Choose thresholds on dev. Grid includes both gate-off controls."""

import pandas as pd
import torch
from decision.world4 import World, EncoderTable
from decision.decode4 import run, summary, load
from decision.heads4 import heads
from pathlib import Path


def main():
    torch.set_num_threads(1)
    table = EncoderTable()
    w = World("dev", table)
    rows = []
    for s in range(5):
        net = load(s, "base", table, w)
        aux = heads(s)
        for n in [0, 0.25, 0.5, 0.75, 0.90, 1]:
            for r in [0.5, 0.7, 0.85, 0.95, 1]:
                ep = run(
                    w,
                    net,
                    plan=20 if n else 0,
                    feedback=True,
                    heads=aux,
                    noul=n if 0 < n < 1 else None,
                    risk=r if r < 1 else None,
                )
                rows.append(dict(seed=s, noul=n, risk=r, **summary(ep)))
    out = Path("results/v4")
    out.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "dev_gates.csv", index=False)
    print(df.groupby(["noul", "risk"]).mean().drop(columns="seed").round(4).to_string())


if __name__ == "__main__":
    main()
