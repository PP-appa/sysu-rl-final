"""Frozen-model replication on an additional 320 simulated layouts."""

import gzip
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from decision.cache4 import records, SPLITS, encode, key
from decision.world4 import EncoderTable, World
from decision.maze_env import MazeEnv, DIRECTIONS
from decision.decode4 import load, run, policy
from decision.eval4 import RESULT, episodes
from decision.route_eval4 import get_router, episode, heads

MAPS = RESULT / "fresh_maps.json.gz"


def generate():
    # Optional regeneration using the local reference whose SHA is in NanoJev's manifest.
    source = Path("../references/scaled_maze.py")
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "4eef4a1052c913755ccccc54b9e7ee2cca5e6a1258ab748d59bfd45386d410bb"
    ):
        raise ValueError("generator hash mismatch")
    sys.path.insert(0, str(source.resolve().parent))
    import scaled_maze as gen

    seen = {
        gen.source_group_id(row["metadata"]["environment_state"])
        for s in SPLITS
        for row, _ in records(s)
    }
    rows = []
    for size in (16, 24, 32, 50):
        for kind in gen.TOPOLOGIES:
            seed = 2026121700
            count = 0
            while count < 20:
                state = gen.make_maze(size, seed, kind)
                seed += 1
                gid = gen.source_group_id(state)
                if gid in seen:
                    continue
                seen.add(gid)
                count += 1
                rows.append([gid, state])
    assert len(rows) == 320
    MAPS.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))


def layouts():
    for gid, state in json.loads(gzip.decompress(MAPS.read_bytes())):
        env = MazeEnv.from_state(state)
        yield dict(
            id=gid,
            topology=state["topology"],
            seed=state["seed"],
            gold=dict(zip(DIRECTIONS, env.clear_mask())),
        ), env


def extend(rows):
    table = EncoderTable()
    unseen = set()
    for _, env in rows:
        start = env.position
        for r in range(env.size):
            for c in range(env.size):
                if env.is_free((r, c)):
                    env.position = (r, c)
                    unseen.add(key(env))
        env.position = start
    keys = sorted(unseen - set(table.index))
    print("Unseen windows", len(keys), flush=True)
    if keys:
        x, _ = encode(keys, "cuda" if torch.cuda.is_available() else "cpu")
        table.index.update({k: len(table.x) + i for i, k in enumerate(keys)})
        table.x = np.vstack([table.x, x])
    return table


def main():
    torch.set_num_threads(1)
    if not MAPS.exists():
        generate()
    custom = list(layouts())
    tab = extend(custom)
    w = World("fresh", tab, custom)
    dev = pd.read_csv(RESULT / "routes_dev.csv")
    rows = []
    for seed in range(5):
        net = load(seed, "path_bc", tab, w)
        aux = heads(seed)
        for name in [
            "bc",
            "base",
            "path_bc",
            "path_ppo",
            "map",
            "oracle",
            "never",
            "always",
            "cost2",
            "random_cost2",
            "router",
        ]:
            if name in ("map", "oracle"):
                if seed:
                    continue
                ep = run(w, None, rule=name, plan=int(name == "map"))
            elif name in ("bc", "base", "path_bc", "path_ppo"):
                ep = run(w, policy(seed, name))
            else:
                rate = {
                    "never": 0.0,
                    "always": 1.0,
                    "random_cost2": float(
                        dev[
                            (dev.method == "random_cost2") & (dev.seed == seed)
                        ].fixed_rate.iloc[0]
                    ),
                }.get(name)
                router = get_router(seed, "router" if name == "router" else "cost2")
                ep = episode(w, net, aux, router, variant=name, rate=rate, seed=seed)
            for row, (meta, _) in zip(episodes(w, ep, seed, name), custom):
                row.update(topology=meta["topology"], map_seed=meta["seed"])
                rows.append(row)
        print("Finished seed", seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULT / "fresh.csv", index=False)
    summary = df.groupby(["method", "size"])[["success", "spl", "plans"]].mean()
    summary.to_csv(RESULT / "fresh_by_size.csv")
    print(df.groupby("method")[["success", "spl", "plans"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
