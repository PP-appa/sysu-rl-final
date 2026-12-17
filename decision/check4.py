"""Replay every published action using the independent scalar MazeEnv."""

from dataclasses import replace
import json
import numpy as np
import pandas as pd
from decision.stats4 import R, read, compare, SPLITS
from decision.cache4 import records
from decision.fresh4 import layouts
from decision.world4 import distances


def verify(df, split, items):
    assert not df.duplicated(["budget", "method", "seed", "maze"]).any()
    assert (df.groupby(["budget", "method", "seed"]).size() == len(items)).all()
    d = [distances(e)[e.position] for _, e in items]
    assert df.success.isin([0, 1]).all()
    for row in df.itertuples():
        rec, src = items[row.maze]
        assert (
            row.id == rec["id"] and row.distance == d[row.maze] and row.size == src.size
        )
        env = replace(src, history=[])
        bumps = 0
        for move in row.actions:
            assert not env.done
            moved, _ = env.step("ENSW".index(move))
            bumps += not moved
        assert env.steps == row.steps <= row.budget
        assert env.done or row.steps == row.budget
        assert row.success == env.reached and bumps == row.bumps
        assert (
            abs(row.spl - row.success * row.distance / max(row.steps, row.distance))
            < 1e-10
        )
        if row.method == "oracle":
            assert row.success == (row.distance <= row.budget)
        if hasattr(row, "triggers") and isinstance(row.triggers, str):
            assert (
                len(row.triggers) == row.steps and row.triggers.count("1") == row.plans
            )
    print(split, len(df), "trajectories", df.steps.sum(), "steps", flush=True)


def main():
    df = read()
    for split in SPLITS:
        verify(df[df.split == split], split, list(records(split)))
        for line in (R / f"heads_{split}.jsonl").read_text().splitlines():
            a = json.loads(line)
            assert np.isclose(sum(a["choice"]), 1)
            assert 0 <= a["noul"] <= 1
            np.testing.assert_allclose(
                np.array(a["levels"]) @ np.arange(5),
                np.array(a["score"]) * 4,
                atol=1e-6,
            )
    a = df[(df.budget == 120) & (df.method == "always")]
    b = df[(df.budget == 120) & (df.method == "path_bc_plan")]
    key = ["split", "seed", "maze"]
    assert (
        a.set_index(key)
        .actions.sort_index()
        .equals(b.set_index(key).actions.sort_index())
    )
    pd.testing.assert_frame_equal(
        compare(df), pd.read_csv(R / "paired.csv"), check_dtype=False
    )
    stats = pd.read_csv(R / "training.csv")
    assert (
        np.isfinite(
            stats.loc[
                stats["update"] > 0, ["loss", "value_mse", "entropy", "clip_fraction"]
            ]
        )
        .all()
        .all()
    )
    assert (stats.groupby(["encoder", "seed", "method"])["update"].max() == 30).all()
    fresh = pd.read_csv(R / "fresh.csv")
    items = list(layouts())
    assert len(items) == len(set(r["id"] for r, _ in items)) == 320
    assert not set(fresh.id) & {
        r["metadata"]["source_group_id"]
        for s in (*SPLITS, "train", "calibration")
        for r, _ in records(s)
    }
    verify(fresh, "fresh", items)
    print(
        "Verified",
        len(df) + len(fresh),
        "episodes;",
        df.steps.sum() + fresh.steps.sum(),
        "transitions",
    )


if __name__ == "__main__":
    main()
