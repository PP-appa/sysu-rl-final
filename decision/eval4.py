"""Fixed matrix. One record per (split, maze, budget, training seed, method)."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from decision.world4 import World, EncoderTable, Episode
from decision.decode4 import load, run, policy
from decision.heads4 import heads, data, levels
from decision.cache4 import OUT
from decision.train4 import VARIANTS

RESULT = Path("results/v4")
ENCODERS = ["local", "random", "random_local"]
MAIN = [
    "bc",
    "base",
    "bc_fb",
    "feedback",
    "map",
    "bc_plan",
    "full",
    "adaptive",
    "oracle",
    "path_bc",
    "path_ppo",
]


def matrix(aux):
    fb = dict(feedback=True)
    plan = dict(feedback=True, plan=20)
    adaptive = dict(**plan, heads=aux, noul=0.75)
    configs = {name: (name, {}) for name in ["bc", "path_bc", "risk_ppo"] + VARIANTS}
    configs.update(
        {
            "online_bc": ("online_bc", {}),
            "dagger": ("dagger", {}),
            "dagger_ppo": ("dagger_ppo", {}),
            "online_bc_plan": ("online_bc", plan),
            "dagger_plan": ("dagger", plan),
            "dagger_ppo_plan": ("dagger_ppo", plan),
            "random_move": ("base", dict(rule="random")),
            "greedy": ("base", dict(rule="greedy")),
            "least": ("base", dict(rule="least")),
            "map": ("base", dict(rule="map", plan=1)),
            "oracle": ("base", dict(rule="oracle")),
            "no_mem_eval": ("base", dict(memory=False)),
            "no_probe_eval": ("base", dict(blind=True)),
            "visible_mask": ("base", dict(exact=True)),
            "bc_sample": ("bc", dict(sample=True)),
            "ppo_sample": ("base", dict(sample=True)),
            "bc_fb": ("bc", fb),
            "feedback": ("base", fb),
            "probe_veto": ("base", dict(**fb, guard=True)),
            "risk_only": ("base", dict(**fb, heads=aux, risk=0.7)),
            "bc_plan": ("bc", plan),
            "full": ("base", plan),
            "plan_no_fb": ("base", dict(plan=20)),
            "adaptive": ("base", adaptive),
            "adaptive_raw": ("base", dict(**adaptive, calibrated=False)),
            "both": ("base", dict(**adaptive, risk=0.7)),
            "plan_risk": ("base", dict(**plan, heads=aux, risk=0.7)),
            "path_bc_plan": ("path_bc", plan),
            "path_ppo_plan": ("path_ppo", plan),
        }
    )
    return configs


def episodes(w, ep, seed, name):
    actions = np.stack(ep.actions, 1)
    dist = w.dist[w.start]
    for i, e in enumerate(w.envs):
        yield dict(
            split=w.split,
            budget=ep.budget,
            method=name,
            seed=seed,
            maze=i,
            id=w.ids[i],
            size=e.size,
            distance=dist[i],
            success=int(ep.solved[i]),
            steps=ep.steps[i],
            spl=dist[i] / max(dist[i], ep.steps[i]) if ep.solved[i] else 0.0,
            bumps=ep.bumps[i],
            plans=ep.plans[i],
            veto=ep.veto[i],
            actions="".join("ENSW"[a] for a in actions[i, : ep.steps[i]]),
        )


def predictions(w, seed, aux, budget):
    x, c, truth = data(w, budget)
    assert len(x) == w.n
    obs, ctx = Episode(w, budget).obs(0)
    raw = aux.predict(obs, ctx, False)
    pred = aux.predict(obs, ctx)
    teacher = w.teacher(w.start)
    for name in ["bc", "base", "path_bc", "path_ppo"]:
        net = policy(seed, name)
        with torch.no_grad():
            pi = net.logits(torch.from_numpy(obs)).softmax(-1).numpy()
        for i in range(w.n):
            out = dict(
                split=w.split,
                seed=seed,
                budget=budget,
                method=name,
                maze=i,
                id=w.ids[i],
                choice=pi[i].tolist(),
                optimal=teacher[i].astype(int).tolist(),
                legal=w.gold[i].astype(int).tolist(),
                legal_prob=torch.from_numpy(w.safety[w.start[i]]).sigmoid().tolist(),
                noul=float(pred[i, 0]),
                score=pred[i, 1:].tolist(),
                levels=levels(pred[i, 1:]).tolist(),
                raw=raw[i].tolist(),
                target=truth[i].tolist(),
            )
            yield json.dumps(out)


def evaluate(split):
    torch.set_num_threads(1)
    RESULT.mkdir(exist_ok=True, parents=True)
    table = EncoderTable()
    w = World(split, table)
    rows = []
    with (RESULT / f"heads_{split}.jsonl").open("w", encoding="utf8") as f:
        for seed in range(5):
            load(seed, "base", table, w)
            aux = heads(seed)
            models = {}
            for budget in (80, 120, 240):
                if budget <= 120:
                    for line in predictions(w, seed, aux, budget):
                        print(line, file=f)
                for name, (ck, opts) in matrix(aux).items():
                    if budget != 120 and name not in MAIN:
                        continue
                    if name in ("oracle", "map", "greedy", "least") and seed:
                        continue
                    if ck not in models:
                        models[ck] = policy(seed, ck)
                    ep = run(w, models[ck], budget=budget, seed=seed, **opts)
                    rows.extend(episodes(w, ep, seed, name))
            print(split, seed, len(rows), flush=True)
    metrics = []
    for enc in ["features"] + ENCODERS:
        tab = EncoderTable(enc)
        assert tab.index == table.index
        folder = enc if enc != "features" else ""
        for seed in range(5):
            for ck in ["bc", "base"]:
                net = load(seed, ck, tab, w, folder)
                ep = run(w, net)
                metrics.append(
                    dict(
                        split=split,
                        encoder=enc,
                        seed=seed,
                        method=ck,
                        accuracy=((w.safety[w.start] > 0) == w.gold).mean(),
                        success=ep.solved.mean(),
                        bumps=ep.bumps.mean(),
                    )
                )
                if folder:
                    rows.extend(episodes(w, ep, seed, enc + "_" + ck))
    pd.DataFrame(metrics).to_csv(RESULT / f"encoders_{split}.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(RESULT / f"episodes_{split}.csv", index=False)
    print(
        df[df.budget == 120]
        .groupby("method")[["success", "spl", "bumps", "plans", "veto"]]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["dev", "test", "ood"])
    for split in parser.parse_args().splits:
        evaluate(split)
