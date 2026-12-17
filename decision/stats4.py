"""Audit tables. Group seeds within maze before pair bootstrap."""

import json
import numpy as np
import pandas as pd
from pathlib import Path

R = Path("results/v4")
OUT = Path("out/v4")
SPLITS = ("dev", "test", "ood")
METRICS = ["success", "steps", "spl", "bumps", "plans", "veto"]
# Treatment - reference. Single interventions unless marked as a benchmark.
PAIRS = [
    ("bc", "base", "从同一单状态 BC 出发，追加标准 PPO"),
    ("path_bc", "path_ppo", "从同一轨迹 BC 出发，追加标准 PPO"),
    ("no_memory", "base", "训练时允许 Actor 更新访问记忆权重"),
    ("no_mem_eval", "base", "相同 PPO 权重，推理恢复记忆输入"),
    ("no_bc", "base", "保留合法性预训练，增加 Choice 模仿初始化"),
    ("unclipped", "base", "启用 0.2 概率比裁剪"),
    ("mc", "base", "GAE λ 从 1 改成 0.95"),
    ("base", "novelty", "奖励增加首次到访"),
    ("base", "progress", "奖励增加曼哈顿距离进展"),
    ("novelty", "shaped", "已有首次到访，再加距离进展"),
    ("progress", "shaped", "已有距离进展，再加首次到访"),
    ("base", "risk_ppo", "奖励扣除预测风险期望等级 × 0.05"),
    ("bc_sample", "ppo_sample", "同为按概率采样，追加标准 PPO"),
    ("base", "ppo_sample", "同一 PPO，argmax 换为按概率采样"),
    ("no_probe_eval", "base", "恢复 MiniMind 合法性特征，遮挡诊断"),
    ("base", "visible_mask", "用局部可见真值替换合法性特征"),
    ("random_bc", "bc", "末位读出，随机骨干换成预训练骨干，BC"),
    ("random_base", "base", "末位读出，随机骨干换成预训练骨干，PPO"),
    ("random_local_base", "local_base", "方向读出，随机骨干换成预训练骨干，PPO"),
    ("random_base", "random_local_base", "随机骨干，改用方向读出"),
    ("bc", "local_bc", "预训练骨干，改用方向读出，BC"),
    ("base", "local_base", "预训练骨干，改用方向读出，PPO"),
    ("local_bc", "local_base", "方向读出固定，追加标准 PPO"),
    ("bc", "bc_fb", "单状态 BC 增加撞墙反馈"),
    ("base", "feedback", "PPO 增加撞墙反馈"),
    ("bc_fb", "feedback", "同有撞墙反馈，追加标准 PPO"),
    ("feedback", "probe_veto", "增加合法性硬过滤"),
    ("feedback", "risk_only", "增加 Score 过滤，阈值 0.70"),
    ("feedback", "full", "增加每步局部地图规划，偏置 20"),
    ("plan_no_fb", "full", "每步规划时增加撞墙反馈"),
    ("bc_fb", "bc_plan", "单状态 BC 增加每步规划"),
    ("bc_plan", "full", "同有规划和反馈，追加标准 PPO"),
    ("path_bc_plan", "path_ppo_plan", "同有规划和反馈，轨迹 BC 追加 PPO"),
    ("full", "adaptive", "每步规划改为 Noul < 0.75 时规划"),
    ("adaptive_raw", "adaptive", "仅对 Noul 启用温度校准"),
    ("full", "plan_risk", "每步规划增加 Score 过滤"),
    ("adaptive", "both", "按需规划增加 Score 过滤"),
    ("plan_risk", "both", "有 Score 过滤时改为按 Noul 规划"),
    ("never", "always", "轨迹 BC 加反馈，规划从关闭到每步"),
    ("never", "router", "轨迹 BC 加反馈，增加 PPO 调度"),
    ("never", "cost2", "轨迹 BC 加反馈，增加 PPO 调度，成本 0.002"),
    ("always", "cost2", "每步规划换为 PPO 调度，成本 0.002"),
    ("always", "router", "每步规划换为 PPO 调度，成本 0.004"),
    ("random_rate", "router", "随机调用换为 PPO，随机概率取开发集调用占比"),
    ("random_cost2", "cost2", "随机调用换为 PPO，成本 0.002，按开发集匹配"),
    ("free_plan", "cost1", "调度奖励每次规划扣分从 0 改为 0.001"),
    ("cost1", "cost2", "规划扣分从 0.001 改为 0.002"),
    ("cost2", "router", "规划扣分从 0.002 改为 0.004"),
    ("no_noul", "router", "调度器恢复 Noul 并重训"),
    ("no_score", "router", "调度器恢复 Score 并重训"),
    ("no_aux", "no_noul", "调度器仅增加 Score 并重训"),
    ("no_aux", "no_score", "调度器仅增加 Noul 并重训"),
    ("always", "branch", "只在相邻可走方向至少两个时规划"),
    ("always", "uncertain", "只在未校准 Noul < 0.75 时规划"),
    ("always", "revisit", "只在重访时规划"),
    ("bc", "path_bc", "只增训专家历史上的记忆分支"),
    ("path_bc", "never", "同一轨迹 BC 额外屏蔽已撞方向"),
    ("base", "path_ppo", "同配方 PPO 改从专家历史记忆初始化"),
    ("bc", "online_bc", "追加 30 轮在线教师纠偏，只用当轮样本"),
    ("online_bc", "dagger", "在线纠偏改从累计样本池抽样"),
    ("dagger", "dagger_ppo", "从累计纠偏权重继续做标准 PPO"),
    ("bc_plan", "online_bc_plan", "固定规划和反馈，增加在线当轮纠偏"),
    ("online_bc_plan", "dagger_plan", "固定规划和反馈，开启累计样本池"),
    ("dagger_plan", "dagger_ppo_plan", "固定规划和反馈，纠偏后继续 PPO"),
    ("random_local_bc", "local_bc", "方向读出下固定 BC，随机骨干换成预训练骨干"),
]


def read():
    return pd.concat(
        [
            pd.read_csv(R / f"{kind}_{s}.csv", dtype={"triggers": str})
            for s in SPLITS
            for kind in ("episodes", "routes")
        ],
        ignore_index=True,
    )


def compare(df):
    rows = []
    for split in SPLITS:
        group = df[(df.split == split) & (df.budget == 120)]
        rng = np.random.default_rng(20261217)
        n = group.maze.nunique()
        take = rng.integers(n, size=(10000, n))
        methods = {
            k: v.set_index(["maze", "seed"])[METRICS].sort_index()
            for k, v in group.groupby("method")
        }
        for i, (ref, new, purpose) in enumerate(PAIRS, 1):
            a, b = methods[ref], methods[new]
            assert a.index.equals(b.index) and len(a) == 5 * n
            delta = (b - a).groupby(level="maze").mean()
            lo, hi = np.quantile(delta.success.to_numpy()[take].mean(1), [0.025, 0.975])
            diff = b.success - a.success
            rows.append(
                dict(
                    experiment=f"E{i:02d}",
                    split=split,
                    control=ref,
                    treatment=new,
                    intervention=purpose,
                    before=a.success.mean(),
                    after=b.success.mean(),
                    low=lo,
                    high=hi,
                    wins=(diff > 0).sum(),
                    losses=(diff < 0).sum(),
                    ties=(diff == 0).sum(),
                    **delta.mean().to_dict(),
                )
            )
    return pd.DataFrame(rows)


def calibration(y, p):
    y, p = y.ravel().astype(float), p.ravel().astype(float)
    bucket = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs((p - y)[bucket == b].sum()) for b in range(10)) / len(y)
    # Equivalent to expanding each Monte Carlo fraction into K Bernoulli outcomes.
    pos = np.rint(y * 20)
    neg = 20 - pos
    auc = np.nan
    if pos.sum() * neg.sum():
        d = p[:, None] - p[None, :]
        auc = ((d > 0) + 0.5 * (d == 0)) @ (neg / neg.sum())
        auc = pos @ auc / pos.sum()
    return dict(
        brier=np.mean(y * (1 - p) ** 2 + (1 - y) * p**2),
        soft_mse=np.mean((y - p) ** 2),
        ece=ece,
        auc=auc,
        level_mae=np.mean(abs(p - y)) * 4,
    )


def outputs():
    rows = []
    for split in SPLITS:
        df = pd.DataFrame(
            json.loads(line)
            for line in (R / f"heads_{split}.jsonl").read_text().splitlines()
        )
        for (budget, seed, method), g in df.groupby(["budget", "seed", "method"]):
            arr = lambda k: np.stack(g[k])
            pi = arr("choice")
            opt = arr("optimal")
            idx = pi.argmax(1)
            correct = opt[np.arange(len(g)), idx]
            unique = opt.sum(1) == 1
            assert np.allclose(pi.sum(1), 1) and np.allclose(arr("levels").sum(2), 1)
            row = dict(
                split=split,
                budget=budget,
                seed=seed,
                method=method,
                optimal=correct.mean(),
                unique_n=unique.sum(),
                unique_top1=correct[unique].mean() if unique.any() else np.nan,
                legality=((arr("legal_prob") >= 0.5) == arr("legal")).mean(),
            )
            y = arr("target")
            for part, sl in [("noul", slice(0, 1)), ("score", slice(1, None))]:
                for suffix, p in [
                    ("raw", arr("raw")),
                    ("cal", np.c_[arr("noul"), arr("score")]),
                ]:
                    for key, v in calibration(y[:, sl], p[:, sl]).items():
                        if part == "noul" and key == "level_mae":
                            continue
                        row[f"{part}_{suffix}_{key}"] = v
            rows.append(row)
    return pd.DataFrame(rows)


def curves():
    rows = []
    for folder in ["", "local", "random", "random_local"]:
        for path in sorted((OUT / folder).glob("s[0-4]/*.json")):
            for entry in json.loads(path.read_text()):
                row = dict(
                    encoder=folder or "features",
                    seed=int(path.parent.name[1]),
                    method=path.stem,
                )
                for k, v in entry.items():
                    if isinstance(v, dict):
                        row.update({f"{k}_{key}": val for key, val in v.items()})
                    elif v is not None:
                        row[k] = v
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    supervised = []
    for f in sorted(OUT.glob("s[0-4]/*.history")):
        for row in json.loads(f.read_text()):
            val = row.pop("dev")
            supervised.append(
                dict(seed=int(f.parent.name[1]), method=f.stem, **row, **val)
            )
    pd.DataFrame(supervised).to_csv(R / "imitation.csv", index=False)
    df = read()
    group = ["split", "budget", "method"]
    by_seed = df.groupby(group + ["seed"])[METRICS].mean()
    by_seed.to_csv(R / "by_seed.csv")
    summary = by_seed.groupby(level=group).mean()
    summary["seed_sd"] = by_seed.success.groupby(level=group).std()
    summary["n_seeds"] = by_seed.success.groupby(level=group).size()
    summary.to_csv(R / "summary.csv")
    df.groupby(group + ["size"]).agg(
        n_maps=("maze", "nunique"), success=("success", "mean"), spl=("spl", "mean")
    ).to_csv(R / "by_size.csv")
    compare(df).to_csv(R / "paired.csv", index=False, encoding="utf-8-sig")
    outputs().to_csv(R / "output_metrics.csv", index=False)
    curves().to_csv(R / "training.csv", index=False)


if __name__ == "__main__":
    main()
