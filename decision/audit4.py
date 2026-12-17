"""Build a single offline experiment reviewer and a GitHub-friendly table."""

import json
from pathlib import Path
import pandas as pd
from decision.stats4 import R, read
from decision.cache4 import records

QUESTIONS = """普通监督学习后，在线 PPO 能否提升闭环成功率？
监督阶段已学过专家历史时，PPO 还能提升吗？
Actor 学习访问历史是否必要？
已训练的 PPO 在执行时是否依赖记忆？
方向模仿是否改善 PPO 初始化？
同一批量更新中，Clip 是否真的有利？
缩短优势估计的有效时间跨度是否有利？
首次到访奖励能否提高到达率？
朝目标靠近的奖励能否提高成功率？
有探索奖励时，距离奖励还有增益吗？
有距离奖励时，探索奖励还有增益吗？
在训练奖励里加入五步风险惩罚是否有效？
换用随机采样执行后，PPO 的提升还在吗？
策略不变，单靠采样能否逃出循环？
策略是否使用骨干预测的通行信息？
如果用窗口直接读出通行性，感知误差影响多大？
对末位特征，预训练对模仿学习是否有用？
对末位特征，预训练对 PPO 是否有用？
按动作位置读出时，预训练是否仍必要？
随机骨干是否也能从方向位置读出获益？
位置对齐是否提升监督策略？
位置对齐是否提升 PPO 策略？
方向读出下，PPO 还能在不规划时学到有效行为吗？
记住碰壁能否挽救普通监督策略？
记住碰壁能否减少 PPO 重复撞墙？
统一碰壁处理后，PPO 的提升还在吗？
直接否决预测的墙是否优于仅记住碰壁？
在无规划策略中，风险过滤是否值得使用？
在已有 PPO 和反馈的条件下，规划能增加多少成功率？
规划已有可见墙信息，碰壁反馈是否冗余？
纯监督策略能否仅靠局部地图规划提升？
固定规划与反馈，PPO 是否胜过普通监督策略？
固定规划与反馈，PPO 是否胜过轨迹监督策略？
Noul 触发能否减少规划且保持路径效率？
温度校准是否改变规划决策？
每步规划时加入风险否决有帮助吗？
按需规划时加入风险否决有帮助吗？
固定风险否决，Noul 触发是否节约规划？
底层策略不变，持续规划的收益是多少？
学习何时规划是否优于不规划？
较低调用成本下，PPO 调度能否胜过不规划？
每步规划换为低成本调度，会损失多少成功率？
较高成本的调度能省下多少规划调用？
高成本调度是否比相近频率的随机调用更好？
低成本调度是否比相近频率的随机调用更好？
引入最小调用成本会改变规划频率吗？
将调用成本提高到 0.002 会怎样？
继续提高调用成本会损失多少成功率？
已有 Score 时，Noul 是否提供增量信息？
已有 Noul 时，Score 是否提供增量信息？
没有 Noul 时，Score 是否能单独帮助调度？
没有 Score 时，Noul 是否能单独帮助调度？
只排除单出口位置是否能减少规划？
简单的低置信度规则能否替代每步规划？
只在回到旧位置时规划是否足够？
专家轨迹中的访问历史能否增强纯监督基线？
轨迹监督后记住碰壁能带来多少增益？
控制 PPO 配方，先学习专家历史还有增益吗？
从自身轨迹询问教师能否改善普通模仿？
同样的在线纠偏中，跨轮积累样本是否有效？
DAgger 后再做 PPO 是否继续提升？
接入规划时，当轮在线纠偏是否仍有收益？
固定每步规划，累计样本池是否有收益？
接入同一规划器后，DAgger 再做 PPO 是否有用？
按方向读出时，预训练是否给 BC 带来增益？""".splitlines()


def family(i):
    if i == 65:
        return "骨干与读出"
    if i >= 56:
        return "专家轨迹与 DAgger"
    if i <= 7 or i in [13, 14]:
        return "PPO 与记忆"
    if i <= 12:
        return "奖励设计"
    if i <= 23:
        return "骨干与读出"
    if i <= 33:
        return "碰壁与规划"
    if i <= 38:
        return "概率与风险"
    return "PPO 调度"


def fixed(i):
    if i == 65:
        return "相同方向读出、监督头部、数据与训练配方，只换骨干初始化。"
    if i >= 59:
        return "相同末位读出与基础 BC。在线纠偏每轮采样四遍当轮有效步数，E62–E64 统一加反馈和偏置 20 规划。"
    if i >= 56:
        return "相同骨干、合法性头和单状态 BC，按行单独增训记忆、开启碰壁反馈或改变记忆初始化。"
    if i >= 39:
        return "轨迹 BC 权重、撞墙反馈、地图更新和规划偏置 20 相同。只替换调用规则或调度器中的指定因素。"
    if i >= 34:
        return "同一 PPO 权重、相同局部地图与撞墙反馈。只变更触发条件、温度或过滤规则。"
    if i >= 24:
        return "使用相同末位读出和局部观测。固定对照中已有的反馈或规划设置，仅改变列明因素。"
    if i >= 17:
        return "同一 MiniMind 结构、512 维输入、训练数据和头部训练方案。随机骨干固定种子 42。"
    if i >= 14 or i == 4:
        return "复用同一 PPO 权重，只改执行时输入或动作选择，不重新训练。"
    if 8 <= i <= 12:
        return "同一 BC 初始化、GAE、裁剪和更新次数，只改奖励指定项。"
    return "同一骨干、合法性头、候选特征和评测动作规则。涉及 PPO 的训练统一使用 30 轮在线更新。"


def build():
    pairs = pd.read_csv(R / "paired.csv")
    assert len(QUESTIONS) == pairs.experiment.nunique()
    pairs["question"] = pairs.experiment.map(lambda e: QUESTIONS[int(e[1:]) - 1])
    pairs["family"] = pairs.experiment.map(lambda e: family(int(e[1:])))
    pairs["fixed"] = pairs.experiment.map(lambda e: fixed(int(e[1:])))
    pairs.to_csv(R / "review.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# 120 步配对实验索引",
        "",
        "同一行按地图和训练种子配对。变化量为实验组减对照组，单位为百分点。区间按地图重采样，只反映地图抽样波动。详见 [复核说明](../../docs/PROTOCOL.md)。",
        "",
        "| 编号 | 要验证的问题 | 对照 → 实验 | 改动 | Test 成功率 | 差值 [95% 区间] |",
        "|---|---|---|---|---:|---:|",
    ]
    for r in pairs[pairs.split == "test"].itertuples():
        lines.append(
            f"| {r.experiment} | {r.question} | `{r.control}` → `{r.treatment}` | {r.intervention} | {r.before:.1%} → {r.after:.1%} | {r.success*100:+.1f} [{r.low*100:+.1f}, {r.high*100:+.1f}] |"
        )
    (R / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    df = read()
    maps = []
    for row, e in records("test"):
        maps.append(
            [
                e.size,
                e.position,
                e.goal,
                [
                    "".join("#" if (i, j) in e.walls else "." for j in range(e.size))
                    for i in range(e.size)
                ],
            ]
        )
    traces = {}
    for r in df[(df.split == "test") & (df.budget == 120)].itertuples():
        traces[f"{r.method}/{r.seed}/{r.maze}"] = [
            r.actions,
            r.success,
            r.bumps,
            r.plans,
            r.distance,
        ]
    payload = dict(
        rows=json.loads(pairs.to_json(orient="records")), maps=maps, traces=traces
    )
    template = Path("docs/reviewer.html").read_text(encoding="utf8")
    (R / "review.html").write_text(
        template.replace(
            "__PAYLOAD__",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    build()
