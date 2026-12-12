# 三个输出的语义定义（定稿 v1）

> 来源：2026-12-12 设计与讨论（thinking session）。本文件是**唯一口径**，实验与报告都以此为准。
> 适用任务：NanoJev Maze 场景 · MiniMind 26M 决策模型 · B2 期末大作业。

## 0 记号

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `o_t` | 第 t 步观测：5×5 地图文本 + 坐标 + 历史特征（已访问格、剩余步数 `r_t`） | — |
| `A` | 候选动作集合 | `{东, 北, 南, 西}` |
| `B` | 单局步数预算 | **80** |
| `r_t` | 剩余步数 = `B − t` | — |
| `k` | Score 的前瞻步数 | **5** |
| `L` | 风险等级数 | **5**（0–4） |
| `K` | 造标签时的模拟次数 | **20** |
| `π_ref` | 参考策略（见 §5） | `ref-v1` = memory 控制器 |

**硬约束**：`o_t` 不得包含真实全局墙图或上帝视角；历史特征只能是「已访问 / 已撞」记录。

## 1 Choice：动作分布

```
π(a | o_t) = P(选动作 a | o_t),  Σ_a π = 1
```

- 输出：4 维 softmax
- 真值：BFS 在真实全局地图上算出的最优首步 `a*`
- 训练：交叉熵 `−log π(a* | o_t)`
- 评测：与 `a*` 的 top-1 一致率；另报「老师唯一最优」子集
- 用途：决策主排序（argmax）

## 2 Noul：状态级任务成功概率

```
V(o_t) = P( 在剩余 r_t 步内到达终点 | o_t, 之后由 π_ref 行动 )
```

- 输出：1 个标量（sigmoid）
- 真值：从该状态起，用 `π_ref` 跑 K=20 局，统计 `r_t` 步内成功率
- 训练：BCE（软标签直接用比例）
- 评测：Brier、ECE、AUC
- 用途：**只做元决策**——`V < τ_V` 时触发回头/等待/重规划；**不参与选方向 argmax**（对四个候选是同一个常数）

## 3 Score：动作级风险

```
p_bad(o_t, a) = P( k 步内到终点的最短路距离没有下降 | 先执行 a，之后用 π_ref )
R(o_t, a) ~ p(l | o_t, a),  l ∈ {0..L−1}
```

- **坏结果定义（已定）**：`k` 步内**最短路距离没有下降**（覆盖撞墙、死胡同、绕路）
- 输出：每个候选一个 L 档分布；期望等级 = `Σ l·p(l)`
- 真值：对每个 `(o_t, a)`，强制第一步走 a，之后用 `π_ref` 走 k−1 步，跑 K=20 条，统计坏结果比例，再分 5 档
- 训练：软标签 BCE 或序数回归（CORAL）
- 评测：Brier、ECE、期望等级 MAE、AUC
- 用途：风险约束 `R ≤ τ_R`；同分 tie-break

## 4 决策规则

```
候选 = { a ∈ A : R(o_t, a) ≤ τ_R }          # Score 风险约束
动作 = argmax_{a ∈ 候选} π(a | o_t)          # Choice 主排序
若 V(o_t) < τ_V → 元动作（回头 / 等待 / 重规划）   # Noul 只做这一层
```

`τ_R`、`τ_V` 在 dev 上网格搜索确定，写进报告。

## 5 π_ref（参考策略）

**定义**：造 Noul / Score 标签时，假设「强制动作之后」由谁继续走。

**定稿**：`ref-v1` = memory 控制器（风险阈值 0.7 + 不重复走已访问格）。

**规则**：

1. 一旦更换 `π_ref`，Noul / Score 标签全部作废，必须重造并标注版本；
2. 报告里写明「标签基于 ref-v1 生成」；
3. 如需改进控制器，沿用旧标签保证可比，或重造并同时给出两个版本。

## 6 训练信号

| 输出 | 真值来源 | 损失 | 数据 |
| --- | --- | --- | --- |
| Choice | BFS 最优首步 | CE | 144 状态（可八重对称增强到 1,152） |
| Noul | `π_ref` 轨迹成败 | BCE | 每条轨迹每步一个标签 |
| Score | 强制动作 + `π_ref` 模拟 | 软 BCE / 序数 | 144×4 状态动作对 × K 次 |

## 7 造标签伪代码

```python
# Noul 标签
for state in states:
    wins = 0
    for _ in range(K):
        env = clone(state)
        while env.remaining > 0 and not env.reached:
            a = pi_ref.act(env.observe())
            env.step(a)
        wins += env.reached
    V[state] = wins / K

# Score 标签
for state in states:
    for a in actions:
        bad = 0
        for _ in range(K):
            env = clone(state); env.step(a)
            d0 = bfs_distance(state)
            progressed = False
            for _ in range(k - 1):
                env.step(pi_ref.act(env.observe()))
                if bfs_distance(env) < d0: progressed = True; break
            bad += (not progressed)
        p_bad[state][a] = bad / K
        R[state][a] = bin_into_5(p_bad[state][a])
```

> 注意：`bfs_distance` 只在造标签时用真值地图；推理时不使用。

## 8 公共数据怎么用（重要）

按本定义，数据集自带的 4 个 boolean 标签**不再监督三个输出中的任何一个**。处理方式：

**保留一个辅助「合法性头」**（4 维，BCE，用公开数据训练），但它**不作为三个输出之一报告**。

报告口径：「公开数据用于辅助合法性头的监督预训练；三个要求输出由模拟标签训练。」

## 9 与 Jev 原语的对应

| 我们的输出 | Jev 原语 | 一致性 |
| --- | --- | --- |
| Choice | Choice（2–255 候选） | ✅ 我们固定 4 候选 |
| Noul | Noul（命题布尔） | ⚠️ 特化为「任务成功」且为状态级，需在报告中说明 |
| Score | Score（2–10 有序等级） | ✅ 我们固定 5 级 |

## 10 待定参数（实验 session 负责扫）

- `τ_R`、`τ_V`（dev 网格搜索）
- 分档阈值（p_bad → 5 档的切分点）
- 是否用序数回归替代软 BCE

## 11 版本记录

| 版本 | 日期 | 变更 |
| --- | --- | --- |
| v1 | 2026-12-12 | 初版：Noul 取状态级（方案 A）；坏结果 = k 步内距离不下降；π_ref = ref-v1 |
