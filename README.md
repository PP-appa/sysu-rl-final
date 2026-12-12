# 期末大作业：基于 MiniMind 的小型决策模型（Maze）

强化学习与博弈论课程期末大作业 · 选项 B2 · 场景 Maze。

把一个小语言模型（MiniMind 26M）改造成**决策模型**：读一张 5×5 的局部地图，直接输出三个数，而不是生成一段话。

| 输出 | 含义 | 实现 |
| --- | --- | --- |
| **Choice** | 四个方向里选哪个 | `decision/controller.py`：用安全性筛掉墙，再按到终点的距离选 |
| **Noul** | 这一步能不能走通 | `decision/model.py` 的 `safety` 头（4 个 sigmoid） |
| **Score** | 当前局面风险等级（0–4） | `decision/model.py` 的 `score` 头（5 级有序分类） |

## 仓库结构

```
minimind/            上游代码（Apache-2.0），仅保留本次需要阅读与注释的部分
  model/model_minimind.py     Actor：MiniMind 主体
  trainer/train_ppo.py        Critic / GAE / PPO Clip Loss（注释点）
decision/            本次作业新增的代码
  data.py             读 NanoJev Maze 子集，转成「地图文本 + 4 个标签」
  model.py            骨干 + 三个头（safety / score / value）
  maze_env.py         自建轻量迷宫环境（与数据集同格式的 5×5 视野）
  controller.py       Choice 组合逻辑 + 风险等级
  sft.py              监督预训练（只用 4 个方向标签）
  ppo.py              PPO 微调（决策步版）
  eval.py             准确率 + 走迷宫成功率
data/                 NanoJev Maze 子集（见下）
weights/              MiniMind 预训练权重（不入库）
out/                  训练产物（不入库）
```

## 数据

来自 [NanoJev](https://github.com/TianyuCodings/NanoJev) 的公开数据集 `C-Tianyu/NanoJev-Data` 中
`games_v4/data/local_maze_v1/`：train 144 / dev 48 / test 44 / calibration 48 / ood 16 个状态，
每个状态 4 个「这个方向能不能走」的布尔问题。

> 注：NanoJev 项目 README 里写 Maze 全量 1,469 条，指的是包含其他子集的统计；
> 本仓库实际使用 `local_maze_v1`，共 300 个状态 / 1,200 条问题，报告中按此口径引用。

下载（HF 直连不通时用镜像）：

```powershell
$base = 'https://hf-mirror.com/datasets/C-Tianyu/NanoJev-Data/resolve/main'
# games_v4/data/local_maze_v1/{train,dev,test,calibration,ood}.jsonl
```

## 环境

- Python 3.12 / PyTorch 2.5.1+cu121 / transformers 5.6.2 / 单卡 RTX 4060 8GB
- 安装：`pip install -r requirements.txt`（国内可加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`）

## 复现步骤

```powershell
# 1) 下载 MiniMind 26M 权重到 weights/minimind2-small/
#    https://hf-mirror.com/jingyaogong/minimind2-small

# 2) 监督预训练（只训练三个头，骨干冻结）
python decision/sft.py --data_dir data/local_maze_v1 --weights weights/minimind2-small

# 3) 评测：四个方向的准确率 + 走迷宫成功率
python decision/eval.py --ckpt out/decision_sft.pt

# 4) PPO 微调（决策步版）
python decision/ppo.py --ckpt out/decision_sft.pt
```

## 与上游的关系（Apache-2.0）

`minimind/` 目录来自 <https://github.com/jingyaogong/minimind>，遵循 Apache-2.0，保留原始
`LICENSE` 与 `minimind/UPSTREAM_README.md`。本次改动：

1. 在 `model/model_minimind.py`、`trainer/train_ppo.py` 的关键步骤添加注释（本次作业要求）；
2. 新增 `decision/`：三个决策头、迷宫环境、SFT 与 PPO 的训练/评测脚本；
3. 未修改上游权重与数据格式。

## 结果

### SFT（只训练三个头，骨干冻结；240 步，lr=3e-3）

| 划分 | 四方向准确率 | east | north | south | west |
| --- | --- | --- | --- | --- | --- |
| train | 98.6% | 97.9 | 98.6 | 97.9 | 99.3 |
| dev | 82.8% | 85.4 | 79.2 | 83.3 | 83.3 |
| test | **89.8%** | 90.9 | 86.4 | 90.9 | 90.9 |
| ood | 90.6% | 93.8 | 93.8 | 81.3 | 93.8 |

### 走迷宫（test 的 44 个初始状态，3 个随机种子）

| 控制器 | 成功率（seed 0/1/2） | 平均 | 说明 |
| --- | --- | --- | --- |
| random | 6.8% / 13.6% / 9.1% | **9.8%** | 每步随机选方向（下界） |
| greedy | 15.9% / 13.6% / 13.6% | **14.4%** | 只朝终点走 + 10% 探索（基线） |
| + memory（改进一） | 22.7% / 20.5% / 20.5% | **21.2%** | 风险阈值 0.7 + 不重复走已访问格子 |
| + plan（改进二） | 29.5% / 29.5% / 29.5% | **29.5%** | 用已探测的墙做 BFS，撞墙后重规划 |

> 成功率低的原因是迷宫是走廊式结构，局部贪心会卡在死胡同。改进的每一步都在补这个短板：
> 先减少「走回头路」，再利用已经探测到的墙做全局规划。

### PPO 微调（负结果，如实记录）

| 设置 | 成功率（3 seeds 平均） |
| --- | --- |
| SFT + memory | 21.2% |
| PPO + memory | 20.5% |

PPO 微调**没有超过** SFT 基线。原因分析（写进报告）：

1. 监督数据只有 576 个问题、144 个状态，PPO 的 on-policy 样本量远小于此，优势估计噪声大；
2. 奖励极稀疏（只在到终点给 +1，其余是每步 −0.01），40 步的 episode 里信号太弱；
3. 策略是从 safety logits 组合出来的（不是独立的动作头），PPO 只能间接推动方向选择。

这三条本身就是「拓展与分析」要写的内容：**在小数据、稀疏奖励的设置下，改进决策机制比改进优化器更划算。**

### 待补（训练跑完后）

- [ ] 消融：去掉 risk threshold / 去掉 revisit 惩罚 / 无 PPO 的对比（已有三条主曲线）
- [ ] 图表：SFT 曲线、三控制器对比柱状图
- [ ] 随机种子更多组（现在 3 组）
