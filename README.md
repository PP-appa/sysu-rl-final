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

主协议：**test 44 个迷宫、120 步预算**（oracle 在 120 步内能解 38/44，上界 86.4%）。

| 控制器 | 成功率 | 8x8 | 16x16 | 32x32 |
| --- | --- | --- | --- | --- |
| Random | 13.6% | 41.7% | 6.2% | 0.0% |
| Greedy（规则基线） | 31.8% | 66.7% | 18.8% | 18.8% |
| Choice argmax（纯模型策略） | 2.3% | 8.3% | 0.0% | 0.0% |
| Planner 解码（无 DAgger） | 38.6% | 83.3% | 37.5% | 6.2% |
| **Planner + DAgger（本方案，3 seeds）** | **51.5% ± 2.1** | 83.3% | 62.5% | 12.5% |
| Oracle（真实墙 BFS） | 86.4% | 100% | 100% | 62.5% |

模型输出指标（test）：

| 输出 | 指标 | 值 |
| --- | --- | --- |
| Choice | 与 BFS 老师 top-1 | 36.4%（test）/ 62.5%（dev，DAgger 后） |
| Noul | Brier / ECE / AUC | 0.100 / 0.101 / 0.890 |
| Score | Brier / ECE / AUC | 0.842 / 0.904 / **0.266** |
| 合法性（辅助头） | accuracy | 94.9% |

泛化：dev 45.8%（48 个迷宫）、ood 18.8%（16 个 50×50 迷宫）。

图表：`results/final/fig_success.png`、`results/final/fig_by_size.png`。

> 关键发现：纯 Choice 策略（2.3%）会被局部视野困住，必须由解码层补长程信息；
> DAgger 把 planner 从 38.6% 提到 50.0%；Score 的三种标签定义均未学到可用信号（AUC 0.266 < 0.5）。
