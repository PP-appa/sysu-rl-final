# MiniMind 在 NanoJev Maze 中的决策实验

强化学习与博弈论 · B2 · Maze。冻结 MiniMind2-small，学习四方向决策、任务成功概率与动作风险。比较监督模仿、PPO、局部地图规划，以及由第二个 PPO 决定何时调用规划器。

**复核入口**　[65 组对照索引](results/v4/INDEX.md) · [方法与控制变量](docs/PROTOCOL.md) · [按种子结果](results/v4/by_seed.csv) · [全部配对差值](results/v4/review.csv) · [下载交互复核台](https://raw.githubusercontent.com/PP-appa/sysu-rl-final/main/results/v4/review.html)

把 `results/v4/review.html` 保存到本地并用浏览器打开。搜索 E01、E02、E23、E41、E45 或 E61，可以并排检查同一地图、同一种子下的动作轨迹，拖动步数条定位第一次分歧。GitHub 文件页只显示源码。

## 结果怎么读

主协议为公开 test 的 44 个起点、每局 120 步。下表是五个训练种子均值，固定规则仅运行一次。SPL 综合成功与路径效率，越高越好。全图最短路在预算内可达 38 张。除上界外，执行只使用局部观测、目标与历史。

| 设置 | 结果键 | 成功率 | SPL | 每局 BFS 调用 |
|---|---|---:|---:|---:|
| 单状态监督模仿 | `bc` | 23.2% | 0.225 | 0 |
| 同一初始化追加 PPO | `base` | 64.5% | 0.560 | 0 |
| 按方向位置读取特征，监督模仿 | `local_bc` | 22.3% | 0.223 | 0 |
| 同样的方向读出，追加 PPO | `local_base` | 75.5% | 0.671 | 0 |
| 专家轨迹监督记忆 | `path_bc` | 64.5% | 0.574 | 0 |
| 轨迹监督再做 PPO | `path_ppo` | 64.1% | 0.554 | 0 |
| DAgger 在线模仿 | `dagger` | 46.8% | 0.416 | 0 |
| DAgger 追加 PPO | `dagger_ppo` | 64.5% | 0.576 | 0 |
| 单独用可见墙与地图规划 | `map` | 84.1% | 0.728 | 46.4 |
| 普通 PPO 加反馈和每步规划 | `full` | 84.5% | 0.744 | 44.8 |
| 轨迹监督加反馈，不规划 | `never` | 78.2% | 0.665 | 0 |
| 同一底层策略，PPO 按需规划 | `cost2` | 85.0% | 0.752 | 18.8 |
| 同一底层策略，每步规划 | `always` | 85.9% | 0.764 | 43.8 |
| 全图 BFS 上界 | `oracle` | 86.4% | 0.864 | — |

数据见 [summary.csv](results/v4/summary.csv)。表中多种设置同时改变了若干因素，只能用[配对索引](results/v4/INDEX.md)指定的组别做单因素解释。

- **PPO 的作用有条件。** E01 的纯策略增益为 41.4 个百分点。E02 加强监督基线后，增益为 −0.5 个百分点。E61 在 DAgger 后增加 PPO，成功率提升 17.7 个百分点。E64 固定每步规划后两组均为 85.9%。
- **位置读出很重要。** E23 在相同读出下提升 53.2 个百分点。但 E19 中固定随机骨干也取得相同的平均成功率，无法把这项成绩归功于语言预训练。
- **调度有成本。** E42 中平均少调用 25 次 BFS，成功率下降 0.9 个百分点。E45 相对按开发集匹配调用概率的随机对照高 1.4 个百分点，95% 配对区间包含零。计时显示网络开销可抵消节约的搜索量。
- **泛化仍有限。** [50×50 OOD](results/v4/by_size.csv) 上按需规划 50.0%，每步规划 61.3%。另有 [320 张生成地图](results/v4/fresh_by_size.csv) 的冻结模型压力测试，独立于官方划分。

![学习曲线和测试成功率](results/v4/policy.png)
![配对差值和调用次数](results/v4/effects.png)

## 快速运行

在仓库根目录使用 Python 3.12。实测环境为 Python 3.12.4、PyTorch 2.5.1+cu121、RTX 4060 Laptop。CPU 可执行，浮点结果与耗时可能变化。以下命令建议在新克隆中运行，重跑会重建同名 v4 输出。

```bash
python -m pip install -r requirements.txt
python -m decision.inputs4
python -m decision.predict4 --split test --index 0
python -m unittest discover -s tests -v
python -m decision.check4
```

若 Hugging Face 直连受限，下载命令换为 `python -m decision.inputs4 --endpoint https://hf-mirror.com`。仅补齐缺少的输入，逐个核对 [SHA-256](docs/inputs-v4.json)。演示使用仓库内 seed 0 的小型决策头，另需公开 MiniMind 权重。无需下载其他任务。

完整训练和出表使用以下命令。建议先保留现有结果以便比较。计时单独执行，避免并发训练影响测量。

```bash
python -m decision.reproduce4 --jobs 3
python -m decision.time4
```

只重建交互页面可执行 `python -m decision.audit4`。逐步核对代码、指标和数据来源见 [PROTOCOL](docs/PROTOCOL.md)。

## 来源与版本

- [MiniMind](https://github.com/jingyaogong/minimind) 与 [MiniMind2-small 权重](https://huggingface.co/jingyaogong/minimind2-small)。上游摘录保留于 `minimind/`，见 [LICENSE](LICENSE) 和 [上游说明](minimind/UPSTREAM_README.md)。
- [NanoJev](https://github.com/TianyuCodings/NanoJev) 和 [NanoJev-Data](https://huggingface.co/datasets/C-Tianyu/NanoJev-Data/tree/main/games_v4/data/local_maze_v1)。公开标签是四个方向的通行性，最短路和模拟目标由本项目另算。
- 本版为 AI 辅助的实验代码与可复核运行记录。用户选定 B2、Maze 与三输出语义。v4 开发、训练、测试和汇总有 AI 参与。课程报告与提交不在此仓库中。
- [旧版本 0602094](https://github.com/PP-appa/sysu-rl-final/tree/06020947c78a0f923ada788f7a30d1e445dda5e2) 的 `results/final/` 与旧脚本保留作历史记录。旧 51.5% 汇总引用不同训练阶段的权重，不作为当前统一协议的基线。当前入口一律使用 `*4.py` 和 `results/v4/`。
