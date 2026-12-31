# HL Locomotion · Ant-v5

用 Python、Gymnasium 和 MuJoCo 探索四足机器人的启发式步态。策略根据公开观测和局内步号控制 8 个关节，用三轮参数搜索优化平均累计奖励。

![Ant-v5 使用最佳策略对角小跑，来自种子 3000 的仿真录像](docs/trot.gif)

## 实验结果

每个策略评测 5 局，每局最多 1,000 步。下表使用相同的种子 0–4，分数为 5 局累计奖励的算术平均值。

| 策略 | 平均累计奖励 |
| --- | ---: |
| 全零动作 `zero` | 994.09 |
| 正弦动作 `sine` | 822.76 |
| 第 1 轮 · 对角小跑与偏航修正 | 2,114.47 |
| 第 2 轮 · 按步频调整驱动幅度 | 2,552.73 |
| 第 3 轮 · 优化支撑和回摆 `best` | **2,946.37** |

用独立验证组选择最佳策略后，冻结参数，在留出种子 2000–2004 上取得 **2,916.58** 的平均累计奖励。[实验方法与复现](docs/experiments.md) · [基线报告](docs/baseline.json) · [搜索汇总](docs/heuristic.json)

## 快速开始

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在项目根目录执行以下命令。uv 根据 `.python-version` 选择 Python 3.12，并按 `uv.lock` 安装依赖。

```sh
uv sync --locked
uv run --locked ant_demo.py --action best --steps 1000 --seed 0
```

脚本从 [policies/best_gait.json](policies/best_gait.json) 加载最佳参数。终端显示 105 维观测的前 8 项、动作空间、采样步的动作与奖励、躯干 X 坐标，以及最终累计奖励和结束标志。

### 评测基线

```sh
uv run --locked ant_eval.py
```

评测 `zero` 和 `sine`，将逐局分数、环境步数和配置写入 `results/baseline.json`。使用 `--output` 指定其他报告路径。

### 录制仿真视频

```sh
uv run --locked --extra video ant_demo.py --action best --steps 1000 --seed 3000 --video-dir videos/best
```

录制需要可用的 OpenGL 上下文。最佳策略使用跟踪相机，输出为 `videos/best/ant-v5-episode-0.mp4`。重复使用同一目录会覆盖同名视频。

### 单局参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--action` | `sine` | 选择 `zero`、`sine` 或 `best` |
| `--steps` | `200` | 最多执行的步数，遇到环境终止或截断时提前结束 |
| `--seed` | `0` | 环境初始化种子，取非负整数 |
| `--video-dir` | 省略 | 指定输出目录并启用 MP4 录制 |

## 代码导航

- [policies/](policies/) 定义策略接口、基线、步态控制器和最佳参数。
- [ant_demo.py](ant_demo.py) 运行单局仿真并支持视频录制。
- [ant_eval.py](ant_eval.py) 实现共用的逐局评测和基线统计。
- [heuristic_search.py](heuristic_search.py) 生成候选步态，运行三轮搜索、独立验证与留出测试。

观测字段和奖励定义见 [Gymnasium Ant 文档](https://gymnasium.farama.org/environments/mujoco/ant/)。
