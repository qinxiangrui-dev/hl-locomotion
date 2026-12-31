# HL Locomotion · Ant-v5

用 Python、Gymnasium 和 MuJoCo 探索四足机器人的启发式步态。策略根据公开观测和局内步号控制 8 个关节，以平均累计奖励为优化目标。

![Ant-v5 第 3 轮对角小跑，来自种子 3000 的仿真录像](docs/trot.gif)

## 实验结果

每个策略评测 5 局，每局最多 1,000 步。下表使用相同的种子 0–4，分数为 5 局累计奖励的算术平均值。

| 策略 | 平均累计奖励 |
| --- | ---: |
| 全零动作 `zero` | 994.09 |
| 正弦动作 `sine` | 822.76 |
| 第 1 轮 · 对角小跑与偏航修正 | 2,114.47 |
| 第 2 轮 · 按步频调整驱动幅度 | 2,552.73 |
| 第 3 轮 · 优化支撑和回摆 `r3` | 2,946.37 |
| 第 4 轮 · 预测制动与后髋相位延迟 `r4` | 3,029.73 |
| 第 5 轮 · 对角腿速度反馈与后髋虚拟弹簧 `r5` | 3,112.38 |
| 第 6 轮 · 前后腿独立时序和转向反馈 `r6` | 3,166.72 |
| 第 7 轮 · 髋关节分段加减速与踝关节谐波 `r7` | 3,174.03 |
| 第 8 轮 · 高度相关阻尼和躯干姿态反馈 `r8` / `best` | **3,287.41** |

第 5–8 轮在同一批 15 个新种子上比较，第 8 轮以 **3,301.86** 分胜出。冻结选择后，最终留出组的 5 局平均奖励从第 5 轮的 3,112.22 提高到 3,327.10。[第 6–8 轮实验](docs/refinement/README.md) · [第 5 轮实验](docs/round5.md) · [第 4 轮实验](docs/round4.md) · [前三轮实验](docs/experiments.md) · [基线报告](docs/baseline.json)

## 快速开始

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在项目根目录执行以下命令。uv 根据 `.python-version` 选择 Python 3.12，并按 `uv.lock` 安装依赖。

```sh
uv sync --locked
uv run --locked refine.py official
uv run --locked ant_demo.py --action best --steps 1000 --seed 0
```

`refine.py official` 从 [refined.json](policies/refined.json) 加载胜出策略，重新执行 5 局正式评测并打印逐局成绩和均分。

`ant_demo.py` 运行单局演示。`--action best` 加载[第 8 轮策略](policies/coordinated.py)，也可按轮次指定历史策略。终端显示 105 维观测的前 8 项、动作空间、采样步的动作与奖励、躯干 X 坐标，以及最终累计奖励和结束标志。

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
| `--action` | `sine` | 选择 `zero`、`sine`、`r3` 至 `r8` 或 `best` |
| `--steps` | `200` | 最多执行的步数，遇到环境终止或截断时提前结束 |
| `--seed` | `0` | 环境初始化种子，取非负整数 |
| `--video-dir` | 省略 | 指定输出目录并启用 MP4 录制 |

## 代码导航

- [policies/](policies/) 定义策略接口、基线、步态控制器和最佳参数。
- [ant_demo.py](ant_demo.py) 运行单局仿真并支持视频录制。
- [ant_eval.py](ant_eval.py) 实现共用的逐局评测和基线统计。
- [heuristic_search.py](heuristic_search.py) 生成候选步态，运行三轮搜索、独立验证与留出测试。
- [round4.py](round4.py) 复现第 4 轮控制结构对照和配对评测。
- [round5.py](round5.py) 复现第 5 轮策略、13 个开发候选和与第 4 轮的配对评测。
- [refine.py](refine.py) 复现第 6–8 轮各批次搜索、跨轮比较和最终正式评测。

观测字段和奖励定义见 [Gymnasium Ant 文档](https://gymnasium.farama.org/environments/mujoco/ant/)。
