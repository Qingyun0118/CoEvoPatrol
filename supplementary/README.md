# CoEvoPatrol 补充视频

[播放 90 秒英文视频](../docs/media/CoEvoPatrol.mp4) · [查看三阶段对比图](../docs/media/CoEvoPatrol.jpg)

本片展示一次完整协同进化训练前后的同场仿真。选取 `random_dynamic_8` 的种子 `200031`，因为它能同时呈现控制策略变化和首个目标点变化。单个案例仅用于解释机制，不能据此推断平均性能。

## 视频导览

| 片中时刻 | 观察重点 |
| --- | --- |
| 00:05 | 动态架构图与初始规划。蓝线为预测航迹的逐点均值，虚线连接计划访问的航点。 |
| 00:15 | 固定初始 CapFlow，比较两个 TD3 策略。同样驶向 4 号点，微调后的艇在仿真第 22.05 秒进入 5 号点的到达圈。 |
| 00:27 | 固定微调后的 TD3 和出发状态。更新 CapFlow 后，CapRoute 的首选由 4 号点变为 7 号点。表中给出指定首点后含返航段的最优巡回代价，单位为无量纲评分。 |
| 00:40 | 中间组返航阶段的第 216 秒。SafeStep 比较 13 个动作，标称和选中动作在 2 秒内的预测最小障碍净空分别为 0.09 m 和 1.59 m。每次只执行首个 0.5 秒的控制动作。 |
| 00:51 | 三组以 10 倍速共用仿真时钟，返航完成后固定该组艇位和指标。艇形图标在全图中放大显示。 |
| 01:22 | 三组结果定格。Effort 为推进器推力时间积分，Min. obstacle gap 只统计障碍物净空，Wall contacts 单独记录边界接触。 |

## 三组配对

| 画面 | TD3 | CapFlow | 航时（s） | 航程（m） | 最小障碍净空（m） | 触壁计数 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Initial | 单航段预训练 | 初始 | 293.20 | 759.89 | 1.25 | 0 |
| Policy updated | 全巡航微调 | 初始 | 242.65 | 668.64 | 1.53 | 5 |
| Co-evolved | 全巡航微调 | 更新后 | 235.90 | 674.40 | 3.20 | 1 |

初始和更新后的检查点来自 `Results/coevo_experiments/fair_v2/evals/` 下的 `CoEvoB_r0_cl` 和 `CoEvoB_ft_uniform_r1_cl` 清单。更新轮次为 `coevolution_fulltask_uniform/round_1`。中间组交叉配对两个检查点，便于分别观察策略更新和能力模型更新。

三组均在 CPU 上确定性重放，使用相同的 SafeStep（预测 4 步、候选保持 1 步），关闭墙钟超时和在线校准。模型参数在单次航行中固定。片中数值来自这次重放，与原评估清单的配置和结果分开使用。

## 本地复现

在项目根目录运行，需要 `rlenv`、上述实验存档及场景文件。渲染还需要系统 Cairo、Times New Roman 字体和 Python 包 `cairocffi`、`Pillow`、`imageio-ffmpeg`。默认输出路径为 `docs/media/`。

```bash
conda activate rlenv
python -m supplementary.replay --output /tmp/coevo-replay.json
python -m supplementary.render --input /tmp/coevo-replay.json --jobs 5
```

[重放脚本](replay.py)校验场景和模型文件的 SHA-256、初始决策一致性、巡回代价和公共时刻的外生环境。[渲染脚本](render.py)的英文字幕、取景和镜头时刻针对本案例编排。
