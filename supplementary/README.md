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

## VRX 高保真巡航

[观看完整巡航](../docs/media/CoEvoPatrol-VRX.mp4) · [首页动图](../docs/media/CoEvoPatrol-VRX-preview.gif) · [场景配置](vrx/scene_200031.json) · [海况配置](vrx/sea_200031.json)

动图与视频均来自同一次 VRX 闭环仿真。动图选取其中 9 个片段，放大了测速、通信进度和访问顺序。完整视频按仿真时间先后变速回放，虚拟机位根据记录的六自由度位姿重建。

| 完整视频位置 | 观察重点 |
| --- | --- |
| 00:26 | 青色点为艇载 LiDAR 回波。跟踪器用连续观测估计漂移障碍的对地速度。 |
| 00:33 | 在 04 号站离圈后，已接收的 6.2 秒数据得到保留。重入通信圈并重新建链后，艇继续接收余下的 1.8 秒数据。 |
| 01:16 | 完成第六站采集后，CapRoute 改为先去 07 号站，再去 08 号站。 |
| 01:45 | 艇艏视角同时显示两处障碍的速度估计，随后切到俯视镜头展示返航路线。 |
| 01:56 | 本回合在 300.95 秒仿真时间内收齐 8 站数据并返回基站，共续传 3 次。Gazebo 艇体接触采样窗为 0。 |

### 场景和模型

两个演示沿用 `random_dynamic_8` 地图种子 `200031` 的 8 个航点、20 个障碍物的初始布局、8 个涡旋和背景流。VRX 增加了风浪和实体站，艇从基站沿初始艏向前移 6 m 处出发。二维任务进入 3 m 到达圈即记访问。VRX 要求在 12 m 通信范围内建链 0.5 s、累计传输 8 s，允许断点续传。通信按距离和时长模拟。保护区随半径改变，障碍物的后续漂移轨迹也可能改变。

二维视频最终组使用 `coevolution_fulltask_uniform/round_1` 的 TD3 与更新后的 CapFlow。VRX 使用 Phase 3B 清单中训练种子 `1` 的 TD3 和冻结的 `cfm_step0`，CapFlow 采样种子为 `0`。障碍物信息来自仿真激光雷达，艇体位姿、速度和局部海流使用仿真真值。本片展示一个成功案例。同一 VRX 场景中，训练种子 `0` 和 `2` 各试跑一次，均在东侧越界中止。

### 复跑 VRX 场景

按照 [VRX 运行说明](../experiments/vrx/README.md) 准备 Garden、ROS 2 和模型存档，在仓库根目录的 `rlenv` 执行以下命令。项目未随仓库分发训练检查点。可用 `--td3` 和 `--capflow` 一起指定兼容的本地文件。

```bash
python -m experiments.vrx.run \
  --scene supplementary/vrx/scene_200031.json \
  --sea supplementary/vrx/sea_200031.json \
  --seed 1 --ros2 --speed 4 --shield-timeout-ms 0
```

命令会在 `Results/vrx/` 下新建回合目录。异步调度可能改变轨迹和任务结果。可在 `vrx_result.json` 中查看逐站通信记录、返航结果和接触统计。校徽涂装与视频字幕仅用于回放。省略场景和传感器选项时，默认入口运行[静水真值示例](../experiments/vrx/patrol.json)。
