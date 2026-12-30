# CoEvoPatrol

**面向无人艇多点巡航的决策—控制协同进化框架**

CoEvoPatrol 研究动态海洋环境中的单艇巡航任务。无人水面艇（USV）从基地出发，在时变海流和漂移涡旋中避开岛礁与移动障碍，访问全部巡航点后返航。

## 巡航演示

同一海况下，从左到右依次展示初始策略、仅微调 TD3、微调 TD3 并更新 CapFlow 后的巡航轨迹。更新 CapFlow 后，规划器将首个目标从 4 号点改为 7 号点。

[![三阶段同步巡航动图。点击打开完整视频。](docs/media/CoEvoPatrol-preview.gif)](docs/media/CoEvoPatrol.mp4)

[▶ 观看完整视频（90 秒 · 1080p）](docs/media/CoEvoPatrol.mp4) · [视频导览与复现说明](supplementary/README.md)

## 从二维训练到 VRX 高保真仿真

我们沿用上方演示的地图布局（`200031`），将二维仿真中训练好的策略部署到 Gazebo Garden 的 [VRX 2.3.2](vrx-2.3.2/) WAM-V 双体艇上。策略权重保持冻结，艇载 LiDAR 跟踪漂移障碍，控制器通过 ROS 2 异步下发双桨推力。

[![VRX 巡航节选。WAM-V 跟踪漂移障碍，在 04 号站断点续传，调整最后两站的访问顺序，收齐八站数据后返航。点击观看完整视频。](docs/media/CoEvoPatrol-VRX-preview.gif)](docs/media/CoEvoPatrol-VRX.mp4)

04 号站的数据传到 **78%** 时，无人艇驶出通信圈，回到圈内后重新建链并续传。完成前六站采集后，CapRoute 将最后两站的顺序从 **08 → 07** 调整为 **07 → 08**。本回合航程 **778.2 m**，无人艇收齐 **8 站**数据并返航，Gazebo 未记录到艇体接触。

[▶ 观看完整巡航（2 分 02 秒 · 720p）](docs/media/CoEvoPatrol-VRX.mp4) · [演示场景与复跑命令](supplementary/README.md#vrx-高保真巡航) · [运行说明与验证范围](experiments/vrx/README.md)

## 研究动机与方法

已有研究将时变海流对航时的影响纳入[多航点规划](https://dspace.mit.edu/entities/publication/dae6eae2-11b3-4fc2-b624-8169d9dec338)，也有研究通过[分层强化学习](https://www.sciencedirect.com/science/article/pii/S0029801826010097)协调全局规划与局部控制。我们关注决策与控制在训练中如何相互影响。随着控制策略更新，同一航段的航时、推进消耗和碰撞风险都可能发生变化。反过来，巡航顺序又决定了控制器能从哪些航段中学习。

**CapFlow** 从航段执行数据中学习，为每条候选航段生成**控制能力画像**（Capability Profile），描述可能的航迹、到达状态、执行代价、损耗和风险。**CapRoute** 据此规划访问顺序，并在到达航点后重新规划。**SafeStep** 利用 WAM-V 动力学模型进行短时预测，必要时修正 TD3 的控制动作。

训练时，**CoEvoLoop** 用规划出的航线引导控制策略微调，再用新策略的航段执行数据更新 CapFlow，使下一轮决策反映控制能力的变化。

## 总体架构

[![CoEvoPatrol 总体架构。上层 CapRoute 规划巡航顺序，中层 CapFlow 提供控制能力画像，底层 SafeStep 核验 TD3 动作。两侧箭头表示 CoEvoLoop 的双向训练。](docs/figures/CoEvoPatrol-Contrast.png)](docs/figures/CoEvoPatrol-Contrast.png)

## 命名体系

| 名称 | 定位 | 中文名称 | 英文技术描述 |
| --- | --- | --- | --- |
| [CapFlow](Decision/coevo/models.py) | 能力建模 | 生成式控制能力建模 | Generative Control Capability Modeling via Conditional Flow Matching |
| [CapRoute](Decision/coevo/selector.py) | 高层决策 | 能力感知巡航决策 | Capability-Aware Routing with Arrival-State Propagation |
| [SafeStep](Decision/coevo/safety_shield.py) | 底层控制 | 短时域预测安全修正 | Event-Triggered Model Predictive Action Refinement |
| [CoEvoLoop](experiments/coevo_benchmark/run_coevolution.py) | 训练机制 | 决策—控制协同进化机制 | Capability-Mediated Decision–Control Co-Evolution |

<details>
<summary>子模块与接口的中英文名称</summary>

| 归属 | 英文名称 | 中文名称 |
| --- | --- | --- |
| CapFlow | [Segment Alignment](Decision/coevo/features.py) | 航段对齐特征提取 |
| | Corridor Encoder | 动态走廊编码器 |
| | Joint Generator | 联合执行结果生成器 |
| | Risk Evaluator | 双分支风险评估器 |
| | Risk Aggregator | 尾部风险聚合器 |
| CapFlow → CapRoute | Capability Profile | 控制能力画像 |
| CapRoute | Arrival Propagation | 到达状态传递 |
| | Cost Estimation | 航段代价估计 |
| | [Risk-Aware Routing](Decision/coevo/tour_solver.py) | 风险感知巡航排序 |
| | Closed-Loop Replanning | 到点闭环重规划 |
| SafeStep | Risk Trigger | 局部风险触发 |
| | Action Generation | 候选动作生成 |
| | Predictive Rollout | 短时域动力学推演 |
| | Action Selection | 安全优先动作筛选 |
| CoEvoLoop | Capability Feedback | 控制能力反馈 |
| | Policy Adaptation | 决策引导的策略微调 |
| | Capability Update | 执行反馈驱动的能力更新 |

</details>

### 模块消融实验

在每个训练种子下，**CoEvoPatrol (Ours)** 与 `w/o SafeStep` 共用训练 100 万步后的模型权重。**Ours** 开启 SafeStep，四个消融组均关闭 SafeStep。

#### IID 独立场景（320 例）

[![Table IX. Ablation Study on confirm_v3_600k (IID, n = 320)](docs/figures/tables/table_09_ablation_iid_320.png)](docs/figures/tables/table_09_ablation_iid_320.png)

#### 跨航次连续部署（10 条轨迹 × 8 航次）

[![Table X. Ablation Study on Continual Deployment (10 Tracks × 8 Voyages)](docs/figures/tables/table_10_ablation_continual_dynamic.png)](docs/figures/tables/table_10_ablation_continual_dynamic.png)

## 实验结果

我们在未见独立测试集 `confirm_v3_600k` 上将 **CoEvoPatrol** 与七类外部基线（传统启发式 `GA`、`LKH-3`、`SFF*` 与神经组合优化 `POMO`、`AM`、`NAR4TSP`、`GRL-EF†`）进行对比。全部方法共享同一动态单航段预训练底座，在 3 个微调种子（`0 / 1 / 2`）下报告均值 ± 样本标准差。

- **评估指标**：无碰撞成功率 `CF-SR (%) ↑`、碰撞率 `CR (%) ↓`、平均碰撞损耗 `Dmg ↓`、成功航程 `PL (m) ↓`、路径平滑度 `Sm ↓`、高层单次决策推理耗时 `IT/dec (ms) ↓`（仅计高层决策规划耗时，不含 `SafeStep` 修正与 `GRL-EF†` 仿真重排）。
- **评估场景**：涵盖 6 类 IID 动态场景（共 320 例：`random_dynamic_8` 96 例、`structured_dynamic_8` 30 例、`scale_dynamic_10` 32 例、`scale_dynamic_12` 29 例、`scale_dynamic_15` 34 例、`ood_dynamic_8` 99 例）以及 1 类连续多航次部署场景（`continual_dynamic`，10 条轨迹 × 8 航次）。

### 总表：`confirm_v3_600k`（IID 320 例汇总）

[![Table I. Overall Multi-Scenario Performance on confirm_v3_600k (IID All, n = 320)](docs/figures/tables/table_01_overall_iid_320.png)](docs/figures/tables/table_01_overall_iid_320.png)

<details>
<summary>按具体场景拆分的 7 张三线表（random_dynamic_8 / structured_dynamic_8 / scale_dynamic_10, 12, 15 / ood_dynamic_8 / continual_dynamic）</summary>

#### 1. `random_dynamic_8`（常规动态 8 点巡航，$n = 96$）

[![Table II. Nominal Dynamic Multi-Target Patrol: random_dynamic_8 (n = 96, N = 8)](docs/figures/tables/table_02_random_dynamic_8.png)](docs/figures/tables/table_02_random_dynamic_8.png)

#### 2. `structured_dynamic_8`（结构化冲突场景，$n = 30$；含 `order` 15、`detour` 10、`turn` 5）

[![Table III. Structured Conflict Scenarios: structured_dynamic_8 (n = 30, N = 8)](docs/figures/tables/table_03_structured_dynamic_8.png)](docs/figures/tables/table_03_structured_dynamic_8.png)

#### 3. `scale_dynamic_10`（零样本规模外推 10 点，$n = 32$）

[![Table IV. Zero-Shot Scale Generalization: scale_dynamic_10 (n = 32, N = 10)](docs/figures/tables/table_04_scale_dynamic_10.png)](docs/figures/tables/table_04_scale_dynamic_10.png)

#### 4. `scale_dynamic_12`（零样本规模外推 12 点，$n = 29$）

[![Table V. Zero-Shot Scale Generalization: scale_dynamic_12 (n = 29, N = 12)](docs/figures/tables/table_05_scale_dynamic_12.png)](docs/figures/tables/table_05_scale_dynamic_12.png)

#### 5. `scale_dynamic_15`（零样本规模外推 15 点，$n = 34$）

[![Table VI. Zero-Shot Scale Generalization: scale_dynamic_15 (n = 34, N = 15)](docs/figures/tables/table_06_scale_dynamic_15.png)](docs/figures/tables/table_06_scale_dynamic_15.png)

#### 6. `ood_dynamic_8`（分布外极限扰动与故障，$n = 99$；含 10 类 OOD 工况）

[![Table VII. Out-of-Distribution Stress Suite: ood_dynamic_8 (n = 99, 10 Conditions)](docs/figures/tables/table_07_ood_dynamic_8.png)](docs/figures/tables/table_07_ood_dynamic_8.png)

#### 7. `continual_dynamic`（跨航次连续部署，10 条轨迹 × 8 航次）

[![Table VIII. Continual Multi-Voyage Deployment: continual_dynamic (10 Tracks x 8 Voyages)](docs/figures/tables/table_08_continual_dynamic.png)](docs/figures/tables/table_08_continual_dynamic.png)

</details>
