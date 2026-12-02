# FlowPatrol-RL 项目规范

## 目标与职责

研究复杂海流中的单无人艇多目标巡航，支持起终点分离与返回基地的闭环任务。
当前基线为项目内 PyTorch TD3：默认最近邻规则选择目标，另有可选启发式决策器；唯一学习策略直接输出左右推进器动作。

- `Env/env.py`：动力学、场景、目标状态、奖励、终止和原始指标；不依赖算法。
- `Env/observation.py`：所有方法共用的固定尺度观测编码。
- `Baseline/<方法名>/agent.py`、`networks.py`、`config*.json`：算法与方法配置。
  TD3 当前按场景提供 `config_0waypoints.json` 和 `config_3waypoints.json`。
- `Baseline/common.py`：实际共用的 ReplayBuffer；算法也可使用自己的存储方式。
- 根目录 `runtime.py`：配置、设备、环境和算法构建、检查点重建。
- 根目录 `trainer.py`：统一训练循环、预热、更新调度、TensorBoard、模型保存。
- 根目录 `evaluator.py`：评估回合、指标汇总、结果与轨迹保存、独立评估入口。
- `Visualization/plot_trajectory.py`：读取评估产物离线绘图；`Plot/` 预留研究图表脚本。
- `tests/`：使用 unittest 的快速验证；`Results/`：实验生成物。
- `experiments/`：独立实验配置与入口、共享最终任务、场景缓存和统一比较；复用根训练循环。
- `Decision/`：USV启发式航段代价、几何参考路径、目标选择及冻结策略标定。

依赖方向为 trainer → evaluator/runtime → Env/具体算法；算法 → networks/common。
evaluator 不导入 trainer。新增方法通过一个算法映射接入，不复制训练或评估主循环。
注释和文档字符串使用中文；物理模型来源、已有用户改动及 SI 单位保持清楚。

## 算法接口与经验

统一接口：`Agent(state_dim, action_dim, config, device, seed)`，
`act(state, deterministic=False)`、`observe(transition)`、`update()`、
`save(path, metadata=None)`、`load(path)`。

transition 为字典，包含 state/action/reward/next_state/terminated/truncated。
数据不足时 update 返回空字典；损失为 float 或 detach 后的标量 Tensor。
TD3 自己管理探索噪声和延迟更新，policy_delay 按实际 Critic 更新次数计。
trainer 管理唯一一套预热门槛与更新节拍。确定性评估不写经验池、不消耗探索随机数。
先保存真正的 next_state 再 reset；两种结束标志均结束回合，仅 terminated 屏蔽 bootstrap。

## 目标与观测

环境默认 target_selection=nearest_each_step；TD3 配置使用 nearest_on_reach。
后者锁定最近未访问点直到到达，同距离按原索引选择。经过其他点仍计入 visited。
全部访问后目标转为终点或基地；进展奖励冻结控制步开始时的目标。
obs.target 是下一动作目标的艇体系相对位置；info.target_index=-1 表示最终终点。
get_scene 保存目标选择模式，但不保存回合访问进度。

回合仅在完成任务时 terminated，达到 max_steps 时 truncated；障碍碰撞和越界均不结束回合。
碰撞逐物理子步按真实船体圆检测，每个发生接触的控制步只加一次 collision_penalty（默认 -50），
持续接触跨步持续受罚，不反弹、不重置速度。越界逐子步将中心裁剪到 [船体半径, 地图尺寸-船体半径]，
不改速度、艏向或推力；每个发生裁剪的控制步只加一次 boundary_penalty（默认 -1）。
裁剪后的位置用于航程、轨迹、平滑度和到达判定；碰撞、越界、访问和成功奖惩独立相加。
termination_reason 仅为 success、time_limit 或未结束时的 None。

随机途径点距边界至少为船体半径+visit_radius+waypoint_boundary_clearance，后者默认 5 m、允许零。
该额外净空仅用于随机点；固定途径点、起终点保持原来的船体净空校验，允许靠边设计。
边距导致地图空间不足时明确报错，不缩小净空或减少点数。

`endpoint_sampling` 的 random_leg 仅用于N=0开环：50%内点到内点、25%基地到内点、25%内点到基地；
端点使用布局随机数和现有几何净空，不读取测试轨迹。内点沿用随机途径点边距。
`random_initial_heading` 在reset时随机艏向；显式 `initial_heading` 优先。初始相对水速和推力为零。
get_scene 保存实际初始艏向并关闭端点/艏向随机化，固定快照不重新采样。

旧编码顺序：ego、target、goal、waypoints、visited、current、obstacles、obstacle_mask。
旧编码维度为 15+3*N+6*K，默认 N=4、K=5 时 57 维；单个旧模型的 N/K 固定。
实验通过 create_encoder/encoder_from_metadata 构建和恢复编码。local_goal 在K=5时为45维，
不依赖N，goal与target都指向当前目标，不含路线和visited；route_padded容量3时为57维，
真实N不得超容量，坐标/visited空槽补零，末尾waypoint_mask标识真实槽。不得用伪造已访问点充数。
新profile及版本、容量、掩码语义入检查点；与旧57维模型不因同维度而自动兼容。
绝对位置除地图宽高；目标相对位置除地图对角线；障碍位置/半径除感知距离；
平移速度和海流除 5 m/s，偏航速度除 1 rad/s，推力除 1000 N。
正余弦和掩码保持原值，输出 float32，不裁剪归一化结果。
编码元数据与完整配置一起保存在检查点中，评估不得使用另一套缩放规则。

## 配置、日志与产物

配置分组：algorithm/env/training/evaluation/logging/output，顶层 seeds/device。
env 字段直接对应 USVEnv 构造参数；路径相对项目根目录，禁止硬编码本机绝对路径。
device=auto 优先 CUDA，显式 cuda 不可用时报错。开环和闭环独立训练与汇总。
产物目录：`Results/TD3/<run_id>/<open或closed>/seed_<n>/`。
保存 config.json、evaluation_scenes.json、models/{best,latest}.pt、tensorboard/、evaluations/。
新实验目录为 `Results/TD3/<experiment>/<run_id>/closed/seed_<n>/`，另存training_summary.json。
既有四个实验以task_config引用共同最终任务；这些实验的最终参数以experiments/final_task.json为唯一来源。
decision_pipeline目录保留独立配置，通过自己的tasks定义0/20/8预训练及8/20/8微调，不改写既有最终任务；各阶段分别使用对应实验入口手动启动。
共享场景缓存校验完整任务与种子，变更配置使用新suite_root；smoke使用输出根目录下smoke_scenes。

训练时序统一写 TensorBoard，不生成训练 CSV，不在训练循环中绘制 Matplotlib 图片。
train/*、loss/*、validation/*、test/* 的横轴统一为累计训练控制步，不计评估步。
回合结束记录现有指标，每 100 个训练步记录损失窗口均值；Actor 未更新时不填零损失。
损失先 detach 后聚合，仅记录时转为 CPU；默认 flush_secs=30、max_queue=100。
结束时写完残余窗口并关闭 writer；原始评估 JSON、轨迹和配置是实验数据，独立保存。
evaluate 接收已有 agent 与独立环境，返回 summary/records，不创建训练 writer、不重设全局种子。

## 评估口径

默认随机训练；验证种子 10000–10009，最终测试种子 20000–20099，固定布局快照。
草图预设单独报告；观测维度必须与模型一致。
沿用 success、num_visited、termination_reason、path_length、elapsed_time、energy_proxy、path_smoothness。
info.collision 是回合累计碰撞标志，step_collision 是当步标志，collision_steps 是碰撞控制步数；
out_of_bounds 表示当步是否发生越界裁剪。reset 将这些标志和计数全部清零。
碰撞率仅统计障碍碰撞，定义为发生过碰撞的回合数/全部回合数；成功和碰撞可以同时为真。
评估 JSON 和 TensorBoard 汇总 collision_episodes、collision_rate；逐回合保留全部原始标志与计数。
训练每回合记录 train/collision、train/collision_steps、train/collision_rate，后者按当前训练运行
全部已结束回合累计；周期评估和未结束回合不进入分母。
成功率与平均访问数统计全回合；航程、用时、能耗代理和平滑度单列成功回合均值。
无成功时 JSON 为 null，TensorBoard 跳过这些均值并记录成功数 0。
单位为 m、仿真 s、N·s、rad²；energy_proxy 不是焦耳。
best 依次比较成功率、平均访问数、成功平均航程，完全相同则保留原模型。
新实验best统一使用完整最终任务验证集。pi2课程用当前阶段验证完成率>=0.9（默认9/10）申请晋级，
在训练回合边界执行；总预算耗尽不强制升级。success允许碰撞，不能将其解释为无碰撞成功率。
统一比较同时报告各模型自身成功集及共同成功集的效率、共同集覆盖率与训练来源/累计成本。

## 运行与检查

在项目根目录、conda rlenv 中运行：

```bash
python trainer.py -C Baseline/TD3/config_3waypoints.json --task open --device cuda
python trainer.py -C Baseline/TD3/config_3waypoints.json --task closed --device cuda
python evaluator.py --checkpoint <模型路径>
python trainer.py -C Baseline/TD3/config_3waypoints.json --smoke-test
python -m Visualization.plot_trajectory --episode-dir <评估回合目录>
tensorboard --logdir Results/TD3
python -m unittest discover -s tests -v
```

四实验使用与缓存规则见 [experiments/README.md](experiments/README.md)：

```bash
python -m experiments.pi1_direct.train --device cuda
python -m experiments.pi1_finetune.train --pretrained <pi1_direct的best.pt> --device cuda
python -m experiments.pi1_finetune_actor_critic.train --pretrained <同一个pi1_direct的best.pt> --device cuda
python -m experiments.pi2_curriculum.train --device cuda
```

默认pi1_direct训练100万步；两种微调各只新增100万步，来源100万时各累计200万，不额外预训练；
pi2_curriculum总150万步，N=0开环随机→1/2/3闭环。pi1_finetune的transfer_mode=actor_only，
只迁移新local_goal Actor，Critic重建；pi1_finetune_actor_critic为actor_critic，迁移Actor与双Critic。
迁移后的target同步各自在线网络，不加载来源的滞后target；两组均重建优化器/replay/update计数，
前25k步使用迁移策略加探索噪声收集而不更新，学习率不变。source_checkpoint记录transfer_mode与transferred_components。
两微调使用同来源、同训练seed与同最终缓存作对照；统一比较可仅选两微调，也可同时选四组。
旧固定零点45维模型不自动兼容。新增检查需覆盖端点/艏向复现、跨N编码/掩码、两种网络迁移及target同步、
阶段边界与总预算、缓存一致性和比较口径。

smoke 使用单独标记和缩小预算，正式配置默认每任务每种子 100 万步。
验证需覆盖目标切换/奖励同步、TD3 更新与掩码、模型保存加载、独立评估、TensorBoard 事件读取。
碰撞改动需验证跨步接触与脱离、碰撞后成功/超时、各奖惩叠加、四边及角点裁剪、靠边目标/基地
可达、随机边距和固定坐标保持，以及训练/评估碰撞率的一致性。
短程跑通仅证明实现闭环，不作为策略学会巡航或算法优越性的证据。

## 启发式决策扩展

`pi1_heuristic_greedy`与`pi1_heuristic_tour`各仅Actor迁移并新增100万步；均要求同一来源模型和独立标定，保留控制奖励及45维编码。`Decision.calibrate`默认种子30000–30099，不使用验证/测试样本。决策参数、倍率和尺度冻结并内嵌检查点，独立评估不得依赖仍存在的外部标定文件。

环境仅接收可选目标选择回调；reset清零后首次选择，按原子步到点切换，不额外生成带噪观测。上下文只给全障碍地图和当地流速，不暴露涡旋或远处流场。真实动力学、自由计访问、碰撞非终止、边界裁剪及末条经验标志保持原行为。物理场景缓存不包含决策策略。

新两组选模按成功率、无碰撞成功率、访问比例、成功回合真实归一化综合代价排序；旧组选模规则不变。报告分别保存启发式估计与真实PL/PT/EC/S。完整次序版枚举最多8个剩余点，未来使用虚拟到达状态累计衔接转向与唯一返航边；不将估计最优称为真实全局最优。

## 独立预训练与四决策器微调

`experiments/decision_pipeline/`仅保留独立训练配置、任务和固定场景，不提供自动阶段调度。预训练通过pi1_direct入口指定pretrain.json，标定单独使用Decision.calibrate，四组微调分别使用各自入口及finetune_*.json。预算和种子由各配置独立控制；微调显式传入--pretrained及共享评分所需的--calibration，不自动预训练或标定。公平比较时使用相同来源与标定，来源成本和各次新增成本由独立运行记录。

`distance_tour`是纯欧氏距离巡回，最多8个剩余点，精确枚举、包含唯一返航边、同分按原索引，到点再规划。它不用障碍、海流、转向或标定，不能把它改成A*测地距离，也不伪造四分量估计。旧nearest继续由环境原实现执行。

新配置显式使用evaluation.selection_profile：single_leg按单航段成功率、无碰撞成功率、成功PL选来源；task_cost对四组统一按成功率、无碰撞成功率、访问比例、真实J选模。evaluation.cost_reference保存共享权重/尺度及来源、标定SHA，与动作决策配置分离。未指定profile的旧实验行为保持不变。

三十个固定诊断场景位于decision_pipeline/scenarios，order/turn/detour各10例，种子40000–40029；只用于模型完成后的独立轨迹评估，不进入训练、标定或选模。复合岛只在固定绕行场景允许放松障碍额外净空，物理圆不重叠并保留至少30m膨胀后外绕净宽；随机训练采样规则不变。场景设计仅用几何筛选，不根据任何策略胜负更换病例。

## 全动态海洋基准与外部基线评估约定

- 全动态基准统一采用 `selection_profile="collision_free_success"`（无碰撞成功率 CF-SR 优先），不使用与底层控制器耦合的综合代价 $J$ 或标定尺子，所有评估表直接报告原始多目标物理指标（`SR / CF-SR / CR / TSR / PL / PT / EC / Sm / MinClear / IT`）。
- **GRL-EF（`ext_liu_gat_pomo_rollout`）推理耗时口径**：`planning_seconds`（及报表中的 `IT/ep`、`IT/dec`）**只计算高层决策规划耗时**（三点 Simpson 边矩阵构建 + GAT-POMO 神经网络前向解码与候选提取），**不计入底层控制器仿真重排运行时间**（`rollout_ranker` 执行耗时另行单独记录在 `rollout_seconds` 字段），以确保与 GA、LKH-3、SFF*、POMO、AM、NAR4TSP 等基线公平对比高层决策规划耗时。
- **刚体弹性碰撞、损耗性能衰减与瘫痪机制（`USVEnv` 全局默认开启）**：
  - 外生动态漂移障碍在 `Env/domain_evolution.py` 中与地图边界、静态岛礁及其他漂移障碍按二维刚体弹性碰撞（恢复系数 `obstacle_restitution=0.6`、水动力阻尼弛豫 `obstacle_drag_tau=2.0 s`）解算，保持跨算法 CRN 严格一致且避免沿墙堆积。
  - `USVEnv` 默认开启 `rigid_body_collision=True` 与 `collision_damage_enabled=True`：USV 撞击边界或静/动态障碍时执行位置分离与法向弹性反弹（`collision_restitution=0.6` + 切向轻阻尼与斜碰偏航扰动）；仅与静态/动态障碍物碰撞按法向相对撞击速率累计损耗 $\Delta D = 0.08 + 0.06 v_{\text{imp}}^2$（障碍权重 `1.0`、默认边界权重 `wall_damage_weight=0.0` 即碰边界不产生损耗、同源冷却窗 `1.0 s`）；损耗降低推进器效能 $\eta_{\text{dmg}}=\max(0,1-D)$ 并增大阻尼 $1+0.5D$；当 $D \ge 1.0$ 时推进与制动能力归零并立即以 `termination_reason="paralyzed"` 终止回合（`terminated=True`）。底层 45 维 `local_goal` 观测保持兼容不变，损耗/健康度/瘫痪明细写入 `info` 与 `decision_context`。
- **WAM-V 16 双体艇外形渲染约定**：轨迹静态图与 HTML5 交互式动画统一通过 `Visualization/wamv_geometry.py` 绘制参考仓库同款 WAM-V 16 双体艇（双片体尖艏/中段/尾段 + 双横梁与底座 + 中央载荷平台 + 双尾推），并随损耗/瘫痪状态着色与展示健康度。
