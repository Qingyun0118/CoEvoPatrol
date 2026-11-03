# FlowPatrol-RL 项目规范

## 目标与职责

研究复杂海流中的单无人艇多目标巡航，支持起终点分离与返回基地的闭环任务。
当前基线为项目内 PyTorch TD3：固定最近邻规则选择目标，唯一学习策略直接输出左右推进器动作。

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

编码顺序：ego、target、goal、waypoints、visited、current、obstacles、obstacle_mask。
维度为 15+3*N+6*K，默认 N=4、K=5 时 57 维；单个模型的 N/K 固定。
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

smoke 使用单独标记和缩小预算，正式配置默认每任务每种子 100 万步。
验证需覆盖目标切换/奖励同步、TD3 更新与掩码、模型保存加载、独立评估、TensorBoard 事件读取。
碰撞改动需验证跨步接触与脱离、碰撞后成功/超时、各奖惩叠加、四边及角点裁剪、靠边目标/基地
可达、随机边距和固定坐标保持，以及训练/评估碰撞率的一致性。
短程跑通仅证明实现闭环，不作为策略学会巡航或算法优越性的证据。
