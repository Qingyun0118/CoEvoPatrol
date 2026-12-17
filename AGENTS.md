# CoEvoPatrol 项目规范

## 目标与职责

研究全动态海洋环境（全向随机时变背景流、漂移 Rankine 涡旋、50% 静态岛礁 + 50% 刚体漂移障碍）下的单无人艇多目标巡航，支持起终点分离（单航段预训练）与返回基地（多目标闭环巡航）任务。当前底层控制器为项目内 PyTorch TD3，支持 CUDA 安全的多进程异步并行采样（`--num-envs`）与外部七大基线高层决策器公平对比。

- `Env/env.py`：WAM-V 三自由度动力学、刚体弹性碰撞、障碍损耗衰减与瘫痪机制、场景快照与原始指标；不依赖算法。
- `Env/domain_evolution.py`：外生全动态海洋演化（背景流、漂移涡旋、刚体漂移障碍弹性碰撞与水动力阻尼弛豫），保证跨算法 CRN 严格一致。
- `Env/observation.py`：固定尺度观测编码（全动态基准统一采用 45 维 `local_goal`）。
- `Env/rewards.py`：训练期学习奖励整形（首撞 `-50` / 持续粘连 `-5`、障碍损耗增量 `-30·ΔD`、可选 ECS 能耗/平滑整形），不改变环境原生奖励与评估指标。
- `Env/vec_env.py`：CUDA 安全（`spawn`）多进程向量化环境 `ParallelVecEnv`，支持 CPU 物理步进与 GPU 梯度更新异步重叠。
- `Baseline/TD3/`（`agent.py`、`networks.py`、`config_*.json`）与 `Baseline/common.py`：项目内 TD3 底层控制器与经验回放池。
- `Decision/`：高层目标决策器统一工厂（`__init__.py`）、带船体净空的 A* 几何参考路径（`geometry.py`）与 Liu TVT 七大外部对比基线（`external/`：`GA`、`LKH-3`、`SFF*`、`POMO`、`AM`、`NAR4TSP`、`GRL-EF†`）。
- 根目录 `runtime.py`、`trainer.py`、`evaluator.py`：统一配置/环境/算法构建、训练主循环、评估与轨迹保存。
- `experiments/dynamic_benchmark/`：全动态五套件（`tasks.py`、`suites.py`、`seed_registry.py`、`run_baselines.py`、`configs/`）；共享工具 `experiments/{configuration.py, eval_fingerprint.py, scenes.py, scoring.py}`。
- `Visualization/`：WAM-V 16 双体艇几何渲染（`wamv_geometry.py`）、离线轨迹绘图（`plot_trajectory.py`）、动态演化预览（`plot_dynamic_scene_evolution.py`）与交互式 HTML5 诊断动画（`render_baseline_diagnostics_html.py`）。
- `tests/`：使用 `unittest` 的核心回归测试；`Results/`：当前 `dynamic_v2` 场景套件与 `dynamic_v2_nowall_baselines` 产物。

依赖方向为 `trainer` → `evaluator` / `runtime` → `Env` / `Baseline` / `Decision`；`evaluator` 不导入 `trainer`。新增方法通过统一接口接入，不复制训练或评估主循环。注释和文档字符串使用中文，物理模型与 SI 单位保持清楚。

## 算法接口与经验

统一接口：`Agent(state_dim, action_dim, config, device, seed)`，`act(state, deterministic=False)`、`act_batch(states, deterministic=False)`、`observe(transition)`、`update()`、`save(path, metadata=None)`、`load(path)`。

transition 为字典，包含 `state`/`action`/`reward`/`next_state`/`terminated`/`truncated`。数据不足时 `update` 返回空字典；损失为 float 或 detach 后的标量 Tensor。TD3 内部管理探索噪声与延迟更新，使用融合 `torch._foreach_lerp_` 执行目标网络软更新。确定性评估不写经验池、不消耗探索随机数。先保存真实 `next_state` 再 reset；仅 `terminated` 屏蔽 bootstrap。

## 物理环境、刚体碰撞与观测约定

- **物理版本**：`ENV_PHYSICS_VERSION = "rigid_damage_v2"`，到达半径默认 `visit_radius = 3.0 m`。
- **外生动态漂移障碍（`Env/domain_evolution.py`）**：与地图边界、静态岛礁及其他漂移障碍按二维刚体弹性碰撞（恢复系数 `obstacle_restitution=0.6`、水动力阻尼弛豫 `obstacle_drag_tau=2.0 s`）解算，保持跨算法 CRN 严格一致且避免沿墙堆积。
- **刚体弹性碰撞、损耗性能衰减与瘫痪机制（`USVEnv` 全局默认开启）**：
  - 默认 `rigid_body_collision=True`、`collision_damage_enabled=True`：USV 撞击边界或静/动态障碍时执行位置分离与法向弹性反弹（`collision_restitution=0.6` + 切向轻阻尼 `0.15` 与斜碰偏航扰动 `0.25`）。
  - 仅与静态/动态障碍物碰撞按法向相对撞击速率累计损耗 $\Delta D = 0.08 + 0.06 v_{\text{imp}}^2$（障碍权重 `1.0`、默认边界权重 `wall_damage_weight=0.0` 即碰边界产生 `-1` 惩罚与弹性反弹但不产生损耗、同源冷却窗 `1.0 s`）。
  - 损耗降低推进器效能 $\eta_{\text{dmg}}=\max(0,1-D)$ 并增大阻尼 $1+0.5D$；当 $D \ge 1.0$ 时推进与制动能力归零并立即以 `termination_reason="paralyzed"` 终止回合（`terminated=True`，瘫痪惩罚 `-100.0`），瘫痪子步仍准确计入 `energy_proxy`。
  - 底层 45 维 `local_goal` 观测保持兼容不变，损耗/健康度/瘫痪明细写入 `info` 与 `decision_context`。
- **目标切换与边界净空**：默认 `nearest_on_reach`（或外部 `target_selector`）；到达其他点仍计入 `visited`。随机途径点距边界至少 `船体半径 + visit_radius + waypoint_boundary_clearance`（默认 `5 m`）。`termination_reason` 仅为 `success`、`paralyzed`、`time_limit` 或未结束时的 `None`。
- **观测编码**：`local_goal` 在 `K=5` 时为 45 维，与途径点数量 `N` 无关，绝对位置除地图宽高、目标相对位置除对角线、障碍位置/半径除感知距离、平动速度与海流除 `5 m/s`、偏航速度除 `1 rad/s`、推力除 `1000 N`，输出 `float32`。编码元数据与完整配置随检查点保存。

## 全动态海洋基准与外部基线评估约定

- **默认路径与预训练配置**：
  - 共享全动态五套件目录：`Results/shared_scenes/dynamic_v2/`（`schema_version=3`，绑定完整任务与种子校验）。
  - 默认基准输出根目录：`Results/dynamic_v2_nowall_baselines/`。
  - Stage 1 单航段预训练固定采用已验证最佳配置 `scheme_b_damage`（全动态刚体物理、`max_steps=600`、首撞 `-50` / 持续粘连 `-5` / 障碍损耗增量 `-30·ΔD`）；Stage 3 微调采用 `legacy_plus_ecs` 叠加 `sustained_collision_penalty=-5.0` 与 `damage_coefficient=30.0`。
  - 启用 `--num-envs 8` 时自动使用 `ParallelVecEnv`、`batch_size=512`、`train_freq=8`、`gradient_steps=4` 与 CPU/GPU 异步重叠加速。
- **选模与评估口径**：统一采用 `selection_profile="collision_free_success"`（无碰撞成功率 CF-SR 优先），不使用与底层控制器耦合的综合代价 $J$ 或标定尺子；直接报告原始多目标物理指标（`SR / CF-SR / CR / PAR / Dmg / TSR / PL / PT / EC / Sm / MinClear / IT`），单位为 `m`、`s`、`N·s`、`rad²`。
- **GRL-EF† 推理耗时口径**：`planning_seconds`（及报表中的 `IT/ep`、`IT/dec`）**只计算高层决策规划耗时**（三点 Simpson 边矩阵构建 + GAT-POMO 神经网络前向解码与候选提取），**不计入底层控制器仿真重排运行时间**（另行记录在 `rollout_seconds`）。
- **指纹与续跑保护**：评估指纹与训练指纹均绑定 `ENV_PHYSICS_VERSION`、套件 SHA256、上游检查点 SHA256 与并行/批大小配置；指纹失配时严禁自动删除已完成的训练目录（除非显式传入 `--overwrite-completed`）。
- **WAM-V 16 外形与途径点渲染约定**：静态图与 HTML5 动画统一通过 `Visualization/wamv_geometry.py` 绘制 WAM-V 16 双体艇并随损耗/瘫痪状态着色；途径点/终点中心为绿色小五角星、到达半径以绿色虚线圆（`r=3.0 m`）标注。

## 运行与检查

在项目根目录、conda `rlenv` 中运行：

```bash
# 全动态预训练（Stage 1，8 进程 CUDA 加速）
python -m experiments.dynamic_benchmark.run_baselines --pretrain-only --device cuda --num-envs 8

# 仅运行 Stage 2 外部神经高层模型训练
python -m experiments.dynamic_benchmark.run_baselines --external-only --pretrained <best.pt> --device cuda

# 复用底座运行全部 7 外部基线微调与五套件全量评估
python -m experiments.dynamic_benchmark.run_baselines --pretrained <best.pt> --device cuda --num-envs 8

# 独立评估、离线轨迹绘图与核心单元测试
python evaluator.py --checkpoint <模型路径>
python -m Visualization.plot_trajectory --episode-dir <评估回合目录>
python -m unittest discover -s tests -v
```
