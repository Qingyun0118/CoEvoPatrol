# 单航段预训练与四决策器独立微调

本目录保存零途径点、20障碍、8涡旋的单航段预训练配置，以及8途径点、20障碍、8涡旋的四组微调配置。各阶段通过已有独立入口手动启动，可分别选择来源模型、预算、种子和运行顺序。

目录名称保持不变，用于兼容30个固定场景和已有评估记录中的路径。本目录没有训练总入口；启动某个实验只运行该实验配置中的种子，不会自动执行预训练、标定或其他决策器微调。

## 独立运行命令

在项目根目录、conda `rlenv` 环境中运行。先按需要训练πₐ：

```bash
python -m experiments.pi1_direct.train \
  -C experiments/decision_pipeline/pretrain.json --device cuda
```

默认使用seed 0，训练100万步。任务为随机起终点open单航段，端点按50%内点→内点、25%基地→内点、25%内点→基地采样，初始艏向随机，初始相对水速、偏航速度和推力为零。来源模型按独立单航段验证集的成功率、无碰撞成功率、成功平均PL选择。

确定需要复用的πₐ检查点后，单独生成标定文件；默认使用100个独立种子30000–30099，不更新策略权重：

```bash
python -m Decision.calibrate \
  --pretrained /实际路径/pi_a/models/best.pt \
  --output Results/decision_calibration/pi_a_20_8.json --device cpu
```

随后按需启动任意微调组；下列命令彼此独立：

```bash
python -m experiments.pi1_finetune.train \
  -C experiments/decision_pipeline/finetune_nearest.json \
  --pretrained /实际路径/pi_a/models/best.pt \
  --calibration Results/decision_calibration/pi_a_20_8.json --device cuda

python -m experiments.pi1_distance_tour.train \
  -C experiments/decision_pipeline/finetune_distance_tour.json \
  --pretrained /实际路径/pi_a/models/best.pt \
  --calibration Results/decision_calibration/pi_a_20_8.json --device cuda

python -m experiments.pi1_heuristic_greedy.train \
  -C experiments/decision_pipeline/finetune_cost_greedy.json \
  --pretrained /实际路径/pi_a/models/best.pt \
  --calibration Results/decision_calibration/pi_a_20_8.json --device cuda

python -m experiments.pi1_heuristic_tour.train \
  -C experiments/decision_pipeline/finetune_cost_tour.json \
  --pretrained /实际路径/pi_a/models/best.pt \
  --calibration Results/decision_calibration/pi_a_20_8.json --device cuda
```

每组配置默认依次运行seed 0、1、2，每个种子新增100万步。需要只运行一个种子或调整预算时，分别修改对应JSON的`seeds`和`training.total_timesteps`。各入口支持`--output-root`、`--device`和`--smoke-test`；正式配置与短程检查产物分开保存。

最近邻和距离巡回的动作决策不使用标定，但本目录配置采用`selection_profile=task_cost`，因此四组命令均传入标定文件，为选模提供相同的真实综合代价尺度。

## 公平比较约定

- 对照实验使用同一个20障碍、8涡旋单航段πₐ检查点与同一标定文件，保留45维`local_goal`编码、动作维度和网络结构的一致性。已有兼容来源与标定可直接复用。
- 四组均只迁移在线Actor并同步目标Actor；Critic、目标Critic、优化器、经验池、更新计数和探索随机源重新建立。前25000步使用迁移Actor加探索噪声收集经验，随后按原TD3规则更新。
- 四组每20000步在共同10个八点验证场景中评估，按成功率、无碰撞成功率、访问比例、成功回合真实综合代价J选模。J的PL/PT/EC/S权重均为0.25，归一化尺度来自同一来源标定。来源SHA256与标定尺度写入检查点，独立加载不依赖外部标定文件。
- `distance_tour`仅优化完整欧氏巡回，最多8个剩余点，精确枚举、包含唯一返航边，到点后重新规划；不使用障碍、海流或转向估计。
- 共同任务保留200m地图、基地`(5,5)`、2m到达半径、2000步时限、20m感知距离和5个障碍观测槽。动力学、奖励、自由经过计访问、碰撞非终止及边界裁剪规则保持原行为。

每次独立微调记录来源成本及新增训练成本；来源已训练100万步、本次微调100万步时，该运行累计成本为200万步。来源应保留在原运行目录，便于读取完整`training_summary.json`。

## 配置、场景与产物

`pretrain.json`、四份`finetune_*.json`及两个`tasks/*.json`独立于旧`experiments/final_task.json`。单航段与八点任务使用不同缓存目录；修改任务参数时同步指定新的`evaluation.suite_root`。

验证种子为10000–10009，随机测试种子为20000–20099。[30个固定机制场景](scenarios/README.md)使用40000–40029，保持原路径与完整布局，只用于独立轨迹评估，不进入训练、标定或选模。

场景生成与核验仍可独立执行；以下命令只核验已保存场景：

```bash
python -m experiments.decision_pipeline.design_scenarios --verify-only
```

CPU短程检查只验证训练入口、初始化与保存恢复，不证明策略已经学会巡航。正式训练及模型评估均由使用者分别启动。
