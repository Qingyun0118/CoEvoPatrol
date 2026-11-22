# 四种导航训练实验

阶段 B 新训练使用轨迹格式 v2：等时间采样、相对水流速度、瞬时阶跃保持推力，以及包含真实 EC（N·s）的五维航段标量。采集清单、自编码器与扩散模型会保存并检查格式和 A* 特征定义；更换数据时需重新采集，不能仅修改旧清单的版本号。旧四维标量检查点仍可读取和生成轨迹；旧等弧长轨迹缺少逐点时间，物理代价评估会明确报错，不按等时间轨迹解释。

独立评估在覆盖回合数据前撤销 `eval_fingerprint.json`，完整评估结束后才重新写入。中断后再次使用 `--resume` 会重跑未完成的该组评估，避免复用旧汇总与新轨迹的混合结果。

在项目根目录、conda `rlenv` 中运行。四个入口共用 `trainer.py`，原有 `trainer.py`、`evaluator.py` 入口保留。

| 实验 | 默认新增训练步数 | 训练与最终推理 |
|---|---:|---|
| `pi1_direct` | 1,000,000 | 随机单航段训练；完整任务中按活动目标直接复用，不微调 |
| `pi1_finetune` | 1,000,000 | 载入已有 `pi1_direct` 的 Actor，在完整任务上微调；不额外训练一个预训练模型 |
| `pi1_finetune_actor_critic` | 1,000,000 | 载入同一 `pi1_direct` 的 Actor和双Critic，在完整任务上微调；不额外预训练 |
| `pi2_curriculum` | 1,500,000 | 从随机单航段开始，按验证完成率逐级增加途径点 |

两种微调各自默认使用已完成100万步的来源训练，再新增100万步，累计训练成本各为200万步，共用同一次预训练结果。比较结果分别记录预算、来源成本、新训练步数与累计成本。来源路径应保留在原运行目录中，以便读取同目录的完整 `training_summary.json`；若只拷贝一个 `best.pt`，只能确认检查点之前的训练步数，配置预算不能充当已执行成本。

## 训练

```bash
python -m experiments.pi1_direct.train --device cuda
python -m experiments.pi1_finetune.train --pretrained Results/TD3/pi1_direct/<run_id>/closed/seed_0/models/best.pt --device cuda
python -m experiments.pi1_finetune_actor_critic.train --pretrained Results/TD3/pi1_direct/<run_id>/closed/seed_0/models/best.pt --device cuda
python -m experiments.pi2_curriculum.train --device cuda
```

四个入口均支持 `-C <实验配置.json>`、`--smoke-test`、`--output-root <结果根目录>` 和 `--device cpu`。默认实验配置分别在同名子目录的 `config.json`，两种微调均须显式提供 `--pretrained`。

微调要求来源使用新 `local_goal` 编码，与目标模型的物理尺度和网络结构一致。旧固定零途径点模型即使也是45维，也不会自动视为兼容。

| 微调组 | `experiment.transfer_mode` | 迁移的在线网络 | 初始target网络 |
|---|---|---|---|
| `pi1_finetune` | `actor_only` | Actor；双Critic重新初始化 | Actor target同步迁移后的在线Actor，Critic target同步新Critic |
| `pi1_finetune_actor_critic` | `actor_critic` | Actor及双Critic | Actor target、Critic target分别同步迁移后的在线网络，不加载来源的滞后target参数 |

两组的优化器、回放池和更新计数均重新建立，学习率保持原配置。默认前25,000步使用迁移策略加探索噪声收集经验、暂不学习，随后在完整闭环任务上更新；收集步计入新增100万步预算。元数据 `source_checkpoint` 保留 `transfer_mode` 与 `transferred_components`，区分来源路径和迁移内容。

比较两种迁移方式时，使用同一个来源检查点、相同训练seed与任务配置，并复用同一套最终验证/测试缓存；默认配置使用seed=0。

运行目录为：

```text
Results/TD3/<experiment>/<run_id>/closed/seed_0/
  config.json
  training_summary.json
  evaluation_scenes.json
  models/{best,latest}.pt
  tensorboard/
  evaluations/
```

路径中的 `closed` 表示共同最终任务；`pi1_direct` 和课程第0阶段实际训练的是开环单航段。`best.pt` 始终按共同最终验证集选取，依次比较成功率、平均访问数、成功平均航程；课程晋级使用当前阶段验证集。阶段验证和最终测试不参与经验回放。

## 任务与观测

各实验通过 `task_config` 引用 `experiments/final_task.json`，后者是最终任务参数与验证、测试种子的共同来源：200×200米地图、3个途径点、10个障碍、4个涡流，访问全部点后返回基地。目标规则为 `nearest_on_reach`：锁定当前最近未访问点，到达后再选；经过其他点仍计访问。切换目标不重置船体状态、场景或回合计时，全程共用2000步上限。

`pi1_direct` 和两种微调共用45维 `local_goal` 观测：仅输入当前活动目标，编码中的 `goal` 同样指向该目标，不输入全部途径点或访问状态。预训练端点按50%内点→内点、25%基地→内点、25%内点→基地采样，使用原有几何净空；内点保留船体半径、访问半径及额外边界机动净空。预训练初始艏向均匀随机，相对水流初速与初始推力为零。

`pi2_curriculum` 使用容量为3的57维 `route_padded` 观测。真实途径点及其 visited 放入前N槽，其余坐标、visited补零，向量末尾增加真实槽为1、空槽为0的 `waypoint_mask`。环境始终按实际N统计任务进度。此57维编码与旧N=4模型的57维编码含义不同，检查点通过 profile、版本及字段布局区分。

课程顺序为 N=0开环随机单航段 → N=1闭环 → N=2闭环 → N=3闭环。每2万训练步验证，当前阶段10个验证回合至少9个成功时申请晋级，在当前训练回合结束后切换。总预算150万步；未达标便留在原阶段，不强制进入最终阶段，也不重置网络、回放池或累计训练步。

碰撞不结束回合，按发生接触的控制步惩罚；越界逐子步裁剪位置，保留速度、艏向与推力。成功率表示完成任务的比例，允许碰撞后成功；课程0.9阈值采用此口径。碰撞率与无碰撞成功率另行报告。

## 共享场景与统一比较

最终验证、测试缓存位于 `final_task.json` 的 `evaluation.suite_root`，保存相同布局、实际初始艏向与评估种子。修改环境参数或种子后应指定新的 `suite_root`；已有缓存与请求不一致时会报错。训练分布只使用公开任务参数，不读取最终测试轨迹。

```bash
python -m experiments.compare \
  --task-config experiments/final_task.json \
  --checkpoint pi1_direct=Results/TD3/pi1_direct/<run_id>/closed/seed_0/models/best.pt \
  --checkpoint actor_only=Results/TD3/pi1_finetune/<run_id>/closed/seed_0/models/best.pt \
  --checkpoint actor_critic=Results/TD3/pi1_finetune_actor_critic/<run_id>/closed/seed_0/models/best.pt \
  --checkpoint pi2_curriculum=Results/TD3/pi2_curriculum/<run_id>/closed/seed_0/models/best.pt \
  --device cuda \
  --output-dir Results/comparisons/four_experiments
```

`--checkpoint LABEL=PATH` 可重复，标签必须唯一；`--output-dir` 可省略。可按上例比较四组，也可只保留 `actor_only` 和 `actor_critic` 两个检查点比较两种微调。比较输出 `comparison.json`、`comparison.md`、共享场景及各模型逐回合记录和轨迹。报告完整任务成功率、无碰撞成功率、碰撞率、平均碰撞步数、超时数和访问数；效率同时按各模型自身成功集与参与比较的所有模型共同成功集计算，列出共同集覆盖率。无成功或共同集为空时保留缺失值。航程单位m、用时s、能耗代理N·s、平滑度rad²；能耗代理不是焦耳。

## 快速检查

```bash
python -m experiments.pi1_direct.train --device cpu --smoke-test --output-root /tmp/flowpatrol_smoke
python -m experiments.pi2_curriculum.train --device cpu --smoke-test --output-root /tmp/flowpatrol_smoke
python -m unittest discover -s tests -v
```

微调 smoke 同样需要显式 `--pretrained`，可使用第一条 smoke 生成的新 `local_goal` 模型。Smoke 缩短训练预算、回合时限与评估种子，并将场景缓存放在输出根目录下的 `smoke_scenes`，不混入正式缓存。Smoke 用于检查运行流程，不证明策略已经学会任务。

## 启发式目标选择对照

新增 `pi1_heuristic_greedy` 与 `pi1_heuristic_tour` 两个独立Actor-only迁移实验，各新增100万步，两入口均要求`--pretrained`和`--calibration`。控制奖励、45维编码和任务参数不变，分别采用四目标航段代价贪心与最多8点完整次序枚举。详见[方法、标定与运行说明](HEURISTIC_DECISIONS.md)。

`python -m Decision.calibrate`生成独立标定；`python -m experiments.compare_decisions`比较原任务及五组泛化场景。旧命令和默认最近邻规则保持兼容。

## 单航段预训练与四决策器独立微调

[独立运行指南](decision_pipeline/README.md)保留0途径点/20障碍/8涡旋预训练和8途径点/20障碍/8涡旋的四组微调配置。预训练、标定和各组微调分别通过已有入口启动，手动指定来源检查点及标定文件；预算、种子和运行顺序可分别调整。该目录仅保存独立配置及场景，没有自动串联训练入口。

第四个`distance_tour`仅优化完整欧氏巡回，与`nearest`、`cost_greedy`、`cost_tour`共用控制接口。三十个固定机制场景及几何验收见[场景索引](decision_pipeline/scenarios/README.md)，后续使用原比较入口即可重放同一套件。

## CT补充能耗与平滑度奖励

[EC/S奖励消融指南](REWARD_ECS.md)提供独立的CT seed 0配置：完整保留原奖励，仅追加真实能耗与平滑度增量惩罚，沿用同一πₐ、冻结标定与TD3超参数。结果写入独立目录；旧／新比较复用历史130条记录，仅评估新模型。

## GRL-EF 共享 TD3 仿真重排

`experiments.compare_external_sota` 可通过 `--methods` 单独选择 `GRL-EF(TD3-rollout)`。按 Yue Liu 原文（Fig. 2(b)、Eq. (4)–(19) 与 Fig. 4）采用三项对齐：
1. **真实涡旋环境 Simpson 重训权重**（`Decision.external.train_neural --models liu_gat_pomo_simpson`）：在真实 `USVEnv` 20 障碍 + 8 涡旋分布上，以 Eq. (4) 三点 Simpson 全流场物理代价矩阵与固定起点多轨迹随机探索（$K=32$）重训独立权重 `liu_gat_pomo_simpson.pt`，不覆盖原局部海流权重 `liu_gat_pomo.pt`；
2. **Open-loop 出发前一次性规划**：在回合起点由 GRL-EF 随机采样 $K=32$ 条候选序列，去重后由共享冻结 TD3 从同一初始状态执行余下目标和返航（采用评估场景流场与剩余任务步数），依次比较完成任务、无碰撞完成、访问数与剩余真实 $J$，锁定胜出完整序列；
3. **顺序执行与口径披露**：主回合沿胜出序列依次执行到底（顺带经过点自动跳过），不再到点重复重排。单次规划开销计入决策耗时（每回合 1 次规划，故 `IT` 即整回合规划时间）；`decision.trace` 首条事件的 `rollout_rerank` 记录全部候选、仿真步数、终止原因、执行指标和胜出索引。该方法在候选边特征与重排仿真两端均使用完整评估流场，仅作为全信息/仿真重排对照，与严守当地流速边界的 `GRL-EF` 和我方 `Ours` 在报告中明确区分。

```bash
python -m Decision.external.train_neural \
  --models liu_gat_pomo_simpson --steps 1200 --pomo-rollouts 32 \
  --output-dir Results/clean_v2/external_models --device cuda

python -m experiments.compare_external_sota \
  --controller <共享TD3检查点> \
  --capability-model <能力模型检查点> \
  --pointer-model <指针检查点> \
  --external-models-dir <含liu_gat_pomo_simpson.pt的目录> \
  --methods 'GRL-EF(TD3-rollout)' \
  --skip-large-scale --device cpu \
  --output-dir Results/comparisons/grl_ef_td3_rollout
```
