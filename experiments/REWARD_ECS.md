# CT保留原奖励并补充EC、S惩罚

本实验只检验新增能耗与平滑度惩罚对当前CT微调的影响。原距离进展、每步时间罚、途径点访问、完整成功、碰撞和越界奖励均保留；原控制奖励没有被替换为纯负J。

新学习奖励为：

\[
r_t^{new}=r_t^{old}-0.00005\,\Delta EC_t-1.499683\,\Delta S_t
\]

`ΔEC`单位为N·s，`ΔS`单位为rad²，均由同一次动作前后的环境累计物理指标取差。保留物理子步积分、提前成功时的实际执行时间，以及跨控制步、跨航段的航迹方向衔接；不新增PL或PT惩罚。此系数采用预先选定的一半强度，满推力执行0.5秒控制步的能耗惩罚约为0.05。两项系数可在独立配置的`training.learning_reward`中手动修改，不在训练中自动调参。

## 独立配置与训练条件

新配置为`experiments/pi1_heuristic_tour/config_reward_ecs.json`，复用已有`experiments.pi1_heuristic_tour.train`入口。它只相对`experiments/decision_pipeline/finetune_cost_tour.json`改变三处：种子改为`[0]`、添加`training.learning_reward`、输出根目录改为`Results/reward_ecs`。

- 同一个单航段πₐ的Actor用于初始化，目标Actor同步；Critic、优化器、经验池和更新计数重新建立。不能从已经微调的CT继续训练。
- 新增100万控制步，前25,000步由迁移Actor加探索噪声收集经验；之后沿用原TD3更新。
- 原`γ=0.99`、超时bootstrap、网络、学习率、45维`local_goal`、8点/20障碍/8涡旋完整任务及2000步回合预算均保留。
- 原CT决策标定冻结，不在线重新标定；真实评估J的四项0.25权重和原归一化尺度也保持固定。
- 每20,000步使用共同10个固定验证场景，按成功率、无碰撞成功率、访问比例、成功真实J选择`best.pt`。

本次是“补充缺失奖励项”的消融，保留折扣与原奖励引导，不宣称严格优化未折扣J或保证训练收敛。

## 独立运行

在项目根目录、`rlenv`环境中显式指定共同来源和原标定：

```bash
PI_A_CHECKPOINT=Results/decision_pipeline/20261104_140850_184124/training/TD3/pi1_direct/20261104_140850_184124_pretrain/open/seed_0/models/best.pt
PI_A_CALIBRATION=Results/decision_calibration/pi_a_20_8.json

python -m experiments.pi1_heuristic_tour.train \
  -C experiments/pi1_heuristic_tour/config_reward_ecs.json \
  --pretrained "$PI_A_CHECKPOINT" \
  --calibration "$PI_A_CALIBRATION" \
  --device cuda
```

正式产物位于`Results/reward_ecs/TD3/pi1_heuristic_tour/<run_id>/closed/seed_0/`。配置中的种子、预算及系数可分别修改，每条命令只运行所指定的实验；没有自动预训练或串联调度。

仅执行CPU短程检查：

```bash
python -m experiments.pi1_heuristic_tour.train \
  -C experiments/pi1_heuristic_tour/config_reward_ecs.json \
  --pretrained "$PI_A_CHECKPOINT" \
  --calibration "$PI_A_CALIBRATION" \
  --smoke-test --device cpu --output-root Results/reward_ecs_smoke
```

Smoke缩小训练与评估预算，使用独立场景缓存，只验证奖励接入、更新、保存和加载流程，不证明策略已经学会任务。本轮交付只运行短程检查，不启动百万步训练或130回合正式比较。

## 日志与检查点

经验池写入`r_new`。环境原奖励单独保留，TensorBoard在`train/reward/`下记录：

- `native_return`：原始环境奖励之和。
- `learning_return`：实际用于TD3学习的奖励之和。
- `energy_penalty`、`smoothness_penalty`：两项新增惩罚的正幅值总和。

因此`learning_return = native_return - energy_penalty - smoothness_penalty`。检查点保存`config.training.learning_reward`及顶层`metadata.learning_reward`，能够识别profile与有效系数。独立评估仍按原始物理量计算成功、安全与J，不将训练原生回报作为横向性能指标。

## 训练结束后的旧／新CT比较

旧基线锁定`pi1_heuristic_tour/20261104_193007_545089`运行的940,000步`best.pt`，使用其原训练标定。它与本实验使用同一个原πₐ及Actor-only初始化方式。此前训练后的重新标定结果不作为主基线，避免同时改变奖励和决策参数。

```bash
python -m experiments.compare_reward_ecs \
  --checkpoint Results/reward_ecs/TD3/pi1_heuristic_tour/<新run_id>/closed/seed_0/models/best.pt \
  --device cpu \
  --output-dir Results/comparisons/ct_reward_ecs_<比较标识>
```

比较入口从历史清单读取固定套件及旧CT测试记录：随机100场景、预设30场景，旧组130条记录直接复用，仅对新模型执行130回合。不会重新选模、更新权重或拟合标定。新旧在同一布局、初始状态、感知种子和2000步任务预算下比较。

报告成功率、无碰撞成功率、碰撞回合率、平均碰撞控制步、访问进度、超时数及PL/PT/EC/S/J。效率同时列各自成功集和新旧共同成功集，给出覆盖率及配对变化；无成功时均值保持`null`。预设30例还按顺序、转向和绕行机制分别统计。结果只用于判断当前固定CT是否改善，不将单种子结果解释为训练方法的普遍优劣或全局最优证明。
