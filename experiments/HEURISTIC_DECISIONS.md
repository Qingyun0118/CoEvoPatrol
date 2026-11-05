# USV启发式目标决策器

参考Hu et al., *An improved hierarchical decision-making method for underwater glider multi-target exploration scheduling and path planning*, Ocean Engineering 362 (2026), 126382，https://doi.org/10.1016/j.oceaneng.2026.126382 。借鉴第3.2节的环境感知航段代价解耦结构。原文沿目标直连线分段优化滑翔机俯仰角/潜深、估计能耗，再用DABC-MSS搜索巡回。本实现使用USV四目标代价和小规模枚举，不复现滑翔机能耗、UGAPP或DABC-MSS。

## 策略及代价

| 策略 | 目标选择 |
|---|---|
| nearest | 原最近邻，原索引同距离选择 |
| cost_greedy | 当前状态到各未访问点的综合航段代价最小 |
| cost_tour | 枚举剩余点次序并计入返航，只执行最低总代价次序的第一段 |

完整次序版支持最多8个剩余点，超过报错，同分按原索引。到达当前目标后重新规划。未来航段使用虚拟目标中心、末段艏向/航迹方向、标称速度/推力和零偏航速度；不重置真实船体。转向随前序航段变化，因此不是只依赖坐标的固定ATSP矩阵。最优性只针对估计模型。

参考路径为2m八邻接A*，障碍膨胀为真实半径＋船体半径＋1m；连接和路径简化均检查完整线段。边界使用船体中心合法范围。参考路径只计分，πₐ仍直接导航到真实途径点。已知全部目标及障碍地图，仅使用当前位置海流，沿全部参考航段假定该流速不变。绘图中的完整流场不参与决策。

对方向d、当地海流c、标称相对水速u，参考论文式(6)：

```text
v_ground = dot(c,d) + sqrt(u² - (norm(c)² - dot(c,d)²))
```

根号内非正、对地速度非正或几何无路均标记不可行。JSON记录null及原因，不写Infinity/NaN。全部候选不可行退回原最近邻；全部访问后强制返航，闭环回边只计一次。

| 分量 | 原始启发式估计 |
|---|---|
| PL / m | 参考路径长度 |
| PT / s | 分段航行时间＋艏向变化/标称偏航速度＋初始调整时间 |
| EC / N·s | 标称推力和×航行时间＋偏航阻尼冲量/力臂＋初始推力调整积分 |
| S / rad² | 参考航迹转角平方和，含原运动方向到首段的衔接 |

初始调整取速度调整和左右推力调整时间的最大值，加速度0.5m/s²、推力调整率1000N/s。转向冲量使用现有偏航阻尼980、950和半船宽力臂。S使用上一有效航迹方向，无历史时用对地运动方向，静止时才用艏向。四项先乘标定倍率、再除冻结尺度，各取0.25权重。

真实指标保持环境原物理子步定义：EC是推力积分代理而非焦耳；S是子步航迹转角平方和。估计和真实值分开保存。

## 标定

在项目根目录、rlenv环境中运行：

```bash
PI_A_CHECKPOINT=Results/TD3/pi1_direct/20261103_192612_229759/closed/seed_0/models/best.pt
DECISION_CALIBRATION=Results/decision_calibration/pi1_direct.json
python -m Decision.calibrate --pretrained "$PI_A_CHECKPOINT" \
  --output "$DECISION_CALIBRATION" --device cpu
```

默认100个种子30000–30099，恢复来源的随机起终点、随机艏向零点open分布，禁止与验证/测试种子重叠。不更新网络、不写经验池、不消耗探索随机数。运动样本提取标称相对水速、有效偏航速度和绝对推力和；成功回合取起点及中途状态，终点累计量减当时累计量作为真实剩余代价。

倍率=真实/原始估计的分量中位数比；尺度=真实分量中位数，下限1e-6。标定文件保存种子、来源SHA256、样本和误差；中位数对齐不保证各项误差均下降。两种策略及微调期间冻结同一标定。不同来源应重新标定，`--episodes 2`仅供短检。

本次100回合标定已保存在`Results/decision_calibration/pi1_direct_eec17b70f140.json`：99次成功、198个可用样本，适用于上述来源。

冻结微调后的Actor重新标定时，必须显式指定单航段任务，避免误用完整闭环训练环境；同时固定已有J的权重和尺度：

```bash
python -m Decision.calibrate --pretrained <微调运行目录>/models/best.pt \
  --single-leg-task-config experiments/decision_pipeline/tasks/single_leg.json \
  --fixed-cost-reference <既有比较目录>/cost_reference.json \
  --output <新比较目录>/calibration.json --device cpu
```

此模式只更新标称速度、偏航速度、推力和预测倍率，`scales`及`weights`沿用固定参考；新测量中位数仍保存在`summary.true_medians`。结果记录实际微调检查点、环境和评分参考的来源SHA256，以及各标定回合reset后的完整场景。API的`single_leg_task_config`和`fixed_cost_reference`接受字典或JSON路径。部署新标定时应显式将其`weights`传给决策配置；评估真实J继续使用原`cost_reference`，不重新训练或选模。

## 微调

```bash
python -m experiments.pi1_heuristic_greedy.train \
  --pretrained "$PI_A_CHECKPOINT" --calibration "$DECISION_CALIBRATION" --device cuda
python -m experiments.pi1_heuristic_tour.train \
  --pretrained "$PI_A_CHECKPOINT" --calibration "$DECISION_CALIBRATION" --device cuda
```

各入口有独立config.json，各新增100万步，直接训练共同最终闭环任务。仅迁移Actor并同步目标Actor；Critic及其目标、优化器、经验池和计数重新建立。前25,000步使用迁移策略＋探索噪声，之后按TD3更新。控制奖励、45维local_goal及其他超参数不变。

每20,000步在共同10场景验证，按“成功率→无碰撞成功率→访问比例→成功回合真实综合代价”选模。综合代价用真实PL/PT/EC/S及冻结尺度，旧实验保持原选模规则。来源完整训练100万时，两组各累计200万；权重保存步数和来源运行成本分别记录。

加`--smoke-test --device cpu --output-root Results/heuristic_validation/<组名>`可运行256步短检，使用隔离缓存，不修改正式预算。短检不证明策略学会任务。

## 比较

同一冻结πₐ搭配三种决策器：

```bash
python -m experiments.compare_decisions \
  --checkpoint "nearest=$PI_A_CHECKPOINT" --checkpoint "greedy=$PI_A_CHECKPOINT" \
  --checkpoint "tour=$PI_A_CHECKPOINT" \
  --decision nearest=nearest --decision greedy=cost_greedy --decision tour=cost_tour \
  --decision-calibration "$DECISION_CALIBRATION" --device cpu
```

默认每组100场景，五组途径点/障碍/涡旋为3/10/4、6/10/4、3/20/4、3/10/8、6/20/8。`--episodes 2`仅缩小样本数，仍保留2000步时限，`--no-plots`仅保存数据。

正式微调后按各模型内嵌决策配置比较：

```bash
python -m experiments.compare_decisions \
  --checkpoint "greedy=<greedy运行目录>/models/best.pt" \
  --checkpoint "tour=<tour运行目录>/models/best.pt" --device cpu
```

单任务使用原`python -m experiments.compare`，支持相同决策覆盖参数和原`--task-config`。显式覆盖优先，实际配置及来源写入结果。`evaluator.py --checkpoint ...`自动恢复内嵌数值，原标定文件移走后仍可独立评估。

结果含场景、回合JSON、NPZ轨迹、真实指标、共同成功配对效率、决策耗时及不可行/退回次数，批量入口另生成CSV、中文报告、指标及首例轨迹PNG/SVG。`decision.trace`逐次保存候选原始/标定估计、计划、选择及真实航段增量。旧最近邻未记录的诊断显示缺失，不冒充零开销。

## 兼容性

运行层向环境装配可选回调。reset清零后首次决策，原物理子步到点切换；保留原动作、步初进展奖励参考、经过其他点计访问、真实next_state先写经验后reset。切换不清空速度、推力、航迹方向或时限，碰撞与边界规则不变。

上下文仅复制必要状态、地图和当地海流；子步对地速度由最新相对水速＋当地流速组合，不改动力学、不生成额外噪声观测。决策器与物理场景缓存分离。训练决策保存于运行目录decisions/；预算在回合中耗尽时单独记录部分航段，不伪造经验结束标志。旧模型默认最近邻，新启发式模型缺少冻结配置时报错。
