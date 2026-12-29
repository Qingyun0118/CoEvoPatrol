# 实验 5 ｜ 固定 P 控制器的 CapFlow 与 CapRoute 消融

**状态　v1.1，2026-12-30。** 用户已通过 v1.0（`f644fd8`）的实验设计，并将正式运行平台改为 Colab T4。先在本地完成实现、自测、审阅和 GitHub 交付，随后由用户启动实例并挂载 Drive。正式运行前还要核对 T4 上的环境、输入和显存余量。

分支 `exp/05-capflow-caproute-ablation` 从 `exp/03-error-replay` 的 `5fb63d58128904ffbabe1051cd1d840bcf3d2134` 建立。本轮沿用[原方案第 2 节](AblationDesign.md)的交叉消融思路，控制器换成[实验 3 的 P](CoEvoLoopExperiments.md)。保留历史 A–G 的定义和结果。

**实验范围**　固定三个 P 末点控制器，比较三种能力模型和两种选路方式。六组全部关闭 SafeStep，在同一套 T4 环境上完成 7,200 航次。仅新增 DetReg 的训练与校准，无需重训 TD3。第 1 节说明比较目的，第 2–4 节列出实现约束，第 5 节规定结果口径，第 6–7 节规定分工、资源保护和恢复流程。

## 1. 需要回答的问题

在同一 P 控制器上，生成式预测和全局选路各能带来多少安全收益，是否会增加航程或能耗？以**无碰撞成功率 CF-SR** 为主指标。评估期间冻结 TD3 和能力模型，不更新能力残差、不做在线校准或额外回放。

| 能力模型 | CapRoute，按整条路线选首跳 | Greedy-Cap，只按当前航段选点 |
| --- | --- | --- |
| P 的 CapFlow，纯 F₀ 加同种子 v009 残差 | **V-Route**，P 参照 | **V-Greedy**，移除全局规划 |
| 原始生成式 CapFlow，纯 F₀ | **F0-Route** | **F0-Greedy** |
| 确定性多任务回归 DetReg | **Det-Route** | **Det-Greedy** |

每一列换能力预测，每一行换决策器。下表中的差均为左项减右项，CF-SR 差用百分点表示。

| 层次 | 预先指定的比较 | 可以解释的贡献 |
| --- | --- | --- |
| 主比较 · CapRoute | V-Route − V-Greedy | P 部署时，整条路线规划、未来边评估和到达状态传播的合计贡献 |
| 主比较 · CapFlow | F0-Route − Det-Route | 相同 D0 训练数据和 CapRoute 下，生成式能力画像及其分布风险估计相对点预测的贡献 |
| 补充 · 残差 | V-Route − F0-Route，V-Greedy − F0-Greedy | 在同一 TD3 上启用已学残差的部署收益 |
| 补充 · 替代模型 | F0-Route − F0-Greedy，Det-Route − Det-Greedy，F0-Greedy − Det-Greedy | 规划和能力建模的收益是否依赖另一模块 |
| 补充 · 完整替换 | V-Route − Det-Route | 同时替换生成模型和部署残差的总变化 |

保留 F₀ 行才能把生成模型和残差拆开。按种子计算**交互效应** `(F0-Route − Det-Route) − (F0-Greedy − Det-Greedy)`，正值表示生成式能力画像在 CapRoute 下的增益更大。对同一批航次校验 CF-SR 的分解式。各配对的共同成功子集不同，航程和能耗不做加法校验。

```text
V-Route − Det-Route = (V-Route − F0-Route) + (F0-Route − Det-Route)
```

V 行的 v009 只直接修正当前候选航段，未来边仍由 F₀ 预测，且可能受传入的到达状态影响。因此报告 CapRoute 主比较时，同时列出纯 F₀ 行的规划差值。若两行方向不同，单独说明这种依赖，不能概括成所有能力模型下的普遍收益。

**结论边界**　六组均使用 P 训练得到的 TD3，结果包含它与部署模块的适配效应。这里不估计重训后的最优性能、CoEvoLoop 训练收益或单独某个规划子模块的贡献。生成模型与点预测也同时改变了不确定性表达，不能把差异全归于流匹配损失。

## 2. 固定输入与复现

所有资产只读。路径相对 `Results/coevo_experiments/`，场景目录单独列出。anti 在送审清单中记录实际相对路径、文件大小与完整 SHA256，并在加载和续跑时复核。

| 输入 | 固定来源 | SHA256 |
| --- | --- | --- |
| 原始 P | `colab/exp03_5fb63d58/exp03_manifest.json` | `72847fb6ae4ebc790b7e2863ccd190e525e244c10db34c842de780286cc029fc` |
| 航段 D0 | `fair_v2/datasets/d0_nominal_24k.npz` | `2ce4b59737a2fa11b191a355badf679d24ea3ab3f2ec94c21d5c5d89e3bd1874` |
| 纯 F₀ | `fair_v2/models/r0/coevo_cfm.pt` | `fe3dd4f51e9b767108b731aa13f7403bf0fac13b4a89c542562b10305df936a4` |
| D0 历史划分 | `colab/exp03_p0_9427dd49/d0_f0_splits.json`，仅取划分 | `507b39921a4f552d2b32acabd3050098f5ff3bcc1d74475258b99c837cec71ee` |
| 场景清单 | `fair_v2/coevo_v3_phase3b_confirmation/phase3b_confirmation_manifest.json` | `f2555f3387f3f1c0d82ea6133efc4c7977fe542e6af1e64508513e91887b23bb` |

从 P 目录的 `eval/arm_P/seed_{s}/arm_p_eval_binding.json` 和对应的 `branch_p_done.json` 双向核对权重。只用三个种子各自 100 万步的 `models/latest.pt`。V 行加载同一训练分支最后生效的 `online_capability/versions/v009.pt`，其余四格不加载残差。下表为已核对的指纹前 12 位，实际比对使用完整值。

| TD3 训练种子 | latest.pt | v009.pt |
| --- | --- | --- |
| 0 | `beda76f6f535` | `032597fe3ed2` |
| 1 | `b272d83c9cd3` | `948645e0f362` |
| 2 | `0978147d8ddf` | `23e3462a7514` |

不使用历史 CFM_step0、F₁、P0 控制器、best 或其他种子残差。TD3 使用确定性动作。CapFlow 的采样种子固定为 0，每航次按原评估入口重建决策器。连续部署沿用轨迹顺序和各航次预设，保持 `keep_online_state=False`。

**正式平台**　DetReg 临时拟合、校准、全量拟合、留出诊断和六组评估全部使用用户提供的单张 Colab T4（上次同款 8 核 51 GB High-RAM 实例）。固定 FP32、每个工作子进程 Torch 线程 1、数据加载子进程 0。训练与流式汇总严格单进程串行且绝不与评估重叠；评估阶段允许通过 `--eval-workers N`（默认 1，8 核 51 GB High-RAM 实例建议 6，12.7 GB 标配建议 3–4）对 18 个彼此独立的 `(arm, seed)` 评估子进程做受控并行，物理与决策指标与单进程串行逐位等价，并在报告中如实披露并发度对毫秒级 `IT/dec` 的轻度影响。正式并发数不得超过同实例前置冒烟基于真实模型计算重叠区间实测通过的 `verified_eval_workers`。首次 T4 预检记录 GPU 型号、总显存、驱动、Python、NumPy、PyTorch、CUDA 和精度开关，恢复与汇总时核对同批运行环境。可用显存、内存等动态指标另记。环境不兼容时隔离结果，不混合汇总。历史 T4 与本机结果只供核查。开发机的 `rlenv` 只用于测试和隔离冒烟。

## 3. CapFlow 对照怎样做

### 数据和训练

1. 按历史 F₀ 的二划分复原 D0。把升序的 5,389 个唯一 `episode_id` 用 `np.random.default_rng(0).permutation` 打乱。前 539 个母回合共 2,309 条留出航段，其余 4,850 个母回合共 21,691 条训练航段。逐项核对档案 ID、无重叠、训练归一化与 F₀ 一致（最大绝对误差不超过 `1e-6`）。不能直接套用当前默认四划分。
2. DetReg 仅用 D0，从零训练。临时和正式模型分别设种子 0，均取 60 轮末点。批量 256，保留末批，使用 [CFM 训练分支](coevo_benchmark/train_capability.py)的 AdamW、初始学习率 `1e-3`、权重衰减 `3e-4`、余弦衰减至初始学习率的 5%、梯度范数上限 2。每次按自身训练集计算 `p = clip(mean(y_coll), 0.05, 0.5)` 和 `pos_weight = clip(0.5 × (1 − p) / p, 1.2, 3.5)`，记录两次权重。
3. 在 D0 训练分区内，以 `np.random.default_rng(5).permutation` 置乱升序母回合编号。前 485 个母回合只用于临时模型的温度校准，剩余 4,365 个用于拟合临时模型及其归一化参数。每轮记录未校准的碰撞负对数似然（NLL），仅供诊断，固定第 60 轮取融合后的单轨迹碰撞 logit。温度遍历 `np.linspace(0.5, 4.0, 71)`，将除以温度后的 sigmoid 概率裁剪到 `[1e-4, 0.999]`，取校准集碰撞 NLL 最小的温度，同分取小。
4. 锁定温度后，在全部 21,691 条训练航段上从零拟合正式模型，使用 F₀ 的归一化参数。两列、三个 TD3 种子共享一个正式 DetReg。临时模型不进入巡航。临时模型的温度未必适用于全量重训后的模型，在历史留出集报告正式模型应用温度前后的碰撞 NLL 和 Brier 分数，禁止据此重选温度或轮次。
5. 旧 F₀ 指标文件保留了最佳验证损失和温度 0.65，不能由此确认其完整选模过程。固定 60 轮是本轮 DetReg 的预设。历史留出集仅作离线诊断，不作为全新独立测试集。D1、P 在线数据和巡航确认集均不得用于 DetReg 拟合、校准或选参。

| D0 分区 | 母回合数 | 航段数 | 有碰撞的航段数 |
| --- | ---: | ---: | ---: |
| 临时模型训练 | 4,365 | 19,500 | 473 |
| 临时模型校准 | 485 | 2,191 | 64 |
| 正式模型训练，合并上两行 | 4,850 | 21,691 | 537 |
| 历史留出，仅诊断 | 539 | 2,309 | 69 |

### 模型和评分

- 保留 [CapFlow](../Decision/coevo/models.py) 的 128 维航段编码器结构及输入。编码向量分别经过 `Linear(128,256)` 得到初值，经过 `Linear(128,256) → SiLU → Linear(256,256) → SiLU` 得到条件向量。串联四个 `FiLMResBlock(256,256)`，共用该条件向量，经 LayerNorm 和线性层直接输出 45 维预测。取消随机隐变量、流时间与 ODE 积分。预计 DetReg 有 1,525,746 个参数，F₀ 有 1,520,882 个，需核对实际参数量和推理开销。
- 沿用 `pack_joint_target` 的航迹 32 维、到达状态 7 维、归一化代价 5 维和对数损耗 1 维。Sm、S_hinge 先作非负截断和 `log1p`，代价归一化后裁剪至 `[-5, 8]`。加权均方误差取代流匹配项，各段维度权重依次为 1、0.6、2.5、3.5。保留原 `real_verifier` 和 `prior_risk_head`，训练校验头使用真实轨迹加标准差 0.02 的高斯噪声。照原逻辑对碰撞、失败、正损耗辅助损失分别加权 1、0.6、0.5。
- 推理只使用预测轨迹。碰撞和失败 logit 按校验头与先验头 0.6 / 0.4 融合，共用已锁定的单温度。概率输出裁剪到 `[1e-4, 0.999]`。损耗回归和校验分支均按原公式将对数损耗裁剪至 `[0, 2.8]` 再作逆变换，校验分支乘样本碰撞概率。两分支等权合成，输出裁剪至 `[0, 1.5]`。
- DetReg 每条边只产生一条轨迹，代价、碰撞和损耗的上界字段等于对应点预测，样本标准差与 `epistemic_score` 为零。保留到达状态、轨迹、失败概率和时钟输入。单轨迹同样经过[动态净空评分](../Decision/coevo/selector.py)。显式注册 `coevo_detreg` 的加载、即时与未来边推理和评分路径，校验策略与模型类型一致，拒绝为 DetReg 加载在线残差或闭环适配器。
- 纯 F₀ 保留原始生成、风险聚合和时钟。V 行沿用 P 的即时航段效率和碰撞 logit 残差，重算均值、上界与越限判定。未来边不直接加载残差，保留原有到达状态、时间和损耗传播。不得改写原生 P 路径来迁就新接口。

## 4. CapRoute 对照怎样做

共同使用原 P 的候选集合与即时边评分。保留几何锚定、动态净空、风险与损耗项。当碰撞概率上界不高于 0.25，且当前损耗与预测损耗上界之和严格小于 0.90 时通过。越限只加 25 分。全部越限时保留所有候选，继续使用各自选路规则。到点重规划，航段中途不换目标，全部访问后返航。关闭近场重排、探索奖励和规划遗憾计算。

| 项目 | CapRoute | Greedy-Cap |
| --- | --- | --- |
| 当前候选 | 同一模型的即时边综合代价 | 完全相同 |
| 选点 | 到达状态传播，评估未来边和返航边，沿用原求解器取路线首跳 | 只取即时边总代价最小的点，同分按原始航点编号升序 |
| 剩一个目标 | 沿用原单目标逻辑 | 相同 |

**随机数对齐**　原 P 在同一随机流依次采首跳和未来边。跳过后者会改变下一次选点的首跳预测。V 和 F0 两行的 Greedy-Cap 只评估即时航段。多目标时，按以下方式对齐下一次选点的采样。

1. 当前剩余 n 个目标时，原规划器的每个目标有 n−1 条通向其他航点的边和 1 条返航边，共 n² 条未来边。原 P 首跳每边 8 样本，未来每边 6 样本，均为 4 步积分。
2. Greedy-Cap 在首跳采样之后，以相同的 `_rng_gen`、设备和 dtype，一次性抽取形状 `(n² × cfm_samples_future, 45)` 的标准正态噪声并丢弃。样本数从配置读取。禁止评估未来边或利用这些噪声选点。单目标无额外抽取。DetReg 不消耗 CFM 随机数。
3. 用相同多步决策输入校验两列的即时边代价和生成器状态。真实航线分叉后仅比较配对航次，不假设状态仍相同。对齐耗时计入 `rng_align_seconds`，与 `planning_seconds`、IT/dec 分开。GPU 计时须处理异步执行，另报包含全部开销的实测总时间。

**逐决策记录**　新增默认关闭的只读诊断开关，本实验六组均开启。多目标决策记录候选编号、即时总代价、碰撞上界、损耗上界、各项是否越限和全候选越限标记。Greedy-Cap 的 `planned_tour` 仅为 `[chosen]`。按原规则累加越限候选数和全候选越限决策数，单目标不计入这两项及对应分母。日志不得触发额外预测、改变随机流或影响选点。

## 5. 评估与报告

使用 [统一评估入口](coevo_benchmark/eval_ablation_suite.py) 和 `evaluator.evaluate_suite`，绑定 `Results/shared_scenes/dynamic_v2_confirm_v3_600k/` 的 11 份文件。每个部署组合对每个训练种子评估 400 航次。

| 场景 | 每种子航次 | 汇总 |
| --- | ---: | --- |
| 常规 8 点、结构化 8 点 | 96、30 | 独立场景 |
| 规模外推 10、12、15 点 | 32、29、34 | 独立场景 |
| 分布外扰动与故障 | 99 | 已含在独立场景内 |
| 连续部署 | 10 条轨迹 × 8 航次 | 轨内平均后，10 条轨迹等权平均 |

**预算**　六组 × 三个训练种子 × 400 航次，共 **7,200 航次**，含重跑的 P 参照。另有一次临时校准训练和一次正式 DetReg 训练。新增 TD3 训练步数为零。测试、开发冒烟与正式评估分别计时。旧确认集已有暴露，结果用于同口径对照，不用其挑选模型、阈值或实验种子。

- 独立 320 航次的 CF-SR 是主结果，分子为完成巡航且整回合未发生碰撞的航次数。六类独立场景和连续部署另列。按训练种子、场景类别、`case_id` 与场景种子配对，连续部署再核对轨迹号和航次顺序。缺失、重复、顺序错误或权重错配时不得给出完整比较。
- 先在每个训练种子内计算各组结果、配对差和交互效应，再报告三种子明细及均值 ± 样本标准差。报告无碰撞成功的新增数和失去数。若增益集中在某一种子或各种子方向不一致，保留分歧。三次重复仅覆盖 TD3 训练差异，不能用航次数代替训练重复数，也不能外推到不同的能力模型初始化。
- 全航次报告 CF-SR、SR、CR、瘫痪率和平均累计损耗。成功航次报告 PL（m）、PT（s）、EC（N·s）。配对时在双方共同成功的航次上计算 PL 和 EC 差值，附样本数，空集记缺失。安全改善伴随绕行或能耗上升时同时报告。
- 在相同初始状态下比较首个目标、即时分数和越限原因。分别汇总各组多目标决策中全候选越限比例。D0 留出集上报告两类基础模型均值航迹的平均位移误差、航程和耗时 MAE。用碰撞均值概率算 Brier、AUROC，用决策上界按 0.25 报告漏报率和误报率。预测误差、选点改变、最终成功三个层次分别解释。

## 6. 分工与审阅

| 阶段 | 负责人 | 交付与进入下一阶段的条件 |
| --- | --- | --- |
| 方案 | 用户审阅，Codex 与 anti 讨论 | 保留已通过的六组设计、主要比较和样本预算 |
| 实现 | anti | 编写代码和测试，使用开发样本做隔离冒烟。提交完整 Git SHA、变更、配置与输入清单哈希、测试记录、命令、资源峰值和输出目录 |
| 代码审阅 | Codex | 复核实现和测试，对该版本出具明确的通过许可；单独记录可执行版本、命令和范围 |
| 远端推送 | anti | 收到 Codex 对该版本的明确通过许可后，将审定版本快进推送至 `coevo` 的实验分支，核对并回报远端完整 SHA |
| 环境准备 | 用户 | 方案和具体代码完成后启动一台 Colab T4 并挂载 Drive |
| 执行与汇报 | anti | 只在用户提供的实例上检出已审提交，先做第 7 节预检和隔离冒烟，通过后执行正式实验。保留成功和失败记录，核对指纹与覆盖，汇总并向用户报告结果 |

**代码验收项**

1. 固定开发场景、设备与输入，将改动前的 P 与 V-Route（诊断开、关）比较。即时代价、首个目标、随机流和物理结果应一致。错种子、错权重、缺失残差、误开 SafeStep 或划分错误均能被拒绝。
2. DetReg 单轨迹能通过动态净空与风险评分，输出形状正确、有限、无标签泄露。测试 Greedy-Cap 的单目标、同分、全越限和返航逻辑，确认没有调用未来边预测和全局求解器。多步回放核验随机流、计数器和计时。
3. 统计测试覆盖共同成功为空、缺失或重复航次、连续顺序、交互正负号和百分数单位。底层成功率已为 0–100 的百分数，报表不得再次乘 100。
4. V 与 F0 四格共用同一 TD3 和 F₀，不能仅凭这两个文件的哈希复用缓存。在 `eval_meta`、独立场景批次和每条连续轨迹完成标记中绑定组别、种子、规范化决策配置哈希、有效残差哈希（无残差也显式标记）、模型、代码、数据和运行平台。续跑和汇总都逐项复核。测试跨列、跨行及跨种子误用时拒绝。连续任务从完整轨迹边界恢复。
5. 新结果写入 `Results/coevo_experiments/exp05_capflow_caproute/<run_id>/`，与历史产物隔离。交付清单、训练和校准日志、最终模型、逐航次与决策明细、按种子和场景统计、配对表、异常记录与中文结论。

## 7. Colab T4 交接与内存保护

**代码和输入分开交付。** GitHub 源为 [Qingyun0118/CoEvoPatrol](https://github.com/Qingyun0118/CoEvoPatrol)，只推送 `exp/05-capflow-caproute-ablation`。Colab 拉取该分支并检出代码审阅记录中的完整 SHA。下列命令中的 `REVIEWED_SHA` 来自审阅记录，与远端分支名独立。使用新的源码目录，任一步失败立即停止。

```bash
set -eu
branch=exp/05-capflow-caproute-ablation
src="/content/src/exp05/${REVIEWED_SHA:?请设置已审完整提交号}"
git clone --single-branch --branch "$branch" https://github.com/Qingyun0118/CoEvoPatrol.git "$src"
git -C "$src" checkout --detach "$REVIEWED_SHA"
test "$(git -C "$src" rev-parse HEAD)" = "$REVIEWED_SHA"
test -z "$(git -C "$src" status --porcelain)"
cd "$src"
```

| 位置 | 内容 |
| --- | --- |
| `/content/drive/MyDrive/CoEvoPatrol/inputs/<input_id>/` | 只读输入包与 SHA256 清单。数据、权重、凭据和实验产物均不提交到 Git |
| `/content/inputs/<input_id>/` | 通过逐文件校验的本地副本，保留 `Results/...` 相对路径 |
| `/content/runs/<run_id>/` | 实例工作目录。正式、开发与失败重试分开记录 |
| `/content/drive/MyDrive/CoEvoPatrol/runs/<run_id>/` | 分阶段持久化的结果、状态和校验记录 |

1. **预检**　确认用户的 Drive 已挂载、挂载目录可写并能回读，验证 T4 真实设备、输入清单、11 份场景和三个种子的权重指纹。只用隔离开发数据验证训练批和最大 15 点推理，记录 CPU 峰值 RSS、最低可用主存、峰值已分配及已保留显存、最低空闲显存、磁盘与同步耗时。预检结果不计入正式实验。
2. **避免 OOM**　训练、评估与汇总三阶段严格不重叠，推理关闭梯度，每个阶段与评估单元都在独立子进程中执行并退出彻底释放显存和主存。启用 `--eval-workers N` 并行评估时，主进程通过 `pass_fds` 将真实内核 `flock` 描述符传递给受控子进程且不提前解锁，即使父进程异常中断，在途子进程退出前同目录 `--resume` 仍被内核排他锁拦截；派发新并发子进程前实时扣除已在途子进程尚未兑现的内存/显存预留（每额外并发单元预留 2,048 MiB 内存与 384 MiB 显存），余量不足自动限流防短时超发；正式 `--eval-workers` 严禁高于同机前置冒烟凭真实模型计算区间实测通过的 `verified_eval_workers`（纯缓存恢复绝不提升上限或覆盖原始资源证据）。逐组、逐种子归约统计后丢弃大对象。基础余量不足时安全暂停，记录原因并保留上一个完整进度。任一子进程发生 OOM 或异常时停止派发剩余单元、待在途原子批次落盘后退出，不能无条件循环重试、降低批量、删减样本或终止无关进程。
3. **保存与恢复**　将训练阶段、IID 完整批次及完整连续轨迹先写入实例盘，再同步至 Drive。回读核对哈希及字节数，最后发布完成标记。断线后核对旧任务状态，确认无重复运行才能恢复。只接受完整、同一审定版本和配置的记录，未完成部分从最近可验证的边界重跑，训练缺少完整状态则从该训练阶段起点重跑。不得覆盖历史结果。
4. **验收**　核实 18 个组与种子组合的 5,760 个独立场景航次和 1,440 个连续部署航次。把可复核的完整结果与指纹回传至第 6 节的本地独立目录。不得在 Notebook 中临时改动实验逻辑。

### 已核验的输入包

本批输入包为 `coevo_exp05_capflow_caproute_inputs_v1`。anti 将审阅目录 `Results/coevo_experiments/exp05_t4_review/` 下的同名子目录原样传至上表的 Drive 输入位置，内含压缩包、清单和两份校验文件。压缩包共 26,178,776 字节，展开后 33 份输入共 31,682,616 字节。以下命令在检出的仓库根目录运行。重复执行时复核已有输入，校验失败时保留现场并停止。

```bash
set -eu
input_id=coevo_exp05_capflow_caproute_inputs_v1
bundle="/content/drive/MyDrive/CoEvoPatrol/inputs/$input_id"
inputs="/content/inputs/$input_id"
manifest_sha=48da0a48123412cdf5ecbf8d6f9a08cf3555f66b1608a499e33096420221b920
archive_sha=41a2369455ca28643921978a08ae8a82a9e6fc879728dbd15f35b274c5199fbb
(
  cd "$bundle"
  printf '%s  %s\n' "$manifest_sha" input_manifest.json "$archive_sha" "$input_id.tar.gz" | sha256sum -c -
)
mkdir -p "$(dirname "$inputs")"
test ! -L "$inputs"
if [ ! -e "$inputs" ]; then
  staging=$(mktemp -d "$inputs.tmp.XXXXXXXX")
  tar -xzf "$bundle/$input_id.tar.gz" --no-same-owner -C "$staging"
  cp "$bundle/input_manifest.json" "$bundle/input_manifest.sha256" "$staging/"
  mv -T "$staging" "$inputs"
fi
python - "$inputs" "$manifest_sha" <<'PY'
from pathlib import Path
import sys
from experiments.coevo_benchmark.input_migration import RestrictedPathMapper

root = Path(sys.argv[1])
mapper = RestrictedPathMapper.from_manifest(
    root, root / "input_manifest.json", expected_manifest_sha256=sys.argv[2],
)
audit = mapper.verify_bundle()
if audit["verified_file_count"] != 33 or audit["verified_total_bytes"] != 31682616:
    raise RuntimeError("输入数量或字节数不符")
print(audit)
PY
```

### 执行次序

anti 在同一 Bash 会话中设置三个变量。用 `REVIEWED_SHA` 固定审阅记录中的远端提交，`RUN_ID` 标识正式批次，`CHECK_ID` 标识本次独立检查。每次重新连接都先核对旧进程并选用新的检查编号。已核验输入保存在实例盘时可直接复用。

```bash
set -eu
test "$(git rev-parse HEAD)" = "${REVIEWED_SHA:?请设置已审完整提交号}"
test -z "$(git status --porcelain)"
mountpoint -q /content/drive
test -d /content/drive/MyDrive
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
inputs="/content/inputs/coevo_exp05_capflow_caproute_inputs_v1"
runs=/content/drive/MyDrive/CoEvoPatrol/runs
mkdir -p "$runs" /content/runs
batch="${RUN_ID:?请设置正式实验的唯一编号}"
trial="${CHECK_ID:?请为本次预检和冒烟另设唯一编号}"
workers="${EVAL_WORKERS:-6}"
test "$batch" != "$trial"
common=(--input-root "$inputs" --input-manifest "$inputs/input_manifest.json"
  --expected-input-manifest-sha 48da0a48123412cdf5ecbf8d6f9a08cf3555f66b1608a499e33096420221b920
  --expected-git-sha "$REVIEWED_SHA" --device cuda --seeds 0 1 2)
launch_exp05() {
  local stage="$1" id="$2"
  shift 2
  python -m experiments.coevo_benchmark.run_exp05_capflow_caproute \
    --mode "$stage" --run-id "$id" --output-root "/content/runs/$id" \
    --drive-root "$runs/$id" "${common[@]}" "$@"
}
launch_exp05 preflight "${trial}_preflight"
launch_exp05 smoke "$trial" --detreg-epochs 1 --eval-workers "$workers"
(cd "/content/runs/$trial" && sha256sum -c smoke_verified.sha256)
```

核对 `smoke_verified.json` 的设备、输入、15 点推理、并发度（`verified_eval_workers`）和并发资源峰值，以及 `reports/exp05_report.json` 的开发数据覆盖。冒烟使用 18 个组合，每个组合 3 个独立航次和 4 个连续航次，共 126 个截短航次。它们只验证流程。检查通过后，首次正式运行执行下列命令（正式 `--eval-workers` 不得大于 `verified_eval_workers`）。

```bash
launch_exp05 all "$batch" --verified-smoke-dir "/content/runs/$trial" --eval-workers "$workers"
```

若会话中断，确认前一任务已停止后，按同一审阅版本、同一正式编号重新完成环境检查，再为上述正式命令追加 `--resume`。保留旧批次。若平台或输入指纹不一致则停止恢复并记录差异。
