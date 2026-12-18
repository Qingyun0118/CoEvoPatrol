# 用 VRX 验证 CoEvoPatrol

这个入口用于检查训练好的策略切换到 VRX 船体动力学后，能否完成多航点巡航并返回基地。默认任务在 200 m × 200 m 的静水地图中布置 8 个航点和 8 个静态圆柱。到达半径为 3 m，最长仿真时间为 300 s。

## 运行

在项目根目录使用 Linux、Conda、CMake、支持 C++17 的编译器及已有的 `rlenv`。首次构建从 conda-forge 获取 Gazebo Garden 和 Xacro，依赖、缓存及编译产物都在 `Results/vrx/`。本地验证使用了 gz-sim 7.6.0、DART 6.15.0、SDFormat 13.6.0 和 Xacro 2.2.0。默认同步模式无需 ROS 2。雷达模式需要 SciPy、EGL 和 Ogre2，异步模式另需 ROS 2 Python 绑定。

```bash
conda activate rlenv
bash experiments/vrx/build.sh
python -m experiments.vrx.run --seed 0
```

默认按本地 `Results/coevo_experiments/fair_v2/coevo_v3_phase3b_confirmation/phase3b_confirmation_manifest.json` 的 `coevo_ecs_cfm_on_s{0,1,2}` 读取 TD3 best 与冻结的 `cfm_step0`，逐个校验 SHA-256。训练产物由项目的 Git 忽略规则排除。没有上述存档时，可用 `--td3` 和 `--capflow` 成对传入兼容的检查点。TD3 必须采用 45 维 `local_goal`，K=5，感知范围 20 m。

每次默认建立一个带时间戳的输出目录。也可以指定新的目录，已有目录会受保护。在同一张地图上比较 3 个训练种子时，CapFlow 的采样种子固定为 0。

```bash
for seed in 0 1 2; do
    python -m experiments.vrx.run --seed "$seed" --output "Results/vrx/trial/seed_$seed"
done
python -m Visualization.plot_trajectory --episode-dir Results/vrx/trial/seed_0/episode_000_seed_0
```

自定义场景可复制 [patrol.json](patrol.json)，用 `--scene 文件路径` 指定。坐标为世界系米，初始艏向为从正东起逆时针的弧度，障碍为 `[x, y, radius]`。缺省 `goal` 时返回基地。单航段任务可设置 `"waypoints": []` 并提供独立的 `goal`。动态场景参数不会自动转换成静水任务。

## 默认同步闭环与指标

- [模型生成脚本](prepare_model.py) 展开仓库内 WAM-V 的 H 型双桨 Xacro，停用竞赛挂接和传感器插件，将波浪增益设为零。[构建脚本](build.sh) 直接编译 VRX 的 `Surface`、`Wavefield` 和 `SimpleHydrodynamics` 源码。保留复制来的旧工程，不启动其 `action_planner` 或 `run_vrx_experiments.py`。
- [仿真服务](server.cc) 用 Gazebo Transport 向 `/wamv/thrusters/{left,right}/thrust` 发送绝对推力。每个运行使用独立通信分区，需要允许本机套接字。静浮 4 s 后开始计时，DART 积分步长 0.01 s，每 0.05 s 采集艇体位置、姿态、世界系速度和接触。推理期间仿真时钟停止。
- [状态适配](garden.py) 将真值送入原有观测编码与任务逻辑。[评估入口](run.py) 复用 `evaluator.evaluate`、CapRoute、CapFlow、TD3 和 SafeStep。每 0.5 s 将动作乘以 500 N，累加到前一推力并限幅至 [−500, 1000] N。训练模型的正偏航力矩与左减右成正比，VRX 的左桨在艇体正 y 侧，正偏航来自右减左。因此仅下发时交换左右通道。中途经过其他航点照常计入访问，当前目标到达时重规划。
- `vrx_result.json` 汇总航程、航时、推力指令绝对值积分（N·s）、最小净空、到终点距离等。访问序号从 0 开始。原评估器的 `collision_steps` 和净空按船体外接圆计算，`gazebo_contact_windows` 单独统计含真实接触的 50 ms 采样窗，持续接触可以跨多个窗。
- `gazebo.npz` 保存包含静浮末帧的原始真值，`time` 从 4 s 开始，`thrust_left_right_N` 每个控制步一行，按 VRX 实际左右顺序排列。相应的策略动作在 `episode_*/trajectory.npz`。场景、模型指纹、决策记录和插件加载日志见 `manifest.json`、`world.sdf`、`episodes.json` 与 `.gz/auto_default.log`。
- 只使用 CPU 确定性动作，关闭在线校准。SafeStep 预测 4 步、保持 1 步，沿用 8 ms 墙钟预算。机器负载会改变超时回退和轨迹，详见 `episodes.json` 的 `online_control`。同步步进未验证实时调度能力。

默认静水场景使用已知障碍和无噪声艇体真值。加上 `--dynamic` 后使用 [drift.json](drift.json) 与 [offshore.json](offshore.json) 的站点通信、漂移障碍和风浪流。碰撞响应由 Gazebo 求解，训练环境的损耗和瘫痪机制关闭，通用评估记录中的零损耗不代表测量结果。地图外缘没有实体墙，越出外接圆净空范围会中止并记录 `error.json` 和已有遥测，避免在 Python 端改写艇位。正式批量评估时应单独报告中止次数。

## LiDAR 感知与 ROS 2 异步控制

在仓库根目录使用 Python 3.12 的 `rlenv`。更新 C++ 后先重新构建。第二条命令只用于首次安装 ROS 2 Jazzy，依赖放在 `Results/vrx/ros2`，不需要切换运行环境。已加载兼容 ROS 2 的用户可跳过安装。

```bash
bash experiments/vrx/build.sh
bash experiments/vrx/setup_ros2.sh
# 同步感知对照，推理时暂停仿真
python -m experiments.vrx.run --dynamic --lidar --shield-timeout-ms 0
# 完整异步闭环，隐含 --lidar。可加 --gui，输出目录须为新目录
python -m experiments.vrx.run --dynamic --ros2 --speed 3 --seed 0 --shield-timeout-ms 0 --output Results/vrx/async_trial
python -m experiments.vrx.lidar_metrics Results/vrx/async_trial
```

两种模式都复用原评估器、冻结模型与通信判定。示例关闭 SafeStep 墙钟截止，仍执行安全检查。可加 `--handshake-s 0.5 --transfer-s 8 --max-steps 1080` 验证断点续传。未指定这两项通信耗时时，默认进圈即访问。异步调度、渲染和机器负载会影响回合结果。

### 感知范围与假设

- [雷达与跟踪器](lidar.py) 在每回合 WAM-V 基座的 (0.43, 0, 1.93) m 处挂载 Garden GPU LiDAR。水平 360°、垂直 ±15°、1440 × 32 束、10 Hz、量程 0.3–40 m。使用实际渲染回波，无附加测距噪声。按采集时间插值六自由度位姿，滤除自身、水面和任务标记，保留世界高度 0.65–2.95 m 的回波。
- 普通障碍按水平邻接聚类和圆弧拟合提取中心、半径。通信站的坐标来自任务航点与基站表，至少 3 个回波命中站区才采用已知 1.2 m 包络。当前假定障碍为圆柱，短弧、遮挡和近距离粘连可能导致漏检或轨迹换号。
- 按预测距离与半径差做一对一关联。最近 1.2 s 的圆心按仿真时间线性回归，至少 3 次命中且跨度约 0.3 s 后输出 ENU 对地速度。起始阶段和速度小于 0.035 m/s 时填零。遮挡期间最多外推 0.5 s。
- CapRoute 只接收跟踪障碍表。TD3 和 SafeStep 仍使用表面距离 20 m 内最近 5 个物体的艇体系位置、对地速度分量与半径，维持 45 维编码。空帧不补入障碍真值。自身位姿、速度与艇位处海流沿用仿真真值，未模拟 GPS、IMU 或流速计误差。物理碰撞、净空评估与离线测速核对独立使用真值。

### 话题、时间与记录

[ROS 2 接口](ros2.py) 在同一进程创建 `garden` 和 `control` 节点，默认使用本机发现。每回合话题前缀见 `manifest.json` 的 `ros2_namespace`。ROS 时间戳采用从世界启动算起的仿真秒，包含 4 s 静浮。

| 相对话题 | 类型 | 内容 |
| --- | --- | --- |
| `points_enu` | `sensor_msgs/PointCloud2` | Garden 到控制端，已补偿艇体运动的 `map` 系 XYZ，单位 m，连续小端 float32 |
| `thrust_N` | `geometry_msgs/Vector3Stamped` | 控制端到 Garden，x、y 分别为 VRX 实际左、右桨绝对推力 N，z 保留，时间戳为决策依据的艇体采样时刻 |

物理线程独立按 0.05 s 窗口推进，ROS 执行器接收消息，评估线程逐窗处理艇体遥测、访问和碰撞，每 0.5 s 生成动作。过期、乱序、越界或非有限指令会被拒收。指令超过 0.75 s 或点云超过 0.5 s 未更新时，下一窗口推力归零。感知失联或遥测积压超过 40 窗会中止回合。目标倍速不保证实时性能。

- `gazebo.npz` 的 `thrust_left_right_N` 是每次策略请求的推力。异步模式另外保存每个实际积分窗的 `applied_left_right_N_stamp_s`，三列为左推力、右推力与命令时间戳，时间戳 −1 表示尚无有效命令或触发归零。能耗按实发值累计。`ros2_first_apply_p95_s` 按仿真窗口统计首次生效延迟，分辨率 0.05 s。
- `lidar.npz` 的 `frames` 为时间、过滤后点数、检测数，`tracks` 为命中时间、轨迹 ID、东、北、半径、东速、北速、回归窗命中数。包含静浮阶段，不保存原始点云。
- [离线核对](lidar_metrics.py) 排除静浮，按收到的每个雷达帧统计表面距艇心 20 m 内的漂移障碍。以中心距离 1 m 为门限做一对一匹配，报告匹配数与位置误差 P95。速度误差为回归窗至少 5 次命中的匹配样本与同刻外生轨迹速度的二维向量差，报告 RMSE 与 P95。该统计不包含整帧丢失，也不衡量误报率。

## 接口自检

```bash
python -m unittest discover -s tests -p test_vrx.py -v
RUN_VRX=1 python -m unittest discover -s tests -p test_vrx.py -v
```

第一条用预设真值检查坐标、限幅、时钟、途中访问与返航。第二条还会启动两个独立 Gazebo 世界，检查右桨正推产生正偏航，以及双桨直行撞到圆柱时可检出接触。

包含感知、异步命令过期、实测雷达和离线误差核对的完整测试需要本机通信权限。

```bash
RUN_VRX=1 RUN_VRX_ROS2=1 python -m unittest discover -s tests -p 'test_vrx*.py' -v
```
