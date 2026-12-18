# 用 VRX 验证 CoEvoPatrol

这个入口用于检查训练好的策略切换到 VRX 船体动力学后，能否完成多航点巡航并返回基地。默认任务在 200 m × 200 m 的静水地图中布置 8 个航点和 8 个静态圆柱。到达半径为 3 m，最长仿真时间为 300 s。

## 运行

在项目根目录使用 Linux、Conda、CMake、支持 C++17 的编译器及已有的 `rlenv`。首次构建从 conda-forge 获取 Gazebo Garden 和 Xacro，依赖、缓存及编译产物都在 `Results/vrx/`。本地验证使用了 gz-sim 7.6.0、DART 6.15.0、SDFormat 13.6.0 和 Xacro 2.2.0。无需安装 ROS 2、LibTorch 或原项目的训练环境。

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

## 闭环与指标

- [模型生成脚本](prepare_model.py) 展开仓库内 WAM-V 的 H 型双桨 Xacro，停用竞赛挂接和传感器插件，将波浪增益设为零。[构建脚本](build.sh) 直接编译 VRX 的 `Surface`、`Wavefield` 和 `SimpleHydrodynamics` 源码。保留复制来的旧工程，不启动其 `action_planner` 或 `run_vrx_experiments.py`。
- [仿真服务](server.cc) 用 Gazebo Transport 向 `/wamv/thrusters/{left,right}/thrust` 发送绝对推力。每个运行使用独立通信分区，需要允许本机套接字。静浮 4 s 后开始计时，DART 积分步长 0.01 s，每 0.05 s 采集艇体位置、姿态、世界系速度和接触。推理期间仿真时钟停止。
- [状态适配](garden.py) 将真值送入原有观测编码与任务逻辑。[评估入口](run.py) 复用 `evaluator.evaluate`、CapRoute、CapFlow、TD3 和 SafeStep。每 0.5 s 将动作乘以 500 N，累加到前一推力并限幅至 [−500, 1000] N。训练模型的正偏航力矩与左减右成正比，VRX 的左桨在艇体正 y 侧，正偏航来自右减左。因此仅下发时交换左右通道。中途经过其他航点照常计入访问，当前目标到达时重规划。
- `vrx_result.json` 汇总航程、航时、推力指令绝对值积分（N·s）、最小净空、到终点距离等。访问序号从 0 开始。原评估器的 `collision_steps` 和净空按船体外接圆计算，`gazebo_contact_windows` 单独统计含真实接触的 50 ms 采样窗，持续接触可以跨多个窗。
- `gazebo.npz` 保存包含静浮末帧的原始真值，`time` 从 4 s 开始，`thrust_left_right_N` 每个控制步一行，按 VRX 实际左右顺序排列。相应的策略动作在 `episode_*/trajectory.npz`。场景、模型指纹、决策记录和插件加载日志见 `manifest.json`、`world.sdf`、`episodes.json` 与 `.gz/auto_default.log`。
- 只使用 CPU 确定性动作，关闭在线校准。SafeStep 预测 4 步、保持 1 步，沿用 8 ms 墙钟预算。机器负载会改变超时回退和轨迹，详见 `episodes.json` 的 `online_control`。同步步进未验证实时调度能力。

此场景使用已知障碍和无噪声艇体真值，尚未覆盖 GPS、IMU、激光雷达、海流、风浪或漂移障碍。碰撞响应由 Gazebo 求解，训练环境的损耗和瘫痪机制关闭，通用评估记录中的零损耗不代表测量结果。地图外缘没有实体墙，越出外接圆净空范围会中止并记录 `error.json` 和已有遥测，避免在 Python 端改写艇位。正式批量评估时应单独报告中止次数。

## 接口自检

```bash
python -m unittest discover -s tests -p test_vrx.py -v
RUN_VRX=1 python -m unittest discover -s tests -p test_vrx.py -v
```

第一条用预设真值检查坐标、限幅、时钟、途中访问与返航。第二条还会启动两个独立 Gazebo 世界，检查右桨正推产生正偏航，以及双桨直行撞到圆柱时可检出接触。
