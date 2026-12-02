"""非平稳时空海洋与潜在域演化模型（严格外生、时间确定、零策略依赖）。

本模块将复杂海洋环境的时变特性与部署期综合 OOD 偏移统一建模为外生潜在域进程 η(t)：
  1. 纯时空海洋演化（主实验）：
     - 时变背景流 u_bg(t)：幅值增强/减弱、流向旋转与低频阵流脉动；
     - 涡旋平流漂移 c_i(t)：各涡旋按固定漂移方向与演化调制的积分位移平滑移动，触边镜面折返；
     - 涡旋核边流速演化 v_edge,i(t)：随严重度增强/衰减并叠加独立相位脉动。
  2. 综合 OOD 动力学/感知演化（压力测试）：
     - 左/右推进器效能衰减（支持对称衰减与单侧不对称故障）；
     - 水动力阻尼漂移；
     - 障碍感知噪声放大与稀疏传感器异常跳变。

设计纪律：
  - 所有演化量仅是物理时间 t（秒）与场景固定参数的确定性函数，完全独立于 USV 轨迹或所选策略；
  - 同一场景快照在任何算法下共享逐毫秒一致的时空流场与物理参数（Common Random Numbers）；
  - 演化内部参数绝不暴露给观测 obs 或高层 decision_context，仅可记录于诊断 info。
"""

from __future__ import annotations

import copy
import math
from numbers import Number
from typing import Any

import numpy as np


VALID_PATTERNS = ("static", "gradual", "sudden", "joint", "recurrent", "constant", "continuous")


def _smoothstep(u: float) -> float:
    """C1 光滑余弦过渡 [0, 1] -> [0, 1]，避免突发演化出现数值奇点。"""
    u = float(np.clip(u, 0.0, 1.0))
    return 0.5 - 0.5 * math.cos(math.pi * u)


def _triangle_reflect(val: float, low: float, high: float) -> float:
    """将任意实数坐标按镜面反射折返到 [low, high] 区间，保证位移连续无跳变。"""
    span = float(high - low)
    if span <= 1e-9:
        return float(0.5 * (low + high))
    period = 2.0 * span
    rel = (float(val) - float(low)) % period
    if rel <= span:
        return float(low + rel)
    return float(high - (rel - span))


def _piecewise_smooth_severity(t: float, stages: list[tuple[float, float]], ramp: float = 6.0) -> float:
    """计算带平滑过渡的分段严重度曲线；stages 为按起始时间升序排列的 [(t_start, level), ...]。"""
    if not stages:
        return 0.0
    t = max(0.0, float(t))
    val = float(stages[0][1])
    for idx in range(1, len(stages)):
        t_switch, nxt_level = float(stages[idx][0]), float(stages[idx][1])
        if t < t_switch:
            break
        if ramp <= 1e-6 or t >= t_switch + ramp:
            val = nxt_level
        else:
            alpha = _smoothstep((t - t_switch) / ramp)
            val = (1.0 - alpha) * val + alpha * nxt_level
            break
    return float(val)


def severity_at(pattern: str, t: float, *, scale: float = 1.0, stages: list[tuple[float, float]] | None = None,
                ramp: float = 6.0) -> float:
    """给定演化模式与物理时间 t（s），返回外生域严重度标量 s(t) >= 0。"""
    t = max(0.0, float(t))
    scale = max(0.0, float(scale))
    if pattern == "static":
        return 0.0
    if pattern in ("constant", "continuous"):
        return scale
    if stages is not None:
        return scale * max(0.0, _piecewise_smooth_severity(t, stages, ramp=ramp))
    if pattern == "gradual":
        # 前 45s 接近离线训练名义海况，45–240s 平滑渐进增强至 1.0*scale
        if t <= 45.0:
            return 0.0
        if t >= 240.0:
            return scale
        return scale * ((t - 45.0) / 195.0)
    if pattern == "sudden":
        # 前 85s 保持名义海况，85–95s 经 10s 余弦过渡突发跃迁至 1.0*scale
        if t <= 85.0:
            return 0.0
        if t >= 95.0:
            return scale
        return scale * _smoothstep((t - 85.0) / 10.0)
    if pattern == "joint":
        # 对齐 CAMPE 的四阶段递进复合演变：Nominal -> Mild -> Moderate -> Severe
        default_stages = [(0.0, 0.0), (55.0, 0.45), (125.0, 0.80), (195.0, 1.15)]
        return scale * _piecewise_smooth_severity(t, default_stages, ramp=6.0)
    if pattern == "recurrent":
        # 对齐 CAMPE 的五阶段潮汐往复演变：Nominal -> Severe -> Mild -> Severe+ -> Moderate
        default_stages = [(0.0, 0.0), (45.0, 1.00), (115.0, 0.15), (165.0, 1.25), (235.0, 0.65)]
        return scale * _piecewise_smooth_severity(t, default_stages, ramp=6.0)
    raise ValueError(f"未知的域演化模式：{pattern}")


def _integrated_drift_factor(pattern: str, t: float, *, scale: float = 1.0,
                             stages: list[tuple[float, float]] | None = None,
                             ramp: float = 6.0, base_rate: float = 0.35,
                             sev_rate: float = 0.65) -> float:
    """计算涡旋平流漂移的累积有效时间积分 ∫_0^t (base_rate + sev_rate * s(τ)) dτ。

    采用闭式公式（常值模式）或固定 1s 步长复合梯形求积，保证结果严格确定且光滑连续。
    """
    t = max(0.0, float(t))
    if t <= 1e-9:
        return 0.0
    if pattern == "static":
        return float(base_rate * t)
    if pattern in ("constant", "continuous") and stages is None:
        return float((base_rate + sev_rate * max(0.0, float(scale))) * t)
    n_steps = max(1, int(math.ceil(t / 1.0)))
    grid = np.linspace(0.0, t, n_steps + 1)
    sevs = np.array(
        [severity_at(pattern, float(tau), scale=scale, stages=stages, ramp=ramp) for tau in grid],
        dtype=np.float64,
    )
    rates = float(base_rate) + float(sev_rate) * sevs
    return float(np.sum(0.5 * (rates[:-1] + rates[1:]) * np.diff(grid)))


DEFAULT_EVOLUTION_SPEC: dict[str, Any] = {
    "version": 1,
    "pattern": "static",
    "severity_scale": 1.0,
    "stages": None,
    "ramp_seconds": 6.0,
    # 1. 时变背景流参数
    "bg_amp_gain": 0.0,          # 背景流幅值随 s(t) 的相对增益：*(1 + bg_amp_gain * s)
    "bg_amp_osc_amp": 0.0,       # 背景流幅值低频潮汐调制相对幅值
    "bg_amp_osc_period": 90.0,   # 背景流幅值调制周期（s）
    "bg_amp_osc_phase": 0.0,     # 背景流幅值调制初相位（rad）
    "bg_rot_rad": 0.0,           # 背景流方向随 s(t) 旋转角度（rad）
    "bg_rot_rate": 0.0,          # 背景流方向随时间持续平滑旋转角速度（rad/s）
    "bg_rot_rate_range": None,   # 可选：[lo, hi]（rad/s），随机回合自动采幅值与正负方向并固化到 bg_rot_rate
    "bg_additive": [0.0, 0.0],   # 随 s(t) 叠加的定向流分量（m/s）
    "gust_amp": 0.0,             # 低频阵流/潮汐脉动幅值（m/s），按 s(t) 调制
    "gust_period": 70.0,         # 阵流周期（s）
    "gust_phase": 0.0,           # 阵流初相位（rad）
    "bg_max_speed": 1.25,        # 背景流总速物理上限（m/s）
    # 2. 涡旋平流漂移与强度演化参数
    "vortex_drift_speed_range": [0.0, 0.0],  # 随机生成涡旋基础漂移速度区间（m/s）
    "vortex_drift_base_rate": 0.35,          # s=0 时的基础漂移系数
    "vortex_drift_sev_rate": 0.65,           # 漂移速率随 s(t) 的放大系数
    "vortex_edge_gain": 0.0,                 # 涡核边流速随 s(t) 的相对增益
    "vortex_pulse_amp": 0.0,                 # 涡核边流速正弦脉动相对幅值
    "vortex_pulse_period": 80.0,             # 涡旋强度脉动周期（s）
    "vortex_min_edge_speed": 0.25,
    "vortex_max_edge_speed": 2.40,
    "vortex_drifts": None,                   # 固化后的每涡旋漂移速度列表 [[vx, vy], ...]
    "vortex_phases": None,                   # 固化后的每涡旋脉动初相位列表 [phi, ...]
    # 2.5 动态随流漂移障碍物参数（默认 0.0 保持旧静态障碍场景兼容）
    "moving_obstacle_fraction": 0.0,         # 动态漂流障碍比例（如 0.5 表示 50% 静态岛礁 + 50% 随流漂移障碍）
    "obstacle_drift_alpha_range": [0.30, 0.50],  # 随当地海流平流漂移系数区间
    "obstacle_drift_max_speed": 0.85,        # 障碍漂移速度上限（m/s）
    "obstacle_drift_dt": 0.5,                # 外生确定性预积分步长（s）
    "obstacle_keepout_margin": 2.0,          # 相对起终点/途径点到达圈外的防堵塞净空（m）
    "obstacle_restitution": 0.6,             # 漂移障碍与边界/静障/同伴刚体弹性碰撞恢复系数
    "obstacle_drag_tau": 2.0,                # 漂移障碍水动力阻尼弛豫时间常数（s），保留反弹惯性
    "obstacle_movable": None,                # 固化后的每障碍动态标志列表 [bool, ...]
    "obstacle_drift_alphas": None,           # 固化后的每障碍漂移系数列表 [float, ...]
    # 3. OOD 本体动力学与感知调制参数（纯海洋模式下全为 0）
    "left_thruster_drop": 0.0,     # 左推进器效能下降系数：1 - drop * s(t)
    "right_thruster_drop": 0.0,    # 右推进器效能下降系数：1 - drop * s(t)
    "min_thruster_eff": 0.45,
    "damping_gain": 0.0,           # 水动力阻尼增加系数：1 + gain * s(t)
    "sensor_noise_gain": 0.0,      # 障碍感知噪声标准差放大：1 + gain * s(t)
    "sensor_spike_prob_gain": 0.0, # 稀疏障碍感知跳变概率：clip(gain * s(t), 0, 0.25)
    "sensor_spike_std": 2.5,       # 跳变附加位置噪声标准差（m）
    "ood_tag": None,               # 仅用于离线日志归类的标签，不传入观测或决策器
}


def make_marine_evolution_spec(pattern: str, *, severity_scale: float = 1.0) -> dict[str, Any]:
    """生成主实验 4 种标准纯时空海洋演化配置（不含本体动力学/传感器故障）。"""
    if pattern not in ("gradual", "sudden", "joint", "recurrent"):
        raise ValueError(f"主实验纯海洋模式仅支持 gradual/sudden/joint/recurrent，收到：{pattern}")
    spec = copy.deepcopy(DEFAULT_EVOLUTION_SPEC)
    spec["pattern"] = pattern
    spec["severity_scale"] = float(severity_scale)
    if pattern == "gradual":
        spec.update(
            bg_amp_gain=1.10,
            bg_rot_rad=math.radians(100.0),
            bg_additive=[0.35, -0.25],
            gust_amp=0.18,
            gust_period=75.0,
            vortex_drift_speed_range=[0.12, 0.22],
            vortex_edge_gain=0.45,
            vortex_pulse_amp=0.12,
            vortex_pulse_period=85.0,
        )
    elif pattern == "sudden":
        spec.update(
            bg_amp_gain=1.20,
            bg_rot_rad=math.radians(165.0),
            bg_additive=[-0.48, 0.36],
            gust_amp=0.15,
            gust_period=60.0,
            vortex_drift_speed_range=[0.14, 0.24],
            vortex_drift_base_rate=0.15,
            vortex_drift_sev_rate=0.95,
            vortex_edge_gain=0.55,
            vortex_pulse_amp=0.10,
            vortex_pulse_period=70.0,
        )
    elif pattern == "joint":
        spec.update(
            bg_amp_gain=1.05,
            bg_rot_rad=math.radians(125.0),
            bg_additive=[0.38, -0.32],
            gust_amp=0.22,
            gust_period=65.0,
            vortex_drift_speed_range=[0.14, 0.25],
            vortex_edge_gain=0.48,
            vortex_pulse_amp=0.15,
            vortex_pulse_period=75.0,
        )
    elif pattern == "recurrent":
        spec.update(
            bg_amp_gain=1.00,
            bg_rot_rad=math.radians(135.0),
            bg_additive=[-0.36, -0.30],
            gust_amp=0.20,
            gust_period=55.0,
            vortex_drift_speed_range=[0.13, 0.24],
            vortex_edge_gain=0.45,
            vortex_pulse_amp=0.14,
            vortex_pulse_period=65.0,
        )
    return spec


def make_ood_evolution_spec(condition: str) -> dict[str, Any]:
    """生成 10 种异质 OOD 综合压力测试配置（含纯海洋极端演化与本体动力学/感知耦合）。"""
    spec = copy.deepcopy(DEFAULT_EVOLUTION_SPEC)
    spec["ood_tag"] = str(condition)
    if condition == "direction_switch":
        spec.update(make_marine_evolution_spec("sudden", severity_scale=1.25))
        spec["bg_rot_rad"] = math.radians(180.0)
        spec["bg_additive"] = [-0.62, -0.45]
        spec["ood_tag"] = condition
    elif condition == "strong_vortex_drift":
        spec.update(make_marine_evolution_spec("joint", severity_scale=1.20))
        spec["vortex_drift_speed_range"] = [0.22, 0.34]
        spec["vortex_edge_gain"] = 0.65
        spec["ood_tag"] = condition
    elif condition == "dense_nonstationary":
        spec.update(make_marine_evolution_spec("joint", severity_scale=1.10))
        spec["vortex_edge_gain"] = 0.55
        spec["ood_tag"] = condition
    elif condition == "gust_oscillation":
        spec.update(make_marine_evolution_spec("recurrent", severity_scale=1.15))
        spec["gust_amp"] = 0.48
        spec["gust_period"] = 32.0
        spec["vortex_pulse_amp"] = 0.30
        spec["vortex_pulse_period"] = 36.0
        spec["ood_tag"] = condition
    elif condition == "scale_12_joint":
        spec.update(make_marine_evolution_spec("joint", severity_scale=1.10))
        spec["ood_tag"] = condition
    elif condition == "thruster_degradation":
        spec.update(make_marine_evolution_spec("gradual", severity_scale=1.0))
        spec["left_thruster_drop"] = 0.28
        spec["right_thruster_drop"] = 0.28
        spec["ood_tag"] = condition
    elif condition == "asymmetric_thruster_fault":
        spec.update(make_marine_evolution_spec("sudden", severity_scale=1.0))
        spec["left_thruster_drop"] = 0.32
        spec["right_thruster_drop"] = 0.08
        spec["ood_tag"] = condition
    elif condition == "hydrodynamic_drag":
        spec.update(make_marine_evolution_spec("joint", severity_scale=1.0))
        spec["damping_gain"] = 0.45
        spec["ood_tag"] = condition
    elif condition == "sensor_anomaly":
        spec.update(make_marine_evolution_spec("joint", severity_scale=1.0))
        spec["sensor_noise_gain"] = 3.0
        spec["sensor_spike_prob_gain"] = 0.12
        spec["sensor_spike_std"] = 2.8
        spec["ood_tag"] = condition
    elif condition == "adversarial_mix":
        spec.update(make_marine_evolution_spec("joint", severity_scale=1.20))
        spec["left_thruster_drop"] = 0.22
        spec["right_thruster_drop"] = 0.14
        spec["damping_gain"] = 0.28
        spec["sensor_noise_gain"] = 2.0
        spec["sensor_spike_prob_gain"] = 0.08
        spec["ood_tag"] = condition
    else:
        raise ValueError(f"未知 OOD 演化条件：{condition}")
    return spec


OOD_CONDITIONS = (
    "direction_switch",
    "strong_vortex_drift",
    "dense_nonstationary",
    "gust_oscillation",
    "scale_12_joint",
    "thruster_degradation",
    "asymmetric_thruster_fault",
    "hydrodynamic_drag",
    "sensor_anomaly",
    "adversarial_mix",
)

DYNAMIC_OOD_CONDITIONS = (
    "abrupt_reversal",
    "storm_dense",
    "strong_vortex_drift",
    "gust_oscillation",
    "scale_12_joint",
    "thruster_degradation",
    "asymmetric_thruster_fault",
    "hydrodynamic_drag",
    "sensor_anomaly",
    "adversarial_mix",
)


def make_dynamic_ocean_spec(
    rng: np.random.Generator | None = None,
    *,
    moving_obstacle_fraction: float = 0.5,
    severity_scale: float = 1.0,
) -> dict[str, Any]:
    """生成全向连续动态海洋基座规格（动态背景流 + 全涡旋漂移 + 混合随流漂移障碍）。"""
    spec = copy.deepcopy(DEFAULT_EVOLUTION_SPEC)
    rot_sign = 1.0 if rng is None or float(rng.random()) < 0.5 else -1.0
    rot_rate = 0.0032 if rng is None else float(rng.uniform(0.0020, 0.0045))
    spec.update(
        pattern="continuous",
        severity_scale=float(severity_scale),
        bg_amp_gain=0.0,
        bg_amp_osc_amp=0.18 if rng is None else float(rng.uniform(0.12, 0.25)),
        bg_amp_osc_period=85.0 if rng is None else float(rng.uniform(65.0, 105.0)),
        bg_amp_osc_phase=0.0 if rng is None else float(rng.uniform(0.0, 2.0 * math.pi)),
        bg_rot_rad=0.0,
        bg_rot_rate=float(rot_sign * rot_rate),
        bg_additive=[0.0, 0.0],
        gust_amp=0.18 if rng is None else float(rng.uniform(0.12, 0.24)),
        gust_period=55.0 if rng is None else float(rng.uniform(45.0, 70.0)),
        gust_phase=0.0 if rng is None else float(rng.uniform(0.0, 2.0 * math.pi)),
        bg_max_speed=1.25,
        vortex_drift_speed_range=[0.12, 0.25],
        vortex_drift_base_rate=0.50,
        vortex_drift_sev_rate=0.50,
        vortex_edge_gain=0.10,
        vortex_pulse_amp=0.14 if rng is None else float(rng.uniform(0.10, 0.16)),
        vortex_pulse_period=70.0 if rng is None else float(rng.uniform(55.0, 85.0)),
        vortex_min_edge_speed=0.45,
        vortex_max_edge_speed=1.95,
        moving_obstacle_fraction=float(moving_obstacle_fraction),
        obstacle_drift_alpha_range=[0.30, 0.50],
        obstacle_drift_max_speed=0.85,
        obstacle_drift_dt=0.5,
        obstacle_keepout_margin=2.0,
    )
    return spec


def make_dynamic_ood_spec(condition: str, rng: np.random.Generator | None = None) -> dict[str, Any]:
    """生成全新动态 OOD/突变与故障演化规格（时间轴前移至 30–160s 确保回合内充分触发）。"""
    spec = make_dynamic_ocean_spec(rng=rng, moving_obstacle_fraction=0.5, severity_scale=1.0)
    spec["ood_tag"] = str(condition)
    if condition == "abrupt_reversal":
        # 前 45s 保持常规连续动态，45–51s 发生 ~175° 流向突发反转并强流增强
        spec.update(
            pattern="sudden",
            stages=[[0.0, 0.0], [45.0, 1.0]],
            ramp_seconds=6.0,
            bg_amp_gain=0.95,
            bg_rot_rad=math.radians(175.0),
            bg_max_speed=1.75,
            gust_amp=0.25,
            gust_period=40.0,
            vortex_drift_speed_range=[0.15, 0.28],
            vortex_drift_base_rate=0.40,
            vortex_drift_sev_rate=0.75,
            vortex_edge_gain=0.45,
            vortex_max_edge_speed=2.25,
        )
    elif condition == "storm_dense":
        # 30 障碍（15 静 + 15 动）+ 12 强漂移涡旋 + 30–130s 风暴潮递增
        spec.update(
            pattern="joint",
            stages=[[0.0, 0.25], [30.0, 0.65], [80.0, 1.00], [130.0, 1.20]],
            ramp_seconds=6.0,
            bg_amp_gain=0.85,
            bg_rot_rad=math.radians(95.0),
            bg_max_speed=1.80,
            gust_amp=0.35,
            gust_period=34.0,
            vortex_drift_speed_range=[0.16, 0.28],
            vortex_edge_gain=0.45,
            vortex_max_edge_speed=2.30,
        )
    elif condition == "strong_vortex_drift":
        spec.update(
            pattern="joint",
            stages=[[0.0, 0.20], [30.0, 0.70], [85.0, 1.15], [135.0, 1.25]],
            ramp_seconds=6.0,
            bg_amp_gain=0.65,
            bg_rot_rad=math.radians(80.0),
            bg_max_speed=1.60,
            vortex_drift_speed_range=[0.24, 0.36],
            vortex_edge_gain=0.55,
            vortex_max_edge_speed=2.35,
        )
    elif condition == "gust_oscillation":
        spec.update(
            pattern="recurrent",
            stages=[[0.0, 0.20], [30.0, 1.05], [75.0, 0.30], [115.0, 1.20], [155.0, 0.75]],
            ramp_seconds=5.0,
            bg_amp_gain=0.55,
            bg_rot_rad=math.radians(110.0),
            bg_max_speed=1.65,
            gust_amp=0.48,
            gust_period=28.0,
            vortex_pulse_amp=0.30,
            vortex_pulse_period=32.0,
        )
    elif condition == "scale_12_joint":
        spec.update(
            pattern="joint",
            stages=[[0.0, 0.15], [35.0, 0.55], [90.0, 0.95], [145.0, 1.15]],
            ramp_seconds=6.0,
            bg_amp_gain=0.70,
            bg_rot_rad=math.radians(105.0),
            bg_max_speed=1.55,
            vortex_edge_gain=0.38,
        )
    elif condition == "thruster_degradation":
        spec.update(
            pattern="joint",
            stages=[[0.0, 0.0], [30.0, 0.50], [75.0, 0.85], [115.0, 1.00]],
            ramp_seconds=6.0,
            bg_amp_gain=0.45,
            bg_rot_rad=math.radians(70.0),
            left_thruster_drop=0.30,
            right_thruster_drop=0.30,
            min_thruster_eff=0.45,
        )
    elif condition == "asymmetric_thruster_fault":
        spec.update(
            pattern="sudden",
            stages=[[0.0, 0.0], [40.0, 1.0]],
            ramp_seconds=4.0,
            bg_amp_gain=0.40,
            bg_rot_rad=math.radians(65.0),
            left_thruster_drop=0.38,
            right_thruster_drop=0.06,
            min_thruster_eff=0.40,
        )
    elif condition == "hydrodynamic_drag":
        spec.update(
            pattern="joint",
            stages=[[0.0, 0.0], [30.0, 0.50], [80.0, 0.85], [120.0, 1.00]],
            ramp_seconds=6.0,
            bg_amp_gain=0.45,
            bg_rot_rad=math.radians(75.0),
            damping_gain=0.55,
        )
    elif condition == "sensor_anomaly":
        spec.update(
            pattern="sudden",
            stages=[[0.0, 0.0], [35.0, 1.0]],
            ramp_seconds=5.0,
            bg_amp_gain=0.45,
            bg_rot_rad=math.radians(75.0),
            sensor_noise_gain=3.0,
            sensor_spike_prob_gain=0.12,
            sensor_spike_std=2.8,
        )
    elif condition == "adversarial_mix":
        spec.update(
            pattern="joint",
            stages=[[0.0, 0.15], [35.0, 0.65], [85.0, 1.00], [130.0, 1.15]],
            ramp_seconds=5.0,
            bg_amp_gain=0.65,
            bg_rot_rad=math.radians(130.0),
            bg_max_speed=1.65,
            left_thruster_drop=0.25,
            right_thruster_drop=0.12,
            damping_gain=0.30,
            sensor_noise_gain=2.0,
            sensor_spike_prob_gain=0.08,
            vortex_edge_gain=0.35,
        )
    else:
        raise ValueError(f"未知动态 OOD 工况：{condition}")
    return spec


def resolve_evolution_config(spec: dict | None) -> dict[str, Any] | None:
    """校验并规范化域演化配置字典；None 或 static 模式返回 None。"""
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError("domain_evolution 必须为字典或 None")
    merged = copy.deepcopy(DEFAULT_EVOLUTION_SPEC)
    merged.update(copy.deepcopy(spec))
    if merged.get("version", 1) != 1:
        raise ValueError("不支持的 domain_evolution 版本")
    pattern = str(merged.get("pattern", "static"))
    if pattern not in VALID_PATTERNS:
        raise ValueError(f"未知的 domain_evolution pattern：{pattern}")
    if pattern == "static":
        return None
    for key in ("severity_scale", "ramp_seconds", "bg_max_speed", "gust_period",
                "bg_amp_osc_period",
                "vortex_pulse_period", "vortex_min_edge_speed", "vortex_max_edge_speed",
                "moving_obstacle_fraction", "obstacle_drift_max_speed", "obstacle_drift_dt",
                "obstacle_keepout_margin",
                "min_thruster_eff", "sensor_spike_std"):
        val = merged[key]
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val) or float(val) < 0:
            raise ValueError(f"domain_evolution.{key} 必须为非负有限数")
        merged[key] = float(val)
    if merged["moving_obstacle_fraction"] > 1.0:
        raise ValueError("domain_evolution.moving_obstacle_fraction 必须在 [0, 1] 内")
    if merged["obstacle_drift_dt"] <= 0.0:
        raise ValueError("domain_evolution.obstacle_drift_dt 必须为正数")
    for key in ("bg_amp_gain", "bg_amp_osc_amp", "bg_amp_osc_phase",
                "bg_rot_rad", "bg_rot_rate", "gust_amp", "gust_phase",
                "vortex_drift_base_rate", "vortex_drift_sev_rate", "vortex_edge_gain",
                "vortex_pulse_amp", "left_thruster_drop", "right_thruster_drop",
                "damping_gain", "sensor_noise_gain", "sensor_spike_prob_gain"):
        val = merged[key]
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val):
            raise ValueError(f"domain_evolution.{key} 必须为有限数")
        merged[key] = float(val)
    bg_add = np.asarray(merged["bg_additive"], dtype=np.float64)
    if bg_add.shape != (2,) or not np.all(np.isfinite(bg_add)):
        raise ValueError("domain_evolution.bg_additive 必须为长度 2 的有限向量")
    merged["bg_additive"] = bg_add.tolist()
    drift_rng = np.asarray(merged["vortex_drift_speed_range"], dtype=np.float64)
    if drift_rng.shape != (2,) or not np.all(np.isfinite(drift_rng)) or drift_rng[0] < 0 or drift_rng[1] < drift_rng[0]:
        raise ValueError("domain_evolution.vortex_drift_speed_range 必须满足 0 <= low <= high")
    merged["vortex_drift_speed_range"] = drift_rng.tolist()
    obs_alpha_rng = np.asarray(merged["obstacle_drift_alpha_range"], dtype=np.float64)
    if obs_alpha_rng.shape != (2,) or not np.all(np.isfinite(obs_alpha_rng)) or obs_alpha_rng[0] < 0 or obs_alpha_rng[1] < obs_alpha_rng[0]:
        raise ValueError("domain_evolution.obstacle_drift_alpha_range 必须满足 0 <= low <= high")
    merged["obstacle_drift_alpha_range"] = obs_alpha_rng.tolist()
    if merged["stages"] is not None:
        stages = []
        last_t = -1.0
        for item in merged["stages"]:
            t_s, lvl = float(item[0]), float(item[1])
            if not (np.isfinite(t_s) and np.isfinite(lvl)) or t_s < last_t or lvl < 0.0:
                raise ValueError("domain_evolution.stages 必须按时间非递减且严重度非负")
            stages.append([t_s, lvl])
            last_t = t_s
        merged["stages"] = stages
    return merged


class DomainEvolutionRuntime:
    """单个回合绑定的确定性外生演化运行时，保证快照序列化与复现一致性。"""

    def __init__(self, spec: dict[str, Any], num_vortices: int, map_size: np.ndarray,
                 rng: np.random.Generator | None = None):
        self.spec = resolve_evolution_config(spec)
        if self.spec is None:
            raise ValueError("DomainEvolutionRuntime 需要非空的非平稳演化配置")
        self.map_size = np.asarray(map_size, dtype=np.float64).copy()
        self.num_vortices = int(num_vortices)
        # 固化每个涡旋的漂移向量与脉动相位，写入 spec 副本供 get_scene() 精确保存
        raw_drifts = self.spec.get("vortex_drifts")
        raw_phases = self.spec.get("vortex_phases")
        if raw_drifts is not None and len(raw_drifts) == self.num_vortices:
            self.vortex_drifts = np.asarray(raw_drifts, dtype=np.float64).reshape(self.num_vortices, 2)
        else:
            low, high = self.spec["vortex_drift_speed_range"]
            if self.num_vortices == 0 or high <= 1e-9:
                self.vortex_drifts = np.zeros((self.num_vortices, 2), dtype=np.float64)
            else:
                gen = rng if rng is not None else np.random.default_rng(0)
                speeds = gen.uniform(low, high, size=self.num_vortices)
                angles = gen.uniform(0.0, 2.0 * math.pi, size=self.num_vortices)
                self.vortex_drifts = np.stack([speeds * np.cos(angles), speeds * np.sin(angles)], axis=1)
        if raw_phases is not None and len(raw_phases) == self.num_vortices:
            self.vortex_phases = np.asarray(raw_phases, dtype=np.float64).reshape(self.num_vortices)
        else:
            if self.num_vortices == 0:
                self.vortex_phases = np.zeros((0,), dtype=np.float64)
            else:
                gen = rng if rng is not None else np.random.default_rng(1)
                self.vortex_phases = gen.uniform(0.0, 2.0 * math.pi, size=self.num_vortices)
        if self.spec.get("gust_phase", 0.0) == 0.0 and self.spec["gust_amp"] > 0.0 and raw_drifts is None and rng is not None:
            self.spec["gust_phase"] = float(rng.uniform(0.0, 2.0 * math.pi))
        if (
            self.spec.get("bg_amp_osc_phase", 0.0) == 0.0
            and self.spec["bg_amp_osc_amp"] > 0.0
            and raw_drifts is None
            and rng is not None
        ):
            self.spec["bg_amp_osc_phase"] = float(rng.uniform(0.0, 2.0 * math.pi))
        rot_rng = self.spec.get("bg_rot_rate_range")
        if rot_rng is not None and raw_drifts is None and rng is not None:
            r_lo, r_hi = float(rot_rng[0]), float(rot_rng[1])
            sign = 1.0 if float(rng.random()) < 0.5 else -1.0
            self.spec["bg_rot_rate"] = float(sign * rng.uniform(r_lo, r_hi))
            self.spec["bg_rot_rate_range"] = None
        self.spec["vortex_drifts"] = self.vortex_drifts.tolist()
        self.spec["vortex_phases"] = self.vortex_phases.tolist()
        # 缓存上次时间求值，避免同一物理子步内多次重复计算
        self._cache_t: float | None = None
        self._cache_state: dict[str, Any] | None = None
        # 动态障碍物确定性外生预积分轨迹缓存（仅在启用漂移障碍时分配）
        self.has_moving_obstacles: bool = False
        self._obs_radii: np.ndarray | None = None
        self._obs_movable: np.ndarray | None = None
        self._obs_alphas: np.ndarray | None = None
        self._obs_dt: float = float(self.spec["obstacle_drift_dt"])
        self._obs_pos_table: np.ndarray | None = None  # (T, M, 2)
        self._obs_vel_table: np.ndarray | None = None  # (T, M, 2)
        self._obs_bind_ctx: dict[str, Any] | None = None
        self._obs_cache_t: float | None = None
        self._obs_cache_list: list[tuple[float, float, float, bool, float, float]] | None = None
        self._obs_arr_cache_t: float | None = None
        self._obs_arr_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        # 非连续模式下预建 1s 粒度漂移累积积分查找表，避免 evaluate(t) O(t) 重复求和
        self._drift_lut_dt: float = 1.0
        self._drift_lut: np.ndarray | None = None
        self._drift_lut_rate_end: float = 0.0
        if self.spec["pattern"] not in ("static", "constant", "continuous") or self.spec["stages"] is not None:
            self._build_drift_lut(1800)

    def _build_drift_lut(self, max_sec: int) -> None:
        max_sec = max(16, int(max_sec))
        ts = np.arange(0, max_sec + 1, dtype=np.float64)
        sevs = np.array([self.severity(float(tau)) for tau in ts], dtype=np.float64)
        rates = float(self.spec["vortex_drift_base_rate"]) + float(self.spec["vortex_drift_sev_rate"]) * sevs
        cum = np.zeros(max_sec + 1, dtype=np.float64)
        cum[1:] = np.cumsum(0.5 * (rates[:-1] + rates[1:]))
        self._drift_lut = cum
        self._drift_lut_rate_end = float(rates[-1])

    def _fast_drift_integral(self, t: float) -> float:
        t = max(0.0, float(t))
        if t <= 1e-9:
            return 0.0
        if self._drift_lut is None:
            return _integrated_drift_factor(
                self.spec["pattern"],
                t,
                scale=self.spec["severity_scale"],
                stages=self.spec["stages"],
                ramp=self.spec["ramp_seconds"],
                base_rate=self.spec["vortex_drift_base_rate"],
                sev_rate=self.spec["vortex_drift_sev_rate"],
            )
        k = int(math.floor(t))
        if k + 1 >= len(self._drift_lut):
            self._build_drift_lut(max(k + 600, len(self._drift_lut) * 2))
        frac = t - k
        return float((1.0 - frac) * self._drift_lut[k] + frac * self._drift_lut[k + 1])

    @staticmethod
    def _eval_current_at_points(points: np.ndarray, bg: np.ndarray, vortices: list) -> np.ndarray:
        """向量化计算若干二维坐标处的瞬时世界系总海流 (K, 2)。"""
        vel = np.broadcast_to(np.asarray(bg, dtype=np.float64), (len(points), 2)).copy()
        if len(points) == 0 or not vortices:
            return vel
        px = points[:, 0]
        py = points[:, 1]
        for vx, vy, core_r, edge_sp, clockwise in vortices:
            dx = px - float(vx)
            dy = py - float(vy)
            denom = np.maximum(dx * dx + dy * dy, float(core_r) ** 2)
            factor = (float(edge_sp) * float(core_r)) / denom
            if clockwise:
                factor = -factor
            vel[:, 0] -= factor * dy
            vel[:, 1] += factor * dx
        return vel

    def bind_obstacles(
        self,
        base_obstacles: list,
        base_bg: np.ndarray,
        base_vortices: list,
        protected_points: np.ndarray,
        *,
        robot_radius: float,
        visit_radius: float,
        max_time: float,
        rng: np.random.Generator | None = None,
    ) -> None:
        """绑定障碍物并在启用随流漂移时预积分全回合确定性外生轨迹。"""
        n_obs = len(base_obstacles)
        frac = float(self.spec.get("moving_obstacle_fraction", 0.0))
        raw_mov = self.spec.get("obstacle_movable")
        raw_alp = self.spec.get("obstacle_drift_alphas")

        if n_obs == 0 or (frac <= 0.0 and raw_mov is None):
            self.has_moving_obstacles = False
            self._obs_pos_table = None
            self._obs_vel_table = None
            return

        if raw_mov is not None and len(raw_mov) == n_obs:
            movable = np.asarray([bool(x) for x in raw_mov], dtype=bool)
        else:
            n_move = int(round(n_obs * frac))
            n_move = max(0, min(n_obs, n_move))
            movable = np.zeros(n_obs, dtype=bool)
            if n_move > 0:
                # 默认将后半段障碍设为动态漂流障碍，保留前半段静态岛礁（便于结构化岛礁固定在前部）
                movable[n_obs - n_move :] = True

        if raw_alp is not None and len(raw_alp) == n_obs:
            alphas = np.asarray(raw_alp, dtype=np.float64).reshape(n_obs)
        else:
            a_lo, a_hi = self.spec["obstacle_drift_alpha_range"]
            gen = rng if rng is not None else np.random.default_rng(7)
            sampled = gen.uniform(a_lo, a_hi, size=n_obs)
            alphas = np.where(movable, sampled, 0.0)

        self.spec["obstacle_movable"] = [bool(x) for x in movable]
        self.spec["obstacle_drift_alphas"] = [float(x) for x in alphas]

        if not bool(np.any(movable)):
            self.has_moving_obstacles = False
            self._obs_pos_table = None
            self._obs_vel_table = None
            return

        self.has_moving_obstacles = True
        self._obs_movable = movable
        self._obs_alphas = alphas
        self._obs_radii = np.array([float(o.radius) for o in base_obstacles], dtype=np.float64)
        self._obs_dt = float(self.spec["obstacle_drift_dt"])
        self._obs_bind_ctx = {
            "base_bg": np.asarray(base_bg, dtype=np.float64).copy(),
            "base_vortices": list(base_vortices),
            "protected_points": np.asarray(protected_points, dtype=np.float64).reshape(-1, 2).copy(),
            "robot_radius": float(robot_radius),
            "visit_radius": float(visit_radius),
        }
        init_pos = np.array([[float(o.x), float(o.y)] for o in base_obstacles], dtype=np.float64)
        # 懒加载分块预积分：首块覆盖前 40s，超出时按块确定性递推延展，与全量预积分逐比特一致
        init_horizon = min(max(1.0, float(max_time)), 40.0)
        n_steps = max(2, int(math.ceil(init_horizon / self._obs_dt)) + 2)
        self._obs_pos_table = np.zeros((n_steps + 1, n_obs, 2), dtype=np.float64)
        self._obs_vel_table = np.zeros((n_steps + 1, n_obs, 2), dtype=np.float64)
        self._obs_pos_table[0] = init_pos
        # 维护刚体障碍惯性速度状态，支持分块懒加载延展与全量预积分逐比特一致
        dom0 = self.evaluate(0.0, self._obs_bind_ctx["base_bg"], self._obs_bind_ctx["base_vortices"])
        self._obs_state_vel = np.zeros((n_obs, 2), dtype=np.float64)
        mov0 = np.flatnonzero(movable)
        if len(mov0) > 0:
            v0 = self._eval_current_at_points(init_pos[mov0], dom0["background_current"], dom0["vortices"]) * alphas[mov0, None]
            max_sp0 = float(self.spec["obstacle_drift_max_speed"])
            sp0 = np.linalg.norm(v0, axis=1)
            over0 = sp0 > max_sp0
            if np.any(over0):
                v0[over0] *= (max_sp0 / sp0[over0])[:, None]
            self._obs_state_vel[mov0] = v0
        self._integrate_obstacle_steps(0, n_steps)
        self._obs_cache_t = None
        self._obs_cache_list = None
        self._obs_arr_cache_t = None
        self._obs_arr_cache = None

    def _integrate_obstacle_steps(self, start_k: int, end_k: int) -> None:
        """从网格步 start_k 递推外生刚体积分动态障碍物轨迹到 end_k。

        物理模型：
          - 漂移障碍为二维刚体圆盘（质量 m_i ∝ r_i²），受海流平流阻尼弛豫驱动；
          - 与地图边界（无限质量刚性墙）、静态岛礁（无限质量刚性圆）及其他漂移障碍之间均执行
            真实弹性碰撞（法向冲量反弹 + 位置分离，恢复系数 e = obstacle_restitution）；
          - 保留起终点/途径点安全圈排斥，防止障碍停留在必经目标点上。
        """
        assert self._obs_pos_table is not None and self._obs_vel_table is not None
        assert self._obs_radii is not None and self._obs_movable is not None and self._obs_alphas is not None
        assert self._obs_bind_ctx is not None

        dt = self._obs_dt
        max_sp = float(self.spec["obstacle_drift_max_speed"])
        keep_margin = float(self.spec["obstacle_keepout_margin"])
        restitution = float(np.clip(self.spec.get("obstacle_restitution", 0.6), 0.0, 1.0))
        drag_tau = max(dt, float(self.spec.get("obstacle_drag_tau", 2.0)))
        drag_beta = float(np.clip(dt / drag_tau, 0.0, 1.0))

        base_bg = self._obs_bind_ctx["base_bg"]
        base_vortices = self._obs_bind_ctx["base_vortices"]
        protected = self._obs_bind_ctx["protected_points"]
        boat_r = self._obs_bind_ctx["robot_radius"]
        visit_r = self._obs_bind_ctx["visit_radius"]
        w_map, h_map = float(self.map_size[0]), float(self.map_size[1])

        mov_idx = np.flatnonzero(self._obs_movable)
        stat_idx = np.flatnonzero(~self._obs_movable)
        radii = self._obs_radii
        alphas = self._obs_alphas
        masses = np.maximum(1.0, radii ** 2)
        buf = 2.5  # 受保护点安全圈光滑排斥缓冲带宽度（m）
        vel_state = self._obs_state_vel

        for k in range(start_k, end_k):
            t_k = k * dt
            pos_cur = self._obs_pos_table[k].copy()
            dom = self.evaluate(t_k, base_bg, base_vortices)
            cur_vel = self._eval_current_at_points(pos_cur[mov_idx], dom["background_current"], dom["vortices"])
            vel_target = cur_vel * alphas[mov_idx, None]
            t_sp = np.linalg.norm(vel_target, axis=1)
            over_t = t_sp > max_sp
            if np.any(over_t):
                vel_target[over_t] *= (max_sp / t_sp[over_t])[:, None]

            # 1. 水动力平流弛豫（保留反弹惯性）+ 受保护点安全圈外推
            for loc_i, i in enumerate(mov_idx):
                v = (1.0 - drag_beta) * vel_state[i] + drag_beta * vel_target[loc_i]
                p = pos_cur[i]
                ri = float(radii[i])
                if len(protected) > 0:
                    safe_pt = ri + boat_r + visit_r + keep_margin
                    diff = p[None, :] - protected
                    dists = np.linalg.norm(diff, axis=1)
                    for j in np.flatnonzero(dists < safe_pt + buf):
                        d = float(dists[j])
                        n_vec = diff[j] / max(d, 1e-6) if d > 1e-6 else np.array([1.0, 0.0])
                        vn = float(np.dot(v, n_vec))
                        if vn < 0.0:
                            v = v - (1.0 + restitution) * vn * n_vec
                        if d < safe_pt:
                            v = v + min(max_sp, (safe_pt - d) / dt) * n_vec
                sp = float(np.linalg.norm(v))
                if sp > max_sp > 1e-9:
                    v = v * (max_sp / sp)
                vel_state[i] = v

            # 2. 预推进位置
            pos_nxt = pos_cur.copy()
            pos_nxt[mov_idx] = pos_cur[mov_idx] + vel_state[mov_idx] * dt

            # 3. 两轮刚体弹性碰撞求解（边界刚性墙 + 静态岛礁 + 漂移障碍互碰 + 受保护点兜底）
            for _ in range(2):
                # 3a. 漂移障碍 vs 边界刚性墙弹性碰撞
                for i in mov_idx:
                    ri = float(radii[i])
                    if pos_nxt[i, 0] < ri:
                        pos_nxt[i, 0] = ri
                        if vel_state[i, 0] < 0.0:
                            vel_state[i, 0] = -restitution * vel_state[i, 0]
                    elif pos_nxt[i, 0] > w_map - ri:
                        pos_nxt[i, 0] = max(ri, w_map - ri)
                        if vel_state[i, 0] > 0.0:
                            vel_state[i, 0] = -restitution * vel_state[i, 0]
                    if pos_nxt[i, 1] < ri:
                        pos_nxt[i, 1] = ri
                        if vel_state[i, 1] < 0.0:
                            vel_state[i, 1] = -restitution * vel_state[i, 1]
                    elif pos_nxt[i, 1] > h_map - ri:
                        pos_nxt[i, 1] = max(ri, h_map - ri)
                        if vel_state[i, 1] > 0.0:
                            vel_state[i, 1] = -restitution * vel_state[i, 1]

                # 3b. 漂移障碍 vs 静态岛礁（无限质量刚体圆）弹性碰撞
                if len(stat_idx) > 0:
                    stat_pos = pos_cur[stat_idx]
                    for i in mov_idx:
                        ri = float(radii[i])
                        diff_s = pos_nxt[i][None, :] - stat_pos
                        dists_s = np.linalg.norm(diff_s, axis=1)
                        min_d = ri + radii[stat_idx] + 0.1
                        for loc_s in np.flatnonzero(dists_s < min_d):
                            d = float(dists_s[loc_s])
                            n_vec = diff_s[loc_s] / max(d, 1e-6) if d > 1e-6 else np.array([1.0, 0.0])
                            pos_nxt[i] = stat_pos[loc_s] + n_vec * float(min_d[loc_s])
                            vn = float(np.dot(vel_state[i], n_vec))
                            if vn < 0.0:
                                vel_state[i] = vel_state[i] - (1.0 + restitution) * vn * n_vec

                # 3c. 漂移障碍 vs 漂移障碍（有限质量刚体圆盘）弹性碰撞
                n_mov = len(mov_idx)
                for a in range(n_mov):
                    ia = int(mov_idx[a])
                    for b in range(a + 1, n_mov):
                        ib = int(mov_idx[b])
                        diff_ab = pos_nxt[ia] - pos_nxt[ib]
                        d = float(np.linalg.norm(diff_ab))
                        min_ab = float(radii[ia] + radii[ib] + 0.1)
                        if d < min_ab:
                            n_vec = diff_ab / max(d, 1e-6) if d > 1e-6 else np.array([1.0, 0.0])
                            inv_ma = 1.0 / float(masses[ia])
                            inv_mb = 1.0 / float(masses[ib])
                            inv_sum = inv_ma + inv_mb
                            pen = min_ab - d
                            pos_nxt[ia] += n_vec * (pen * (inv_ma / inv_sum))
                            pos_nxt[ib] -= n_vec * (pen * (inv_mb / inv_sum))
                            v_rel_n = float(np.dot(vel_state[ia] - vel_state[ib], n_vec))
                            if v_rel_n < 0.0:
                                j_imp = -(1.0 + restitution) * v_rel_n / inv_sum
                                vel_state[ia] += (j_imp * inv_ma) * n_vec
                                vel_state[ib] -= (j_imp * inv_mb) * n_vec

                # 3d. 受保护点硬兜底与边界重投影
                for i in mov_idx:
                    ri = float(radii[i])
                    if len(protected) > 0:
                        safe_pt = ri + boat_r + visit_r + keep_margin
                        diff2 = pos_nxt[i][None, :] - protected
                        dists2 = np.linalg.norm(diff2, axis=1)
                        for j in np.flatnonzero(dists2 < safe_pt):
                            d = float(dists2[j])
                            n_vec = diff2[j] / max(d, 1e-6) if d > 1e-6 else np.array([1.0, 0.0])
                            pos_nxt[i] = protected[j] + n_vec * safe_pt
                            vn = float(np.dot(vel_state[i], n_vec))
                            if vn < 0.0:
                                vel_state[i] = vel_state[i] - (1.0 + restitution) * vn * n_vec
                    pos_nxt[i, 0] = float(np.clip(pos_nxt[i, 0], ri, max(ri, w_map - ri)))
                    pos_nxt[i, 1] = float(np.clip(pos_nxt[i, 1], ri, max(ri, h_map - ri)))

            # 4. 速度与步长硬限速（确保 ||p_new - p|| / dt <= max_sp 且仍在合法边界内）
            for i in mov_idx:
                sp = float(np.linalg.norm(vel_state[i]))
                if sp > max_sp > 1e-9:
                    vel_state[i] *= (max_sp / sp)
                step_disp = pos_nxt[i] - pos_cur[i]
                step_dist = float(np.linalg.norm(step_disp))
                max_step = max_sp * dt
                if step_dist > max_step > 1e-12:
                    pos_nxt[i] = pos_cur[i] + step_disp * (max_step / step_dist)

            self._obs_pos_table[k + 1] = pos_nxt
            self._obs_vel_table[k] = (pos_nxt - pos_cur) / dt
        self._obs_vel_table[end_k] = self._obs_vel_table[max(0, end_k - 1)]

    def evaluate_obstacles_arrays(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """快速返回时刻 t 所有障碍物的 (pos (M,2), vel (M,2), radii (M,))，用于子步碰撞检测零对象分配。"""
        assert self.has_moving_obstacles and self._obs_pos_table is not None and self._obs_vel_table is not None
        assert self._obs_radii is not None
        t = max(0.0, float(t))
        if self._obs_arr_cache_t is not None and abs(t - self._obs_arr_cache_t) <= 1e-12 and self._obs_arr_cache is not None:
            return self._obs_arr_cache
        u = t / self._obs_dt
        k = int(math.floor(u))
        max_k = self._obs_pos_table.shape[0] - 2
        if k > max_k:
            old_n = self._obs_pos_table.shape[0] - 1
            new_n = max(k + 128, old_n + 128)
            n_obs = self._obs_pos_table.shape[1]
            new_pos = np.zeros((new_n + 1, n_obs, 2), dtype=np.float64)
            new_vel = np.zeros((new_n + 1, n_obs, 2), dtype=np.float64)
            new_pos[: old_n + 1] = self._obs_pos_table
            new_vel[: old_n + 1] = self._obs_vel_table
            self._obs_pos_table = new_pos
            self._obs_vel_table = new_vel
            self._integrate_obstacle_steps(old_n, new_n)
        frac = u - k
        pos = (1.0 - frac) * self._obs_pos_table[k] + frac * self._obs_pos_table[k + 1]
        vel = self._obs_vel_table[k]
        res = (pos, vel, self._obs_radii)
        self._obs_arr_cache_t = t
        self._obs_arr_cache = res
        return res

    def evaluate_obstacles(self, t: float) -> list[tuple[float, float, float, bool, float, float]]:
        """返回时刻 t 所有障碍物的 (x, y, radius, movable, vx, vy)，复杂度 O(M)。"""
        if not self.has_moving_obstacles or self._obs_pos_table is None or self._obs_vel_table is None:
            return []
        t = max(0.0, float(t))
        if self._obs_cache_t is not None and abs(t - self._obs_cache_t) <= 1e-12 and self._obs_cache_list is not None:
            return self._obs_cache_list
        pos, vel, radii = self.evaluate_obstacles_arrays(t)
        assert self._obs_movable is not None
        result = [
            (
                float(pos[i, 0]),
                float(pos[i, 1]),
                float(radii[i]),
                bool(self._obs_movable[i]),
                float(vel[i, 0]),
                float(vel[i, 1]),
            )
            for i in range(len(radii))
        ]
        self._obs_cache_t = t
        self._obs_cache_list = result
        return result

    def export_spec(self) -> dict[str, Any]:
        """导出可写入 get_scene() 的独立字典副本，支持跨进程 100% 精确重建。"""
        return copy.deepcopy(self.spec)

    def severity(self, t: float) -> float:
        return severity_at(
            self.spec["pattern"],
            float(t),
            scale=self.spec["severity_scale"],
            stages=self.spec["stages"],
            ramp=self.spec["ramp_seconds"],
        )

    def evaluate(self, t: float, base_bg: np.ndarray, base_vortices: list) -> dict[str, Any]:
        """计算物理时刻 t 的完整海流、涡旋及动力学/感知外生状态。"""
        t = max(0.0, float(t))
        if self._cache_t is not None and abs(t - self._cache_t) <= 1e-12 and self._cache_state is not None:
            return self._cache_state
        s = self.severity(t)
        # 1. 时变背景流（支持随 s(t) 增强/旋转以及随时间 t 的连续潮汐调制与平滑旋转）
        amp_osc = 0.0
        if self.spec["bg_amp_osc_amp"] != 0.0 and self.spec["bg_amp_osc_period"] > 1e-6:
            osc_omega = 2.0 * math.pi / self.spec["bg_amp_osc_period"]
            amp_osc = self.spec["bg_amp_osc_amp"] * math.sin(osc_omega * t + self.spec["bg_amp_osc_phase"])
        amp_scale = max(0.0, 1.0 + self.spec["bg_amp_gain"] * s + amp_osc)
        rot = self.spec["bg_rot_rad"] * s + self.spec["bg_rot_rate"] * t
        c, sn = math.cos(rot), math.sin(rot)
        rot_mat = np.array([[c, -sn], [sn, c]], dtype=np.float64)
        bg = amp_scale * (rot_mat @ np.asarray(base_bg, dtype=np.float64))
        bg = bg + s * np.asarray(self.spec["bg_additive"], dtype=np.float64)
        if self.spec["gust_amp"] > 0.0 and self.spec["gust_period"] > 1e-6:
            omega = 2.0 * math.pi / self.spec["gust_period"]
            phase = omega * t + self.spec["gust_phase"]
            gust = (self.spec["gust_amp"] * (0.25 + 0.75 * s)) * np.array([math.cos(phase), math.sin(phase)])
            bg = bg + gust
        speed = float(np.linalg.norm(bg))
        max_sp = float(self.spec["bg_max_speed"])
        if speed > max_sp > 1e-9:
            bg = bg * (max_sp / speed)

        # 2. 涡旋平流漂移与强度演化
        drift_int = self._fast_drift_integral(t)
        pulse_omega = (
            2.0 * math.pi / self.spec["vortex_pulse_period"]
            if self.spec["vortex_pulse_period"] > 1e-6
            else 0.0
        )
        evolved_vortices = []
        w_map, h_map = float(self.map_size[0]), float(self.map_size[1])
        for idx, vortex in enumerate(base_vortices):
            margin = float(vortex.core_radius) + 4.0
            vx, vy = float(self.vortex_drifts[idx, 0]), float(self.vortex_drifts[idx, 1])
            nx = _triangle_reflect(vortex.x + vx * drift_int, margin, max(margin + 1.0, w_map - margin))
            ny = _triangle_reflect(vortex.y + vy * drift_int, margin, max(margin + 1.0, h_map - margin))
            pulse = (
                self.spec["vortex_pulse_amp"] * math.sin(pulse_omega * t + float(self.vortex_phases[idx]))
                if self.spec["vortex_pulse_amp"] > 0.0
                else 0.0
            )
            edge_sp = float(vortex.edge_speed) * (1.0 + self.spec["vortex_edge_gain"] * s + pulse)
            edge_sp = float(np.clip(edge_sp, self.spec["vortex_min_edge_speed"], self.spec["vortex_max_edge_speed"]))
            evolved_vortices.append((nx, ny, float(vortex.core_radius), edge_sp, bool(vortex.clockwise)))

        # 3. 本体动力学与感知调制（纯海洋模式下恒为 1.0 / 0.0）
        min_eff = float(self.spec["min_thruster_eff"])
        eff_l = float(np.clip(1.0 - self.spec["left_thruster_drop"] * s, min_eff, 1.0))
        eff_r = float(np.clip(1.0 - self.spec["right_thruster_drop"] * s, min_eff, 1.0))
        damp = float(np.clip(1.0 + self.spec["damping_gain"] * s, 0.7, 2.5))
        noise_scale = float(np.clip(1.0 + self.spec["sensor_noise_gain"] * s, 1.0, 6.0))
        spike_prob = float(np.clip(self.spec["sensor_spike_prob_gain"] * s, 0.0, 0.25))

        state = {
            "t": t,
            "severity": float(s),
            "background_current": bg,
            "vortices": evolved_vortices,
            "thruster_efficiency": (eff_l, eff_r),
            "damping_scale": damp,
            "sensor_noise_scale": noise_scale,
            "sensor_spike_prob": spike_prob,
            "sensor_spike_std": float(self.spec["sensor_spike_std"]),
        }
        self._cache_t = t
        self._cache_state = state
        return state
