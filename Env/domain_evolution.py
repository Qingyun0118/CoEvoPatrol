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


VALID_PATTERNS = ("static", "gradual", "sudden", "joint", "recurrent", "constant")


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
    if pattern == "constant":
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

    采用固定 1s 步长复合梯形求积，保证对于任意时刻 t 结果严格确定、与仿真步长无关且光滑连续。
    """
    t = max(0.0, float(t))
    if t <= 1e-9:
        return 0.0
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
    "bg_rot_rad": 0.0,           # 背景流方向随 s(t) 旋转角度（rad）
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
                "vortex_pulse_period", "vortex_min_edge_speed", "vortex_max_edge_speed",
                "min_thruster_eff", "sensor_spike_std"):
        val = merged[key]
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val) or float(val) < 0:
            raise ValueError(f"domain_evolution.{key} 必须为非负有限数")
        merged[key] = float(val)
    for key in ("bg_amp_gain", "bg_rot_rad", "gust_amp", "gust_phase",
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
        self.spec["vortex_drifts"] = self.vortex_drifts.tolist()
        self.spec["vortex_phases"] = self.vortex_phases.tolist()
        # 缓存上次时间求值，避免同一物理子步内多次重复计算
        self._cache_t: float | None = None
        self._cache_state: dict[str, Any] | None = None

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
        # 1. 时变背景流
        amp_scale = max(0.0, 1.0 + self.spec["bg_amp_gain"] * s)
        rot = self.spec["bg_rot_rad"] * s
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
        drift_int = _integrated_drift_factor(
            self.spec["pattern"],
            t,
            scale=self.spec["severity_scale"],
            stages=self.spec["stages"],
            ramp=self.spec["ramp_seconds"],
            base_rate=self.spec["vortex_drift_base_rate"],
            sev_rate=self.spec["vortex_drift_sev_rate"],
        )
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
