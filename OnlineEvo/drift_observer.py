"""因果动力学与流场漂移推断器（基于公开名义 WAM-V 参数，零环境特权信息）。

核心职责：
  1. 向量化名义 WAM-V 动力学前向积分（既用于单步预测残差辨识，也供控制层短视界安全 rollout 复用）；
  2. 多速率 5-成员指数平滑集合，因果分离：
     - 加性速度/外扰残差 r̄_t 与不确定性 σ_{r,t}；
     - 乘性推力/动力学有效性 h̄_t（识别推进器衰减与水动力阻尼漂移）；
     - 局部海流持续创新 g_t^{flow}（抑制单步噪声，识别海流增强/转向）；
     - 传感器可见障碍接近风险 R_t^{obs}（仅来自 obs["obstacles"]）。
  3. 输出指数平滑的物理漂移分数 d_t^m，满足单步孤立异常扰动按 α(1-α)^j 几何衰减性质。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


# 公开名义 WAM-V 标称物理参数（与 Env/env.py 中 Robot 标称值一致，非隐藏环境参数）
WAMV_DT = 0.05
WAMV_SUBSTEPS = 10
WAMV_LENGTH = 5.0
WAMV_WIDTH = 2.5
WAMV_RADIUS = float(math.hypot(WAMV_LENGTH, WAMV_WIDTH) / 2.0)
WAMV_MIN_THRUST = -500.0
WAMV_MAX_THRUST = 1000.0
WAMV_M = 400.0
WAMV_IZZ = 450.0
WAMV_M_DIAG = np.array([WAMV_M - 20.0, WAMV_M, WAMV_IZZ + 980.0], dtype=np.float64)  # [380, 400, 1430]
WAMV_D_DIAG = np.array([100.0, 100.0, 980.0], dtype=np.float64)


def parse_ego_state(obs: dict[str, Any]) -> dict[str, Any]:
    """从标准环境观测字典中因果还原当前物理状态（仅使用合法 obs 字段）。"""
    ego = np.asarray(obs["ego"], dtype=np.float64)
    cur_body = np.asarray(obs["current"], dtype=np.float64).reshape(2)
    target_body = np.asarray(obs["target"], dtype=np.float64).reshape(2)
    x, y = float(ego[0]), float(ego[1])
    sin_th, cos_th = float(ego[2]), float(ego[3])
    theta = float(math.atan2(sin_th, cos_th)) % (2.0 * math.pi)
    rot = np.array([[cos_th, -sin_th], [sin_th, cos_th]], dtype=np.float64)
    v_ground_body = ego[4:6].copy()
    v_rel_body = v_ground_body - cur_body
    v_ground_world = rot @ v_ground_body
    v_rel_world = rot @ v_rel_body
    cur_world = rot @ cur_body
    target_world = np.array([x, y], dtype=np.float64) + rot @ target_body
    return {
        "x": x,
        "y": y,
        "pos": np.array([x, y], dtype=np.float64),
        "theta": theta,
        "sin_th": sin_th,
        "cos_th": cos_th,
        "rot": rot,
        "v_ground_body": v_ground_body,
        "v_rel_body": v_rel_body,
        "v_ground_world": v_ground_world,
        "v_rel_world": v_rel_world,
        "yaw_rate": float(ego[6]),
        "left_thrust": float(ego[7]),
        "right_thrust": float(ego[8]),
        "cur_body": cur_body,
        "cur_world": cur_world,
        "target_body": target_body,
        "target_world": target_world,
    }


def nominal_wamv_rollout(
    state: dict[str, Any],
    actions: np.ndarray,
    *,
    horizon: int = 1,
    substeps: int = 5,
    residual_vel: np.ndarray | None = None,
    effectiveness: np.ndarray | None = None,
    map_size: tuple[float, float] = (200.0, 200.0),
) -> dict[str, np.ndarray]:
    """批量向量化名义 WAM-V 前向动力学积分（支持多候选动作 × 多集合成员）。

    Args:
        state: parse_ego_state(obs) 返回的初始状态字典。
        actions: 形状 (B, 2) 的首步归一化动作；当 horizon > 1 时，首步执行 actions，
            后续步维持首步更新后的推力（即动作增量置 0，反映当前推力趋势）。
        horizon: 控制步前瞻视界（每控制步 0.5 s）。
        substeps: 每控制步内部积分分步数（默认 5，即 dt=0.1 s，兼顾精度与毫秒级速度）。
        residual_vel: 可选形状 (B, 2) 的世界系加性速度残差（m/s）。
        effectiveness: 可选形状 (B,) 的推进有效性系数。
        map_size: 地图尺寸，用于位置裁剪一致性。

    Returns:
        包含逐控制步轨迹 pos_traj (B, H, 2)、末态 pos/theta/v_rel_world/v_ground_world/yaw_rate/thrusts。
    """
    act = np.clip(np.asarray(actions, dtype=np.float64).reshape(-1, 2), -1.0, 1.0)
    b = act.shape[0]
    h = max(1, int(horizon))
    n_sub = max(1, int(substeps))
    dt = (WAMV_DT * WAMV_SUBSTEPS) / float(n_sub)

    x = np.full(b, state["x"], dtype=np.float64)
    y = np.full(b, state["y"], dtype=np.float64)
    theta = np.full(b, state["theta"], dtype=np.float64)
    vr_wx = np.full(b, state["v_rel_world"][0], dtype=np.float64)
    vr_wy = np.full(b, state["v_rel_world"][1], dtype=np.float64)
    r = np.full(b, state["yaw_rate"], dtype=np.float64)
    tl = np.full(b, state["left_thrust"], dtype=np.float64)
    tr = np.full(b, state["right_thrust"], dtype=np.float64)

    cur_x = np.full(b, state["cur_world"][0], dtype=np.float64)
    cur_y = np.full(b, state["cur_world"][1], dtype=np.float64)
    if residual_vel is not None:
        res = np.asarray(residual_vel, dtype=np.float64).reshape(b, 2)
        cur_x = cur_x + res[:, 0]
        cur_y = cur_y + res[:, 1]
    eff = np.ones(b, dtype=np.float64) if effectiveness is None else np.clip(
        np.asarray(effectiveness, dtype=np.float64).reshape(b), 0.35, 1.5
    )

    m0, m1, m2 = WAMV_M_DIAG
    d0, d1, d2 = WAMV_D_DIAG
    max_x = float(map_size[0]) - WAMV_RADIUS
    max_y = float(map_size[1]) - WAMV_RADIUS

    pos_traj = np.empty((b, h, 2), dtype=np.float64)
    theta_traj = np.empty((b, h), dtype=np.float64)

    for step_idx in range(h):
        for sub in range(n_sub):
            vg_wx = vr_wx + cur_x
            vg_wy = vr_wy + cur_y
            x = np.clip(x + vg_wx * dt, WAMV_RADIUS, max_x)
            y = np.clip(y + vg_wy * dt, WAMV_RADIUS, max_y)
            theta = (theta + r * dt) % (2.0 * math.pi)
            if sub == 0 and step_idx == 0:
                tl = np.clip(tl + act[:, 0] * 500.0, WAMV_MIN_THRUST, WAMV_MAX_THRUST)
                tr = np.clip(tr + act[:, 1] * 500.0, WAMV_MIN_THRUST, WAMV_MAX_THRUST)
            c = np.cos(theta)
            s = np.sin(theta)
            # 世界系转艇体系
            u_r = c * vr_wx + s * vr_wy
            v_r = -s * vr_wx + c * vr_wy
            u = c * vg_wx + s * vg_wy
            v = -s * vg_wx + c * vg_wy
            fl = tl * eff
            fr = tr * eff
            tau_x = fl + fr
            tau_r = (fl - fr) * (WAMV_WIDTH * 0.5)
            rhs_u = WAMV_M * r * v - (d0 + 150.0 * np.abs(u_r)) * u_r + tau_x
            rhs_v = -WAMV_M * r * u + 20.0 * u_r * r - (d1 + 150.0 * np.abs(v_r)) * v_r
            rhs_r = -20.0 * u_r * v_r - (d2 + 950.0 * np.abs(r)) * r + tau_r
            u_r = u_r + (rhs_u / m0) * dt
            v_r = v_r + (rhs_v / m1) * dt
            r = r + (rhs_r / m2) * dt
            vr_wx = c * u_r - s * v_r
            vr_wy = s * u_r + c * v_r
        pos_traj[:, step_idx, 0] = x
        pos_traj[:, step_idx, 1] = y
        theta_traj[:, step_idx] = theta

    vg_wx = vr_wx + cur_x
    vg_wy = vr_wy + cur_y
    return {
        "pos_traj": pos_traj,
        "theta_traj": theta_traj,
        "pos": np.stack([x, y], axis=1),
        "theta": theta,
        "v_rel_world": np.stack([vr_wx, vr_wy], axis=1),
        "v_ground_world": np.stack([vg_wx, vg_wy], axis=1),
        "yaw_rate": r,
        "left_thrust": tl,
        "right_thrust": tr,
    }


def compute_observable_obstacle_risk(obs: dict[str, Any]) -> tuple[float, float]:
    """仅依据传感器可见障碍观测计算局部障碍风险 R_t^obs ∈ [0, 1.5] 及最近可见净空（m）。"""
    mask = np.asarray(obs["obstacle_mask"], dtype=np.int8)
    valid = np.flatnonzero(mask > 0)
    if len(valid) == 0:
        return 0.0, 20.0
    rows = np.asarray(obs["obstacles"], dtype=np.float64)[valid]
    rel_xy = rows[:, :2]
    rad = rows[:, 4]
    dist = np.hypot(rel_xy[:, 0], rel_xy[:, 1])
    clear = dist - rad - WAMV_RADIUS
    min_clear = float(np.min(clear))

    # 结合艇体系对地速度计算接近率（朝向障碍运动时风险更高）
    ego = np.asarray(obs["ego"], dtype=np.float64)
    v_body = ego[4:6]
    unit_to_obs = rel_xy / np.maximum(dist[:, None], 1e-6)
    closing = np.maximum(0.0, np.sum(unit_to_obs * v_body[None, :], axis=1))

    # 10m 内开始线性/二次抬升风险；接近率放大风险权重
    prox = np.clip((10.0 - clear) / 10.0, 0.0, 1.25)
    closing_boost = 1.0 + 0.35 * np.clip(closing / 2.5, 0.0, 1.0)
    risk = float(np.clip(np.max(prox * prox * closing_boost) * 1.15, 0.0, 1.5))
    return risk, min_clear


class CausalDriftObserver:
    """多速率集合因果漂移推断器（仅依赖合法观测序列，不含任何特权标签）。"""

    def __init__(
        self,
        *,
        ensemble_rates: tuple[float, ...] = (0.06, 0.10, 0.16, 0.24, 0.35),
        window: int = 20,
        flow_slow_alpha: float = 0.04,
        flow_fast_alpha: float = 0.22,
    ):
        self.rates = np.asarray(ensemble_rates, dtype=np.float64)
        self.num_members = len(self.rates)
        self.window = max(4, int(window))
        self.alpha_w = float(np.clip(2.0 / float(self.window), 0.035, 0.22))
        self.flow_slow_alpha = float(flow_slow_alpha)
        self.flow_fast_alpha = float(flow_fast_alpha)
        self.reset(keep_state=False)

    def reset(self, *, keep_state: bool = False) -> None:
        """重置内部状态；keep_state=True 用于长时连续部署。

        跨航次连续部署时仅持久化本体推进/动力学效能估计 h_ens（同一艘艇的机械特性跨航次延续），
        而局部海域流速基线 flow_slow/flow_fast 与空间瞬时残差 r_ens 在切换新海域时重新初始化，
        避免不同随机海域之间的起点海流差异被误判为瞬时流场突变。
        """
        self._last_state: dict[str, Any] | None = None
        if not (keep_state and hasattr(self, "h_ens")):
            self.h_ens = np.ones((self.num_members,), dtype=np.float64)
        self.r_ens = np.zeros((self.num_members, 2), dtype=np.float64)
        self.yaw_res_ens = np.zeros((self.num_members,), dtype=np.float64)
        self.flow_slow: np.ndarray | None = None
        self.flow_fast: np.ndarray | None = None
        self.flow_innov_ema = 0.0
        self.d_m_inst = 0.0
        self.d_m = 0.0
        self.obs_risk = 0.0
        self.min_clear_obs = 20.0
        self.step_count = 0

    def observe_initial(self, obs: dict[str, Any]) -> dict[str, Any]:
        """回合初始观测登记，不产生伪残差跳变。"""
        st = parse_ego_state(obs)
        self._last_state = st
        if self.flow_slow is None:
            self.flow_slow = st["cur_world"].copy()
            self.flow_fast = st["cur_world"].copy()
        self.obs_risk, self.min_clear_obs = compute_observable_obstacle_risk(obs)
        return self.snapshot()

    def update(self, prev_obs: dict[str, Any], action: np.ndarray, next_obs: dict[str, Any],
               map_size: tuple[float, float] = (200.0, 200.0)) -> dict[str, Any]:
        """利用一步因果转移 (prev_obs, action -> next_obs) 更新漂移集合估计。"""
        prev_st = parse_ego_state(prev_obs)
        next_st = parse_ego_state(next_obs)
        self._last_state = next_st
        self.step_count += 1

        # 1. 名义 WAM-V 一步预测（标称效能=1.0，用于无偏解耦辨识乘性推进有效性）
        act_arr = np.asarray(action, dtype=np.float64).reshape(1, 2)
        pred = nominal_wamv_rollout(
            prev_st,
            act_arr,
            horizon=1,
            substeps=WAMV_SUBSTEPS,
            map_size=map_size,
        )
        pred_vr_w = pred["v_rel_world"][0]
        pred_tl = float(pred["left_thrust"][0])
        pred_tr = float(pred["right_thrust"][0])

        # 2. 乘性推进/动力学有效性辨识（投影到艇体纵轴并补偿非线性阻尼灵敏度，无偏解耦本体效能）
        dt_ctrl = WAMV_DT * WAMV_SUBSTEPS  # 0.5 s
        cos_n, sin_n = next_st["cos_th"], next_st["sin_th"]
        pred_u_r = cos_n * pred_vr_w[0] + sin_n * pred_vr_w[1]
        act_u_r = float(next_st["v_rel_body"][0])
        net_thrust = pred_tl + pred_tr
        du_thrust = (net_thrust / WAMV_M_DIAG[0]) * dt_ctrl
        if abs(du_thrust) >= 0.25:
            u_mid = 0.5 * (abs(float(prev_st["v_rel_body"][0])) + abs(pred_u_r))
            gamma_d = ((WAMV_D_DIAG[0] + 300.0 * u_mid) / WAMV_M_DIAG[0]) * dt_ctrl
            damp_sens = (1.0 - math.exp(-gamma_d)) / gamma_d if gamma_d > 1e-4 else 1.0
            eff_du = du_thrust * damp_sens
            h_inst = float(np.clip(1.0 + (act_u_r - pred_u_r) / eff_du, 0.45, 1.35))
            # 当同时发生剧烈转弯时略微放缓有效性更新以防非线性耦合污染
            yaw_weight = 1.0 / (1.0 + 1.5 * abs(next_st["yaw_rate"]))
            eff_rates = self.rates * (0.75 * yaw_weight)
            self.h_ens = (1.0 - eff_rates) * self.h_ens + eff_rates * h_inst

        # 3. 以辨识后的推进效能 h̄_t 重做一步前向预测，提取扣除效能衰减后的净加性速度残差，
        #    避免候选 rollout 同时施加 (r̄_t, h̄_t) 时对推进衰减进行重复补偿。
        h_bar_now = float(np.mean(self.h_ens))
        if abs(h_bar_now - 1.0) > 1e-3:
            pred_eff = nominal_wamv_rollout(
                prev_st,
                act_arr,
                horizon=1,
                substeps=WAMV_SUBSTEPS,
                effectiveness=np.array([h_bar_now], dtype=np.float64),
                map_size=map_size,
            )
        else:
            pred_eff = pred
        pred_pos = pred_eff["pos"][0]
        pred_vg_w = pred_eff["v_ground_world"][0]
        pred_r = float(pred_eff["yaw_rate"][0])

        pos_err_vel = (next_st["pos"] - pred_pos) / dt_ctrl
        vel_err = next_st["v_ground_world"] - pred_vg_w
        # 结合位移均值与末态速度残差，抑制单步噪声并捕捉外流突变
        raw_r = np.clip(0.55 * vel_err + 0.45 * pos_err_vel, -2.5, 2.5)
        raw_yaw_res = float(np.clip(next_st["yaw_rate"] - pred_r, -1.5, 1.5))

        # 更新多速率净残差集合
        self.r_ens = (1.0 - self.rates[:, None]) * self.r_ens + self.rates[:, None] * raw_r[None, :]
        self.yaw_res_ens = (1.0 - self.rates) * self.yaw_res_ens + self.rates * raw_yaw_res

        # 4. 局部海流持续创新（对比当前实测流速与慢速滑动基线）
        cur_w = next_st["cur_world"]
        if self.flow_slow is None:
            self.flow_slow = cur_w.copy()
            self.flow_fast = cur_w.copy()
        else:
            self.flow_fast = (1.0 - self.flow_fast_alpha) * self.flow_fast + self.flow_fast_alpha * cur_w
            self.flow_slow = (1.0 - self.flow_slow_alpha) * self.flow_slow + self.flow_slow_alpha * cur_w
        flow_delta = float(np.linalg.norm(self.flow_fast - self.flow_slow))
        flow_mag = float(np.linalg.norm(cur_w))
        # 同时感知“相对基线的突变”和“超常绝对强流（>0.75 m/s）”
        raw_flow_innov = float(np.clip(flow_delta / 0.65 + max(0.0, flow_mag - 0.75) / 1.10, 0.0, 1.0))
        self.flow_innov_ema = (1.0 - self.alpha_w) * self.flow_innov_ema + self.alpha_w * raw_flow_innov

        # 5. 可见障碍局部风险与综合可观测物理漂移分数 d_t^m
        self.obs_risk, self.min_clear_obs = compute_observable_obstacle_risk(next_obs)
        r_bar = np.mean(self.r_ens, axis=0)
        h_bar = float(np.mean(self.h_ens))
        self.d_m_inst = float(
            np.clip(
                0.70 * float(np.linalg.norm(r_bar))
                + 1.05 * abs(1.0 - h_bar)
                + 0.45 * self.flow_innov_ema,
                0.0,
                1.5,
            )
        )
        self.d_m = (1.0 - self.alpha_w) * self.d_m + self.alpha_w * self.d_m_inst
        return self.snapshot()

    def context_vector(self) -> np.ndarray:
        """构造 8 维归一化上下文向量 e_t ∈ R^8，直接输入 8×2 残差适配器。"""
        r_bar = np.mean(self.r_ens, axis=0)
        r_std = np.std(self.r_ens, axis=0)
        h_bar = float(np.mean(self.h_ens))
        return np.array(
            [
                float(np.clip(r_bar[0] / 1.5, -1.5, 1.5)),
                float(np.clip(r_bar[1] / 1.5, -1.5, 1.5)),
                float(np.clip(r_std[0] / 0.6, 0.0, 1.5)),
                float(np.clip(r_std[1] / 0.6, 0.0, 1.5)),
                float(np.clip(1.0 - h_bar, -0.5, 0.8)),
                float(np.clip(self.obs_risk, 0.0, 1.5)),
                float(np.clip(self.flow_innov_ema, 0.0, 1.0)),
                1.0,
            ],
            dtype=np.float64,
        )

    def snapshot(self) -> dict[str, Any]:
        """返回只含合法因果推断量的状态快照，供控制适配器与决策协同演化器读取。"""
        r_bar = np.mean(self.r_ens, axis=0)
        r_std = np.std(self.r_ens, axis=0)
        h_bar = float(np.mean(self.h_ens))
        h_std = float(np.std(self.h_ens))
        return {
            "r_bar": r_bar.copy(),
            "r_std": r_std.copy(),
            "r_ens": self.r_ens.copy(),
            "h_bar": h_bar,
            "h_std": h_std,
            "h_ens": self.h_ens.copy(),
            "yaw_res_bar": float(np.mean(self.yaw_res_ens)),
            "flow_innov": float(self.flow_innov_ema),
            "obs_risk": float(self.obs_risk),
            "min_clear_obs": float(self.min_clear_obs),
            "d_m_inst": float(self.d_m_inst),
            "d_m": float(self.d_m),
            "step_count": int(self.step_count),
        }
