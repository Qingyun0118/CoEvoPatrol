"""因果在线 WAM-V 3-DOF 物理残差辨识、微梦境动作补偿器与部署期在线适配包装器。

严格因果约束：
  - 仅读取单步可观测 ego 状态 (x, y, sinθ, cosθ, u, v, r, T_L, T_R)、当地流场 current 与 info 碰撞/损耗标志；
  - 绝不读取隐藏域演化参数 ood_tag / thruster_drop / damping_gain；
  - 标称海况下辨识值保持 [1.0, 1.0, 1.0]，死区保护保证对标称 TD3 零扰动；
  - 兼容 evaluator.py 的 prepare_episode / on_episode_start / on_step_end / keep_online_state 钩子。
"""

from __future__ import annotations

from collections import deque
import copy
import math
from typing import Any

import numpy as np


# WAM-V 标称物理常量（与 Env/env.py Robot 严格一致）
_DT = 0.05
_SUBSTEPS = 10
_M = 400.0
_INV_M0_DT = _DT / 380.0
_INV_M1_DT = _DT / 400.0
_INV_M2_DT = _DT / 1430.0
_HALF_WIDTH = 1.25
_MIN_THRUST = -500.0
_MAX_THRUST = 1000.0


def simulate_wamv_step(
    u_r0: float,
    v_r0: float,
    r0: float,
    theta0: float,
    cur_w: np.ndarray,
    t_l: float,
    t_r: float,
    *,
    eta_l: float = 1.0,
    eta_r: float = 1.0,
    damping_scale: float = 1.0,
    dmg_eff: float = 1.0,
    dmg_damp: float = 1.0,
) -> tuple[float, float, float, float]:
    """用标称 WAM-V 3-DOF 显式积分推进 1 个控制步（10 子步 = 0.5 s），返回末态艇体系 (u_r, v_r, r, theta)。"""
    c0, s0 = math.cos(theta0), math.sin(theta0)
    vrx = c0 * u_r0 - s0 * v_r0
    vry = s0 * u_r0 + c0 * v_r0
    r = float(r0)
    theta = float(theta0)
    cx, cy = float(cur_w[0]), float(cur_w[1])
    f_l = float(t_l) * float(dmg_eff) * float(eta_l)
    f_r = float(t_r) * float(dmg_eff) * float(eta_r)
    ds = float(dmg_damp) * float(damping_scale)

    for _ in range(_SUBSTEPS):
        vgx = vrx + cx
        vgy = vry + cy
        theta = (theta + r * _DT) % (2.0 * math.pi)
        c = math.cos(theta)
        s = math.sin(theta)
        u_r = c * vrx + s * vry
        v_r = -s * vrx + c * vry
        u = c * vgx + s * vgy
        v = -s * vgx + c * vgy

        rhs0 = _M * r * v - ds * (100.0 + 150.0 * abs(u_r)) * u_r + (f_l + f_r)
        rhs1 = -_M * r * u + 20.0 * u_r * r - ds * (100.0 + 150.0 * abs(v_r)) * v_r
        rhs2 = -20.0 * u_r * v_r - ds * (980.0 + 950.0 * abs(r)) * r + (f_l - f_r) * _HALF_WIDTH

        u_r_new = u_r + rhs0 * _INV_M0_DT
        v_r_new = v_r + rhs1 * _INV_M1_DT
        r = r + rhs2 * _INV_M2_DT
        vrx = c * u_r_new - s * v_r_new
        vry = s * u_r_new + c * v_r_new

    c_end, s_end = math.cos(theta), math.sin(theta)
    u_r_end = c_end * vrx + s_end * vry
    v_r_end = -s_end * vrx + c_end * vry
    return float(u_r_end), float(v_r_end), float(r), float(theta)


def _body_to_world(vec_b: np.ndarray, sin_th: float, cos_th: float) -> np.ndarray:
    return np.array(
        [cos_th * float(vec_b[0]) - sin_th * float(vec_b[1]),
         sin_th * float(vec_b[0]) + cos_th * float(vec_b[1])],
        dtype=np.float64,
    )


class OnlineWAMVSysID:
    """带遗忘因子的在线 3-DOF 物理残差 EKF/RLS 辨识器，实时追踪 [eta_L, eta_R, damping_scale]。"""

    def __init__(
        self,
        *,
        forgetting: float = 0.90,
        process_noise: float = 0.003,
        obs_noise_u: float = 0.07,
        obs_noise_r: float = 0.04,
        prior_pull: float = 0.015,
    ):
        self.forgetting = float(forgetting)
        self.process_noise = float(process_noise)
        self.obs_noise_u = float(obs_noise_u)
        self.obs_noise_r = float(obs_noise_r)
        self.prior_pull = float(prior_pull)
        self.reset()

    def reset(self) -> None:
        self.theta_hat = np.array([1.0, 1.0, 1.0], dtype=np.float64)  # [eta_L, eta_R, ds]
        self.cov = np.diag([0.04, 0.04, 0.06]).astype(np.float64)
        self.step_updates = 0
        self.flow_vol_ema = 0.0
        self.sensor_vol_ema = 0.0
        self.residual_norm_ema = 0.0
        self._innov_window: deque[tuple[float, float, float]] = deque(maxlen=10)
        self.innovation_median = 0.0
        self.innovation_bias = 0.0
        self.alpha_stress = 1.0
        self._last_cur_w: np.ndarray | None = None
        # 因果障碍追踪器状态：列表元素为 (p_est[2], v_est[2], rad, miss_age, coast_streak)
        self._obs_tracks: list[tuple[np.ndarray, np.ndarray, float, int, int]] = []

    def _refresh_stress_scale(self) -> None:
        """基于去毛刺多步非碰撞物理创新滑窗（W=10 中位数）与辨识偏移更新近场 Sigma 放大系数 alpha_stress。"""
        if len(self._innov_window) >= 3:
            arr = np.asarray(self._innov_window, dtype=np.float64)
            self.innovation_median = float(np.median(np.linalg.norm(arr, axis=1)))
            self.innovation_bias = float(np.linalg.norm(np.median(arr, axis=0)))
        else:
            self.innovation_median = 0.0
            self.innovation_bias = 0.0
        param_dev = (
            abs(float(self.theta_hat[0]) - 1.0)
            + abs(float(self.theta_hat[1]) - 1.0)
            + 0.5 * abs(float(self.theta_hat[2]) - 1.0)
        )
        # 标称死区保护：标称海况与单帧传感器毛刺下严格保持 alpha_stress == 1.0
        excess = (
            max(0.0, self.innovation_median - 1.0)
            + 0.5 * max(0.0, self.innovation_bias - 0.6)
            + 0.4 * max(0.0, param_dev - 0.18)
        )
        self.alpha_stress = float(np.clip(1.0 + 0.5 * excess, 1.0, 2.2))

    def get_state(self) -> dict[str, float]:
        return {
            "eta_left": float(self.theta_hat[0]),
            "eta_right": float(self.theta_hat[1]),
            "damping_scale": float(self.theta_hat[2]),
            "flow_volatility": float(self.flow_vol_ema),
            "sensor_volatility": float(self.sensor_vol_ema),
            "residual_norm": float(self.residual_norm_ema),
            "innovation_median": float(self.innovation_median),
            "innovation_bias": float(self.innovation_bias),
            "alpha_stress": float(self.alpha_stress),
            "updates": int(self.step_updates),
        }

    def soft_reset_for_new_voyage(self) -> None:
        """跨航次部署保留部分记忆但放大协方差，确保新工况或回归 nominal 时能迅速切换。"""
        self.cov = np.maximum(self.cov, np.diag([0.05, 0.05, 0.08]))
        # 轻微向标称回拉，避免上一航次故障锁死下一航次
        self.theta_hat = 0.7 * self.theta_hat + 0.3 * np.array([1.0, 1.0, 1.0], dtype=np.float64)
        self._innov_window.clear()
        self._refresh_stress_scale()
        self._last_cur_w = None
        self._obs_tracks = []

    def update(
        self,
        prev_obs: dict[str, Any],
        action: np.ndarray,
        next_obs: dict[str, Any],
        info: dict[str, Any],
    ) -> dict[str, float]:
        """根据单步真实转移执行一次因果 EKF/RLS 辨识更新。"""
        ego0 = np.asarray(prev_obs["ego"], dtype=np.float64)
        ego1 = np.asarray(next_obs["ego"], dtype=np.float64)
        cur0_b = np.asarray(prev_obs["current"], dtype=np.float64)
        cur1_b = np.asarray(next_obs["current"], dtype=np.float64)

        sin0, cos0 = float(ego0[2]), float(ego0[3])
        sin1, cos1 = float(ego1[2]), float(ego1[3])
        theta0 = math.atan2(sin0, cos0) % (2.0 * math.pi)
        cur0_w = _body_to_world(cur0_b, sin0, cos0)
        cur1_w = _body_to_world(cur1_b, sin1, cos1)

        # 更新海流突变波动指标
        if self._last_cur_w is not None:
            dc = float(np.linalg.norm(cur1_w - self._last_cur_w))
            self.flow_vol_ema = 0.85 * self.flow_vol_ema + 0.15 * min(dc * 4.0, 2.0)
        self._last_cur_w = cur1_w.copy()

        # 碰撞步、越界反弹步或瘫痪步不参与水动力辨识（避免弹性碰撞脉冲污染参数估计）
        if bool(info.get("step_collision", False)) or bool(info.get("paralyzed", False)):
            return self.get_state()
        if bool(info.get("out_of_bounds", False)):
            return self.get_state()

        u_r0 = float(ego0[4]) - float(cur0_b[0])
        v_r0 = float(ego0[5]) - float(cur0_b[1])
        r0 = float(ego0[6])
        u_r1 = float(ego1[4]) - float(cur1_b[0])
        v_r1 = float(ego1[5]) - float(cur1_b[1])
        r1 = float(ego1[6])

        # 实际施加的标称推力（扣除已知损伤因子，辨识纯外生 OOD 推力/阻尼偏移）
        t_l = float(ego1[7])
        t_r = float(ego1[8])
        dmg = float(info.get("damage", 0.0))
        dmg_eff = max(0.05, 1.0 - dmg)
        dmg_damp = 1.0 + 0.5 * dmg
        cur_mid = 0.5 * (cur0_w + cur1_w)

        # 空间流场梯度突变（穿越强涡核）时跳过本步参数辨识，避免把涡旋剪切误判为推力故障
        cur_shift = float(np.linalg.norm(cur1_w - cur0_w))
        if cur_shift > 0.28:
            return self.get_state()

        # 激励不足（推力过小且航速过低）时跳过更新防止不可观漂移
        if abs(t_l) + abs(t_r) < 80.0 and abs(u_r0) < 0.25 and abs(r0) < 0.05:
            return self.get_state()

        # 预测协方差膨胀（遗忘因子 + 过程噪声）
        P = self.cov / self.forgetting + np.diag([self.process_noise, self.process_noise, self.process_noise * 1.5])

        # 当前参数下的前向预测与数值雅可比（仅 4 次轻量 10 子步标量积分，耗时 ~0.05 ms）
        el, er, ds = float(self.theta_hat[0]), float(self.theta_hat[1]), float(self.theta_hat[2])
        u_pred, v_pred, r_pred, _ = simulate_wamv_step(
            u_r0, v_r0, r0, theta0, cur_mid, t_l, t_r,
            eta_l=el, eta_r=er, damping_scale=ds, dmg_eff=dmg_eff, dmg_damp=dmg_damp,
        )
        y_obs = np.array([u_r1, r1], dtype=np.float64)
        y_pred = np.array([u_pred, r_pred], dtype=np.float64)
        innov = y_obs - y_pred

        # 标准化 3-DOF 非碰撞物理创新写入去毛刺滑窗（仅由平滑中位数驱动近场应力扩展，免疫单帧毛刺）
        std_innov = (
            float(np.clip((u_r1 - u_pred) / 0.12, -8.0, 8.0)),
            float(np.clip((v_r1 - v_pred) / 0.12, -8.0, 8.0)),
            float(np.clip((r1 - r_pred) / 0.06, -8.0, 8.0)),
        )
        self._innov_window.append(std_innov)

        # 极大异常残差截断（防止未知强涡旋梯度单步突变拉爆估计）
        innov_norm = float(np.hypot(innov[0], innov[1] * 2.0))
        self.residual_norm_ema = 0.85 * self.residual_norm_ema + 0.15 * innov_norm
        if innov_norm > 1.2:
            innov = innov * (1.2 / innov_norm)

        eps = 1e-3
        H = np.zeros((2, 3), dtype=np.float64)
        for j in range(3):
            dp = np.zeros(3, dtype=np.float64)
            dp[j] = eps
            up, _, rp, _ = simulate_wamv_step(
                u_r0, v_r0, r0, theta0, cur_mid, t_l, t_r,
                eta_l=el + dp[0], eta_r=er + dp[1], damping_scale=ds + dp[2],
                dmg_eff=dmg_eff, dmg_damp=dmg_damp,
            )
            H[0, j] = (up - u_pred) / eps
            H[1, j] = (rp - r_pred) / eps

        # 空间流场梯度会略微扰动 u_r 观测，因此适度放大 u_r 量测噪声以稳住估计
        cur_shift = float(np.linalg.norm(cur1_w - cur0_w))
        r_u = (self.obs_noise_u + 0.5 * cur_shift) ** 2
        r_r = self.obs_noise_r ** 2
        R_mat = np.diag([r_u, r_r])

        S_mat = H @ P @ H.T + R_mat
        K_gain = P @ H.T @ np.linalg.inv(S_mat)
        theta_new = self.theta_hat + K_gain @ innov
        # 轻微标称先验回归，确保不可观方向（如无转向时的不对称度）平滑回标称
        theta_new = (1.0 - self.prior_pull) * theta_new + self.prior_pull * np.array([1.0, 1.0, 1.0])
        theta_new[0] = float(np.clip(theta_new[0], 0.35, 1.08))
        theta_new[1] = float(np.clip(theta_new[1], 0.35, 1.08))
        theta_new[2] = float(np.clip(theta_new[2], 0.85, 2.60))

        I3 = np.eye(3, dtype=np.float64)
        IKH = I3 - K_gain @ H
        self.cov = IKH @ P @ IKH.T + K_gain @ R_mat @ K_gain.T
        self.theta_hat = theta_new
        self.step_updates += 1
        self._refresh_stress_scale()
        return self.get_state()

    def filter_obstacle_spikes(self, obs: dict[str, Any]) -> dict[str, Any]:
        """纯因果 Alpha-Beta 障碍物运动学追踪与异常毛刺拦截器（零标称失真）。

        严格基于单步 0.5 s 物理位移上限与平滑漂移特性：
          - 正常海况（位移残差 <= 0.30 m 且未检测到高频传感器抖动）：100% 透传原始观测；
          - 中频感知噪声（0.30 < d <= 0.85 m 或已触发传感器异常告警）：位置与速度联合平滑；
          - 大幅毛刺跳变（0.85 < d < 9.5 m）：单步纯运动学外推拦截，彻底阻断 2.8 m 跳变污染策略与轨迹记忆；
          - 保留 1 帧短时失配记忆（miss_age <= 1），防止毛刺将近障暂时推出视野后丢失追踪。
        """
        mask = np.asarray(obs["obstacle_mask"], dtype=np.int8)
        rows = np.asarray(obs["obstacles"], dtype=np.float64)
        if not np.any(mask):
            # 老化未命中轨迹，最多保留 1 步以应对单帧漏检
            self._obs_tracks = [
                (p + v * 0.5, v, r, age + 1, 0)
                for (p, v, r, age, _) in self._obs_tracks
                if age < 1
            ]
            return obs

        ego = np.asarray(obs["ego"], dtype=np.float64)
        pos = ego[:2]
        sin_th, cos_th = float(ego[2]), float(ego[3])
        rot = np.array([[cos_th, -sin_th], [sin_th, cos_th]], dtype=np.float64)

        # 预测所有既有轨迹到当前时刻
        preds = [
            (p + v * 0.5, v, r, age, coast)
            for (p, v, r, age, coast) in self._obs_tracks
        ]
        used_tracks: set[int] = set()
        next_tracks: list[tuple[np.ndarray, np.ndarray, float, int, int]] = []

        filtered_rows = rows.copy()
        modified = False
        anomaly_hits = 0
        valid_indices = np.flatnonzero(mask)
        high_noise_mode = self.sensor_vol_ema >= 0.14

        for idx in valid_indices:
            rel_p = rows[idx, :2]
            rel_v = rows[idx, 2:4]
            rad = float(rows[idx, 4])
            wp = pos + rot @ rel_p
            wv = rot @ rel_v

            best_ti = -1
            best_d = float("inf")
            for ti, (pred_p, pred_v, pred_r, _, _) in enumerate(preds):
                if ti in used_tracks:
                    continue
                if abs(rad - pred_r) >= 2.2:
                    continue
                d = float(np.linalg.norm(wp - pred_p))
                if d < best_d:
                    best_d = d
                    best_ti = ti

            if best_ti >= 0 and best_d < 9.5:
                used_tracks.add(best_ti)
                pred_p, pred_v, pred_r, _, coast = preds[best_ti]
                dv = float(np.linalg.norm(wv - pred_v))
                if best_d > 0.90 and coast < 2:
                    # 硬毛刺跳变拦截：纯运动学预测接管，不向策略或追踪器泄露毛刺误差
                    anomaly_hits += 1
                    wp_f = pred_p.copy()
                    wv_f = pred_v.copy()
                    rad_f = 0.8 * pred_r + 0.2 * rad
                    filtered_rows[idx, :2] = (wp_f - pos) @ rot
                    filtered_rows[idx, 2:4] = wv_f @ rot
                    filtered_rows[idx, 4] = rad_f
                    modified = True
                    next_tracks.append((wp_f, wv_f, rad_f, 0, coast + 1))
                elif best_d > 0.45 or (high_noise_mode and (best_d > 0.18 or dv > 0.22)):
                    # 中高频噪声平滑（或已进入传感器异常模式后的联合位置/速度去噪）
                    if best_d > 0.45:
                        anomaly_hits += 1
                    alpha_p = 0.28 if best_d > 0.45 else 0.45
                    alpha_v = 0.25 if dv > 0.25 else 0.40
                    wp_f = (1.0 - alpha_p) * pred_p + alpha_p * wp
                    wv_f = (1.0 - alpha_v) * pred_v + alpha_v * wv
                    rad_f = 0.65 * pred_r + 0.35 * rad
                    filtered_rows[idx, :2] = (wp_f - pos) @ rot
                    filtered_rows[idx, 2:4] = wv_f @ rot
                    filtered_rows[idx, 4] = rad_f
                    modified = True
                    next_tracks.append((wp_f, wv_f, rad_f, 0, 0))
                else:
                    # 标称低噪区间：100% 透传原始观测，仅在后台维护平滑速度先验
                    v_track = 0.55 * pred_v + 0.45 * wv
                    next_tracks.append((wp, v_track, 0.5 * pred_r + 0.5 * rad, 0, 0))
            else:
                next_tracks.append((wp, wv, rad, 0, 0))

        # 保留本帧未匹配但刚追踪过的旧轨迹（最多 1 帧，应对毛刺将障碍暂时推出传感器边界）
        for ti, (pred_p, pred_v, pred_r, age, _) in enumerate(preds):
            if ti not in used_tracks and age < 1:
                next_tracks.append((pred_p, pred_v, pred_r, age + 1, 0))

        self._obs_tracks = next_tracks
        hit_rate = float(anomaly_hits) / float(max(1, len(valid_indices)))
        self.sensor_vol_ema = 0.88 * self.sensor_vol_ema + 0.12 * min(hit_rate * 2.0, 2.0)

        if not modified:
            return obs
        out = copy.copy(obs)
        out["obstacles"] = filtered_rows.astype(np.float32)
        return out


class MicroDreamCompensator:
    """微梦境物理逆补偿器：专项消除非对称推力故障引起的偏航失衡（不激进放大对称阻尼/减推下的纵荡速度，保持避障安全裕度）。"""

    def __init__(self, *, asym_deadzone: float = 0.08, max_drag_comp_gain: float = 0.0):
        self.asym_deadzone = float(asym_deadzone)
        self.max_drag_comp_gain = float(max_drag_comp_gain)

    def compensate(
        self,
        action: np.ndarray,
        obs: dict[str, Any],
        sysid_state: dict[str, float],
    ) -> np.ndarray:
        el = float(sysid_state.get("eta_left", 1.0))
        er = float(sysid_state.get("eta_right", 1.0))
        # 仅当左右推力出现显著不对称时介入纠偏；对称降推/高阻尼时温和保持低速更利于安全避障
        if abs(el - er) < self.asym_deadzone:
            return np.asarray(action, dtype=np.float32)

        ego = np.asarray(obs["ego"], dtype=np.float64)
        t_l_prev = float(ego[7])
        t_r_prev = float(ego[8])

        a = np.asarray(action, dtype=np.float64).reshape(2)
        t_l_nom = float(np.clip(t_l_prev + 500.0 * a[0], _MIN_THRUST, _MAX_THRUST))
        t_r_nom = float(np.clip(t_r_prev + 500.0 * a[1], _MIN_THRUST, _MAX_THRUST))

        # 以平均有效率缩放标称推力目标：只消偏航失衡、不过度推高纵荡撞击速率
        eta_avg = 0.5 * (el + er)
        f_des = eta_avg * (t_l_nom + t_r_nom)
        dt_des = eta_avg * (t_l_nom - t_r_nom)

        t_l_star = 0.5 * (f_des + dt_des) / max(0.35, el)
        t_r_star = 0.5 * (f_des - dt_des) / max(0.35, er)

        # 偏航优先饱和保护：任一侧饱和时同步回算另一侧，防止单侧推力故障导致打转
        if t_l_star > _MAX_THRUST:
            t_l_star = _MAX_THRUST
            t_r_star = (el * t_l_star - dt_des) / max(0.35, er)
        elif t_l_star < _MIN_THRUST:
            t_l_star = _MIN_THRUST
            t_r_star = (el * t_l_star - dt_des) / max(0.35, er)

        if t_r_star > _MAX_THRUST:
            t_r_star = _MAX_THRUST
            t_l_star = (er * t_r_star + dt_des) / max(0.35, el)
        elif t_r_star < _MIN_THRUST:
            t_r_star = _MIN_THRUST
            t_l_star = (er * t_r_star + dt_des) / max(0.35, el)

        t_l_star = float(np.clip(t_l_star, _MIN_THRUST, _MAX_THRUST))
        t_r_star = float(np.clip(t_r_star, _MIN_THRUST, _MAX_THRUST))
        a_comp = np.array(
            [(t_l_star - t_l_prev) / 500.0, (t_r_star - t_r_prev) / 500.0],
            dtype=np.float64,
        )
        return np.clip(a_comp, -1.0, 1.0).astype(np.float32)


class CausalNearfieldTelemetry:
    """严格因果、零副作用的近场局部感知快照与历史碰撞冷却遥测缓存（绝不消耗环境 RNG 或改写动作）。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._obs_obstacles_world: list[dict[str, float]] | None = None
        self._obs_time: float | None = None
        self._damage_events: list[dict[str, Any]] = []
        self._last_damage: float = 0.0

    def record_observation(self, obs: dict[str, Any], *, elapsed_time: float) -> None:
        """将真实带噪观测（限 sensor_range 与最近 K=5）解码为世界系局部障碍快照。"""
        ego = np.asarray(obs["ego"], dtype=np.float64)
        px, py = float(ego[0]), float(ego[1])
        sin_th, cos_th = float(ego[2]), float(ego[3])
        rows = np.asarray(obs["obstacles"], dtype=np.float64)
        mask = np.asarray(obs["obstacle_mask"], dtype=np.int8)
        items: list[dict[str, float]] = []
        for i in range(len(mask)):
            if not int(mask[i]):
                continue
            rx, ry, vx_b, vy_b, rad = (
                float(rows[i, 0]),
                float(rows[i, 1]),
                float(rows[i, 2]),
                float(rows[i, 3]),
                float(rows[i, 4]),
            )
            ox = px + cos_th * rx - sin_th * ry
            oy = py + sin_th * rx + cos_th * ry
            ovx = cos_th * vx_b - sin_th * vy_b
            ovy = sin_th * vx_b + cos_th * vy_b
            items.append({"x": ox, "y": oy, "vx": ovx, "vy": ovy, "radius": max(0.2, rad)})
        self._obs_obstacles_world = items
        self._obs_time = float(elapsed_time)

    def record_step_end(self, next_obs: dict[str, Any], info: dict[str, Any]) -> None:
        et = float(info.get("elapsed_time", 0.0))
        self.record_observation(next_obs, elapsed_time=et)
        self._damage_events = [dict(ev) for ev in info.get("damage_events", [])]
        self._last_damage = float(info.get("damage", 0.0))

    def get_nearfield_snapshot(
        self,
        t_dec: float,
        map_size: np.ndarray | tuple[float, float],
    ) -> dict[str, Any]:
        """导出截至 t_dec 的严格因果局部障碍快照与近期损耗冷却状态。"""
        obs_out: list[dict[str, float]] | None = None
        if self._obs_obstacles_world is not None and self._obs_time is not None:
            dt_lag = float(np.clip(float(t_dec) - float(self._obs_time), 0.0, 1.0))
            mw, mh = float(map_size[0]), float(map_size[1])
            obs_out = []
            for o in self._obs_obstacles_world:
                r = float(o["radius"])
                nx = float(np.clip(o["x"] + o["vx"] * dt_lag, r, mw - r))
                ny = float(np.clip(o["y"] + o["vy"] * dt_lag, r, mh - r))
                obs_out.append({"x": nx, "y": ny, "vx": o["vx"], "vy": o["vy"], "radius": r})
        return {
            "observed_obstacles": obs_out,
            "recent_damage_events": list(self._damage_events),
            "last_known_damage": float(self._last_damage),
        }


class CoEvoOnlineAgent:
    """包装底层 TD3，接入 evaluator.py 的在线部署钩子（纯因果 3-DOF 物理残差辨识 + 偏航逆补偿）。"""

    def __init__(
        self,
        base_agent: Any,
        encoder: Any,
        *,
        enable_compensation: bool = True,
        enable_spike_filter: bool = False,
    ):
        self.base_agent = base_agent
        self.encoder = encoder
        self.enable_compensation = bool(enable_compensation)
        self.enable_spike_filter = bool(enable_spike_filter)
        self.sysid = OnlineWAMVSysID()
        self.compensator = MicroDreamCompensator()
        self.telemetry = CausalNearfieldTelemetry()
        self._comp_steps = 0
        self._total_steps = 0

    def prepare_episode(self, keep_state: bool = False) -> None:
        if keep_state:
            self.sysid.soft_reset_for_new_voyage()
        else:
            self.sysid.reset()
        self.telemetry.reset()
        self._comp_steps = 0
        self._total_steps = 0

    def on_episode_start(self, observation: dict[str, Any], keep_state: bool = False) -> None:
        self.telemetry.record_observation(observation, elapsed_time=0.0)
        # 初始化障碍物追踪器
        if self.enable_spike_filter:
            self.sysid.filter_obstacle_spikes(observation)

    def get_sysid_state(self) -> dict[str, float]:
        return self.sysid.get_state()

    def get_nearfield_telemetry(
        self,
        t_dec: float,
        map_size: np.ndarray | tuple[float, float],
    ) -> dict[str, Any]:
        snap = self.telemetry.get_nearfield_snapshot(t_dec, map_size)
        snap["enable_compensation"] = bool(self.enable_compensation)
        snap["asym_deadzone"] = float(self.compensator.asym_deadzone)
        return snap

    def act(self, state: np.ndarray, deterministic: bool = True, obs: dict[str, Any] | None = None) -> np.ndarray:
        used_state = state
        if obs is not None and self.enable_spike_filter:
            filtered = self.sysid.filter_obstacle_spikes(obs)
            if filtered is not obs:
                used_state = self.encoder(filtered)
        action = self.base_agent.act(used_state, deterministic=deterministic)
        self._total_steps += 1
        if obs is not None and self.enable_compensation:
            sid = self.sysid.get_state()
            comp = self.compensator.compensate(action, obs, sid)
            if float(np.max(np.abs(comp - action))) > 1e-4:
                self._comp_steps += 1
            return comp
        return action

    def on_step_end(
        self,
        prev_obs: dict[str, Any],
        action: np.ndarray,
        next_obs: dict[str, Any],
        info: dict[str, Any],
    ) -> None:
        self.telemetry.record_step_end(next_obs, info)
        self.sysid.update(prev_obs, action, next_obs, info)

    def summary(self) -> dict[str, Any]:
        st = self.sysid.get_state()
        st["compensated_steps"] = int(self._comp_steps)
        st["total_steps"] = int(self._total_steps)
        return st
