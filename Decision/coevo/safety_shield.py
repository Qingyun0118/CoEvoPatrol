"""DPW-CoEvo Step 2A/2B 严格因果局部感知预测安全护盾（Causal Local-Sensor Predictive Safety Shield）。

核心设计原则与严格公平/因果边界：
  1. 100% 严格因果局部感知：仅读取当前控制步已传递给底层控制器的真实带噪观测 obs
     （ego、target、当地单点 current、sensor_range=20 m 内至多 K=5 个带噪障碍）与因果
     sysid_state / 上步 info["damage"]；绝不读取全局地图、未来域演化、环境 fork 或额外消耗 RNG；
  2. 开阔水域零开销/零扰动：触发条件严格由解耦参数 (trigger_clear_m=7.5 m, trigger_proj_s=2.0 s) 控制，
     与推演时域 horizon_steps 解耦，确保 H=1 / H=4 / TTC 规则消融臂共享完全一致的触发条件；
  3. 观测半径均值偏差补偿（radius_inflate=1.25）：源于 Env/env.py:978 的 0.8*r_true 均值衰减；
     45D 模拟 Actor 输入严守原始 r_obs，安全净空判定采用受近贴上界 max_non_pen_r 约束的 r_eval
     （注意：极近距时上界会限制有效膨胀幅度，因此该系数为均值偏差补偿而非最坏噪声尾覆盖保证）；
  4. 确定性 13 动作逃逸扇与 3 层字典序安全优先：escape_hold_steps 仅表示推演前瞻中重复施加推力增量的步数，
     真实部署每控制步仅执行第一步动作并在下一控制步重新计算；支持 mode="ttc_brake" 简单局部规则消融基线。
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from torch import nn

from .nearfield_gpu import (
    _BOAT_RADIUS,
    _DMG_BASE,
    _DMG_COOLDOWN,
    _DMG_VEL_COEFF,
    _DT,
    _HALF_WIDTH,
    _INV_M0_DT,
    _INV_M1_DT,
    _INV_M2_DT,
    _M,
    _MAX_THRUST,
    _MIN_THRUST,
    _RESTITUTION,
    _SUBSTEPS,
    _TANGENTIAL_DAMPING,
    _TWO_PI,
    _YAW_PERTURB,
    _actor_forward_fast,
    _apply_bounce_np,
    _encode_local_goal_batch_np,
    _extract_td3_actor_numpy,
    apply_compensator_batch_np,
)


def _decode_obs_world_state(obs: dict[str, Any]) -> dict[str, Any]:
    """仅从真实观测字典 obs 解码世界系自船状态、当前目标与 <=5 个带噪局部障碍（零全局地图权限）。"""
    ego = np.asarray(obs["ego"], dtype=np.float64).reshape(9)
    px, py = float(ego[0]), float(ego[1])
    sin_th, cos_th = float(ego[2]), float(ego[3])
    theta = math.atan2(sin_th, cos_th) % _TWO_PI
    ug, vg, yaw_r = float(ego[4]), float(ego[5]), float(ego[6])
    tl, tr = float(ego[7]), float(ego[8])

    cur_b = np.asarray(obs["current"], dtype=np.float64).reshape(2)
    uc, vc = float(cur_b[0]), float(cur_b[1])
    ur = ug - uc
    vr = vg - vc
    vrx = cos_th * ur - sin_th * vr
    vry = sin_th * ur + cos_th * vr
    cx = cos_th * uc - sin_th * vc
    cy = sin_th * uc + cos_th * vc

    tgt_b = np.asarray(obs["target"], dtype=np.float64).reshape(2)
    tx = px + cos_th * float(tgt_b[0]) - sin_th * float(tgt_b[1])
    ty = py + sin_th * float(tgt_b[0]) + cos_th * float(tgt_b[1])

    rows = np.asarray(obs["obstacles"], dtype=np.float64)
    mask = np.asarray(obs["obstacle_mask"], dtype=np.int8)
    ox_l, oy_l, ovx_l, ovy_l, or_l = [], [], [], [], []
    rx_l, ry_l, vxb_l, vyb_l = [], [], [], []
    for i in range(len(mask)):
        if not int(mask[i]):
            continue
        rx, ry = float(rows[i, 0]), float(rows[i, 1])
        vxb, vyb = float(rows[i, 2]), float(rows[i, 3])
        rad = max(0.2, float(rows[i, 4]))
        ox_l.append(px + cos_th * rx - sin_th * ry)
        oy_l.append(py + sin_th * rx + cos_th * ry)
        ovx_l.append(cos_th * vxb - sin_th * vyb)
        ovy_l.append(sin_th * vxb + cos_th * vyb)
        or_l.append(rad)
        rx_l.append(rx)
        ry_l.append(ry)
        vxb_l.append(vxb)
        vyb_l.append(vyb)

    return {
        "px": px,
        "py": py,
        "theta": theta,
        "ug": ug,
        "vg": vg,
        "vrx": vrx,
        "vry": vry,
        "yaw_r": yaw_r,
        "tl": tl,
        "tr": tr,
        "cx": cx,
        "cy": cy,
        "tx": tx,
        "ty": ty,
        "obs_x": np.asarray(ox_l, dtype=np.float32),
        "obs_y": np.asarray(oy_l, dtype=np.float32),
        "obs_vx": np.asarray(ovx_l, dtype=np.float32),
        "obs_vy": np.asarray(ovy_l, dtype=np.float32),
        "obs_rad": np.asarray(or_l, dtype=np.float32),
        "rx_b": np.asarray(rx_l, dtype=np.float64),
        "ry_b": np.asarray(ry_l, dtype=np.float64),
        "vxb": np.asarray(vxb_l, dtype=np.float64),
        "vyb": np.asarray(vyb_l, dtype=np.float64),
    }


def _build_escape_candidates(a_nom: np.ndarray) -> np.ndarray:
    """围绕标称动作 a_nom 构造确定性 13 动作逃逸候选集（索引 0 恒为 a_nom）。"""
    a0, a1 = float(a_nom[0]), float(a_nom[1])
    raw = np.array(
        [
            [a0, a1],                        # 0: 标称动作
            [-1.0, 1.0],                     # 1: 满舵左转
            [1.0, -1.0],                     # 2: 满舵右转
            [-0.3, 1.0],                     # 3: 强左偏转
            [1.0, -0.3],                     # 4: 强右偏转
            [0.2, 1.0],                      # 5: 前向中左转
            [1.0, 0.2],                      # 6: 前向中右转
            [a0 - 0.5, a1 + 0.5],            # 7: 相对标称微左偏
            [a0 + 0.5, a1 - 0.5],            # 8: 相对标称微右偏
            [-1.0, -1.0],                    # 9: 满载倒车制动
            [-0.6, -0.6],                    # 10: 中度减速制动
            [-1.0, 0.2],                     # 11: 制动兼左转
            [0.2, -1.0],                     # 12: 制动兼右转
        ],
        dtype=np.float32,
    )
    return np.clip(raw, -1.0, 1.0)


class CausalPredictiveSafetyShield:
    """基于局部 20m 带噪观测与 3-DOF WAM-V 向量化物理推演的因果预测安全护盾。"""

    def __init__(
        self,
        *,
        mode: str = "rollout",
        map_size: tuple[float, float] = (200.0, 200.0),
        sensor_range: float = 20.0,
        boat_radius: float = _BOAT_RADIUS,
        visit_radius: float = 3.0,
        horizon_steps: int = 4,
        escape_hold_steps: int = 2,
        trigger_clear_m: float = 7.5,
        trigger_proj_s: float = 2.0,
        d_safe: float = 1.2,
        radius_inflate: float = 1.25,
        timeout_ms: float = 8.0,
    ) -> None:
        if mode not in ("rollout", "ttc_brake"):
            raise ValueError(f"未知护盾模式：{mode}（仅支持 'rollout' 或 'ttc_brake'）")
        self.mode = str(mode)
        self.map_w = float(map_size[0])
        self.map_h = float(map_size[1])
        self.sensor_range = float(sensor_range)
        self.boat_radius = float(boat_radius)
        self.visit_radius = float(visit_radius)
        self.horizon_steps = max(1, int(horizon_steps))
        self.escape_hold_steps = max(1, min(self.horizon_steps, int(escape_hold_steps)))
        self.trigger_clear_m = float(trigger_clear_m)
        self.trigger_proj_s = max(0.0, float(trigger_proj_s))
        self.d_safe = float(d_safe)
        self.radius_inflate = max(1.0, float(radius_inflate))
        self.timeout_ms = float(timeout_ms)
        self.reset_episode()

    def reset_episode(self) -> None:
        self._checks = 0
        self._triggers = 0
        self._interventions = 0
        self._deadline_misses = 0
        self._timeout_fallbacks = 0
        self._total_seconds = 0.0
        self._trig_seconds = 0.0
        self._trig_ms_list: list[float] = []

    def _should_trigger(self, st: dict[str, Any]) -> bool:
        """快速触发守卫：与 horizon_steps 完全解耦，统一采用固定 trigger_proj_s 线性逼近判定。"""
        obs_rad = st["obs_rad"]
        if len(obs_rad) == 0:
            return False
        rx_b = st["rx_b"]
        ry_b = st["ry_b"]
        dist = np.hypot(rx_b, ry_b)
        r_eval = obs_rad.astype(np.float64) * self.radius_inflate
        clr_now = dist - r_eval - self.boat_radius
        if float(np.min(clr_now)) < self.trigger_clear_m:
            return True
        # 线性逼近速度：正值表示相对逼近
        inv_d = 1.0 / np.maximum(dist, 1e-6)
        v_rel_x = float(st["ug"]) - st["vxb"]
        v_rel_y = float(st["vg"]) - st["vyb"]
        v_close = np.maximum(0.0, v_rel_x * (rx_b * inv_d) + v_rel_y * (ry_b * inv_d))
        proj_clr = clr_now - v_close * self.trigger_proj_s
        return bool(float(np.min(proj_clr)) < self.d_safe + 1.0)

    def _ttc_brake_action(self, a_base: np.ndarray, st: dict[str, Any]) -> tuple[np.ndarray, bool]:
        """简单局部 TTC 制动/背转规则消融基线（同观测、同触发、同 r_eval/d_safe，无多步 3-DOF 推演）。

        确定性规则（严格考虑 WAM-V 动作语义为推力增量 ±500 N 及现有不对称推力饱和）：
          - 计算每个可见障碍的受近贴上界约束 r_eval 表面净空 clr_eval、正逼近速率 v_close 与
            线性预测净空 proj_clr = clr_eval - v_close * trigger_proj_s；
          - 若所有障碍均满足 clr_eval >= d_safe 且 proj_clr >= d_safe，原样透传 a_base；
          - 否则取最危障碍 m* = argmin (proj_clr, clr_eval, m)：
              * 若已贴近且仍在逼近（clr_eval < d_safe 且 v_close > 0.2 m/s）：
                执行最大负推力增量 [-1.0, -1.0]；
              * 否则（处于 trigger_proj_s 逼近风险窗内）：
                依据障碍相对艇体横向方位确定期望背离偏航符号（障碍在左侧/正前 ry_b >= 0 期望右转
                T_L_next - T_R_next < 0，want_sign = -1；障碍在右侧 ry_b < 0 期望左转 want_sign = +1），
                从固定小候选集 {[-1,-1], [-1,1], [1,-1], [-1,0.2], [0.2,-1]} 计算饱和后下一步推力差
                (T_L_next - T_R_next)：若存在可实现期望背离转向符号的动作，选净推力 (T_L_next + T_R_next)
                最小（兼顾减速与背离转向）者；若在极端不对称预存推力下单步不可实现背离转向，则显式退化为
                最大负推力增量 [-1.0, -1.0]。
        """
        obs_rad_raw = st["obs_rad"].astype(np.float64)
        rx_b = st["rx_b"]
        ry_b = st["ry_b"]
        dist = np.hypot(rx_b, ry_b)
        max_non_pen = np.maximum(obs_rad_raw, dist - (self.boat_radius + 0.05))
        r_eval = np.minimum(obs_rad_raw * self.radius_inflate, max_non_pen)
        clr_eval = dist - r_eval - self.boat_radius
        inv_d = 1.0 / np.maximum(dist, 1e-6)
        v_rel_x = float(st["ug"]) - st["vxb"]
        v_rel_y = float(st["vg"]) - st["vyb"]
        v_close = np.maximum(0.0, v_rel_x * (rx_b * inv_d) + v_rel_y * (ry_b * inv_d))
        proj_clr = clr_eval - v_close * self.trigger_proj_s

        danger = (clr_eval < self.d_safe) | (proj_clr < self.d_safe)
        if not np.any(danger):
            return a_base, False
        cand_ids = np.flatnonzero(danger)
        best_m = int(min(cand_ids, key=lambda idx: (float(proj_clr[idx]), float(clr_eval[idx]), int(idx))))
        if float(clr_eval[best_m]) < self.d_safe and float(v_close[best_m]) > 0.2:
            chosen = np.array([-1.0, -1.0], dtype=np.float32)
        else:
            # want_sign = -1 表示期望右转 (T_L_next < T_R_next)，+1 表示期望左转 (T_L_next > T_R_next)
            want_sign = -1.0 if float(ry_b[best_m]) >= 0.0 else 1.0
            tl0 = float(st["tl"])
            tr0 = float(st["tr"])
            fixed_cands = (
                (-1.0, -1.0),
                (-1.0, 1.0),
                (1.0, -1.0),
                (-1.0, 0.2),
                (0.2, -1.0),
            )
            feasible: list[tuple[float, float, int, tuple[float, float]]] = []
            for idx_c, (a0, a1) in enumerate(fixed_cands):
                tl1 = float(np.clip(tl0 + 500.0 * a0, _MIN_THRUST, _MAX_THRUST))
                tr1 = float(np.clip(tr0 + 500.0 * a1, _MIN_THRUST, _MAX_THRUST))
                signed_yaw = want_sign * (tl1 - tr1)
                if signed_yaw > 1e-6:
                    feasible.append((tl1 + tr1, -signed_yaw, idx_c, (a0, a1)))
            if feasible:
                _, _, _, best_pair = min(feasible)
                chosen = np.array(best_pair, dtype=np.float32)
            else:
                # 极端预存不对称推力下单步无法实现背离转向 -> 显式退化为最大负推力增量制动
                chosen = np.array([-1.0, -1.0], dtype=np.float32)
        would_int = float(np.max(np.abs(chosen - a_base))) > 1e-4
        return chosen, would_int

    def _rollout_candidates(
        self,
        st: dict[str, Any],
        cand_actions: np.ndarray,
        actor: nn.Module,
        np_layers: list[tuple[np.ndarray, np.ndarray]] | None,
        *,
        sysid_state: dict[str, float] | None,
        damage: float,
        enable_compensation: bool,
        asym_deadzone: float,
        hold_steps_per_cand: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """在向量化 3-DOF WAM-V 物理模型中并行前推 B 个候选动作 H 步（10*H 子步）。"""
        B = int(cand_actions.shape[0])
        x = np.full(B, float(st["px"]), dtype=np.float32)
        y = np.full(B, float(st["py"]), dtype=np.float32)
        theta = np.full(B, float(st["theta"]), dtype=np.float32)
        vrx = np.full(B, float(st["vrx"]), dtype=np.float32)
        vry = np.full(B, float(st["vry"]), dtype=np.float32)
        yaw_r = np.full(B, float(st["yaw_r"]), dtype=np.float32)
        t_l = np.full(B, float(st["tl"]), dtype=np.float32)
        t_r = np.full(B, float(st["tr"]), dtype=np.float32)
        dmg0 = float(np.clip(damage, 0.0, 0.999))
        dmg = np.full(B, dmg0, dtype=np.float32)

        sid = sysid_state or {}
        eta_l_est = float(np.clip(sid.get("eta_left", 1.0), 0.15, 1.15))
        eta_r_est = float(np.clip(sid.get("eta_right", 1.0), 0.15, 1.15))
        damp0 = float(np.clip(sid.get("damping_scale", 1.0), 0.5, 3.0))

        cx = np.full(B, float(st["cx"]), dtype=np.float32)
        cy = np.full(B, float(st["cy"]), dtype=np.float32)
        tx = np.full(B, float(st["tx"]), dtype=np.float32)
        ty = np.full(B, float(st["ty"]), dtype=np.float32)
        eta_l = np.full(B, eta_l_est, dtype=np.float32)
        eta_r = np.full(B, eta_r_est, dtype=np.float32)
        damp_scale = np.full(B, damp0, dtype=np.float32)

        obs_x = st["obs_x"].copy()
        obs_y = st["obs_y"].copy()
        obs_vx = st["obs_vx"]
        obs_vy = st["obs_vy"]
        obs_rad_raw = st["obs_rad"]
        # 避免船体已贴近障碍时因半径裕度膨胀触发子步 0 虚假弹跳：r_eval 严格不大于 dist_now - boat_r - 0.05（且不小于 obs_rad_raw）
        dist_now = np.hypot(st["rx_b"], st["ry_b"]).astype(np.float32)
        max_non_pen_r = np.maximum(obs_rad_raw, dist_now - np.float32(self.boat_radius + 0.05))
        obs_rad_eval = np.minimum(
            (obs_rad_raw * np.float32(self.radius_inflate)).astype(np.float32),
            max_non_pen_r,
        ).astype(np.float32)
        M = int(obs_rad_raw.shape[0])

        min_d_mat = (self.boat_radius + obs_rad_eval)[None, :]
        obs_hi_x = self.map_w - obs_rad_raw
        obs_hi_y = self.map_h - obs_rad_raw
        x_hi_wall = float(self.map_w - self.boat_radius)
        y_hi_wall = float(self.map_h - self.boat_radius)
        vr_sq = float(self.visit_radius * self.visit_radius)

        dt_f = np.float32(_DT)
        dt_m0 = np.float32(_INV_M0_DT)
        dt_m1 = np.float32(_INV_M1_DT)
        dt_m2 = np.float32(_INV_M2_DT)
        mass_f = np.float32(_M)
        hw_f = np.float32(_HALF_WIDTH)
        two_pi_f = np.float32(_TWO_PI)

        sim_t = np.zeros(B, dtype=np.float32)
        min_clear = np.full(B, 100.0, dtype=np.float32)
        collided = np.zeros(B, dtype=bool)
        wall_hit = np.zeros(B, dtype=bool)
        paralyzed = np.zeros(B, dtype=bool)
        reached_cur = np.zeros(B, dtype=bool)
        active = np.ones(B, dtype=bool)
        all_active = True
        last_dmg_t = np.full((B, M), -1e9, dtype=np.float32)
        zeros_b = np.zeros(B, dtype=np.float32)
        s_buf = np.zeros((B, 45), dtype=np.float32)
        dx_m = np.empty((B, M), dtype=np.float32)
        dy_m = np.empty((B, M), dtype=np.float32)
        tmp_m = np.empty((B, M), dtype=np.float32)
        obs_dx_step = (obs_vx * dt_f).astype(np.float32)
        obs_dy_step = (obs_vy * dt_f).astype(np.float32)
        has_obs_vel = bool(M > 0 and (np.any(obs_vx != 0.0) or np.any(obs_vy != 0.0)))

        dmg_eff = np.maximum(np.float32(0.0), np.float32(1.0) - dmg)
        dmg_damp = (np.float32(1.0) + np.float32(0.5) * dmg) * damp_scale
        fl_scale = dmg_eff * eta_l
        fr_scale = dmg_eff * eta_r
        f_l = t_l * fl_scale
        f_r = t_r * fr_scale
        f_sum = f_l + f_r
        f_diff_hw = (f_l - f_r) * hw_f

        for step_idx in range(self.horizon_steps):
            if not np.any(active):
                break
            if step_idx == 0:
                act = cand_actions
            else:
                use_actor_mask = step_idx >= hold_steps_per_cand
                if np.any(use_actor_mask):
                    # 若某分支已穿过当前中间途径点（下一真实途径点因果未知），绝不截断积分，
                    # 而是沿当前艏向投射 40m 前向续行虚目标继续跑完完整 H 步，避免虚假掉头或漏检后续碰撞
                    if np.any(reached_cur):
                        tx_eff = np.where(reached_cur, x + np.float32(40.0) * np.cos(theta), tx)
                        ty_eff = np.where(reached_cur, y + np.float32(40.0) * np.sin(theta), ty)
                    else:
                        tx_eff, ty_eff = tx, ty
                    # 模拟 Actor 观测严格使用原始带噪半径 obs_rad_raw，与真实 Actor 输入保持一致
                    _encode_local_goal_batch_np(
                        x, y, theta, vrx, vry, yaw_r, t_l, t_r, cx, cy, tx_eff, ty_eff,
                        obs_x, obs_y, obs_vx, obs_vy, obs_rad_raw,
                        self.map_w, self.map_h, self.sensor_range, self.boat_radius, s_buf,
                    )
                    act_pi = np.clip(_actor_forward_fast(s_buf, actor, np_layers), -1.0, 1.0)
                    if enable_compensation:
                        act_pi = apply_compensator_batch_np(
                            act_pi, t_l, t_r, eta_l_est, eta_r_est, asym_deadzone=asym_deadzone
                        )
                    act = np.where(use_actor_mask[:, None], act_pi, cand_actions)
                else:
                    act = cand_actions
            a0, a1 = act[:, 0], act[:, 1]

            for sub in range(_SUBSTEPS):
                sub_all_active = all_active
                sub_active = active if all_active else active.copy()

                vgx = vrx + cx
                vgy = vry + cy
                if sub_all_active:
                    x += vgx * dt_f
                    y += vgy * dt_f
                    theta = np.mod(theta + yaw_r * dt_f, two_pi_f)
                    sim_t += dt_f
                    if sub == 0:
                        t_l = np.clip(t_l + np.float32(500.0) * a0, _MIN_THRUST, _MAX_THRUST)
                        t_r = np.clip(t_r + np.float32(500.0) * a1, _MIN_THRUST, _MAX_THRUST)
                        f_l = t_l * fl_scale
                        f_r = t_r * fr_scale
                        f_sum = f_l + f_r
                        f_diff_hw = (f_l - f_r) * hw_f
                else:
                    act_f = sub_active.astype(np.float32)
                    x += vgx * dt_f * act_f
                    y += vgy * dt_f * act_f
                    theta = np.where(sub_active, np.mod(theta + yaw_r * dt_f, two_pi_f), theta)
                    sim_t += dt_f * act_f
                    if sub == 0:
                        t_l = np.where(sub_active, np.clip(t_l + np.float32(500.0) * a0, _MIN_THRUST, _MAX_THRUST), t_l)
                        t_r = np.where(sub_active, np.clip(t_r + np.float32(500.0) * a1, _MIN_THRUST, _MAX_THRUST), t_r)
                        f_l = t_l * fl_scale
                        f_r = t_r * fr_scale
                        f_sum = f_l + f_r
                        f_diff_hw = (f_l - f_r) * hw_f

                c = np.cos(theta)
                s = np.sin(theta)
                u_r = c * vrx + s * vry
                v_r = -s * vrx + c * vry
                u = c * vgx + s * vgy
                v = -s * vgx + c * vgy

                rhs0 = mass_f * yaw_r * v - dmg_damp * (np.float32(100.0) + np.float32(150.0) * np.abs(u_r)) * u_r + f_sum
                rhs1 = -mass_f * yaw_r * u + np.float32(20.0) * u_r * yaw_r - dmg_damp * (np.float32(100.0) + np.float32(150.0) * np.abs(v_r)) * v_r
                rhs2 = -np.float32(20.0) * u_r * v_r - dmg_damp * (np.float32(980.0) + np.float32(950.0) * np.abs(yaw_r)) * yaw_r + f_diff_hw

                u_r_new = u_r + rhs0 * dt_m0
                v_r_new = v_r + rhs1 * dt_m1
                yaw_r_new = yaw_r + rhs2 * dt_m2
                if sub_all_active:
                    vrx = c * u_r_new - s * v_r_new
                    vry = s * u_r_new + c * v_r_new
                    yaw_r = yaw_r_new
                else:
                    vrx = np.where(sub_active, c * u_r_new - s * v_r_new, vrx)
                    vry = np.where(sub_active, s * u_r_new + c * v_r_new, vry)
                    yaw_r = np.where(sub_active, yaw_r_new, yaw_r)

                if has_obs_vel:
                    obs_x = np.clip(obs_x + obs_dx_step, obs_rad_raw, obs_hi_x)
                    obs_y = np.clip(obs_y + obs_dy_step, obs_rad_raw, obs_hi_y)

                if float(x.min()) < self.boat_radius or float(x.max()) > x_hi_wall:
                    hit_w_lo = active & (x < self.boat_radius)
                    hit_w_hi = active & (x > x_hi_wall)
                    hit_wx = hit_w_lo | hit_w_hi
                    if np.any(hit_wx):
                        x[hit_w_lo] = self.boat_radius
                        x[hit_w_hi] = x_hi_wall
                        nx_w = np.where(hit_w_lo, 1.0, -1.0).astype(np.float32)
                        _apply_bounce_np(vrx, vry, yaw_r, theta, nx_w, zeros_b, zeros_b, zeros_b, cx, cy, hit_wx)
                        wall_hit |= hit_wx

                if float(y.min()) < self.boat_radius or float(y.max()) > y_hi_wall:
                    hit_h_lo = active & (y < self.boat_radius)
                    hit_h_hi = active & (y > y_hi_wall)
                    hit_wy = hit_h_lo | hit_h_hi
                    if np.any(hit_wy):
                        y[hit_h_lo] = self.boat_radius
                        y[hit_h_hi] = y_hi_wall
                        ny_w = np.where(hit_h_lo, 1.0, -1.0).astype(np.float32)
                        _apply_bounce_np(vrx, vry, yaw_r, theta, zeros_b, ny_w, zeros_b, zeros_b, cx, cy, hit_wy)
                        wall_hit |= hit_wy

                np.subtract(x[:, None], obs_x, out=dx_m)
                np.subtract(y[:, None], obs_y, out=dy_m)
                np.multiply(dx_m, dx_m, out=tmp_m)
                tmp_m += dy_m * dy_m
                np.sqrt(tmp_m, out=tmp_m)
                tmp_m -= min_d_mat
                sub_min = tmp_m.min(axis=1)
                if sub_all_active:
                    np.minimum(min_clear, sub_min, out=min_clear)
                else:
                    min_clear = np.where(sub_active, np.minimum(min_clear, sub_min), min_clear)

                if float(sub_min.min()) <= 0.0:
                    hit_any = active & (sub_min <= 0.0)
                    if np.any(hit_any):
                        collided |= hit_any
                        dmg_changed = False
                        for bi in np.flatnonzero(hit_any):
                            for oi in np.flatnonzero(tmp_m[bi] <= 0.0):
                                if not active[bi]:
                                    break
                                ox_h = float(obs_x[oi])
                                oy_h = float(obs_y[oi])
                                orad_h = float(obs_rad_eval[oi])
                                dx_h = float(x[bi]) - ox_h
                                dy_h = float(y[bi]) - oy_h
                                d_h = math.hypot(dx_h, dy_h)
                                nx_o, ny_o = (dx_h / d_h, dy_h / d_h) if d_h > 1e-9 else (1.0, 0.0)
                                sep_r = self.boat_radius + orad_h + 1e-3
                                px_new = ox_h + nx_o * sep_r
                                py_new = oy_h + ny_o * sep_r
                                px_clip = min(max(px_new, self.boat_radius), x_hi_wall)
                                py_clip = min(max(py_new, self.boat_radius), y_hi_wall)
                                if px_clip != px_new or py_clip != py_new:
                                    wall_hit[bi] = True
                                x[bi] = px_clip
                                y[bi] = py_clip

                                vgx_i = float(vrx[bi]) + float(cx[bi])
                                vgy_i = float(vry[bi]) + float(cy[bi])
                                rvx_i = vgx_i - float(obs_vx[oi])
                                rvy_i = vgy_i - float(obs_vy[oi])
                                vn_i = rvx_i * nx_o + rvy_i * ny_o
                                vi = max(0.0, -vn_i)
                                if vn_i < 0.0:
                                    tx_o, ty_o = -ny_o, nx_o
                                    vt_i = rvx_i * tx_o + rvy_i * ty_o
                                    vgx_n = vgx_i - (1.0 + _RESTITUTION) * vn_i * nx_o - _TANGENTIAL_DAMPING * vt_i * tx_o
                                    vgy_n = vgy_i - (1.0 + _RESTITUTION) * vn_i * ny_o - _TANGENTIAL_DAMPING * vt_i * ty_o
                                    vrx[bi] = vgx_n - float(cx[bi])
                                    vry[bi] = vgy_n - float(cy[bi])
                                    th_i = float(theta[bi])
                                    lever_i = math.cos(th_i) * ny_o - math.sin(th_i) * nx_o
                                    dr_i = min(max(_YAW_PERTURB * vi * lever_i, -0.8), 0.8)
                                    yaw_r[bi] = min(max(float(yaw_r[bi]) + dr_i, -1.5), 1.5)

                                if (float(sim_t[bi]) - float(last_dmg_t[bi, oi])) >= (_DMG_COOLDOWN - 1e-9):
                                    delta_d = _DMG_BASE + _DMG_VEL_COEFF * (vi * vi)
                                    dmg[bi] = min(1.0, float(dmg[bi]) + delta_d)
                                    last_dmg_t[bi, oi] = sim_t[bi]
                                    dmg_changed = True
                                    if float(dmg[bi]) >= 1.0 - 1e-9:
                                        dmg[bi] = 1.0
                                        t_l[bi] = 0.0
                                        t_r[bi] = 0.0
                                        paralyzed[bi] = True
                                        active[bi] = False
                                        all_active = False
                        if dmg_changed:
                            dmg_eff = np.maximum(np.float32(0.0), np.float32(1.0) - dmg)
                            dmg_damp = (np.float32(1.0) + np.float32(0.5) * dmg) * damp_scale
                            fl_scale = dmg_eff * eta_l
                            fr_scale = dmg_eff * eta_r
                            f_l = t_l * fl_scale
                            f_r = t_r * fr_scale
                            f_sum = f_l + f_r
                            f_diff_hw = (f_l - f_r) * hw_f

                # 经过当前活动途径点半径仅做标记（用于后续步前向续行与进展核算），绝不停止物理积分！
                # 真实 Env/env.py:1227-1242 会在同一控制步内保持推力继续积分并切换至下一途径点，仅瘫痪终止。
                dist_g_sq = (tx - x) ** 2 + (ty - y) ** 2
                if float(dist_g_sq.min()) <= vr_sq:
                    reached_cur |= active & (dist_g_sq <= vr_sq)
                if not np.any(active):
                    break

        dist_end = np.where(reached_cur, np.float32(0.0), np.sqrt((tx - x) ** 2 + (ty - y) ** 2))
        return {
            "min_clear": min_clear,
            "collided": collided,
            "wall_hit": wall_hit,
            "paralyzed": paralyzed,
            "dmg_delta": np.maximum(0.0, dmg - np.float32(dmg0)),
            "dist_end": dist_end,
            "reached_cur": reached_cur,
        }

    def filter_action(
        self,
        a_nom: np.ndarray,
        obs: dict[str, Any],
        actor: nn.Module,
        *,
        sysid_state: dict[str, float] | None = None,
        damage: float = 0.0,
        enable_compensation: bool = False,
        asym_deadzone: float = 0.08,
    ) -> np.ndarray:
        """校验标称动作在完整 H 步内的预测安全性；入口全程计时，分口径记全步与触发耗时，前后双阶段核验接受阈值。"""
        t0 = time.perf_counter()
        self._checks += 1
        a_base = np.clip(np.asarray(a_nom, dtype=np.float32).reshape(2), -1.0, 1.0)
        st = _decode_obs_world_state(obs)
        if not self._should_trigger(st):
            self._total_seconds += float(time.perf_counter() - t0)
            return a_base

        self._triggers += 1
        if self.mode == "ttc_brake":
            chosen, would_intervene = self._ttc_brake_action(a_base, st)
            dt_ttc = float(time.perf_counter() - t0)
            dt_ttc_ms = dt_ttc * 1000.0
            self._total_seconds += dt_ttc
            self._trig_seconds += dt_ttc
            self._trig_ms_list.append(dt_ttc_ms)
            if self.timeout_ms > 0.0 and dt_ttc_ms > self.timeout_ms:
                self._deadline_misses += 1
                if would_intervene:
                    self._timeout_fallbacks += 1
                return a_base
            if would_intervene:
                self._interventions += 1
                return chosen
            return a_base

        np_layers = _extract_td3_actor_numpy(actor)

        # 阶段 1：单路核验标称动作 a_nom 在闭环 Actor 下的完整 H 步安全性
        nom_res = self._rollout_candidates(
            st,
            a_base[None, :],
            actor,
            np_layers,
            sysid_state=sysid_state,
            damage=damage,
            enable_compensation=enable_compensation,
            asym_deadzone=asym_deadzone,
            hold_steps_per_cand=np.array([1], dtype=np.int32),
        )
        nom_safe = (
            (not bool(nom_res["collided"][0]))
            and (not bool(nom_res["wall_hit"][0]))
            and float(nom_res["min_clear"][0]) >= self.d_safe
        )
        # 无论 Stage 1 安全与否，均先核验接受阈值并准确记录 deadline_misses 与全步/触发双口径耗时
        dt_s1 = float(time.perf_counter() - t0)
        dt_s1_ms = dt_s1 * 1000.0
        if self.timeout_ms > 0.0 and dt_s1_ms > self.timeout_ms:
            self._total_seconds += dt_s1
            self._trig_seconds += dt_s1
            self._trig_ms_list.append(dt_s1_ms)
            self._deadline_misses += 1
            if not nom_safe:
                self._timeout_fallbacks += 1
            return a_base

        if nom_safe:
            self._total_seconds += dt_s1
            self._trig_seconds += dt_s1
            self._trig_ms_list.append(dt_s1_ms)
            return a_base

        # 阶段 2：标称动作存在碰撞或低净空风险 -> 单批并行评估 13 动作逃逸扇（索引 0 保持闭环标称对照）
        cands = _build_escape_candidates(a_base)
        hold_arr = np.full(len(cands), self.escape_hold_steps, dtype=np.int32)
        hold_arr[0] = 1
        res = self._rollout_candidates(
            st,
            cands,
            actor,
            np_layers,
            sysid_state=sysid_state,
            damage=damage,
            enable_compensation=enable_compensation,
            asym_deadzone=asym_deadzone,
            hold_steps_per_cand=hold_arr,
        )

        dist_start = math.hypot(float(st["tx"]) - float(st["px"]), float(st["ty"]) - float(st["py"]))
        rank_keys: list[tuple[int, float, float, float, int]] = []
        for c_idx in range(len(cands)):
            coll = bool(res["collided"][c_idx])
            wall = bool(res["wall_hit"][c_idx])
            par = bool(res["paralyzed"][c_idx])
            clr = float(res["min_clear"][c_idx])
            ddmg = float(res["dmg_delta"][c_idx])
            prog = dist_start - float(res["dist_end"][c_idx])
            diff = cands[c_idx] - a_base
            dev_sq = float(diff[0] * diff[0] + diff[1] * diff[1])
            if (not coll) and (not wall) and clr >= self.d_safe:
                tier = 0
                primary = 0.35 * dev_sq - 0.12 * prog - 0.08 * min(clr, 3.0)
                rank_keys.append((tier, 0.0, primary, dev_sq, c_idx))
            elif (not coll) and clr > 0.0:
                tier = 1
                primary = -clr - 0.04 * prog + 0.05 * dev_sq
                rank_keys.append((tier, 1.0 if wall else 0.0, primary, dev_sq, c_idx))
            else:
                tier = 2
                rank_keys.append((tier, 1.0 if par else 0.0, ddmg, -clr, c_idx))

        best_c = min(rank_keys)[4]
        chosen = cands[best_c]
        would_intervene = best_c != 0 and float(np.max(np.abs(chosen - a_base))) > 1e-4

        # 排序完成、提交动作前最终核验整段墙钟接受阈值（不可中止耗时 100% 计入 total 与 trig）
        dt_tot = float(time.perf_counter() - t0)
        dt_tot_ms = dt_tot * 1000.0
        self._total_seconds += dt_tot
        self._trig_seconds += dt_tot
        self._trig_ms_list.append(dt_tot_ms)
        if self.timeout_ms > 0.0 and dt_tot_ms > self.timeout_ms:
            self._deadline_misses += 1
            if would_intervene:
                self._timeout_fallbacks += 1
            return a_base

        if would_intervene:
            self._interventions += 1
            return chosen.copy()
        return a_base

    def summary(self) -> dict[str, Any]:
        ms = np.asarray(self._trig_ms_list, dtype=np.float64)
        return {
            "shield_checks": int(self._checks),
            "shield_triggers": int(self._triggers),
            "shield_interventions": int(self._interventions),
            "shield_deadline_misses": int(self._deadline_misses),
            "shield_timeout_fallbacks": int(self._timeout_fallbacks),
            "shield_total_seconds": float(self._total_seconds),
            "shield_trig_seconds": float(self._trig_seconds),
            "shield_seconds": float(self._total_seconds),  # 向后兼容别名（指向全步总耗时）
            "shield_trigger_rate": float(self._triggers / max(1, self._checks)),
            "shield_intervention_rate": float(self._interventions / max(1, self._checks)),
            "shield_step_mean_ms": float(self._total_seconds * 1000.0 / max(1, self._checks)),
            "shield_trig_mean_ms": float(self._trig_seconds * 1000.0 / max(1, self._triggers)),
            "shield_trig_p50_ms": float(np.percentile(ms, 50)) if len(ms) else 0.0,
            "shield_trig_p95_ms": float(np.percentile(ms, 95)) if len(ms) else 0.0,
        }
