"""DPW-CoEvo v2 近场确定性 Sigma-Point 连续净空物理压力推演引擎（向量化 L1 缓存加速）。

核心职责与严格因果/局部感知契约：
  1. 严格局部感知（零 65 m 真值特权）：
     - 若上游传入由真实观测缓存解码的因果局部感知快照 observed_obstacles（<= max_objects=5，已按真实带噪观测与
       sensor_range=20 m 截断，且绝不额外调用环境带噪 RNG），近场仅消耗该因果快照；
     - 若未传入（如 t=0 reset 首决策或独立单测），严格按真实传感器边界 dist <= sensor_range + r 截断并取最近
       max_objects=5 个障碍；
  2. 真实闭环控制对齐：
     - 支持与 MicroDreamCompensator 逐元素一致的冻结 SysID 逆补偿器（+SysID 模式自动开启，零 SysID 模式关闭）；
     - 严格对齐 Env/env.py nearest_on_reach 控制子步内到点选点相位：先以当前保持推力跑完本控制步剩余 hold_substeps
       个物理子步，再在下一个控制步边界调用 Actor（与可选逆补偿）更新推力；
  3. 历史损耗冷却窗与同子步多障碍接触对齐：
     - 承接已观测到的近期碰撞损耗事件（recent_damage_events / last_known_damage），为冷却窗内障碍初始化负偏移
       last_dmg_t，避免重复计损；
     - 同一物理子步内若命中多个障碍，按障碍索引顺序逐一完成位置分离、刚体弹性反弹与冷却窗损耗（严格对齐 Env/env.py）；
  4. 确定性 5 点 Sigma-Point 应力模板，明确区分近场撞障/瘫痪、近场安全到达、以及近场安全存活未到达（alive_unreached）
     三类互斥结局，仅把 alive_unreached 的精确末端物理态交接给远场宏观模型。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn

# WAM-V 标称物理常量（与 Env/env.py Robot 严格一致）
_DT: float = 0.05
_SUBSTEPS: int = 10
_M: float = 400.0
_INV_M0_DT: float = _DT / 380.0
_INV_M1_DT: float = _DT / 400.0
_INV_M2_DT: float = _DT / 1430.0
_HALF_WIDTH: float = 1.25
_BOAT_RADIUS: float = float(math.hypot(5.0, 2.5) / 2.0)
_MIN_THRUST: float = -500.0
_MAX_THRUST: float = 1000.0
_RESTITUTION: float = 0.6
_TANGENTIAL_DAMPING: float = 0.15
_YAW_PERTURB: float = 0.25
_DMG_BASE: float = 0.08
_DMG_VEL_COEFF: float = 0.06
_DMG_COOLDOWN: float = 1.0
_TWO_PI: float = 2.0 * math.pi

SIGMA_WEIGHTS: tuple[float, ...] = (0.40, 0.15, 0.15, 0.15, 0.15)


def _extract_td3_actor_numpy(actor: nn.Module) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """若 actor 为标准 TD3 Actor（Linear + ReLU ... + Linear + tanh），实时提取 float32 NumPy 权重；否则返回 None 走 PyTorch 回退。"""
    seq = getattr(actor, "model", None)
    if not isinstance(seq, nn.Sequential) or len(seq) == 0:
        return None
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    mods = list(seq)
    for idx, mod in enumerate(mods):
        if idx % 2 == 0:
            if not isinstance(mod, nn.Linear) or mod.bias is None:
                return None
            w = mod.weight.detach().to(device="cpu", dtype=torch.float32).numpy().T.copy()
            b = mod.bias.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
            layers.append((w, b))
        else:
            if not isinstance(mod, nn.ReLU):
                return None
    if len(mods) % 2 == 0:
        return None
    return layers


def _actor_forward_fast(
    s_vec: np.ndarray,
    actor: nn.Module,
    np_layers: list[tuple[np.ndarray, np.ndarray]] | None,
) -> np.ndarray:
    """与 Baseline/TD3/networks.py Actor.forward 逐元素一致（误差 < 1e-6）的极速前向。"""
    if np_layers is not None:
        h = s_vec
        last_idx = len(np_layers) - 1
        for i, (w, b) in enumerate(np_layers):
            h = h @ w + b
            if i < last_idx:
                np.maximum(h, 0.0, out=h)
        return np.tanh(h)
    first_param = next(actor.parameters(), None)
    dev = first_param.device if first_param is not None else torch.device("cpu")
    with torch.no_grad():
        return actor(torch.from_numpy(s_vec).to(dev)).cpu().numpy()


def apply_compensator_batch_np(
    act: np.ndarray,
    t_l: np.ndarray,
    t_r: np.ndarray,
    eta_l_est: float,
    eta_r_est: float,
    *,
    asym_deadzone: float = 0.08,
) -> np.ndarray:
    """与 Decision/coevo/sysid.py MicroDreamCompensator.compensate 逐元素一致（误差 < 1e-6）的向量化冻结态逆补偿。"""
    el = float(eta_l_est)
    er = float(eta_r_est)
    if abs(el - er) < float(asym_deadzone):
        return act
    tl_prev = t_l.astype(np.float64)
    tr_prev = t_r.astype(np.float64)
    a0 = act[:, 0].astype(np.float64)
    a1 = act[:, 1].astype(np.float64)
    tl_nom = np.clip(tl_prev + 500.0 * a0, _MIN_THRUST, _MAX_THRUST)
    tr_nom = np.clip(tr_prev + 500.0 * a1, _MIN_THRUST, _MAX_THRUST)

    eta_avg = 0.5 * (el + er)
    f_des = eta_avg * (tl_nom + tr_nom)
    dt_des = eta_avg * (tl_nom - tr_nom)
    el_s = max(0.35, el)
    er_s = max(0.35, er)
    tl_star = 0.5 * (f_des + dt_des) / el_s
    tr_star = 0.5 * (f_des - dt_des) / er_s

    hi_l = tl_star > _MAX_THRUST
    lo_l = tl_star < _MIN_THRUST
    if np.any(hi_l):
        tl_star = np.where(hi_l, _MAX_THRUST, tl_star)
        tr_star = np.where(hi_l, (el * tl_star - dt_des) / er_s, tr_star)
    if np.any(lo_l):
        tl_star = np.where(lo_l, _MIN_THRUST, tl_star)
        tr_star = np.where(lo_l, (el * tl_star - dt_des) / er_s, tr_star)

    hi_r = tr_star > _MAX_THRUST
    lo_r = tr_star < _MIN_THRUST
    if np.any(hi_r):
        tr_star = np.where(hi_r, _MAX_THRUST, tr_star)
        tl_star = np.where(hi_r, (er * tr_star + dt_des) / el_s, tl_star)
    if np.any(lo_r):
        tr_star = np.where(lo_r, _MIN_THRUST, tr_star)
        tl_star = np.where(lo_r, (er * tr_star + dt_des) / el_s, tl_star)

    tl_star = np.clip(tl_star, _MIN_THRUST, _MAX_THRUST)
    tr_star = np.clip(tr_star, _MIN_THRUST, _MAX_THRUST)
    out = np.empty_like(act, dtype=np.float32)
    out[:, 0] = np.clip((tl_star - tl_prev) / 500.0, -1.0, 1.0).astype(np.float32)
    out[:, 1] = np.clip((tr_star - tr_prev) / 500.0, -1.0, 1.0).astype(np.float32)
    return out


def compute_hold_substeps(context: dict[str, Any]) -> int:
    """根据 decision_context 的 (elapsed_time, step_count, dt) 严格推导当前控制步剩余保持子步数（0..9）。"""
    dt_ctx = float(context.get("dt", _DT))
    if dt_ctx <= 1e-9:
        return 0
    step_cnt = int(context.get("step_count", 0))
    el_t = float(context.get("elapsed_time", 0.0))
    phase_sub = int(round((el_t - step_cnt * _SUBSTEPS * dt_ctx) / dt_ctx))
    if 1 <= phase_sub < _SUBSTEPS:
        return _SUBSTEPS - phase_sub
    return 0


def _encode_local_goal_batch_np(
    x: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    vrx: np.ndarray,
    vry: np.ndarray,
    yaw_r: np.ndarray,
    t_l: np.ndarray,
    t_r: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    obs_x: np.ndarray,
    obs_y: np.ndarray,
    obs_vx: np.ndarray,
    obs_vy: np.ndarray,
    obs_rad: np.ndarray,
    map_w: float,
    map_h: float,
    sensor_range: float,
    boat_radius: float,
    out: np.ndarray,
) -> np.ndarray:
    """向量化 45D local_goal 编码（与 Env/observation.py 逐维误差 < 1e-6）。"""
    c = np.cos(theta)
    s = np.sin(theta)

    vgx = vrx + cx
    vgy = vry + cy
    dtx = tx - x
    dty = ty - y

    inv_diag = np.float32(1.0 / max(math.hypot(map_w, map_h), 1e-6))
    inv_sr = np.float32(1.0 / max(sensor_range, 1e-6))

    out.fill(0.0)
    out[:, 0] = x / map_w
    out[:, 1] = y / map_h
    out[:, 2] = s
    out[:, 3] = c
    out[:, 4] = (c * vgx + s * vgy) * 0.2
    out[:, 5] = (-s * vgx + c * vgy) * 0.2
    out[:, 6] = yaw_r
    out[:, 7] = t_l * 0.001
    out[:, 8] = t_r * 0.001
    tb_x = (c * dtx + s * dty) * inv_diag
    tb_y = (-s * dtx + c * dty) * inv_diag
    out[:, 9] = tb_x
    out[:, 10] = tb_y
    out[:, 11] = tb_x
    out[:, 12] = tb_y
    out[:, 13] = (c * cx + s * cy) * 0.2
    out[:, 14] = (-s * cx + c * cy) * 0.2

    M = obs_rad.shape[0]
    if M > 0:
        dx = obs_x[None, :] - x[:, None]  # (B, M)
        dy = obs_y[None, :] - y[:, None]  # (B, M)
        dist = np.sqrt(dx * dx + dy * dy)
        rad_b = obs_rad[None, :]
        vis = dist <= (sensor_range + rad_b)
        clear = dist - rad_b - boat_radius
        sort_key = np.where(vis, clear, 1e6)

        K = 5 if M >= 5 else M
        if M > K:
            part = np.argpartition(sort_key, K - 1, axis=1)[:, :K]
            part_vals = np.take_along_axis(sort_key, part, axis=1)
            sub_ord = np.argsort(part_vals, axis=1)
            top_idx = np.take_along_axis(part, sub_ord, axis=1)
            top_vals = np.take_along_axis(part_vals, sub_ord, axis=1)
        else:
            top_idx = np.argsort(sort_key, axis=1)
            top_vals = np.take_along_axis(sort_key, top_idx, axis=1)

        valid_k = (top_vals < 5e5).astype(np.float32)
        dx_k = np.take_along_axis(dx, top_idx, axis=1)
        dy_k = np.take_along_axis(dy, top_idx, axis=1)
        ovx_k = obs_vx[top_idx]
        ovy_k = obs_vy[top_idx]
        rad_k = obs_rad[top_idx]

        c1 = c[:, None]
        s1 = s[:, None]
        rx_k = (c1 * dx_k + s1 * dy_k) * inv_sr * valid_k
        ry_k = (-s1 * dx_k + c1 * dy_k) * inv_sr * valid_k
        rvx_k = (c1 * ovx_k + s1 * ovy_k) * 0.2 * valid_k
        rvy_k = (-s1 * ovx_k + c1 * ovy_k) * 0.2 * valid_k
        rr_k = rad_k * inv_sr * valid_k

        for k in range(K):
            off = 15 + 5 * k
            out[:, off] = rx_k[:, k]
            out[:, off + 1] = ry_k[:, k]
            out[:, off + 2] = rvx_k[:, k]
            out[:, off + 3] = rvy_k[:, k]
            out[:, off + 4] = rr_k[:, k]
        out[:, 40 : 40 + K] = valid_k
    return out


def _apply_bounce_np(
    vrx: np.ndarray,
    vry: np.ndarray,
    yaw_r: np.ndarray,
    theta: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    ovx: np.ndarray,
    ovy: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    hit_mask: np.ndarray,
) -> np.ndarray:
    """原地执行向量化刚体弹性反弹（与 Env/env.py Robot.apply_rigid_bounce 严格一致），返回 v_imp。"""
    v_imp = np.zeros_like(vrx)
    idx = np.flatnonzero(hit_mask)
    if len(idx) == 0:
        return v_imp
    vgx = vrx[idx] + cx[idx]
    vgy = vry[idx] + cy[idx]
    rvx = vgx - ovx[idx]
    rvy = vgy - ovy[idx]
    nxi, nyi = nx[idx], ny[idx]
    vn = rvx * nxi + rvy * nyi
    vi = np.maximum(0.0, -vn)
    v_imp[idx] = vi
    sub_b = vn < 0.0
    if np.any(sub_b):
        bi = idx[sub_b]
        nxb, nyb = nxi[sub_b], nyi[sub_b]
        txb, tyb = -nyb, nxb
        vnb = vn[sub_b]
        vtb = rvx[sub_b] * txb + rvy[sub_b] * tyb
        vgx_n = vgx[sub_b] - (1.0 + _RESTITUTION) * vnb * nxb - _TANGENTIAL_DAMPING * vtb * txb
        vgy_n = vgy[sub_b] - (1.0 + _RESTITUTION) * vnb * nyb - _TANGENTIAL_DAMPING * vtb * tyb
        vrx[bi] = vgx_n - cx[bi]
        vry[bi] = vgy_n - cy[bi]
        thb = theta[bi]
        lever = np.cos(thb) * nyb - np.sin(thb) * nxb
        dr = np.clip(_YAW_PERTURB * vi[sub_b] * lever, -0.8, 0.8)
        yaw_r[bi] = np.clip(yaw_r[bi] + dr, -1.5, 1.5)
    return v_imp


def build_sigma_point_stress_batch(
    context: dict[str, Any],
    candidate_targets: np.ndarray,
    *,
    sysid_state: dict[str, float] | None = None,
    alpha_stress: float = 1.0,
    sensor_range: float = 20.0,
    max_objects: int = 5,
    observed_obstacles: list[dict[str, Any]] | None = None,
    recent_damage_events: list[dict[str, Any]] | None = None,
    last_known_damage: float | None = None,
) -> dict[str, Any]:
    """为 Top-C 候选目标构造 (C*5) 确定性 5 点 Sigma-Point 物理应力初始批次（严守局部感知边界与冷却窗状态）。"""
    targets = np.asarray(candidate_targets, dtype=np.float32).reshape(-1, 2)
    C = int(len(targets))
    K = 5
    B = C * K
    pos = np.asarray(context["position"], dtype=np.float32).reshape(2)
    vel_r = np.asarray(context["velocity_r"], dtype=np.float32).reshape(3)
    cur = np.asarray(context["current"], dtype=np.float32).reshape(2)
    theta0 = float(context["heading"])
    tl0 = float(context["left_thrust"])
    tr0 = float(context["right_thrust"])
    dmg0 = float(context.get("damage", 0.0))
    t_dec = float(context.get("elapsed_time", 0.0))
    boat_radius = float(context.get("boat_radius", _BOAT_RADIUS))

    st = sysid_state or {}
    eta_l0 = float(np.clip(st.get("eta_left", 1.0), 0.15, 1.15))
    eta_r0 = float(np.clip(st.get("eta_right", 1.0), 0.15, 1.15))
    damp0 = float(np.clip(st.get("damping_scale", 1.0), 0.5, 3.0))
    a_s = float(np.clip(alpha_stress, 1.0, 2.2))

    cx = np.empty(B, dtype=np.float32)
    cy = np.empty(B, dtype=np.float32)
    tx = np.empty(B, dtype=np.float32)
    ty = np.empty(B, dtype=np.float32)
    yaw_r = np.full(B, float(vel_r[2]), dtype=np.float32)
    eta_l = np.full(B, eta_l0, dtype=np.float32)
    eta_r = np.full(B, eta_r0, dtype=np.float32)

    for ci in range(C):
        d = targets[ci] - pos
        dn = float(math.hypot(float(d[0]), float(d[1])))
        if dn > 1e-6:
            ux, uy = float(d[0]) / dn, float(d[1]) / dn
        else:
            ux, uy = math.cos(theta0), math.sin(theta0)
        nx, ny = -uy, ux
        base = ci * K
        tx[base : base + K] = targets[ci, 0]
        ty[base : base + K] = targets[ci, 1]
        cx[base : base + K] = cur[0]
        cy[base : base + K] = cur[1]

        d_cur = 0.25 * a_s
        cx[base + 1] = float(np.clip(cur[0] + d_cur * nx, -2.0, 2.0))
        cy[base + 1] = float(np.clip(cur[1] + d_cur * ny, -2.0, 2.0))
        cx[base + 2] = float(np.clip(cur[0] - d_cur * nx, -2.0, 2.0))
        cy[base + 2] = float(np.clip(cur[1] - d_cur * ny, -2.0, 2.0))

        d_yaw = 0.06 * a_s
        d_eta = 0.04 * a_s
        yaw_r[base + 3] = float(np.clip(vel_r[2] + d_yaw, -1.5, 1.5))
        eta_l[base + 3] = float(np.clip(eta_l0 * (1.0 + d_eta), 0.15, 1.15))
        eta_r[base + 3] = float(np.clip(eta_r0 * (1.0 - d_eta), 0.15, 1.15))

        yaw_r[base + 4] = float(np.clip(vel_r[2] - d_yaw, -1.5, 1.5))
        eta_l[base + 4] = float(np.clip(eta_l0 * (1.0 - d_eta), 0.15, 1.15))
        eta_r[base + 4] = float(np.clip(eta_r0 * (1.0 + d_eta), 0.15, 1.15))

    # 严格局部感知边界：优先消耗来自真实观测缓存的因果快照 observed_obstacles（<=max_objects）；
    # 未提供时（t=0 首决策或独立单测）严格按 sensor_range + r 截断并取表面净空最近的 <=max_objects 个障碍
    px0, py0 = float(pos[0]), float(pos[1])
    selected_obs: list[tuple[float, float, float, float, float, int | None, float | None]] = []
    if observed_obstacles is not None:
        for o in observed_obstacles[: int(max_objects)]:
            ox, oy, orad = float(o["x"]), float(o["y"]), float(o["radius"])
            ovx, ovy = float(o.get("vx", 0.0)), float(o.get("vy", 0.0))
            dist_o = math.hypot(ox - px0, oy - py0)
            if dist_o <= float(sensor_range) + orad + 1.5:
                selected_obs.append(
                    (ox, oy, ovx, ovy, orad, o.get("orig_idx"), o.get("last_damage_offset"))
                )
    else:
        raw_obs = context.get("obstacles", [])
        candidates_obs: list[tuple[float, float, float, float, float, float, int, float | None]] = []
        for orig_i, o in enumerate(raw_obs):
            if isinstance(o, dict):
                ox, oy, orad = float(o["x"]), float(o["y"]), float(o["radius"])
                ovx, ovy = float(o.get("vx", 0.0)), float(o.get("vy", 0.0))
                ld_off = o.get("last_damage_offset")
            else:
                ox, oy, orad = float(o.x), float(o.y), float(o.radius)
                ovx, ovy = float(getattr(o, "vx", 0.0)), float(getattr(o, "vy", 0.0))
                ld_off = getattr(o, "last_damage_offset", None)
            dist_o = math.hypot(ox - px0, oy - py0)
            if dist_o <= float(sensor_range) + orad:
                clear_o = dist_o - orad - boat_radius
                candidates_obs.append((clear_o, ox, oy, ovx, ovy, orad, orig_i, ld_off))
        candidates_obs.sort(key=lambda item: item[0])
        for _, ox, oy, ovx, ovy, orad, orig_i, ld_off in candidates_obs[: int(max_objects)]:
            selected_obs.append((ox, oy, ovx, ovy, orad, orig_i, ld_off))

    M = len(selected_obs)
    if M > 0:
        obs_x = np.asarray([item[0] for item in selected_obs], dtype=np.float32)
        obs_y = np.asarray([item[1] for item in selected_obs], dtype=np.float32)
        obs_vx = np.asarray([item[2] for item in selected_obs], dtype=np.float32)
        obs_vy = np.asarray([item[3] for item in selected_obs], dtype=np.float32)
        obs_rad = np.asarray([item[4] for item in selected_obs], dtype=np.float32)
        init_dmg_t = np.full((M,), -1e9, dtype=np.float32)
        for m, (_, _, _, _, _, _, ld_off) in enumerate(selected_obs):
            if ld_off is not None:
                init_dmg_t[m] = np.float32(ld_off)

        # 严格可信同源冷却规则：
        #   - 仅当局部障碍带有可信源身份 orig_idx 时，才按精确同源 src == f"obs_{orig_idx}" 恢复冷却窗；
        #   - 生产无 ID 带噪局部感知快照（CausalNearfieldTelemetry）中，障碍观测半径含 von-Mises 噪声且
        #     源障碍可能掉出前 5 槽，任何几何最近邻猜测均可能误豁免未撞障碍并扭曲损耗/瘫痪分层；
        #     因此无 ID 路径绝不做几何冷却豁免（安全保守），recent_damage_events 仅保留诊断记录。
        if recent_damage_events:
            for ev in recent_damage_events:
                t_hit = float(ev.get("t", -1e9))
                age = t_dec - t_hit
                if age < -1e-6 or age >= _DMG_COOLDOWN:
                    continue
                src = str(ev.get("source", ""))
                if not src.startswith("obs_"):
                    continue
                offset = float(t_hit - t_dec)
                for m, item in enumerate(selected_obs):
                    if item[5] is not None and src == f"obs_{item[5]}":
                        init_dmg_t[m] = max(float(init_dmg_t[m]), offset)
    else:
        obs_x = np.zeros((0,), dtype=np.float32)
        obs_y = np.zeros((0,), dtype=np.float32)
        obs_vx = np.zeros((0,), dtype=np.float32)
        obs_vy = np.zeros((0,), dtype=np.float32)
        obs_rad = np.zeros((0,), dtype=np.float32)
        init_dmg_t = np.zeros((0,), dtype=np.float32)

    map_size = np.asarray(context["map_size"], dtype=np.float32).reshape(2)
    return {
        "C": C,
        "K": K,
        "B": B,
        "x": np.full(B, px0, dtype=np.float32),
        "y": np.full(B, py0, dtype=np.float32),
        "theta": np.full(B, theta0, dtype=np.float32),
        "vrx": np.full(B, float(vel_r[0]), dtype=np.float32),
        "vry": np.full(B, float(vel_r[1]), dtype=np.float32),
        "yaw_r": yaw_r,
        "t_l": np.full(B, tl0, dtype=np.float32),
        "t_r": np.full(B, tr0, dtype=np.float32),
        "damage": np.full(B, dmg0, dtype=np.float32),
        "dmg0": dmg0,
        "eta_l_est": eta_l0,
        "eta_r_est": eta_r0,
        "cx": cx,
        "cy": cy,
        "tx": tx,
        "ty": ty,
        "eta_l": eta_l,
        "eta_r": eta_r,
        "damp_scale": np.full(B, damp0, dtype=np.float32),
        "obs_x": obs_x,
        "obs_y": obs_y,
        "obs_vx": obs_vx,
        "obs_vy": obs_vy,
        "obs_rad": obs_rad,
        "init_dmg_t": init_dmg_t,
        "map_w": float(map_size[0]),
        "map_h": float(map_size[1]),
        "visit_radius": float(context.get("visit_radius", 3.0)),
        "boat_radius": boat_radius,
    }


def rollout_nearfield_stress(
    actor: nn.Module,
    context: dict[str, Any],
    candidate_targets: np.ndarray,
    *,
    sysid_state: dict[str, float] | None = None,
    alpha_stress: float = 1.0,
    horizon_steps: int = 10,
    sensor_range: float = 20.0,
    max_objects: int = 5,
    observed_obstacles: list[dict[str, Any]] | None = None,
    recent_damage_events: list[dict[str, Any]] | None = None,
    last_known_damage: float | None = None,
    enable_compensation: bool = False,
    asym_deadzone: float = 0.08,
    hold_substeps: int | None = None,
    d_safe: float = 2.0,
    tau_clear: float = 0.5,
    beta_clear: float = 1.8,
    beta_dmg: float = 6.0,
    beta_coll: float = 12.0,
    beta_par: float = 35.0,
    beta_wall: float = 1.5,
) -> dict[str, np.ndarray]:
    """用实时闭环控制器（Actor + 可选冻结逆补偿）在向量化 3-DOF 物理模型中执行确定性 5 点 Sigma-Point 近场压力推演。"""
    init = build_sigma_point_stress_batch(
        context,
        candidate_targets,
        sysid_state=sysid_state,
        alpha_stress=alpha_stress,
        sensor_range=sensor_range,
        max_objects=max_objects,
        observed_obstacles=observed_obstacles,
        recent_damage_events=recent_damage_events,
        last_known_damage=last_known_damage,
    )
    C, K, B = init["C"], init["K"], init["B"]
    x, y, theta = init["x"], init["y"], init["theta"]
    vrx, vry, yaw_r = init["vrx"], init["vry"], init["yaw_r"]
    t_l, t_r, damage = init["t_l"], init["t_r"], init["damage"]
    cx, cy, tx, ty = init["cx"], init["cy"], init["tx"], init["ty"]
    eta_l, eta_r, damp_scale = init["eta_l"], init["eta_r"], init["damp_scale"]
    eta_l_est, eta_r_est = float(init["eta_l_est"]), float(init["eta_r_est"])
    obs_x, obs_y = init["obs_x"], init["obs_y"]
    obs_vx, obs_vy, obs_rad = init["obs_vx"], init["obs_vy"], init["obs_rad"]
    map_w, map_h = init["map_w"], init["map_h"]
    visit_radius, boat_radius = init["visit_radius"], init["boat_radius"]
    M = obs_rad.shape[0]
    min_d_mat = (boat_radius + obs_rad)[None, :]
    obs_hi_x = map_w - obs_rad
    obs_hi_y = map_h - obs_rad
    x_hi_wall = float(map_w - boat_radius)
    y_hi_wall = float(map_h - boat_radius)
    vr_sq = float(visit_radius * visit_radius)
    dt_f = np.float32(_DT)
    dt_m0 = np.float32(_INV_M0_DT)
    dt_m1 = np.float32(_INV_M1_DT)
    dt_m2 = np.float32(_INV_M2_DT)
    mass_f = np.float32(_M)
    hw_f = np.float32(_HALF_WIDTH)
    two_pi_f = np.float32(_TWO_PI)

    sim_t = np.zeros(B, dtype=np.float32)
    path_len = np.zeros(B, dtype=np.float32)
    min_signed_clear = np.full(B, 100.0, dtype=np.float32)
    collided = np.zeros(B, dtype=bool)
    wall_hit = np.zeros(B, dtype=bool)
    paralyzed = np.zeros(B, dtype=bool)
    reached = np.zeros(B, dtype=bool)
    active = np.ones(B, dtype=bool)
    all_active = True
    last_dmg_t = np.broadcast_to(init["init_dmg_t"][None, :], (B, M)).copy()
    zeros_b = np.zeros(B, dtype=np.float32)
    s_buf = np.zeros((B, 45), dtype=np.float32)
    dx_m = np.empty((B, M), dtype=np.float32) if M > 0 else None
    dy_m = np.empty((B, M), dtype=np.float32) if M > 0 else None
    tmp_m = np.empty((B, M), dtype=np.float32) if M > 0 else None
    obs_dx_step = (obs_vx * dt_f).astype(np.float32) if M > 0 else None
    obs_dy_step = (obs_vy * dt_f).astype(np.float32) if M > 0 else None
    has_obs_vel = bool(M > 0 and (np.any(obs_vx != 0.0) or np.any(obs_vy != 0.0)))

    dmg_eff = np.maximum(np.float32(0.0), np.float32(1.0) - damage)
    dmg_damp = (np.float32(1.0) + np.float32(0.5) * damage) * damp_scale
    fl_scale = dmg_eff * eta_l
    fr_scale = dmg_eff * eta_r
    f_l = t_l * fl_scale
    f_r = t_r * fr_scale
    f_sum = f_l + f_r
    f_diff_hw = (f_l - f_r) * hw_f

    np_layers = _extract_td3_actor_numpy(actor)
    hold_sub = compute_hold_substeps(context) if hold_substeps is None else max(0, int(hold_substeps))

    # 构造严格对齐 Env/env.py 的子步调度：若有剩余保持子步则先无动作更新保持现有推力，随后运行 horizon_steps 个完整控制步
    schedule: list[tuple[bool, int]] = []
    if hold_sub > 0:
        schedule.append((False, hold_sub))
    for _ in range(int(horizon_steps)):
        schedule.append((True, _SUBSTEPS))

    for is_new_ctrl, n_sub in schedule:
        if not np.any(active):
            break
        if is_new_ctrl:
            _encode_local_goal_batch_np(
                x, y, theta, vrx, vry, yaw_r, t_l, t_r, cx, cy, tx, ty,
                obs_x, obs_y, obs_vx, obs_vy, obs_rad,
                map_w, map_h, float(sensor_range), boat_radius, s_buf,
            )
            act = np.clip(_actor_forward_fast(s_buf, actor, np_layers), -1.0, 1.0)
            if enable_compensation:
                act = apply_compensator_batch_np(
                    act, t_l, t_r, eta_l_est, eta_r_est, asym_deadzone=asym_deadzone
                )
            a0, a1 = act[:, 0], act[:, 1]
        else:
            a0 = a1 = zeros_b

        step_start_x = x.copy()
        step_start_y = y.copy()

        for sub in range(n_sub):
            sub_all_active = all_active
            sub_active = active if all_active else active.copy()

            vgx = vrx + cx
            vgy = vry + cy
            if sub_all_active:
                x += vgx * dt_f
                y += vgy * dt_f
                theta = np.mod(theta + yaw_r * dt_f, two_pi_f)
                sim_t += dt_f
                if is_new_ctrl and sub == 0:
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
                if is_new_ctrl and sub == 0:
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
                obs_x = np.clip(obs_x + obs_dx_step, obs_rad, obs_hi_x)
                obs_y = np.clip(obs_y + obs_dy_step, obs_rad, obs_hi_y)

            # 边界刚体反弹（快速包围盒守卫，绝大多数无越界子步零分配）
            if float(x.min()) < boat_radius or float(x.max()) > x_hi_wall:
                hit_w_lo = active & (x < boat_radius)
                hit_w_hi = active & (x > x_hi_wall)
                hit_wx = hit_w_lo | hit_w_hi
                if np.any(hit_wx):
                    x[hit_w_lo] = boat_radius
                    x[hit_w_hi] = x_hi_wall
                    nx_w = np.where(hit_w_lo, 1.0, -1.0).astype(np.float32)
                    _apply_bounce_np(vrx, vry, yaw_r, theta, nx_w, zeros_b, zeros_b, zeros_b, cx, cy, hit_wx)
                    wall_hit |= hit_wx

            if float(y.min()) < boat_radius or float(y.max()) > y_hi_wall:
                hit_h_lo = active & (y < boat_radius)
                hit_h_hi = active & (y > y_hi_wall)
                hit_wy = hit_h_lo | hit_h_hi
                if np.any(hit_wy):
                    y[hit_h_lo] = boat_radius
                    y[hit_h_hi] = y_hi_wall
                    ny_w = np.where(hit_h_lo, 1.0, -1.0).astype(np.float32)
                    _apply_bounce_np(vrx, vry, yaw_r, theta, zeros_b, ny_w, zeros_b, zeros_b, cx, cy, hit_wy)
                    wall_hit |= hit_wy

            # 障碍分离前有符号净空 + 同子步全障碍逐一刚体分离反弹与冷却窗损耗（严格对齐 Env/env.py:1148-1174）
            if M > 0:
                np.subtract(x[:, None], obs_x, out=dx_m)
                np.subtract(y[:, None], obs_y, out=dy_m)
                np.multiply(dx_m, dx_m, out=tmp_m)
                tmp_m += dy_m * dy_m
                np.sqrt(tmp_m, out=tmp_m)
                tmp_m -= min_d_mat
                sub_min = tmp_m.min(axis=1)
                if sub_all_active:
                    np.minimum(min_signed_clear, sub_min, out=min_signed_clear)
                else:
                    min_signed_clear = np.where(sub_active, np.minimum(min_signed_clear, sub_min), min_signed_clear)

                if float(sub_min.min()) <= 0.0:
                    hit_any = active & (sub_min <= 0.0)
                    if np.any(hit_any):
                        collided |= hit_any
                        dmg_changed = False
                        for bi in np.flatnonzero(hit_any):
                            hits_b = np.flatnonzero(tmp_m[bi] <= 0.0)
                            for oi in hits_b:
                                if not active[bi]:
                                    break
                                ox_h = float(obs_x[oi])
                                oy_h = float(obs_y[oi])
                                orad_h = float(obs_rad[oi])
                                dx_h = float(x[bi]) - ox_h
                                dy_h = float(y[bi]) - oy_h
                                d_h = math.hypot(dx_h, dy_h)
                                if d_h > 1e-9:
                                    nx_o, ny_o = dx_h / d_h, dy_h / d_h
                                else:
                                    nx_o, ny_o = 1.0, 0.0
                                sep_r = boat_radius + orad_h + 1e-3
                                px_new = ox_h + nx_o * sep_r
                                py_new = oy_h + ny_o * sep_r
                                px_clip = min(max(px_new, boat_radius), x_hi_wall)
                                py_clip = min(max(py_new, boat_radius), y_hi_wall)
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
                                    damage[bi] = min(1.0, float(damage[bi]) + delta_d)
                                    last_dmg_t[bi, oi] = sim_t[bi]
                                    dmg_changed = True
                                    if float(damage[bi]) >= 1.0 - 1e-9:
                                        damage[bi] = 1.0
                                        t_l[bi] = 0.0
                                        t_r[bi] = 0.0
                                        paralyzed[bi] = True
                                        active[bi] = False
                                        all_active = False
                        if dmg_changed:
                            dmg_eff = np.maximum(np.float32(0.0), np.float32(1.0) - damage)
                            dmg_damp = (np.float32(1.0) + np.float32(0.5) * damage) * damp_scale
                            fl_scale = dmg_eff * eta_l
                            fr_scale = dmg_eff * eta_r
                            f_l = t_l * fl_scale
                            f_r = t_r * fr_scale
                            f_sum = f_l + f_r
                            f_diff_hw = (f_l - f_r) * hw_f

            dist_g_sq = (tx - x) ** 2 + (ty - y) ** 2
            if float(dist_g_sq.min()) <= vr_sq:
                newly_reach = active & (dist_g_sq <= vr_sq)
                if np.any(newly_reach):
                    reached |= newly_reach
                    active &= ~newly_reach
                    all_active = bool(np.all(active))
            if not np.any(active):
                break
        path_len += np.sqrt((x - step_start_x) ** 2 + (y - step_start_y) ** 2)

    dmg_delta = np.maximum(0.0, damage - np.float32(init["dmg0"]))
    alive_unreached = (~collided) & (~paralyzed) & (~reached)
    # 数值稳定的 softplus((d_safe - min_signed_clear) / tau_clear)
    z_c = (float(d_safe) - min_signed_clear.astype(np.float64)) / max(float(tau_clear), 1e-3)
    clear_pen = np.where(z_c > 20.0, z_c, np.log1p(np.exp(np.clip(z_c, -40.0, 20.0)))).astype(np.float32)
    stress_cost = (
        float(beta_clear) * clear_pen
        + float(beta_dmg) * dmg_delta
        + float(beta_coll) * collided.astype(np.float32)
        + float(beta_par) * paralyzed.astype(np.float32)
        + float(beta_wall) * wall_hit.astype(np.float32)
    )

    end_pos = np.stack([x, y], axis=-1).reshape(C, K, 2)
    end_vel = np.stack([vrx + cx, vry + cy], axis=-1).reshape(C, K, 2)
    end_vel_r = np.stack([vrx, vry], axis=-1).reshape(C, K, 2)
    end_thrust = np.stack([t_l, t_r], axis=-1).reshape(C, K, 2)

    return {
        "min_signed_clear": min_signed_clear.reshape(C, K),
        "collided": collided.reshape(C, K),
        "wall_hit": wall_hit.reshape(C, K),
        "paralyzed": paralyzed.reshape(C, K),
        "reached": reached.reshape(C, K),
        "alive_unreached": alive_unreached.reshape(C, K),
        "dmg_delta": dmg_delta.reshape(C, K),
        "elapsed_s": sim_t.reshape(C, K),
        "path_len_m": path_len.reshape(C, K),
        "end_pos": end_pos,
        "end_heading": theta.reshape(C, K),
        "end_vel": end_vel,
        "end_vel_r": end_vel_r,
        "end_yaw_r": yaw_r.reshape(C, K),
        "end_thrust": end_thrust,
        "end_damage": damage.reshape(C, K),
        "stress_cost": stress_cost.reshape(C, K),
        "num_local_obstacles": int(M),
        "hold_substeps": int(hold_sub),
    }
