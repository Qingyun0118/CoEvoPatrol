"""CoEvoPatrol 航段对齐动态走廊特征提取（严格基于 decision_context，零全局流场泄露）。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

CORRIDOR_MAX_OBSTACLES = 12
EGO_FEAT_DIM = 26
OBS_FEAT_DIM = 11
TRAJ_NUM_POINTS = 16
ARRIVAL_DIM = 7
COST_DIM = 5  # [PL, PT, EC, Sm, S_hinge]
JOINT_U_DIM = TRAJ_NUM_POINTS * 2 + ARRIVAL_DIM + COST_DIM + 1  # 32 + 7 + 5 + 1(dmg) = 45

DEFAULT_SYSID_STATE = {
    "eta_left": 1.0,
    "eta_right": 1.0,
    "damping_scale": 1.0,
    "flow_volatility": 0.0,
    "sensor_volatility": 0.0,
}


def _flow_trend_from_history(
    current: np.ndarray,
    flow_history: np.ndarray | None,
    flow_history_times: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    """从因果历史流场记录估计近期海流变化趋势 (du_x, du_y) 与波动强度。

    Env/env.py 中每条记录格式为 [x, y, u, v]（形状 (T, 4)）；兼容旧版 (T, 2) 纯流速数组。
    """
    if flow_history is None:
        return np.zeros(2, dtype=np.float64), 0.0
    raw = np.asarray(flow_history, dtype=np.float64)
    if raw.ndim == 2 and raw.shape[1] >= 4:
        uv = raw[:, 2:4]
    elif raw.ndim == 2 and raw.shape[1] == 2:
        uv = raw
    elif raw.ndim == 1 and raw.size >= 4 and raw.size % 4 == 0:
        uv = raw.reshape(-1, 4)[:, 2:4]
    else:
        return np.zeros(2, dtype=np.float64), 0.0

    n = len(uv)
    if n < 2:
        return np.zeros(2, dtype=np.float64), 0.0
    if flow_history_times is not None and len(flow_history_times) == n:
        ft = np.asarray(flow_history_times, dtype=np.float64).reshape(-1)
        t_now = float(ft[-1])
        # 取过去 ~10s 窗口内的首尾流速差异估计趋势（单位化至 10s 等效变化量 m/s）
        idx = int(np.searchsorted(ft, t_now - 10.0))
        idx = min(max(0, idx), n - 2)
        dt = max(1.0, t_now - float(ft[idx]))
        du = (uv[-1] - uv[idx]) / dt * 10.0
        win = uv[max(0, n - 20):]
        diffs = np.diff(win, axis=0)
        vol = float(np.mean(np.linalg.norm(diffs, axis=1))) * 4.0 if len(diffs) > 0 else 0.0
    else:
        idx = max(0, n - 20)
        du = uv[-1] - uv[idx]
        diffs = np.diff(uv[idx:], axis=0)
        vol = float(np.mean(np.linalg.norm(diffs, axis=1))) * 4.0 if len(diffs) > 0 else 0.0
    return np.clip(du, -2.0, 2.0), float(np.clip(vol, 0.0, 2.0))


def _obstacles_to_array(obstacles: list | np.ndarray) -> np.ndarray:
    """转为 (M, 6) 数组：[x, y, radius, movable, vx, vy]。"""
    if obstacles is None or len(obstacles) == 0:
        return np.zeros((0, 6), dtype=np.float64)
    if isinstance(obstacles, np.ndarray) and obstacles.ndim == 2 and obstacles.shape[1] == 6:
        return obstacles.astype(np.float64, copy=False)
    rows = []
    for o in obstacles:
        if isinstance(o, dict):
            rows.append([
                float(o["x"]),
                float(o["y"]),
                float(o["radius"]),
                1.0 if bool(o.get("movable", False)) else 0.0,
                float(o.get("vx", 0.0)),
                float(o.get("vy", 0.0)),
            ])
        else:
            rows.append([
                float(o.x),
                float(o.y),
                float(o.radius),
                1.0 if bool(getattr(o, "movable", False)) else 0.0,
                float(getattr(o, "vx", 0.0)),
                float(getattr(o, "vy", 0.0)),
            ])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 6)


def _min_boundary_dist(pt: np.ndarray, map_size: np.ndarray) -> float:
    return float(min(pt[0], pt[1], map_size[0] - pt[0], map_size[1] - pt[1]))


def extract_leg_features(
    start_pos: np.ndarray,
    target_pos: np.ndarray,
    *,
    heading: float,
    velocity: np.ndarray,
    velocity_r: np.ndarray,
    left_thrust: float,
    right_thrust: float,
    damage: float,
    current: np.ndarray,
    flow_trend: np.ndarray,
    flow_vol: float,
    map_size: np.ndarray,
    boat_radius: float,
    obs_array: np.ndarray,
    is_immediate: bool = True,
    sysid_state: dict[str, float] | None = None,
    nominal_speed: float = 2.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """提取单条候选航段的航段对齐特征 (ego_26, obs_12x11, mask_12)。"""
    p0 = np.asarray(start_pos, dtype=np.float64).reshape(2)
    pt = np.asarray(target_pos, dtype=np.float64).reshape(2)
    ms = np.asarray(map_size, dtype=np.float64).reshape(2)
    diag = float(np.hypot(ms[0], ms[1]))

    d = pt - p0
    dist = float(np.hypot(d[0], d[1]))
    alpha = math.atan2(float(d[1]), float(d[0])) if dist > 1e-9 else float(heading)
    ca, sa = math.cos(alpha), math.sin(alpha)

    def _rot(vec2: np.ndarray) -> tuple[float, float]:
        vx, vy = float(vec2[0]), float(vec2[1])
        return ca * vx + sa * vy, -sa * vx + ca * vy

    vg_par, vg_perp = _rot(velocity[:2])
    vr_par, vr_perp = _rot(velocity_r[:2])
    uc_par, uc_perp = _rot(current[:2])
    duc_par, duc_perp = _rot(flow_trend[:2])
    yaw_rate = float(velocity[2]) if len(velocity) >= 3 else 0.0

    dtheta = float(heading) - alpha
    mid = 0.5 * (p0 + pt)
    b_start = np.clip(_min_boundary_dist(p0, ms) / 50.0, 0.0, 1.0)
    b_mid = np.clip(_min_boundary_dist(mid, ms) / 50.0, 0.0, 1.0)
    b_end = np.clip(_min_boundary_dist(pt, ms) / 50.0, 0.0, 1.0)

    sid = DEFAULT_SYSID_STATE if sysid_state is None else sysid_state
    eta_l = float(np.clip(sid.get("eta_left", 1.0), 0.3, 1.15))
    eta_r = float(np.clip(sid.get("eta_right", 1.0), 0.3, 1.15))
    ds = float(np.clip(sid.get("damping_scale", 1.0), 0.7, 2.8))
    fvol = float(np.clip(max(flow_vol, float(sid.get("flow_volatility", 0.0))), 0.0, 2.0))
    dmg = float(np.clip(damage, 0.0, 1.0))

    ego = np.array(
        [
            dist / diag,
            math.log1p(dist / 20.0) / 3.0,
            math.cos(dtheta),
            math.sin(dtheta),
            vg_par / 5.0,
            vg_perp / 5.0,
            vr_par / 5.0,
            vr_perp / 5.0,
            yaw_rate,
            float(left_thrust) / 1000.0,
            float(right_thrust) / 1000.0,
            dmg,
            max(0.0, 1.0 - dmg),
            uc_par / 2.0,
            uc_perp / 2.0,
            float(np.hypot(current[0], current[1])) / 2.0,
            duc_par,
            duc_perp,
            b_start,
            b_mid,
            b_end,
            eta_l,
            eta_r,
            (ds - 1.0) / 1.5,
            fvol / 2.0,
            1.0 if is_immediate else 0.0,
        ],
        dtype=np.float32,
    )

    obs_feats = np.zeros((CORRIDOR_MAX_OBSTACLES, OBS_FEAT_DIM), dtype=np.float32)
    obs_mask = np.zeros((CORRIDOR_MAX_OBSTACLES,), dtype=np.float32)

    if len(obs_array) == 0:
        return ego, obs_feats, obs_mask

    rel = obs_array[:, :2] - p0[None, :]
    x_loc = ca * rel[:, 0] + sa * rel[:, 1]
    y_loc = -sa * rel[:, 0] + ca * rel[:, 1]
    vx_loc = ca * obs_array[:, 4] + sa * obs_array[:, 5]
    vy_loc = -sa * obs_array[:, 4] + ca * obs_array[:, 5]
    comb_r = obs_array[:, 2] + float(boat_radius)
    movable = obs_array[:, 3]

    # 估计过障时刻并线性外推漂移障碍位置（远期边衰减外推系数避免高估过期线性轨迹）
    v_eff = max(0.8, float(nominal_speed) * min(eta_l, eta_r) / math.sqrt(max(0.8, ds)) + 0.5 * uc_par)
    t_pass = np.clip(x_loc / v_eff, 0.0, 50.0)
    if not is_immediate:
        t_pass = t_pass * 0.25
    hx_loc = x_loc + vx_loc * t_pass
    hy_loc = y_loc + vy_loc * t_pass

    # 计算障碍到直连线段 [(0,0), (dist,0)] 的精确最短距离（取当前与外推两者最小）
    L_safe = max(dist, 1e-6)
    cx_now = np.clip(x_loc, 0.0, dist)
    dseg_now = np.hypot(x_loc - cx_now, y_loc) - comb_r
    cx_ext = np.clip(hx_loc, 0.0, dist)
    dseg_ext = np.hypot(hx_loc - cx_ext, hy_loc) - comb_r
    dseg_min = np.minimum(dseg_now, dseg_ext)

    # 筛选走廊内障碍（沿航段前后各 25m、横向 50m 内）
    in_corr = (
        ((x_loc >= -25.0) & (x_loc <= dist + 25.0) & (np.abs(y_loc) <= 50.0))
        | ((hx_loc >= -25.0) & (hx_loc <= dist + 25.0) & (np.abs(hy_loc) <= 50.0))
    )
    cand_idx = np.flatnonzero(in_corr)
    if len(cand_idx) == 0:
        # 若走廊内无障碍，取全局最近 2 个障碍作为参考防止全零 mask 导致 Attention NaN
        cand_idx = np.argsort(dseg_min)[: min(2, len(obs_array))]
    else:
        order = np.argsort(dseg_min[cand_idx])
        cand_idx = cand_idx[order[:CORRIDOR_MAX_OBSTACLES]]

    L_div = max(dist, 10.0)
    k = len(cand_idx)
    c_now = np.abs(y_loc[cand_idx]) - comb_r[cand_idx]
    c_ext = np.abs(hy_loc[cand_idx]) - comb_r[cand_idx]

    obs_feats[:k, 0] = np.clip(x_loc[cand_idx] / L_div, -1.5, 2.5)
    obs_feats[:k, 1] = np.clip(y_loc[cand_idx] / 45.0, -2.0, 2.0)
    obs_feats[:k, 2] = comb_r[cand_idx] / 15.0
    obs_feats[:k, 3] = movable[cand_idx]
    obs_feats[:k, 4] = np.clip(vx_loc[cand_idx], -1.5, 1.5)
    obs_feats[:k, 5] = np.clip(vy_loc[cand_idx], -1.5, 1.5)
    obs_feats[:k, 6] = np.clip(hx_loc[cand_idx] / L_div, -1.5, 2.5)
    obs_feats[:k, 7] = np.clip(hy_loc[cand_idx] / 45.0, -2.0, 2.0)
    obs_feats[:k, 8] = np.clip(c_now / 20.0, -1.0, 2.5)
    obs_feats[:k, 9] = np.clip(c_ext / 20.0, -1.0, 2.5)
    obs_feats[:k, 10] = np.clip(dseg_min[cand_idx] / 45.0, -0.5, 2.0)
    obs_mask[:k] = 1.0
    return ego, obs_feats, obs_mask


def decode_arrival_local_to_world(
    arrival_local: np.ndarray,
    start_pos: np.ndarray,
    target_pos: np.ndarray,
    current: np.ndarray,
) -> dict[str, Any]:
    """将能力模型生成的航段对齐到达态 [dx/10, dy/10, cos(dθ), sin(dθ), v_par/5, v_perp/5, yaw_r] 还原至世界系。"""
    p0 = np.asarray(start_pos, dtype=np.float64).reshape(2)
    pt = np.asarray(target_pos, dtype=np.float64).reshape(2)
    cur = np.asarray(current, dtype=np.float64).reshape(2)
    arr = np.asarray(arrival_local, dtype=np.float64).reshape(-1)
    d = pt - p0
    alpha = math.atan2(float(d[1]), float(d[0])) if np.hypot(d[0], d[1]) > 1e-9 else 0.0
    ca, sa = math.cos(alpha), math.sin(alpha)

    dx, dy = float(np.clip(arr[0], -2.0, 2.0)) * 10.0, float(np.clip(arr[1], -2.0, 2.0)) * 10.0
    pos_w = pt + np.array([ca * dx - sa * dy, sa * dx + ca * dy], dtype=np.float64)
    dtheta = math.atan2(float(arr[3]), float(arr[2]))
    heading_w = (alpha + dtheta) % (2.0 * math.pi)
    v_par = float(np.clip(arr[4], -1.5, 1.5)) * 5.0
    v_perp = float(np.clip(arr[5], -1.5, 1.5)) * 5.0
    yaw_r = float(np.clip(arr[6], -1.5, 1.5))
    vg_x = ca * v_par - sa * v_perp
    vg_y = sa * v_par + ca * v_perp
    vel_w = np.array([vg_x, vg_y, yaw_r], dtype=np.float64)
    vel_r_w = np.array([vg_x - cur[0], vg_y - cur[1], yaw_r], dtype=np.float64)
    return {
        "position": pos_w,
        "heading": float(heading_w),
        "velocity": vel_w,
        "velocity_r": vel_r_w,
    }


def extract_context_leg_batch(
    context: dict[str, Any],
    pairs: list[tuple[np.ndarray, np.ndarray, bool]],
    *,
    sysid_state: dict[str, float] | None = None,
    pair_init_states: list[dict[str, Any] | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """给定 decision_context 与若干 (start_pos, target_pos, is_immediate) 边，批量提取特征。

    当提供 pair_init_states 时，远期边直接使用上一段梦境预测的到达艏向、速度、累积损耗与时间偏移，
    实现真正的多跳梦境到达态串联。
    """
    obs_arr = _obstacles_to_array(context["obstacles"])
    current = np.asarray(context["current"], dtype=np.float64).reshape(2)
    flow_trend, flow_vol = _flow_trend_from_history(
        current,
        context.get("flow_history"),
        context.get("flow_history_times"),
    )
    map_size = np.asarray(context["map_size"], dtype=np.float64).reshape(2)
    boat_r = float(context["boat_radius"])
    cur_heading = float(context["heading"])
    cur_vel = np.asarray(context["velocity"], dtype=np.float64)
    cur_vel_r = np.asarray(context["velocity_r"], dtype=np.float64)
    cur_lt = float(context["left_thrust"])
    cur_rt = float(context["right_thrust"])
    cur_dmg = float(context.get("damage", 0.0))

    n = len(pairs)
    egos = np.zeros((n, EGO_FEAT_DIM), dtype=np.float32)
    obs_b = np.zeros((n, CORRIDOR_MAX_OBSTACLES, OBS_FEAT_DIM), dtype=np.float32)
    mask_b = np.zeros((n, CORRIDOR_MAX_OBSTACLES), dtype=np.float32)

    nom_speed = 2.0
    for i, (s_pos, t_pos, is_imm) in enumerate(pairs):
        init_ov = None if pair_init_states is None else pair_init_states[i]
        use_obs_arr = obs_arr
        use_dmg = cur_dmg
        if init_ov is not None:
            hdg = float(init_ov["heading"])
            vel = np.asarray(init_ov["velocity"], dtype=np.float64)
            vel_r = np.asarray(init_ov["velocity_r"], dtype=np.float64)
            lt = float(init_ov.get("left_thrust", 600.0))
            rt = float(init_ov.get("right_thrust", 600.0))
            use_dmg = float(np.clip(init_ov.get("damage", cur_dmg), 0.0, 0.99))
            dt_shift = float(np.clip(init_ov.get("time_offset", 0.0), 0.0, 40.0))
            if dt_shift > 0.5 and len(obs_arr) > 0:
                use_obs_arr = obs_arr.copy()
                if is_imm:
                    # 近场接缝态按物理时间精确外推障碍，严格对齐近场推演末态
                    use_obs_arr[:, 0] = np.clip(
                        use_obs_arr[:, 0] + use_obs_arr[:, 4] * dt_shift,
                        use_obs_arr[:, 2],
                        map_size[0] - use_obs_arr[:, 2],
                    )
                    use_obs_arr[:, 1] = np.clip(
                        use_obs_arr[:, 1] + use_obs_arr[:, 5] * dt_shift,
                        use_obs_arr[:, 2],
                        map_size[1] - use_obs_arr[:, 2],
                    )
                else:
                    # 将动态漂移障碍物温和线性推进至第一跳预测到达时刻（带阻尼系数 0.5 防止长时线性外推过冲）
                    shift = 0.5 * dt_shift
                    use_obs_arr[:, 0] = np.clip(use_obs_arr[:, 0] + use_obs_arr[:, 4] * shift, 4.0, map_size[0] - 4.0)
                    use_obs_arr[:, 1] = np.clip(use_obs_arr[:, 1] + use_obs_arr[:, 5] * shift, 4.0, map_size[1] - 4.0)
        elif is_imm:
            hdg, vel, vel_r, lt, rt = cur_heading, cur_vel, cur_vel_r, cur_lt, cur_rt
        else:
            # 无梦境到达态先验时的回退：沿航段方向标称巡航入场态
            d = np.asarray(t_pos, dtype=np.float64) - np.asarray(s_pos, dtype=np.float64)
            hdg = math.atan2(float(d[1]), float(d[0])) if np.hypot(d[0], d[1]) > 1e-9 else cur_heading
            vr = np.array([nom_speed * math.cos(hdg), nom_speed * math.sin(hdg), 0.0], dtype=np.float64)
            vg = vr.copy()
            vg[:2] += current
            vel, vel_r, lt, rt = vg, vr, 600.0, 600.0
        egos[i], obs_b[i], mask_b[i] = extract_leg_features(
            s_pos,
            t_pos,
            heading=hdg,
            velocity=vel,
            velocity_r=vel_r,
            left_thrust=lt,
            right_thrust=rt,
            damage=use_dmg,
            current=current,
            flow_trend=flow_trend,
            flow_vol=flow_vol,
            map_size=map_size,
            boat_radius=boat_r,
            obs_array=use_obs_arr,
            is_immediate=is_imm,
            sysid_state=sysid_state,
        )
    return egos, obs_b, mask_b


def encode_leg_trajectory_local(
    traj_xy: np.ndarray,
    start_pos: np.ndarray,
    target_pos: np.ndarray,
    num_points: int = TRAJ_NUM_POINTS,
) -> np.ndarray:
    """将物理子步轨迹按物理时间等距采样为 num_points 个航段对齐归一化点，返回 (num_points*2,)。"""
    pts = np.asarray(traj_xy, dtype=np.float64).reshape(-1, 2)
    p0 = np.asarray(start_pos, dtype=np.float64).reshape(2)
    pt = np.asarray(target_pos, dtype=np.float64).reshape(2)
    d = pt - p0
    dist = max(float(np.hypot(d[0], d[1])), 5.0)
    alpha = math.atan2(float(d[1]), float(d[0]))
    ca, sa = math.cos(alpha), math.sin(alpha)

    if len(pts) == 0:
        sampled = np.repeat(p0[None, :], num_points, axis=0)
    elif len(pts) == 1:
        sampled = np.repeat(pts, num_points, axis=0)
    else:
        idx = np.linspace(0.0, float(len(pts) - 1), num_points)
        lo = np.floor(idx).astype(int)
        hi = np.minimum(lo + 1, len(pts) - 1)
        frac = (idx - lo)[:, None]
        sampled = (1.0 - frac) * pts[lo] + frac * pts[hi]

    rel = sampled - p0[None, :]
    x_loc = (ca * rel[:, 0] + sa * rel[:, 1]) / dist
    y_loc = (-sa * rel[:, 0] + ca * rel[:, 1]) / dist
    coords = np.stack([np.clip(x_loc, -0.8, 1.8), np.clip(y_loc, -1.2, 1.2)], axis=-1)
    return coords.reshape(-1).astype(np.float32)


def decode_local_trajectory_to_world(
    local_flat: np.ndarray,
    start_pos: np.ndarray,
    target_pos: np.ndarray,
    num_points: int = TRAJ_NUM_POINTS,
) -> np.ndarray:
    """将航段对齐归一化轨迹 (..., num_points*2) 还原为世界系坐标 (..., num_points, 2)。"""
    p0 = np.asarray(start_pos, dtype=np.float64).reshape(2)
    pt = np.asarray(target_pos, dtype=np.float64).reshape(2)
    d = pt - p0
    dist = max(float(np.hypot(d[0], d[1])), 5.0)
    alpha = math.atan2(float(d[1]), float(d[0]))
    ca, sa = math.cos(alpha), math.sin(alpha)

    arr = np.asarray(local_flat, dtype=np.float64)
    lead = arr.shape[:-1]
    coords = arr.reshape(*lead, num_points, 2) * dist
    wx = ca * coords[..., 0] - sa * coords[..., 1] + p0[0]
    wy = sa * coords[..., 0] + ca * coords[..., 1] + p0[1]
    return np.stack([wx, wy], axis=-1)
