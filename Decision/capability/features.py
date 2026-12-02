"""航段能力模型共用的特征编码、安全裕度代价与轨迹重采样工具。

坐标系约定：以航段起点为原点、起点指向目标方向为 +x 轴构建局部对齐坐标系，
确保输入特征与预测到达状态对平面平移与旋转保持不变；只使用 context 允许的
已知障碍地图与起点当地海流，绝不读取涡旋或远处流场。
"""

from __future__ import annotations

import math

import numpy as np

from Decision.geometry import ReferencePlanner

# 能力模型预测的 5 项物理代价，前 4 项与既有基线口径完全一致，第 5 项为障碍安全裕度代价。
COST_METRICS = (
    "path_length",
    "elapsed_time",
    "energy_proxy",
    "path_smoothness",
    "safety_hinge10",
)
# 方案 1 默认 3 维偏好对应的非共线主轴：效率(EC)、平滑度(S_smooth)、安全裕度(S_hinge10)。
# 令 w_smooth=0 即可自然退化为 2 维效率-安全前沿。
OMEGA_METRICS = ("energy_proxy", "path_smoothness", "safety_hinge10")
OMEGA_INDICES = (2, 3, 4)
DEFAULT_OMEGA = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

SAFETY_MARGIN_D0 = 10.0  # 安全裕度铰链积分截断净空（m）
TRAJ_FORMAT_VERSION = 2  # 等时间、相对水速与瞬时阶跃保持推力；旧等弧长格式为 v1
RESAMPLE_POINTS = 32  # 轨迹等时间重采样点数（供阶段 B 轨迹模型复用）
TRAJ_CHANNELS = 8  # [x_loc, y_loc, cos_dtheta, sin_dtheta, vr_x_loc, vr_y_loc, tl_norm, tr_norm]

VEC_DIM = 23
GRID_CHANNELS = 3
GRID_X = 32
GRID_Y = 16
GRID_SHAPE = (GRID_CHANNELS, GRID_X, GRID_Y)

# v2 高分辨率 6 通道流-障联合走廊栅格 + 连续窄道几何/流场记忆特征（100% 纯神经免 A*、SE(2) 不变）
VEC_V2_DIM = 33
GRID_V2_CHANNELS = 6
GRID_V2_X = 64
GRID_V2_Y = 32
GRID_V2_SHAPE = (GRID_V2_CHANNELS, GRID_V2_X, GRID_V2_Y)
FLOW_MEMORY_SIGMA = 14.0  # 实测流场高斯空间核尺度（m），匹配涡旋影响半径

TERM_DIM = 7  # [cos_dh, sin_dh, vr_x/5, vr_y/5, yaw_rate, tl/1000, tr/1000]

_SPEED_SCALE = 5.0
_THRUST_SCALE = 1000.0
_DIST_SCALE = 200.0


def wrap_angle(angle: float) -> float:
    """将角度归一化到 (-pi, pi]。"""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def resolve_omega(omega=None) -> np.ndarray:
    """校验并返回归一化后的 3 维偏好向量 [w_eff, w_smooth, w_safe]。"""
    if omega is None:
        return np.asarray(DEFAULT_OMEGA, dtype=np.float64)
    values = np.asarray(omega, dtype=np.float64)
    if values.shape != (3,) or not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("omega 必须为 3 个非负有限数，顺序为 [w_eff, w_smooth, w_safe]")
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("omega 分量之和必须为正数")
    return values / total


def obstacle_array(obstacles, boat_radius: float) -> np.ndarray:
    """将障碍列表转为 (M, 3) 数组：[x, y, obs_radius + boat_radius]。"""
    if not obstacles:
        return np.zeros((0, 3), dtype=np.float64)
    rows = []
    for obs in obstacles:
        if isinstance(obs, dict):
            rows.append([float(obs["x"]), float(obs["y"]), float(obs["radius"]) + float(boat_radius)])
        else:
            rows.append([float(obs.x), float(obs.y), float(obs.radius) + float(boat_radius)])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 3)


def compute_leg_safety(
    traj_xy: np.ndarray,
    obstacles,
    boat_radius: float,
    dt: float = 0.05,
    d0: float = SAFETY_MARGIN_D0,
) -> tuple[float, float, bool]:
    """按物理子步轨迹计算障碍安全裕度铰链积分、最小净空与碰撞标志。

    Args:
        traj_xy: (T, 2) 物理子步位置序列（m）。
        obstacles: 障碍物字典或对象序列，含 x、y、radius。
        boat_radius: 船体碰撞外接圆半径（m）。
        dt: 物理子步时间步长（s），默认 0.05 s。
        d0: 安全裕度带宽度（m），默认 10.0 m。

    Returns:
        (safety_hinge, min_clearance, collision)
        其中 min_clearance <= 0 表示发生船体接触；无障碍时 min_clearance 返回 100.0 m。
    """
    pts = np.asarray(traj_xy, dtype=np.float64).reshape(-1, 2)
    obs = obstacle_array(obstacles, boat_radius)
    if len(pts) == 0 or len(obs) == 0:
        return 0.0, 100.0, False
    # pts: (T, 1, 2), obs[:, :2]: (1, M, 2)
    diff = pts[:, None, :] - obs[None, :, :2]
    dists = np.hypot(diff[..., 0], diff[..., 1]) - obs[None, :, 2]
    min_per_step = np.min(dists, axis=1)
    min_clear = float(np.min(min_per_step))
    collision = bool(min_clear <= 0.0)
    violation = np.maximum(0.0, float(d0) - min_per_step)
    # 轨迹首点为起点时刻，后续每个子步对应一个 dt 积分区间。
    if len(violation) > 1:
        s_hinge = float(np.sum(violation[1:] ** 2) * float(dt))
    else:
        s_hinge = float((violation[0] ** 2) * float(dt))
    return s_hinge, min_clear, collision


def compute_leg_safety_from_runtime(
    traj_xy: np.ndarray,
    domain_runtime,
    fallback_obstacles,
    boat_radius: float,
    *,
    t_start: float = 0.0,
    dt: float = 0.05,
    d0: float = SAFETY_MARGIN_D0,
    frozen_time: float | None = None,
) -> tuple[float, float, bool]:
    """按物理子步时刻评估轨迹对动态/静态障碍的安全裕度铰链积分、最小净空与碰撞标志。

    若 ``domain_runtime`` 启用了可移动障碍，则逐子步查询 ``t_start + k * dt`` 处
    的实时障碍位置；否则退回静态 ``compute_leg_safety``，保证静态场景零偏差。
    """
    if domain_runtime is None or not getattr(domain_runtime, "has_moving_obstacles", False):
        return compute_leg_safety(traj_xy, fallback_obstacles, boat_radius, dt=dt, d0=d0)

    pts = np.asarray(traj_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return 0.0, 100.0, False

    min_per_step = np.empty(len(pts), dtype=np.float64)
    has_any_obs = False
    t0 = float(t_start)
    dt_f = float(dt)
    boat_r = float(boat_radius)
    for k in range(len(pts)):
        eval_t = float(frozen_time) if frozen_time is not None else (t0 + k * dt_f)
        obs_pos, _, obs_rad = domain_runtime.evaluate_obstacles_arrays(eval_t)
        if len(obs_pos) == 0:
            min_per_step[k] = 100.0
            continue
        has_any_obs = True
        diff = obs_pos - pts[k][None, :]
        clears = np.hypot(diff[:, 0], diff[:, 1]) - (obs_rad + boat_r)
        min_per_step[k] = float(np.min(clears))

    if not has_any_obs:
        return 0.0, 100.0, False

    min_clear = float(np.min(min_per_step))
    collision = bool(min_clear <= 0.0)
    violation = np.maximum(0.0, float(d0) - min_per_step)
    if len(violation) > 1:
        s_hinge = float(np.sum(violation[1:] ** 2) * dt_f)
    else:
        s_hinge = float((violation[0] ** 2) * dt_f)
    return s_hinge, min_clear, collision


def compute_trajectory_safety(
    traj_xy: np.ndarray,
    scene: dict,
    boat_radius: float,
    *,
    t_start: float = 0.0,
    dt: float = 0.05,
    d0: float = SAFETY_MARGIN_D0,
) -> tuple[float, float, bool]:
    """根据完整场景快照重建动态障碍轨迹，计算整条/分段轨迹的真实安全指标。"""
    obstacles = scene.get("obstacles", []) if isinstance(scene, dict) else []
    de = scene.get("domain_evolution") if isinstance(scene, dict) else None
    mov_flags = de.get("obstacle_movable") if isinstance(de, dict) else None
    if not (isinstance(de, dict) and isinstance(mov_flags, list) and any(bool(x) for x in mov_flags)):
        return compute_leg_safety(traj_xy, obstacles, boat_radius, dt=dt, d0=d0)

    pts = np.asarray(traj_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0 or not obstacles:
        return 0.0, 100.0, False

    from Env.domain_evolution import DomainEvolutionRuntime
    from Env.env import Obstacle, Vortex

    map_size = np.asarray(scene.get("map_size", [200.0, 200.0]), dtype=np.float64)
    bg = np.asarray(scene.get("background_current", [0.0, 0.0]), dtype=np.float64)
    base_obs = [Obstacle(x=float(o["x"]), y=float(o["y"]), radius=float(o["radius"])) for o in obstacles]
    base_vor = [
        Vortex(
            x=float(v["x"]),
            y=float(v["y"]),
            core_radius=float(v["core_radius"]),
            edge_speed=float(v["edge_speed"]),
            clockwise=bool(v["clockwise"]),
            region_radius=v.get("region_radius"),
        )
        for v in scene.get("vortices", [])
    ]
    start = np.asarray(scene.get("start", [5.0, 5.0]), dtype=np.float64).reshape(1, 2)
    goal = np.asarray(scene.get("goal", scene.get("start", [5.0, 5.0])), dtype=np.float64).reshape(1, 2)
    wps = np.asarray(scene.get("waypoints", []), dtype=np.float64).reshape(-1, 2)
    protected = np.vstack([start, goal, wps])

    rt = DomainEvolutionRuntime(de, len(base_vor), map_size, rng=None)
    t_max = max(1.0, float(t_start) + float(len(pts) - 1) * float(dt) + 2.0)
    rt.bind_obstacles(
        base_obs,
        bg,
        base_vor,
        protected,
        robot_radius=float(boat_radius),
        visit_radius=float(scene.get("visit_radius", 3.0)),
        max_time=t_max,
        rng=None,
    )
    return compute_leg_safety_from_runtime(
        pts,
        rt,
        obstacles,
        boat_radius,
        t_start=t_start,
        dt=dt,
        d0=d0,
    )


def _leg_frame(start: np.ndarray, target: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """返回航段长度、航向角及局部正交基 (ex, ey)。"""
    delta = np.asarray(target, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.hypot(delta[0], delta[1]))
    angle = float(math.atan2(delta[1], delta[0])) if length > 1e-9 else 0.0
    c, s = math.cos(angle), math.sin(angle)
    ex = np.array([c, s], dtype=np.float64)
    ey = np.array([-s, c], dtype=np.float64)
    return length, angle, ex, ey


def _segment_point_distances(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """计算点集 (..., 2) 到闭线段 [a, b] 的欧氏距离。"""
    ab = b - a
    sq = float(ab @ ab)
    if sq <= 1e-18:
        diff = points - a
        return np.hypot(diff[..., 0], diff[..., 1])
    t = np.clip(((points - a) @ ab) / sq, 0.0, 1.0)
    nearest = a + t[..., None] * ab
    diff = points - nearest
    return np.hypot(diff[..., 0], diff[..., 1])


def _polyline_min_clearance(path: np.ndarray, obs: np.ndarray) -> float:
    """计算折线到所有障碍的最小船体净空（m）。"""
    if len(obs) == 0:
        return 40.0
    if len(path) == 1:
        d = np.hypot(obs[:, 0] - path[0, 0], obs[:, 1] - path[0, 1]) - obs[:, 2]
        return float(np.min(d))
    min_clear = float("inf")
    for idx in range(len(path) - 1):
        d = _segment_point_distances(obs[:, :2], path[idx], path[idx + 1]) - obs[:, 2]
        cur = float(np.min(d))
        if cur < min_clear:
            min_clear = cur
    return min_clear


def _polyline_summary(path: np.ndarray | None, straight_len: float, leg_angle: float,
                      init_heading: float, obs: np.ndarray) -> tuple[float, float, float, float, float, float, float, float, float]:
    """提取 A* 参考路径的几何摘要。"""
    if path is None or len(path) == 0:
        dh = wrap_angle(init_heading - leg_angle)
        return (0.0, straight_len, 0.0, math.cos(dh), math.sin(dh), 0.0, -5.0, 1.0, 0.0)
    if len(path) == 1:
        dh = wrap_angle(init_heading - leg_angle)
        min_c = _polyline_min_clearance(path, obs)
        return (1.0, 0.0, 0.0, math.cos(dh), math.sin(dh), 0.0, min_c, 1.0, 0.0)

    segs = np.diff(path, axis=0)
    seg_lens = np.hypot(segs[:, 0], segs[:, 1])
    valid = seg_lens > 1e-9
    if not np.any(valid):
        dh = wrap_angle(init_heading - leg_angle)
        min_c = _polyline_min_clearance(path, obs)
        return (1.0, 0.0, 0.0, math.cos(dh), math.sin(dh), 0.0, min_c, 1.0, 0.0)

    segs = segs[valid]
    seg_lens = seg_lens[valid]
    ref_len = float(np.sum(seg_lens))
    detour = float(np.clip(ref_len / max(straight_len, 1.0) - 1.0, 0.0, 3.0))
    angles = np.arctan2(segs[:, 1], segs[:, 0])
    entry_turn = wrap_angle(float(angles[0]) - init_heading)
    exit_rel = wrap_angle(float(angles[-1]) - leg_angle)
    total_turn = 0.0
    for idx in range(len(angles) - 1):
        total_turn += abs(wrap_angle(float(angles[idx + 1] - angles[idx])))
    min_c = _polyline_min_clearance(path, obs)
    return (
        1.0,
        ref_len,
        detour,
        math.cos(entry_turn),
        math.sin(entry_turn),
        total_turn,
        min_c,
        math.cos(exit_rel),
        math.sin(exit_rel),
    )


def _astar_free_corridor_summary(
    start: np.ndarray,
    goal: np.ndarray,
    straight_len: float,
    leg_angle: float,
    init_heading: float,
    ex: np.ndarray,
    ey: np.ndarray,
    obs: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """纯解析无 A* 的航段走廊几何摘要（微秒级 NumPy 计算，零图搜索）。"""
    dh = wrap_angle(leg_angle - init_heading)
    if straight_len < 1e-6 or len(obs) == 0:
        return (1.0, straight_len, 0.0, math.cos(dh), math.sin(dh), 0.0, 40.0, 1.0, 0.0)

    rel = obs[:, :2] - start[None, :]
    u = rel @ ex
    v = rel @ ey
    r_eff = obs[:, 2]

    # 筛选纵向投影落在航段范围 [-r_eff, straight_len + r_eff] 内的障碍物
    in_span = (u >= -r_eff) & (u <= straight_len + r_eff)
    straight_clears = _segment_point_distances(obs[:, :2], start, goal) - r_eff
    direct_clear = float(np.min(straight_clears)) > 0.0

    # 估计左右两侧绕行所需的最大横向偏置（仅针对阻挡直连弦的障碍物）
    blocking = in_span & (np.abs(v) < r_eff + 1.5)
    if np.any(blocking):
        left_req = float(np.max(v[blocking] + r_eff[blocking] + 2.0))
        right_req = float(np.max(-v[blocking] + r_eff[blocking] + 2.0))
    else:
        left_req = 0.0
        right_req = 0.0

    # 计算左右偏移走廊弦（偏移 ±12m）上的最小净空，辅助 CNN/MLP 判断哪侧通道更宽敞
    left_offset = start + 12.0 * ey
    left_goal = goal + 12.0 * ey
    right_offset = start - 12.0 * ey
    right_goal = goal - 12.0 * ey
    left_clear = float(np.min(_segment_point_distances(obs[:, :2], left_offset, left_goal) - r_eff))
    right_clear = float(np.min(_segment_point_distances(obs[:, :2], right_offset, right_goal) - r_eff))
    best_side_clear = max(left_clear, right_clear)

    if direct_clear:
        lateral_shift = 0.0
        signed_shift = 0.0
    else:
        # 选择所需偏移更小（同偏移选净空更大）的一侧作为解析绕行估计
        if left_req < right_req - 1e-6 or (abs(left_req - right_req) <= 1e-6 and left_clear >= right_clear):
            lateral_shift = max(0.0, left_req)
            signed_shift = lateral_shift
        else:
            lateral_shift = max(0.0, right_req)
            signed_shift = -lateral_shift

    half_l = max(0.5 * straight_len, 1.0)
    est_len = 2.0 * math.hypot(half_l, lateral_shift)
    est_detour = float(np.clip(est_len / max(straight_len, 1.0) - 1.0, 0.0, 3.0))
    bypass_angle = math.atan2(signed_shift, half_l)
    entry_ang = leg_angle + bypass_angle
    exit_rel = -bypass_angle
    entry_turn = wrap_angle(entry_ang - init_heading)
    est_total_turn = 2.0 * abs(bypass_angle)

    return (
        1.0 if direct_clear else 0.0,
        est_len,
        est_detour,
        math.cos(entry_turn),
        math.sin(entry_turn),
        est_total_turn,
        best_side_clear,
        math.cos(exit_rel),
        math.sin(exit_rel),
    )


def build_corridor_grid(
    start,
    target,
    obstacles,
    map_size,
    boat_radius: float,
    ref_path: np.ndarray | None,
    *,
    use_astar: bool = True,
) -> np.ndarray:
    """构建仅依赖几何端点的 3 通道航段走廊栅格 (3, 32, 16)，可在同回合缓存复用。"""
    start_arr = np.asarray(start, dtype=np.float64).reshape(2)
    goal_arr = np.asarray(target, dtype=np.float64).reshape(2)
    map_wh = np.asarray(map_size, dtype=np.float64).reshape(2)
    boat_r = float(boat_radius)
    obs = obstacle_array(obstacles, boat_r)
    length, _, ex, ey = _leg_frame(start_arr, goal_arr)

    l_eff = max(length, 20.0)
    u_coords = np.linspace(-0.15 * l_eff, 1.15 * l_eff, GRID_X, dtype=np.float64)
    v_coords = np.linspace(-40.0 if not use_astar else -35.0, 40.0 if not use_astar else 35.0, GRID_Y, dtype=np.float64)
    world_pts = (
        start_arr[None, None, :]
        + u_coords[:, None, None] * ex[None, None, :]
        + v_coords[None, :, None] * ey[None, None, :]
    )

    grid = np.zeros(GRID_SHAPE, dtype=np.float32)

    # 通道 0：障碍接近度 [0, 1]（1 表示处于膨胀船体障碍内）
    if len(obs):
        flat_pts = world_pts.reshape(-1, 2)
        diff = flat_pts[:, None, :] - obs[None, :, :2]
        clears = np.hypot(diff[..., 0], diff[..., 1]) - obs[None, :, 2]
        min_clear_grid = np.min(clears, axis=1).reshape(GRID_X, GRID_Y)
        grid[0] = np.clip(1.0 - min_clear_grid / 15.0, 0.0, 1.0).astype(np.float32)

    # 通道 1：地图边界接近/越界度 [0, 1]
    wall_clear = np.minimum(
        np.minimum(world_pts[..., 0] - boat_r, map_wh[0] - boat_r - world_pts[..., 0]),
        np.minimum(world_pts[..., 1] - boat_r, map_wh[1] - boat_r - world_pts[..., 1]),
    )
    grid[1] = np.clip(1.0 - wall_clear / 10.0, 0.0, 1.0).astype(np.float32)

    # 通道 2：有 A* 时为 A* 参考路径接近度；去 A* 纯神经模式为直连中轴线脊背接近度（零搜索）
    if use_astar and ref_path is not None and len(ref_path) >= 2:
        min_ref_dist = np.full((GRID_X, GRID_Y), np.inf, dtype=np.float64)
        for idx in range(len(ref_path) - 1):
            d = _segment_point_distances(world_pts, ref_path[idx], ref_path[idx + 1])
            np.minimum(min_ref_dist, d, out=min_ref_dist)
        grid[2] = np.clip(1.0 - min_ref_dist / 8.0, 0.0, 1.0).astype(np.float32)
    elif not use_astar:
        # 轴向在 [0, length] 内的直连中轴距离场，纯向量化常数时间
        u_excess = np.maximum(0.0, np.maximum(-u_coords, u_coords - length))[:, None]
        v_abs = np.abs(v_coords)[None, :]
        chord_dist = np.hypot(u_excess, v_abs)
        grid[2] = np.clip(1.0 - chord_dist / 8.0, 0.0, 1.0).astype(np.float32)

    return grid


def build_static_corridor_grid_v2(
    start,
    target,
    obstacles,
    map_size,
    boat_radius: float,
) -> np.ndarray:
    """构建 v2 高分辨率静态障碍/边界/直连中轴 3 通道走廊栅格 (3, 64, 32)，可在同回合缓存复用。"""
    start_arr = np.asarray(start, dtype=np.float64).reshape(2)
    goal_arr = np.asarray(target, dtype=np.float64).reshape(2)
    map_wh = np.asarray(map_size, dtype=np.float64).reshape(2)
    boat_r = float(boat_radius)
    obs = obstacle_array(obstacles, boat_r)
    length, _, ex, ey = _leg_frame(start_arr, goal_arr)

    l_eff = max(length, 20.0)
    u_coords = np.linspace(-0.15 * l_eff, 1.15 * l_eff, GRID_V2_X, dtype=np.float64)
    v_coords = np.linspace(-40.0, 40.0, GRID_V2_Y, dtype=np.float64)
    world_pts = (
        start_arr[None, None, :]
        + u_coords[:, None, None] * ex[None, None, :]
        + v_coords[None, :, None] * ey[None, None, :]
    )

    grid = np.zeros((3, GRID_V2_X, GRID_V2_Y), dtype=np.float32)

    # 通道 0：障碍接近度 [0, 1]（2.5m 横向高分辨，准确分辨 7m 窄通道与半径 4.5m 障碍）
    if len(obs):
        flat_pts = world_pts.reshape(-1, 2)
        diff = flat_pts[:, None, :] - obs[None, :, :2]
        clears = np.hypot(diff[..., 0], diff[..., 1]) - obs[None, :, 2]
        min_clear_grid = np.min(clears, axis=1).reshape(GRID_V2_X, GRID_V2_Y)
        grid[0] = np.clip(1.0 - min_clear_grid / 15.0, 0.0, 1.0).astype(np.float32)

    # 通道 1：地图边界接近度 [0, 1]
    wall_clear = np.minimum(
        np.minimum(world_pts[..., 0] - boat_r, map_wh[0] - boat_r - world_pts[..., 0]),
        np.minimum(world_pts[..., 1] - boat_r, map_wh[1] - boat_r - world_pts[..., 1]),
    )
    grid[1] = np.clip(1.0 - wall_clear / 10.0, 0.0, 1.0).astype(np.float32)

    # 通道 2：直连中轴线脊背接近度（纯神经免 A*）
    u_excess = np.maximum(0.0, np.maximum(-u_coords, u_coords - length))[:, None]
    v_abs = np.abs(v_coords)[None, :]
    chord_dist = np.hypot(u_excess, v_abs)
    grid[2] = np.clip(1.0 - chord_dist / 8.0, 0.0, 1.0).astype(np.float32)
    return grid


def _prepare_flow_memory(
    start_arr: np.ndarray,
    current: np.ndarray,
    flow_history: np.ndarray | None,
    *,
    is_ego_start: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """将本回合因果历史流速整理为 (K, 4) float64 数组 [x, y, vx, vy] 及对应时间权重 (K,)。

    兼容原 4 列格式（默认权重全 1.0）与扩展 5 列格式 [x, y, vx, vy, temporal_weight]。
    注意：只有当航段起点确实为当前艇位置 (is_ego_start=True) 或历史为空时，
    才把 current 追加到 start_arr；评估远端未访内点 i->j 时绝不把艇当前位置的流速
    错误盖章到未访问点 rem_pts[i] 上。
    """
    cur_row = np.array([[start_arr[0], start_arr[1], current[0], current[1]]], dtype=np.float64)
    cur_w = np.array([1.0], dtype=np.float64)
    if flow_history is None:
        return (cur_row, cur_w) if is_ego_start else (np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64))
    raw = np.asarray(flow_history, dtype=np.float64)
    if raw.size == 0:
        return (cur_row, cur_w) if is_ego_start else (np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64))
    if raw.ndim == 2 and raw.shape[1] == 5:
        hist = raw[:, :4]
        weights = np.clip(raw[:, 4], 0.0, 1.0)
    else:
        hist = raw.reshape(-1, 4)
        weights = np.ones((len(hist),), dtype=np.float64)
    if len(hist) == 0:
        return (cur_row, cur_w) if is_ego_start else (np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64))
    if is_ego_start:
        if float(np.hypot(hist[-1, 0] - start_arr[0], hist[-1, 1] - start_arr[1])) > 1.0:
            return np.vstack([hist, cur_row]), np.concatenate([weights, cur_w])
        # 同位置（<=1m）时用当前最新实测流速原地刷新末条记录，避免静止或慢速点位海流突变被旧历史覆盖
        hist_updated = hist.copy()
        weights_updated = weights.copy()
        hist_updated[-1] = cur_row[0]
        weights_updated[-1] = 1.0
        return hist_updated, weights_updated
    return hist, weights


def attach_flow_memory_channels(
    static_grid: np.ndarray,
    start,
    target,
    current,
    flow_history: np.ndarray | None = None,
    *,
    sigma: float = FLOW_MEMORY_SIGMA,
    is_ego_start: bool = True,
) -> np.ndarray:
    """将本回合因果实测流场投影至 v2 走廊栅格，拼接为 6 通道 (6, 64, 32) 流-障联合栅格。"""
    start_arr = np.asarray(start, dtype=np.float64).reshape(2)
    goal_arr = np.asarray(target, dtype=np.float64).reshape(2)
    cur_arr = np.asarray(current, dtype=np.float64).reshape(2)
    length, _, ex, ey = _leg_frame(start_arr, goal_arr)

    l_eff = max(length, 20.0)
    u_coords = np.linspace(-0.15 * l_eff, 1.15 * l_eff, GRID_V2_X, dtype=np.float64)
    v_coords = np.linspace(-40.0, 40.0, GRID_V2_Y, dtype=np.float64)
    world_pts = (
        start_arr[None, None, :]
        + u_coords[:, None, None] * ex[None, None, :]
        + v_coords[None, :, None] * ey[None, None, :]
    )

    mem, mem_w = _prepare_flow_memory(start_arr, cur_arr, flow_history, is_ego_start=is_ego_start)
    if len(mem) == 0:
        flow_grid = np.zeros((3, GRID_V2_X, GRID_V2_Y), dtype=np.float32)
        return np.concatenate([static_grid, flow_grid], axis=0)
    flat_pts = world_pts.reshape(-1, 2)  # (2048, 2)
    dx = flat_pts[:, None, 0] - mem[None, :, 0]
    dy = flat_pts[:, None, 1] - mem[None, :, 1]
    inv_2s2 = 0.5 / (float(sigma) ** 2)
    w = np.exp(-(dx * dx + dy * dy) * inv_2s2) * mem_w[None, :]  # (2048, K)
    w_sum = np.sum(w, axis=1)
    conf = 1.0 - np.exp(-w_sum)  # [0, 1]
    denom = w_sum + 1e-8
    vx_w = (w @ mem[:, 2]) / denom
    vy_w = (w @ mem[:, 3]) / denom

    u_loc = (vx_w * ex[0] + vy_w * ex[1]) * conf / 3.0
    v_loc = (vx_w * ey[0] + vy_w * ey[1]) * conf / 3.0

    flow_grid = np.empty((3, GRID_V2_X, GRID_V2_Y), dtype=np.float32)
    flow_grid[0] = np.clip(u_loc, -2.0, 2.0).reshape(GRID_V2_X, GRID_V2_Y).astype(np.float32)
    flow_grid[1] = np.clip(v_loc, -2.0, 2.0).reshape(GRID_V2_X, GRID_V2_Y).astype(np.float32)
    flow_grid[2] = conf.reshape(GRID_V2_X, GRID_V2_Y).astype(np.float32)
    return np.concatenate([static_grid, flow_grid], axis=0)


def extract_leg_vector_v2(
    state: dict,
    target,
    obstacles,
    map_size,
    boat_radius: float,
    flow_history: np.ndarray | None = None,
    *,
    sigma: float = FLOW_MEMORY_SIGMA,
    is_ego_start: bool = True,
) -> np.ndarray:
    """提取 v2 33 维航段向量特征：原 23 维无 A* 特征 + 10 维连续障碍窄道几何与因果流场记忆特征。"""
    base23 = extract_leg_vector(state, target, obstacles, map_size, boat_radius, ref_path=None, use_astar=False)
    start = np.asarray(state["position"], dtype=np.float64).reshape(2)
    goal = np.asarray(target, dtype=np.float64).reshape(2)
    boat_r = float(boat_radius)
    obs = obstacle_array(obstacles, boat_r)  # [x, y, obs_r + boat_r]
    length, _, ex, ey = _leg_frame(start, goal)
    current = np.asarray(state["current"], dtype=np.float64).reshape(2)

    if len(obs) > 0:
        rel = obs[:, :2] - start[None, :]
        u = rel @ ex
        v = rel @ ey
        r_eff = obs[:, 2]
        straight_clears = _segment_point_distances(obs[:, :2], start, goal) - r_eff
        exact_chord_clear = float(np.min(straight_clears))
        n_direct_hit = float(np.sum(straight_clears <= 0.0))
        narrow_mask = (u >= -5.0) & (u <= length + 5.0) & (np.abs(v) <= r_eff + 8.0)
        n_narrow_band = float(np.sum(narrow_mask))

        # 走廊内（|v| <= 24m）障碍对之间的最窄净通过缝隙（已扣除整艘船体直径 2*boat_r）
        corr_mask = (u >= -10.0) & (u <= length + 10.0) & (np.abs(v) <= 24.0)
        corr_obs = obs[corr_mask]
        if len(corr_obs) >= 2:
            # obs[:, 2] = obs_r + boat_r，故两圆心距 - (r_eff_i + r_eff_j) = 表面净缝隙 - 2*boat_r
            cdiff = corr_obs[:, None, :2] - corr_obs[None, :, :2]
            cdist = np.hypot(cdiff[..., 0], cdiff[..., 1])
            gaps = cdist - (corr_obs[:, None, 2] + corr_obs[None, :, 2])
            np.fill_diagonal(gaps, np.inf)
            min_pair_margin = float(np.min(gaps))
        else:
            min_pair_margin = 30.0

        start_min_clear = float(np.min(np.hypot(obs[:, 0] - start[0], obs[:, 1] - start[1]) - r_eff))
        goal_min_clear = float(np.min(np.hypot(obs[:, 0] - goal[0], obs[:, 1] - goal[1]) - r_eff))

        # 5 条平行走廊弦（偏移 -24, -12, 0, +12, +24 m）的最大最小净空，判断是否存在宽敞绕行通道
        best_lane_clear = exact_chord_clear
        for off in (-24.0, -12.0, 12.0, 24.0):
            lc = float(np.min(_segment_point_distances(obs[:, :2], start + off * ey, goal + off * ey) - r_eff))
            if lc > best_lane_clear:
                best_lane_clear = lc
    else:
        exact_chord_clear = 30.0
        n_direct_hit = 0.0
        n_narrow_band = 0.0
        min_pair_margin = 30.0
        start_min_clear = 30.0
        goal_min_clear = 30.0
        best_lane_clear = 30.0

    # 沿直连弦 16 个采样点查询因果流场记忆（沿程顺逆流、横流强度与观测覆盖率）
    mem, mem_w = _prepare_flow_memory(start, current, flow_history, is_ego_start=is_ego_start)
    if len(mem) > 0:
        ts = np.linspace(0.0, 1.0, 16, dtype=np.float64)
        chord_pts = start[None, :] + ts[:, None] * (goal - start)[None, :]
        dx = chord_pts[:, None, 0] - mem[None, :, 0]
        dy = chord_pts[:, None, 1] - mem[None, :, 1]
        w = np.exp(-(dx * dx + dy * dy) * (0.5 / (float(sigma) ** 2))) * mem_w[None, :]
        w_sum = np.sum(w, axis=1)
        conf = 1.0 - np.exp(-w_sum)
        denom = w_sum + 1e-8
        vx_c = (w @ mem[:, 2]) / denom
        vy_c = (w @ mem[:, 3]) / denom
        u_c = vx_c * ex[0] + vy_c * ex[1]
        v_c = vx_c * ey[0] + vy_c * ey[1]
        conf_sum = float(np.sum(conf))
        if conf_sum > 1e-6:
            mean_u = float(np.sum(u_c * conf) / conf_sum)
            mean_abs_v = float(np.sum(np.abs(v_c) * conf) / conf_sum)
        else:
            mean_u = float(current @ ex)
            mean_abs_v = float(abs(current @ ey))
        mean_conf = float(np.mean(conf))
    else:
        mean_u = float(current @ ex)
        mean_abs_v = float(abs(current @ ey))
        mean_conf = 0.0

    extra10 = np.array(
        [
            float(np.clip(exact_chord_clear / 15.0, -1.0, 2.0)),
            float(np.clip(n_direct_hit / 5.0, 0.0, 2.0)),
            float(np.clip(n_narrow_band / 8.0, 0.0, 2.0)),
            float(np.clip(min_pair_margin / 15.0, -0.5, 2.0)),
            float(np.clip(start_min_clear / 15.0, -0.5, 2.0)),
            float(np.clip(goal_min_clear / 15.0, -0.5, 2.0)),
            float(np.clip(best_lane_clear / 15.0, -1.0, 2.0)),
            float(np.clip(mean_u / 3.0, -2.0, 2.0)),
            float(np.clip(mean_abs_v / 3.0, 0.0, 2.0)),
            float(np.clip(mean_conf, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )
    vec = np.concatenate([base23, extra10], axis=0)
    assert vec.shape == (VEC_V2_DIM,)
    return vec


def extract_leg_features_v2(
    state: dict,
    target,
    obstacles,
    map_size,
    boat_radius: float,
    flow_history: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """提取 v2 33 维向量与 6 通道高分辨率 (6, 64, 32) 流-障联合走廊栅格。"""
    start = np.asarray(state["position"], dtype=np.float64).reshape(2)
    goal = np.asarray(target, dtype=np.float64).reshape(2)
    current = np.asarray(state["current"], dtype=np.float64).reshape(2)
    static_grid = build_static_corridor_grid_v2(start, goal, obstacles, map_size, boat_radius)
    grid = attach_flow_memory_channels(static_grid, start, goal, current, flow_history=flow_history)
    vec = extract_leg_vector_v2(state, goal, obstacles, map_size, boat_radius, flow_history=flow_history)
    return vec, grid


def extract_leg_vector(
    state: dict,
    target,
    obstacles,
    map_size,
    boat_radius: float,
    ref_path: np.ndarray | None,
    *,
    use_astar: bool = True,
) -> np.ndarray:
    """提取航段对齐坐标系下的 23 维向量特征（支持 A* 拓扑模式与纯解析无 A* 模式）。"""
    start = np.asarray(state["position"], dtype=np.float64).reshape(2)
    goal = np.asarray(target, dtype=np.float64).reshape(2)
    map_wh = np.asarray(map_size, dtype=np.float64).reshape(2)
    boat_r = float(boat_radius)
    obs = obstacle_array(obstacles, boat_r)

    length, leg_angle, ex, ey = _leg_frame(start, goal)
    heading = float(state["heading"])
    dh = wrap_angle(heading - leg_angle)

    vel_r = np.asarray(state["velocity_r"], dtype=np.float64).reshape(3)
    vr_loc_x = float(vel_r[:2] @ ex)
    vr_loc_y = float(vel_r[:2] @ ey)
    yaw_rate = float(vel_r[2])

    left_thrust = float(state["left_thrust"])
    right_thrust = float(state["right_thrust"])

    current = np.asarray(state["current"], dtype=np.float64).reshape(2)
    cur_loc_x = float(current @ ex)
    cur_loc_y = float(current @ ey)

    start_wall = float(min(start[0], map_wh[0] - start[0], start[1], map_wh[1] - start[1]) - boat_r)
    target_wall = float(min(goal[0], map_wh[0] - goal[0], goal[1], map_wh[1] - goal[1]) - boat_r)

    if len(obs):
        straight_clears = _segment_point_distances(obs[:, :2], start, goal) - obs[:, 2]
        straight_min_clear = float(np.min(straight_clears))
        num_blocking = float(np.sum(straight_clears < 10.0))
    else:
        straight_min_clear = 40.0
        num_blocking = 0.0

    if use_astar:
        summary9 = _polyline_summary(ref_path, length, leg_angle, heading, obs)
    else:
        summary9 = _astar_free_corridor_summary(start, goal, length, leg_angle, heading, ex, ey, obs)

    (
        ref_feas,
        ref_len,
        detour,
        entry_cos,
        entry_sin,
        total_turn,
        ref_min_c,
        exit_cos,
        exit_sin,
    ) = summary9

    vec = np.array(
        [
            length / _DIST_SCALE,
            math.cos(dh),
            math.sin(dh),
            vr_loc_x / _SPEED_SCALE,
            vr_loc_y / _SPEED_SCALE,
            yaw_rate,
            left_thrust / _THRUST_SCALE,
            right_thrust / _THRUST_SCALE,
            cur_loc_x / _SPEED_SCALE,
            cur_loc_y / _SPEED_SCALE,
            float(np.clip(start_wall / 50.0, -0.5, 1.0)),
            float(np.clip(target_wall / 50.0, -0.5, 1.0)),
            float(np.clip(straight_min_clear / 20.0, -1.0, 2.0)),
            float(np.clip(num_blocking / 10.0, 0.0, 2.0)),
            ref_feas,
            ref_len / _DIST_SCALE,
            detour,
            entry_cos,
            entry_sin,
            float(np.clip(total_turn / math.pi, 0.0, 4.0)),
            float(np.clip(ref_min_c / 20.0, -1.0, 2.0)),
            exit_cos,
            exit_sin,
        ],
        dtype=np.float32,
    )
    assert vec.shape == (VEC_DIM,)
    return vec


def extract_leg_features(
    state: dict,
    target,
    obstacles,
    map_size,
    boat_radius: float,
    planner: ReferencePlanner | None = None,
    ref_path: np.ndarray | None = None,
    grid_resolution: float = 2.0,
    safety_margin: float = 1.0,
    use_astar: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """提取航段对齐坐标系下的向量特征与 3 通道走廊栅格特征。

    仅使用起点状态、目标位置、已知障碍和起点当地海流，不读取涡旋或远处流场。
    """
    start = np.asarray(state["position"], dtype=np.float64).reshape(2)
    goal = np.asarray(target, dtype=np.float64).reshape(2)
    map_wh = np.asarray(map_size, dtype=np.float64).reshape(2)
    boat_r = float(boat_radius)

    if use_astar and ref_path is None:
        if planner is None:
            planner = ReferencePlanner(
                {"map_size": map_wh, "boat_radius": boat_r, "obstacles": obstacles},
                resolution=grid_resolution,
                safety_margin=safety_margin,
            )
        ref_path = planner.path(start, goal)
    elif not use_astar:
        ref_path = None

    vec = extract_leg_vector(state, goal, obstacles, map_wh, boat_r, ref_path, use_astar=use_astar)
    grid = build_corridor_grid(start, goal, obstacles, map_wh, boat_r, ref_path, use_astar=use_astar)
    return vec, grid, ref_path


def encode_terminal_state(start, target, terminal_state: dict) -> np.ndarray:
    """将世界系到达状态编码为航段对齐坐标系下的 7 维向量。"""
    _, leg_angle, ex, ey = _leg_frame(np.asarray(start, dtype=np.float64),
                                      np.asarray(target, dtype=np.float64))
    dh = wrap_angle(float(terminal_state["heading"]) - leg_angle)
    vel_r = np.asarray(terminal_state["velocity_r"], dtype=np.float64).reshape(3)
    return np.array(
        [
            math.cos(dh),
            math.sin(dh),
            float(vel_r[:2] @ ex) / _SPEED_SCALE,
            float(vel_r[:2] @ ey) / _SPEED_SCALE,
            float(vel_r[2]),
            float(terminal_state["left_thrust"]) / _THRUST_SCALE,
            float(terminal_state["right_thrust"]) / _THRUST_SCALE,
        ],
        dtype=np.float32,
    )


def decode_terminal_state(
    start,
    target,
    encoded: np.ndarray,
    current_estimate,
    *,
    velocity_frame: str = "water",
) -> dict:
    """将能力模型预测的 7 维局部到达状态还原为世界系虚拟状态字典。

    Args:
        velocity_frame: ``"water"``（默认，encoded[2:4] 为相对水流速度，与 encode_terminal_state 一致）
            或 ``"ground"``（兼容旧版对地速度轨迹，先减去当地流速再得到相对水流速度，避免重复叠加海流）。
    """
    if velocity_frame not in ("water", "ground"):
        raise ValueError(f"不支持的 velocity_frame：{velocity_frame}")
    goal = np.asarray(target, dtype=np.float64).reshape(2)
    _, leg_angle, ex, ey = _leg_frame(np.asarray(start, dtype=np.float64), goal)
    arr = np.asarray(encoded, dtype=np.float64).reshape(TERM_DIM)
    cos_dh, sin_dh = float(arr[0]), float(arr[1])
    norm = math.hypot(cos_dh, sin_dh)
    if norm > 1e-8:
        cos_dh /= norm
        sin_dh /= norm
    else:
        cos_dh, sin_dh = 1.0, 0.0
    heading = float((leg_angle + math.atan2(sin_dh, cos_dh)) % (2.0 * math.pi))
    v_world = (float(arr[2]) * _SPEED_SCALE) * ex + (float(arr[3]) * _SPEED_SCALE) * ey
    current = np.asarray(current_estimate, dtype=np.float64).reshape(2)
    if velocity_frame == "ground":
        velocity = np.array([v_world[0], v_world[1], float(arr[4])], dtype=np.float64)
        velocity_r = velocity.copy()
        velocity_r[:2] -= current
    else:
        velocity_r = np.array([v_world[0], v_world[1], float(arr[4])], dtype=np.float64)
        velocity = velocity_r.copy()
        velocity[:2] += current
    left_thrust = float(np.clip(float(arr[5]) * _THRUST_SCALE, -500.0, 1000.0))
    right_thrust = float(np.clip(float(arr[6]) * _THRUST_SCALE, -500.0, 1000.0))
    return {
        "position": goal.copy(),
        "velocity": velocity,
        "velocity_r": velocity_r,
        "heading": heading,
        "left_thrust": left_thrust,
        "right_thrust": right_thrust,
        "last_path_direction": heading,
        "current": current.copy(),
    }


def resample_trajectory(
    traj_xytheta: np.ndarray,
    thrusts_substep: np.ndarray | None,
    start,
    target,
    dt: float = 0.05,
    num_points: int = RESAMPLE_POINTS,
    *,
    velocity_r_substep: np.ndarray | None = None,
    uniform_time: bool = True,
) -> tuple[np.ndarray, float, float]:
    """重采样航段轨迹到局部坐标系 (num_points, 8)，供阶段 B 复用。

    特征列顺序：[x_loc/200, y_loc/200, cos_dtheta, sin_dtheta, vr_x_loc/5, vr_y_loc/5, tl/1000, tr/1000]。
    - 当提供 ``velocity_r_substep`` 时，第 4–5 通道严格保存世界系相对水流速度投影到航段系的分量，
      与 ``encode_terminal_state`` / ``decode_terminal_state`` 物理口径完全一致；
    - 默认 ``uniform_time=True`` 按等时间重采样，使相邻采样点严格等间隔 ``PT / (num_points - 1)``，
      确保推力能耗、安全铰链代价与末点偏航角速度积分无时间变形误差。
    同时返回总弧长 (m) 与总时长 (s)。
    """
    traj = np.asarray(traj_xytheta, dtype=np.float64).reshape(-1, 3)
    n_raw = len(traj)
    if n_raw == 0:
        return np.zeros((num_points, TRAJ_CHANNELS), dtype=np.float32), 0.0, 0.0

    start_arr = np.asarray(start, dtype=np.float64).reshape(2)
    _, leg_angle, ex, ey = _leg_frame(start_arr, np.asarray(target, dtype=np.float64).reshape(2))
    rel = traj[:, :2] - start_arr[None, :]
    x_loc = rel @ ex
    y_loc = rel @ ey
    dtheta = np.array([wrap_angle(float(t) - leg_angle) for t in traj[:, 2]], dtype=np.float64)

    if n_raw > 1:
        dx = np.diff(x_loc)
        dy = np.diff(y_loc)
        seg = np.hypot(dx, dy)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        total_len = float(arc[-1])
        total_time = float((n_raw - 1) * dt)
    else:
        arc = np.zeros(1, dtype=np.float64)
        total_len = 0.0
        total_time = 0.0

    if velocity_r_substep is not None and len(velocity_r_substep) == n_raw:
        vr_arr = np.asarray(velocity_r_substep, dtype=np.float64).reshape(n_raw, -1)[:, :2]
        vx = vr_arr @ ex
        vy = vr_arr @ ey
    elif n_raw > 1:
        vx = np.concatenate([[dx[0] / dt], dx / dt])
        vy = np.concatenate([[dy[0] / dt], dy / dt])
    else:
        vx = np.zeros(1, dtype=np.float64)
        vy = np.zeros(1, dtype=np.float64)

    if thrusts_substep is not None and len(thrusts_substep) == n_raw:
        th = np.asarray(thrusts_substep, dtype=np.float64).reshape(n_raw, 2)
    else:
        th = np.zeros((n_raw, 2), dtype=np.float64)

    if n_raw > 1 and uniform_time:
        s_grid = np.linspace(0.0, float(n_raw - 1), num_points, dtype=np.float64)
        src_axis = np.arange(n_raw, dtype=np.float64)
    elif total_len > 1e-6 and n_raw > 1:
        s_grid = np.linspace(0.0, total_len, num_points, dtype=np.float64)
        src_axis = arc
    elif n_raw > 1:
        s_grid = np.linspace(0.0, float(n_raw - 1), num_points, dtype=np.float64)
        src_axis = np.arange(n_raw, dtype=np.float64)
    else:
        s_grid = np.zeros(num_points, dtype=np.float64)
        src_axis = np.zeros(1, dtype=np.float64)

    unwrapped = np.unwrap(dtheta)
    ix = np.interp(s_grid, src_axis, x_loc)
    iy = np.interp(s_grid, src_axis, y_loc)
    itheta = np.interp(s_grid, src_axis, unwrapped)
    ivx = np.interp(s_grid, src_axis, vx)
    ivy = np.interp(s_grid, src_axis, vy)
    if n_raw > 1 and uniform_time and num_points >= 2:
        # 推力为分段常值阶跃保持：按瞬时右连续阶跃查表采样，保证末点 th[-1] 严格等于真实瞬时到达推力
        # （能耗代理 EC 由自编码器第 5 标量直接保真编码环境真实绝对推力积分，不再由有符号推力近似反推）
        step_idx = np.clip(np.ceil(s_grid).astype(np.int64), 0, n_raw - 1)
        step_idx[0] = 0
        step_idx[-1] = n_raw - 1
        itl = th[step_idx, 0]
        itr = th[step_idx, 1]
    else:
        itl = np.interp(s_grid, src_axis, th[:, 0])
        itr = np.interp(s_grid, src_axis, th[:, 1])

    out = np.stack(
        [
            ix / _DIST_SCALE,
            iy / _DIST_SCALE,
            np.cos(itheta),
            np.sin(itheta),
            ivx / _SPEED_SCALE,
            ivy / _SPEED_SCALE,
            itl / _THRUST_SCALE,
            itr / _THRUST_SCALE,
        ],
        axis=1,
    ).astype(np.float32)
    return out, total_len, total_time
