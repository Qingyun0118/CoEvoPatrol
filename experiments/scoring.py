"""评估指标评分与动态/静态障碍轨迹安全净空计算。"""

from __future__ import annotations

import copy

import numpy as np


METRICS = ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")
SAFETY_MARGIN_D0 = 10.0


def resolve_cost_reference(reference):
    """保留来源信息，校验真实 J 使用的固定顺序、权重及尺度。"""
    if not isinstance(reference, dict):
        raise ValueError("task_cost选模必须提供cost_reference")
    reference = copy.deepcopy(reference)
    weights = np.asarray(reference.get("weights"), dtype=float)
    scales = np.asarray(reference.get("scales"), dtype=float)
    if (weights.shape != (4,) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.isclose(weights.sum(), 1.)):
        raise ValueError("真实代价权重须为PL/PT/EC/S四个非负数且和为1")
    if scales.shape != (4,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("真实代价尺度须为PL/PT/EC/S四个正有限数")
    reference.update(weights=weights.tolist(), scales=scales.tolist())
    return reference


def actual_cost(record, reference):
    """从环境累计的四项真实指标计算 J，不读取预测代价。"""
    return float(np.dot(reference["weights"],
                        np.asarray([record[key] for key in METRICS], dtype=float) / reference["scales"]))


def success_cost(summary, reference):
    """成功集上的线性评分等于成功回合 J 均值；无成功保持缺失。"""
    means = [summary[f"success_{key}_mean"] for key in METRICS]
    return (None if any(value is None for value in means) else
            float(np.dot(reference["weights"], np.asarray(means, dtype=float) / reference["scales"])))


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
    """按物理子步轨迹计算静态障碍安全裕度铰链积分、最小表面净空与碰撞标志。"""
    pts = np.asarray(traj_xy, dtype=np.float64).reshape(-1, 2)
    obs = obstacle_array(obstacles, boat_radius)
    if len(pts) == 0 or len(obs) == 0:
        return 0.0, 100.0, False
    diff = pts[:, None, :] - obs[None, :, :2]
    dists = np.hypot(diff[..., 0], diff[..., 1]) - obs[None, :, 2]
    min_per_step = np.min(dists, axis=1)
    min_clear = float(np.min(min_per_step))
    collision = bool(min_clear <= 0.0)
    violation = np.maximum(0.0, float(d0) - min_per_step)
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
    """按物理子步时刻评估轨迹对动态/静态障碍的安全裕度铰链积分、最小净空与碰撞标志。"""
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
