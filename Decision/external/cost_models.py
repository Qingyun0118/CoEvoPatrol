"""外部基线共用的两套物理航段代价矩阵构建器：

1. build_astar_current_matrix：
   - 用于 GA、LKH-3、ACO+A* 等强传统基线；
   - 使用 2m 栅格膨胀 A* 参考路径（严格绕障）与艇当前位置当地海流投影有效对地速度，
     计算有向（非对称）物理航时代价矩阵，避免直连线穿障导致的图断联。
2. build_liu_sr_matrix：
   - 严格按 Yue Liu et al. (2026) 式 (4)–(7) 实现；
   - 直连线段-圆形障碍物几何相交判别式（式 6）：撞障则标记不可行（ξ_ij = 1）；
   - Simpson 公式（式 4–5）计算有效推进速度 v_eff，逆流 v_eff <= 0 时施以指数惩罚 C_max * exp(-alpha * v_eff)；
   - 默认严守项目局部感知边界（仅使用 context["current"]）；当且仅当显式开启 oracle_current=True
     并由评估工具注入流场查询函数时，才按原论文采样 (g_i, g_mid, g_j) 三点全局流场用于消融对照。
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def _segment_intersects_circle(p1: np.ndarray, p2: np.ndarray, center: np.ndarray, radius: float) -> bool:
    """Yue Liu et al. 式 (6) 向量化线段-圆相交判别。"""
    f = p1 - center
    d = p2 - p1
    a = float(np.dot(d, d))
    r2 = float(radius) ** 2
    if float(np.dot(f, f)) <= r2:
        return True
    e = p2 - center
    if float(np.dot(e, e)) <= r2:
        return True
    if a < 1e-12:
        return False
    b = 2.0 * float(np.dot(f, d))
    c = float(np.dot(f, f)) - r2
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sqrt_disc = math.sqrt(disc)
    t1 = (-b - sqrt_disc) / (2.0 * a)
    t2 = (-b + sqrt_disc) / (2.0 * a)
    return (0.0 <= t1 <= 1.0) or (0.0 <= t2 <= 1.0)


def segment_hits_any_obstacle(
    p1: np.ndarray,
    p2: np.ndarray,
    obstacles: list | np.ndarray,
    boat_radius: float = 0.0,
) -> bool:
    """检查直连线段 p1->p2 是否与任意圆形障碍物（可按船体半径膨胀）相交。"""
    for obs in obstacles:
        if isinstance(obs, dict):
            if "x" in obs and "y" in obs:
                cx, cy, r = float(obs["x"]), float(obs["y"]), float(obs["radius"])
            else:
                pos = obs["position"]
                cx, cy, r = float(pos[0]), float(pos[1]), float(obs["radius"])
        else:
            cx, cy, r = float(obs[0]), float(obs[1]), float(obs[2])
        if _segment_intersects_circle(p1, p2, np.array([cx, cy], dtype=np.float64), r + boat_radius):
            return True
    return False


def compute_liu_edge_cost(
    p1: np.ndarray,
    p2: np.ndarray,
    *,
    current_local: np.ndarray,
    obstacles: list | np.ndarray,
    boat_radius: float = 0.0,
    nominal_speed: float = 2.5,
    c_max: float = 400.0,
    alpha: float = 1.5,
    collision_penalty: float = 1e4,
    oracle_flow_fn: Callable[[float, float], np.ndarray] | None = None,
) -> tuple[float, int]:
    """严格按 Yue Liu et al. (2026) 式 (4)–(7) 计算单条有向边物理代价与碰撞指示 ξ_ij。"""
    diff = p2 - p1
    dist = float(np.hypot(diff[0], diff[1]))
    if dist < 1e-9:
        return 0.0, 0

    hit = segment_hits_any_obstacle(p1, p2, obstacles, boat_radius=boat_radius)
    if hit:
        return float(collision_penalty), 1

    u_hat = diff / dist
    if oracle_flow_fn is not None:
        mid = 0.5 * (p1 + p2)
        v1 = np.asarray(oracle_flow_fn(float(p1[0]), float(p1[1])), dtype=np.float64)
        vm = np.asarray(oracle_flow_fn(float(mid[0]), float(mid[1])), dtype=np.float64)
        v2 = np.asarray(oracle_flow_fn(float(p2[0]), float(p2[1])), dtype=np.float64)
        vc = (v1 + 4.0 * vm + v2) / 6.0
    else:
        vc = np.asarray(current_local, dtype=np.float64).reshape(2)

    # 式 (5): v_eff = (v_AUV * u_hat + v_c) · u_hat = v_nom + v_c · u_hat
    v_eff = float(nominal_speed) + float(np.dot(vc, u_hat))
    if v_eff <= 0.05:
        cost = float(c_max) * math.exp(-float(alpha) * min(v_eff, 0.0))
        return min(cost, float(collision_penalty) * 0.5), 0
    return dist / v_eff, 0


def build_liu_sr_matrix(
    nodes: np.ndarray,
    *,
    current_local: np.ndarray,
    obstacles: list | np.ndarray,
    boat_radius: float = 0.0,
    nominal_speed: float = 2.5,
    c_max: float = 400.0,
    alpha: float = 1.5,
    collision_penalty: float = 1e4,
    oracle_flow_fn: Callable[[float, float], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """构建节点集 nodes (N_all, 2) 上的 Yue Liu 式 (4)–(7) 有向物理代价矩阵 C 与碰撞矩阵 ξ。"""
    n_all = len(nodes)
    cost_mat = np.zeros((n_all, n_all), dtype=np.float64)
    coll_mat = np.zeros((n_all, n_all), dtype=np.int8)
    for i in range(n_all):
        for j in range(n_all):
            if i == j:
                continue
            c_ij, xi_ij = compute_liu_edge_cost(
                nodes[i],
                nodes[j],
                current_local=current_local,
                obstacles=obstacles,
                boat_radius=boat_radius,
                nominal_speed=nominal_speed,
                c_max=c_max,
                alpha=alpha,
                collision_penalty=collision_penalty,
                oracle_flow_fn=oracle_flow_fn,
            )
            cost_mat[i, j] = c_ij
            coll_mat[i, j] = xi_ij
    return cost_mat, coll_mat


def estimate_astar_leg_time(
    path: np.ndarray | None,
    p1: np.ndarray,
    p2: np.ndarray,
    current_local: np.ndarray,
    nominal_speed: float = 2.5,
) -> tuple[float, bool]:
    """沿 A* 参考折线逐段投影当地海流，计算物理航行时间（无路时返回大惩罚）。"""
    if path is None or len(path) < 2:
        dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        return 5000.0 + dist * 5.0, False
    segs = np.diff(path, axis=0)
    lengths = np.linalg.norm(segs, axis=1)
    valid = lengths > 1e-9
    if not np.any(valid):
        return 0.0, True
    segs = segs[valid]
    lengths = lengths[valid]
    dirs = segs / lengths[:, None]
    c = np.asarray(current_local, dtype=np.float64).reshape(2)
    c_norm2 = float(np.dot(c, c))
    parallel = dirs @ c
    rad = float(nominal_speed) ** 2 - (c_norm2 - parallel * parallel)

    total_time = 0.0
    for k in range(len(lengths)):
        if rad[k] > 1e-6:
            vg = float(parallel[k]) + math.sqrt(float(rad[k]))
        else:
            vg = float(nominal_speed) + float(parallel[k])
        if vg <= 0.1:
            total_time += float(lengths[k]) / 0.1 + 100.0 * math.exp(-vg)
        else:
            total_time += float(lengths[k]) / vg
    return float(total_time), True


def build_astar_current_matrix(
    nodes: np.ndarray,
    *,
    current_local: np.ndarray,
    pair_path_fn: Callable[[np.ndarray, np.ndarray], np.ndarray | None],
    nominal_speed: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """构建节点集 nodes (N_all, 2) 上基于膨胀 A* 绕行路径 + 当地海流的有向物理航时矩阵。"""
    n_all = len(nodes)
    cost_mat = np.zeros((n_all, n_all), dtype=np.float64)
    feas_mat = np.ones((n_all, n_all), dtype=np.int8)
    for i in range(n_all):
        for j in range(n_all):
            if i == j:
                continue
            rp = pair_path_fn(nodes[i], nodes[j])
            t_ij, ok = estimate_astar_leg_time(
                rp, nodes[i], nodes[j], current_local, nominal_speed=nominal_speed
            )
            cost_mat[i, j] = t_ij
            feas_mat[i, j] = 1 if ok else 0
    return cost_mat, feas_mat


def eval_open_tour_cost(cost_mat: np.ndarray, seq: list[int] | tuple[int, ...], start_idx: int, goal_idx: int) -> float:
    """计算固定起终点开放路径 start_idx -> seq[0] -> ... -> seq[-1] -> goal_idx 的总代价。"""
    if not seq:
        return float(cost_mat[start_idx, goal_idx])
    total = float(cost_mat[start_idx, seq[0]])
    for a, b in zip(seq[:-1], seq[1:]):
        total += float(cost_mat[a, b])
    total += float(cost_mat[seq[-1], goal_idx])
    return total
