"""传统启发式与运筹优化类外部对比基线（GA、LKH-3 / ATSP k-opt、ACO+A*、SFF*）。

所有选择器均严格遵循项目统一外部回调接口（reset / __call__ / finish / summary / trace），
严守局部海流信息边界（仅使用 context["current"]），并准确记录单次决策推理耗时 IT。
"""

from __future__ import annotations

import copy
import math
from numbers import Number
from time import perf_counter

import numpy as np

from Decision.geometry import ReferencePlanner, obstacles_signature

from . import EXTERNAL_TRADITIONAL_STRATEGIES
from .cost_models import (
    build_astar_current_matrix,
    estimate_astar_leg_time,
    eval_open_tour_cost,
    segment_hits_any_obstacle,
)

BASE_ENV_METRICS = ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")

DEFAULT_TRADITIONAL_SETTINGS = {
    "strategy": "ext_lkh3",
    "version": 1,
    "grid_resolution": 2.0,
    "safety_margin": 1.0,
    "nominal_speed": 2.5,
    "replan_mode": "closed_loop",  # closed_loop（到点重规划）或 open_loop（出发前一次性规划）
    "seed": 0,
    # GA 参数
    "ga_pop_size": 60,
    "ga_generations": 80,
    "ga_mutation_rate": 0.25,
    # LKH-3 / ATSP k-opt 参数
    "lkh_restarts": 12,
    # ACO 参数
    "aco_num_ants": 32,
    "aco_iterations": 45,
    "aco_alpha": 1.0,
    "aco_beta": 2.5,
    "aco_rho": 0.35,
    # SFF* 参数（Space-Filling Forest）
    "sff_max_iters": 450,
    "sff_step_size": 12.0,
    "sff_connect_radius": 24.0,
}


def resolve_traditional_config(settings=None) -> dict:
    resolved = copy.deepcopy(DEFAULT_TRADITIONAL_SETTINGS)
    if settings:
        resolved.update(copy.deepcopy(settings))
    if resolved.get("version", 1) != 1:
        raise ValueError("不支持的外部传统基线配置版本")
    if resolved.get("strategy") not in EXTERNAL_TRADITIONAL_STRATEGIES:
        raise ValueError(f"未知外部传统基线策略：{resolved.get('strategy')}")
    replan_mode = str(resolved.get("replan_mode", "closed_loop"))
    if replan_mode not in ("closed_loop", "open_loop"):
        raise ValueError(f"不支持的 replan_mode：{replan_mode}")
    resolved["replan_mode"] = replan_mode
    for key in ("grid_resolution", "nominal_speed", "sff_step_size", "sff_connect_radius"):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val) or val <= 0:
            raise ValueError(f"{key} 必须为正有限数")
    return resolved


# ============================================================================
# 1. 非对称 TSP Lin-Kernighan / 3-opt + Or-opt 局部搜索（对标 LKH-3）
# ============================================================================


def _atsp_local_search(
    cost_mat: np.ndarray,
    init_seq: list[int],
    start_idx: int,
    goal_idx: int,
    max_passes: int = 30,
) -> tuple[list[int], float]:
    """针对非对称固定起终点 TSP 的全邻域 Or-opt (1/2/3-chain) + 2-opt + 双桥/3-opt 精修。"""
    seq = list(init_seq)
    m = len(seq)
    best_cost = eval_open_tour_cost(cost_mat, seq, start_idx, goal_idx)
    if m <= 1:
        return seq, best_cost

    for _ in range(max_passes):
        improved = False

        # 1) Or-opt: 长度为 1, 2, 3 的有向子链重插入（专门处理非对称海流方向性）
        for seg_len in (1, 2, 3):
            if seg_len >= m:
                continue
            for i in range(0, m - seg_len + 1):
                seg = seq[i : i + seg_len]
                rest = seq[:i] + seq[i + seg_len :]
                for pos in range(0, len(rest) + 1):
                    if pos == i:
                        continue
                    cand = rest[:pos] + seg + rest[pos:]
                    c = eval_open_tour_cost(cost_mat, cand, start_idx, goal_idx)
                    if c < best_cost - 1e-9:
                        seq, best_cost = cand, c
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue

        # 2) 2-opt 区间反转（同时检查反转后有向代价）
        for i in range(0, m - 1):
            for j in range(i + 1, m):
                cand = seq[:i] + seq[i : j + 1][::-1] + seq[j + 1 :]
                c = eval_open_tour_cost(cost_mat, cand, start_idx, goal_idx)
                if c < best_cost - 1e-9:
                    seq, best_cost = cand, c
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # 3) 3-opt 非对称三段重排（保持原方向交换两段，对 ATSP 极有效）
        if m >= 4:
            for i in range(0, m - 2):
                for j in range(i + 1, m - 1):
                    for k in range(j + 1, m):
                        a, b, c_seg, d = seq[:i], seq[i:j], seq[j:k], seq[k:]
                        # 纯方向保持的 3-opt 交换（a + c + b + d）与单段翻转组合
                        for cand in (
                            a + c_seg + b + d,
                            a + b[::-1] + c_seg[::-1] + d,
                            a + c_seg + b[::-1] + d,
                            a + c_seg[::-1] + b + d,
                        ):
                            val = eval_open_tour_cost(cost_mat, cand, start_idx, goal_idx)
                            if val < best_cost - 1e-9:
                                seq, best_cost = cand, val
                                improved = True
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break

        if not improved:
            break
    return seq, best_cost


def solve_lkh3_atsp(
    cost_mat: np.ndarray,
    nodes: list[int],
    start_idx: int,
    goal_idx: int,
    *,
    restarts: int = 12,
    rng: np.random.Generator,
) -> tuple[list[int], float]:
    """多起点构造 + 有向 3-opt/Or-opt Lin-Kernighan 局部搜索（对标论文 LKH-3）。"""
    m = len(nodes)
    if m <= 1:
        return list(nodes), eval_open_tour_cost(cost_mat, nodes, start_idx, goal_idx)

    best_seq: list[int] | None = None
    best_cost = float("inf")

    for r in range(max(1, restarts)):
        if r == 0:
            # 贪心最近邻构造
            unvis = set(nodes)
            cur = start_idx
            init_seq = []
            while unvis:
                nxt = min(unvis, key=lambda u: (cost_mat[cur, u], u))
                init_seq.append(nxt)
                unvis.remove(nxt)
                cur = nxt
        elif r == 1:
            # 最小增量插入构造（Cheapest Insertion）
            unvis = list(nodes)
            first = min(unvis, key=lambda u: cost_mat[start_idx, u] + cost_mat[u, goal_idx])
            init_seq = [first]
            unvis.remove(first)
            while unvis:
                best_ins = None
                best_u = unvis[0]
                best_pos = 0
                for u in unvis:
                    for pos in range(len(init_seq) + 1):
                        prev_n = start_idx if pos == 0 else init_seq[pos - 1]
                        next_n = goal_idx if pos == len(init_seq) else init_seq[pos]
                        delta = cost_mat[prev_n, u] + cost_mat[u, next_n] - cost_mat[prev_n, next_n]
                        if best_ins is None or delta < best_ins:
                            best_ins, best_u, best_pos = delta, u, pos
                init_seq.insert(best_pos, best_u)
                unvis.remove(best_u)
        else:
            # 扰动重启动（对当前最优施加 double-bridge 扰动或随机排列）
            if best_seq is not None and m >= 4 and r % 2 == 0:
                cuts = sorted(rng.choice(range(1, m), size=3, replace=False).tolist())
                p1, p2, p3 = cuts
                init_seq = best_seq[:p1] + best_seq[p3:] + best_seq[p2:p3] + best_seq[p1:p2]
            else:
                init_seq = list(nodes)
                rng.shuffle(init_seq)

        seq, cost = _atsp_local_search(cost_mat, init_seq, start_idx, goal_idx)
        if cost < best_cost - 1e-9:
            best_seq, best_cost = seq, cost

    assert best_seq is not None
    return best_seq, best_cost


# ============================================================================
# 2. 遗传算法（GA，对标论文 Table I）
# ============================================================================


def _order_crossover(p1: list[int], p2: list[int], rng: np.random.Generator) -> list[int]:
    m = len(p1)
    if m <= 2:
        return list(p1)
    a, b = sorted(rng.choice(m, size=2, replace=False).tolist())
    child = [-1] * m
    child[a : b + 1] = p1[a : b + 1]
    used = set(child[a : b + 1])
    fill = [x for x in p2 if x not in used]
    it = iter(fill)
    for idx in range(m):
        if child[idx] == -1:
            child[idx] = next(it)
    return child


def solve_ga_atsp(
    cost_mat: np.ndarray,
    nodes: list[int],
    start_idx: int,
    goal_idx: int,
    *,
    pop_size: int = 60,
    generations: int = 80,
    mutation_rate: float = 0.25,
    rng: np.random.Generator,
) -> tuple[list[int], float]:
    """标准精英保留遗传算法（OX 交叉 + 交换/区间翻转突变）。"""
    m = len(nodes)
    if m <= 1:
        return list(nodes), eval_open_tour_cost(cost_mat, nodes, start_idx, goal_idx)

    # 初始化种群（含 1 个贪心个体 + 随机个体）
    pop: list[list[int]] = []
    unvis = set(nodes)
    cur = start_idx
    greedy = []
    while unvis:
        nxt = min(unvis, key=lambda u: (cost_mat[cur, u], u))
        greedy.append(nxt)
        unvis.remove(nxt)
        cur = nxt
    pop.append(greedy)
    for _ in range(pop_size - 1):
        ind = list(nodes)
        rng.shuffle(ind)
        pop.append(ind)

    fitness = [eval_open_tour_cost(cost_mat, ind, start_idx, goal_idx) for ind in pop]
    elite_k = max(2, pop_size // 10)

    for _ in range(generations):
        order = np.argsort(fitness)
        new_pop = [list(pop[int(idx)]) for idx in order[:elite_k]]
        while len(new_pop) < pop_size:
            # 锦标赛选择
            t1 = rng.integers(0, pop_size, size=3)
            p1 = pop[int(t1[int(np.argmin([fitness[i] for i in t1]))])]
            t2 = rng.integers(0, pop_size, size=3)
            p2 = pop[int(t2[int(np.argmin([fitness[i] for i in t2]))])]
            child = _order_crossover(p1, p2, rng)
            if float(rng.random()) < mutation_rate:
                i, j = sorted(rng.choice(m, size=2, replace=False).tolist())
                if float(rng.random()) < 0.5:
                    child[i], child[j] = child[j], child[i]
                else:
                    child[i : j + 1] = child[i : j + 1][::-1]
            new_pop.append(child)
        pop = new_pop
        fitness = [eval_open_tour_cost(cost_mat, ind, start_idx, goal_idx) for ind in pop]

    best_i = int(np.argmin(fitness))
    return pop[best_i], float(fitness[best_i])


# ============================================================================
# 3. 蚁群优化（ACO + A*，对标论文 Fig. 7a）
# ============================================================================


def solve_aco_atsp(
    cost_mat: np.ndarray,
    nodes: list[int],
    start_idx: int,
    goal_idx: int,
    *,
    num_ants: int = 32,
    iterations: int = 45,
    alpha: float = 1.0,
    beta: float = 2.5,
    rho: float = 0.35,
    rng: np.random.Generator,
) -> tuple[list[int], float]:
    """精英蚁群系统（ACO）求解非对称 A* 物理代价 TSP。"""
    m = len(nodes)
    if m <= 1:
        return list(nodes), eval_open_tour_cost(cost_mat, nodes, start_idx, goal_idx)

    n_all = cost_mat.shape[0]
    tau = np.ones((n_all, n_all), dtype=np.float64)
    eta = 1.0 / np.maximum(cost_mat, 1e-3)
    np.fill_diagonal(eta, 0.0)

    best_seq: list[int] | None = None
    best_cost = float("inf")

    for _ in range(iterations):
        ant_tours: list[tuple[list[int], float]] = []
        for _ in range(num_ants):
            unvis = list(nodes)
            cur = start_idx
            seq = []
            while unvis:
                if len(unvis) == 1:
                    nxt = unvis.pop(0)
                else:
                    w = np.array(
                        [(tau[cur, u] ** alpha) * (eta[cur, u] ** beta) for u in unvis],
                        dtype=np.float64,
                    )
                    s = float(w.sum())
                    if not np.isfinite(s) or s <= 0.0:
                        probs = np.full(len(unvis), 1.0 / len(unvis), dtype=np.float64)
                    else:
                        probs = w / s
                    pick = int(rng.choice(len(unvis), p=probs))
                    nxt = unvis.pop(pick)
                seq.append(nxt)
                cur = nxt
            c = eval_open_tour_cost(cost_mat, seq, start_idx, goal_idx)
            ant_tours.append((seq, c))
            if c < best_cost:
                best_seq, best_cost = list(seq), c

        # 信息素挥发与精英增强
        tau *= 1.0 - rho
        tau = np.maximum(tau, 1e-4)
        ant_tours.sort(key=lambda x: x[1])
        for rank, (seq, c) in enumerate(ant_tours[: max(3, num_ants // 5)]):
            deposit = (2.0 if rank == 0 else 1.0) / max(c, 1e-3)
            prev = start_idx
            for u in seq:
                tau[prev, u] += deposit
                prev = u
            tau[prev, goal_idx] += deposit

    assert best_seq is not None
    # 轻量 2-opt 精修（符合文献 ACO+PSO+A* 局部平滑后处理）
    best_seq, best_cost = _atsp_local_search(cost_mat, best_seq, start_idx, goal_idx, max_passes=5)
    return best_seq, best_cost


# ============================================================================
# 4. Space-Filling Forest (SFF*，Janoš et al. RAL 2021，对标论文 Table I)
# ============================================================================


def build_sff_forest_matrix(
    nodes: np.ndarray,
    *,
    obstacles: list | np.ndarray,
    map_size: np.ndarray,
    boat_radius: float,
    safety_margin: float,
    current_local: np.ndarray,
    nominal_speed: float,
    pair_fallback_fn,
    max_iters: int = 450,
    step_size: float = 12.0,
    connect_radius: float = 24.0,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """多起点 RRT* 随机树森林（SFF*）：在各目标点同时生长随机树并连通建图，再以物理航时赋权。"""
    n_all = len(nodes)
    inflated_r = float(boat_radius) + float(safety_margin)
    low_b = float(boat_radius)
    hi_x, hi_y = float(map_size[0]) - low_b, float(map_size[1]) - low_b

    # 每棵树 i 保存节点坐标列表、父节点索引与到根节点的几何距离
    trees_pts: list[list[np.ndarray]] = [[nodes[i].copy()] for i in range(n_all)]
    trees_parent: list[list[int]] = [[-1] for _ in range(n_all)]
    trees_dist: list[list[float]] = [[0.0] for _ in range(n_all)]

    # 已发现的无向连接路径：pair_best_path[(i, j)] = (geo_len, polyline)
    pair_best: dict[tuple[int, int], tuple[float, np.ndarray]] = {}

    # 1. 先检查所有直连无碰边
    for i in range(n_all):
        for j in range(i + 1, n_all):
            if not segment_hits_any_obstacle(nodes[i], nodes[j], obstacles, boat_radius=inflated_r):
                d = float(np.hypot(nodes[j, 0] - nodes[i, 0], nodes[j, 1] - nodes[i, 1]))
                pair_best[(i, j)] = (d, np.vstack([nodes[i], nodes[j]]))

    def _trace_to_root(tree_idx: int, node_idx: int) -> list[np.ndarray]:
        pts_chain = []
        cur = node_idx
        while cur != -1:
            pts_chain.append(trees_pts[tree_idx][cur])
            cur = trees_parent[tree_idx][cur]
        return pts_chain

    # 2. 若仍有障碍阻挡的目标对，同步生长多棵随机树（SFF* 核心循环）
    total_pairs = n_all * (n_all - 1) // 2
    if len(pair_best) < total_pairs:
        for it in range(max_iters):
            t_idx = it % n_all
            # 偏向采样未完全连通的区域或全局均匀采样
            sample = np.array([rng.uniform(low_b, hi_x), rng.uniform(low_b, hi_y)], dtype=np.float64)
            t_arr = np.asarray(trees_pts[t_idx], dtype=np.float64)
            dists = np.linalg.norm(t_arr - sample[None, :], axis=1)
            near_idx = int(np.argmin(dists))
            near_pt = t_arr[near_idx]
            d_near = float(dists[near_idx])
            if d_near < 1e-6:
                continue
            new_pt = sample if d_near <= step_size else (near_pt + (sample - near_pt) * (step_size / d_near))
            if segment_hits_any_obstacle(near_pt, new_pt, obstacles, boat_radius=inflated_r):
                continue

            # RRT* 选择最优父节点
            best_parent = near_idx
            best_g = trees_dist[t_idx][near_idx] + float(np.linalg.norm(new_pt - near_pt))
            nbr_indices = np.flatnonzero(dists <= connect_radius)
            for nb in nbr_indices:
                nb_i = int(nb)
                cand_g = trees_dist[t_idx][nb_i] + float(np.linalg.norm(new_pt - t_arr[nb_i]))
                if cand_g < best_g - 1e-6:
                    if not segment_hits_any_obstacle(t_arr[nb_i], new_pt, obstacles, boat_radius=inflated_r):
                        best_parent, best_g = nb_i, cand_g

            new_node_idx = len(trees_pts[t_idx])
            trees_pts[t_idx].append(new_pt)
            trees_parent[t_idx].append(best_parent)
            trees_dist[t_idx].append(best_g)

            # 尝试与其他随机树连通
            for other in range(n_all):
                if other == t_idx:
                    continue
                o_arr = np.asarray(trees_pts[other], dtype=np.float64)
                o_dists = np.linalg.norm(o_arr - new_pt[None, :], axis=1)
                o_near = int(np.argmin(o_dists))
                if float(o_dists[o_near]) <= connect_radius:
                    if not segment_hits_any_obstacle(new_pt, o_arr[o_near], obstacles, boat_radius=inflated_r):
                        tot_len = best_g + float(o_dists[o_near]) + trees_dist[other][o_near]
                        key = (min(t_idx, other), max(t_idx, other))
                        prev = pair_best.get(key)
                        if prev is None or tot_len < prev[0] - 1e-6:
                            chain_t = _trace_to_root(t_idx, new_node_idx)[::-1]  # root_t -> new_pt
                            chain_o = _trace_to_root(other, o_near)  # o_near -> root_o
                            poly = np.asarray(chain_t + chain_o, dtype=np.float64)
                            if t_idx > other:
                                poly = poly[::-1].copy()
                            pair_best[key] = (tot_len, poly)

    # 3. 将连通路径映射为有向海流物理航时代价矩阵（极少数未在树预算内连通的边兜底用 A*）
    cost_mat = np.zeros((n_all, n_all), dtype=np.float64)
    feas_mat = np.ones((n_all, n_all), dtype=np.int8)
    for i in range(n_all):
        for j in range(n_all):
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            hit = pair_best.get(key)
            if hit is not None:
                poly = hit[1] if i < j else hit[1][::-1].copy()
            else:
                poly = pair_fallback_fn(nodes[i], nodes[j])
            t_ij, ok = estimate_astar_leg_time(
                poly, nodes[i], nodes[j], current_local, nominal_speed=nominal_speed
            )
            cost_mat[i, j] = t_ij
            feas_mat[i, j] = 1 if ok else 0
    return cost_mat, feas_mat


# ============================================================================
# 统一传统外部基线选择器（挂载至 USVEnv.target_selector）
# ============================================================================


class ExternalTraditionalSelector:
    """封装 GA、LKH-3、ACO+A* 与 SFF* 的统一闭环目标决策器。"""

    def __init__(self, config: dict):
        self.config = resolve_traditional_config(config)
        self.strategy = self.config["strategy"]
        self._base_seed = int(self.config.get("seed", 0))
        self.reset()

    def reset(self):
        self.trace = []
        self._planner = None
        self._obs_sig = None
        self._path_cache: dict[tuple[tuple[float, float], tuple[float, float]], np.ndarray | None] = {}
        self._pending = None
        self._open_loop_plan = None
        self._rng = np.random.default_rng(self._base_seed + 1337)
        self._counts = {
            "decision_count": 0,
            "planning_seconds": 0.0,
            "infeasible_candidates": 0,
            "fallback_count": 0,
            "infeasible_tours": 0,
        }

    def _close_previous(self, context: dict):
        if self._pending is None:
            return
        index, before = self._pending
        actual = [float(context["metrics"][m]) - before[i] for i, m in enumerate(BASE_ENV_METRICS)]
        ev = self.trace[index]
        ev["actual_costs"] = actual
        chosen = ev["chosen_index"]
        if chosen >= 0:
            ev["actual_target_reached"] = bool(np.asarray(context["visited"])[chosen])
        else:
            ev["actual_target_reached"] = bool(context.get("success", False))
        self._pending = None

    def finish(self, context: dict):
        self._close_previous(context)

    def summary(self) -> dict:
        return {"strategy": self.strategy, **self._counts}

    def _pair_path(self, a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
        ka = (round(float(a[0]), 4), round(float(a[1]), 4))
        kb = (round(float(b[0]), 4), round(float(b[1]), 4))
        key = (ka, kb)
        if key in self._path_cache:
            return self._path_cache[key]
        rev = self._path_cache.get((kb, ka))
        if rev is not None:
            rp = rev[::-1].copy()
            self._path_cache[key] = rp
            return rp
        rp = self._planner.path(a, b)
        self._path_cache[key] = rp
        return rp

    def __call__(self, context: dict) -> int:
        started = perf_counter()
        remaining = sorted(int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0))
        self._close_previous(context)

        pos0 = np.asarray(context["position"], dtype=np.float64).reshape(2)
        goal_pos = np.asarray(context["goal"], dtype=np.float64).reshape(2)
        current = np.asarray(context["current"], dtype=np.float64).reshape(2)
        points = np.asarray(context["waypoints"], dtype=np.float64).reshape(-1, 2)

        # Open-loop（原论文静态一次性规划）：出发前锁定完整访问顺序，到点顺序取下一未访点；
        # 必须置于障碍签名检查与 ReferencePlanner 重建之前，避免漂移障碍变化触发无效重建并抬高 IT/ep。
        if self.config.get("replan_mode") == "open_loop" and self._open_loop_plan is not None:
            visited_arr = np.asarray(context["visited"])
            rem_plan = [int(idx) for idx in self._open_loop_plan if idx >= 0 and not visited_arr[idx]]
            chosen = rem_plan[0] if rem_plan else -1
            elapsed = perf_counter() - started
            self.trace.append(
                {
                    "chosen_index": int(chosen),
                    "planned_sequence": rem_plan + [-1],
                    "planning_seconds": elapsed,
                    "tour_score": 0.0,
                    "step_count": int(context["step_count"]),
                    "position": pos0.tolist(),
                    "current": current.tolist(),
                    "forced_goal": chosen < 0,
                    "open_loop_cached": True,
                }
            )
            self._pending = (len(self.trace) - 1, [float(context["metrics"][k]) for k in BASE_ENV_METRICS])
            self._counts["planning_seconds"] += elapsed
            return int(chosen)

        obs_sig = obstacles_signature(context.get("obstacles", ()))
        if obs_sig != self._obs_sig:
            self._path_cache.clear()
            self._planner = None
            self._obs_sig = obs_sig

        if self._planner is None:
            self._planner = ReferencePlanner(
                context, self.config["grid_resolution"], self.config["safety_margin"]
            )

        m = len(remaining)
        if m == 0:
            elapsed = perf_counter() - started
            self.trace.append(
                {
                    "chosen_index": -1,
                    "planned_sequence": [-1],
                    "planning_seconds": elapsed,
                    "tour_score": 0.0,
                    "step_count": int(context["step_count"]),
                    "position": pos0.tolist(),
                    "current": current.tolist(),
                    "forced_goal": True,
                }
            )
            if self.config.get("replan_mode") == "open_loop":
                self._open_loop_plan = [-1]
            self._pending = (len(self.trace) - 1, [float(context["metrics"][k]) for k in BASE_ENV_METRICS])
            self._counts["decision_count"] += 1
            self._counts["planning_seconds"] += elapsed
            return -1

        # 节点编号约定：0 = START(pos0), 1..m = remaining[0..m-1], m+1 = GOAL(goal_pos)
        nodes = np.vstack([pos0[None, :], points[remaining], goal_pos[None, :]])
        start_idx = 0
        goal_idx = m + 1
        mid_nodes = list(range(1, m + 1))

        if self.strategy == "ext_sff":
            cost_mat, feas_mat = build_sff_forest_matrix(
                nodes,
                obstacles=context["obstacles"],
                map_size=np.asarray(context["map_size"], dtype=np.float64),
                boat_radius=float(context["boat_radius"]),
                safety_margin=float(self.config["safety_margin"]),
                current_local=current,
                nominal_speed=float(self.config["nominal_speed"]),
                pair_fallback_fn=self._pair_path,
                max_iters=int(self.config["sff_max_iters"]),
                step_size=float(self.config["sff_step_size"]),
                connect_radius=float(self.config["sff_connect_radius"]),
                rng=self._rng,
            )
            seq_local, tour_cost = solve_lkh3_atsp(
                cost_mat, mid_nodes, start_idx, goal_idx, restarts=6, rng=self._rng
            )
        else:
            cost_mat, feas_mat = build_astar_current_matrix(
                nodes,
                current_local=current,
                pair_path_fn=self._pair_path,
                nominal_speed=float(self.config["nominal_speed"]),
            )
            if self.strategy == "ext_ga":
                seq_local, tour_cost = solve_ga_atsp(
                    cost_mat,
                    mid_nodes,
                    start_idx,
                    goal_idx,
                    pop_size=int(self.config["ga_pop_size"]),
                    generations=int(self.config["ga_generations"]),
                    mutation_rate=float(self.config["ga_mutation_rate"]),
                    rng=self._rng,
                )
            elif self.strategy == "ext_aco_astar":
                seq_local, tour_cost = solve_aco_atsp(
                    cost_mat,
                    mid_nodes,
                    start_idx,
                    goal_idx,
                    num_ants=int(self.config["aco_num_ants"]),
                    iterations=int(self.config["aco_iterations"]),
                    alpha=float(self.config["aco_alpha"]),
                    beta=float(self.config["aco_beta"]),
                    rho=float(self.config["aco_rho"]),
                    rng=self._rng,
                )
            else:
                seq_local, tour_cost = solve_lkh3_atsp(
                    cost_mat,
                    mid_nodes,
                    start_idx,
                    goal_idx,
                    restarts=int(self.config["lkh_restarts"]),
                    rng=self._rng,
                )

        chosen = remaining[seq_local[0] - 1]
        planned = [remaining[u - 1] for u in seq_local] + [-1]
        if self.config.get("replan_mode") == "open_loop":
            self._open_loop_plan = [int(x) for x in planned]
        infeas = int(np.sum(feas_mat[start_idx, 1 : m + 1] == 0))
        elapsed = perf_counter() - started
        self.trace.append(
            {
                "chosen_index": int(chosen),
                "planned_sequence": planned,
                "planning_seconds": elapsed,
                "tour_score": float(tour_cost),
                "infeasible_candidates": infeas,
                "step_count": int(context["step_count"]),
                "position": pos0.tolist(),
                "current": current.tolist(),
                "forced_goal": False,
            }
        )
        self._pending = (len(self.trace) - 1, [float(context["metrics"][k]) for k in BASE_ENV_METRICS])
        self._counts["decision_count"] += 1
        self._counts["planning_seconds"] += elapsed
        self._counts["infeasible_candidates"] += infeas
        return int(chosen)
