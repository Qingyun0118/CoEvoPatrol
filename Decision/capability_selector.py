"""基于阶段 A 能力模型的多目标巡回决策器（支持 3 维偏好 ω 与硬安全剪枝）。

核心特性：
1. 与 HeuristicSelector 保持完全一致的调用、日志与评估接口；
2. 仅使用 context 提供的已知障碍地图和当前位置海流，不访问涡旋或远处流场；
3. 两阶段批量前向 + 精确二阶 Held-Karp 动态规划（状态为 (visited_mask, prev, curr)），
   在全部 N! 条闭合巡回中求得转弯衔接感知的全局最优解；
4. 支持硬安全/可达剪枝与最小风险兜底，并在同回合内缓存静态走廊栅格与 A* 参考路径。
"""

from __future__ import annotations

import copy
import math
from numbers import Number
from time import perf_counter

import numpy as np

from Decision.geometry import ReferencePlanner, obstacles_signature

from .capability.features import (
    COST_METRICS,
    DEFAULT_OMEGA,
    OMEGA_INDICES,
    attach_flow_memory_channels,
    build_corridor_grid,
    build_static_corridor_grid_v2,
    decode_terminal_state,
    extract_leg_vector,
    extract_leg_vector_v2,
    resolve_omega,
)
from .capability.model import CapabilityEnsemble

BASE_ENV_METRICS = ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")
_ENSEMBLE_CACHE: dict[tuple[str, str], CapabilityEnsemble] = {}


def _load_cached_ensemble(model_path: str, device: str) -> CapabilityEnsemble:
    """按 (绝对路径, 设备) 缓存只读能力模型，避免逐回合重复反序列化磁盘检查点。"""
    from runtime import project_path

    resolved = str(project_path(model_path).resolve())
    key = (resolved, str(device))
    cached = _ENSEMBLE_CACHE.get(key)
    if cached is None:
        cached = CapabilityEnsemble.load(resolved, device=device)
        _ENSEMBLE_CACHE[key] = cached
    return cached

DEFAULT_CAPABILITY_SETTINGS = {
    "strategy": "capability_tour",
    "version": 1,
    "model_path": None,
    "device": "cpu",
    "omega": list(DEFAULT_OMEGA),  # [w_eff(EC), w_smooth(S_smooth), w_safe(S_hinge10)]
    "grid_resolution": 2.0,
    "safety_margin": 1.0,
    "max_exact_waypoints": 8,
    "kappa": None,  # None 时使用检查点内嵌安全标定的 kappa
    "cost_kappa": 0.25,  # 代价悲观系数：mean + cost_kappa * std
    "collision_threshold": None,  # None 时使用检查点内嵌校准阈值
    "reach_threshold": None,  # None 时使用检查点内嵌可达阈值
    "min_clear_threshold": None,  # None 时使用检查点内嵌最小净空阈值（m）
    "reach_penalty_weight": 2.0,  # -log(p_reach_lower) 权重，累加等价最大化整条巡回可达率
    "collision_penalty_weight": 1.0,  # -log(1 - p_coll_upper) 软风险惩罚权重
    "score_scales": None,  # 可选 5 维正数评分尺度（推荐训练集均值，避免右偏指标主导 ω）
    "metric_weights": None,  # 可选 5 维非负权重 [PL, PT, EC, S_sm, S_hinge10]，设置时替代 3 维 omega（用于与既有 4 指标 J 对齐评测）
}


def resolve_capability_config(settings=None) -> dict:
    """校验并冻结能力模型决策配置。"""
    resolved = copy.deepcopy(DEFAULT_CAPABILITY_SETTINGS)
    if settings:
        resolved.update(copy.deepcopy(settings))
    if resolved.get("version", 1) != 1:
        raise ValueError("不支持的能力模型决策配置版本")
    strategy = resolved.get("strategy", "capability_tour")
    if strategy not in ("capability_tour", "capability_greedy"):
        raise ValueError(f"未知能力模型决策策略：{strategy}")
    resolved["omega"] = resolve_omega(resolved.get("omega")).tolist()
    for key in ("grid_resolution",):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val) or val <= 0:
            raise ValueError(f"{key} 必须为正有限数")
    for key in ("safety_margin", "cost_kappa", "reach_penalty_weight", "collision_penalty_weight"):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val) or val < 0:
            raise ValueError(f"{key} 必须为非负有限数")
    max_wp = resolved.get("max_exact_waypoints")
    if isinstance(max_wp, bool) or not isinstance(max_wp, int) or max_wp <= 0 or max_wp > 8:
        raise ValueError("max_exact_waypoints 必须为 1 到 8 之间的整数")
    score_scales = resolved.get("score_scales")
    if score_scales is not None:
        arr = np.asarray(score_scales, dtype=np.float64)
        if arr.shape != (len(COST_METRICS),) or not np.all(np.isfinite(arr)) or np.any(arr <= 0):
            raise ValueError("score_scales 必须为 5 个正有限数")
        resolved["score_scales"] = arr.tolist()
    metric_weights = resolved.get("metric_weights")
    if metric_weights is not None:
        mw = np.asarray(metric_weights, dtype=np.float64)
        if mw.shape != (len(COST_METRICS),) or not np.all(np.isfinite(mw)) or np.any(mw < 0) or mw.sum() <= 0:
            raise ValueError("metric_weights 必须为 5 个非负有限数且总和大于 0")
        resolved["metric_weights"] = (mw / mw.sum()).tolist()
    return resolved


def _canonical_state(pos: np.ndarray, ref_path: np.ndarray | None, target: np.ndarray,
                     current: np.ndarray) -> dict:
    """构造内点规范出发状态（沿参考路径首段朝向、典型巡航速度与推力）。"""
    if ref_path is not None and len(ref_path) >= 2:
        seg = np.asarray(ref_path[1], dtype=np.float64) - np.asarray(ref_path[0], dtype=np.float64)
        heading = float(math.atan2(seg[1], seg[0])) if float(np.hypot(seg[0], seg[1])) > 1e-9 else 0.0
    else:
        seg = target - pos
        heading = float(math.atan2(seg[1], seg[0])) if float(np.hypot(seg[0], seg[1])) > 1e-9 else 0.0
    speed = 2.5
    vr = np.array([speed * math.cos(heading), speed * math.sin(heading), 0.0], dtype=np.float64)
    vel = vr.copy()
    vel[:2] += current
    return {
        "position": pos.copy(),
        "velocity": vel,
        "velocity_r": vr,
        "heading": heading,
        "left_thrust": 800.0,
        "right_thrust": 800.0,
        "last_path_direction": heading,
        "current": current.copy(),
    }


def solve_second_order_tour_dp(
    num_nodes: int,
    first_edges: list[tuple[int, float]],
    trans_edges: dict[tuple[int, int, int], tuple[int, float]],
) -> tuple[int | None, list[int], tuple[int, float], dict[int, tuple[int, float]]]:
    """在二阶马尔可夫边权下，用 Held-Karp DP 求全部 N! 条闭合巡回的全局最优解。

    索引约定：
      - 剩余途径点局部索引为 0 .. num_nodes-1
      - START 与 GOAL 均用哨兵索引 num_nodes 表示：
        first_edges[j] 对应 START -> j 的 (violations, score)
        trans_edges[(prev, curr, nxt)] 对应由 prev 到达 curr 再前往 nxt 的 (violations, score)，
        其中 prev == num_nodes 表示来自 START，nxt == num_nodes 表示返回 GOAL。

    Returns:
        (best_first_local_idx, planned_local_indices_with_goal_sentinel, best_val, best_by_first)
    """
    m = int(num_nodes)
    if m == 0:
        return None, [0], (0, 0.0), {}
    sentinel = m

    # 按掩码内节点数分层存储：layers[cnt][(mask, prev, curr)] = (viol, score, first_idx, parent_key)
    layers: list[dict[tuple[int, int, int], tuple[int, float, int, tuple[int, int, int] | None]]] = [
        {} for _ in range(m + 1)
    ]
    for j in range(m):
        v0, s0 = first_edges[j]
        layers[1][(1 << j, sentinel, j)] = (int(v0), float(s0), j, None)

    for cnt in range(1, m):
        cur_layer = layers[cnt]
        nxt_layer = layers[cnt + 1]
        for key, (cur_v, cur_s, first_j, _) in cur_layer.items():
            mask, prev, curr = key
            for nxt in range(m):
                bit = 1 << nxt
                if mask & bit:
                    continue
                ev, es = trans_edges[(prev, curr, nxt)]
                nv = cur_v + int(ev)
                ns = cur_s + float(es)
                nkey = (mask | bit, curr, nxt)
                existing = nxt_layer.get(nkey)
                if (
                    existing is None
                    or nv < existing[0]
                    or (nv == existing[0] and (ns < existing[1] - 1e-12 or (abs(ns - existing[1]) <= 1e-12 and first_j < existing[2])))
                ):
                    nxt_layer[nkey] = (nv, ns, first_j, key)

    best_key = None
    best_val = None
    best_first = None
    best_by_first: dict[int, tuple[int, float]] = {}

    for key, (cur_v, cur_s, first_j, _) in layers[m].items():
        _, prev, curr = key
        ev, es = trans_edges[(prev, curr, sentinel)]
        tv = cur_v + int(ev)
        ts = cur_s + float(es)
        prev_best = best_by_first.get(first_j)
        if prev_best is None or tv < prev_best[0] or (tv == prev_best[0] and ts < prev_best[1] - 1e-12):
            best_by_first[first_j] = (tv, ts)
        if (
            best_val is None
            or tv < best_val[0]
            or (tv == best_val[0] and (ts < best_val[1] - 1e-12 or (abs(ts - best_val[1]) <= 1e-12 and first_j < best_first)))
        ):
            best_val = (tv, ts)
            best_key = key
            best_first = first_j

    # 回溯完整规划顺序
    seq: list[int] = []
    cursor = best_key
    layer_idx = m
    while cursor is not None:
        seq.append(cursor[2])
        cursor = layers[layer_idx][cursor][3]
        layer_idx -= 1
    seq.reverse()
    seq.append(sentinel)
    return best_first, seq, best_val, best_by_first


class CapabilityTourSelector:
    """仅在到点时调用的能力感知多目标决策器（支持精确巡回与贪心消融）。"""

    def __init__(self, config: dict, ensemble: CapabilityEnsemble | None = None):
        self.config = resolve_capability_config(config)
        self.strategy = self.config["strategy"]
        self.omega = resolve_omega(self.config["omega"])
        if ensemble is not None:
            self.ensemble = ensemble
        else:
            model_path = self.config.get("model_path")
            if not model_path:
                raise ValueError("CapabilityTourSelector 需要提供 model_path 或已加载的 ensemble")
            self.ensemble = _load_cached_ensemble(model_path, self.config["device"])

        cal = self.ensemble.safety_calibration
        self.kappa = float(cal.get("kappa", 1.0) if self.config["kappa"] is None else self.config["kappa"])
        self.cost_kappa = float(self.config["cost_kappa"])
        self.collision_threshold = float(
            cal.get("collision_threshold", 0.20)
            if self.config["collision_threshold"] is None
            else self.config["collision_threshold"]
        )
        self.reach_threshold = float(
            cal.get("reach_threshold", 0.50)
            if self.config["reach_threshold"] is None
            else self.config["reach_threshold"]
        )
        self.min_clear_threshold = float(
            cal.get("min_clear_threshold", 0.50)
            if self.config["min_clear_threshold"] is None
            else self.config["min_clear_threshold"]
        )
        self.reach_penalty_weight = float(self.config["reach_penalty_weight"])
        self.collision_penalty_weight = float(self.config["collision_penalty_weight"])
        raw_score_scales = self.config.get("score_scales")
        if raw_score_scales is None:
            raw_score_scales = self.ensemble.metadata.get("cost_means")
        if raw_score_scales is not None:
            self.score_scales = np.maximum(
                np.asarray(raw_score_scales, dtype=np.float64).reshape(len(COST_METRICS)), 1e-6
            )
        else:
            self.score_scales = np.asarray(self.ensemble.cost_scales, dtype=np.float64)
        raw_mw = self.config.get("metric_weights")
        self.metric_weights = None if raw_mw is None else np.asarray(raw_mw, dtype=np.float64)
        self.feature_version = int(getattr(self.ensemble, "feature_version", 1))
        self.use_astar = False if self.feature_version == 2 else bool(self.ensemble.metadata.get("use_astar", True))
        self.reset()

    def reset(self):
        self.trace = []
        self._planner = None
        self._obs_sig = None
        self._geom_cache: dict[tuple[tuple[float, float], tuple[float, float]], tuple[np.ndarray | None, np.ndarray]] = {}
        self._pending = None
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
        event = self.trace[index]
        event["actual_costs"] = actual
        chosen = event["chosen_index"]
        if chosen >= 0:
            event["actual_target_reached"] = bool(np.asarray(context["visited"])[chosen])
        else:
            event["actual_target_reached"] = bool(context.get("success", False))
        self._pending = None

    def finish(self, context: dict):
        """回合结束或截断时补齐末段真实代价增量。"""
        self._close_previous(context)

    def summary(self) -> dict:
        return {"strategy": self.strategy, "omega": self.omega.tolist(), **self._counts}

    def _pair_geom(
        self,
        a: np.ndarray,
        b: np.ndarray,
        obstacles,
        map_size,
        boat_radius: float,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        ka = (round(float(a[0]), 4), round(float(a[1]), 4))
        kb = (round(float(b[0]), 4), round(float(b[1]), 4))
        key = (ka, kb)
        cached = self._geom_cache.get(key)
        if cached is not None:
            return cached
        if self.feature_version == 2:
            grid = build_static_corridor_grid_v2(a, b, obstacles, map_size, boat_radius)
            self._geom_cache[key] = (None, grid)
            return None, grid
        if not self.use_astar:
            grid = build_corridor_grid(a, b, obstacles, map_size, boat_radius, None, use_astar=False)
            self._geom_cache[key] = (None, grid)
            return None, grid
        # 静态障碍图无向对称：若已算过 b->a 参考路径则直接反转复用，A* 搜索量减半
        rev = self._geom_cache.get((kb, ka))
        if rev is not None:
            rev_rp = rev[0]
            ref_path = None if rev_rp is None else rev_rp[::-1].copy()
        else:
            ref_path = self._planner.path(a, b)
        grid = build_corridor_grid(a, b, obstacles, map_size, boat_radius, ref_path, use_astar=True)
        self._geom_cache[key] = (ref_path, grid)
        return ref_path, grid

    def _score_predictions(self, pred: dict[str, np.ndarray], ref_feasible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """将批量能力模型输出映射为 (violations, additive_score)。"""
        if self.metric_weights is not None:
            # 可选 5 维完整权重（例如 [0.25, 0.25, 0.25, 0.25, 0.0] 用于与既有 4 指标 J 零样本对齐评测）
            scales = self.score_scales[None, :]
            c_pess = (pred["cost_mean"] + self.cost_kappa * pred["cost_std"]) / scales
            pref_score = c_pess @ self.metric_weights
        else:
            # 3 维非共线主轴悲观线性归一化代价：EC, S_smooth, S_hinge10（保持跨航段严格可加性）
            idx = list(OMEGA_INDICES)
            scales = self.score_scales[idx][None, :]
            c_pess = (pred["cost_mean"][:, idx] + self.cost_kappa * pred["cost_std"][:, idx]) / scales
            pref_score = c_pess @ self.omega

        p_reach = np.clip(pred["p_reach_lower"], 1e-3, 1.0)
        p_safe = np.clip(1.0 - pred["p_coll_upper"], 1e-3, 1.0)
        risk_score = (
            self.reach_penalty_weight * (-np.log(p_reach))
            + self.collision_penalty_weight * (-np.log(p_safe))
        )
        total_score = (pref_score + risk_score).astype(np.float64)

        viol = (
            (ref_feasible < 0.5).astype(np.int32)
            + (pred["p_coll_upper"] > self.collision_threshold).astype(np.int32)
            + (pred["p_reach_lower"] < self.reach_threshold).astype(np.int32)
            + (pred["min_clear_lower"] < self.min_clear_threshold).astype(np.int32)
        )
        return viol, total_score

    def __call__(self, context: dict) -> int:
        started = perf_counter()
        remaining = sorted(int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0))
        if self.strategy == "capability_tour" and len(remaining) > self.config["max_exact_waypoints"]:
            raise ValueError("能力模型精确巡回的剩余途径点超过上限")
        self._close_previous(context)

        obstacles = context["obstacles"]
        obs_sig = obstacles_signature(obstacles)
        if obs_sig != self._obs_sig:
            self._geom_cache.clear()
            self._planner = None
            self._obs_sig = obs_sig

        if self.use_astar and self._planner is None:
            self._planner = ReferencePlanner(
                context, self.config["grid_resolution"], self.config["safety_margin"]
            )
        map_size = np.asarray(context["map_size"], dtype=np.float64)
        boat_r = float(context["boat_radius"])
        current = np.asarray(context["current"], dtype=np.float64).reshape(2)
        pos0 = np.asarray(context["position"], dtype=np.float64).reshape(2)
        points = np.asarray(context["waypoints"], dtype=np.float64).reshape(-1, 2)
        goal_pos = np.asarray(context["goal"], dtype=np.float64).reshape(2)

        m = len(remaining)
        flow_history = context.get("flow_history")
        step_flow_grids: dict[tuple[tuple[float, float], tuple[float, float]], np.ndarray] = {}

        def _grid_for(a: np.ndarray, b: np.ndarray, is_ego: bool = False) -> tuple[np.ndarray | None, np.ndarray]:
            rp, gr = self._pair_geom(a, b, obstacles, map_size, boat_r)
            if self.feature_version != 2:
                return rp, gr
            key = ((round(float(a[0]), 4), round(float(a[1]), 4)), (round(float(b[0]), 4), round(float(b[1]), 4)), bool(is_ego))
            g6 = step_flow_grids.get(key)
            if g6 is None:
                g6 = attach_flow_memory_channels(gr, a, b, current, flow_history=flow_history, is_ego_start=is_ego)
                step_flow_grids[key] = g6
            return None, g6

        def _vec_for(st: dict, tgt: np.ndarray, rp: np.ndarray | None, is_ego: bool = False) -> np.ndarray:
            if self.feature_version == 2:
                return extract_leg_vector_v2(st, tgt, obstacles, map_size, boat_r, flow_history=flow_history, is_ego_start=is_ego)
            return extract_leg_vector(st, tgt, obstacles, map_size, boat_r, rp, use_astar=self.use_astar)

        if m == 0:
            ref_path, grid = _grid_for(pos0, goal_pos, is_ego=True)
            vec = _vec_for(context, goal_pos, ref_path, is_ego=True)
            pred = self.ensemble.predict(vec[None, :], grid[None, :], kappa=self.kappa)
            viol, score = self._score_predictions(pred, np.array([1.0 if (not self.use_astar or ref_path is not None) else 0.0]))
            elapsed = perf_counter() - started
            event = {
                "chosen_index": -1,
                "candidate_costs": [
                    {
                        "index": -1,
                        "feasible": bool(viol[0] == 0),
                        "costs": pred["cost_mean"][0].tolist(),
                        "p_coll_upper": float(pred["p_coll_upper"][0]),
                        "p_reach_lower": float(pred["p_reach_lower"][0]),
                        "min_clear_lower": float(pred["min_clear_lower"][0]),
                        "score": float(score[0]),
                    }
                ],
                "planned_sequence": [-1],
                "planning_seconds": elapsed,
                "fallback_reason": None,
                "costs": pred["cost_mean"][0].tolist(),
                "score": float(score[0]),
                "tour_score": float(score[0]),
                "tour_violations": int(viol[0]),
                "infeasible_candidates": int(viol[0] > 0),
                "infeasible_tours": 0,
                "step_count": int(context["step_count"]),
                "position": pos0.tolist(),
                "current": current.tolist(),
                "forced_goal": True,
            }
            self.trace.append(event)
            self._pending = (len(self.trace) - 1, [float(context["metrics"][k]) for k in BASE_ENV_METRICS])
            self._counts["decision_count"] += 1
            self._counts["planning_seconds"] += elapsed
            self._counts["infeasible_candidates"] += int(viol[0] > 0)
            return -1

        rem_pts = [points[i] for i in remaining]

        # ---- Pass 1: 批量评估首段 (START -> j) 与规范内段 (i -> j) 以获取到达状态 ----
        p1_vecs, p1_grids, p1_feas = [], [], []
        # 索引 0..m-1 为首段 (START -> j)
        for j in range(m):
            rp, gr = _grid_for(pos0, rem_pts[j], is_ego=True)
            p1_vecs.append(_vec_for(context, rem_pts[j], rp, is_ego=True))
            p1_grids.append(gr)
            p1_feas.append(1.0 if (not self.use_astar or rp is not None) else 0.0)

        pair_indices: list[tuple[int, int]] = []
        if self.strategy == "capability_tour" and m >= 2:
            for i in range(m):
                for j in range(m):
                    if i == j:
                        continue
                    rp, gr = _grid_for(rem_pts[i], rem_pts[j])
                    st_i = _canonical_state(rem_pts[i], rp, rem_pts[j], current)
                    p1_vecs.append(_vec_for(st_i, rem_pts[j], rp))
                    p1_grids.append(gr)
                    p1_feas.append(1.0 if (not self.use_astar or rp is not None) else 0.0)
                    pair_indices.append((i, j))

        p1_pred = self.ensemble.predict(
            np.stack(p1_vecs, axis=0), np.stack(p1_grids, axis=0), kappa=self.kappa
        )
        p1_viol, p1_score = self._score_predictions(p1_pred, np.asarray(p1_feas, dtype=np.float32))

        first_edges = [(int(p1_viol[j]), float(p1_score[j])) for j in range(m)]
        candidates = [
            {
                "index": remaining[j],
                "feasible": bool(p1_viol[j] == 0),
                "violations": int(p1_viol[j]),
                "costs": p1_pred["cost_mean"][j].tolist(),
                "p_coll_upper": float(p1_pred["p_coll_upper"][j]),
                "p_reach_lower": float(p1_pred["p_reach_lower"][j]),
                "min_clear_lower": float(p1_pred["min_clear_lower"][j]),
                "score": float(p1_score[j]),
            }
            for j in range(m)
        ]
        bad_candidates = sum(not c["feasible"] for c in candidates)

        fallback = None
        infeasible_tours = 0
        tour_score = None
        tour_viol = 0

        if self.strategy == "capability_greedy" or m == 1:
            best_j = min(range(m), key=lambda j: (first_edges[j][0], first_edges[j][1], remaining[j]))
            chosen = remaining[best_j]
            planned = [chosen] if m > 1 else [chosen, -1]
            tour_viol, tour_score = first_edges[best_j]
            if tour_viol > 0:
                fallback = "min_risk_candidate"
        else:
            # 还原各到达状态：来自 START (prev=m) 与来自内点 i (prev=i)
            sentinel = m
            arrival_states: dict[tuple[int, int], dict] = {}
            for j in range(m):
                arrival_states[(sentinel, j)] = decode_terminal_state(
                    pos0, rem_pts[j], p1_pred["term_mean"][j], current
                )
            for offset, (i, j) in enumerate(pair_indices, start=m):
                arrival_states[(i, j)] = decode_terminal_state(
                    rem_pts[i], rem_pts[j], p1_pred["term_mean"][offset], current
                )

            # ---- Pass 2: 批量评估全部二阶转弯感知转移边 (prev -> curr -> nxt) ----
            p2_keys: list[tuple[int, int, int]] = []
            p2_vecs, p2_grids, p2_feas = [], [], []
            for (prev, curr), st_curr in arrival_states.items():
                pos_c = rem_pts[curr]
                # 转移到其他途径点 nxt
                for nxt in range(m):
                    if nxt == curr or nxt == prev:
                        continue
                    rp, gr = _grid_for(pos_c, rem_pts[nxt])
                    p2_vecs.append(_vec_for(st_curr, rem_pts[nxt], rp))
                    p2_grids.append(gr)
                    p2_feas.append(1.0 if (not self.use_astar or rp is not None) else 0.0)
                    p2_keys.append((prev, curr, nxt))
                # 转移到最终终点 GOAL (sentinel)
                rp_g, gr_g = _grid_for(pos_c, goal_pos)
                p2_vecs.append(_vec_for(st_curr, goal_pos, rp_g))
                p2_grids.append(gr_g)
                p2_feas.append(1.0 if (not self.use_astar or rp_g is not None) else 0.0)
                p2_keys.append((prev, curr, sentinel))

            p2_pred = self.ensemble.predict(
                np.stack(p2_vecs, axis=0), np.stack(p2_grids, axis=0), kappa=self.kappa
            )
            p2_viol, p2_score = self._score_predictions(p2_pred, np.asarray(p2_feas, dtype=np.float32))
            trans_edges = {
                key: (int(p2_viol[idx]), float(p2_score[idx])) for idx, key in enumerate(p2_keys)
            }

            best_j, seq_local, (tour_viol, tour_score), best_by_first = solve_second_order_tour_dp(
                m, first_edges, trans_edges
            )
            chosen = remaining[best_j]
            planned = [(-1 if idx == sentinel else remaining[idx]) for idx in seq_local]
            for j, cand in enumerate(candidates):
                bf = best_by_first.get(j)
                cand["best_tour_violations"] = None if bf is None else int(bf[0])
                cand["best_tour_score"] = None if bf is None else float(bf[1])
            if tour_viol > 0:
                fallback = "min_risk_tour"
                infeasible_tours = 1

        chosen_local = remaining.index(chosen)
        elapsed = perf_counter() - started
        event = {
            "chosen_index": int(chosen),
            "candidate_costs": candidates,
            "planned_sequence": planned,
            "planning_seconds": elapsed,
            "fallback_reason": fallback,
            "costs": candidates[chosen_local]["costs"],
            "score": candidates[chosen_local]["score"],
            "tour_score": float(tour_score),
            "tour_violations": int(tour_viol),
            "infeasible_candidates": int(bad_candidates),
            "infeasible_tours": int(infeasible_tours),
            "step_count": int(context["step_count"]),
            "position": pos0.tolist(),
            "current": current.tolist(),
            "forced_goal": False,
        }
        self.trace.append(event)
        self._pending = (len(self.trace) - 1, [float(context["metrics"][k]) for k in BASE_ENV_METRICS])
        self._counts["decision_count"] += 1
        self._counts["planning_seconds"] += elapsed
        self._counts["infeasible_candidates"] += int(bad_candidates)
        self._counts["infeasible_tours"] += int(infeasible_tours)
        self._counts["fallback_count"] += int(fallback is not None)
        return int(chosen)
