"""基于阶段 C 边偏置图注意力指针网络的大尺度多目标巡回决策器。

核心特性：
1. 突破阶段 A/B/D 精确二阶 Held-Karp DP 的 N <= 8 指数复杂度限制，支持 N = 8..25 大规模巡航点；
2. 提供两种决策模式：
   - pointer_greedy：仅执行 Pass 1 一阶能力图构建 + 指针网络 π_H 单次前向直推（O(m^2) 极速推理）；
   - pointer_tour：指针网络 π_H 先验引导的二阶受限束搜索 + 精确后缀 DP + 二阶 2-opt/Or-opt 混合规划；
3. 与 CapabilityTourSelector 保持完全一致的外部接口、信息边界、三维偏好 ω 与评估 trace 格式。
"""

from __future__ import annotations

import copy
from numbers import Number
from time import perf_counter

import numpy as np

from Decision.capability.features import (
    COST_METRICS,
    DEFAULT_OMEGA,
    attach_flow_memory_channels,
    build_corridor_grid,
    build_static_corridor_grid_v2,
    extract_leg_vector,
    extract_leg_vector_v2,
    resolve_omega,
)
from Decision.capability.model import CapabilityEnsemble
from Decision.capability_selector import BASE_ENV_METRICS, _load_cached_ensemble
from Decision.geometry import ReferencePlanner, obstacles_signature
from Decision.pointer.graph import (
    build_capability_graph,
    pointer_guided_search_on_graph,
)
from Decision.pointer.model import CapabilityPointerNet

_POINTER_CACHE: dict[tuple[str, str], CapabilityPointerNet] = {}


def _load_cached_pointer(model_path: str, device: str) -> CapabilityPointerNet:
    """按 (绝对路径, 设备) 缓存只读指针网络，避免逐回合重复加载。"""
    from runtime import project_path

    resolved = str(project_path(model_path).resolve())
    key = (resolved, str(device))
    cached = _POINTER_CACHE.get(key)
    if cached is None:
        cached = CapabilityPointerNet.load(resolved, device=device)
        _POINTER_CACHE[key] = cached
    return cached


DEFAULT_POINTER_SETTINGS = {
    "strategy": "pointer_tour",
    "version": 1,
    "model_path": None,  # 底层能力集成模型 capability_ensemble.pt 路径
    "pointer_model_path": None,  # 上层指针网络 pointer_policy.pt 路径
    "device": "cpu",
    "omega": list(DEFAULT_OMEGA),
    "grid_resolution": 2.0,
    "safety_margin": 1.0,
    "max_waypoints": 25,
    "exact_dp_threshold": 6,  # 剩余未访问点 <= 该阈值时无缝切换精确二阶 DP（可设为 0 测试纯束搜索）
    "beam_width": 12,
    "top_first_k": 4,
    "branch_k": 5,
    "suffix_dp_threshold": 5,
    "kappa": None,
    "cost_kappa": 0.25,
    "collision_threshold": None,
    "reach_threshold": None,
    "min_clear_threshold": None,
    "reach_penalty_weight": 2.0,
    "collision_penalty_weight": 1.0,
    "score_scales": None,
    "metric_weights": None,
}


def resolve_pointer_config(settings=None) -> dict:
    """校验并冻结阶段 C 指针网络决策配置。"""
    resolved = copy.deepcopy(DEFAULT_POINTER_SETTINGS)
    if settings:
        resolved.update(copy.deepcopy(settings))
    if resolved.get("version", 1) != 1:
        raise ValueError("不支持的指针决策配置版本")
    strategy = resolved.get("strategy", "pointer_tour")
    if strategy not in ("pointer_tour", "pointer_greedy"):
        raise ValueError(f"未知指针决策策略：{strategy}")
    resolved["omega"] = resolve_omega(resolved.get("omega")).tolist()

    for key in ("grid_resolution",):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val) or val <= 0:
            raise ValueError(f"{key} 必须为正有限数")
    for key in ("safety_margin", "cost_kappa", "reach_penalty_weight", "collision_penalty_weight"):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val) or val < 0:
            raise ValueError(f"{key} 必须为非负有限数")
    for key in ("max_waypoints", "beam_width", "top_first_k", "branch_k", "suffix_dp_threshold"):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{key} 必须为正整数")
    exact_th = resolved.get("exact_dp_threshold", 6)
    if isinstance(exact_th, bool) or not isinstance(exact_th, int) or exact_th < 0 or exact_th > 8:
        raise ValueError("exact_dp_threshold 必须为 0 到 8 之间的整数")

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


class PointerTourSelector:
    """阶段 C 注意力指针网络引导的多目标巡回决策器（支持 pointer_tour 与 pointer_greedy）。"""

    def __init__(
        self,
        config: dict,
        ensemble: CapabilityEnsemble | None = None,
        pointer_net: CapabilityPointerNet | None = None,
    ):
        self.config = resolve_pointer_config(config)
        self.strategy = self.config["strategy"]
        self.omega = resolve_omega(self.config["omega"])
        if ensemble is not None:
            self.ensemble = ensemble
        else:
            model_path = self.config.get("model_path")
            if not model_path:
                raise ValueError("PointerTourSelector 需要提供 model_path（能力集成模型）")
            self.ensemble = _load_cached_ensemble(model_path, self.config["device"])

        if pointer_net is not None:
            self.pointer_net = pointer_net
        else:
            ptr_path = self.config.get("pointer_model_path")
            if not ptr_path:
                raise ValueError("PointerTourSelector 需要提供 pointer_model_path（指针网络模型）")
            self.pointer_net = _load_cached_pointer(ptr_path, self.config["device"])

        cal = self.ensemble.safety_calibration
        self.kappa = float(cal.get("kappa", 1.0) if self.config["kappa"] is None else self.config["kappa"])
        self.cost_kappa = float(self.config["cost_kappa"])
        self.collision_threshold = float(
            cal.get("collision_threshold", 0.15)
            if self.config["collision_threshold"] is None
            else self.config["collision_threshold"]
        )
        self.reach_threshold = float(
            cal.get("reach_threshold", 0.45)
            if self.config["reach_threshold"] is None
            else self.config["reach_threshold"]
        )
        self.min_clear_threshold = float(
            cal.get("min_clear_threshold", -0.5)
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
        rev = self._geom_cache.get((kb, ka))
        if rev is not None:
            rev_rp = rev[0]
            ref_path = None if rev_rp is None else rev_rp[::-1].copy()
        else:
            ref_path = self._planner.path(a, b)
        grid = build_corridor_grid(a, b, obstacles, map_size, boat_radius, ref_path, use_astar=True)
        self._geom_cache[key] = (ref_path, grid)
        return ref_path, grid

    def __call__(self, context: dict) -> int:
        started = perf_counter()
        remaining = sorted(int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0))
        if len(remaining) > self.config["max_waypoints"]:
            raise ValueError("剩余未访问途径点数量超过 PointerTourSelector 容量上限")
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
        goal_pos = np.asarray(context["goal"], dtype=np.float64).reshape(2)

        m = len(remaining)
        if m == 0:
            ref_path, grid = self._pair_geom(pos0, goal_pos, obstacles, map_size, boat_r)
            if self.feature_version == 2:
                flow_hist = context.get("flow_history")
                grid = attach_flow_memory_channels(grid, pos0, goal_pos, current, flow_history=flow_hist)
                vec = extract_leg_vector_v2(context, goal_pos, obstacles, map_size, boat_r, flow_history=flow_hist)
            else:
                vec = extract_leg_vector(context, goal_pos, obstacles, map_size, boat_r, ref_path, use_astar=self.use_astar)
            pred = self.ensemble.predict(vec[None, :], grid[None, :], kappa=self.kappa)
            viol = int(
                (self.use_astar and ref_path is None)
                + (pred["p_coll_upper"][0] > self.collision_threshold)
                + (pred["p_reach_lower"][0] < self.reach_threshold)
                + (pred["min_clear_lower"][0] < self.min_clear_threshold)
            )
            c_norm = (pred["cost_mean"][0] + self.cost_kappa * pred["cost_std"][0]) / self.score_scales
            score = float(np.sum(c_norm[:3]) / 3.0)
            elapsed = perf_counter() - started
            event = {
                "chosen_index": -1,
                "candidate_costs": [
                    {
                        "index": -1,
                        "feasible": bool(viol == 0),
                        "costs": pred["cost_mean"][0].tolist(),
                        "p_coll_upper": float(pred["p_coll_upper"][0]),
                        "p_reach_lower": float(pred["p_reach_lower"][0]),
                        "min_clear_lower": float(pred["min_clear_lower"][0]),
                        "score": score,
                    }
                ],
                "planned_sequence": [-1],
                "planning_seconds": elapsed,
                "fallback_reason": None,
                "costs": pred["cost_mean"][0].tolist(),
                "score": score,
                "tour_score": score,
                "tour_violations": viol,
                "infeasible_candidates": int(viol > 0),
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
            self._counts["infeasible_candidates"] += int(viol > 0)
            return -1

        include_2nd = self.strategy == "pointer_tour"
        graph = build_capability_graph(
            context,
            self.ensemble,
            lambda a, b: self._pair_geom(a, b, obstacles, map_size, boat_r),
            omega=self.omega,
            score_scales=self.score_scales,
            metric_weights=self.metric_weights,
            kappa=self.kappa,
            cost_kappa=self.cost_kappa,
            collision_threshold=self.collision_threshold,
            reach_threshold=self.reach_threshold,
            min_clear_threshold=self.min_clear_threshold,
            reach_penalty_weight=self.reach_penalty_weight,
            collision_penalty_weight=self.collision_penalty_weight,
            include_second_order=include_2nd,
        )

        ptr_out = self.pointer_net.predict_graph(graph)
        log_probs = ptr_out["log_probs"]
        probs = ptr_out["probs"]
        q_delta = ptr_out["q_delta"]

        candidates = [
            {
                "index": remaining[j],
                "feasible": bool(graph.first_viol[j] == 0),
                "violations": int(graph.first_viol[j]),
                "costs": graph.first_costs[j].tolist(),
                "p_coll_upper": float(graph.first_p_coll[j]),
                "p_reach_lower": float(graph.first_p_reach[j]),
                "min_clear_lower": float(graph.first_min_clear[j]),
                "score": float(graph.first_score[j]),
                "pointer_prob": float(probs[j]),
                "pointer_q_delta": float(q_delta[j]),
            }
            for j in range(m)
        ]
        bad_candidates = sum(not c["feasible"] for c in candidates)
        fallback = None
        infeasible_tours = 0

        if self.strategy == "pointer_greedy" or m == 1:
            combined = log_probs - 0.5 * q_delta
            best_j = min(
                range(m),
                key=lambda j: (int(graph.first_viol[j]), -float(combined[j]), float(graph.first_score[j]), remaining[j]),
            )
            chosen = remaining[best_j]
            planned = [chosen] if m > 1 else [chosen, -1]
            tour_viol = int(graph.first_viol[best_j])
            tour_score = float(graph.first_score[best_j])
            if tour_viol > 0:
                fallback = "min_risk_candidate"
        else:
            best_j, seq_local, (tour_viol, tour_score), best_by_first = pointer_guided_search_on_graph(
                graph,
                log_probs,
                q_delta,
                exact_dp_threshold=int(self.config["exact_dp_threshold"]),
                beam_width=int(self.config["beam_width"]),
                top_first_k=int(self.config["top_first_k"]),
                branch_k=int(self.config["branch_k"]),
                suffix_dp_threshold=int(self.config["suffix_dp_threshold"]),
            )
            sentinel = m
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
