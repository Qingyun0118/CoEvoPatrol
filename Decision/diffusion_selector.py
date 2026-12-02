"""基于阶段 B 条件隐空间扩散模型的分布式多目标巡回决策器。

与阶段 A 的 CapabilityTourSelector 保持完全一致的外部接口、信息边界、三维偏好 ω、
训练集均值尺度与二阶 Held-Karp 精确巡回框架，唯一区别是航段能力预测由“确定性点估计”
替换为“K 条 DDIM 采样轨迹 + 精确几何解析代价与低分位尾部净空 + 中位模态到达状态”。
"""

from __future__ import annotations

import copy
from numbers import Number
from time import perf_counter

import numpy as np

from Decision.capability.features import (
    COST_METRICS,
    DEFAULT_OMEGA,
    OMEGA_INDICES,
    build_corridor_grid,
    decode_terminal_state,
    extract_leg_vector,
    resolve_omega,
)
from Decision.capability_selector import (
    BASE_ENV_METRICS,
    _canonical_state,
    solve_second_order_tour_dp,
)
from Decision.geometry import ReferencePlanner, obstacles_signature

from .diffusion.diffusion_model import LatentTrajectoryModel

_DIFFUSION_CACHE: dict[tuple[str, str], LatentTrajectoryModel] = {}

DEFAULT_DIFFUSION_SETTINGS = {
    "strategy": "diffusion_tour",
    "version": 1,
    "model_path": None,
    "device": "cpu",
    "omega": list(DEFAULT_OMEGA),
    "num_samples": 8,  # 每条候选航段采样轨迹数 K
    "ddim_steps": 10,  # DDIM 去噪步数
    "sample_seed": 0,  # 固定采样种子，保证确定性可复现评估
    "grid_resolution": 2.0,
    "safety_margin": 1.0,
    "max_exact_waypoints": 8,
    "cost_kappa": 0.25,  # 分布悲观系数：mean_k(c) + cost_kappa * std_k(c)
    "clear_quantile": None,  # None 时读取检查点内嵌低分位比例（默认 0.15）
    "collision_threshold": None,
    "reach_threshold": None,
    "min_clear_threshold": None,
    "reach_penalty_weight": 2.0,
    "collision_penalty_weight": 1.0,
    "score_scales": None,
}


def _load_cached_diffusion(model_path: str, device: str) -> LatentTrajectoryModel:
    from runtime import project_path

    resolved = str(project_path(model_path).resolve())
    key = (resolved, str(device))
    cached = _DIFFUSION_CACHE.get(key)
    if cached is None:
        cached = LatentTrajectoryModel.load(resolved, device=device)
        _DIFFUSION_CACHE[key] = cached
    return cached


def resolve_diffusion_config(settings=None) -> dict:
    """校验并冻结阶段 B 扩散决策配置。"""
    resolved = copy.deepcopy(DEFAULT_DIFFUSION_SETTINGS)
    if settings:
        resolved.update(copy.deepcopy(settings))
    if resolved.get("version", 1) != 1:
        raise ValueError("不支持的扩散决策配置版本")
    strategy = resolved.get("strategy", "diffusion_tour")
    if strategy not in ("diffusion_tour", "diffusion_greedy"):
        raise ValueError(f"未知扩散决策策略：{strategy}")
    resolved["omega"] = resolve_omega(resolved.get("omega")).tolist()
    for key in ("num_samples", "ddim_steps", "max_exact_waypoints"):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{key} 必须为正整数")
    if resolved["max_exact_waypoints"] > 8:
        raise ValueError("max_exact_waypoints 不得超过 8")
    for key in ("grid_resolution",):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val) or val <= 0:
            raise ValueError(f"{key} 必须为正有限数")
    for key in ("safety_margin", "cost_kappa", "reach_penalty_weight", "collision_penalty_weight"):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val) or val < 0:
            raise ValueError(f"{key} 必须为非负有限数")
    score_scales = resolved.get("score_scales")
    if score_scales is not None:
        arr = np.asarray(score_scales, dtype=np.float64)
        if arr.shape != (len(COST_METRICS),) or not np.all(np.isfinite(arr)) or np.any(arr <= 0):
            raise ValueError("score_scales 必须为 5 个正有限数")
        resolved["score_scales"] = arr.tolist()
    return resolved


class DiffusionTourSelector:
    """阶段 B 分布式轨迹能力感知巡回决策器。"""

    def __init__(self, config: dict, model: LatentTrajectoryModel | None = None):
        self.config = resolve_diffusion_config(config)
        self.strategy = self.config["strategy"]
        self.omega = resolve_omega(self.config["omega"])
        if model is not None:
            self.model = model
        else:
            model_path = self.config.get("model_path")
            if not model_path:
                raise ValueError("DiffusionTourSelector 需要提供 model_path 或已加载的 model")
            self.model = _load_cached_diffusion(model_path, self.config["device"])

        cal = self.model.safety_calibration
        self.num_samples = int(self.config["num_samples"])
        self.ddim_steps = int(self.config["ddim_steps"])
        self.sample_seed = int(self.config["sample_seed"])
        self.cost_kappa = float(self.config["cost_kappa"])
        self.clear_quantile = float(
            cal.get("clear_quantile", 0.15) if self.config["clear_quantile"] is None else self.config["clear_quantile"]
        )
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
            cal.get("min_clear_threshold", 0.0)
            if self.config["min_clear_threshold"] is None
            else self.config["min_clear_threshold"]
        )
        self.reach_penalty_weight = float(self.config["reach_penalty_weight"])
        self.collision_penalty_weight = float(self.config["collision_penalty_weight"])

        raw_scales = self.config.get("score_scales")
        if raw_scales is None:
            raw_scales = self.model.metadata.get("cost_means")
        if raw_scales is None:
            raw_scales = [148.31, 74.58, 81320.18, 9.08, 312.97]
        self.score_scales = np.maximum(
            np.asarray(raw_scales, dtype=np.float64).reshape(len(COST_METRICS)), 1e-6
        )
        self.use_astar = bool(self.model.metadata.get("use_astar", True))
        self.traj_velocity_frame = str(self.model.metadata.get("traj_velocity_frame", "ground"))
        self.reset()

    def reset(self):
        self.trace = []
        self._planner = None
        self._obs_sig = None
        self._geom_cache = {}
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
        return {
            "strategy": self.strategy,
            "omega": self.omega.tolist(),
            "num_samples": self.num_samples,
            "ddim_steps": self.ddim_steps,
            **self._counts,
        }

    def _pair_geom(self, a: np.ndarray, b: np.ndarray, obstacles, map_size, boat_radius: float):
        key = ((round(float(a[0]), 4), round(float(a[1]), 4)), (round(float(b[0]), 4), round(float(b[1]), 4)))
        cached = self._geom_cache.get(key)
        if cached is not None:
            return cached
        if not self.use_astar:
            grid = build_corridor_grid(a, b, obstacles, map_size, boat_radius, None, use_astar=False)
            self._geom_cache[key] = (None, grid)
            return None, grid
        ref_path = self._planner.path(a, b)
        grid = build_corridor_grid(a, b, obstacles, map_size, boat_radius, ref_path, use_astar=True)
        self._geom_cache[key] = (ref_path, grid)
        return ref_path, grid

    def _score_predictions(self, pred: dict[str, np.ndarray], ref_feasible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = list(OMEGA_INDICES)
        scales = self.score_scales[idx][None, :]
        c_pess = (pred["cost_mean"][:, idx] + self.cost_kappa * pred["cost_std"][:, idx]) / scales
        pref_score = c_pess @ self.omega

        p_reach = np.clip(pred["p_reach_lower"], 1e-3, 1.0)
        p_safe = np.clip(1.0 - pred["p_coll_score"], 1e-3, 1.0)
        risk_score = (
            self.reach_penalty_weight * (-np.log(p_reach))
            + self.collision_penalty_weight * (-np.log(p_safe))
        )
        total_score = (pref_score + risk_score).astype(np.float64)

        viol = (
            (ref_feasible < 0.5).astype(np.int32)
            + (pred["p_coll_score"] > self.collision_threshold).astype(np.int32)
            + (pred["p_reach_lower"] < self.reach_threshold).astype(np.int32)
            + (pred["min_clear_q"] < self.min_clear_threshold).astype(np.int32)
        )
        return viol, total_score

    def __call__(self, context: dict) -> int:
        started = perf_counter()
        remaining = sorted(int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0))
        if self.strategy == "diffusion_tour" and len(remaining) > self.config["max_exact_waypoints"]:
            raise ValueError("扩散精确巡回的剩余途径点超过上限")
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
        call_seed = self.sample_seed + self._counts["decision_count"] * 31

        if m == 0:
            rp, gr = self._pair_geom(pos0, goal_pos, obstacles, map_size, boat_r)
            vec = extract_leg_vector(context, goal_pos, obstacles, map_size, boat_r, rp, use_astar=self.use_astar)
            pred = self.model.predict_and_evaluate(
                vec[None, :],
                gr[None, :],
                pos0[None, :],
                goal_pos[None, :],
                obstacles,
                boat_r,
                num_samples=self.num_samples,
                ddim_steps=self.ddim_steps,
                seed=call_seed,
                clear_quantile=self.clear_quantile,
            )
            viol, score = self._score_predictions(pred, np.array([1.0 if (not self.use_astar or rp is not None) else 0.0]))
            elapsed = perf_counter() - started
            event = {
                "chosen_index": -1,
                "candidate_costs": [
                    {
                        "index": -1,
                        "feasible": bool(viol[0] == 0),
                        "costs": pred["cost_mean"][0].tolist(),
                        "p_coll_score": float(pred["p_coll_score"][0]),
                        "p_coll_hard": float(pred["p_coll_hard"][0]),
                        "p_reach_lower": float(pred["p_reach_lower"][0]),
                        "min_clear_q": float(pred["min_clear_q"][0]),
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

        # ---- Pass 1: 批量扩散采样首段 (START -> j) 与规范内段 (i -> j) ----
        p1_vecs, p1_grids, p1_starts, p1_targets, p1_feas = [], [], [], [], []
        for j in range(m):
            rp, gr = self._pair_geom(pos0, rem_pts[j], obstacles, map_size, boat_r)
            p1_vecs.append(extract_leg_vector(context, rem_pts[j], obstacles, map_size, boat_r, rp, use_astar=self.use_astar))
            p1_grids.append(gr)
            p1_starts.append(pos0)
            p1_targets.append(rem_pts[j])
            p1_feas.append(1.0 if (not self.use_astar or rp is not None) else 0.0)

        pair_indices: list[tuple[int, int]] = []
        if self.strategy == "diffusion_tour" and m >= 2:
            for i in range(m):
                for j in range(m):
                    if i == j:
                        continue
                    rp, gr = self._pair_geom(rem_pts[i], rem_pts[j], obstacles, map_size, boat_r)
                    st_i = _canonical_state(rem_pts[i], rp, rem_pts[j], current)
                    p1_vecs.append(extract_leg_vector(st_i, rem_pts[j], obstacles, map_size, boat_r, rp, use_astar=self.use_astar))
                    p1_grids.append(gr)
                    p1_starts.append(rem_pts[i])
                    p1_targets.append(rem_pts[j])
                    p1_feas.append(1.0 if (not self.use_astar or rp is not None) else 0.0)
                    pair_indices.append((i, j))

        p1_pred = self.model.predict_and_evaluate(
            np.stack(p1_vecs, axis=0),
            np.stack(p1_grids, axis=0),
            np.stack(p1_starts, axis=0),
            np.stack(p1_targets, axis=0),
            obstacles,
            boat_r,
            num_samples=self.num_samples,
            ddim_steps=self.ddim_steps,
            seed=call_seed,
            clear_quantile=self.clear_quantile,
        )
        p1_viol, p1_score = self._score_predictions(p1_pred, np.asarray(p1_feas, dtype=np.float32))

        first_edges = [(int(p1_viol[j]), float(p1_score[j])) for j in range(m)]
        candidates = [
            {
                "index": remaining[j],
                "feasible": bool(p1_viol[j] == 0),
                "violations": int(p1_viol[j]),
                "costs": p1_pred["cost_mean"][j].tolist(),
                "p_coll_score": float(p1_pred["p_coll_score"][j]),
                "p_coll_hard": float(p1_pred["p_coll_hard"][j]),
                "p_reach_lower": float(p1_pred["p_reach_lower"][j]),
                "min_clear_q": float(p1_pred["min_clear_q"][j]),
                "score": float(p1_score[j]),
            }
            for j in range(m)
        ]
        bad_candidates = sum(not c["feasible"] for c in candidates)

        fallback = None
        infeasible_tours = 0
        tour_score = None
        tour_viol = 0

        if self.strategy == "diffusion_greedy" or m == 1:
            best_j = min(range(m), key=lambda j: (first_edges[j][0], first_edges[j][1], remaining[j]))
            chosen = remaining[best_j]
            planned = [chosen] if m > 1 else [chosen, -1]
            tour_viol, tour_score = first_edges[best_j]
            if tour_viol > 0:
                fallback = "min_risk_candidate"
        else:
            sentinel = m
            arrival_states: dict[tuple[int, int], dict] = {}
            for j in range(m):
                arrival_states[(sentinel, j)] = decode_terminal_state(
                    pos0, rem_pts[j], p1_pred["term_medoid"][j], current,
                    velocity_frame=self.traj_velocity_frame,
                )
            for offset, (i, j) in enumerate(pair_indices, start=m):
                arrival_states[(i, j)] = decode_terminal_state(
                    rem_pts[i], rem_pts[j], p1_pred["term_medoid"][offset], current,
                    velocity_frame=self.traj_velocity_frame,
                )

            # ---- Pass 2: 批量扩散采样全部二阶转弯感知转移边 ----
            p2_keys: list[tuple[int, int, int]] = []
            p2_vecs, p2_grids, p2_starts, p2_targets, p2_feas = [], [], [], [], []
            for (prev, curr), st_curr in arrival_states.items():
                pos_c = rem_pts[curr]
                for nxt in range(m):
                    if nxt == curr or nxt == prev:
                        continue
                    rp, gr = self._pair_geom(pos_c, rem_pts[nxt], obstacles, map_size, boat_r)
                    p2_vecs.append(extract_leg_vector(st_curr, rem_pts[nxt], obstacles, map_size, boat_r, rp, use_astar=self.use_astar))
                    p2_grids.append(gr)
                    p2_starts.append(pos_c)
                    p2_targets.append(rem_pts[nxt])
                    p2_feas.append(1.0 if (not self.use_astar or rp is not None) else 0.0)
                    p2_keys.append((prev, curr, nxt))
                rp_g, gr_g = self._pair_geom(pos_c, goal_pos, obstacles, map_size, boat_r)
                p2_vecs.append(extract_leg_vector(st_curr, goal_pos, obstacles, map_size, boat_r, rp_g, use_astar=self.use_astar))
                p2_grids.append(gr_g)
                p2_starts.append(pos_c)
                p2_targets.append(goal_pos)
                p2_feas.append(1.0 if (not self.use_astar or rp_g is not None) else 0.0)
                p2_keys.append((prev, curr, sentinel))

            p2_pred = self.model.predict_and_evaluate(
                np.stack(p2_vecs, axis=0),
                np.stack(p2_grids, axis=0),
                np.stack(p2_starts, axis=0),
                np.stack(p2_targets, axis=0),
                obstacles,
                boat_r,
                num_samples=self.num_samples,
                ddim_steps=self.ddim_steps,
                seed=call_seed + 17,
                clear_quantile=self.clear_quantile,
            )
            p2_viol, p2_score = self._score_predictions(p2_pred, np.asarray(p2_feas, dtype=np.float32))
            trans_edges = {key: (int(p2_viol[idx]), float(p2_score[idx])) for idx, key in enumerate(p2_keys)}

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
