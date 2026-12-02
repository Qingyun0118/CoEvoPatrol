"""参考Hu等代价解耦结构的USV启发式；不复现滑翔机能耗或蜂群算法。"""

from __future__ import annotations

import copy
import itertools
import math
from time import perf_counter

import numpy as np

from .geometry import ReferencePlanner, obstacles_signature


METRICS = ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")
DEFAULT_SETTINGS = {"version": 1, "strategy": "nearest", "weights": [.25, .25, .25, .25],
                    "grid_resolution": 2.0, "safety_margin": 1.0,
                    "max_exact_waypoints": 8, "acceleration": .5, "thrust_rate": 1000.0}


def resolve_config(config=None):
    """校验直接API输入；标定参数必须完整，禁止用占位标称值悄悄部署。"""
    resolved = copy.deepcopy(DEFAULT_SETTINGS)
    resolved.update(copy.deepcopy(config or {}))
    strategy = resolved["strategy"]
    from .external import EXTERNAL_NEURAL_STRATEGIES, EXTERNAL_TRADITIONAL_STRATEGIES

    if strategy not in ("nearest", "distance_tour", "cost_greedy", "cost_tour",
                        "capability_greedy", "capability_tour",
                        "diffusion_greedy", "diffusion_tour",
                        "hybrid_cphi_tour", "hybrid_mc_tour",
                        "pointer_greedy", "pointer_tour",
                        *EXTERNAL_TRADITIONAL_STRATEGIES,
                        *EXTERNAL_NEURAL_STRATEGIES):
        raise ValueError("未知目标决策策略")
    if strategy in EXTERNAL_TRADITIONAL_STRATEGIES:
        from .external.traditional import resolve_traditional_config

        return resolve_traditional_config(config)
    if strategy in EXTERNAL_NEURAL_STRATEGIES:
        from .external.neural_selectors import resolve_external_neural_config

        return resolve_external_neural_config(config)
    if strategy == "nearest":
        return resolved
    if strategy == "distance_tour":
        from .distance import resolve_distance_config

        return resolve_distance_config(resolved)
    if strategy in ("capability_greedy", "capability_tour"):
        from .capability_selector import resolve_capability_config

        return resolve_capability_config(config)
    if strategy in ("diffusion_greedy", "diffusion_tour"):
        from .diffusion_selector import resolve_diffusion_config

        return resolve_diffusion_config(config)
    if strategy in ("hybrid_cphi_tour", "hybrid_mc_tour"):
        from .diffusion.hybrid import resolve_hybrid_config

        return resolve_hybrid_config(config)
    if strategy in ("pointer_greedy", "pointer_tour"):
        from .pointer_selector import resolve_pointer_config

        return resolve_pointer_config(config)
    if resolved.get("version") != 1:
        raise ValueError("不支持的启发式决策版本")
    weights = np.asarray(resolved["weights"], dtype=float)
    if (weights.shape != (4,) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError("四项权重须为有限非负值且总和为正")
    resolved["weights"] = (weights / weights.sum()).tolist()
    for key in ("grid_resolution", "acceleration", "thrust_rate"):
        value = float(resolved[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key}必须为正有限数")
        resolved[key] = value
    margin = float(resolved["safety_margin"])
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("safety_margin须为非负有限数")
    resolved["safety_margin"] = margin
    capacity = resolved["max_exact_waypoints"]
    if isinstance(capacity, bool) or not isinstance(capacity, int) or not 0 <= capacity <= 8:
        raise ValueError("完整次序规划首版容量必须为0–8的整数")
    calibration = resolved.get("calibration")
    if not isinstance(calibration, dict) or calibration.get("version") != 1:
        raise ValueError("启发式决策需要version=1的完整标定数据")
    for key in ("nominal_speed", "nominal_yaw_rate", "nominal_thrust"):
        value = float(calibration[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"标定{key}须为正有限数")
        calibration[key] = value
    for key in ("multipliers", "scales"):
        values = np.asarray(calibration[key], dtype=float)
        if values.shape != (4,) or not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError(f"标定{key}必须包含四个正有限值")
        calibration[key] = values.tolist()
    return resolved


def _angle(value):
    return (float(value) + math.pi) % (2 * math.pi) - math.pi


def _unavailable(reason, path=None):
    return {"feasible": False, "raw_costs": None, "costs": None, "score": None,
            "terminal_state": None, "reason": reason,
            "path": None if path is None else np.asarray(path).tolist()}


def _estimate_resolved(context, target, config, planner):
    path = planner.path(context["position"], target)
    if path is None:
        return _unavailable("geometry_unreachable")
    displacement = np.diff(path, axis=0)
    lengths = np.linalg.norm(displacement, axis=1)
    valid = lengths > 1e-10
    lengths, displacement = lengths[valid], displacement[valid]
    if not len(lengths):
        terminal = {key: copy.deepcopy(context[key]) for key in
                    ("position", "velocity", "velocity_r", "heading", "left_thrust",
                     "right_thrust", "last_path_direction")}
        terminal = {key: value.tolist() if isinstance(value, np.ndarray) else value
                    for key, value in terminal.items()}
        return {"feasible": True, "raw_costs": [0.] * 4, "costs": [0.] * 4,
                "score": 0., "terminal_state": terminal, "reason": None, "path": path.tolist()}
    directions = displacement / lengths[:, None]
    current = np.asarray(context["current"], dtype=float)
    if current.shape != (2,) or not np.all(np.isfinite(current)):
        raise ValueError("决策只接受当前位置的有限二维海流测量")
    calibration = config["calibration"]
    speed = calibration["nominal_speed"]
    yaw_rate = calibration["nominal_yaw_rate"]
    force = calibration["nominal_thrust"]
    parallel = directions @ current
    radicand = speed ** 2 - (float(current @ current) - parallel ** 2)
    if np.any(radicand <= 0):
        return _unavailable("nominal_cross_current_infeasible", path)
    ground_speeds = parallel + np.sqrt(radicand)
    if np.any(ground_speeds <= 0):
        return _unavailable("nominal_forward_speed_nonpositive", path)
    cruise_time = float(np.sum(lengths / ground_speeds))
    water_vectors = ground_speeds[:, None] * directions - current
    yaw_headings = np.arctan2(water_vectors[:, 1], water_vectors[:, 0])
    yaw_changes = [_angle(yaw_headings[0] - context["heading"])]
    yaw_changes.extend(_angle(b - a) for a, b in zip(yaw_headings[:-1], yaw_headings[1:]))
    yaw_amount = sum(abs(value) for value in yaw_changes)
    turn_time = yaw_amount / yaw_rate
    actual_water_speed = float(np.linalg.norm(np.asarray(context["velocity_r"])[:2]))
    speed_adjustment = abs(actual_water_speed - speed) / config["acceleration"]
    thrust_adjustment = max(abs(float(context["left_thrust"]) - force / 2),
                            abs(float(context["right_thrust"]) - force / 2)) / config["thrust_rate"]
    initial_time = max(speed_adjustment, thrust_adjustment)
    current_force = abs(float(context["left_thrust"])) + abs(float(context["right_thrust"]))
    # 偏航稳态阻尼力矩积分除以半船宽力臂，单位为N·s。
    yaw_impulse = ((980. + 950. * yaw_rate) / (float(context["boat_width"]) / 2)) * yaw_amount
    energy = force * cruise_time + yaw_impulse + .5 * (current_force + force) * initial_time
    ground_headings = np.arctan2(directions[:, 1], directions[:, 0])
    previous_direction = context.get("last_path_direction")
    if previous_direction is None:
        ground_velocity = np.asarray(context["velocity"], dtype=float)[:2]
        previous_direction = (math.atan2(ground_velocity[1], ground_velocity[0])
                              if np.linalg.norm(ground_velocity) > 1e-9 else float(context["heading"]))
    ground_changes = [_angle(ground_headings[0] - previous_direction)]
    ground_changes.extend(_angle(b - a) for a, b in zip(ground_headings[:-1], ground_headings[1:]))
    raw = np.array([float(lengths.sum()), cruise_time + turn_time + initial_time,
                    energy, sum(value ** 2 for value in ground_changes)])
    adjusted = raw * np.asarray(calibration["multipliers"])
    score = float(np.dot(config["weights"], adjusted / np.asarray(calibration["scales"])))
    end_ground_velocity = ground_speeds[-1] * directions[-1]
    terminal = {"position": np.asarray(target, dtype=float).tolist(),
                "velocity": [*end_ground_velocity.tolist(), 0.],
                "velocity_r": [*(end_ground_velocity - current).tolist(), 0.],
                "heading": float(yaw_headings[-1]), "left_thrust": force / 2,
                "right_thrust": force / 2, "last_path_direction": float(ground_headings[-1])}
    return {"feasible": True, "raw_costs": raw.tolist(), "costs": adjusted.tolist(),
            "score": score, "terminal_state": terminal, "reason": None, "path": path.tolist()}


def estimate_leg(context, target, config):
    """纯函数式航段估计；只使用context中的当地海流，不取得环境对象。"""
    config = resolve_config(config)
    if config["strategy"] not in ("cost_greedy", "cost_tour"):
        raise ValueError("估计航段需要cost_greedy或cost_tour配置及标定数据")
    planner = ReferencePlanner(context, config["grid_resolution"], config["safety_margin"])
    return _estimate_resolved(context, target, config, planner)


class HeuristicSelector:
    """仅在到点时调用的无随机目标选择器；虚拟状态仅用于评分。"""

    def __init__(self, config):
        self.config = resolve_config(config)
        self.strategy = self.config["strategy"]
        self.reset()

    def reset(self):
        self.trace = []
        self._planner = None
        self._obs_sig = None
        self._pending = None
        self._counts = {"decision_count": 0, "planning_seconds": 0.,
                        "infeasible_candidates": 0, "fallback_count": 0,
                        "infeasible_tours": 0}

    def _estimate(self, context, target):
        return _estimate_resolved(context, target, self.config, self._planner)

    def _close_previous(self, context):
        if self._pending is None:
            return
        index, before = self._pending
        actual = [float(context["metrics"][metric]) - before[i]
                  for i, metric in enumerate(METRICS)]
        event = self.trace[index]
        event["actual_costs"] = actual
        chosen = event["chosen_index"]
        if chosen >= 0:
            event["actual_target_reached"] = bool(np.asarray(context["visited"])[chosen])
        else:
            event["actual_target_reached"] = bool(context.get("success", False))
        self._pending = None

    def finish(self, context):
        """结束或截断时补最后航段真实增量；重复调用不会重复计数。"""
        self._close_previous(context)

    def summary(self):
        return {"strategy": self.strategy, **self._counts}

    @staticmethod
    def _state_key(context, target):
        return (tuple(np.asarray(context["position"], dtype=float)),
                tuple(np.asarray(context["velocity"], dtype=float)),
                tuple(np.asarray(context["velocity_r"], dtype=float)),
                float(context["heading"]), float(context["left_thrust"]),
                float(context["right_thrust"]), context.get("last_path_direction"),
                tuple(np.asarray(context["current"], dtype=float)), tuple(np.asarray(target, dtype=float)))

    def __call__(self, context):
        started = perf_counter()
        remaining = sorted(int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0))
        if self.strategy == "cost_tour" and len(remaining) > self.config["max_exact_waypoints"]:
            raise ValueError("完整次序规划的剩余途径点超过精确枚举容量")
        self._close_previous(context)
        obs_sig = obstacles_signature(context.get("obstacles", ()))
        if self._planner is None or obs_sig != self._obs_sig:
            self._planner = ReferencePlanner(context, self.config["grid_resolution"],
                                             self.config["safety_margin"])
            self._obs_sig = obs_sig
        points = np.asarray(context["waypoints"], dtype=float).reshape(-1, 2)
        cache = {}

        def lookup(state, target):
            key = self._state_key(state, target)
            if key not in cache:
                cache[key] = self._estimate(state, target)
            return cache[key]

        targets = remaining or [-1]
        estimates = {i: lookup(context, context["goal"] if i == -1 else points[i]) for i in targets}
        candidates = [{"index": i, **{key: estimates[i][key] for key in
                                      ("feasible", "raw_costs", "costs", "score", "reason")}}
                      for i in targets]
        bad_candidates = sum(not result["feasible"] for result in estimates.values())
        fallback, planned, tour_costs, tour_score = None, [], None, None
        bad_tours, best_by_first = 0, {}
        if not remaining:
            chosen, planned = -1, [-1]
        elif self.strategy == "cost_greedy":
            feasible = [i for i in remaining if estimates[i]["feasible"]]
            chosen = min(feasible, key=lambda i: (estimates[i]["score"], i)) if feasible else None
            planned = [chosen] if chosen is not None else []
        else:
            chosen = None
            # 每个到达状态由上一条几何航段决定，缓存共享所有排列中的状态转移。
            for permutation in itertools.permutations(remaining):
                state = context
                score, costs = 0., np.zeros(4)
                for index in (*permutation, -1):
                    result = lookup(state, context["goal"] if index == -1 else points[index])
                    if not result["feasible"]:
                        bad_tours += 1
                        break
                    score += result["score"]
                    costs += np.asarray(result["costs"])
                    state = {**context, **result["terminal_state"]}
                else:
                    first = permutation[0]
                    if first not in best_by_first or score < best_by_first[first]:
                        best_by_first[first] = score
                    if tour_score is None or score < tour_score - 1e-12:
                        chosen, planned = first, [*permutation, -1]
                        tour_score, tour_costs = float(score), costs.tolist()
            for candidate in candidates:
                candidate["best_tour_score"] = best_by_first.get(candidate["index"])
        if remaining and chosen is None:
            distances = np.linalg.norm(points[remaining] - np.asarray(context["position"]), axis=1)
            chosen = remaining[int(np.argmin(distances))]
            planned = [chosen]
            fallback = "all_candidates_infeasible" if self.strategy == "cost_greedy" else "all_tours_infeasible"
        selected = estimates[chosen]
        elapsed = perf_counter() - started
        event = {"chosen_index": chosen, "candidate_costs": candidates,
                 "planned_sequence": planned, "planning_seconds": elapsed,
                 "fallback_reason": fallback, "raw_costs": selected["raw_costs"],
                 "costs": selected["costs"], "score": selected["score"],
                 "tour_costs": tour_costs, "tour_score": tour_score,
                 "infeasible_candidates": bad_candidates, "infeasible_tours": bad_tours,
                 "step_count": int(context["step_count"]),
                 "position": np.asarray(context["position"]).tolist(),
                 "current": np.asarray(context["current"]).tolist(),
                 "forced_goal": not bool(remaining)}
        self.trace.append(event)
        self._pending = (len(self.trace) - 1, [float(context["metrics"][m]) for m in METRICS])
        self._counts["decision_count"] += 1
        self._counts["planning_seconds"] += elapsed
        self._counts["infeasible_candidates"] += bad_candidates
        self._counts["infeasible_tours"] += bad_tours
        self._counts["fallback_count"] += int(fallback is not None)
        return int(chosen)


def make_selector(config=None):
    """最近邻继续由环境原实现执行，不建立无用的决策记录。"""
    resolved = resolve_config(config)
    if resolved["strategy"] == "nearest":
        return None
    if resolved["strategy"] == "distance_tour":
        from .distance import DistanceTourSelector

        return DistanceTourSelector(resolved)
    if resolved["strategy"] in ("capability_greedy", "capability_tour"):
        from .capability_selector import CapabilityTourSelector

        return CapabilityTourSelector(resolved)
    if resolved["strategy"] in ("diffusion_greedy", "diffusion_tour"):
        from .diffusion_selector import DiffusionTourSelector

        return DiffusionTourSelector(resolved)
    if resolved["strategy"] in ("hybrid_cphi_tour", "hybrid_mc_tour"):
        from .diffusion.hybrid import HybridTourSelector

        return HybridTourSelector(resolved)
    from .external import EXTERNAL_NEURAL_STRATEGIES, EXTERNAL_TRADITIONAL_STRATEGIES

    if resolved["strategy"] in EXTERNAL_TRADITIONAL_STRATEGIES:
        from .external.traditional import ExternalTraditionalSelector

        return ExternalTraditionalSelector(resolved)
    if resolved["strategy"] in EXTERNAL_NEURAL_STRATEGIES:
        from .external.neural_selectors import ExternalNeuralSelector

        return ExternalNeuralSelector(resolved)
    if resolved["strategy"] in ("pointer_greedy", "pointer_tour"):
        from .pointer_selector import PointerTourSelector

        return PointerTourSelector(resolved)
    return HeuristicSelector(resolved)
