"""仅按点中心欧氏距离规划完整访问次序，不使用环境代价或标定。"""

from __future__ import annotations

import itertools
from time import perf_counter

import numpy as np


METRICS = ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")


def resolve_distance_config(config=None):
    """距离消融只保存自己的版本与容量，不继承四目标标定字段。"""
    settings = config or {}
    if settings.get("strategy", "distance_tour") != "distance_tour":
        raise ValueError("距离巡回配置的strategy必须为distance_tour")
    if settings.get("version", 1) != 1:
        raise ValueError("不支持的距离巡回版本")
    capacity = settings.get("max_exact_waypoints", 8)
    if isinstance(capacity, bool) or not isinstance(capacity, int) or not 0 <= capacity <= 8:
        raise ValueError("完整距离巡回容量必须为0–8的整数")
    return {"version": 1, "strategy": "distance_tour", "max_exact_waypoints": capacity}


class DistanceTourSelector:
    """精确枚举剩余点，执行首目标并在真实到点回调时重新规划。"""

    def __init__(self, config=None):
        self.config = resolve_distance_config(config)
        self.strategy = "distance_tour"
        self.reset()

    def reset(self):
        self.trace = []
        self._pending = None
        self._counts = {"decision_count": 0, "planning_seconds": 0.,
                        "infeasible_candidates": 0, "fallback_count": 0,
                        "infeasible_tours": 0}

    def summary(self):
        return {"strategy": self.strategy, **self._counts}

    def finish(self, context):
        """记录真实航段增量；这些指标没有参与距离决策。"""
        if self._pending is None:
            return
        index, before = self._pending
        event = self.trace[index]
        event["actual_costs"] = [float(context["metrics"][key]) - before[i]
                                 for i, key in enumerate(METRICS)]
        chosen = event["chosen_index"]
        event["actual_target_reached"] = (bool(np.asarray(context["visited"])[chosen])
                                           if chosen >= 0 else bool(context.get("success", False)))
        self._pending = None

    def __call__(self, context):
        started = perf_counter()
        remaining = sorted(int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0))
        if len(remaining) > self.config["max_exact_waypoints"]:
            raise ValueError("完整距离巡回的剩余途径点超过精确枚举容量")
        self.finish(context)
        position, goal = np.asarray(context["position"], dtype=float), np.asarray(context["goal"], dtype=float)
        points = np.asarray(context["waypoints"], dtype=float).reshape(-1, 2)
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(goal)) or not np.all(np.isfinite(points)):
            raise ValueError("距离巡回坐标必须有限")
        candidates = []
        if remaining:
            # 排列按原索引字典序排列；一次向量化评估仍精确枚举全部次序。
            routes = np.asarray(list(itertools.permutations(remaining)), dtype=np.int64)
            from_start = np.linalg.norm(points - position, axis=1)
            to_goal = np.linalg.norm(points - goal, axis=1)
            distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
            lengths = from_start[routes[:, 0]] + to_goal[routes[:, -1]]
            if len(remaining) > 1:
                lengths += distances[routes[:, :-1], routes[:, 1:]].sum(axis=1)
            minimum = float(lengths.min())
            best = int(np.flatnonzero(lengths <= minimum + 1e-12)[0])
            planned = [*map(int, routes[best]), -1]
            chosen, length = planned[0], float(lengths[best])
            leg_length = float(from_start[chosen])
            candidates = [{"index": index, "geometric_leg_length": float(from_start[index]),
                           "best_tour_length": float(lengths[routes[:, 0] == index].min())}
                          for index in remaining]
        else:
            chosen, planned = -1, [-1]
            length = leg_length = float(np.linalg.norm(goal - position))
        elapsed = perf_counter() - started
        self.trace.append({"chosen_index": chosen, "planned_sequence": planned,
                           "geometric_leg_length": leg_length, "planned_tour_length": length,
                           "candidate_costs": candidates, "planning_seconds": elapsed,
                           "fallback_reason": None, "infeasible_candidates": 0, "infeasible_tours": 0,
                           "position": position.tolist(), "step_count": int(context["step_count"]),
                           "forced_goal": not bool(remaining)})
        self._pending = (len(self.trace) - 1, [float(context["metrics"][key]) for key in METRICS])
        self._counts["decision_count"] += 1
        self._counts["planning_seconds"] += elapsed
        return chosen
