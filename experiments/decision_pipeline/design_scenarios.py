"""生成并核验三十个八途径点诊断场景；不加载策略或执行控制评估。"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np

from Decision.geometry import ReferencePlanner
from Env.env import USVEnv
from runtime import PROJECT_ROOT, project_path, write_json


DEFAULT_OUTPUT = Path("experiments/decision_pipeline/scenarios")
DEFAULT_FIGURES = Path("Results/scenario_design/patrol8_20_8")
BASE = np.array([5., 5.])
BOAT_RADIUS = float(np.hypot(5., 2.5) / 2)
INFLATED_RADIUS = 4. + BOAT_RADIUS + 1.
TURN_BINS = [(90, 110), (110, 130), (130, 150), (150, 165), (165, 180)]
DISTANCE_BINS = [(1.1, 1.3), (1.3, 1.6)]
DETOUR_BINS = [(1.15, 1.30), (1.30, 1.45), (1.45, 1.60), (1.60, 1.80), (1.80, 2.00)]
PERMUTATIONS = np.array(list(itertools.permutations(range(8))), dtype=np.int16)


def task_config():
    """沿用正式任务的完整环境参数，另存独立测试套件。"""
    config = json.loads((PROJECT_ROOT / "experiments/decision_pipeline/tasks/patrol8.json").read_text(encoding="utf-8"))
    config["env"].update(num_waypoints=8, num_obstacles=20, num_vortices=8)
    config["evaluation"].update(test_seeds=list(range(40000, 40030)),
                                suite_root=str(DEFAULT_OUTPUT))
    return config


def _length(path):
    return float(np.linalg.norm(np.diff(np.asarray(path), axis=0), axis=1).sum())


def _angle(a, b):
    return float(abs((math.atan2(b[1], b[0]) - math.atan2(a[1], a[0]) + math.pi)
                     % (2 * math.pi) - math.pi) * 180 / math.pi)


def _segment_distances(points, start, end):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    d = np.asarray(end) - start
    t = np.clip(((points - start) @ d) / max(float(d @ d), 1e-20), 0, 1)
    return np.linalg.norm(points - (start + t[:, None] * d), axis=1)


def nearest_order(points):
    """按原索引处理欧氏同分，返回完整名义次序及闭环长度。"""
    remaining, order, position = list(range(len(points))), [], BASE
    while remaining:
        chosen = min(remaining, key=lambda i: (float(np.linalg.norm(points[i] - position)), i))
        order.append(chosen)
        remaining.remove(chosen)
        position = points[chosen]
    return order, _length([BASE, *points[order], BASE])


def optimal_order(points):
    """向量化枚举8!个纯欧氏巡回，不评价任何控制策略。"""
    all_points = np.vstack((points, BASE))
    distances = np.linalg.norm(all_points[:, None] - all_points[None, :], axis=2)
    costs = distances[8, PERMUTATIONS[:, 0]] + distances[PERMUTATIONS[:, -1], 8]
    costs = costs + distances[PERMUTATIONS[:, :-1], PERMUTATIONS[:, 1:]].sum(axis=1)
    index = int(np.argmin(costs))
    return PERMUTATIONS[index].tolist(), float(costs[index])


def _points_valid(points):
    points = np.asarray(points)
    if points.shape != (8, 2) or np.any(points < 10) or np.any(points > 190):
        return False
    d = np.linalg.norm(points[:, None] - points[None, :], axis=2) + np.eye(8) * 1e6
    return bool(d.min() >= 20 and np.linalg.norm(points - BASE, axis=1).min() >= 20)


def _sample_points(rng):
    points = []
    for _ in range(5000):
        point = rng.uniform(10., 190., 2)
        if all(np.linalg.norm(point - p) >= 20 for p in [BASE, *points]):
            points.append(point)
            if len(points) == 8:
                return np.array(points)
    raise RuntimeError("无法放置八个相距20m的目标")


def _prefix_clear(points, order, through):
    """名义前缀不在4m内经过尚未访问的其他目标。"""
    visited, position = set(), BASE
    for index in order[:through + 1]:
        remaining = [i for i in range(8) if i not in visited and i != index]
        if remaining and _segment_distances(points[remaining], position, points[index]).min() < 4:
            return False
        visited.add(index)
        position = points[index]
    return True


def _order_points(rng, number):
    template = np.array([(71,120),(75,21),(87,92),(130,59),(145,113),(29,78),(39,155),(165,150)], dtype=float)
    for attempt in range(20000):
        if number == 0 and attempt == 0:
            points = template.copy()
        elif attempt % 2 == 0:
            points = template + rng.normal(0., 15., (8, 2))
            if rng.random() < .5:
                points = points[:, ::-1].copy()
        else:
            points = _sample_points(rng)
        if not _points_valid(points):
            continue
        nearest, nearest_length = nearest_order(points)
        best, best_length = optimal_order(points)
        if nearest_length / best_length >= 1.2 and _prefix_clear(points, nearest, 7):
            return points, {"nearest_sequence": nearest, "optimal_sequence": best,
                            "nearest_length": nearest_length, "optimal_length": best_length,
                            "nearest_over_optimal": nearest_length / best_length,
                            "generation_attempt": attempt}
    raise RuntimeError("顺序场景在限定次数内未达到20%几何差距")


def _turn_points(rng, number):
    angle_bin, ratio_bin = TURN_BINS[number // 2], DISTANCE_BINS[number % 2]
    for attempt in range(100000):
        points = _sample_points(rng)
        order, length = nearest_order(points)
        for offset in range(1, 7):
            if not _prefix_clear(points, order, offset):
                continue
            previous, pivot, near = order[offset - 1], order[offset], order[offset + 1]
            incoming = points[pivot] - points[previous]
            near_vector = points[near] - points[pivot]
            turn = _angle(incoming, near_vector)
            if not angle_bin[0] <= turn <= angle_bin[1]:
                continue
            for far in order[offset + 2:]:
                far_vector = points[far] - points[pivot]
                ratio = float(np.linalg.norm(far_vector) / np.linalg.norm(near_vector))
                far_turn = _angle(incoming, far_vector)
                if ratio_bin[0] <= ratio <= ratio_bin[1] and far_turn <= 45:
                    prefix = order[:offset + 1]
                    return points, {"nearest_sequence": order, "nearest_length": length,
                        "prefix": prefix, "previous_index": previous, "pivot_index": pivot,
                        "near_index": near, "far_index": far, "near_turn_degrees": turn,
                        "far_turn_degrees": far_turn, "distance_ratio": ratio,
                        "angle_bin": list(angle_bin), "distance_ratio_bin": list(ratio_bin),
                        "generation_attempt": attempt}
    raise RuntimeError(f"转向场景{number + 1}未达到指定角度和距离比")


def _context(obstacles):
    return {"map_size": [200., 200.], "boat_radius": BOAT_RADIUS, "obstacles": obstacles}


def _obstacle(xy):
    return {"x": float(xy[0]), "y": float(xy[1]), "radius": 4.}


def _detour_points(rng, number):
    band = DETOUR_BINS[number // 2]
    side = "left" if number % 2 == 0 else "right"
    pivot = np.array([75. + rng.uniform(-2, 2), 100. + rng.uniform(-1, 1)])
    previous = pivot + [-30., -35.]
    near = pivot + [50., 0.]
    center = pivot + [25., -5. if side == "left" else 5.]
    choices = []
    for count in range(3, 14):
        island = [_obstacle(center + [0., (i - (count - 1) / 2) * 8.5]) for i in range(count)]
        planner = ReferencePlanner(_context(island))
        path = planner.path(pivot, near)
        if path is None:
            continue
        for far_distance in np.linspace(55., 88., 133):
            far = pivot + [-10., float(far_distance)]
            ratio = _length(path) / np.linalg.norm(far - pivot)
            if band[0] <= ratio <= band[1]:
                choices.append((abs(ratio - np.mean(band)), count, far, path, island, ratio))
    if not choices:
        raise RuntimeError(f"绕行场景{number + 1}没有匹配强度的复合岛")
    _, count, far, path, island, ratio = min(choices, key=lambda item: item[0])
    # 后四点远离决策支点，确保名义最近邻先经过previous、pivot再面对候选。
    points = [previous, pivot, near, far]
    for attempt in range(50000):
        point = rng.uniform(10., 190., 2)
        if (all(np.linalg.norm(point - p) >= 20 for p in [BASE, *points])
                and np.linalg.norm(point - BASE) > np.linalg.norm(previous - BASE) + 5
                and np.linalg.norm(point - previous) > np.linalg.norm(pivot - previous) + 5
                and np.linalg.norm(point - pivot) > np.linalg.norm(far - pivot) + 3
                and all(np.linalg.norm(point - [o["x"], o["y"]]) > 4 + BOAT_RADIUS + 10 for o in island)
                and _segment_distances(np.array([point]), BASE, previous)[0] >= 4
                and _segment_distances(np.array([point]), previous, pivot)[0] >= 4):
            points.append(point)
            if len(points) == 8:
                break
    if len(points) != 8:
        raise RuntimeError("无法补齐绕行场景的远处目标")
    points = np.array(points)
    order, nearest_length = nearest_order(points)
    if order[:3] != [0, 1, 2] or not _prefix_clear(points, order, 1):
        raise RuntimeError("绕行场景名义前缀失效")
    return points, {"nearest_sequence": order, "nearest_length": nearest_length,
        "prefix": [0, 1], "previous_index": 0, "pivot_index": 1, "near_index": 2,
        "far_index": 3, "path_ratio_bin": list(band), "detour_side": side,
        "island_obstacle_indices": list(range(count)), "reference_near_path": path.tolist(),
        "near_path_length": _length(path), "far_path_length": float(np.linalg.norm(far - pivot)),
        "near_over_far_path_ratio": float(ratio)}, island


def _reserved_segments(points, mechanism, design):
    if mechanism == "order":
        return []
    prefix = [BASE, *points[design["prefix"]]]
    segments = list(zip(prefix[:-1], prefix[1:]))
    pivot = points[design["pivot_index"]]
    if mechanism == "turn":
        segments.append((pivot, points[design["near_index"]]))
    segments.append((pivot, points[design["far_index"]]))
    return segments


def _fill_objects(rng, points, mechanism, design, fixed):
    """保留见证航段；除固定复合岛内部外使用原随机净空。"""
    targets, vortices = [BASE, *points], []
    reserved = _reserved_segments(points, mechanism, design)
    for _ in range(20000):
        radius = float(rng.uniform(5., 8.))
        xy = rng.uniform(radius, 200. - radius, 2)
        if (all(np.linalg.norm(xy - p) > radius + 10 for p in targets)
                and all(np.linalg.norm(xy - [o["x"], o["y"]]) > radius + 4 + 10 for o in fixed)
                and all(np.linalg.norm(xy - [v["x"], v["y"]]) > radius + v["core_radius"] + 10 for v in vortices)):
            vortices.append({"x": float(xy[0]), "y": float(xy[1]), "core_radius": radius,
                             "edge_speed": float(rng.uniform(1., 1.5)), "clockwise": bool(rng.integers(2)),
                             "region_radius": None})
            if len(vortices) == 8:
                break
    if len(vortices) != 8:
        return None
    obstacles = copy.deepcopy(fixed)
    for _ in range(100000):
        xy = rng.uniform(4., 196., 2)
        if not (all(np.linalg.norm(xy - p) > 4 + BOAT_RADIUS + 10 for p in targets)
                and all(np.linalg.norm(xy - [o["x"], o["y"]]) > 18 for o in obstacles)
                and all(np.linalg.norm(xy - [v["x"], v["y"]]) > 4 + v["core_radius"] + 10 for v in vortices)
                and all(_segment_distances(np.array([xy]), a, b)[0] > INFLATED_RADIUS + 1
                        for a, b in reserved)):
            continue
        # 复合岛与补充障碍之间保留经船体和1m安全膨胀后的30m净宽。
        if mechanism == "detour" and any(np.linalg.norm(xy - [o["x"], o["y"]]) < 2 * INFLATED_RADIUS + 30
                                         for o in fixed):
            continue
        obstacles.append(_obstacle(xy))
        if len(obstacles) == 20:
            return obstacles, vortices
    return None


def generate_case(mechanism, number):
    """只依赖类别、编号和固定种子生成完整场景，不读取检查点。"""
    seed = 40000 + {"order": 0, "turn": 10, "detour": 20}[mechanism] + number
    rng = np.random.default_rng(seed)
    for scene_attempt in range(300):
        if mechanism == "order":
            points, design = _order_points(rng, number)
            fixed = []
        elif mechanism == "turn":
            points, design = _turn_points(rng, number)
            fixed = []
        else:
            points, design, fixed = _detour_points(rng, number)
        objects = _fill_objects(rng, points, mechanism, design, fixed)
        if objects is None:
            continue
        obstacles, vortices = objects
        scene = {"map_size": [200., 200.], "start": BASE.tolist(), "goal": BASE.tolist(),
                 "closed_loop": True, "target_selection": "nearest_on_reach", "initial_heading": 0.,
                 "endpoint_sampling": None, "random_initial_heading": False,
                 "background_current": [.2, .1], "waypoints": points.tolist(),
                 "obstacles": obstacles, "vortices": vortices}
        case = {"case_id": f"{mechanism}_{number + 1:02d}", "seed": seed, "scene": scene,
                "design": {"mechanism": mechanism, "scene_attempt": scene_attempt, **design}}
        try:
            validate_case(case)
        except (ValueError, AssertionError):
            continue
        # 场景reset只用于保存真实初始化，不执行任何控制动作。
        settings = {**task_config()["env"], **scene}
        env = USVEnv(**settings)
        try:
            env.reset(seed=seed)
            layout_seed, sensor_seed = np.random.default_rng(seed).integers(0, 2**63, size=2)
            case["layout_seed"], case["sensor_seed"] = int(layout_seed), int(sensor_seed)
            case["initial_state"] = {"position": env.robot.position.tolist(), "heading": float(env.robot.theta),
                                     "velocity_r": env.robot.velocity_r.tolist(), "velocity": env.robot.velocity.tolist(),
                                     "left_thrust": float(env.robot.left_thrust), "right_thrust": float(env.robot.right_thrust)}
        finally:
            env.close()
        return case
    raise RuntimeError(f"{mechanism}_{number + 1:02d}无法在约束内完成布局，未放松机制阈值")


def validate_case(case):
    """验证几何证据及物理对象；不判断控制策略能否成功。"""
    scene, design = case["scene"], case["design"]
    points, obstacles, vortices = np.array(scene["waypoints"]), scene["obstacles"], scene["vortices"]
    if not _points_valid(points) or len(obstacles) != 20 or len(vortices) != 8:
        raise ValueError("目标净空或8/20/8对象数量错误")
    targets = np.vstack((BASE, points))
    for i, o in enumerate(obstacles):
        center = np.array([o["x"], o["y"]])
        if o["radius"] != 4 or np.any(center < 4) or np.any(center > 196):
            raise ValueError("障碍超出边界或半径错误")
        if np.linalg.norm(targets - center, axis=1).min() <= 4 + BOAT_RADIUS + 10:
            raise ValueError("障碍未留目标机动净空")
        if any(np.linalg.norm(center - [p["x"], p["y"]]) < 8.5 - 1e-9 for p in obstacles[:i]):
            raise ValueError("圆障碍相交或复合岛内部间距不足")
    for i, v in enumerate(vortices):
        center, radius = np.array([v["x"], v["y"]]), v["core_radius"]
        if not 5 <= radius <= 8 or not 1 <= v["edge_speed"] <= 1.5 or np.any(center < radius) or np.any(center > 200 - radius):
            raise ValueError("涡旋参数或边界错误")
        if np.linalg.norm(targets - center, axis=1).min() <= radius + 10:
            raise ValueError("涡核未留目标净空")
        if any(np.linalg.norm(center - [o["x"], o["y"]]) <= radius + 4 + 10 for o in obstacles):
            raise ValueError("涡核与障碍净空错误")
        if any(np.linalg.norm(center - [p["x"], p["y"]]) <= radius + p["core_radius"] + 10 for p in vortices[:i]):
            raise ValueError("涡核之间净空错误")
    planner = ReferencePlanner(_context(obstacles))
    paths = [planner.path(BASE, point) for point in points]
    if any(path is None for path in paths):
        raise ValueError("至少一个目标不能通过参考图与基地连通")
    order, nearest_length = nearest_order(points)
    if order != design["nearest_sequence"] or not math.isclose(nearest_length, design["nearest_length"], abs_tol=1e-8):
        raise ValueError("名义最近邻路线证据不一致")
    mechanism = design["mechanism"]
    if mechanism == "order":
        best, length = optimal_order(points)
        if nearest_length / length < 1.2 or best != design["optimal_sequence"] or not _prefix_clear(points, order, 7):
            raise ValueError("顺序机制或被动访问检查失败")
    else:
        prefix, p, a, b = design["prefix"], design["pivot_index"], design["near_index"], design["far_index"]
        if order[:len(prefix)] != prefix or not _prefix_clear(points, order, len(prefix) - 1):
            raise ValueError("见证前缀不可由名义最近邻自然到达")
        remaining = order[len(prefix):]
        if remaining[0] != a or b not in remaining or np.linalg.norm(points[a] - points[p]) >= np.linalg.norm(points[b] - points[p]):
            raise ValueError("近点与候选关系错误")
        if any(not planner.segment_clear(x, y) for x, y in _reserved_segments(points, mechanism, design)):
            raise ValueError("见证前缀或候选的直连走廊被填充障碍遮挡")
        if mechanism == "turn":
            incoming = points[p] - points[design["previous_index"]]
            turn, far_turn = _angle(incoming, points[a] - points[p]), _angle(incoming, points[b] - points[p])
            ratio = float(np.linalg.norm(points[b] - points[p]) / np.linalg.norm(points[a] - points[p]))
            if not (design["angle_bin"][0] <= turn <= design["angle_bin"][1] and far_turn <= 45
                    and design["distance_ratio_bin"][0] <= ratio <= design["distance_ratio_bin"][1]):
                raise ValueError("转向机制参数不在指定档位")
        else:
            near_path, far_path = planner.path(points[p], points[a]), planner.path(points[p], points[b])
            ratio = _length(near_path) / _length(far_path)
            lo, hi = design["path_ratio_bin"]
            if not lo <= ratio <= hi:
                raise ValueError("绕行路径比不在指定档位")
            island = design["island_obstacle_indices"]
            centers = np.array([[obstacles[i]["x"], obstacles[i]["y"]] for i in island])
            boundary_gap = float(min(centers.min(), 200 - centers.max()) - BOAT_RADIUS - INFLATED_RADIUS)
            filler = np.array([[o["x"], o["y"]] for i, o in enumerate(obstacles) if i not in island])
            filler_gap = float(np.linalg.norm(centers[:, None] - filler[None, :], axis=2).min() - 2 * INFLATED_RADIUS)
            if min(boundary_gap, filler_gap) < 30 - 1e-8:
                raise ValueError("复合岛外绕通道净宽不足30m")
            # 沿期望航向向左/右分别对应上/下侧绕岛。
            sign = 1 if design["detour_side"] == "left" else -1
            if sign * float((near_path[:, 1] - points[p, 1])[np.argmax(np.abs(near_path[:, 1] - points[p, 1]))]) <= 0:
                raise ValueError("参考路径绕行方向与标签不一致")
            design.update(reference_near_path=near_path.tolist(), reference_far_path=far_path.tolist(),
                          near_path_length=_length(near_path), far_path_length=_length(far_path),
                          near_over_far_path_ratio=ratio,
                          clearance_certificate={"definition": "复合岛与船体中心边界、补充障碍经船体+1m膨胀后的最小净宽",
                              "boundary_gap": boundary_gap, "filler_gap": filler_gap,
                              "minimum_gap": min(boundary_gap, filler_gap), "required_gap": 30.})
    return {"object_counts": [8, 20, 8], "physical_clearance": True, "reference_connected": True,
            "mechanism_verified": True, "passive_visit_prefix_checked": True}


def generate_suite():
    config = task_config()
    cases = []
    for mechanism in ("order", "turn", "detour"):
        for number in range(10):
            case = generate_case(mechanism, number)
            print(f"已设计 {case['case_id']} seed={case['seed']}", flush=True)
            cases.append(case)
    return {"version": 1, "task": "closed", "env": config["env"],
            "seeds": [case["seed"] for case in cases], "cases": cases,
            "design_only": True, "model_evaluation_performed": False}


def validate_suite(suite):
    """检查整批标识、种子隔离、完整参数及每例机制。"""
    expected_ids = [f"{family}_{i:02d}" for family in ("order", "turn", "detour") for i in range(1, 11)]
    if (suite.get("version") != 1 or suite.get("task") != "closed"
            or suite.get("seeds") != list(range(40000, 40030))
            or [case["case_id"] for case in suite.get("cases", [])] != expected_ids):
        raise ValueError("套件标识、种子或30例分组不正确")
    env = suite["env"]
    if any(env[key] != value for key, value in
           (("num_waypoints", 8), ("num_obstacles", 20), ("num_vortices", 8),
            ("max_steps", 2000), ("sensor_range", 20.), ("max_objects", 5), ("visit_radius", 2.))):
        raise ValueError("套件缺少统一完整环境参数")
    checks = {}
    for seed, case in zip(suite["seeds"], suite["cases"]):
        if case["seed"] != seed or case["scene"]["initial_heading"] != 0:
            raise ValueError("场景种子或初始艏向不一致")
        initial = case.get("initial_state", {})
        if (initial.get("position") != [5., 5.] or initial.get("heading") != 0.
                or initial.get("velocity_r") != [0., 0., 0.]
                or initial.get("left_thrust") != 0. or initial.get("right_thrust") != 0.):
            raise ValueError("固定场景初始状态不完整")
        layout_seed, sensor_seed = np.random.default_rng(seed).integers(0, 2**63, size=2)
        if case.get("layout_seed") != int(layout_seed) or case.get("sensor_seed") != int(sensor_seed):
            raise ValueError("显式布局/感知种子不能复现")
        checks[case["case_id"]] = validate_case(case)
    return checks


def _plot_case(case, folder):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/flowpatrol-scenario-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    plt.rcParams.update({"font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False,
                         "svg.fonttype": "none", "font.size": 10})
    scene, design = case["scene"], case["design"]
    points = np.array(scene["waypoints"])
    fig, ax = plt.subplots(figsize=(9.4, 10.5))
    for v in scene["vortices"]:
        ax.add_patch(Circle((v["x"], v["y"]), v["core_radius"], fill=False, linestyle="--", color="#718ea2", linewidth=.8))
        ax.plot(v["x"], v["y"], marker="+", color="#718ea2", ms=5)
    island = design.get("island_obstacle_indices", [])
    for i, o in enumerate(scene["obstacles"]):
        ax.add_patch(Circle((o["x"], o["y"]), o["radius"], color="#434b54" if i in island else "#8b929a", alpha=.9))
    ax.scatter(points[:, 0], points[:, 1], marker="D", s=62, color="#f1d06b", edgecolors="#4d4d4d", zorder=5)
    for i, point in enumerate(points):
        ax.annotate(f"W{i + 1}", point, xytext=(5, 5), textcoords="offset points", zorder=6)
    ax.scatter(*BASE, marker="*", s=180, color="#f1d06b", edgecolors="#4d4d4d", zorder=6)
    ax.annotate("基地", BASE, xytext=(6, 8), textcoords="offset points")
    if design["mechanism"] == "order":
        for key, label, color, style in (("nearest_sequence", "欧氏最近邻次序", "#c07027", "--"),
                                         ("optimal_sequence", "欧氏最短次序", "#24786b", "-")):
            path = np.array([BASE, *points[design[key]], BASE])
            ax.plot(path[:, 0], path[:, 1], label=label, color=color, ls=style, lw=1.6, alpha=.85)
            for start, end in zip(path[:-1], path[1:]):
                ax.annotate("", xy=start + .58 * (end - start), xytext=start + .47 * (end - start),
                            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2})
        note = f"最近邻 {design['nearest_length']:.2f}m；最短 {design['optimal_length']:.2f}m；多走 {(design['nearest_over_optimal']-1)*100:.2f}%"
    else:
        prefix = np.array([BASE, *points[design["prefix"]]])
        ax.plot(prefix[:, 0], prefix[:, 1], color="#44576a", ls="--", label="名义最近邻前缀")
        pivot = points[design["pivot_index"]]
        for name, color, label in (("near", "#c07027", "欧氏近点"), ("far", "#24786b", "稍远候选")):
            path = np.array(design[f"reference_{name}_path"]) if design["mechanism"] == "detour" else np.array([pivot, points[design[f"{name}_index"]]])
            ax.plot(path[:, 0], path[:, 1], color=color, lw=2, label=label)
        if design["mechanism"] == "turn":
            note = f"近点转向 {design['near_turn_degrees']:.2f}°；候选转向 {design['far_turn_degrees']:.2f}°；远/近距离 {design['distance_ratio']:.3f}"
        else:
            c = design["clearance_certificate"]
            note = f"A*近点 {design['near_path_length']:.2f}m；候选 {design['far_path_length']:.2f}m；比值 {design['near_over_far_path_ratio']:.3f}\n外绕净宽≥{c['minimum_gap']:.2f}m；参考路径{('左' if design['detour_side']=='left' else '右')}绕"
    title = {"order": "访问顺序冲突", "turn": "距离与转向冲突", "detour": "距离与绕行冲突"}[design["mechanism"]]
    ax.set(xlim=(0, 200), ylim=(0, 200), xlabel="X / m", ylabel="Y / m",
           title=f"{case['case_id']}｜{title}\n8途径点 / 20障碍 / 8涡旋｜seed {case['seed']}")
    ax.set_aspect("equal")
    ax.grid(alpha=.12)
    ax.legend(loc="upper left", fontsize=9)
    fig.text(.5, .082, note, ha="center", fontsize=10)
    fig.text(.5, .035, "仅场景设计与几何参考；未执行模型评估。灰圆为障碍，虚线圈为涡核。\n名义前缀不约束实际决策；参考路径不作为控制器中间目标。", ha="center", fontsize=9, color="#626b73")
    fig.subplots_adjust(left=.09, right=.97, top=.88, bottom=.16)
    for extension in ("png", "svg"):
        fig.savefig(folder / f"{case['case_id']}.{extension}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_suite(suite, output_dir=DEFAULT_OUTPUT, figures_dir=DEFAULT_FIGURES, plots=True):
    output_dir, figures_dir = project_path(output_dir), project_path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    checks, rows = validate_suite(suite), []
    def portable(path):
        return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)
    for case in suite["cases"]:
        write_json(output_dir / "cases" / f"{case['case_id']}.json", case)
        if plots:
            _plot_case(case, figures_dir)
        d = case["design"]
        rows.append({"case_id": case["case_id"], "seed": case["seed"], "mechanism": d["mechanism"],
                     "design_parameter": d.get("nearest_over_optimal", d.get("near_turn_degrees", d.get("near_over_far_path_ratio"))),
                     "case_file": f"cases/{case['case_id']}.json", "figure_png": portable(figures_dir / f"{case['case_id']}.png")})
    write_json(output_dir / "test.json", suite)
    config = task_config()
    config["evaluation"]["suite_root"] = str(output_dir.relative_to(PROJECT_ROOT)) if output_dir.is_relative_to(PROJECT_ROOT) else str(output_dir)
    write_json(output_dir / "task_config.json", config)
    manifest = {"version": 1, "num_cases": 30, "counts": [8,20,8], "families": {k:10 for k in ("order","turn","detour")},
                "seeds": suite["seeds"], "suite_sha256": hashlib.sha256((output_dir / "test.json").read_bytes()).hexdigest(),
                "suite_path": portable(output_dir / "test.json"), "figures_dir": portable(figures_dir),
                "design_only": True, "model_evaluation_performed": False, "cases": rows}
    write_json(output_dir / "manifest.json", manifest)
    write_json(output_dir / "checks.json", checks)
    with (output_dir / "index.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 八途径点固定诊断场景", "", "三类各10例，统一8途径点/20障碍/8涡旋，闭环返回(5,5)，2000控制步。", "",
        "`test.json`为evaluate_suite兼容的version1套件；完整动力学任务参数在env，固定布局和初始艏向在cases[].scene，感知随机性由case.seed复现。", "",
        "order以欧氏最近邻相对最短巡回多走至少20%筛选；turn使用自然名义前缀的转角/距离比分档；detour使用A*路径比和左右绕行分档。所有筛选只用几何，不读取模型表现。", "",
        "复合岛内部圆障碍中心距至少8.5m，物理圆不重叠，但放松随机布局的额外净空。外绕净宽按障碍膨胀(船体半径+1m)后的复合岛与补充障碍及船体中心边界的最小距离核验，至少30m；随机训练规则未变。", "",
        "见证前缀是名义几何次序，不强制决策器沿此前缀；不注入中途速度、推力或艏向，不把A*路径作为控制中间目标。真实控制可达性和代价改善需在新模型完成后另外测量。本次未进行模型评估。", "",
        "复现：`python -m experiments.decision_pipeline.design_scenarios`；只核验：追加`--verify-only`。图默认保存Results/scenario_design/patrol8_20_8，PNG与SVG各30张。", "",
        "| 场景 | 种子 | 类别 | 机制参数 |", "|---|---:|---|---:|"]
    lines.extend(f"| {r['case_id']} | {r['seed']} | {r['mechanism']} | {r['design_parameter']:.4f} |" for r in rows)
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    if args.verify_only:
        suite = json.loads((project_path(args.output_dir) / "test.json").read_text(encoding="utf-8"))
        validate_suite(suite)
        print("三十例几何与机制核验通过；未执行控制评估。")
        return suite
    suite = generate_suite()
    result = save_suite(suite, args.output_dir, args.figures_dir, not args.no_plots)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
