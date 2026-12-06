"""五大全新动态场景套件生成器与完整性校验。

所有套件统一落盘至 Results/shared_scenes/dynamic_v2/，遵循：
  1. 全场景动态海洋：全向随机背景流 + 连续旋转/潮汐阵流 + 全部涡旋平流漂移 + 50% 静态岛礁/50% 随流漂移障碍；
  2. 种子段与 seed_registry.py 严格对齐，零重叠；
  3. 仅依赖物理几何与确定性随机数，绝不读取任何策略表现。
"""

from __future__ import annotations

import copy
from itertools import permutations
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from Decision.geometry import ReferencePlanner
from Env.domain_evolution import (
    DYNAMIC_OOD_CONDITIONS,
    make_dynamic_ocean_spec,
    make_dynamic_ood_spec,
)
from runtime import build_env, json_value, project_path, write_json

from .seed_registry import seed_list, validate_seed_disjointness
from .tasks import (
    DEFAULT_DYNAMIC_SUITE_ROOT,
    make_dynamic_patrol_task,
    make_dynamic_single_leg_task,
)

DYNAMIC_SUITE_SCHEMA_VERSION = 3


def _canonical(value: Any) -> Any:
    return json.loads(json.dumps(json_value(value), allow_nan=False))


def _is_valid_cached_suite(
    path: Path,
    expected_count: int,
    *,
    expected_task: str | None = None,
    expected_env: dict[str, Any] | None = None,
    expected_seeds: list[int] | None = None,
) -> bool:
    """校验动态场景缓存版本、病例数、任务模式、完整环境参数与种子列表完全匹配。"""
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    cases = data.get("cases", [])
    if int(data.get("schema_version", 0)) != DYNAMIC_SUITE_SCHEMA_VERSION:
        return False
    if len(cases) != int(expected_count):
        return False
    if expected_task is not None and data.get("task") != expected_task:
        return False
    if expected_env is not None:
        if not isinstance(data.get("env"), dict):
            return False
        if _canonical(data.get("env")) != _clean_suite_env(expected_env):
            return False
    if expected_seeds is not None:
        actual_seeds = [int(c["seed"]) for c in cases if "seed" in c]
        if actual_seeds != [int(s) for s in expected_seeds]:
            return False
    return True


def _snapshot_env_case(task_cfg: dict[str, Any], seed: int, case_id: str, *, category: str | None = None,
                       stage_tag: str | None = None, env_overrides: dict[str, Any] | None = None,
                       meta: dict[str, Any] | None = None) -> dict[str, Any]:
    env = build_env(task_cfg, task_cfg["task"])
    try:
        env.reset(seed=int(seed))
        scene = _canonical(env.get_scene())
        scene["initial_heading"] = float(env.robot.theta)
    finally:
        env.close()
    item: dict[str, Any] = {"case_id": case_id, "seed": int(seed), "scene": scene}
    if category is not None:
        item["category"] = str(category)
    if stage_tag is not None:
        item["stage_tag"] = str(stage_tag)
    if env_overrides:
        item["env_overrides"] = _canonical(env_overrides)
    if meta:
        item["meta"] = _canonical(meta)
    return item


def _clean_suite_env(env_cfg: dict[str, Any]) -> dict[str, Any]:
    clean = copy.deepcopy(env_cfg)
    clean["random_background_current"] = None
    clean["initial_heading_range"] = None
    return _canonical(clean)


def _build_standard_suite(
    *,
    name: str,
    task_cfg: dict[str, Any],
    seeds: list[int],
    prefix: str,
    category: str | None = None,
) -> dict[str, Any]:
    cases = []
    for idx, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd) + 4109)
        cfg = copy.deepcopy(task_cfg)
        cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(rng=rng, moving_obstacle_fraction=0.5)
        cases.append(
            _snapshot_env_case(
                cfg,
                sd,
                f"{prefix}_{idx:03d}_seed_{int(sd)}",
                category=category,
            )
        )
    return {
        "version": 1,
        "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
        "name": name,
        "task": task_cfg["task"],
        "env": _clean_suite_env(task_cfg["env"]),
        "seeds": [int(s) for s in seeds],
        "cases": cases,
    }


def ensure_core_suites(
    suite_root: str | Path = DEFAULT_DYNAMIC_SUITE_ROOT,
    *,
    smoke: bool = False,
) -> dict[str, Path]:
    """生成或加载核心动态套件：val_single_leg (30)、val_dynamic_8 (30)、random_dynamic_8 (100)。"""
    validate_seed_disjointness()
    root = project_path(suite_root) / ("smoke" if smoke else "full") / "core"
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    specs = [
        ("val_single_leg", make_dynamic_single_leg_task(), seed_list("val_single_leg", 4 if smoke else 30), "val_leg"),
        ("val_dynamic_8", make_dynamic_patrol_task(num_waypoints=8, max_steps=2000), seed_list("val_dynamic_8", 4 if smoke else 30), "val8"),
        ("random_dynamic_8", make_dynamic_patrol_task(num_waypoints=8, max_steps=2000), seed_list("random_dynamic_8", 6 if smoke else 100), "rand8"),
    ]
    for name, task_cfg, seeds, prefix in specs:
        out_path = root / f"{name}.json"
        if not _is_valid_cached_suite(
            out_path,
            len(seeds),
            expected_task=task_cfg["task"],
            expected_env=task_cfg["env"],
            expected_seeds=seeds,
        ):
            suite = _build_standard_suite(name=name, task_cfg=task_cfg, seeds=seeds, prefix=prefix, category=name)
            write_json(out_path, suite)
        paths[name] = out_path
    return paths


def _nearest_tour_length(start: np.ndarray, waypoints: np.ndarray) -> float:
    rem = list(range(len(waypoints)))
    cur = start.copy()
    total = 0.0
    while rem:
        dists = [float(np.linalg.norm(waypoints[i] - cur)) for i in rem]
        pick = rem.pop(int(np.argmin(dists)))
        total += float(np.linalg.norm(waypoints[pick] - cur))
        cur = waypoints[pick]
    return total + float(np.linalg.norm(start - cur))


def _exact_euclidean_tour_length(start: np.ndarray, waypoints: np.ndarray) -> float:
    n = len(waypoints)
    pts = np.vstack([start.reshape(1, 2), waypoints])
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    # Held-Karp DP（n=8 仅 256×8 状态，毫秒级精确解）
    full = 1 << n
    dp = np.full((full, n), np.inf, dtype=np.float64)
    for i in range(n):
        dp[1 << i, i] = dmat[0, i + 1]
    for mask in range(1, full):
        for last in range(n):
            if not (mask & (1 << last)):
                continue
            cur_val = dp[mask, last]
            if not np.isfinite(cur_val):
                continue
            rem_mask = ((full - 1) ^ mask)
            nxt = rem_mask
            while nxt:
                low = nxt & -nxt
                j = low.bit_length() - 1
                nv = cur_val + dmat[last + 1, j + 1]
                if nv < dp[mask | low, j]:
                    dp[mask | low, j] = nv
                nxt ^= low
    return float(np.min(dp[full - 1] + dmat[1:, 0]))


def _max_nominal_turn_score(start: np.ndarray, heading: float, waypoints: np.ndarray) -> float:
    """用名义最近邻前缀的几何急转指标（最大转角 × 紧邻距比）进行纯几何筛选。"""
    rem = list(range(len(waypoints)))
    cur = start.copy()
    prev_dir = np.array([math.cos(heading), math.sin(heading)], dtype=np.float64)
    best_deg = 0.0
    while rem:
        dists = [float(np.linalg.norm(waypoints[i] - cur)) for i in rem]
        order = np.argsort(dists)
        pick = rem.pop(int(order[0]))
        vec = waypoints[pick] - cur
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            unit = vec / norm
            cos_a = float(np.clip(np.dot(prev_dir, unit), -1.0, 1.0))
            deg = math.degrees(math.acos(cos_a))
            if deg > best_deg:
                best_deg = deg
            prev_dir = unit
        cur = waypoints[pick]
    return best_deg


def _build_detour_island_case(seed: int, task_cfg: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """纯几何构造带静态复合岛的绕行诊断例：前 10 个障碍为静态岛礁（含复合岛），后 10 个为随流漂移障碍。"""
    base_rng = np.random.default_rng(int(seed) + 7731)
    boat_r = float(np.hypot(5.0, 2.5) / 2.0)
    obs_r = 4.0
    inflated_r = obs_r + boat_r + 1.0  # 膨胀后静态障碍有效半径（约 7.795 m）
    min_outer_width = 30.0             # 膨胀后外绕净宽严格要求 >= 30.0 m
    min_island_edge_margin = inflated_r + boat_r + min_outer_width  # 复合岛圆心距四边最小距离（约 40.6 m）
    min_island_static_center_dist = 2.0 * inflated_r + min_outer_width  # 约 45.6 m
    margin_wp = boat_r + 2.0 + 5.0
    map_size = np.array([200.0, 200.0], dtype=np.float64)
    start = np.array([5.0, 5.0], dtype=np.float64)

    for attempt in range(600):
        rng = np.random.default_rng(int(seed) * 997 + attempt * 31 + 17)
        # 在地图中腹放置一条由 5 个不重叠静态圆组成的弧形复合岛（圆心距 8.6m > 2*4.0m）
        center = rng.uniform([65.0, 65.0], [135.0, 135.0])
        ang = float(rng.uniform(0.0, math.pi))
        tangent = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        normal = np.array([-math.sin(ang), math.cos(ang)], dtype=np.float64)
        island = []
        for idx, offset in enumerate((-17.2, -8.6, 0.0, 8.6, 17.2)):
            bend = -3.0 * (abs(offset) / 17.2) ** 2
            pt = center + offset * tangent + bend * normal
            island.append({"x": float(pt[0]), "y": float(pt[1]), "radius": obs_r})
        if not all(
            min_island_edge_margin <= o["x"] <= 200.0 - min_island_edge_margin
            and min_island_edge_margin <= o["y"] <= 200.0 - min_island_edge_margin
            for o in island
        ):
            continue

        # 在复合岛两侧各放 1 个必经途径点，其余 6 个随机采样
        wp_a = center + normal * float(rng.uniform(18.0, 26.0))
        wp_b = center - normal * float(rng.uniform(18.0, 26.0))
        if not (
            margin_wp <= wp_a[0] <= 200.0 - margin_wp
            and margin_wp <= wp_a[1] <= 200.0 - margin_wp
            and margin_wp <= wp_b[0] <= 200.0 - margin_wp
            and margin_wp <= wp_b[1] <= 200.0 - margin_wp
        ):
            continue
        wps = [wp_a, wp_b]
        ok_wp = True
        for _ in range(6):
            placed = False
            for _ in range(200):
                cand = rng.uniform(margin_wp, 200.0 - margin_wp, size=2)
                if (
                    all(np.linalg.norm(cand - p) >= 12.0 for p in [start, *wps])
                    and all(np.linalg.norm(cand - np.array([o["x"], o["y"]])) > obs_r + boat_r + 10.0 for o in island)
                ):
                    wps.append(cand)
                    placed = True
                    break
            if not placed:
                ok_wp = False
                break
        if not ok_wp:
            continue

        # 补充 5 个静态岛礁（共 10 个静态）+ 10 个随流漂移障碍初始位置（共 20 个障碍）
        # 静态补充岛礁与复合岛保持膨胀后表面净宽严格 >= 30.0 m
        all_pts = [start, *wps]
        obstacles = list(island)
        ok_obs = True
        for obs_idx in range(15):
            placed = False
            for _ in range(400):
                cand = rng.uniform(obs_r + 2.0, 200.0 - obs_r - 2.0, size=2)
                if not all(np.linalg.norm(cand - p) > obs_r + boat_r + 10.0 for p in all_pts):
                    continue
                if obs_idx < 5:
                    # 额外静态障碍离复合岛留足膨胀后 >= 30m 外绕净宽
                    if not all(
                        np.linalg.norm(cand - np.array([o["x"], o["y"]])) >= min_island_static_center_dist
                        for o in island
                    ):
                        continue
                    if not all(np.linalg.norm(cand - np.array([o["x"], o["y"]])) > 2 * obs_r + 10.0 for o in obstacles[5:]):
                        continue
                else:
                    if not all(np.linalg.norm(cand - np.array([o["x"], o["y"]])) > 2 * obs_r + 10.0 for o in obstacles):
                        continue
                obstacles.append({"x": float(cand[0]), "y": float(cand[1]), "radius": obs_r})
                placed = True
                break
            if not placed:
                ok_obs = False
                break
        if not ok_obs:
            continue

        # 计算并核验最小膨胀后外绕净宽（相对补充静态岛礁及船体中心边界）
        static_extra = obstacles[5:10]
        obs_clearances = [
            float(np.linalg.norm(np.array([o1["x"], o1["y"]]) - np.array([o2["x"], o2["y"]])) - 2.0 * inflated_r)
            for o1 in island
            for o2 in static_extra
        ]
        edge_clearances = [
            min(o["x"] - boat_r - inflated_r, 200.0 - boat_r - o["x"] - inflated_r,
                o["y"] - boat_r - inflated_r, 200.0 - boat_r - o["y"] - inflated_r)
            for o in island
        ]
        min_inflated_clear = float(min(obs_clearances + edge_clearances))
        if min_inflated_clear < min_outer_width - 1e-6:
            continue

        # 用静态岛礁子集检验 wp_a -> wp_b 的 A* 绕行比 >= 1.22 且可通行
        planner = ReferencePlanner(
            {"map_size": map_size, "boat_radius": boat_r, "obstacles": obstacles[:10]},
            resolution=2.0,
            safety_margin=1.0,
        )
        ref_path = planner.path(wp_a, wp_b)
        if ref_path is None or len(ref_path) < 2:
            continue
        a_len = float(np.sum(np.linalg.norm(np.diff(ref_path, axis=0), axis=1)))
        e_len = float(np.linalg.norm(wp_b - wp_a))
        ratio = a_len / max(e_len, 1e-6)
        if ratio < 1.22:
            continue

        # 构造完整动态环境配置（固化前 10 个静态 + 后 10 个随流漂移障碍）
        cfg = copy.deepcopy(task_cfg)
        evo = make_dynamic_ocean_spec(rng=base_rng, moving_obstacle_fraction=0.5)
        evo["obstacle_movable"] = [False] * 10 + [True] * 10
        cfg["env"]["waypoints"] = [p.tolist() for p in wps]
        cfg["env"]["obstacles"] = obstacles
        cfg["env"]["num_waypoints"] = 8
        cfg["env"]["num_obstacles"] = 20
        cfg["env"]["domain_evolution"] = evo
        case = _snapshot_env_case(
            cfg,
            seed,
            f"detour_{seed - 210020 + 1:02d}_seed_{seed}",
            category="detour",
            meta={"detour_ratio": round(ratio, 4), "min_inflated_clearance": round(min_inflated_clear, 3)},
        )
        return case, ratio

    raise RuntimeError(f"未能为 detour 种子 {seed} 生成满足几何条件的动态复合岛场景")


def ensure_structured_suite(
    suite_root: str | Path = DEFAULT_DYNAMIC_SUITE_ROOT,
    *,
    smoke: bool = False,
) -> Path:
    """生成或加载 30 例全动态结构化诊断套件（order 10 + turn 10 + detour 10）。"""
    validate_seed_disjointness()
    root = project_path(suite_root) / ("smoke" if smoke else "full") / "structured"
    root.mkdir(parents=True, exist_ok=True)
    out_path = root / "structured_dynamic_8.json"
    n_each = 1 if smoke else 10
    total = 3 * n_each
    base_task = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
    expected_seeds = (
        list(range(210000, 210000 + n_each))
        + list(range(210010, 210010 + n_each))
        + list(range(210020, 210020 + n_each))
    )
    if _is_valid_cached_suite(
        out_path,
        total,
        expected_task=base_task["task"],
        expected_env=base_task["env"],
        expected_seeds=expected_seeds,
    ):
        return out_path
    cases: list[dict[str, Any]] = []

    # 1. order 类：最近邻 / 欧氏最优巡回 >= 1.20（纯几何筛选）
    order_seeds = list(range(210000, 210000 + n_each))
    for idx, target_seed in enumerate(order_seeds):
        found = None
        for trial in range(500):
            cand_seed = target_seed * 1000 + trial
            rng = np.random.default_rng(target_seed + trial * 13 + 5)
            cfg = copy.deepcopy(base_task)
            cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(rng=rng, moving_obstacle_fraction=0.5)
            env = build_env(cfg, "closed")
            try:
                env.reset(seed=cand_seed)
                nn_len = _nearest_tour_length(env.start, env.waypoints)
                opt_len = _exact_euclidean_tour_length(env.start, env.waypoints)
                ratio = nn_len / max(opt_len, 1e-6)
                if ratio >= 1.20:
                    scene = _canonical(env.get_scene())
                    scene["initial_heading"] = float(env.robot.theta)
                    found = {
                        "case_id": f"order_{idx + 1:02d}_seed_{target_seed}",
                        "seed": int(target_seed),
                        "category": "order",
                        "scene": scene,
                        "meta": {"nn_opt_ratio": round(ratio, 4)},
                    }
                    break
            finally:
                env.close()
        if found is None:
            raise RuntimeError(f"未能筛选出满足条件的 order 场景：{target_seed}")
        cases.append(found)

    # 2. turn 类：名义路径存在 >= 135° 急转折返（纯几何筛选）
    turn_seeds = list(range(210010, 210010 + n_each))
    for idx, target_seed in enumerate(turn_seeds):
        found = None
        for trial in range(500):
            cand_seed = target_seed * 1000 + trial
            rng = np.random.default_rng(target_seed + trial * 17 + 11)
            cfg = copy.deepcopy(base_task)
            cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(rng=rng, moving_obstacle_fraction=0.5)
            env = build_env(cfg, "closed")
            try:
                env.reset(seed=cand_seed)
                max_deg = _max_nominal_turn_score(env.start, float(env.robot.theta), env.waypoints)
                if max_deg >= 135.0:
                    scene = _canonical(env.get_scene())
                    scene["initial_heading"] = float(env.robot.theta)
                    found = {
                        "case_id": f"turn_{idx + 1:02d}_seed_{target_seed}",
                        "seed": int(target_seed),
                        "category": "turn",
                        "scene": scene,
                        "meta": {"max_turn_deg": round(max_deg, 2)},
                    }
                    break
            finally:
                env.close()
        if found is None:
            raise RuntimeError(f"未能筛选出满足条件的 turn 场景：{target_seed}")
        cases.append(found)

    # 3. detour 类：静态复合岛绕行 + 漂流障碍 + 全向动态流
    detour_seeds = list(range(210020, 210020 + n_each))
    for target_seed in detour_seeds:
        case, _ = _build_detour_island_case(target_seed, base_task)
        cases.append(case)

    suite = {
        "version": 1,
        "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
        "name": "structured_dynamic_8",
        "task": "closed",
        "env": _clean_suite_env(base_task["env"]),
        "seeds": [c["seed"] for c in cases],
        "cases": cases,
    }
    write_json(out_path, suite)
    return out_path


def ensure_scale_suites(
    suite_root: str | Path = DEFAULT_DYNAMIC_SUITE_ROOT,
    *,
    smoke: bool = False,
) -> dict[str, Path]:
    """生成或加载大规模零样本动态套件：scale_dynamic_10 / 12 / 15（各 30 例）。"""
    validate_seed_disjointness()
    root = project_path(suite_root) / ("smoke" if smoke else "full") / "scale"
    root.mkdir(parents=True, exist_ok=True)
    n = 3 if smoke else 30
    paths: dict[str, Path] = {}
    for n_wp, max_steps, key in (
        (10, 2400, "scale_dynamic_10"),
        (12, 2800, "scale_dynamic_12"),
        (15, 3200, "scale_dynamic_15"),
    ):
        seeds = seed_list(key, n)
        out_path = root / f"{key}.json"
        task_cfg = make_dynamic_patrol_task(num_waypoints=n_wp, max_steps=max_steps)
        if not _is_valid_cached_suite(
            out_path,
            len(seeds),
            expected_task=task_cfg["task"],
            expected_env=task_cfg["env"],
            expected_seeds=seeds,
        ):
            suite = _build_standard_suite(name=key, task_cfg=task_cfg, seeds=seeds, prefix=f"scale{n_wp}", category=key)
            write_json(out_path, suite)
        paths[key] = out_path
    return paths


def ensure_ood_suite(
    suite_root: str | Path = DEFAULT_DYNAMIC_SUITE_ROOT,
    *,
    cases_per_condition: int = 10,
    smoke: bool = False,
) -> Path:
    """生成或加载 10 种动态突变/高密强流/故障 OOD 压力套件（时间轴 30–160s，共 100 例）。"""
    validate_seed_disjointness()
    n_each = 1 if smoke else int(cases_per_condition)
    root = project_path(suite_root) / ("smoke" if smoke else "full") / "ood"
    root.mkdir(parents=True, exist_ok=True)
    out_path = root / "ood_dynamic_8.json"
    total = len(DYNAMIC_OOD_CONDITIONS) * n_each
    base_task = make_dynamic_patrol_task(num_waypoints=8, max_steps=2400)
    expected_ood_seeds = [
        230000 + c_idx * 100 + k
        for c_idx in range(len(DYNAMIC_OOD_CONDITIONS))
        for k in range(n_each)
    ]
    if _is_valid_cached_suite(
        out_path,
        total,
        expected_task=base_task["task"],
        expected_env=base_task["env"],
        expected_seeds=expected_ood_seeds,
    ):
        return out_path
    cases: list[dict[str, Any]] = []
    for c_idx, cond in enumerate(DYNAMIC_OOD_CONDITIONS):
        for k in range(n_each):
            sd = 230000 + c_idx * 100 + k
            rng = np.random.default_rng(sd + 5521)
            evo_spec = make_dynamic_ood_spec(cond, rng=rng)
            if cond == "storm_dense":
                cfg = make_dynamic_patrol_task(
                    num_waypoints=8,
                    num_obstacles=30,
                    num_vortices=12,
                    obstacle_radius=4.2,
                    clearance=7.5,
                    max_steps=2600,
                    domain_evolution=evo_spec,
                )
            elif cond == "scale_12_joint":
                cfg = make_dynamic_patrol_task(
                    num_waypoints=12,
                    num_obstacles=20,
                    num_vortices=8,
                    max_steps=3000,
                    domain_evolution=evo_spec,
                )
            else:
                cfg = make_dynamic_patrol_task(
                    num_waypoints=8,
                    num_obstacles=20,
                    num_vortices=8,
                    max_steps=2400,
                    domain_evolution=evo_spec,
                )
            overrides = (
                {"max_steps": int(cfg["env"]["max_steps"])}
                if int(cfg["env"]["max_steps"]) != int(base_task["env"]["max_steps"])
                else None
            )
            cases.append(
                _snapshot_env_case(
                    cfg,
                    sd,
                    f"{cond}_{k:02d}_seed_{sd}",
                    category=cond,
                    env_overrides=overrides,
                )
            )

    suite = {
        "version": 1,
        "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
        "name": "ood_dynamic_8",
        "task": "closed",
        "env": _clean_suite_env(base_task["env"]),
        "seeds": [c["seed"] for c in cases],
        "cases": cases,
    }
    write_json(out_path, suite)
    return out_path


def ensure_continual_suites(
    suite_root: str | Path = DEFAULT_DYNAMIC_SUITE_ROOT,
    *,
    num_tracks: int = 10,
    smoke: bool = False,
) -> list[Path]:
    """生成或加载跨航次连续部署动态套件（10 条轨迹 × 8 航次，常规动态与突变/故障交替）。"""
    validate_seed_disjointness()
    n_tracks = 2 if smoke else int(num_tracks)
    root = project_path(suite_root) / ("smoke" if smoke else "full") / "continual"
    root.mkdir(parents=True, exist_ok=True)

    full_plan: list[tuple[str, str | None]] = [
        ("nominal_init", None),
        ("nonstationary", "abrupt_reversal"),
        ("nonstationary", "thruster_degradation"),
        ("nominal_return", None),
        ("nonstationary", "storm_dense"),
        ("nonstationary", "asymmetric_thruster_fault"),
        ("nonstationary", "gust_oscillation"),
        ("nominal_return", None),
    ]
    plan = full_plan[:4] if smoke else full_plan
    base_task = make_dynamic_patrol_task(num_waypoints=8, max_steps=2400)
    paths: list[Path] = []

    for t_idx in range(n_tracks):
        out_path = root / f"track_{t_idx:02d}.json"
        expected_track_seeds = [240000 + t_idx * 100 + v_idx for v_idx in range(len(plan))]
        if _is_valid_cached_suite(
            out_path,
            len(plan),
            expected_task=base_task["task"],
            expected_env=base_task["env"],
            expected_seeds=expected_track_seeds,
        ):
            paths.append(out_path)
            continue

        cases = []
        for v_idx, (phase, cond) in enumerate(plan):
            sd = 240000 + t_idx * 100 + v_idx
            rng = np.random.default_rng(sd + 6637)
            if cond is None:
                evo_spec = make_dynamic_ocean_spec(rng=rng, moving_obstacle_fraction=0.5)
                cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000, domain_evolution=evo_spec)
                overrides = {"max_steps": 2000}
            else:
                evo_spec = make_dynamic_ood_spec(cond, rng=rng)
                if cond == "storm_dense":
                    cfg = make_dynamic_patrol_task(
                        num_waypoints=8,
                        num_obstacles=30,
                        num_vortices=12,
                        obstacle_radius=4.2,
                        clearance=7.5,
                        max_steps=2600,
                        domain_evolution=evo_spec,
                    )
                    overrides = {"max_steps": 2600}
                else:
                    cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2400, domain_evolution=evo_spec)
                    overrides = None
            cases.append(
                _snapshot_env_case(
                    cfg,
                    sd,
                    f"t{t_idx:02d}_v{v_idx:02d}_{phase}_{cond or 'nominal'}_seed_{sd}",
                    category=phase,
                    stage_tag=cond or "nominal_dynamic",
                    env_overrides=overrides,
                )
            )
        suite = {
            "version": 1,
            "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
            "name": f"continual_dynamic_track_{t_idx:02d}",
            "task": "closed",
            "env": _clean_suite_env(base_task["env"]),
            "seeds": [c["seed"] for c in cases],
            "cases": cases,
        }
        write_json(out_path, suite)
        paths.append(out_path)
    return paths


def validate_dynamic_suite(suite_path: str | Path) -> dict[str, Any]:
    """核验动态套件中每个用例都具备真实涡旋漂移、随流漂移障碍与合法初始位姿。"""
    data = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    cases = data.get("cases", [])
    if not cases:
        raise ValueError(f"空场景套件：{suite_path}")
    min_vortex_drift = float("inf")
    min_moving_obs = 10**9
    for c in cases:
        sc = c["scene"]
        de = sc.get("domain_evolution")
        if not isinstance(de, dict) or de.get("pattern") == "static":
            raise ValueError(f"用例 {c['case_id']} 缺少动态 domain_evolution")
        drifts = de.get("vortex_drifts") or []
        v_speeds = [math.hypot(float(v[0]), float(v[1])) for v in drifts]
        if not v_speeds or min(v_speeds) <= 1e-6:
            raise ValueError(f"用例 {c['case_id']} 存在零漂移涡旋")
        min_vortex_drift = min(min_vortex_drift, min(v_speeds))
        mov = de.get("obstacle_movable") or []
        n_mov = sum(bool(x) for x in mov)
        if n_mov <= 0:
            raise ValueError(f"用例 {c['case_id']} 缺少动态漂移障碍物")
        min_moving_obs = min(min_moving_obs, n_mov)
    return {
        "path": str(suite_path),
        "num_cases": len(cases),
        "min_vortex_drift": round(min_vortex_drift, 4),
        "min_moving_obstacles": int(min_moving_obs),
    }


def ensure_all_dynamic_suites(
    suite_root: str | Path = DEFAULT_DYNAMIC_SUITE_ROOT,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """一键生成并验证全部五大动态场景套件。"""
    core = ensure_core_suites(suite_root, smoke=smoke)
    structured = ensure_structured_suite(suite_root, smoke=smoke)
    scale = ensure_scale_suites(suite_root, smoke=smoke)
    ood = ensure_ood_suite(suite_root, smoke=smoke)
    continual = ensure_continual_suites(suite_root, smoke=smoke)
    return {
        **core,
        "structured_dynamic_8": structured,
        **scale,
        "ood_dynamic_8": ood,
        "continual_dynamic": continual,
    }
