"""非平稳时空海洋主实验、10 种 OOD 压力测试与长时连续部署固定场景快照缓存生成。

严格隔离随机种子段，避免与历史训练/验证/测试及能力模型采样种子重叠：
  - 主实验 4 套纯时空海洋演化（gradual / sudden / joint / recurrent）：600000+
  - 10 种异质 OOD 综合压力工况：610000+
  - 长时连续部署多航次往复序列：620000+
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from Env.domain_evolution import (
    OOD_CONDITIONS,
    make_marine_evolution_spec,
    make_ood_evolution_spec,
)
from runtime import build_env, json_value, project_path, write_json

DEFAULT_SUITE_ROOT = "Results/shared_scenes/nonstationary"
MAIN_MARINE_PATTERNS = ("gradual", "sudden", "joint", "recurrent")


def _base_patrol_env_config(
    *,
    num_waypoints: int = 8,
    num_obstacles: int = 20,
    num_vortices: int = 8,
    obstacle_radius: float = 4.0,
    clearance: float = 10.0,
    max_steps: int = 2200,
    domain_evolution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "num_waypoints": int(num_waypoints),
        "num_obstacles": int(num_obstacles),
        "num_vortices": int(num_vortices),
        "waypoints": None,
        "obstacles": None,
        "vortices": None,
        "map_size": [200.0, 200.0],
        "start": [5.0, 5.0],
        "goal": None,
        "closed_loop": True,
        "target_selection": "nearest_on_reach",
        "background_current": [0.2, 0.1],
        "obstacle_radius": float(obstacle_radius),
        "vortex_core_radius_range": [5.0, 8.0],
        "vortex_edge_speed_range": [1.0, 1.5],
        "clearance": float(clearance),
        "waypoint_boundary_clearance": 5.0,
        "max_sampling_attempts": 10000,
        "visit_radius": 3.0,
        "max_steps": int(max_steps),
        "sensor_range": 20.0,
        "max_objects": 5,
        "perception_noise": True,
        "timestep_penalty": -0.1,
        "progress_weight": 1.0,
        "waypoint_reward": 10.0,
        "goal_reward": 50.0,
        "collision_penalty": -50.0,
        "boundary_penalty": -1.0,
        "domain_evolution": copy.deepcopy(domain_evolution),
    }


def _generate_fixed_suite(
    *,
    suite_name: str,
    env_cfg: dict[str, Any],
    seeds: list[int],
    case_prefix: str,
    category: str | None = None,
) -> dict[str, Any]:
    cases = []
    for idx, seed in enumerate(seeds):
        env = build_env({"task": "closed", "env": env_cfg}, "closed")
        try:
            env.reset(seed=int(seed))
            scene = json_value(env.get_scene())
        finally:
            env.close()
        item = {
            "case_id": f"{case_prefix}_{idx:03d}_seed_{int(seed)}",
            "seed": int(seed),
            "scene": scene,
        }
        if category is not None:
            item["category"] = str(category)
        cases.append(item)
    return {
        "version": 1,
        "name": suite_name,
        "task": "closed",
        "env": json_value(env_cfg),
        "seeds": [int(s) for s in seeds],
        "cases": cases,
    }


def _load_or_build(path: Path, expected_count: int, builder, *, expected_version: int = 1) -> tuple[Path, dict[str, Any]]:
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if len(data.get("cases", [])) == expected_count and int(data.get("version", 1)) == int(expected_version):
            return path, data
    suite = builder()
    write_json(path, suite)
    return path, suite


def ensure_main_marine_suites(
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    *,
    num_cases: int = 30,
    smoke: bool = False,
) -> dict[str, Path]:
    """生成并缓存主实验 4 套纯时空海洋演化固定场景套件。"""
    n = min(int(num_cases), 3) if smoke else int(num_cases)
    root = project_path(suite_root) / ("smoke" if smoke else "full") / "main"
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    base_seeds = {"gradual": 600000, "sudden": 601000, "joint": 602000, "recurrent": 603000}
    for pattern in MAIN_MARINE_PATTERNS:
        seeds = [base_seeds[pattern] + i for i in range(n)]
        evo_spec = make_marine_evolution_spec(pattern)
        env_cfg = _base_patrol_env_config(domain_evolution=evo_spec, max_steps=2400)
        out_path = root / f"{pattern}.json"
        _load_or_build(
            out_path,
            n,
            lambda p=pattern, cfg=env_cfg, s=seeds: _generate_fixed_suite(
                suite_name=f"marine_{p}",
                env_cfg=cfg,
                seeds=s,
                case_prefix=p,
                category=p,
            ),
        )
        paths[pattern] = out_path
    return paths


def ensure_ood_suite(
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    *,
    cases_per_condition: int = 10,
    smoke: bool = False,
) -> Path:
    """生成并缓存 10 种异质 OOD 综合压力测试套件（合计 10 × cases_per_condition 回合）。"""
    n_each = 1 if smoke else int(cases_per_condition)
    root = project_path(suite_root) / ("smoke" if smoke else "full") / "ood"
    root.mkdir(parents=True, exist_ok=True)
    out_path = root / "ood_10.json"
    total = len(OOD_CONDITIONS) * n_each

    def _build() -> dict[str, Any]:
        cases = []
        base_env = _base_patrol_env_config(max_steps=2600)
        for c_idx, cond in enumerate(OOD_CONDITIONS):
            evo_spec = make_ood_evolution_spec(cond)
            if cond == "dense_nonstationary":
                cfg = _base_patrol_env_config(
                    num_waypoints=8, num_obstacles=30, num_vortices=11,
                    obstacle_radius=4.2, clearance=7.6, max_steps=2600,
                    domain_evolution=evo_spec,
                )
            elif cond == "scale_12_joint":
                cfg = _base_patrol_env_config(
                    num_waypoints=12, num_obstacles=20, num_vortices=8,
                    max_steps=3000, domain_evolution=evo_spec,
                )
            else:
                cfg = _base_patrol_env_config(max_steps=2600, domain_evolution=evo_spec)
            for k in range(n_each):
                seed = 610000 + c_idx * 100 + k
                env = build_env({"task": "closed", "env": cfg}, "closed")
                try:
                    env.reset(seed=seed)
                    scene = json_value(env.get_scene())
                finally:
                    env.close()
                case_entry = {
                    "case_id": f"{cond}_{k:02d}_seed_{seed}",
                    "seed": int(seed),
                    "category": cond,
                    "scene": scene,
                }
                if int(cfg["max_steps"]) != int(base_env["max_steps"]):
                    case_entry["env_overrides"] = {"max_steps": int(cfg["max_steps"])}
                cases.append(case_entry)
        return {
            "version": 2,
            "name": "ood_10",
            "task": "closed",
            "env": json_value(base_env),
            "seeds": [c["seed"] for c in cases],
            "cases": cases,
        }

    _load_or_build(out_path, total, _build, expected_version=2)
    return out_path


def ensure_continual_patrol_suites(
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    *,
    num_tracks: int = 10,
    smoke: bool = False,
) -> list[Path]:
    """生成并缓存长时连续部署多航次往复序列套件（专门评估持续适应增益与旧域遗忘）。

    每条轨迹包含 10 个按顺序连续执行的航次（smoke 模式 6 航次）：
      [nominal_0, nominal_1, mild, severe, nominal_ret1, sudden, severe_ood, nominal_ret2, recurrent, nominal_ret3]
    其中多个穿插的 nominal 航次严格用于在恶劣非平稳航次之后量化旧域遗忘（Old-Domain Forgetting）。
    """
    n_tracks = 2 if smoke else int(num_tracks)
    root = project_path(suite_root) / ("smoke" if smoke else "full") / "continual"
    root.mkdir(parents=True, exist_ok=True)

    full_schedule: list[tuple[str, str, dict[str, Any] | None]] = [
        ("ep00_nom_init", "nominal_init", None),
        ("ep01_nom_base", "nominal_init", None),
        ("ep02_mild", "nonstationary", make_marine_evolution_spec("gradual", severity_scale=0.85)),
        ("ep03_severe", "nonstationary", make_marine_evolution_spec("joint", severity_scale=1.15)),
        ("ep04_nom_ret1", "nominal_return", None),
        ("ep05_sudden", "nonstationary", make_marine_evolution_spec("sudden", severity_scale=1.10)),
        ("ep06_ood_deg", "nonstationary", make_ood_evolution_spec("thruster_degradation")),
        ("ep07_nom_ret2", "nominal_return", None),
        ("ep08_recurrent", "nonstationary", make_marine_evolution_spec("recurrent", severity_scale=1.10)),
        ("ep09_nom_ret3", "nominal_return", None),
    ]
    schedule = full_schedule[:6] if smoke else full_schedule

    paths: list[Path] = []
    for t_idx in range(n_tracks):
        out_path = root / f"track_{t_idx:02d}.json"

        def _build(track_id=t_idx) -> dict[str, Any]:
            base_env = _base_patrol_env_config(max_steps=2400)
            cases = []
            for ep_idx, (ep_tag, phase, evo_spec) in enumerate(schedule):
                seed = 620000 + track_id * 100 + ep_idx
                cfg = _base_patrol_env_config(max_steps=2400, domain_evolution=evo_spec)
                env = build_env({"task": "closed", "env": cfg}, "closed")
                try:
                    env.reset(seed=seed)
                    scene = json_value(env.get_scene())
                finally:
                    env.close()
                cases.append({
                    "case_id": f"t{track_id:02d}_{ep_tag}_seed_{seed}",
                    "seed": int(seed),
                    "category": phase,
                    "stage_tag": ep_tag,
                    "scene": scene,
                })
            return {
                "version": 1,
                "name": f"continual_track_{track_id:02d}",
                "task": "closed",
                "env": json_value(base_env),
                "seeds": [c["seed"] for c in cases],
                "cases": cases,
            }

        _load_or_build(out_path, len(schedule), _build)
        paths.append(out_path)
    return paths


def ensure_all_nonstationary_suites(
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """一键确保全部非平稳主实验、OOD 与长时连续部署套件存在。"""
    return {
        "main": ensure_main_marine_suites(suite_root, smoke=smoke),
        "ood": ensure_ood_suite(suite_root, smoke=smoke),
        "continual": ensure_continual_patrol_suites(suite_root, smoke=smoke),
    }
