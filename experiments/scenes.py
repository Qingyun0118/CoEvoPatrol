"""共享评估布局的生成与恢复；缓存不随策略或训练阶段改变。"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import tempfile

from Env.env import USVEnv
from runtime import build_env, json_value, project_path


def _reject_constant(value):
    raise ValueError(f"场景缓存不能包含非有限值：{value}")


def _canonical(value):
    """统一元组/数组与 JSON 类型，同时拒绝 NaN 和无穷值。"""
    return json.loads(json.dumps(json_value(value), allow_nan=False))


_VERIFIED_ENV_KEYS = (
    "num_waypoints",
    "closed_loop",
    "max_steps",
    "map_size",
    "num_obstacles",
    "num_vortices",
    "obstacle_radius",
    "visit_radius",
    "sensor_range",
    "max_objects",
    "rigid_body_collision",
    "collision_damage_enabled",
    "collision_restitution",
    "collision_tangential_damping",
    "collision_yaw_impulse",
    "damage_base",
    "damage_velocity_coeff",
    "wall_damage_weight",
    "damage_cooldown",
    "damage_damping_gain",
    "paralysis_penalty",
)


def _usv_env_defaults() -> dict:
    sig = inspect.signature(USVEnv.__init__)
    return {
        k: _canonical(sig.parameters[k].default)
        for k in _VERIFIED_ENV_KEYS
        if k in sig.parameters
    }


def _is_dynamic_domain_evolution(de) -> bool:
    """判断 domain_evolution 字段是否启用了动态海况演化（非空字典且未显式 enabled=False）。"""
    return isinstance(de, dict) and bool(de) and bool(de.get("enabled", True))


def load_verified_suite(path, expected_task, expected_seeds, expected_env=None):
    """严格加载显式场景套件 JSON，校验任务模式、任务关键参数、逐例覆盖项、种子序列与快照完整性。"""
    suite_path = project_path(path)
    if not suite_path.is_file():
        raise FileNotFoundError(f"显式场景套件不存在：{suite_path}")
    suite = json.loads(suite_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if suite.get("task") != expected_task:
        raise ValueError(f"显式场景套件 task={suite.get('task')} 与预期 {expected_task} 不一致：{suite_path}")
    expected = [int(s) for s in expected_seeds]
    if not expected:
        raise ValueError("预期评估种子列表不能为空")
    cases = suite.get("cases", [])
    actual_seeds = [int(case["seed"]) for case in cases if "seed" in case]
    if (
        len(cases) != len(expected)
        or actual_seeds != expected
        or len({case.get("case_id") for case in cases}) != len(cases)
        or any("initial_heading" not in case.get("scene", {}) for case in cases)
    ):
        raise ValueError(
            f"显式场景套件种子或快照与配置不一致：{suite_path} "
            f"(期望 {len(expected)} 例首尾 {expected[0]}..{expected[-1]}，实际 {len(actual_seeds)} 例)"
        )
    if expected_env is not None:
        env_defaults = _usv_env_defaults()
        exp_env_c = _canonical(expected_env)
        suite_env = suite.get("env")
        if not isinstance(suite_env, dict):
            raise ValueError(f"显式场景套件缺少顶层 env 配置，无法核验任务一致性：{suite_path}")
        suite_env_c = _canonical(suite_env)
        for key in _VERIFIED_ENV_KEYS:
            exp_val = exp_env_c.get(key, env_defaults.get(key))
            suite_val = suite_env_c.get(key, env_defaults.get(key))
            if key in exp_env_c and suite_val != exp_val:
                raise ValueError(
                    f"显式场景套件任务参数 {key}={suite_val} 与预期 "
                    f"{exp_val} 不一致：{suite_path}"
                )
        exp_dyn = _is_dynamic_domain_evolution(exp_env_c.get("domain_evolution"))
        suite_dyn = _is_dynamic_domain_evolution(suite_env_c.get("domain_evolution"))
        if suite_dyn != exp_dyn:
            raise ValueError(
                f"显式场景套件动态海况配置 ({suite_dyn}) 与预期 ({exp_dyn}) 不一致：{suite_path}"
            )
        exp_n_wp = int(exp_env_c["num_waypoints"]) if "num_waypoints" in exp_env_c else None
        exp_closed = bool(exp_env_c["closed_loop"]) if "closed_loop" in exp_env_c else None
        exp_map = exp_env_c.get("map_size")
        for idx, case in enumerate(cases):
            overrides = case.get("env_overrides") or {}
            if not isinstance(overrides, dict):
                raise ValueError(f"显式场景套件第 {idx} 例 env_overrides 非字典：{suite_path}")
            scene = case.get("scene") or {}
            if not isinstance(scene, dict):
                raise ValueError(f"显式场景套件第 {idx} 例 scene 非字典：{suite_path}")
            # 合并后的有效环境参数（suite.env <- env_overrides <- scene）必须与预期完全一致，防止单例 scene 绕过校验
            effective = {**env_defaults, **suite_env_c, **_canonical(overrides), **_canonical(scene)}
            for key in _VERIFIED_ENV_KEYS:
                exp_val = exp_env_c.get(key, env_defaults.get(key))
                if (key in exp_env_c or key in overrides or key in scene) and effective.get(key) != exp_val:
                    raise ValueError(
                        f"显式场景套件第 {idx} 例有效参数 {key}={effective.get(key)} "
                        f"与预期 {exp_val} 不一致：{suite_path}"
                    )
            if "domain_evolution" in overrides:
                ov_dyn = _is_dynamic_domain_evolution(overrides.get("domain_evolution"))
                if ov_dyn != exp_dyn:
                    raise ValueError(
                        f"显式场景套件第 {idx} 例 env_overrides.domain_evolution 动态模式不一致：{suite_path}"
                    )
            if exp_n_wp is not None and len(scene.get("waypoints", [])) != exp_n_wp:
                raise ValueError(
                    f"显式场景套件第 {idx} 例途径点数 {len(scene.get('waypoints', []))} "
                    f"与预期 {exp_n_wp} 不一致：{suite_path}"
                )
            if exp_closed is not None and "closed_loop" in scene and bool(scene["closed_loop"]) != exp_closed:
                raise ValueError(
                    f"显式场景套件第 {idx} 例 closed_loop={scene['closed_loop']} "
                    f"与预期 {exp_closed} 不一致：{suite_path}"
                )
            if exp_map is not None and "map_size" in scene and _canonical(scene["map_size"]) != exp_map:
                raise ValueError(
                    f"显式场景套件第 {idx} 例 map_size={scene['map_size']} 与预期 {exp_map} 不一致：{suite_path}"
                )
            scene_dyn = _is_dynamic_domain_evolution(scene.get("domain_evolution"))
            if scene_dyn != exp_dyn:
                raise ValueError(
                    f"显式场景套件第 {idx} 例场景动态海况 ({scene_dyn}) 与预期 ({exp_dyn}) 不一致：{suite_path}"
                )
    return suite


def load_or_create_suite(task_config, seeds, path):
    """按完整任务配置读取缓存；path=None 时仅在内存生成。"""
    requested = _canonical({"task": task_config["task"], "env": task_config["env"],
                            "seeds": [int(seed) for seed in seeds]})
    if not requested["seeds"]:
        raise ValueError("评估种子列表不能为空")
    suite_path = None if path is None else project_path(path)
    if suite_path is not None and suite_path.exists():
        suite = json.loads(suite_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
        if suite.get("version") != 1 or any(suite.get(key) != value for key, value in requested.items()):
            raise ValueError(f"共享评估缓存配置与请求不一致：{suite_path}")
        cases = suite.get("cases", [])
        if (len(cases) != len(requested["seeds"])
                or [case.get("seed") for case in cases] != requested["seeds"]
                or len({case.get("case_id") for case in cases}) != len(cases)
                or any("initial_heading" not in case.get("scene", {}) for case in cases)):
            raise ValueError(f"共享评估缓存缺少完整回合快照：{suite_path}")
        return suite

    suite = {"version": 1, **requested, "cases": []}
    env = build_env(requested, requested["task"])
    try:
        for index, seed in enumerate(requested["seeds"]):
            env.reset(seed=seed)
            scene = _canonical(env.get_scene())
            scene["initial_heading"] = float(env.robot.theta)
            suite["cases"].append({"case_id": f"case_{index:03d}_seed_{seed}",
                                   "seed": seed, "scene": scene})
    finally:
        env.close()
    suite = _canonical(suite)
    if suite_path is not None:
        suite_path.parent.mkdir(parents=True, exist_ok=True)
        # 三个独立入口可同时启动；原子替换避免另一进程读到半份 JSON。
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=suite_path.parent,
                                             prefix=suite_path.name + ".", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(suite, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
            os.replace(temporary, suite_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return suite
