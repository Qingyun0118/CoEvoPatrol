"""全动态海洋场景的核心任务模板（单航段预训练 + 闭环多目标巡航）。

所有任务统一采用全向随机连续动态海洋基座：
  - 初始背景流全向随机 [0, 2π)，幅值 [0.25, 0.65] m/s，持续平滑旋转 + 潮汐脉动 + 阵流（上限 1.25 m/s）；
  - 8 个 Rankine 涡旋全部开启平流漂移（0.12–0.25 m/s）与强度脉动；
  - 20 个障碍物 = 10 个静态岛礁 + 10 个随流漂移障碍（α ∈ [0.30, 0.50]，外生确定性预积分且避让目标安全圈）；
  - 闭环巡航起点固定 (5, 5)、初始艏向在 [0, π/2] 随机；单航段采用 random_leg + [0, 2π) 随机艏向。
"""

from __future__ import annotations

import copy
import math
from typing import Any

from Env.domain_evolution import make_dynamic_ocean_spec

from .seed_registry import seed_list

DEFAULT_DYNAMIC_SUITE_ROOT = "Results/shared_scenes/dynamic_v2"


def make_dynamic_ocean_template(*, moving_obstacle_fraction: float = 0.5) -> dict[str, Any]:
    """返回可放入训练/任务配置中的动态海洋模板字典（每回合 reset 自动采样随机相位与旋转方向）。"""
    spec = make_dynamic_ocean_spec(rng=None, moving_obstacle_fraction=moving_obstacle_fraction)
    spec["bg_rot_rate_range"] = [0.0020, 0.0045]
    spec["gust_phase"] = 0.0
    spec["bg_amp_osc_phase"] = 0.0
    return spec


def make_dynamic_single_leg_task(*, suite_root: str | None = None) -> dict[str, Any]:
    """构建动态单航段预训练任务（0 途径点开环 random_leg）。"""
    root = suite_root or f"{DEFAULT_DYNAMIC_SUITE_ROOT}/single_leg"
    return {
        "task": "open",
        "env": {
            "num_waypoints": 0,
            "num_obstacles": 20,
            "num_vortices": 8,
            "waypoints": None,
            "obstacles": None,
            "vortices": None,
            "map_size": [200.0, 200.0],
            "start": [5.0, 5.0],
            "goal": None,
            "closed_loop": False,
            "target_selection": "nearest_on_reach",
            "background_current": [0.35, 0.0],
            "random_background_current": {
                "speed_range": [0.25, 0.65],
                "angle_range": [0.0, float(2.0 * math.pi)],
            },
            "obstacle_radius": 4.0,
            "vortex_core_radius_range": [5.0, 8.0],
            "vortex_edge_speed_range": [1.0, 1.5],
            "clearance": 10.0,
            "max_sampling_attempts": 10000,
            "visit_radius": 3.0,
            "waypoint_boundary_clearance": 5.0,
            "max_steps": 2000,
            "sensor_range": 20.0,
            "max_objects": 5,
            "perception_noise": True,
            "timestep_penalty": -0.1,
            "progress_weight": 1.0,
            "waypoint_reward": 10.0,
            "goal_reward": 50.0,
            "collision_penalty": -50.0,
            "boundary_penalty": -1.0,
            "endpoint_sampling": {
                "mode": "random_leg",
                "probabilities": [0.5, 0.25, 0.25],
                "base": [5.0, 5.0],
            },
            "random_initial_heading": True,
            "domain_evolution": make_dynamic_ocean_template(moving_obstacle_fraction=0.5),
        },
        "evaluation": {
            "validation_seeds": seed_list("val_single_leg"),
            "test_seeds": seed_list("test_single_leg"),
            "suite_root": root,
        },
    }


def make_dynamic_patrol_task(
    *,
    num_waypoints: int = 8,
    num_obstacles: int = 20,
    num_vortices: int = 8,
    obstacle_radius: float = 4.0,
    clearance: float = 10.0,
    max_steps: int = 2000,
    moving_obstacle_fraction: float = 0.5,
    domain_evolution: dict[str, Any] | None = None,
    suite_root: str | None = None,
) -> dict[str, Any]:
    """构建动态闭环多目标巡航任务配置。"""
    root = suite_root or f"{DEFAULT_DYNAMIC_SUITE_ROOT}/patrol{int(num_waypoints)}"
    evo = (
        copy.deepcopy(domain_evolution)
        if domain_evolution is not None
        else make_dynamic_ocean_template(moving_obstacle_fraction=moving_obstacle_fraction)
    )
    return {
        "task": "closed",
        "env": {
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
            "background_current": [0.35, 0.0],
            "random_background_current": {
                "speed_range": [0.25, 0.65],
                "angle_range": [0.0, float(2.0 * math.pi)],
            },
            "initial_heading_range": [0.0, float(0.5 * math.pi)],
            "obstacle_radius": float(obstacle_radius),
            "vortex_core_radius_range": [5.0, 8.0],
            "vortex_edge_speed_range": [1.0, 1.5],
            "clearance": float(clearance),
            "max_sampling_attempts": 10000,
            "visit_radius": 3.0,
            "waypoint_boundary_clearance": 5.0,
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
            "domain_evolution": evo,
        },
        "evaluation": {
            "validation_seeds": seed_list("val_dynamic_8"),
            "test_seeds": seed_list("random_dynamic_8"),
            "suite_root": root,
        },
    }
