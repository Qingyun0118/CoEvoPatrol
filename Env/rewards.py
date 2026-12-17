"""保留环境原奖励，仅为学习过程附加真实能耗与航迹平滑度增量惩罚。"""

from __future__ import annotations

import math


def resolve_learning_reward(settings=None):
    """旧调用默认原奖励；新配置的系数分别以N·s和rad²指标增量计罚。"""
    settings = {} if settings is None else settings
    if not isinstance(settings, dict):
        raise ValueError("learning_reward必须为配置字典")
    profile = settings.get("profile", "legacy")
    if profile not in ("legacy", "legacy_plus_ecs"):
        raise ValueError("未知learning_reward profile")
    result = {"profile": profile, "energy_coefficient": 0., "smoothness_coefficient": 0.}
    if profile == "legacy_plus_ecs":
        for name in ("energy_coefficient", "smoothness_coefficient"):
            value = float(settings.get(name, 0.))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name}必须为有限非负数")
            result[name] = value
    if settings.get("sustained_collision_penalty") is not None:
        val = float(settings["sustained_collision_penalty"])
        if not math.isfinite(val) or val > 0:
            raise ValueError("sustained_collision_penalty必须为有限非正数")
        result["sustained_collision_penalty"] = val
    if settings.get("damage_coefficient") is not None:
        d_val = float(settings["damage_coefficient"])
        if not math.isfinite(d_val) or d_val < 0:
            raise ValueError("damage_coefficient必须为有限非负数")
        if d_val > 0:
            result["damage_coefficient"] = d_val
    return result


def _metric_delta(before, after, name):
    """指标必须来自同一回合相邻控制步；不重算环境物理子步指标。"""
    try:
        first, last = float(before[name]), float(after[name])
    except (TypeError, KeyError, ValueError) as error:
        raise ValueError(f"学习奖励缺少有效的{name}累计指标") from error
    if not math.isfinite(first) or not math.isfinite(last) or min(first, last) < 0:
        raise ValueError(f"{name}累计指标必须为有限非负数")
    if last < first:
        raise ValueError(f"{name}累计指标回退，不能跨reset计算学习奖励")
    return last - first


def compute_learning_reward(
    native_reward,
    before_metrics=None,
    after_metrics=None,
    settings=None,
    *,
    prev_step_collision: bool = False,
    native_collision_penalty: float = -50.0,
):
    """返回学习奖励及正幅值惩罚；不改原奖励、状态、指标或随机数。"""
    config = resolve_learning_reward(settings)
    native_reward = float(native_reward)
    energy_penalty = smoothness_penalty = damage_penalty = 0.
    collision_relief = 0.
    if config["profile"] == "legacy_plus_ecs":
        energy_penalty = config["energy_coefficient"] * _metric_delta(
            before_metrics, after_metrics, "energy_proxy")
        smoothness_penalty = config["smoothness_coefficient"] * _metric_delta(
            before_metrics, after_metrics, "path_smoothness")
    damage_coef = float(config.get("damage_coefficient", 0.0))
    if damage_coef > 0.0:
        if isinstance(after_metrics, dict) and "step_damage" in after_metrics:
            d_delta = max(0.0, float(after_metrics["step_damage"]))
        else:
            d_delta = _metric_delta(before_metrics, after_metrics, "damage")
        damage_penalty = damage_coef * d_delta
    sustained = config.get("sustained_collision_penalty")
    if (
        sustained is not None
        and bool(prev_step_collision)
        and isinstance(after_metrics, dict)
        and bool(after_metrics.get("step_collision", False))
    ):
        # 首次接触保留原生 -50 强惩罚，连续粘连步按 sustained_collision_penalty 替代以防 Critic 坍塌
        collision_relief = float(sustained) - float(native_collision_penalty)
    learning_reward = native_reward - energy_penalty - smoothness_penalty - damage_penalty + collision_relief
    return learning_reward, {"native_reward": native_reward, "learning_reward": learning_reward,
                             "energy_penalty": energy_penalty, "smoothness_penalty": smoothness_penalty,
                             "damage_penalty": damage_penalty, "collision_relief": collision_relief}
