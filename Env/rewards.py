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


def compute_learning_reward(native_reward, before_metrics=None, after_metrics=None, settings=None):
    """返回学习奖励及正幅值惩罚；不改原奖励、状态、指标或随机数。"""
    config = resolve_learning_reward(settings)
    native_reward = float(native_reward)
    energy_penalty = smoothness_penalty = 0.
    if config["profile"] == "legacy_plus_ecs":
        energy_penalty = config["energy_coefficient"] * _metric_delta(
            before_metrics, after_metrics, "energy_proxy")
        smoothness_penalty = config["smoothness_coefficient"] * _metric_delta(
            before_metrics, after_metrics, "path_smoothness")
    learning_reward = native_reward - energy_penalty - smoothness_penalty
    return learning_reward, {"native_reward": native_reward, "learning_reward": learning_reward,
                             "energy_penalty": energy_penalty, "smoothness_penalty": smoothness_penalty}
