"""高层目标决策器统一工厂；仅调度外部对比基线（以及未来新增自研决策器），不改写环境动力学。"""

from __future__ import annotations

import copy
from typing import Any

from .coevo import COEVO_STRATEGIES
from .external import EXTERNAL_NEURAL_STRATEGIES, EXTERNAL_TRADITIONAL_STRATEGIES


def resolve_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """校验并规范化高层决策配置；未指定时默认使用环境内置最近邻。"""
    settings = copy.deepcopy(config or {"strategy": "nearest"})
    if not isinstance(settings, dict):
        raise ValueError("decision 必须是字典")
    strategy = settings.get("strategy", "nearest")
    if strategy == "nearest":
        return {"strategy": "nearest"}
    if strategy in EXTERNAL_TRADITIONAL_STRATEGIES:
        from .external.traditional import resolve_traditional_config

        return resolve_traditional_config(settings)
    if strategy in EXTERNAL_NEURAL_STRATEGIES:
        from .external.neural_selectors import resolve_external_neural_config

        return resolve_external_neural_config(settings)
    if strategy in COEVO_STRATEGIES:
        from .coevo import resolve_coevo_config

        return resolve_coevo_config(settings)
    raise ValueError(f"未知决策策略：{strategy}")


def make_selector(config: dict[str, Any] | None = None):
    """构建高层目标选择器；nearest 返回 None 以直接沿用环境原生最近邻逻辑。"""
    resolved = resolve_config(config)
    strategy = resolved["strategy"]
    if strategy == "nearest":
        return None
    if strategy in EXTERNAL_TRADITIONAL_STRATEGIES:
        from .external.traditional import ExternalTraditionalSelector

        return ExternalTraditionalSelector(resolved)
    if strategy in EXTERNAL_NEURAL_STRATEGIES:
        from .external.neural_selectors import ExternalNeuralSelector

        return ExternalNeuralSelector(resolved)
    if strategy in COEVO_STRATEGIES:
        from .coevo import CoEvoDreamSelector

        return CoEvoDreamSelector(resolved)
    raise ValueError(f"未知决策策略：{strategy}")


__all__ = ["make_selector", "resolve_config"]
