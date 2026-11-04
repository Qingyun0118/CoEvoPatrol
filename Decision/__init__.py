"""目标决策与控制策略分离；本包不改变环境的动力学或奖励。"""

from .heuristic import DEFAULT_SETTINGS, estimate_leg, make_selector, resolve_config

__all__ = ["DEFAULT_SETTINGS", "estimate_leg", "make_selector", "resolve_config"]
