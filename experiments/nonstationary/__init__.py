"""非平稳时空海洋演化与部署期在线双向协同进化实验模块。"""

from .suites import (
    DEFAULT_SUITE_ROOT,
    MAIN_MARINE_PATTERNS,
    ensure_all_nonstationary_suites,
    ensure_continual_patrol_suites,
    ensure_main_marine_suites,
    ensure_ood_suite,
)

__all__ = [
    "DEFAULT_SUITE_ROOT",
    "MAIN_MARINE_PATTERNS",
    "ensure_all_nonstationary_suites",
    "ensure_continual_patrol_suites",
    "ensure_main_marine_suites",
    "ensure_ood_suite",
]
