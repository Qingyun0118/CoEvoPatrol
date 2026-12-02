"""阶段 A 确定性航段能力模型与多目标巡回决策。

严格遵循环境信息边界：仅使用已知障碍地图与出发点当地海流，
不访问真实涡旋或远处流场，也不修改环境动力学与奖励。
"""

from .features import (
    COST_METRICS,
    DEFAULT_OMEGA,
    GRID_SHAPE,
    OMEGA_INDICES,
    OMEGA_METRICS,
    RESAMPLE_POINTS,
    SAFETY_MARGIN_D0,
    TERM_DIM,
    VEC_DIM,
    compute_leg_safety,
    compute_leg_safety_from_runtime,
    compute_trajectory_safety,
    decode_terminal_state,
    encode_terminal_state,
    extract_leg_features,
    resample_trajectory,
    resolve_omega,
)
from .model import CapabilityEnsemble, CapabilityNet

__all__ = [
    "COST_METRICS",
    "DEFAULT_OMEGA",
    "GRID_SHAPE",
    "OMEGA_INDICES",
    "OMEGA_METRICS",
    "RESAMPLE_POINTS",
    "SAFETY_MARGIN_D0",
    "TERM_DIM",
    "VEC_DIM",
    "CapabilityEnsemble",
    "CapabilityNet",
    "compute_leg_safety",
    "compute_leg_safety_from_runtime",
    "compute_trajectory_safety",
    "decode_terminal_state",
    "encode_terminal_state",
    "extract_leg_features",
    "resample_trajectory",
    "resolve_omega",
]
