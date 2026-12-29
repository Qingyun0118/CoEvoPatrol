"""CoEvoPatrol 决策-控制协同进化核心模块（共享编码器 + 路线 A 集成 / 路线 B 流匹配 + 在线物理辨识）。"""

from .features import (
    ARRIVAL_DIM,
    CORRIDOR_MAX_OBSTACLES,
    COST_DIM,
    EGO_FEAT_DIM,
    JOINT_U_DIM,
    OBS_FEAT_DIM,
    TRAJ_NUM_POINTS,
)
from .micro_dream import MicroDreamImaginer
from .models import (
    DeterministicCapabilityRegressor,
    JointFlowMatchingCapability,
    LegAlignedCorridorEncoder,
    ProbabilisticCapabilityEnsemble,
)
from .nearfield_gpu import (
    SIGMA_WEIGHTS,
    apply_compensator_batch_np,
    build_sigma_point_stress_batch,
    compute_hold_substeps,
    rollout_nearfield_stress,
)
from .safety_shield import CausalPredictiveSafetyShield
from .selector import (
    COEVO_PLANNER_MODES,
    COEVO_STRATEGIES,
    CoEvoDreamSelector,
    clear_model_cache,
    resolve_coevo_config,
)
from .sysid import CausalNearfieldTelemetry, CoEvoOnlineAgent, MicroDreamCompensator, OnlineWAMVSysID

__all__ = [
    "ARRIVAL_DIM",
    "COEVO_PLANNER_MODES",
    "COEVO_STRATEGIES",
    "CORRIDOR_MAX_OBSTACLES",
    "COST_DIM",
    "EGO_FEAT_DIM",
    "JOINT_U_DIM",
    "OBS_FEAT_DIM",
    "SIGMA_WEIGHTS",
    "TRAJ_NUM_POINTS",
    "CausalNearfieldTelemetry",
    "CausalPredictiveSafetyShield",
    "CoEvoDreamSelector",
    "CoEvoOnlineAgent",
    "DeterministicCapabilityRegressor",
    "JointFlowMatchingCapability",
    "LegAlignedCorridorEncoder",
    "MicroDreamCompensator",
    "MicroDreamImaginer",
    "OnlineWAMVSysID",
    "ProbabilisticCapabilityEnsemble",
    "apply_compensator_batch_np",
    "build_sigma_point_stress_batch",
    "clear_model_cache",
    "compute_hold_substeps",
    "resolve_coevo_config",
    "rollout_nearfield_stress",
]
