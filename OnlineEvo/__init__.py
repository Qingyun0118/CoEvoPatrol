"""部署期决策–控制在线双向协同进化框架（CoEvo-Online）。

包含三大高内聚组件：
  - drift_observer：基于名义 WAM-V 模型的因果动力学/流场漂移与障碍风险推断器；
  - control_adapter：冻结 TD3 主干之上的 16 参数残差适配器 + 短视界安全 rollout + 信任域/锚点巩固；
  - decision_evolver：时空核衰减流场记忆 + 航段级能力残差在线校准 + 控制→决策耦合 + 可选漂移触发中途重规划。
"""

from .control_adapter import OnlineControlAdapter, resolve_control_evo_config
from .decision_evolver import (
    OnlineCalibratedEnsemble,
    OnlineDecisionEvolver,
    resolve_decision_evo_config,
)
from .drift_observer import CausalDriftObserver, nominal_wamv_rollout

__all__ = [
    "CausalDriftObserver",
    "OnlineCalibratedEnsemble",
    "OnlineControlAdapter",
    "OnlineDecisionEvolver",
    "nominal_wamv_rollout",
    "resolve_control_evo_config",
    "resolve_decision_evo_config",
]
