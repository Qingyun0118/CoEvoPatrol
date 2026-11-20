"""阶段 C：基于冻结能力模型梦境预训练的边偏置图注意力指针网络与大尺度二阶巡回规划器。"""

from .graph import (
    EDGE_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    NODE_FEAT_DIM,
    CapabilityGraph,
    build_capability_graph,
    eval_tour_on_graph,
    pointer_guided_search_on_graph,
    second_order_local_search,
    solve_exact_dp_on_graph,
    solve_expert_on_graph,
)
from .model import CapabilityPointerNet

__all__ = [
    "EDGE_FEAT_DIM",
    "GLOBAL_FEAT_DIM",
    "NODE_FEAT_DIM",
    "CapabilityGraph",
    "CapabilityPointerNet",
    "build_capability_graph",
    "eval_tour_on_graph",
    "pointer_guided_search_on_graph",
    "second_order_local_search",
    "solve_exact_dp_on_graph",
    "solve_expert_on_graph",
]
