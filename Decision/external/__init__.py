"""外部 SOTA 对比方法模块（对标 Yue Liu et al. 2026 Table I 与论文核心方法）。

包含两类外部基线：
1. 传统启发式 / 运筹优化类（traditional.py）：
   - ext_ga: 遗传算法（A* 绕行路径 + 当地海流物理航时代价矩阵）
   - ext_lkh3: 非对称 TSP k-opt / Lin-Kernighan 局部搜索求解器（同上物理代价矩阵）
   - ext_aco_astar: 蚁群优化 + A* 绕行路径物理代价
   - ext_sff: Space-Filling Forest 多起点随机树森林 + TSP
2. 神经组合优化类（neural_models.py / neural_selectors.py / train_neural.py）：
   - ext_am: Kool et al. 纯几何 Attention Model
   - ext_pomo: Kwon et al. 纯几何多起点并行采样注意力模型
   - ext_nar4tsp: Xiao et al. 非自回归边热图 TSP 模型
   - ext_liu_gat_pomo: Yue Liu et al. (2026) 边特征融合 GAT + POMO + K=32 重排（默认严守当地海流边界）
   - ext_liu_gat_pomo_oracle: 同上，开放论文原版全局三点 Simpson 海流采样的消融对照版
   - ext_liu_gat_pomo_rollout: 同上生成当地海流候选，用共享控制器在仿真副本中重排
"""

from __future__ import annotations

EXTERNAL_TRADITIONAL_STRATEGIES = ("ext_ga", "ext_lkh3", "ext_aco_astar", "ext_sff")
LIU_ROLLOUT_STRATEGY = "ext_liu_gat_pomo_rollout"
EXTERNAL_NEURAL_STRATEGIES = (
    "ext_am",
    "ext_pomo",
    "ext_nar4tsp",
    "ext_liu_gat_pomo",
    "ext_liu_gat_pomo_oracle",
    LIU_ROLLOUT_STRATEGY,
)
EXTERNAL_ALL_STRATEGIES = EXTERNAL_TRADITIONAL_STRATEGIES + EXTERNAL_NEURAL_STRATEGIES
