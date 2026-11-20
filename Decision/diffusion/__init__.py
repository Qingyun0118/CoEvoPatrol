"""阶段 B 分布式轨迹能力模型：轨迹自编码器 + 条件隐空间扩散模型 + 解析物理代价评估。

严格复用阶段 A 采集的 15,208 条 32 点轨迹与完全相同的信息边界，
不依赖独立的神经代价网络 C_φ，直接从解码轨迹解析计算物理代价、碰撞尾部风险与到达状态。
"""

from .autoencoder import (
    SCALAR_DIM,
    TrajectoryAutoencoder,
    evaluate_decoded_trajectories,
    pack_traj_scalars,
)
from .diffusion_model import LatentTrajectoryModel

__all__ = [
    "SCALAR_DIM",
    "TrajectoryAutoencoder",
    "LatentTrajectoryModel",
    "evaluate_decoded_trajectories",
    "pack_traj_scalars",
]
