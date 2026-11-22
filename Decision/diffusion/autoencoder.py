"""阶段 B 轨迹自编码器（Enc / Dec）与解码轨迹的解析物理代价评估。

输入轨迹为阶段 A 已落盘的局部对齐 32 点序列 (32, 8) 以及 5 维航段标量：
  [log1p(PL/150), log1p(PT/75), log1p(S_sm/2.5), reached_flag, log1p(EC/50000)]
训练完成后冻结权重，保证隐空间 z 的几何与物理语义在整个扩散与规划流程中保持稳定。
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from Decision.capability.features import (
    COST_METRICS,
    RESAMPLE_POINTS,
    SAFETY_MARGIN_D0,
    TRAJ_CHANNELS,
    obstacle_array,
)
from .schema import require_uniform_time, trajectory_schema

SCALAR_DIM = 5  # [log1p(PL/150), log1p(PT/75), log1p(S_sm/2.5), reached_logit, log1p(EC/50000)]
_PL_SCALE = 150.0
_PT_SCALE = 75.0
_SM_SCALE = 2.5
_EC_SCALE = 50000.0
_DIST_SCALE = 200.0
_SPEED_SCALE = 5.0
_THRUST_SCALE = 1000.0


def pack_traj_scalars(
    traj_scalars: np.ndarray,
    costs: np.ndarray,
    reached: np.ndarray,
    *,
    include_ec: bool = True,
) -> np.ndarray:
    """将真实航段标量打包为自编码器目标：
    v2 (include_ec=True, 5维): [log1p(PL/150), log1p(PT/75), log1p(S_sm/2.5), reached, log1p(EC/50000)]；
    v1 (include_ec=False, 4维): 兼容旧版检查点。
    """
    pl = np.maximum(np.asarray(traj_scalars[:, 0], dtype=np.float32), 0.0)
    pt = np.maximum(np.asarray(traj_scalars[:, 1], dtype=np.float32), 0.0)
    ec = np.maximum(np.asarray(costs[:, 2], dtype=np.float32), 0.0)
    sm = np.maximum(np.asarray(costs[:, 3], dtype=np.float32), 0.0)
    rc = np.asarray(reached, dtype=np.float32)
    cols = [
        np.log1p(pl / _PL_SCALE),
        np.log1p(pt / _PT_SCALE),
        np.log1p(sm / _SM_SCALE),
        rc,
    ]
    if include_ec:
        cols.append(np.log1p(ec / _EC_SCALE))
    return np.stack(cols, axis=1).astype(np.float32)


class _ResConv1dBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.block(x))


class TrajectoryAutoencoder(nn.Module):
    """把 32 点航段轨迹与航段标量（v2 为 5 维，含精确 EC）压缩为定长隐向量 z（默认 24 维）。"""

    VERSION = 2

    def __init__(
        self,
        traj_len: int = RESAMPLE_POINTS,
        traj_channels: int = TRAJ_CHANNELS,
        scalar_dim: int = SCALAR_DIM,
        latent_dim: int = 24,
        base_channels: int = 64,
    ):
        super().__init__()
        self.traj_len = int(traj_len)
        self.traj_channels = int(traj_channels)
        self.scalar_dim = int(scalar_dim)
        self.latent_dim = int(latent_dim)
        self.base_channels = int(base_channels)

        # 编码器：(B, 8, 32) -> (B, 64, 16) -> (B, 128, 8) -> (B, 128, 4) -> flatten 512
        self.enc_conv = nn.Sequential(
            nn.Conv1d(self.traj_channels, base_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            _ResConv1dBlock(base_channels),
            nn.Conv1d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(),
            _ResConv1dBlock(base_channels * 2),
            nn.Conv1d(base_channels * 2, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(),
        )
        flat_dim = (base_channels * 2) * (self.traj_len // 8)
        self.enc_scalar = nn.Sequential(
            nn.Linear(self.scalar_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
        )
        self.enc_fc = nn.Sequential(
            nn.Linear(flat_dim + 32, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, self.latent_dim),
        )

        # 解码器：z -> 特征图 (B, 128, 4) -> 上采样 3 次回 (B, 8, 32) + 航段标量头
        self.dec_fc = nn.Sequential(
            nn.Linear(self.latent_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, flat_dim),
            nn.SiLU(),
        )
        self.dec_conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(),
            _ResConv1dBlock(base_channels * 2),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            _ResConv1dBlock(base_channels),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(base_channels, base_channels // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(base_channels // 2, self.traj_channels, kernel_size=3, padding=1),
        )
        self.dec_scalar = nn.Sequential(
            nn.Linear(self.latent_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, self.scalar_dim),
        )

    def encode(self, traj: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """输入 traj (B, 32, 8) 与 scalars (B, scalar_dim)，输出隐向量 z。"""
        h_seq = self.enc_conv(traj.transpose(1, 2)).flatten(1)
        h_sc = self.enc_scalar(scalars)
        return self.enc_fc(torch.cat([h_seq, h_sc], dim=-1))

    def decode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """将隐向量 z 还原为 (traj_rec (B, 32, 8), scalar_rec (B, scalar_dim))。"""
        bsz = z.shape[0]
        feat_len = self.traj_len // 8
        h = self.dec_fc(z).view(bsz, self.base_channels * 2, feat_len)
        seq = self.dec_conv(h).transpose(1, 2)  # (B, 32, 8)
        # 强制 (cos, sin) 落在单位圆上，推力限制在物理上下界 [-0.5, 1.0]
        cs = F.normalize(seq[:, :, 2:4], dim=-1, eps=1e-6)
        thrusts = torch.clamp(seq[:, :, 6:8], -0.5, 1.0)
        traj_rec = torch.cat([seq[:, :, 0:2], cs, seq[:, :, 4:6], thrusts], dim=-1)
        scalar_rec = self.dec_scalar(z)
        return traj_rec, scalar_rec

    def forward(self, traj: torch.Tensor, scalars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(traj, scalars)
        traj_rec, scalar_rec = self.decode(z)
        return traj_rec, scalar_rec, z

    def save(self, path: str | Path, metadata: dict | None = None) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = copy.deepcopy(metadata or {})
        meta.update(trajectory_schema(meta, default_version=2 if self.scalar_dim == 5 else 1))
        if meta["traj_format_version"] == 2 and self.scalar_dim != 5:
            raise ValueError("轨迹格式 v2 必须包含 5 维标量（含独立 EC）")
        payload = {
            "version": self.VERSION,
            "arch": {
                "traj_len": self.traj_len,
                "traj_channels": self.traj_channels,
                "scalar_dim": self.scalar_dim,
                "latent_dim": self.latent_dim,
                "base_channels": self.base_channels,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "metadata": meta,
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> tuple["TrajectoryAutoencoder", dict]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("version") not in (1, cls.VERSION):
            raise ValueError(f"不支持的轨迹自编码器版本：{payload.get('version')}")
        arch = payload["arch"]
        model = cls(
            traj_len=int(arch["traj_len"]),
            traj_channels=int(arch["traj_channels"]),
            scalar_dim=int(arch["scalar_dim"]),
            latent_dim=int(arch["latent_dim"]),
            base_channels=int(arch["base_channels"]),
        )
        model.load_state_dict(payload["state_dict"])
        model.to(device).eval()
        meta = copy.deepcopy(payload.get("metadata", {}))
        meta.update(trajectory_schema(meta, default_version=int(payload["version"])))
        if meta["traj_format_version"] == 2 and model.scalar_dim != 5:
            raise ValueError("轨迹格式 v2 必须包含 5 维标量（含独立 EC）")
        return model, meta


def _point_to_segments_min_clear(
    world_xy: np.ndarray,
    obs_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """向量化计算每条解码轨迹的逐段障碍净空与全轨迹最小净空。

    Args:
        world_xy: (B, K, T, 2) 世界系解码轨迹点（m）。
        obs_arr: (M, 3) 障碍数组 [x, y, obs_r + boat_r]。

    Returns:
        (seg_clear (B, K, T-1), min_clear (B, K))
    """
    bsz, k_num, t_len, _ = world_xy.shape
    if len(obs_arr) == 0:
        return np.full((bsz, k_num, t_len - 1), 100.0, dtype=np.float32), np.full((bsz, k_num), 100.0, dtype=np.float32)

    a = world_xy[:, :, :-1, :]  # (B, K, S, 2)
    b = world_xy[:, :, 1:, :]   # (B, K, S, 2)
    ab = b - a                  # (B, K, S, 2)
    ab_sq = np.maximum(np.sum(ab * ab, axis=-1), 1e-12)  # (B, K, S)

    # 仅需与 M 个障碍广播：obs_xy (1, 1, 1, M, 2)
    obs_xy = obs_arr[None, None, None, :, :2]
    obs_r = obs_arr[None, None, None, :, 2]

    # ao = obs - a : (B, K, S, M, 2)
    ao = obs_xy - a[:, :, :, None, :]
    proj = np.sum(ao * ab[:, :, :, None, :], axis=-1) / ab_sq[:, :, :, None]
    t = np.clip(proj, 0.0, 1.0)
    nearest = a[:, :, :, None, :] + t[..., None] * ab[:, :, :, None, :]
    diff = obs_xy - nearest
    dists = np.hypot(diff[..., 0], diff[..., 1]) - obs_r  # (B, K, S, M)
    seg_clear = np.min(dists, axis=-1).astype(np.float32)  # (B, K, S)
    min_clear = np.min(seg_clear, axis=-1).astype(np.float32)  # (B, K)
    return seg_clear, min_clear


def evaluate_decoded_trajectories(
    traj_rec: np.ndarray,
    scalar_rec: np.ndarray,
    starts: np.ndarray,
    targets: np.ndarray,
    obstacles,
    boat_radius: float,
    *,
    d0: float = SAFETY_MARGIN_D0,
    reach_dist_tol: float = 8.0,
    traj_resampling: str = "uniform_time",
) -> dict[str, np.ndarray]:
    """从解码后的 K 条轨迹直接解析计算 5 项物理代价、障碍碰撞、净空与到达状态。

    Args:
        traj_rec: (B, K, 32, 8) 局部对齐坐标系解码轨迹。
        scalar_rec: (B, K, 5)，末项为 log1p(EC/50000)；兼容旧版 4 维标量。
        starts: (B, 2) 世界系起点。
        targets: (B, 2) 世界系目标点。
        obstacles: 障碍列表（同一场景共享）或长度为 B 的障碍列表。
        boat_radius: 船体半径 (m)。

    Returns:
        包含逐样本与跨 K 聚合统计的字典（全部 float32）：
        - costs_samples: (B, K, 5) [PL, PT, EC, S_sm, S_hinge10]
        - min_clear_samples: (B, K)
        - coll_samples: (B, K) 0/1 几何接触标志
        - reach_prob_samples: (B, K)
        - world_xy: (B, K, 32, 2)
        - term_samples: (B, K, 7) 航段对齐系下末点状态 [cos, sin, vx/5, vy/5, yaw_rate_est, tl/1000, tr/1000]
    """
    require_uniform_time(traj_resampling)
    tr = np.asarray(traj_rec, dtype=np.float32)
    sc = np.asarray(scalar_rec, dtype=np.float32)
    st = np.asarray(starts, dtype=np.float64).reshape(-1, 2)
    tg = np.asarray(targets, dtype=np.float64).reshape(-1, 2)
    bsz, k_num, t_len, _ = tr.shape

    delta = tg - st  # (B, 2)
    lengths = np.hypot(delta[:, 0], delta[:, 1])
    angles = np.where(lengths > 1e-9, np.arctan2(delta[:, 1], delta[:, 0]), 0.0)
    cos_a = np.cos(angles)[:, None, None]  # (B, 1, 1)
    sin_a = np.sin(angles)[:, None, None]

    # 1. 局部轨迹 -> 世界系坐标 (B, K, 32, 2)
    x_loc = tr[:, :, :, 0].astype(np.float64) * _DIST_SCALE
    y_loc = tr[:, :, :, 1].astype(np.float64) * _DIST_SCALE
    wx = st[:, None, None, 0] + x_loc * cos_a - y_loc * sin_a
    wy = st[:, None, None, 1] + x_loc * sin_a + y_loc * cos_a
    world_xy = np.stack([wx, wy], axis=-1)

    # 2. 解析代价：PL, PT, S_sm, EC
    pl = _PL_SCALE * np.expm1(np.clip(sc[:, :, 0], 0.0, 5.0))
    pt = _PT_SCALE * np.expm1(np.clip(sc[:, :, 1], 0.0, 5.0))
    s_sm = _SM_SCALE * np.expm1(np.clip(sc[:, :, 2], 0.0, 6.0))
    seg_dt = pt[:, :, None] / float(max(t_len - 1, 1))
    if sc.shape[-1] >= 5:
        # v2 精确绝对推力积分标量：彻底消除推力反向时“先平均再取绝对值”的低估偏差
        ec = _EC_SCALE * np.expm1(np.clip(sc[:, :, 4], 0.0, 6.0))
    else:
        # 兼容 v1 旧版 4 标量检查点
        tl = np.clip(tr[:, :, :, 6], -0.5, 1.0) * _THRUST_SCALE
        tr_th = np.clip(tr[:, :, :, 7], -0.5, 1.0) * _THRUST_SCALE
        ec = np.mean(np.abs(tl) + np.abs(tr_th), axis=-1) * pt

    # 3. 几何解析障碍净空、碰撞与 S_hinge10
    if isinstance(obstacles, list) and len(obstacles) == bsz and (len(obstacles) > 0 and isinstance(obstacles[0], list)):
        seg_clears = np.empty((bsz, k_num, t_len - 1), dtype=np.float32)
        min_clears = np.empty((bsz, k_num), dtype=np.float32)
        for i in range(bsz):
            obs_arr = obstacle_array(obstacles[i], boat_radius)
            sc_i, mc_i = _point_to_segments_min_clear(world_xy[i : i + 1], obs_arr)
            seg_clears[i] = sc_i[0]
            min_clears[i] = mc_i[0]
    else:
        obs_arr = obstacle_array(obstacles, boat_radius)
        seg_clears, min_clears = _point_to_segments_min_clear(world_xy, obs_arr)

    coll_samples = (min_clears <= 0.0).astype(np.float32)
    # 等时间重采样下每段精确时长为 PT / (T - 1)
    s_hinge10 = np.sum(np.maximum(0.0, float(d0) - seg_clears) ** 2 * seg_dt, axis=-1).astype(np.float32)

    costs_samples = np.stack([pl, pt, ec, s_sm, s_hinge10], axis=-1).astype(np.float32)

    # 4. 可达概率：融合解码器 reach_logit 与几何末点距目标距离
    reach_logit = np.clip(sc[:, :, 3], -12.0, 12.0)
    reach_dec = 1.0 / (1.0 + np.exp(-reach_logit))
    end_err = np.hypot(x_loc[:, :, -1] - lengths[:, None], y_loc[:, :, -1])
    geo_reach = 1.0 / (1.0 + np.exp((end_err - float(reach_dist_tol)) / 3.0))
    reach_prob_samples = (0.7 * reach_dec + 0.3 * geo_reach).astype(np.float32)

    # 5. 从解码末点提取 7 维局部到达状态 [cos, sin, vx/5, vy/5, yaw_rate_est, tl/1000, tr/1000]
    end_cos = tr[:, :, -1, 2]
    end_sin = tr[:, :, -1, 3]
    end_vx = tr[:, :, -1, 4]
    end_vy = tr[:, :, -1, 5]
    # 由最后两点的航向角差与步长近似末点偏航角速度
    h_last = np.arctan2(end_sin, end_cos)
    h_prev = np.arctan2(tr[:, :, -2, 3], tr[:, :, -2, 2])
    dh_end = (h_last - h_prev + math.pi) % (2.0 * math.pi) - math.pi
    dt_seg = np.maximum(pt / float(t_len - 1), 0.1)
    yaw_rate_est = np.clip(dh_end / dt_seg, -1.0, 1.0).astype(np.float32)
    term_samples = np.stack(
        [end_cos, end_sin, end_vx, end_vy, yaw_rate_est, tr[:, :, -1, 6], tr[:, :, -1, 7]],
        axis=-1,
    ).astype(np.float32)

    return {
        "costs_samples": costs_samples,
        "min_clear_samples": min_clears,
        "coll_samples": coll_samples,
        "reach_prob_samples": reach_prob_samples,
        "world_xy": world_xy.astype(np.float32),
        "term_samples": term_samples,
        "end_err_m": end_err.astype(np.float32),
    }


def evaluate_decoded_from_grid(
    traj_rec: np.ndarray,
    scalar_rec: np.ndarray,
    leg_lengths: np.ndarray,
    grid_occ: np.ndarray,
    *,
    d0: float = SAFETY_MARGIN_D0,
    reach_dist_tol: float = 8.0,
    use_astar: bool = True,
    traj_resampling: str = "uniform_time",
) -> dict[str, np.ndarray]:
    """在离线数据集（仅含走廊障碍栅格 grid[0]，无世界系障碍列表）上解析评估解码轨迹。

    使用双线性插值从 grid[0] 还原沿轨迹净空 clear = 15*(1 - occ)，并按 use_astar 匹配横向走廊宽度
    （use_astar=True 为 ±35 m，use_astar=False 为 ±40 m）。
    """
    require_uniform_time(traj_resampling)
    tr = np.asarray(traj_rec, dtype=np.float32)
    sc = np.asarray(scalar_rec, dtype=np.float32)
    lengths = np.asarray(leg_lengths, dtype=np.float64).reshape(-1)
    g0 = np.asarray(grid_occ, dtype=np.float32)  # (B, 32, 16)
    bsz, k_num, t_len, _ = tr.shape

    x_loc = tr[:, :, :, 0].astype(np.float64) * _DIST_SCALE
    y_loc = tr[:, :, :, 1].astype(np.float64) * _DIST_SCALE

    l_eff = np.maximum(lengths, 20.0)[:, None, None]
    u_min = -0.15 * l_eff
    u_max = 1.15 * l_eff
    half_w = 35.0 if use_astar else 40.0
    fu = (x_loc - u_min) / (u_max - u_min) * 31.0
    fv = (y_loc + half_w) / (2.0 * half_w) * 15.0
    inside = (fu >= 0.0) & (fu <= 31.0) & (fv >= 0.0) & (fv <= 15.0)
    fu_c = np.clip(fu, 0.0, 30.999)
    fv_c = np.clip(fv, 0.0, 14.999)
    u0 = np.floor(fu_c).astype(np.int64)
    v0 = np.floor(fv_c).astype(np.int64)
    du = (fu_c - u0).astype(np.float32)
    dv = (fv_c - v0).astype(np.float32)

    b_idx = np.arange(bsz)[:, None, None]
    p00 = g0[b_idx, u0, v0]
    p01 = g0[b_idx, u0, v0 + 1]
    p10 = g0[b_idx, u0 + 1, v0]
    p11 = g0[b_idx, u0 + 1, v0 + 1]
    occ = (1.0 - du) * (1.0 - dv) * p00 + (1.0 - du) * dv * p01 + du * (1.0 - dv) * p10 + du * dv * p11
    occ = np.where(inside, occ, 0.0)
    clear_pts = (15.0 * (1.0 - occ)).astype(np.float32)  # (B, K, 32)
    min_clears = np.min(clear_pts, axis=-1).astype(np.float32)  # (B, K)
    coll_samples = (min_clears <= 0.15).astype(np.float32)

    pl = _PL_SCALE * np.expm1(np.clip(sc[:, :, 0], 0.0, 5.0))
    pt = _PT_SCALE * np.expm1(np.clip(sc[:, :, 1], 0.0, 5.0))
    s_sm = _SM_SCALE * np.expm1(np.clip(sc[:, :, 2], 0.0, 6.0))
    if sc.shape[-1] >= 5:
        ec = _EC_SCALE * np.expm1(np.clip(sc[:, :, 4], 0.0, 6.0))
    else:
        tl = np.clip(tr[:, :, :, 6], -0.5, 1.0) * _THRUST_SCALE
        tr_th = np.clip(tr[:, :, :, 7], -0.5, 1.0) * _THRUST_SCALE
        ec = np.mean(np.abs(tl) + np.abs(tr_th), axis=-1) * pt
    seg_clears = np.minimum(clear_pts[:, :, :-1], clear_pts[:, :, 1:])
    s_hinge10 = (np.sum(np.maximum(0.0, float(d0) - seg_clears) ** 2, axis=-1) * (pt / float(max(t_len - 1, 1)))).astype(np.float32)
    costs_samples = np.stack([pl, pt, ec, s_sm, s_hinge10], axis=-1).astype(np.float32)

    reach_logit = np.clip(sc[:, :, 3], -12.0, 12.0)
    reach_dec = 1.0 / (1.0 + np.exp(-reach_logit))
    end_err = np.hypot(x_loc[:, :, -1] - lengths[:, None], y_loc[:, :, -1])
    geo_reach = 1.0 / (1.0 + np.exp((end_err - float(reach_dist_tol)) / 3.0))
    reach_prob_samples = (0.7 * reach_dec + 0.3 * geo_reach).astype(np.float32)

    end_cos = tr[:, :, -1, 2]
    end_sin = tr[:, :, -1, 3]
    end_vx = tr[:, :, -1, 4]
    end_vy = tr[:, :, -1, 5]
    h_last = np.arctan2(end_sin, end_cos)
    h_prev = np.arctan2(tr[:, :, -2, 3], tr[:, :, -2, 2])
    dh_end = (h_last - h_prev + math.pi) % (2.0 * math.pi) - math.pi
    dt_seg = np.maximum(pt / float(t_len - 1), 0.1)
    yaw_rate_est = np.clip(dh_end / dt_seg, -1.0, 1.0).astype(np.float32)
    term_samples = np.stack(
        [end_cos, end_sin, end_vx, end_vy, yaw_rate_est, tr[:, :, -1, 6], tr[:, :, -1, 7]],
        axis=-1,
    ).astype(np.float32)

    return {
        "costs_samples": costs_samples,
        "min_clear_samples": min_clears,
        "coll_samples": coll_samples,
        "reach_prob_samples": reach_prob_samples,
        "term_samples": term_samples,
        "end_err_m": end_err.astype(np.float32),
    }
