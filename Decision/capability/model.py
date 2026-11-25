"""阶段 A 确定性航段能力模型（5 成员集成网络与自包含检查点）。

同时预测：
1. 5 项物理代价 [PL, PT, EC, S_smooth, S_hinge10]（对数尺度回归）；
2. 碰撞概率 p_coll、可达概率 p_reach 与最小净空 min_clear；
3. 航段对齐坐标系下的到达状态（供多步巡回搜索链式推进）。
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import (
    COST_METRICS,
    GRID_CHANNELS,
    GRID_V2_CHANNELS,
    GRID_V2_X,
    GRID_V2_Y,
    GRID_X,
    GRID_Y,
    TERM_DIM,
    VEC_DIM,
)


class _ResConv2d(nn.Module):
    """轻量残差 2D 卷积块，增强高分辨率走廊栅格中窄通道与流-障耦合的空间感受野。"""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.block(x))


class CapabilityNet(nn.Module):
    """单成员航段能力网络：支持 v1 (3x32x16, vec=23) 与 v2 (6x64x32 CoordConv ResCNN, vec=33)。"""

    def __init__(
        self,
        vec_dim: int = VEC_DIM,
        grid_channels: int = GRID_CHANNELS,
        hidden_dim: int = 192,
        dropout: float = 0.05,
        feature_version: int = 1,
    ):
        super().__init__()
        self.vec_dim = int(vec_dim)
        self.grid_channels = int(grid_channels)
        self.hidden_dim = int(hidden_dim)
        self.dropout_rate = float(dropout)
        self.feature_version = int(feature_version)

        if self.feature_version == 1:
            # 输入走廊栅格 (B, 3, 32, 16) -> 3 次 stride=2 卷积后为 (B, 48, 4, 2) = 384 维
            self.grid_conv = nn.Sequential(
                nn.Conv2d(self.grid_channels, 16, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Flatten(),
                nn.Linear(48 * 4 * 2, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
            )
            self.vec_mlp = nn.Sequential(
                nn.Linear(self.vec_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
            )
            self.fuse = nn.Sequential(
                nn.Linear(192, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(self.dropout_rate),
            )
            self.res_block = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
            self.res_norm = nn.LayerNorm(self.hidden_dim)
            self.res_block2 = None
            self.res_norm2 = None
        elif self.feature_version == 2:
            # 固定 CoordConv 局部坐标缓冲 (1, 2, 64, 32)，显式注入轴向/横向位置先验
            sx = torch.linspace(-1.0, 1.0, GRID_V2_X).view(1, 1, GRID_V2_X, 1).expand(1, 1, GRID_V2_X, GRID_V2_Y)
            sy = torch.linspace(-1.0, 1.0, GRID_V2_Y).view(1, 1, 1, GRID_V2_Y).expand(1, 1, GRID_V2_X, GRID_V2_Y)
            self.register_buffer("_coord_grid", torch.cat([sx, sy], dim=1), persistent=False)

            # (B, 6+2, 64, 32) -> 4 次 stride=2 下采样至 (B, 64, 4, 2) = 512 -> 128 维
            self.grid_conv = nn.Sequential(
                nn.Conv2d(self.grid_channels + 2, 24, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 24),
                nn.SiLU(),
                nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 48),
                nn.SiLU(),
                _ResConv2d(48),
                nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 64),
                nn.SiLU(),
                _ResConv2d(64),
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 64),
                nn.SiLU(),
                nn.Flatten(),
                nn.Linear(64 * 4 * 2, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
            )
            self.vec_mlp = nn.Sequential(
                nn.Linear(self.vec_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
            )
            self.fuse = nn.Sequential(
                nn.Linear(256, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(self.dropout_rate),
            )
            self.res_block = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
            self.res_norm = nn.LayerNorm(self.hidden_dim)
            self.res_block2 = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
            self.res_norm2 = nn.LayerNorm(self.hidden_dim)
        else:
            raise ValueError(f"不支持的 CapabilityNet feature_version：{self.feature_version}")

        self.cost_head = nn.Linear(self.hidden_dim, len(COST_METRICS))
        self.risk_head = nn.Linear(self.hidden_dim, 3)  # [coll_logit, reach_logit, min_clear/10]
        self.term_head = nn.Linear(self.hidden_dim, TERM_DIM)

    def forward(self, vec: torch.Tensor, grid: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.feature_version == 2:
            coords = self._coord_grid.expand(grid.shape[0], -1, -1, -1)
            g = self.grid_conv(torch.cat([grid, coords], dim=1))
        else:
            g = self.grid_conv(grid)
        v = self.vec_mlp(vec)
        h = self.fuse(torch.cat([v, g], dim=-1))
        h = F.silu(self.res_norm(h + self.res_block(h)))
        if self.res_block2 is not None and self.res_norm2 is not None:
            h = F.silu(self.res_norm2(h + self.res_block2(h)))

        cost_log = self.cost_head(h)
        risk = self.risk_head(h)
        term_raw = self.term_head(h)
        heading_vec = F.normalize(term_raw[:, :2], dim=-1, eps=1e-6)
        term = torch.cat([heading_vec, term_raw[:, 2:]], dim=-1)
        return {
            "cost_log": cost_log,
            "coll_logit": risk[:, 0],
            "reach_logit": risk[:, 1],
            "min_clear_scaled": risk[:, 2],
            "term": term,
        }


class CapabilityEnsemble:
    """多成员能力模型集成封装，提供统一批量预测、风险上界与检查点序列化。"""

    VERSION = 1

    def __init__(
        self,
        members: list[CapabilityNet],
        *,
        vec_mean: np.ndarray,
        vec_std: np.ndarray,
        cost_scales: np.ndarray,
        safety_calibration: dict | None = None,
        metadata: dict | None = None,
        device: str | torch.device = "cpu",
    ):
        if not members:
            raise ValueError("集成成员列表不能为空")
        self.device = torch.device(device)
        self.members = [m.to(self.device).eval() for m in members]
        self.feature_version = int(getattr(self.members[0], "feature_version", 1))
        self.vec_dim = int(self.members[0].vec_dim)
        self.grid_channels = int(self.members[0].grid_channels)
        self.grid_shape = (
            (self.grid_channels, GRID_V2_X, GRID_V2_Y)
            if self.feature_version == 2
            else (self.grid_channels, GRID_X, GRID_Y)
        )
        self.vec_mean = np.asarray(vec_mean, dtype=np.float32).reshape(self.vec_dim)
        self.vec_std = np.maximum(np.asarray(vec_std, dtype=np.float32).reshape(self.vec_dim), 1e-4)
        self.cost_scales = np.maximum(
            np.asarray(cost_scales, dtype=np.float32).reshape(len(COST_METRICS)), 1e-6
        )
        self._vec_mean_t = torch.as_tensor(self.vec_mean, device=self.device)
        self._vec_std_t = torch.as_tensor(self.vec_std, device=self.device)
        self._cost_scales_t = torch.as_tensor(self.cost_scales, device=self.device)
        self.safety_calibration = copy.deepcopy(
            safety_calibration
            or {
                "kappa": 1.0,
                "collision_threshold": 0.15,
                "reach_threshold": 0.50,
                "min_clear_threshold": 0.5,
            }
        )
        self.metadata = copy.deepcopy(metadata or {})

    @property
    def num_members(self) -> int:
        return len(self.members)

    def to(self, device: str | torch.device) -> "CapabilityEnsemble":
        self.device = torch.device(device)
        self.members = [m.to(self.device).eval() for m in self.members]
        self._vec_mean_t = torch.as_tensor(self.vec_mean, device=self.device)
        self._vec_std_t = torch.as_tensor(self.vec_std, device=self.device)
        self._cost_scales_t = torch.as_tensor(self.cost_scales, device=self.device)
        return self

    @torch.no_grad()
    def predict(
        self,
        vec_batch: np.ndarray,
        grid_batch: np.ndarray,
        *,
        kappa: float | None = None,
        batch_size: int = 1024,
    ) -> dict[str, np.ndarray]:
        """批量预测航段代价、风险与到达状态（均值及集成标准差）。"""
        vec_np = np.asarray(vec_batch, dtype=np.float32).reshape(-1, self.vec_dim)
        grid_np = np.asarray(grid_batch, dtype=np.float32).reshape(-1, *self.grid_shape)
        n = len(vec_np)
        if n == 0:
            return {
                "cost_mean": np.zeros((0, len(COST_METRICS)), dtype=np.float32),
                "cost_std": np.zeros((0, len(COST_METRICS)), dtype=np.float32),
                "cost_norm_mean": np.zeros((0, len(COST_METRICS)), dtype=np.float32),
                "cost_norm_std": np.zeros((0, len(COST_METRICS)), dtype=np.float32),
                "p_coll_mean": np.zeros((0,), dtype=np.float32),
                "p_coll_std": np.zeros((0,), dtype=np.float32),
                "p_coll_upper": np.zeros((0,), dtype=np.float32),
                "p_reach_mean": np.zeros((0,), dtype=np.float32),
                "p_reach_std": np.zeros((0,), dtype=np.float32),
                "p_reach_lower": np.zeros((0,), dtype=np.float32),
                "min_clear_mean": np.zeros((0,), dtype=np.float32),
                "min_clear_std": np.zeros((0,), dtype=np.float32),
                "min_clear_lower": np.zeros((0,), dtype=np.float32),
                "term_mean": np.zeros((0, TERM_DIM), dtype=np.float32),
            }

        k_val = float(self.safety_calibration.get("kappa", 1.0) if kappa is None else kappa)

        chunks: dict[str, list[np.ndarray]] = {
            "cost_mean": [],
            "cost_std": [],
            "cost_norm_mean": [],
            "cost_norm_std": [],
            "p_coll_mean": [],
            "p_coll_std": [],
            "p_reach_mean": [],
            "p_reach_std": [],
            "min_clear_mean": [],
            "min_clear_std": [],
            "term_mean": [],
        }

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            v_t = (torch.as_tensor(vec_np[start:end], device=self.device) - self._vec_mean_t) / self._vec_std_t
            g_t = torch.as_tensor(grid_np[start:end], device=self.device)

            costs_norm_list = []
            p_coll_list = []
            p_reach_list = []
            min_clear_list = []
            term_list = []

            coll_temp = max(float(self.safety_calibration.get("coll_temperature", 1.0)), 1e-3)
            coll_a = float(self.safety_calibration.get("coll_platt_a", 1.0 / coll_temp))
            coll_b = float(self.safety_calibration.get("coll_platt_b", 0.0))
            for member in self.members:
                out = member(v_t, g_t)
                c_norm = torch.expm1(torch.clamp(out["cost_log"], 0.0, 10.0))
                costs_norm_list.append(c_norm)
                p_coll_list.append(torch.sigmoid(coll_a * out["coll_logit"] + coll_b))
                p_reach_list.append(torch.sigmoid(out["reach_logit"]))
                min_clear_list.append(out["min_clear_scaled"] * 10.0)
                term_list.append(out["term"])

            c_norm_stack = torch.stack(costs_norm_list, dim=0)  # (M, B, 5)
            c_phys_stack = c_norm_stack * self._cost_scales_t[None, None, :]
            p_coll_stack = torch.stack(p_coll_list, dim=0)  # (M, B)
            p_reach_stack = torch.stack(p_reach_list, dim=0)  # (M, B)
            mc_stack = torch.stack(min_clear_list, dim=0)  # (M, B)
            term_stack = torch.stack(term_list, dim=0)  # (M, B, 7)

            term_mean = term_stack.mean(dim=0)
            term_mean = torch.cat(
                [F.normalize(term_mean[:, :2], dim=-1, eps=1e-6), term_mean[:, 2:]],
                dim=-1,
            )

            chunks["cost_mean"].append(c_phys_stack.mean(dim=0).cpu().numpy())
            chunks["cost_std"].append(c_phys_stack.std(dim=0, unbiased=False).cpu().numpy())
            chunks["cost_norm_mean"].append(c_norm_stack.mean(dim=0).cpu().numpy())
            chunks["cost_norm_std"].append(c_norm_stack.std(dim=0, unbiased=False).cpu().numpy())
            chunks["p_coll_mean"].append(p_coll_stack.mean(dim=0).cpu().numpy())
            chunks["p_coll_std"].append(p_coll_stack.std(dim=0, unbiased=False).cpu().numpy())
            chunks["p_reach_mean"].append(p_reach_stack.mean(dim=0).cpu().numpy())
            chunks["p_reach_std"].append(p_reach_stack.std(dim=0, unbiased=False).cpu().numpy())
            chunks["min_clear_mean"].append(mc_stack.mean(dim=0).cpu().numpy())
            chunks["min_clear_std"].append(mc_stack.std(dim=0, unbiased=False).cpu().numpy())
            chunks["term_mean"].append(term_mean.cpu().numpy())

        result = {key: np.concatenate(vals, axis=0) for key, vals in chunks.items()}
        result["p_coll_upper"] = np.clip(
            result["p_coll_mean"] + k_val * result["p_coll_std"], 0.0, 1.0
        )
        result["p_reach_lower"] = np.clip(
            result["p_reach_mean"] - k_val * result["p_reach_std"], 0.0, 1.0
        )
        result["min_clear_lower"] = result["min_clear_mean"] - k_val * result["min_clear_std"]
        return result

    def save(self, path: str | Path) -> Path:
        """保存自包含能力模型检查点（兼容 torch.load(..., weights_only=True)）。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "arch": {
                "vec_dim": self.members[0].vec_dim,
                "grid_channels": self.members[0].grid_channels,
                "hidden_dim": self.members[0].hidden_dim,
                "dropout": self.members[0].dropout_rate,
                "feature_version": self.feature_version,
                "num_members": len(self.members),
            },
            "vec_mean": [float(x) for x in self.vec_mean],
            "vec_std": [float(x) for x in self.vec_std],
            "cost_scales": [float(x) for x in self.cost_scales],
            "cost_metrics": list(COST_METRICS),
            "safety_calibration": copy.deepcopy(self.safety_calibration),
            "metadata": copy.deepcopy(self.metadata),
            "members": [
                {k: v.detach().cpu() for k, v in member.state_dict().items()}
                for member in self.members
            ],
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "CapabilityEnsemble":
        """从自包含检查点重建能力模型集成，不依赖外部标定文件。"""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("version") != cls.VERSION:
            raise ValueError(f"不支持的能力模型版本：{payload.get('version')}")
        arch = payload["arch"]
        members = []
        for state_dict in payload["members"]:
            net = CapabilityNet(
                vec_dim=int(arch["vec_dim"]),
                grid_channels=int(arch["grid_channels"]),
                hidden_dim=int(arch["hidden_dim"]),
                dropout=float(arch.get("dropout", 0.05)),
                feature_version=int(arch.get("feature_version", 1)),
            )
            net.load_state_dict(state_dict)
            members.append(net)
        return cls(
            members,
            vec_mean=np.asarray(payload["vec_mean"], dtype=np.float32),
            vec_std=np.asarray(payload["vec_std"], dtype=np.float32),
            cost_scales=np.asarray(payload["cost_scales"], dtype=np.float32),
            safety_calibration=payload.get("safety_calibration"),
            metadata=payload.get("metadata"),
            device=device,
        )
