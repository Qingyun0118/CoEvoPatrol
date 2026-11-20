"""阶段 C 边偏置多头图注意力指针网络（CapabilityPointerNet）。

网络特性：
1. 天然支持任意剩余途径点规模 m（尺度不变），兼容不同规模样本构成的填充批训练；
2. 在多头图自注意力中显式融合有向边特征（规范航段能力代价、风险、迂回比与二阶转向代价）；
3. 通过全局状态与三维偏好向量 ω 上下文调制，联合输出首动作指针分布 log π_H(j | s, U, ω)
   与候选首动作对应的完整闭合巡回相对最优代价差预测 ΔQ_hat(s, j)；
4. 自包含检查点保存与加载（兼容 torch.load(..., weights_only=True)）。
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import EDGE_FEAT_DIM, GLOBAL_FEAT_DIM, NODE_FEAT_DIM, CapabilityGraph


class EdgeBiasedGraphLayer(nn.Module):
    """融合有向边特征偏置与全局偏好调制的图 Transformer 层。"""

    def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)

        self.edge_bias = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.SiLU(),
            nn.Linear(self.d_model // 2, self.n_heads),
        )
        self.edge_v_proj = nn.Linear(self.d_model, self.d_model)
        self.global_gate = nn.Linear(self.d_model, self.d_model)

        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        g: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            h: (B, M, D) 节点隐表示
            e: (B, M, M, D) 有向边隐表示
            g: (B, D) 全局状态与偏好嵌入
            mask: (B, M) 有效节点掩码（1.0 为有效，0.0 为填充）
        """
        bsz, m, _ = h.shape
        q = self.q_proj(h).view(bsz, m, self.n_heads, self.d_head)
        k = self.k_proj(h).view(bsz, m, self.n_heads, self.d_head)
        v = self.v_proj(h).view(bsz, m, self.n_heads, self.d_head)

        # (B, M, M, H)
        dots = torch.einsum("bihd,bjhd->bijh", q, k) / math.sqrt(self.d_head)
        eb = self.edge_bias(e)
        logits = dots + eb

        # 屏蔽无效目标节点 j
        valid_j = mask[:, None, :, None] > 0.5
        logits = logits.masked_fill(~valid_j, -1e9)
        attn = F.softmax(logits, dim=2)  # (B, M, M, H)

        ev = self.edge_v_proj(e).view(bsz, m, m, self.n_heads, self.d_head)
        msg_node = torch.einsum("bijh,bjhd->bihd", attn, v)
        msg_edge = torch.einsum("bijh,bijhd->bihd", attn, ev)
        msg = (msg_node + 0.5 * msg_edge).reshape(bsz, m, self.d_model)

        g_mod = torch.sigmoid(self.global_gate(g))[:, None, :]
        h = self.norm1(h + self.drop(self.out_proj(msg) * g_mod))
        h = self.norm2(h + self.ffn(h))
        return h * mask[:, :, None]


class CapabilityPointerNet(nn.Module):
    """基于二阶能力超图的注意力指针网络（策略头 + 二阶巡回相对代价头）。"""

    VERSION = 1

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        global_dim: int = GLOBAL_FEAT_DIM,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.05,
        metadata: dict | None = None,
    ):
        super().__init__()
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)
        self.global_dim = int(global_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.dropout_rate = float(dropout)
        self.metadata = copy.deepcopy(metadata or {})

        self.node_in = nn.Sequential(
            nn.Linear(self.node_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )
        self.edge_in = nn.Sequential(
            nn.Linear(self.edge_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )
        self.global_in = nn.Sequential(
            nn.Linear(self.global_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )

        self.layers = nn.ModuleList(
            [
                EdgeBiasedGraphLayer(self.d_model, self.n_heads, self.dropout_rate)
                for _ in range(self.n_layers)
            ]
        )

        self.edge_gate = nn.Linear(self.d_model, 1)
        self.context_query = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )
        self.cand_key = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )

        self.policy_mlp = nn.Sequential(
            nn.Linear(self.d_model * 3, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, 1),
        )
        self.q_mlp = nn.Sequential(
            nn.Linear(self.d_model * 3, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, 1),
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        global_feats: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            node_feats: (B, M, node_dim)
            edge_feats: (B, M, M, edge_dim)
            global_feats: (B, global_dim)
            mask: (B, M) 1.0 表示有效未访问点，0.0 表示 padding
        """
        bsz, m, _ = node_feats.shape
        if mask is None:
            mask = torch.ones((bsz, m), dtype=node_feats.dtype, device=node_feats.device)
        else:
            mask = mask.to(dtype=node_feats.dtype, device=node_feats.device)

        h = self.node_in(node_feats) * mask[:, :, None]
        e = self.edge_in(edge_feats)
        g = self.global_in(global_feats)

        for layer in self.layers:
            h = layer(h, e, g, mask)

        # 计算各候选节点 i 的软最小出边汇聚表示 e_out_i
        eye = torch.eye(m, dtype=torch.bool, device=node_feats.device)[None, :, :]
        valid_pair = (mask[:, :, None] > 0.5) & (mask[:, None, :] > 0.5) & (~eye)
        e_logits = self.edge_gate(e).squeeze(-1).masked_fill(~valid_pair, -1e9)
        e_weights = F.softmax(e_logits, dim=-1)
        has_other = valid_pair.any(dim=-1, keepdim=True).to(node_feats.dtype)
        e_out = torch.einsum("bij,bijd->bid", e_weights, e) * has_other

        denom = torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
        h_pool = (h * mask[:, :, None]).sum(dim=1) / denom
        q_ctx = self.context_query(torch.cat([h_pool, g], dim=-1))  # (B, D)
        k_cand = self.cand_key(torch.cat([h, e_out], dim=-1))  # (B, M, D)

        ptr_dot = torch.einsum("bd,bmd->bm", q_ctx, k_cand) / math.sqrt(self.d_model)
        q_expand = q_ctx[:, None, :].expand(bsz, m, self.d_model)
        joint = torch.cat([h, e_out, q_expand], dim=-1)

        logits = ptr_dot + self.policy_mlp(joint).squeeze(-1)
        logits = logits.masked_fill(mask < 0.5, -1e9)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = F.softmax(logits, dim=-1)
        q_delta = F.softplus(self.q_mlp(joint).squeeze(-1)) * mask

        return {
            "logits": logits,
            "log_probs": log_probs,
            "probs": probs,
            "q_delta": q_delta,
        }

    @torch.no_grad()
    def predict_graph(self, graph: CapabilityGraph, device: str | torch.device | None = None) -> dict[str, np.ndarray]:
        """对单个 CapabilityGraph 执行无梯度指针推理。"""
        if graph.m == 0:
            return {
                "logits": np.zeros((0,), dtype=np.float64),
                "log_probs": np.zeros((0,), dtype=np.float64),
                "probs": np.zeros((0,), dtype=np.float64),
                "q_delta": np.zeros((0,), dtype=np.float64),
            }
        dev = next(self.parameters()).device if device is None else torch.device(device)
        nf = torch.as_tensor(graph.node_feats[None, ...], dtype=torch.float32, device=dev)
        ef = torch.as_tensor(graph.edge_feats[None, ...], dtype=torch.float32, device=dev)
        gf = torch.as_tensor(graph.global_feats[None, ...], dtype=torch.float32, device=dev)
        out = self.forward(nf, ef, gf)
        return {
            "logits": out["logits"][0].cpu().numpy().astype(np.float64),
            "log_probs": out["log_probs"][0].cpu().numpy().astype(np.float64),
            "probs": out["probs"][0].cpu().numpy().astype(np.float64),
            "q_delta": out["q_delta"][0].cpu().numpy().astype(np.float64),
        }

    def save(self, path: str | Path) -> Path:
        """保存自包含指针网络检查点（兼容 torch.load(..., weights_only=True)）。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "arch": {
                "node_dim": self.node_dim,
                "edge_dim": self.edge_dim,
                "global_dim": self.global_dim,
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "n_layers": self.n_layers,
                "dropout": self.dropout_rate,
            },
            "metadata": copy.deepcopy(self.metadata),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "CapabilityPointerNet":
        """从自包含检查点恢复指针网络。"""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("version") != cls.VERSION:
            raise ValueError(f"不支持的指针网络检查点版本：{payload.get('version')}")
        arch = payload["arch"]
        net = cls(
            node_dim=int(arch["node_dim"]),
            edge_dim=int(arch["edge_dim"]),
            global_dim=int(arch["global_dim"]),
            d_model=int(arch["d_model"]),
            n_heads=int(arch["n_heads"]),
            n_layers=int(arch["n_layers"]),
            dropout=float(arch.get("dropout", 0.05)),
            metadata=payload.get("metadata"),
        )
        net.load_state_dict(payload["state_dict"])
        return net.to(torch.device(device)).eval()
