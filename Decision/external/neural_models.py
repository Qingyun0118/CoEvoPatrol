"""神经组合优化类外部基线网络实现：
1. OpenAttentionTSPNet：
   - 当 use_edge_bias=False：纯几何坐标编码-解码注意力网络（用于 AM 与 POMO 基线）；
   - 当 use_edge_bias=True：严格复现 Yue Liu et al. (2026) 式 (3)、(8)–(14) 的
     边特征融合 GAT（Edge-Feature Fusion GAT）：
     将预计算物理代价矩阵 C_ij 与碰撞标志 ξ_ij 经 MLP 映射为多头注意力偏置 b_ij^(m)，
     同时注入 Encoder 每一层的注意力分数（式 8）与 Decoder 指针打分（式 12）。
2. NAR4TSPNet：
   - 复现 Xiao et al. (AAAI 2024) 非自回归边热图网络（NAR4TSP）：
     单次并行前向输出全图有向边转移概率热图 H_ij，支持并行贪心或随机采样解码。
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EdgeBiasedMHABlock(nn.Module):
    """标准多头图注意力层；当 edge_bias 不为空时按 Yue Liu 式 (8) 注入物理偏置 b_ij^(m)。"""

    def __init__(self, d_model: int = 128, n_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model * 4, self.d_model),
        )

    def forward(
        self,
        h: torch.Tensor,
        edge_bias_heads: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            h: (B, L, D)
            edge_bias_heads: (B, L, L, H) or None
            node_mask: (B, L) 1.0=valid, 0.0=padding
        """
        bsz, seq_len, _ = h.shape
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.d_head)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.d_head)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.d_head)

        scores = torch.einsum("bihd,bjhd->bijh", q, k) / math.sqrt(self.d_head)
        if edge_bias_heads is not None:
            scores = scores + edge_bias_heads
        if node_mask is not None:
            valid_j = node_mask[:, None, :, None] > 0.5
            scores = scores.masked_fill(~valid_j, -1e9)
        attn = F.softmax(scores, dim=2)
        out = torch.einsum("bijh,bjhd->bihd", attn, v).reshape(bsz, seq_len, self.d_model)
        h = self.norm1(h + self.o_proj(out))
        h = self.norm2(h + self.ffn(h))
        if node_mask is not None:
            h = h * node_mask[:, :, None]
        return h


class OpenAttentionTSPNet(nn.Module):
    """固定起终点开放路径自回归注意力网络（统一支持 AM、POMO 与 Yue Liu Edge-GAT-POMO）。

    输入节点序列约定（长度 L = M + 2）：
      - 索引 0：START 节点（当前艇位置）
      - 索引 1..M：M 个待访问途径点
      - 索引 M+1：GOAL 节点（最终终点/基地）
    """

    VERSION = 1

    def __init__(
        self,
        *,
        model_type: str = "am",
        use_edge_bias: bool = False,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 3,
        clip_logit: float = 10.0,
        metadata: dict | None = None,
    ):
        super().__init__()
        self.model_type = str(model_type)
        self.use_edge_bias = bool(use_edge_bias)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.clip_logit = float(clip_logit)
        self.metadata = copy.deepcopy(metadata or {})

        # 节点输入：(x_norm, y_norm, is_start, is_waypoint, is_goal) -> 5 维
        self.node_embed = nn.Linear(5, self.d_model)

        if self.use_edge_bias:
            # 将 (log1p(C_ij / 100), C_ij / 500 截断, 碰撞指示 ξ_ij) 映射为各注意力头偏置与解码偏置
            self.edge_bias_mlp = nn.Sequential(
                nn.Linear(3, self.d_model // 2),
                nn.ReLU(),
                nn.Linear(self.d_model // 2, self.n_heads + 1),
            )
        else:
            self.edge_bias_mlp = None

        self.encoder_layers = nn.ModuleList(
            [_EdgeBiasedMHABlock(self.d_model, self.n_heads) for _ in range(self.n_layers)]
        )

        # 解码器上下文投影：[h_graph_mean, h_curr, h_goal] -> 3*D -> D
        self.ctx_proj = nn.Linear(self.d_model * 3, self.d_model, bias=False)
        self.dec_k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.dec_v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.dec_q_glimpse = nn.Linear(self.d_model, self.d_model, bias=False)
        self.dec_o_glimpse = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ptr_q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ptr_k_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def _compute_edge_biases(
        self,
        edge_cost: torch.Tensor | None,
        edge_coll: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.use_edge_bias or edge_cost is None:
            return None, None
        c_safe = torch.clamp(edge_cost, min=0.0, max=1e5)
        f1 = torch.log1p(c_safe / 100.0)
        f2 = torch.clamp(c_safe / 400.0, 0.0, 5.0)
        f3 = torch.zeros_like(f1) if edge_coll is None else edge_coll.to(dtype=f1.dtype)
        ef = torch.stack([f1, f2, f3], dim=-1)  # (B, L, L, 3)
        raw = self.edge_bias_mlp(ef)  # (B, L, L, H + 1)
        return raw[..., : self.n_heads], raw[..., self.n_heads]

    def encode(
        self,
        node_xy: torch.Tensor,
        edge_cost: torch.Tensor | None = None,
        edge_coll: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """编码完整图 (START, waypoints..., GOAL)。"""
        bsz, seq_len, _ = node_xy.shape
        roles = torch.zeros((bsz, seq_len, 3), dtype=node_xy.dtype, device=node_xy.device)
        roles[:, 0, 0] = 1.0  # start
        roles[:, 1 : seq_len - 1, 1] = 1.0  # waypoints
        roles[:, seq_len - 1, 2] = 1.0  # goal
        h = self.node_embed(torch.cat([node_xy, roles], dim=-1))

        enc_bias, dec_bias = self._compute_edge_biases(edge_cost, edge_coll)
        for layer in self.encoder_layers:
            h = layer(h, edge_bias_heads=enc_bias)
        return h, dec_bias

    def decode(
        self,
        node_xy: torch.Tensor,
        edge_cost: torch.Tensor | None = None,
        edge_coll: torch.Tensor | None = None,
        *,
        num_samples: int = 1,
        greedy: bool = False,
        first_step_diverse: bool = False,
        pomo_greedy_prefix: bool = False,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """并行解码 num_samples 条开放路径（覆盖所有中间途径点 1..M）。

        Returns:
            seq: (B, K, M) 访问的中间节点索引（范围 1..M）
            log_prob_sum: (B, K) 每条路径联合对数概率
            entropy_sum: (B, K) 每条路径累计策略熵
        """
        bsz, seq_len, _ = node_xy.shape
        m = seq_len - 2
        k_samples = int(num_samples)
        device = node_xy.device

        h, dec_bias = self.encode(node_xy, edge_cost, edge_coll)  # (B, L, D)
        h_graph = h.mean(dim=1)  # (B, D)
        h_goal = h[:, seq_len - 1, :]  # (B, D)

        # 扩展到 (B, K, ...) 并行解码
        h_exp = h[:, None, :, :].expand(bsz, k_samples, seq_len, self.d_model).reshape(
            bsz * k_samples, seq_len, self.d_model
        )
        h_graph_exp = h_graph[:, None, :].expand(bsz, k_samples, self.d_model).reshape(bsz * k_samples, self.d_model)
        h_goal_exp = h_goal[:, None, :].expand(bsz, k_samples, self.d_model).reshape(bsz * k_samples, self.d_model)

        dec_k = self.dec_k_proj(h_exp).view(bsz * k_samples, seq_len, self.n_heads, self.d_model // self.n_heads)
        dec_v = self.dec_v_proj(h_exp).view(bsz * k_samples, seq_len, self.n_heads, self.d_model // self.n_heads)
        ptr_k = self.ptr_k_proj(h_exp)  # (BK, L, D)

        if dec_bias is not None:
            dec_bias_exp = dec_bias[:, None, :, :].expand(bsz, k_samples, seq_len, seq_len).reshape(
                bsz * k_samples, seq_len, seq_len
            )
        else:
            dec_bias_exp = None

        bk = bsz * k_samples
        batch_ar = torch.arange(bk, device=device)

        # 屏蔽 START(0) 与 GOAL(seq_len-1)，仅在 1..M 中选择
        visited = torch.zeros((bk, seq_len), dtype=torch.bool, device=device)
        visited[:, 0] = True
        visited[:, seq_len - 1] = True

        curr_idx = torch.zeros((bk,), dtype=torch.long, device=device)
        seq_steps = []
        log_prob_sum = torch.zeros((bk,), dtype=torch.float32, device=device)
        entropy_sum = torch.zeros((bk,), dtype=torch.float32, device=device)

        d_head = self.d_model // self.n_heads
        for step_t in range(m):
            h_curr = h_exp[batch_ar, curr_idx]  # (BK, D)
            ctx = self.ctx_proj(torch.cat([h_graph_exp, h_curr, h_goal_exp], dim=-1))  # (BK, D)

            # Glimpse 多头注意力（式 14）
            q_g = self.dec_q_glimpse(ctx).view(bk, self.n_heads, d_head)
            g_scores = torch.einsum("bhd,blhd->blh", q_g, dec_k) / math.sqrt(d_head)
            if dec_bias_exp is not None:
                cur_bias = dec_bias_exp[batch_ar, curr_idx]  # (BK, L)
                g_scores = g_scores + cur_bias[:, :, None]
            g_scores = g_scores.masked_fill(visited[:, :, None], -1e9)
            g_attn = F.softmax(g_scores, dim=1)
            glimpse = torch.einsum("blh,blhd->bhd", g_attn, dec_v).reshape(bk, self.d_model)
            u_t = self.dec_o_glimpse(glimpse) + ctx

            # 指针打分（式 12）
            q_p = self.ptr_q_proj(u_t)  # (BK, D)
            logits = torch.einsum("bd,bld->bl", q_p, ptr_k) / math.sqrt(self.d_model)
            if dec_bias_exp is not None:
                logits = logits + dec_bias_exp[batch_ar, curr_idx]
            logits = self.clip_logit * torch.tanh(logits / max(temperature, 1e-3))
            logits = logits.masked_fill(visited, -1e9)

            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            ent = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1)

            sample_ids = torch.arange(k_samples, device=device)[None, :].expand(bsz, k_samples).reshape(bk)
            forced_mask = None
            if step_t == 0 and first_step_diverse and k_samples >= m:
                # 开放变体 POMO 首步全覆盖：前 m 路强制覆盖全部首节点 1..M，其余路按分布采样
                forced_mask = sample_ids < m
                sampled = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
                forced_nodes = (sample_ids % m) + 1
                nxt_idx = torch.where(forced_mask, forced_nodes, sampled)
            elif greedy:
                nxt_idx = torch.argmax(logits, dim=-1)
            elif first_step_diverse and pomo_greedy_prefix and k_samples >= m:
                # 标准 POMO 混合解码：前 m 条多起点轨迹在后续步走确定性贪心，其余 K-m 条用局部生成器采样
                greedy_mask = sample_ids < m
                greedy_idx = torch.argmax(logits, dim=-1)
                sampled_idx = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
                nxt_idx = torch.where(greedy_mask, greedy_idx, sampled_idx)
            else:
                nxt_idx = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

            chosen_lp = log_probs[batch_ar, nxt_idx]
            if forced_mask is not None:
                # 强制指定的 POMO 首节点属于确定性探索构造而非策略采样，不计入 REINFORCE 梯度与熵
                chosen_lp = torch.where(forced_mask, torch.zeros_like(chosen_lp), chosen_lp)
                ent = torch.where(forced_mask, torch.zeros_like(ent), ent)
            log_prob_sum = log_prob_sum + chosen_lp
            entropy_sum = entropy_sum + ent

            visited = visited.clone()
            visited[batch_ar, nxt_idx] = True
            curr_idx = nxt_idx
            seq_steps.append(nxt_idx)

        seq = torch.stack(seq_steps, dim=-1).view(bsz, k_samples, m)
        return {
            "seq": seq,
            "log_prob_sum": log_prob_sum.view(bsz, k_samples),
            "entropy_sum": entropy_sum.view(bsz, k_samples),
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "arch": {
                "class": "OpenAttentionTSPNet",
                "model_type": self.model_type,
                "use_edge_bias": self.use_edge_bias,
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "n_layers": self.n_layers,
                "clip_logit": self.clip_logit,
            },
            "metadata": copy.deepcopy(self.metadata),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "OpenAttentionTSPNet":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        arch = payload["arch"]
        net = cls(
            model_type=str(arch["model_type"]),
            use_edge_bias=bool(arch["use_edge_bias"]),
            d_model=int(arch["d_model"]),
            n_heads=int(arch["n_heads"]),
            n_layers=int(arch["n_layers"]),
            clip_logit=float(arch.get("clip_logit", 10.0)),
            metadata=payload.get("metadata"),
        )
        net.load_state_dict(payload["state_dict"])
        return net.to(torch.device(device)).eval()


class NAR4TSPNet(nn.Module):
    """非自回归图神经网络边热图 TSP 求解器（对标 Xiao et al. NAR4TSP, AAAI 2024）。

    单次前向计算整张图的边转移对数热图 H_ij (B, L, L)，随后通过轻量并行掩码解码生成路径。
    """

    VERSION = 1

    def __init__(
        self,
        *,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        metadata: dict | None = None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.metadata = copy.deepcopy(metadata or {})

        self.node_embed = nn.Linear(5, self.d_model)
        self.edge_embed = nn.Sequential(
            nn.Linear(3, self.d_model // 2),
            nn.ReLU(),
            nn.Linear(self.d_model // 2, self.n_heads),
        )
        self.encoder_layers = nn.ModuleList(
            [_EdgeBiasedMHABlock(self.d_model, self.n_heads) for _ in range(self.n_layers)]
        )
        # 非自回归边热图头：拼接 (h_i, h_j, dx, dy, dist) 输出边得分 H_ij
        self.heatmap_head = nn.Sequential(
            nn.Linear(self.d_model * 2 + 3, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )

    def predict_heatmap(self, node_xy: torch.Tensor) -> torch.Tensor:
        """单次并行前向输出 (B, L, L) 边热图 logits。"""
        bsz, seq_len, _ = node_xy.shape
        roles = torch.zeros((bsz, seq_len, 3), dtype=node_xy.dtype, device=node_xy.device)
        roles[:, 0, 0] = 1.0
        roles[:, 1 : seq_len - 1, 1] = 1.0
        roles[:, seq_len - 1, 2] = 1.0
        h = self.node_embed(torch.cat([node_xy, roles], dim=-1))

        diff = node_xy[:, None, :, :] - node_xy[:, :, None, :]  # (B, L, L, 2)
        dist = torch.linalg.norm(diff, dim=-1, keepdim=True)
        e_geom = torch.cat([diff, dist], dim=-1)  # (B, L, L, 3)
        e_bias = self.edge_embed(e_geom)  # (B, L, L, H)

        for layer in self.encoder_layers:
            h = layer(h, edge_bias_heads=e_bias)

        hi = h[:, :, None, :].expand(bsz, seq_len, seq_len, self.d_model)
        hj = h[:, None, :, :].expand(bsz, seq_len, seq_len, self.d_model)
        pair_feat = torch.cat([hi, hj, e_geom], dim=-1)
        heatmap = 10.0 * torch.tanh(self.heatmap_head(pair_feat).squeeze(-1) / 10.0)
        return heatmap

    def decode(
        self,
        node_xy: torch.Tensor,
        *,
        num_samples: int = 1,
        greedy: bool = False,
        temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """基于单次生成的非自回归边热图执行快速解码。"""
        bsz, seq_len, _ = node_xy.shape
        m = seq_len - 2
        k_samples = int(num_samples)
        device = node_xy.device

        heatmap = self.predict_heatmap(node_xy)  # (B, L, L)
        hm_exp = heatmap[:, None, :, :].expand(bsz, k_samples, seq_len, seq_len).reshape(
            bsz * k_samples, seq_len, seq_len
        )
        bk = bsz * k_samples
        batch_ar = torch.arange(bk, device=device)

        visited = torch.zeros((bk, seq_len), dtype=torch.bool, device=device)
        visited[:, 0] = True
        visited[:, seq_len - 1] = True
        curr_idx = torch.zeros((bk,), dtype=torch.long, device=device)

        seq_steps = []
        log_prob_sum = torch.zeros((bk,), dtype=torch.float32, device=device)
        entropy_sum = torch.zeros((bk,), dtype=torch.float32, device=device)

        for _ in range(m):
            logits = hm_exp[batch_ar, curr_idx] / max(temperature, 1e-3)
            logits = logits.masked_fill(visited, -1e9)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            ent = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1)

            if greedy:
                nxt_idx = torch.argmax(logits, dim=-1)
            else:
                nxt_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)

            log_prob_sum = log_prob_sum + log_probs[batch_ar, nxt_idx]
            entropy_sum = entropy_sum + ent
            visited = visited.clone()
            visited[batch_ar, nxt_idx] = True
            curr_idx = nxt_idx
            seq_steps.append(nxt_idx)

        seq = torch.stack(seq_steps, dim=-1).view(bsz, k_samples, m)
        return {
            "seq": seq,
            "log_prob_sum": log_prob_sum.view(bsz, k_samples),
            "entropy_sum": entropy_sum.view(bsz, k_samples),
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "arch": {
                "class": "NAR4TSPNet",
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "n_layers": self.n_layers,
            },
            "metadata": copy.deepcopy(self.metadata),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "NAR4TSPNet":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        arch = payload["arch"]
        net = cls(
            d_model=int(arch["d_model"]),
            n_heads=int(arch["n_heads"]),
            n_layers=int(arch["n_layers"]),
            metadata=payload.get("metadata"),
        )
        net.load_state_dict(payload["state_dict"])
        return net.to(torch.device(device)).eval()
