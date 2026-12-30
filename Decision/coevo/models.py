"""CoEvoPatrol 共享走廊编码器 + 路线 A（概率能力集成）与路线 B（无 AE 联合流匹配 OT-CFM）。

两条路线严格共享同一航段对齐输入 (ego_26, obs_12x11, mask_12)、同一编码骨干架构与统一推理输出契约。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import (
    ARRIVAL_DIM,
    CORRIDOR_MAX_OBSTACLES,
    COST_DIM,
    EGO_FEAT_DIM,
    JOINT_U_DIM,
    OBS_FEAT_DIM,
    TRAJ_NUM_POINTS,
)

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


class LegAlignedCorridorEncoder(nn.Module):
    """航段对齐走廊编码器：以 ego 为 Query 对掩码障碍集合执行 2 层轻量 Cross-Attention + 统计池化。"""

    def __init__(
        self,
        ego_dim: int = EGO_FEAT_DIM,
        obs_dim: int = OBS_FEAT_DIM,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.ego_mlp = nn.Sequential(
            nn.Linear(ego_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.obs_mlp = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.attn1 = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.attn2 = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(hidden_dim)

        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, ego: torch.Tensor, obs: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        """返回航段条件隐表征 h_leg: (B, hidden_dim)。"""
        ego_h = self.ego_mlp(ego)  # (B, D)
        obs_h = self.obs_mlp(obs)  # (B, M, D)
        # 防止全空掩码产生 Attention NaN
        valid = obs_mask > 0.5  # (B, M)
        any_valid = valid.any(dim=1)  # (B,)
        safe_valid = valid.clone()
        if not bool(any_valid.all()):
            safe_valid[~any_valid, 0] = True
        kpm = ~safe_valid  # True 表示忽略

        q = ego_h.unsqueeze(1)  # (B, 1, D)
        ctx1, _ = self.attn1(q, obs_h, obs_h, key_padding_mask=kpm, need_weights=False)
        q = self.norm1(q + ctx1)
        q = self.norm2(q + self.ffn1(q))
        ctx2, _ = self.attn2(q, obs_h, obs_h, key_padding_mask=kpm, need_weights=False)
        q = self.norm3(q + ctx2).squeeze(1)

        # 掩码最大池化捕获最危险障碍信号
        mask_exp = valid.unsqueeze(-1)
        neg_inf = torch.full_like(obs_h, -1e4)
        obs_masked = torch.where(mask_exp, obs_h, neg_inf)
        obs_max = obs_masked.max(dim=1).values
        obs_max = torch.where(any_valid.unsqueeze(-1), obs_max, torch.zeros_like(obs_max))

        return self.out_proj(torch.cat([ego_h, q, obs_max], dim=-1))


# =============================================================================
# 路线 A：航段对齐端到端概率能力集成（5 成员 + 分位数代价 + 零膨胀损耗 + WTA 多峰辅助轨迹）
# =============================================================================


class CapabilityEnsembleMember(nn.Module):
    """路线 A 单个集成成员：独立走廊编码器 + 4 个联合多任务输出头。"""

    def __init__(self, hidden_dim: int = 128, num_modes: int = 3):
        super().__init__()
        self.num_modes = int(num_modes)
        self.num_quantiles = len(QUANTILES)
        self.encoder = LegAlignedCorridorEncoder(hidden_dim=hidden_dim)

        # 1. 分位数代价头：输出基准 q10 与 4 个非负增量，保证分位数严格单调不交叉
        self.cost_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, COST_DIM * self.num_quantiles),
        )
        # 2. 风险与零膨胀损耗头：[coll_logit, fail_logit, dmg_pos_logit, dmg_pos_val]
        self.risk_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )
        # 3. 到达终态头：均值 + 对数方差
        self.arrival_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, ARRIVAL_DIM * 2),
        )
        # 4. 多峰 WTA 辅助轨迹头（3 模式 × 16 点 × 2 + 模式权重）
        self.traj_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.num_modes * TRAJ_NUM_POINTS * 2 + self.num_modes),
        )

    def forward(self, ego: torch.Tensor, obs: torch.Tensor, obs_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encoder(ego, obs, obs_mask)
        B = h.shape[0]

        raw_q = self.cost_head(h).view(B, COST_DIM, self.num_quantiles)
        q0 = raw_q[:, :, 0:1]
        deltas = F.softplus(raw_q[:, :, 1:])
        quantiles = torch.cat([q0, q0 + torch.cumsum(deltas, dim=-1)], dim=-1)  # (B, 5, 5)

        risk_out = self.risk_head(h)
        coll_logit = risk_out[:, 0]
        fail_logit = risk_out[:, 1]
        dmg_pos_logit = risk_out[:, 2]
        dmg_pos_val = F.softplus(risk_out[:, 3])  # 预测 log1p(10 * ΔD) | ΔD > 0

        arr_out = self.arrival_head(h)
        arr_mean = arr_out[:, :ARRIVAL_DIM]
        arr_logvar = torch.clamp(arr_out[:, ARRIVAL_DIM:], -6.0, 2.0)

        t_out = self.traj_head(h)
        traj_modes = t_out[:, : self.num_modes * TRAJ_NUM_POINTS * 2].view(B, self.num_modes, TRAJ_NUM_POINTS * 2)
        mode_logits = t_out[:, self.num_modes * TRAJ_NUM_POINTS * 2 :]

        return {
            "cost_quantiles": quantiles,
            "coll_logit": coll_logit,
            "fail_logit": fail_logit,
            "dmg_pos_logit": dmg_pos_logit,
            "dmg_pos_val": dmg_pos_val,
            "arr_mean": arr_mean,
            "arr_logvar": arr_logvar,
            "traj_modes": traj_modes,
            "mode_logits": mode_logits,
        }


class ProbabilisticCapabilityEnsemble(nn.Module):
    """路线 A 完整集成能力模型，内置温度校准与统一预测接口。"""

    supports_dynamic_geom_risk: bool = False

    def __init__(self, num_members: int = 5, hidden_dim: int = 128, num_modes: int = 3):
        super().__init__()
        self.num_members = int(num_members)
        self.hidden_dim = int(hidden_dim)
        self.num_modes = int(num_modes)
        self.members = nn.ModuleList(
            [CapabilityEnsembleMember(hidden_dim=hidden_dim, num_modes=num_modes) for _ in range(self.num_members)]
        )
        # 验证集温度校准参数（训练完成后拟合固化）
        self.register_buffer("coll_temperature", torch.tensor(1.0))
        self.register_buffer("cost_mean_norm", torch.zeros(COST_DIM))
        self.register_buffer("cost_std_norm", torch.ones(COST_DIM))
        self.register_buffer("quantiles_tensor", torch.tensor(QUANTILES, dtype=torch.float32))

    def compute_member_loss(
        self,
        member_idx: int,
        batch: dict[str, torch.Tensor],
        *,
        coll_pos_weight: float = 2.5,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        out = self.members[member_idx](batch["ego"], batch["obs"], batch["obs_mask"])
        target_cost = batch["cost_norm"]  # (B, 5)
        y_coll = batch["y_coll"]  # (B,)
        y_fail = batch["y_fail"]  # (B,)
        y_dmg_log = batch["dmg_log"]  # (B,) = log1p(10 * ΔD)
        y_arr = batch["arrival"]  # (B, 7)
        y_traj = batch["traj_local"]  # (B, 32)
        succ_mask = (1.0 - y_fail).clamp(0.0, 1.0)

        # 1. Pinball 分位数损失
        q_pred = out["cost_quantiles"]  # (B, 5, Q)
        err = target_cost.unsqueeze(-1) - q_pred
        tau = self.quantiles_tensor.view(1, 1, -1)
        pinball = torch.maximum(tau * err, (tau - 1.0) * err).mean()

        # 2. 碰撞、失败与零膨胀损耗损失
        pw = torch.tensor(float(coll_pos_weight), device=y_coll.device)
        loss_coll = F.binary_cross_entropy_with_logits(out["coll_logit"], y_coll, pos_weight=pw)
        loss_fail = F.binary_cross_entropy_with_logits(out["fail_logit"], y_fail, pos_weight=pw)
        has_dmg = (y_dmg_log > 1e-4).float()
        loss_dmg_cls = F.binary_cross_entropy_with_logits(out["dmg_pos_logit"], has_dmg, pos_weight=pw)
        if float(has_dmg.sum()) > 0.5:
            loss_dmg_reg = (
                F.smooth_l1_loss(out["dmg_pos_val"], y_dmg_log, reduction="none") * has_dmg
            ).sum() / has_dmg.sum().clamp_min(1.0)
        else:
            loss_dmg_reg = torch.zeros((), device=y_coll.device)

        # 3. 到达态 NLL（仅在成功航段上训练）
        if float(succ_mask.sum()) > 0.5:
            inv_var = torch.exp(-out["arr_logvar"])
            nll = 0.5 * (inv_var * (y_arr - out["arr_mean"]) ** 2 + out["arr_logvar"]).mean(dim=-1)
            loss_arr = (nll * succ_mask).sum() / succ_mask.sum().clamp_min(1.0)
        else:
            loss_arr = torch.zeros((), device=y_coll.device)

        # 4. 多峰 WTA 辅助轨迹损失
        modes = out["traj_modes"]  # (B, K, 32)
        mode_dists = F.smooth_l1_loss(
            modes, y_traj.unsqueeze(1).expand_as(modes), reduction="none"
        ).mean(dim=-1)  # (B, K)
        best_idx = mode_dists.argmin(dim=-1)  # (B,)
        loss_traj_geo = mode_dists.gather(1, best_idx.unsqueeze(1)).mean()
        loss_traj_cls = F.cross_entropy(out["mode_logits"], best_idx)

        total = (
            1.5 * pinball
            + 1.2 * loss_coll
            + 0.8 * loss_fail
            + 0.8 * loss_dmg_cls
            + 1.0 * loss_dmg_reg
            + 0.25 * loss_arr
            + 0.6 * loss_traj_geo
            + 0.15 * loss_traj_cls
        )
        return total, {
            "total": float(total.detach()),
            "pinball": float(pinball.detach()),
            "coll": float(loss_coll.detach()),
            "dmg": float((loss_dmg_cls + loss_dmg_reg).detach()),
            "traj": float(loss_traj_geo.detach()),
        }

    @torch.no_grad()
    def predict(
        self,
        ego: torch.Tensor,
        obs: torch.Tensor,
        obs_mask: torch.Tensor,
        *,
        kappa: float = 1.0,
        online_risk_bias: float = 0.0,
        online_cost_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """统一推理接口：返回归一化空间下的均值、认知标准差、风险上界与多峰参考轨迹。"""
        q50_list, q75_list, q90_list = [], [], []
        p_coll_list, p_fail_list, dmg_list, arr_list = [], [], [], []
        traj_modes_0 = None
        temp = float(self.coll_temperature.item())

        for m_idx, member in enumerate(self.members):
            out = member(ego, obs, obs_mask)
            q = out["cost_quantiles"]  # (B, 5, 5)
            q50_list.append(q[:, :, 2])
            q75_list.append(q[:, :, 3])
            q90_list.append(q[:, :, 4])

            p_c = torch.sigmoid((out["coll_logit"] + float(online_risk_bias)) / max(0.2, temp))
            p_f = torch.sigmoid((out["fail_logit"] + float(online_risk_bias)) / max(0.2, temp))
            p_d = torch.sigmoid((out["dmg_pos_logit"] + float(online_risk_bias)) / max(0.2, temp))
            exp_dmg = p_d * (torch.expm1(out["dmg_pos_val"].clamp(0.0, 2.8)) / 10.0)

            p_coll_list.append(p_c)
            p_fail_list.append(p_f)
            dmg_list.append(exp_dmg)
            arr_list.append(out["arr_mean"])
            if m_idx == 0:
                traj_modes_0 = out["traj_modes"]

        q50_s = torch.stack(q50_list, dim=0)  # (E, B, 5)
        q75_s = torch.stack(q75_list, dim=0)
        pc_s = torch.stack(p_coll_list, dim=0)  # (E, B)
        pf_s = torch.stack(p_fail_list, dim=0)
        dm_s = torch.stack(dmg_list, dim=0)
        ar_s = torch.stack(arr_list, dim=0)

        cost_mean = q50_s.mean(dim=0) * float(online_cost_scale)
        cost_epi_std = q50_s.std(dim=0, unbiased=False)
        cost_ucb = (q75_s.mean(dim=0) + float(kappa) * cost_epi_std) * float(online_cost_scale)

        p_coll_mean = pc_s.mean(dim=0).clamp(1e-4, 0.999)
        p_coll_std = pc_s.std(dim=0, unbiased=False)
        p_coll_ucb = (p_coll_mean + float(kappa) * p_coll_std).clamp(1e-4, 0.999)

        p_fail_mean = pf_s.mean(dim=0).clamp(1e-4, 0.999)
        dmg_mean = dm_s.mean(dim=0).clamp(0.0, 1.5)
        dmg_ucb = (dmg_mean + float(kappa) * dm_s.std(dim=0, unbiased=False)).clamp(0.0, 1.5)

        return {
            "cost_mean": cost_mean,
            "cost_ucb": cost_ucb,
            "cost_epi_std": cost_epi_std,
            "p_coll_mean": p_coll_mean,
            "p_coll_ucb": p_coll_ucb,
            "p_fail_mean": p_fail_mean,
            "dmg_mean": dmg_mean,
            "dmg_ucb": dmg_ucb,
            "arrival_mean": ar_s.mean(dim=0),
            "traj_samples": traj_modes_0,
            "epistemic_score": (cost_epi_std.mean(dim=-1) + 2.0 * p_coll_std),
        }


# =============================================================================
# 路线 B：无 AE 航段对齐联合条件流匹配（45D OT-CFM + 真轨迹一致性校验器 + CVaR）
# =============================================================================


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLMResBlock(nn.Module):
    """条件 FiLM 调制残差块，用于低维 45D 联合轨迹-终态-代价-损耗速度场建模。"""

    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.film = nn.Linear(cond_dim, dim * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + 0.5 * torch.tanh(scale)) + shift
        h = F.silu(self.fc1(h))
        h = self.fc2(F.silu(self.norm2(h)))
        return x + h


class OnlineResidualCapabilityHead(nn.Module):
    """实验 2/3 共用的冻结 F0 编码器上有界在线残差头（零初始化，第 0 版与 F0 逐位等价）。

    对齐 experiments/CoEvoLoopExperiments.md §3.4–3.5 与审阅口径：
      - 输入为冻结 F0 编码器表征 h_leg（128 维）；
      - 输出即时航段的归一化效率 4 维残差 [PL, PT, EC, Sm]（有界 [-eff_bound, +eff_bound]）
        与碰撞 logit 残差（有界 [-coll_bound, +coll_bound]）；
      - 碰撞残差在温度缩放前加入样本级 logit，重算均值与 UCB，并统一作用于首跳评分与 0.25 越限判断。
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        *,
        bottleneck_dim: int = 64,
        eff_bound: float = 0.5,
        coll_bound: float = 0.5,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.eff_bound = float(eff_bound)
        self.coll_bound = float(coll_bound)
        self.trunk = nn.Sequential(
            nn.Linear(self.hidden_dim, self.bottleneck_dim),
            nn.LayerNorm(self.bottleneck_dim),
            nn.SiLU(),
            nn.Linear(self.bottleneck_dim, self.bottleneck_dim),
            nn.SiLU(),
        )
        self.eff_out = nn.Linear(self.bottleneck_dim, 4)
        self.coll_out = nn.Linear(self.bottleneck_dim, 1)
        # 零初始化输出层，确保 500k 初始版本与冻结 F0 严格一致
        nn.init.zeros_(self.eff_out.weight)
        nn.init.zeros_(self.eff_out.bias)
        nn.init.zeros_(self.coll_out.weight)
        nn.init.zeros_(self.coll_out.bias)

    def forward(self, h_leg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.trunk(h_leg)
        delta_eff = self.eff_bound * torch.tanh(self.eff_out(feat))  # (B, 4)
        delta_coll = self.coll_bound * torch.tanh(self.coll_out(feat))  # (B, 1)
        return delta_eff, delta_coll


class JointFlowMatchingCapability(nn.Module):
    """路线 B 无 AE 航段对齐联合流匹配模型：联合生成 45D [轨迹32 + 到达态7 + 代价5 + 损耗1]。"""

    supports_dynamic_geom_risk: bool = True

    def __init__(self, hidden_dim: int = 128, flow_dim: int = 256, num_blocks: int = 4):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.flow_dim = int(flow_dim)
        self.encoder = LegAlignedCorridorEncoder(hidden_dim=hidden_dim)
        self.time_emb = SinusoidalTimeEmb(64)
        self.cond_proj = nn.Sequential(
            nn.Linear(hidden_dim + 64, flow_dim),
            nn.SiLU(),
            nn.Linear(flow_dim, flow_dim),
            nn.SiLU(),
        )
        self.in_proj = nn.Linear(JOINT_U_DIM, flow_dim)
        self.blocks = nn.ModuleList([FiLMResBlock(flow_dim, flow_dim) for _ in range(int(num_blocks))])
        self.out_norm = nn.LayerNorm(flow_dim)
        self.out_proj = nn.Linear(flow_dim, JOINT_U_DIM)

        # 严格仅在真实轨迹 τ_real 上训练的轨迹几何风险校验头（不含 dmg_log，彻底杜绝标签捷径泄露）
        self.real_verifier = nn.Sequential(
            nn.Linear(hidden_dim + TRAJ_NUM_POINTS * 2, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 3),  # [coll_logit, fail_logit, dmg_pos_val]
        )
        # 走廊先验风险头（仅依赖 h_leg，与多峰生成轨迹校验互补，稳定高 AUROC）
        self.prior_risk_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 2),  # [coll_logit, fail_logit]
        )

        self.register_buffer("coll_temperature", torch.tensor(1.0))
        self.register_buffer("cost_mean_norm", torch.zeros(COST_DIM))
        self.register_buffer("cost_std_norm", torch.ones(COST_DIM))
        # 对 45 维目标分别加权：轨迹32D (1.0)、到达态7D (0.6)、代价5D (2.5)、损耗1D (3.5)
        weights = np.ones(JOINT_U_DIM, dtype=np.float32)
        weights[32:39] = 0.6
        weights[39:44] = 2.5
        weights[44] = 3.5
        self.register_buffer("dim_weights", torch.tensor(weights, dtype=torch.float32))

    @staticmethod
    def pack_joint_target(batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat(
            [
                batch["traj_local"],  # 32
                batch["arrival"],  # 7
                batch["cost_norm"],  # 5
                batch["dmg_log"].unsqueeze(-1),  # 1
            ],
            dim=-1,
        )

    def velocity(self, u_t: torch.Tensor, t: torch.Tensor, h_leg: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(t)
        cond = self.cond_proj(torch.cat([h_leg, te], dim=-1))
        x = self.in_proj(u_t)
        for blk in self.blocks:
            x = blk(x, cond)
        return self.out_proj(self.out_norm(x))

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        *,
        coll_pos_weight: float = 2.5,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        h_leg = self.encoder(batch["ego"], batch["obs"], batch["obs_mask"])
        u1 = self.pack_joint_target(batch)  # (B, 45)
        B = u1.shape[0]
        u0 = torch.randn_like(u1)
        # 分层/均匀采样 t ∈ [0, 1]
        t = torch.rand(B, device=u1.device, dtype=u1.dtype)
        t_col = t.unsqueeze(-1)
        u_t = (1.0 - t_col) * u0 + t_col * u1
        target_v = u1 - u0
        pred_v = self.velocity(u_t, t, h_leg)

        w = self.dim_weights.view(1, -1)
        loss_cfm = (w * (pred_v - target_v) ** 2).mean()

        # 真轨迹几何一致性校验头：仅输入 (h_leg, traj_local) + 轻微坐标噪声提升对生成样本鲁棒性
        traj_noisy = batch["traj_local"] + 0.02 * torch.randn_like(batch["traj_local"])
        ver_in = torch.cat([h_leg, traj_noisy], dim=-1)
        ver_out = self.real_verifier(ver_in)
        prior_out = self.prior_risk_head(h_leg)
        pw = torch.tensor(float(coll_pos_weight), device=u1.device)
        loss_coll = 0.6 * F.binary_cross_entropy_with_logits(ver_out[:, 0], batch["y_coll"], pos_weight=pw) + \
                    0.4 * F.binary_cross_entropy_with_logits(prior_out[:, 0], batch["y_coll"], pos_weight=pw)
        loss_fail = 0.6 * F.binary_cross_entropy_with_logits(ver_out[:, 1], batch["y_fail"], pos_weight=pw) + \
                    0.4 * F.binary_cross_entropy_with_logits(prior_out[:, 1], batch["y_fail"], pos_weight=pw)
        has_dmg = (batch["dmg_log"] > 1e-4).float()
        if float(has_dmg.sum()) > 0.5:
            loss_dmg_ver = (
                F.smooth_l1_loss(F.softplus(ver_out[:, 2]), batch["dmg_log"], reduction="none") * has_dmg
            ).sum() / has_dmg.sum().clamp_min(1.0)
        else:
            loss_dmg_ver = torch.zeros((), device=u1.device)

        total = loss_cfm + 1.0 * loss_coll + 0.6 * loss_fail + 0.5 * loss_dmg_ver
        return total, {
            "total": float(total.detach()),
            "cfm": float(loss_cfm.detach()),
            "coll": float(loss_coll.detach()),
            "fail": float(loss_fail.detach()),
        }

    @torch.no_grad()
    def sample_joint(
        self,
        h_leg: torch.Tensor,
        *,
        num_samples: int = 8,
        num_steps: int = 4,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Heun 二阶 ODE 采样（4 步高精度直线流积分），返回 (B, K, 45)。"""
        B, D = h_leg.shape
        K = int(num_samples)
        h_rep = h_leg.unsqueeze(1).expand(B, K, D).reshape(B * K, D)
        u = torch.randn((B * K, JOINT_U_DIM), device=h_leg.device, dtype=h_leg.dtype, generator=generator)
        dt = 1.0 / float(num_steps)
        for s in range(int(num_steps)):
            t0 = torch.full((B * K,), s * dt, device=h_leg.device, dtype=h_leg.dtype)
            v0 = self.velocity(u, t0, h_rep)
            u_mid = u + dt * v0
            if s < int(num_steps) - 1:
                t1 = torch.full((B * K,), (s + 1) * dt, device=h_leg.device, dtype=h_leg.dtype)
                v1 = self.velocity(u_mid, t1, h_rep)
                u = u + 0.5 * dt * (v0 + v1)
            else:
                u = u_mid
        return u.view(B, K, JOINT_U_DIM)

    @torch.no_grad()
    def predict(
        self,
        ego: torch.Tensor,
        obs: torch.Tensor,
        obs_mask: torch.Tensor,
        *,
        kappa: float = 1.0,
        num_samples: int = 8,
        num_steps: int = 4,
        cvar_alpha: float = 0.25,
        online_risk_bias: float = 0.0,
        online_cost_scale: float = 1.0,
        generator: torch.Generator | None = None,
        residual_head: nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        """统一推理接口：并行生成 K 条自洽梦境样本，计算均值、CVaR 尾风险与真轨迹校验碰撞概率。"""
        h_leg = self.encoder(ego, obs, obs_mask)
        B = h_leg.shape[0]
        K = int(num_samples)
        samples = self.sample_joint(h_leg, num_samples=K, num_steps=num_steps, generator=generator)  # (B, K, 45)

        traj_s = samples[:, :, :32]  # (B, K, 32)
        arr_s = samples[:, :, 32:39]  # (B, K, 7)
        cost_s = samples[:, :, 39:44] * float(online_cost_scale)  # (B, K, 5)
        cost_mean_raw = cost_s.mean(dim=1)
        dmg_log_s = samples[:, :, 44].clamp(0.0, 2.8)  # (B, K)
        dmg_s = torch.expm1(dmg_log_s) / 10.0  # (B, K)

        # 对每条自洽生成轨迹调用几何一致性校验器，并与走廊先验风险融合（零标签泄露）
        h_rep = h_leg.unsqueeze(1).expand(B, K, -1)
        ver_in = torch.cat([h_rep, traj_s], dim=-1).reshape(B * K, -1)
        ver_out = self.real_verifier(ver_in).view(B, K, 3)
        prior_out = self.prior_risk_head(h_leg)  # (B, 2)
        temp = float(self.coll_temperature.item())
        coll_logit_s = 0.6 * ver_out[:, :, 0] + 0.4 * prior_out[:, 0:1]
        fail_logit_s = 0.6 * ver_out[:, :, 1] + 0.4 * prior_out[:, 1:2]

        if residual_head is not None:
            delta_eff, delta_coll = residual_head(h_leg)
            cost_s = cost_s.clone()
            cost_s[:, :, :4] = cost_s[:, :, :4] + delta_eff.unsqueeze(1)
            # 碰撞残差在温度缩放前加入样本级 logit，重算均值与 UCB 并统一作用于首跳评分与 0.25 越限判断
            coll_logit_s = coll_logit_s + delta_coll

        p_coll_s = torch.sigmoid((coll_logit_s + float(online_risk_bias)) / max(0.2, temp))
        p_fail_s = torch.sigmoid((fail_logit_s + float(online_risk_bias)) / max(0.2, temp))
        dmg_ver_s = p_coll_s * (torch.expm1(F.softplus(ver_out[:, :, 2]).clamp(0.0, 2.8)) / 10.0)
        dmg_comb_s = 0.5 * dmg_s + 0.5 * dmg_ver_s

        # 计算尾部 CVaR（取最差 top-k_tail 条生成轨迹的均值，捕捉双峰悬崖风险）
        k_tail = max(1, int(math.ceil(K * float(cvar_alpha))))
        cost_mean = cost_s.mean(dim=1)
        cost_std = cost_s.std(dim=1, unbiased=False)
        cost_cvar = torch.topk(cost_s, k_tail, dim=1).values.mean(dim=1)
        cost_ucb = 0.5 * cost_cvar + 0.5 * (cost_mean + float(kappa) * cost_std)

        p_coll_mean = p_coll_s.mean(dim=1).clamp(1e-4, 0.999)
        p_coll_cvar = torch.topk(p_coll_s, k_tail, dim=1).values.mean(dim=1)
        p_coll_ucb = (0.5 * p_coll_cvar + 0.5 * (p_coll_mean + float(kappa) * p_coll_s.std(dim=1, unbiased=False))).clamp(1e-4, 0.999)

        p_fail_mean = p_fail_s.mean(dim=1).clamp(1e-4, 0.999)
        dmg_mean = dmg_comb_s.mean(dim=1).clamp(0.0, 1.5)
        dmg_cvar = torch.topk(dmg_comb_s, k_tail, dim=1).values.mean(dim=1).clamp(0.0, 1.5)
        dmg_ucb = (0.6 * dmg_cvar + 0.4 * (dmg_mean + float(kappa) * dmg_comb_s.std(dim=1, unbiased=False))).clamp(0.0, 1.5)

        out = {
            "cost_mean": cost_mean,
            "cost_ucb": cost_ucb,
            "cost_epi_std": cost_std,
            "p_coll_mean": p_coll_mean,
            "p_coll_ucb": p_coll_ucb,
            "p_fail_mean": p_fail_mean,
            "dmg_mean": dmg_mean,
            "dmg_ucb": dmg_ucb,
            "arrival_mean": arr_s.mean(dim=1),
            "traj_samples": traj_s,
            "epistemic_score": (cost_std.mean(dim=-1) + 2.0 * p_coll_s.std(dim=1, unbiased=False)),
        }
        if residual_head is not None:
            # 保留未加效率残差的原始时钟均值给轨迹动态净空外推，不提供 p_coll_ucb_raw 旁路
            out["cost_mean_raw"] = cost_mean_raw
        return out


class DeterministicCapabilityRegressor(nn.Module):
    """实验 5 CapFlow 消融对照：确定性多任务回归模型 DetReg（与 OT-CFM 共享编码骨干、45D 目标与风险头）。

    结构对齐 experiments/CapFlowCapRouteAblation.md §3：
      - 保留 128 维 LegAlignedCorridorEncoder；
      - 编码向量分别经 Linear(128, 256) 得初值，经 Linear(128, 256)→SiLU→Linear(256, 256)→SiLU 得条件向量；
      - 串联 4 个共享条件向量的 FiLMResBlock(256, 256)，经 LayerNorm 与 Linear(256, 45) 直接回归 45D 目标；
      - 保留相同的 real_verifier（训练期用真轨迹+0.02高斯噪声、推理期仅用预测轨迹）与 prior_risk_head，
        0.6/0.4 融合碰撞/失败 logit、共用单温度与原损耗合成规则；
      - 每条边仅输出单条确定性轨迹 (B, 1, 32)，所有 UCB 字段等于点预测，标准差与 epistemic_score 为零。
    """

    supports_dynamic_geom_risk: bool = True

    def __init__(self, hidden_dim: int = 128, flow_dim: int = 256, num_blocks: int = 4):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.flow_dim = int(flow_dim)
        self.num_blocks = int(num_blocks)
        self.encoder = LegAlignedCorridorEncoder(hidden_dim=self.hidden_dim)
        self.in_proj = nn.Linear(self.hidden_dim, self.flow_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(self.hidden_dim, self.flow_dim),
            nn.SiLU(),
            nn.Linear(self.flow_dim, self.flow_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [FiLMResBlock(self.flow_dim, self.flow_dim) for _ in range(self.num_blocks)]
        )
        self.out_norm = nn.LayerNorm(self.flow_dim)
        self.out_proj = nn.Linear(self.flow_dim, JOINT_U_DIM)

        # 与 JointFlowMatchingCapability 结构完全一致的轨迹几何风险校验头与走廊先验风险头
        self.real_verifier = nn.Sequential(
            nn.Linear(self.hidden_dim + TRAJ_NUM_POINTS * 2, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 3),  # [coll_logit, fail_logit, dmg_pos_val]
        )
        self.prior_risk_head = nn.Sequential(
            nn.Linear(self.hidden_dim, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 2),  # [coll_logit, fail_logit]
        )

        self.register_buffer("coll_temperature", torch.tensor(1.0))
        self.register_buffer("cost_mean_norm", torch.zeros(COST_DIM))
        self.register_buffer("cost_std_norm", torch.ones(COST_DIM))
        weights = np.ones(JOINT_U_DIM, dtype=np.float32)
        weights[32:39] = 0.6
        weights[39:44] = 2.5
        weights[44] = 3.5
        self.register_buffer("dim_weights", torch.tensor(weights, dtype=torch.float32))

    @staticmethod
    def pack_joint_target(batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return JointFlowMatchingCapability.pack_joint_target(batch)

    def regress_joint(self, h_leg: torch.Tensor) -> torch.Tensor:
        """从走廊编码向量直接回归 45D [轨迹32 + 到达态7 + 代价5 + 对数损耗1]。"""
        cond = self.cond_proj(h_leg)
        x = self.in_proj(h_leg)
        for blk in self.blocks:
            x = blk(x, cond)
        return self.out_proj(self.out_norm(x))

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        *,
        coll_pos_weight: float = 2.5,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        h_leg = self.encoder(batch["ego"], batch["obs"], batch["obs_mask"])
        u1 = self.pack_joint_target(batch)  # (B, 45)
        pred_u = self.regress_joint(h_leg)

        w = self.dim_weights.view(1, -1)
        loss_reg = (w * (pred_u - u1) ** 2).mean()

        # 真轨迹几何一致性校验头：仅输入 (h_leg, traj_local + 0.02 高斯噪声)，不含 dmg_log
        traj_noisy = batch["traj_local"] + 0.02 * torch.randn_like(batch["traj_local"])
        ver_in = torch.cat([h_leg, traj_noisy], dim=-1)
        ver_out = self.real_verifier(ver_in)
        prior_out = self.prior_risk_head(h_leg)
        pw = torch.tensor(float(coll_pos_weight), device=u1.device)
        loss_coll = 0.6 * F.binary_cross_entropy_with_logits(ver_out[:, 0], batch["y_coll"], pos_weight=pw) + \
                    0.4 * F.binary_cross_entropy_with_logits(prior_out[:, 0], batch["y_coll"], pos_weight=pw)
        loss_fail = 0.6 * F.binary_cross_entropy_with_logits(ver_out[:, 1], batch["y_fail"], pos_weight=pw) + \
                    0.4 * F.binary_cross_entropy_with_logits(prior_out[:, 1], batch["y_fail"], pos_weight=pw)
        has_dmg = (batch["dmg_log"] > 1e-4).float()
        if float(has_dmg.sum()) > 0.5:
            loss_dmg_ver = (
                F.smooth_l1_loss(F.softplus(ver_out[:, 2]), batch["dmg_log"], reduction="none") * has_dmg
            ).sum() / has_dmg.sum().clamp_min(1.0)
        else:
            loss_dmg_ver = torch.zeros((), device=u1.device)

        total = loss_reg + 1.0 * loss_coll + 0.6 * loss_fail + 0.5 * loss_dmg_ver
        return total, {
            "total": float(total.detach()),
            "reg": float(loss_reg.detach()),
            "coll": float(loss_coll.detach()),
            "fail": float(loss_fail.detach()),
            "dmg_ver": float(loss_dmg_ver.detach()),
        }

    @torch.no_grad()
    def predict_fused_logits(
        self,
        ego: torch.Tensor,
        obs: torch.Tensor,
        obs_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """仅基于模型预测轨迹计算融合后的碰撞/失败 logit 与 45D 点预测（用于温度校准与推理）。"""
        h_leg = self.encoder(ego, obs, obs_mask)
        pred_u = self.regress_joint(h_leg)  # (B, 45)
        traj_pred = pred_u[:, :32]
        ver_in = torch.cat([h_leg, traj_pred], dim=-1)
        ver_out = self.real_verifier(ver_in)  # (B, 3)
        prior_out = self.prior_risk_head(h_leg)  # (B, 2)
        coll_logit = 0.6 * ver_out[:, 0] + 0.4 * prior_out[:, 0]
        fail_logit = 0.6 * ver_out[:, 1] + 0.4 * prior_out[:, 1]
        return {
            "pred_u": pred_u,
            "ver_out": ver_out,
            "coll_logit": coll_logit,
            "fail_logit": fail_logit,
        }

    @torch.no_grad()
    def predict(
        self,
        ego: torch.Tensor,
        obs: torch.Tensor,
        obs_mask: torch.Tensor,
        *,
        online_risk_bias: float = 0.0,
        online_cost_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """统一确定性推理接口：单轨迹 (B, 1, 32)，所有 UCB 等于点预测，标准差与 epistemic_score 为零。"""
        fused = self.predict_fused_logits(ego, obs, obs_mask)
        pred_u = fused["pred_u"]
        ver_out = fused["ver_out"]
        coll_logit = fused["coll_logit"]
        fail_logit = fused["fail_logit"]

        traj_pred = pred_u[:, :32]  # (B, 32)
        arr_pred = pred_u[:, 32:39]  # (B, 7)
        cost_pred = pred_u[:, 39:44] * float(online_cost_scale)  # (B, 5)
        dmg_log_pred = pred_u[:, 44].clamp(0.0, 2.8)  # (B,)
        dmg_reg = torch.expm1(dmg_log_pred) / 10.0  # (B,)

        temp = float(self.coll_temperature.item())
        p_coll_raw = torch.sigmoid((coll_logit + float(online_risk_bias)) / max(0.2, temp))
        p_fail_raw = torch.sigmoid((fail_logit + float(online_risk_bias)) / max(0.2, temp))
        dmg_ver = p_coll_raw * (torch.expm1(F.softplus(ver_out[:, 2]).clamp(0.0, 2.8)) / 10.0)
        dmg_comb = (0.5 * dmg_reg + 0.5 * dmg_ver).clamp(0.0, 1.5)

        p_coll = p_coll_raw.clamp(1e-4, 0.999)
        p_fail = p_fail_raw.clamp(1e-4, 0.999)

        return {
            "cost_mean": cost_pred,
            "cost_ucb": cost_pred,
            "cost_epi_std": torch.zeros_like(cost_pred),
            "p_coll_mean": p_coll,
            "p_coll_ucb": p_coll,
            "p_fail_mean": p_fail,
            "dmg_mean": dmg_comb,
            "dmg_ucb": dmg_comb,
            "arrival_mean": arr_pred,
            "traj_samples": traj_pred.unsqueeze(1),  # (B, 1, 32)
            "epistemic_score": torch.zeros_like(p_coll),
        }
