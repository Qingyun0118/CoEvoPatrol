"""阶段 B 条件隐空间扩散模型 D_θ（Cosine Schedule + 10 步 DDIM 采样 + 解析物理评估）。

设计要点：
1. 条件编码器 CondEncoder 与阶段 A 共享完全相同的 23 维向量与 (3, 32, 16) 走廊栅格，严守信息边界；
2. 每条候选航段只编码一次条件向量 h_cond，再扩展至 K 条并行噪声样本执行 10 步 DDIM 去噪与一次性解码；
3. 解码后的 K 条轨迹直接进入解析物理评估，得到期望/风险代价、低分位最小净空与中位模态（medoid）到达状态；
4. 检查点完全自包含（冻结自编码器 + 扩散网络 + 标准化与安全校准参数），兼容 torch.load(..., weights_only=True)。
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from Decision.capability.features import COST_METRICS, GRID_CHANNELS, SAFETY_MARGIN_D0, VEC_DIM

from .autoencoder import SCALAR_DIM, TrajectoryAutoencoder, evaluate_decoded_trajectories
from .schema import trajectory_schema


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Nichol & Dhariwal 余弦噪声调度，适合低维隐空间短步数 DDIM 采样。"""
    steps = int(timesteps) + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 1e-4, 0.999).float()


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class CondEncoder(nn.Module):
    """将 (vec, grid) 编码为定长条件嵌入 h_cond（每条航段仅前向一次）。"""

    def __init__(
        self,
        vec_dim: int = VEC_DIM,
        grid_channels: int = GRID_CHANNELS,
        cond_dim: int = 128,
    ):
        super().__init__()
        self.vec_dim = int(vec_dim)
        self.grid_channels = int(grid_channels)
        self.cond_dim = int(cond_dim)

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
            nn.Linear(self.vec_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(160, self.cond_dim),
            nn.LayerNorm(self.cond_dim),
            nn.SiLU(),
        )

    def forward(self, vec: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        return self.out_proj(torch.cat([self.vec_mlp(vec), self.grid_conv(grid)], dim=-1))


class _FiLMResBlock(nn.Module):
    def __init__(self, hidden_dim: int, cond_dim: int, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.film = nn.Linear(cond_dim, hidden_dim * 2)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.fc1(F.silu(self.norm1(x)))
        scale, shift = self.film(c).chunk(2, dim=-1)
        h = h * (1.0 + scale) + shift
        h = self.fc2(self.drop(F.silu(self.norm2(h))))
        return x + h


class LatentDenoiser(nn.Module):
    """FiLM 条件残差去噪网络：预测标准化隐空间噪声 ε_θ(z_t, t, h_cond)。"""

    def __init__(
        self,
        latent_dim: int = 24,
        cond_dim: int = 128,
        hidden_dim: int = 256,
        num_blocks: int = 4,
        time_dim: int = 64,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.time_dim = int(time_dim)
        self.dropout_rate = float(dropout)

        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(self.time_dim),
            nn.Linear(self.time_dim, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )
        self.in_proj = nn.Linear(self.latent_dim, self.hidden_dim)
        self.blocks = nn.ModuleList(
            [_FiLMResBlock(self.hidden_dim, self.cond_dim, dropout=self.dropout_rate) for _ in range(self.num_blocks)]
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.latent_dim)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, h_cond: torch.Tensor) -> torch.Tensor:
        c = h_cond + self.time_emb(t)
        h = self.in_proj(z_t)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out_proj(F.silu(self.out_norm(h)))


def _select_medoid_terminal(z_samples: np.ndarray, reach_probs: np.ndarray, term_samples: np.ndarray) -> np.ndarray:
    """在 K 个采样中按可达掩码选取隐空间中位模态（medoid）对应的到达状态，避免多峰平均失真。"""
    bsz, k_num, _ = z_samples.shape
    out = np.empty((bsz, term_samples.shape[-1]), dtype=np.float32)
    for i in range(bsz):
        # 优先在预测可达的样本中求中位模态；若全不可达则选可达概率最高者
        valid = np.flatnonzero(reach_probs[i] >= 0.5)
        if len(valid) == 0:
            best_k = int(np.argmax(reach_probs[i]))
        elif len(valid) == 1:
            best_k = int(valid[0])
        else:
            sub = z_samples[i, valid]  # (V, D)
            diff = sub[:, None, :] - sub[None, :, :]
            dmat = np.sqrt(np.sum(diff * diff, axis=-1))
            best_k = int(valid[int(np.argmin(np.sum(dmat, axis=1)))])
        out[i] = term_samples[i, best_k]
    return out


class LatentTrajectoryModel:
    """阶段 B 完整自包含能力模型封装：冻结 AE + 条件隐空间扩散 + 批量 DDIM + 解析代价评估。"""

    VERSION = 1

    def __init__(
        self,
        autoencoder: TrajectoryAutoencoder,
        cond_encoder: CondEncoder,
        denoiser: LatentDenoiser,
        *,
        vec_mean: np.ndarray,
        vec_std: np.ndarray,
        z_mean: np.ndarray,
        z_std: np.ndarray,
        timesteps: int = 100,
        safety_calibration: dict | None = None,
        metadata: dict | None = None,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self.autoencoder = autoencoder.to(self.device).eval()
        self.cond_encoder = cond_encoder.to(self.device).eval()
        self.denoiser = denoiser.to(self.device).eval()

        self.timesteps = int(timesteps)
        self.parameterization = str((metadata or {}).get("parameterization", "rectified_flow"))
        self.betas = cosine_beta_schedule(self.timesteps).to(self.device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        self.vec_mean = np.asarray(vec_mean, dtype=np.float32).reshape(VEC_DIM)
        self.vec_std = np.maximum(np.asarray(vec_std, dtype=np.float32).reshape(VEC_DIM), 1e-4)
        self.z_mean = np.asarray(z_mean, dtype=np.float32).reshape(self.autoencoder.latent_dim)
        self.z_std = np.maximum(np.asarray(z_std, dtype=np.float32).reshape(self.autoencoder.latent_dim), 1e-4)

        self._sync_buffers()
        self.safety_calibration = copy.deepcopy(
            safety_calibration
            or {
                "clear_quantile": 0.15,
                "min_clear_threshold": 0.0,
                "collision_threshold": 0.15,
                "reach_threshold": 0.45,
                "smooth_risk_temp": 1.0,
            }
        )
        self.metadata = copy.deepcopy(metadata or {})
        schema = trajectory_schema(self.metadata, default_version=2 if autoencoder.scalar_dim == 5 else 1)
        if schema["traj_format_version"] == 2 and autoencoder.scalar_dim != 5:
            raise ValueError("轨迹格式 v2 必须包含 5 维标量（含独立 EC）")
        if "autoencoder_meta" in self.metadata:
            ae_meta = self.metadata["autoencoder_meta"]
            ae_schema = trajectory_schema(ae_meta)
            # 新格式完整比较；历史 AE 未记录的字段不能凭默认值与扩散模型制造冲突。
            checked_keys = schema.keys() if schema["traj_format_version"] == 2 else ae_meta.keys() & schema.keys()
            if any(ae_schema[key] != schema[key] for key in checked_keys):
                raise ValueError("扩散模型与内嵌自编码器的轨迹格式不一致")
        self.metadata.update(schema)

    def _sync_buffers(self):
        self.betas = self.betas.to(self.device)
        self.alphas = self.alphas.to(self.device)
        self.alphas_cumprod = self.alphas_cumprod.to(self.device)
        self._vec_mean_t = torch.as_tensor(self.vec_mean, device=self.device)
        self._vec_std_t = torch.as_tensor(self.vec_std, device=self.device)
        self._z_mean_t = torch.as_tensor(self.z_mean, device=self.device)
        self._z_std_t = torch.as_tensor(self.z_std, device=self.device)

    def to(self, device: str | torch.device) -> "LatentTrajectoryModel":
        self.device = torch.device(device)
        self.autoencoder.to(self.device).eval()
        self.cond_encoder.to(self.device).eval()
        self.denoiser.to(self.device).eval()
        self._sync_buffers()
        return self

    @torch.no_grad()
    def sample_trajectories(
        self,
        vec_batch: np.ndarray,
        grid_batch: np.ndarray,
        *,
        num_samples: int = 8,
        ddim_steps: int = 10,
        seed: int | None = 0,
        batch_size: int = 512,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """批量条件 DDIM 采样并解码为 K 条局部对齐轨迹与标量。

        Returns:
            (traj_rec (B, K, 32, 8), scalar_rec (B, K, scalar_dim), z_samples (B, K, D))
        """
        vec_np = np.asarray(vec_batch, dtype=np.float32).reshape(-1, VEC_DIM)
        grid_np = np.asarray(grid_batch, dtype=np.float32).reshape(-1, GRID_CHANNELS, 32, 16)
        n = len(vec_np)
        k_num = int(num_samples)
        d_dim = self.autoencoder.latent_dim
        s_dim = int(self.autoencoder.scalar_dim)
        if n == 0:
            return (
                np.zeros((0, k_num, self.autoencoder.traj_len, self.autoencoder.traj_channels), dtype=np.float32),
                np.zeros((0, k_num, s_dim), dtype=np.float32),
                np.zeros((0, k_num, d_dim), dtype=np.float32),
            )

        # 确定性时间步序列：Rectified Flow 使用 t in [1 -> 0] 二阶中点 ODE，彻底避免 DDIM 端点除零放大
        use_rf = self.parameterization == "rectified_flow"
        if not use_rf:
            steps = np.linspace(max(self.timesteps - 5, 1), 0, int(ddim_steps), dtype=np.int64)
            steps = np.unique(steps)[::-1]
        else:
            t_grid = np.linspace(1.0, 0.0, int(ddim_steps) + 1, dtype=np.float32)

        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(int(seed))

        traj_chunks, scalar_chunks, z_chunks = [], [], []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b = end - start
            v_t = (torch.as_tensor(vec_np[start:end], device=self.device) - self._vec_mean_t) / self._vec_std_t
            g_t = torch.as_tensor(grid_np[start:end], device=self.device)
            h_cond = self.cond_encoder(v_t, g_t)  # (b, cond_dim)
            h_rep = h_cond.unsqueeze(1).expand(b, k_num, -1).reshape(b * k_num, -1)

            z_t = torch.randn((b * k_num, d_dim), device=self.device, generator=gen if seed is not None else None)
            if use_rf:
                # 10 步二阶中点 ODE（Heun/Midpoint）：z_{t - dt} = z_t - dt * v(z_mid, t_mid)
                for idx_s in range(len(t_grid) - 1):
                    t_cur = float(t_grid[idx_s])
                    t_nxt = float(t_grid[idx_s + 1])
                    dt = t_cur - t_nxt
                    t_cur_t = torch.full((b * k_num,), t_cur * float(self.timesteps), device=self.device, dtype=torch.float32)
                    v1 = self.denoiser(z_t, t_cur_t, h_rep)
                    z_mid = z_t - (0.5 * dt) * v1
                    t_mid_t = torch.full(
                        (b * k_num,), (t_cur - 0.5 * dt) * float(self.timesteps), device=self.device, dtype=torch.float32
                    )
                    v_mid = self.denoiser(z_mid, t_mid_t, h_rep)
                    z_t = z_t - dt * v_mid
                z_t = torch.clamp(z_t, -6.0, 6.0)
            else:
                for idx_s, t_cur in enumerate(steps):
                    t_tensor = torch.full((b * k_num,), int(t_cur), device=self.device, dtype=torch.long)
                    eps = self.denoiser(z_t, t_tensor, h_rep)
                    ab_cur = self.alphas_cumprod[int(t_cur)]
                    sqrt_ab = torch.sqrt(ab_cur)
                    sqrt_one_minus = torch.sqrt(torch.clamp(1.0 - ab_cur, min=1e-8))
                    z0_pred = torch.clamp((z_t - sqrt_one_minus * eps) / torch.clamp(sqrt_ab, min=1e-3), -6.0, 6.0)
                    if idx_s + 1 < len(steps):
                        t_prev = int(steps[idx_s + 1])
                        ab_prev = self.alphas_cumprod[t_prev]
                        z_t = torch.sqrt(ab_prev) * z0_pred + torch.sqrt(torch.clamp(1.0 - ab_prev, min=0.0)) * eps
                    else:
                        z_t = z0_pred

            z_denorm = z_t * self._z_std_t[None, :] + self._z_mean_t[None, :]
            tr_rec, sc_rec = self.autoencoder.decode(z_denorm)
            traj_chunks.append(tr_rec.view(b, k_num, self.autoencoder.traj_len, self.autoencoder.traj_channels).cpu().numpy())
            scalar_chunks.append(sc_rec.view(b, k_num, s_dim).cpu().numpy())
            z_chunks.append(z_t.view(b, k_num, d_dim).cpu().numpy())

        return (
            np.concatenate(traj_chunks, axis=0),
            np.concatenate(scalar_chunks, axis=0),
            np.concatenate(z_chunks, axis=0),
        )

    def predict_and_evaluate(
        self,
        vec_batch: np.ndarray,
        grid_batch: np.ndarray,
        starts: np.ndarray,
        targets: np.ndarray,
        obstacles,
        boat_radius: float,
        *,
        num_samples: int = 8,
        ddim_steps: int = 10,
        seed: int | None = 0,
        clear_quantile: float | None = None,
        smooth_risk_temp: float | None = None,
    ) -> dict[str, np.ndarray]:
        """采样 K 条轨迹并解析汇总期望/方差代价、尾部碰撞风险、低分位净空与中位模态到达状态。"""
        traj_rec, scalar_rec, z_samples = self.sample_trajectories(
            vec_batch, grid_batch, num_samples=num_samples, ddim_steps=ddim_steps, seed=seed
        )
        ev = evaluate_decoded_trajectories(
            traj_rec, scalar_rec, starts, targets, obstacles, boat_radius, d0=SAFETY_MARGIN_D0,
            traj_resampling=self.metadata["traj_resampling"],
        )

        q_val = float(
            self.safety_calibration.get("clear_quantile", 0.15) if clear_quantile is None else clear_quantile
        )
        temp = float(
            self.safety_calibration.get("smooth_risk_temp", 1.0) if smooth_risk_temp is None else smooth_risk_temp
        )

        costs = ev["costs_samples"]  # (B, K, 5)
        mc = ev["min_clear_samples"]  # (B, K)
        coll_hard = ev["coll_samples"]  # (B, K)
        reach = ev["reach_prob_samples"]  # (B, K)

        # 平滑碰撞风险分数：综合几何接触比例与近障碍尾部概率（避免 K=8 时纯二值量化过粗）
        smooth_coll = 1.0 / (1.0 + np.exp(np.clip(mc / max(temp, 0.1), -15.0, 15.0)))
        p_coll_hard = np.mean(coll_hard, axis=1)
        p_coll_smooth = np.mean(smooth_coll, axis=1)
        p_coll_score = (0.5 * p_coll_hard + 0.5 * p_coll_smooth).astype(np.float32)

        min_clear_q = np.quantile(mc, q_val, axis=1).astype(np.float32)
        min_clear_mean = np.mean(mc, axis=1).astype(np.float32)
        p_reach_mean = np.mean(reach, axis=1).astype(np.float32)
        p_reach_std = np.std(reach, axis=1).astype(np.float32)
        p_reach_lower = np.clip(p_reach_mean - 0.5 * p_reach_std, 0.0, 1.0).astype(np.float32)

        term_medoid = _select_medoid_terminal(z_samples, reach, ev["term_samples"])

        return {
            "cost_mean": np.mean(costs, axis=1).astype(np.float32),
            "cost_std": np.std(costs, axis=1).astype(np.float32),
            "p_coll_hard": p_coll_hard.astype(np.float32),
            "p_coll_smooth": p_coll_smooth.astype(np.float32),
            "p_coll_score": p_coll_score,
            "p_reach_mean": p_reach_mean,
            "p_reach_lower": p_reach_lower,
            "min_clear_mean": min_clear_mean,
            "min_clear_q": min_clear_q,
            "term_medoid": term_medoid,
            # 保留逐样本明细供评估与消融诊断使用
            "costs_samples": costs,
            "min_clear_samples": mc,
            "coll_samples": coll_hard,
            "reach_prob_samples": reach,
            "world_xy": ev["world_xy"],
            "term_samples": ev["term_samples"],
            "traj_rec": traj_rec,
            "end_err_m": ev["end_err_m"],
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "timesteps": self.timesteps,
            "ae_arch": {
                "traj_len": self.autoencoder.traj_len,
                "traj_channels": self.autoencoder.traj_channels,
                "scalar_dim": self.autoencoder.scalar_dim,
                "latent_dim": self.autoencoder.latent_dim,
                "base_channels": self.autoencoder.base_channels,
            },
            "cond_arch": {
                "vec_dim": self.cond_encoder.vec_dim,
                "grid_channels": self.cond_encoder.grid_channels,
                "cond_dim": self.cond_encoder.cond_dim,
            },
            "denoiser_arch": {
                "latent_dim": self.denoiser.latent_dim,
                "cond_dim": self.denoiser.cond_dim,
                "hidden_dim": self.denoiser.hidden_dim,
                "num_blocks": self.denoiser.num_blocks,
                "time_dim": self.denoiser.time_dim,
                "dropout": self.denoiser.dropout_rate,
            },
            "vec_mean": [float(x) for x in self.vec_mean],
            "vec_std": [float(x) for x in self.vec_std],
            "z_mean": [float(x) for x in self.z_mean],
            "z_std": [float(x) for x in self.z_std],
            "cost_metrics": list(COST_METRICS),
            "safety_calibration": copy.deepcopy(self.safety_calibration),
            "metadata": copy.deepcopy(self.metadata),
            "ae_state_dict": {k: v.detach().cpu() for k, v in self.autoencoder.state_dict().items()},
            "cond_state_dict": {k: v.detach().cpu() for k, v in self.cond_encoder.state_dict().items()},
            "denoiser_state_dict": {k: v.detach().cpu() for k, v in self.denoiser.state_dict().items()},
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "LatentTrajectoryModel":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("version") != cls.VERSION:
            raise ValueError(f"不支持的阶段 B 扩散能力模型版本：{payload.get('version')}")
        ae_a = payload["ae_arch"]
        ae = TrajectoryAutoencoder(
            traj_len=int(ae_a["traj_len"]),
            traj_channels=int(ae_a["traj_channels"]),
            scalar_dim=int(ae_a["scalar_dim"]),
            latent_dim=int(ae_a["latent_dim"]),
            base_channels=int(ae_a["base_channels"]),
        )
        ae.load_state_dict(payload["ae_state_dict"])

        c_a = payload["cond_arch"]
        cond = CondEncoder(
            vec_dim=int(c_a["vec_dim"]),
            grid_channels=int(c_a["grid_channels"]),
            cond_dim=int(c_a["cond_dim"]),
        )
        cond.load_state_dict(payload["cond_state_dict"])

        d_a = payload["denoiser_arch"]
        den = LatentDenoiser(
            latent_dim=int(d_a["latent_dim"]),
            cond_dim=int(d_a["cond_dim"]),
            hidden_dim=int(d_a["hidden_dim"]),
            num_blocks=int(d_a["num_blocks"]),
            time_dim=int(d_a["time_dim"]),
            dropout=float(d_a.get("dropout", 0.05)),
        )
        den.load_state_dict(payload["denoiser_state_dict"])

        return cls(
            ae,
            cond,
            den,
            vec_mean=np.asarray(payload["vec_mean"], dtype=np.float32),
            vec_std=np.asarray(payload["vec_std"], dtype=np.float32),
            z_mean=np.asarray(payload["z_mean"], dtype=np.float32),
            z_std=np.asarray(payload["z_std"], dtype=np.float32),
            timesteps=int(payload["timesteps"]),
            safety_calibration=payload.get("safety_calibration"),
            metadata=payload.get("metadata"),
            device=device,
        )
