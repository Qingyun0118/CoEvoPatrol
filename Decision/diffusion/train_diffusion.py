"""训练阶段 B 条件隐空间扩散模型 D_θ 并在 1,690 条校准航段上完成与阶段 A 的分布消融对比。"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from Decision.capability.features import COST_METRICS, GRID_CHANNELS, VEC_DIM
from Decision.capability.train import _roc_auc, _spearman_corr
from runtime import json_value, project_path, resolve_device, write_json

from .autoencoder import (
    TrajectoryAutoencoder,
    evaluate_decoded_from_grid,
    evaluate_decoded_trajectories,
    pack_traj_scalars,
)
from .diffusion_model import CondEncoder, LatentDenoiser, LatentTrajectoryModel, cosine_beta_schedule
from .schema import training_trajectory_schema


def _ema_update(target_mod: torch.nn.Module, source_mod: torch.nn.Module, decay: float = 0.995):
    with torch.no_grad():
        for tp, sp in zip(target_mod.parameters(), source_mod.parameters()):
            tp.data.mul_(decay).add_(sp.data, alpha=1.0 - decay)


def _encode_all_latents(
    ae: TrajectoryAutoencoder,
    traj: np.ndarray,
    scalars: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    ae.eval()
    zs = []
    with torch.no_grad():
        for i in range(0, len(traj), batch_size):
            tb = torch.from_numpy(traj[i : i + batch_size]).to(device)
            sb = torch.from_numpy(scalars[i : i + batch_size]).to(device)
            zs.append(ae.encode(tb, sb).cpu().numpy())
    return np.concatenate(zs, axis=0).astype(np.float32)


def _evaluate_calibration_split(
    model: LatentTrajectoryModel,
    data: dict[str, np.ndarray],
    cal_idx: np.ndarray,
    *,
    num_samples: int = 8,
    ddim_steps: int = 10,
) -> tuple[dict, dict]:
    """在 1,690 条独立校准航段上完成安全阈值校准与阶段 B vs. 阶段 A / 启发式全维度评估。"""
    vec_ca = data["vec"][cal_idx]
    grid_ca = data["grid"][cal_idx]
    true_costs = data["costs"][cal_idx]
    true_mc = data["min_clear"][cal_idx]
    true_coll = data["collision"][cal_idx].astype(np.int64)
    true_reach = data["reached"][cal_idx].astype(np.int64)
    valid_reach = data["valid_reach"][cal_idx] == 1
    reached_mask = true_reach == 1
    true_traj = data["traj"][cal_idx]
    true_term = data["term"][cal_idx]
    heur_costs = data["heur_costs"][cal_idx]

    tr_rec, sc_rec, _ = model.sample_trajectories(
        vec_ca, grid_ca, num_samples=num_samples, ddim_steps=ddim_steps, seed=12345
    )
    has_exact_geom = (
        "leg_start" in data
        and "leg_target" in data
        and "obstacles_padded" in data
        and "num_obstacles" in data
    )
    if has_exact_geom:
        starts_ca = data["leg_start"][cal_idx]
        targets_ca = data["leg_target"][cal_idx]
        obs_pad = data["obstacles_padded"][cal_idx]
        obs_cnt = data["num_obstacles"][cal_idx]
        obstacles_list = [
            [
                {"x": float(row[0]), "y": float(row[1]), "radius": float(row[2])}
                for row in obs_pad[i, : int(obs_cnt[i])]
            ]
            for i in range(len(cal_idx))
        ]
        boat_r = float(data["boat_radius"][cal_idx[0]]) if "boat_radius" in data else float(np.hypot(5.0, 2.5) / 2.0)
        ev = evaluate_decoded_trajectories(
            tr_rec, sc_rec, starts_ca, targets_ca, obstacles_list, boat_r,
            traj_resampling=model.metadata["traj_resampling"],
        )
        calibration_geometry = "exact_circle_segment"
    else:
        ev = evaluate_decoded_from_grid(
            tr_rec,
            sc_rec,
            vec_ca[:, 0] * 200.0,
            grid_ca[:, 0],
            use_astar=bool(model.metadata.get("use_astar", True)),
            traj_resampling=model.metadata["traj_resampling"],
        )
        calibration_geometry = "legacy_grid_fallback"

    costs_k = ev["costs_samples"]  # (N, K, 5)
    mc_k = ev["min_clear_samples"]  # (N, K)
    coll_k = ev["coll_samples"]  # (N, K)
    reach_k = ev["reach_prob_samples"]  # (N, K)
    term_k = ev["term_samples"]  # (N, K, 7)

    cost_mean = np.mean(costs_k, axis=1)
    mc_mean = np.mean(mc_k, axis=1)
    mc_q15 = np.quantile(mc_k, 0.15, axis=1)
    reach_mean = np.mean(reach_k, axis=1)

    smooth_coll = 1.0 / (1.0 + np.exp(np.clip(mc_k / 1.0, -15.0, 15.0)))
    p_coll_hard = np.mean(coll_k, axis=1)
    p_coll_smooth = np.mean(smooth_coll, axis=1)
    p_coll_score = 0.5 * p_coll_hard + 0.5 * p_coll_smooth

    # 1. 风险与安全判别 + Conformal 阈值曲线
    coll_auc_score = _roc_auc(true_coll, p_coll_score)
    coll_auc_q15 = _roc_auc(true_coll, -mc_q15)
    coll_auc_hard = _roc_auc(true_coll, p_coll_hard)
    reach_auc = _roc_auc(true_reach[valid_reach], reach_mean[valid_reach])

    pos_scores = np.sort(p_coll_score[true_coll == 1])
    neg_scores = p_coll_score[true_coll == 0]
    operating_points = {}
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.30):
        if len(pos_scores) > 0:
            q_i = max(0, min(len(pos_scores) - 1, int(np.floor(alpha * (len(pos_scores) + 1))) - 1))
            thresh = float(pos_scores[q_i])
            fnr = float(np.mean(pos_scores <= thresh))
            fpr = float(np.mean(neg_scores > thresh)) if len(neg_scores) > 0 else 0.0
        else:
            thresh, fnr, fpr = 0.20, 0.0, 0.0
        operating_points[f"alpha_{int(alpha * 100):02d}"] = {
            "threshold": thresh,
            "empirical_fnr": fnr,
            "empirical_fpr": fpr,
        }

    # 2. 期望代价点精度（与阶段 A 同口径对比）
    cost_report = {}
    for i, name in enumerate(COST_METRICS):
        t_v = true_costs[reached_mask, i]
        p_v = cost_mean[reached_mask, i]
        entry = {
            "diffusion_mae": float(np.mean(np.abs(p_v - t_v))),
            "diffusion_medae": float(np.median(np.abs(p_v - t_v))),
            "diffusion_spearman": _spearman_corr(t_v, p_v),
        }
        # 检验真实代价是否落在 K 条样本的 [min, max] 区间内（分布覆盖率）
        lo = np.min(costs_k[reached_mask, :, i], axis=1)
        hi = np.max(costs_k[reached_mask, :, i], axis=1)
        entry["empirical_k_coverage"] = float(np.mean((t_v >= lo) & (t_v <= hi)))
        if i < 4:
            h_col = heur_costs[reached_mask, i]
            vh = np.isfinite(h_col)
            if np.any(vh):
                entry["heuristic_mae"] = float(np.mean(np.abs(h_col[vh] - t_v[vh])))
                entry["heuristic_spearman"] = _spearman_corr(t_v[vh], h_col[vh])
        cost_report[name] = entry

    # 3. 分布式轨迹与多峰到达姿态指标（阶段 A 无法提供的分布能力）
    gt_xy = true_traj[reached_mask, :, :2] * 200.0  # (R, 32, 2)
    pr_xy = tr_rec[reached_mask, :, :, :2] * 200.0  # (R, K, 32, 2)
    pt_err = np.hypot(pr_xy[..., 0] - gt_xy[:, None, :, 0], pr_xy[..., 1] - gt_xy[:, None, :, 1])  # (R, K, 32)
    ade_k = np.mean(pt_err, axis=-1)  # (R, K)
    fde_k = pt_err[:, :, -1]  # (R, K)
    min_ade = float(np.mean(np.min(ade_k, axis=1)))
    mean_ade = float(np.mean(ade_k))
    min_fde = float(np.mean(np.min(fde_k, axis=1)))

    # 到达航向角误差：Best-of-K vs Mean-of-K（对比阶段 A 单点均值中位误差 59.5°）
    t_cos = true_term[reached_mask, 0][:, None]
    t_sin = true_term[reached_mask, 1][:, None]
    p_cos = term_k[reached_mask, :, 0]
    p_sin = term_k[reached_mask, :, 1]
    h_err_deg = np.degrees(np.arccos(np.clip(p_cos * t_cos + p_sin * t_sin, -1.0, 1.0)))  # (R, K)
    min_h_err_med = float(np.median(np.min(h_err_deg, axis=1)))
    min_h_err_mean = float(np.mean(np.min(h_err_deg, axis=1)))
    # 均值航向误差（将 K 个单位向量求均值，检验多峰平均退化）
    m_c = np.mean(p_cos, axis=1)
    m_s = np.mean(p_sin, axis=1)
    m_n = np.maximum(np.hypot(m_c, m_s), 1e-6)
    mean_h_err_med = float(
        np.median(np.degrees(np.arccos(np.clip((m_c / m_n) * true_term[reached_mask, 0] + (m_s / m_n) * true_term[reached_mask, 1], -1.0, 1.0))))
    )

    # 4. 困难场景失败轨迹生成比例校准（检查是否能真实生成失败/碰撞轨迹而非虚假安全）
    hard_mask = (vec_ca[:, 12] < 0.25) | (vec_ca[:, 16] > 0.08)
    gen_unreach_rate_all = float(np.mean(reach_k[valid_reach] < 0.5))
    true_unreach_rate_all = float(np.mean(1 - true_reach[valid_reach]))
    gen_coll_rate_all = float(np.mean(coll_k))
    true_coll_rate_all = float(np.mean(true_coll))
    hard_gen_coll = float(np.mean(coll_k[hard_mask])) if np.any(hard_mask) else 0.0
    hard_true_coll = float(np.mean(true_coll[hard_mask])) if np.any(hard_mask) else 0.0

    raw_alpha20 = float(operating_points["alpha_20"]["threshold"])
    deployed_coll_thresh = float(np.clip(raw_alpha20, 0.08, 0.40))
    deployed_fnr = float(np.mean(pos_scores <= deployed_coll_thresh)) if len(pos_scores) > 0 else 0.0
    deployed_fpr = float(np.mean(neg_scores > deployed_coll_thresh)) if len(neg_scores) > 0 else 0.0
    deployed_operating_point = {
        "threshold": deployed_coll_thresh,
        "raw_alpha20_threshold": raw_alpha20,
        "clipped": bool(abs(deployed_coll_thresh - raw_alpha20) > 1e-12),
        "empirical_fnr": deployed_fnr,
        "empirical_fpr": deployed_fpr,
    }

    safety_cal = {
        "clear_quantile": 0.15,
        "min_clear_threshold": 0.0,
        "collision_threshold": deployed_coll_thresh,
        "reach_threshold": 0.45,
        "smooth_risk_temp": 1.0,
        "calibration_geometry": calibration_geometry,
        "operating_points": operating_points,
        "deployed_operating_point": deployed_operating_point,
        "cal_num_legs": int(len(cal_idx)),
        "cal_collision_auc_score": coll_auc_score,
        "cal_collision_auc_q15": coll_auc_q15,
        "cal_reach_auc": reach_auc,
    }

    eval_report = {
        "cal_num_legs": int(len(cal_idx)),
        "cal_reached_legs": int(np.sum(reached_mask)),
        "num_samples_k": int(num_samples),
        "ddim_steps": int(ddim_steps),
        "risk": {
            "true_collision_rate": true_coll_rate_all,
            "generated_collision_rate": gen_coll_rate_all,
            "hard_true_collision_rate": hard_true_coll,
            "hard_generated_collision_rate": hard_gen_coll,
            "collision_auc_score": coll_auc_score,
            "collision_auc_q15": coll_auc_q15,
            "collision_auc_hard": coll_auc_hard,
            "true_unreached_rate": true_unreach_rate_all,
            "generated_unreached_rate": gen_unreach_rate_all,
            "reach_auc": reach_auc,
            "min_clear_spearman_clipped15": _spearman_corr(np.clip(true_mc, 0.0, 15.0), mc_mean),
            "operating_points": operating_points,
        },
        "costs": cost_report,
        "trajectory_distribution": {
            "mean_ade_m": mean_ade,
            "min_ade_best_of_k_m": min_ade,
            "min_fde_best_of_k_m": min_fde,
            "heading_err_mean_vec_med_deg": mean_h_err_med,
            "heading_err_best_of_k_med_deg": min_h_err_med,
            "heading_err_best_of_k_mean_deg": min_h_err_mean,
        },
    }
    return safety_cal, eval_report


def train_latent_diffusion(
    *,
    dataset_dir: str | Path,
    autoencoder_path: str | Path,
    output_dir: str | Path,
    timesteps: int = 100,
    cond_dim: int = 128,
    hidden_dim: int = 256,
    num_blocks: int = 4,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 1e-3,
    ema_decay: float = 0.995,
    num_eval_samples: int = 8,
    ddim_steps: int = 10,
    seed: int = 0,
    device: str = "auto",
) -> dict:
    """加载冻结自编码器，训练条件隐空间扩散模型并输出阶段 B 校准报告。"""
    t0 = perf_counter()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    ds_dir = project_path(dataset_dir)
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = resolve_device(device)
    ae, ae_meta = TrajectoryAutoencoder.load(project_path(autoencoder_path), device=dev)
    for p in ae.parameters():
        p.requires_grad_(False)

    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    schema = training_trajectory_schema(manifest.get("config", {}))
    for sem_key, value in schema.items():
        if ae_meta[sem_key] != value:
            raise ValueError(
                f"自编码器 {sem_key}={ae_meta[sem_key]!r} 与数据集 {sem_key}={value!r} 不一致，拒绝混用"
            )

    raw = np.load(ds_dir / manifest["dataset_file"])
    data = {k: raw[k] for k in raw.files}

    splits = data["split"]
    tr_idx = np.flatnonzero(splits == 0)
    va_idx = np.flatnonzero(splits == 1)
    ca_idx = np.flatnonzero(splits == 2)

    scalars_all = pack_traj_scalars(
        data["traj_scalars"], data["costs"], data["reached"], include_ec=(ae.scalar_dim >= 5)
    )
    z_all = _encode_all_latents(ae, data["traj"].astype(np.float32), scalars_all, dev)

    # 严格只在训练集上计算标准化统计量与冻结线性均值尺度
    vec_mean = np.mean(data["vec"][tr_idx], axis=0).astype(np.float32)
    vec_std = np.maximum(np.std(data["vec"][tr_idx], axis=0), 1e-3).astype(np.float32)
    z_mean = np.mean(z_all[tr_idx], axis=0).astype(np.float32)
    z_std = np.maximum(np.std(z_all[tr_idx], axis=0), 1e-3).astype(np.float32)

    reached_tr = (splits == 0) & (data["reached"] == 1)
    cost_means = np.maximum(np.mean(data["costs"][reached_tr], axis=0), 1e-3).astype(np.float32)

    vec_norm = ((data["vec"] - vec_mean[None, :]) / vec_std[None, :]).astype(np.float32)
    z_norm = ((z_all - z_mean[None, :]) / z_std[None, :]).astype(np.float32)
    grid_all = data["grid"].astype(np.float32)

    gen = torch.Generator().manual_seed(int(seed))
    tr_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(vec_norm[tr_idx]),
            torch.from_numpy(grid_all[tr_idx]),
            torch.from_numpy(z_norm[tr_idx]),
        ),
        batch_size=int(batch_size),
        shuffle=True,
        generator=gen,
    )
    va_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(vec_norm[va_idx]),
            torch.from_numpy(grid_all[va_idx]),
            torch.from_numpy(z_norm[va_idx]),
        ),
        batch_size=int(batch_size) * 2,
        shuffle=False,
    )

    cond_enc = CondEncoder(vec_dim=VEC_DIM, grid_channels=GRID_CHANNELS, cond_dim=int(cond_dim)).to(dev)
    denoiser = LatentDenoiser(
        latent_dim=ae.latent_dim,
        cond_dim=int(cond_dim),
        hidden_dim=int(hidden_dim),
        num_blocks=int(num_blocks),
    ).to(dev)
    ema_cond = copy.deepcopy(cond_enc).eval()
    ema_den = copy.deepcopy(denoiser).eval()

    betas = cosine_beta_schedule(int(timesteps)).to(dev)
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
    sqrt_ab = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_ab = torch.sqrt(1.0 - alphas_cumprod)

    params = list(cond_enc.parameters()) + list(denoiser.parameters())
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1))

    best_val = float("inf")
    best_cond_sd = None
    best_den_sd = None
    patience = max(18, int(epochs) // 4)
    stale = 0

    for epoch in range(int(epochs)):
        cond_enc.train()
        denoiser.train()
        for vb, gb, zb in tr_loader:
            vb, gb, zb = vb.to(dev), gb.to(dev), zb.to(dev)
            bsz = len(vb)
            # Conditional Flow Matching / Rectified Flow：z_t = (1-t)*z_0 + t*eps，预测速度 v = eps - z_0
            t = torch.rand((bsz,), device=dev, dtype=torch.float32)
            noise = torch.randn_like(zb)
            z_t = (1.0 - t[:, None]) * zb + t[:, None] * noise
            v_target = noise - zb

            opt.zero_grad(set_to_none=True)
            h_cond = cond_enc(vb, gb)
            v_pred = denoiser(z_t, t * float(timesteps), h_cond)
            loss = F.mse_loss(v_pred, v_target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

            _ema_update(ema_cond, cond_enc, decay=float(ema_decay))
            _ema_update(ema_den, denoiser, decay=float(ema_decay))
        sched.step()

        # 用固定种子噪声评估 EMA 模型在验证集上的流匹配速度损失
        ema_cond.eval()
        ema_den.eval()
        val_gen = torch.Generator(device=dev).manual_seed(999)
        val_sum = 0.0
        with torch.no_grad():
            for vb, gb, zb in va_loader:
                vb, gb, zb = vb.to(dev), gb.to(dev), zb.to(dev)
                bsz = len(vb)
                t = torch.rand((bsz,), device=dev, dtype=torch.float32, generator=val_gen)
                noise = torch.randn(zb.shape, device=dev, generator=val_gen)
                z_t = (1.0 - t[:, None]) * zb + t[:, None] * noise
                v_target = noise - zb
                v_pred = ema_den(z_t, t * float(timesteps), ema_cond(vb, gb))
                val_sum += float(F.mse_loss(v_pred, v_target).cpu()) * bsz
        val_mean = val_sum / max(len(va_idx), 1)
        if val_mean < best_val - 1e-5:
            best_val = val_mean
            best_cond_sd = {k: v.detach().cpu().clone() for k, v in ema_cond.state_dict().items()}
            best_den_sd = {k: v.detach().cpu().clone() for k, v in ema_den.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_cond_sd is not None:
        ema_cond.load_state_dict(best_cond_sd)
        ema_den.load_state_dict(best_den_sd)

    metadata = {
        "parameterization": "rectified_flow",
        "source_checkpoint": manifest["source_checkpoint"],
        "dataset_dir": str(ds_dir),
        "autoencoder_meta": ae_meta,
        **schema,
        "cost_means": [float(x) for x in cost_means],
        "best_val_denoise_mse": float(best_val),
        "train_config": {
            "timesteps": int(timesteps),
            "cond_dim": int(cond_dim),
            "hidden_dim": int(hidden_dim),
            "num_blocks": int(num_blocks),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "ema_decay": float(ema_decay),
            "seed": int(seed),
            "device": str(dev),
        },
    }
    model = LatentTrajectoryModel(
        ae,
        ema_cond,
        ema_den,
        vec_mean=vec_mean,
        vec_std=vec_std,
        z_mean=z_mean,
        z_std=z_std,
        timesteps=int(timesteps),
        metadata=metadata,
        device=dev,
    )
    safety_cal, cal_report = _evaluate_calibration_split(
        model, data, ca_idx, num_samples=int(num_eval_samples), ddim_steps=int(ddim_steps)
    )
    model.safety_calibration = safety_cal
    ckpt_path = model.save(out_dir / "diffusion_capability.pt")

    report = {
        "checkpoint": str(ckpt_path),
        "elapsed_seconds": float(perf_counter() - t0),
        "best_val_denoise_mse": float(best_val),
        "cost_means": {name: float(cost_means[i]) for i, name in enumerate(COST_METRICS)},
        "safety_calibration": safety_cal,
        "calibration_evaluation": cal_report,
    }
    write_json(out_dir / "diffusion_report.json", json_value(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="训练阶段 B 条件隐空间扩散模型")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--autoencoder", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timesteps", type=int, default=100)
    parser.add_argument("--cond-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-eval-samples", type=int, default=8)
    parser.add_argument("--ddim-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    rep = train_latent_diffusion(
        dataset_dir=args.dataset_dir,
        autoencoder_path=args.autoencoder,
        output_dir=args.output_dir,
        timesteps=args.timesteps,
        cond_dim=args.cond_dim,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_eval_samples=args.num_eval_samples,
        ddim_steps=args.ddim_steps,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
