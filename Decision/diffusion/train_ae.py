"""训练阶段 B 轨迹自编码器（Enc / Dec），完成后冻结供隐空间扩散模型使用。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from Decision.capability.features import COST_METRICS
from Decision.capability.train import _roc_auc, _spearman_corr
from runtime import json_value, project_path, resolve_device, write_json

from .autoencoder import TrajectoryAutoencoder, evaluate_decoded_from_grid, pack_traj_scalars
from .schema import training_trajectory_schema


def _ae_loss(
    traj_rec: torch.Tensor,
    scalar_rec: torch.Tensor,
    z: torch.Tensor,
    traj_gt: torch.Tensor,
    scalar_gt: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    # 位置重建（重点加权以保证障碍净空精度，末点额外加权保证到达误差低）
    loss_xy = F.smooth_l1_loss(traj_rec[:, :, 0:2], traj_gt[:, :, 0:2], beta=0.02)
    loss_end = F.smooth_l1_loss(traj_rec[:, -1, 0:2], traj_gt[:, -1, 0:2], beta=0.02)
    # 航向 (cos, sin) 与速度、推力重建
    loss_cs = F.mse_loss(traj_rec[:, :, 2:4], traj_gt[:, :, 2:4])
    loss_end_cs = F.mse_loss(traj_rec[:, -1, 2:4], traj_gt[:, -1, 2:4])
    loss_vel = F.smooth_l1_loss(traj_rec[:, :, 4:6], traj_gt[:, :, 4:6], beta=0.1)
    loss_end_vel = F.smooth_l1_loss(traj_rec[:, -1, 4:6], traj_gt[:, -1, 4:6], beta=0.05)
    loss_th = F.smooth_l1_loss(traj_rec[:, :, 6:8], traj_gt[:, :, 6:8], beta=0.1)
    loss_end_th = F.smooth_l1_loss(traj_rec[:, -1, 6:8], traj_gt[:, -1, 6:8], beta=0.05)
    # 航段标量重建：[log1p(PL/150), log1p(PT/75), log1p(S_sm/2.5)] + reached BCE (+ v2 精确 log1p(EC/50000))
    if scalar_gt.shape[-1] >= 5:
        cont_rec = torch.cat([scalar_rec[:, :3], scalar_rec[:, 4:5]], dim=-1)
        cont_gt = torch.cat([scalar_gt[:, :3], scalar_gt[:, 4:5]], dim=-1)
    else:
        cont_rec = scalar_rec[:, :3]
        cont_gt = scalar_gt[:, :3]
    loss_sc = F.smooth_l1_loss(cont_rec, cont_gt, beta=0.1)
    loss_rc = F.binary_cross_entropy_with_logits(scalar_rec[:, 3], scalar_gt[:, 3])
    # 温和隐空间正则，避免隐向量尺度爆炸，便于后续扩散模型拟合
    loss_reg = torch.mean(z * z)

    total = (
        12.0 * loss_xy
        + 4.0 * loss_end
        + 2.0 * loss_cs
        + 1.5 * loss_end_cs
        + 1.0 * loss_vel
        + 1.0 * loss_end_vel
        + 1.5 * loss_th
        + 1.5 * loss_end_th
        + 2.0 * loss_sc
        + 0.5 * loss_rc
        + 1e-4 * loss_reg
    )
    return total, {
        "total": float(total.detach().cpu()),
        "xy": float(loss_xy.detach().cpu()),
        "sc": float(loss_sc.detach().cpu()),
    }


def train_autoencoder(
    *,
    dataset_dir: str | Path,
    output_dir: str | Path,
    latent_dim: int = 24,
    base_channels: int = 64,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 0,
    device: str = "auto",
) -> dict:
    """在阶段 A 采集的 15,208 条全航段上训练并评估轨迹自编码器。"""
    t0 = perf_counter()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    ds_dir = project_path(dataset_dir)
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    schema = training_trajectory_schema(manifest.get("config", {}))
    raw = np.load(ds_dir / manifest["dataset_file"])
    traj_all = raw["traj"].astype(np.float32)
    scalars_all = pack_traj_scalars(raw["traj_scalars"], raw["costs"], raw["reached"])
    splits = raw["split"]

    tr_idx = np.flatnonzero(splits == 0)
    va_idx = np.flatnonzero(splits == 1)
    ca_idx = np.flatnonzero(splits == 2)

    gen = torch.Generator().manual_seed(int(seed))
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(traj_all[tr_idx]), torch.from_numpy(scalars_all[tr_idx])),
        batch_size=int(batch_size),
        shuffle=True,
        generator=gen,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(traj_all[va_idx]), torch.from_numpy(scalars_all[va_idx])),
        batch_size=int(batch_size) * 2,
        shuffle=False,
    )

    dev = resolve_device(device)
    model = TrajectoryAutoencoder(latent_dim=int(latent_dim), base_channels=int(base_channels)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1))

    best_val = float("inf")
    best_state = None
    patience = max(12, int(epochs) // 4)
    stale = 0

    for _ in range(int(epochs)):
        model.train()
        for tr_b, sc_b in tr_loader:
            tr_b, sc_b = tr_b.to(dev), sc_b.to(dev)
            opt.zero_grad(set_to_none=True)
            tr_rec, sc_rec, z = model(tr_b, sc_b)
            loss, _ = _ae_loss(tr_rec, sc_rec, z, tr_b, sc_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for tr_b, sc_b in va_loader:
                tr_b, sc_b = tr_b.to(dev), sc_b.to(dev)
                tr_rec, sc_rec, z = model(tr_b, sc_b)
                loss, _ = _ae_loss(tr_rec, sc_rec, z, tr_b, sc_b)
                val_sum += float(loss.cpu()) * len(tr_b)
        val_mean = val_sum / max(len(va_idx), 1)
        if val_mean < best_val - 1e-5:
            best_val = val_mean
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # 在独立校准集（1,690 条）上检验几何与解析代价重建保真度
    with torch.no_grad():
        tr_ca = torch.from_numpy(traj_all[ca_idx]).to(dev)
        sc_ca = torch.from_numpy(scalars_all[ca_idx]).to(dev)
        rec_tr, rec_sc, _ = model(tr_ca, sc_ca)
        rec_tr_np = rec_tr.cpu().numpy()
        rec_sc_np = rec_sc.cpu().numpy()

    gt_xy = traj_all[ca_idx, :, :2] * 200.0
    pr_xy = rec_tr_np[:, :, :2] * 200.0
    pt_err = np.hypot(pr_xy[..., 0] - gt_xy[..., 0], pr_xy[..., 1] - gt_xy[..., 1])
    ade_m = float(np.mean(pt_err))
    fde_m = float(np.mean(pt_err[:, -1]))
    end_cos = np.clip(
        rec_tr_np[:, -1, 2] * traj_all[ca_idx, -1, 2] + rec_tr_np[:, -1, 3] * traj_all[ca_idx, -1, 3],
        -1.0,
        1.0,
    )
    end_h_deg = float(np.median(np.degrees(np.arccos(end_cos))))

    use_astar = bool(manifest.get("config", {}).get("use_astar", True))
    ev = evaluate_decoded_from_grid(
        rec_tr_np[:, None, :, :],
        rec_sc_np[:, None, :],
        raw["vec"][ca_idx, 0] * 200.0,
        raw["grid"][ca_idx, 0],
        use_astar=use_astar,
        traj_resampling=schema["traj_resampling"],
    )
    rec_costs = ev["costs_samples"][:, 0, :]
    true_costs = raw["costs"][ca_idx]
    reached_mask = raw["reached"][ca_idx] == 1
    cost_fidelity = {}
    for i, name in enumerate(COST_METRICS):
        t_v = true_costs[reached_mask, i]
        p_v = rec_costs[reached_mask, i]
        cost_fidelity[name] = {
            "mae": float(np.mean(np.abs(p_v - t_v))),
            "spearman": _spearman_corr(t_v, p_v),
        }

    meta = {
        "source_checkpoint": manifest["source_checkpoint"],
        "dataset_dir": str(ds_dir),
        **schema,
        "best_val_loss": float(best_val),
        "cal_ade_m": ade_m,
        "cal_fde_m": fde_m,
        "cal_end_heading_med_deg": end_h_deg,
    }
    ckpt_path = model.save(out_dir / "autoencoder.pt", metadata=meta)
    report = {
        "checkpoint": str(ckpt_path),
        "elapsed_seconds": float(perf_counter() - t0),
        "best_val_loss": float(best_val),
        "cal_reconstruction": {
            "ade_m": ade_m,
            "fde_m": fde_m,
            "end_heading_med_deg": end_h_deg,
            "min_clear_spearman_clipped15": _spearman_corr(
                np.clip(raw["min_clear"][ca_idx], 0.0, 15.0), ev["min_clear_samples"][:, 0]
            ),
            "collision_auc_from_neg_clear": _roc_auc(raw["collision"][ca_idx], -ev["min_clear_samples"][:, 0]),
            "costs": cost_fidelity,
        },
    }
    write_json(out_dir / "ae_report.json", json_value(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="训练阶段 B 轨迹自编码器")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--latent-dim", type=int, default=24)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    rep = train_autoencoder(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        latent_dim=args.latent_dim,
        base_channels=args.base_channels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
