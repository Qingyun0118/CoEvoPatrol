"""训练阶段 B1 混合校准头 C_φ(vec, grid, D_θ_dist_feats) 并在 1,690 校准航段上与阶段 A 严格对照。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from Decision.capability.features import COST_METRICS, GRID_CHANNELS
from Decision.capability.model import CapabilityNet
from Decision.capability.train import _batch_loss, _compute_train_stats, _roc_auc, _spearman_corr
from runtime import json_value, project_path, resolve_device, write_json

from .diffusion_model import LatentTrajectoryModel
from .schema import training_trajectory_schema
from .hybrid import HYBRID_VEC_DIM, HybridCapabilityEnsemble, extract_diffusion_dist_features


def _make_hybrid_loader(
    aug_vec: np.ndarray,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    vec_mean: np.ndarray,
    vec_std: np.ndarray,
    cost_scales: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    vn = ((aug_vec[indices] - vec_mean[None, :]) / vec_std[None, :]).astype(np.float32)
    gr = data["grid"][indices].astype(np.float32)
    cl = np.log1p(np.maximum(data["costs"][indices], 0.0) / cost_scales[None, :]).astype(np.float32)
    mc = np.clip(data["min_clear"][indices] / 10.0, -0.5, 4.0).astype(np.float32)
    co = data["collision"][indices].astype(np.float32)
    rc = data["reached"][indices].astype(np.float32)
    vr = data["valid_reach"][indices].astype(np.float32)
    tm = data["term"][indices].astype(np.float32)
    ds = TensorDataset(
        torch.from_numpy(vn),
        torch.from_numpy(gr),
        torch.from_numpy(cl),
        torch.from_numpy(mc),
        torch.from_numpy(co),
        torch.from_numpy(rc),
        torch.from_numpy(vr),
        torch.from_numpy(tm),
    )
    gen = torch.Generator().manual_seed(int(seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen if shuffle else None)


def train_hybrid_ensemble(
    *,
    dataset_dir: str | Path,
    diffusion_model_path: str | Path,
    output_dir: str | Path,
    num_members: int = 5,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    hidden_dim: int = 192,
    dropout: float = 0.05,
    num_samples: int = 8,
    ddim_steps: int = 10,
    seed: int = 0,
    device: str = "auto",
) -> dict:
    """与阶段 A 保持完全一致的训练超参、样本划分与 5 成员集成，仅增加 D_θ 18 维轨迹分布摘要输入。"""
    t0 = perf_counter()
    ds_dir = project_path(dataset_dir)
    diff_path = project_path(diffusion_model_path).resolve()
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)

    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    schema = training_trajectory_schema(manifest.get("config", {}))
    raw = np.load(ds_dir / manifest["dataset_file"])
    data = {k: raw[k] for k in raw.files}

    # 1. 用冻结 D_θ 一次性提取全部航段的 18 维分布摘要特征（与在线部署 100% 同口径）
    diff_model = LatentTrajectoryModel.load(diff_path, device=dev)
    for key, value in schema.items():
        if diff_model.metadata[key] != value:
            raise ValueError(f"扩散模型与混合模型数据集的 {key} 不一致，拒绝混用")
    dist_out = extract_diffusion_dist_features(
        diff_model,
        data["vec"],
        data["grid"],
        num_samples=int(num_samples),
        ddim_steps=int(ddim_steps),
        seed=int(seed) + 2026,
        batch_size=512,
    )
    aug_vec = np.concatenate([data["vec"].astype(np.float32), dist_out["traj_feat"]], axis=1)
    assert aug_vec.shape[1] == HYBRID_VEC_DIM

    splits = data["split"]
    tr_idx = np.flatnonzero(splits == 0)
    va_idx = np.flatnonzero(splits == 1)
    ca_idx = np.flatnonzero(splits == 2)

    vec_mean, vec_std, cost_scales, cost_means = _compute_train_stats(
        aug_vec[tr_idx], data["costs"][tr_idx], data["reached"][tr_idx]
    )

    members = []
    val_losses = []
    for m in range(int(num_members)):
        m_seed = int(seed) * 100 + m * 17 + 1
        torch.manual_seed(m_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(m_seed)
        rng = np.random.default_rng(m_seed)
        sampled_tr = rng.choice(tr_idx, size=len(tr_idx), replace=True) if int(num_members) > 1 else tr_idx

        tr_loader = _make_hybrid_loader(
            aug_vec, data, sampled_tr, vec_mean, vec_std, cost_scales, int(batch_size), True, m_seed
        )
        va_loader = _make_hybrid_loader(
            aug_vec, data, va_idx, vec_mean, vec_std, cost_scales, int(batch_size) * 2, False, m_seed
        )

        net = CapabilityNet(
            vec_dim=HYBRID_VEC_DIM,
            grid_channels=GRID_CHANNELS,
            hidden_dim=int(hidden_dim),
            dropout=float(dropout),
        ).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1))

        best_val = float("inf")
        best_sd = None
        patience = max(8, int(epochs) // 4)
        stale = 0
        for _ in range(int(epochs)):
            net.train()
            for batch in tr_loader:
                batch = tuple(t.to(dev) for t in batch)
                opt.zero_grad(set_to_none=True)
                loss, _ = _batch_loss(net(batch[0], batch[1]), batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            sched.step()

            net.eval()
            vsum = 0.0
            with torch.no_grad():
                for batch in va_loader:
                    batch = tuple(t.to(dev) for t in batch)
                    loss, _ = _batch_loss(net(batch[0], batch[1]), batch)
                    vsum += float(loss.cpu()) * len(batch[0])
            vmean = vsum / max(len(va_idx), 1)
            if vmean < best_val - 1e-5:
                best_val = vmean
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_sd is not None:
            net.load_state_dict(best_sd)
        members.append(net.eval())
        val_losses.append(float(best_val))

    ensemble = HybridCapabilityEnsemble(
        members,
        vec_mean=vec_mean,
        vec_std=vec_std,
        cost_scales=cost_scales,
        metadata={
            **schema,
            "source_checkpoint": manifest["source_checkpoint"],
            "diffusion_model_path": str(diff_path),
            "cost_means": [float(x) for x in cost_means],
            "member_val_losses": val_losses,
        },
        device=dev,
    )

    # 2. 校准集精度评估（与阶段 A 同 1,690 条航段精确对比）
    pred = ensemble.predict(aug_vec[ca_idx], data["grid"][ca_idx], kappa=1.0)
    true_costs = data["costs"][ca_idx]
    true_mc = data["min_clear"][ca_idx]
    true_coll = data["collision"][ca_idx].astype(np.int64)
    true_reach = data["reached"][ca_idx].astype(np.int64)
    valid_reach = data["valid_reach"][ca_idx] == 1
    reached_mask = true_reach == 1
    true_term = data["term"][ca_idx]

    cost_report = {}
    for i, name in enumerate(COST_METRICS):
        tv = true_costs[reached_mask, i]
        pv = pred["cost_mean"][reached_mask, i]
        cost_report[name] = {
            "hybrid_mae": float(np.mean(np.abs(pv - tv))),
            "hybrid_medae": float(np.median(np.abs(pv - tv))),
            "hybrid_spearman": _spearman_corr(tv, pv),
        }

    cos_err = np.clip(
        pred["term_mean"][reached_mask, 0] * true_term[reached_mask, 0]
        + pred["term_mean"][reached_mask, 1] * true_term[reached_mask, 1],
        -1.0,
        1.0,
    )
    h_deg = np.degrees(np.arccos(cos_err))

    ckpt_path = ensemble.save(out_dir / "hybrid_ensemble.pt")
    report = {
        "checkpoint": str(ckpt_path),
        "elapsed_seconds": float(perf_counter() - t0),
        "member_val_losses": val_losses,
        "calibration_evaluation": {
            "cal_num_legs": int(len(ca_idx)),
            "risk": {
                "collision_auc_mean": _roc_auc(true_coll, pred["p_coll_mean"]),
                "collision_auc_upper": _roc_auc(true_coll, pred["p_coll_upper"]),
                "reach_auc": _roc_auc(true_reach[valid_reach], pred["p_reach_mean"][valid_reach]),
                "min_clear_mae_m": float(np.mean(np.abs(pred["min_clear_mean"] - true_mc))),
                "min_clear_spearman": _spearman_corr(true_mc, pred["min_clear_mean"]),
            },
            "costs": cost_report,
            "terminal_state": {
                "heading_err_deg_median": float(np.median(h_deg)),
                "heading_err_deg_mean": float(np.mean(h_deg)),
            },
        },
    }
    write_json(out_dir / "hybrid_report.json", json_value(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="训练阶段 B1 混合校准能力模型 C_φ")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--diffusion-model", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--num-members", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--ddim-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    rep = train_hybrid_ensemble(
        dataset_dir=args.dataset_dir,
        diffusion_model_path=args.diffusion_model,
        output_dir=args.output_dir,
        num_members=args.num_members,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_samples=args.num_samples,
        ddim_steps=args.ddim_steps,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
