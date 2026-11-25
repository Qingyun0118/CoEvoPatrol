"""训练阶段 A 确定性航段能力模型（5 成员集成）并完成校准集安全标定与基线对比。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from runtime import json_value, project_path, resolve_device, write_json

from .features import COST_METRICS, GRID_CHANNELS, TERM_DIM, VEC_DIM
from .model import CapabilityEnsemble, CapabilityNet


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0 else None


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """无第三方依赖的精确 Mann-Whitney ROC-AUC 计算。"""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    # 处理并列分数（平均秩）
    sorted_s = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    n_pos, n_neg = float(len(pos)), float(len(neg))
    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def _compute_train_stats(vec_train: np.ndarray, costs_train: np.ndarray, reached_train: np.ndarray):
    vec_mean = np.mean(vec_train, axis=0).astype(np.float32)
    vec_std = np.maximum(np.std(vec_train, axis=0), 1e-3).astype(np.float32)

    reached_costs = costs_train[reached_train == 1]
    if len(reached_costs) == 0:
        reached_costs = costs_train
    cost_means = np.maximum(np.mean(reached_costs, axis=0), 1e-3).astype(np.float32)
    scales = np.zeros(len(COST_METRICS), dtype=np.float32)
    for i in range(len(COST_METRICS)):
        col = reached_costs[:, i]
        med = float(np.median(col))
        if med > 1e-2:
            scales[i] = med
        else:
            # 安全裕度等零膨胀指标改用正样本中位数（若全零则退回 10.0）
            pos = col[col > 1e-6]
            scales[i] = float(np.median(pos)) if len(pos) else 10.0
    scales = np.maximum(scales, 1e-3).astype(np.float32)
    return vec_mean, vec_std, scales, cost_means


def _batch_loss(
    out: dict[str, torch.Tensor],
    batch: tuple[torch.Tensor, ...],
    *,
    feature_version: int = 1,
) -> tuple[torch.Tensor, dict[str, float]]:
    _, _, cost_log_t, min_clear_t, coll_t, reach_t, valid_reach_t, term_t = batch

    reached_mask = (reach_t > 0.5).float()
    n_reached = reached_mask.sum().clamp_min(1.0)
    valid_mask = (valid_reach_t > 0.5).float()
    n_valid = valid_mask.sum().clamp_min(1.0)

    if int(feature_version) == 2:
        # v2 安全优先 + 长尾平滑度增强损失：
        # 1. 代价对数回归：加重平滑度 (idx 3) 与安全裕度 (idx 4) 权重，改善长尾急转与近障预测
        metric_w = torch.tensor([1.0, 1.0, 1.0, 1.6, 1.4], device=cost_log_t.device, dtype=cost_log_t.dtype)
        metric_w = metric_w / metric_w.mean()
        cost_err = (F.huber_loss(out["cost_log"], cost_log_t, delta=0.35, reduction="none") * metric_w[None, :]).mean(dim=-1)
        loss_cost = (cost_err * reached_mask).sum() / n_reached

        # 2. 非对称 Focal 碰撞损失：对真实碰撞样本赋予 2.5 倍漏报惩罚 + focal 难例聚焦
        bce_raw = F.binary_cross_entropy_with_logits(out["coll_logit"], coll_t, reduction="none")
        pt = torch.exp(-bce_raw)
        alpha = torch.where(coll_t > 0.5, torch.full_like(coll_t, 2.5), torch.ones_like(coll_t))
        loss_coll = (alpha * ((1.0 - pt) ** 1.5) * bce_raw).mean()

        # 3. 可达二分类
        reach_bce = F.binary_cross_entropy_with_logits(out["reach_logit"], reach_t, reduction="none")
        loss_reach = (reach_bce * valid_mask).sum() / n_valid

        # 4. 最小净空回归（加倍权以精细分辨窄通道净空）
        loss_mc = F.huber_loss(out["min_clear_scaled"], min_clear_t, delta=0.35)

        # 5. 到达状态回归
        term_err = F.mse_loss(out["term"], term_t, reduction="none").mean(dim=-1)
        loss_term = (term_err * reached_mask).sum() / n_reached

        total = 1.5 * loss_cost + 2.5 * loss_coll + 1.0 * loss_reach + 1.0 * loss_mc + 0.5 * loss_term
    else:
        # 1. 代价对数回归（仅在真实到达的航段上计算，避免截断失真）
        cost_err = F.huber_loss(out["cost_log"], cost_log_t, delta=0.5, reduction="none").mean(dim=-1)
        loss_cost = (cost_err * reached_mask).sum() / n_reached

        # 2. 碰撞二分类（全航段）
        loss_coll = F.binary_cross_entropy_with_logits(out["coll_logit"], coll_t)

        # 3. 可达二分类（全部有效可达标签航段）
        reach_bce = F.binary_cross_entropy_with_logits(out["reach_logit"], reach_t, reduction="none")
        loss_reach = (reach_bce * valid_mask).sum() / n_valid

        # 4. 最小净空回归（全航段）
        loss_mc = F.huber_loss(out["min_clear_scaled"], min_clear_t, delta=0.5)

        # 5. 到达状态回归（仅到达航段）
        term_err = F.mse_loss(out["term"], term_t, reduction="none").mean(dim=-1)
        loss_term = (term_err * reached_mask).sum() / n_reached

        total = 1.5 * loss_cost + 1.0 * loss_coll + 1.0 * loss_reach + 0.5 * loss_mc + 0.5 * loss_term
    return total, {
        "total": float(total.detach().cpu()),
        "cost": float(loss_cost.detach().cpu()),
        "coll": float(loss_coll.detach().cpu()),
        "reach": float(loss_reach.detach().cpu()),
        "mc": float(loss_mc.detach().cpu()),
        "term": float(loss_term.detach().cpu()),
    }


def _make_loader(
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    vec_mean: np.ndarray,
    vec_std: np.ndarray,
    cost_scales: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    vec_norm = ((data["vec"][indices] - vec_mean[None, :]) / vec_std[None, :]).astype(np.float32)
    grid = data["grid"][indices].astype(np.float32)
    cost_log = np.log1p(np.maximum(data["costs"][indices], 0.0) / cost_scales[None, :]).astype(np.float32)
    mc_scaled = np.clip(data["min_clear"][indices] / 10.0, -0.5, 4.0).astype(np.float32)
    coll = data["collision"][indices].astype(np.float32)
    reach = data["reached"][indices].astype(np.float32)
    valid_reach = data["valid_reach"][indices].astype(np.float32)
    term = data["term"][indices].astype(np.float32)

    ds = TensorDataset(
        torch.from_numpy(vec_norm),
        torch.from_numpy(grid),
        torch.from_numpy(cost_log),
        torch.from_numpy(mc_scaled),
        torch.from_numpy(coll),
        torch.from_numpy(reach),
        torch.from_numpy(valid_reach),
        torch.from_numpy(term),
    )
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen if shuffle else None)


def _train_single_member(
    data: dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    vec_mean: np.ndarray,
    vec_std: np.ndarray,
    cost_scales: np.ndarray,
    *,
    member_seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden_dim: int,
    dropout: float,
    bootstrap: bool,
    device: torch.device,
    feature_version: int = 1,
) -> tuple[CapabilityNet, float]:
    torch.manual_seed(member_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(member_seed)
    rng = np.random.default_rng(member_seed)
    if bootstrap:
        # 保留独立重采样以增强集成不确定性估计
        sampled_idx = rng.choice(train_idx, size=len(train_idx), replace=True)
    else:
        sampled_idx = train_idx

    train_loader = _make_loader(
        data, sampled_idx, vec_mean, vec_std, cost_scales, batch_size, True, member_seed
    )
    val_loader = _make_loader(
        data, val_idx, vec_mean, vec_std, cost_scales, batch_size * 2, False, member_seed
    )

    vec_dim = int(data["vec"].shape[1])
    grid_channels = int(data["grid"].shape[1])
    net = CapabilityNet(
        vec_dim=vec_dim,
        grid_channels=grid_channels,
        hidden_dim=hidden_dim,
        dropout=dropout,
        feature_version=int(feature_version),
    ).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val = float("inf")
    best_state = None
    patience = max(8, epochs // 4)
    stale = 0

    for _ in range(epochs):
        net.train()
        for batch in train_loader:
            batch = tuple(t.to(device) for t in batch)
            vec_in, grid_in = batch[0], batch[1]
            # v2 训练期随机丢弃流场记忆通道（25% 样本），确保回合起点空记忆与中后段稠密记忆同样稳健
            if int(feature_version) == 2 and grid_in.shape[1] >= 6:
                drop_mask = torch.rand(grid_in.shape[0], device=device) < 0.25
                if torch.any(drop_mask):
                    grid_in = grid_in.clone()
                    grid_in[drop_mask, 3:6] = 0.0
            optimizer.zero_grad(set_to_none=True)
            out = net(vec_in, grid_in)
            loss, _ = _batch_loss(out, batch, feature_version=int(feature_version))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
        scheduler.step()

        net.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = tuple(t.to(device) for t in batch)
                out = net(batch[0], batch[1])
                loss, _ = _batch_loss(out, batch, feature_version=int(feature_version))
                val_losses.append(float(loss.cpu()) * len(batch[0]))
        val_mean = sum(val_losses) / max(len(val_idx), 1)
        if val_mean < best_val - 1e-5:
            best_val = val_mean
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    return net.eval(), best_val


def _fit_collision_platt(
    ensemble: CapabilityEnsemble,
    vec_cal: np.ndarray,
    grid_cal: np.ndarray,
    true_coll: np.ndarray,
) -> tuple[float, float]:
    """在校准集上拟合 Platt 缩放参数 (a, b)，彻底消除非对称 Focal 损失带来的碰撞概率系统偏置。"""
    y = np.asarray(true_coll, dtype=np.float64)
    if len(y) < 10 or np.all(y == y[0]):
        return 1.0, 0.0
    logits_all = []
    with torch.no_grad():
        for start in range(0, len(y), 512):
            end = min(start + 512, len(y))
            v_t = (torch.as_tensor(vec_cal[start:end], dtype=torch.float32, device=ensemble.device) - ensemble._vec_mean_t) / ensemble._vec_std_t
            g_t = torch.as_tensor(grid_cal[start:end], dtype=torch.float32, device=ensemble.device)
            mem_logits = torch.stack([m(v_t, g_t)["coll_logit"] for m in ensemble.members], dim=0)
            logits_all.append(mem_logits.mean(dim=0).cpu().numpy())
    mean_logits = np.concatenate(logits_all, axis=0).astype(np.float64)

    a = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    lt = torch.as_tensor(mean_logits, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * lt + b, yt)
        loss.backward()
        return loss

    opt.step(closure)
    a_val = float(np.clip(a.detach().item(), 0.25, 4.0))
    b_val = float(np.clip(b.detach().item(), -4.0, 4.0))
    return a_val, b_val


def _calibrate_and_evaluate(
    ensemble: CapabilityEnsemble,
    data: dict[str, np.ndarray],
    cal_idx: np.ndarray,
    kappa: float = 1.0,
) -> tuple[dict, dict]:
    """在独立校准集上执行 Conformal 安全阈值校准，并输出航段级基线对比报告。"""
    pred = ensemble.predict(data["vec"][cal_idx], data["grid"][cal_idx], kappa=kappa)
    true_costs = data["costs"][cal_idx]
    true_mc = data["min_clear"][cal_idx]
    true_coll = data["collision"][cal_idx].astype(np.int64)
    true_reach = data["reached"][cal_idx].astype(np.int64)
    valid_reach = data["valid_reach"][cal_idx] == 1
    reached_mask = true_reach == 1
    true_term = data["term"][cal_idx]
    heur_costs = data["heur_costs"][cal_idx]

    # 1. 风险与安全指标
    coll_auc = _roc_auc(true_coll, pred["p_coll_upper"])
    coll_auc_mean = _roc_auc(true_coll, pred["p_coll_mean"])
    reach_auc = _roc_auc(true_reach[valid_reach], pred["p_reach_mean"][valid_reach])
    coll_brier = float(np.mean((pred["p_coll_mean"] - true_coll) ** 2))
    reach_brier = float(np.mean((pred["p_reach_mean"][valid_reach] - true_reach[valid_reach]) ** 2))

    # Conformal 碰撞阈值曲线：与运行时违规判定 score > threshold 严格同口径（漏检 <= thresh，误剪 > thresh）
    pos_scores = np.sort(pred["p_coll_upper"][true_coll == 1])
    neg_scores = pred["p_coll_upper"][true_coll == 0]
    operating_points = {}
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.30):
        if len(pos_scores) > 0:
            q_idx = max(0, min(len(pos_scores) - 1, int(np.floor(alpha * (len(pos_scores) + 1))) - 1))
            thresh = float(pos_scores[q_idx])
            fnr = float(np.mean(pos_scores <= thresh))
            fpr = float(np.mean(neg_scores > thresh)) if len(neg_scores) > 0 else 0.0
        else:
            thresh, fnr, fpr = 0.20, 0.0, 0.0
        operating_points[f"alpha_{int(alpha * 100):02d}"] = {
            "threshold": thresh,
            "empirical_fnr": fnr,
            "empirical_fpr": fpr,
        }

    # 默认安全阈值选 alpha=0.15（若误剪率过高则保守限制在合理区间，仍保留完整曲线与实际部署工作点）
    raw_alpha15 = float(operating_points["alpha_15"]["threshold"])
    default_coll_thresh = float(np.clip(raw_alpha15, 0.05, 0.50))
    deployed_fnr = float(np.mean(pos_scores <= default_coll_thresh)) if len(pos_scores) > 0 else 0.0
    deployed_fpr = float(np.mean(neg_scores > default_coll_thresh)) if len(neg_scores) > 0 else 0.0
    deployed_operating_point = {
        "threshold": default_coll_thresh,
        "raw_alpha15_threshold": raw_alpha15,
        "clipped": bool(abs(default_coll_thresh - raw_alpha15) > 1e-12),
        "empirical_fnr": deployed_fnr,
        "empirical_fpr": deployed_fpr,
    }

    safety_cal = {
        "kappa": float(kappa),
        "collision_threshold": default_coll_thresh,
        "reach_threshold": 0.50,
        "min_clear_threshold": 0.5,
        "operating_points": operating_points,
        "deployed_operating_point": deployed_operating_point,
        "cal_num_legs": int(len(cal_idx)),
        "cal_collision_count": int(np.sum(true_coll == 1)),
        "cal_collision_auc_upper": coll_auc,
        "cal_collision_auc_mean": coll_auc_mean,
        "cal_reach_auc": reach_auc,
    }

    # 2. 航段代价精度对比（能力模型 vs 已标定启发式）
    cost_report = {}
    for i, name in enumerate(COST_METRICS):
        t_val = true_costs[reached_mask, i]
        p_val = pred["cost_mean"][reached_mask, i]
        entry = {
            "capability_mae": float(np.mean(np.abs(p_val - t_val))),
            "capability_medae": float(np.median(np.abs(p_val - t_val))),
            "capability_spearman": _spearman_corr(t_val, p_val),
        }
        if i < 4:
            h_col = heur_costs[reached_mask, i]
            valid_h = np.isfinite(h_col)
            if np.any(valid_h):
                entry["heuristic_mae"] = float(np.mean(np.abs(h_col[valid_h] - t_val[valid_h])))
                entry["heuristic_medae"] = float(np.median(np.abs(h_col[valid_h] - t_val[valid_h])))
                entry["heuristic_spearman"] = _spearman_corr(t_val[valid_h], h_col[valid_h])
                entry["heuristic_valid_count"] = int(np.sum(valid_h))
        cost_report[name] = entry

    # 3. 到达状态预测精度（航向角误差 + 速度误差）
    pred_term = pred["term_mean"][reached_mask]
    true_term_r = true_term[reached_mask]
    cos_err = np.clip(
        pred_term[:, 0] * true_term_r[:, 0] + pred_term[:, 1] * true_term_r[:, 1], -1.0, 1.0
    )
    heading_err_deg = np.degrees(np.arccos(cos_err))
    vel_err_mps = np.hypot(
        (pred_term[:, 2] - true_term_r[:, 2]) * 5.0,
        (pred_term[:, 3] - true_term_r[:, 3]) * 5.0,
    )

    eval_report = {
        "cal_num_legs": int(len(cal_idx)),
        "cal_reached_legs": int(np.sum(reached_mask)),
        "risk": {
            "collision_rate": float(np.mean(true_coll)),
            "collision_auc_upper": coll_auc,
            "collision_auc_mean": coll_auc_mean,
            "collision_brier": coll_brier,
            "reach_rate_valid": float(np.mean(true_reach[valid_reach])),
            "reach_auc": reach_auc,
            "reach_brier": reach_brier,
            "min_clear_mae_m": float(np.mean(np.abs(pred["min_clear_mean"] - true_mc))),
            "min_clear_spearman": _spearman_corr(true_mc, pred["min_clear_mean"]),
            "operating_points": operating_points,
        },
        "costs": cost_report,
        "terminal_state": {
            "heading_err_deg_mean": float(np.mean(heading_err_deg)),
            "heading_err_deg_median": float(np.median(heading_err_deg)),
            "velocity_err_mps_mean": float(np.mean(vel_err_mps)),
            "velocity_err_mps_median": float(np.median(vel_err_mps)),
        },
    }
    return safety_cal, eval_report


def train_capability_ensemble(
    *,
    dataset_dir: str | Path,
    output_dir: str | Path,
    num_members: int = 5,
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    hidden_dim: int = 192,
    dropout: float = 0.05,
    kappa: float = 1.0,
    seed: int = 0,
    device: str = "auto",
) -> dict:
    """训练 5 成员能力模型集成并保存自包含检查点与验证报告。"""
    t0 = perf_counter()
    ds_dir = project_path(dataset_dir)
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    raw = np.load(ds_dir / manifest["dataset_file"])
    data = {k: raw[k] for k in raw.files}

    splits = data["split"]
    train_idx = np.flatnonzero(splits == 0)
    val_idx = np.flatnonzero(splits == 1)
    cal_idx = np.flatnonzero(splits == 2)
    if not len(train_idx) or not len(val_idx) or not len(cal_idx):
        raise ValueError("数据集 train/val/cal 划分均不能为空")

    vec_mean, vec_std, cost_scales, cost_means = _compute_train_stats(
        data["vec"][train_idx], data["costs"][train_idx], data["reached"][train_idx]
    )
    resolved_dev = resolve_device(device)
    feature_version = int(
        manifest.get("config", {}).get(
            "feature_version",
            2 if int(data["grid"].shape[1]) == 6 else 1,
        )
    )

    members = []
    member_val_losses = []
    for m in range(int(num_members)):
        net, best_val = _train_single_member(
            data,
            train_idx,
            val_idx,
            vec_mean,
            vec_std,
            cost_scales,
            member_seed=int(seed) * 100 + m * 17 + 1,
            epochs=int(epochs),
            batch_size=int(batch_size),
            lr=float(lr),
            hidden_dim=int(hidden_dim),
            dropout=float(dropout),
            bootstrap=(int(num_members) > 1),
            device=resolved_dev,
            feature_version=feature_version,
        )
        members.append(net)
        member_val_losses.append(float(best_val))

    metadata = {
        "source_checkpoint": manifest["source_checkpoint"],
        "dataset_dir": str(ds_dir),
        "dataset_summary": manifest["summary"],
        "feature_version": int(feature_version),
        "train_config": {
            "num_members": int(num_members),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "hidden_dim": int(hidden_dim),
            "dropout": float(dropout),
            "kappa": float(kappa),
            "seed": int(seed),
            "device": str(resolved_dev),
            "feature_version": int(feature_version),
        },
        "member_val_losses": member_val_losses,
        "cost_means": [float(x) for x in cost_means],
        "planning_score_scales": [float(x) for x in cost_means],
        "use_astar": bool(manifest.get("config", {}).get("use_astar", feature_version == 1)),
    }
    ensemble = CapabilityEnsemble(
        members,
        vec_mean=vec_mean,
        vec_std=vec_std,
        cost_scales=cost_scales,
        metadata=metadata,
        device=resolved_dev,
    )
    if feature_version == 2:
        coll_a, coll_b = _fit_collision_platt(ensemble, data["vec"][cal_idx], data["grid"][cal_idx], data["collision"][cal_idx])
        ensemble.safety_calibration["coll_platt_a"] = float(coll_a)
        ensemble.safety_calibration["coll_platt_b"] = float(coll_b)
        ensemble.safety_calibration["coll_temperature"] = float(1.0 / max(coll_a, 1e-3))
    else:
        coll_a, coll_b = 1.0, 0.0
    safety_cal, cal_report = _calibrate_and_evaluate(ensemble, data, cal_idx, kappa=float(kappa))
    if feature_version == 2:
        safety_cal["coll_platt_a"] = float(coll_a)
        safety_cal["coll_platt_b"] = float(coll_b)
        safety_cal["coll_temperature"] = float(1.0 / max(coll_a, 1e-3))
    ensemble.safety_calibration = safety_cal
    ckpt_path = ensemble.save(out_dir / "capability_ensemble.pt")

    report = {
        "checkpoint": str(ckpt_path),
        "elapsed_seconds": float(perf_counter() - t0),
        "cost_scales": {name: float(cost_scales[i]) for i, name in enumerate(COST_METRICS)},
        "member_val_losses": member_val_losses,
        "safety_calibration": safety_cal,
        "calibration_evaluation": cal_report,
    }
    write_json(out_dir / "training_report.json", json_value(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="训练阶段 A 航段能力模型集成")
    parser.add_argument("--dataset-dir", required=True, type=Path, help="collect.py 生成的数据集目录")
    parser.add_argument("--output-dir", required=True, type=Path, help="模型与报告输出目录")
    parser.add_argument("--num-members", type=int, default=5, help="集成成员数")
    parser.add_argument("--epochs", type=int, default=45, help="单成员最大训练轮数")
    parser.add_argument("--batch-size", type=int, default=256, help="批大小")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="学习率")
    parser.add_argument("--hidden-dim", type=int, default=192, help="隐藏层宽度")
    parser.add_argument("--dropout", type=float, default=0.05, help="Dropout 比率")
    parser.add_argument("--kappa", type=float, default=1.0, help="悲观风险上界标准差系数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda")
    args = parser.parse_args(argv)

    report = train_capability_ensemble(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        num_members=args.num_members,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        kappa=args.kappa,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
