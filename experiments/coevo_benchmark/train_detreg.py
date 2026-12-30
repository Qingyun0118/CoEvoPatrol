"""实验 5 DetReg 训练、内部临时温度校准与 D0 历史留出诊断模块。

严格对齐 experiments/CapFlowCapRouteAblation.md v1.1 §3：
  1. D0 二划分复原：按历史 F0 规则对升序 5,389 个唯一 episode_id 用 default_rng(0).permutation 打乱，
     前 539 个母回合（2,309 条，69 碰撞）为历史留出（仅诊断），其余 4,850 个母回合（21,691 条，537 碰撞）为正式训练集；
     逐项核对 d0_f0_splits.json 档案 ID、无重叠及训练归一化与 F0 norm_stats 最大绝对误差 <= 1e-6；
  2. 内部临时温度校准：在 4,850 训练母回合内升序排列后用 default_rng(5).permutation 置乱，
     前 485 个母回合（2,191 条，64 碰撞）仅用于温度校准，其余 4,365 个（19,500 条，473 碰撞）拟合临时模型与临时归一化；
     固定 60 轮末点（种子 0、批量 256 保留末批、AdamW lr=1e-3 weight_decay=3e-4、余弦衰减至 5%、梯度裁剪 2、
     动态 pos_weight = clip(0.5*(1-p)/p, 1.2, 3.5)）；每轮记录未校准碰撞 NLL 仅作诊断；
     第 60 轮取单轨迹融合碰撞 logit 在 np.linspace(0.5, 4.0, 71) 上按 [1e-4, 0.999] 裁剪最小化碰撞 NLL 选温度（同分取小）；
  3. 正式 DetReg 训练：锁定温度后，在全部 21,691 条训练航段上从零训练（种子 0、60 轮末点、F0 归一化），
     临时模型绝不进入巡航；
  4. D0 历史留出诊断：比较正式 DetReg（加温前后 NLL/Brier、ADE、PL/PT/EC MAE、AUROC、0.25 漏误报、参数量与推理延迟）
     与纯 F0 在相同 2,309 条留出航段上的表现（仅诊断，不据此重选温度或轮次）。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from Decision.coevo.models import DeterministicCapabilityRegressor, JointFlowMatchingCapability
from Decision.coevo.selector import clear_model_cache
from experiments.coevo_benchmark.exp05_oom_guard import (
    ResourceGuard,
    assert_platform_compatible,
    enforce_formal_t4_gate,
    ensure_drive_batch_synced,
    release_memory,
)
from experiments.coevo_benchmark.input_migration import (
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    sync_batch_to_drive_atomic,
)
from experiments.coevo_benchmark.train_capability import (
    _binary_auroc,
    _ece,
    _fixed_threshold_stats,
    _transform_cost_raw,
    compute_norm_stats,
)

EXPECTED_D0_TOTAL_ROWS = 24_000
EXPECTED_D0_UNIQUE_EPISODES = 5_389
EXPECTED_D0_VAL_EPISODES = 539
EXPECTED_D0_VAL_ROWS = 2_309
EXPECTED_D0_VAL_COLLS = 69
EXPECTED_D0_TRAIN_EPISODES = 4_850
EXPECTED_D0_TRAIN_ROWS = 21_691
EXPECTED_D0_TRAIN_COLLS = 537
EXPECTED_TEMP_CALIB_EPISODES = 485
EXPECTED_TEMP_CALIB_ROWS = 2_191
EXPECTED_TEMP_CALIB_COLLS = 64
EXPECTED_TEMP_TRAIN_EPISODES = 4_365
EXPECTED_TEMP_TRAIN_ROWS = 19_500
EXPECTED_TEMP_TRAIN_COLLS = 473

DETREG_ARCH: dict[str, int] = {"hidden_dim": 128, "flow_dim": 256, "num_blocks": 4}
EXPECTED_DETREG_NUM_PARAMS = 1_525_746
EXPECTED_F0_NUM_PARAMS = 1_520_882

DETREG_TRAIN_HPARAMS: dict[str, Any] = {
    "seed": 0,
    "epochs": 60,
    "batch_size": 256,
    "drop_last": False,
    "num_workers": 0,
    "pin_memory": False,
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 3e-4,
    "scheduler": "CosineAnnealingLR",
    "eta_min_ratio": 0.05,
    "grad_clip_norm": 2.0,
    "calib_split_seed": 5,
    "calib_episode_count": EXPECTED_TEMP_CALIB_EPISODES,
    "temp_grid_min": 0.5,
    "temp_grid_max": 4.0,
    "temp_grid_count": 71,
    "prob_clip_min": 1e-4,
    "prob_clip_max": 0.999,
}

_DATA_FIELDS: tuple[str, ...] = (
    "ego",
    "obs",
    "obs_mask",
    "cost_raw",
    "y_coll",
    "y_fail",
    "dmg_delta",
    "arrival",
    "traj_local",
)


def _canonical_int_list_sha256(vals: list[int]) -> str:
    raw = json.dumps([int(x) for x in vals], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _prepare_normalized_split(
    raw_dict: dict[str, np.ndarray],
    indices: np.ndarray,
    norm_stats: dict[str, list[float]],
) -> dict[str, np.ndarray]:
    split = {k: raw_dict[k][indices].astype(np.float32, copy=True) for k in _DATA_FIELDS}
    split["episode_id"] = raw_dict["episode_id"][indices].astype(np.int64, copy=True)
    c_mean = np.asarray(norm_stats["cost_mean"], dtype=np.float32)
    c_std = np.asarray(norm_stats["cost_std"], dtype=np.float32)
    c_trans = _transform_cost_raw(split["cost_raw"])
    split["cost_norm"] = np.clip((c_trans - c_mean[None, :]) / c_std[None, :], -5.0, 8.0).astype(np.float32)
    split["dmg_log"] = np.log1p(10.0 * np.maximum(0.0, split["dmg_delta"])).astype(np.float32)
    return split


def _make_detreg_loader(
    split: dict[str, np.ndarray],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    fields = ("ego", "obs", "obs_mask", "cost_norm", "y_coll", "y_fail", "dmg_log", "arrival", "traj_local")
    tensors = [torch.from_numpy(split[f]) for f in fields]
    ds = TensorDataset(*tensors)
    gen = torch.Generator().manual_seed(int(seed)) if shuffle else None
    return DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        drop_last=False,
        num_workers=0,
        pin_memory=False,
        generator=gen,
    )


def _unpack_batch(raw_tuple: tuple[torch.Tensor, ...], device: torch.device) -> dict[str, torch.Tensor]:
    fields = ("ego", "obs", "obs_mask", "cost_norm", "y_coll", "y_fail", "dmg_log", "arrival", "traj_local")
    return {k: t.to(device, non_blocking=False) for k, t in zip(fields, raw_tuple)}


def compute_dynamic_pos_weight(y_coll: np.ndarray) -> tuple[float, float]:
    """与 train_capability.py:733-734 完全一致的动态正样本权重公式。"""
    p_raw = float(np.mean(np.asarray(y_coll, dtype=np.float64)))
    p_eff = float(np.clip(p_raw, 0.05, 0.5))
    pos_weight = float(np.clip(0.5 * (1.0 - p_eff) / p_eff, 1.2, 3.5))
    return p_raw, pos_weight


def reconstruct_and_verify_d0_splits(
    d0_npz_path: str | Path,
    splits_json_path: str | Path,
    f0_ckpt_path: str | Path,
    *,
    norm_tol: float = 1e-6,
    smoke: bool = False,
) -> dict[str, Any]:
    """复原并强校验历史 D0 二划分、F0 归一化统计及训练集内部 485/4,365 校准子划分。"""
    d0_p = Path(d0_npz_path)
    sp_p = Path(splits_json_path)
    f0_p = Path(f0_ckpt_path)
    for p in (d0_p, sp_p, f0_p):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"D0 划分所需文件缺失或为符号链接：{p}")

    d0_sha = sha256_file(d0_p)
    sp_sha = sha256_file(sp_p)
    f0_sha = sha256_file(f0_p)

    with np.load(d0_p) as loaded:
        for req in (*_DATA_FIELDS, "episode_id"):
            if req not in loaded:
                raise KeyError(f"D0 数据集缺少字段 {req}：{d0_p}")
        raw_dict = {k: np.asarray(loaded[k], dtype=np.float32) for k in _DATA_FIELDS}
        raw_dict["episode_id"] = np.asarray(loaded["episode_id"], dtype=np.int64)

    ep_ids = raw_dict["episode_id"]
    uniq_eps = np.unique(ep_ids)  # 严格升序
    n_rows = int(len(ep_ids))
    n_uniq = int(len(uniq_eps))
    n_val_eps = max(1, int(round(n_uniq * 0.10)))
    perm0 = np.random.default_rng(0).permutation(uniq_eps)
    val_eps = sorted(int(x) for x in perm0[:n_val_eps].tolist())
    train_eps = sorted(int(x) for x in perm0[n_val_eps:].tolist())

    val_set = set(val_eps)
    train_set = set(train_eps)
    if val_set & train_set:
        raise RuntimeError("内部错误：D0 训练母回合与留出母回合发生重叠")

    sp_obj = json.loads(sp_p.read_text(encoding="utf-8"))
    if sp_obj.get("d0_npz_sha256") != d0_sha:
        raise RuntimeError(f"d0_f0_splits.json 中 d0_npz_sha256 失配：{sp_obj.get('d0_npz_sha256')} != {d0_sha}")
    if sp_obj.get("f0_ckpt_sha256") != f0_sha:
        raise RuntimeError(f"d0_f0_splits.json 中 f0_ckpt_sha256 失配：{sp_obj.get('f0_ckpt_sha256')} != {f0_sha}")

    exp_train_eps = sorted(int(x) for x in sp_obj["train_episode_ids"])
    exp_val_eps = sorted(int(x) for x in sp_obj["val_eval_episode_ids"])
    if train_eps != exp_train_eps or val_eps != exp_val_eps:
        raise RuntimeError("复原的 D0 二划分与 d0_f0_splits.json 档案 ID 不一致")
    tr_eps_sha = _canonical_int_list_sha256(train_eps)
    va_eps_sha = _canonical_int_list_sha256(val_eps)
    if sp_obj.get("train_episode_ids_sha256") and sp_obj["train_episode_ids_sha256"] != tr_eps_sha:
        raise RuntimeError("train_episode_ids_sha256 校验失败")
    if sp_obj.get("val_eval_episode_ids_sha256") and sp_obj["val_eval_episode_ids_sha256"] != va_eps_sha:
        raise RuntimeError("val_eval_episode_ids_sha256 校验失败")

    val_idx = np.flatnonzero(np.isin(ep_ids, np.asarray(val_eps, dtype=np.int64)))
    train_idx = np.flatnonzero(np.isin(ep_ids, np.asarray(train_eps, dtype=np.int64)))
    if len(np.intersect1d(val_idx, train_idx)) != 0 or (len(val_idx) + len(train_idx)) != n_rows:
        raise RuntimeError("D0 行索引覆盖或互斥校验失败")

    f0_payload = torch.load(f0_p, map_location="cpu", weights_only=False)
    f0_norm = copy.deepcopy(f0_payload["norm_stats"])
    del f0_payload

    recomputed_norm = compute_norm_stats(raw_dict["cost_raw"][train_idx])
    mean_err = float(
        np.max(np.abs(np.asarray(recomputed_norm["cost_mean"], dtype=np.float64) - np.asarray(f0_norm["cost_mean"], dtype=np.float64)))
    )
    std_err = float(
        np.max(np.abs(np.asarray(recomputed_norm["cost_std"], dtype=np.float64) - np.asarray(f0_norm["cost_std"], dtype=np.float64)))
    )
    max_norm_err = max(mean_err, std_err)
    if max_norm_err > float(norm_tol):
        raise RuntimeError(
            f"复原 D0 训练归一化统计与 F0 norm_stats 偏差超限：max_abs_err={max_norm_err:.3e} > {norm_tol:.1e}"
        )

    # 训练集内部温度校准划分：升序 4,850 母回合用 default_rng(5).permutation，前 485 个作校准
    train_eps_arr = np.asarray(train_eps, dtype=np.int64)
    perm5 = np.random.default_rng(5).permutation(train_eps_arr)
    n_cal_eps = EXPECTED_TEMP_CALIB_EPISODES if not smoke else max(1, min(len(train_eps) - 1, int(round(len(train_eps) * 0.10))))
    if n_cal_eps >= len(train_eps):
        raise ValueError(f"校准母回合数 {n_cal_eps} 必须小于训练母回合数 {len(train_eps)}")
    temp_calib_eps = sorted(int(x) for x in perm5[:n_cal_eps].tolist())
    temp_train_eps = sorted(int(x) for x in perm5[n_cal_eps:].tolist())

    if set(temp_calib_eps) & set(temp_train_eps):
        raise RuntimeError("临时校准母回合与临时训练母回合重叠")
    if (set(temp_calib_eps) | set(temp_train_eps)) != train_set:
        raise RuntimeError("临时校准与临时训练并集不等于正式训练集")
    if (set(temp_calib_eps) | set(temp_train_eps)) & val_set:
        raise RuntimeError("临时划分触碰了历史留出母回合")

    temp_calib_idx = np.flatnonzero(np.isin(ep_ids, np.asarray(temp_calib_eps, dtype=np.int64)))
    temp_train_idx = np.flatnonzero(np.isin(ep_ids, np.asarray(temp_train_eps, dtype=np.int64)))

    counts = {
        "total_rows": n_rows,
        "unique_episodes": n_uniq,
        "formal_train_episodes": len(train_eps),
        "formal_train_rows": int(len(train_idx)),
        "formal_train_collisions": int(np.sum(raw_dict["y_coll"][train_idx] > 0.5)),
        "temp_train_episodes": len(temp_train_eps),
        "temp_train_rows": int(len(temp_train_idx)),
        "temp_train_collisions": int(np.sum(raw_dict["y_coll"][temp_train_idx] > 0.5)),
        "temp_calib_episodes": len(temp_calib_eps),
        "temp_calib_rows": int(len(temp_calib_idx)),
        "temp_calib_collisions": int(np.sum(raw_dict["y_coll"][temp_calib_idx] > 0.5)),
        "holdout_episodes": len(val_eps),
        "holdout_rows": int(len(val_idx)),
        "holdout_collisions": int(np.sum(raw_dict["y_coll"][val_idx] > 0.5)),
    }

    if not smoke:
        expected_counts = {
            "total_rows": EXPECTED_D0_TOTAL_ROWS,
            "unique_episodes": EXPECTED_D0_UNIQUE_EPISODES,
            "formal_train_episodes": EXPECTED_D0_TRAIN_EPISODES,
            "formal_train_rows": EXPECTED_D0_TRAIN_ROWS,
            "formal_train_collisions": EXPECTED_D0_TRAIN_COLLS,
            "temp_train_episodes": EXPECTED_TEMP_TRAIN_EPISODES,
            "temp_train_rows": EXPECTED_TEMP_TRAIN_ROWS,
            "temp_train_collisions": EXPECTED_TEMP_TRAIN_COLLS,
            "temp_calib_episodes": EXPECTED_TEMP_CALIB_EPISODES,
            "temp_calib_rows": EXPECTED_TEMP_CALIB_ROWS,
            "temp_calib_collisions": EXPECTED_TEMP_CALIB_COLLS,
            "holdout_episodes": EXPECTED_D0_VAL_EPISODES,
            "holdout_rows": EXPECTED_D0_VAL_ROWS,
            "holdout_collisions": EXPECTED_D0_VAL_COLLS,
        }
        mismatches = {k: (counts[k], expected_counts[k]) for k in expected_counts if counts[k] != expected_counts[k]}
        if mismatches:
            raise RuntimeError(f"D0 分区统计与方案 §3 核验表不符：{mismatches}")

    return {
        "raw": raw_dict,
        "f0_norm_stats": f0_norm,
        "max_norm_abs_err": float(max_norm_err),
        "train_idx": train_idx,
        "holdout_idx": val_idx,
        "temp_train_idx": temp_train_idx,
        "temp_calib_idx": temp_calib_idx,
        "meta": {
            "d0_npz_sha256": d0_sha,
            "d0_splits_sha256": sp_sha,
            "f0_ckpt_sha256": f0_sha,
            "train_episode_ids_sha256": tr_eps_sha,
            "holdout_episode_ids_sha256": va_eps_sha,
            "temp_train_episode_ids_sha256": _canonical_int_list_sha256(temp_train_eps),
            "temp_calib_episode_ids_sha256": _canonical_int_list_sha256(temp_calib_eps),
            "max_norm_abs_err_against_f0": float(max_norm_err),
            "counts": counts,
        },
    }


def _collect_detreg_calib_logits(
    model: DeterministicCapabilityRegressor,
    split: dict[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    loader = _make_detreg_loader(split, batch_size=batch_size, shuffle=False, seed=0)
    logits_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    with torch.inference_mode():
        for raw in loader:
            b = _unpack_batch(raw, device)
            fused = model.predict_fused_logits(b["ego"], b["obs"], b["obs_mask"])
            logits_list.append(fused["coll_logit"].detach().cpu().float())
            labels_list.append(b["y_coll"].detach().cpu().float())
    return torch.cat(logits_list, dim=0), torch.cat(labels_list, dim=0)


def fit_detreg_temperature_from_logits(
    coll_logits: torch.Tensor,
    y_coll: torch.Tensor,
) -> dict[str, Any]:
    """在 np.linspace(0.5, 4.0, 71) 网格按 [1e-4, 0.999] 裁剪最小化碰撞 NLL（严格 < 自然实现同分取小）。"""
    logits = coll_logits.detach().cpu().float()
    labels = y_coll.detach().cpu().float()
    p_uncal = torch.sigmoid(logits).clamp(1e-4, 0.999)
    nll_uncal = float(torch.nn.functional.binary_cross_entropy(p_uncal, labels).item())

    best_t = 1.0
    best_nll = float("inf")
    grid_vals = [float(x) for x in np.linspace(0.5, 4.0, 71)]
    for t_cand in grid_vals:
        t_eff = max(0.2, float(t_cand))
        p_cal = torch.sigmoid(logits / t_eff).clamp(1e-4, 0.999)
        nll = float(torch.nn.functional.binary_cross_entropy(p_cal, labels).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_cand)
    return {
        "best_temperature": float(best_t),
        "best_calib_nll": float(best_nll),
        "uncalibrated_t1_nll": float(nll_uncal),
        "num_samples": int(len(labels)),
        "num_positives": int(torch.sum(labels > 0.5).item()),
        "grid_size": len(grid_vals),
    }


def _train_detreg_loop(
    train_split: dict[str, np.ndarray],
    norm_stats: dict[str, list[float]],
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    diag_calib_split: dict[str, np.ndarray] | None = None,
    guard: ResourceGuard | None = None,
    stage_prefix: str = "detreg",
) -> tuple[DeterministicCapabilityRegressor, dict[str, Any]]:
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    model = DeterministicCapabilityRegressor(**DETREG_ARCH)
    n_params = int(sum(p.numel() for p in model.parameters()))
    if n_params != EXPECTED_DETREG_NUM_PARAMS:
        raise RuntimeError(f"DetReg 参数量失配：{n_params} != {EXPECTED_DETREG_NUM_PARAMS}")
    model.cost_mean_norm.copy_(torch.tensor(norm_stats["cost_mean"], dtype=torch.float32))
    model.cost_std_norm.copy_(torch.tensor(norm_stats["cost_std"], dtype=torch.float32))
    model.to(device)

    pos_rate, pos_weight = compute_dynamic_pos_weight(train_split["y_coll"])
    lr = float(DETREG_TRAIN_HPARAMS["lr"])
    wd = float(DETREG_TRAIN_HPARAMS["weight_decay"])
    eta_min = lr * float(DETREG_TRAIN_HPARAMS["eta_min_ratio"])
    grad_clip = float(DETREG_TRAIN_HPARAMS["grad_clip_norm"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)), eta_min=eta_min)
    tr_loader = _make_detreg_loader(train_split, batch_size=batch_size, shuffle=True, seed=seed)

    epoch_history: list[dict[str, Any]] = []
    if guard is not None:
        guard.record(f"{stage_prefix}_train_start", enforce=True)

    for ep in range(1, int(epochs) + 1):
        model.train()
        tr_tot: list[float] = []
        tr_reg: list[float] = []
        tr_coll: list[float] = []
        for raw in tr_loader:
            b = _unpack_batch(raw, device)
            opt.zero_grad(set_to_none=True)
            loss, info = model.compute_loss(b, coll_pos_weight=pos_weight)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"[{stage_prefix}] 第 {ep} 轮出现非有限损失：{info}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tr_tot.append(info["total"])
            tr_reg.append(info["reg"])
            tr_coll.append(info["coll"])
        sched.step()

        row: dict[str, Any] = {
            "epoch": int(ep),
            "lr": float(opt.param_groups[0]["lr"]),
            "train_total_loss": float(np.mean(tr_tot)),
            "train_reg_loss": float(np.mean(tr_reg)),
            "train_coll_loss": float(np.mean(tr_coll)),
        }
        if diag_calib_split is not None:
            c_logits, c_labels = _collect_detreg_calib_logits(model, diag_calib_split, device, batch_size=batch_size)
            p_uncal = torch.sigmoid(c_logits).clamp(1e-4, 0.999)
            row["diag_calib_uncal_coll_nll"] = float(
                torch.nn.functional.binary_cross_entropy(p_uncal, c_labels).item()
            )
            del c_logits, c_labels, p_uncal
        epoch_history.append(row)
        if ep in (1, int(epochs)) or ep % max(1, int(epochs) // 6) == 0:
            if guard is not None:
                guard.record(f"{stage_prefix}_ep_{ep:02d}", enforce=True)
            msg = f"[{stage_prefix}] ep {ep:02d}/{epochs} | train={row['train_total_loss']:.4f}"
            if "diag_calib_uncal_coll_nll" in row:
                msg += f" | diag_calib_nll={row['diag_calib_uncal_coll_nll']:.4f}"
            print(msg, flush=True)

    # 严格取第 epochs 轮末点，不做早停
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = float(time.perf_counter() - t0)
    if guard is not None:
        guard.record(f"{stage_prefix}_train_end", enforce=True)

    return model, {
        "num_params": n_params,
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "drop_last": False,
        "lr": lr,
        "weight_decay": wd,
        "eta_min": eta_min,
        "grad_clip_norm": grad_clip,
        "train_rows": int(len(train_split["ego"])),
        "train_positives": int(np.sum(train_split["y_coll"] > 0.5)),
        "train_pos_rate_raw": float(pos_rate),
        "coll_pos_weight": float(pos_weight),
        "wall_seconds": wall_s,
        "epoch_history": epoch_history,
    }


def _verify_sidecar_sha256(file_path: Path, sidecar_path: Path, *, label: str) -> str:
    """强校验完成标记或权重旁的 .sha256 校验文件，防止原地静默篡改字段。"""
    for p in (file_path, sidecar_path):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"[{label}] 缺少文件或 .sha256 校验文件（或为符号链接）：{p}")
    got_sha = sha256_file(file_path)
    rec_sha = sidecar_path.read_text(encoding="utf-8").strip().split()[0]
    if got_sha != rec_sha:
        raise RuntimeError(f"[{label}] SHA256 校验失败（疑似文件被篡改）：{file_path.name} ({got_sha} != {rec_sha})")
    return got_sha


def _assert_formal_detreg_hparams(epochs: int, batch_size: int, *, smoke: bool, stage: str) -> None:
    if not smoke:
        if int(epochs) != int(DETREG_TRAIN_HPARAMS["epochs"]) or int(batch_size) != int(DETREG_TRAIN_HPARAMS["batch_size"]):
            raise ValueError(
                f"正式阶段 [{stage}] 固定为 epochs=60, batch_size=256，禁止修改："
                f"got epochs={epochs}, batch_size={batch_size}"
            )


def run_detreg_temp_calibration(
    *,
    d0_npz_path: str | Path,
    splits_json_path: str | Path,
    f0_ckpt_path: str | Path,
    stage_dir: str | Path,
    manifest_sha: str,
    code_sha: dict[str, str],
    device: str = "cuda",
    epochs: int = 60,
    batch_size: int = 256,
    smoke: bool = False,
    resume: bool = False,
    expected_platform_fp: dict[str, Any] | None = None,
    drive_stage_dir: str | Path | None = None,
    min_ram_mib: float = 1024.0,
    min_vram_mib: float = 512.0,
    min_disk_mib: float = 2048.0,
) -> dict[str, Any]:
    """阶段 1A：在 4,365 个训练母回合上拟合临时 DetReg，并在 485 个内部校准母回合上锁定单温度。"""
    _assert_formal_detreg_hparams(epochs, batch_size, smoke=smoke, stage="detreg_temp_calib")
    dev, platform_fp = enforce_formal_t4_gate(device, smoke=smoke, stage_name="detreg_temp_calib")
    if expected_platform_fp is not None:
        assert_platform_compatible(expected_platform_fp, platform_fp, label="detreg_temp_calib")

    s_dir = Path(stage_dir)
    s_dir.mkdir(parents=True, exist_ok=True)
    done_p = s_dir / "temp_calib_done.json"
    done_sha_p = s_dir / "temp_calib_done.sha256"

    split_bundle = reconstruct_and_verify_d0_splits(d0_npz_path, splits_json_path, f0_ckpt_path, smoke=smoke)
    if resume and done_p.is_file():
        _verify_sidecar_sha256(done_p, done_sha_p, label="temp_calib_resume")
        rec = json.loads(done_p.read_text(encoding="utf-8"))
        if (
            rec.get("manifest_sha256") != manifest_sha
            or rec.get("d0_split_meta") != split_bundle["meta"]
            or rec.get("code_sha256") != code_sha
            or int(rec.get("epochs", -1)) != int(epochs)
            or int(rec.get("batch_size", -1)) != int(batch_size)
            or bool(rec.get("smoke")) != bool(smoke)
        ):
            raise RuntimeError(f"temp_calib_done.json 指纹失配，拒绝复用：{done_p}")
        assert_platform_compatible(rec["platform_fingerprint"], platform_fp, label="temp_calib_resume")
        if drive_stage_dir is not None:
            ensure_drive_batch_synced(
                s_dir,
                drive_stage_dir,
                batch_meta={"stage": "detreg_temp_calib", "manifest_sha256": manifest_sha},
            )
        print(f"[DetReg-TempCalib] Resume verified: locked_temperature={rec['calibration']['best_temperature']}", flush=True)
        return rec

    watch_paths = [s_dir] + ([Path(drive_stage_dir)] if drive_stage_dir is not None else [])
    guard = ResourceGuard(
        device=dev,
        watch_paths=watch_paths,
        min_ram_avail_mib=min_ram_mib,
        min_vram_free_mib=min_vram_mib,
        min_disk_free_mib=min_disk_mib,
    )
    guard.record("temp_calib_init", enforce=True)

    raw = split_bundle["raw"]
    temp_tr_idx = split_bundle["temp_train_idx"]
    temp_cal_idx = split_bundle["temp_calib_idx"]
    if smoke:
        # 冒烟仅用极小训练子集验证流程与资源统计，仍严格遵守零重叠母回合与完整校准路径
        temp_tr_idx = temp_tr_idx[: min(512, len(temp_tr_idx))]
        temp_cal_idx = temp_cal_idx[: min(256, len(temp_cal_idx))]

    # 临时模型归一化仅用 4,365 个临时训练母回合计算，绝不泄露校准集统计
    temp_norm_stats = compute_norm_stats(raw["cost_raw"][temp_tr_idx])
    temp_tr_split = _prepare_normalized_split(raw, temp_tr_idx, temp_norm_stats)
    temp_cal_split = _prepare_normalized_split(raw, temp_cal_idx, temp_norm_stats)
    del raw

    model, train_log = _train_detreg_loop(
        temp_tr_split,
        temp_norm_stats,
        device=dev,
        epochs=int(epochs),
        batch_size=int(batch_size),
        seed=0,
        diag_calib_split=temp_cal_split,
        guard=guard,
        stage_prefix="detreg_temp",
    )
    calib_logits, calib_labels = _collect_detreg_calib_logits(
        model, temp_cal_split, dev, batch_size=int(batch_size)
    )
    calib_res = fit_detreg_temperature_from_logits(calib_logits, calib_labels)

    # 显式丢弃临时模型，严禁其进入巡航
    del model, calib_logits, calib_labels, temp_tr_split, temp_cal_split
    release_memory(dev)
    guard.record("temp_calib_released", enforce=False)

    payload = {
        "stage": "detreg_temp_calib",
        "manifest_sha256": manifest_sha,
        "code_sha256": code_sha,
        "smoke": bool(smoke),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "platform_fingerprint": platform_fp,
        "d0_split_meta": split_bundle["meta"],
        "temp_norm_stats": temp_norm_stats,
        "train_log": train_log,
        "calibration": calib_res,
        "resource_summary": guard.summary(),
        "note": "临时模型仅用于锁定单温度，不保存权重且绝不进入巡航评估。",
    }
    atomic_write_json(done_p, payload)
    done_sha = sha256_file(done_p)
    atomic_write_text(s_dir / "temp_calib_done.sha256", f"{done_sha}  {done_p.name}\n")
    if drive_stage_dir is not None:
        sync_batch_to_drive_atomic(
            s_dir,
            drive_stage_dir,
            batch_meta={"stage": "detreg_temp_calib", "manifest_sha256": manifest_sha},
        )
    return payload


def run_detreg_formal_training(
    *,
    d0_npz_path: str | Path,
    splits_json_path: str | Path,
    f0_ckpt_path: str | Path,
    temp_calib_done_path: str | Path,
    stage_dir: str | Path,
    manifest_sha: str,
    code_sha: dict[str, str],
    device: str = "cuda",
    epochs: int = 60,
    batch_size: int = 256,
    smoke: bool = False,
    resume: bool = False,
    expected_platform_fp: dict[str, Any] | None = None,
    drive_stage_dir: str | Path | None = None,
    min_ram_mib: float = 1024.0,
    min_vram_mib: float = 512.0,
    min_disk_mib: float = 2048.0,
) -> dict[str, Any]:
    """阶段 1B：锁定临时温度后，在全部 4,850 训练母回合（21,691 条）上从零拟合正式 DetReg。"""
    _assert_formal_detreg_hparams(epochs, batch_size, smoke=smoke, stage="detreg_formal_train")
    dev, platform_fp = enforce_formal_t4_gate(device, smoke=smoke, stage_name="detreg_formal_train")
    if expected_platform_fp is not None:
        assert_platform_compatible(expected_platform_fp, platform_fp, label="detreg_formal_train")

    tc_p = Path(temp_calib_done_path)
    tc_sha_p = tc_p.with_suffix(".sha256")
    tc_sha = _verify_sidecar_sha256(tc_p, tc_sha_p, label="formal_upstream_temp_calib")
    tc_rec = json.loads(tc_p.read_text(encoding="utf-8"))
    if (
        tc_rec.get("manifest_sha256") != manifest_sha
        or tc_rec.get("code_sha256") != code_sha
        or int(tc_rec.get("epochs", -1)) != int(epochs)
        or int(tc_rec.get("batch_size", -1)) != int(batch_size)
        or bool(tc_rec.get("smoke")) != bool(smoke)
    ):
        raise RuntimeError("temp_calib_done.json 上游指纹/超参/smoke 失配")
    assert_platform_compatible(tc_rec["platform_fingerprint"], platform_fp, label="formal_vs_temp_calib")
    locked_temp = float(tc_rec["calibration"]["best_temperature"])

    s_dir = Path(stage_dir)
    s_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = s_dir / "coevo_detreg.pt"
    ckpt_sha_p = s_dir / "coevo_detreg.sha256"
    done_p = s_dir / "detreg_formal_done.json"
    done_sha_p = s_dir / "detreg_formal_done.sha256"

    split_bundle = reconstruct_and_verify_d0_splits(d0_npz_path, splits_json_path, f0_ckpt_path, smoke=smoke)
    if tc_rec.get("d0_split_meta") != split_bundle["meta"]:
        raise RuntimeError("temp_calib_done.json d0_split_meta 与当前输入不一致")
    if resume and done_p.is_file() and ckpt_p.is_file():
        _verify_sidecar_sha256(done_p, done_sha_p, label="detreg_formal_resume")
        got_ckpt_sha = _verify_sidecar_sha256(ckpt_p, ckpt_sha_p, label="detreg_ckpt_resume")
        rec = json.loads(done_p.read_text(encoding="utf-8"))
        if (
            rec.get("manifest_sha256") != manifest_sha
            or rec.get("d0_split_meta") != split_bundle["meta"]
            or rec.get("code_sha256") != code_sha
            or rec.get("temp_calib_done_sha256") != tc_sha
            or float(rec.get("locked_temperature", -1.0)) != locked_temp
            or int(rec.get("epochs", -1)) != int(epochs)
            or int(rec.get("batch_size", -1)) != int(batch_size)
            or bool(rec.get("smoke")) != bool(smoke)
            or got_ckpt_sha != rec.get("detreg_ckpt_sha256")
        ):
            raise RuntimeError(f"detreg_formal_done.json 指纹失配，拒绝复用：{done_p}")
        assert_platform_compatible(rec["platform_fingerprint"], platform_fp, label="detreg_formal_resume")
        if drive_stage_dir is not None:
            ensure_drive_batch_synced(
                s_dir,
                drive_stage_dir,
                batch_meta={"stage": "detreg_formal_train", "manifest_sha256": manifest_sha},
            )
        print(f"[DetReg-Formal] Resume verified: ckpt={ckpt_p.name} (T={locked_temp})", flush=True)
        return rec

    watch_paths = [s_dir] + ([Path(drive_stage_dir)] if drive_stage_dir is not None else [])
    guard = ResourceGuard(
        device=dev,
        watch_paths=watch_paths,
        min_ram_avail_mib=min_ram_mib,
        min_vram_free_mib=min_vram_mib,
        min_disk_free_mib=min_disk_mib,
    )
    guard.record("formal_train_init", enforce=True)

    raw = split_bundle["raw"]
    tr_idx = split_bundle["train_idx"]
    if smoke:
        tr_idx = tr_idx[: min(512, len(tr_idx))]
    f0_norm = split_bundle["f0_norm_stats"]
    tr_split = _prepare_normalized_split(raw, tr_idx, f0_norm)
    del raw

    model, train_log = _train_detreg_loop(
        tr_split,
        f0_norm,
        device=dev,
        epochs=int(epochs),
        batch_size=int(batch_size),
        seed=0,
        diag_calib_split=None,
        guard=guard,
        stage_prefix="detreg_formal",
    )
    model.coll_temperature.fill_(locked_temp)

    ckpt_payload = {
        "model_type": "coevo_detreg",
        "arch": copy.deepcopy(DETREG_ARCH),
        "norm_stats": copy.deepcopy(f0_norm),
        "round": 0,
        "temperature": locked_temp,
        "manifest_sha256": manifest_sha,
        "temp_calib_done_sha256": tc_sha,
        "d0_split_meta": split_bundle["meta"],
        "train_log": train_log,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    tmp_ckpt = s_dir / f".{ckpt_p.name}.tmp"
    torch.save(ckpt_payload, tmp_ckpt)
    tmp_ckpt.replace(ckpt_p)
    clear_model_cache()
    ckpt_sha = sha256_file(ckpt_p)
    atomic_write_text(s_dir / "coevo_detreg.sha256", f"{ckpt_sha}  {ckpt_p.name}\n")

    del model, tr_split, ckpt_payload
    release_memory(dev)
    guard.record("formal_train_released", enforce=False)

    payload = {
        "stage": "detreg_formal_train",
        "manifest_sha256": manifest_sha,
        "code_sha256": code_sha,
        "smoke": bool(smoke),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "platform_fingerprint": platform_fp,
        "d0_split_meta": split_bundle["meta"],
        "temp_calib_done_sha256": tc_sha,
        "locked_temperature": locked_temp,
        "detreg_ckpt_name": ckpt_p.name,
        "detreg_ckpt_sha256": ckpt_sha,
        "detreg_num_params": int(train_log["num_params"]),
        "train_log": train_log,
        "resource_summary": guard.summary(),
    }
    atomic_write_json(done_p, payload)
    done_sha = sha256_file(done_p)
    atomic_write_text(s_dir / "detreg_formal_done.sha256", f"{done_sha}  {done_p.name}\n")
    if drive_stage_dir is not None:
        sync_batch_to_drive_atomic(
            s_dir,
            drive_stage_dir,
            batch_meta={"stage": "detreg_formal_train", "manifest_sha256": manifest_sha},
        )
    return payload


def _eval_base_model_on_holdout(
    model: torch.nn.Module,
    model_type: str,
    holdout_split: dict[str, np.ndarray],
    norm_stats: dict[str, list[float]],
    device: torch.device,
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """在 D0 历史留出集上评估均值轨迹 ADE、PL/PT/EC MAE、碰撞 Brier/AUROC/NLL/ECE、UCB@0.25 漏误报与延迟。"""
    model.eval()
    loader = _make_detreg_loader(holdout_split, batch_size=batch_size, shuffle=False, seed=0)
    pred_cost: list[np.ndarray] = []
    pred_pcoll: list[np.ndarray] = []
    pred_pcoll_ucb: list[np.ndarray] = []
    pred_pfail: list[np.ndarray] = []
    pred_dmg: list[np.ndarray] = []
    pred_mean_traj: list[np.ndarray] = []
    # 严格对齐方案 §2：CapFlow 采样种子固定为 0
    gen = torch.Generator(device=device).manual_seed(0)

    with torch.inference_mode():
        for raw in loader:
            b = _unpack_batch(raw, device)
            if model_type == "coevo_detreg":
                out = model.predict(b["ego"], b["obs"], b["obs_mask"])
            else:
                out = model.predict(
                    b["ego"],
                    b["obs"],
                    b["obs_mask"],
                    kappa=0.75,
                    num_samples=8,
                    num_steps=4,
                    cvar_alpha=0.25,
                    generator=gen,
                )
            pred_cost.append(out["cost_mean"].detach().cpu().numpy())
            pred_pcoll.append(out["p_coll_mean"].detach().cpu().numpy())
            pred_pcoll_ucb.append(out["p_coll_ucb"].detach().cpu().numpy())
            pred_pfail.append(out["p_fail_mean"].detach().cpu().numpy())
            pred_dmg.append(out["dmg_mean"].detach().cpu().numpy())
            # 均值轨迹：(B, K, 32) -> 对 K 取均值 -> (B, 32)
            pred_mean_traj.append(out["traj_samples"].mean(dim=1).detach().cpu().numpy())

    pc = np.concatenate(pred_cost, axis=0)
    pp = np.concatenate(pred_pcoll, axis=0)
    ppu = np.concatenate(pred_pcoll_ucb, axis=0)
    pf = np.concatenate(pred_pfail, axis=0)
    pd = np.concatenate(pred_dmg, axis=0)
    mt = np.concatenate(pred_mean_traj, axis=0)

    y_cost = holdout_split["cost_norm"]
    y_coll = holdout_split["y_coll"]
    y_fail = holdout_split["y_fail"]
    y_dmg = holdout_split["dmg_delta"]
    y_traj = holdout_split["traj_local"]

    c_std = np.asarray(norm_stats["cost_std"], dtype=np.float32)
    cost_mae_norm = np.mean(np.abs(pc - y_cost), axis=0)
    cost_mae_phys = cost_mae_norm * c_std

    # 均值航迹的平均位移误差（方案 §5：两类基础模型均值航迹的平均位移误差）
    mt_xy = mt.reshape(len(y_traj), 16, 2)
    gt_xy = y_traj.reshape(len(y_traj), 16, 2)
    mean_traj_ade = float(np.mean(np.linalg.norm(mt_xy - gt_xy, axis=-1)))

    pp_clip = np.clip(pp.astype(np.float64), 1e-4, 0.999)
    pf_clip = np.clip(pf.astype(np.float64), 1e-4, 0.999)
    coll_nll = float(-np.mean(y_coll * np.log(pp_clip) + (1.0 - y_coll) * np.log(1.0 - pp_clip)))
    coll_brier = float(np.mean((pp_clip - y_coll) ** 2))
    fail_nll = float(-np.mean(y_fail * np.log(pf_clip) + (1.0 - y_fail) * np.log(1.0 - pf_clip)))
    st_025 = _fixed_threshold_stats(y_coll, ppu, 0.25)

    latencies: dict[str, float] = {}
    n_avail = len(holdout_split["ego"])
    with torch.inference_mode():
        for label, bsz in (("batch_8_imm", 8), ("batch_64_N8", 64), ("batch_225_N15", 225)):
            idx_b = np.arange(bsz) % max(1, n_avail)
            e_d = torch.from_numpy(holdout_split["ego"][idx_b]).to(device)
            o_d = torch.from_numpy(holdout_split["obs"][idx_b]).to(device)
            m_d = torch.from_numpy(holdout_split["obs_mask"][idx_b]).to(device)
            ns_bench = 8 if label == "batch_8_imm" else 6
            for _ in range(3):
                if model_type == "coevo_detreg":
                    model.predict(e_d, o_d, m_d)
                else:
                    model.predict(e_d, o_d, m_d, num_samples=ns_bench, num_steps=4, generator=gen)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            n_rep = 10
            for _ in range(n_rep):
                if model_type == "coevo_detreg":
                    model.predict(e_d, o_d, m_d)
                else:
                    model.predict(e_d, o_d, m_d, num_samples=ns_bench, num_steps=4, generator=gen)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies[label + "_ms"] = float((time.perf_counter() - t0) / n_rep * 1000.0)
            del e_d, o_d, m_d

    return {
        "model_type": model_type,
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "temperature": float(model.coll_temperature.item()),
        "holdout_size": int(len(y_coll)),
        "holdout_pos_count": int(np.sum(y_coll > 0.5)),
        "mean_traj_ade_norm": mean_traj_ade,
        "cost_mae_norm_mean": float(np.mean(cost_mae_norm)),
        "pl_mae_m": float(cost_mae_phys[0]),
        "pt_mae_s": float(cost_mae_phys[1]),
        "ec_mae_ns": float(cost_mae_phys[2]),
        "coll_nll": coll_nll,
        "coll_brier": coll_brier,
        "coll_auroc": _binary_auroc(y_coll, pp_clip),
        "coll_ece": _ece(y_coll, pp_clip),
        "coll_ucb_fnr_at_025": st_025["fnr"],
        "coll_ucb_fpr_at_025": st_025["actual_fpr"],
        "coll_ucb_025_counts": {k: st_025[k] for k in ("tp", "fp", "tn", "fn")},
        "fail_nll": fail_nll,
        "dmg_mae": float(np.mean(np.abs(pd - y_dmg))),
        "latency_ms": latencies,
    }


def run_d0_holdout_diagnostics(
    *,
    d0_npz_path: str | Path,
    splits_json_path: str | Path,
    f0_ckpt_path: str | Path,
    detreg_ckpt_path: str | Path,
    stage_dir: str | Path,
    manifest_sha: str,
    code_sha: dict[str, str],
    device: str = "cuda",
    smoke: bool = False,
    resume: bool = False,
    expected_platform_fp: dict[str, Any] | None = None,
    drive_stage_dir: str | Path | None = None,
    min_ram_mib: float = 1024.0,
    min_vram_mib: float = 512.0,
    min_disk_mib: float = 2048.0,
) -> dict[str, Any]:
    """阶段 1C：在 D0 历史 2,309 条留出航段上做纯诊断对比（含 DetReg 加温前后 NLL/Brier 与 F0 对比）。"""
    dev, platform_fp = enforce_formal_t4_gate(device, smoke=smoke, stage_name="d0_holdout_diag")
    if expected_platform_fp is not None:
        assert_platform_compatible(expected_platform_fp, platform_fp, label="d0_holdout_diag")

    det_p = Path(detreg_ckpt_path)
    f0_p = Path(f0_ckpt_path)
    if det_p.is_symlink() or not det_p.is_file():
        raise FileNotFoundError(f"缺少正式 DetReg 权重：{det_p}")
    det_sha = sha256_file(det_p)
    f0_sha = sha256_file(f0_p)

    s_dir = Path(stage_dir)
    s_dir.mkdir(parents=True, exist_ok=True)
    done_p = s_dir / "d0_holdout_diag_done.json"
    done_sha_p = s_dir / "d0_holdout_diag_done.sha256"

    split_bundle = reconstruct_and_verify_d0_splits(d0_npz_path, splits_json_path, f0_ckpt_path, smoke=smoke)
    if resume and done_p.is_file():
        _verify_sidecar_sha256(done_p, done_sha_p, label="d0_holdout_diag_resume")
        rec = json.loads(done_p.read_text(encoding="utf-8"))
        if (
            rec.get("manifest_sha256") != manifest_sha
            or rec.get("d0_split_meta") != split_bundle["meta"]
            or rec.get("code_sha256") != code_sha
            or rec.get("detreg_ckpt_sha256") != det_sha
            or rec.get("f0_ckpt_sha256") != f0_sha
            or bool(rec.get("smoke")) != bool(smoke)
        ):
            raise RuntimeError(f"d0_holdout_diag_done.json 指纹失配，拒绝复用：{done_p}")
        assert_platform_compatible(rec["platform_fingerprint"], platform_fp, label="d0_holdout_diag_resume")
        if drive_stage_dir is not None:
            ensure_drive_batch_synced(
                s_dir,
                drive_stage_dir,
                batch_meta={"stage": "d0_holdout_diag", "manifest_sha256": manifest_sha},
            )
        print("[D0-Holdout-Diag] Resume verified.", flush=True)
        return rec

    watch_paths = [s_dir] + ([Path(drive_stage_dir)] if drive_stage_dir is not None else [])
    guard = ResourceGuard(
        device=dev,
        watch_paths=watch_paths,
        min_ram_avail_mib=min_ram_mib,
        min_vram_free_mib=min_vram_mib,
        min_disk_free_mib=min_disk_mib,
    )
    guard.record("holdout_diag_init", enforce=True)

    raw = split_bundle["raw"]
    hold_idx = split_bundle["holdout_idx"]
    if smoke:
        hold_idx = hold_idx[: min(256, len(hold_idx))]
    f0_norm = split_bundle["f0_norm_stats"]
    hold_split = _prepare_normalized_split(raw, hold_idx, f0_norm)
    del raw

    # 1) 评估正式 DetReg（加温前 T=1.0 与锁定温度后）
    det_payload = torch.load(det_p, map_location="cpu", weights_only=False)
    det_model = DeterministicCapabilityRegressor(**det_payload["arch"])
    det_model.load_state_dict(det_payload["state_dict"])
    det_model.to(dev)
    det_model.eval()
    locked_t = float(det_model.coll_temperature.item())

    det_after = _eval_base_model_on_holdout(det_model, "coevo_detreg", hold_split, f0_norm, dev)
    # 仅在内存临时设为 T=1.0 统计加温前 NLL/Brier，不触碰磁盘权重
    det_model.coll_temperature.fill_(1.0)
    det_before_full = _eval_base_model_on_holdout(det_model, "coevo_detreg", hold_split, f0_norm, dev)
    det_before = {
        "temperature": 1.0,
        "coll_nll": det_before_full["coll_nll"],
        "coll_brier": det_before_full["coll_brier"],
        "coll_auroc": det_before_full["coll_auroc"],
        "coll_ece": det_before_full["coll_ece"],
        "coll_ucb_fnr_at_025": det_before_full["coll_ucb_fnr_at_025"],
        "coll_ucb_fpr_at_025": det_before_full["coll_ucb_fpr_at_025"],
    }
    del det_model, det_payload
    release_memory(dev)
    guard.record("holdout_diag_after_detreg", enforce=True)

    # 2) 评估纯 F0（同一 2,309 条历史留出航段）
    f0_payload = torch.load(f0_p, map_location="cpu", weights_only=False)
    f0_model = JointFlowMatchingCapability(**f0_payload["arch"])
    f0_model.load_state_dict(f0_payload["state_dict"])
    f0_model.to(dev)
    f0_model.eval()
    f0_eval = _eval_base_model_on_holdout(f0_model, "coevo_cfm", hold_split, f0_norm, dev)
    if int(f0_eval["num_params"]) != EXPECTED_F0_NUM_PARAMS:
        raise RuntimeError(f"F0 参数量异常：{f0_eval['num_params']} != {EXPECTED_F0_NUM_PARAMS}")
    del f0_model, f0_payload, hold_split
    release_memory(dev)
    guard.record("holdout_diag_after_f0", enforce=False)

    payload = {
        "stage": "d0_holdout_diag",
        "manifest_sha256": manifest_sha,
        "code_sha256": code_sha,
        "smoke": bool(smoke),
        "platform_fingerprint": platform_fp,
        "d0_split_meta": split_bundle["meta"],
        "detreg_ckpt_sha256": det_sha,
        "f0_ckpt_sha256": f0_sha,
        "detreg_locked_temperature": locked_t,
        "detreg_before_temperature": det_before,
        "detreg_after_temperature": det_after,
        "f0_holdout": f0_eval,
        "resource_summary": guard.summary(),
        "disclosure": "历史 F0 训练时曾使用此 539 母回合（2,309 航段）验证集；本结果仅供离线诊断，严禁据此重选 DetReg 温度或训练轮次。",
    }
    atomic_write_json(done_p, payload)
    done_sha = sha256_file(done_p)
    atomic_write_text(s_dir / "d0_holdout_diag_done.sha256", f"{done_sha}  {done_p.name}\n")
    if drive_stage_dir is not None:
        sync_batch_to_drive_atomic(
            s_dir,
            drive_stage_dir,
            batch_meta={"stage": "d0_holdout_diag", "manifest_sha256": manifest_sha},
        )
    return payload
