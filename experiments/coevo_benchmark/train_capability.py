"""路线 A（概率能力集成）与路线 B（无 AE 联合流匹配 OT-CFM）同底座统一训练、温度校准与离线评测。"""

from __future__ import annotations

import argparse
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

from Decision.coevo.models import (
    JointFlowMatchingCapability,
    ProbabilisticCapabilityEnsemble,
)
from Decision.coevo.selector import clear_model_cache
from runtime import project_path, resolve_device, write_json


def _transform_cost_raw(cost_raw: np.ndarray) -> np.ndarray:
    """对长尾项 Sm(idx=3) 与 S_hinge(idx=4) 做 log1p 压缩，保留 PL/PT/EC 线性尺度。"""
    c = np.asarray(cost_raw, dtype=np.float32).copy()
    c[:, 3] = np.log1p(np.maximum(0.0, c[:, 3]))
    c[:, 4] = np.log1p(np.maximum(0.0, c[:, 4]))
    return c


def compute_norm_stats(cost_raw: np.ndarray) -> dict[str, list[float]]:
    c_t = _transform_cost_raw(cost_raw)
    mean = c_t.mean(axis=0).astype(np.float32)
    std = np.maximum(c_t.std(axis=0), 1e-3).astype(np.float32)
    return {"cost_mean": mean.tolist(), "cost_std": std.tolist()}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _subsample_anchor_whole_episodes(
    ds: dict[str, np.ndarray],
    keys: tuple[str, ...],
    has_ep_id: bool,
    anchor_cap: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """按整回合限量抽样旧锚定数据集，严格保证输出行数 <= anchor_cap 且不切断任何回合。"""
    cap = int(anchor_cap)
    if cap <= 0:
        raise ValueError(f"anchor_cap 必须为正整数，当前={cap}")
    n_old = len(ds["ego"])
    if n_old <= cap:
        return ds
    if not has_ep_id:
        pick = rng.choice(n_old, size=cap, replace=False)
        return {k: ds[k][pick] for k in keys}
    ep_ids = ds["episode_id"].astype(np.int64)
    uniq_eps = np.unique(ep_ids)
    perm_eps = rng.permutation(uniq_eps)
    counts: dict[int, int] = {}
    for eid in ep_ids.tolist():
        counts[eid] = counts.get(eid, 0) + 1
    chosen_eps: list[int] = []
    acc = 0
    for eid in perm_eps.tolist():
        c = counts[eid]
        if c > cap:
            continue
        if acc + c > cap:
            continue
        chosen_eps.append(eid)
        acc += c
        if acc == cap:
            break
    if not chosen_eps:
        min_ep_len = min(counts.values())
        raise ValueError(f"anchor_cap={cap} 小于该数据集最短整回合长度 {min_ep_len}，无法整回合抽样")
    chosen_set = set(chosen_eps)
    mask = np.array([eid in chosen_set for eid in ep_ids.tolist()], dtype=bool)
    kept = {k: ds[k][mask] for k in keys}
    kept["episode_id"] = ep_ids[mask]
    return kept


def _load_and_prepare_splits(
    npz_paths: list[Path],
    *,
    norm_stats: dict[str, list[float]] | None = None,
    val_select_ratio: float = 0.08,
    val_calib_ratio: float = 0.08,
    val_eval_ratio: float = 0.10,
    seed: int = 0,
    anchor_cap: int | None = None,
    anchor_train_only: bool = True,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, list[float]],
]:
    """按全局唯一原始 episode_id 严格四划分：train / val_select / val_calib / val_eval。

    安全约束：
      1. 所有数据集必须携带 episode_id，缺失即报错；
      2. 跨文件若出现重复原始 episode_id 立即报错，严禁用文件前缀掩盖重复回合；
      3. 当 anchor_train_only=True 且存在多个数据集时，旧锚定数据集 npz_paths[1:] 100% 仅进入 train，
         val_select / val_calib / val_eval 严格仅来自 npz_paths[0]（未被 warm-start 模型见过的全新场景）。
    """
    loaded = [dict(np.load(p)) for p in npz_paths]
    for p, d in zip(npz_paths, loaded):
        if "episode_id" not in d:
            raise ValueError(f"严格四划分要求每个数据集均包含 episode_id 字段，缺失文件：{p}")

    # 跨文件原始 episode_id 全局唯一性核验（在抽样前先查全量，杜绝重复场景泄露）
    seen_eps: set[int] = set()
    for p, d in zip(npz_paths, loaded):
        cur_eps = set(d["episode_id"].astype(np.int64).tolist())
        overlap = seen_eps & cur_eps
        if overlap:
            sample_ov = sorted(overlap)[:5]
            raise ValueError(f"跨数据集存在重复原始 episode_id（示例 {sample_ov}，文件 {p}），拒绝划分")
        seen_eps |= cur_eps

    rng = np.random.default_rng(int(seed))
    keys = ("ego", "obs", "obs_mask", "cost_raw", "y_coll", "y_fail", "dmg_delta", "arrival", "traj_local")
    if anchor_cap is not None and len(loaded) > 1:
        for idx in range(1, len(loaded)):
            loaded[idx] = _subsample_anchor_whole_episodes(loaded[idx], keys, True, int(anchor_cap), rng)

    merged: dict[str, np.ndarray] = {}
    for k in keys:
        merged[k] = np.concatenate([d[k] for d in loaded], axis=0).astype(np.float32)
    raw_ep_ids = np.concatenate([d["episode_id"].astype(np.int64) for d in loaded], axis=0)
    ds_source = np.concatenate(
        [np.full(len(d["ego"]), ds_i, dtype=np.int64) for ds_i, d in enumerate(loaded)], axis=0
    )

    if anchor_train_only and len(loaded) > 1:
        # 仅在 npz_paths[0] 的全新回合中划出 val_select / val_calib / val_eval，旧锚定数据集 100% 仅留 train
        fresh_eps = np.unique(raw_ep_ids[ds_source == 0])
        pool_eps = fresh_eps
    else:
        pool_eps = np.unique(raw_ep_ids)

    n_u = len(pool_eps)
    if n_u < 4:
        raise ValueError(f"可用于四划分的独立回合数过少（{n_u} < 4）")
    perm_eps = rng.permutation(pool_eps)
    n_sel = max(1, int(round(n_u * float(val_select_ratio))))
    n_cal = max(1, int(round(n_u * float(val_calib_ratio))))
    n_ev = max(1, int(round(n_u * float(val_eval_ratio))))
    while n_sel + n_cal + n_ev >= n_u:
        if n_ev > 1:
            n_ev -= 1
        elif n_cal > 1:
            n_cal -= 1
        elif n_sel > 1:
            n_sel -= 1
        else:
            break

    sel_set = set(perm_eps[:n_sel].tolist())
    cal_set = set(perm_eps[n_sel:n_sel + n_cal].tolist())
    ev_set = set(perm_eps[n_sel + n_cal:n_sel + n_cal + n_ev].tolist())
    ep_list = raw_ep_ids.tolist()
    sel_idx = np.flatnonzero(np.array([g in sel_set for g in ep_list], dtype=bool))
    cal_idx = np.flatnonzero(np.array([g in cal_set for g in ep_list], dtype=bool))
    ev_idx = np.flatnonzero(np.array([g in ev_set for g in ep_list], dtype=bool))
    tr_idx = np.flatnonzero(
        np.array([(g not in sel_set) and (g not in cal_set) and (g not in ev_set) for g in ep_list], dtype=bool)
    )
    merged["episode_id"] = raw_ep_ids
    merged["dataset_source"] = ds_source

    if norm_stats is None:
        norm_stats = compute_norm_stats(merged["cost_raw"][tr_idx])

    c_mean = np.asarray(norm_stats["cost_mean"], dtype=np.float32)
    c_std = np.asarray(norm_stats["cost_std"], dtype=np.float32)
    c_trans = _transform_cost_raw(merged["cost_raw"])
    c_norm = np.clip((c_trans - c_mean[None, :]) / c_std[None, :], -5.0, 8.0)
    dmg_log = np.log1p(10.0 * np.maximum(0.0, merged["dmg_delta"])).astype(np.float32)

    merged["cost_norm"] = c_norm
    merged["dmg_log"] = dmg_log

    tr = {k: v[tr_idx] for k, v in merged.items()}
    va_sel = {k: v[sel_idx] for k, v in merged.items()}
    va_cal = {k: v[cal_idx] for k, v in merged.items()}
    va_ev = {k: v[ev_idx] for k, v in merged.items()}
    return tr, va_sel, va_cal, va_ev, norm_stats


def _load_and_prepare_dataset(
    npz_paths: list[Path],
    *,
    norm_stats: dict[str, list[float]] | None = None,
    val_ratio: float = 0.10,
    seed: int = 0,
    anchor_cap: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, list[float]]]:
    """兼容旧版二划分接口：按唯一 episode_id 整回合划分为训练/验证两集。"""
    loaded = [dict(np.load(p)) for p in npz_paths]
    rng = np.random.default_rng(int(seed))
    keys = ("ego", "obs", "obs_mask", "cost_raw", "y_coll", "y_fail", "dmg_delta", "arrival", "traj_local")
    has_ep_id = all("episode_id" in d for d in loaded)
    if anchor_cap is not None and len(loaded) > 1:
        for idx in range(1, len(loaded)):
            loaded[idx] = _subsample_anchor_whole_episodes(loaded[idx], keys, has_ep_id, int(anchor_cap), rng)
    merged: dict[str, np.ndarray] = {}
    for k in keys:
        merged[k] = np.concatenate([d[k] for d in loaded], axis=0).astype(np.float32)

    N = len(merged["ego"])
    if has_ep_id:
        ep_groups = np.concatenate(
            [d["episode_id"].astype(np.int64) + int(ds_i) * 10_000_000_000 for ds_i, d in enumerate(loaded)],
            axis=0,
        )
        uniq_eps = np.unique(ep_groups)
        perm_eps = rng.permutation(uniq_eps)
        n_val_eps = max(1, int(round(len(uniq_eps) * float(val_ratio))))
        val_eps = set(perm_eps[:n_val_eps].tolist())
        val_mask = np.array([g in val_eps for g in ep_groups.tolist()], dtype=bool)
        val_idx = np.flatnonzero(val_mask)
        tr_idx = np.flatnonzero(~val_mask)
    else:
        perm = rng.permutation(N)
        n_val = max(200, int(N * float(val_ratio)))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]

    if norm_stats is None:
        norm_stats = compute_norm_stats(merged["cost_raw"][tr_idx])

    c_mean = np.asarray(norm_stats["cost_mean"], dtype=np.float32)
    c_std = np.asarray(norm_stats["cost_std"], dtype=np.float32)
    c_trans = _transform_cost_raw(merged["cost_raw"])
    c_norm = np.clip((c_trans - c_mean[None, :]) / c_std[None, :], -5.0, 8.0)
    dmg_log = np.log1p(10.0 * np.maximum(0.0, merged["dmg_delta"])).astype(np.float32)

    merged["cost_norm"] = c_norm
    merged["dmg_log"] = dmg_log

    tr = {k: v[tr_idx] for k, v in merged.items()}
    va = {k: v[val_idx] for k, v in merged.items()}
    return tr, va, norm_stats


def _make_loader(split: dict[str, np.ndarray], batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    fields = ("ego", "obs", "obs_mask", "cost_norm", "y_coll", "y_fail", "dmg_log", "arrival", "traj_local")
    tensors = [torch.from_numpy(split[f]) for f in fields]
    ds = TensorDataset(*tensors)
    gen = torch.Generator().manual_seed(int(seed))
    return DataLoader(ds, batch_size=int(batch_size), shuffle=shuffle, drop_last=False, generator=gen if shuffle else None)


def _unpack_batch(raw_tuple: tuple[torch.Tensor, ...], device: torch.device) -> dict[str, torch.Tensor]:
    fields = ("ego", "obs", "obs_mask", "cost_norm", "y_coll", "y_fail", "dmg_log", "arrival", "traj_local")
    return {k: t.to(device, non_blocking=True) for k, t in zip(fields, raw_tuple)}


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """并列分数安全（平均秩）的精确二分类 AUROC；缺失正例或负例返回 None。"""
    y = np.asarray(y_true, dtype=np.float64) > 0.5
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return float((np.sum(ranks[y]) - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def _average_precision_tie_safe(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """并列分数安全的精确 PR-AUC（按唯一降序阈值分组计算，对行序完全不变）；无正例返回 None。"""
    y = np.asarray(y_true, dtype=np.float64) > 0.5
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y))
    if n_pos == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    y_desc = y[order].astype(np.float64)
    # 找到每个唯一分数的块尾下标
    distinct_idx = np.where(np.diff(s_desc) != 0)[0]
    end_idx = np.r_[distinct_idx, len(s_desc) - 1]
    tp = np.cumsum(y_desc)[end_idx]
    fp = (end_idx + 1).astype(np.float64) - tp
    prec = tp / np.maximum(1.0, tp + fp)
    rec = tp / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def _ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y_true[m])) - float(np.mean(y_prob[m])))
    return float(ece)


def _fnr_at_target_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> dict[str, Any]:
    """并列分数安全的 ROC 工作点选择：在满足 actual_fpr <= target_fpr 的唯一阈值中选最高 TPR（最低 FNR）。"""
    y = np.asarray(y_true, dtype=np.float64) > 0.5
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return {
            "fnr": None,
            "tpr": None,
            "actual_fpr": None,
            "threshold": None,
            "tp": 0,
            "fp": 0,
            "tn": n_neg,
            "fn": n_pos,
        }
    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    y_desc = y[order].astype(np.int64)
    distinct_idx = np.where(np.diff(s_desc) != 0)[0]
    end_idx = np.r_[distinct_idx, len(s_desc) - 1]
    tp_arr = np.cumsum(y_desc)[end_idx]
    fp_arr = (end_idx + 1) - tp_arr
    thr_arr = s_desc[end_idx]

    # 基点：阈值 +inf（全判负，TP=0, FP=0, FPR=0 <= target_fpr）
    best_tp = 0
    best_fp = 0
    best_thr = float("inf")
    for tp_v, fp_v, thr_v in zip(tp_arr.tolist(), fp_arr.tolist(), thr_arr.tolist()):
        fpr_v = fp_v / float(n_neg)
        if fpr_v <= float(target_fpr) + 1e-12:
            if tp_v >= best_tp:
                best_tp = int(tp_v)
                best_fp = int(fp_v)
                best_thr = float(thr_v)
    best_fn = n_pos - best_tp
    best_tn = n_neg - best_fp
    return {
        "fnr": float(best_fn / float(n_pos)),
        "tpr": float(best_tp / float(n_pos)),
        "actual_fpr": float(best_fp / float(n_neg)),
        "threshold": best_thr if math.isfinite(best_thr) else None,
        "tp": best_tp,
        "fp": best_fp,
        "tn": best_tn,
        "fn": best_fn,
    }


def _fixed_threshold_stats(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, Any]:
    """统计固定门限（score > threshold 判正）下的 FNR、实际 FPR 与混淆计数。"""
    y = np.asarray(y_true, dtype=np.float64) > 0.5
    s = np.asarray(y_score, dtype=np.float64)
    pred = s > float(threshold)
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & (~y)))
    fn = n_pos - tp
    tn = n_neg - fp
    return {
        "fnr": (float(fn / float(n_pos)) if n_pos > 0 else None),
        "actual_fpr": (float(fp / float(n_neg)) if n_neg > 0 else None),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


@torch.no_grad()
def evaluate_capability_offline(
    model: torch.nn.Module,
    model_type: str,
    val_split: dict[str, np.ndarray],
    norm_stats: dict[str, list[float]],
    device: torch.device,
) -> dict[str, Any]:
    """在独立留出评测集上评测代价、碰撞（并列安全 AUROC/PR-AUC/NLL/Brier/ECE/同FPR漏检）、失败概率、损耗与延迟。"""
    model.eval()
    loader = _make_loader(val_split, batch_size=256, shuffle=False, seed=0)
    pred_cost, pred_pcoll, pred_pcoll_ucb, pred_pfail, pred_dmg, pred_traj = [], [], [], [], [], []
    gen = torch.Generator(device=device).manual_seed(42)

    for raw in loader:
        b = _unpack_batch(raw, device)
        if model_type == "coevo_ensemble":
            out = model.predict(b["ego"], b["obs"], b["obs_mask"], kappa=0.75)
        else:
            out = model.predict(b["ego"], b["obs"], b["obs_mask"], kappa=0.75, num_samples=8, num_steps=4, generator=gen)
        pred_cost.append(out["cost_mean"].cpu().numpy())
        pred_pcoll.append(out["p_coll_mean"].cpu().numpy())
        pred_pcoll_ucb.append(out["p_coll_ucb"].cpu().numpy())
        pred_pfail.append(out["p_fail_mean"].cpu().numpy())
        pred_dmg.append(out["dmg_mean"].cpu().numpy())
        pred_traj.append(out["traj_samples"].cpu().numpy())

    pc = np.concatenate(pred_cost, axis=0)
    pp = np.concatenate(pred_pcoll, axis=0)
    ppu = np.concatenate(pred_pcoll_ucb, axis=0)
    pf = np.concatenate(pred_pfail, axis=0)
    pd = np.concatenate(pred_dmg, axis=0)
    pt = np.concatenate(pred_traj, axis=0)  # (N, K, 32)

    y_cost = val_split["cost_norm"]
    y_coll = val_split["y_coll"]
    y_fail = val_split["y_fail"]
    y_dmg = val_split["dmg_delta"]
    y_traj = val_split["traj_local"]  # (N, 32)

    c_std = np.asarray(norm_stats["cost_std"], dtype=np.float32)
    cost_mae_norm = np.mean(np.abs(pc - y_cost), axis=0)
    cost_mae_phys = cost_mae_norm * c_std  # PL(m), PT(s), EC(N·s), logSm, logShinge

    t_pred_xy = pt.reshape(len(y_traj), pt.shape[1], 16, 2)
    t_true_xy = y_traj.reshape(len(y_traj), 1, 16, 2)
    ade_per_sample = np.mean(np.linalg.norm(t_pred_xy - t_true_xy, axis=-1), axis=-1)
    min_ade = float(np.mean(np.min(ade_per_sample, axis=1)))
    mean_ade = float(np.mean(ade_per_sample))

    n_pos = int(np.sum(y_coll > 0.5))
    n_neg = int(len(y_coll) - n_pos)
    st_25 = _fixed_threshold_stats(y_coll, ppu, 0.25)
    st_35 = _fixed_threshold_stats(y_coll, ppu, 0.35)
    op_mean_05 = _fnr_at_target_fpr(y_coll, pp, 0.05)
    op_mean_10 = _fnr_at_target_fpr(y_coll, pp, 0.10)
    op_ucb_05 = _fnr_at_target_fpr(y_coll, ppu, 0.05)
    op_ucb_10 = _fnr_at_target_fpr(y_coll, ppu, 0.10)

    # 与 models.py:predict 完全一致的概率裁剪区间 [1e-4, 0.999]
    pp_clip = np.clip(pp.astype(np.float64), 1e-4, 0.999)
    pf_clip = np.clip(pf.astype(np.float64), 1e-4, 0.999)
    coll_nll = float(-np.mean(y_coll * np.log(pp_clip) + (1.0 - y_coll) * np.log(1.0 - pp_clip)))
    fail_nll = float(-np.mean(y_fail * np.log(pf_clip) + (1.0 - y_fail) * np.log(1.0 - pf_clip)))

    latencies = {}
    n_avail = len(val_split["ego"])
    for label, bsz in (("batch_64_N8", 64), ("batch_225_N15", 225)):
        idx_b = np.arange(bsz) % max(1, n_avail)
        e_d = torch.from_numpy(val_split["ego"][idx_b]).to(device)
        o_d = torch.from_numpy(val_split["obs"][idx_b]).to(device)
        m_d = torch.from_numpy(val_split["obs_mask"][idx_b]).to(device)
        for _ in range(3):
            if model_type == "coevo_ensemble":
                model.predict(e_d, o_d, m_d)
            else:
                model.predict(e_d, o_d, m_d, num_samples=4, num_steps=4, generator=gen)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_rep = 20
        for _ in range(n_rep):
            if model_type == "coevo_ensemble":
                model.predict(e_d, o_d, m_d)
            else:
                model.predict(e_d, o_d, m_d, num_samples=4, num_steps=4, generator=gen)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies[label + "_ms"] = float((time.perf_counter() - t0) / n_rep * 1000.0)

    return {
        "val_size": int(len(y_coll)),
        "val_pos_count": n_pos,
        "val_neg_count": n_neg,
        "val_fail_pos_count": int(np.sum(y_fail > 0.5)),
        "cost_mae_norm_mean": float(np.mean(cost_mae_norm)),
        "pl_mae_m": float(cost_mae_phys[0]),
        "pt_mae_s": float(cost_mae_phys[1]),
        "ec_mae_ns": float(cost_mae_phys[2]),
        "coll_auroc": _binary_auroc(y_coll, pp),
        "coll_pr_auc": _average_precision_tie_safe(y_coll, pp),
        "coll_nll": coll_nll,
        "coll_brier": float(np.mean((pp_clip - y_coll) ** 2)),
        "coll_ece": _ece(y_coll, pp_clip),
        "coll_fnr_at_025": st_25["fnr"],
        "coll_fpr_at_025": st_25["actual_fpr"],
        "coll_fnr_at_035": st_35["fnr"],
        "coll_fpr_at_035": st_35["actual_fpr"],
        "coll_at_fpr05": op_mean_05,
        "coll_at_fpr10": op_mean_10,
        "coll_ucb_at_fpr05": op_ucb_05,
        "coll_ucb_at_fpr10": op_ucb_10,
        "fail_nll": fail_nll,
        "fail_brier": float(np.mean((pf_clip - y_fail) ** 2)),
        "dmg_mae": float(np.mean(np.abs(pd - y_dmg))),
        "traj_min_ade_norm": min_ade,
        "traj_mean_ade_norm": mean_ade,
        **latencies,
    }


def _fit_temperature(
    model: torch.nn.Module,
    model_type: str,
    calib_split: dict[str, np.ndarray],
    device: torch.device,
    *,
    num_samples: int = 8,
    num_steps: int = 4,
    seed: int = 1234,
) -> float:
    """在独立校准集上按首跳 K=8、零在线偏置、与 models.py:predict 逐元素一致的概率裁剪 [1e-4, 0.999] 拟合温度标量。"""
    model.eval()
    ds = TensorDataset(
        torch.from_numpy(calib_split["ego"]),
        torch.from_numpy(calib_split["obs"]),
        torch.from_numpy(calib_split["obs_mask"]),
        torch.from_numpy(calib_split["y_coll"]),
    )
    loader = DataLoader(ds, batch_size=256, shuffle=False, drop_last=False)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    logits_list, labels_list = [], []
    with torch.no_grad():
        for ego_b, obs_b, mask_b, y_b in loader:
            ego_b = ego_b.to(device, non_blocking=True)
            obs_b = obs_b.to(device, non_blocking=True)
            mask_b = mask_b.to(device, non_blocking=True)
            if model_type == "coevo_ensemble":
                ls = [m(ego_b, obs_b, mask_b)["coll_logit"] for m in model.members]
                logit_s = torch.stack(ls, dim=1)
            else:
                h = model.encoder(ego_b, obs_b, mask_b)
                B = h.shape[0]
                K = int(num_samples)
                samples = model.sample_joint(h, num_samples=K, num_steps=int(num_steps), generator=gen)
                traj_s = samples[:, :, :32]
                h_rep = h.unsqueeze(1).expand(B, K, -1)
                ver_in = torch.cat([h_rep, traj_s], dim=-1).reshape(B * K, -1)
                ver_l = model.real_verifier(ver_in).view(B, K, 3)[:, :, 0]
                pri_l = model.prior_risk_head(h)[:, 0:1]
                logit_s = 0.6 * ver_l + 0.4 * pri_l
            logits_list.append(logit_s.cpu())
            labels_list.append(y_b.cpu())
    logits_all = torch.cat(logits_list, dim=0)
    labels = torch.cat(labels_list, dim=0).float()

    best_t, best_nll = 1.0, float("inf")
    for t_cand in np.linspace(0.5, 4.0, 71):
        t_eff = max(0.2, float(t_cand))
        # 与 JointFlowMatchingCapability.predict() 严格一致的概率路径与裁剪区间 [1e-4, 0.999]
        p_mean = torch.sigmoid(logits_all / t_eff).mean(dim=1).clamp(1e-4, 0.999)
        nll = float(torch.nn.functional.binary_cross_entropy(p_mean, labels).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_cand)
    model.coll_temperature.fill_(best_t)
    return best_t


def recalibrate_temperature_only(
    ckpt_path: str | Path,
    calib_dataset_path: str | Path,
    out_path: str | Path,
    *,
    device: str = "cuda",
    seed: int = 0,
    calib_ratio: float = 0.50,
) -> dict[str, Any]:
    """冻结已有检查点全部权重与归一化统计，仅在未见数据上按回合二分为 calib/eval 做纯温度隔离对照。"""
    dev = resolve_device(device)
    src = project_path(ckpt_path)
    payload = torch.load(src, map_location="cpu", weights_only=False)
    model_type = str(payload["model_type"])
    arch = dict(payload.get("arch", {}))
    norm_stats = dict(payload["norm_stats"])
    if model_type == "coevo_ensemble":
        model: torch.nn.Module = ProbabilisticCapabilityEnsemble(**arch)
    elif model_type == "coevo_cfm":
        model = JointFlowMatchingCapability(**arch)
    else:
        raise ValueError(f"不支持的模型类型：{model_type}")
    model.load_state_dict(payload["state_dict"])
    model.to(dev)
    old_temp = float(model.coll_temperature.item())

    ds_path = project_path(calib_dataset_path)
    raw = dict(np.load(ds_path))
    if "episode_id" not in raw:
        raise ValueError(f"纯温度校准要求数据集包含 episode_id：{ds_path}")
    keys = ("ego", "obs", "obs_mask", "cost_raw", "y_coll", "y_fail", "dmg_delta", "arrival", "traj_local")
    merged: dict[str, np.ndarray] = {k: raw[k].astype(np.float32) for k in keys}
    ep_ids = raw["episode_id"].astype(np.int64)
    merged["episode_id"] = ep_ids
    c_mean = np.asarray(norm_stats["cost_mean"], dtype=np.float32)
    c_std = np.asarray(norm_stats["cost_std"], dtype=np.float32)
    c_trans = _transform_cost_raw(merged["cost_raw"])
    merged["cost_norm"] = np.clip((c_trans - c_mean[None, :]) / c_std[None, :], -5.0, 8.0)
    merged["dmg_log"] = np.log1p(10.0 * np.maximum(0.0, merged["dmg_delta"])).astype(np.float32)

    uniq_eps = np.unique(ep_ids)
    if len(uniq_eps) < 2:
        raise ValueError("纯温度校准至少需要 2 个独立回合")
    rng = np.random.default_rng(int(seed))
    perm_eps = rng.permutation(uniq_eps)
    n_cal = max(1, min(len(uniq_eps) - 1, int(round(len(uniq_eps) * float(calib_ratio)))))
    cal_set = set(perm_eps[:n_cal].tolist())
    cal_mask = np.array([eid in cal_set for eid in ep_ids.tolist()], dtype=bool)
    cal_split = {k: v[cal_mask] for k, v in merged.items()}
    va_ev = {k: v[~cal_mask] for k, v in merged.items()}
    before_eval = evaluate_capability_offline(model, model_type, va_ev, norm_stats, dev)
    new_temp = _fit_temperature(model, model_type, cal_split, dev, seed=int(seed) + 1234)
    after_eval = evaluate_capability_offline(model, model_type, va_ev, norm_stats, dev)

    out_file = project_path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    new_payload = copy.deepcopy(payload)
    new_payload["state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
    report = {
        "protocol": "frozen_weights_temperature_only_isolation",
        "calib_scope": "first_hop_K8_zero_online_bias_p_coll_mean_shared_T",
        "source_ckpt": str(src),
        "source_ckpt_sha256": _file_sha256(src),
        "calib_dataset": str(ds_path),
        "calib_dataset_sha256": _file_sha256(ds_path),
        "old_temperature": old_temp,
        "new_temperature": float(new_temp),
        "calib_size": int(len(cal_split["ego"])),
        "calib_pos_count": int(np.sum(cal_split["y_coll"] > 0.5)),
        "eval_size": int(len(va_ev["ego"])),
        "eval_pos_count": int(np.sum(va_ev["y_coll"] > 0.5)),
        "before_eval": before_eval,
        "after_eval": after_eval,
    }
    new_payload["metrics"] = report
    torch.save(new_payload, out_file)
    clear_model_cache()
    write_json(out_file.with_suffix(".metrics.json"), report)
    write_json(
        out_file.with_suffix(".splits.json"),
        {
            "calib_episode_ids": sorted(set(cal_split["episode_id"].tolist())),
            "eval_episode_ids": sorted(set(va_ev["episode_id"].tolist())),
        },
    )
    return report


def train_capability_model(
    model_type: str,
    dataset_paths: list[str | Path],
    out_path: str | Path,
    *,
    device: str = "cuda",
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 0,
    init_from: str | Path | None = None,
    round_idx: int = 0,
    anchor_cap: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = resolve_device(device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    norm_stats = None
    init_payload = None
    if init_from is not None:
        init_payload = torch.load(project_path(init_from), map_location="cpu", weights_only=False)
        norm_stats = init_payload.get("norm_stats")

    paths = [project_path(p) for p in dataset_paths]
    anchor_train_only = bool(len(paths) > 1)
    tr, va_sel, va_cal, va_ev, norm_stats = _load_and_prepare_splits(
        paths,
        norm_stats=norm_stats,
        val_select_ratio=0.10 if anchor_train_only else 0.08,
        val_calib_ratio=0.12 if anchor_train_only else 0.08,
        val_eval_ratio=0.15 if anchor_train_only else 0.10,
        seed=seed,
        anchor_cap=anchor_cap,
        anchor_train_only=anchor_train_only,
    )

    if model_type == "coevo_ensemble":
        arch = {"num_members": 5, "hidden_dim": 128, "num_modes": 3}
        model: torch.nn.Module = ProbabilisticCapabilityEnsemble(**arch)
    elif model_type == "coevo_cfm":
        arch = {"hidden_dim": 128, "flow_dim": 256, "num_blocks": 4}
        model = JointFlowMatchingCapability(**arch)
    else:
        raise ValueError(f"不支持的模型类型：{model_type}")

    if init_payload is not None:
        model.load_state_dict(init_payload["state_dict"])
    model.cost_mean_norm.copy_(torch.tensor(norm_stats["cost_mean"], dtype=torch.float32))
    model.cost_std_norm.copy_(torch.tensor(norm_stats["cost_std"], dtype=torch.float32))
    model.to(dev)

    # 动态计算正样本权重（维持适度敏感度但不过度虚警）
    pos_rate = float(np.clip(np.mean(tr["y_coll"]), 0.05, 0.5))
    pos_weight = float(np.clip((1.0 - pos_rate) / pos_rate * 0.5, 1.2, 3.5))

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")

    if model_type == "coevo_ensemble":
        # 每个成员独立引导采样（Bootstrap）+ 独立优化器，确保真实认知不确定性多样性
        opts = [
            torch.optim.AdamW(m.parameters(), lr=float(lr), weight_decay=5e-4)
            for m in model.members
        ]
        scheds = [
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.05)
            for opt in opts
        ]
        val_loader = _make_loader(va_sel, batch_size=batch_size, shuffle=False, seed=seed)
        N_tr = len(tr["ego"])
        rng_boot = np.random.default_rng(int(seed) + 123)
        boot_loaders = []
        for m_i in range(model.num_members):
            # 85% 子采样保证成员多样性
            sub_idx = rng_boot.choice(N_tr, size=int(N_tr * 0.85), replace=True)
            sub_tr = {k: v[sub_idx] for k, v in tr.items()}
            boot_loaders.append(_make_loader(sub_tr, batch_size=batch_size, shuffle=True, seed=seed + m_i + 1))

        for ep in range(int(epochs)):
            model.train()
            tr_losses = []
            for m_i in range(model.num_members):
                for raw in boot_loaders[m_i]:
                    b = _unpack_batch(raw, dev)
                    opts[m_i].zero_grad(set_to_none=True)
                    loss, _ = model.compute_member_loss(m_i, b, coll_pos_weight=pos_weight)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.members[m_i].parameters(), 2.0)
                    opts[m_i].step()
                    tr_losses.append(float(loss.detach()))
                scheds[m_i].step()

            model.eval()
            val_losses = []
            with torch.no_grad():
                for raw in val_loader:
                    b = _unpack_batch(raw, dev)
                    v_m = [model.compute_member_loss(m_i, b, coll_pos_weight=pos_weight)[0] for m_i in range(model.num_members)]
                    val_losses.append(float(torch.stack(v_m).mean().item()))
            v_mean = float(np.mean(val_losses))
            if v_mean < best_val_loss:
                best_val_loss = v_mean
                best_state = copy.deepcopy(model.state_dict())
            if (ep + 1) % max(1, int(epochs) // 5) == 0 or ep == 0:
                print(f"[{model_type}] ep {ep+1:02d}/{epochs} | train={np.mean(tr_losses):.4f} val={v_mean:.4f}", flush=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.05)
        tr_loader = _make_loader(tr, batch_size=batch_size, shuffle=True, seed=seed)
        val_loader = _make_loader(va_sel, batch_size=batch_size, shuffle=False, seed=seed)
        for ep in range(int(epochs)):
            model.train()
            tr_losses = []
            for raw in tr_loader:
                b = _unpack_batch(raw, dev)
                opt.zero_grad(set_to_none=True)
                loss, _ = model.compute_loss(b, coll_pos_weight=pos_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tr_losses.append(float(loss.detach()))
            sched.step()

            model.eval()
            val_losses = []
            with torch.no_grad():
                for raw in val_loader:
                    b = _unpack_batch(raw, dev)
                    loss, _ = model.compute_loss(b, coll_pos_weight=pos_weight)
                    val_losses.append(float(loss.item()))
            v_mean = float(np.mean(val_losses))
            if v_mean < best_val_loss:
                best_val_loss = v_mean
                best_state = copy.deepcopy(model.state_dict())
            if (ep + 1) % max(1, int(epochs) // 5) == 0 or ep == 0:
                print(f"[{model_type}] ep {ep+1:02d}/{epochs} | train={np.mean(tr_losses):.4f} val={v_mean:.4f}", flush=True)

    model.load_state_dict(best_state)
    before_temp_metrics = evaluate_capability_offline(model, model_type, va_ev, norm_stats, dev)
    temp = _fit_temperature(model, model_type, va_cal, dev, seed=int(seed) + 1234)
    metrics = evaluate_capability_offline(model, model_type, va_ev, norm_stats, dev)
    metrics["temperature"] = float(temp)
    metrics["best_val_loss"] = float(best_val_loss)
    metrics["before_temp_fail_nll"] = before_temp_metrics["fail_nll"]
    metrics["before_temp_dmg_mae"] = before_temp_metrics["dmg_mae"]
    metrics["before_temp_coll_nll"] = before_temp_metrics["coll_nll"]
    metrics["split_sizes"] = {
        "train": int(len(tr["ego"])),
        "val_select": int(len(va_sel["ego"])),
        "val_calib": int(len(va_cal["ego"])),
        "val_eval": int(len(va_ev["ego"])),
        "train_pos": int(np.sum(tr["y_coll"] > 0.5)),
        "val_select_pos": int(np.sum(va_sel["y_coll"] > 0.5)),
        "val_calib_pos": int(np.sum(va_cal["y_coll"] > 0.5)),
        "val_eval_pos": int(np.sum(va_ev["y_coll"] > 0.5)),
        "anchor_in_val_count": int(
            np.sum(va_sel["dataset_source"] > 0)
            + np.sum(va_cal["dataset_source"] > 0)
            + np.sum(va_ev["dataset_source"] > 0)
        ),
    }
    metrics["calib_protocol"] = "4way_episode_disjoint_anchor_train_only_inference_traj"
    metrics["calib_scope"] = "first_hop_K8_zero_online_bias_p_coll_mean_shared_T"
    metrics["dataset_sha256"] = {str(p): _file_sha256(p) for p in paths}
    if init_from is not None:
        metrics["init_from"] = str(project_path(init_from))
        metrics["init_from_sha256"] = _file_sha256(project_path(init_from))
    metrics["train_seconds"] = float(time.perf_counter() - t0)
    metrics["num_params"] = int(sum(p.numel() for p in model.parameters()))

    out_file = project_path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": model_type,
            "arch": arch,
            "norm_stats": norm_stats,
            "round": int(round_idx),
            "metrics": metrics,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        },
        out_file,
    )
    clear_model_cache()
    write_json(out_file.with_suffix(".metrics.json"), metrics)
    write_json(
        out_file.with_suffix(".splits.json"),
        {
            "anchor_train_only": anchor_train_only,
            "train_episode_ids": sorted(set(tr["episode_id"].tolist())),
            "val_select_episode_ids": sorted(set(va_sel["episode_id"].tolist())),
            "val_calib_episode_ids": sorted(set(va_cal["episode_id"].tolist())),
            "val_eval_episode_ids": sorted(set(va_ev["episode_id"].tolist())),
        },
    )
    print(f"[{model_type}] Saved {out_file} | {json.dumps(metrics, indent=2)}", flush=True)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="训练路线 A / 路线 B 航段能力模型并对比离线校准指标")
    parser.add_argument("--model-type", choices=("coevo_ensemble", "coevo_cfm", "both"), default="both")
    parser.add_argument("--datasets", nargs="+", default=["Results/coevo_experiments/datasets/d0_legs_24k.npz"])
    parser.add_argument("--out-dir", type=Path, default=Path("Results/coevo_experiments/models/r0"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init-dir", type=Path, default=None)
    parser.add_argument("--round-idx", type=int, default=0)
    parser.add_argument("--anchor-cap", type=int, default=None)
    args = parser.parse_args(argv)

    types = ("coevo_ensemble", "coevo_cfm") if args.model_type == "both" else (args.model_type,)
    summary = {}
    for mt in types:
        ep = args.epochs if mt == "coevo_ensemble" else max(args.epochs, 40 if args.init_dir else 60)
        init_p = (project_path(args.init_dir) / f"{mt}.pt") if args.init_dir is not None else None
        summary[mt] = train_capability_model(
            mt,
            args.datasets,
            project_path(args.out_dir) / f"{mt}.pt",
            device=args.device,
            epochs=ep,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            init_from=init_p,
            round_idx=args.round_idx,
            anchor_cap=args.anchor_cap,
        )
    write_json(project_path(args.out_dir) / "offline_comparison.json", summary)


if __name__ == "__main__":
    main()
