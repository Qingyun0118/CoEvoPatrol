"""阶段 D 协同演化中的能力模型刷新脚本：采集新控制器航段、重训 5 成员集成并量化能力漂移。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from Decision.capability.collect import collect_dataset
from Decision.capability.features import COST_METRICS
from Decision.capability.model import CapabilityEnsemble
from Decision.capability.train import _roc_auc, train_capability_ensemble
from runtime import project_path, write_json


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if len(x) < 2:
        return None
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    sx, sy = float(np.std(rx)), float(np.std(ry))
    if sx < 1e-12 or sy < 1e-12:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _eval_model_on_cal(ensemble: CapabilityEnsemble, data: dict[str, np.ndarray], cal_idx: np.ndarray) -> dict:
    """在校准子集上评测能力模型预测精度，用于量化演化前后的能力漂移。"""
    pred = ensemble.predict(data["vec"][cal_idx], data["grid"][cal_idx], kappa=1.0)
    true_costs = data["costs"][cal_idx]
    true_mc = data["min_clear"][cal_idx]
    true_coll = data["collision"][cal_idx].astype(np.int64)
    true_reach = data["reached"][cal_idx].astype(np.int64)
    valid_reach = data["valid_reach"][cal_idx] == 1
    reached = true_reach == 1

    metrics = {}
    for j, name in enumerate(COST_METRICS):
        err = np.abs(pred["cost_mean"][reached, j] - true_costs[reached, j])
        metrics[name] = {
            "mae": float(np.mean(err)) if np.any(reached) else None,
            "medae": float(np.median(err)) if np.any(reached) else None,
            "spearman": _spearman(pred["cost_mean"][reached, j], true_costs[reached, j]) if np.any(reached) else None,
            "true_mean": float(np.mean(true_costs[reached, j])) if np.any(reached) else None,
            "pred_mean": float(np.mean(pred["cost_mean"][reached, j])) if np.any(reached) else None,
        }
    return {
        "n_cal": int(len(cal_idx)),
        "n_reached": int(np.sum(reached)),
        "reach_rate": float(np.mean(true_reach[valid_reach])) if np.any(valid_reach) else None,
        "collision_rate": float(np.mean(true_coll)),
        "p_coll_auc": _roc_auc(true_coll, pred["p_coll_upper"]),
        "p_reach_auc": _roc_auc(true_reach[valid_reach], pred["p_reach_mean"][valid_reach])
        if np.any(valid_reach)
        else None,
        "min_clear_mae": float(np.mean(np.abs(pred["min_clear_mean"] - true_mc))),
        "min_clear_spearman": _spearman(pred["min_clear_mean"], true_mc),
        "costs": metrics,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="刷新协同演化能力模型并生成能力漂移诊断报告")
    parser.add_argument("--controller", required=True, type=Path, help="当前演化的 TD3 控制器 best.pt")
    parser.add_argument("--prev-capability", required=True, type=Path, help="上一轮能力模型 capability_ensemble.pt")
    parser.add_argument("--output-dir", required=True, type=Path, help="本轮能力数据集与模型输出目录")
    parser.add_argument("--patrol-episodes", type=int, default=1200)
    parser.add_argument("--single-episodes", type=int, default=1500)
    parser.add_argument("--hard-single-episodes", type=int, default=1500)
    parser.add_argument("--patrol-start-seed", type=int, default=52000)
    parser.add_argument("--single-start-seed", type=int, default=75000)
    parser.add_argument("--workers", type=int, default=4, help="CPU 并行采集进程数（安全上限 4）")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--num-members", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-collect", action="store_true", help="复用已有 dataset/legs_dataset.npz")
    args = parser.parse_args(argv)

    # 严格遵守机器安全上限，避免多进程过载
    workers = min(max(1, int(args.workers)), 4)
    out_dir = project_path(args.output_dir)
    ds_dir = out_dir / "dataset"
    model_dir = out_dir / "model"

    if not args.skip_collect or not (ds_dir / "legs_dataset.npz").exists():
        print(f"[Refresh] 采集航段数据集：{args.controller} -> {ds_dir} (workers={workers})", flush=True)
        collect_dataset(
            pretrained=args.controller,
            output_dir=ds_dir,
            patrol_episodes=args.patrol_episodes,
            single_episodes=args.single_episodes,
            hard_single_episodes=args.hard_single_episodes,
            patrol_start_seed=args.patrol_start_seed,
            single_start_seed=args.single_start_seed,
            workers=workers,
        )

    print(f"[Refresh] 训练 5 成员新能力模型 -> {model_dir} (device={args.device})", flush=True)
    report = train_capability_ensemble(
        dataset_dir=ds_dir,
        output_dir=model_dir,
        num_members=args.num_members,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
    )

    # 量化能力漂移：在同一校准集上对比旧 C^(k-1) 与新 C^(k)
    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    raw = np.load(ds_dir / manifest["dataset_file"])
    data = {k: raw[k] for k in raw.files}
    cal_idx = np.flatnonzero(data["split"] == 2)

    prev_ens = CapabilityEnsemble.load(project_path(args.prev_capability), device=args.device)
    new_ens = CapabilityEnsemble.load(model_dir / "capability_ensemble.pt", device=args.device)
    prev_eval = _eval_model_on_cal(prev_ens, data, cal_idx)
    new_eval = _eval_model_on_cal(new_ens, data, cal_idx)

    drift = {
        "controller": str(project_path(args.controller)),
        "prev_capability": str(project_path(args.prev_capability)),
        "new_capability": str(model_dir / "capability_ensemble.pt"),
        "new_cost_means": list(new_ens.metadata.get("cost_means", [])),
        "prev_on_new_controller": prev_eval,
        "new_on_new_controller": new_eval,
    }
    write_json(out_dir / "drift_report.json", drift)
    print("\n=== 能力漂移诊断（校准集） ===", flush=True)
    for m in COST_METRICS:
        p_mae = prev_eval["costs"][m]["mae"]
        n_mae = new_eval["costs"][m]["mae"]
        p_sp = prev_eval["costs"][m]["spearman"]
        n_sp = new_eval["costs"][m]["spearman"]
        print(f"  {m:16s}: MAE {p_mae:8.2f} -> {n_mae:8.2f} | Spearman {p_sp:.3f} -> {n_sp:.3f}", flush=True)
    print(
        f"  min_clear       : MAE {prev_eval['min_clear_mae']:.2f} -> {new_eval['min_clear_mae']:.2f} "
        f"| Spearman {prev_eval['min_clear_spearman']:.3f} -> {new_eval['min_clear_spearman']:.3f}",
        flush=True,
    )
    print(f"  new_cost_means  : {drift['new_cost_means']}", flush=True)
    return report


if __name__ == "__main__":
    main()
