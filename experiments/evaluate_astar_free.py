"""路线 1：彻底去 A* 的纯神经二阶能力模型与图注意力指针系统评测脚本（5 套件全规模对比）。"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path

import torch

from Decision.capability.model import CapabilityEnsemble
from experiments.capability_stage_c.evaluate_stage_c import _ensure_large_scale_suites
from experiments.compare_external_sota import (
    DEFAULT_CALIBRATION,
    DEFAULT_RANDOM8_SUITE,
    DEFAULT_STRUCT8_SUITE,
    _eval_worker,
    _load_cost_reference,
    _render_markdown_tables,
)
from runtime import project_path, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="评测纯神经去 A* 版本（5 套件全规模）")
    parser.add_argument(
        "--controller",
        type=Path,
        default=Path(
            "Results/capability_stage_d/inloop_coevo/TD3/pi1_capability_tour_coevo/"
            "20261120_205326_154767/closed/seed_0/generations/gen_09/controller.pt"
        ),
    )
    parser.add_argument(
        "--capability-model",
        type=Path,
        default=Path("Results/capability_astar_free/capability_model/capability_ensemble.pt"),
    )
    parser.add_argument(
        "--pointer-model",
        type=Path,
        default=Path("Results/capability_astar_free/pointer/model/pointer_policy.pt"),
    )
    parser.add_argument("--calibration", type=Path, default=Path(DEFAULT_CALIBRATION))
    parser.add_argument("--output-dir", type=Path, default=Path("Results/capability_astar_free/eval"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    ctrl_path = str(project_path(args.controller).resolve())
    cap_path = project_path(args.capability_model).resolve()
    ptr_path = project_path(args.pointer_model).resolve()
    out_dir = project_path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cost_ref = _load_cost_reference(args.calibration)

    ens = CapabilityEnsemble.load(cap_path, device="cpu")
    assert ens.metadata.get("use_astar") is False, "期望加载 use_astar=False 的纯神经能力模型"
    cost_means = list(
        ens.metadata.get(
            "planning_score_scales",
            ens.metadata.get("cost_means", [104.0, 35.0, 61000.0, 1.1, 225.0]),
        )
    )
    j_scales = list(cost_ref["scales"]) + [float(cost_means[4])]

    # 若控制器检查点内嵌显式碰撞阈值则自动对齐，否则沿用 0.15
    ctrl_meta = torch.load(ctrl_path, map_location="cpu", weights_only=True).get("metadata", {})
    ctrl_dec = ctrl_meta.get("decision") or {}
    coll_th = ctrl_dec.get("collision_threshold", 0.15)
    reach_th = ctrl_dec.get("reach_threshold", 0.45)
    mc_th = ctrl_dec.get("min_clear_threshold", -0.5)

    ptr_base = {
        "strategy": "pointer_tour",
        "version": 1,
        "model_path": str(cap_path),
        "pointer_model_path": str(ptr_path),
        "device": args.device,
        "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        "grid_resolution": 2.0,
        "safety_margin": 1.0,
        "max_waypoints": 25,
        "exact_dp_threshold": 6,
        "beam_width": 12,
        "top_first_k": 4,
        "branch_k": 5,
        "suffix_dp_threshold": 5,
        "kappa": 1.0,
        "cost_kappa": 0.25,
        "collision_threshold": coll_th,
        "reach_threshold": reach_th,
        "min_clear_threshold": mc_th,
        "reach_penalty_weight": 2.0,
        "collision_penalty_weight": 1.0,
        "score_scales": cost_means,
        "metric_weights": None,
    }
    cap_base = {
        "strategy": "capability_tour",
        "version": 1,
        "model_path": str(cap_path),
        "device": args.device,
        "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        "grid_resolution": 2.0,
        "safety_margin": 1.0,
        "max_exact_waypoints": 8,
        "kappa": 1.0,
        "cost_kappa": 0.25,
        "collision_threshold": coll_th,
        "reach_threshold": reach_th,
        "min_clear_threshold": mc_th,
        "reach_penalty_weight": 2.0,
        "collision_penalty_weight": 1.0,
        "score_scales": cost_means,
        "metric_weights": None,
    }

    methods = {
        "Ours-NoA*-Greedy(bal3d)": {**ptr_base, "strategy": "pointer_greedy"},
        "Ours-NoA*-Exact(bal3d)": {**cap_base},
        "Ours-NoA*-Exact(j_aligned)": {
            **cap_base,
            "metric_weights": [0.25, 0.25, 0.25, 0.25, 0.0],
            "score_scales": j_scales,
        },
        "Ours-NoA*(bal3d)": {**ptr_base},
        "Ours-NoA*(j_aligned)": {
            **ptr_base,
            "metric_weights": [0.25, 0.25, 0.25, 0.25, 0.0],
            "score_scales": j_scales,
        },
    }

    main_order = [
        "Ours-NoA*-Greedy(bal3d)",
        "Ours-NoA*-Exact(bal3d)",
        "Ours-NoA*-Exact(j_aligned)",
        "Ours-NoA*(bal3d)",
        "Ours-NoA*(j_aligned)",
    ]
    scale_order = [
        "Ours-NoA*-Greedy(bal3d)",
        "Ours-NoA*(bal3d)",
        "Ours-NoA*(j_aligned)",
    ]

    scale_paths = _ensure_large_scale_suites()
    suite_specs = [
        ("structured_8", str(project_path(DEFAULT_STRUCT8_SUITE).resolve()), main_order),
        ("random_8", str(project_path(DEFAULT_RANDOM8_SUITE).resolve()), main_order),
        ("scale_10", scale_paths["scale_10"], scale_order),
        ("scale_12", scale_paths["scale_12"], scale_order),
        ("scale_15", scale_paths["scale_15"], scale_order),
    ]

    jobs = []
    results: dict[str, dict[str, dict]] = {}
    for sname, spath, m_list in suite_specs:
        results[sname] = {}
        for m_name in m_list:
            edir = out_dir / "evaluations" / sname / m_name
            jobs.append(
                (sname, m_name, ctrl_path, spath, str(edir), copy.deepcopy(methods[m_name]), cost_ref, args.device, bool(args.resume))
            )

    workers = min(max(1, int(args.workers)), 2 if str(args.device).startswith("cuda") else 4)
    if workers == 1:
        for job in jobs:
            sn, mn, summ = _eval_worker(job)
            results[sn][mn] = summ
            print(
                f"[{sn:12s}] {mn:26s} | SR={summ['success_rate']*100:5.1f}% CF={summ['collision_free_success_rate']*100:5.1f}% "
                f"PL={summ['success_path_length_mean'] or 0:6.1f} PT={summ['success_elapsed_time_mean'] or 0:5.1f} "
                f"J={summ['success_actual_cost_mean'] or 0:.3f} IT={(summ['seconds_per_decision'] or 0)*1000:6.2f}ms",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for sn, mn, summ in ex.map(_eval_worker, jobs):
                results[sn][mn] = summ
                print(
                    f"[{sn:12s}] {mn:26s} | SR={summ['success_rate']*100:5.1f}% CF={summ['collision_free_success_rate']*100:5.1f}% "
                    f"PL={summ['success_path_length_mean'] or 0:6.1f} PT={summ['success_elapsed_time_mean'] or 0:5.1f} "
                    f"J={summ['success_actual_cost_mean'] or 0:.3f} IT={(summ['seconds_per_decision'] or 0)*1000:6.2f}ms",
                    flush=True,
                )

    ordered = {sn: {m: results[sn][m] for m in ml if m in results[sn]} for sn, _, ml in suite_specs}
    report = {
        "use_astar": False,
        "controller": ctrl_path,
        "capability_model": str(cap_path),
        "pointer_model": str(ptr_path),
        "suites": ordered,
    }
    write_json(out_dir / "astar_free_report.json", report)
    (out_dir / "astar_free_tables.md").write_text(_render_markdown_tables(ordered), encoding="utf-8")
    print(f"\n纯神经去 A* 对比报告已保存至：{out_dir / 'astar_free_tables.md'}", flush=True)
    return report


if __name__ == "__main__":
    main()
