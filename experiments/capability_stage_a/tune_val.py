"""严格在独立 10 场景验证集（seeds 10000–10009）上调优阶段 A 的剪枝阈值与评分权重。

严禁接触 test_seeds (20000–20099) 或结构化 30 场景 (40000–40029)。
同时对比标定启发式 cost_tour，检验：
1. 训练集均值尺度 score_scales 修复右偏指标（S_hinge10 / S_smooth）主导 ω 的问题；
2. 放宽过严硬剪枝后，效率、无碰撞成功率与多偏好前沿宽度的综合表现。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from Decision.capability.features import SAFETY_MARGIN_D0, compute_leg_safety
from evaluator import evaluate_suite
from runtime import json_value, load_checkpoint, project_path, write_json

DEFAULT_VAL_SUITE = "Results/shared_scenes/decision_pipeline/patrol8_20_8/validation.json"
DEFAULT_CALIBRATION = "Results/decision_calibration/pi_a_20_8.json"
# 从训练集（split==0, reached==1）计算并冻结的 5 维均值尺度 [PL, PT, EC, S_smooth, S_hinge10]
FROZEN_TRAIN_MEANS = [148.31, 74.58, 81320.18, 9.08, 312.97]

CANDIDATE_REGIMES = {
    "v1_strict_median": {
        "collision_threshold": 0.05,
        "reach_threshold": 0.50,
        "min_clear_threshold": 0.5,
        "reach_penalty_weight": 2.0,
        "collision_penalty_weight": 1.0,
        "score_scales": None,
    },
    "mean_relaxed_A": {
        "collision_threshold": 0.12,
        "reach_threshold": 0.45,
        "min_clear_threshold": 0.0,
        "reach_penalty_weight": 1.0,
        "collision_penalty_weight": 0.5,
        "score_scales": FROZEN_TRAIN_MEANS,
    },
    "mean_relaxed_B": {
        "collision_threshold": 0.12,
        "reach_threshold": 0.40,
        "min_clear_threshold": -0.5,
        "reach_penalty_weight": 0.5,
        "collision_penalty_weight": 0.5,
        "score_scales": FROZEN_TRAIN_MEANS,
    },
    "mean_relaxed_C": {
        "collision_threshold": 0.15,
        "reach_threshold": 0.35,
        "min_clear_threshold": -0.5,
        "reach_penalty_weight": 0.4,
        "collision_penalty_weight": 0.4,
        "score_scales": FROZEN_TRAIN_MEANS,
    },
    "mean_soft_only": {
        "collision_threshold": 0.25,
        "reach_threshold": 0.25,
        "min_clear_threshold": -1.0,
        "reach_penalty_weight": 0.5,
        "collision_penalty_weight": 0.5,
        "score_scales": FROZEN_TRAIN_MEANS,
    },
    "mean_tight_coll": {
        "collision_threshold": 0.09,
        "reach_threshold": 0.40,
        "min_clear_threshold": 0.0,
        "reach_penalty_weight": 0.5,
        "collision_penalty_weight": 0.5,
        "score_scales": FROZEN_TRAIN_MEANS,
    },
}

VAL_OMEGAS = {
    "balanced3d": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    "eff_only": [1.0, 0.0, 0.0],
    "safe_focus": [0.1, 0.0, 0.9],
}


def _eval_one(job: dict) -> tuple[str, str, dict]:
    torch.set_num_threads(1)
    agent, encoder, _ = load_checkpoint(job["pretrained"], device="cpu")
    suite = json.loads(Path(job["suite_path"]).read_text(encoding="utf-8"))
    run_dir = Path(job["run_dir"])
    summary, records = evaluate_suite(
        agent,
        encoder,
        suite,
        output_dir=run_dir,
        save_trajectories=True,
        decision_config=job["decision_cfg"],
    )
    boat_r = float(np.hypot(5.0, 2.5) / 2.0)
    s_succ, mc_succ = [], []
    for rec in records:
        npz = run_dir / rec["trajectory_file"]
        traj = np.load(npz)["trajectory"]
        sh, mc, _ = compute_leg_safety(traj[:, :2], rec["scene"]["obstacles"], boat_r, dt=0.05, d0=SAFETY_MARGIN_D0)
        if rec["success"]:
            s_succ.append(float(sh))
            mc_succ.append(float(mc))
    dec = summary.get("decision") or {}
    row = {
        "success_rate": float(summary["success_rate"]),
        "collision_rate": float(summary["collision_rate"]),
        "collision_free_success_rate": float(summary["collision_free_success_rate"]),
        "num_visited_mean": float(summary["num_visited_mean"]),
        "success_pl": summary["success_path_length_mean"],
        "success_ec": summary["success_energy_proxy_mean"],
        "success_s_sm": summary["success_path_smoothness_mean"],
        "success_s_h10": float(np.mean(s_succ)) if s_succ else None,
        "success_min_clear": float(np.mean(mc_succ)) if mc_succ else None,
        "infeasible_candidates": dec.get("infeasible_candidates"),
        "fallback_count": dec.get("fallback_count"),
        "seconds_per_decision": dec.get("seconds_per_decision"),
    }
    return job["regime"], job["omega_name"], row


def main(argv=None):
    parser = argparse.ArgumentParser(description="在 Patrol8 10 场景验证集上调优剪枝与评分权重")
    parser.add_argument("--pretrained", required=True, type=Path)
    parser.add_argument("--capability-model", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--val-suite", type=Path, default=Path(DEFAULT_VAL_SUITE))
    parser.add_argument("--calibration", type=Path, default=Path(DEFAULT_CALIBRATION))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args(argv)

    pretrained = str(project_path(args.pretrained).resolve())
    cap_model = str(project_path(args.capability_model).resolve())
    suite_path = str(project_path(args.val_suite).resolve())
    out_dir = project_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[dict] = []
    # 加入启发式基线 cost_tour 作为验证集参照
    cal_data = json.loads(project_path(args.calibration).read_text(encoding="utf-8"))
    jobs.append(
        {
            "regime": "baseline_cost_tour",
            "omega_name": "default",
            "pretrained": pretrained,
            "suite_path": suite_path,
            "run_dir": str(out_dir / "baseline_cost_tour"),
            "decision_cfg": {
                "strategy": "cost_tour",
                "version": 1,
                "weights": [0.25, 0.25, 0.25, 0.25],
                "calibration": cal_data,
            },
        }
    )

    for regime_name, rcfg in CANDIDATE_REGIMES.items():
        for om_name, om_vec in VAL_OMEGAS.items():
            dcfg = {
                "strategy": "capability_tour",
                "version": 1,
                "model_path": cap_model,
                "device": "cpu",
                "omega": om_vec,
                **rcfg,
            }
            jobs.append(
                {
                    "regime": regime_name,
                    "omega_name": om_name,
                    "pretrained": pretrained,
                    "suite_path": suite_path,
                    "run_dir": str(out_dir / f"{regime_name}__{om_name}"),
                    "decision_cfg": dcfg,
                }
            )

    ctx = multiprocessing.get_context("spawn")
    results: dict[str, dict[str, dict]] = {}
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(jobs)), mp_context=ctx) as pool:
        for reg, om, row in pool.map(_eval_one, jobs):
            results.setdefault(reg, {})[om] = row

    write_json(out_dir / "val_tuning_report.json", json_value(results))
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
