"""阶段 D 协同演化系统统一评估脚本（随机 100 + 结构化 30，支持 3D 偏好 ω 与既有 4 指标 J 对齐评测）。"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from Decision.capability.features import SAFETY_MARGIN_D0, compute_trajectory_safety
from Decision.capability.model import CapabilityEnsemble
from evaluator import evaluate_suite
from experiments.scoring import actual_cost, resolve_cost_reference
from runtime import json_value, load_checkpoint, project_path, write_json

DEFAULT_RANDOM_SUITE = "Results/shared_scenes/dynamic_v1/full/core/random_dynamic_8.json"
DEFAULT_STRUCTURED_SUITE = "Results/shared_scenes/dynamic_v1/full/structured/structured_dynamic_8.json"
DEFAULT_CALIBRATION = "Results/decision_calibration/pi_a_20_8.json"


def _load_cost_reference(calibration_path: str | Path) -> dict:
    cal = json.loads(project_path(calibration_path).read_text(encoding="utf-8"))
    return resolve_cost_reference({"weights": [0.25, 0.25, 0.25, 0.25], "scales": cal["scales"]})


def _augment_records(eval_dir: Path, records: list[dict], cost_ref: dict) -> dict:
    s_succ, mc_succ, j_succ = [], [], []
    boat_r = float(np.hypot(5.0, 2.5) / 2.0)
    for rec in records:
        rec["actual_cost"] = actual_cost(rec, cost_ref)
        traj_rel = rec.get("trajectory_file")
        if traj_rel:
            npz_path = eval_dir / traj_rel
            if npz_path.is_file():
                traj = np.load(npz_path)["trajectory"]
                s_h, mc, _ = compute_trajectory_safety(
                    traj[:, :2], rec["scene"], boat_r, dt=0.05, d0=SAFETY_MARGIN_D0
                )
                rec["safety_hinge10"] = float(s_h)
                rec["min_clear"] = float(mc)
        if rec["success"]:
            j_succ.append(float(rec["actual_cost"]))
            if "safety_hinge10" in rec:
                s_succ.append(float(rec["safety_hinge10"]))
            if "min_clear" in rec:
                mc_succ.append(float(rec["min_clear"]))
    return {
        "success_actual_cost_mean": float(np.mean(j_succ)) if j_succ else None,
        "success_safety_hinge10_mean": float(np.mean(s_succ)) if s_succ else None,
        "success_min_clear_mean": float(np.mean(mc_succ)) if mc_succ else None,
    }


def _summarize(eval_dir: Path, records: list[dict], summary: dict, cost_ref: dict) -> dict:
    extra = _augment_records(eval_dir, records, cost_ref)
    sec_per_dec = None
    if summary.get("decision"):
        sec_per_dec = summary["decision"].get("seconds_per_decision")
    return {
        "num_episodes": int(summary["num_episodes"]),
        "success_rate": float(summary["success_rate"]),
        "collision_rate": float(summary["collision_rate"]),
        "collision_free_success_rate": float(summary["collision_free_success_rate"]),
        "num_visited_mean": float(summary["num_visited_mean"]),
        "success_path_length_mean": summary["success_path_length_mean"],
        "success_elapsed_time_mean": summary["success_elapsed_time_mean"],
        "success_energy_proxy_mean": summary["success_energy_proxy_mean"],
        "success_path_smoothness_mean": summary["success_path_smoothness_mean"],
        "success_actual_cost_mean": extra["success_actual_cost_mean"],
        "success_safety_hinge10_mean": extra["success_safety_hinge10_mean"],
        "success_min_clear_mean": extra["success_min_clear_mean"],
        "seconds_per_decision": sec_per_dec,
    }


def _eval_worker(job: tuple) -> tuple[str, str, dict, list[dict]]:
    suite_name, preset_name, ckpt_path, suite_path, eval_dir_str, decision_cfg, cost_ref, device, resume = job
    torch.set_num_threads(1)
    eval_dir = Path(eval_dir_str)
    if resume and (eval_dir / "summary.json").is_file() and (eval_dir / "episodes.json").is_file():
        summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
        records = json.loads((eval_dir / "episodes.json").read_text(encoding="utf-8"))
        return suite_name, preset_name, _summarize(eval_dir, records, summary, cost_ref), records

    suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    agent, encoder, _ = load_checkpoint(ckpt_path, device=device)
    summary, records = evaluate_suite(
        agent,
        encoder,
        suite,
        output_dir=eval_dir,
        save_trajectories=True,
        decision_config=decision_cfg,
        cost_reference=cost_ref,
    )
    return suite_name, preset_name, _summarize(eval_dir, records, summary, cost_ref), records


def _build_presets(cap_model_path: Path, cost_ref: dict, device: str) -> dict[str, dict]:
    ens = CapabilityEnsemble.load(cap_model_path, device="cpu")
    cost_means = list(ens.metadata.get("cost_means", [148.31, 74.58, 81320.18, 9.08, 312.97]))
    base = {
        "strategy": "capability_tour",
        "version": 1,
        "model_path": str(cap_model_path),
        "device": device,
        "grid_resolution": 2.0,
        "safety_margin": 1.0,
        "max_exact_waypoints": 8,
        "kappa": 1.0,
        "cost_kappa": 0.25,
        "collision_threshold": 0.15,
        "reach_threshold": 0.45,
        "min_clear_threshold": -0.5,
        "reach_penalty_weight": 2.0,
        "collision_penalty_weight": 1.0,
        "score_scales": cost_means,
    }
    j_scales = list(cost_ref["scales"]) + [float(cost_means[4])]
    return {
        "cap_bal3d": {**base, "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]},
        "cap_eff_only": {**base, "omega": [1.0, 0.0, 0.0]},
        "cap_safe_focus": {**base, "omega": [0.1, 0.0, 0.9]},
        "cap_j_aligned": {
            **base,
            "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            "metric_weights": [0.25, 0.25, 0.25, 0.25, 0.0],
            "score_scales": j_scales,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="阶段 D 演化系统统一评估（随机 100 + 结构化 30）")
    parser.add_argument("--controller", required=True, type=Path, help="演化后的 TD3 控制器 best.pt")
    parser.add_argument("--capability-model", required=True, type=Path, help="配套的能力模型 capability_ensemble.pt")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, default=Path(DEFAULT_CALIBRATION))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2, help="并行评估进程数（CUDA 建议 <=2，CPU <=4）")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--presets", nargs="*", default=None)
    args = parser.parse_args(argv)

    ckpt_path = str(project_path(args.controller).resolve())
    cap_path = project_path(args.capability_model).resolve()
    out_dir = project_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cost_ref = _load_cost_reference(args.calibration)

    all_presets = _build_presets(cap_path, cost_ref, args.device)
    if args.presets:
        all_presets = {k: all_presets[k] for k in args.presets}

    suites = {
        "random": str(project_path(DEFAULT_RANDOM_SUITE).resolve()),
        "structured": str(project_path(DEFAULT_STRUCTURED_SUITE).resolve()),
    }

    max_w = 2 if str(args.device).startswith("cuda") else 4
    workers = min(max(1, int(args.workers)), max_w)
    jobs = []
    for sname, spath in suites.items():
        for pname, dcfg in all_presets.items():
            edir = out_dir / "evaluations" / sname / pname
            jobs.append((sname, pname, ckpt_path, spath, str(edir), dcfg, cost_ref, args.device, bool(args.resume)))

    results: dict[str, dict[str, dict]] = {"random": {}, "structured": {}}
    if workers == 1:
        for job in jobs:
            sn, pn, summ, _ = _eval_worker(job)
            results[sn][pn] = summ
            print(
                f"[{sn:10s}] {pn:14s} | S={summ['success_rate']*100:5.1f}% C={summ['collision_rate']*100:4.1f}% "
                f"CF={summ['collision_free_success_rate']*100:5.1f}% | PL={summ['success_path_length_mean']} "
                f"EC={summ['success_energy_proxy_mean']} Sm={summ['success_path_smoothness_mean']} "
                f"J={summ['success_actual_cost_mean']}",
                flush=True,
            )
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for sn, pn, summ, _ in ex.map(_eval_worker, jobs):
                results[sn][pn] = summ
                print(
                    f"[{sn:10s}] {pn:14s} | S={summ['success_rate']*100:5.1f}% C={summ['collision_rate']*100:4.1f}% "
                    f"CF={summ['collision_free_success_rate']*100:5.1f}% | PL={summ['success_path_length_mean']} "
                    f"EC={summ['success_energy_proxy_mean']} Sm={summ['success_path_smoothness_mean']} "
                    f"J={summ['success_actual_cost_mean']}",
                    flush=True,
                )

    report = {
        "controller": ckpt_path,
        "capability_model": str(cap_path),
        "cost_reference": cost_ref,
        "suites": results,
    }
    write_json(out_dir / "stage_d_report.json", json_value(report))
    print(f"评估完成，已保存：{out_dir / 'stage_d_report.json'}", flush=True)
    return report


if __name__ == "__main__":
    main()
