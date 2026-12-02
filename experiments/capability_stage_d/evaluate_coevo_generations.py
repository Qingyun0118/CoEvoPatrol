"""阶段 D 细粒度在线周期三元协同进化代际演进与跨代错配（Cross-Generation Mismatch）评测脚本。

评测维度：
1. 代际演进曲线（Generational Progression）：对比 Gen-0、中间代、最终最佳代 (π_a^(g), C_ψ^(g), π_H^(g))；
2. 跨代交叉配对矩阵（Cross-Generation Pairing Matrix）：
   - Matched Gen-0: (π_a^(init), C_ψ^(0), π_H^(0))
   - Mismatched (New Body + Old Brain): (π_a^*, C_ψ^(0), π_H^(0)) — 验证高层未同步演化时的能力失配退化
   - Mismatched (Old Body + New Brain): (π_a^(init), C_ψ^*, π_H^*) — 验证底层未协同演化时的动力学执行瓶颈
   - Matched Co-Evolved Final: (π_a^*, C_ψ^*, π_H^*) — 完整三元协同进化系统（含 j_aligned 与 bal3d 双预设）。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path

import numpy as np
import torch

from Decision.capability.features import SAFETY_MARGIN_D0, compute_trajectory_safety
from Decision.capability.model import CapabilityEnsemble
from evaluator import evaluate_suite
from experiments.eval_fingerprint import (
    invalidate_eval_fingerprint,
    can_resume_eval,
    compute_eval_fingerprint,
    write_eval_fingerprint,
)
from experiments.scoring import actual_cost, resolve_cost_reference
from runtime import load_checkpoint, project_path, write_json

DEFAULT_RANDOM_SUITE = "Results/shared_scenes/dynamic_v1/full/core/random_dynamic_8.json"
DEFAULT_STRUCTURED_SUITE = "Results/shared_scenes/dynamic_v1/full/structured/structured_dynamic_8.json"
DEFAULT_CALIBRATION = "Results/decision_calibration/pi_a_20_8.json"


def _load_cost_reference(calibration_path: str | Path) -> dict:
    cal = json.loads(project_path(calibration_path).read_text(encoding="utf-8"))
    return resolve_cost_reference({"weights": [0.25, 0.25, 0.25, 0.25], "scales": cal["scales"]})


def _summarize(eval_dir: Path, records: list[dict], summary: dict, cost_ref: dict) -> dict:
    s_succ, mc_succ, j_succ = [], [], []
    default_boat_r = float(np.hypot(5.0, 2.5) / 2.0)
    for rec in records:
        rec["actual_cost"] = actual_cost(rec, cost_ref)
        traj_rel = rec.get("trajectory_file")
        if traj_rel:
            npz_path = eval_dir / traj_rel
            if npz_path.is_file():
                traj = np.load(npz_path)["trajectory"]
                boat_r = float(rec.get("scene", {}).get("boat_radius", default_boat_r))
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
    sec_per_dec = summary.get("decision", {}).get("seconds_per_decision") if summary.get("decision") else None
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
        "success_actual_cost_mean": float(np.mean(j_succ)) if j_succ else None,
        "success_safety_hinge10_mean": float(np.mean(s_succ)) if s_succ else None,
        "success_min_clear_mean": float(np.mean(mc_succ)) if mc_succ else None,
        "seconds_per_decision": sec_per_dec,
    }


def _eval_worker(job: tuple) -> tuple[str, str, dict]:
    suite_name, preset_name, ckpt_path, suite_path, eval_dir_str, decision_cfg, cost_ref, device, resume = job
    torch.set_num_threads(1)
    eval_dir = Path(eval_dir_str)
    fp = compute_eval_fingerprint(ckpt_path, suite_path, decision_cfg, cost_ref)
    if resume and can_resume_eval(eval_dir, fp):
        summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
        records = json.loads((eval_dir / "episodes.json").read_text(encoding="utf-8"))
        return suite_name, preset_name, _summarize(eval_dir, records, summary, cost_ref)

    suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    agent, encoder, _ = load_checkpoint(ckpt_path, device=device)
    invalidate_eval_fingerprint(eval_dir)
    summary, records = evaluate_suite(
        agent,
        encoder,
        suite,
        output_dir=eval_dir,
        save_trajectories=True,
        decision_config=decision_cfg,
        cost_reference=cost_ref,
    )
    write_eval_fingerprint(eval_dir, fp)
    return suite_name, preset_name, _summarize(eval_dir, records, summary, cost_ref)


def _make_pointer_decision(
    cap_path: Path,
    ptr_path: Path,
    cost_ref: dict,
    device: str,
    *,
    j_aligned: bool = False,
    fixed_score_scales: list[float] | None = None,
    collision_threshold: float | None = 0.15,
    reach_threshold: float | None = 0.45,
    min_clear_threshold: float | None = -0.5,
) -> dict:
    ens = CapabilityEnsemble.load(cap_path, device="cpu")
    cost_means = list(
        fixed_score_scales
        if fixed_score_scales is not None
        else ens.metadata.get(
            "planning_score_scales",
            ens.metadata.get("cost_means", [105.0, 36.0, 62000.0, 1.1, 220.0]),
        )
    )
    base = {
        "strategy": "pointer_tour",
        "version": 1,
        "model_path": str(cap_path.resolve()),
        "pointer_model_path": str(ptr_path.resolve()),
        "device": device,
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
        "collision_threshold": collision_threshold,
        "reach_threshold": reach_threshold,
        "min_clear_threshold": min_clear_threshold,
        "reach_penalty_weight": 2.0,
        "collision_penalty_weight": 1.0,
        "score_scales": cost_means,
        "metric_weights": None,
    }
    if j_aligned:
        base["metric_weights"] = [0.25, 0.25, 0.25, 0.25, 0.0]
        base["score_scales"] = list(cost_ref["scales"]) + [float(cost_means[4])]
    return base


def main(argv=None):
    parser = argparse.ArgumentParser(description="评测细粒度在线三元协同进化代际演进与跨代错配消融")
    parser.add_argument("--run-dir", required=True, type=Path, help="inloop_coevo 运行目录 (seed_0)")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, default=Path(DEFAULT_CALIBRATION))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    run_dir = project_path(args.run_dir).resolve()
    out_dir = project_path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cost_ref = _load_cost_reference(args.calibration)

    # 读取该运行冻结的规划评分尺度与安全阈值，保证所有代际与错配行在完全相同的评分与风险口径下对比
    run_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").is_file() else {}
    run_dec = run_cfg.get("decision") or {}
    fixed_scales = run_dec.get("score_scales")
    coll_th = run_dec.get("collision_threshold", 0.15)
    reach_th = run_dec.get("reach_threshold", 0.45)
    mc_th = run_dec.get("min_clear_threshold", -0.5)
    dec_kw = {
        "fixed_score_scales": fixed_scales,
        "collision_threshold": coll_th,
        "reach_threshold": reach_th,
        "min_clear_threshold": mc_th,
    }

    gen0_dir = run_dir / "generations" / "gen_00"
    gen_dirs = sorted((run_dir / "generations").glob("gen_*"))
    final_gen_dir = gen_dirs[-1] if gen_dirs else gen0_dir
    final_ctrl = final_gen_dir / "controller.pt"
    final_cap = final_gen_dir / "capability_ensemble.pt"
    final_ptr = final_gen_dir / "pointer_policy.pt"
    final_gen_tag = final_gen_dir.name  # e.g. "gen_10"

    # 1. 构建跨代交叉配对消融矩阵（Gen-00 vs 最终代）+ 明确单列验证最佳模型 best.pt
    pairings: dict[str, tuple[Path, dict]] = {
        "gen00_matched_bal3d": (
            gen0_dir / "controller.pt",
            _make_pointer_decision(
                gen0_dir / "capability_ensemble.pt", gen0_dir / "pointer_policy.pt", cost_ref, args.device, **dec_kw
            ),
        ),
        "mismatch_new_ctrl_old_brain": (
            final_ctrl,
            _make_pointer_decision(
                gen0_dir / "capability_ensemble.pt", gen0_dir / "pointer_policy.pt", cost_ref, args.device, **dec_kw
            ),
        ),
        "mismatch_old_ctrl_new_brain": (
            gen0_dir / "controller.pt",
            _make_pointer_decision(final_cap, final_ptr, cost_ref, args.device, **dec_kw),
        ),
        f"coevo_final_{final_gen_tag}_bal3d": (
            final_ctrl,
            _make_pointer_decision(final_cap, final_ptr, cost_ref, args.device, j_aligned=False, **dec_kw),
        ),
        f"coevo_final_{final_gen_tag}_j_aligned": (
            final_ctrl,
            _make_pointer_decision(final_cap, final_ptr, cost_ref, args.device, j_aligned=True, **dec_kw),
        ),
    }

    best_ctrl = run_dir / "models" / "best.pt"
    best_cap = run_dir / "models" / "capability_best.pt"
    best_ptr = run_dir / "models" / "pointer_best.pt"
    best_meta_info = None
    if best_ctrl.is_file() and best_cap.is_file() and best_ptr.is_file():
        b_meta = torch.load(best_ctrl, map_location="cpu", weights_only=True).get("metadata", {})
        best_meta_info = {
            "global_step": b_meta.get("global_step"),
            "coevolution_generation": b_meta.get("coevolution_generation"),
        }
        pairings["best_val_bal3d"] = (
            best_ctrl,
            _make_pointer_decision(best_cap, best_ptr, cost_ref, args.device, j_aligned=False, **dec_kw),
        )
        pairings["best_val_j_aligned"] = (
            best_ctrl,
            _make_pointer_decision(best_cap, best_ptr, cost_ref, args.device, j_aligned=True, **dec_kw),
        )

    # 2. 加入中间演化代快照（Gen-03, Gen-06, Gen-07, Gen-08, Gen-09）
    for g_idx in (3, 6, 7, 8, 9):
        g_dir = run_dir / "generations" / f"gen_{g_idx:02d}"
        if (g_dir / "controller.pt").is_file() and g_dir != final_gen_dir:
            pairings[f"gen{g_idx:02d}_matched_bal3d"] = (
                g_dir / "controller.pt",
                _make_pointer_decision(
                    g_dir / "capability_ensemble.pt", g_dir / "pointer_policy.pt", cost_ref, args.device, **dec_kw
                ),
            )

    suites = {
        "structured": str(project_path(DEFAULT_STRUCTURED_SUITE).resolve()),
        "random": str(project_path(DEFAULT_RANDOM_SUITE).resolve()),
    }
    max_w = 2 if str(args.device).startswith("cuda") else 4
    workers = min(max(1, int(args.workers)), max_w)

    jobs = []
    for sname, spath in suites.items():
        for pname, (ctrl_p, dcfg) in pairings.items():
            edir = out_dir / "evaluations" / sname / pname
            jobs.append((sname, pname, str(ctrl_p), spath, str(edir), copy.deepcopy(dcfg), cost_ref, args.device, bool(args.resume)))

    results: dict[str, dict[str, dict]] = {"structured": {}, "random": {}}
    if workers == 1:
        for job in jobs:
            sn, pn, summ = _eval_worker(job)
            results[sn][pn] = summ
            print(
                f"[{sn:10s}] {pn:28s} | SR={summ['success_rate']*100:5.1f}% CR={summ['collision_rate']*100:4.1f}% "
                f"CF={summ['collision_free_success_rate']*100:5.1f}% | PL={summ['success_path_length_mean']:.1f} "
                f"PT={summ['success_elapsed_time_mean']:.1f} J={summ['success_actual_cost_mean']:.3f}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for sn, pn, summ in ex.map(_eval_worker, jobs):
                results[sn][pn] = summ
                print(
                    f"[{sn:10s}] {pn:28s} | SR={summ['success_rate']*100:5.1f}% CR={summ['collision_rate']*100:4.1f}% "
                    f"CF={summ['collision_free_success_rate']*100:5.1f}% | PL={summ['success_path_length_mean']:.1f} "
                    f"PT={summ['success_elapsed_time_mean']:.1f} J={summ['success_actual_cost_mean']:.3f}",
                    flush=True,
                )

    report = {
        "run_dir": str(run_dir),
        "final_generation_dir": final_gen_tag,
        "best_val_checkpoint": best_meta_info,
        "fixed_planning_score_scales": fixed_scales,
        "collision_threshold": coll_th,
        "suites": results,
    }
    write_json(out_dir / "inloop_coevo_report.json", report)
    return report


if __name__ == "__main__":
    main()
