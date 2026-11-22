"""阶段 C 大规模巡航点（N=8, 10, 12, 15）统一评估脚本。

评估内容：
1. 在 N=8（随机 100 + 结构化 30）上对比阶段 C 纯指针直推 (pointer_greedy)、纯指针引导束搜索
   (exact_dp_threshold=0) 及混合规划 (pointer_tour) 与阶段 D 精确二阶 DP (capability_tour)；
2. 在 N in {10, 12, 15}（精确 DP 指数爆炸无法运行的规模扩展区，各 50 个固定场景）上，
   对比同一演化控制器 π_a^(2) 搭配：
   - nearest（最近邻基线）
   - cost_greedy（启发式代价贪心基线）
   - cap_greedy_bal3d（能力模型 C^(2) 一阶贪心消融）
   - ptr_greedy_bal3d（阶段 C 纯指针网络 π_H 单步直推）
   - ptr_tour_bal3d / ptr_tour_safe / ptr_tour_j_aligned（阶段 C 指针引导二阶混合规划多偏好）。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from Decision.capability.features import SAFETY_MARGIN_D0, compute_leg_safety
from Decision.capability.model import CapabilityEnsemble
from evaluator import evaluate_suite
from experiments.eval_fingerprint import (
    invalidate_eval_fingerprint,
    can_resume_eval,
    compute_eval_fingerprint,
    write_eval_fingerprint,
)
from experiments.scenes import load_or_create_suite
from experiments.scoring import actual_cost, resolve_cost_reference
from runtime import json_value, load_checkpoint, project_path, write_json

DEFAULT_CONTROLLER = (
    "Results/capability_stage_d/round2_coevo/TD3/pi1_capability_tour_coevo/"
    "20261120_002031_495639/closed/seed_0/models/best.pt"
)
DEFAULT_CAPABILITY_MODEL = "Results/capability_stage_d/capability_r2/model/capability_ensemble.pt"
DEFAULT_POINTER_MODEL = "Results/capability_stage_c/model/pointer_policy.pt"
DEFAULT_CALIBRATION = "Results/decision_calibration/pi_a_20_8.json"
DEFAULT_STAGE_D_REPORT = "Results/capability_stage_d/eval_coevo_r2/stage_d_report.json"

DEFAULT_RANDOM8_SUITE = "Results/shared_scenes/decision_pipeline/patrol8_20_8/test.json"
DEFAULT_STRUCT8_SUITE = "experiments/decision_pipeline/scenarios/test.json"
LARGE_SCALE_SUITE_ROOT = "Results/shared_scenes/stage_c_large_scale"

SCALE_SPECS = {
    "scale_10": {"num_waypoints": 10, "max_steps": 2400, "seeds": list(range(60000, 60030))},
    "scale_12": {"num_waypoints": 12, "max_steps": 2800, "seeds": list(range(61000, 61030))},
    "scale_15": {"num_waypoints": 15, "max_steps": 3200, "seeds": list(range(62000, 62030))},
}


def _load_cost_reference(calibration_path: str | Path) -> tuple[dict, dict]:
    cal = json.loads(project_path(calibration_path).read_text(encoding="utf-8"))
    ref = resolve_cost_reference({"weights": [0.25, 0.25, 0.25, 0.25], "scales": cal["scales"]})
    return ref, cal


def _ensure_large_scale_suites() -> dict[str, str]:
    """加载或生成 N=10, 12, 15 的共享固定测试场景套件。"""
    base_env = {
        "num_waypoints": 10,
        "num_obstacles": 20,
        "num_vortices": 8,
        "waypoints": None,
        "obstacles": None,
        "vortices": None,
        "map_size": [200.0, 200.0],
        "start": [5.0, 5.0],
        "goal": None,
        "closed_loop": True,
        "target_selection": "nearest_on_reach",
        "background_current": [0.2, 0.1],
        "obstacle_radius": 4.0,
        "vortex_core_radius_range": [5.0, 8.0],
        "vortex_edge_speed_range": [1.0, 1.5],
        "clearance": 10.0,
        "max_sampling_attempts": 5000,
        "visit_radius": 2.0,
        "waypoint_boundary_clearance": 5.0,
        "max_steps": 2400,
        "sensor_range": 20.0,
        "max_objects": 5,
        "perception_noise": True,
        "timestep_penalty": -0.1,
        "progress_weight": 1.0,
        "waypoint_reward": 10.0,
        "goal_reward": 50.0,
        "collision_penalty": -50.0,
        "boundary_penalty": -1.0,
    }
    paths = {}
    root = project_path(LARGE_SCALE_SUITE_ROOT)
    for name, spec in SCALE_SPECS.items():
        env_cfg = copy.deepcopy(base_env)
        env_cfg["num_waypoints"] = int(spec["num_waypoints"])
        env_cfg["max_steps"] = int(spec["max_steps"])
        task_cfg = {"task": "closed", "env": env_cfg}
        suite_path = root / f"patrol{spec['num_waypoints']}_20_8" / "test.json"
        load_or_create_suite(task_cfg, spec["seeds"], suite_path)
        paths[name] = str(suite_path.resolve())
    return paths


def _augment_records(eval_dir: Path, records: list[dict], cost_ref: dict) -> dict:
    s_succ, mc_succ, j_succ = [], [], []
    default_boat_r = float(np.hypot(5.0, 2.5) / 2.0)
    for rec in records:
        rec["actual_cost"] = actual_cost(rec, cost_ref)
        if "safety_hinge10" not in rec or "min_clear" not in rec:
            traj_rel = rec.get("trajectory_file")
            if traj_rel:
                npz_path = eval_dir / traj_rel
                if npz_path.is_file():
                    traj = np.load(npz_path)["trajectory"]
                    boat_r = float(rec.get("scene", {}).get("boat_radius", default_boat_r))
                    s_h, mc, _ = compute_leg_safety(
                        traj[:, :2], rec["scene"]["obstacles"], boat_r, dt=0.05, d0=SAFETY_MARGIN_D0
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


def _common_success_summary(records_by_method: dict[str, list[dict]], method_keys: list[str]) -> dict:
    """在指定方法集合的共同成功场景上配对统计效率与安全指标。"""
    active_keys = [k for k in method_keys if k in records_by_method and records_by_method[k]]
    if not active_keys:
        return {"common_success_count": 0, "common_success_coverage": 0.0, "methods": {}}
    n_total = len(records_by_method[active_keys[0]])
    common_ids = None
    for k in active_keys:
        succ_ids = {r.get("case_id", r["seed"]) for r in records_by_method[k] if r["success"]}
        common_ids = succ_ids if common_ids is None else (common_ids & succ_ids)
    common_ids = common_ids or set()
    cnt = len(common_ids)
    if cnt == 0:
        return {"common_success_count": 0, "common_success_coverage": 0.0, "methods": {}}

    methods_out = {}
    for k in active_keys:
        sub = [r for r in records_by_method[k] if r.get("case_id", r["seed"]) in common_ids]
        methods_out[k] = {
            "path_length": float(np.mean([r["path_length"] for r in sub])),
            "elapsed_time": float(np.mean([r["elapsed_time"] for r in sub])),
            "energy_proxy": float(np.mean([r["energy_proxy"] for r in sub])),
            "path_smoothness": float(np.mean([r["path_smoothness"] for r in sub])),
            "actual_cost": float(np.mean([r["actual_cost"] for r in sub])),
            "safety_hinge10": float(np.mean([r["safety_hinge10"] for r in sub if "safety_hinge10" in r]))
            if any("safety_hinge10" in r for r in sub)
            else None,
            "min_clear": float(np.mean([r["min_clear"] for r in sub if "min_clear" in r]))
            if any("min_clear" in r for r in sub)
            else None,
            "collision_rate": float(np.mean([bool(r["collision"]) for r in sub])),
        }
    return {
        "common_success_count": cnt,
        "common_success_coverage": cnt / max(n_total, 1),
        "methods": methods_out,
    }


def _eval_worker(job: tuple) -> tuple[str, str, dict, list[dict]]:
    suite_name, preset_name, ckpt_path, suite_path, eval_dir_str, decision_cfg, cost_ref, device, resume = job
    torch.set_num_threads(1)
    eval_dir = Path(eval_dir_str)
    fp = compute_eval_fingerprint(ckpt_path, suite_path, decision_cfg, cost_ref)
    if resume and can_resume_eval(eval_dir, fp):
        summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
        records = json.loads((eval_dir / "episodes.json").read_text(encoding="utf-8"))
        summ = _summarize(eval_dir, records, summary, cost_ref)
        write_json(eval_dir / "episodes.json", records)
        return suite_name, preset_name, summ, records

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
    summ = _summarize(eval_dir, records, summary, cost_ref)
    write_json(eval_dir / "episodes.json", records)
    write_eval_fingerprint(eval_dir, fp)
    return suite_name, preset_name, summ, records


def _build_methods(
    cap_model_path: Path,
    ptr_model_path: Path,
    cal_data: dict,
    cost_ref: dict,
    device: str,
) -> dict[str, dict]:
    ens = CapabilityEnsemble.load(cap_model_path, device="cpu")
    cost_means = list(ens.metadata.get("cost_means", [103.79, 35.22, 61092.52, 1.106, 225.27]))
    j_scales = list(cost_ref["scales"]) + [float(cost_means[4])]

    base_cap = {
        "version": 1,
        "model_path": str(cap_model_path),
        "device": device,
        "grid_resolution": 2.0,
        "safety_margin": 1.0,
        "kappa": 1.0,
        "cost_kappa": 0.25,
        "collision_threshold": 0.15,
        "reach_threshold": 0.45,
        "min_clear_threshold": -0.5,
        "reach_penalty_weight": 2.0,
        "collision_penalty_weight": 1.0,
        "score_scales": cost_means,
    }
    base_ptr = {
        **base_cap,
        "pointer_model_path": str(ptr_model_path),
        "max_waypoints": 25,
        "exact_dp_threshold": 6,
        "beam_width": 12,
        "top_first_k": 4,
        "branch_k": 5,
        "suffix_dp_threshold": 5,
    }
    embedded_cal = {
        k: copy.deepcopy(cal_data[k])
        for k in ("version", "nominal_speed", "nominal_yaw_rate", "nominal_thrust", "multipliers", "scales")
        if k in cal_data
    }

    return {
        "nearest": {"strategy": "nearest"},
        "cost_greedy": {
            "version": 1,
            "strategy": "cost_greedy",
            "weights": [0.25, 0.25, 0.25, 0.25],
            "grid_resolution": 2.0,
            "safety_margin": 1.0,
            "max_exact_waypoints": 8,
            "acceleration": 0.5,
            "thrust_rate": 1000.0,
            "calibration": embedded_cal,
        },
        "cap_greedy_bal3d": {
            **base_cap,
            "strategy": "capability_greedy",
            "max_exact_waypoints": 8,
            "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        },
        "ptr_greedy_bal3d": {
            **base_ptr,
            "strategy": "pointer_greedy",
            "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        },
        "ptr_tour_beam_only": {
            **base_ptr,
            "strategy": "pointer_tour",
            "exact_dp_threshold": 0,  # N=8 上全程禁用全图精确 DP，纯测指针束搜索 + 后缀闭合
            "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        },
        "ptr_tour_bal3d": {
            **base_ptr,
            "strategy": "pointer_tour",
            "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        },
        "ptr_tour_safe": {
            **base_ptr,
            "strategy": "pointer_tour",
            "omega": [0.1, 0.0, 0.9],
        },
        "ptr_tour_j_aligned": {
            **base_ptr,
            "strategy": "pointer_tour",
            "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            "metric_weights": [0.25, 0.25, 0.25, 0.25, 0.0],
            "score_scales": j_scales,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="阶段 C 多规模（N=8, 10, 12, 15）统一评估")
    parser.add_argument("--controller", type=Path, default=Path(DEFAULT_CONTROLLER))
    parser.add_argument("--capability-model", type=Path, default=Path(DEFAULT_CAPABILITY_MODEL))
    parser.add_argument("--pointer-model", type=Path, default=Path(DEFAULT_POINTER_MODEL))
    parser.add_argument("--calibration", type=Path, default=Path(DEFAULT_CALIBRATION))
    parser.add_argument("--output-dir", type=Path, default=Path("Results/capability_stage_c/eval"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--suites", nargs="*", default=None)
    args = parser.parse_args(argv)

    ckpt_path = str(project_path(args.controller).resolve())
    cap_path = project_path(args.capability_model).resolve()
    ptr_path = project_path(args.pointer_model).resolve()
    out_dir = project_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cost_ref, cal_data = _load_cost_reference(args.calibration)
    large_suites = _ensure_large_scale_suites()
    all_suites = {
        "structured_8": str(project_path(DEFAULT_STRUCT8_SUITE).resolve()),
        "random_8": str(project_path(DEFAULT_RANDOM8_SUITE).resolve()),
        **large_suites,
    }
    if args.suites:
        all_suites = {k: all_suites[k] for k in args.suites}

    methods = _build_methods(cap_path, ptr_path, cal_data, cost_ref, args.device)

    # 每个套件运行的评测方法集合
    suite_methods = {
        "structured_8": ["nearest", "cap_greedy_bal3d", "ptr_greedy_bal3d", "ptr_tour_beam_only", "ptr_tour_safe"],
        "random_8": ["cap_greedy_bal3d", "ptr_greedy_bal3d", "ptr_tour_beam_only"],
        "scale_10": [
            "nearest",
            "cost_greedy",
            "cap_greedy_bal3d",
            "ptr_greedy_bal3d",
            "ptr_tour_bal3d",
            "ptr_tour_safe",
            "ptr_tour_j_aligned",
        ],
        "scale_12": [
            "nearest",
            "cost_greedy",
            "cap_greedy_bal3d",
            "ptr_greedy_bal3d",
            "ptr_tour_bal3d",
            "ptr_tour_safe",
            "ptr_tour_j_aligned",
        ],
        "scale_15": [
            "nearest",
            "cost_greedy",
            "cap_greedy_bal3d",
            "ptr_greedy_bal3d",
            "ptr_tour_bal3d",
            "ptr_tour_safe",
            "ptr_tour_j_aligned",
        ],
    }

    jobs = []
    for sname, spath in all_suites.items():
        for mname in suite_methods[sname]:
            edir = out_dir / "evaluations" / sname / mname
            jobs.append((sname, mname, ckpt_path, spath, str(edir), methods[mname], cost_ref, args.device, bool(args.resume)))

    results: dict[str, dict] = {sname: {"methods": {}} for sname in all_suites}
    records_store: dict[str, dict[str, list[dict]]] = {sname: {} for sname in all_suites}

    # 载入阶段 D 在 N=8 上的精确二阶 DP 结果供直接对照
    sd_rep_path = project_path(DEFAULT_STAGE_D_REPORT)
    if sd_rep_path.is_file():
        sd_rep = json.loads(sd_rep_path.read_text(encoding="utf-8"))
        for s8, sd_key in (("random_8", "random"), ("structured_8", "structured")):
            if s8 in results and sd_key in sd_rep.get("suites", {}):
                for k_sd, v_sd in sd_rep["suites"][sd_key].items():
                    results[s8]["methods"][f"exact_dp_{k_sd}"] = v_sd

    max_w = 2 if str(args.device).startswith("cuda") else 4
    workers = min(max(1, int(args.workers)), max_w)
    if workers == 1:
        for job in jobs:
            sn, mn, summ, recs = _eval_worker(job)
            results[sn]["methods"][mn] = summ
            records_store[sn][mn] = recs
            print(
                f"[{sn:12s}] {mn:18s} | S={summ['success_rate']*100:5.1f}% C={summ['collision_rate']*100:4.1f}% "
                f"CF={summ['collision_free_success_rate']*100:5.1f}% | PL={summ['success_path_length_mean']:.1f} "
                f"J={summ['success_actual_cost_mean']:.3f} | t={summ['seconds_per_decision']}s",
                flush=True,
            )
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for sn, mn, summ, recs in ex.map(_eval_worker, jobs):
                results[sn]["methods"][mn] = summ
                records_store[sn][mn] = recs
                pl_s = f"{summ['success_path_length_mean']:.1f}" if summ["success_path_length_mean"] else "N/A"
                j_s = f"{summ['success_actual_cost_mean']:.3f}" if summ["success_actual_cost_mean"] else "N/A"
                t_s = f"{summ['seconds_per_decision']:.3f}s" if summ["seconds_per_decision"] else "N/A"
                print(
                    f"[{sn:12s}] {mn:18s} | S={summ['success_rate']*100:5.1f}% C={summ['collision_rate']*100:4.1f}% "
                    f"CF={summ['collision_free_success_rate']*100:5.1f}% | PL={pl_s} J={j_s} | t={t_s}",
                    flush=True,
                )

    for sname in all_suites:
        m_keys = suite_methods[sname]
        results[sname]["common_success_all"] = _common_success_summary(records_store[sname], m_keys)
        cap_keys = [k for k in m_keys if k.startswith(("cap_", "ptr_"))]
        results[sname]["common_success_capability"] = _common_success_summary(records_store[sname], cap_keys)

    report = {
        "controller": ckpt_path,
        "capability_model": str(cap_path),
        "pointer_model": str(ptr_path),
        "cost_reference": cost_ref,
        "suites": results,
    }
    write_json(out_dir / "stage_c_report.json", json_value(report))
    print(f"[StageC Eval] 全部套件评估完成 -> {out_dir / 'stage_c_report.json'}", flush=True)
    return report


if __name__ == "__main__":
    main()
