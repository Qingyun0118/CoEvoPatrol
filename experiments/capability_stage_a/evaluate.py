"""阶段 A 能力模型在冻结 π_a^0 上的 Patrol8 评估与 3 维偏好 ω 前沿扫描。

复用根目录 evaluator.evaluate_suite，不复制评估主循环；
在同一固定测试套件（随机 100 + 结构化 30）上对比既有四基线与不同 ω 变体，
并同时报告自身成功集、共同成功集、安全裕度代价 S_hinge10 与单次决策耗时。
"""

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
from experiments.eval_fingerprint import (
    invalidate_eval_fingerprint,
    can_resume_eval,
    compute_eval_fingerprint,
    write_eval_fingerprint,
)
from runtime import json_value, load_checkpoint, project_path, write_json

DEFAULT_RANDOM_SUITE = "Results/shared_scenes/dynamic_v1/full/core/random_dynamic_8.json"
DEFAULT_STRUCTURED_SUITE = "Results/shared_scenes/dynamic_v1/full/structured/structured_dynamic_8.json"
# 禁止默认合并历史静态场景基线结果；仅在显式提供 --baseline-root 且场景完全匹配时才允许合并
DEFAULT_BASELINE_EVAL_ROOT: str | None = None

# 覆盖 3 维主轴与 2 维退化（w_smooth=0）的标准偏好扫描集合：[w_eff(EC), w_smooth, w_safe(S_hinge10)]
DEFAULT_OMEGA_PRESETS = {
    "cap_tour_balanced3d": {"strategy": "capability_tour", "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]},
    "cap_tour_eff_only": {"strategy": "capability_tour", "omega": [1.0, 0.0, 0.0]},
    "cap_tour_2d_bal": {"strategy": "capability_tour", "omega": [0.5, 0.0, 0.5]},
    "cap_tour_safe_focus": {"strategy": "capability_tour", "omega": [0.1, 0.0, 0.9]},
    "cap_tour_smooth_focus": {"strategy": "capability_tour", "omega": [0.2, 0.7, 0.1]},
    "cap_greedy_balanced3d": {"strategy": "capability_greedy", "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]},
}


def _augment_safety_metrics(eval_dir: Path, records: list[dict]) -> dict:
    """从每个回合的真实 trajectory.npz 重算全回合障碍安全裕度代价与最小净空。"""
    s_all, s_succ, mc_succ = [], [], []
    for rec in records:
        traj_rel = rec.get("trajectory_file")
        if traj_rel:
            npz_path = eval_dir / traj_rel
            if npz_path.is_file():
                traj = np.load(npz_path)["trajectory"]
                boat_r = float(rec.get("scene", {}).get("boat_radius", np.hypot(5.0, 2.5) / 2.0))
                s_h, mc, _ = compute_trajectory_safety(
                    traj[:, :2], rec["scene"], boat_r, dt=0.05, d0=SAFETY_MARGIN_D0
                )
                rec["safety_hinge10"] = float(s_h)
                rec["min_clear"] = float(mc)
                s_all.append(float(s_h))
                if rec["success"]:
                    s_succ.append(float(s_h))
                    mc_succ.append(float(mc))
    return {
        "all_safety_hinge10_mean": float(np.mean(s_all)) if s_all else None,
        "success_safety_hinge10_mean": float(np.mean(s_succ)) if s_succ else None,
        "success_min_clear_mean": float(np.mean(mc_succ)) if mc_succ else None,
    }


def _summarize_method(eval_dir: Path, records: list[dict], summary: dict) -> dict:
    extra = _augment_safety_metrics(eval_dir, records)
    sec_per_dec = None
    if "decision" in summary and summary["decision"]:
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
        "success_safety_hinge10_mean": extra["success_safety_hinge10_mean"],
        "success_min_clear_mean": extra["success_min_clear_mean"],
        "seconds_per_decision": sec_per_dec,
    }


def _common_success_comparison(method_records: dict[str, list[dict]]) -> dict:
    """统计所有方法共同成功场景集上的效率与安全均值。"""
    if not method_records:
        return {}
    succ_maps = {}
    for name, recs in method_records.items():
        succ_maps[name] = {str(r.get("case_id", r["seed"])): r for r in recs if r["success"]}
    common_keys = sorted(set.intersection(*(set(m.keys()) for m in succ_maps.values()))) if succ_maps else []
    total_n = len(next(iter(method_records.values())))
    out = {
        "common_success_count": len(common_keys),
        "common_success_coverage": len(common_keys) / max(total_n, 1),
        "methods": {},
    }
    if not common_keys:
        return out
    for name, mp in succ_maps.items():
        rows = [mp[k] for k in common_keys]
        out["methods"][name] = {
            "path_length": float(np.mean([r["path_length"] for r in rows])),
            "elapsed_time": float(np.mean([r["elapsed_time"] for r in rows])),
            "energy_proxy": float(np.mean([r["energy_proxy"] for r in rows])),
            "path_smoothness": float(np.mean([r["path_smoothness"] for r in rows])),
            "safety_hinge10": float(np.mean([r["safety_hinge10"] for r in rows]))
            if all("safety_hinge10" in r for r in rows)
            else None,
            "min_clear": float(np.mean([r["min_clear"] for r in rows]))
            if all("min_clear" in r for r in rows)
            else None,
            "collision_rate": float(np.mean([bool(r["collision"]) for r in rows])),
        }
    return out


def _verify_baseline_records_match_suite(records: list[dict], expected_suite: dict, method: str, suite_name: str) -> None:
    """校验待合并基线评估记录与当前套件场景完全一致，严禁静动态或跨套件混表。"""
    cases = expected_suite.get("cases", [])
    if len(records) != len(cases):
        raise ValueError(
            f"基线 {method} ({suite_name}) 回合数 {len(records)} 与目标套件 {len(cases)} 不一致，拒绝混表"
        )
    for rec, case in zip(records, cases):
        rec_seed = rec.get("seed")
        case_seed = case.get("seed")
        if int(rec_seed) != int(case_seed):
            raise ValueError(
                f"基线 {method} ({suite_name}) 种子 {rec_seed} 与目标套件 {case_seed} 不一致，拒绝混表"
            )
        rec_scene = rec.get("scene") or {}
        case_scene = case.get("scene") or {}
        rec_de = rec_scene.get("domain_evolution")
        case_de = case_scene.get("domain_evolution")
        rec_dyn = isinstance(rec_de, dict) and bool(rec_de) and bool(rec_de.get("enabled", True))
        case_dyn = isinstance(case_de, dict) and bool(case_de) and bool(case_de.get("enabled", True))
        if rec_dyn != case_dyn:
            raise ValueError(
                f"基线 {method} ({suite_name}) 动态海况标志 ({rec_dyn}) 与目标套件 ({case_dyn}) 不一致，拒绝静动态混表"
            )
        if len(rec_scene.get("waypoints", [])) != len(case_scene.get("waypoints", [])):
            raise ValueError(
                f"基线 {method} ({suite_name}) 途径点数与目标套件不一致，拒绝混表"
            )


def _load_existing_baselines(
    baseline_root: Path,
    suite_name: str,
    expected_suite: dict | None = None,
) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    summaries, rec_map = {}, {}
    suite_dir = baseline_root / suite_name
    if not suite_dir.is_dir():
        return summaries, rec_map
    for method in ("nearest", "distance_tour", "cost_greedy", "cost_tour"):
        m_dir = suite_dir / method
        ep_file = m_dir / "episodes.json"
        sum_file = m_dir / "summary.json"
        if ep_file.is_file() and sum_file.is_file():
            records = json.loads(ep_file.read_text(encoding="utf-8"))
            summary = json.loads(sum_file.read_text(encoding="utf-8"))
            if expected_suite is not None:
                _verify_baseline_records_match_suite(records, expected_suite, method, suite_name)
            summaries[method] = _summarize_method(m_dir, records, summary)
            rec_map[method] = records
    return summaries, rec_map


def _run_preset_job(job: dict) -> tuple[str, str]:
    """在独立子进程中执行单个 (suite, preset) 评估并写盘。"""
    torch.set_num_threads(1)
    agent, encoder, _ = load_checkpoint(job["pretrained"], device=job["device"])
    suite = json.loads(Path(job["suite_path"]).read_text(encoding="utf-8"))
    if job["max_cases"] is not None:
        suite["cases"] = suite["cases"][: int(job["max_cases"])]
    invalidate_eval_fingerprint(Path(job["run_dir"]))
    evaluate_suite(
        agent,
        encoder,
        suite,
        output_dir=Path(job["run_dir"]),
        save_trajectories=True,
        decision_config=job["decision_cfg"],
    )
    if job.get("fingerprint") is not None:
        write_eval_fingerprint(Path(job["run_dir"]), job["fingerprint"])
    return job["suite_name"], job["label"]


def _is_completed_run(run_dir: Path, expected_cases: int, fingerprint: dict | None = None) -> bool:
    ep_file = run_dir / "episodes.json"
    sum_file = run_dir / "summary.json"
    if not (ep_file.is_file() and sum_file.is_file()):
        return False
    if fingerprint is not None and not can_resume_eval(run_dir, fingerprint):
        return False
    try:
        summary = json.loads(sum_file.read_text(encoding="utf-8"))
        return int(summary.get("num_episodes", -1)) == int(expected_cases)
    except Exception:
        return False


def evaluate_stage_a(
    *,
    pretrained: str | Path,
    capability_model: str | Path,
    output_dir: str | Path,
    random_suite: str | Path = DEFAULT_RANDOM_SUITE,
    structured_suite: str | Path = DEFAULT_STRUCTURED_SUITE,
    baseline_root: str | Path | None = DEFAULT_BASELINE_EVAL_ROOT,
    presets: dict[str, dict] | None = None,
    device: str = "cpu",
    collision_threshold: float | None = None,
    reach_threshold: float | None = None,
    min_clear_threshold: float | None = None,
    reach_penalty_weight: float = 2.0,
    collision_penalty_weight: float = 1.0,
    score_scales: list[float] | None = None,
    max_cases: int | None = None,
    resume: bool = False,
    workers: int = 1,
) -> dict:
    """运行阶段 A 全量评估与多偏好前沿对比（支持断点续跑与多预设并行）。"""
    pretrained_path = project_path(pretrained).resolve()
    cap_path = project_path(capability_model).resolve()
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 预加载检查点以确认有效性并获取内嵌标定信息
    ensemble = CapabilityEnsemble.load(cap_path, device="cpu")
    selected_presets = presets or DEFAULT_OMEGA_PRESETS

    suite_paths = {
        "random": project_path(random_suite).resolve(),
        "structured": project_path(structured_suite).resolve(),
    }
    suites = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in suite_paths.items()}
    if max_cases is not None:
        for s in suites.values():
            s["cases"] = s["cases"][: int(max_cases)]

    # 规划全部待执行的 (suite, preset) 任务
    pending_jobs: list[dict] = []
    for suite_name, suite in suites.items():
        n_cases = len(suite["cases"])
        for label, preset in selected_presets.items():
            run_dir = out_dir / "evaluations" / suite_name / label
            decision_cfg = {
                "strategy": preset["strategy"],
                "version": 1,
                "model_path": str(cap_path),
                "device": device,
                "omega": list(preset["omega"]),
                "reach_penalty_weight": float(reach_penalty_weight),
                "collision_penalty_weight": float(collision_penalty_weight),
            }
            if collision_threshold is not None:
                decision_cfg["collision_threshold"] = float(collision_threshold)
            if reach_threshold is not None:
                decision_cfg["reach_threshold"] = float(reach_threshold)
            if min_clear_threshold is not None:
                decision_cfg["min_clear_threshold"] = float(min_clear_threshold)
            if score_scales is not None:
                decision_cfg["score_scales"] = [float(x) for x in score_scales]
            fp = compute_eval_fingerprint(
                pretrained_path, suite_paths[suite_name], decision_cfg, max_cases=max_cases
            )
            if resume and _is_completed_run(run_dir, n_cases, fingerprint=fp):
                continue
            pending_jobs.append(
                {
                    "suite_name": suite_name,
                    "label": label,
                    "suite_path": str(suite_paths[suite_name]),
                    "run_dir": str(run_dir),
                    "pretrained": str(pretrained_path),
                    "device": device,
                    "decision_cfg": decision_cfg,
                    "max_cases": max_cases,
                    "fingerprint": fp,
                }
            )

    n_workers = max(1, int(workers))
    if pending_jobs:
        if n_workers == 1:
            agent, encoder, _ = load_checkpoint(pretrained_path, device=device)
            for job in pending_jobs:
                invalidate_eval_fingerprint(Path(job["run_dir"]))
                evaluate_suite(
                    agent,
                    encoder,
                    suites[job["suite_name"]],
                    output_dir=Path(job["run_dir"]),
                    save_trajectories=True,
                    decision_config=job["decision_cfg"],
                )
                write_eval_fingerprint(Path(job["run_dir"]), job["fingerprint"])
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=min(n_workers, len(pending_jobs)), mp_context=ctx) as pool:
                list(pool.map(_run_preset_job, pending_jobs))

    full_report = {
        "pretrained": str(pretrained_path),
        "capability_model": str(cap_path),
        "safety_calibration": ensemble.safety_calibration,
        "suites": {},
    }

    base_root_path = project_path(baseline_root) if baseline_root else None

    for suite_name in suites:
        suite_summaries: dict[str, dict] = {}
        suite_records: dict[str, list[dict]] = {}
        if base_root_path is not None and max_cases is None:
            b_sums, b_recs = _load_existing_baselines(base_root_path, suite_name, expected_suite=suites[suite_name])
            suite_summaries.update(b_sums)
            suite_records.update(b_recs)

        for label in selected_presets:
            run_dir = out_dir / "evaluations" / suite_name / label
            records = json.loads((run_dir / "episodes.json").read_text(encoding="utf-8"))
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            suite_summaries[label] = _summarize_method(run_dir, records, summary)
            suite_records[label] = records

        # 共同成功集对比（全方法 & 仅能力模型不同 ω 之间）
        common_all = _common_success_comparison(suite_records)
        cap_only_records = {k: v for k, v in suite_records.items() if k in selected_presets}
        common_cap = _common_success_comparison(cap_only_records)

        full_report["suites"][suite_name] = {
            "methods": suite_summaries,
            "common_success_all": common_all,
            "common_success_capability_presets": common_cap,
        }

    write_json(out_dir / "comparison_report.json", json_value(full_report))
    return full_report


def main(argv=None):
    parser = argparse.ArgumentParser(description="阶段 A 能力模型在冻结 π_a^0 上的对比评估")
    parser.add_argument("--pretrained", required=True, type=Path, help="冻结控制器检查点路径")
    parser.add_argument("--capability-model", required=True, type=Path, help="训练好的 capability_ensemble.pt")
    parser.add_argument("--output-dir", required=True, type=Path, help="评估产物输出目录")
    parser.add_argument("--random-suite", type=Path, default=Path(DEFAULT_RANDOM_SUITE))
    parser.add_argument("--structured-suite", type=Path, default=Path(DEFAULT_STRUCTURED_SUITE))
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--device", default="cpu", help="cpu 或 cuda")
    parser.add_argument("--collision-threshold", type=float, default=None)
    parser.add_argument("--reach-threshold", type=float, default=None)
    parser.add_argument("--min-clear-threshold", type=float, default=None)
    parser.add_argument("--reach-penalty-weight", type=float, default=2.0)
    parser.add_argument("--collision-penalty-weight", type=float, default=1.0)
    parser.add_argument("--score-scales", type=float, nargs=5, default=None, help="可选 5 维评分尺度（建议训练集均值）")
    parser.add_argument("--max-cases", type=int, default=None, help="仅用于冒烟测试限制用例数")
    parser.add_argument("--resume", action="store_true", help="复用已完成的 (suite, preset) 结果")
    parser.add_argument("--workers", type=int, default=1, help="并行评估预设的进程数")
    parser.add_argument("--presets", nargs="+", default=None, help="仅运行指定预设名列表")
    args = parser.parse_args(argv)

    chosen_presets = None
    if args.presets:
        chosen_presets = {k: DEFAULT_OMEGA_PRESETS[k] for k in args.presets}

    report = evaluate_stage_a(
        pretrained=args.pretrained,
        capability_model=args.capability_model,
        output_dir=args.output_dir,
        random_suite=args.random_suite,
        structured_suite=args.structured_suite,
        baseline_root=args.baseline_root,
        presets=chosen_presets,
        device=args.device,
        collision_threshold=args.collision_threshold,
        reach_threshold=args.reach_threshold,
        min_clear_threshold=args.min_clear_threshold,
        reach_penalty_weight=args.reach_penalty_weight,
        collision_penalty_weight=args.collision_penalty_weight,
        score_scales=args.score_scales,
        max_cases=args.max_cases,
        resume=args.resume,
        workers=args.workers,
    )
    print(json.dumps(report["suites"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
