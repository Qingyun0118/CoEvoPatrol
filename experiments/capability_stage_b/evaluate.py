"""阶段 B 分布式隐空间扩散模型在冻结 π_a^0 上的 Patrol8 评估与阶段 A 消融对比。

复用根目录 evaluator.evaluate_suite，支持 --resume 与受控 --workers（默认 ≤ 4）；
在同一随机 100 与结构化 30 测试套件上对比既有四基线、阶段 A v2 调优版与阶段 B 扩散多偏好预设。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import torch

from Decision.diffusion.diffusion_model import LatentTrajectoryModel
from evaluator import evaluate_suite
from experiments.capability_stage_a.evaluate import (
    DEFAULT_BASELINE_EVAL_ROOT,
    DEFAULT_RANDOM_SUITE,
    DEFAULT_STRUCTURED_SUITE,
    _common_success_comparison,
    _is_completed_run,
    _load_existing_baselines,
    _summarize_method,
)
from experiments.eval_fingerprint import (
    invalidate_eval_fingerprint,
    compute_eval_fingerprint,
    write_eval_fingerprint,
)
from runtime import json_value, load_checkpoint, project_path, write_json

DEFAULT_STAGE_A_ROOT = "Results/capability_stage_a/pi_a0/eval_v2_tuned/evaluations"
FROZEN_TRAIN_MEANS = [148.31, 74.58, 81320.18, 9.08, 312.97]

DEFAULT_DIFFUSION_PRESETS = {
    "diff_tour_balanced3d": {"strategy": "diffusion_tour", "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]},
    "diff_tour_eff_only": {"strategy": "diffusion_tour", "omega": [1.0, 0.0, 0.0]},
    "diff_tour_2d_bal": {"strategy": "diffusion_tour", "omega": [0.5, 0.0, 0.5]},
    "diff_tour_safe_focus": {"strategy": "diffusion_tour", "omega": [0.1, 0.0, 0.9]},
}


def _run_job(job: dict) -> tuple[str, str]:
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


def _load_stage_a_refs(stage_a_root: Path, suite_name: str) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    summaries, rec_map = {}, {}
    suite_dir = stage_a_root / suite_name
    if not suite_dir.is_dir():
        return summaries, rec_map
    for name in ("cap_tour_balanced3d", "cap_tour_eff_only", "cap_tour_2d_bal", "cap_tour_safe_focus"):
        m_dir = suite_dir / name
        ep_f, sum_f = m_dir / "episodes.json", m_dir / "summary.json"
        if ep_f.is_file() and sum_f.is_file():
            recs = json.loads(ep_f.read_text(encoding="utf-8"))
            summ = json.loads(sum_f.read_text(encoding="utf-8"))
            label = "stageA_" + name.replace("cap_tour_", "")
            summaries[label] = _summarize_method(m_dir, recs, summ)
            rec_map[label] = recs
    return summaries, rec_map


def evaluate_stage_b(
    *,
    pretrained: str | Path,
    diffusion_model: str | Path,
    output_dir: str | Path,
    random_suite: str | Path = DEFAULT_RANDOM_SUITE,
    structured_suite: str | Path = DEFAULT_STRUCTURED_SUITE,
    baseline_root: str | Path | None = DEFAULT_BASELINE_EVAL_ROOT,
    stage_a_root: str | Path | None = DEFAULT_STAGE_A_ROOT,
    presets: dict[str, dict] | None = None,
    device: str = "cpu",
    num_samples: int = 8,
    ddim_steps: int = 10,
    collision_threshold: float | None = None,
    reach_threshold: float | None = None,
    min_clear_threshold: float | None = None,
    reach_penalty_weight: float = 2.0,
    collision_penalty_weight: float = 1.0,
    score_scales: list[float] | None = None,
    max_cases: int | None = None,
    resume: bool = False,
    workers: int = 4,
) -> dict:
    pretrained_path = project_path(pretrained).resolve()
    diff_path = project_path(diffusion_model).resolve()
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = LatentTrajectoryModel.load(diff_path, device="cpu")
    selected_presets = presets or DEFAULT_DIFFUSION_PRESETS
    scales = list(score_scales or model.metadata.get("cost_means") or FROZEN_TRAIN_MEANS)

    suite_paths = {
        "random": project_path(random_suite).resolve(),
        "structured": project_path(structured_suite).resolve(),
    }
    suites = {name: json.loads(p.read_text(encoding="utf-8")) for name, p in suite_paths.items()}
    if max_cases is not None:
        for s in suites.values():
            s["cases"] = s["cases"][: int(max_cases)]

    pending_jobs: list[dict] = []
    for suite_name, suite in suites.items():
        n_cases = len(suite["cases"])
        for label, preset in selected_presets.items():
            run_dir = out_dir / "evaluations" / suite_name / label
            dcfg = {
                "strategy": preset["strategy"],
                "version": 1,
                "model_path": str(diff_path),
                "device": device,
                "omega": list(preset["omega"]),
                "num_samples": int(num_samples),
                "ddim_steps": int(ddim_steps),
                "reach_penalty_weight": float(reach_penalty_weight),
                "collision_penalty_weight": float(collision_penalty_weight),
                "score_scales": scales,
            }
            if collision_threshold is not None:
                dcfg["collision_threshold"] = float(collision_threshold)
            if reach_threshold is not None:
                dcfg["reach_threshold"] = float(reach_threshold)
            if min_clear_threshold is not None:
                dcfg["min_clear_threshold"] = float(min_clear_threshold)
            fp = compute_eval_fingerprint(
                pretrained_path, suite_paths[suite_name], dcfg, max_cases=max_cases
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
                    "decision_cfg": dcfg,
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
                list(pool.map(_run_job, pending_jobs))

    full_report = {
        "pretrained": str(pretrained_path),
        "diffusion_model": str(diff_path),
        "safety_calibration": model.safety_calibration,
        "suites": {},
    }

    base_root_path = project_path(baseline_root) if baseline_root else None
    sa_root_path = project_path(stage_a_root) if stage_a_root else None

    for suite_name in suites:
        suite_summaries: dict[str, dict] = {}
        suite_records: dict[str, list[dict]] = {}
        if base_root_path is not None and max_cases is None:
            b_sums, b_recs = _load_existing_baselines(base_root_path, suite_name)
            suite_summaries.update(b_sums)
            suite_records.update(b_recs)
        if sa_root_path is not None and max_cases is None:
            sa_sums, sa_recs = _load_stage_a_refs(sa_root_path, suite_name)
            suite_summaries.update(sa_sums)
            suite_records.update(sa_recs)

        for label in selected_presets:
            run_dir = out_dir / "evaluations" / suite_name / label
            records = json.loads((run_dir / "episodes.json").read_text(encoding="utf-8"))
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            suite_summaries[label] = _summarize_method(run_dir, records, summary)
            suite_records[label] = records

        common_all = _common_success_comparison(suite_records)
        diff_only = {k: v for k, v in suite_records.items() if k in selected_presets}
        common_diff = _common_success_comparison(diff_only)
        full_report["suites"][suite_name] = {
            "methods": suite_summaries,
            "common_success_all": common_all,
            "common_success_diffusion_presets": common_diff,
        }

    write_json(out_dir / "comparison_report.json", json_value(full_report))
    return full_report


def main(argv=None):
    parser = argparse.ArgumentParser(description="阶段 B 隐空间扩散模型对比评估")
    parser.add_argument("--pretrained", required=True, type=Path)
    parser.add_argument("--diffusion-model", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--random-suite", type=Path, default=Path(DEFAULT_RANDOM_SUITE))
    parser.add_argument("--structured-suite", type=Path, default=Path(DEFAULT_STRUCTURED_SUITE))
    parser.add_argument("--baseline-root", type=Path, default=Path(DEFAULT_BASELINE_EVAL_ROOT))
    parser.add_argument("--stage-a-root", type=Path, default=Path(DEFAULT_STAGE_A_ROOT))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--ddim-steps", type=int, default=10)
    parser.add_argument("--collision-threshold", type=float, default=None)
    parser.add_argument("--reach-threshold", type=float, default=None)
    parser.add_argument("--min-clear-threshold", type=float, default=None)
    parser.add_argument("--reach-penalty-weight", type=float, default=2.0)
    parser.add_argument("--collision-penalty-weight", type=float, default=1.0)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--presets", nargs="+", default=None)
    args = parser.parse_args(argv)

    chosen = {k: DEFAULT_DIFFUSION_PRESETS[k] for k in args.presets} if args.presets else None
    rep = evaluate_stage_b(
        pretrained=args.pretrained,
        diffusion_model=args.diffusion_model,
        output_dir=args.output_dir,
        random_suite=args.random_suite,
        structured_suite=args.structured_suite,
        baseline_root=args.baseline_root,
        stage_a_root=args.stage_a_root,
        presets=chosen,
        device=args.device,
        num_samples=args.num_samples,
        ddim_steps=args.ddim_steps,
        collision_threshold=args.collision_threshold,
        reach_threshold=args.reach_threshold,
        min_clear_threshold=args.min_clear_threshold,
        reach_penalty_weight=args.reach_penalty_weight,
        collision_penalty_weight=args.collision_penalty_weight,
        max_cases=args.max_cases,
        resume=args.resume,
        workers=args.workers,
    )
    print(json.dumps(rep["suites"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
