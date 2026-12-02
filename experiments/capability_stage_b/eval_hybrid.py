"""公平评估阶段 B 两种混合架构（B1: hybrid_cphi_tour, B2: hybrid_mc_tour）。

严格与阶段 A v2（mean_soft_reach2）对齐全部决策超参、三维偏好 ω 与测试套件，
确保 Stage A vs Stage B-Geo vs Stage B1-Cphi vs Stage B2-MC 消融完全公平可比。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import torch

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
from experiments.capability_stage_b.evaluate import DEFAULT_STAGE_A_ROOT, FROZEN_TRAIN_MEANS, _load_stage_a_refs
from experiments.eval_fingerprint import (
    invalidate_eval_fingerprint,
    compute_eval_fingerprint,
    write_eval_fingerprint,
)
from runtime import json_value, load_checkpoint, project_path, write_json

DEFAULT_HYBRID_PRESETS = {
    "hyb_cphi_bal3d": {"strategy": "hybrid_cphi_tour", "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]},
    "hyb_cphi_eff": {"strategy": "hybrid_cphi_tour", "omega": [1.0, 0.0, 0.0]},
    "hyb_cphi_safe": {"strategy": "hybrid_cphi_tour", "omega": [0.1, 0.0, 0.9]},
    "hyb_mc_bal3d": {"strategy": "hybrid_mc_tour", "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]},
    "hyb_mc_eff": {"strategy": "hybrid_mc_tour", "omega": [1.0, 0.0, 0.0]},
    "hyb_mc_safe": {"strategy": "hybrid_mc_tour", "omega": [0.1, 0.0, 0.9]},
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="阶段 B 公平混合版（B1 C_φ + B2 MC 到达边际化）对比评估")
    parser.add_argument("--pretrained", required=True, type=Path)
    parser.add_argument("--diffusion-model", required=True, type=Path)
    parser.add_argument("--hybrid-head", required=True, type=Path, help="B1 hybrid_ensemble.pt")
    parser.add_argument("--stage-a-model", required=True, type=Path, help="B2 使用的阶段 A capability_ensemble.pt")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--random-suite", type=Path, default=Path(DEFAULT_RANDOM_SUITE))
    parser.add_argument("--structured-suite", type=Path, default=Path(DEFAULT_STRUCTURED_SUITE))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--presets", nargs="+", default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    args = parser.parse_args(argv)

    pretrained = str(project_path(args.pretrained).resolve())
    diff_path = str(project_path(args.diffusion_model).resolve())
    hyb_head = str(project_path(args.hybrid_head).resolve())
    sa_head = str(project_path(args.stage_a_model).resolve())
    out_dir = project_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = {k: DEFAULT_HYBRID_PRESETS[k] for k in args.presets} if args.presets else DEFAULT_HYBRID_PRESETS

    suite_paths = {
        "random": project_path(args.random_suite).resolve(),
        "structured": project_path(args.structured_suite).resolve(),
    }
    suites = {name: json.loads(p.read_text(encoding="utf-8")) for name, p in suite_paths.items()}
    if args.max_cases is not None:
        for s in suites.values():
            s["cases"] = s["cases"][: int(args.max_cases)]

    jobs = []
    for sname, suite in suites.items():
        n_cases = len(suite["cases"])
        for label, preset in selected.items():
            rdir = out_dir / "evaluations" / sname / label
            dcfg = {
                "strategy": preset["strategy"],
                "version": 1,
                "diffusion_model_path": diff_path,
                "head_model_path": hyb_head if preset["strategy"] == "hybrid_cphi_tour" else sa_head,
                "device": args.device,
                "omega": list(preset["omega"]),
                "num_samples": 8,
                "ddim_steps": 10,
                "arrival_modes": 4,
                "collision_threshold": 0.15,
                "reach_threshold": 0.45,
                "min_clear_threshold": -0.5,
                "reach_penalty_weight": 2.0,
                "collision_penalty_weight": 1.0,
                "score_scales": FROZEN_TRAIN_MEANS,
            }
            fp = compute_eval_fingerprint(
                pretrained, suite_paths[sname], dcfg, max_cases=args.max_cases
            )
            if args.resume and _is_completed_run(rdir, n_cases, fingerprint=fp):
                continue
            jobs.append(
                {
                    "suite_name": sname,
                    "label": label,
                    "suite_path": str(suite_paths[sname]),
                    "run_dir": str(rdir),
                    "pretrained": pretrained,
                    "device": args.device,
                    "decision_cfg": dcfg,
                    "max_cases": args.max_cases,
                    "fingerprint": fp,
                }
            )

    if jobs:
        if int(args.workers) <= 1:
            agent, enc, _ = load_checkpoint(pretrained, device=args.device)
            for job in jobs:
                invalidate_eval_fingerprint(Path(job["run_dir"]))
                evaluate_suite(
                    agent,
                    enc,
                    suites[job["suite_name"]],
                    output_dir=Path(job["run_dir"]),
                    save_trajectories=True,
                    decision_config=job["decision_cfg"],
                )
                write_eval_fingerprint(Path(job["run_dir"]), job["fingerprint"])
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=min(int(args.workers), len(jobs)), mp_context=ctx) as pool:
                list(pool.map(_run_job, jobs))

    full_report = {"suites": {}}
    base_root = project_path(DEFAULT_BASELINE_EVAL_ROOT) if DEFAULT_BASELINE_EVAL_ROOT else None
    sa_root = project_path(DEFAULT_STAGE_A_ROOT)
    for sname in suites:
        sums, recs = {}, {}
        if args.max_cases is None:
            if base_root is not None:
                bs, br = _load_existing_baselines(base_root, sname, expected_suite=suites[sname])
                sums.update(bs)
                recs.update(br)
            sas, sar = _load_stage_a_refs(sa_root, sname)
            sums.update(sas)
            recs.update(sar)
        for label in selected:
            rdir = out_dir / "evaluations" / sname / label
            r_list = json.loads((rdir / "episodes.json").read_text(encoding="utf-8"))
            s_dict = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
            sums[label] = _summarize_method(rdir, r_list, s_dict)
            recs[label] = r_list
        full_report["suites"][sname] = {
            "methods": sums,
            "common_success_all": _common_success_comparison(recs),
        }

    write_json(out_dir / "comparison_report.json", json_value(full_report))
    print(json.dumps(full_report["suites"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
