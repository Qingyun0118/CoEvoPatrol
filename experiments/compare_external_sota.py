"""外部 SOTA 方法与我方协同进化系统统一对比评测入口（对标 Yue Liu et al. Table I）。

核心设计：
1. 公平控制变量：所有外部基线与我方高层决策器统一共享同一个最终最优底层控制器 π_a*；
2. 主表（random_8 100 例 + structured_8 30 例含 order/turn/detour 分组）：
   - 传统启发式组：GA、LKH-3、ACO+A*、SFF*
   - 神经组合优化组：AM、POMO、NAR4TSP、Yue Liu (SR-GAT-POMO)、Yue Liu (Oracle-Current 消融)
   - 我方方法组：Ours-Greedy (Pointer-Greedy)、Ours-Exact (Capability-Tour j_aligned/bal3d)、
     Ours (CoEvo-Pointer-Tour j_aligned/bal3d)
3. 规模扩展表（scale_10 / scale_12 / scale_15，各 30 例）：
   - 代表性外部基线：LKH-3、POMO、Yue Liu (SR-GAT-POMO)
   - 我方方法组：Ours-Greedy、Ours (CoEvo-Pointer-Tour j_aligned & bal3d)
4. 完整输出 JSON 报告、CSV 与可直接放入论文的 Markdown 对比表格（含 PL/PT/CR/EC/IT/TSR/CF-SR/Sm/J）。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path

import numpy as np
import torch

from Decision.capability.features import SAFETY_MARGIN_D0, compute_leg_safety
from Decision.capability.model import CapabilityEnsemble
from evaluator import _run_episode, evaluate_suite, summarize_records
from experiments.capability_stage_c.evaluate_stage_c import _ensure_large_scale_suites
from experiments.scoring import actual_cost, resolve_cost_reference
from runtime import build_env, load_checkpoint, project_path, write_json

DEFAULT_RANDOM8_SUITE = "Results/shared_scenes/decision_pipeline/patrol8_20_8/test.json"
DEFAULT_STRUCT8_SUITE = "experiments/decision_pipeline/scenarios/test.json"
DEFAULT_CALIBRATION = "Results/decision_calibration/pi_a_20_8.json"
DEFAULT_EXTERNAL_MODELS_DIR = "Results/external_baselines/models"


def _load_cost_reference(calibration_path: str | Path) -> dict:
    cal = json.loads(project_path(calibration_path).read_text(encoding="utf-8"))
    return resolve_cost_reference({"weights": [0.25, 0.25, 0.25, 0.25], "scales": cal["scales"]})


def _summarize_records(eval_dir: Path, records: list[dict], summary: dict, cost_ref: dict) -> dict:
    s_succ, mc_succ, j_succ = [], [], []
    boat_r = float(np.hypot(5.0, 2.5) / 2.0)
    for rec in records:
        rec["actual_cost"] = actual_cost(rec, cost_ref)
        traj_rel = rec.get("trajectory_file")
        if traj_rel:
            npz_path = eval_dir / traj_rel
            if npz_path.is_file():
                traj = np.load(npz_path)["trajectory"]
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

    dec_sum = summary.get("decision") or {}
    sec_per_dec = dec_sum.get("seconds_per_decision")
    sec_per_ep = dec_sum.get("planning_seconds_mean")
    num_wp = max(1, int(records[0]["scene"]["num_waypoints"])) if records and "num_waypoints" in records[0]["scene"] else (
        max(1, len(records[0]["scene"].get("waypoints", []))) if records else 8
    )
    tsr = float(summary["num_visited_mean"]) / float(num_wp)

    # 若为 structured_8，按 order / turn / detour 分组统计
    subgroups = {}
    if records and any("category" in r for r in records):
        for cat in ("order", "turn", "detour"):
            sub = [r for r in records if r.get("category") == cat]
            if not sub:
                continue
            sub_succ = [r for r in sub if r["success"]]
            subgroups[cat] = {
                "n": len(sub),
                "success_rate": float(np.mean([r["success"] for r in sub])),
                "collision_rate": float(np.mean([r["collision"] for r in sub])),
                "collision_free_success_rate": float(np.mean([r["success"] and not r["collision"] for r in sub])),
                "path_length": float(np.mean([r["path_length"] for r in sub_succ])) if sub_succ else None,
                "elapsed_time": float(np.mean([r["elapsed_time"] for r in sub_succ])) if sub_succ else None,
                "energy_proxy": float(np.mean([r["energy_proxy"] for r in sub_succ])) if sub_succ else None,
                "actual_cost": float(np.mean([r["actual_cost"] for r in sub_succ])) if sub_succ else None,
            }

    return {
        "num_episodes": int(summary["num_episodes"]),
        "success_rate": float(summary["success_rate"]),
        "tsr": tsr,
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
        "planning_seconds_per_episode": sec_per_ep,
        "subgroups": subgroups,
    }


def _evaluate_oracle_liu_suite(
    agent,
    encoder,
    suite: dict,
    eval_dir: Path,
    decision_cfg: dict,
    cost_ref: dict,
) -> tuple[dict, list[dict]]:
    """专门用于 Yue Liu Oracle-Current 消融行：逐场景将真实流场查询函数注入选择器，不修改 Env/env.py。"""
    eval_dir.mkdir(parents=True, exist_ok=True)
    task = suite["task"]
    base_cfg = {"env": copy.deepcopy(suite["env"]), "decision": copy.deepcopy(decision_cfg)}
    records = []
    for idx, item in enumerate(suite["cases"]):
        env = build_env(base_cfg, task, scene=item["scene"])
        try:
            # 仅对显式 Oracle 消融行绑定当前场景的流场查询函数
            if hasattr(env.target_selector, "set_oracle_flow_fn"):
                env.target_selector.set_oracle_flow_fn(
                    lambda x, y, _e=env: _e.get_current_velocity(x, y)
                )
            rec = _run_episode(
                agent,
                env,
                encoder,
                seed=item["seed"],
                episode=idx,
                output_dir=eval_dir,
                save_trajectories=True,
                case_id=item.get("case_id"),
                cost_reference=cost_ref,
            )
            for key in ("category", "description"):
                if key in item:
                    rec[key] = item[key]
            records.append(rec)
        finally:
            env.close()

    summary = summarize_records(records)
    write_json(eval_dir / "summary.json", summary)
    write_json(eval_dir / "episodes.json", records)
    return summary, records


def _eval_worker(job: tuple) -> tuple[str, str, dict]:
    suite_name, method_name, ckpt_path, suite_path, eval_dir_str, decision_cfg, cost_ref, device, resume = job
    torch.set_num_threads(1)
    eval_dir = Path(eval_dir_str)
    if resume and (eval_dir / "summary.json").is_file() and (eval_dir / "episodes.json").is_file():
        summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
        records = json.loads((eval_dir / "episodes.json").read_text(encoding="utf-8"))
        return suite_name, method_name, _summarize_records(eval_dir, records, summary, cost_ref)

    suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    agent, encoder, _ = load_checkpoint(ckpt_path, device=device)

    if decision_cfg.get("strategy") == "ext_liu_gat_pomo_oracle":
        summary, records = _evaluate_oracle_liu_suite(agent, encoder, suite, eval_dir, decision_cfg, cost_ref)
    else:
        summary, records = evaluate_suite(
            agent,
            encoder,
            suite,
            output_dir=eval_dir,
            save_trajectories=True,
            decision_config=decision_cfg,
            cost_reference=cost_ref,
        )
    return suite_name, method_name, _summarize_records(eval_dir, records, summary, cost_ref)


def build_method_configs(
    *,
    cap_model_path: Path,
    ptr_model_path: Path,
    ext_models_dir: Path,
    cost_ref: dict,
    device: str,
) -> dict[str, dict]:
    """构建主表与扩展表全部外部基线及我方方法配置。"""
    ens = CapabilityEnsemble.load(cap_model_path, device="cpu")
    cost_means = list(ens.metadata.get("cost_means", [104.0, 35.0, 61000.0, 1.1, 225.0]))
    j_scales = list(cost_ref["scales"]) + [float(cost_means[4])]

    ptr_base = {
        "strategy": "pointer_tour",
        "version": 1,
        "model_path": str(cap_model_path.resolve()),
        "pointer_model_path": str(ptr_model_path.resolve()),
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
        "collision_threshold": 0.15,
        "reach_threshold": 0.45,
        "min_clear_threshold": -0.5,
        "reach_penalty_weight": 2.0,
        "collision_penalty_weight": 1.0,
        "score_scales": cost_means,
        "metric_weights": None,
    }
    cap_base = {
        "strategy": "capability_tour",
        "version": 1,
        "model_path": str(cap_model_path.resolve()),
        "device": device,
        "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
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
        "metric_weights": None,
    }

    methods: dict[str, dict] = {
        # --- 传统启发式 / 运筹优化类 ---
        "GA": {"strategy": "ext_ga", "version": 1, "seed": 0},
        "LKH-3": {"strategy": "ext_lkh3", "version": 1, "seed": 0},
        "ACO+A*": {"strategy": "ext_aco_astar", "version": 1, "seed": 0},
        "SFF*": {"strategy": "ext_sff", "version": 1, "seed": 0},
        # --- 神经组合优化类 ---
        "AM": {
            "strategy": "ext_am",
            "version": 1,
            "model_path": str((ext_models_dir / "am.pt").resolve()),
            "device": device,
            "num_samples": 1,
        },
        "POMO": {
            "strategy": "ext_pomo",
            "version": 1,
            "model_path": str((ext_models_dir / "pomo.pt").resolve()),
            "device": device,
            "num_samples": 32,
        },
        "NAR4TSP": {
            "strategy": "ext_nar4tsp",
            "version": 1,
            "model_path": str((ext_models_dir / "nar4tsp.pt").resolve()),
            "device": device,
            "num_samples": 1,
        },
        "GRL-EF": {
            "strategy": "ext_liu_gat_pomo",
            "version": 1,
            "model_path": str((ext_models_dir / "liu_gat_pomo.pt").resolve()),
            "device": device,
            "num_samples": 32,
        },
        "GRL-EF(Oracle)": {
            "strategy": "ext_liu_gat_pomo_oracle",
            "version": 1,
            "model_path": str((ext_models_dir / "liu_gat_pomo.pt").resolve()),
            "device": device,
            "num_samples": 32,
            "oracle_current": True,
        },
        # --- 我方方法组 ---
        "Ours-Greedy(bal3d)": {**ptr_base, "strategy": "pointer_greedy"},
        "Ours-Exact(bal3d)": {**cap_base},
        "Ours-Exact(j_aligned)": {
            **cap_base,
            "metric_weights": [0.25, 0.25, 0.25, 0.25, 0.0],
            "score_scales": j_scales,
        },
        "Ours(bal3d)": {**ptr_base},
        "Ours(j_aligned)": {
            **ptr_base,
            "metric_weights": [0.25, 0.25, 0.25, 0.25, 0.0],
            "score_scales": j_scales,
        },
    }
    return methods


def _render_markdown_tables(results: dict[str, dict[str, dict]]) -> str:
    lines = ["# 外部 SOTA 方法与我方协同进化系统统一对比报告", ""]
    for suite_name, methods in results.items():
        lines.append(f"## {suite_name}")
        lines.append("")
        lines.append("| Method | SR (%) | CF-SR (%) | CR (%) | TSR (%) | PL (m) | PT (s) | EC (N·s) | Sm (rad²) | J | IT (ms/dec) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m, s in methods.items():
            pl = f"{s['success_path_length_mean']:.1f}" if s["success_path_length_mean"] is not None else "N/A"
            pt = f"{s['success_elapsed_time_mean']:.1f}" if s["success_elapsed_time_mean"] is not None else "N/A"
            ec = f"{s['success_energy_proxy_mean']:.0f}" if s["success_energy_proxy_mean"] is not None else "N/A"
            sm = f"{s['success_path_smoothness_mean']:.2f}" if s["success_path_smoothness_mean"] is not None else "N/A"
            jv = f"{s['success_actual_cost_mean']:.3f}" if s["success_actual_cost_mean"] is not None else "N/A"
            it = f"{s['seconds_per_decision']*1000:.2f}" if s["seconds_per_decision"] is not None else "N/A"
            lines.append(
                f"| {m} | {s['success_rate']*100:.1f} | {s['collision_free_success_rate']*100:.1f} | "
                f"{s['collision_rate']*100:.1f} | {s['tsr']*100:.1f} | {pl} | {pt} | {ec} | {sm} | {jv} | {it} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="外部 SOTA 对比评测（主表 N=8 + 扩展表 N=10/12/15）")
    parser.add_argument("--controller", required=True, type=Path, help="所有方法共享的最优底层控制器 best.pt")
    parser.add_argument("--capability-model", required=True, type=Path)
    parser.add_argument("--pointer-model", required=True, type=Path)
    parser.add_argument("--external-models-dir", type=Path, default=Path(DEFAULT_EXTERNAL_MODELS_DIR))
    parser.add_argument("--calibration", type=Path, default=Path(DEFAULT_CALIBRATION))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--skip-large-scale", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    ctrl_path = str(project_path(args.controller).resolve())
    cap_path = project_path(args.capability_model).resolve()
    ptr_path = project_path(args.pointer_model).resolve()
    ext_dir = project_path(args.external_models_dir).resolve()
    out_dir = project_path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cost_ref = _load_cost_reference(args.calibration)

    all_methods = build_method_configs(
        cap_model_path=cap_path,
        ptr_model_path=ptr_path,
        ext_models_dir=ext_dir,
        cost_ref=cost_ref,
        device=args.device,
    )

    main_method_order = [
        "GA",
        "LKH-3",
        "ACO+A*",
        "SFF*",
        "AM",
        "POMO",
        "NAR4TSP",
        "GRL-EF",
        "GRL-EF(Oracle)",
        "Ours-Greedy(bal3d)",
        "Ours-Exact(bal3d)",
        "Ours-Exact(j_aligned)",
        "Ours(bal3d)",
        "Ours(j_aligned)",
    ]
    scale_method_order = [
        "LKH-3",
        "POMO",
        "GRL-EF",
        "Ours-Greedy(bal3d)",
        "Ours(bal3d)",
        "Ours(j_aligned)",
    ]

    suite_jobs_spec: list[tuple[str, str, list[str]]] = [
        ("structured_8", str(project_path(DEFAULT_STRUCT8_SUITE).resolve()), main_method_order),
        ("random_8", str(project_path(DEFAULT_RANDOM8_SUITE).resolve()), main_method_order),
    ]
    if not args.skip_large_scale:
        scale_paths = _ensure_large_scale_suites()
        for s_key in ("scale_10", "scale_12", "scale_15"):
            suite_jobs_spec.append((s_key, scale_paths[s_key], scale_method_order))

    jobs = []
    results: dict[str, dict[str, dict]] = {}
    for sname, spath, m_list in suite_jobs_spec:
        results[sname] = {}
        for m_name in m_list:
            edir = out_dir / "evaluations" / sname / m_name
            jobs.append(
                (sname, m_name, ctrl_path, spath, str(edir), copy.deepcopy(all_methods[m_name]), cost_ref, args.device, bool(args.resume))
            )

    max_w = 2 if str(args.device).startswith("cuda") else 4
    workers = min(max(1, int(args.workers)), max_w)
    if workers == 1:
        for job in jobs:
            sn, mn, summ = _eval_worker(job)
            results[sn][mn] = summ
            print(
                f"[{sn:12s}] {mn:22s} | SR={summ['success_rate']*100:5.1f}% CF={summ['collision_free_success_rate']*100:5.1f}% "
                f"PL={summ['success_path_length_mean'] or 0:6.1f} PT={summ['success_elapsed_time_mean'] or 0:5.1f} "
                f"J={summ['success_actual_cost_mean'] or 0:.3f} IT={(summ['seconds_per_decision'] or 0)*1000:6.2f}ms",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for sn, mn, summ in ex.map(_eval_worker, jobs):
                results[sn][mn] = summ
                print(
                    f"[{sn:12s}] {mn:22s} | SR={summ['success_rate']*100:5.1f}% CF={summ['collision_free_success_rate']*100:5.1f}% "
                    f"PL={summ['success_path_length_mean'] or 0:6.1f} PT={summ['success_elapsed_time_mean'] or 0:5.1f} "
                    f"J={summ['success_actual_cost_mean'] or 0:.3f} IT={(summ['seconds_per_decision'] or 0)*1000:6.2f}ms",
                    flush=True,
                )

    # 按既定方法顺序整理输出
    ordered_results = {}
    for sname, _, m_list in suite_jobs_spec:
        ordered_results[sname] = {m: results[sname][m] for m in m_list if m in results[sname]}

    report = {
        "controller": ctrl_path,
        "capability_model": str(cap_path),
        "pointer_model": str(ptr_path),
        "external_models_dir": str(ext_dir),
        "suites": ordered_results,
    }
    write_json(out_dir / "external_sota_report.json", report)
    (out_dir / "external_sota_tables.md").write_text(_render_markdown_tables(ordered_results), encoding="utf-8")
    print(f"\n完整报告已保存至：{out_dir / 'external_sota_tables.md'}", flush=True)
    return report


if __name__ == "__main__":
    main()
