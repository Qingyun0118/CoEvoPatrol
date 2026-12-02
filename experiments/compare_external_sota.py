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
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from Decision.capability.features import SAFETY_MARGIN_D0, compute_leg_safety, compute_trajectory_safety
from Decision.capability.model import CapabilityEnsemble
from Decision.external import LIU_ROLLOUT_STRATEGY
from evaluator import _run_episode, evaluate_suite, summarize_records
from experiments.capability_stage_c.evaluate_stage_c import _ensure_large_scale_suites
from experiments.eval_fingerprint import (
    invalidate_eval_fingerprint,
    can_resume_eval,
    compute_eval_fingerprint,
    write_eval_fingerprint,
)
from experiments.scoring import METRICS, actual_cost, resolve_cost_reference
from runtime import build_env, load_checkpoint, project_path, write_json

DEFAULT_RANDOM8_SUITE = "Results/shared_scenes/dynamic_v1/full/core/random_dynamic_8.json"
DEFAULT_STRUCT8_SUITE = "Results/shared_scenes/dynamic_v1/full/structured/structured_dynamic_8.json"
DEFAULT_CALIBRATION = "Results/decision_calibration/pi_a_20_8.json"
DEFAULT_EXTERNAL_MODELS_DIR = "Results/external_baselines/models"
TD3_ROLLOUT_METHOD = "GRL-EF(TD3-rollout)"


def _load_cost_reference(calibration_path: str | Path) -> dict:
    cal = json.loads(project_path(calibration_path).read_text(encoding="utf-8"))
    return resolve_cost_reference({"weights": [0.25, 0.25, 0.25, 0.25], "scales": cal["scales"]})


def _rank_td3_rollouts(env, agent, encoder, cost_ref, routes):
    """从同一个决策状态仿真每条不同的候选顺序，包含唯一返航段（在 t0 冻结非平稳域，严禁泄露未来海况）。"""
    before = {key: getattr(env, key) for key in METRICS}
    candidates = []
    for route in dict.fromkeys(routes):
        def next_target(context):
            return next((index for index in route if not context["visited"][index]), -1)

        fork, obs, info = env.fork_for_rollout(next_target, freeze_domain_at_current_time=True)
        try:
            while info["termination_reason"] is None:
                action = agent.act(encoder(obs), deterministic=True)
                obs, _, _, _, info = fork.step(action)
        finally:
            fork.close()

        metrics = {key: info[key] - before[key] for key in METRICS}
        candidates.append({
            "planned_sequence": [*route, -1],
            "success": info["success"],
            "collision": info["collision"],
            "collision_steps": info["collision_steps"],
            "num_visited": info["num_visited"],
            "termination_reason": info["termination_reason"],
            "control_steps": info["step_count"] - env.step_count,
            "actual_cost": actual_cost(metrics, cost_ref),
            **metrics,
        })

    def selection_key(index):
        run = candidates[index]
        return (not run["success"], not (run["success"] and not run["collision"]),
                -run["num_visited"], run["actual_cost"])

    return {
        "num_generated": len(routes),
        "candidates": candidates,
        "winner_index": min(range(len(candidates)), key=selection_key),
    }


def _bind_td3_rollout_ranker(agent, encoder, cost_ref, env):
    """仅由独立评估器向选序器绑定共享控制器的因果仿真重排入口（及 t0 全图流场 Simpson 回调）。"""
    env.target_selector.rollout_ranker = partial(_rank_td3_rollouts, env, agent, encoder, cost_ref)
    if (
        hasattr(env.target_selector, "set_oracle_flow_fn")
        and env.target_selector.config.get("oracle_current")
    ):
        env.target_selector.set_oracle_flow_fn(
            lambda x, y, _e=env: _e.get_current_velocity(x, y, t=float(_e.elapsed_time))
        )


def _compute_episode_safety(
    traj_xy: np.ndarray,
    scene: dict,
    boat_r: float,
    *,
    dt: float = 0.05,
    d0: float = SAFETY_MARGIN_D0,
) -> tuple[float, float, bool]:
    """计算整条轨迹的安全惩罚与最小表面净空；若场景含动态漂移障碍则逐子步按实时障碍位置计算。"""
    return compute_trajectory_safety(traj_xy, scene, boat_r, dt=dt, d0=d0)


def _summarize_records(eval_dir: Path, records: list[dict], summary: dict, cost_ref: dict | None = None) -> dict:
    s_succ, mc_succ, j_succ = [], [], []
    default_boat_r = float(np.hypot(5.0, 2.5) / 2.0)
    for rec in records:
        if cost_ref is not None:
            rec["actual_cost"] = actual_cost(rec, cost_ref)
        traj_rel = rec.get("trajectory_file")
        if traj_rel:
            npz_path = eval_dir / traj_rel
            if npz_path.is_file():
                traj = np.load(npz_path)["trajectory"]
                boat_r = float(rec.get("scene", {}).get("boat_radius", default_boat_r))
                s_h, mc, _ = _compute_episode_safety(
                    traj[:, :2], rec["scene"], boat_r, dt=0.05, d0=SAFETY_MARGIN_D0
                )
                rec["safety_hinge10"] = float(s_h)
                rec["min_clear"] = float(mc)
        if rec["success"]:
            if cost_ref is not None and "actual_cost" in rec:
                j_succ.append(float(rec["actual_cost"]))
            if "safety_hinge10" in rec:
                s_succ.append(float(rec["safety_hinge10"]))
            if "min_clear" in rec:
                mc_succ.append(float(rec["min_clear"]))

    dec_sum = summary.get("decision") or {}
    sec_per_dec = dec_sum.get("seconds_per_decision")
    dec_num_ep = dec_sum.get("num_episodes") or summary.get("num_episodes")
    total_plan_sec = dec_sum.get("planning_seconds")
    if total_plan_sec is not None and dec_num_ep:
        sec_per_ep = float(total_plan_sec) / float(dec_num_ep)
    else:
        sec_per_ep = dec_sum.get("planning_seconds_mean")
    dec_per_ep = (
        float(dec_sum["decision_count"]) / float(dec_num_ep)
        if "decision_count" in dec_sum and dec_num_ep
        else None
    )
    # 逐回合按各自真实途径点数计算访问比例再求均值，避免混合规模套件（如 8 点 + 12 点）访问率超过 100%
    if records and all("num_visited" in rec for rec in records):
        per_ep_tsr = []
        for rec in records:
            sc = rec.get("scene") or {}
            n_wp = int(sc["num_waypoints"]) if "num_waypoints" in sc else len(sc.get("waypoints", []))
            per_ep_tsr.append(min(1.0, float(rec["num_visited"]) / float(max(1, n_wp))))
        tsr = float(np.mean(per_ep_tsr))
    elif records:
        sc0 = records[0].get("scene") or {}
        n_wp = int(sc0["num_waypoints"]) if "num_waypoints" in sc0 else max(1, len(sc0.get("waypoints", [])))
        tsr = min(1.0, float(summary["num_visited_mean"]) / float(max(1, n_wp)))
    else:
        tsr = 0.0

    # 若为 structured_8，按 order / turn / detour 分组统计（同时兼容 category 字段与 case_id 前缀）
    def _rec_category(r: dict) -> str | None:
        if r.get("category"):
            return str(r["category"])
        cid = str(r.get("case_id") or "")
        for cat in ("order", "turn", "detour"):
            if cid.startswith(cat):
                return cat
        return None

    subgroups = {}
    if records and any(_rec_category(r) is not None for r in records):
        for cat in ("order", "turn", "detour"):
            sub = [r for r in records if _rec_category(r) == cat]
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
                "path_smoothness": float(np.mean([r["path_smoothness"] for r in sub_succ])) if sub_succ else None,
                "min_clear": (
                    float(np.mean([r["min_clear"] for r in sub_succ if "min_clear" in r]))
                    if any("min_clear" in r for r in sub_succ)
                    else None
                ),
                "actual_cost": (
                    float(np.mean([r["actual_cost"] for r in sub_succ if "actual_cost" in r]))
                    if cost_ref is not None and any("actual_cost" in r for r in sub_succ)
                    else None
                ),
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
        "decisions_per_episode": dec_per_ep,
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
    fp = compute_eval_fingerprint(ckpt_path, suite_path, decision_cfg, cost_ref)
    if resume and can_resume_eval(eval_dir, fp):
        summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
        records = json.loads((eval_dir / "episodes.json").read_text(encoding="utf-8"))
        return suite_name, method_name, _summarize_records(eval_dir, records, summary, cost_ref)

    suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    agent, encoder, _ = load_checkpoint(ckpt_path, device=device)

    invalidate_eval_fingerprint(eval_dir)
    if decision_cfg.get("strategy") == "ext_liu_gat_pomo_oracle":
        summary, records = _evaluate_oracle_liu_suite(agent, encoder, suite, eval_dir, decision_cfg, cost_ref)
    else:
        prepare_env = (partial(_bind_td3_rollout_ranker, agent, encoder, cost_ref)
                       if decision_cfg.get("strategy") == LIU_ROLLOUT_STRATEGY else None)
        summary, records = evaluate_suite(
            agent,
            encoder,
            suite,
            output_dir=eval_dir,
            save_trajectories=True,
            decision_config=decision_cfg,
            cost_reference=cost_ref,
            prepare_env=prepare_env,
        )
    write_eval_fingerprint(eval_dir, fp)
    return suite_name, method_name, _summarize_records(eval_dir, records, summary, cost_ref)


def build_method_configs(
    *,
    cap_model_path: Path,
    ptr_model_path: Path,
    ext_models_dir: Path,
    cost_ref: dict,
    device: str,
    collision_threshold: float | None = 0.15,
    reach_threshold: float | None = 0.45,
    min_clear_threshold: float | None = -0.5,
    grl_ef_rollout_model: Path | None = None,
    external_replan_mode: str = "closed_loop",
) -> dict[str, dict]:
    """构建主表与扩展表全部外部基线及我方方法配置。"""
    ens = CapabilityEnsemble.load(cap_model_path, device="cpu")
    cost_means = list(
        ens.metadata.get(
            "planning_score_scales",
            ens.metadata.get("cost_means", [104.0, 35.0, 61000.0, 1.1, 225.0]),
        )
    )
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
        "collision_threshold": collision_threshold,
        "reach_threshold": reach_threshold,
        "min_clear_threshold": min_clear_threshold,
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
        "collision_threshold": collision_threshold,
        "reach_threshold": reach_threshold,
        "min_clear_threshold": min_clear_threshold,
        "reach_penalty_weight": 2.0,
        "collision_penalty_weight": 1.0,
        "score_scales": cost_means,
        "metric_weights": None,
    }

    methods: dict[str, dict] = {
        # --- 传统启发式 / 运筹优化类 ---
        "GA": {"strategy": "ext_ga", "version": 1, "replan_mode": external_replan_mode, "seed": 0},
        "ATSP-k-opt (LKH-style)": {
            "strategy": "ext_lkh3",
            "version": 1,
            "replan_mode": external_replan_mode,
            "seed": 0,
        },
        "ACO+A*": {"strategy": "ext_aco_astar", "version": 1, "replan_mode": external_replan_mode, "seed": 0},
        "SFF*": {"strategy": "ext_sff", "version": 1, "replan_mode": external_replan_mode, "seed": 0},
        # --- 神经组合优化类 ---
        "AM": {
            "strategy": "ext_am",
            "version": 1,
            "model_path": str((ext_models_dir / "am.pt").resolve()),
            "device": device,
            "num_samples": 1,
            "replan_mode": external_replan_mode,
        },
        "POMO": {
            "strategy": "ext_pomo",
            "version": 1,
            "model_path": str((ext_models_dir / "pomo.pt").resolve()),
            "device": device,
            "num_samples": 32,
            "replan_mode": external_replan_mode,
        },
        "NAR4TSP": {
            "strategy": "ext_nar4tsp",
            "version": 1,
            "model_path": str((ext_models_dir / "nar4tsp.pt").resolve()),
            "device": device,
            "num_samples": 1,
            "replan_mode": external_replan_mode,
        },
        "GRL-EF": {
            "strategy": "ext_liu_gat_pomo",
            "version": 1,
            "model_path": str((ext_models_dir / "liu_gat_pomo.pt").resolve()),
            "device": device,
            "num_samples": 32,
            "replan_mode": external_replan_mode,
        },
        "GRL-EF(Oracle)": {
            "strategy": "ext_liu_gat_pomo_oracle",
            "version": 1,
            "model_path": str((ext_models_dir / "liu_gat_pomo.pt").resolve()),
            "device": device,
            "num_samples": 32,
            "oracle_current": True,
            "replan_mode": external_replan_mode,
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
    simpson_default = ext_models_dir / "liu_gat_pomo_simpson.pt"
    rollout_model = (
        grl_ef_rollout_model
        if grl_ef_rollout_model is not None
        else (simpson_default if simpson_default.is_file() else ext_models_dir / "liu_gat_pomo.pt")
    )
    methods[TD3_ROLLOUT_METHOD] = {
        **methods["GRL-EF"],
        "strategy": LIU_ROLLOUT_STRATEGY,
        "model_path": str(rollout_model.resolve()),
        "oracle_current": True,
        "replan_mode": "open_loop",
        "stochastic_sampling": True,
    }
    return methods


def _render_markdown_tables(results: dict[str, dict[str, dict]]) -> str:
    lines = [
        "# 外部 SOTA 方法与我方协同进化系统统一对比报告",
        "",
        "> 口径说明：`IT/ep (s)` 为单回合累计高层决策耗时（闭环方法累计全回合全部重规划次数，开环方法计入出发前单次规划耗时）；`IT/dec (ms)` 为单次决策平均耗时。",
        "",
    ]
    for suite_name, methods in results.items():
        lines.append(f"## {suite_name}")
        lines.append("")
        lines.append(
            "| Method | SR (%) | CF-SR (%) | CR (%) | TSR (%) | PL (m) | PT (s) | EC (N·s) | Sm (rad²) | J | IT/ep (s) | IT/dec (ms) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m, s in methods.items():
            pl = f"{s['success_path_length_mean']:.1f}" if s["success_path_length_mean"] is not None else "N/A"
            pt = f"{s['success_elapsed_time_mean']:.1f}" if s["success_elapsed_time_mean"] is not None else "N/A"
            ec = f"{s['success_energy_proxy_mean']:.0f}" if s["success_energy_proxy_mean"] is not None else "N/A"
            sm = f"{s['success_path_smoothness_mean']:.2f}" if s["success_path_smoothness_mean"] is not None else "N/A"
            jv = f"{s['success_actual_cost_mean']:.3f}" if s["success_actual_cost_mean"] is not None else "N/A"
            it_ep = (
                f"{s['planning_seconds_per_episode']:.4f}"
                if s.get("planning_seconds_per_episode") is not None
                else "N/A"
            )
            it_dec = (
                f"{s['seconds_per_decision']*1000:.2f}"
                if s.get("seconds_per_decision") is not None
                else "N/A"
            )
            lines.append(
                f"| {m} | {s['success_rate']*100:.1f} | {s['collision_free_success_rate']*100:.1f} | "
                f"{s['collision_rate']*100:.1f} | {s['tsr']*100:.1f} | {pl} | {pt} | {ec} | {sm} | {jv} | {it_ep} | {it_dec} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="外部 SOTA 对比评测（主表 N=8 + 扩展表 N=10/12/15）")
    parser.add_argument("--controller", required=True, type=Path, help="所有方法共享的最优底层控制器 best.pt")
    parser.add_argument("--capability-model", required=True, type=Path)
    parser.add_argument("--pointer-model", required=True, type=Path)
    parser.add_argument("--external-models-dir", type=Path, default=Path(DEFAULT_EXTERNAL_MODELS_DIR))
    parser.add_argument("--grl-ef-rollout-model", type=Path, default=None, help="显式指定 GRL-EF(TD3-rollout) 权重路径")
    parser.add_argument("--calibration", type=Path, default=Path(DEFAULT_CALIBRATION))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--methods", nargs="+", help=f"只运行指定对照行，可选择 '{TD3_ROLLOUT_METHOD}'")
    parser.add_argument(
        "--external-replan-mode",
        choices=("closed_loop", "open_loop"),
        default="closed_loop",
        help="外部基线重规划模式：closed_loop（到点重规划）或 open_loop（按原论文出发前一次性规划）",
    )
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

    ctrl_meta = torch.load(ctrl_path, map_location="cpu", weights_only=True).get("metadata", {})
    ctrl_dec = ctrl_meta.get("decision") or {}
    grl_rollout_path = (
        project_path(args.grl_ef_rollout_model).resolve()
        if args.grl_ef_rollout_model is not None
        else None
    )
    all_methods = build_method_configs(
        cap_model_path=cap_path,
        ptr_model_path=ptr_path,
        ext_models_dir=ext_dir,
        cost_ref=cost_ref,
        device=args.device,
        collision_threshold=ctrl_dec.get("collision_threshold", 0.15),
        reach_threshold=ctrl_dec.get("reach_threshold", 0.45),
        min_clear_threshold=ctrl_dec.get("min_clear_threshold", -0.5),
        grl_ef_rollout_model=grl_rollout_path,
        external_replan_mode=args.external_replan_mode,
    )

    main_method_order = [
        "GA",
        "ATSP-k-opt (LKH-style)",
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
        "ATSP-k-opt (LKH-style)",
        "POMO",
        "GRL-EF",
        "Ours-Greedy(bal3d)",
        "Ours(bal3d)",
        "Ours(j_aligned)",
    ]
    if args.methods is not None:
        unknown = [name for name in args.methods if name not in all_methods]
        if unknown:
            parser.error(f"未知对照方法：{', '.join(unknown)}")
        main_method_order = list(dict.fromkeys(args.methods))
        scale_method_order = [name for name in main_method_order
                              if name in scale_method_order or name == TD3_ROLLOUT_METHOD]

    suite_jobs_spec: list[tuple[str, str, list[str]]] = [
        ("structured_8", str(project_path(DEFAULT_STRUCT8_SUITE).resolve()), main_method_order),
        ("random_8", str(project_path(DEFAULT_RANDOM8_SUITE).resolve()), main_method_order),
    ]
    if not args.skip_large_scale and scale_method_order:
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
                f"J={summ['success_actual_cost_mean'] or 0:.3f} IT/ep={summ.get('planning_seconds_per_episode') or 0:.4f}s "
                f"IT/dec={(summ['seconds_per_decision'] or 0)*1000:6.2f}ms",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for sn, mn, summ in ex.map(_eval_worker, jobs):
                results[sn][mn] = summ
                print(
                    f"[{sn:12s}] {mn:22s} | SR={summ['success_rate']*100:5.1f}% CF={summ['collision_free_success_rate']*100:5.1f}% "
                    f"PL={summ['success_path_length_mean'] or 0:6.1f} PT={summ['success_elapsed_time_mean'] or 0:5.1f} "
                    f"J={summ['success_actual_cost_mean'] or 0:.3f} IT/ep={summ.get('planning_seconds_per_episode') or 0:.4f}s "
                    f"IT/dec={(summ['seconds_per_decision'] or 0)*1000:6.2f}ms",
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
