"""非平稳时空海洋演化与部署期决策–控制在线双向协同进化统一评测入口。

支持四套完整论文评测协议（全部遵循 No-Retuning 纪律与 Common Random Numbers）：
  1. static   : 静态回归验证（验证无漂移时自动保守休眠，零性能回退）；
  2. main     : 纯时空海洋演化主表（Gradual / Sudden / Joint / Recurrent），
                同时包含开环一次性基线（LKH-3 / POMO / GRL-EF†）、公平强化闭环重规划基线
                （LKH-3 Replan / POMO Replan / Offline CoEvo）以及在线双向协同进化与单边消融；
  3. ood      : 10 种异质极端非平稳与动力学/感知耦合 OOD 压力表（零重调参）；
  4. continual: 长时连续部署多航次往复实验（keep_online_state=True），专门量化持续适应增益与旧域遗忘。

用法示例：
  python -m experiments.nonstationary.evaluate_nonstationary --mode smoke --suites main ood continual
  python -m experiments.nonstationary.evaluate_nonstationary --mode full --suites all --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from functools import partial
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from Decision.capability.features import SAFETY_MARGIN_D0, compute_leg_safety
from Decision.capability.model import CapabilityEnsemble
from Decision.external import LIU_ROLLOUT_STRATEGY
from Decision.heuristic import make_selector
from OnlineEvo.control_adapter import OnlineControlAdapter
from OnlineEvo.decision_evolver import OnlineDecisionEvolver
from evaluator import evaluate_suite
from experiments.compare_external_sota import (
    DEFAULT_CALIBRATION,
    DEFAULT_RANDOM8_SUITE,
    DEFAULT_STRUCT8_SUITE,
    _load_cost_reference,
    _summarize_records,
)
from experiments.scoring import METRICS, actual_cost
from runtime import load_checkpoint, project_path, resolve_decision_config, write_json

from .suites import (
    DEFAULT_SUITE_ROOT,
    MAIN_MARINE_PATTERNS,
    ensure_continual_patrol_suites,
    ensure_main_marine_suites,
    ensure_ood_suite,
)


DEFAULT_COEVO_RUN_MODELS = (
    "Results/clean_v2/inloop_coevo_astar_free/TD3/pi1_capability_tour_coevo/"
    "20261122_005224_401764/closed/seed_0/models"
)
DEFAULT_CONTROLLER = f"{DEFAULT_COEVO_RUN_MODELS}/best.pt"
DEFAULT_CAP_MODEL = f"{DEFAULT_COEVO_RUN_MODELS}/capability_best.pt"
DEFAULT_PTR_MODEL = f"{DEFAULT_COEVO_RUN_MODELS}/pointer_best.pt"
DEFAULT_EXT_MODELS_DIR = "Results/clean_v2/external_models"
DEFAULT_OUT_ROOT = "Results/nonstationary_coevo"


def _rank_td3_rollouts_causal(env, agent, encoder, cost_ref, routes):
    """公平因果开环仿真重排：在决策时刻 t0 冻结非平稳域，不泄露未来演化信息。"""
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
            "actual_cost": actual_cost(metrics, cost_ref) if cost_ref is not None else float(metrics["path_length"]),
            **metrics,
        })

    def selection_key(index):
        run = candidates[index]
        if cost_ref is None:
            return (
                not (run["success"] and not run["collision"]),
                not run["success"],
                -run["num_visited"],
                run["path_length"],
            )
        return (
            not run["success"],
            not (run["success"] and not run["collision"]),
            -run["num_visited"],
            run["actual_cost"],
        )

    return {
        "num_generated": len(routes),
        "candidates": candidates,
        "winner_index": min(range(len(candidates)), key=selection_key),
    }


def _bind_causal_grlef_ranker(agent, encoder, cost_ref, env):
    """为 GRL-EF† 绑定因果冻结 t0 域的仿真重排器及 t0 全图流场查询。"""
    env.target_selector.rollout_ranker = partial(_rank_td3_rollouts_causal, env, agent, encoder, cost_ref)
    if hasattr(env.target_selector, "set_oracle_flow_fn") and env.target_selector.config.get("oracle_current"):
        # t0 时刻全图流场（不偷看未来 t > t0 的时变演化）
        env.target_selector.set_oracle_flow_fn(
            lambda x, y, _e=env: _e.get_current_velocity(x, y, t=float(_e.elapsed_time))
        )


def build_nonstationary_method_specs(
    *,
    cap_model_path: Path,
    ptr_model_path: Path,
    ext_models_dir: Path,
    cost_ref: dict,
    device: str = "cpu",
    include_heavy_grlef: bool = True,
    include_ablations: bool = True,
) -> dict[str, dict[str, Any]]:
    """构造所有对比方法与消融配置（所有在线变体共享一套零重调参固定超参）。"""
    ens = CapabilityEnsemble.load(cap_model_path, device="cpu")
    cost_means = list(
        ens.metadata.get(
            "planning_score_scales",
            ens.metadata.get("cost_means", [104.0, 35.0, 61000.0, 1.1, 225.0]),
        )
    )
    j_scales = list(cost_ref["scales"]) + [float(cost_means[4])]

    ptr_j_base = {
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
        "collision_threshold": 0.15,
        "reach_threshold": 0.45,
        "min_clear_threshold": -0.5,
        "cost_kappa": 0.25,
        "reach_penalty_weight": 2.0,
        "collision_penalty_weight": 1.0,
        "score_scales": j_scales,
        "metric_weights": [0.25, 0.25, 0.25, 0.25, 0.0],
    }

    pomo_path = ext_models_dir / "pomo.pt"
    grl_simpson_path = ext_models_dir / "liu_gat_pomo_simpson.pt"
    grl_base_path = ext_models_dir / "liu_gat_pomo.pt"
    grl_path = grl_simpson_path if grl_simpson_path.is_file() else grl_base_path

    specs: dict[str, dict[str, Any]] = {}

    # --- A 档：原版开环一次性规划外部基线 ---
    specs["LKH-3 (Open)"] = {
        "decision_cfg": {"strategy": "ext_lkh3", "replan_mode": "open_loop", "seed": 0},
        "online_control": None,
        "online_decision": None,
    }
    if pomo_path.is_file():
        specs["POMO (Open)"] = {
            "decision_cfg": {
                "strategy": "ext_pomo",
                "model_path": str(pomo_path.resolve()),
                "device": device,
                "num_samples": 32,
                "replan_mode": "open_loop",
                "seed": 0,
            },
            "online_control": None,
            "online_decision": None,
        }
    if include_heavy_grlef and grl_path.is_file():
        specs["GRL-EF† (Open)"] = {
            "decision_cfg": {
                "strategy": LIU_ROLLOUT_STRATEGY,
                "model_path": str(grl_path.resolve()),
                "device": device,
                "num_samples": 32,
                "oracle_current": True,
                "replan_mode": "open_loop",
                "stochastic_sampling": True,
                "seed": 0,
            },
            "online_control": None,
            "online_decision": None,
            "grlef_rollout": True,
        }

    # --- B 档：公平强化的闭环到点重规划基线 ---
    specs["LKH-3 (Replan)"] = {
        "decision_cfg": {"strategy": "ext_lkh3", "replan_mode": "closed_loop", "seed": 0},
        "online_control": None,
        "online_decision": None,
    }
    if pomo_path.is_file():
        specs["POMO (Replan)"] = {
            "decision_cfg": {
                "strategy": "ext_pomo",
                "model_path": str(pomo_path.resolve()),
                "device": device,
                "num_samples": 32,
                "replan_mode": "closed_loop",
                "seed": 0,
            },
            "online_control": None,
            "online_decision": None,
        }
    specs["Offline CoEvo (Source Only)"] = {
        "decision_cfg": copy.deepcopy(ptr_j_base),
        "online_control": None,
        "online_decision": None,
    }

    # --- C 档：部署期在线演化对比与我方双向协同进化 ---
    specs["Direct Online Fine-tune"] = {
        "decision_cfg": copy.deepcopy(ptr_j_base),
        "online_control": {"enabled": True, "mode": "direct_finetune"},
        "online_decision": {"enabled": True, "mode": "direct_finetune", "midleg_replan": False},
    }
    specs["Control-Only Online"] = {
        "decision_cfg": copy.deepcopy(ptr_j_base),
        "online_control": {"enabled": True, "mode": "campe_coevo"},
        "online_decision": None,
    }
    specs["Decision-Only Online"] = {
        "decision_cfg": copy.deepcopy(ptr_j_base),
        "online_control": None,
        "online_decision": {"enabled": True, "mode": "campe_coevo", "use_control_coupling": False, "midleg_replan": False},
    }
    specs["CoEvo-Online (Arrival)"] = {
        "decision_cfg": copy.deepcopy(ptr_j_base),
        "online_control": {"enabled": True, "mode": "campe_coevo"},
        "online_decision": {"enabled": True, "mode": "campe_coevo", "midleg_replan": False},
    }
    specs["CoEvo-Online (+MidLeg)"] = {
        "decision_cfg": copy.deepcopy(ptr_j_base),
        "online_control": {"enabled": True, "mode": "campe_coevo"},
        "online_decision": {"enabled": True, "mode": "campe_coevo", "midleg_replan": True},
    }

    if include_ablations:
        specs["Abl: w/o Ctrl→Dec Coupling"] = {
            "decision_cfg": copy.deepcopy(ptr_j_base),
            "online_control": {"enabled": True, "mode": "campe_coevo"},
            "online_decision": {"enabled": True, "mode": "campe_coevo", "use_control_coupling": False, "midleg_replan": False},
        }
        specs["Abl: w/o Temporal Decay"] = {
            "decision_cfg": copy.deepcopy(ptr_j_base),
            "online_control": {"enabled": True, "mode": "campe_coevo"},
            "online_decision": {"enabled": True, "mode": "campe_coevo", "use_temporal_flow_decay": False, "midleg_replan": False},
        }
        specs["Abl: w/o Anchor"] = {
            "decision_cfg": copy.deepcopy(ptr_j_base),
            "online_control": {"enabled": True, "mode": "campe_coevo", "use_anchor": False},
            "online_decision": {"enabled": True, "mode": "campe_coevo", "use_anchor": False, "midleg_replan": False},
        }
        specs["Abl: w/o Safety Rollout"] = {
            "decision_cfg": copy.deepcopy(ptr_j_base),
            "online_control": {"enabled": True, "mode": "campe_coevo", "use_safety_rollout": False},
            "online_decision": {"enabled": True, "mode": "campe_coevo", "midleg_replan": False},
        }

    return specs


def _run_method_on_suite(
    *,
    suite_path: Path,
    method_name: str,
    spec: dict[str, Any],
    ckpt_path: Path,
    cost_ref: dict,
    eval_dir: Path,
    device: str = "cpu",
    keep_online_state: bool = False,
    save_trajectories: bool = False,
) -> tuple[dict, list[dict]]:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    base_agent, encoder, _ = load_checkpoint(ckpt_path, device=device)

    online_ctrl_cfg = spec.get("online_control")
    online_dec_cfg = spec.get("online_decision")
    if online_ctrl_cfg is not None:
        agent = OnlineControlAdapter(base_agent, encoder=encoder, config=online_ctrl_cfg)
        telemetry_fn = agent.telemetry
    else:
        agent = base_agent
        telemetry_fn = None

    # 共享同一个 OnlineDecisionEvolver 实例（连续部署模式下跨回合保留校准状态；主评测模式下每回合重置）
    dec_cfg = spec["decision_cfg"]
    shared_evolver = None
    if online_dec_cfg is not None:
        base_selector = make_selector(resolve_decision_config(dec_cfg))
        shared_evolver = OnlineDecisionEvolver(base_selector, config=online_dec_cfg, telemetry_fn=telemetry_fn)
        shared_evolver.keep_state_on_reset = bool(keep_online_state)

    def _prepare_env(env):
        if shared_evolver is not None:
            env.target_selector = shared_evolver
            env.allow_midleg_replan = bool(online_dec_cfg.get("midleg_replan", False))
        elif spec.get("grlef_rollout"):
            _bind_causal_grlef_ranker(base_agent, encoder, cost_ref, env)

    summary, records = evaluate_suite(
        agent,
        encoder,
        suite,
        output_dir=eval_dir,
        save_trajectories=save_trajectories,
        decision_config=None if shared_evolver is not None else dec_cfg,
        cost_reference=cost_ref,
        prepare_env=_prepare_env,
        keep_online_state=keep_online_state,
    )
    # 补充 suite case 元数据（category / stage_tag）并回写 episodes.json，便于 OOD 分组与连续部署遗忘统计
    for rec, case in zip(records, suite.get("cases", [])):
        for k in ("category", "stage_tag"):
            if k in case and k not in rec:
                rec[k] = case[k]
    write_json(eval_dir / "episodes.json", records)
    return summary, records


def _format_row_from_raw(raw: dict, records: list[dict]) -> dict:
    """将 _summarize_records 原始输出规整为论文汇总表口径（百分制 + 逐回合精确 TSR + 在线演化诊断）。"""
    tsr_vals = []
    for r in records:
        n_wp = max(1, len(r.get("scene", {}).get("waypoints", [])))
        tsr_vals.append(float(r["num_visited"]) / float(n_wp))
    tsr_pct = 100.0 * float(np.mean(tsr_vals)) if tsr_vals else 100.0 * float(raw["tsr"])
    row = {
        "num_episodes": int(raw["num_episodes"]),
        "sr": 100.0 * float(raw["success_rate"]),
        "cf_sr": 100.0 * float(raw["collision_free_success_rate"]),
        "cr": 100.0 * float(raw["collision_rate"]),
        "tsr": tsr_pct,
        "pl": raw.get("success_path_length_mean"),
        "pt": raw.get("success_elapsed_time_mean"),
        "ec": raw.get("success_energy_proxy_mean"),
        "sm": raw.get("success_path_smoothness_mean"),
        "j": raw.get("success_actual_cost_mean"),
        "it_ep": raw.get("planning_seconds_per_episode"),
        "it_dec_ms": (1000.0 * float(raw["seconds_per_decision"])) if raw.get("seconds_per_decision") is not None else None,
    }
    ctrl_sums = [r["online_control"] for r in records if "online_control" in r]
    if ctrl_sums:
        row["mean_drift"] = float(np.mean([c["mean_drift"] for c in ctrl_sums]))
        row["update_mag"] = float(np.mean([c["cumulative_update_norm"] for c in ctrl_sums]))
        row["non_source_ratio"] = float(np.mean([c["non_source_ratio"] for c in ctrl_sums]))
    else:
        row["mean_drift"] = 0.0
        row["update_mag"] = 0.0
        row["non_source_ratio"] = 0.0
    row["midleg_replan_mean"] = float(np.mean([r.get("midleg_replan_count", 0) for r in records]))
    return row


def _worker_job(job: tuple) -> tuple[str, str, dict, list[dict]]:
    suite_name, method_name, suite_path_str, spec, ckpt_path_str, cost_ref, eval_dir_str, device, keep_state, resume = job
    torch.set_num_threads(1)
    eval_dir = Path(eval_dir_str)
    sum_file = eval_dir / "summary.json"
    ep_file = eval_dir / "episodes.json"
    if resume and sum_file.is_file() and ep_file.is_file():
        summary = json.loads(sum_file.read_text(encoding="utf-8"))
        records = json.loads(ep_file.read_text(encoding="utf-8"))
    else:
        summary, records = _run_method_on_suite(
            suite_path=Path(suite_path_str),
            method_name=method_name,
            spec=spec,
            ckpt_path=Path(ckpt_path_str),
            cost_ref=cost_ref,
            eval_dir=eval_dir,
            device=device,
            keep_online_state=keep_state,
            save_trajectories=False,
        )
    raw = _summarize_records(eval_dir, records, summary, cost_ref)
    row = _format_row_from_raw(raw, records)
    return suite_name, method_name, row, records


def _format_table_md(title: str, rows: dict[str, dict]) -> str:
    lines = [
        f"## {title}",
        "",
        "| Method | SR (%) | CF-SR (%) | CR (%) | TSR (%) | PL (m) | PT (s) | EC (N·s) | Sm (rad²) | J | MidLeg | UpdMag | IT/ep (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for method, r in rows.items():
        def _f(v, fmt="{:.1f}"):
            return "-" if v is None else fmt.format(v)

        lines.append(
            f"| {method} | {_f(r['sr'])} | {_f(r['cf_sr'])} | {_f(r['cr'])} | {_f(r['tsr'])} | "
            f"{_f(r['pl'])} | {_f(r['pt'])} | {_f(r['ec'], '{:.0f}')} | {_f(r['sm'], '{:.2f}')} | "
            f"{_f(r['j'], '{:.3f}')} | {_f(r.get('midleg_replan_mean', 0.0), '{:.2f}')} | "
            f"{_f(r.get('update_mag', 0.0), '{:.2f}')} | {_f(r.get('it_ep'), '{:.3f}')} |"
        )
    lines.append("")
    return "\n".join(lines)


def _summarize_continual_tracks(track_records_by_method: dict[str, list[list[dict]]], cost_ref: dict) -> dict[str, dict]:
    """统计长时连续部署指标：非平稳阶段性能 + 旧域回归遗忘率（Old-Domain Forgetting）。"""
    out: dict[str, dict] = {}
    for method, tracks in track_records_by_method.items():
        init_j, ret_j, ns_j = [], [], []
        init_cf, ret_cf, ns_cf = [], [], []
        ns_sr, ret_sr = [], []
        upd_mags = []
        for recs in tracks:
            for r in recs:
                cat = r.get("category", "")
                cf = 100.0 if (r["success"] and not r["collision"]) else 0.0
                sr = 100.0 if r["success"] else 0.0
                j_val = float(actual_cost(r, cost_ref)) if r["success"] else None
                if "online_control" in r:
                    upd_mags.append(float(r["online_control"]["cumulative_update_norm"]))
                if cat == "nominal_init":
                    init_cf.append(cf)
                    if j_val is not None:
                        init_j.append(j_val)
                elif cat == "nominal_return":
                    ret_cf.append(cf)
                    ret_sr.append(sr)
                    if j_val is not None:
                        ret_j.append(j_val)
                else:
                    ns_cf.append(cf)
                    ns_sr.append(sr)
                    if j_val is not None:
                        ns_j.append(j_val)
        init_cf_m = float(np.mean(init_cf)) if init_cf else 0.0
        ret_cf_m = float(np.mean(ret_cf)) if ret_cf else 0.0
        init_j_m = float(np.mean(init_j)) if init_j else None
        ret_j_m = float(np.mean(ret_j)) if ret_j else None
        # 旧域遗忘：回到名义域后 CF-SR 下降与 J 上升的正向退化量
        forgetting_cf = max(0.0, init_cf_m - ret_cf_m)
        forgetting_j = max(0.0, ret_j_m - init_j_m) if (init_j_m is not None and ret_j_m is not None) else None
        out[method] = {
            "nonstationary_sr": float(np.mean(ns_sr)) if ns_sr else 0.0,
            "nonstationary_cf_sr": float(np.mean(ns_cf)) if ns_cf else 0.0,
            "nonstationary_j": float(np.mean(ns_j)) if ns_j else None,
            "nominal_init_cf_sr": init_cf_m,
            "nominal_return_cf_sr": ret_cf_m,
            "nominal_return_sr": float(np.mean(ret_sr)) if ret_sr else 0.0,
            "forgetting_cf_drop": forgetting_cf,
            "forgetting_j_increase": forgetting_j,
            "mean_update_mag": float(np.mean(upd_mags)) if upd_mags else 0.0,
        }
    return out


def _format_continual_md(stats: dict[str, dict]) -> str:
    lines = [
        "## Multi-Episode Continual Patrol (Cross-Episode Adaptation & Old-Domain Forgetting)",
        "",
        "| Method | NonStat SR (%) ↑ | NonStat CF-SR (%) ↑ | NonStat J ↓ | Nom-Init CF-SR (%) | Nom-Ret CF-SR (%) ↑ | Forget CF↓ (%) | Forget ΔJ ↓ | UpdMag |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for method, s in stats.items():
        def _f(v, fmt="{:.1f}"):
            return "-" if v is None else fmt.format(v)

        lines.append(
            f"| {method} | {_f(s['nonstationary_sr'])} | {_f(s['nonstationary_cf_sr'])} | "
            f"{_f(s['nonstationary_j'], '{:.3f}')} | {_f(s['nominal_init_cf_sr'])} | "
            f"{_f(s['nominal_return_cf_sr'])} | {_f(s['forgetting_cf_drop'])} | "
            f"{_f(s['forgetting_j_increase'], '{:.3f}')} | {_f(s['mean_update_mag'], '{:.2f}')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="非平稳时空海洋演化与在线双向协同进化统一对比评测")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["main"],
        choices=("static", "main", "ood", "continual", "ablation", "all"),
    )
    parser.add_argument("--controller", default=DEFAULT_CONTROLLER)
    parser.add_argument("--cap-model", default=DEFAULT_CAP_MODEL)
    parser.add_argument("--ptr-model", default=DEFAULT_PTR_MODEL)
    parser.add_argument("--ext-models-dir", default=DEFAULT_EXT_MODELS_DIR)
    parser.add_argument("--calibration", default=DEFAULT_CALIBRATION)
    parser.add_argument("--suite-root", default=DEFAULT_SUITE_ROOT)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="复用已落盘的 summary.json/episodes.json 避免重复仿真")
    parser.add_argument("--skip-grlef", action="store_true", help="跳过较慢的 GRL-EF† 仿真重排基线（用于快速调试）")
    args = parser.parse_args(argv)

    smoke = args.mode == "smoke"
    selected_groups = set(args.suites)
    if "all" in selected_groups:
        selected_groups = {"static", "main", "ood", "continual", "ablation"}

    out_dir = project_path(args.output_dir or f"{DEFAULT_OUT_ROOT}/{args.mode}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cost_ref = _load_cost_reference(args.calibration)
    ckpt_path = project_path(args.controller)
    cap_path = project_path(args.cap_model)
    ptr_path = project_path(args.ptr_model)
    ext_dir = project_path(args.ext_models_dir)

    all_specs = build_nonstationary_method_specs(
        cap_model_path=cap_path,
        ptr_model_path=ptr_path,
        ext_models_dir=ext_dir,
        cost_ref=cost_ref,
        device=args.device,
        include_heavy_grlef=not args.skip_grlef,
        include_ablations="ablation" in selected_groups,
    )

    main_methods = [k for k in all_specs if not k.startswith("Abl:")]
    ood_methods = [
        k for k in (
            "LKH-3 (Open)", "LKH-3 (Replan)", "GRL-EF† (Open)",
            "Offline CoEvo (Source Only)", "Direct Online Fine-tune",
            "Control-Only Online", "Decision-Only Online",
            "CoEvo-Online (Arrival)", "CoEvo-Online (+MidLeg)",
        )
        if k in all_specs
    ]
    static_methods = [
        k for k in ("Offline CoEvo (Source Only)", "CoEvo-Online (Arrival)", "CoEvo-Online (+MidLeg)")
        if k in all_specs
    ]
    ablation_methods = [
        k for k in (
            "Offline CoEvo (Source Only)",
            "CoEvo-Online (Arrival)",
            "CoEvo-Online (+MidLeg)",
            "Abl: w/o Ctrl→Dec Coupling",
            "Abl: w/o Temporal Decay",
            "Abl: w/o Anchor",
            "Abl: w/o Safety Rollout",
        )
        if k in all_specs
    ]
    continual_methods = [
        k for k in (
            "Offline CoEvo (Source Only)",
            "Direct Online Fine-tune",
            "Abl: w/o Anchor",
            "CoEvo-Online (Arrival)",
        )
        if k in all_specs
    ]
    # 确保连续部署哪怕未选 ablation 也能跑 w/o Anchor
    if "continual" in selected_groups and "Abl: w/o Anchor" not in all_specs:
        full_tmp = build_nonstationary_method_specs(
            cap_model_path=cap_path, ptr_model_path=ptr_path, ext_models_dir=ext_dir,
            cost_ref=cost_ref, device=args.device, include_heavy_grlef=False, include_ablations=True,
        )
        all_specs["Abl: w/o Anchor"] = full_tmp["Abl: w/o Anchor"]
        continual_methods = [
            "Offline CoEvo (Source Only)",
            "Direct Online Fine-tune",
            "Abl: w/o Anchor",
            "CoEvo-Online (Arrival)",
        ]

    jobs: list[tuple] = []
    suite_method_order: dict[str, list[str]] = {}

    if "static" in selected_groups:
        for s_name, s_rel in (("static_structured_8", DEFAULT_STRUCT8_SUITE), ("static_random_8", DEFAULT_RANDOM8_SUITE)):
            sp = project_path(s_rel)
            if not sp.is_file():
                continue
            suite_method_order[s_name] = list(static_methods)
            for m in static_methods:
                jobs.append((s_name, m, str(sp), all_specs[m], str(ckpt_path), cost_ref,
                             str(out_dir / "evals" / s_name / m.replace("/", "_")), args.device, False, args.resume))

    if "main" in selected_groups or "ablation" in selected_groups:
        main_paths = ensure_main_marine_suites(args.suite_root, smoke=smoke)
        for pattern in MAIN_MARINE_PATTERNS:
            s_name = f"marine_{pattern}"
            m_list = list(main_methods) if "main" in selected_groups else []
            if "ablation" in selected_groups:
                for am in ablation_methods:
                    if am not in m_list:
                        m_list.append(am)
            suite_method_order[s_name] = m_list
            for m in m_list:
                jobs.append((s_name, m, str(main_paths[pattern]), all_specs[m], str(ckpt_path), cost_ref,
                             str(out_dir / "evals" / s_name / m.replace("/", "_")), args.device, False, args.resume))

    if "ood" in selected_groups:
        ood_path = ensure_ood_suite(args.suite_root, smoke=smoke)
        suite_method_order["ood_10"] = list(ood_methods)
        for m in ood_methods:
            jobs.append(("ood_10", m, str(ood_path), all_specs[m], str(ckpt_path), cost_ref,
                         str(out_dir / "evals" / "ood_10" / m.replace("/", "_")), args.device, False, args.resume))

    continual_paths = ensure_continual_patrol_suites(args.suite_root, smoke=smoke) if "continual" in selected_groups else []
    for t_idx, tp in enumerate(continual_paths):
        s_name = f"continual_t{t_idx:02d}"
        for m in continual_methods:
            jobs.append((s_name, m, str(tp), all_specs[m], str(ckpt_path), cost_ref,
                         str(out_dir / "evals" / s_name / m.replace("/", "_")), args.device, True, args.resume))

    results: dict[str, dict[str, dict]] = {}
    ood_breakdown: dict[str, dict[str, dict]] = {}
    continual_records: dict[str, list[list[dict]]] = {m: [] for m in continual_methods}

    t_start = time.perf_counter()
    total_jobs = len(jobs)
    done_jobs = 0
    print(f"[NonStationary] 启动全量评测：mode={args.mode}, jobs={total_jobs}, workers={args.workers}", flush=True)

    def _consume_output(out_item):
        nonlocal done_jobs
        suite_name, method_name, row, records = out_item
        done_jobs += 1
        elapsed = time.perf_counter() - t_start
        print(
            f"[{done_jobs:3d}/{total_jobs:3d} | {elapsed:6.1f}s] {suite_name:20s} | {method_name:28s} | "
            f"SR={row['sr']:5.1f}% CF={row['cf_sr']:5.1f}% CR={row['cr']:5.1f}% J={row['j'] if row['j'] is not None else -1:6.3f}",
            flush=True,
        )
        if suite_name.startswith("continual_t"):
            continual_records.setdefault(method_name, []).append(records)
        else:
            results.setdefault(suite_name, {})[method_name] = row
            if suite_name == "ood_10":
                by_cat: dict[str, list[dict]] = {}
                for r in records:
                    cat = str(r.get("category", "unknown"))
                    by_cat.setdefault(cat, []).append(r)
                cat_stats = {}
                for cat, sub in by_cat.items():
                    succ = [x for x in sub if x["success"]]
                    cat_stats[cat] = {
                        "n": len(sub),
                        "sr": 100.0 * float(np.mean([x["success"] for x in sub])),
                        "cf_sr": 100.0 * float(np.mean([x["success"] and not x["collision"] for x in sub])),
                        "cr": 100.0 * float(np.mean([x["collision"] for x in sub])),
                        "j": float(np.mean([actual_cost(x, cost_ref) for x in succ])) if succ else None,
                    }
                ood_breakdown[method_name] = cat_stats

    if args.workers > 1 and total_jobs > 1:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            futures = [pool.submit(_worker_job, j) for j in jobs]
            for fut in as_completed(futures):
                _consume_output(fut.result())
    else:
        for j in jobs:
            _consume_output(_worker_job(j))

    # 生成 Markdown 报告与完整 JSON
    md_sections = ["# 非平稳时空海洋演化与部署期在线双向协同进化评测报告", ""]
    for s_name, m_order in suite_method_order.items():
        if s_name not in results:
            continue
        ordered = {m: results[s_name][m] for m in m_order if m in results[s_name]}
        md_sections.append(_format_table_md(s_name, ordered))

    # 聚合 4 套主实验平均表
    main_names = [f"marine_{p}" for p in MAIN_MARINE_PATTERNS]
    if all(n in results for n in main_names):
        agg_rows: dict[str, dict] = {}
        for m in suite_method_order[main_names[0]]:
            if not all(m in results[n] for n in main_names):
                continue
            sub = [results[n][m] for n in main_names]
            agg = {}
            for key in ("sr", "cf_sr", "cr", "tsr", "pl", "pt", "ec", "sm", "j",
                        "midleg_replan_mean", "update_mag", "it_ep"):
                vals = [x[key] for x in sub if x.get(key) is not None]
                agg[key] = float(np.mean(vals)) if vals else None
            agg_rows[m] = agg
        md_sections.insert(2, _format_table_md("Main 4-Regime Aggregate (Gradual/Sudden/Joint/Recurrent)", agg_rows))
        results["main_aggregate"] = agg_rows

    continual_summary = {}
    if continual_paths:
        continual_summary = _summarize_continual_tracks(continual_records, cost_ref)
        md_sections.append(_format_continual_md(continual_summary))
        results["continual_patrol"] = continual_summary

    if ood_breakdown:
        results["ood_10_breakdown"] = ood_breakdown
        md_sections.append("## ood_10 Condition-Wise CF-SR (%) Breakdown\n")
        conds = list(next(iter(ood_breakdown.values())).keys())
        header = "| Method | " + " | ".join(conds) + " |"
        sep = "| :--- | " + " | ".join([":---:"] * len(conds)) + " |"
        md_sections.extend([header, sep])
        for m in suite_method_order.get("ood_10", list(ood_breakdown.keys())):
            if m not in ood_breakdown:
                continue
            vals = [f"{ood_breakdown[m][c]['cf_sr']:.0f}" if c in ood_breakdown[m] else "-" for c in conds]
            md_sections.append(f"| {m} | " + " | ".join(vals) + " |")
        md_sections.append("")

    md_text = "\n".join(md_sections)
    (out_dir / "report.md").write_text(md_text, encoding="utf-8")
    write_json(out_dir / "report.json", results)
    print(md_text)
    print(f"\n报告已保存至：{out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
