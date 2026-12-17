"""全动态海洋场景下 Liu TVT Table I 七大外部基线统一重训与全套件评估流水线。

基线清单（严格对齐 Liu TVT Table I，本次不训练也不评估我方方法）：
  - 传统启发式：GA、LKH-3、SFF*
  - 神经组合优化：POMO、AM、NAR4TSP、GRL-EF†

流程（支持全阶段 --resume 断点续跑与 --smoke-test 快速端到端验收；全程不使用控制器耦合的综合代价 J）：
  Stage 0 : 生成并验证五大全动态场景套件（含动态背景流 + 漂移涡旋 + 50% 随流漂移障碍）
  Stage 1 : 动态 single_leg 预训练底层 TD3 π_a（100w 步，原版 legacy 奖励，val_single_leg 30 例按无碰撞成功率选 best.pt）
  Stage 2 : 在动态分布 + 零重叠种子段上重训 4 个外部神经高层模型（AM/POMO/NAR4TSP/GRL-EF）
  Stage 3 : 7 组仅 Actor 迁移微调（各 100w 步，Open-loop 触发，legacy_plus_ecs，val_dynamic_8 30 例按无碰撞成功率选 best.pt）
  Stage 4 : 7 组各自 best.pt 在全部五大动态测试套件上全量评估，直接对比全部原始多目标物理指标（GRL-EF† 绑定因果冻结 t=0 TD3 仿真重排）
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import csv
import fcntl
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import torch

from Decision.external import LIU_ROLLOUT_STRATEGY
from Decision.external.train_neural import train_single_external_model
from Env.env import ENV_PHYSICS_VERSION
from evaluator import evaluate_suite, summarize_records
from experiments.eval_fingerprint import (
    can_resume_eval,
    compute_eval_fingerprint,
    invalidate_eval_fingerprint,
    write_eval_fingerprint,
)
from experiments.scoring import METRICS, SAFETY_MARGIN_D0, actual_cost, compute_trajectory_safety
from runtime import load_checkpoint, project_path, resolve_device, write_json
from trainer import train as run_td3_train

from .seed_registry import seed_list, validate_training_seed, validate_worker_seeds
from .suites import (
    DEFAULT_DYNAMIC_SUITE_ROOT,
    ensure_all_dynamic_suites,
    validate_dynamic_suite,
)
from .tasks import make_dynamic_patrol_task, make_dynamic_single_leg_task

DEFAULT_OUT_ROOT = "Results/dynamic_v2_nowall_baselines"

BASELINE_ORDER: tuple[str, ...] = (
    "GA",
    "LKH-3",
    "SFF*",
    "POMO",
    "AM",
    "NAR4TSP",
    "GRL-EF†",
)

BASELINE_SLUGS: dict[str, str] = {
    "GA": "ga",
    "LKH-3": "lkh3",
    "SFF*": "sff",
    "POMO": "pomo",
    "AM": "am",
    "NAR4TSP": "nar4tsp",
    "GRL-EF†": "grl_ef",
}

EXTERNAL_NEURAL_MODELS: tuple[str, ...] = ("am", "pomo", "nar4tsp", "liu_gat_pomo_simpson")

METHOD_REQUIRED_NEURAL_MODELS: dict[str, tuple[str, ...]] = {
    "GA": (),
    "LKH-3": (),
    "SFF*": (),
    "POMO": ("pomo",),
    "AM": ("am",),
    "NAR4TSP": ("nar4tsp",),
    "GRL-EF†": ("liu_gat_pomo_simpson",),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_td3_algorithm() -> dict[str, Any]:
    return {
        "name": "TD3",
        "hidden_sizes": [256, 256],
        "actor_lr": 0.0003,
        "critic_lr": 0.0003,
        "gamma": 0.99,
        "tau": 0.005,
        "batch_size": 256,
        "buffer_size": 1000000,
        "exploration_noise": 0.1,
        "policy_noise": 0.2,
        "noise_clip": 0.5,
        "policy_delay": 2,
    }


def _ecs_learning_reward() -> dict[str, Any]:
    return {
        "profile": "legacy_plus_ecs",
        "energy_coefficient": 0.00005,
        "smoothness_coefficient": 1.499683,
        "sustained_collision_penalty": -5.0,
        "damage_coefficient": 30.0,
    }


PRETRAIN_STRATEGIES: tuple[str, ...] = ("scheme_b_damage",)


def _summarize_records(eval_dir: Path, records: list[dict], summary: dict, cost_ref: dict | None = None) -> dict:
    """聚合单套件多目标原始物理指标、动态最小表面净空及分机制子集统计。"""
    s_succ, mc_succ, j_succ = [], [], []
    default_boat_r = float(np.hypot(5.0, 2.5) / 2.0)
    for rec in records:
        if cost_ref is not None:
            rec["actual_cost"] = actual_cost(rec, cost_ref)
        traj_rel = rec.get("trajectory_file")
        mc = rec.get("min_obstacle_clearance")
        if traj_rel:
            npz_path = eval_dir / traj_rel
            if npz_path.is_file():
                traj = np.load(npz_path)["trajectory"]
                boat_r = float(rec.get("scene", {}).get("boat_radius", default_boat_r))
                s_h, traj_mc, _ = compute_trajectory_safety(
                    traj[:, :2], rec["scene"], boat_r, dt=0.05, d0=SAFETY_MARGIN_D0
                )
                rec["safety_hinge10"] = float(s_h)
                mc = float(traj_mc) if mc is None else min(float(mc), float(traj_mc))
        if mc is not None:
            # 刚体碰撞分离会把坐标推离至表面外 +1 mm；若环境记录真实碰撞，最小净空不得报正值
            if bool(rec.get("collision", False)):
                mc = min(float(mc), 0.0)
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
        "paralysis_rate": float(summary.get("paralysis_rate", 0.0)),
        "damage_mean": float(summary.get("damage_mean", 0.0)),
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
        env.target_selector.set_oracle_flow_fn(
            lambda x, y, _e=env: _e.get_current_velocity(x, y, t=float(_e.elapsed_time))
        )


def build_pretrain_config(
    *,
    output_root: Path,
    val_suite_path: Path,
    device: str,
    seed: int,
    smoke: bool,
    pretrain_strategy: str = "scheme_b_damage",
    num_envs: int = 1,
) -> dict[str, Any]:
    """构造动态 single_leg 预训练完整配置（仅保留已验证最佳的 scheme_b_damage 底层控制配置）。"""
    validate_worker_seeds(int(seed), int(num_envs))
    if pretrain_strategy not in PRETRAIN_STRATEGIES:
        raise ValueError(f"未知预训练策略：{pretrain_strategy}（可选 {PRETRAIN_STRATEGIES}）")
    task_cfg = make_dynamic_single_leg_task()
    total_steps = 240 if smoke else 1_000_000
    learning_starts = 40 if smoke else 25_000
    eval_freq = 120 if smoke else 20_000
    scalar_interval = 40 if smoke else 100
    val_seeds = seed_list("val_single_leg", 4 if smoke else 30)
    test_seeds = seed_list("test_single_leg", 4 if smoke else 30)

    env_cfg = copy.deepcopy(task_cfg["env"])
    train_env_cfg = copy.deepcopy(env_cfg)
    if smoke:
        train_env_cfg["max_steps"] = 64
    else:
        train_env_cfg["max_steps"] = 600

    # 全程全动态刚体物理 + max_steps=600 + 首撞 -50 / 持续粘连 -5 + 障碍损耗增量惩罚 -30·ΔD
    learning_reward: dict[str, Any] = {
        "profile": "legacy",
        "sustained_collision_penalty": -5.0,
        "damage_coefficient": 30.0,
    }
    training_stages = [{"name": "single_leg_rigid_damage", "task": "open", "env": train_env_cfg}]

    num_envs = int(num_envs)
    if num_envs < 1:
        raise ValueError("num_envs 必须为正整数")
    algo_cfg = _base_td3_algorithm()
    if num_envs > 1:
        if not smoke:
            algo_cfg["batch_size"] = 512
        train_freq = num_envs
        gradient_steps = max(1, num_envs // 2)
    else:
        train_freq = 1
        gradient_steps = 1

    final_task = {
        "task": "open",
        "env": copy.deepcopy(env_cfg),
        "evaluation": {
            "validation_seeds": val_seeds,
            "test_seeds": test_seeds,
            "suite_root": str(val_suite_path.parent),
        },
    }
    return {
        "seeds": [int(seed)],
        "device": str(device),
        "smoke": bool(smoke),
        "algorithm": algo_cfg,
        "env": copy.deepcopy(env_cfg),
        "final_task": final_task,
        "training_stages": training_stages,
        "training": {
            "total_timesteps": int(total_steps),
            "learning_starts": int(learning_starts),
            "train_freq": int(train_freq),
            "gradient_steps": int(gradient_steps),
            "num_envs": int(num_envs),
            "torch_num_threads": 1,
            "warmup_action_source": "uniform",
            "learning_reward": learning_reward,
        },
        "observation": {"profile": "local_goal"},
        "experiment": {"name": "pi1_direct", "pretrain_strategy": pretrain_strategy},
        "evaluation": {
            "frequency": int(eval_freq),
            "include_sketch": False,
            "selection_profile": "collision_free_success",
            "validation_seeds": val_seeds,
            "test_seeds": test_seeds,
            "suite_root": str(val_suite_path.parent),
            "validation_suite_path": str(val_suite_path.resolve()),
            "skip_final_test": True,
        },
        "logging": {"scalar_interval": int(scalar_interval), "flush_secs": 30, "max_queue": 100},
        "output": {"root": str(output_root.resolve())},
    }


def build_baseline_decision_config(
    method_name: str,
    *,
    external_models_dir: Path,
    device: str,
    for_evaluation: bool,
    replan_mode: str = "open_loop",
) -> dict[str, Any]:
    """返回指定 Liu TVT 基线的训练期或评估期高层决策配置。"""
    if method_name == "GA":
        return {"strategy": "ext_ga", "version": 1, "replan_mode": replan_mode, "seed": 0}
    if method_name == "LKH-3":
        return {"strategy": "ext_lkh3", "version": 1, "replan_mode": replan_mode, "seed": 0}
    if method_name == "SFF*":
        return {"strategy": "ext_sff", "version": 1, "replan_mode": replan_mode, "seed": 0}
    if method_name == "POMO":
        return {
            "strategy": "ext_pomo",
            "version": 1,
            "model_path": str((external_models_dir / "pomo.pt").resolve()),
            "device": device,
            "num_samples": 32,
            "replan_mode": replan_mode,
            "seed": 0,
        }
    if method_name == "AM":
        return {
            "strategy": "ext_am",
            "version": 1,
            "model_path": str((external_models_dir / "am.pt").resolve()),
            "device": device,
            "num_samples": 1,
            "replan_mode": replan_mode,
            "seed": 0,
        }
    if method_name == "NAR4TSP":
        return {
            "strategy": "ext_nar4tsp",
            "version": 1,
            "model_path": str((external_models_dir / "nar4tsp.pt").resolve()),
            "device": device,
            "num_samples": 1,
            "replan_mode": replan_mode,
            "seed": 0,
        }
    if method_name == "GRL-EF†":
        model_path = str((external_models_dir / "liu_gat_pomo_simpson.pt").resolve())
        # 微调期使用 GAT-EF 边代价快速选序；评估期按原论文使用因果冻结 t=0 的 TD3 仿真重排
        return {
            "strategy": LIU_ROLLOUT_STRATEGY if for_evaluation else "ext_liu_gat_pomo_oracle",
            "version": 1,
            "model_path": model_path,
            "device": device,
            "num_samples": 32,
            "oracle_current": True,
            "stochastic_sampling": True,
            "replan_mode": replan_mode,
            "seed": 0,
        }
    raise ValueError(f"未知 Liu TVT 基线：{method_name}")


def build_finetune_config(
    method_name: str,
    *,
    output_root: Path,
    val_suite_path: Path,
    test_suite_path: Path | None = None,
    external_models_dir: Path,
    device: str,
    seed: int,
    smoke: bool,
    num_envs: int = 1,
) -> dict[str, Any]:
    """构造单个基线的仅 Actor 迁移微调配置（直接驱动根目录 trainer.py，按无碰撞成功率选模，无 J 标定）。"""
    validate_worker_seeds(int(seed), int(num_envs))
    task_cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
    total_steps = 240 if smoke else 1_000_000
    learning_starts = 40 if smoke else 25_000
    eval_freq = 120 if smoke else 20_000
    scalar_interval = 40 if smoke else 100
    val_seeds = seed_list("val_dynamic_8", 4 if smoke else 30)
    test_seeds = seed_list("random_dynamic_8", 6 if smoke else 100)

    env_cfg = copy.deepcopy(task_cfg["env"])
    train_env_cfg = copy.deepcopy(env_cfg)
    if smoke:
        train_env_cfg["max_steps"] = 64

    decision_cfg = build_baseline_decision_config(
        method_name,
        external_models_dir=external_models_dir,
        device=device,
        for_evaluation=False,
        replan_mode="open_loop",
    )
    eval_decision_cfg = build_baseline_decision_config(
        method_name,
        external_models_dir=external_models_dir,
        device=device,
        for_evaluation=True,
        replan_mode="open_loop",
    )

    num_envs = int(num_envs)
    if num_envs < 1:
        raise ValueError("num_envs 必须为正整数")
    algo_cfg = _base_td3_algorithm()
    if num_envs > 1:
        if not smoke:
            algo_cfg["batch_size"] = 512
        train_freq = num_envs
        gradient_steps = max(1, num_envs // 2)
    else:
        train_freq = 1
        gradient_steps = 1

    final_task = {
        "task": "closed",
        "env": copy.deepcopy(env_cfg),
        "evaluation": {
            "validation_seeds": val_seeds,
            "test_seeds": test_seeds,
            "suite_root": str(val_suite_path.parent),
        },
    }
    return {
        "seeds": [int(seed)],
        "device": str(device),
        "smoke": bool(smoke),
        "algorithm": algo_cfg,
        "env": copy.deepcopy(env_cfg),
        "final_task": final_task,
        "training_stages": [{"name": "finetune", "task": "closed", "env": train_env_cfg}],
        "training": {
            "total_timesteps": int(total_steps),
            "learning_starts": int(learning_starts),
            "train_freq": int(train_freq),
            "gradient_steps": int(gradient_steps),
            "num_envs": int(num_envs),
            "torch_num_threads": 1,
            "warmup_action_source": "policy",
            "learning_reward": _ecs_learning_reward(),
        },
        "observation": {"profile": "local_goal"},
        "experiment": {
            "name": "pi1_external_baseline",
            "baseline_method": method_name,
            "transfer_mode": "actor_only",
        },
        "decision": decision_cfg,
        **(
            {"evaluation_decision": eval_decision_cfg}
            if eval_decision_cfg != decision_cfg
            else {}
        ),
        "evaluation": {
            "frequency": int(eval_freq),
            "include_sketch": False,
            "selection_profile": "collision_free_success",
            "validation_seeds": val_seeds,
            "test_seeds": test_seeds,
            "suite_root": str(val_suite_path.parent),
            "validation_suite_path": str(val_suite_path.resolve()),
            **(
                {"test_suite_path": str(test_suite_path.resolve())}
                if test_suite_path is not None
                else {}
            ),
            "skip_final_test": True,
        },
        "logging": {"scalar_interval": int(scalar_interval), "flush_secs": 30, "max_queue": 100},
        "output": {"root": str(output_root.resolve())},
    }


@contextmanager
def _acquire_run_lock(lock_path: Path):
    """使用 OS 级排他非阻塞文件锁保护训练/产物目录，防止并发进程误删或覆写正在运行的目录。"""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"检测到另一进程正在使用运行目录锁 {lock_path}，拒绝清理或并发写入同一运行目录"
            ) from exc
        os.ftruncate(fd, 0)
        os.write(fd, f"pid={os.getpid()}\n".encode("utf-8"))
        yield lock_path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _training_run_fingerprint(
    *,
    stage: str,
    run_tag: str,
    seed: int,
    total_steps: int,
    val_suite_path: Path,
    test_suite_path: Path | None = None,
    pretrain_path: Path | None = None,
    calibration_path: Path | None = None,
    decision_cfg: dict[str, Any] | None = None,
    method_name: str | None = None,
    learning_reward: dict[str, Any] | None = None,
    num_envs: int = 1,
    batch_size: int = 256,
) -> dict[str, Any]:
    """生成训练阶段的严格续跑指纹，确保上游控制器、外部决策权重、标定、奖励或套件变更时不复用旧检查点。"""
    dec_norm = copy.deepcopy(decision_cfg) if decision_cfg is not None else None
    dec_model_sha = None
    if isinstance(dec_norm, dict):
        # device 仅决定运行硬件，不影响续跑等价性；权重文件按真实 sha256 校验
        dec_norm.pop("device", None)
        mp = dec_norm.get("model_path")
        if mp:
            mp_path = project_path(mp)
            dec_model_sha = _sha256(mp_path) if mp_path.is_file() else None
            dec_norm["model_path"] = str(mp_path.resolve())
    return {
        "schema": 2,
        "physics_version": str(ENV_PHYSICS_VERSION),
        "stage": str(stage),
        "mode": str(run_tag),
        "method": method_name,
        "seed": int(seed),
        "total_steps": int(total_steps),
        "num_envs": int(num_envs),
        "batch_size": int(batch_size),
        "learning_reward": copy.deepcopy(learning_reward) if learning_reward is not None else None,
        "val_suite_sha256": _sha256(val_suite_path),
        "test_suite_sha256": _sha256(test_suite_path) if test_suite_path is not None else None,
        "pretrain_sha256": _sha256(pretrain_path) if pretrain_path is not None else None,
        "calibration_sha256": _sha256(calibration_path) if calibration_path is not None else None,
        "decision_cfg": dec_norm,
        "decision_model_sha256": dec_model_sha,
    }


def _find_completed_run_best(
    run_parent: Path,
    seed: int,
    *,
    expected_fingerprint: dict[str, Any] | None = None,
) -> Path | None:
    """检查固定 run_id 目录下是否已有完整训练结束且指纹严格匹配的 best.pt。"""
    seed_dir = run_parent / f"seed_{int(seed)}"
    summary_path = seed_dir / "training_summary.json"
    best_path = seed_dir / "models" / "best.pt"
    if not (summary_path.is_file() and best_path.is_file()):
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("training_completed") is not True:
            return None
        if expected_fingerprint is not None:
            fp_path = seed_dir / "run_fingerprint.json"
            if not fp_path.is_file():
                return None
            saved_fp = json.loads(fp_path.read_text(encoding="utf-8"))
            if saved_fp != expected_fingerprint:
                return None
        return best_path
    except Exception:
        return None


def _clear_incomplete_run_dir(
    run_parent: Path,
    seed: int,
    *,
    allow_overwrite_completed: bool = False,
) -> None:
    """仅清理未完成的运行目录；若已存在完整训练产物且未显式允许覆盖，则拒绝删除以防误删历史模型。"""
    seed_dir = run_parent / f"seed_{int(seed)}"
    if not seed_dir.exists():
        return
    summary_path = seed_dir / "training_summary.json"
    if not allow_overwrite_completed and summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
        if summary.get("training_completed") is True:
            raise RuntimeError(
                f"目录 {seed_dir} 已包含完整训练产物但与当前指纹不匹配；"
                f"为防误删已有检查点与日志，请改用新的 --output-root 或显式传入 --overwrite-completed。"
            )
    shutil.rmtree(seed_dir)


def _summarize_ood_breakdown(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        cat = str(rec.get("category") or "unknown")
        by_cat.setdefault(cat, []).append(rec)
    out: dict[str, dict[str, Any]] = {}
    for cat, recs in by_cat.items():
        succ = [r for r in recs if r["success"]]
        out[cat] = {
            "n": len(recs),
            "success_rate": float(np.mean([r["success"] for r in recs])),
            "collision_rate": float(np.mean([r["collision"] for r in recs])),
            "collision_free_success_rate": float(np.mean([r["success"] and not r["collision"] for r in recs])),
            "path_length": float(np.mean([r["path_length"] for r in succ])) if succ else None,
            "elapsed_time": float(np.mean([r["elapsed_time"] for r in succ])) if succ else None,
            "energy_proxy": float(np.mean([r["energy_proxy"] for r in succ])) if succ else None,
            "path_smoothness": float(np.mean([r["path_smoothness"] for r in succ])) if succ else None,
            "min_clear": (
                float(np.mean([r["min_clear"] for r in succ if "min_clear" in r]))
                if any("min_clear" in r for r in succ)
                else None
            ),
        }
    return out


def _evaluate_single_suite(
    *,
    method_name: str,
    ckpt_path: Path,
    suite_path: Path,
    eval_dir: Path,
    decision_cfg: dict[str, Any],
    device: str,
    resume: bool,
    smoke: bool,
) -> dict[str, Any]:
    resolved_dev = str(resolve_device(device))
    fp = compute_eval_fingerprint(str(ckpt_path), str(suite_path), decision_cfg, None, device=resolved_dev)
    with _acquire_run_lock(eval_dir / ".eval.lock"):
        if resume and can_resume_eval(eval_dir, fp):
            summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
            records = json.loads((eval_dir / "episodes.json").read_text(encoding="utf-8"))
            res = _summarize_records(eval_dir, records, summary, None)
            if any(r.get("category") not in (None, "order", "turn", "detour") for r in records):
                res["ood_breakdown"] = _summarize_ood_breakdown(records)
            return res

        suite = json.loads(suite_path.read_text(encoding="utf-8"))
        if smoke:
            suite = copy.deepcopy(suite)
            suite["env"]["max_steps"] = min(int(suite["env"].get("max_steps", 2000)), 80)
            for c in suite["cases"]:
                if "env_overrides" in c and "max_steps" in c["env_overrides"]:
                    c["env_overrides"]["max_steps"] = min(int(c["env_overrides"]["max_steps"]), 80)

        agent, encoder, _ = load_checkpoint(ckpt_path, device=resolved_dev)
        invalidate_eval_fingerprint(eval_dir)
        prepare_env = (
            partial(_bind_causal_grlef_ranker, agent, encoder, None)
            if decision_cfg.get("strategy") == LIU_ROLLOUT_STRATEGY
            else None
        )
        summary, records = evaluate_suite(
            agent,
            encoder,
            suite,
            output_dir=eval_dir,
            save_trajectories=True,
            decision_config=decision_cfg,
            cost_reference=None,
            prepare_env=prepare_env,
        )
        # 补充 category 字段方便分机制/分 OOD 工况聚合
        cat_by_id = {c["case_id"]: c.get("category") for c in suite["cases"]}
        for rec in records:
            if "category" not in rec and rec.get("case_id") in cat_by_id:
                rec["category"] = cat_by_id[rec["case_id"]]
        write_json(eval_dir / "episodes.json", records)
        write_eval_fingerprint(eval_dir, fp)

        res = _summarize_records(eval_dir, records, summary, None)
        if any(r.get("category") not in (None, "order", "turn", "detour") for r in records):
            res["ood_breakdown"] = _summarize_ood_breakdown(records)
        return res


def _evaluate_continual_tracks(
    *,
    method_name: str,
    ckpt_path: Path,
    track_paths: list[Path],
    eval_dir: Path,
    decision_cfg: dict[str, Any],
    device: str,
    resume: bool,
    smoke: bool,
) -> dict[str, Any]:
    summary_cache = eval_dir / "continual_summary.json"
    resolved_dev = str(resolve_device(device))
    fp = compute_eval_fingerprint(str(ckpt_path), list(track_paths), decision_cfg, None, device=resolved_dev)
    with _acquire_run_lock(eval_dir / ".eval.lock"):
        if resume and summary_cache.is_file() and can_resume_eval(eval_dir, fp):
            return json.loads(summary_cache.read_text(encoding="utf-8"))

        agent, encoder, _ = load_checkpoint(ckpt_path, device=resolved_dev)
        invalidate_eval_fingerprint(eval_dir)
        all_records: list[dict[str, Any]] = []
        for t_idx, tp in enumerate(track_paths):
            suite = json.loads(tp.read_text(encoding="utf-8"))
            if smoke:
                suite = copy.deepcopy(suite)
                suite["env"]["max_steps"] = min(int(suite["env"].get("max_steps", 2400)), 80)
                for c in suite["cases"]:
                    if "env_overrides" in c and "max_steps" in c["env_overrides"]:
                        c["env_overrides"]["max_steps"] = min(int(c["env_overrides"]["max_steps"]), 80)
            prepare_env = (
                partial(_bind_causal_grlef_ranker, agent, encoder, None)
                if decision_cfg.get("strategy") == LIU_ROLLOUT_STRATEGY
                else None
            )
            track_sub = f"track_{t_idx:02d}"
            t_dir = eval_dir / track_sub
            _, recs = evaluate_suite(
                agent,
                encoder,
                suite,
                output_dir=t_dir,
                save_trajectories=True,
                decision_config=decision_cfg,
                cost_reference=None,
                prepare_env=prepare_env,
            )
            cat_by_id = {c["case_id"]: c.get("category") for c in suite["cases"]}
            for r in recs:
                r_copy = copy.deepcopy(r)
                r_copy["category"] = cat_by_id.get(r_copy.get("case_id"), r_copy.get("category"))
                if r_copy.get("trajectory_file"):
                    r_copy["trajectory_file"] = str(Path(track_sub) / r_copy["trajectory_file"])
                all_records.append(r_copy)

        overall_summary = summarize_records(all_records)
        write_json(eval_dir / "summary.json", overall_summary)
        write_json(eval_dir / "episodes.json", all_records)
        base_res = _summarize_records(eval_dir, all_records, overall_summary, None)

        def _phase_stats(phase: str) -> dict[str, Any]:
            sub = [r for r in all_records if r.get("category") == phase]
            succ = [r for r in sub if r["success"]]
            return {
                "n": len(sub),
                "sr": float(np.mean([r["success"] for r in sub])) if sub else 0.0,
                "cf_sr": float(np.mean([r["success"] and not r["collision"] for r in sub])) if sub else 0.0,
                "path_length": float(np.mean([r["path_length"] for r in succ])) if succ else None,
                "elapsed_time": float(np.mean([r["elapsed_time"] for r in succ])) if succ else None,
                "energy_proxy": float(np.mean([r["energy_proxy"] for r in succ])) if succ else None,
                "path_smoothness": float(np.mean([r["path_smoothness"] for r in succ])) if succ else None,
            }

        p_init = _phase_stats("nominal_init")
        p_nonstat = _phase_stats("nonstationary")
        p_ret = _phase_stats("nominal_return")
        base_res["continual_phases"] = {
            "nominal_init": p_init,
            "nonstationary": p_nonstat,
            "nominal_return": p_ret,
            "forgetting_cf_drop": float(max(0.0, p_init["cf_sr"] - p_ret["cf_sr"])),
        }
        write_json(summary_cache, base_res)
        write_eval_fingerprint(eval_dir, fp)
        return base_res


def _render_markdown_tables(results: dict[str, dict[str, dict[str, Any]]]) -> str:
    lines = [
        "# 全动态海洋场景 Liu TVT Table I 七大外部基线评估报告",
        "",
        "> 全部场景均含**全向随机动态背景流 + 全涡旋平流漂移 + 50% 静态岛礁 / 50% 随流漂移障碍**；",
        "> 所有基线均从同一动态 `single_leg` 预训练 $\\pi_a$ 出发，仅迁移在线 Actor 结合各自高层决策器在动态 `patrol8` 微调；",
        "> 选模统一按**无碰撞成功率（CF-SR）**优先，不使用与控制器耦合的综合代价 $J$，直接报告全部原始多目标物理指标；",
        "> `GRL-EF†` 微调/验证选模阶段使用解析边代价 `ext_liu_gat_pomo_oracle` 以控制计算开销，正式评估及 `evaluator.py --decision-mode eval` 遵循原论文执行因果冻结 $t=0$ 的 TD3 仿真重排（`ext_liu_gat_pomo_rollout`）；",
        "> 所有方法的推理耗时 `IT/ep` / `IT/dec` 仅计入高层决策规划耗时（`GRL-EF†` 不计入底层控制器仿真重排运行时间，以公平对比高层规划延迟）。",
        "",
    ]
    for suite_name, methods in results.items():
        lines.append(f"## {suite_name}")
        lines.append("")
        lines.append("| Method | SR (%) | CF-SR (%) | CR (%) | TSR (%) | PL (m) | PT (s) | EC (N·s) | Sm (rad²) | MinClear (m) | IT/ep (s) | IT/dec (ms) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m, s in methods.items():
            pl = f"{s['success_path_length_mean']:.1f}" if s.get("success_path_length_mean") is not None else "N/A"
            pt = f"{s['success_elapsed_time_mean']:.1f}" if s.get("success_elapsed_time_mean") is not None else "N/A"
            ec = f"{s['success_energy_proxy_mean']:.0f}" if s.get("success_energy_proxy_mean") is not None else "N/A"
            sm = f"{s['success_path_smoothness_mean']:.2f}" if s.get("success_path_smoothness_mean") is not None else "N/A"
            mc = f"{s['success_min_clear_mean']:.2f}" if s.get("success_min_clear_mean") is not None else "N/A"
            it_ep = f"{s['planning_seconds_per_episode']:.4f}" if s.get("planning_seconds_per_episode") is not None else "N/A"
            it_dec = f"{s['seconds_per_decision']*1000:.2f}" if s.get("seconds_per_decision") is not None else "N/A"
            lines.append(
                f"| {m} | {s['success_rate']*100:.1f} | {s['collision_free_success_rate']*100:.1f} | "
                f"{s['collision_rate']*100:.1f} | {s['tsr']*100:.1f} | {pl} | {pt} | {ec} | {sm} | {mc} | {it_ep} | {it_dec} |"
            )
        lines.append("")
    return "\n".join(lines)


def _write_csv_summary(out_csv: Path, results: dict[str, dict[str, dict[str, Any]]]) -> None:
    fields = [
        "suite", "method", "num_episodes", "success_rate", "collision_free_success_rate",
        "collision_rate", "tsr", "success_path_length_mean", "success_elapsed_time_mean",
        "success_energy_proxy_mean", "success_path_smoothness_mean", "success_min_clear_mean",
        "planning_seconds_per_episode", "seconds_per_decision",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for suite_name, methods in results.items():
            for method_name, s in methods.items():
                writer.writerow({"suite": suite_name, "method": method_name, **{k: s.get(k) for k in fields[2:]}})


def _can_reuse_external_model(ckpt_file: Path, rep_file: Path, expected: dict[str, Any]) -> bool:
    """严格校验外部神经高层模型与当前运行模式、步数、规模、种子段完全一致，防止正式运行复用 smoke 权重。"""
    if not (ckpt_file.is_file() and rep_file.is_file()):
        return False
    try:
        rep = json.loads(rep_file.read_text(encoding="utf-8"))
    except Exception:
        return False
    for key, exp_val in expected.items():
        if rep.get(key) != exp_val:
            return False
    return True


def run_pipeline(
    *,
    output_root: Path,
    suite_root: Path,
    device: str = "cuda",
    seed: int = 0,
    methods: tuple[str, ...] = BASELINE_ORDER,
    smoke: bool = False,
    resume: bool = True,
    external_steps: int | None = None,
    pretrain_strategy: str = "scheme_b_damage",
    pretrain_only: bool = False,
    external_only: bool = False,
    finetune_only: bool = False,
    pretrained_checkpoint: Path | None = None,
    external_models_dir: Path | None = None,
    overwrite_completed: bool = False,
    num_envs: int = 1,
) -> dict[str, Any]:
    """执行全动态场景下七大基线的完整重训与五套件全量评估流水线。"""
    validate_training_seed(int(seed))
    if pretrain_strategy not in PRETRAIN_STRATEGIES:
        raise ValueError(f"未知预训练策略：{pretrain_strategy}")
    t_start = time.perf_counter()
    out_root = project_path(output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    run_tag = "smoke" if smoke else "full"

    # Stage 0: 确保五大动态场景套件已就绪并通过物理完整性校验
    print(f"[Stage 0] 检查并生成五大全动态场景套件 ({run_tag})...", flush=True)
    suites = ensure_all_dynamic_suites(suite_root, smoke=smoke)
    suite_checks = {}
    for k, v in suites.items():
        suite_checks[k] = [validate_dynamic_suite(p) for p in v] if isinstance(v, list) else validate_dynamic_suite(v)

    # Stage 1: 动态 single_leg 预训练 π_a（若显式传入 --pretrained 则直接复用已验证底座）
    if pretrained_checkpoint is not None:
        pretrain_best = project_path(pretrained_checkpoint).resolve()
        if not pretrain_best.is_file():
            raise FileNotFoundError(f"指定的预训练检查点不存在：{pretrain_best}")
        print(f"[Stage 1] 复用外部指定预训练底座：{pretrain_best}", flush=True)
    else:
        pretrain_root = out_root / "pretrain"
        strat_suffix = "" if pretrain_strategy == "legacy" else f"_{pretrain_strategy}"
        pretrain_run_id = f"dynamic_pretrain{strat_suffix}_{run_tag}"
        pretrain_parent = pretrain_root / "TD3" / "pi1_direct" / pretrain_run_id / "open"
        pre_cfg = build_pretrain_config(
            output_root=pretrain_root,
            val_suite_path=suites["val_single_leg"],
            device=device,
            seed=seed,
            smoke=smoke,
            pretrain_strategy=pretrain_strategy,
            num_envs=num_envs,
        )
        pre_fp = _training_run_fingerprint(
            stage="pretrain",
            run_tag=run_tag,
            seed=seed,
            total_steps=int(pre_cfg["training"]["total_timesteps"]),
            val_suite_path=suites["val_single_leg"],
            learning_reward=pre_cfg["training"].get("learning_reward"),
            method_name=pretrain_strategy,
            num_envs=int(pre_cfg["training"].get("num_envs", 1)),
            batch_size=int(pre_cfg["algorithm"]["batch_size"]),
        )
        with _acquire_run_lock(pretrain_parent / f".seed_{int(seed)}.lock"):
            pretrain_best = _find_completed_run_best(pretrain_parent, seed, expected_fingerprint=pre_fp) if resume else None
            if pretrain_best is None:
                _clear_incomplete_run_dir(
                    pretrain_parent, seed, allow_overwrite_completed=bool(overwrite_completed)
                )
                print(
                    f"[Stage 1] 开始动态 single_leg 预训练 π_a "
                    f"(strategy={pretrain_strategy}, seed={seed}, device={device})...",
                    flush=True,
                )
                run_dir = run_td3_train(pre_cfg, "open", seed, run_id=pretrain_run_id, device=device)
                write_json(run_dir / "run_fingerprint.json", pre_fp)
                pretrain_best = run_dir / "models" / "best.pt"
            else:
                print(f"[Stage 1] 复用已有动态预训练检查点：{pretrain_best}", flush=True)

    if pretrain_only:
        report = {
            "mode": run_tag,
            "pretrain_strategy": pretrain_strategy,
            "seed": int(seed),
            "device": str(device),
            "elapsed_seconds": time.perf_counter() - t_start,
            "pretrain_checkpoint": {"path": str(pretrain_best), "sha256": _sha256(pretrain_best)},
        }
        write_json(out_root / "pretrain_report.json", report)
        print(f"\n[Stage 1 完成] 预训练模型：{pretrain_best}", flush=True)
        return report

    # Stage 2: 外部神经高层模型（支持通过 --external-models-dir 解耦高层权重与 Stage 3 微调种子；
    #          若仅运行传统启发式基线 GA/LKH-3/SFF* 且非 --external-only，则跳过 Stage 2 神经模型重训）
    ext_steps = external_steps if external_steps is not None else (6 if smoke else 800)
    ext_bs = 8 if smoke else 64
    ext_pomo = 8 if smoke else 16
    ext_scales = [6, 8] if smoke else [5, 6, 8, 10, 12, 15]
    ext_val_n = 8 if smoke else 64
    # 验证段固定 800000+，每个 seed 独享 1,000,000 连续训练种子段，彻底杜绝跨 seed/步数重叠
    ext_val_seed = 800000
    ext_train_seed = 1_000_000 + int(seed) * 1_000_000
    required_ext_models: tuple[str, ...] = (
        EXTERNAL_NEURAL_MODELS
        if external_only
        else tuple(dict.fromkeys(m for method_name in methods for m in METHOD_REQUIRED_NEURAL_MODELS[method_name]))
    )
    ext_reports: dict[str, Any] = {}
    if external_models_dir is not None:
        ext_models_dir = project_path(external_models_dir).resolve()
        if not ext_models_dir.is_dir():
            raise FileNotFoundError(f"指定的外部神经模型目录不存在：{ext_models_dir}")
        for model_name in required_ext_models:
            ckpt_file = ext_models_dir / f"{model_name}.pt"
            if not ckpt_file.is_file():
                raise FileNotFoundError(f"外部神经模型目录缺少 {model_name}.pt：{ckpt_file}")
            rep_file = ext_models_dir / f"{model_name}_report.json"
            if rep_file.is_file():
                ext_reports[model_name] = json.loads(rep_file.read_text(encoding="utf-8"))
            print(f"[Stage 2] 复用外部指定神经高层模型：{ckpt_file}", flush=True)
        if not required_ext_models:
            print(f"[Stage 2] 当前基线 {list(methods)} 无需神经高层权重，跳过 Stage 2（external_models_dir={ext_models_dir}）", flush=True)
    elif not required_ext_models:
        ext_models_dir = out_root / "external_models" / run_tag / f"seed_{int(seed)}_steps_{int(ext_steps)}"
        print(f"[Stage 2] 当前基线 {list(methods)} 均为启发式规划器，跳过 Stage 2 神经高层重训", flush=True)
    else:
        ext_models_dir = out_root / "external_models" / run_tag / f"seed_{int(seed)}_steps_{int(ext_steps)}"
        ext_models_dir.mkdir(parents=True, exist_ok=True)
        ext_expected_map: dict[str, dict[str, Any]] = {}
        for model_name in EXTERNAL_NEURAL_MODELS:
            is_simpson_model = (model_name == "liu_gat_pomo_simpson")
            ext_expected_map[model_name] = {
                "model_name": model_name,
                "steps": int(ext_steps),
                "batch_size": int(ext_bs),
                "pomo_rollouts": int(ext_pomo),
                "scales_n": list(ext_scales),
                "seed": int(seed),
                "training_data_source": "dynamic_usv_env_simpson" if is_simpson_model else "synthetic_euclidean",
                "dynamic_ocean": bool(is_simpson_model),
                "train_seed_start": int(ext_train_seed) if is_simpson_model else None,
                "val_seed_start": int(ext_val_seed) if is_simpson_model else None,
                "val_num_scenes": int(ext_val_n),
            }
        all_ext_reusable = resume and all(
            _can_reuse_external_model(
                ext_models_dir / f"{m}.pt", ext_models_dir / f"{m}_report.json", ext_expected_map[m]
            )
            for m in EXTERNAL_NEURAL_MODELS
        )
        if all_ext_reusable:
            for model_name in EXTERNAL_NEURAL_MODELS:
                ckpt_file = ext_models_dir / f"{model_name}.pt"
                rep_file = ext_models_dir / f"{model_name}_report.json"
                print(f"[Stage 2] 复用已校验外部神经模型：{ckpt_file}", flush=True)
                ext_reports[model_name] = json.loads(rep_file.read_text(encoding="utf-8"))
        else:
            with _acquire_run_lock(ext_models_dir / ".ext_models.lock"):
                for model_name in EXTERNAL_NEURAL_MODELS:
                    ckpt_file = ext_models_dir / f"{model_name}.pt"
                    rep_file = ext_models_dir / f"{model_name}_report.json"
                    is_simpson_model = (model_name == "liu_gat_pomo_simpson")
                    expected_ext = ext_expected_map[model_name]
                    if resume and _can_reuse_external_model(ckpt_file, rep_file, expected_ext):
                        print(f"[Stage 2] 复用已校验外部神经模型：{ckpt_file}", flush=True)
                        ext_reports[model_name] = json.loads(rep_file.read_text(encoding="utf-8"))
                    else:
                        src_desc = "dynamic_ocean=True" if is_simpson_model else "synthetic_euclidean"
                        print(f"[Stage 2] 重训外部神经高层模型 {model_name} (steps={ext_steps}, {src_desc})...", flush=True)
                        ext_reports[model_name] = train_single_external_model(
                            model_name,
                            ext_models_dir,
                            steps=ext_steps,
                            batch_size=ext_bs,
                            pomo_rollouts=ext_pomo,
                            scales_n=tuple(ext_scales),
                            seed=seed,
                            device=device,
                            val_num_scenes=ext_val_n,
                            dynamic_ocean=True,
                            train_seed_start=ext_train_seed,
                            val_seed_start=ext_val_seed,
                        )

    if external_only:
        print(f"\n[Stage 2 完成] 外部神经高层模型已就绪：{ext_models_dir}", flush=True)
        return {
            "mode": run_tag,
            "seed": int(seed),
            "device": str(device),
            "external_neural_models": {
                k: {"path": str((ext_models_dir / f"{k}.pt").resolve()), "best_val_cost": ext_reports[k]["best_val_cost"]}
                for k in EXTERNAL_NEURAL_MODELS
            },
        }

    # Stage 3: 7 组仅 Actor 迁移微调（各自 100w 步 / smoke 240 步，按无碰撞成功率选模，进程锁 + 指纹强绑定）
    finetune_root = out_root / "finetune"
    baseline_checkpoints: dict[str, Path] = {}
    for m_name in methods:
        slug = BASELINE_SLUGS[m_name]
        run_id = f"ft_{slug}_{run_tag}"
        run_parent = finetune_root / "TD3" / "pi1_external_baseline" / run_id / "closed"
        ft_cfg = build_finetune_config(
            m_name,
            output_root=finetune_root,
            val_suite_path=suites["val_dynamic_8"],
            test_suite_path=suites["random_dynamic_8"],
            external_models_dir=ext_models_dir,
            device=device,
            seed=seed,
            smoke=smoke,
            num_envs=num_envs,
        )
        ft_fp = _training_run_fingerprint(
            stage="finetune",
            run_tag=run_tag,
            seed=seed,
            total_steps=int(ft_cfg["training"]["total_timesteps"]),
            val_suite_path=suites["val_dynamic_8"],
            test_suite_path=suites["random_dynamic_8"],
            pretrain_path=pretrain_best,
            decision_cfg=ft_cfg["decision"],
            method_name=m_name,
            learning_reward=ft_cfg["training"].get("learning_reward"),
            num_envs=int(ft_cfg["training"].get("num_envs", 1)),
            batch_size=int(ft_cfg["algorithm"]["batch_size"]),
        )
        with _acquire_run_lock(run_parent / f".seed_{int(seed)}.lock"):
            best_pt = _find_completed_run_best(run_parent, seed, expected_fingerprint=ft_fp) if resume else None
            if best_pt is None:
                _clear_incomplete_run_dir(
                    run_parent, seed, allow_overwrite_completed=bool(overwrite_completed)
                )
                print(f"[Stage 3] 仅 Actor 迁移微调 {m_name} (run_id={run_id}, 选模=collision_free_success)...", flush=True)
                run_dir = run_td3_train(ft_cfg, "closed", seed, run_id=run_id, device=device, pretrained=pretrain_best)
                write_json(run_dir / "run_fingerprint.json", ft_fp)
                best_pt = run_dir / "models" / "best.pt"
            else:
                print(f"[Stage 3] 复用已有微调检查点 [{m_name}]：{best_pt}", flush=True)
        baseline_checkpoints[m_name] = best_pt

    if finetune_only:
        print(f"\n[Stage 3 完成] 已完成微调基线：{list(baseline_checkpoints.keys())}", flush=True)
        return {
            "mode": run_tag,
            "seed": int(seed),
            "device": str(device),
            "baseline_checkpoints": {
                m: {"path": str(p), "sha256": _sha256(p)} for m, p in baseline_checkpoints.items()
            },
        }

    # Stage 4: 7 组各自 best.pt 在全部五大动态测试套件上全量评估（按 mode 与 seed 严格隔离，防跨运行覆写与并发冲突）
    eval_root = out_root / "evaluations" / run_tag / f"seed_{int(seed)}"
    report_dir = out_root / "reports" / run_tag / f"seed_{int(seed)}"
    report_dir.mkdir(parents=True, exist_ok=True)
    single_suites = [
        ("random_dynamic_8", suites["random_dynamic_8"]),
        ("structured_dynamic_8", suites["structured_dynamic_8"]),
        ("scale_dynamic_10", suites["scale_dynamic_10"]),
        ("scale_dynamic_12", suites["scale_dynamic_12"]),
        ("scale_dynamic_15", suites["scale_dynamic_15"]),
        ("ood_dynamic_8", suites["ood_dynamic_8"]),
    ]
    results: dict[str, dict[str, dict[str, Any]]] = {s_name: {} for s_name, _ in single_suites}
    results["continual_dynamic"] = {}

    for s_name, s_path in single_suites:
        for m_name in methods:
            slug = BASELINE_SLUGS[m_name]
            dec_cfg = build_baseline_decision_config(
                m_name,
                external_models_dir=ext_models_dir,
                device=device,
                for_evaluation=True,
                replan_mode="open_loop",
            )
            edir = eval_root / s_name / slug
            print(f"[Stage 4] 评估 [{s_name}] <- {m_name}...", flush=True)
            results[s_name][m_name] = _evaluate_single_suite(
                method_name=m_name,
                ckpt_path=baseline_checkpoints[m_name],
                suite_path=s_path,
                eval_dir=edir,
                decision_cfg=dec_cfg,
                device=device,
                resume=resume,
                smoke=smoke,
            )

    for m_name in methods:
        slug = BASELINE_SLUGS[m_name]
        dec_cfg = build_baseline_decision_config(
            m_name,
            external_models_dir=ext_models_dir,
            device=device,
            for_evaluation=True,
            replan_mode="open_loop",
        )
        edir = eval_root / "continual_dynamic" / slug
        print(f"[Stage 4] 评估 [continual_dynamic] <- {m_name}...", flush=True)
        results["continual_dynamic"][m_name] = _evaluate_continual_tracks(
            method_name=m_name,
            ckpt_path=baseline_checkpoints[m_name],
            track_paths=suites["continual_dynamic"],
            eval_dir=edir,
            decision_cfg=dec_cfg,
            device=device,
            resume=resume,
            smoke=smoke,
        )

    report = {
        "mode": run_tag,
        "seed": int(seed),
        "device": str(device),
        "selection_profile": "collision_free_success",
        "elapsed_seconds": time.perf_counter() - t_start,
        "pretrain_checkpoint": {"path": str(pretrain_best), "sha256": _sha256(pretrain_best)},
        "external_neural_models": {
            k: {
                "path": str((ext_models_dir / f"{k}.pt").resolve()),
                "best_val_cost": ext_reports[k].get("best_val_cost"),
            }
            for k in ext_reports
        },
        "baseline_checkpoints": {
            m: {"path": str(p), "sha256": _sha256(p)} for m, p in baseline_checkpoints.items()
        },
        "suite_checks": suite_checks,
        "results": results,
    }
    with _acquire_run_lock(report_dir / ".report.lock"):
        write_json(report_dir / "baseline_report.json", report)
        (report_dir / "baseline_tables.md").write_text(_render_markdown_tables(results), encoding="utf-8")
        _write_csv_summary(report_dir / "baseline_metrics.csv", results)
    print(f"\n完成！报告已保存至：{report_dir / 'baseline_tables.md'}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="全动态海洋场景 Liu TVT 七大外部基线统一重训与评估流水线")
    parser.add_argument("--output-root", type=Path, default=Path(DEFAULT_OUT_ROOT))
    parser.add_argument("--suite-root", type=Path, default=Path(DEFAULT_DYNAMIC_SUITE_ROOT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--methods", nargs="+", choices=list(BASELINE_ORDER), default=list(BASELINE_ORDER))
    parser.add_argument("--smoke-test", action="store_true", help="小预算端到端全链路验收模式")
    parser.add_argument("--no-resume", action="store_true", help="禁用断点续跑（不复用旧权重；覆盖已完成目录仍须显式传入 --overwrite-completed）")
    parser.add_argument("--external-steps", type=int, default=None, help="覆盖外部神经高层训练步数")
    parser.add_argument(
        "--pretrain-strategy",
        choices=list(PRETRAIN_STRATEGIES),
        default="scheme_b_damage",
        help="Stage 1 预训练策略（当前固定采用已验证最佳的 scheme_b_damage）",
    )
    parser.add_argument("--pretrain-only", action="store_true", help="仅运行 Stage 0 与 Stage 1 预训练对照")
    parser.add_argument("--external-only", action="store_true", help="仅运行至 Stage 2 外部神经高层模型训练")
    parser.add_argument("--finetune-only", action="store_true", help="仅运行至 Stage 3 微调（不写 Stage 4 汇总报告，供多进程并行微调）")
    parser.add_argument("--pretrained", type=Path, default=None, help="直接复用已有动态 single_leg 预训练 best.pt，跳过 Stage 1")
    parser.add_argument(
        "--external-models-dir",
        type=Path,
        default=None,
        help="直接复用已有 Stage 2 外部神经高层模型目录（解耦高层权重与 Stage 3 微调种子）",
    )
    parser.add_argument("--overwrite-completed", action="store_true", help="显式允许覆盖同目录下指纹不匹配的已完成训练目录")
    parser.add_argument("--num-envs", type=int, default=1, help="多进程并行环境采样数（>1 时自动启用批量更新与异步重叠加速）")
    args = parser.parse_args(argv)
    return run_pipeline(
        output_root=args.output_root,
        suite_root=args.suite_root,
        device=args.device,
        seed=args.seed,
        methods=tuple(args.methods),
        smoke=bool(args.smoke_test),
        resume=not bool(args.no_resume),
        external_steps=args.external_steps,
        pretrain_strategy=args.pretrain_strategy,
        pretrain_only=bool(args.pretrain_only),
        external_only=bool(args.external_only),
        finetune_only=bool(args.finetune_only),
        pretrained_checkpoint=args.pretrained,
        external_models_dir=args.external_models_dir,
        overwrite_completed=bool(args.overwrite_completed),
        num_envs=int(args.num_envs),
    )


if __name__ == "__main__":
    main()
