"""全程实验 3（`exp/03-replay-from-start`，Arm P0）：从多目标微调第 0 步开始的预测漏报有限优先回放 + 在线残差能力更新（SafeStep OFF）。

严格对齐 experiments/CoEvoLoopExperiments.md §9 及已审实验 2/3 口径：
  1. 与全程实验 2（Arm R0，`exp/02-regret-from-start`）逐字节复用 `online_coevolution_from_start_v1.json` 与
     `from_start_common.py`，以及完全相同的 18 文件独立只读输入包 `coevo_exp_from_start_inputs_v1`；
  2. 从 Stage 1 单航段预训练权重 `pretrain_base`（Actor-only 迁移，同步 Actor target；Critic、优化器与回放池
     从零新建，`resume_from=None`）与纯净 F0 + 零残差 v000 出发，全程连续训练 0 → 1M（种子 s 的初始环境基种子
     为 s，不切 s+5000、不重建环境、不清空历史，严禁读取 shared_500k / D1 / F1 / nn_ecs / CFM_step0）；
  3. 用 D0 按 §9.2 确定性重建并核验 `d0_f0_splits.json`（与 R0 同哈希 `507b3992...`），同种子划出 485 个固定
     开发锚点（与 R0 同种子完全共享同一编号与哈希）与 4,365 个混采母回合；
  4. 前 25k 按迁移策略采样预热（0 次 TD3 梯度更新），期间可登记满足条件的漏报，开训后仅抽取仍未过期且未被覆写
     的有效条目；50k..950k 共 19 窗（全部单窗 ≤ 5,000 步、单种子 ≤ 95,000 步用于普通确定性航段，定向与复测
     均为 0，`record_regret=False`）；50k/500k/1M 结清待执行更新后累计 Critic 更新数分别为 12,500 / 237,500 / 487,500；
  5. Arm P0 部署 1M `latest.pt` + 冻结 F0 + 训练中最后真实生效的不可变残差版本，关闭全部训练期反馈与 SafeStep；
  6. 模式隔离：export_config / start_smoke / train / eval / all / aggregate（aggregate 100% 严格只读，主对照统一
     报告 `R0_minus_P0`（方向 R0 − P0），并支持 `P0_minus_P` / `P0_minus_F` / `P0_minus_A`，附 §9.3 解释边界、
     跨臂统一撞损漏报代理与双路径快照存储同口径开销对比）。
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import torch

from Decision import make_selector
from Decision.coevo.selector import clear_model_cache
from Env.env import ENV_PHYSICS_VERSION
from Env.vec_env import compute_worker_seed
from experiments.coevo_benchmark.eval_ablation_suite import (
    compute_arm_summary,
    compute_paired_comparison,
    evaluate_arm_seed,
    load_and_verify_confirm_v3_bindings_from_root,
    load_verified_arm_eval_readonly,
)
from experiments.coevo_benchmark.eval_coevo import make_coevo_decision_config
from experiments.coevo_benchmark.exp03_error_replay import ErrorReplayHook
from experiments.coevo_benchmark.from_start_common import (
    DEFAULT_FROM_START_ONLINE_COEVO_CONFIG_PATH,
    EXPECTED_GROUP_A_MANIFEST_SHA256,
    EXPECTED_PRETRAIN_BASE_SHA256,
    EXPECTED_PRETRAIN_SUMMARY_SHA256,
    EXPECTED_PURE_D0_SHA256,
    EXPECTED_PURE_F0_SHA256,
    PAIR_INTERPRETATION_NOTES,
    REL_CONFIRM_SCENE_ROOT,
    REL_D0_DATASET,
    REL_F0_CKPT,
    REL_GROUP_A_MANIFEST,
    REL_PHASE3B_MANIFEST,
    REL_PRETRAIN_BASE_CKPT,
    REL_PRETRAIN_BASE_SUMMARY,
    REL_VAL_SUITE,
    canonical_json_sha256,
    collect_storage_overhead,
    compute_d0_anchor_splits_for_seeds,
    compute_overhead_pair_deltas,
    compute_paired_unseen_miss_deltas,
    compute_unseen_miss_diagnostics,
    finite_float_or_none,
    load_from_start_online_config,
    load_readonly_exp01_arm_f,
    load_readonly_from_start_arm,
    load_readonly_group_a_evals,
    load_readonly_midpoint_online_arm,
    reconstruct_and_verify_d0_splits,
    render_from_start_markdown,
    sync_immutable_run_reports,
    sync_top_level_manifests_to_drive,
    verify_arm_eval_binding_readonly,
    verify_from_start_input_manifest_isolation,
    verify_from_start_manifest_readonly,
)
from experiments.coevo_benchmark.input_migration import (
    RestrictedPathMapper,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    sync_batch_to_drive_atomic,
    verify_portable_path_matches_relpath,
)
from experiments.coevo_benchmark.online_capability import OnlineCapabilityUpdater
from experiments.coevo_benchmark.run_ablation_group_a import (
    FULL_BUDGET_STEPS,
    _create_smoke_scenes,
    _git_info,
    build_ablation_td3_config,
)
from experiments.coevo_benchmark.run_phase1_ecs_control import (
    PHASE1B_TRAINING_SPEC,
    REWARD_PROFILES_PHASE1B,
    _inspect_trained_run_accounting,
)
from experiments.coevo_benchmark.run_phase3a_multiseed_train import (
    PHASE3A_SEEDS,
    _expected_critic_updates_exact,
    _stable_training_runtime_fingerprint,
)
from experiments.coevo_benchmark.run_step3a_orthogonal import collect_runtime_env_fingerprint
from runtime import (
    build_env,
    create_agent,
    create_encoder,
    initialize_pretrained,
    project_path,
    resolve_device,
)
from trainer import train as run_trainer

DEFAULT_EXP03_FROM_START_OUT_ROOT = "Results/coevo_experiments/colab/exp03_replay_from_start"
DEFAULT_EXP03_FROM_START_SMOKE_OUT_ROOT = "Results/coevo_experiments/colab/exp03_replay_from_start_smoke"

EXP03_FROM_START_PREFIX = "exp03_from_start"
EXP03_FROM_START_EXPERIMENT_ID = "exp03_replay_from_start"

EXP03_FROM_START_CORE_DEPENDENCY_FILES: tuple[str, ...] = (
    "Baseline/common.py",
    "Baseline/TD3/agent.py",
    "Env/env.py",
    "Env/domain_evolution.py",
    "Env/observation.py",
    "Env/rewards.py",
    "Env/vec_env.py",
    "Decision/coevo/features.py",
    "Decision/coevo/models.py",
    "Decision/coevo/selector.py",
    "Decision/coevo/tour_solver.py",
    "runtime.py",
    "trainer.py",
    "evaluator.py",
    "experiments/coevo_benchmark/input_migration.py",
    "experiments/coevo_benchmark/eval_ablation_suite.py",
    "experiments/coevo_benchmark/colab_launcher.py",
    "experiments/coevo_benchmark/configs/online_coevolution_from_start_v1.json",
    "experiments/coevo_benchmark/online_capability.py",
    "experiments/coevo_benchmark/from_start_common.py",
    "experiments/coevo_benchmark/exp03_error_replay.py",
    "experiments/coevo_benchmark/run_exp03_replay_from_start.py",
)


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")


def _short_head() -> str:
    h = _git_info().get("head") or ""
    return h[:8] if h else "nogit"


def _default_run_id(mode: str, seeds: list[int], smoke: bool) -> str:
    stag = "s" + "".join(str(s) for s in seeds)
    prefix = "exp03_p0_smoke" if smoke else "exp03_p0"
    return f"{prefix}_{stag}_{mode}_{_utc_stamp()}_{_short_head()}"


def _build_input_mapper(
    input_root: Path,
    input_manifest: Path | None,
    *,
    smoke: bool,
) -> RestrictedPathMapper:
    if input_manifest is not None:
        mapper = RestrictedPathMapper.from_manifest(input_root, input_manifest)
        verify_from_start_input_manifest_isolation(mapper)
        return mapper
    repo_root = project_path(".").resolve()
    return RestrictedPathMapper(
        original_root=str(repo_root),
        mapped_root=input_root.resolve(),
        allowed_relpaths=None,
        input_id="local_workspace_smoke" if smoke else "local_workspace",
    )


def _collect_code_sha256() -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in EXP03_FROM_START_CORE_DEPENDENCY_FILES:
        p = project_path(rel)
        if not p.is_file():
            raise FileNotFoundError(f"核心源码或配置文件缺失：{p}")
        out[rel] = sha256_file(p)
    return out


def build_exp03_from_start_config_dict(
    *,
    online_cfg: dict[str, Any],
    online_cfg_sha256: str,
    smoke: bool = False,
    num_envs: int = 8,
    total_steps: int = FULL_BUDGET_STEPS,
    snapshot_every: int = 50_000,
    pretrain_base_sha256: str = EXPECTED_PRETRAIN_BASE_SHA256,
    pretrain_summary_sha256: str | None = EXPECTED_PRETRAIN_SUMMARY_SHA256,
    f0_sha256: str = EXPECTED_PURE_F0_SHA256,
    d0_sha256: str = EXPECTED_PURE_D0_SHA256,
) -> dict[str, Any]:
    """构建全程实验 3（Arm P0）正式/冒烟确定性配置字典（供 --mode export_config 离线哈希与运行绑定）。"""
    eff_tot = 96 if smoke else int(total_steps)
    eff_nenv = 2 if smoke else int(num_envs)
    eff_snap = 32 if smoke else int(snapshot_every)
    eff_lstarts = 16 if smoke else int(PHASE1B_TRAINING_SPEC["learning_starts"])
    eff_tf = eff_nenv if smoke else int(PHASE1B_TRAINING_SPEC["train_freq"])
    eff_gs = max(1, eff_nenv // 2) if smoke else int(PHASE1B_TRAINING_SPEC["gradient_steps"])
    eff_bsz = 8 if smoke else int(PHASE1B_TRAINING_SPEC["batch_size"])
    exp_tot_upd = _expected_critic_updates_exact(eff_tot, eff_lstarts, eff_bsz, eff_tf, eff_gs)
    exp_50k_upd = (
        int(_expected_critic_updates_exact(50_000, eff_lstarts, eff_bsz, eff_tf, eff_gs))
        if (not smoke and eff_tot >= 50_000)
        else None
    )
    exp_500k_upd = (
        int(_expected_critic_updates_exact(500_000, eff_lstarts, eff_bsz, eff_tf, eff_gs))
        if (not smoke and eff_tot >= 500_000)
        else None
    )

    sc = online_cfg["shared_online_capability"]
    e3 = online_cfg["exp03_error_replay"]
    if smoke:
        eff_triggers = [32, 64]
        eff_win_budget = 60
        eff_max_seed_sim = eff_win_budget * len(eff_triggers)
        eff_max_upd = 4
        eff_max_leg_steps = 15
        eff_snap_sample_every = 1
        eff_max_index = 256
        eff_expiry = 40
        eff_pre_ctx = 5
    else:
        eff_triggers = [int(x) for x in sc["trigger_steps"]]
        eff_win_budget = int(sc["window_sim_step_budget"])
        eff_max_seed_sim = int(sc["max_seed_sim_steps"])
        eff_max_upd = int(sc["max_updates_per_window"])
        eff_max_leg_steps = int(sc["max_rollout_steps_per_leg"])
        eff_snap_sample_every = int(sc["decision_snapshot_sample_every"])
        eff_max_index = int(e3["max_index_entries"])
        eff_expiry = int(e3["expiry_main_steps"])
        eff_pre_ctx = int(e3["pre_event_context_steps"])

    return {
        "experiment_id": EXP03_FROM_START_EXPERIMENT_ID,
        "schema_version": 1,
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "safestep_enabled": False,
        "deploy_arm": "P0",
        "controller_variant": "latest_1m",
        "online_coevolution_config_relpath": DEFAULT_FROM_START_ONLINE_COEVO_CONFIG_PATH,
        "online_coevolution_config_sha256": str(online_cfg_sha256),
        "online_coevolution_config": copy.deepcopy(online_cfg),
        "pretrain_base_relpath": REL_PRETRAIN_BASE_CKPT,
        "pretrain_base_sha256": str(pretrain_base_sha256),
        "pretrain_summary_relpath": REL_PRETRAIN_BASE_SUMMARY if pretrain_summary_sha256 is not None else None,
        "pretrain_summary_sha256": pretrain_summary_sha256,
        "f0_relpath": REL_F0_CKPT,
        "f0_sha256": str(f0_sha256),
        "d0_relpath": REL_D0_DATASET,
        "d0_sha256": str(d0_sha256),
        "hyperparams": {
            "start_step": 0,
            "total_steps": eff_tot,
            "num_envs": eff_nenv,
            "batch_size": eff_bsz,
            "train_freq": eff_tf,
            "gradient_steps": eff_gs,
            "learning_starts": eff_lstarts,
            "transfer_mode": "actor_only",
            "resume_from_checkpoint": None,
            "env_base_seed_rule": "seed",
            "expected_50k_critic_updates": exp_50k_upd,
            "expected_500k_critic_updates": exp_500k_upd,
            "expected_total_critic_updates": int(exp_tot_upd),
            "snapshot_every": eff_snap,
            "reward_profile": copy.deepcopy(REWARD_PROFILES_PHASE1B["ctrl_legacy_plus_ecs"]),
            "trigger_steps": eff_triggers,
            "window_sim_step_budget": eff_win_budget,
            "max_seed_sim_steps": eff_max_seed_sim,
            "targeted_budget_cap": 0,
            "max_updates_per_window": eff_max_upd,
            "max_rollout_steps_per_leg": eff_max_leg_steps,
            "decision_snapshot_sample_every": eff_snap_sample_every,
            "max_index_entries": eff_max_index,
            "expiry_main_steps": eff_expiry,
            "pre_event_context_steps": eff_pre_ctx,
            "priority_batch_fraction": float(e3["priority_batch_fraction"]),
            "max_priority_per_512_batch": int(e3["max_priority_per_512_batch"]),
            "worker_record_regret": False,
            "eval_record_regret": False,
            "eval_enable_online_calibration": False,
        },
    }


def _verify_branch_p0_run_portable(
    branch_dir: Path,
    *,
    out_root: Path | None,
    expected_seed: int,
    expected_manifest_sha: str,
    expected_config_sha: str,
    expected_online_cfg_sha: str,
    expected_total_steps: int,
    expected_critic_updates: int,
    expected_pretrain_sha: str,
    expected_pretrain_relpath: str,
    expected_cost_basis: str | None,
    expected_f0_sha: str,
    expected_f0_relpath: str,
    expected_d0_sha: str,
    expected_d0_splits_sha: str,
    expected_anchor_ids_sha: str,
    expected_trigger_steps: list[int],
    expected_max_seed_sim_steps: int,
    expected_num_envs: int,
    trusted_input_roots: list[str],
    require_done_marker: bool = True,
) -> dict[str, Any]:
    """跨机器严格只读核验全程实验 3（Arm P0）分支产物、无 500k 续训来源、Actor-only 初始化、零定向/复测与 D0 锚点。"""
    exp_dir = branch_dir.resolve()
    latest_p = exp_dir / "models" / "latest.pt"
    best_p = exp_dir / "models" / "best.pt"
    tsum_p = exp_dir / "training_summary.json"
    coev_p = exp_dir / "coevolution_summary.json"
    marker_p = exp_dir / "branch_p0_done.json"

    req_paths = [exp_dir, latest_p, best_p, tsum_p, coev_p]
    if require_done_marker:
        req_paths.append(marker_p)
    for p in req_paths:
        if p.is_symlink() or not p.exists():
            raise FileNotFoundError(f"全程实验 3（P0）分支产物缺失或含非法符号链接：{p}")

    tsum = json.loads(tsum_p.read_text(encoding="utf-8"))
    if not bool(tsum.get("training_completed")):
        raise RuntimeError(f"training_summary 未标记 training_completed=True：{tsum_p}")
    if int(tsum.get("seed", -999)) != int(expected_seed):
        raise RuntimeError(f"training_summary seed 失配：{tsum.get('seed')} != {expected_seed}")
    if tsum.get("resume_source") is not None:
        raise RuntimeError(f"全程训练 P0 严禁包含 resume_source（禁止加载 shared_500k）：{tsum.get('resume_source')}")

    src_ckpt = tsum.get("source_checkpoint")
    if not isinstance(src_ckpt, dict):
        raise RuntimeError(f"全程训练 P0 缺少 source_checkpoint 元数据：{tsum_p}")
    if src_ckpt.get("sha256") != expected_pretrain_sha:
        raise RuntimeError(f"P0 pretrain_base SHA256 失配：{src_ckpt.get('sha256')} != {expected_pretrain_sha}")
    if src_ckpt.get("transfer_mode") != "actor_only":
        raise RuntimeError(f"P0 必须为 actor_only 迁移，收到：{src_ckpt.get('transfer_mode')!r}")
    if list(src_ckpt.get("transferred_components") or []) != ["actor"]:
        raise RuntimeError(f"P0 仅允许迁移 Actor，收到：{src_ckpt.get('transferred_components')}")
    if src_ckpt.get("experiment") != "pi1_direct":
        raise RuntimeError(f"P0 预训练来源必须为 pi1_direct，收到：{src_ckpt.get('experiment')!r}")
    if expected_cost_basis is not None and src_ckpt.get("cost_basis") != expected_cost_basis:
        raise RuntimeError(
            f"P0 pretrain_base cost_basis 失配：{src_ckpt.get('cost_basis')!r} != {expected_cost_basis!r}"
        )
    verify_portable_path_matches_relpath(
        src_ckpt.get("path", ""),
        expected_pretrain_relpath,
        trusted_input_roots,
        label="source_checkpoint.path",
    )

    latest_obj = torch.load(latest_p, map_location="cpu", weights_only=True)
    latest_meta = latest_obj.get("metadata") or {}
    if int(latest_meta.get("seed", -999)) != int(expected_seed):
        raise RuntimeError(f"latest.pt metadata.seed 失配：{latest_meta.get('seed')} != {expected_seed}")
    if int(latest_meta.get("global_step", -1)) != int(expected_total_steps):
        raise RuntimeError(f"latest.pt global_step 失配：{latest_meta.get('global_step')} != {expected_total_steps}")
    if int(latest_obj.get("update_count", -1)) != int(expected_critic_updates):
        raise RuntimeError(f"latest.pt update_count 失配：{latest_obj.get('update_count')} != {expected_critic_updates}")

    acct = _inspect_trained_run_accounting(exp_dir, best_p)
    if int(acct["actual_new_env_steps"]) != int(expected_total_steps):
        raise RuntimeError(f"实际训练步数失配：{acct['actual_new_env_steps']} != {expected_total_steps}")
    if int(acct["actual_critic_updates"]) != int(expected_critic_updates):
        raise RuntimeError(f"实际 Critic 更新数失配：{acct['actual_critic_updates']} != {expected_critic_updates}")

    # 全程连续训练：环境基种子为 seed s（绝不切 s+5000）
    wprov = tsum.get("worker_provenance") or []
    if len(wprov) != int(expected_num_envs):
        raise RuntimeError(f"worker_provenance 长度失配：{len(wprov)} != {expected_num_envs}")
    exp_wseeds = [int(compute_worker_seed(int(expected_seed), i)) for i in range(int(expected_num_envs))]
    got_wseeds = [int(w["worker_seed"]) for w in wprov]
    if got_wseeds != exp_wseeds:
        raise RuntimeError(f"P0 worker 种子序列失配（应基于基种子 s={expected_seed}）：{got_wseeds} != {exp_wseeds}")
    for i, w in enumerate(wprov):
        if w.get("decision_strategy") != "coevo_cfm":
            raise RuntimeError(f"worker[{i}] 策略非 coevo_cfm：{w}")
        if w.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError(f"worker[{i}] F0 SHA256 失配：{w.get('decision_model_sha256')} != {expected_f0_sha}")
        verify_portable_path_matches_relpath(
            w.get("decision_model_path", ""),
            expected_f0_relpath,
            trusted_input_roots,
            label=f"worker[{i}].decision_model_path",
        )

    coev = json.loads(coev_p.read_text(encoding="utf-8"))
    if coev.get("experiment") != "exp03_error_replay" or int(coev.get("seed", -999)) != int(expected_seed):
        raise RuntimeError(f"coevolution_summary.json 标识失配：{coev_p}")
    if [int(x) for x in (coev.get("trigger_steps") or [])] != [int(x) for x in expected_trigger_steps]:
        raise RuntimeError(f"P0 trigger_steps 失配：{coev.get('trigger_steps')} != {expected_trigger_steps}")
    if int(coev.get("expected_windows", -1)) != len(expected_trigger_steps):
        raise RuntimeError(f"P0 expected_windows 失配：{coev.get('expected_windows')} != {len(expected_trigger_steps)}")
    if int(coev.get("windows_executed", -1)) != len(expected_trigger_steps):
        raise RuntimeError(f"P0 windows_executed 未完成全部窗口：{coev.get('windows_executed')} != {len(expected_trigger_steps)}")

    sim_steps = coev.get("sim_steps") or {}
    if int(sim_steps.get("max_seed_budget", -1)) != int(expected_max_seed_sim_steps):
        raise RuntimeError(f"P0 max_seed_budget 失配：{sim_steps.get('max_seed_budget')} != {expected_max_seed_sim_steps}")
    if int(sim_steps.get("targeted_used", -1)) != 0 or int(sim_steps.get("retest_used", -1)) != 0:
        raise RuntimeError(f"P0 严禁消耗任何定向或复测仿真步：{sim_steps}")
    sim_used = int(sim_steps.get("total_used", -1))
    if sim_used < 0 or sim_used > int(expected_max_seed_sim_steps):
        raise RuntimeError(f"P0 附加仿真步数越界：{sim_used} > {expected_max_seed_sim_steps}")

    upd = coev.get("updater") or {}
    if upd.get("f0_sha256") != expected_f0_sha:
        raise RuntimeError("P0 updater f0_sha256 失配")
    anc_meta = upd.get("anchor_meta") or {}
    if anc_meta.get("d1_npz_sha256") != expected_d0_sha:
        raise RuntimeError(f"P0 anchor 数据集必须为 D0（SHA 失配）：{anc_meta.get('d1_npz_sha256')} != {expected_d0_sha}")
    if anc_meta.get("splits_json_sha256") != expected_d0_splits_sha:
        raise RuntimeError("P0 anchor splits_json_sha256 失配")
    if anc_meta.get("anchor_episode_ids_sha256") != expected_anchor_ids_sha:
        raise RuntimeError("P0 anchor_episode_ids_sha256 失配")

    last_v = coev.get("last_active_version") or {}
    ver_id = int(last_v.get("version_id", -1))
    ver_rel = str(last_v.get("version_relpath") or "")
    ver_sha = str(last_v.get("version_sha256") or "")
    if ver_id < 0 or not ver_rel.startswith("online_capability/versions/"):
        raise RuntimeError(f"P0 非法 last_active_version：{last_v}")
    ver_path = (exp_dir / ver_rel).resolve()
    if ver_path.is_symlink() or not ver_path.is_file():
        raise FileNotFoundError(f"P0 最后生效残差版本文件缺失或为符号链接：{ver_path}")
    got_ver_sha = sha256_file(ver_path)
    if got_ver_sha != ver_sha:
        raise RuntimeError(f"P0 最后生效残差版本 SHA256 失配：{got_ver_sha} != {ver_sha}")

    got_latest_sha = sha256_file(latest_p)
    got_best_sha = sha256_file(best_p)
    done_wall_seconds: float | None = None
    if require_done_marker:
        mk = json.loads(marker_p.read_text(encoding="utf-8"))
        if mk.get("experiment_id") != EXP03_FROM_START_EXPERIMENT_ID:
            raise RuntimeError(f"branch_p0_done.json experiment_id 失配：{mk.get('experiment_id')}")
        if mk.get("manifest_sha256") != expected_manifest_sha:
            raise RuntimeError("branch_p0_done.json manifest_sha256 失配")
        if mk.get("config_sha256") != expected_config_sha:
            raise RuntimeError("branch_p0_done.json config_sha256 失配")
        if mk.get("online_coevolution_config_sha256") != expected_online_cfg_sha:
            raise RuntimeError("branch_p0_done.json online_coevolution_config_sha256 失配")
        if int(mk.get("seed", -999)) != int(expected_seed):
            raise RuntimeError("branch_p0_done.json seed 失配")
        if mk.get("pretrain_base_sha256") != expected_pretrain_sha:
            raise RuntimeError("branch_p0_done.json pretrain_base_sha256 失配")
        if mk.get("latest_ckpt_sha256") != got_latest_sha:
            raise RuntimeError("branch_p0_done.json latest_ckpt_sha256 失配")
        if mk.get("best_ckpt_sha256") != got_best_sha:
            raise RuntimeError("branch_p0_done.json best_ckpt_sha256 失配")
        if mk.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError("branch_p0_done.json decision_model_sha256 失配")
        if mk.get("d0_npz_sha256") != expected_d0_sha or mk.get("d0_splits_sha256") != expected_d0_splits_sha:
            raise RuntimeError("branch_p0_done.json D0/划分 SHA256 失配")
        if int(mk.get("last_active_version_id", -1)) != ver_id:
            raise RuntimeError("branch_p0_done.json last_active_version_id 失配")
        if mk.get("last_active_version_sha256") != got_ver_sha:
            raise RuntimeError("branch_p0_done.json last_active_version_sha256 失配")
        if mk.get("anchor_episode_ids_sha256") != expected_anchor_ids_sha:
            raise RuntimeError("branch_p0_done.json anchor_episode_ids_sha256 失配")
        if int(mk.get("actual_new_env_steps", -1)) != int(expected_total_steps):
            raise RuntimeError("branch_p0_done.json actual_new_env_steps 失配")
        if int(mk.get("actual_critic_updates", -1)) != int(expected_critic_updates):
            raise RuntimeError("branch_p0_done.json actual_critic_updates 失配")
        if list(mk.get("worker_seeds") or []) != exp_wseeds:
            raise RuntimeError("branch_p0_done.json worker_seeds 失配")
        done_wall_seconds = finite_float_or_none(mk.get("wall_seconds"))

    idx_est = (coev.get("error_replay_diagnostics") or {}).get("estimated_index_memory_bytes")
    storage = collect_storage_overhead(
        exp_dir,
        out_root=out_root,
        seed=expected_seed,
        snapshot_state_filename="priority_index_state.pt",
        priority_index_arrays_estimated_bytes=int(idx_est) if idx_est is not None else None,
    )

    return {
        "seed": int(expected_seed),
        "run_dir": str(exp_dir),
        "latest_ckpt": str(latest_p.resolve()),
        "latest_ckpt_sha256": got_latest_sha,
        "best_ckpt": str(best_p.resolve()),
        "best_ckpt_sha256": got_best_sha,
        "pretrain_base_relpath": expected_pretrain_relpath,
        "pretrain_base_sha256": expected_pretrain_sha,
        "pretrain_cost_basis": src_ckpt.get("cost_basis"),
        "source_training_steps": int(src_ckpt.get("training_steps", 0)),
        "actual_new_env_steps": int(acct["actual_new_env_steps"]),
        "actual_critic_updates": int(acct["actual_critic_updates"]),
        "decision_model_relpath": expected_f0_relpath,
        "decision_model_sha256": expected_f0_sha,
        "d0_npz_sha256": expected_d0_sha,
        "d0_splits_sha256": expected_d0_splits_sha,
        "last_active_version_id": ver_id,
        "last_active_version_relpath": ver_rel,
        "last_active_version_path": str(ver_path),
        "last_active_version_sha256": got_ver_sha,
        "anchor_episode_ids_sha256": expected_anchor_ids_sha,
        "worker_seeds": got_wseeds,
        "train_wall_seconds": done_wall_seconds,
        "training_loop_elapsed_seconds": finite_float_or_none(tsum.get("training_elapsed_seconds")),
        "storage_overhead_bytes": storage,
        "coevolution": coev,
    }


def run_start_smoke(
    *,
    seed: int,
    pretrain_path: Path,
    f0_path: Path,
    d0_path: Path,
    val_suite_path: Path,
    online_cfg: dict[str, Any],
    online_cfg_sha256: str,
    output_dir: Path,
    device: str,
    smoke: bool,
) -> dict[str, Any]:
    """全程实验 3（P0）隔离起点冒烟：核验 Actor-only 初始化、空回放池、D0 划分与 F0 norm_stats 一致及 v000==F0（绝不触碰确认集）。"""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)
    torch.set_num_threads(1)

    d0_splits_p = output_dir / "d0_f0_splits.json"
    d0_pack = reconstruct_and_verify_d0_splits(
        d0_path,
        f0_path,
        output_splits_path=d0_splits_p,
        smoke=smoke,
    )
    anchor_by_seed = compute_d0_anchor_splits_for_seeds(
        d0_path,
        d0_splits_p,
        [seed],
        online_cfg=online_cfg,
        smoke=smoke,
    )

    cfg = build_ablation_td3_config(
        stage_label=f"start_smoke_p0_s{seed}",
        seed=seed,
        cfm_ckpt=f0_path,
        val_suite_path=val_suite_path,
        output_root=output_dir / "_tmp_cfg",
        total_timesteps=96 if smoke else FULL_BUDGET_STEPS,
        device=str(dev),
        num_envs=2 if smoke else 8,
        env_seed_override=None,
        smoke=smoke,
    )
    env_probe = build_env(cfg["training_stages"][0], "closed")
    try:
        encoder = create_encoder(env_probe, cfg.get("observation"))
        agent = create_agent(cfg, encoder.state_dim, dev, int(seed))
        src_meta = initialize_pretrained(agent, pretrain_path, encoder, transfer_mode="actor_only")
    finally:
        env_probe.close()

    pretrain_obj = torch.load(pretrain_path, map_location="cpu", weights_only=True)
    actor_max_diff = max(
        float((agent.actor.state_dict()[k].detach().cpu() - pretrain_obj["actor"][k].cpu()).abs().max().item())
        for k in pretrain_obj["actor"].keys()
    )
    actor_tgt_max_diff = max(
        float((agent.actor_target.state_dict()[k].detach().cpu() - pretrain_obj["actor"][k].cpu()).abs().max().item())
        for k in pretrain_obj["actor"].keys()
    )
    critic_max_diff = max(
        float((agent.critic.state_dict()[k].detach().cpu() - pretrain_obj["critic"][k].cpu()).abs().max().item())
        for k in pretrain_obj["critic"].keys()
    )
    if actor_max_diff != 0.0 or actor_tgt_max_diff != 0.0:
        raise RuntimeError(f"Actor-only 迁移后 Actor 或 Actor_target 与 pretrain_base 不一致：{actor_max_diff}/{actor_tgt_max_diff}")
    if critic_max_diff == 0.0:
        raise RuntimeError("Actor-only 迁移误复制了预训练 Critic 权重！")
    buf_size = 0 if agent.buffer is None else int(len(agent.buffer))
    if buf_size != 0 or int(agent.update_count) != 0:
        raise RuntimeError(f"起点回放池或更新计数未归零：buffer={buf_size}, updates={agent.update_count}")

    probe_rng = np.random.default_rng(20261226 + int(seed))
    probe_states = probe_rng.normal(0.0, 0.25, size=(8, encoder.state_dim)).astype(np.float32)
    det_actions = agent.act_batch(probe_states, deterministic=True)

    smoke_vers_dir = output_dir / f"v000_check_s{seed}"
    if smoke_vers_dir.exists():
        shutil.rmtree(smoke_vers_dir)
    updater = OnlineCapabilityUpdater(
        f0_path=f0_path,
        d1_npz_path=d0_path,
        splits_json_path=d0_splits_p,
        online_cfg=online_cfg,
        seed=seed,
        device=dev,
        versions_dir=smoke_vers_dir,
        expected_f0_sha256=sha256_file(f0_path),
    )
    v000_path = updater.published_version_path
    assert v000_path is not None

    val_obj = json.loads(val_suite_path.read_text(encoding="utf-8"))
    f0_dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        f0_path,
        device=str(dev),
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
        seed=0,
    )
    v0_dec_cfg = copy.deepcopy(f0_dec_cfg)
    v0_dec_cfg["online_residual_path"] = str(v000_path)
    v0_dec_cfg["record_regret"] = False

    clear_model_cache()
    decision_checks: list[dict[str, Any]] = []
    for case in val_obj["cases"][:4]:
        sel_f0 = make_selector(copy.deepcopy(f0_dec_cfg))
        sel_v0 = make_selector(copy.deepcopy(v0_dec_cfg))
        e1 = build_env({"env": val_obj["env"]}, val_obj["task"], scene=case["scene"])
        e2 = build_env({"env": val_obj["env"]}, val_obj["task"], scene=case["scene"])
        try:
            e1.target_selector = sel_f0
            e2.target_selector = sel_v0
            e1.reset(seed=int(case["seed"]))
            e2.reset(seed=int(case["seed"]))
            tr_f0 = e1.decision_trace[0]
            tr_v0 = e2.decision_trace[0]
            if int(tr_f0["chosen"]) != int(tr_v0["chosen"]) or list(tr_f0["planned_tour"]) != list(tr_v0["planned_tour"]):
                raise RuntimeError(f"零残差 v000 与 F0 路由不一致：case={case['case_id']}")
            ucb_diff = abs(float(tr_f0["p_coll_ucb"]) - float(tr_v0["p_coll_ucb"]))
            if ucb_diff > 1e-6:
                raise RuntimeError(f"零残差 v000 与 F0 p_coll_ucb 偏差过大：{ucb_diff}")
            decision_checks.append(
                {
                    "case_id": case["case_id"],
                    "seed": int(case["seed"]),
                    "chosen": int(tr_f0["chosen"]),
                    "planned_tour": list(tr_f0["planned_tour"]),
                    "v0_f0_ucb_abs_diff": float(ucb_diff),
                    "feasible": bool(tr_v0.get("feasible", False)),
                }
            )
        finally:
            e1.close()
            e2.close()

    report = {
        "mode": "start_smoke",
        "experiment_id": EXP03_FROM_START_EXPERIMENT_ID,
        "seed": int(seed),
        "online_coevolution_config_sha256": online_cfg_sha256,
        "runtime_env_fingerprint": collect_runtime_env_fingerprint(str(dev)),
        "source_checkpoint": src_meta,
        "actor_init_max_abs_diff": actor_max_diff,
        "actor_target_init_max_abs_diff": actor_tgt_max_diff,
        "critic_fresh_vs_pretrain_max_abs_diff": critic_max_diff,
        "initial_buffer_size": int(buf_size),
        "initial_update_count": int(agent.update_count),
        "det_actions_head4": [[round(float(x), 7) for x in row] for row in det_actions[:4]],
        "d0_splits_sha256": d0_pack["splits_sha256"],
        "d0_splits_summary": d0_pack["summary"],
        "d0_norm_stats_diagnostics": d0_pack["norm_stats_diagnostics"],
        "anchor_split_summary": anchor_by_seed[seed],
        "v000_sha256": updater.published_version_sha256,
        "v000_f0_parity_checks": decision_checks,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    atomic_write_json(output_dir / f"start_smoke_seed_{seed}.json", report)
    return report


def run_exp03_from_start(
    *,
    mode: str = "all",
    input_root: str | Path = ".",
    input_manifest: str | Path | None = None,
    output_root: str | Path | None = None,
    online_config_path: str | Path | None = None,
    run_id: str | None = None,
    seeds: list[int] | tuple[int, ...] = PHASE3A_SEEDS,
    device: str = "cuda",
    num_envs: int = 8,
    total_steps: int = FULL_BUDGET_STEPS,
    snapshot_every: int = 50_000,
    drive_sync_dir: str | Path | None = None,
    local_exp02_from_start_root: str | Path | None = None,
    local_exp03_root: str | Path | None = None,
    local_exp01_root: str | Path | None = None,
    local_group_a_root: str | Path | None = None,
    resume: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """全程实验 3（Arm P0）主入口：支持 export_config / start_smoke / train / eval / all / aggregate。"""
    t_all = time.perf_counter()
    if mode not in ("export_config", "start_smoke", "train", "eval", "all", "aggregate"):
        raise ValueError(f"不支持的 mode：{mode}")

    online_cfg, online_cfg_sha, _ = load_from_start_online_config(online_config_path)

    if mode == "export_config":
        cfg_dict = build_exp03_from_start_config_dict(
            online_cfg=online_cfg,
            online_cfg_sha256=online_cfg_sha,
            smoke=smoke,
            num_envs=num_envs,
            total_steps=total_steps,
            snapshot_every=snapshot_every,
            pretrain_base_sha256=EXPECTED_PRETRAIN_BASE_SHA256,
            pretrain_summary_sha256=EXPECTED_PRETRAIN_SUMMARY_SHA256,
            f0_sha256=EXPECTED_PURE_F0_SHA256,
            d0_sha256=EXPECTED_PURE_D0_SHA256,
        )
        cfg_sha = canonical_json_sha256(cfg_dict)
        if output_root is not None:
            od = project_path(output_root).resolve()
            od.mkdir(parents=True, exist_ok=True)
            cp = od / f"{EXP03_FROM_START_PREFIX}_config.json"
            atomic_write_json(cp, cfg_dict)
            atomic_write_text(od / f"{EXP03_FROM_START_PREFIX}_config.sha256", f"{cfg_sha}  {cp.name}\n")
        return {
            "mode": "export_config",
            "experiment_id": EXP03_FROM_START_EXPERIMENT_ID,
            "config_sha256": cfg_sha,
            "online_coevolution_config_sha256": online_cfg_sha,
            "config": cfg_dict,
        }

    seed_seq = [int(s) for s in seeds]
    if not seed_seq or len(set(seed_seq)) != len(seed_seq):
        raise ValueError(f"seeds 必须非空且互异：{seed_seq}")

    formal_default_res = project_path(DEFAULT_EXP03_FROM_START_OUT_ROOT).resolve()
    if output_root is None:
        out_root = project_path(
            DEFAULT_EXP03_FROM_START_SMOKE_OUT_ROOT if smoke else DEFAULT_EXP03_FROM_START_OUT_ROOT
        ).resolve()
    else:
        out_root = project_path(output_root).resolve()
    if smoke and out_root == formal_default_res:
        raise ValueError(f"--smoke 严禁写入正式实验目录：{formal_default_res}")

    in_root = project_path(input_root).resolve()
    in_mf_p = project_path(input_manifest).resolve() if input_manifest is not None else None
    mapper = _build_input_mapper(in_root, in_mf_p, smoke=smoke)
    drive_root = Path(drive_sync_dir).resolve() if drive_sync_dir is not None else None
    eff_run_id = run_id or _default_run_id(mode, seed_seq, smoke)

    # 校验全部全程训练上游输入（严禁加载 shared_500k / D1 / F1）
    pretrain_p = mapper.resolve_relpath(REL_PRETRAIN_BASE_CKPT, expect_file=True, verify_hash=True)
    pretrain_sha = sha256_file(pretrain_p)
    f0_p = mapper.resolve_relpath(REL_F0_CKPT, expect_file=True, verify_hash=True)
    f0_sha = sha256_file(f0_p)
    d0_p = mapper.resolve_relpath(REL_D0_DATASET, expect_file=True, verify_hash=True)
    d0_sha = sha256_file(d0_p)
    val_suite_p = mapper.resolve_relpath(REL_VAL_SUITE, expect_file=True, verify_hash=True)

    pretrain_summary_sha: str | None = None
    expected_cost_basis: str | None = None
    if smoke:
        expected_ga_sha = None
        if (in_root / REL_PRETRAIN_BASE_SUMMARY).is_file():
            ps_p = mapper.resolve_relpath(REL_PRETRAIN_BASE_SUMMARY, expect_file=True, verify_hash=True)
            pretrain_summary_sha = sha256_file(ps_p)
        smoke_bind_path = in_root / "_smoke_scene_bindings.json"
        if smoke_bind_path.is_file():
            scene_bindings = json.loads(smoke_bind_path.read_text(encoding="utf-8"))
        elif mode == "start_smoke":
            scene_bindings = None
        else:
            scene_bindings = _create_smoke_scenes(out_root / "_smoke_scenes")["scene_bindings"]
    else:
        expected_ga_sha = EXPECTED_GROUP_A_MANIFEST_SHA256
        ga_mf_p = mapper.resolve_relpath(REL_GROUP_A_MANIFEST, expect_file=True, verify_hash=True)
        if sha256_file(ga_mf_p) != EXPECTED_GROUP_A_MANIFEST_SHA256:
            raise RuntimeError("输入包内 group_a_manifest.json SHA256 与预期不符")
        if pretrain_sha != EXPECTED_PRETRAIN_BASE_SHA256:
            raise RuntimeError(f"pretrain_base SHA256 失配：{pretrain_sha} != {EXPECTED_PRETRAIN_BASE_SHA256}")
        ps_p = mapper.resolve_relpath(REL_PRETRAIN_BASE_SUMMARY, expect_file=True, verify_hash=True)
        pretrain_summary_sha = sha256_file(ps_p)
        if pretrain_summary_sha != EXPECTED_PRETRAIN_SUMMARY_SHA256:
            raise RuntimeError(
                f"pretrain_base training_summary.json SHA256 失配："
                f"{pretrain_summary_sha} != {EXPECTED_PRETRAIN_SUMMARY_SHA256}"
            )
        expected_cost_basis = "run_summary"
        if f0_sha != EXPECTED_PURE_F0_SHA256:
            raise RuntimeError(f"纯净 F0 SHA256 失配：{f0_sha} != {EXPECTED_PURE_F0_SHA256}")
        if d0_sha != EXPECTED_PURE_D0_SHA256:
            raise RuntimeError(f"纯净 D0 SHA256 失配：{d0_sha} != {EXPECTED_PURE_D0_SHA256}")
        if mode == "start_smoke":
            scene_bindings = None
        else:
            p3b_mp = mapper.resolve_relpath(REL_PHASE3B_MANIFEST, expect_file=True, verify_hash=True)
            confirm_root = mapper.resolve_relpath(REL_CONFIRM_SCENE_ROOT, expect_file=False)
            scene_bindings = load_and_verify_confirm_v3_bindings_from_root(confirm_root, p3b_mp)

    exp_config = build_exp03_from_start_config_dict(
        online_cfg=online_cfg,
        online_cfg_sha256=online_cfg_sha,
        smoke=smoke,
        num_envs=num_envs,
        total_steps=total_steps,
        snapshot_every=snapshot_every,
        pretrain_base_sha256=pretrain_sha,
        pretrain_summary_sha256=pretrain_summary_sha,
        f0_sha256=f0_sha,
        d0_sha256=d0_sha,
    )
    config_sha = canonical_json_sha256(exp_config)
    hp = exp_config["hyperparams"]
    eff_total_steps = int(hp["total_steps"])
    eff_num_envs = int(hp["num_envs"])
    eff_snap_every = int(hp["snapshot_every"])
    exp_tot_updates = int(hp["expected_total_critic_updates"])
    eff_triggers = [int(x) for x in hp["trigger_steps"]]
    eff_win_budget = int(hp["window_sim_step_budget"])
    eff_max_seed_sim = int(hp["max_seed_sim_steps"])

    # --- 隔离起点冒烟模式（绝不触碰 confirm_v3_600k） ---
    if mode == "start_smoke":
        out_root.mkdir(parents=True, exist_ok=True)
        per_seed_smoke = {}
        for s in seed_seq:
            per_seed_smoke[str(s)] = run_start_smoke(
                seed=s,
                pretrain_path=pretrain_p,
                f0_path=f0_p,
                d0_path=d0_p,
                val_suite_path=val_suite_p,
                online_cfg=online_cfg,
                online_cfg_sha256=online_cfg_sha,
                output_dir=out_root / "start_smoke" / eff_run_id,
                device=device,
                smoke=smoke,
            )
        return {
            "mode": "start_smoke",
            "experiment_id": EXP03_FROM_START_EXPERIMENT_ID,
            "run_id": eff_run_id,
            "config_sha256": config_sha,
            "online_coevolution_config_sha256": online_cfg_sha,
            "seeds": seed_seq,
            "per_seed": per_seed_smoke,
        }

    assert scene_bindings is not None
    # 纯内存重建并核验 D0 划分与同种子锚点（aggregate 期间绝不落盘修改 out_root）
    d0_pack_mem = reconstruct_and_verify_d0_splits(d0_p, f0_p, output_splits_path=None, smoke=smoke)
    d0_splits_sha = str(d0_pack_mem["splits_sha256"])
    anchor_meta_by_seed = compute_d0_anchor_splits_for_seeds(
        d0_p,
        d0_pack_mem["splits_payload"],
        seed_seq,
        online_cfg=online_cfg,
        smoke=smoke,
    )
    anchor_sha_by_seed = {s: str(anchor_meta_by_seed[s]["anchor_episode_ids_sha256"]) for s in seed_seq}

    scene_digest = {
        "phase3b_manifest_sha256": scene_bindings.get("phase3b_manifest_sha256"),
        "num_scene_files": int(scene_bindings["num_scene_files"]),
        "iid_sha256": scene_bindings["iid_confirm_320"]["sha256"],
        "iid_num_cases": int(scene_bindings["iid_confirm_320"]["num_cases"]),
        "continual_tracks": [
            {"track_id": t["track_id"], "sha256": t["sha256"], "num_cases": int(t["num_cases"])}
            for t in scene_bindings["continual_dynamic"]["tracks"]
        ],
    }

    code_sha = _collect_code_sha256()
    manifest_path = out_root / f"{EXP03_FROM_START_PREFIX}_manifest.json"
    manifest_sha_path = out_root / f"{EXP03_FROM_START_PREFIX}_manifest.sha256"
    config_path = out_root / f"{EXP03_FROM_START_PREFIX}_config.json"
    config_sha_path = out_root / f"{EXP03_FROM_START_PREFIX}_config.sha256"
    d0_splits_path = out_root / "d0_f0_splits.json"

    if mode == "aggregate":
        manifest, manifest_sha = verify_from_start_manifest_readonly(
            out_root,
            prefix=EXP03_FROM_START_PREFIX,
            expected_experiment_id=EXP03_FROM_START_EXPERIMENT_ID,
            expected_smoke=smoke,
            expected_config_sha=config_sha,
            expected_online_cfg_sha=online_cfg_sha,
            expected_d0_splits_sha=d0_splits_sha,
            expected_hyperparams=hp,
            expected_scene_bindings_digest=scene_digest,
            expected_input_manifest_sha=mapper.manifest_sha256,
            expected_code_sha=None,
            strict_code_match=False,
        )
    elif resume:
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"--resume 要求既有且完整的 {manifest_path.name}，禁止在缺失清单时新建或覆盖：{manifest_path}"
            )
        manifest, manifest_sha = verify_from_start_manifest_readonly(
            out_root,
            prefix=EXP03_FROM_START_PREFIX,
            expected_experiment_id=EXP03_FROM_START_EXPERIMENT_ID,
            expected_smoke=smoke,
            expected_config_sha=config_sha,
            expected_online_cfg_sha=online_cfg_sha,
            expected_d0_splits_sha=d0_splits_sha,
            expected_hyperparams=hp,
            expected_scene_bindings_digest=scene_digest,
            expected_input_manifest_sha=mapper.manifest_sha256,
            expected_code_sha=code_sha,
            strict_code_match=True,
        )
        if drive_root is not None:
            sync_top_level_manifests_to_drive(out_root, drive_root, prefix=EXP03_FROM_START_PREFIX, run_id=eff_run_id)
    else:
        if manifest_path.exists():
            raise FileExistsError(f"输出目录已存在 {manifest_path.name}（严禁无 --resume 覆盖）：{manifest_path}")
        if out_root.exists():
            existing_entries = [
                p.name for p in out_root.iterdir()
                if not (smoke and p.name == "_smoke_scenes")
            ]
            if existing_entries:
                raise FileExistsError(
                    f"输出目录非空且缺少清单（已有 {existing_entries[:5]}），严禁在残留目录上新建覆盖；"
                    f"请按 §9.4 使用全新空 output_root / run_id：{out_root}"
                )
        if drive_root is not None and drive_root.exists():
            existing_drive = [p.name for p in drive_root.iterdir()]
            if existing_drive:
                raise FileExistsError(
                    f"Drive 目标目录非空（已有 {existing_drive[:5]}），严禁无 --resume 覆盖：{drive_root}"
                )
        out_root.mkdir(parents=True, exist_ok=True)
        reconstruct_and_verify_d0_splits(d0_p, f0_p, output_splits_path=d0_splits_path, smoke=smoke)
        atomic_write_json(config_path, exp_config)
        if sha256_file(config_path) != config_sha:
            raise RuntimeError("内部错误：config 落盘 SHA256 与规范哈希不一致")
        atomic_write_text(config_sha_path, f"{config_sha}  {config_path.name}\n")

        manifest = {
            "experiment_id": EXP03_FROM_START_EXPERIMENT_ID,
            "schema_version": 1,
            "physics_version": ENV_PHYSICS_VERSION,
            "smoke": bool(smoke),
            "safestep_enabled": False,
            "deploy_arm": "P0",
            "config_sha256": config_sha,
            "online_coevolution_config_sha256": online_cfg_sha,
            "online_coevolution_config_relpath": DEFAULT_FROM_START_ONLINE_COEVO_CONFIG_PATH,
            "git": _git_info(),
            "code_sha256": code_sha,
            "runtime_env_fingerprint": _stable_training_runtime_fingerprint(device),
            "input_bundle": {
                "input_id": mapper.input_id,
                "manifest_sha256": mapper.manifest_sha256,
                "original_root": mapper.original_root.as_posix(),
                "mapped_root": str(mapper.mapped_root),
            },
            "upstream": {
                "pretrain_base_relpath": REL_PRETRAIN_BASE_CKPT,
                "pretrain_base_sha256": pretrain_sha,
                "pretrain_summary_relpath": REL_PRETRAIN_BASE_SUMMARY if pretrain_summary_sha is not None else None,
                "pretrain_summary_sha256": pretrain_summary_sha,
                "f0_relpath": REL_F0_CKPT,
                "f0_sha256": f0_sha,
                "d0_npz_relpath": REL_D0_DATASET,
                "d0_npz_sha256": d0_sha,
                "d0_splits_relpath": "d0_f0_splits.json",
                "d0_splits_sha256": d0_splits_sha,
                "d0_splits_summary": d0_pack_mem["summary"],
                "val_suite_relpath": REL_VAL_SUITE,
                "val_suite_sha256": sha256_file(val_suite_p),
                "group_a_manifest_sha256": expected_ga_sha,
            },
            "hyperparams": hp,
            "scene_bindings": scene_digest,
            "created_by_run_id": eff_run_id,
        }
        atomic_write_json(manifest_path, manifest)
        manifest_sha = sha256_file(manifest_path)
        atomic_write_text(manifest_sha_path, f"{manifest_sha}  {manifest_path.name}\n")
        if drive_root is not None:
            sync_top_level_manifests_to_drive(out_root, drive_root, prefix=EXP03_FROM_START_PREFIX, run_id=eff_run_id)

    in_bundle_mf = manifest.get("input_bundle") or {}
    trusted_input_roots = list(
        dict.fromkeys(
            [
                str(in_bundle_mf.get("original_root") or ""),
                str(in_bundle_mf.get("mapped_root") or ""),
                mapper.original_root.as_posix(),
                str(mapper.mapped_root),
                str(project_path(".").resolve()),
            ]
        )
    )

    branch_ledgers: dict[int, dict[str, Any]] = {}
    arm_p0_evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    p0_overhead_by_seed: dict[int, dict[str, Any]] = {}
    seed_ledgers: dict[str, Any] = {}

    # === 阶段 1：全程连续训练（0 → 1M，Actor-only pretrain_base + 纯 F0 + D0 锚点 + 19 窗有界漏报优先回放） ===
    for s in seed_seq:
        branch_root = out_root / "train" / "branch_p0_1m"
        branch_dir = branch_root / "TD3" / "pi1_finetune" / f"branch_p0_1m_s{s}" / "closed" / f"seed_{s}"
        marker_p = branch_dir / "branch_p0_done.json"

        if mode in ("train", "all"):
            if resume and marker_p.is_file():
                ledger = _verify_branch_p0_run_portable(
                    branch_dir,
                    out_root=out_root,
                    expected_seed=s,
                    expected_manifest_sha=manifest_sha,
                    expected_config_sha=config_sha,
                    expected_online_cfg_sha=online_cfg_sha,
                    expected_total_steps=eff_total_steps,
                    expected_critic_updates=exp_tot_updates,
                    expected_pretrain_sha=pretrain_sha,
                    expected_pretrain_relpath=REL_PRETRAIN_BASE_CKPT,
                    expected_cost_basis=expected_cost_basis,
                    expected_f0_sha=f0_sha,
                    expected_f0_relpath=REL_F0_CKPT,
                    expected_d0_sha=d0_sha,
                    expected_d0_splits_sha=d0_splits_sha,
                    expected_anchor_ids_sha=anchor_sha_by_seed[s],
                    expected_trigger_steps=eff_triggers,
                    expected_max_seed_sim_steps=eff_max_seed_sim,
                    expected_num_envs=eff_num_envs,
                    trusted_input_roots=trusted_input_roots,
                    require_done_marker=True,
                )
                print(f"[Exp03-P0:Train] Resume verified complete seed={s}", flush=True)
            else:
                if branch_dir.exists():
                    raise FileExistsError(
                        f"检测到已存在且未完成（缺少 branch_p0_done.json）的 branch_p0_1m 目录，严禁原地删除覆盖：{branch_dir}。"
                        "请先按 §9.4 确认原进程是否仍在运行并保留既有日志与快照；如需重跑请使用全新空目录从第 0 步重启。"
                    )

                cfg = build_ablation_td3_config(
                    stage_label=f"branch_p0_1m_s{s}",
                    seed=s,
                    cfm_ckpt=f0_p,
                    val_suite_path=val_suite_p,
                    output_root=branch_root,
                    total_timesteps=eff_total_steps,
                    device=device,
                    num_envs=eff_num_envs,
                    env_seed_override=None,
                    smoke=smoke,
                )
                if smoke:
                    cfg["algorithm"]["batch_size"] = int(hp["batch_size"])
                    cfg["training"]["learning_starts"] = int(hp["learning_starts"])
                # P0 训练与验证全程关闭规划遗憾与在线偏置校准
                cfg["decision"]["record_regret"] = False
                cfg["decision"]["enable_online_calibration"] = False
                cfg["validation_decision"]["record_regret"] = False
                cfg["validation_decision"]["enable_online_calibration"] = False

                hook = ErrorReplayHook(
                    seed=s,
                    f0_path=f0_p,
                    d1_npz_path=d0_p,
                    splits_json_path=d0_splits_path,
                    online_cfg=online_cfg,
                    device=device,
                    expected_f0_sha256=f0_sha,
                    trigger_steps_override=eff_triggers if smoke else None,
                    window_sim_step_budget_override=eff_win_budget if smoke else None,
                    max_updates_per_window_override=int(hp["max_updates_per_window"]) if smoke else None,
                    max_rollout_steps_per_leg_override=int(hp["max_rollout_steps_per_leg"]) if smoke else None,
                    max_index_entries_override=int(hp["max_index_entries"]) if smoke else None,
                    expiry_main_steps_override=int(hp["expiry_main_steps"]) if smoke else None,
                    pre_event_context_steps_override=int(hp["pre_event_context_steps"]) if smoke else None,
                    snapshot_sample_every_override=int(hp["decision_snapshot_sample_every"]) if smoke else None,
                )

                prev_drive_snap: list[Path | None] = [None]

                def _on_snapshot(snap_mf: dict[str, Any], _s: int = s) -> None:
                    if drive_root is None:
                        return
                    snap_src = Path(snap_mf["snapshot_dir"])
                    snap_dst = drive_root / "snapshots" / f"seed_{_s}" / snap_src.name
                    sync_batch_to_drive_atomic(
                        snap_src,
                        snap_dst,
                        batch_meta={
                            "experiment": EXP03_FROM_START_EXPERIMENT_ID,
                            "run_id": eff_run_id,
                            "seed": int(_s),
                            "step": int(snap_mf["step"]),
                            "update_count": int(snap_mf["update_count"]),
                            "pending_updates": int(snap_mf.get("pending_updates", 0)),
                            "exact_midrun_resume_supported": False,
                            "fallback_restart_anchor": "pretrain_base_step0",
                        },
                        previous_batch_dir=prev_drive_snap[0],
                        prune_previous_after_verify=False,
                    )
                    prev_drive_snap[0] = snap_dst

                t_tr0 = time.perf_counter()
                run_trainer(
                    cfg,
                    "closed",
                    s,
                    run_id=f"branch_p0_1m_s{s}",
                    device=device,
                    pretrained=pretrain_p,
                    save_resume_state=False,
                    resume_from=None,
                    diagnostic_snapshot_every=eff_snap_every,
                    snapshot_callback=_on_snapshot,
                    coevolution_hook=hook,
                )
                tr_wall = float(time.perf_counter() - t_tr0)

                ledger = _verify_branch_p0_run_portable(
                    branch_dir,
                    out_root=out_root,
                    expected_seed=s,
                    expected_manifest_sha=manifest_sha,
                    expected_config_sha=config_sha,
                    expected_online_cfg_sha=online_cfg_sha,
                    expected_total_steps=eff_total_steps,
                    expected_critic_updates=exp_tot_updates,
                    expected_pretrain_sha=pretrain_sha,
                    expected_pretrain_relpath=REL_PRETRAIN_BASE_CKPT,
                    expected_cost_basis=expected_cost_basis,
                    expected_f0_sha=f0_sha,
                    expected_f0_relpath=REL_F0_CKPT,
                    expected_d0_sha=d0_sha,
                    expected_d0_splits_sha=d0_splits_sha,
                    expected_anchor_ids_sha=anchor_sha_by_seed[s],
                    expected_trigger_steps=eff_triggers,
                    expected_max_seed_sim_steps=eff_max_seed_sim,
                    expected_num_envs=eff_num_envs,
                    trusted_input_roots=trusted_input_roots,
                    require_done_marker=False,
                )
                coev_s = ledger["coevolution"]
                done_payload = {
                    "experiment_id": EXP03_FROM_START_EXPERIMENT_ID,
                    "deploy_arm": "P0",
                    "seed": int(s),
                    "run_id": eff_run_id,
                    "manifest_sha256": manifest_sha,
                    "config_sha256": config_sha,
                    "online_coevolution_config_sha256": online_cfg_sha,
                    "pretrain_base_relpath": REL_PRETRAIN_BASE_CKPT,
                    "pretrain_base_sha256": pretrain_sha,
                    "pretrain_cost_basis": ledger["pretrain_cost_basis"],
                    "source_training_steps": ledger["source_training_steps"],
                    "latest_ckpt_sha256": ledger["latest_ckpt_sha256"],
                    "best_ckpt_sha256": ledger["best_ckpt_sha256"],
                    "decision_model_relpath": REL_F0_CKPT,
                    "decision_model_sha256": f0_sha,
                    "d0_npz_relpath": REL_D0_DATASET,
                    "d0_npz_sha256": d0_sha,
                    "d0_splits_relpath": "d0_f0_splits.json",
                    "d0_splits_sha256": d0_splits_sha,
                    "anchor_episode_ids_sha256": anchor_sha_by_seed[s],
                    "last_published_version_id": int((coev_s.get("last_published_version") or {}).get("version_id", 0)),
                    "last_published_version_sha256": (coev_s.get("last_published_version") or {}).get("version_sha256"),
                    "last_applied_version_id": int((coev_s.get("last_applied_version") or {}).get("version_id", 0)),
                    "last_applied_version_sha256": (coev_s.get("last_applied_version") or {}).get("version_sha256"),
                    "last_active_version_id": ledger["last_active_version_id"],
                    "last_active_version_relpath": ledger["last_active_version_relpath"],
                    "last_active_version_sha256": ledger["last_active_version_sha256"],
                    "actual_new_env_steps": ledger["actual_new_env_steps"],
                    "actual_critic_updates": ledger["actual_critic_updates"],
                    "worker_seeds": ledger["worker_seeds"],
                    "sim_steps": coev_s["sim_steps"],
                    "error_replay_diagnostics": coev_s["error_replay_diagnostics"],
                    "td3_priority_sampling": coev_s["td3_priority_sampling"],
                    "activation_diagnostics": coev_s["activation_diagnostics"],
                    "storage_overhead_bytes": ledger["storage_overhead_bytes"],
                    "wall_seconds": tr_wall,
                }
                atomic_write_json(marker_p, done_payload)
                ledger["train_wall_seconds"] = tr_wall
                if drive_root is not None:
                    sync_batch_to_drive_atomic(
                        branch_dir,
                        drive_root / "train" / "branch_p0_1m" / "TD3" / "pi1_finetune"
                        / f"branch_p0_1m_s{s}" / "closed" / f"seed_{s}",
                        batch_meta={
                            "experiment": EXP03_FROM_START_EXPERIMENT_ID,
                            "run_id": eff_run_id,
                            "seed": int(s),
                            "status": "train_complete",
                            "latest_ckpt_sha256": ledger["latest_ckpt_sha256"],
                            "last_active_version_id": ledger["last_active_version_id"],
                            "last_active_version_sha256": ledger["last_active_version_sha256"],
                        },
                        exclude_dirs=("snapshots",),
                    )
        else:
            ledger = _verify_branch_p0_run_portable(
                branch_dir,
                out_root=out_root,
                expected_seed=s,
                expected_manifest_sha=manifest_sha,
                expected_config_sha=config_sha,
                expected_online_cfg_sha=online_cfg_sha,
                expected_total_steps=eff_total_steps,
                expected_critic_updates=exp_tot_updates,
                expected_pretrain_sha=pretrain_sha,
                expected_pretrain_relpath=REL_PRETRAIN_BASE_CKPT,
                expected_cost_basis=expected_cost_basis,
                expected_f0_sha=f0_sha,
                expected_f0_relpath=REL_F0_CKPT,
                expected_d0_sha=d0_sha,
                expected_d0_splits_sha=d0_splits_sha,
                expected_anchor_ids_sha=anchor_sha_by_seed[s],
                expected_trigger_steps=eff_triggers,
                expected_max_seed_sim_steps=eff_max_seed_sim,
                expected_num_envs=eff_num_envs,
                trusted_input_roots=trusted_input_roots,
                require_done_marker=True,
            )

        branch_ledgers[s] = ledger
        seed_ledgers[str(s)] = {
            "branch_p0_1m": {k: v for k, v in ledger.items() if k != "coevolution"},
            "coevolution_summary": ledger["coevolution"],
        }

    # === 阶段 2：部署评估 Arm P0（仅 eval / all 执行；aggregate 严格只读加载） ===
    if mode in ("eval", "all", "aggregate"):
        for s in seed_seq:
            bl = branch_ledgers[s]
            eval_dir_p0 = out_root / "eval" / "arm_P0" / f"seed_{s}"
            if mode == "aggregate":
                recs_p0, meta_p0 = load_verified_arm_eval_readonly(
                    arm_name="P0",
                    seed=s,
                    eval_dir=eval_dir_p0,
                    expected_manifest_sha=manifest_sha,
                    expected_controller_sha=bl["latest_ckpt_sha256"],
                    expected_capability_sha=f0_sha,
                    scene_bindings=scene_bindings,
                )
            else:
                dec_p0 = make_coevo_decision_config(
                    "coevo_cfm",
                    f0_p,
                    device=device,
                    replan_mode="closed_loop",
                    enable_midleg_replan=False,
                    enable_online_calibration=False,
                    enable_nearfield_stress=False,
                    seed=0,
                )
                dec_p0["online_residual_path"] = str(Path(bl["last_active_version_path"]).resolve())
                dec_p0["record_regret"] = False
                drive_ev = (drive_root / "eval" / "arm_P0" / f"seed_{s}") if drive_root is not None else None
                recs_p0, meta_p0 = evaluate_arm_seed(
                    arm_name="P0",
                    seed=s,
                    controller_ckpt=Path(bl["latest_ckpt"]),
                    capability_ckpt=f0_p,
                    scene_bindings=scene_bindings,
                    eval_dir=eval_dir_p0,
                    manifest_sha=manifest_sha,
                    device=device,
                    resume=resume,
                    decision_config_override=dec_p0,
                    drive_eval_sync_dir=drive_ev,
                )
                bind_payload = {
                    "arm": "P0",
                    "seed": int(s),
                    "manifest_sha256": manifest_sha,
                    "config_sha256": config_sha,
                    "online_coevolution_config_sha256": online_cfg_sha,
                    "controller_ckpt_sha256": bl["latest_ckpt_sha256"],
                    "base_f0_sha256": f0_sha,
                    "online_residual_version_id": int(bl["last_active_version_id"]),
                    "online_residual_version_relpath": bl["last_active_version_relpath"],
                    "online_residual_version_sha256": bl["last_active_version_sha256"],
                    "anchor_episode_ids_sha256": bl["anchor_episode_ids_sha256"],
                }
                atomic_write_json(eval_dir_p0 / "arm_p0_eval_binding.json", bind_payload)
                if drive_ev is not None:
                    sync_batch_to_drive_atomic(
                        eval_dir_p0,
                        drive_ev,
                        batch_meta={"arm": "P0", "seed": int(s), "status": "complete_with_binding"},
                    )

            bind_verified = verify_arm_eval_binding_readonly(
                eval_dir_p0,
                recs_p0,
                meta_p0,
                arm_name="P0",
                binding_filename="arm_p0_eval_binding.json",
                seed=s,
                expected_version_id=bl["last_active_version_id"],
                expected_version_relpath=bl["last_active_version_relpath"],
                expected_version_sha256=bl["last_active_version_sha256"],
                expected_online_cfg_sha256=online_cfg_sha,
                expected_anchor_ids_sha256=bl["anchor_episode_ids_sha256"],
            )
            arm_p0_evals[s] = recs_p0
            eval_wall_s = finite_float_or_none(meta_p0.get("wall_seconds"))
            p0_overhead_by_seed[s] = {
                "train_wall_seconds": bl["train_wall_seconds"],
                "training_loop_elapsed_seconds": bl["training_loop_elapsed_seconds"],
                "eval_wall_seconds": eval_wall_s,
                "sim_steps": bl["coevolution"]["sim_steps"],
                "storage_overhead_bytes": bl["storage_overhead_bytes"],
            }
            seed_ledgers[str(s)]["arm_P0_eval"] = {
                "wall_seconds": eval_wall_s,
                "binding": bind_verified,
            }

    # === 阶段 3：汇总与跨分支严格只读配对比较（主对照统一 R0 − P0，以及 P0 − P / P0 − F / P0 − A） ===
    arms_summary: dict[str, Any] = {}
    paired_comparisons: dict[str, Any] = {}
    unseen_miss_diagnostics: dict[str, Any] = {}
    paired_unseen_miss_deltas: dict[str, Any] = {}
    external_bindings: dict[str, Any] = {}
    missing_external_controls: dict[str, str] = {}
    interpretation_boundaries: dict[str, Any] = {}
    overhead_comparison: dict[str, Any] = {
        "historical_and_reused_costs": {
            "pretrain_base_training_steps": 1_000_000,
            "d0_nominal_reused_legs": 24_000,
            "d1_collection_required": False,
            "f1_refit_required": False,
        }
    }

    if arm_p0_evals:
        arms_summary["P0"] = compute_arm_summary(arm_p0_evals, seed_seq, smoke=smoke)
        unseen_miss_diagnostics["P0"] = compute_unseen_miss_diagnostics(arm_p0_evals, seed_seq)
        overhead_comparison["P0"] = {f"seed_{s}": p0_overhead_by_seed[s] for s in seed_seq}

        # 主对照：统一 R0 - P0 方向（与 §9.3 表及 R0 报告严格一致）
        if local_exp02_from_start_root is not None:
            r0_evals, r0_bind, r0_ov = load_readonly_from_start_arm(
                project_path(local_exp02_from_start_root),
                seed_seq,
                scene_bindings,
                arm_name="R0",
                expected_pretrain_sha=pretrain_sha,
                expected_f0_sha=f0_sha,
                expected_d0_sha=d0_sha,
                expected_d0_splits_sha=d0_splits_sha,
                expected_online_cfg_sha=online_cfg_sha,
                expected_anchor_sha_by_seed=anchor_sha_by_seed,
                expected_total_steps=eff_total_steps,
                expected_critic_updates=exp_tot_updates,
                expected_scene_digest=scene_digest,
            )
            external_bindings["exp02_from_start_arm_R0"] = r0_bind
            arms_summary["R0"] = compute_arm_summary(r0_evals, seed_seq, smoke=smoke)
            paired_comparisons["R0_minus_P0"] = compute_paired_comparison(
                r0_evals, arm_p0_evals, seed_seq, label_first="R0", label_second="P0"
            )
            unseen_miss_diagnostics["R0"] = compute_unseen_miss_diagnostics(r0_evals, seed_seq)
            paired_unseen_miss_deltas["R0_minus_P0"] = compute_paired_unseen_miss_deltas(
                unseen_miss_diagnostics["R0"], unseen_miss_diagnostics["P0"], seed_seq, pair_label="R0 - P0"
            )
            overhead_comparison["R0"] = {f"seed_{s}": r0_ov[s] for s in seed_seq}
            overhead_comparison["R0_minus_P0_deltas"] = compute_overhead_pair_deltas(
                r0_ov, p0_overhead_by_seed, seed_seq
            )
            interpretation_boundaries["R0_minus_P0"] = PAIR_INTERPRETATION_NOTES["R0_minus_P0"]
        else:
            missing_external_controls["R0"] = "not_provided"

        # 全程 vs 中点对照：P0 - P
        if local_exp03_root is not None:
            p_evals, p_bind, p_ov = load_readonly_midpoint_online_arm(
                project_path(local_exp03_root),
                seed_seq,
                scene_bindings,
                arm_name="P",
                expected_f0_sha=f0_sha,
                expected_total_steps=eff_total_steps,
                expected_critic_updates=exp_tot_updates,
                expected_scene_digest=scene_digest,
            )
            external_bindings["exp03_arm_P"] = p_bind
            arms_summary["P"] = compute_arm_summary(p_evals, seed_seq, smoke=smoke)
            paired_comparisons["P0_minus_P"] = compute_paired_comparison(
                arm_p0_evals, p_evals, seed_seq, label_first="P0", label_second="P"
            )
            unseen_miss_diagnostics["P"] = compute_unseen_miss_diagnostics(p_evals, seed_seq)
            paired_unseen_miss_deltas["P0_minus_P"] = compute_paired_unseen_miss_deltas(
                unseen_miss_diagnostics["P0"], unseen_miss_diagnostics["P"], seed_seq, pair_label="P0 - P"
            )
            overhead_comparison["P"] = {f"seed_{s}": p_ov[s] for s in seed_seq}
            overhead_comparison["P0_minus_P_deltas"] = compute_overhead_pair_deltas(
                p0_overhead_by_seed, p_ov, seed_seq
            )
            interpretation_boundaries["P0_minus_P"] = PAIR_INTERPRETATION_NOTES["P0_minus_P"]
        else:
            missing_external_controls["P"] = "not_provided"

        # 冻结基线对照：P0 - F
        if local_exp01_root is not None:
            f_evals, f_bind = load_readonly_exp01_arm_f(
                project_path(local_exp01_root),
                seed_seq,
                scene_bindings,
                expected_f0_sha=f0_sha,
                expected_total_steps=eff_total_steps,
                expected_critic_updates=exp_tot_updates,
                expected_scene_digest=scene_digest,
            )
            external_bindings["exp01_arm_F"] = f_bind
            arms_summary["F"] = compute_arm_summary(f_evals, seed_seq, smoke=smoke)
            paired_comparisons["P0_minus_F"] = compute_paired_comparison(
                arm_p0_evals, f_evals, seed_seq, label_first="P0", label_second="F"
            )
            unseen_miss_diagnostics["F"] = compute_unseen_miss_diagnostics(f_evals, seed_seq)
            paired_unseen_miss_deltas["P0_minus_F"] = compute_paired_unseen_miss_deltas(
                unseen_miss_diagnostics["P0"], unseen_miss_diagnostics["F"], seed_seq, pair_label="P0 - F"
            )
            interpretation_boundaries["P0_minus_F"] = PAIR_INTERPRETATION_NOTES["P0_minus_F"]
        else:
            missing_external_controls["F"] = "not_provided"

        # 历史交替更新对照：P0 - A
        if local_group_a_root is not None:
            a_evals, a_bind = load_readonly_group_a_evals(
                project_path(local_group_a_root), seed_seq, scene_bindings, smoke=smoke
            )
            external_bindings["group_a"] = a_bind
            arms_summary["A"] = compute_arm_summary(a_evals, seed_seq, smoke=smoke)
            paired_comparisons["P0_minus_A"] = compute_paired_comparison(
                arm_p0_evals, a_evals, seed_seq, label_first="P0", label_second="A"
            )
            unseen_miss_diagnostics["A"] = compute_unseen_miss_diagnostics(a_evals, seed_seq)
            paired_unseen_miss_deltas["P0_minus_A"] = compute_paired_unseen_miss_deltas(
                unseen_miss_diagnostics["P0"], unseen_miss_diagnostics["A"], seed_seq, pair_label="P0 - A"
            )
            interpretation_boundaries["P0_minus_A"] = PAIR_INTERPRETATION_NOTES["P0_minus_A"]
        else:
            missing_external_controls["A"] = "not_provided"

    report: dict[str, Any] = {
        "experiment_id": EXP03_FROM_START_EXPERIMENT_ID,
        "deploy_arm": "P0",
        "run_id": eff_run_id,
        "mode": mode,
        "manifest_sha256": manifest_sha,
        "config_sha256": config_sha,
        "online_coevolution_config_sha256": online_cfg_sha,
        "d0_splits_sha256": d0_splits_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "safestep_enabled": False,
        "seeds": seed_seq,
        "anchor_episode_ids_sha256_by_seed": {str(s): anchor_sha_by_seed[s] for s in seed_seq},
        "external_bindings": external_bindings,
        "missing_external_controls": missing_external_controls,
        "interpretation_boundaries": interpretation_boundaries,
        "seed_ledgers": seed_ledgers,
        "arms_summary": arms_summary,
        "paired_comparisons": paired_comparisons,
        "unseen_miss_diagnostics": unseen_miss_diagnostics,
        "paired_unseen_miss_deltas": paired_unseen_miss_deltas,
        "overhead_comparison": overhead_comparison,
        "total_wall_seconds": float(time.perf_counter() - t_all),
    }

    per_run_dir = out_root / "reports" / eff_run_id
    per_run_dir.mkdir(parents=True, exist_ok=True)
    report_path = per_run_dir / f"{EXP03_FROM_START_PREFIX}_report_{mode}.json"
    atomic_write_json(report_path, report)
    report_sha = sha256_file(report_path)
    atomic_write_text(report_path.with_suffix(".sha256"), f"{report_sha}  {report_path.name}\n")
    summary_md_path: Path | None = None
    if arms_summary:
        summary_md_path = per_run_dir / f"{EXP03_FROM_START_PREFIX}_summary.md"
        atomic_write_text(
            summary_md_path,
            render_from_start_markdown(
                report,
                arm_label="P0",
                title="全程实验 3（`exp/03-replay-from-start`，Arm P0）汇总报告",
            ),
        )
    if drive_root is not None:
        sync_immutable_run_reports(
            out_root=out_root,
            drive_root=drive_root,
            prefix=EXP03_FROM_START_PREFIX,
            run_id=eff_run_id,
            report_path=report_path,
            summary_md_path=summary_md_path,
        )
    print(
        f"\n[Exp03-P0-DONE] mode={mode} run_id={eff_run_id} report={report_path} (sha256={report_sha[:12]}...)",
        flush=True,
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CoEvoLoop 全程实验 3（exp/03-replay-from-start，Arm P0）执行器")
    parser.add_argument(
        "--mode",
        choices=("export_config", "start_smoke", "train", "eval", "all", "aggregate"),
        default="all",
    )
    parser.add_argument("--input-root", default=".")
    parser.add_argument("--input-manifest", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--online-config", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(PHASE3A_SEEDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--total-steps", type=int, default=FULL_BUDGET_STEPS)
    parser.add_argument("--snapshot-every", type=int, default=50_000)
    parser.add_argument("--drive-sync-dir", default=None)
    parser.add_argument("--local-exp02-from-start-root", default=None)
    parser.add_argument("--local-exp03-root", default=None)
    parser.add_argument("--local-exp01-root", default=None)
    parser.add_argument("--local-group-a-root", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    res = run_exp03_from_start(
        mode=args.mode,
        input_root=args.input_root,
        input_manifest=args.input_manifest,
        output_root=args.output_root,
        online_config_path=args.online_config,
        run_id=args.run_id,
        seeds=args.seeds,
        device=args.device,
        num_envs=args.num_envs,
        total_steps=args.total_steps,
        snapshot_every=args.snapshot_every,
        drive_sync_dir=args.drive_sync_dir,
        local_exp02_from_start_root=args.local_exp02_from_start_root,
        local_exp03_root=args.local_exp03_root,
        local_exp01_root=args.local_exp01_root,
        local_group_a_root=args.local_group_a_root,
        resume=args.resume,
        smoke=args.smoke,
    )
    if args.mode == "export_config":
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
