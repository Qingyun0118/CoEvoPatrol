"""实验 4（exp/04-sac-p）：SAC-512 先适应全任务（0→500k），再启动 P 后半程协同更新（500k→1M）。

严格对齐 experiments/CoEvoLoopExperiments.md §9 与审阅口径：
  1. 单一新增实验臂 SAC-P（种子 0、1、2），全程 SafeStep OFF，关闭策略指纹、定向课程、航中重规划与在线偏置校准；
  2. 唯一预训练底座：step_a_sac_width_pretrain w512 seed_0 step_1000000.pt（严格校验 SHA256），
     严禁混入任何历史 TD3 的 D0/F0/D1/F1/shared_500k/CFM_step0 或历史 SAC 全任务权重；
  3. 完整 5 阶段受审流水线，每阶段独立完成标记与上游 SHA256 强绑定：
     - d0_f0：单航段 SAC 确定性采集 24,000 段 D0（seed_start=500000, include_perturbed=False），
       用本机已核验 11 份 confirm_v3 场景文件的完整 400 个实际 case seed 做零重叠审计；
       显式 35 epoch 从头训练一份共享 coevo_cfm F0（seed=0, batch=256, lr=1e-3, 4-way 8/8/10% 划分）；
     - pre_500k：每种子 actor_only 迁移（Actor + std_head），重建双 Critic 与优化器，保持微调 batch=512，
       在冻结 SAC F0 引导下训练 0→500k（25k 随机策略预热，237,500 次 Critic/Actor 更新），
       隔离采集 0/25k/30k/35k/40k/50k/500k 适应期诊断，保存完整 500k 续训态（含回放槽代际与独立 RNG）；
     - collect_d1：每种子用各自 SAC 500k latest.pt 确定性采集 24,000 段 D1（seed_start=1500000+20000*s），
       审计与 D0、他种子 D1、保护集及 400 个 confirm_v3 实际 case seed 零重叠；
       仅做 4-way 8/8/10% 划分与 10% 固定信任域锚点构造（20261226+s），不训练 F1；
     - post_1m：完整恢复本种子 SAC 500k 态并按 env_seed_override=s+5000 重建 8 环境，
       挂接原版 ErrorReplayHook + online_coevolution_v1.json（9 窗 550k..950k，每窗 <=5,000 步、每种子 <=45,000 步），
       续训至 1M（累计 487,500 次 Critic/Actor 更新）；
     - eval / aggregate：1M latest.pt + 冻结 SAC F0 + 最后实际生效残差版本评估 320 IID + 10×8 连续航次；
       aggregate 严格 100% 只读，跨机器换根验真并与本地 TD3 P（exp03_5fb63d58）做 SAC-P − P 配对汇总。
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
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
from experiments.coevo_benchmark.collect_legs import COEVO_D0_SEED_START, collect_leg_dataset
from experiments.coevo_benchmark.eval_ablation_suite import (
    _is_cf_success,
    _verify_episode_keys,
    compute_arm_summary,
    compute_paired_comparison,
    evaluate_arm_seed,
    load_and_verify_confirm_v3_bindings_from_root,
    load_verified_arm_eval_readonly,
)
from experiments.coevo_benchmark.eval_coevo import make_coevo_decision_config
from experiments.coevo_benchmark.exp03_error_replay import ErrorReplayHook
from experiments.coevo_benchmark.input_migration import (
    RestrictedPathMapper,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    sync_batch_to_drive_atomic,
    verify_portable_path_matches_relpath,
)
from experiments.coevo_benchmark.online_capability import (
    DEFAULT_ONLINE_COEVO_CONFIG_PATH,
    OnlineCapabilityUpdater,
    build_d1_anchor_split,
    load_online_coevolution_config,
)
from experiments.coevo_benchmark.run_ablation_group_a import (
    EXPECTED_PURE_D0_SHA256 as LEGACY_TD3_D0_SHA256,
    EXPECTED_PURE_F0_SHA256 as LEGACY_TD3_F0_SHA256,
    FULL_BUDGET_STEPS,
    IID_CATEGORIES_ORDER,
    MIDPOINT_D1_NUM_LEGS,
    MIDPOINT_D1_SEED_BASE,
    MIDPOINT_D1_SEED_STRIDE_PER_SEED,
    POST_BRANCH_ENV_SEED_OFFSET,
    SHARED_MIDPOINT_STEPS,
    _collect_forbidden_d1_seeds,
    _create_smoke_scenes,
    _git_info,
    _mean_sd,
    audit_d1_episode_ids,
)
from experiments.coevo_benchmark.run_exp03_error_replay import (
    _collect_storage_overhead_from_branch_dir,
    _finite_float_or_none,
    compute_paired_unseen_miss_deltas,
    compute_unseen_miss_diagnostics,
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
from experiments.coevo_benchmark.run_phase3b_confirmation import (
    CONFIRM_V3_DETOUR_ATTEMPT_SEED_BASE,
    CONFIRM_V3_STRUCTURED_LAYOUT_SEED_BASE,
    CONFIRM_V3_STRUCTURED_OCEAN_SEED_BASE,
)
from experiments.coevo_benchmark.run_step3a_orthogonal import collect_runtime_env_fingerprint
from experiments.coevo_benchmark.train_capability import (
    _load_and_prepare_splits,
    train_capability_model,
)
from experiments.dynamic_benchmark.seed_registry import seed_list, validate_worker_seeds
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, create_agent, create_encoder, project_path, resolve_device
from trainer import train as run_trainer

# === §9 冻结常量与上游资产绑定 ===
DEFAULT_EXP04_OUT_ROOT = "Results/coevo_experiments/colab/exp04_sac_p"
DEFAULT_EXP04_SMOKE_OUT_ROOT = "Results/coevo_experiments/colab/exp04_sac_p_smoke"
DEFAULT_LOCAL_EXP03_P_ROOT = "Results/coevo_experiments/colab/exp03_5fb63d58"
EXPECTED_EXP03_P_GIT_HEAD = "5fb63d58128904ffbabe1051cd1d840bcf3d2134"

REL_SAC_PRETRAIN_CKPT = (
    "Results/control_validation/step_a_sac_width_pretrain/w512/seed_0/"
    "SAC/pi1_direct/fixed/open/seed_0/models/step_1000000.pt"
)
REL_SAC_PRETRAIN_SUMMARY = (
    "Results/control_validation/step_a_sac_width_pretrain/w512/seed_0/"
    "SAC/pi1_direct/fixed/open/seed_0/training_summary.json"
)
EXPECTED_SAC_PRETRAIN_SHA256 = "3df79f329fb9ce0cd0293c5ff5d9887254b6bb81d2026635b19d41becd501fed"
EXPECTED_SAC_PRETRAIN_SUMMARY_SHA256 = "5d9c466a9110c9963c68719050c4d19b25f2c5fb06be15703ef009c54d5ba36b"
EXPECTED_ONLINE_COEVO_CONFIG_SHA256 = "a3830312297396a3f0ff1520b255c2c0e656c666d0991bb492f848d047ca0c4b"

REL_VAL_SUITE = "Results/shared_scenes/dynamic_v2/full/core/val_dynamic_8.json"
REL_CONFIRM_SCENE_ROOT = "Results/shared_scenes/dynamic_v2_confirm_v3_600k"
REL_PHASE3B_MANIFEST = (
    "Results/coevo_experiments/fair_v2/coevo_v3_phase3b_confirmation/phase3b_confirmation_manifest.json"
)

SAC_D0_NUM_LEGS = 24_000
SAC_D0_SEED_START = COEVO_D0_SEED_START  # 500_000
SAC_F0_EPOCHS = 35
SAC_F0_BATCH_SIZE = 256
SAC_F0_LR = 1e-3
SAC_F0_SEED = 0
SAC_ADAPTATION_DIAG_STEPS: tuple[int, ...] = (0, 25_000, 30_000, 35_000, 40_000, 50_000, 500_000)

SAC_512_BASE_ALGORITHM: dict[str, Any] = {
    "name": "SAC",
    "hidden_sizes": [512, 512],
    "alpha": 0.2,
    "log_std_init": -1.6,
    "gamma": 0.99,
    "tau": 0.005,
    "actor_lr": 3e-4,
    "critic_lr": 3e-4,
    "batch_size": 512,
    "buffer_size": 1_000_000,
}

EXP04_CORE_DEPENDENCY_FILES: tuple[str, ...] = (
    "Baseline/common.py",
    "Baseline/TD3/networks.py",
    "Baseline/stochastic.py",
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
    "experiments/coevo_benchmark/collect_legs.py",
    "experiments/coevo_benchmark/train_capability.py",
    "experiments/coevo_benchmark/input_migration.py",
    "experiments/coevo_benchmark/eval_ablation_suite.py",
    "experiments/coevo_benchmark/configs/online_coevolution_v1.json",
    "experiments/coevo_benchmark/online_capability.py",
    "experiments/coevo_benchmark/exp03_error_replay.py",
    "experiments/coevo_benchmark/run_exp04_sac_p.py",
)

# 下载排除规则（§9.4）：仅排除中间诊断快照的回放池，完整保留 500k 分叉状态、D0、F0、D1 与全部评估产物
DRIVE_DOWNLOAD_EXCLUDE_GLOBS: tuple[str, ...] = (
    "snapshots/seed_*/step_*/resume_state/replay_buffer.npz",
)


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")


def _short_head() -> str:
    h = _git_info().get("head") or ""
    return h[:8] if h else "nogit"


def _default_run_id(mode: str, seeds: list[int], smoke: bool) -> str:
    stag = "s" + "".join(str(s) for s in seeds)
    prefix = "exp04_sac_p_smoke" if smoke else "exp04_sac_p"
    return f"{prefix}_{stag}_{mode}_{_utc_stamp()}_{_short_head()}"


def _canonical_json_sha256(obj: Any) -> str:
    raw = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _collect_code_sha256() -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in EXP04_CORE_DEPENDENCY_FILES:
        p = project_path(rel)
        if not p.is_file():
            raise FileNotFoundError(f"核心源码或配置文件缺失：{p}")
        out[rel] = sha256_file(p)
    return out


def _build_input_mapper(
    input_root: Path,
    input_manifest: Path | None,
    *,
    smoke: bool,
) -> RestrictedPathMapper:
    if input_manifest is not None:
        return RestrictedPathMapper.from_manifest(input_root, input_manifest)
    repo_root = project_path(".").resolve()
    return RestrictedPathMapper(
        original_root=str(repo_root),
        mapped_root=input_root.resolve(),
        allowed_relpaths=None,
        input_id="local_workspace_smoke" if smoke else "local_workspace",
    )


def _extract_verified_confirm_case_seeds(
    scene_bindings: dict[str, Any],
    *,
    smoke: bool,
) -> set[int]:
    """从已校验的本机/实例 scene_bindings 实际文件提取全部 confirm 案例种子，严禁静默跳过。"""
    seeds_out: set[int] = set()
    iid_info = scene_bindings["iid_confirm_320"]
    iid_p = Path(iid_info["path"])
    if iid_p.is_symlink() or not iid_p.is_file():
        raise FileNotFoundError(f"confirm IID 场景文件缺失或为符号链接：{iid_p}")
    if sha256_file(iid_p) != str(iid_info["sha256"]):
        raise RuntimeError(f"confirm IID 场景文件 SHA256 失配：{iid_p}")
    iid_obj = json.loads(iid_p.read_text(encoding="utf-8"))
    iid_case_seeds = [int(c["seed"]) for c in iid_obj["cases"]]
    if len(iid_case_seeds) != int(iid_info["num_cases"]):
        raise RuntimeError(f"confirm IID 案例数异常：{len(iid_case_seeds)} != {iid_info['num_cases']}")
    seeds_out.update(iid_case_seeds)

    cont_count = 0
    for tr in scene_bindings["continual_dynamic"]["tracks"]:
        tp = Path(tr["path"])
        if tp.is_symlink() or not tp.is_file():
            raise FileNotFoundError(f"confirm continual 场景文件缺失或为符号链接：{tp}")
        if sha256_file(tp) != str(tr["sha256"]):
            raise RuntimeError(f"confirm continual 场景文件 SHA256 失配：{tp}")
        t_obj = json.loads(tp.read_text(encoding="utf-8"))
        t_case_seeds = [int(c["seed"]) for c in t_obj["cases"]]
        if len(t_case_seeds) != int(tr["num_cases"]):
            raise RuntimeError(f"confirm continual {tr['track_id']} 案例数异常")
        cont_count += len(t_case_seeds)
        seeds_out.update(t_case_seeds)

    expected_total = int(iid_info["num_cases"]) + int(scene_bindings["continual_dynamic"]["total_cases"])
    if len(iid_case_seeds) + cont_count != expected_total:
        raise RuntimeError(f"confirm 总案例数失配：{len(iid_case_seeds) + cont_count} != {expected_total}")
    if not smoke and len(seeds_out) != 400:
        raise RuntimeError(
            f"正式 confirm_v3_600k 禁用集合必须包含完整 400 个实际 case seed，实得 {len(seeds_out)}"
        )
    if smoke and len(seeds_out) < expected_total:
        raise RuntimeError(f"smoke confirm 实际 case seed 数不足：{len(seeds_out)} < {expected_total}")
    return seeds_out


def audit_d0_episode_ids(
    d0_npz_path: Path,
    *,
    expected_seed_start: int,
    expected_num_legs: int,
    scene_bindings: dict[str, Any],
    smoke: bool,
) -> dict[str, Any]:
    """强制审计 SAC D0 全部 episode_id 与保护种子及本机已核验 400 个 confirm_v3 实际 case seed 零重叠。"""
    if d0_npz_path.is_symlink() or not d0_npz_path.is_file():
        raise FileNotFoundError(f"D0 数据集不存在或为符号链接：{d0_npz_path}")
    d0_sha = sha256_file(d0_npz_path)
    if not smoke and d0_sha == LEGACY_TD3_D0_SHA256:
        raise RuntimeError("严禁把历史 TD3 D0（d0_nominal_24k.npz）当作本轮 SAC-P 训练输入")
    with np.load(d0_npz_path) as d0:
        if "episode_id" not in d0:
            raise ValueError(f"D0 数据集缺少 episode_id 字段：{d0_npz_path}")
        ep_arr = d0["episode_id"].astype(np.int64)
        uniq_eps = sorted({int(x) for x in np.unique(ep_arr).tolist()})
        n_legs = int(len(ep_arr))
        coll_rate = float(np.mean(d0["y_coll"])) if "y_coll" in d0 and n_legs > 0 else None
    if n_legs != int(expected_num_legs):
        raise RuntimeError(f"D0 航段数失配：got={n_legs} != expected={expected_num_legs}")
    if not uniq_eps or min(uniq_eps) < int(expected_seed_start):
        raise RuntimeError(f"D0 最小 episode_id 异常：{uniq_eps[:1]} < {expected_seed_start}")

    confirm_seeds = _extract_verified_confirm_case_seeds(scene_bindings, smoke=smoke)
    forbidden = _collect_forbidden_d1_seeds(None, scene_bindings)
    forbidden["verified_confirm_actual_case_seeds"] = confirm_seeds
    ep_set = set(uniq_eps)
    for label, fset in forbidden.items():
        ov = ep_set & fset
        if ov:
            raise RuntimeError(f"D0 episode_id 与 {label} 重叠（共 {len(ov)} 个，示例 {sorted(ov)[:5]}）")
    for hi_base in (
        CONFIRM_V3_STRUCTURED_LAYOUT_SEED_BASE,
        CONFIRM_V3_STRUCTURED_OCEAN_SEED_BASE,
        CONFIRM_V3_DETOUR_ATTEMPT_SEED_BASE,
    ):
        if any(hi_base <= eid < hi_base + 10_000_000 for eid in uniq_eps):
            raise RuntimeError(f"D0 episode_id 触碰 confirm_v3 高段种子空间 {hi_base}")

    return {
        "dataset_path": str(d0_npz_path.resolve()),
        "dataset_sha256": d0_sha,
        "num_legs": n_legs,
        "num_unique_episodes": len(uniq_eps),
        "min_episode_id": int(uniq_eps[0]),
        "max_episode_id": int(uniq_eps[-1]),
        "collision_rate": coll_rate,
        "expected_seed_start": int(expected_seed_start),
        "verified_confirm_actual_seed_count": len(confirm_seeds),
        "zero_overlap_verified_against": sorted(forbidden.keys()),
    }


def build_exp04_config_dict(
    *,
    online_cfg: dict[str, Any],
    online_cfg_sha256: str,
    sac_pretrain_sha256: str = EXPECTED_SAC_PRETRAIN_SHA256,
    sac_pretrain_summary_sha256: str = EXPECTED_SAC_PRETRAIN_SUMMARY_SHA256,
    smoke: bool = False,
    num_envs: int = 8,
    collect_workers: int = 8,
    midpoint_steps: int = SHARED_MIDPOINT_STEPS,
    total_steps: int = FULL_BUDGET_STEPS,
    snapshot_every: int = 50_000,
    d0_num_legs: int = SAC_D0_NUM_LEGS,
    d1_num_legs: int = MIDPOINT_D1_NUM_LEGS,
    f0_epochs: int = SAC_F0_EPOCHS,
) -> dict[str, Any]:
    """构建实验 4（SAC-P）正式/冒烟确定性配置字典（供 --mode export_config 离线哈希与运行绑定）。"""
    eff_mid = 32 if smoke else int(midpoint_steps)
    eff_tot = 96 if smoke else int(total_steps)
    eff_nenv = 2 if smoke else int(num_envs)
    eff_cworkers = min(4, max(1, int(collect_workers))) if smoke else int(collect_workers)
    eff_snap = 32 if smoke else int(snapshot_every)
    eff_lstarts = 8 if smoke else int(PHASE1B_TRAINING_SPEC["learning_starts"])
    eff_tf = eff_nenv if smoke else int(PHASE1B_TRAINING_SPEC["train_freq"])
    eff_gs = max(1, eff_nenv // 2) if smoke else int(PHASE1B_TRAINING_SPEC["gradient_steps"])
    eff_bsz = 16 if smoke else int(SAC_512_BASE_ALGORITHM["batch_size"])
    eff_buf = 2048 if smoke else int(SAC_512_BASE_ALGORITHM["buffer_size"])
    eff_d0_legs = min(120, int(d0_num_legs)) if smoke else int(d0_num_legs)
    eff_d1_legs = min(120, int(d1_num_legs)) if smoke else int(d1_num_legs)
    eff_f0_epochs = 2 if smoke else int(f0_epochs)
    eff_diag_steps = [0, 16, 24, eff_mid] if smoke else list(SAC_ADAPTATION_DIAG_STEPS)

    exp_mid_upd = _expected_critic_updates_exact(eff_mid, eff_lstarts, eff_bsz, eff_tf, eff_gs)
    exp_tot_upd = _expected_critic_updates_exact(eff_tot, eff_lstarts, eff_bsz, eff_tf, eff_gs)

    sc = online_cfg["shared_online_capability"]
    e3 = online_cfg["exp03_error_replay"]
    if smoke:
        eff_triggers = [eff_mid + 24, eff_mid + 48]
        eff_win_budget = 60
        eff_max_upd = 4
        eff_max_leg_steps = 15
        eff_max_index = 256
        eff_expiry = 40
        eff_pre_ctx = 5
    else:
        eff_triggers = [int(x) for x in sc["trigger_steps"]]
        eff_win_budget = int(sc["window_sim_step_budget"])
        eff_max_upd = int(sc["max_updates_per_window"])
        eff_max_leg_steps = int(sc["max_rollout_steps_per_leg"])
        eff_max_index = int(e3["max_index_entries"])
        eff_expiry = int(e3["expiry_main_steps"])
        eff_pre_ctx = int(e3["pre_event_context_steps"])

    algo_cfg = copy.deepcopy(SAC_512_BASE_ALGORITHM)
    algo_cfg["batch_size"] = eff_bsz
    algo_cfg["buffer_size"] = eff_buf

    return {
        "experiment_id": "exp04_sac_p",
        "schema_version": 1,
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "safestep_enabled": False,
        "deploy_arm": "SAC_P",
        "controller_variant": "latest_1m",
        "controller_algorithm": algo_cfg,
        "transfer_mode": "actor_only",
        "transferred_components": ["actor", "std_head"],
        "sac_pretrain_relpath": REL_SAC_PRETRAIN_CKPT,
        "sac_pretrain_sha256": str(sac_pretrain_sha256),
        "sac_pretrain_summary_relpath": REL_SAC_PRETRAIN_SUMMARY,
        "sac_pretrain_summary_sha256": str(sac_pretrain_summary_sha256),
        "online_coevolution_config_relpath": DEFAULT_ONLINE_COEVO_CONFIG_PATH,
        "online_coevolution_config_sha256": str(online_cfg_sha256),
        "online_coevolution_config": copy.deepcopy(online_cfg),
        "d0_f0": {
            "d0_num_legs": eff_d0_legs,
            "d0_seed_start": int(SAC_D0_SEED_START),
            "d0_include_perturbed": False,
            "collect_workers": eff_cworkers,
            "f0_model_type": "coevo_cfm",
            "f0_epochs": eff_f0_epochs,
            "f0_batch_size": int(SAC_F0_BATCH_SIZE),
            "f0_lr": float(SAC_F0_LR),
            "f0_seed": int(SAC_F0_SEED),
            "f0_round_idx": 0,
            "f0_init_from": None,
            "split_ratios": {"val_select": 0.08, "val_calib": 0.08, "val_eval": 0.10},
        },
        "d1_midpoint": {
            "d1_num_legs": eff_d1_legs,
            "d1_seed_base": int(MIDPOINT_D1_SEED_BASE),
            "d1_seed_stride_per_seed": int(MIDPOINT_D1_SEED_STRIDE_PER_SEED),
            "d1_include_perturbed": False,
            "collect_workers": eff_cworkers,
            "train_f1": False,
            "split_ratios": {"val_select": 0.08, "val_calib": 0.08, "val_eval": 0.10},
            "anchor_episode_fraction": float(sc["anchor_episode_fraction"]),
            "anchor_split_seed_base": int(sc["anchor_split_seed_base"]),
        },
        "hyperparams": {
            "midpoint_steps": eff_mid,
            "total_steps": eff_tot,
            "num_envs": eff_nenv,
            "batch_size": eff_bsz,
            "buffer_size": eff_buf,
            "train_freq": eff_tf,
            "gradient_steps": eff_gs,
            "learning_starts": eff_lstarts,
            "warmup_action_source": "policy",
            "expected_midpoint_critic_updates": int(exp_mid_upd),
            "expected_midpoint_actor_updates": int(exp_mid_upd),
            "expected_total_critic_updates": int(exp_tot_upd),
            "expected_total_actor_updates": int(exp_tot_upd),
            "post_branch_env_seed_offset": int(POST_BRANCH_ENV_SEED_OFFSET),
            "snapshot_every": eff_snap,
            "adaptation_diag_steps": eff_diag_steps,
            "reward_profile": copy.deepcopy(REWARD_PROFILES_PHASE1B["ctrl_legacy_plus_ecs"]),
            "trigger_steps": eff_triggers,
            "window_sim_step_budget": eff_win_budget,
            "max_seed_sim_steps": int(eff_win_budget * len(eff_triggers) if smoke else sc["max_seed_sim_steps"]),
            "targeted_budget_cap": 0,
            "max_updates_per_window": eff_max_upd,
            "max_rollout_steps_per_leg": eff_max_leg_steps,
            "decision_snapshot_sample_every": 1 if smoke else int(sc["decision_snapshot_sample_every"]),
            "max_index_entries": eff_max_index,
            "expiry_main_steps": eff_expiry,
            "pre_event_context_steps": eff_pre_ctx,
            "priority_batch_fraction": float(e3["priority_batch_fraction"]),
            "max_priority_per_512_batch": int(e3["max_priority_per_512_batch"]),
            "worker_record_regret": False,
            "eval_record_regret": False,
            "eval_enable_online_calibration": False,
            "eval_enable_midleg_replan": False,
            "eval_enable_nearfield_stress": False,
        },
    }


def build_sac_p_train_config(
    *,
    stage_label: str,
    seed: int,
    f0_ckpt: Path,
    val_suite_path: Path,
    output_root: Path,
    total_timesteps: int,
    hp: dict[str, Any],
    algo_cfg: dict[str, Any],
    device: str = "cuda",
    env_seed_override: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """构造严格对齐 §9.3 的 SAC-512 全动态微调配置（驱动统一 trainer.py，全程 SafeStep OFF）。"""
    n_envs = int(hp["num_envs"])
    eff_env_seed = int(seed if env_seed_override is None else env_seed_override)
    validate_worker_seeds(eff_env_seed, n_envs)

    val_suite_file = val_suite_path.resolve()
    val_suite_data = json.loads(val_suite_file.read_text(encoding="utf-8"))
    val_seeds = [int(s) for s in val_suite_data["seeds"]]
    if not smoke:
        expected_val = seed_list("val_dynamic_8", 30)
        if val_seeds != expected_val:
            raise ValueError(f"验证套件种子与 val_dynamic_8(30) 不一致：{val_suite_file}")

    val_max_steps = int(val_suite_data.get("env", {}).get("max_steps", 2000))
    val_num_wp = int(val_suite_data.get("env", {}).get("num_waypoints", 8))
    task_cfg = make_dynamic_patrol_task(
        num_waypoints=val_num_wp if smoke else 8,
        max_steps=val_max_steps if smoke else 2000,
    )
    steps = int(total_timesteps)
    lstarts = int(hp["learning_starts"])
    efreq = max(8, steps // 2) if smoke else int(PHASE1B_TRAINING_SPEC["eval_freq"])
    scalar_interval = 8 if smoke else 100
    test_seeds = seed_list("random_dynamic_8", 6 if smoke else 100)

    env_cfg = copy.deepcopy(task_cfg["env"])
    train_env_cfg = copy.deepcopy(env_cfg)
    if smoke:
        train_env_cfg["max_steps"] = min(15, val_max_steps)

    dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        f0_ckpt,
        device="cpu",
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
        seed=int(seed),
    )
    dec_cfg["record_regret"] = False
    val_dec_cfg = copy.deepcopy(dec_cfg)

    final_task = {
        "task": "closed",
        "env": copy.deepcopy(env_cfg),
        "evaluation": {
            "validation_seeds": val_seeds,
            "test_seeds": test_seeds,
            "suite_root": str(val_suite_file.parent),
        },
    }
    return {
        "seeds": [int(seed)],
        "device": str(device),
        "smoke": bool(smoke),
        "algorithm": copy.deepcopy(algo_cfg),
        "env": copy.deepcopy(env_cfg),
        "final_task": final_task,
        "training_stages": [{"name": stage_label, "task": "closed", "env": train_env_cfg}],
        "training": {
            "total_timesteps": int(steps),
            "learning_starts": int(lstarts),
            "train_freq": int(hp["train_freq"]),
            "gradient_steps": int(hp["gradient_steps"]),
            "num_envs": int(n_envs),
            "torch_num_threads": 1,
            "warmup_action_source": "policy",
            "env_seed_override": int(eff_env_seed),
            "learning_reward": copy.deepcopy(hp["reward_profile"]),
        },
        "observation": {"profile": "local_goal"},
        "experiment": {
            "name": "pi1_finetune",
            "transfer_mode": "actor_only",
            "sac_p_stage": stage_label,
        },
        "decision": dec_cfg,
        "validation_decision": val_dec_cfg,
        "evaluation": {
            "frequency": int(efreq),
            "include_sketch": False,
            "selection_profile": "collision_free_success",
            "validation_seeds": val_seeds,
            "test_seeds": test_seeds,
            "suite_root": str(val_suite_file.parent),
            "validation_suite_path": str(val_suite_file),
            "skip_final_test": True,
        },
        "logging": {
            "scalar_interval": int(scalar_interval),
            "flush_secs": 30,
            "max_queue": 100,
        },
        "output": {
            "root": str(output_root.resolve()),
        },
    }


def _verify_sac_pretrain_checkpoint(
    pretrain_path: Path,
    summary_path: Path | None,
    *,
    expected_ckpt_sha: str | None,
    expected_summary_sha: str | None,
) -> dict[str, Any]:
    """严格校验单航段 SAC-512 预训练检查点及同次 training_summary.json（拒绝非 SAC 或维度不符）。"""
    if pretrain_path.is_symlink() or not pretrain_path.is_file():
        raise FileNotFoundError(f"SAC 预训练检查点缺失或为符号链接：{pretrain_path}")
    got_sha = sha256_file(pretrain_path)
    if expected_ckpt_sha is not None and got_sha != expected_ckpt_sha:
        raise RuntimeError(f"SAC 预训练检查点 SHA256 失配：{got_sha} != {expected_ckpt_sha}")

    ckpt = torch.load(pretrain_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config") or {}
    if cfg.get("name") != "SAC":
        raise RuntimeError(f"预训练检查点算法必须为 SAC，实得 {cfg.get('name')!r}")
    if list(cfg.get("hidden_sizes") or []) != [512, 512]:
        raise RuntimeError(f"预训练检查点 hidden_sizes 必须为 [512, 512]，实得 {cfg.get('hidden_sizes')!r}")
    if "std_head" not in ckpt:
        raise RuntimeError("SAC 预训练检查点缺少 std_head 参数")

    summary_sha = None
    pretrain_steps = int((ckpt.get("metadata") or {}).get("global_step", 0))
    if summary_path is not None:
        if summary_path.is_symlink() or not summary_path.is_file():
            raise FileNotFoundError(f"SAC 预训练 training_summary.json 缺失或为符号链接：{summary_path}")
        summary_sha = sha256_file(summary_path)
        if expected_summary_sha is not None and summary_sha != expected_summary_sha:
            raise RuntimeError(
                f"SAC 预训练 training_summary.json SHA256 失配：{summary_sha} != {expected_summary_sha}"
            )
        ts = json.loads(summary_path.read_text(encoding="utf-8"))
        if not bool(ts.get("training_completed")):
            raise RuntimeError("SAC 预训练 training_summary.json 未标记 training_completed=True")
        pretrain_steps = int(ts.get("cumulative_training_steps", ts.get("new_training_steps", pretrain_steps)))

    return {
        "ckpt_path": str(pretrain_path.resolve()),
        "ckpt_sha256": got_sha,
        "summary_path": str(summary_path.resolve()) if summary_path is not None else None,
        "summary_sha256": summary_sha,
        "algorithm": str(cfg["name"]),
        "hidden_sizes": list(cfg["hidden_sizes"]),
        "pretrain_batch_size": int(cfg.get("batch_size", -1)),
        "pretrain_steps": pretrain_steps,
    }


def _verify_d0_f0_done_readonly(
    out_root: Path,
    *,
    expected_manifest_sha: str,
    expected_config_sha: str,
    expected_pretrain_sha: str,
    expected_d0_legs: int,
    expected_f0_epochs: int,
    smoke: bool,
) -> dict[str, Any]:
    """严格只读核验共享 D0 与 F0 阶段产物及完成标记。"""
    d0_dir = out_root / "d0_f0"
    done_p = d0_dir / "d0_f0_done.json"
    d0_p = d0_dir / "d0_sac_24k.npz"
    f0_p = d0_dir / "f0_sac_cfm.pt"
    sp_p = f0_p.with_suffix(".splits.json")
    mt_p = f0_p.with_suffix(".metrics.json")
    for p in (d0_dir, done_p, d0_p, f0_p, sp_p, mt_p):
        if p.is_symlink() or not p.exists():
            raise FileNotFoundError(f"共享 D0/F0 产物缺失或含非法符号链接：{p}")

    done = json.loads(done_p.read_text(encoding="utf-8"))
    if done.get("manifest_sha256") != expected_manifest_sha:
        raise RuntimeError("d0_f0_done.json manifest_sha256 失配")
    if done.get("config_sha256") != expected_config_sha:
        raise RuntimeError("d0_f0_done.json config_sha256 失配")
    if done.get("source_pretrain_sha256") != expected_pretrain_sha:
        raise RuntimeError("d0_f0_done.json source_pretrain_sha256 失配")
    if int(done.get("d0_num_legs", -1)) != int(expected_d0_legs):
        raise RuntimeError(f"d0_f0_done.json d0_num_legs 失配：{done.get('d0_num_legs')} != {expected_d0_legs}")
    if int(done.get("f0_epochs", -1)) != int(expected_f0_epochs):
        raise RuntimeError(f"d0_f0_done.json f0_epochs 失配：{done.get('f0_epochs')} != {expected_f0_epochs}")

    d0_sha = sha256_file(d0_p)
    f0_sha = sha256_file(f0_p)
    sp_sha = sha256_file(sp_p)
    mt_sha = sha256_file(mt_p)
    if not smoke and (d0_sha == LEGACY_TD3_D0_SHA256 or f0_sha == LEGACY_TD3_F0_SHA256):
        raise RuntimeError("检测到历史 TD3 D0 或 F0 哈希，严禁混入 SAC-P")
    if d0_sha != done.get("d0_dataset_sha256"):
        raise RuntimeError("D0 npz SHA256 与 d0_f0_done.json 不符")
    if f0_sha != done.get("f0_ckpt_sha256"):
        raise RuntimeError("F0 pt SHA256 与 d0_f0_done.json 不符")
    if sp_sha != done.get("f0_splits_sha256"):
        raise RuntimeError("F0 splits.json SHA256 与 d0_f0_done.json 不符")
    if mt_sha != done.get("f0_metrics_sha256"):
        raise RuntimeError("F0 metrics.json SHA256 与 d0_f0_done.json 不符")

    f0_obj = torch.load(f0_p, map_location="cpu", weights_only=False)
    if f0_obj.get("model_type") != "coevo_cfm":
        raise RuntimeError(f"F0 model_type 必须为 coevo_cfm，实得 {f0_obj.get('model_type')!r}")
    norm_stats = copy.deepcopy(f0_obj["norm_stats"])
    return {
        "d0_path": d0_p.resolve(),
        "d0_relpath": "d0_f0/d0_sac_24k.npz",
        "d0_sha256": d0_sha,
        "f0_path": f0_p.resolve(),
        "f0_relpath": "d0_f0/f0_sac_cfm.pt",
        "f0_sha256": f0_sha,
        "f0_splits_path": sp_p.resolve(),
        "f0_splits_sha256": sp_sha,
        "f0_metrics_path": mt_p.resolve(),
        "f0_metrics_sha256": mt_sha,
        "norm_stats": norm_stats,
        "done_marker": done,
    }


def _sac_500k_relpath(seed: int) -> str:
    return f"train/sac_500k/SAC/pi1_finetune/sac_500k_s{int(seed)}/closed/seed_{int(seed)}"


def _branch_sac_p_relpath(seed: int) -> str:
    return f"train/branch_sac_p_1m/SAC/pi1_finetune/branch_sac_p_1m_s{int(seed)}/closed/seed_{int(seed)}"


def _verify_sac_500k_run_portable(
    out_root: Path,
    seed: int,
    *,
    expected_manifest_sha: str,
    expected_config_sha: str,
    expected_pretrain_sha: str,
    expected_f0_sha: str,
    expected_midpoint_steps: int,
    expected_midpoint_updates: int,
    expected_num_envs: int,
    expected_batch_size: int,
    expected_buffer_size: int,
    trusted_out_roots: list[str],
    require_done_marker: bool = True,
) -> dict[str, Any]:
    """跨机器只读强校验本种子 SAC 500k 完整分叉点（含 std_head 迁移、双计数与槽代际回放池）。"""
    rel = _sac_500k_relpath(seed)
    s500_dir = (out_root / rel).resolve()
    latest_p = s500_dir / "models" / "latest.pt"
    best_p = s500_dir / "models" / "best.pt"
    tsum_p = s500_dir / "training_summary.json"
    cfg_p = s500_dir / "config.json"
    tstate_p = s500_dir / "resume_state" / "trainer_state.pt"
    buf_p = s500_dir / "resume_state" / "replay_buffer.npz"
    done_p = s500_dir / "sac_500k_done.json"

    req = [s500_dir, latest_p, best_p, tsum_p, cfg_p, tstate_p, buf_p]
    if require_done_marker:
        req.append(done_p)
    for p in req:
        if p.is_symlink() or not p.exists():
            raise FileNotFoundError(f"SAC 500k seed={seed} 产物缺失或含非法符号链接：{p}")

    tsum = json.loads(tsum_p.read_text(encoding="utf-8"))
    if not bool(tsum.get("training_completed")):
        raise RuntimeError(f"SAC 500k seed={seed} training_completed 非 True")
    if int(tsum.get("seed", -999)) != int(seed):
        raise RuntimeError(f"SAC 500k seed 失配：{tsum.get('seed')} != {seed}")
    src_ckpt = tsum.get("source_checkpoint") or {}
    if src_ckpt.get("sha256") != expected_pretrain_sha:
        raise RuntimeError("SAC 500k 来源预训练权重 SHA256 失配")
    if list(src_ckpt.get("transferred_components") or []) != ["actor", "std_head"]:
        raise RuntimeError(
            f"SAC 500k 必须迁移 ['actor', 'std_head']，实得 {src_ckpt.get('transferred_components')!r}"
        )

    latest_obj = torch.load(latest_p, map_location="cpu", weights_only=True)
    lcfg = latest_obj.get("config") or {}
    lmeta = latest_obj.get("metadata") or {}
    if lcfg.get("name") != "SAC" or list(lcfg.get("hidden_sizes") or []) != [512, 512]:
        raise RuntimeError(f"SAC 500k latest.pt 算法或宽度异常：{lcfg}")
    if int(lcfg.get("batch_size", -1)) != int(expected_batch_size):
        raise RuntimeError(
            f"SAC 500k latest.pt batch_size={lcfg.get('batch_size')} != {expected_batch_size}（防预训练 256 覆盖）"
        )
    if int(lcfg.get("buffer_size", -1)) != int(expected_buffer_size):
        raise RuntimeError(f"SAC 500k latest.pt buffer_size 失配：{lcfg.get('buffer_size')} != {expected_buffer_size}")
    if int(lmeta.get("global_step", -1)) != int(expected_midpoint_steps):
        raise RuntimeError(f"SAC 500k global_step 失配：{lmeta.get('global_step')} != {expected_midpoint_steps}")
    for cnt_key in ("update_count", "critic_update_count", "actor_update_count"):
        if int(latest_obj.get(cnt_key, -1)) != int(expected_midpoint_updates):
            raise RuntimeError(
                f"SAC 500k latest.pt {cnt_key}={latest_obj.get(cnt_key)} != {expected_midpoint_updates}"
            )

    wprov = tsum.get("worker_provenance") or []
    if len(wprov) != int(expected_num_envs):
        raise RuntimeError(f"SAC 500k worker_provenance 长度失配：{len(wprov)} != {expected_num_envs}")
    exp_wseeds = [int(compute_worker_seed(int(seed), i)) for i in range(int(expected_num_envs))]
    got_wseeds = [int(w["worker_seed"]) for w in wprov]
    if got_wseeds != exp_wseeds:
        raise RuntimeError(f"SAC 500k worker_seeds 失配：{got_wseeds} != {exp_wseeds}")
    for i, w in enumerate(wprov):
        if w.get("decision_strategy") != "coevo_cfm" or w.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError(f"SAC 500k worker[{i}] F0 来源失配：{w}")
        verify_portable_path_matches_relpath(
            w.get("decision_model_path", ""),
            "d0_f0/f0_sac_cfm.pt",
            trusted_out_roots,
            label=f"sac_500k.worker[{i}].decision_model_path",
        )

    rstate = torch.load(tstate_p, map_location="cpu", weights_only=True)
    if int(rstate.get("step", -1)) != int(expected_midpoint_steps):
        raise RuntimeError(f"SAC 500k trainer_state step 失配：{rstate.get('step')} != {expected_midpoint_steps}")
    for cnt_key in ("update_count", "critic_update_count", "actor_update_count"):
        if int(rstate.get(cnt_key, -1)) != int(expected_midpoint_updates):
            raise RuntimeError(f"SAC 500k trainer_state {cnt_key} 失配")
    astate = rstate.get("agent_state") or {}
    if astate.get("algorithm") != "SAC" or not bool(astate.get("has_buffer")):
        raise RuntimeError("SAC 500k trainer_state.agent_state 非 SAC 或缺少回放池")
    bmeta = astate.get("buffer_meta") or {}
    if not bool(bmeta.get("has_slot_generation", False)):
        raise RuntimeError("SAC 500k 回放池元数据缺少 has_slot_generation=True")
    exp_buf_len = min(int(expected_midpoint_steps), int(expected_buffer_size))
    if int(bmeta.get("size", -1)) != exp_buf_len or int(bmeta.get("total_writes", -1)) != int(expected_midpoint_steps):
        raise RuntimeError(
            f"SAC 500k 回放池长度或写入数异常：size={bmeta.get('size')} vs {exp_buf_len}, "
            f"total_writes={bmeta.get('total_writes')} vs {expected_midpoint_steps}"
        )

    latest_sha = sha256_file(latest_p)
    best_sha = sha256_file(best_p)
    tstate_sha = sha256_file(tstate_p)
    buf_sha = sha256_file(buf_p)
    if rstate.get("checkpoint_sha256") != latest_sha or rstate.get("buffer_npz_sha256") != buf_sha:
        raise RuntimeError("SAC 500k trainer_state 内登记的检查点或回放池 SHA256 与磁盘文件不符")

    done_wall = None
    if require_done_marker:
        mk = json.loads(done_p.read_text(encoding="utf-8"))
        if mk.get("manifest_sha256") != expected_manifest_sha:
            raise RuntimeError("sac_500k_done.json manifest_sha256 失配")
        if mk.get("config_sha256") != expected_config_sha:
            raise RuntimeError("sac_500k_done.json config_sha256 失配")
        if int(mk.get("seed", -999)) != int(seed):
            raise RuntimeError("sac_500k_done.json seed 失配")
        if mk.get("latest_ckpt_sha256") != latest_sha:
            raise RuntimeError("sac_500k_done.json latest_ckpt_sha256 失配")
        if mk.get("resume_trainer_state_sha256") != tstate_sha:
            raise RuntimeError("sac_500k_done.json resume_trainer_state_sha256 失配")
        if mk.get("resume_buffer_sha256") != buf_sha:
            raise RuntimeError("sac_500k_done.json resume_buffer_sha256 失配")
        if mk.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError("sac_500k_done.json decision_model_sha256 失配")
        done_wall = _finite_float_or_none(mk.get("wall_seconds"))

    return {
        "seed": int(seed),
        "dir_relpath": rel,
        "dir_path": s500_dir,
        "latest_ckpt_path": latest_p.resolve(),
        "latest_ckpt_relpath": f"{rel}/models/latest.pt",
        "latest_ckpt_sha256": latest_sha,
        "best_ckpt_sha256": best_sha,
        "trainer_state_path": tstate_p.resolve(),
        "trainer_state_sha256": tstate_sha,
        "buffer_npz_path": buf_p.resolve(),
        "buffer_npz_sha256": buf_sha,
        "config_path": cfg_p.resolve(),
        "training_summary_path": tsum_p.resolve(),
        "actual_new_env_steps": int(expected_midpoint_steps),
        "actual_critic_updates": int(expected_midpoint_updates),
        "actual_actor_updates": int(expected_midpoint_updates),
        "buffer_size": int(exp_buf_len),
        "worker_seeds": got_wseeds,
        "wall_seconds": done_wall,
        "training_loop_elapsed_seconds": _finite_float_or_none(tsum.get("training_elapsed_seconds")),
        "adaptation_diagnostics": copy.deepcopy(tsum.get("adaptation_diagnostics") or []),
    }


def _verify_sac_d1_done_readonly(
    out_root: Path,
    seed: int,
    *,
    expected_manifest_sha: str,
    expected_config_sha: str,
    expected_s500_ckpt_sha: str,
    expected_d1_legs: int,
    online_cfg: dict[str, Any],
) -> dict[str, Any]:
    """严格只读校验本种子 SAC D1 数据集、4-way 划分与 10% 锚点（无 F1）。"""
    d1_dir = out_root / "midpoint_d1" / f"seed_{int(seed)}"
    d1_rel = f"midpoint_d1/seed_{int(seed)}/d1_sac_s{int(seed)}_24k.npz"
    sp_rel = f"midpoint_d1/seed_{int(seed)}/d1_sac_s{int(seed)}.splits.json"
    done_p = d1_dir / f"d1_s{int(seed)}_done.json"
    d1_p = out_root / d1_rel
    sp_p = out_root / sp_rel
    for p in (d1_dir, done_p, d1_p, sp_p):
        if p.is_symlink() or not p.exists():
            raise FileNotFoundError(f"SAC D1 seed={seed} 产物缺失或含非法符号链接：{p}")

    mk = json.loads(done_p.read_text(encoding="utf-8"))
    if mk.get("manifest_sha256") != expected_manifest_sha:
        raise RuntimeError(f"d1_s{seed}_done.json manifest_sha256 失配")
    if mk.get("config_sha256") != expected_config_sha:
        raise RuntimeError(f"d1_s{seed}_done.json config_sha256 失配")
    if int(mk.get("seed", -999)) != int(seed):
        raise RuntimeError(f"d1_s{seed}_done.json seed 失配")
    if mk.get("source_500k_ckpt_sha256") != expected_s500_ckpt_sha:
        raise RuntimeError(f"d1_s{seed}_done.json 来源 500k 权重 SHA256 失配（防跨种子替换）")
    if bool(mk.get("train_f1", False)):
        raise RuntimeError("SAC-P 协议禁止训练 F1")
    if int(mk.get("num_legs", -1)) != int(expected_d1_legs):
        raise RuntimeError(f"d1_s{seed}_done.json num_legs 失配：{mk.get('num_legs')} != {expected_d1_legs}")

    d1_sha = sha256_file(d1_p)
    sp_sha = sha256_file(sp_p)
    if d1_sha != mk.get("d1_dataset_sha256"):
        raise RuntimeError(f"SAC D1 seed={seed} npz SHA256 失配")
    if sp_sha != mk.get("d1_splits_sha256"):
        raise RuntimeError(f"SAC D1 seed={seed} splits.json SHA256 失配")

    sc = online_cfg["shared_online_capability"]
    anc = build_d1_anchor_split(
        d1_p,
        sp_p,
        seed=seed,
        anchor_episode_fraction=float(sc["anchor_episode_fraction"]),
        anchor_split_seed_base=int(sc["anchor_split_seed_base"]),
    )
    anc_sha = str(anc["meta"]["anchor_episode_ids_sha256"])
    if anc_sha != mk.get("anchor_episode_ids_sha256"):
        raise RuntimeError(f"SAC D1 seed={seed} 锚点哈希与完成标记不一致")

    return {
        "seed": int(seed),
        "d1_npz_relpath": d1_rel,
        "d1_npz_path": d1_p.resolve(),
        "d1_npz_sha256": d1_sha,
        "splits_json_relpath": sp_rel,
        "splits_json_path": sp_p.resolve(),
        "splits_json_sha256": sp_sha,
        "anchor_episode_ids_sha256": anc_sha,
        "anchor_meta": {k: v for k, v in anc["meta"].items() if k != "anchor_episode_ids"},
        "done_marker": mk,
    }


def _verify_branch_sac_p_run_portable(
    out_root: Path,
    seed: int,
    *,
    expected_manifest_sha: str,
    expected_config_sha: str,
    expected_online_cfg_sha: str,
    expected_total_steps: int,
    expected_total_updates: int,
    expected_f0_sha: str,
    expected_env_base_seed: int,
    expected_num_envs: int,
    expected_batch_size: int,
    expected_resume_dir_relpath: str,
    expected_resumed_from_step: int,
    expected_resume_ckpt_sha256: str,
    expected_resume_buffer_sha256: str,
    expected_d1_sha256: str,
    expected_splits_sha256: str,
    expected_anchor_ids_sha256: str,
    expected_max_seed_sim_steps: int,
    trusted_out_roots: list[str],
    require_done_marker: bool = True,
) -> dict[str, Any]:
    """跨机器只读强校验 SAC-P 后半程（500k→1M）分支训练产物、双计数、版本与零定向预算约束。"""
    rel = _branch_sac_p_relpath(seed)
    exp_dir = (out_root / rel).resolve()
    latest_p = exp_dir / "models" / "latest.pt"
    best_p = exp_dir / "models" / "best.pt"
    tsum_p = exp_dir / "training_summary.json"
    coev_p = exp_dir / "coevolution_summary.json"
    marker_p = exp_dir / "branch_sac_p_done.json"

    req = [exp_dir, latest_p, best_p, tsum_p, coev_p]
    if require_done_marker:
        req.append(marker_p)
    for p in req:
        if p.is_symlink() or not p.exists():
            raise FileNotFoundError(f"SAC-P 分支训练产物缺失或含非法符号链接：{p}")

    tsum = json.loads(tsum_p.read_text(encoding="utf-8"))
    if not bool(tsum.get("training_completed")):
        raise RuntimeError(f"SAC-P seed={seed} training_completed 非 True")
    if int(tsum.get("seed", -999)) != int(seed):
        raise RuntimeError(f"SAC-P training_summary seed 失配：{tsum.get('seed')} != {seed}")

    latest_obj = torch.load(latest_p, map_location="cpu", weights_only=True)
    lcfg = latest_obj.get("config") or {}
    lmeta = latest_obj.get("metadata") or {}
    if lcfg.get("name") != "SAC" or list(lcfg.get("hidden_sizes") or []) != [512, 512]:
        raise RuntimeError(f"SAC-P 1M latest.pt 算法或网络宽度异常：{lcfg}")
    if int(lcfg.get("batch_size", -1)) != int(expected_batch_size):
        raise RuntimeError(f"SAC-P 1M latest.pt batch_size 失配：{lcfg.get('batch_size')} != {expected_batch_size}")
    if int(lmeta.get("seed", -999)) != int(seed):
        raise RuntimeError(f"SAC-P 1M latest.pt seed 失配")
    if int(lmeta.get("global_step", -1)) != int(expected_total_steps):
        raise RuntimeError(f"SAC-P 1M latest.pt global_step 失配：{lmeta.get('global_step')} != {expected_total_steps}")
    for cnt_key in ("update_count", "critic_update_count", "actor_update_count"):
        if int(latest_obj.get(cnt_key, -1)) != int(expected_total_updates):
            raise RuntimeError(
                f"SAC-P 1M latest.pt {cnt_key}={latest_obj.get(cnt_key)} != {expected_total_updates}"
            )

    acct = _inspect_trained_run_accounting(exp_dir, best_p)
    if int(acct["actual_new_env_steps"]) != int(expected_total_steps):
        raise RuntimeError(f"SAC-P 实际总步数失配：{acct['actual_new_env_steps']} != {expected_total_steps}")
    if int(acct["actual_critic_updates"]) != int(expected_total_updates):
        raise RuntimeError(f"SAC-P 实际更新数失配：{acct['actual_critic_updates']} != {expected_total_updates}")

    wprov = tsum.get("worker_provenance") or []
    if len(wprov) != int(expected_num_envs):
        raise RuntimeError(f"SAC-P worker_provenance 长度失配：{len(wprov)} != {expected_num_envs}")
    exp_wseeds = [int(compute_worker_seed(expected_env_base_seed, i)) for i in range(int(expected_num_envs))]
    got_wseeds = [int(w["worker_seed"]) for w in wprov]
    if got_wseeds != exp_wseeds:
        raise RuntimeError(f"SAC-P worker 种子序列失配：{got_wseeds} != {exp_wseeds}")
    for i, w in enumerate(wprov):
        if w.get("decision_strategy") != "coevo_cfm" or w.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError(f"SAC-P worker[{i}] F0 SHA256 失配：{w}")
        verify_portable_path_matches_relpath(
            w.get("decision_model_path", ""),
            "d0_f0/f0_sac_cfm.pt",
            trusted_out_roots,
            label=f"sac_p.worker[{i}].decision_model_path",
        )

    rsrc = tsum.get("resume_source") or {}
    if int(rsrc.get("resumed_from_step", -1)) != int(expected_resumed_from_step):
        raise RuntimeError(f"SAC-P 续训起点步数失配：{rsrc.get('resumed_from_step')} != {expected_resumed_from_step}")
    if rsrc.get("checkpoint_sha256") != expected_resume_ckpt_sha256:
        raise RuntimeError("SAC-P 续训来源 500k 检查点 SHA256 失配")
    if rsrc.get("buffer_npz_sha256") != expected_resume_buffer_sha256:
        raise RuntimeError("SAC-P 续训来源 500k 回放池 SHA256 失配")
    verify_portable_path_matches_relpath(
        rsrc.get("resume_run_dir", ""),
        expected_resume_dir_relpath,
        trusted_out_roots,
        label="sac_p.resume_source.resume_run_dir",
    )
    verify_portable_path_matches_relpath(
        rsrc.get("checkpoint_path", ""),
        f"{expected_resume_dir_relpath}/models/latest.pt",
        trusted_out_roots,
        label="sac_p.resume_source.checkpoint_path",
    )

    coev = json.loads(coev_p.read_text(encoding="utf-8"))
    if int(coev.get("seed", -999)) != int(seed):
        raise RuntimeError(f"SAC-P coevolution_summary.json seed 失配：{coev_p}")
    sim_info = coev.get("sim_steps") or {}
    sim_used = int(sim_info.get("total_used", -1))
    if sim_used < 0 or sim_used > int(expected_max_seed_sim_steps):
        raise RuntimeError(f"SAC-P 附加仿真步数越界：{sim_used} > {expected_max_seed_sim_steps}")
    if int(sim_info.get("targeted_used", -1)) != 0 or int(sim_info.get("retest_used", -1)) != 0:
        raise RuntimeError(f"SAC-P 不得存在定向或复测仿真步：{sim_info}")
    upd = coev.get("updater") or {}
    if upd.get("f0_sha256") != expected_f0_sha:
        raise RuntimeError("SAC-P updater f0_sha256 失配")
    anc_meta = upd.get("anchor_meta") or {}
    if anc_meta.get("d1_npz_sha256") != expected_d1_sha256:
        raise RuntimeError("SAC-P anchor d1_npz_sha256 失配")
    if anc_meta.get("splits_json_sha256") != expected_splits_sha256:
        raise RuntimeError("SAC-P anchor splits_json_sha256 失配")
    if anc_meta.get("anchor_episode_ids_sha256") != expected_anchor_ids_sha256:
        raise RuntimeError("SAC-P anchor_episode_ids_sha256 失配")

    # 核验 SAC 探索动作已被正确标记（而非历史 TD3 exploration_noise 漏标为 0）
    er_diag = coev.get("error_replay_diagnostics") or {}
    if int(er_diag.get("transitions_observed_total", 0)) > 0 and int(er_diag.get("transitions_exploration_total", 0)) == 0:
        raise RuntimeError("SAC-P 训练期随机策略动作未被标记为探索样本（transitions_exploration_total=0）")

    last_v = coev.get("last_active_version") or {}
    ver_id = int(last_v.get("version_id", -1))
    ver_rel = str(last_v.get("version_relpath") or "")
    ver_sha = str(last_v.get("version_sha256") or "")
    if ver_id < 0 or not ver_rel.startswith("online_capability/versions/"):
        raise RuntimeError(f"SAC-P 非法 last_active_version：{last_v}")
    ver_path = (exp_dir / ver_rel).resolve()
    if ver_path.is_symlink() or not ver_path.is_file():
        raise FileNotFoundError(f"SAC-P 最后生效残差版本文件缺失或为符号链接：{ver_path}")
    got_ver_sha = sha256_file(ver_path)
    if got_ver_sha != ver_sha:
        raise RuntimeError(f"SAC-P 最后生效残差版本 SHA256 失配：{got_ver_sha} != {ver_sha}")

    got_latest_sha = sha256_file(latest_p)
    got_best_sha = sha256_file(best_p)
    done_wall = None
    if require_done_marker:
        mk = json.loads(marker_p.read_text(encoding="utf-8"))
        if mk.get("manifest_sha256") != expected_manifest_sha:
            raise RuntimeError("branch_sac_p_done.json manifest_sha256 失配")
        if mk.get("config_sha256") != expected_config_sha:
            raise RuntimeError("branch_sac_p_done.json config_sha256 失配")
        if mk.get("online_coevolution_config_sha256") != expected_online_cfg_sha:
            raise RuntimeError("branch_sac_p_done.json online_coevolution_config_sha256 失配")
        if int(mk.get("seed", -999)) != int(seed):
            raise RuntimeError("branch_sac_p_done.json seed 失配")
        if mk.get("latest_ckpt_sha256") != got_latest_sha:
            raise RuntimeError("branch_sac_p_done.json latest_ckpt_sha256 失配")
        if mk.get("best_ckpt_sha256") != got_best_sha:
            raise RuntimeError("branch_sac_p_done.json best_ckpt_sha256 失配")
        if mk.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError("branch_sac_p_done.json decision_model_sha256 失配")
        if int(mk.get("last_active_version_id", -1)) != ver_id:
            raise RuntimeError("branch_sac_p_done.json last_active_version_id 失配")
        if mk.get("last_active_version_sha256") != got_ver_sha:
            raise RuntimeError("branch_sac_p_done.json last_active_version_sha256 失配")
        if mk.get("anchor_episode_ids_sha256") != expected_anchor_ids_sha256:
            raise RuntimeError("branch_sac_p_done.json anchor_episode_ids_sha256 失配")
        if int(mk.get("actual_critic_updates", -1)) != int(expected_total_updates):
            raise RuntimeError("branch_sac_p_done.json actual_critic_updates 失配")
        if int(mk.get("actual_actor_updates", -1)) != int(expected_total_updates):
            raise RuntimeError("branch_sac_p_done.json actual_actor_updates 失配")
        done_wall = _finite_float_or_none(mk.get("wall_seconds"))

    return {
        "seed": int(seed),
        "run_dir": str(exp_dir),
        "latest_ckpt": str(latest_p.resolve()),
        "latest_ckpt_sha256": got_latest_sha,
        "best_ckpt": str(best_p.resolve()),
        "best_ckpt_sha256": got_best_sha,
        "actual_new_env_steps": int(expected_total_steps),
        "actual_critic_updates": int(expected_total_updates),
        "actual_actor_updates": int(expected_total_updates),
        "decision_model_relpath": "d0_f0/f0_sac_cfm.pt",
        "decision_model_sha256": expected_f0_sha,
        "last_active_version_id": ver_id,
        "last_active_version_relpath": ver_rel,
        "last_active_version_path": str(ver_path),
        "last_active_version_sha256": got_ver_sha,
        "anchor_episode_ids_sha256": expected_anchor_ids_sha256,
        "worker_seeds": got_wseeds,
        "train_wall_seconds": done_wall,
        "training_loop_elapsed_seconds": _finite_float_or_none(tsum.get("training_elapsed_seconds")),
        "coevolution": coev,
        "resume_source_portable": {
            "resume_dir_relpath": expected_resume_dir_relpath,
            "resumed_from_step": int(rsrc["resumed_from_step"]),
            "checkpoint_sha256": rsrc["checkpoint_sha256"],
            "buffer_npz_sha256": rsrc["buffer_npz_sha256"],
        },
    }


def _verify_arm_sac_p_eval_binding_readonly(
    eval_dir: Path,
    eval_records: dict[str, list[dict[str, Any]]],
    eval_meta: dict[str, Any],
    *,
    seed: int,
    expected_version_id: int,
    expected_version_relpath: str,
    expected_version_sha256: str,
    expected_online_cfg_sha256: str,
    expected_anchor_ids_sha256: str,
) -> dict[str, Any]:
    """只读核验 Arm SAC_P 评估绑定：最后生效残差版本、零遗憾/零在线校准/SafeStep OFF 与逐条 trace 指纹。"""
    dec = eval_meta.get("decision_config") or {}
    for flag in ("record_regret", "enable_online_calibration", "enable_midleg_replan", "enable_nearfield_stress"):
        if bool(dec.get(flag, False)):
            raise RuntimeError(f"Arm SAC_P seed={seed} 评估必须关闭 {flag}")

    bind_p = eval_dir / "arm_sac_p_eval_binding.json"
    if bind_p.is_symlink() or not bind_p.is_file():
        raise FileNotFoundError(f"Arm SAC_P seed={seed} 缺少版本绑定文件：{bind_p}")
    bind = json.loads(bind_p.read_text(encoding="utf-8"))
    if int(bind.get("seed", -999)) != int(seed) or bind.get("arm") != "SAC_P":
        raise RuntimeError("arm_sac_p_eval_binding arm/seed 失配")
    if int(bind.get("online_residual_version_id", -1)) != int(expected_version_id):
        raise RuntimeError("arm_sac_p_eval_binding online_residual_version_id 失配")
    if bind.get("online_residual_version_relpath") != expected_version_relpath:
        raise RuntimeError("arm_sac_p_eval_binding online_residual_version_relpath 失配")
    if bind.get("online_residual_version_sha256") != expected_version_sha256:
        raise RuntimeError("arm_sac_p_eval_binding online_residual_version_sha256 失配")
    if bind.get("online_coevolution_config_sha256") != expected_online_cfg_sha256:
        raise RuntimeError("arm_sac_p_eval_binding online_coevolution_config_sha256 失配")
    if bind.get("anchor_episode_ids_sha256") != expected_anchor_ids_sha256:
        raise RuntimeError("arm_sac_p_eval_binding anchor_episode_ids_sha256 失配")

    checked = 0
    for split_name in ("iid_confirm_320", "continual_dynamic"):
        for rec in eval_records[split_name]:
            for ti in (rec.get("decision") or {}).get("trace") or []:
                checked += 1
                if int(ti.get("predictor_version", -1)) != int(expected_version_id):
                    raise RuntimeError(
                        f"Arm SAC_P seed={seed} {split_name} trace predictor_version 失配"
                    )
                if ti.get("predictor_sha256") != expected_version_sha256:
                    raise RuntimeError(
                        f"Arm SAC_P seed={seed} {split_name} trace predictor_sha256 失配"
                    )
    if checked == 0:
        raise RuntimeError(f"Arm SAC_P seed={seed} episodes.json 未记录任何决策 trace")
    return {**bind, "verified_trace_decisions": checked}


def _load_readonly_exp03_arm_p(
    exp03_root: Path,
    seeds: list[int],
    scene_bindings: dict[str, Any],
    *,
    expected_online_cfg_sha: str,
    expected_scene_digest: dict[str, Any],
    smoke: bool = False,
) -> tuple[dict[int, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """严格只读加载本地 TD3 P（exp03_5fb63d58）作为 SAC-P − P 主对照。"""
    e3_root = exp03_root.resolve()
    mf_p = e3_root / "exp03_manifest.json"
    mf_sha_p = e3_root / "exp03_manifest.sha256"
    for p in (mf_p, mf_sha_p):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"缺少本地 TD3 P 清单或校验文件：{p}")
    e3_mf_sha = sha256_file(mf_p)
    rec_sha = mf_sha_p.read_text(encoding="utf-8").strip().split()[0]
    if e3_mf_sha != rec_sha:
        raise RuntimeError(f"本地 TD3 P exp03_manifest.json SHA256 失配：{e3_mf_sha} != {rec_sha}")
    e3_mf = json.loads(mf_p.read_text(encoding="utf-8"))
    if e3_mf.get("experiment_id") != "exp03_error_replay":
        raise RuntimeError(f"本地 TD3 P 清单 experiment_id 失配：{e3_mf.get('experiment_id')!r}")
    if e3_mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"本地 TD3 P physics_version 失配：{e3_mf.get('physics_version')}")
    if e3_mf.get("online_coevolution_config_sha256") != expected_online_cfg_sha:
        raise RuntimeError("本地 TD3 P 与 SAC-P 的 online_coevolution_config_sha256 不一致")
    if e3_mf.get("scene_bindings") != expected_scene_digest:
        raise RuntimeError("本地 TD3 P 与 SAC-P 的 scene_bindings 不一致")
    if not smoke:
        got_git_head = str((e3_mf.get("git") or {}).get("head") or "")
        if got_git_head != EXPECTED_EXP03_P_GIT_HEAD:
            raise RuntimeError(
                f"本地 TD3 P 主对照 git.head 失配（防误传其他实验目录）：{got_git_head!r} != {EXPECTED_EXP03_P_GIT_HEAD!r}"
            )
    td3_f0_sha = str((e3_mf.get("upstream") or {}).get("f0_sha256") or "")
    if not td3_f0_sha:
        raise RuntimeError("本地 TD3 P 清单缺少 upstream.f0_sha256")

    p_evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    p_metas: dict[str, Any] = {}
    for s in seeds:
        branch_p_dir = (
            e3_root / "train" / "branch_p_1m" / "TD3" / "pi1_finetune"
            / f"branch_p_1m_s{s}" / "closed" / f"seed_{s}"
        )
        bd_p = branch_p_dir / "branch_p_done.json"
        if bd_p.is_symlink() or not bd_p.is_file():
            raise FileNotFoundError(f"缺少本地 TD3 P seed={s} branch_p_done.json：{bd_p}")
        bd = json.loads(bd_p.read_text(encoding="utf-8"))
        if bd.get("manifest_sha256") != e3_mf_sha or int(bd.get("seed", -999)) != int(s):
            raise RuntimeError(f"本地 TD3 P seed={s} branch_p_done.json 绑定失配")
        if not smoke:
            if int(bd.get("actual_new_env_steps", -1)) != FULL_BUDGET_STEPS:
                raise RuntimeError(f"本地 TD3 P seed={s} 训练步数非 1M：{bd.get('actual_new_env_steps')}")
            if int(bd.get("actual_critic_updates", -1)) != 487_500:
                raise RuntimeError(f"本地 TD3 P seed={s} Critic 更新数非 487,500：{bd.get('actual_critic_updates')}")
        ev_dir = e3_root / "eval" / "arm_P" / f"seed_{s}"
        recs, meta = load_verified_arm_eval_readonly(
            arm_name="P",
            seed=s,
            eval_dir=ev_dir,
            expected_manifest_sha=e3_mf_sha,
            expected_controller_sha=str(bd["latest_ckpt_sha256"]),
            expected_capability_sha=td3_f0_sha,
            scene_bindings=scene_bindings,
        )
        if not smoke and int(meta.get("controller_global_step", -1)) != FULL_BUDGET_STEPS:
            raise RuntimeError(f"本地 TD3 P seed={s} 评估控制器非 1M 末点：{meta.get('controller_global_step')}")
        bind_p = ev_dir / "arm_p_eval_binding.json"
        if bind_p.is_symlink() or not bind_p.is_file():
            raise FileNotFoundError(f"缺少本地 TD3 P seed={s} arm_p_eval_binding.json：{bind_p}")
        bind = json.loads(bind_p.read_text(encoding="utf-8"))
        if int(bind.get("online_residual_version_id", -1)) != int(bd.get("last_active_version_id", -2)):
            raise RuntimeError(f"本地 TD3 P seed={s} 评估残差版本号与训练完成标记不一致")
        if bind.get("online_residual_version_sha256") != bd.get("last_active_version_sha256"):
            raise RuntimeError(f"本地 TD3 P seed={s} 评估残差版本 SHA256 与训练完成标记不一致")
        if not smoke:
            if bind.get("controller_ckpt_sha256") != bd.get("latest_ckpt_sha256") or bind.get("base_f0_sha256") != td3_f0_sha:
                raise RuntimeError(f"本地 TD3 P seed={s} arm_p_eval_binding 控制器或 F0 哈希失配")
        p_evals[s] = recs
        p_metas[str(s)] = {
            "controller_ckpt_sha256": meta["controller_ckpt_sha256"],
            "base_f0_sha256": td3_f0_sha,
            "last_active_version_id": bd.get("last_active_version_id"),
            "last_active_version_sha256": bd.get("last_active_version_sha256"),
        }
    return p_evals, {"exp03_manifest_sha256": e3_mf_sha, "git_head": (e3_mf.get("git") or {}).get("head"), "per_seed": p_metas}


def _collect_sac_p_storage_overhead(
    branch_dir: Path,
    out_root: Path,
    seed: int,
    *,
    priority_index_arrays_estimated_bytes: int | None,
) -> dict[str, int | None]:
    """同时支持训练分支内 snapshots/ 与 Drive 归档布局 out_root/snapshots/seed_{s}/step_*/ 的双路径读取。"""
    ov = _collect_storage_overhead_from_branch_dir(
        branch_dir,
        snapshot_state_filename="priority_index_state.pt",
        priority_index_arrays_estimated_bytes=priority_index_arrays_estimated_bytes,
    )
    if ov.get("latest_snapshot_state_file_bytes") is None:
        drive_snaps = out_root / "snapshots" / f"seed_{int(seed)}"
        if drive_snaps.is_dir() and not drive_snaps.is_symlink():
            cand_snaps = sorted(
                (d for d in drive_snaps.iterdir() if d.is_dir() and d.name.startswith("step_") and not d.is_symlink()),
                key=lambda p: p.name,
            )
            for sd in reversed(cand_snaps):
                sf = sd / "coevolution_state" / "priority_index_state.pt"
                if sf.is_file() and not sf.is_symlink():
                    ov["latest_snapshot_state_file_bytes"] = int(sf.stat().st_size)
                    break
    return ov


def compute_same_order_cf_efficiency_deltas(
    evals_first: dict[int, dict[str, list[dict[str, Any]]]],
    evals_second: dict[int, dict[str, list[dict[str, Any]]]],
    seeds: list[int],
    *,
    pair_label: str,
) -> dict[str, Any]:
    """按 §9.4 计算共同无碰撞成功且实际访问顺序（visit_order）相同的航程和能耗差值及覆盖数（缺字段不作推断）。"""
    categories = sorted(
        {str(r.get("category")) for s in seeds for r in evals_first[s]["iid_confirm_320"]},
        key=lambda c: IID_CATEGORIES_ORDER.index(c) if c in IID_CATEGORIES_ORDER else 999,
    )

    def _pair_subset(recs_a: list[dict[str, Any]], recs_b: list[dict[str, Any]], *, is_continual: bool) -> dict[str, Any]:
        n_paired = len(recs_a)
        n_common_cf = 0
        n_missing_order = 0
        n_same_order = 0
        pl_diffs: list[float] = []
        ec_diffs: list[float] = []
        by_track: dict[str, list[tuple[float, float]]] = {}

        for ra, rb in zip(recs_a, recs_b):
            if not (_is_cf_success(ra) and _is_cf_success(rb)):
                continue
            n_common_cf += 1
            vo_a = ra.get("visit_order")
            vo_b = rb.get("visit_order")
            if not isinstance(vo_a, list) or not isinstance(vo_b, list):
                n_missing_order += 1
                continue
            if [int(x) for x in vo_a] == [int(x) for x in vo_b]:
                n_same_order += 1
                dpl = float(ra["path_length"]) - float(rb["path_length"])
                dec = float(ra["energy_proxy"]) - float(rb["energy_proxy"])
                pl_diffs.append(dpl)
                ec_diffs.append(dec)
                if is_continual:
                    by_track.setdefault(str(ra["track_id"]), []).append((dpl, dec))

        if is_continual:
            t_pl = [sum(x[0] for x in v) / len(v) for _, v in sorted(by_track.items()) if v]
            t_ec = [sum(x[1] for x in v) / len(v) for _, v in sorted(by_track.items()) if v]
            pl_delta = (sum(t_pl) / len(t_pl)) if t_pl else None
            ec_delta = (sum(t_ec) / len(t_ec)) if t_ec else None
        else:
            pl_delta = (sum(pl_diffs) / len(pl_diffs)) if pl_diffs else None
            ec_delta = (sum(ec_diffs) / len(ec_diffs)) if ec_diffs else None

        return {
            "n_paired": int(n_paired),
            "common_cf_success_n": int(n_common_cf),
            "common_cf_same_order_n": int(n_same_order),
            "missing_visit_order_in_common_cf_n": int(n_missing_order),
            "coverage_of_common_cf": (float(n_same_order / n_common_cf) if n_common_cf > 0 else None),
            "coverage_of_all_paired": (float(n_same_order / n_paired) if n_paired > 0 else None),
            "same_order_cf_pl_delta": pl_delta,
            "same_order_cf_ec_delta": ec_delta,
        }

    def _agg(per_seed_map: dict[int, dict[str, Any]]) -> dict[str, Any]:
        pl_vals = [per_seed_map[s]["same_order_cf_pl_delta"] for s in seeds]
        ec_vals = [per_seed_map[s]["same_order_cf_ec_delta"] for s in seeds]
        cov_cf = [per_seed_map[s]["coverage_of_common_cf"] for s in seeds]
        cov_all = [per_seed_map[s]["coverage_of_all_paired"] for s in seeds]
        return {
            "common_cf_success_n_per_seed": [int(per_seed_map[s]["common_cf_success_n"]) for s in seeds],
            "common_cf_same_order_n_per_seed": [int(per_seed_map[s]["common_cf_same_order_n"]) for s in seeds],
            "missing_visit_order_in_common_cf_total": int(
                sum(per_seed_map[s]["missing_visit_order_in_common_cf_n"] for s in seeds)
            ),
            "coverage_of_common_cf": _mean_sd([float(v) for v in cov_cf]) if all(v is not None for v in cov_cf) else None,
            "coverage_of_all_paired": _mean_sd([float(v) for v in cov_all]) if all(v is not None for v in cov_all) else None,
            "same_order_cf_pl_delta": _mean_sd([float(v) for v in pl_vals]) if all(v is not None for v in pl_vals) else None,
            "same_order_cf_ec_delta": _mean_sd([float(v) for v in ec_vals]) if all(v is not None for v in ec_vals) else None,
            "per_seed": {f"seed_{s}": per_seed_map[s] for s in seeds},
        }

    by_scene: dict[str, Any] = {}
    for cat in categories:
        by_scene[cat] = _agg(
            {
                s: _pair_subset(
                    [r for r in evals_first[s]["iid_confirm_320"] if str(r.get("category")) == cat],
                    [r for r in evals_second[s]["iid_confirm_320"] if str(r.get("category")) == cat],
                    is_continual=False,
                )
                for s in seeds
            }
        )
    by_scene["iid_confirm_320"] = _agg(
        {s: _pair_subset(evals_first[s]["iid_confirm_320"], evals_second[s]["iid_confirm_320"], is_continual=False) for s in seeds}
    )
    by_scene["continual_dynamic"] = _agg(
        {s: _pair_subset(evals_first[s]["continual_dynamic"], evals_second[s]["continual_dynamic"], is_continual=True) for s in seeds}
    )
    return {"pair": pair_label, "seeds": [int(s) for s in seeds], "by_scene": by_scene}


def run_sac_migration_smoke(
    *,
    out_root: Path,
    seed: int,
    d0_f0_info: dict[str, Any],
    s500_info: dict[str, Any],
    d1_info: dict[str, Any],
    val_suite_path: Path,
    online_cfg: dict[str, Any],
    online_cfg_sha256: str,
    output_dir: Path,
    device: str,
) -> dict[str, Any]:
    """SAC-P 500k 完整断点恢复隔离冒烟（绝不触碰确认集）：验证首批/首次更新/后续随机动作一致性、槽代际与 v000==F0。"""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)
    torch.set_num_threads(1)

    rstate = torch.load(s500_info["trainer_state_path"], map_location="cpu", weights_only=True)
    cuda_rng_restored = False
    if dev.type == "cuda":
        cuda_state = rstate.get("torch_cuda_rng_state")
        if cuda_state is None:
            raise RuntimeError("SAC 迁移冒烟失败：trainer_state.pt 缺少 torch_cuda_rng_state")
        torch.cuda.set_rng_state(cuda_state.clone(), device=dev)
        cuda_rng_restored = True
    torch.random.set_rng_state(rstate["torch_cpu_rng_state"].clone())

    cfg = json.loads(s500_info["config_path"].read_text(encoding="utf-8"))
    env_probe = build_env(cfg["training_stages"][0], "closed")
    try:
        encoder = create_encoder(env_probe, cfg.get("observation"))
        agent_a = create_agent(cfg, encoder.state_dim, dev, int(seed))
        agent_b = create_agent(cfg, encoder.state_dim, dev, int(seed) + 99)
        agent_a.load(s500_info["latest_ckpt_path"])
        agent_a.load_training_state(s500_info["trainer_state_path"].parent, rstate["agent_state"])
        agent_b.load(s500_info["latest_ckpt_path"])
        agent_b.load_training_state(s500_info["trainer_state_path"].parent, rstate["agent_state"])
    finally:
        env_probe.close()

    # 1) 校验槽代际与总写入数恢复
    buf_a, buf_b = agent_a.buffer, agent_b.buffer
    assert buf_a is not None and buf_b is not None
    if int(buf_a.total_writes) != int(rstate["step"]) or not np.array_equal(buf_a.slot_generation, buf_b.slot_generation):
        raise RuntimeError("SAC 500k 恢复后回放池 slot_generation / total_writes 校验失败")
    if int(buf_a.size) > 0 and int(buf_a.slot_generation[: buf_a.size].max()) <= 0:
        raise RuntimeError("SAC 500k 恢复后 slot_generation 被清零")

    # 2) 校验确定性动作与后续随机策略动作在两份同状态副本间逐位一致
    probe_rng = np.random.default_rng(20261228 + int(seed))
    probe_states = probe_rng.normal(0.0, 0.25, size=(8, encoder.state_dim)).astype(np.float32)
    rng_before_det = agent_a.rng.get_state().detach().cpu().clone()
    det_a = agent_a.act_batch(probe_states, deterministic=True)
    det_b = agent_b.act_batch(probe_states, deterministic=True)
    if not torch.equal(rng_before_det, agent_a.rng.get_state().detach().cpu()):
        raise RuntimeError("确定性推理改变了 SAC 策略独立 RNG")
    if not np.array_equal(det_a, det_b):
        raise RuntimeError("两份同状态副本的确定性动作不一致")

    stoch_a = agent_a.act_batch(probe_states, deterministic=False)
    stoch_b = agent_b.act_batch(probe_states, deterministic=False)
    if not np.array_equal(stoch_a, stoch_b):
        raise RuntimeError("两份同状态副本的随机探索动作不一致")

    # 3) 校验恢复后首批抽样与首次更新（Critic & Actor）两份副本逐位一致
    batch_size = int(agent_a.config["batch_size"])
    batch_a = buf_a.sample(batch_size)
    batch_b = buf_b.sample(batch_size)
    for k in batch_a:
        if not np.array_equal(batch_a[k], batch_b[k]):
            raise RuntimeError(f"恢复后首批采样字段 {k} 不一致")

    before_actor = [p.detach().cpu().clone() for p in agent_a.actor.parameters()]
    before_critic = [p.detach().cpu().clone() for p in agent_a.critic.parameters()]
    upd_before = int(agent_a.update_count)
    loss_a = agent_a.update_from_batch(batch_a)
    loss_b = agent_b.update_from_batch(batch_b)
    if abs(float(loss_a["critic_loss"].item()) - float(loss_b["critic_loss"].item())) > 1e-6:
        raise RuntimeError("同状态副本首次更新 critic_loss 不一致")
    if abs(float(loss_a["actor_loss"].item()) - float(loss_b["actor_loss"].item())) > 1e-6:
        raise RuntimeError("同状态副本首次更新 actor_loss 不一致")
    max_critic_delta = float(
        max((p.detach().cpu() - b).abs().max().item() for p, b in zip(agent_a.critic.parameters(), before_critic))
    )
    max_actor_delta = float(
        max((p.detach().cpu() - b).abs().max().item() for p, b in zip(agent_a.actor.parameters(), before_actor))
    )

    # 4) 校验零残差 v000 与冻结 SAC F0 在 val_dynamic_8[:4] 上选点与风险逐项一致
    smoke_vers_dir = output_dir / f"v000_check_s{seed}"
    if smoke_vers_dir.exists():
        shutil.rmtree(smoke_vers_dir)
    updater = OnlineCapabilityUpdater(
        f0_path=d0_f0_info["f0_path"],
        d1_npz_path=d1_info["d1_npz_path"],
        splits_json_path=d1_info["splits_json_path"],
        online_cfg=online_cfg,
        seed=seed,
        device=dev,
        versions_dir=smoke_vers_dir,
        expected_f0_sha256=d0_f0_info["f0_sha256"],
    )
    v000_path = updater.published_version_path
    assert v000_path is not None

    val_obj = json.loads(val_suite_path.read_text(encoding="utf-8"))
    f0_dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        d0_f0_info["f0_path"],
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
        e1 = build_env({"env": val_obj["env"]}, val_obj["task"], scene=case["scene"])
        e2 = build_env({"env": val_obj["env"]}, val_obj["task"], scene=case["scene"])
        try:
            e1.target_selector = make_selector(copy.deepcopy(f0_dec_cfg))
            e2.target_selector = make_selector(copy.deepcopy(v0_dec_cfg))
            e1.reset(seed=int(case["seed"]))
            e2.reset(seed=int(case["seed"]))
            tr_f0 = e1.decision_trace[0]
            tr_v0 = e2.decision_trace[0]
            if int(tr_f0["chosen"]) != int(tr_v0["chosen"]) or list(tr_f0["planned_tour"]) != list(tr_v0["planned_tour"]):
                raise RuntimeError(f"零残差 v000 与 SAC F0 路由不一致：case={case['case_id']}")
            ucb_diff = abs(float(tr_f0["p_coll_ucb"]) - float(tr_v0["p_coll_ucb"]))
            if ucb_diff > 1e-6:
                raise RuntimeError(f"零残差 v000 与 SAC F0 p_coll_ucb 偏差过大：{ucb_diff}")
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
        "mode": "migration_smoke",
        "experiment_id": "exp04_sac_p",
        "seed": int(seed),
        "online_coevolution_config_sha256": online_cfg_sha256,
        "runtime_env_fingerprint": collect_runtime_env_fingerprint(str(dev)),
        "cuda_rng_restored": bool(cuda_rng_restored),
        "resumed_step": int(rstate["step"]),
        "update_count_before": upd_before,
        "update_count_after": int(agent_a.update_count),
        "critic_update_count_after": int(agent_a.critic_update_count),
        "actor_update_count_after": int(agent_a.actor_update_count),
        "buffer_size": int(len(buf_a)),
        "buffer_total_writes": int(buf_a.total_writes),
        "buffer_slot_generation_max": int(buf_a.slot_generation[: buf_a.size].max()) if buf_a.size > 0 else 0,
        "first_batch_digest": {
            "batch_size": batch_size,
            "state_mean": float(np.mean(batch_a["state"])),
            "reward_mean": float(np.mean(batch_a["reward"])),
            "first_state_head4": [round(float(x), 7) for x in batch_a["state"][0, :4]],
        },
        "first_update_critic_loss": float(loss_a["critic_loss"].item()),
        "first_update_actor_loss": float(loss_a["actor_loss"].item()),
        "first_update_max_critic_delta": max_critic_delta,
        "first_update_max_actor_delta": max_actor_delta,
        "clone_parity_verified": True,
        "v000_sha256": updater.published_version_sha256,
        "v000_f0_parity_checks": decision_checks,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    atomic_write_json(output_dir / f"migration_smoke_seed_{seed}.json", report)
    return report


def _verify_existing_manifest_readonly(
    out_root: Path,
    *,
    expected_smoke: bool,
    expected_config_sha: str,
    expected_online_cfg_sha: str,
    expected_hyperparams: dict[str, Any],
    expected_scene_bindings_digest: dict[str, Any],
    expected_input_manifest_sha: str | None,
    expected_code_sha: dict[str, str] | None,
    strict_code_match: bool,
) -> tuple[dict[str, Any], str]:
    manifest_path = out_root / "exp04_manifest.json"
    manifest_sha_path = out_root / "exp04_manifest.sha256"
    config_path = out_root / "exp04_config.json"
    config_sha_path = out_root / "exp04_config.sha256"
    for p in (manifest_path, manifest_sha_path, config_path):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"缺少或非法既有实验 4 清单/配置文件：{p}")
    rec_sha = manifest_sha_path.read_text(encoding="utf-8").strip().split()[0]
    got_sha = sha256_file(manifest_path)
    if rec_sha != got_sha:
        raise RuntimeError(f"exp04_manifest.json SHA256 校验失败：{got_sha} != {rec_sha}")
    got_cfg_sha = sha256_file(config_path)
    if config_sha_path.is_file():
        rec_cfg_sha = config_sha_path.read_text(encoding="utf-8").strip().split()[0]
        if rec_cfg_sha != got_cfg_sha:
            raise RuntimeError(f"exp04_config.json SHA256 校验失败：{got_cfg_sha} != {rec_cfg_sha}")

    old_mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    if old_mf.get("experiment_id") != "exp04_sac_p":
        raise RuntimeError("既有清单 experiment_id 非 exp04_sac_p")
    if old_mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError("既有清单 physics_version 失配")
    if bool(old_mf.get("smoke")) != bool(expected_smoke):
        raise RuntimeError("既有清单 smoke 标志失配")
    if old_mf.get("config_sha256") != got_cfg_sha or old_mf.get("config_sha256") != expected_config_sha:
        raise RuntimeError("既有清单 config_sha256 失配")
    if old_mf.get("online_coevolution_config_sha256") != expected_online_cfg_sha:
        raise RuntimeError("既有清单 online_coevolution_config_sha256 失配")
    if old_mf.get("hyperparams") != expected_hyperparams:
        raise RuntimeError("既有清单 hyperparams 与当前参数不一致，拒绝续跑/混用")
    if old_mf.get("scene_bindings") != expected_scene_bindings_digest:
        raise RuntimeError("既有清单 scene_bindings 与当前场景绑定不一致")
    old_in_mf_sha = (old_mf.get("input_bundle") or {}).get("manifest_sha256")
    if expected_input_manifest_sha is not None and old_in_mf_sha is not None and old_in_mf_sha != expected_input_manifest_sha:
        raise RuntimeError("既有清单 input_manifest_sha256 失配")
    if strict_code_match and expected_code_sha is not None and old_mf.get("code_sha256") != expected_code_sha:
        raise RuntimeError("既有清单 code_sha256 与当前代码版本不一致，拒绝续跑")
    return old_mf, got_sha


def _sync_top_level_manifests_to_drive(out_root: Path, drive_root: Path, run_id: str) -> None:
    names = ("exp04_config.json", "exp04_config.sha256", "exp04_manifest.json", "exp04_manifest.sha256")
    mf_stage = out_root / "reports" / "_manifests_immutable"
    mf_stage.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(out_root / name, mf_stage / name)
    sync_batch_to_drive_atomic(
        mf_stage,
        drive_root / "manifests",
        batch_meta={"kind": "immutable_manifests", "run_id": run_id},
    )
    for name in names:
        src_f = out_root / name
        dst_f = drive_root / name
        exp_sha = sha256_file(src_f)
        if not dst_f.is_file() or sha256_file(dst_f) != exp_sha:
            atomic_write_text(dst_f, src_f.read_text(encoding="utf-8"))
            if sha256_file(dst_f) != exp_sha:
                raise RuntimeError(f"Drive 顶层不可变清单回读校验失败：{dst_f}")


def _sync_immutable_run_reports(
    *,
    out_root: Path,
    drive_root: Path,
    run_id: str,
    report_path: Path,
    summary_md_path: Path | None,
) -> dict[str, Any]:
    bundle_dir = out_root / "reports" / run_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    to_copy = [
        out_root / "exp04_config.json",
        out_root / "exp04_config.sha256",
        out_root / "exp04_manifest.json",
        out_root / "exp04_manifest.sha256",
        report_path,
        report_path.with_suffix(".sha256"),
    ]
    if summary_md_path is not None and summary_md_path.is_file():
        to_copy.append(summary_md_path)
    for src in to_copy:
        dst = bundle_dir / src.name
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
    _sync_top_level_manifests_to_drive(out_root, drive_root, run_id)
    return sync_batch_to_drive_atomic(
        bundle_dir,
        drive_root / "reports" / run_id,
        batch_meta={"kind": "immutable_run_report", "run_id": run_id, "report_name": report_path.name},
    )


def _fmt_ms(obj: dict[str, Any] | None, *, scale: float = 1.0, digits: int = 2, signed: bool = False) -> str:
    if not obj or obj.get("mean") is None:
        return "N/A"
    m = float(obj["mean"]) * scale
    sd = obj.get("sd")
    sign = "+" if signed else ""
    if sd is None:
        return f"{m:{sign}.{digits}f}"
    return f"{m:{sign}.{digits}f} ± {float(sd)*scale:.{digits}f}"


def _render_exp04_markdown(report: dict[str, Any]) -> str:
    """生成实验 4（SAC-P）汇总 Markdown（严格修正百分比尺度：cf_sr/cr/sr/par 已为 %，不再重复乘 100）。"""
    lines = [
        "# 实验 4（`exp/04-sac-p`）SAC-P 汇总报告（SafeStep OFF）",
        "",
        f"- `run_id`: `{report['run_id']}`",
        f"- `manifest_sha256`: `{report['manifest_sha256']}`",
        f"- `config_sha256`: `{report['config_sha256']}`",
        f"- `online_coevolution_config_sha256`: `{report['online_coevolution_config_sha256']}`",
        f"- `seeds`: `{report['seeds']}` | `smoke`: `{report['smoke']}`",
        "",
        "> **解释边界（§9.4）**：本实验比较相同主训练步预算（1M）下 SAC-P 与 TD3-P 两套完整系统的表现。"
        "控制底座、网络宽度（512 vs 256）、策略更新频率、能力数据与模型均已变化；无额外 SAC 冻结对照，"
        "不能从中单独分解 SAC 算法或 P 机制的净贡献。",
        "",
    ]

    sac_sum = (report.get("arms_summary") or {}).get("SAC_P")
    if sac_sum:
        bs = sac_sum.get("by_scene") or {}
        lines.extend(
            [
                "## Arm SAC_P 总体与分场景指标（均值 ± 样本标准差，百分比指标直接以 % 列示）",
                "",
                "| 场景 | CF-SR (%) | SR (%) | CR (%) | PAR (%) | Dmg | PL (m) | PT (s) | EC (N·s) | Sm |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        scene_order = (
            [c for c in IID_CATEGORIES_ORDER if c in bs]
            + [c for c in bs if c not in IID_CATEGORIES_ORDER and c not in ("iid_confirm_320", "continual_dynamic")]
            + [s for s in ("iid_confirm_320", "continual_dynamic") if s in bs]
        )
        for sname in scene_order:
            m = bs[sname].get("metrics") or {}
            lines.append(
                f"| `{sname}` | {_fmt_ms(m.get('cf_sr'), scale=1.0)} | "
                f"{_fmt_ms(m.get('sr'), scale=1.0)} | "
                f"{_fmt_ms(m.get('cr'), scale=1.0)} | "
                f"{_fmt_ms(m.get('par'), scale=1.0)} | "
                f"{_fmt_ms(m.get('dmg'), digits=4)} | "
                f"{_fmt_ms(m.get('pl'))} | {_fmt_ms(m.get('pt'))} | "
                f"{_fmt_ms(m.get('ec'), digits=1)} | {_fmt_ms(m.get('sm'))} |"
            )
        lines.append("")

    paired = (report.get("paired_comparisons") or {}).get("SAC_P_minus_P")
    same_ord = (report.get("same_order_cf_efficiency") or {}).get("SAC_P_minus_P")
    if paired:
        bs = paired.get("by_scene") or {}
        so_bs = (same_ord or {}).get("by_scene") or {}
        lines.extend(
            [
                "## 主配对比较：SAC-P − P（百分率之差单位为百分点 pp）",
                "",
                "| 场景 | ΔCF-SR (pp) | ΔSR (pp) | ΔCR (pp) | ΔPAR (pp) | ΔDmg | 共同成功 ΔPL (m) | 共同成功 ΔEC (N·s) | 共同成功数 | 首跳改变率 (%) | 同序无撞成功 ΔPL (m) | 同序无撞成功 ΔEC (N·s) | 同序覆盖数 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        scene_order = (
            [c for c in IID_CATEGORIES_ORDER if c in bs]
            + [c for c in bs if c not in IID_CATEGORIES_ORDER and c not in ("iid_confirm_320", "continual_dynamic")]
            + [s for s in ("iid_confirm_320", "continual_dynamic") if s in bs]
        )
        for sname in scene_order:
            sdata = bs[sname]
            d = sdata.get("deltas") or {}
            so = so_bs.get(sname) or {}
            cs_n = "/".join(str(x) for x in sdata.get("common_success_n_per_seed") or [])
            so_n = "/".join(str(x) for x in so.get("common_cf_same_order_n_per_seed") or [])
            lines.append(
                f"| `{sname}` | {_fmt_ms(d.get('cf_sr'), scale=1.0, signed=True)} | "
                f"{_fmt_ms(d.get('sr'), scale=1.0, signed=True)} | "
                f"{_fmt_ms(d.get('cr'), scale=1.0, signed=True)} | "
                f"{_fmt_ms(d.get('par'), scale=1.0, signed=True)} | "
                f"{_fmt_ms(d.get('dmg'), digits=4, signed=True)} | "
                f"{_fmt_ms(sdata.get('common_success_pl_delta'), signed=True)} | "
                f"{_fmt_ms(sdata.get('common_success_ec_delta'), digits=1, signed=True)} | "
                f"{cs_n or 'N/A'} | "
                f"{_fmt_ms(sdata.get('first_hop_change_rate'), scale=100.0)} | "
                f"{_fmt_ms(so.get('same_order_cf_pl_delta'), signed=True)} | "
                f"{_fmt_ms(so.get('same_order_cf_ec_delta'), digits=1, signed=True)} | "
                f"{so_n or 'N/A'} |"
            )
        lines.append("")

    # 逐窗在线协同诊断摘要
    seed_ledgers = report.get("seed_ledgers") or {}
    win_rows: list[str] = []
    for s_key, s_val in sorted(seed_ledgers.items(), key=lambda kv: int(kv[0])):
        coev = s_val.get("coevolution_summary") or {}
        for w in coev.get("window_logs_summary") or []:
            ratio_pct = float(w.get("actual_priority_sample_ratio", 0.0)) * 100.0
            flip_pct = float(w.get("first_hop_flip_rate", 0.0)) * 100.0 if w.get("first_hop_flip_rate") is not None else float("nan")
            p95_val = w.get("p95_delta_ucb")
            p95_s = f"{float(p95_val):.4f}" if p95_val is not None else "N/A"
            status_s = "ACC" if w.get("accepted") else f"REJ({w.get('reject_reason')})"
            win_rows.append(
                f"| seed_{s_key} | W{w['window_idx']} | {w['trigger_step']} | {w['misses_in_window']} | "
                f"{w['valid_pool_size_end']} | {ratio_pct:.2f}% | {w['sim_steps_used']} | "
                f"{status_s} | v{int(w['published_version_id']):03d} | {p95_s} | "
                f"{'N/A' if math.isnan(flip_pct) else f'{flip_pct:.2f}%'} |"
            )
    if win_rows:
        lines.extend(
            [
                "## 逐窗预测、门控、漏报、采样与版本生效情况",
                "",
                "| 种子 | 窗 | 触发步 | 漏报数 | 有效池 | 优先采样占比 | 附加仿真步 | 门控结果 | 发布版本 | 锚点 P95 | 首跳翻转率 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |",
                *win_rows,
                "",
            ]
        )

    unseen_miss = report.get("unseen_miss_diagnostics") or {}
    if unseen_miss:
        lines.extend(
            [
                "## 未见评估场景可归属撞损航段漏报代理（跨臂统一门控）",
                "",
                "| 臂 | 套件 | 航段撞损漏报率·双门 (%) | 首段撞损漏报率·双门 (%) | 航段撞损漏报率·UCB≤0.25 (%) | 均值 p_coll_ucb |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for arm_k, um in unseen_miss.items():
            bs = um.get("by_scene") or {}
            for sname in ("iid_confirm_320", "continual_dynamic"):
                if sname not in bs:
                    continue
                m = bs[sname].get("metrics") or {}
                lines.append(
                    f"| `{arm_k}` | `{sname}` | {_fmt_ms(m.get('leg_damage_miss_rate_dual'), scale=100.0)} | "
                    f"{_fmt_ms(m.get('first_hop_damage_miss_rate_dual'), scale=100.0)} | "
                    f"{_fmt_ms(m.get('leg_damage_miss_rate_ucb'), scale=100.0)} | "
                    f"{_fmt_ms(m.get('mean_p_coll_ucb'), digits=4)} |"
                )
        lines.append("")

    return "\n".join(lines) + "\n"


def run_exp04_sac_p(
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
    collect_workers: int = 8,
    midpoint_steps: int = SHARED_MIDPOINT_STEPS,
    total_steps: int = FULL_BUDGET_STEPS,
    snapshot_every: int = 50_000,
    d0_num_legs: int = SAC_D0_NUM_LEGS,
    d1_num_legs: int = MIDPOINT_D1_NUM_LEGS,
    f0_epochs: int = SAC_F0_EPOCHS,
    drive_sync_dir: str | Path | None = None,
    local_exp03_p_root: str | Path | None = None,
    resume: bool = False,
    smoke: bool = False,
    sac_pretrain_override: str | Path | None = None,
) -> dict[str, Any]:
    """实验 4（SAC-P）统一执行器：支持 export_config / d0_f0 / pre_500k / collect_d1 / migration_smoke / post_1m / eval / all / aggregate。"""
    t_all = time.perf_counter()
    valid_modes = (
        "export_config",
        "d0_f0",
        "pre_500k",
        "collect_d1",
        "migration_smoke",
        "post_1m",
        "eval",
        "all",
        "aggregate",
    )
    if mode not in valid_modes:
        raise ValueError(f"不支持的 mode：{mode!r}，允许值为 {valid_modes}")

    online_cfg, online_cfg_sha, _ = load_online_coevolution_config(online_config_path)
    if not smoke and online_cfg_sha != EXPECTED_ONLINE_COEVO_CONFIG_SHA256:
        raise RuntimeError(
            f"online_coevolution_v1.json SHA256 失配：{online_cfg_sha} != {EXPECTED_ONLINE_COEVO_CONFIG_SHA256}"
        )

    if mode == "export_config":
        cfg_dict = build_exp04_config_dict(
            online_cfg=online_cfg,
            online_cfg_sha256=online_cfg_sha,
            sac_pretrain_sha256=EXPECTED_SAC_PRETRAIN_SHA256,
            sac_pretrain_summary_sha256=EXPECTED_SAC_PRETRAIN_SUMMARY_SHA256,
            smoke=smoke,
            num_envs=num_envs,
            collect_workers=collect_workers,
            midpoint_steps=midpoint_steps,
            total_steps=total_steps,
            snapshot_every=snapshot_every,
            d0_num_legs=d0_num_legs,
            d1_num_legs=d1_num_legs,
            f0_epochs=f0_epochs,
        )
        cfg_sha = _canonical_json_sha256(cfg_dict)
        if output_root is not None:
            od = project_path(output_root).resolve()
            od.mkdir(parents=True, exist_ok=True)
            cp = od / "exp04_config.json"
            atomic_write_json(cp, cfg_dict)
            atomic_write_text(od / "exp04_config.sha256", f"{cfg_sha}  {cp.name}\n")
        return {
            "mode": "export_config",
            "config_sha256": cfg_sha,
            "online_coevolution_config_sha256": online_cfg_sha,
            "config": cfg_dict,
        }

    seed_seq = [int(s) for s in seeds]
    if not seed_seq or len(set(seed_seq)) != len(seed_seq):
        raise ValueError(f"seeds 必须非空且互异：{seed_seq}")

    formal_default_res = project_path(DEFAULT_EXP04_OUT_ROOT).resolve()
    if output_root is None:
        out_root = project_path(DEFAULT_EXP04_SMOKE_OUT_ROOT if smoke else DEFAULT_EXP04_OUT_ROOT).resolve()
    else:
        out_root = project_path(output_root).resolve()
    if smoke and out_root == formal_default_res:
        raise ValueError(f"--smoke 严禁写入正式实验目录：{formal_default_res}")

    in_root = project_path(input_root).resolve()
    in_mf_p = project_path(input_manifest).resolve() if input_manifest is not None else None
    mapper = _build_input_mapper(in_root, in_mf_p, smoke=smoke)
    drive_root = Path(drive_sync_dir).resolve() if drive_sync_dir is not None else None
    eff_run_id = run_id or _default_run_id(mode, seed_seq, smoke)

    # 解析并强校验上游输入（单航段 SAC-512 预训练底座、val_dynamic_8 与 11 份 confirm_v3 场景）
    if smoke:
        if sac_pretrain_override is not None:
            sac_pretrain_p = project_path(sac_pretrain_override).resolve()
            sac_summary_cand = sac_pretrain_p.parent.parent / "training_summary.json"
            sac_summary_p = sac_summary_cand if sac_summary_cand.is_file() else None
        else:
            sac_pretrain_p = mapper.resolve_relpath(REL_SAC_PRETRAIN_CKPT, expect_file=True, verify_hash=True)
            sac_summary_p = mapper.resolve_relpath(REL_SAC_PRETRAIN_SUMMARY, expect_file=True, verify_hash=True)
        pretrain_info = _verify_sac_pretrain_checkpoint(
            sac_pretrain_p,
            sac_summary_p,
            expected_ckpt_sha=None,
            expected_summary_sha=None,
        )
        smoke_scene_bundle_p = in_root / "_smoke_scene_bindings.json"
        if smoke_scene_bundle_p.is_file():
            sb_raw = json.loads(smoke_scene_bundle_p.read_text(encoding="utf-8"))
            scene_bindings = sb_raw["scene_bindings"] if "scene_bindings" in sb_raw else sb_raw
            val_suite_p = (
                Path(sb_raw["val_suite_path"]).resolve()
                if "val_suite_path" in sb_raw
                else mapper.resolve_relpath(REL_VAL_SUITE, expect_file=True, verify_hash=True)
            )
        else:
            created = _create_smoke_scenes(out_root / "_smoke_scenes")
            scene_bindings = created["scene_bindings"]
            val_suite_p = Path(created["val_suite_path"]).resolve()
    else:
        if sac_pretrain_override is not None:
            raise ValueError("正式模式严禁通过 sac_pretrain_override 替换冻结 SAC-512 预训练底座")
        sac_pretrain_p = mapper.resolve_relpath(REL_SAC_PRETRAIN_CKPT, expect_file=True, verify_hash=True)
        sac_summary_p = mapper.resolve_relpath(REL_SAC_PRETRAIN_SUMMARY, expect_file=True, verify_hash=True)
        pretrain_info = _verify_sac_pretrain_checkpoint(
            sac_pretrain_p,
            sac_summary_p,
            expected_ckpt_sha=EXPECTED_SAC_PRETRAIN_SHA256,
            expected_summary_sha=EXPECTED_SAC_PRETRAIN_SUMMARY_SHA256,
        )
        val_suite_p = mapper.resolve_relpath(REL_VAL_SUITE, expect_file=True, verify_hash=True)
        p3b_mp = mapper.resolve_relpath(REL_PHASE3B_MANIFEST, expect_file=True, verify_hash=True)
        confirm_root = mapper.resolve_relpath(REL_CONFIRM_SCENE_ROOT, expect_file=False)
        scene_bindings = load_and_verify_confirm_v3_bindings_from_root(confirm_root, p3b_mp)

    exp04_config = build_exp04_config_dict(
        online_cfg=online_cfg,
        online_cfg_sha256=online_cfg_sha,
        sac_pretrain_sha256=pretrain_info["ckpt_sha256"],
        sac_pretrain_summary_sha256=pretrain_info["summary_sha256"] or "",
        smoke=smoke,
        num_envs=num_envs,
        collect_workers=collect_workers,
        midpoint_steps=midpoint_steps,
        total_steps=total_steps,
        snapshot_every=snapshot_every,
        d0_num_legs=d0_num_legs,
        d1_num_legs=d1_num_legs,
        f0_epochs=f0_epochs,
    )
    config_sha = _canonical_json_sha256(exp04_config)
    hp = exp04_config["hyperparams"]
    algo_cfg = exp04_config["controller_algorithm"]
    d0_f0_cfg = exp04_config["d0_f0"]
    d1_cfg = exp04_config["d1_midpoint"]

    eff_mid_steps = int(hp["midpoint_steps"])
    eff_tot_steps = int(hp["total_steps"])
    eff_num_envs = int(hp["num_envs"])
    eff_batch_size = int(hp["batch_size"])
    eff_buffer_size = int(hp["buffer_size"])
    eff_snap_every = int(hp["snapshot_every"])
    exp_mid_upd = int(hp["expected_midpoint_critic_updates"])
    exp_tot_upd = int(hp["expected_total_critic_updates"])
    eff_triggers = [int(x) for x in hp["trigger_steps"]]
    eff_win_budget = int(hp["window_sim_step_budget"])
    eff_max_seed_sim = int(hp["max_seed_sim_steps"])
    eff_diag_steps = [int(x) for x in hp["adaptation_diag_steps"]]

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
    manifest_path = out_root / "exp04_manifest.json"
    manifest_sha_path = out_root / "exp04_manifest.sha256"
    config_path = out_root / "exp04_config.json"
    config_sha_path = out_root / "exp04_config.sha256"

    readonly_modes = ("aggregate", "migration_smoke")
    if mode in readonly_modes:
        manifest, manifest_sha = _verify_existing_manifest_readonly(
            out_root,
            expected_smoke=smoke,
            expected_config_sha=config_sha,
            expected_online_cfg_sha=online_cfg_sha,
            expected_hyperparams=hp,
            expected_scene_bindings_digest=scene_digest,
            expected_input_manifest_sha=mapper.manifest_sha256,
            expected_code_sha=None,
            strict_code_match=False,
        )
    elif resume or mode in ("pre_500k", "collect_d1", "post_1m", "eval"):
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"模式 {mode!r}（或 --resume）要求既有且完整的 exp04_manifest.json（须先执行 d0_f0）：{manifest_path}"
            )
        manifest, manifest_sha = _verify_existing_manifest_readonly(
            out_root,
            expected_smoke=smoke,
            expected_config_sha=config_sha,
            expected_online_cfg_sha=online_cfg_sha,
            expected_hyperparams=hp,
            expected_scene_bindings_digest=scene_digest,
            expected_input_manifest_sha=mapper.manifest_sha256,
            expected_code_sha=code_sha,
            strict_code_match=True,
        )
        if drive_root is not None:
            _sync_top_level_manifests_to_drive(out_root, drive_root, eff_run_id)
    else:
        # 新建清单（仅 d0_f0 或 all 无 --resume）
        if manifest_path.exists():
            raise FileExistsError(f"输出目录已存在 exp04_manifest.json（严禁无 --resume 覆盖）：{manifest_path}")
        if out_root.exists():
            existing = [p.name for p in out_root.iterdir() if not (smoke and p.name == "_smoke_scenes")]
            if existing:
                raise FileExistsError(
                    f"输出目录非空且缺少 exp04_manifest.json（已有 {existing[:5]}），请使用全新 output_root：{out_root}"
                )
        if drive_root is not None and drive_root.exists():
            existing_d = [p.name for p in drive_root.iterdir()]
            if existing_d:
                raise FileExistsError(f"Drive 目标目录非空（已有 {existing_d[:5]}），请使用新目录：{drive_root}")
        out_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(config_path, exp04_config)
        if sha256_file(config_path) != config_sha:
            raise RuntimeError("内部错误：exp04_config.json 落盘 SHA256 与规范哈希不一致")
        atomic_write_text(config_sha_path, f"{config_sha}  {config_path.name}\n")

        manifest = {
            "experiment_id": "exp04_sac_p",
            "schema_version": 1,
            "physics_version": ENV_PHYSICS_VERSION,
            "smoke": bool(smoke),
            "safestep_enabled": False,
            "config_sha256": config_sha,
            "online_coevolution_config_sha256": online_cfg_sha,
            "online_coevolution_config_relpath": DEFAULT_ONLINE_COEVO_CONFIG_PATH,
            "git": _git_info(),
            "code_sha256": code_sha,
            "runtime_env_fingerprint": _stable_training_runtime_fingerprint(device),
            "output_root_original": str(out_root),
            "input_bundle": {
                "input_id": mapper.input_id,
                "manifest_sha256": mapper.manifest_sha256,
                "original_root": mapper.original_root.as_posix(),
                "mapped_root": str(mapper.mapped_root),
            },
            "upstream": {
                "sac_pretrain_relpath": REL_SAC_PRETRAIN_CKPT,
                "sac_pretrain_sha256": pretrain_info["ckpt_sha256"],
                "sac_pretrain_summary_relpath": REL_SAC_PRETRAIN_SUMMARY,
                "sac_pretrain_summary_sha256": pretrain_info["summary_sha256"],
                "sac_pretrain_steps": pretrain_info["pretrain_steps"],
                "val_suite_relpath": REL_VAL_SUITE,
                "val_suite_sha256": sha256_file(val_suite_p),
            },
            "hyperparams": hp,
            "scene_bindings": scene_digest,
            "drive_download_exclude_globs": list(DRIVE_DOWNLOAD_EXCLUDE_GLOBS),
            "created_by_run_id": eff_run_id,
        }
        atomic_write_json(manifest_path, manifest)
        manifest_sha = sha256_file(manifest_path)
        atomic_write_text(manifest_sha_path, f"{manifest_sha}  {manifest_path.name}\n")
        if drive_root is not None:
            _sync_top_level_manifests_to_drive(out_root, drive_root, eff_run_id)

    trusted_out_roots = list(
        dict.fromkeys(
            [
                str(manifest.get("output_root_original") or ""),
                str(out_root),
                str(project_path(".").resolve()),
            ]
        )
    )

    # === 阶段 0：共享 D0（24k）与 F0（coevo_cfm, 35 epochs）===
    d0_dir = out_root / "d0_f0"
    d0_done_p = d0_dir / "d0_f0_done.json"
    if mode in ("d0_f0", "all"):
        if resume and d0_done_p.is_file():
            d0_f0_info = _verify_d0_f0_done_readonly(
                out_root,
                expected_manifest_sha=manifest_sha,
                expected_config_sha=config_sha,
                expected_pretrain_sha=pretrain_info["ckpt_sha256"],
                expected_d0_legs=int(d0_f0_cfg["d0_num_legs"]),
                expected_f0_epochs=int(d0_f0_cfg["f0_epochs"]),
                smoke=smoke,
            )
            print("[Exp04:D0/F0] Resume verified shared SAC D0 & F0", flush=True)
        else:
            if d0_dir.exists() and any(d0_dir.iterdir()):
                raise FileExistsError(
                    f"检测到未完成的 d0_f0 目录，严禁原地覆盖：{d0_dir}（请核实或使用全新 output_root）"
                )
            d0_dir.mkdir(parents=True, exist_ok=True)
            d0_p = d0_dir / "d0_sac_24k.npz"
            f0_p = d0_dir / "f0_sac_cfm.pt"
            t_d0 = time.perf_counter()
            collect_leg_dataset(
                sac_pretrain_p,
                d0_p,
                num_legs=int(d0_f0_cfg["d0_num_legs"]),
                num_workers=int(d0_f0_cfg["collect_workers"]),
                seed_start=int(d0_f0_cfg["d0_seed_start"]),
                include_perturbed=False,
            )
            d0_wall = float(time.perf_counter() - t_d0)
            d0_audit = audit_d0_episode_ids(
                d0_p,
                expected_seed_start=int(d0_f0_cfg["d0_seed_start"]),
                expected_num_legs=int(d0_f0_cfg["d0_num_legs"]),
                scene_bindings=scene_bindings,
                smoke=smoke,
            )
            t_f0 = time.perf_counter()
            # 显式调用 train_capability_model 并固定 epochs=35（避免 CLI 默认值 60）
            f0_metrics = train_capability_model(
                "coevo_cfm",
                [d0_p],
                f0_p,
                device=device,
                epochs=int(d0_f0_cfg["f0_epochs"]),
                batch_size=int(d0_f0_cfg["f0_batch_size"]),
                lr=float(d0_f0_cfg["f0_lr"]),
                seed=int(d0_f0_cfg["f0_seed"]),
                init_from=None,
                round_idx=0,
            )
            f0_wall = float(time.perf_counter() - t_f0)
            f0_obj = torch.load(f0_p, map_location="cpu", weights_only=False)
            done_payload = {
                "stage": "d0_f0",
                "run_id": eff_run_id,
                "manifest_sha256": manifest_sha,
                "config_sha256": config_sha,
                "source_pretrain_relpath": REL_SAC_PRETRAIN_CKPT,
                "source_pretrain_sha256": pretrain_info["ckpt_sha256"],
                "d0_num_legs": int(d0_f0_cfg["d0_num_legs"]),
                "d0_seed_start": int(d0_f0_cfg["d0_seed_start"]),
                "d0_include_perturbed": False,
                "d0_dataset_sha256": sha256_file(d0_p),
                "d0_audit": d0_audit,
                "d0_collect_wall_seconds": d0_wall,
                "f0_model_type": "coevo_cfm",
                "f0_epochs": int(d0_f0_cfg["f0_epochs"]),
                "f0_batch_size": int(d0_f0_cfg["f0_batch_size"]),
                "f0_lr": float(d0_f0_cfg["f0_lr"]),
                "f0_seed": int(d0_f0_cfg["f0_seed"]),
                "f0_ckpt_sha256": sha256_file(f0_p),
                "f0_splits_sha256": sha256_file(f0_p.with_suffix(".splits.json")),
                "f0_metrics_sha256": sha256_file(f0_p.with_suffix(".metrics.json")),
                "f0_norm_stats": copy.deepcopy(f0_obj["norm_stats"]),
                "f0_offline_metrics": f0_metrics,
                "f0_train_wall_seconds": f0_wall,
            }
            atomic_write_json(d0_done_p, done_payload)
            if drive_root is not None:
                sync_batch_to_drive_atomic(
                    d0_dir,
                    drive_root / "d0_f0",
                    batch_meta={
                        "experiment": "exp04_sac_p",
                        "run_id": eff_run_id,
                        "stage": "d0_f0",
                        "d0_dataset_sha256": done_payload["d0_dataset_sha256"],
                        "f0_ckpt_sha256": done_payload["f0_ckpt_sha256"],
                    },
                )
            d0_f0_info = _verify_d0_f0_done_readonly(
                out_root,
                expected_manifest_sha=manifest_sha,
                expected_config_sha=config_sha,
                expected_pretrain_sha=pretrain_info["ckpt_sha256"],
                expected_d0_legs=int(d0_f0_cfg["d0_num_legs"]),
                expected_f0_epochs=int(d0_f0_cfg["f0_epochs"]),
                smoke=smoke,
            )
    else:
        d0_f0_info = _verify_d0_f0_done_readonly(
            out_root,
            expected_manifest_sha=manifest_sha,
            expected_config_sha=config_sha,
            expected_pretrain_sha=pretrain_info["ckpt_sha256"],
            expected_d0_legs=int(d0_f0_cfg["d0_num_legs"]),
            expected_f0_epochs=int(d0_f0_cfg["f0_epochs"]),
            smoke=smoke,
        )

    f0_p = d0_f0_info["f0_path"]
    f0_sha = d0_f0_info["f0_sha256"]
    d0_p = d0_f0_info["d0_path"]

    if mode == "d0_f0":
        res = {
            "experiment_id": "exp04_sac_p",
            "mode": "d0_f0",
            "run_id": eff_run_id,
            "manifest_sha256": manifest_sha,
            "config_sha256": config_sha,
            "d0_f0": d0_f0_info["done_marker"],
            "total_wall_seconds": float(time.perf_counter() - t_all),
        }
        return _write_stage_report(out_root, drive_root, eff_run_id, mode, res, summary_md=None)

    # === 阶段 1：每种子前半程 0 → 500k（冻结 SAC F0，普通均匀回放，保存完整 500k 分叉态）===
    s500_by_seed: dict[int, dict[str, Any]] = {}
    for s in seed_seq:
        s500_root = out_root / "train" / "sac_500k"
        s500_dir = out_root / _sac_500k_relpath(s)
        done_p = s500_dir / "sac_500k_done.json"

        if mode in ("pre_500k", "all"):
            if resume and done_p.is_file():
                s500_info = _verify_sac_500k_run_portable(
                    out_root,
                    s,
                    expected_manifest_sha=manifest_sha,
                    expected_config_sha=config_sha,
                    expected_pretrain_sha=pretrain_info["ckpt_sha256"],
                    expected_f0_sha=f0_sha,
                    expected_midpoint_steps=eff_mid_steps,
                    expected_midpoint_updates=exp_mid_upd,
                    expected_num_envs=eff_num_envs,
                    expected_batch_size=eff_batch_size,
                    expected_buffer_size=eff_buffer_size,
                    trusted_out_roots=trusted_out_roots,
                    require_done_marker=True,
                )
                print(f"[Exp04:Pre500k] Resume verified complete seed={s}", flush=True)
            else:
                if s500_dir.exists():
                    raise FileExistsError(
                        f"检测到未完成的 sac_500k 目录，严禁原地覆盖：{s500_dir}（按 §9.4 请用新目录从 0 步重跑并保留现场）"
                    )
                cfg_500k = build_sac_p_train_config(
                    stage_label=f"sac_500k_s{s}",
                    seed=s,
                    f0_ckpt=f0_p,
                    val_suite_path=val_suite_p,
                    output_root=s500_root,
                    total_timesteps=eff_mid_steps,
                    hp=hp,
                    algo_cfg=algo_cfg,
                    device=device,
                    env_seed_override=s,
                    smoke=smoke,
                )
                prev_drive_snap: list[Path | None] = [None]

                def _on_snap_500k(snap_mf: dict[str, Any], _s: int = s) -> None:
                    if drive_root is None:
                        return
                    snap_src = Path(snap_mf["snapshot_dir"])
                    # 统一落 snapshots/seed_{s}/step_*（前后半程 step 互不相交），与下载排除规则严格一致
                    snap_dst = drive_root / "snapshots" / f"seed_{_s}" / snap_src.name
                    sync_batch_to_drive_atomic(
                        snap_src,
                        snap_dst,
                        batch_meta={
                            "experiment": "exp04_sac_p",
                            "stage": "pre_500k",
                            "run_id": eff_run_id,
                            "seed": int(_s),
                            "step": int(snap_mf["step"]),
                            "update_count": int(snap_mf["update_count"]),
                            "pending_updates": int(snap_mf.get("pending_updates", 0)),
                            "exact_midrun_resume_supported": False,
                        },
                        previous_batch_dir=prev_drive_snap[0],
                        prune_previous_after_verify=False,
                    )
                    prev_drive_snap[0] = snap_dst

                t_500 = time.perf_counter()
                run_trainer(
                    cfg_500k,
                    "closed",
                    s,
                    run_id=f"sac_500k_s{s}",
                    device=device,
                    pretrained=sac_pretrain_p,
                    save_resume_state=True,
                    diagnostic_snapshot_every=eff_snap_every,
                    snapshot_callback=_on_snap_500k,
                    diagnostic_eval_steps=eff_diag_steps,
                )
                wall_500 = float(time.perf_counter() - t_500)
                s500_info = _verify_sac_500k_run_portable(
                    out_root,
                    s,
                    expected_manifest_sha=manifest_sha,
                    expected_config_sha=config_sha,
                    expected_pretrain_sha=pretrain_info["ckpt_sha256"],
                    expected_f0_sha=f0_sha,
                    expected_midpoint_steps=eff_mid_steps,
                    expected_midpoint_updates=exp_mid_upd,
                    expected_num_envs=eff_num_envs,
                    expected_batch_size=eff_batch_size,
                    expected_buffer_size=eff_buffer_size,
                    trusted_out_roots=trusted_out_roots,
                    require_done_marker=False,
                )
                done_payload = {
                    "stage": "pre_500k",
                    "seed": int(s),
                    "run_id": eff_run_id,
                    "manifest_sha256": manifest_sha,
                    "config_sha256": config_sha,
                    "source_pretrain_sha256": pretrain_info["ckpt_sha256"],
                    "decision_model_relpath": "d0_f0/f0_sac_cfm.pt",
                    "decision_model_sha256": f0_sha,
                    "latest_ckpt_sha256": s500_info["latest_ckpt_sha256"],
                    "best_ckpt_sha256": s500_info["best_ckpt_sha256"],
                    "resume_trainer_state_sha256": s500_info["trainer_state_sha256"],
                    "resume_buffer_sha256": s500_info["buffer_npz_sha256"],
                    "actual_new_env_steps": s500_info["actual_new_env_steps"],
                    "actual_critic_updates": s500_info["actual_critic_updates"],
                    "actual_actor_updates": s500_info["actual_actor_updates"],
                    "buffer_size": s500_info["buffer_size"],
                    "worker_seeds": s500_info["worker_seeds"],
                    "output_root_original": str(out_root),
                    "wall_seconds": wall_500,
                }
                atomic_write_json(done_p, done_payload)
                s500_info["wall_seconds"] = wall_500
                if drive_root is not None:
                    sync_batch_to_drive_atomic(
                        s500_dir,
                        drive_root / _sac_500k_relpath(s),
                        batch_meta={
                            "experiment": "exp04_sac_p",
                            "stage": "pre_500k",
                            "run_id": eff_run_id,
                            "seed": int(s),
                            "latest_ckpt_sha256": s500_info["latest_ckpt_sha256"],
                            "resume_buffer_sha256": s500_info["buffer_npz_sha256"],
                        },
                        exclude_dirs=("snapshots",),
                    )
        else:
            s500_info = _verify_sac_500k_run_portable(
                out_root,
                s,
                expected_manifest_sha=manifest_sha,
                expected_config_sha=config_sha,
                expected_pretrain_sha=pretrain_info["ckpt_sha256"],
                expected_f0_sha=f0_sha,
                expected_midpoint_steps=eff_mid_steps,
                expected_midpoint_updates=exp_mid_upd,
                expected_num_envs=eff_num_envs,
                expected_batch_size=eff_batch_size,
                expected_buffer_size=eff_buffer_size,
                trusted_out_roots=trusted_out_roots,
                require_done_marker=True,
            )
        s500_by_seed[s] = s500_info

    if mode == "pre_500k":
        res = {
            "experiment_id": "exp04_sac_p",
            "mode": "pre_500k",
            "run_id": eff_run_id,
            "manifest_sha256": manifest_sha,
            "config_sha256": config_sha,
            "seeds": seed_seq,
            "pre_500k": {
                str(s): {
                    "latest_ckpt_sha256": s500_by_seed[s]["latest_ckpt_sha256"],
                    "trainer_state_sha256": s500_by_seed[s]["trainer_state_sha256"],
                    "buffer_npz_sha256": s500_by_seed[s]["buffer_npz_sha256"],
                    "actual_critic_updates": s500_by_seed[s]["actual_critic_updates"],
                    "actual_actor_updates": s500_by_seed[s]["actual_actor_updates"],
                    "wall_seconds": s500_by_seed[s]["wall_seconds"],
                    "adaptation_diagnostics": s500_by_seed[s]["adaptation_diagnostics"],
                }
                for s in seed_seq
            },
            "total_wall_seconds": float(time.perf_counter() - t_all),
        }
        return _write_stage_report(out_root, drive_root, eff_run_id, mode, res, summary_md=None)

    # === 阶段 2：每种子 500k 采集 D1（24k）、4-way 划分与 10% 固定锚点（不训练 F1）===
    d1_by_seed: dict[int, dict[str, Any]] = {}
    prior_d1_eps: set[int] = set()
    # 预扫同目录下其他已完成种子的 D1 回合 ID，防止按单种子分批运行时跨种子重叠
    mid_d1_root = out_root / "midpoint_d1"
    if mid_d1_root.is_dir():
        for other_s in (0, 1, 2):
            if other_s in seed_seq:
                continue
            other_npz = mid_d1_root / f"seed_{other_s}" / f"d1_sac_s{other_s}_24k.npz"
            if other_npz.is_file():
                with np.load(other_npz) as od1:
                    if "episode_id" in od1:
                        prior_d1_eps.update(int(x) for x in np.unique(od1["episode_id"]).tolist())

    for s in seed_seq:
        d1_dir = out_root / "midpoint_d1" / f"seed_{s}"
        d1_p = d1_dir / f"d1_sac_s{s}_24k.npz"
        sp_p = d1_dir / f"d1_sac_s{s}.splits.json"
        done_p = d1_dir / f"d1_s{s}_done.json"

        if mode in ("collect_d1", "all"):
            if resume and done_p.is_file():
                d1_info = _verify_sac_d1_done_readonly(
                    out_root,
                    s,
                    expected_manifest_sha=manifest_sha,
                    expected_config_sha=config_sha,
                    expected_s500_ckpt_sha=s500_by_seed[s]["latest_ckpt_sha256"],
                    expected_d1_legs=int(d1_cfg["d1_num_legs"]),
                    online_cfg=online_cfg,
                )
                print(f"[Exp04:D1] Resume verified seed={s}", flush=True)
            else:
                if d1_dir.exists() and any(d1_dir.iterdir()):
                    raise FileExistsError(f"检测到未完成的 midpoint_d1/seed_{s} 目录，严禁覆盖：{d1_dir}")
                d1_dir.mkdir(parents=True, exist_ok=True)
                seed_start_s = int(d1_cfg["d1_seed_base"]) + int(s) * int(d1_cfg["d1_seed_stride_per_seed"])
                t_d1 = time.perf_counter()
                collect_leg_dataset(
                    s500_by_seed[s]["latest_ckpt_path"],
                    d1_p,
                    num_legs=int(d1_cfg["d1_num_legs"]),
                    num_workers=int(d1_cfg["collect_workers"]),
                    seed_start=seed_start_s,
                    include_perturbed=False,
                )
                d1_wall = float(time.perf_counter() - t_d1)
                # 1) 强校验本机已核验 400 个 confirm_v3 实际 case seed 零重叠
                confirm_seeds = _extract_verified_confirm_case_seeds(scene_bindings, smoke=smoke)
                # 2) 复用 audit_d1_episode_ids 核验 D0 / 他种子 D1 / 注册集 / confirm_v3（传入本机 scene_bindings）
                d1_audit = audit_d1_episode_ids(
                    d1_p,
                    seed=s,
                    expected_seed_start=seed_start_s,
                    expected_num_legs=int(d1_cfg["d1_num_legs"]),
                    seed_upper_exclusive=seed_start_s + int(d1_cfg["d1_seed_stride_per_seed"]),
                    d0_dataset_path=d0_p,
                    phase3b_scene_manifest=scene_bindings,
                    prior_d1_episode_ids=prior_d1_eps,
                )
                with np.load(d1_p) as cur_d1:
                    cur_eps = {int(x) for x in np.unique(cur_d1["episode_id"]).tolist()}
                ov_conf = cur_eps & confirm_seeds
                if ov_conf:
                    raise RuntimeError(f"SAC D1 seed={s} 与 confirm_v3 实际 case seed 重叠：{sorted(ov_conf)[:5]}")
                d1_audit["verified_confirm_actual_seed_count"] = len(confirm_seeds)

                # 3) 单数据集 4-way 整回合划分（8% / 8% / 10% / 其余 train，seed=s，沿用 D0 归一化统计，不训练 F1）
                tr_sp, vs_sp, vc_sp, ve_sp, _ = _load_and_prepare_splits(
                    [d1_p],
                    norm_stats=d0_f0_info["norm_stats"],
                    val_select_ratio=0.08,
                    val_calib_ratio=0.08,
                    val_eval_ratio=0.10,
                    seed=int(s),
                    anchor_train_only=False,
                )
                splits_payload = {
                    "anchor_train_only": False,
                    "split_seed": int(s),
                    "train_episode_ids": sorted(set(int(x) for x in tr_sp["episode_id"].tolist())),
                    "val_select_episode_ids": sorted(set(int(x) for x in vs_sp["episode_id"].tolist())),
                    "val_calib_episode_ids": sorted(set(int(x) for x in vc_sp["episode_id"].tolist())),
                    "val_eval_episode_ids": sorted(set(int(x) for x in ve_sp["episode_id"].tolist())),
                }
                atomic_write_json(sp_p, splits_payload)

                sc = online_cfg["shared_online_capability"]
                anc = build_d1_anchor_split(
                    d1_p,
                    sp_p,
                    seed=s,
                    anchor_episode_fraction=float(sc["anchor_episode_fraction"]),
                    anchor_split_seed_base=int(sc["anchor_split_seed_base"]),
                )

                def _part_stat(part: dict[str, np.ndarray]) -> dict[str, Any]:
                    return {
                        "episode_count": int(len(np.unique(part["episode_id"]))),
                        "row_count": int(len(part["ego"])),
                        "collision_rate": float(np.mean(part["y_coll"])) if len(part["y_coll"]) else None,
                    }

                done_payload = {
                    "stage": "collect_d1",
                    "seed": int(s),
                    "run_id": eff_run_id,
                    "manifest_sha256": manifest_sha,
                    "config_sha256": config_sha,
                    "source_500k_ckpt_relpath": s500_by_seed[s]["latest_ckpt_relpath"],
                    "source_500k_ckpt_sha256": s500_by_seed[s]["latest_ckpt_sha256"],
                    "train_f1": False,
                    "num_legs": int(d1_cfg["d1_num_legs"]),
                    "seed_start": int(seed_start_s),
                    "d1_dataset_sha256": sha256_file(d1_p),
                    "d1_splits_sha256": sha256_file(sp_p),
                    "d1_audit": d1_audit,
                    "partitions": {
                        "train": _part_stat(tr_sp),
                        "val_select": _part_stat(vs_sp),
                        "val_calib": _part_stat(vc_sp),
                        "val_eval": _part_stat(ve_sp),
                        "anchor_from_train": {
                            "episode_count": int(anc["meta"]["anchor_episode_count"]),
                            "row_count": int(anc["meta"]["anchor_row_count"]),
                            "collision_rate": float(np.mean(anc["anchor_data"]["y_coll"])),
                        },
                        "mix_train_excl_anchor": {
                            "episode_count": int(anc["meta"]["mix_train_episode_count"]),
                            "row_count": int(anc["meta"]["mix_train_row_count"]),
                            "collision_rate": float(np.mean(anc["mix_train_data"]["y_coll"])),
                        },
                    },
                    "anchor_episode_ids_sha256": str(anc["meta"]["anchor_episode_ids_sha256"]),
                    "anchor_meta": {k: v for k, v in anc["meta"].items() if k != "anchor_episode_ids"},
                    "wall_seconds": d1_wall,
                }
                atomic_write_json(done_p, done_payload)
                if drive_root is not None:
                    sync_batch_to_drive_atomic(
                        d1_dir,
                        drive_root / "midpoint_d1" / f"seed_{s}",
                        batch_meta={
                            "experiment": "exp04_sac_p",
                            "stage": "collect_d1",
                            "run_id": eff_run_id,
                            "seed": int(s),
                            "d1_dataset_sha256": done_payload["d1_dataset_sha256"],
                            "anchor_episode_ids_sha256": done_payload["anchor_episode_ids_sha256"],
                        },
                    )
                d1_info = _verify_sac_d1_done_readonly(
                    out_root,
                    s,
                    expected_manifest_sha=manifest_sha,
                    expected_config_sha=config_sha,
                    expected_s500_ckpt_sha=s500_by_seed[s]["latest_ckpt_sha256"],
                    expected_d1_legs=int(d1_cfg["d1_num_legs"]),
                    online_cfg=online_cfg,
                )
        else:
            d1_info = _verify_sac_d1_done_readonly(
                out_root,
                s,
                expected_manifest_sha=manifest_sha,
                expected_config_sha=config_sha,
                expected_s500_ckpt_sha=s500_by_seed[s]["latest_ckpt_sha256"],
                expected_d1_legs=int(d1_cfg["d1_num_legs"]),
                online_cfg=online_cfg,
            )

        with np.load(d1_info["d1_npz_path"]) as loaded_d1:
            prior_d1_eps.update(int(x) for x in np.unique(loaded_d1["episode_id"]).tolist())
        d1_by_seed[s] = d1_info

    if mode == "collect_d1":
        res = {
            "experiment_id": "exp04_sac_p",
            "mode": "collect_d1",
            "run_id": eff_run_id,
            "manifest_sha256": manifest_sha,
            "config_sha256": config_sha,
            "seeds": seed_seq,
            "midpoint_d1": {str(s): d1_by_seed[s]["done_marker"] for s in seed_seq},
            "total_wall_seconds": float(time.perf_counter() - t_all),
        }
        return _write_stage_report(out_root, drive_root, eff_run_id, mode, res, summary_md=None)

    if mode == "migration_smoke":
        per_seed_smoke = {}
        for s in seed_seq:
            per_seed_smoke[str(s)] = run_sac_migration_smoke(
                out_root=out_root,
                seed=s,
                d0_f0_info=d0_f0_info,
                s500_info=s500_by_seed[s],
                d1_info=d1_by_seed[s],
                val_suite_path=val_suite_p,
                online_cfg=online_cfg,
                online_cfg_sha256=online_cfg_sha,
                output_dir=out_root / "migration_smoke" / eff_run_id,
                device=device,
            )
        return {
            "mode": "migration_smoke",
            "experiment_id": "exp04_sac_p",
            "run_id": eff_run_id,
            "config_sha256": config_sha,
            "online_coevolution_config_sha256": online_cfg_sha,
            "seeds": seed_seq,
            "per_seed": per_seed_smoke,
        }

    # === 阶段 3：后半程 500k → 1M（恢复完整 SAC 500k 态 + env_seed_override=s+5000 + ErrorReplayHook）===
    branch_ledgers: dict[int, dict[str, Any]] = {}
    arm_sac_p_evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    seed_ledgers: dict[str, Any] = {}

    for s in seed_seq:
        branch_root = out_root / "train" / "branch_sac_p_1m"
        branch_dir = out_root / _branch_sac_p_relpath(s)
        marker_p = branch_dir / "branch_sac_p_done.json"
        s500 = s500_by_seed[s]
        d1_info = d1_by_seed[s]
        branch_env_seed = int(s + POST_BRANCH_ENV_SEED_OFFSET)

        if mode in ("post_1m", "all"):
            if resume and marker_p.is_file():
                ledger = _verify_branch_sac_p_run_portable(
                    out_root,
                    s,
                    expected_manifest_sha=manifest_sha,
                    expected_config_sha=config_sha,
                    expected_online_cfg_sha=online_cfg_sha,
                    expected_total_steps=eff_tot_steps,
                    expected_total_updates=exp_tot_upd,
                    expected_f0_sha=f0_sha,
                    expected_env_base_seed=branch_env_seed,
                    expected_num_envs=eff_num_envs,
                    expected_batch_size=eff_batch_size,
                    expected_resume_dir_relpath=s500["dir_relpath"],
                    expected_resumed_from_step=eff_mid_steps,
                    expected_resume_ckpt_sha256=s500["latest_ckpt_sha256"],
                    expected_resume_buffer_sha256=s500["buffer_npz_sha256"],
                    expected_d1_sha256=d1_info["d1_npz_sha256"],
                    expected_splits_sha256=d1_info["splits_json_sha256"],
                    expected_anchor_ids_sha256=d1_info["anchor_episode_ids_sha256"],
                    expected_max_seed_sim_steps=eff_max_seed_sim,
                    trusted_out_roots=trusted_out_roots,
                    require_done_marker=True,
                )
                print(f"[Exp04:Post1M] Resume verified complete seed={s}", flush=True)
            else:
                if branch_dir.exists():
                    raise FileExistsError(
                        f"检测到未完成的 branch_sac_p_1m 目录，严禁原地覆盖：{branch_dir}（按 §9.4 请用新目录从核验过的 500k 重跑）"
                    )
                cfg_1m = build_sac_p_train_config(
                    stage_label=f"branch_sac_p_1m_s{s}",
                    seed=s,
                    f0_ckpt=f0_p,
                    val_suite_path=val_suite_p,
                    output_root=branch_root,
                    total_timesteps=eff_tot_steps,
                    hp=hp,
                    algo_cfg=algo_cfg,
                    device=device,
                    env_seed_override=branch_env_seed,
                    smoke=smoke,
                )

                # 为 500k 断点构造受限路径映射器（支持同机及跨机只读恢复）
                orig_out_root = str(manifest.get("output_root_original") or out_root)
                s500_rel = s500["dir_relpath"]
                s500_files = [
                    f"{s500_rel}/models/latest.pt",
                    f"{s500_rel}/resume_state/trainer_state.pt",
                    f"{s500_rel}/resume_state/replay_buffer.npz",
                    f"{s500_rel}/config.json",
                    f"{s500_rel}/training_summary.json",
                    f"{s500_rel}/sac_500k_done.json",
                ]
                s500_mapper = RestrictedPathMapper(
                    original_root=orig_out_root,
                    mapped_root=out_root,
                    allowed_relpaths=s500_files,
                    file_hashes={rel_f: sha256_file(out_root / rel_f) for rel_f in s500_files},
                    input_id=f"exp04_sac_500k_s{s}",
                    manifest_sha256=manifest_sha,
                )

                hook = ErrorReplayHook(
                    seed=s,
                    f0_path=f0_p,
                    d1_npz_path=d1_info["d1_npz_path"],
                    splits_json_path=d1_info["splits_json_path"],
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

                prev_drive_snap_1m: list[Path | None] = [None]

                def _on_snap_1m(snap_mf: dict[str, Any], _s: int = s) -> None:
                    if drive_root is None:
                        return
                    snap_src = Path(snap_mf["snapshot_dir"])
                    snap_dst = drive_root / "snapshots" / f"seed_{_s}" / snap_src.name
                    sync_batch_to_drive_atomic(
                        snap_src,
                        snap_dst,
                        batch_meta={
                            "experiment": "exp04_sac_p",
                            "stage": "post_1m",
                            "run_id": eff_run_id,
                            "seed": int(_s),
                            "step": int(snap_mf["step"]),
                            "update_count": int(snap_mf["update_count"]),
                            "pending_updates": int(snap_mf.get("pending_updates", 0)),
                            "exact_midrun_resume_supported": False,
                        },
                        previous_batch_dir=prev_drive_snap_1m[0],
                        prune_previous_after_verify=False,
                    )
                    prev_drive_snap_1m[0] = snap_dst

                t_1m = time.perf_counter()
                run_trainer(
                    cfg_1m,
                    "closed",
                    s,
                    run_id=f"branch_sac_p_1m_s{s}",
                    device=device,
                    save_resume_state=False,
                    resume_from=s500["dir_path"],
                    resume_path_mapper=s500_mapper.to_dict(),
                    diagnostic_snapshot_every=eff_snap_every,
                    snapshot_callback=_on_snap_1m,
                    coevolution_hook=hook,
                )
                tr_wall = float(time.perf_counter() - t_1m)

                ledger = _verify_branch_sac_p_run_portable(
                    out_root,
                    s,
                    expected_manifest_sha=manifest_sha,
                    expected_config_sha=config_sha,
                    expected_online_cfg_sha=online_cfg_sha,
                    expected_total_steps=eff_tot_steps,
                    expected_total_updates=exp_tot_upd,
                    expected_f0_sha=f0_sha,
                    expected_env_base_seed=branch_env_seed,
                    expected_num_envs=eff_num_envs,
                    expected_batch_size=eff_batch_size,
                    expected_resume_dir_relpath=s500["dir_relpath"],
                    expected_resumed_from_step=eff_mid_steps,
                    expected_resume_ckpt_sha256=s500["latest_ckpt_sha256"],
                    expected_resume_buffer_sha256=s500["buffer_npz_sha256"],
                    expected_d1_sha256=d1_info["d1_npz_sha256"],
                    expected_splits_sha256=d1_info["splits_json_sha256"],
                    expected_anchor_ids_sha256=d1_info["anchor_episode_ids_sha256"],
                    expected_max_seed_sim_steps=eff_max_seed_sim,
                    trusted_out_roots=trusted_out_roots,
                    require_done_marker=False,
                )
                coev_s = ledger["coevolution"]
                done_payload = {
                    "stage": "post_1m",
                    "seed": int(s),
                    "run_id": eff_run_id,
                    "manifest_sha256": manifest_sha,
                    "config_sha256": config_sha,
                    "online_coevolution_config_sha256": online_cfg_sha,
                    "latest_ckpt_sha256": ledger["latest_ckpt_sha256"],
                    "best_ckpt_sha256": ledger["best_ckpt_sha256"],
                    "decision_model_relpath": "d0_f0/f0_sac_cfm.pt",
                    "decision_model_sha256": f0_sha,
                    "d1_npz_relpath": d1_info["d1_npz_relpath"],
                    "d1_npz_sha256": d1_info["d1_npz_sha256"],
                    "d1_splits_relpath": d1_info["splits_json_relpath"],
                    "d1_splits_sha256": d1_info["splits_json_sha256"],
                    "anchor_episode_ids_sha256": d1_info["anchor_episode_ids_sha256"],
                    "last_published_version_id": int((coev_s.get("last_published_version") or {}).get("version_id", 0)),
                    "last_published_version_sha256": (coev_s.get("last_published_version") or {}).get("version_sha256"),
                    "last_applied_version_id": int((coev_s.get("last_applied_version") or {}).get("version_id", 0)),
                    "last_applied_version_sha256": (coev_s.get("last_applied_version") or {}).get("version_sha256"),
                    "last_active_version_id": ledger["last_active_version_id"],
                    "last_active_version_relpath": ledger["last_active_version_relpath"],
                    "last_active_version_sha256": ledger["last_active_version_sha256"],
                    "actual_new_env_steps": ledger["actual_new_env_steps"],
                    "actual_critic_updates": ledger["actual_critic_updates"],
                    "actual_actor_updates": ledger["actual_actor_updates"],
                    "worker_seeds": ledger["worker_seeds"],
                    "resume_source_portable": ledger["resume_source_portable"],
                    "sim_steps": coev_s["sim_steps"],
                    "error_replay_diagnostics": coev_s["error_replay_diagnostics"],
                    "priority_sampling": coev_s["td3_priority_sampling"],
                    "activation_diagnostics": coev_s["activation_diagnostics"],
                    "storage_overhead_bytes": coev_s["storage_overhead_bytes"],
                    "wall_seconds": tr_wall,
                }
                atomic_write_json(marker_p, done_payload)
                ledger["train_wall_seconds"] = tr_wall
                if drive_root is not None:
                    sync_batch_to_drive_atomic(
                        branch_dir,
                        drive_root / _branch_sac_p_relpath(s),
                        batch_meta={
                            "experiment": "exp04_sac_p",
                            "stage": "post_1m",
                            "run_id": eff_run_id,
                            "seed": int(s),
                            "latest_ckpt_sha256": ledger["latest_ckpt_sha256"],
                            "last_active_version_id": ledger["last_active_version_id"],
                            "last_active_version_sha256": ledger["last_active_version_sha256"],
                        },
                        exclude_dirs=("snapshots",),
                    )
        else:
            ledger = _verify_branch_sac_p_run_portable(
                out_root,
                s,
                expected_manifest_sha=manifest_sha,
                expected_config_sha=config_sha,
                expected_online_cfg_sha=online_cfg_sha,
                expected_total_steps=eff_tot_steps,
                expected_total_updates=exp_tot_upd,
                expected_f0_sha=f0_sha,
                expected_env_base_seed=branch_env_seed,
                expected_num_envs=eff_num_envs,
                expected_batch_size=eff_batch_size,
                expected_resume_dir_relpath=s500["dir_relpath"],
                expected_resumed_from_step=eff_mid_steps,
                expected_resume_ckpt_sha256=s500["latest_ckpt_sha256"],
                expected_resume_buffer_sha256=s500["buffer_npz_sha256"],
                expected_d1_sha256=d1_info["d1_npz_sha256"],
                expected_splits_sha256=d1_info["splits_json_sha256"],
                expected_anchor_ids_sha256=d1_info["anchor_episode_ids_sha256"],
                expected_max_seed_sim_steps=eff_max_seed_sim,
                trusted_out_roots=trusted_out_roots,
                require_done_marker=True,
            )

        branch_ledgers[s] = ledger
        seed_ledgers[str(s)] = {
            "pre_500k": {
                "latest_ckpt_sha256": s500["latest_ckpt_sha256"],
                "buffer_npz_sha256": s500["buffer_npz_sha256"],
                "wall_seconds": s500["wall_seconds"],
                "adaptation_diagnostics": s500["adaptation_diagnostics"],
            },
            "midpoint_d1": {
                "d1_npz_sha256": d1_info["d1_npz_sha256"],
                "splits_json_sha256": d1_info["splits_json_sha256"],
                "anchor_episode_ids_sha256": d1_info["anchor_episode_ids_sha256"],
                "wall_seconds": d1_info["done_marker"].get("wall_seconds"),
            },
            "branch_sac_p_1m": {k: v for k, v in ledger.items() if k != "coevolution"},
            "coevolution_summary": ledger["coevolution"],
        }

    # === 阶段 4：部署评估 Arm SAC_P（eval / all 运行；aggregate 严格只读加载）===
    if mode in ("eval", "all", "aggregate"):
        for s in seed_seq:
            bl = branch_ledgers[s]
            eval_dir_sp = out_root / "eval" / "arm_SAC_P" / f"seed_{s}"
            if mode == "aggregate":
                recs_sp, meta_sp = load_verified_arm_eval_readonly(
                    arm_name="SAC_P",
                    seed=s,
                    eval_dir=eval_dir_sp,
                    expected_manifest_sha=manifest_sha,
                    expected_controller_sha=bl["latest_ckpt_sha256"],
                    expected_capability_sha=f0_sha,
                    scene_bindings=scene_bindings,
                )
            else:
                dec_sp = make_coevo_decision_config(
                    "coevo_cfm",
                    f0_p,
                    device=device,
                    replan_mode="closed_loop",
                    enable_midleg_replan=False,
                    enable_online_calibration=False,
                    enable_nearfield_stress=False,
                    seed=0,
                )
                dec_sp["online_residual_path"] = str(Path(bl["last_active_version_path"]).resolve())
                dec_sp["record_regret"] = False
                drive_ev = (drive_root / "eval" / "arm_SAC_P" / f"seed_{s}") if drive_root is not None else None
                recs_sp, meta_sp = evaluate_arm_seed(
                    arm_name="SAC_P",
                    seed=s,
                    controller_ckpt=Path(bl["latest_ckpt"]),
                    capability_ckpt=f0_p,
                    scene_bindings=scene_bindings,
                    eval_dir=eval_dir_sp,
                    manifest_sha=manifest_sha,
                    device=device,
                    resume=resume,
                    decision_config_override=dec_sp,
                    drive_eval_sync_dir=drive_ev,
                )
                bind_payload = {
                    "arm": "SAC_P",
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
                atomic_write_json(eval_dir_sp / "arm_sac_p_eval_binding.json", bind_payload)
                if drive_ev is not None:
                    sync_batch_to_drive_atomic(
                        eval_dir_sp,
                        drive_ev,
                        batch_meta={"arm": "SAC_P", "seed": int(s), "status": "complete_with_binding"},
                    )

            bind_verified = _verify_arm_sac_p_eval_binding_readonly(
                eval_dir_sp,
                recs_sp,
                meta_sp,
                seed=s,
                expected_version_id=bl["last_active_version_id"],
                expected_version_relpath=bl["last_active_version_relpath"],
                expected_version_sha256=bl["last_active_version_sha256"],
                expected_online_cfg_sha256=online_cfg_sha,
                expected_anchor_ids_sha256=bl["anchor_episode_ids_sha256"],
            )
            arm_sac_p_evals[s] = recs_sp
            seed_ledgers[str(s)]["arm_SAC_P_eval"] = {
                "wall_seconds": meta_sp.get("wall_seconds"),
                "binding": bind_verified,
            }

    # === 阶段 5：汇总与主对照 SAC-P − P 配对比较 ===
    arms_summary: dict[str, Any] = {}
    paired_comparisons: dict[str, Any] = {}
    same_order_cf_efficiency: dict[str, Any] = {}
    external_bindings: dict[str, Any] = {}
    unseen_miss_diagnostics: dict[str, Any] = {}
    paired_unseen_miss_deltas: dict[str, Any] = {}
    overhead_ledger: dict[str, Any] = {}

    if arm_sac_p_evals:
        arms_summary["SAC_P"] = compute_arm_summary(arm_sac_p_evals, seed_seq, smoke=smoke)
        unseen_miss_diagnostics["SAC_P"] = compute_unseen_miss_diagnostics(arm_sac_p_evals, seed_seq)

        # 分项预算与时间开销账本（§9.2）
        d0_f0_mk = d0_f0_info["done_marker"]
        per_seed_cost: dict[str, Any] = {}
        for s in seed_seq:
            coev = branch_ledgers[s]["coevolution"]
            p_est_arr = (coev.get("storage_overhead_bytes") or {}).get("priority_index_arrays_bytes")
            per_seed_cost[f"seed_{s}"] = {
                "pre_500k_main_steps": int(s500_by_seed[s]["actual_new_env_steps"]),
                "post_1m_main_steps": int(branch_ledgers[s]["actual_new_env_steps"]) - int(s500_by_seed[s]["actual_new_env_steps"]),
                "d1_offline_legs": int(d1_by_seed[s]["done_marker"]["num_legs"]),
                "online_aux_sim_steps": int((coev.get("sim_steps") or {}).get("total_used", 0)),
                "pre_500k_wall_seconds": _finite_float_or_none(s500_by_seed[s].get("wall_seconds")),
                "d1_collect_wall_seconds": _finite_float_or_none(d1_by_seed[s]["done_marker"].get("wall_seconds")),
                "post_1m_wall_seconds": _finite_float_or_none(branch_ledgers[s].get("train_wall_seconds")),
                "eval_wall_seconds": _finite_float_or_none(seed_ledgers[str(s)]["arm_SAC_P_eval"].get("wall_seconds")),
                "storage_overhead_bytes": _collect_sac_p_storage_overhead(
                    Path(branch_ledgers[s]["run_dir"]),
                    out_root,
                    s,
                    priority_index_arrays_estimated_bytes=p_est_arr,
                ),
            }
        overhead_ledger = {
            "pretrain_steps_excluded_from_finetune": int(pretrain_info["pretrain_steps"]),
            "shared_d0_offline_legs": int(d0_f0_mk["d0_num_legs"]),
            "shared_d0_collect_wall_seconds": _finite_float_or_none(d0_f0_mk.get("d0_collect_wall_seconds")),
            "shared_f0_train_wall_seconds": _finite_float_or_none(d0_f0_mk.get("f0_train_wall_seconds")),
            "total_new_main_steps": int(sum(branch_ledgers[s]["actual_new_env_steps"] for s in seed_seq)),
            "total_offline_legs": int(d0_f0_mk["d0_num_legs"]) + int(sum(d1_by_seed[s]["done_marker"]["num_legs"] for s in seed_seq)),
            "total_online_aux_sim_steps": int(sum((branch_ledgers[s]["coevolution"].get("sim_steps") or {}).get("total_used", 0) for s in seed_seq)),
            "per_seed": per_seed_cost,
        }

        if local_exp03_p_root is not None:
            p_evals, p_bind = _load_readonly_exp03_arm_p(
                project_path(local_exp03_p_root),
                seed_seq,
                scene_bindings,
                expected_online_cfg_sha=online_cfg_sha,
                expected_scene_digest=scene_digest,
                smoke=smoke,
            )
            external_bindings["exp03_arm_P"] = p_bind
            arms_summary["P"] = compute_arm_summary(p_evals, seed_seq, smoke=smoke)
            paired_comparisons["SAC_P_minus_P"] = compute_paired_comparison(
                arm_sac_p_evals, p_evals, seed_seq, label_first="SAC_P", label_second="P"
            )
            same_order_cf_efficiency["SAC_P_minus_P"] = compute_same_order_cf_efficiency_deltas(
                arm_sac_p_evals, p_evals, seed_seq, pair_label="SAC_P - P"
            )
            unseen_miss_diagnostics["P"] = compute_unseen_miss_diagnostics(p_evals, seed_seq)
            paired_unseen_miss_deltas["SAC_P_minus_P"] = compute_paired_unseen_miss_deltas(
                unseen_miss_diagnostics["SAC_P"], unseen_miss_diagnostics["P"], seed_seq, pair_label="SAC_P - P"
            )

    report: dict[str, Any] = {
        "experiment_id": "exp04_sac_p",
        "run_id": eff_run_id,
        "mode": mode,
        "manifest_sha256": manifest_sha,
        "config_sha256": config_sha,
        "online_coevolution_config_sha256": online_cfg_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "safestep_enabled": False,
        "seeds": seed_seq,
        "d0_f0_summary": {
            "d0_dataset_sha256": d0_f0_info["d0_sha256"],
            "f0_ckpt_sha256": d0_f0_info["f0_sha256"],
            "f0_epochs": int(d0_f0_info["done_marker"]["f0_epochs"]),
            "f0_offline_metrics": d0_f0_info["done_marker"].get("f0_offline_metrics"),
        },
        "anchor_episode_ids_sha256_by_seed": {str(s): d1_by_seed[s]["anchor_episode_ids_sha256"] for s in seed_seq},
        "external_bindings": external_bindings,
        "seed_ledgers": seed_ledgers,
        "arms_summary": arms_summary,
        "paired_comparisons": paired_comparisons,
        "same_order_cf_efficiency": same_order_cf_efficiency,
        "unseen_miss_diagnostics": unseen_miss_diagnostics,
        "paired_unseen_miss_deltas": paired_unseen_miss_deltas,
        "overhead_ledger": overhead_ledger,
        "drive_download_exclude_globs": list(DRIVE_DOWNLOAD_EXCLUDE_GLOBS),
        "scope_and_limitation": (
            "本比较限于相同 1M 主步预算下 SAC-P 与 TD3-P 两套完整系统的表现。"
            "控制底座、网络宽度、策略更新频率、能力数据与模型均已变化，无额外 SAC 冻结对照，"
            "不能从此实验单独估计 SAC 算法或 P 机制的净贡献。"
        ),
        "total_wall_seconds": float(time.perf_counter() - t_all),
    }

    summary_md = _render_exp04_markdown(report) if arms_summary else None
    return _write_stage_report(out_root, drive_root, eff_run_id, mode, report, summary_md=summary_md)


def _write_stage_report(
    out_root: Path,
    drive_root: Path | None,
    run_id: str,
    mode: str,
    report: dict[str, Any],
    *,
    summary_md: str | None,
) -> dict[str, Any]:
    per_run_dir = out_root / "reports" / run_id
    per_run_dir.mkdir(parents=True, exist_ok=True)
    report_path = per_run_dir / f"exp04_report_{mode}.json"
    atomic_write_json(report_path, report)
    report_sha = sha256_file(report_path)
    atomic_write_text(report_path.with_suffix(".sha256"), f"{report_sha}  {report_path.name}\n")
    summary_md_path: Path | None = None
    if summary_md is not None:
        summary_md_path = per_run_dir / "exp04_summary.md"
        atomic_write_text(summary_md_path, summary_md)
    if drive_root is not None:
        _sync_immutable_run_reports(
            out_root=out_root,
            drive_root=drive_root,
            run_id=run_id,
            report_path=report_path,
            summary_md_path=summary_md_path,
        )
    print(f"\n[Exp04-DONE] mode={mode} run_id={run_id} report={report_path} (sha256={report_sha[:12]}...)", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CoEvoLoop 实验 4（exp/04-sac-p）SAC-P 执行器")
    parser.add_argument(
        "--mode",
        choices=(
            "export_config",
            "d0_f0",
            "pre_500k",
            "collect_d1",
            "migration_smoke",
            "post_1m",
            "eval",
            "all",
            "aggregate",
        ),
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
    parser.add_argument("--collect-workers", type=int, default=8)
    parser.add_argument("--midpoint-steps", type=int, default=SHARED_MIDPOINT_STEPS)
    parser.add_argument("--total-steps", type=int, default=FULL_BUDGET_STEPS)
    parser.add_argument("--snapshot-every", type=int, default=50_000)
    parser.add_argument("--d0-num-legs", type=int, default=SAC_D0_NUM_LEGS)
    parser.add_argument("--d1-num-legs", type=int, default=MIDPOINT_D1_NUM_LEGS)
    parser.add_argument("--f0-epochs", type=int, default=SAC_F0_EPOCHS)
    parser.add_argument("--drive-sync-dir", default=None)
    parser.add_argument("--local-exp03-p-root", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    res = run_exp04_sac_p(
        mode=args.mode,
        input_root=args.input_root,
        input_manifest=args.input_manifest,
        output_root=args.output_root,
        online_config_path=args.online_config,
        run_id=args.run_id,
        seeds=args.seeds,
        device=args.device,
        num_envs=args.num_envs,
        collect_workers=args.collect_workers,
        midpoint_steps=args.midpoint_steps,
        total_steps=args.total_steps,
        snapshot_every=args.snapshot_every,
        d0_num_legs=args.d0_num_legs,
        d1_num_legs=args.d1_num_legs,
        f0_epochs=args.f0_epochs,
        drive_sync_dir=args.drive_sync_dir,
        local_exp03_p_root=args.local_exp03_p_root,
        resume=args.resume,
        smoke=args.smoke,
    )
    if args.mode == "export_config":
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
