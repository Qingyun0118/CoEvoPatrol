"""实验 3（exp/03-error-replay）：预测漏报驱动的有界优先经验回放 + 共享在线残差能力更新执行器（全程 SafeStep OFF）。

严格对齐 experiments/CoEvoLoopExperiments.md §1–§3、§5–§8 与审阅口径：
  1. 与实验 1、2 共用同一 49 文件只读输入包 `coevo_exp_inputs_v1`，通过 RestrictedPathMapper 强校验
     同种子 shared_500k 全状态、纯净初始 F0、本种子 D1 train 与 splits.json、val_dynamic_8 及 11 份 confirm_v3_600k；
  2. 与实验 2 共享完全一致的 online_coevolution_v1.json、冻结 F0 在线残差更新引擎、固定锚点开发子集（同种子同编号同哈希）
     与预设普通决策采样流；不运行规划遗憾筛选、配对分叉或额外困难场景仿真（record_regret=False）；
  3. 500k → 1M 续训（env_seed_override = s + 5000，精确 487,500 次 Critic 更新），
     550k..950k 每 50k 触发 9 次共享在线残差更新（单窗全部 <=5,000 步、每种子 <=45,000 步走普通确定性航段），
     同时在线维护有界漏报优先索引（<=10,000 条唯一转移、50k 主步过期、slot_generation 覆写即失效、每批 <=51 条无重补齐）；
  4. 1M 部署臂 Arm P 使用本分支 1M 末点 latest.pt + 冻结 F0 + 训练中最后真实生效的不可变残差版本 vXXX.pt，
     部署期关闭优先回放、在线学习、在线校准、遗憾记录与 SafeStep；
  5. 模式隔离：
     - --mode export_config：纯离线导出正式配置及 SHA256（含共享 online_coevolution_v1.json 哈希）；
     - --mode migration_smoke：跨平台固定输入迁移一致与零残差 v000==F0 核验（绝不触碰确认集）；
     - --mode train / eval / all：--resume 严格先校验既有清单/配置/输入包/源码哈希且严禁原地删改未完成分支；
       创建清单后立即将 4 份不可变顶层清单同步至 Drive，Drive 同步排除 snapshots/ 与活动日志；
     - --mode aggregate：100% 严格只读跨机器校验与配对汇总（支持 P−F、P−A、R−P、未见场景漏报变化与 R/P 开销对比）。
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
from experiments.coevo_benchmark.policy_conditioning import PROTOCOL, PolicyProbes, verify_policy_binding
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
    EXPECTED_PURE_F0_SHA256,
    FULL_BUDGET_STEPS,
    IID_CATEGORIES_ORDER,
    POST_BRANCH_ENV_SEED_OFFSET,
    SHARED_MIDPOINT_STEPS,
    _create_smoke_scenes,
    _git_info,
    _mean_sd,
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
from runtime import build_env, create_agent, create_encoder, project_path, resolve_device
from trainer import train as run_trainer

EXPECTED_GROUP_A_MANIFEST_SHA256 = "18be6d5160c7cff2147bd91f034012a4eee4bb423d4be7e9f7291d3cd07f212e"
DEFAULT_EXP03_OUT_ROOT = "Results/coevo_experiments/colab/exp03_error_replay"
DEFAULT_EXP03_SMOKE_OUT_ROOT = "Results/coevo_experiments/colab/exp03_error_replay_smoke"

REL_F0_CKPT = "Results/coevo_experiments/fair_v2/models/r0/coevo_cfm.pt"
REL_VAL_SUITE = "Results/shared_scenes/dynamic_v2/full/core/val_dynamic_8.json"
REL_CONFIRM_SCENE_ROOT = "Results/shared_scenes/dynamic_v2_confirm_v3_600k"
REL_PHASE3B_MANIFEST = "Results/coevo_experiments/fair_v2/coevo_v3_phase3b_confirmation/phase3b_confirmation_manifest.json"
REL_GROUP_A_MANIFEST = "Results/coevo_experiments/ablation_wosafestep/group_a_manifest.json"

EXP03_CORE_DEPENDENCY_FILES: tuple[str, ...] = (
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
    "experiments/coevo_benchmark/configs/online_coevolution_v1.json",
    "experiments/coevo_benchmark/online_capability.py",
    "experiments/coevo_benchmark/exp03_error_replay.py",
    "experiments/coevo_benchmark/policy_conditioning.py",
    "experiments/coevo_benchmark/run_exp03_error_replay.py",
)


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")


def _short_head() -> str:
    h = _git_info().get("head") or ""
    return h[:8] if h else "nogit"


def _default_run_id(mode: str, seeds: list[int], smoke: bool) -> str:
    stag = "s" + "".join(str(s) for s in seeds)
    prefix = "exp03_smoke" if smoke else "exp03"
    return f"{prefix}_{stag}_{mode}_{_utc_stamp()}_{_short_head()}"


def _canonical_json_sha256(obj: Any) -> str:
    raw = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _rel_shared_500k_dir(seed: int) -> str:
    return f"Results/coevo_experiments/ablation_wosafestep/train/shared_500k/TD3/pi1_finetune/shared_500k_s{int(seed)}/closed/seed_{int(seed)}"


def _rel_midpoint_f1_dir(seed: int) -> str:
    return f"Results/coevo_experiments/ablation_wosafestep/midpoint_f1/seed_{int(seed)}"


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


def _collect_code_sha256() -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in EXP03_CORE_DEPENDENCY_FILES:
        p = project_path(rel)
        if not p.is_file():
            raise FileNotFoundError(f"核心源码或配置文件缺失：{p}")
        out[rel] = sha256_file(p)
    return out


def build_exp03_config_dict(
    *,
    online_cfg: dict[str, Any],
    online_cfg_sha256: str,
    smoke: bool = False,
    num_envs: int = 8,
    midpoint_steps: int = SHARED_MIDPOINT_STEPS,
    total_steps: int = FULL_BUDGET_STEPS,
    snapshot_every: int = 50_000,
    f0_sha256: str = EXPECTED_PURE_F0_SHA256,
    policy_conditioned: bool = False,
) -> dict[str, Any]:
    """构建实验 3 正式/冒烟确定性配置字典（供 --mode export_config 离线哈希与运行绑定）。"""
    eff_mid = 32 if smoke else int(midpoint_steps)
    eff_tot = 96 if smoke else int(total_steps)
    eff_nenv = 2 if smoke else int(num_envs)
    eff_snap = 32 if smoke else int(snapshot_every)
    eff_lstarts = 8 if smoke else int(PHASE1B_TRAINING_SPEC["learning_starts"])
    eff_tf = eff_nenv if smoke else int(PHASE1B_TRAINING_SPEC["train_freq"])
    eff_gs = max(1, eff_nenv // 2) if smoke else int(PHASE1B_TRAINING_SPEC["gradient_steps"])
    eff_bsz = 16 if smoke else int(PHASE1B_TRAINING_SPEC["batch_size"])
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

    return {
        "experiment_id": "exp03_policy_conditioned" if policy_conditioned else "exp03_error_replay",
        "schema_version": 1,
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "safestep_enabled": False,
        "deploy_arm": "P-PC" if policy_conditioned else "P",
        **({"policy_conditioning": copy.deepcopy(PROTOCOL)} if policy_conditioned else {}),
        "controller_variant": "latest_1m",
        "online_coevolution_config_relpath": DEFAULT_ONLINE_COEVO_CONFIG_PATH,
        "online_coevolution_config_sha256": str(online_cfg_sha256),
        "online_coevolution_config": copy.deepcopy(online_cfg),
        "f0_relpath": REL_F0_CKPT,
        "f0_sha256": str(f0_sha256),
        "hyperparams": {
            "midpoint_steps": eff_mid,
            "total_steps": eff_tot,
            "num_envs": eff_nenv,
            "batch_size": eff_bsz,
            "train_freq": eff_tf,
            "gradient_steps": eff_gs,
            "learning_starts": eff_lstarts,
            "expected_midpoint_critic_updates": int(exp_mid_upd),
            "expected_total_critic_updates": int(exp_tot_upd),
            "post_branch_env_seed_offset": int(POST_BRANCH_ENV_SEED_OFFSET),
            "snapshot_every": eff_snap,
            "reward_profile": copy.deepcopy(REWARD_PROFILES_PHASE1B["ctrl_legacy_plus_ecs"]),
            "trigger_steps": eff_triggers,
            "window_sim_step_budget": eff_win_budget,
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
        },
    }


def _verify_shared_500k_seed_inputs(
    mapper: RestrictedPathMapper,
    seed: int,
    *,
    expected_group_a_manifest_sha: str | None,
    expected_midpoint_steps: int,
    expected_midpoint_updates: int,
    expected_f0_sha: str,
) -> dict[str, Any]:
    """只读强校验本种子 500k 共享分叉点输入与完成标记。"""
    s500_rel = _rel_shared_500k_dir(seed)
    done_p = mapper.resolve_relpath(f"{s500_rel}/shared_500k_done.json", expect_file=True, verify_hash=True)
    latest_p = mapper.resolve_relpath(f"{s500_rel}/models/latest.pt", expect_file=True, verify_hash=True)
    tstate_p = mapper.resolve_relpath(f"{s500_rel}/resume_state/trainer_state.pt", expect_file=True, verify_hash=True)
    buf_p = mapper.resolve_relpath(f"{s500_rel}/resume_state/replay_buffer.npz", expect_file=True, verify_hash=True)
    tsum_p = mapper.resolve_relpath(f"{s500_rel}/training_summary.json", expect_file=True, verify_hash=True)
    cfg_p = mapper.resolve_relpath(f"{s500_rel}/config.json", expect_file=True, verify_hash=True)

    done = json.loads(done_p.read_text(encoding="utf-8"))
    if int(done.get("seed", -999)) != int(seed):
        raise RuntimeError(f"shared_500k_done.json seed 失配：{done.get('seed')} != {seed}")
    if expected_group_a_manifest_sha is not None and done.get("manifest_sha256") != expected_group_a_manifest_sha:
        raise RuntimeError(
            f"shared_500k_done.json manifest_sha256 失配：{done.get('manifest_sha256')} != {expected_group_a_manifest_sha}"
        )
    if done.get("decision_model_sha256") != expected_f0_sha:
        raise RuntimeError(
            f"shared_500k_done.json decision_model_sha256 与纯净 F0 失配：{done.get('decision_model_sha256')} != {expected_f0_sha}"
        )

    latest_sha = sha256_file(latest_p)
    tstate_sha = sha256_file(tstate_p)
    buf_sha = sha256_file(buf_p)
    if latest_sha != done.get("latest_ckpt_sha256"):
        raise RuntimeError(f"seed={seed} shared_500k latest.pt SHA256 与完成标记不符")
    if tstate_sha != done.get("resume_trainer_state_sha256"):
        raise RuntimeError(f"seed={seed} shared_500k trainer_state.pt SHA256 与完成标记不符")
    if buf_sha != done.get("resume_buffer_sha256"):
        raise RuntimeError(f"seed={seed} shared_500k replay_buffer.npz SHA256 与完成标记不符")
    if int(done.get("actual_new_env_steps", -1)) != int(expected_midpoint_steps):
        raise RuntimeError(f"seed={seed} shared_500k 步数失配：{done.get('actual_new_env_steps')} != {expected_midpoint_steps}")
    if int(done.get("actual_critic_updates", -1)) != int(expected_midpoint_updates):
        raise RuntimeError(
            f"seed={seed} shared_500k Critic 更新数失配：{done.get('actual_critic_updates')} != {expected_midpoint_updates}"
        )

    return {
        "seed": int(seed),
        "dir_relpath": s500_rel,
        "dir_path": latest_p.parent.parent.resolve(),
        "latest_ckpt_path": latest_p,
        "latest_ckpt_relpath": f"{s500_rel}/models/latest.pt",
        "latest_ckpt_sha256": latest_sha,
        "trainer_state_path": tstate_p,
        "trainer_state_sha256": tstate_sha,
        "buffer_npz_path": buf_p,
        "buffer_npz_sha256": buf_sha,
        "training_summary_path": tsum_p,
        "config_path": cfg_p,
        "done_marker": done,
    }


def _verify_seed_d1_inputs(
    mapper: RestrictedPathMapper,
    seed: int,
    *,
    expected_group_a_manifest_sha: str | None,
    expected_s500_ckpt_sha: str,
) -> dict[str, Any]:
    """只读强校验本种子 D1 数据集与 splits.json，防止跨种子替换或篡改。"""
    mid_rel = _rel_midpoint_f1_dir(seed)
    done_p = mapper.resolve_relpath(f"{mid_rel}/midpoint_f1_done.json", expect_file=True, verify_hash=True)
    d1_rel = f"{mid_rel}/d1_s{int(seed)}_24k.npz"
    sp_rel = f"{mid_rel}/f1_s{int(seed)}.splits.json"
    d1_p = mapper.resolve_relpath(d1_rel, expect_file=True, verify_hash=True)
    sp_p = mapper.resolve_relpath(sp_rel, expect_file=True, verify_hash=True)

    mk = json.loads(done_p.read_text(encoding="utf-8"))
    if int(mk.get("seed", -999)) != int(seed):
        raise RuntimeError(f"midpoint_f1_done.json seed 失配：{mk.get('seed')} != {seed}")
    if expected_group_a_manifest_sha is not None and mk.get("manifest_sha256") != expected_group_a_manifest_sha:
        raise RuntimeError(f"midpoint_f1_done.json manifest_sha256 失配：{mk.get('manifest_sha256')}")
    if mk.get("source_500k_ckpt_sha256") != expected_s500_ckpt_sha:
        raise RuntimeError("midpoint_f1_done.json 来源 500k 权重 SHA256 失配（防跨种子替换）")
    d1_sha = sha256_file(d1_p)
    sp_sha = sha256_file(sp_p)
    if d1_sha != mk.get("d1_dataset_sha256"):
        raise RuntimeError(f"seed={seed} D1 npz SHA256 与 midpoint_f1_done.json 不一致")
    if sp_sha != mk.get("f1_splits_sha256"):
        raise RuntimeError(f"seed={seed} F1 splits.json SHA256 与 midpoint_f1_done.json 不一致")

    return {
        "seed": int(seed),
        "d1_npz_relpath": d1_rel,
        "d1_npz_path": d1_p,
        "d1_npz_sha256": d1_sha,
        "splits_json_relpath": sp_rel,
        "splits_json_path": sp_p,
        "splits_json_sha256": sp_sha,
    }


def _verify_branch_p_run_portable(
    branch_dir: Path,
    *,
    expected_seed: int,
    expected_manifest_sha: str,
    expected_config_sha: str,
    expected_online_cfg_sha: str,
    expected_total_steps: int,
    expected_critic_updates: int,
    expected_f0_sha: str,
    expected_f0_relpath: str,
    expected_env_base_seed: int,
    expected_num_envs: int,
    expected_resume_dir_relpath: str,
    expected_resumed_from_step: int,
    expected_resume_ckpt_sha256: str,
    expected_resume_buffer_sha256: str,
    expected_d1_sha256: str,
    expected_splits_sha256: str,
    expected_anchor_ids_sha256: str,
    expected_max_seed_sim_steps: int,
    trusted_input_roots: list[str],
    require_done_marker: bool = True,
) -> dict[str, Any]:
    """跨机器只读核验实验 3 分支训练产物、最后生效残差版本文件与全部预算/零定向约束。"""
    exp_dir = branch_dir.resolve()
    latest_p = exp_dir / "models" / "latest.pt"
    best_p = exp_dir / "models" / "best.pt"
    tsum_p = exp_dir / "training_summary.json"
    coev_p = exp_dir / "coevolution_summary.json"
    marker_p = exp_dir / "branch_p_done.json"

    req_paths = [exp_dir, latest_p, best_p, tsum_p, coev_p]
    if require_done_marker:
        req_paths.append(marker_p)
    for p in req_paths:
        if p.is_symlink() or not p.exists():
            raise FileNotFoundError(f"实验 3 分支训练产物缺失或含非法符号链接：{p}")

    tsum = json.loads(tsum_p.read_text(encoding="utf-8"))
    if not bool(tsum.get("training_completed")):
        raise RuntimeError(f"training_summary 未标记 training_completed=True：{tsum_p}")
    if int(tsum.get("seed", -999)) != int(expected_seed):
        raise RuntimeError(f"training_summary seed 失配：{tsum.get('seed')} != {expected_seed}")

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

    wprov = tsum.get("worker_provenance") or []
    if len(wprov) != int(expected_num_envs):
        raise RuntimeError(f"worker_provenance 长度失配：{len(wprov)} != {expected_num_envs}")
    exp_wseeds = [int(compute_worker_seed(expected_env_base_seed, i)) for i in range(int(expected_num_envs))]
    got_wseeds = [int(w["worker_seed"]) for w in wprov]
    if got_wseeds != exp_wseeds:
        raise RuntimeError(f"worker 种子序列失配：{got_wseeds} != {exp_wseeds}")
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

    rsrc = tsum.get("resume_source") or {}
    if int(rsrc.get("resumed_from_step", -1)) != int(expected_resumed_from_step):
        raise RuntimeError(f"续训起点步数失配：{rsrc.get('resumed_from_step')} != {expected_resumed_from_step}")
    if rsrc.get("checkpoint_sha256") != expected_resume_ckpt_sha256:
        raise RuntimeError("续训来源检查点 SHA256 失配")
    if rsrc.get("buffer_npz_sha256") != expected_resume_buffer_sha256:
        raise RuntimeError("续训来源回放池 SHA256 失配")
    verify_portable_path_matches_relpath(
        rsrc.get("resume_run_dir", ""),
        expected_resume_dir_relpath,
        trusted_input_roots,
        label="resume_source.resume_run_dir",
    )
    verify_portable_path_matches_relpath(
        rsrc.get("checkpoint_path", ""),
        f"{expected_resume_dir_relpath}/models/latest.pt",
        trusted_input_roots,
        label="resume_source.checkpoint_path",
    )

    coev = json.loads(coev_p.read_text(encoding="utf-8"))
    if coev.get("experiment") != "exp03_error_replay" or int(coev.get("seed", -999)) != int(expected_seed):
        raise RuntimeError(f"coevolution_summary.json 标识失配：{coev_p}")
    sim_info = coev.get("sim_steps") or {}
    sim_used = int(sim_info.get("total_used", -1))
    if sim_used < 0 or sim_used > int(expected_max_seed_sim_steps):
        raise RuntimeError(f"附加仿真步数越界：{sim_used} > {expected_max_seed_sim_steps}")
    if int(sim_info.get("targeted_used", -1)) != 0 or int(sim_info.get("retest_used", -1)) != 0:
        raise RuntimeError(f"实验 3 不得存在定向或复测仿真步：{sim_info}")
    upd = coev.get("updater") or {}
    if upd.get("f0_sha256") != expected_f0_sha:
        raise RuntimeError("coevolution updater f0_sha256 失配")
    anc_meta = upd.get("anchor_meta") or {}
    if anc_meta.get("d1_npz_sha256") != expected_d1_sha256:
        raise RuntimeError("coevolution anchor d1_npz_sha256 失配")
    if anc_meta.get("splits_json_sha256") != expected_splits_sha256:
        raise RuntimeError("coevolution anchor splits_json_sha256 失配")
    if anc_meta.get("anchor_episode_ids_sha256") != expected_anchor_ids_sha256:
        raise RuntimeError("coevolution anchor_episode_ids_sha256 失配")

    last_v = coev.get("last_active_version") or {}
    ver_id = int(last_v.get("version_id", -1))
    ver_rel = str(last_v.get("version_relpath") or "")
    ver_sha = str(last_v.get("version_sha256") or "")
    if ver_id < 0 or not ver_rel.startswith("online_capability/versions/"):
        raise RuntimeError(f"非法 last_active_version：{last_v}")
    ver_path = (exp_dir / ver_rel).resolve()
    if ver_path.is_symlink() or not ver_path.is_file():
        raise FileNotFoundError(f"最后生效残差版本文件缺失或为符号链接：{ver_path}")
    got_ver_sha = sha256_file(ver_path)
    if got_ver_sha != ver_sha:
        raise RuntimeError(f"最后生效残差版本 SHA256 失配：{got_ver_sha} != {ver_sha}")

    got_latest_sha = sha256_file(latest_p)
    got_best_sha = sha256_file(best_p)
    done_wall_seconds: float | None = None
    if require_done_marker:
        mk = json.loads(marker_p.read_text(encoding="utf-8"))
        if mk.get("manifest_sha256") != expected_manifest_sha:
            raise RuntimeError("branch_p_done.json manifest_sha256 失配")
        if mk.get("config_sha256") != expected_config_sha:
            raise RuntimeError("branch_p_done.json config_sha256 失配")
        if mk.get("online_coevolution_config_sha256") != expected_online_cfg_sha:
            raise RuntimeError("branch_p_done.json online_coevolution_config_sha256 失配")
        if int(mk.get("seed", -999)) != int(expected_seed):
            raise RuntimeError("branch_p_done.json seed 失配")
        if mk.get("latest_ckpt_sha256") != got_latest_sha:
            raise RuntimeError("branch_p_done.json latest_ckpt_sha256 失配")
        if mk.get("best_ckpt_sha256") != got_best_sha:
            raise RuntimeError("branch_p_done.json best_ckpt_sha256 失配")
        if mk.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError("branch_p_done.json decision_model_sha256 失配")
        if int(mk.get("last_active_version_id", -1)) != ver_id:
            raise RuntimeError("branch_p_done.json last_active_version_id 失配")
        if mk.get("last_active_version_sha256") != got_ver_sha:
            raise RuntimeError("branch_p_done.json last_active_version_sha256 失配")
        if mk.get("anchor_episode_ids_sha256") != expected_anchor_ids_sha256:
            raise RuntimeError("branch_p_done.json anchor_episode_ids_sha256 失配")
        if int(mk.get("actual_new_env_steps", -1)) != int(expected_total_steps):
            raise RuntimeError("branch_p_done.json actual_new_env_steps 失配")
        if int(mk.get("actual_critic_updates", -1)) != int(expected_critic_updates):
            raise RuntimeError("branch_p_done.json actual_critic_updates 失配")
        if list(mk.get("worker_seeds") or []) != exp_wseeds:
            raise RuntimeError("branch_p_done.json worker_seeds 失配")
        raw_dw = mk.get("wall_seconds")
        if raw_dw is not None and math.isfinite(float(raw_dw)):
            done_wall_seconds = float(raw_dw)

    raw_loop_s = tsum.get("training_elapsed_seconds")
    loop_elapsed_s = (
        float(raw_loop_s)
        if raw_loop_s is not None and math.isfinite(float(raw_loop_s))
        else None
    )

    return {
        "seed": int(expected_seed),
        "run_dir": str(exp_dir),
        "latest_ckpt": str(latest_p.resolve()),
        "latest_ckpt_sha256": got_latest_sha,
        "best_ckpt": str(best_p.resolve()),
        "best_ckpt_sha256": got_best_sha,
        "actual_new_env_steps": int(acct["actual_new_env_steps"]),
        "actual_critic_updates": int(acct["actual_critic_updates"]),
        "decision_model_relpath": expected_f0_relpath,
        "decision_model_sha256": expected_f0_sha,
        "last_active_version_id": ver_id,
        "last_active_version_relpath": ver_rel,
        "last_active_version_path": str(ver_path),
        "last_active_version_sha256": got_ver_sha,
        "anchor_episode_ids_sha256": expected_anchor_ids_sha256,
        "worker_seeds": got_wseeds,
        "train_wall_seconds": done_wall_seconds,
        "training_loop_elapsed_seconds": loop_elapsed_s,
        "coevolution": coev,
        "resume_source_portable": {
            "resume_dir_relpath": expected_resume_dir_relpath,
            "resumed_from_step": int(rsrc["resumed_from_step"]),
            "checkpoint_sha256": rsrc["checkpoint_sha256"],
            "buffer_npz_sha256": rsrc["buffer_npz_sha256"],
        },
    }


def _verify_arm_p_eval_binding_readonly(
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
    """只读核验 Arm P 评估确实使用最后生效残差版本且部署期关闭遗憾/在线校准/优先回放/SafeStep。"""
    dec = eval_meta.get("decision_config") or {}
    if bool(dec.get("record_regret", False)):
        raise RuntimeError(f"Arm P seed={seed} 评估必须关闭 record_regret")
    if bool(dec.get("enable_online_calibration", False)):
        raise RuntimeError(f"Arm P seed={seed} 评估必须关闭 enable_online_calibration")
    if bool(dec.get("enable_midleg_replan", False)):
        raise RuntimeError(f"Arm P seed={seed} 评估必须关闭 enable_midleg_replan")
    if bool(dec.get("enable_nearfield_stress", False)):
        raise RuntimeError(f"Arm P seed={seed} 评估必须关闭 enable_nearfield_stress")

    bind_p = eval_dir / "arm_p_eval_binding.json"
    if bind_p.is_symlink() or not bind_p.is_file():
        raise FileNotFoundError(f"Arm P seed={seed} 缺少版本绑定文件：{bind_p}")
    bind = json.loads(bind_p.read_text(encoding="utf-8"))
    if bind.get("arm") != eval_meta.get("arm"):
        raise RuntimeError("评估臂与绑定清单失配")
    if int(bind.get("seed", -999)) != int(seed):
        raise RuntimeError("arm_p_eval_binding seed 失配")
    if int(bind.get("online_residual_version_id", -1)) != int(expected_version_id):
        raise RuntimeError(
            f"Arm P seed={seed} 残差版本失配：{bind.get('online_residual_version_id')} != {expected_version_id}"
        )
    if bind.get("online_residual_version_relpath") != expected_version_relpath:
        raise RuntimeError("Arm P 残差版本相对路径失配")
    if bind.get("online_residual_version_sha256") != expected_version_sha256:
        raise RuntimeError("Arm P 残差版本 SHA256 失配")
    if bind.get("online_coevolution_config_sha256") != expected_online_cfg_sha256:
        raise RuntimeError("Arm P online_coevolution_config_sha256 失配")
    if bind.get("anchor_episode_ids_sha256") != expected_anchor_ids_sha256:
        raise RuntimeError("Arm P anchor_episode_ids_sha256 失配")

    checked_decisions = 0
    for split_name in ("iid_confirm_320", "continual_dynamic"):
        for rec in eval_records[split_name]:
            tr_list = (rec.get("decision") or {}).get("trace") or []
            for ti in tr_list:
                checked_decisions += 1
                if int(ti.get("predictor_version", -1)) != int(expected_version_id):
                    raise RuntimeError(
                        f"Arm P seed={seed} {split_name} trace predictor_version 失配："
                        f"{ti.get('predictor_version')} != {expected_version_id}"
                    )
                if ti.get("predictor_sha256") != expected_version_sha256:
                    raise RuntimeError(
                        f"Arm P seed={seed} {split_name} trace predictor_sha256 失配："
                        f"{ti.get('predictor_sha256')} != {expected_version_sha256}"
                    )
    if checked_decisions == 0:
        raise RuntimeError(f"Arm P seed={seed} episodes.json 未记录任何决策 trace")
    return {**bind, "verified_trace_decisions": checked_decisions}


UNSEEN_COLL_THRESHOLD = 0.25
UNSEEN_DAMAGE_MARGIN = 0.10


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _collect_storage_overhead_from_branch_dir(
    branch_dir: Path,
    *,
    snapshot_state_filename: str,
    priority_index_arrays_estimated_bytes: int | None,
) -> dict[str, int | None]:
    """区分版本目录实际磁盘占用、最新诊断快照状态文件实际字节与优先索引数组估值，无同口径数据时显式标 None。"""
    versions_dir = branch_dir / "online_capability" / "versions"
    versions_bytes: int | None = None
    if versions_dir.is_dir() and not versions_dir.is_symlink():
        versions_bytes = sum(int(fp.stat().st_size) for fp in versions_dir.iterdir() if fp.is_file() and not fp.is_symlink())

    snap_state_bytes: int | None = None
    snaps_root = branch_dir / "snapshots"
    if snaps_root.is_dir() and not snaps_root.is_symlink():
        cand_snaps = sorted(
            (d for d in snaps_root.iterdir() if d.is_dir() and d.name.startswith("step_") and not d.is_symlink()),
            key=lambda p: p.name,
        )
        for sd in reversed(cand_snaps):
            sf = sd / "coevolution_state" / snapshot_state_filename
            if sf.is_file() and not sf.is_symlink():
                snap_state_bytes = int(sf.stat().st_size)
                break

    return {
        "versions_dir_disk_bytes": versions_bytes,
        "latest_snapshot_state_file_bytes": snap_state_bytes,
        "priority_index_arrays_estimated_bytes": (
            int(priority_index_arrays_estimated_bytes) if priority_index_arrays_estimated_bytes is not None else None
        ),
    }


def _calc_unseen_miss_subset(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """统计未见评估场景上的可归属撞损航段漏报代理指标（跨臂统一口径）与诚实命名的回合级参考指标。

    严格规则（跨 A/F/R/P 全部臂逐公式一致，不混用口径、缺字段不默认安全）：
      1. 可归属航段区间定义：
         - 对第 k = 0 .. L-2 次选点，唯一归属时间区间为 (t_k, t_{k+1}]（绝无返航段歧义）；
         - 对末次选点 k = L-1，仅当 visited 列表明确存在未访问航点（即整回合未进入未记录的返航/终点段 target=-1）
           时，区间 (t_{L-1}, +inf) 可归属到第 L-1 航段；若全部航点已访问或 visited 缺失，
           则末段合并了末航点与返航段，不强行归属，计入 ambiguous_final_return_legs；
         - 仅统计具备有效时间戳与 delta_damage > 0 的 damage_events（明确标注为“可时间归属撞损代理指标”，
           无时间戳的纯撞墙零损碰撞单独计入 unattributable_zero_damage_collision_episodes，不强判到具体航段）。
      2. 统一门控判据（跨所有臂用同一公式从原始记录字段重建，绝不混用 R/P 的 feasible 与 A/F 的 UCB 回退）：
         - 重建双门（reconstructed_dual_gate）：p_coll_ucb <= 0.25 且 cur_damage(t_k) + dmg_ucb < 0.90，
           其中 cur_damage(t_k) 由 t <= t_k 的累计 damage_events 重建；缺 p_coll_ucb 或 dmg_ucb 或 damage_events 记缺失，不默认安全；
         - 纯碰撞风险门（ucb_025_only_gate）：p_coll_ucb <= 0.25（明确仅反映碰撞风险门）；缺 p_coll_ucb 记缺失；
         - 若记录本身含 feasible 字段（R/P），额外核对其与重建双门的一致性并报告 dual_gate_vs_recorded_feasible_mismatch_legs。
      3. 保留的回合级参考指标如实命名（init_decision_feasible_and_episode_accident_* 与
         all_recorded_decisions_feasible_and_episode_accident_*），明确不作为航段或首跳漏报。
    """
    n_ep = len(recs)
    n_accident_ep = 0
    n_missing_time_or_events_ep = 0
    n_unattr_zero_dmg_coll_ep = 0

    # 航段级可归属撞损代理计数（分子、分母、覆盖与缺失/歧义显式分列）
    attr_legs_total = 0
    ambiguous_final_return_legs = 0
    ambiguous_final_return_damage_events = 0
    unattributable_damage_events = 0
    missing_ucb_gate_legs = 0
    missing_dual_gate_legs = 0

    leg_eval_dual = 0
    leg_miss_dual = 0
    leg_damaged_dual = 0
    leg_overest_nodmg_dual = 0
    fh_eval_dual = 0
    fh_miss_dual = 0
    fh_damaged_dual = 0

    leg_eval_ucb = 0
    leg_miss_ucb = 0
    leg_damaged_ucb = 0
    fh_eval_ucb = 0
    fh_miss_ucb = 0
    fh_damaged_ucb = 0

    rec_feas_checked_legs = 0
    dual_vs_rec_mismatch_legs = 0

    # 诚实命名的回合级参考指标（非航段/非首跳漏报，使用同一重建双门与纯 UCB 门）
    ep_init_eval_dual = 0
    ep_init_feas_and_acc_dual = 0
    ep_all_eval_dual = 0
    ep_all_feas_and_acc_dual = 0
    ep_init_eval_ucb = 0
    ep_init_feas_and_acc_ucb = 0

    dec_total_recorded = 0
    dec_eval_dual = 0
    dec_pass_dual = 0
    ucb_vals: list[float] = []
    mean_vals: list[float] = []

    for r in recs:
        had_ep_accident = bool(r.get("collision", False)) or (float(r.get("damage", 0.0) or 0.0) > 1e-9)
        if had_ep_accident:
            n_accident_ep += 1

        raw_de = r.get("damage_events")
        de_valid = isinstance(raw_de, list)
        parsed_events: list[tuple[float, float, float | None]] = []
        if de_valid:
            for ev in raw_de:
                if not isinstance(ev, dict):
                    de_valid = False
                    break
                ev_t = _finite_float_or_none(ev.get("t"))
                ev_dd = _finite_float_or_none(ev.get("delta_damage"))
                ev_cum = _finite_float_or_none(ev.get("damage"))
                if ev_t is None or ev_dd is None:
                    de_valid = False
                    break
                if ev_dd > 1e-9:
                    parsed_events.append((ev_t, ev_dd, ev_cum))
            parsed_events.sort(key=lambda x: x[0])

        if de_valid and bool(r.get("collision", False)) and len(parsed_events) == 0:
            n_unattr_zero_dmg_coll_ep += 1

        tr = (r.get("decision") or {}).get("trace") or []
        if not isinstance(tr, list) or len(tr) == 0 or not de_valid:
            n_missing_time_or_events_ep += 1
            continue

        # 校验全部选点时间戳非缺失且单调不减
        trace_times: list[float] = []
        trace_time_ok = True
        for ti in tr:
            t_val = _finite_float_or_none(ti.get("elapsed_time")) if isinstance(ti, dict) else None
            if t_val is None or (trace_times and t_val < trace_times[-1] - 1e-9):
                trace_time_ok = False
                break
            trace_times.append(t_val)
        if not trace_time_ok:
            n_missing_time_or_events_ep += 1
            continue

        # 统计不晚于首个选点时间戳的异常撞损事件（理论上应为 0）
        for ev_t, _, _ in parsed_events:
            if ev_t <= trace_times[0]:
                unattributable_damage_events += 1

        # 逐选点重建门控（同一公式应用于所有臂）
        L = len(tr)
        dual_flags: list[bool | None] = []
        ucb_flags: list[bool | None] = []
        for k in range(L):
            ti = tr[k]
            dec_total_recorded += 1
            t_k = trace_times[k]
            p_u = _finite_float_or_none(ti.get("p_coll_ucb"))
            p_m = _finite_float_or_none(ti.get("p_coll_mean"))
            d_u = _finite_float_or_none(ti.get("dmg_ucb"))
            if p_u is not None:
                ucb_vals.append(p_u)
            if p_m is not None:
                mean_vals.append(p_m)

            # 重建决策时刻 t_k 的当前累积损耗 cur_damage(t_k)
            cur_dmg_tk = 0.0
            for ev_t, ev_dd, ev_cum in parsed_events:
                if ev_t <= t_k:
                    cur_dmg_tk = ev_cum if ev_cum is not None else (cur_dmg_tk + ev_dd)
                else:
                    break

            u_ok = (p_u <= UNSEEN_COLL_THRESHOLD) if p_u is not None else None
            d_ok = (
                (p_u <= UNSEEN_COLL_THRESHOLD) and ((cur_dmg_tk + d_u) < (1.0 - UNSEEN_DAMAGE_MARGIN))
                if (p_u is not None and d_u is not None)
                else None
            )
            ucb_flags.append(u_ok)
            dual_flags.append(d_ok)
            if d_ok is not None:
                dec_eval_dual += 1
                if d_ok:
                    dec_pass_dual += 1

        # 回合级参考指标（诚实命名，不冒充航段/首跳漏报）
        if dual_flags[0] is not None:
            ep_init_eval_dual += 1
            if dual_flags[0] and had_ep_accident:
                ep_init_feas_and_acc_dual += 1
        if all(f is not None for f in dual_flags):
            ep_all_eval_dual += 1
            if all(bool(f) for f in dual_flags) and had_ep_accident:
                ep_all_feas_and_acc_dual += 1
        if ucb_flags[0] is not None:
            ep_init_eval_ucb += 1
            if ucb_flags[0] and had_ep_accident:
                ep_init_feas_and_acc_ucb += 1

        # 判断末次选点 k = L - 1 是否可无歧义归属：仅当 visited 明确存在未访问航点（绝未进入未记录返航/终点段）
        vis = r.get("visited")
        unvisited_remaining = (
            isinstance(vis, list) and len(vis) > 0 and sum(int(x) for x in vis) < len(vis)
        )
        n_attr_in_ep = L if unvisited_remaining else (L - 1)
        if not unvisited_remaining:
            ambiguous_final_return_legs += 1
            for ev_t, _, _ in parsed_events:
                if ev_t > trace_times[L - 1]:
                    ambiguous_final_return_damage_events += 1

        for k in range(n_attr_in_ep):
            t_start = trace_times[k]
            t_end = trace_times[k + 1] if (k + 1) < L else float("inf")
            leg_had_dmg = any((t_start < ev_t <= t_end) for ev_t, _, _ in parsed_events)
            attr_legs_total += 1

            d_ok = dual_flags[k]
            u_ok = ucb_flags[k]
            ti = tr[k]
            if "feasible" in ti and ti["feasible"] is not None:
                rec_feas_checked_legs += 1
                if d_ok is not None and (bool(d_ok) != bool(ti["feasible"])):
                    dual_vs_rec_mismatch_legs += 1

            if d_ok is None:
                missing_dual_gate_legs += 1
            else:
                leg_eval_dual += 1
                if leg_had_dmg:
                    leg_damaged_dual += 1
                if d_ok and leg_had_dmg:
                    leg_miss_dual += 1
                elif (not d_ok) and (not leg_had_dmg):
                    leg_overest_nodmg_dual += 1
                if k == 0:
                    fh_eval_dual += 1
                    if leg_had_dmg:
                        fh_damaged_dual += 1
                    if d_ok and leg_had_dmg:
                        fh_miss_dual += 1

            if u_ok is None:
                missing_ucb_gate_legs += 1
            else:
                leg_eval_ucb += 1
                if leg_had_dmg:
                    leg_damaged_ucb += 1
                if u_ok and leg_had_dmg:
                    leg_miss_ucb += 1
                if k == 0:
                    fh_eval_ucb += 1
                    if leg_had_dmg:
                        fh_damaged_ucb += 1
                    if u_ok and leg_had_dmg:
                        fh_miss_ucb += 1

    return {
        "proxy_definition": "attributable_damage_event_legs_uniform_gate",
        "gate_thresholds": {
            "coll_threshold_ucb": UNSEEN_COLL_THRESHOLD,
            "damage_margin": UNSEEN_DAMAGE_MARGIN,
        },
        "episodes_total": int(n_ep),
        "accident_episodes": int(n_accident_ep),
        "missing_time_or_events_episodes": int(n_missing_time_or_events_ep),
        "unattributable_zero_damage_collision_episodes": int(n_unattr_zero_dmg_coll_ep),
        "coverage": {
            "attributable_legs_total": int(attr_legs_total),
            "attributable_legs_evaluated_dual_gate": int(leg_eval_dual),
            "attributable_legs_evaluated_ucb_gate": int(leg_eval_ucb),
            "ambiguous_final_return_legs": int(ambiguous_final_return_legs),
            "missing_dual_gate_legs": int(missing_dual_gate_legs),
            "missing_ucb_gate_legs": int(missing_ucb_gate_legs),
            "ambiguous_final_return_damage_events": int(ambiguous_final_return_damage_events),
            "unattributable_damage_events": int(unattributable_damage_events),
            "recorded_feasible_checked_legs": int(rec_feas_checked_legs),
            "dual_gate_vs_recorded_feasible_mismatch_legs": int(dual_vs_rec_mismatch_legs),
        },
        # 航段级可归属撞损代理（统一重建双门）
        "leg_damage_miss_num_dual": int(leg_miss_dual),
        "leg_damage_miss_den_dual": int(leg_eval_dual),
        "leg_damage_miss_rate_dual": (float(leg_miss_dual / leg_eval_dual) if leg_eval_dual > 0 else None),
        "leg_damaged_den_dual": int(leg_damaged_dual),
        "leg_damage_miss_given_damaged_rate_dual": (
            float(leg_miss_dual / leg_damaged_dual) if leg_damaged_dual > 0 else None
        ),
        "leg_overestimated_no_damage_num_dual": int(leg_overest_nodmg_dual),
        "leg_overestimated_no_damage_rate_dual": (
            float(leg_overest_nodmg_dual / leg_eval_dual) if leg_eval_dual > 0 else None
        ),
        "first_hop_damage_miss_num_dual": int(fh_miss_dual),
        "first_hop_damage_miss_den_dual": int(fh_eval_dual),
        "first_hop_damage_miss_rate_dual": (float(fh_miss_dual / fh_eval_dual) if fh_eval_dual > 0 else None),
        "first_hop_damaged_den_dual": int(fh_damaged_dual),
        # 航段级可归属撞损代理（统一纯碰撞风险门 UCB<=0.25）
        "leg_damage_miss_num_ucb": int(leg_miss_ucb),
        "leg_damage_miss_den_ucb": int(leg_eval_ucb),
        "leg_damage_miss_rate_ucb": (float(leg_miss_ucb / leg_eval_ucb) if leg_eval_ucb > 0 else None),
        "leg_damaged_den_ucb": int(leg_damaged_ucb),
        "first_hop_damage_miss_num_ucb": int(fh_miss_ucb),
        "first_hop_damage_miss_den_ucb": int(fh_eval_ucb),
        "first_hop_damage_miss_rate_ucb": (float(fh_miss_ucb / fh_eval_ucb) if fh_eval_ucb > 0 else None),
        "first_hop_damaged_den_ucb": int(fh_damaged_ucb),
        # 诚实命名的回合级参考指标（非航段/非首跳漏报）
        "init_decision_feasible_and_episode_accident_num_dual": int(ep_init_feas_and_acc_dual),
        "init_decision_feasible_and_episode_accident_den_dual": int(ep_init_eval_dual),
        "init_decision_feasible_and_episode_accident_rate_dual": (
            float(ep_init_feas_and_acc_dual / ep_init_eval_dual) if ep_init_eval_dual > 0 else None
        ),
        "all_recorded_decisions_feasible_and_episode_accident_num_dual": int(ep_all_feas_and_acc_dual),
        "all_recorded_decisions_feasible_and_episode_accident_den_dual": int(ep_all_eval_dual),
        "all_recorded_decisions_feasible_and_episode_accident_rate_dual": (
            float(ep_all_feas_and_acc_dual / ep_all_eval_dual) if ep_all_eval_dual > 0 else None
        ),
        "init_decision_feasible_and_episode_accident_num_ucb": int(ep_init_feas_and_acc_ucb),
        "init_decision_feasible_and_episode_accident_den_ucb": int(ep_init_eval_ucb),
        "init_decision_feasible_and_episode_accident_rate_ucb": (
            float(ep_init_feas_and_acc_ucb / ep_init_eval_ucb) if ep_init_eval_ucb > 0 else None
        ),
        "decisions_total_recorded": int(dec_total_recorded),
        "decisions_evaluated_dual": int(dec_eval_dual),
        "decisions_dual_gate_pass_rate": (float(dec_pass_dual / dec_eval_dual) if dec_eval_dual > 0 else None),
        "mean_p_coll_ucb": float(np.mean(ucb_vals)) if ucb_vals else None,
        "mean_p_coll_mean": float(np.mean(mean_vals)) if mean_vals else None,
    }


def compute_unseen_miss_diagnostics(
    per_seed_evals: dict[int, dict[str, list[dict[str, Any]]]],
    seeds: list[int],
) -> dict[str, Any]:
    """按 IID 六类/汇总与连续部署汇总单臂未见场景可归属撞损航段漏报代理与回合参考诊断。"""
    categories = sorted(
        {str(r.get("category")) for s in seeds for r in per_seed_evals[s]["iid_confirm_320"]},
        key=lambda c: IID_CATEGORIES_ORDER.index(c) if c in IID_CATEGORIES_ORDER else 999,
    )
    metric_keys = (
        "leg_damage_miss_rate_dual",
        "leg_damage_miss_given_damaged_rate_dual",
        "leg_overestimated_no_damage_rate_dual",
        "first_hop_damage_miss_rate_dual",
        "leg_damage_miss_rate_ucb",
        "first_hop_damage_miss_rate_ucb",
        "init_decision_feasible_and_episode_accident_rate_dual",
        "all_recorded_decisions_feasible_and_episode_accident_rate_dual",
        "init_decision_feasible_and_episode_accident_rate_ucb",
        "decisions_dual_gate_pass_rate",
        "mean_p_coll_ucb",
        "mean_p_coll_mean",
    )

    def _agg(per_seed_map: dict[int, dict[str, Any]]) -> dict[str, Any]:
        agg_metrics: dict[str, Any] = {}
        for k in metric_keys:
            vals = [per_seed_map[s].get(k) for s in seeds]
            agg_metrics[k] = _mean_sd([float(v) for v in vals]) if all(v is not None for v in vals) else None
        cov_keys = (
            "attributable_legs_total",
            "attributable_legs_evaluated_dual_gate",
            "attributable_legs_evaluated_ucb_gate",
            "ambiguous_final_return_legs",
            "missing_dual_gate_legs",
            "missing_ucb_gate_legs",
            "ambiguous_final_return_damage_events",
            "unattributable_damage_events",
            "recorded_feasible_checked_legs",
            "dual_gate_vs_recorded_feasible_mismatch_legs",
        )
        cov_totals = {ck: int(sum(int(per_seed_map[s]["coverage"][ck]) for s in seeds)) for ck in cov_keys}
        cov_totals["missing_time_or_events_episodes"] = int(
            sum(int(per_seed_map[s]["missing_time_or_events_episodes"]) for s in seeds)
        )
        cov_totals["unattributable_zero_damage_collision_episodes"] = int(
            sum(int(per_seed_map[s]["unattributable_zero_damage_collision_episodes"]) for s in seeds)
        )
        return {
            "metrics": agg_metrics,
            "coverage_totals": cov_totals,
            "per_seed": {f"seed_{s}": per_seed_map[s] for s in seeds},
        }

    by_scene: dict[str, Any] = {}
    for cat in categories:
        by_scene[cat] = _agg(
            {
                s: _calc_unseen_miss_subset(
                    [r for r in per_seed_evals[s]["iid_confirm_320"] if str(r.get("category")) == cat]
                )
                for s in seeds
            }
        )
    by_scene["iid_confirm_320"] = _agg(
        {s: _calc_unseen_miss_subset(per_seed_evals[s]["iid_confirm_320"]) for s in seeds}
    )
    by_scene["continual_dynamic"] = _agg(
        {s: _calc_unseen_miss_subset(per_seed_evals[s]["continual_dynamic"]) for s in seeds}
    )
    return {
        "proxy_definition": "attributable_damage_event_legs_uniform_gate",
        "seeds": [int(s) for s in seeds],
        "by_scene": by_scene,
    }


def compute_paired_unseen_miss_deltas(
    diag_first: dict[str, Any],
    diag_second: dict[str, Any],
    seeds: list[int],
    *,
    pair_label: str,
) -> dict[str, Any]:
    """按跨臂严格同口径计算未见评估场景配对变化（first - second）；任一臂该口径缺失则列 None，绝不混用。"""
    compare_keys = (
        "leg_damage_miss_rate_dual",
        "first_hop_damage_miss_rate_dual",
        "leg_overestimated_no_damage_rate_dual",
        "leg_damage_miss_rate_ucb",
        "first_hop_damage_miss_rate_ucb",
        "init_decision_feasible_and_episode_accident_rate_dual",
        "all_recorded_decisions_feasible_and_episode_accident_rate_dual",
        "mean_p_coll_ucb",
    )
    out_scenes: dict[str, Any] = {}
    for sname in ("iid_confirm_320", "continual_dynamic"):
        ps_a = diag_first["by_scene"][sname]["per_seed"]
        ps_b = diag_second["by_scene"][sname]["per_seed"]
        deltas: dict[str, Any] = {}
        for k in compare_keys:
            vals = []
            for s in seeds:
                va = ps_a[f"seed_{s}"].get(k)
                vb = ps_b[f"seed_{s}"].get(k)
                if va is None or vb is None:
                    vals = []
                    break
                vals.append(float(va) - float(vb))
            deltas[k] = _mean_sd(vals) if len(vals) == len(seeds) else None
        out_scenes[sname] = {
            "deltas": deltas,
            "gate_consistency_mismatch_first": int(
                diag_first["by_scene"][sname]["coverage_totals"]["dual_gate_vs_recorded_feasible_mismatch_legs"]
            ),
            "gate_consistency_mismatch_second": int(
                diag_second["by_scene"][sname]["coverage_totals"]["dual_gate_vs_recorded_feasible_mismatch_legs"]
            ),
        }
    return {
        "pair": pair_label,
        "proxy_definition": "attributable_damage_event_legs_uniform_gate",
        "by_scene": out_scenes,
    }


def run_migration_smoke(
    *,
    mapper: RestrictedPathMapper,
    seed: int,
    f0_path: Path,
    val_suite_path: Path,
    online_cfg: dict[str, Any],
    online_cfg_sha256: str,
    output_dir: Path,
    device: str,
    expected_midpoint_steps: int,
    expected_midpoint_updates: int,
    expected_group_a_manifest_sha: str | None,
    expected_f0_sha: str,
    policy_conditioned: bool = False,
) -> dict[str, Any]:
    """实验 3 固定输入迁移冒烟：核对 500k 恢复、CUDA RNG、零残差 v000==F0 及 D1 锚点划分（绝不触碰确认集）。"""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)
    torch.set_num_threads(1)

    s500 = _verify_shared_500k_seed_inputs(
        mapper,
        seed,
        expected_group_a_manifest_sha=expected_group_a_manifest_sha,
        expected_midpoint_steps=expected_midpoint_steps,
        expected_midpoint_updates=expected_midpoint_updates,
        expected_f0_sha=expected_f0_sha,
    )
    d1_info = _verify_seed_d1_inputs(
        mapper,
        seed,
        expected_group_a_manifest_sha=expected_group_a_manifest_sha,
        expected_s500_ckpt_sha=s500["latest_ckpt_sha256"],
    )

    rstate = torch.load(s500["trainer_state_path"], map_location="cpu", weights_only=True)
    ckpt_mapped = mapper.map_path(
        rstate["checkpoint_path"],
        expected_relpath=s500["latest_ckpt_relpath"],
        expect_file=True,
        verify_hash=True,
    )
    if sha256_file(ckpt_mapped) != str(rstate["checkpoint_sha256"]):
        raise RuntimeError("迁移冒烟检查点 SHA256 失配")

    cuda_rng_restored = False
    if dev.type == "cuda":
        cuda_state = rstate.get("torch_cuda_rng_state")
        if cuda_state is None:
            raise RuntimeError("迁移冒烟失败：trainer_state.pt 缺少 torch_cuda_rng_state")
        try:
            torch.cuda.set_rng_state(cuda_state.clone(), device=dev)
            cuda_rng_restored = True
        except Exception as exc:
            raise RuntimeError(f"迁移冒烟失败：torch.cuda.set_rng_state 不兼容：{exc}") from exc

    torch.random.set_rng_state(rstate["torch_cpu_rng_state"].clone())

    cfg = json.loads(s500["config_path"].read_text(encoding="utf-8"))
    env_probe = build_env(cfg["training_stages"][0], "closed")
    try:
        encoder = create_encoder(env_probe, cfg.get("observation"))
        agent = create_agent(cfg, encoder.state_dim, dev, int(seed))
        agent.load(ckpt_mapped)
        agent.load_training_state(s500["trainer_state_path"].parent, rstate["agent_state"])
    finally:
        env_probe.close()

    probes = PolicyProbes.from_agent(agent, seed, expected_midpoint_steps) if policy_conditioned else None
    probe_rng = np.random.default_rng(20261226 + int(seed))
    probe_states = probe_rng.normal(0.0, 0.25, size=(8, encoder.state_dim)).astype(np.float32)
    det_actions = agent.act_batch(probe_states, deterministic=True)

    batch_size = int(agent.config["batch_size"])
    first_batch = agent.buffer.sample(batch_size)
    first_batch_digest = {
        "batch_size": batch_size,
        "state_mean": float(np.mean(first_batch["state"])),
        "reward_mean": float(np.mean(first_batch["reward"])),
        "first_state_head4": [round(float(x), 7) for x in first_batch["state"][0, :4]],
    }
    before_p = [p.detach().cpu().clone() for p in agent.critic.parameters()]
    upd_before = int(agent.update_count)
    losses = agent.update_from_batch(first_batch)
    upd_after = int(agent.update_count)
    max_param_delta = float(
        max((p.detach().cpu() - b).abs().max().item() for p, b in zip(agent.critic.parameters(), before_p))
    )

    sc = online_cfg["shared_online_capability"]
    anc = build_d1_anchor_split(
        d1_info["d1_npz_path"],
        d1_info["splits_json_path"],
        seed=seed,
        anchor_episode_fraction=float(sc["anchor_episode_fraction"]),
        anchor_split_seed_base=int(sc["anchor_split_seed_base"]),
    )
    smoke_vers_dir = output_dir / "v000_check"
    if smoke_vers_dir.exists():
        shutil.rmtree(smoke_vers_dir)
    updater = OnlineCapabilityUpdater(
        f0_path=f0_path,
        d1_npz_path=d1_info["d1_npz_path"],
        splits_json_path=d1_info["splits_json_path"],
        online_cfg=online_cfg,
        seed=seed,
        device=dev,
        versions_dir=smoke_vers_dir,
        probes=probes,
        expected_f0_sha256=expected_f0_sha,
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

    from Decision import make_selector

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
        "mode": "migration_smoke",
        "experiment_id": "exp03_policy_conditioned" if policy_conditioned else "exp03_error_replay",
        "seed": int(seed),
        "online_coevolution_config_sha256": online_cfg_sha256,
        "runtime_env_fingerprint": collect_runtime_env_fingerprint(str(dev)),
        "cuda_rng_restored": bool(cuda_rng_restored),
        "resumed_step": int(rstate["step"]),
        "update_count_before": upd_before,
        "update_count_after": upd_after,
        "buffer_size": int(len(agent.buffer)),
        "first_batch_digest": first_batch_digest,
        "det_actions_head4": [[round(float(x), 7) for x in row] for row in det_actions[:4]],
        "first_update_critic_loss": float(losses["critic_loss"].item()),
        "first_update_max_abs_delta": max_param_delta,
        "anchor_split_summary": {k: v for k, v in anc["meta"].items() if k != "anchor_episode_ids"},
        "v000_sha256": updater.published_version_sha256,
        **({"probe_sha256": probes.digest, "reference": probes.reference.tolist()} if probes else {}),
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
    manifest_path = out_root / "exp03_manifest.json"
    manifest_sha_path = out_root / "exp03_manifest.sha256"
    config_path = out_root / "exp03_config.json"
    config_sha_path = out_root / "exp03_config.sha256"
    for p in (manifest_path, manifest_sha_path, config_path):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"缺少或非法既有实验 3 清单/配置文件：{p}")
    rec_sha = manifest_sha_path.read_text(encoding="utf-8").strip().split()[0]
    got_sha = sha256_file(manifest_path)
    if rec_sha != got_sha:
        raise RuntimeError(f"exp03_manifest.json SHA256 校验失败：{got_sha} != {rec_sha}")
    got_cfg_sha = sha256_file(config_path)
    if config_sha_path.is_file():
        rec_cfg_sha = config_sha_path.read_text(encoding="utf-8").strip().split()[0]
        if rec_cfg_sha != got_cfg_sha:
            raise RuntimeError(f"exp03_config.json SHA256 校验失败：{got_cfg_sha} != {rec_cfg_sha}")

    old_mf = json.loads(manifest_path.read_text(encoding="utf-8"))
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
    """将 4 份不可变顶层配置/清单原子同步至 Drive 根目录与 manifests/（防中途断线缺失清单）。"""
    names = ("exp03_config.json", "exp03_config.sha256", "exp03_manifest.json", "exp03_manifest.sha256")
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
        out_root / "exp03_config.json",
        out_root / "exp03_config.sha256",
        out_root / "exp03_manifest.json",
        out_root / "exp03_manifest.sha256",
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


def _load_readonly_group_a_evals(
    group_a_root: Path,
    seeds: list[int],
    scene_bindings: dict[str, Any],
    *,
    smoke: bool,
) -> tuple[dict[int, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    ga_root = group_a_root.resolve()
    ga_mf_p = ga_root / "group_a_manifest.json"
    if ga_mf_p.is_symlink() or not ga_mf_p.is_file():
        raise FileNotFoundError(f"缺少本地 Group A 清单：{ga_mf_p}")
    ga_mf_sha = sha256_file(ga_mf_p)
    if not smoke and ga_mf_sha != EXPECTED_GROUP_A_MANIFEST_SHA256:
        raise RuntimeError(f"本地 group_a_manifest.json SHA256 失配：{ga_mf_sha} != {EXPECTED_GROUP_A_MANIFEST_SHA256}")
    a_evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    a_metas: dict[str, Any] = {}
    for s in seeds:
        ed = ga_root / "eval" / "group_a" / f"seed_{s}"
        meta_p = ed / "eval_meta.json"
        if meta_p.is_symlink() or not meta_p.is_file():
            raise FileNotFoundError(f"缺少本地 Group A seed={s} eval_meta.json：{meta_p}")
        meta_raw = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta_raw.get("group") != "A" or meta_raw.get("safestep_enabled") is not False:
            raise RuntimeError(f"Group A seed={s} eval_meta group/safestep 标志失配")
        if meta_raw.get("manifest_sha256") != ga_mf_sha:
            raise RuntimeError(f"Group A seed={s} eval_meta manifest_sha256 失配")
        iid_p = ed / "iid_confirm_320" / "episodes.json"
        cont_p = ed / "continual_dynamic" / "episodes.json"
        if sha256_file(iid_p) != meta_raw.get("iid_episodes_sha256") or sha256_file(cont_p) != meta_raw.get(
            "continual_episodes_sha256"
        ):
            raise RuntimeError(f"Group A seed={s} episodes.json SHA256 失配")
        iid_recs = json.loads(iid_p.read_text(encoding="utf-8"))
        cont_recs = json.loads(cont_p.read_text(encoding="utf-8"))
        from experiments.coevo_benchmark.eval_ablation_suite import _verify_episode_keys

        _verify_episode_keys(iid_recs, cont_recs, scene_bindings, label=f"GroupA[s={s}]")
        a_evals[s] = {"iid_confirm_320": iid_recs, "continual_dynamic": cont_recs}
        a_metas[str(s)] = {
            "controller_ckpt_sha256": meta_raw.get("controller_ckpt_sha256"),
            "f1_ckpt_sha256": meta_raw.get("f1_ckpt_sha256"),
        }
    return a_evals, {"group_a_manifest_sha256": ga_mf_sha, "per_seed": a_metas}


def _load_readonly_exp01_arm_f(
    exp01_root: Path,
    seeds: list[int],
    scene_bindings: dict[str, Any],
    *,
    expected_f0_sha: str,
    expected_total_steps: int,
    expected_critic_updates: int,
    expected_scene_digest: dict[str, Any],
) -> tuple[dict[int, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """严格按已批准实验 1（ccd52111）原生结构只读加载并核验 Arm F（input_bundle.f0_sha256 + 4 字段 scene_bindings）。"""
    e1_root = exp01_root.resolve()
    e1_mf_p = e1_root / "exp01_manifest.json"
    e1_mf_sha_p = e1_root / "exp01_manifest.sha256"
    for p in (e1_mf_p, e1_mf_sha_p):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"缺少实验 1 清单或校验文件：{p}")
    e1_mf_sha = sha256_file(e1_mf_p)
    rec_sha = e1_mf_sha_p.read_text(encoding="utf-8").strip().split()[0]
    if e1_mf_sha != rec_sha:
        raise RuntimeError(f"实验 1 exp01_manifest.json SHA256 与 .sha256 失配：{e1_mf_sha} != {rec_sha}")
    e1_mf = json.loads(e1_mf_p.read_text(encoding="utf-8"))
    if e1_mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"实验 1 physics_version 失配：{e1_mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    e1_f0_sha = (e1_mf.get("input_bundle") or {}).get("f0_sha256")
    if e1_f0_sha != expected_f0_sha:
        raise RuntimeError(f"实验 1 清单 input_bundle.f0_sha256 失配：{e1_f0_sha} != {expected_f0_sha}")
    exp01_scene_digest = {
        "phase3b_manifest_sha256": expected_scene_digest.get("phase3b_manifest_sha256"),
        "num_scene_files": int(expected_scene_digest["num_scene_files"]),
        "iid_sha256": expected_scene_digest["iid_sha256"],
        "continual_tracks": expected_scene_digest["continual_tracks"],
    }
    if e1_mf.get("scene_bindings") != exp01_scene_digest:
        raise RuntimeError(
            f"实验 1 与实验 3 的场景绑定 scene_bindings 不一致：got={e1_mf.get('scene_bindings')} != expected={exp01_scene_digest}"
        )

    f_evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    f_metas: dict[str, Any] = {}
    for s in seeds:
        bd_p = (
            e1_root / "train" / "branch_fixed_1m" / "TD3" / "pi1_finetune"
            / f"branch_fixed_s{s}" / "closed" / f"seed_{s}" / "branch_fixed_done.json"
        )
        if bd_p.is_symlink() or not bd_p.is_file():
            raise FileNotFoundError(f"缺少实验 1 seed={s} branch_fixed_done.json：{bd_p}")
        bd = json.loads(bd_p.read_text(encoding="utf-8"))
        if bd.get("manifest_sha256") != e1_mf_sha:
            raise RuntimeError(f"实验 1 seed={s} branch_fixed_done manifest_sha256 失配")
        if int(bd.get("seed", -999)) != int(s):
            raise RuntimeError(f"实验 1 seed={s} branch_fixed_done seed 失配：{bd.get('seed')}")
        if bd.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError(f"实验 1 seed={s} branch_fixed_done decision_model_sha256 与 F0 失配")
        if int(bd.get("actual_new_env_steps", -1)) != int(expected_total_steps):
            raise RuntimeError(
                f"实验 1 seed={s} 训练步数与实验 3 不一致：{bd.get('actual_new_env_steps')} != {expected_total_steps}"
            )
        if int(bd.get("actual_critic_updates", -1)) != int(expected_critic_updates):
            raise RuntimeError(
                f"实验 1 seed={s} Critic 更新数与实验 3 不一致：{bd.get('actual_critic_updates')} != {expected_critic_updates}"
            )
        recs, meta = load_verified_arm_eval_readonly(
            arm_name="F",
            seed=s,
            eval_dir=e1_root / "eval" / "group_f" / f"seed_{s}",
            expected_manifest_sha=e1_mf_sha,
            expected_controller_sha=str(bd["latest_ckpt_sha256"]),
            expected_capability_sha=expected_f0_sha,
            scene_bindings=scene_bindings,
        )
        f_evals[s] = recs
        f_metas[str(s)] = {
            "controller_ckpt_sha256": meta["controller_ckpt_sha256"],
            "capability_ckpt_sha256": meta["capability_ckpt_sha256"],
        }
    return f_evals, {"exp01_manifest_sha256": e1_mf_sha, "per_seed": f_metas}


def _load_readonly_exp02_arm_r(
    exp02_root: Path,
    seeds: list[int],
    scene_bindings: dict[str, Any],
    *,
    expected_f0_sha: str,
    expected_online_cfg_sha: str,
    expected_anchor_sha_by_seed: dict[int, str],
    expected_total_steps: int,
    expected_critic_updates: int,
    expected_scene_digest: dict[str, Any],
) -> tuple[dict[int, dict[str, list[dict[str, Any]]]], dict[str, Any], dict[int, dict[str, Any]]]:
    """严格按已批准实验 2（84d00e5e）原生契约只读加载 Arm R，校验同种子锚点、F0、配置与场景绑定并返回开销元数据。"""
    e2_root = exp02_root.resolve()
    e2_mf_p = e2_root / "exp02_manifest.json"
    e2_mf_sha_p = e2_root / "exp02_manifest.sha256"
    for p in (e2_mf_p, e2_mf_sha_p):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"缺少实验 2 清单或校验文件：{p}")
    e2_mf_sha = sha256_file(e2_mf_p)
    rec_sha = e2_mf_sha_p.read_text(encoding="utf-8").strip().split()[0]
    if e2_mf_sha != rec_sha:
        raise RuntimeError(f"实验 2 exp02_manifest.json SHA256 与 .sha256 失配：{e2_mf_sha} != {rec_sha}")
    e2_mf = json.loads(e2_mf_p.read_text(encoding="utf-8"))
    if e2_mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"实验 2 physics_version 失配：{e2_mf.get('physics_version')}")
    if e2_mf.get("online_coevolution_config_sha256") != expected_online_cfg_sha:
        raise RuntimeError("实验 2 与实验 3 的 online_coevolution_config_sha256 不一致")
    e2_f0_sha = (e2_mf.get("upstream") or {}).get("f0_sha256")
    if e2_f0_sha != expected_f0_sha:
        raise RuntimeError(f"实验 2 清单 upstream.f0_sha256 失配：{e2_f0_sha} != {expected_f0_sha}")
    if e2_mf.get("scene_bindings") != expected_scene_digest:
        raise RuntimeError(
            f"实验 2 与实验 3 的场景绑定 scene_bindings 不一致：got={e2_mf.get('scene_bindings')} != expected={expected_scene_digest}"
        )

    r_evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    r_metas: dict[str, Any] = {}
    r_overheads: dict[int, dict[str, Any]] = {}
    for s in seeds:
        branch_r_dir = (
            e2_root / "train" / "branch_r_1m" / "TD3" / "pi1_finetune"
            / f"branch_r_1m_s{s}" / "closed" / f"seed_{s}"
        )
        bd_p = branch_r_dir / "branch_r_done.json"
        if bd_p.is_symlink() or not bd_p.is_file():
            raise FileNotFoundError(f"缺少实验 2 seed={s} branch_r_done.json：{bd_p}")
        bd = json.loads(bd_p.read_text(encoding="utf-8"))
        if bd.get("manifest_sha256") != e2_mf_sha:
            raise RuntimeError(f"实验 2 seed={s} branch_r_done manifest_sha256 失配")
        if int(bd.get("seed", -999)) != int(s):
            raise RuntimeError(f"实验 2 seed={s} branch_r_done seed 失配")
        if bd.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError(f"实验 2 seed={s} branch_r_done decision_model_sha256 与 F0 失配")
        if bd.get("anchor_episode_ids_sha256") != expected_anchor_sha_by_seed[s]:
            raise RuntimeError(f"实验 2 与实验 3 seed={s} 锚点划分 SHA256 不一致")
        if int(bd.get("actual_new_env_steps", -1)) != int(expected_total_steps):
            raise RuntimeError(f"实验 2 seed={s} 训练步数与实验 3 不一致")
        if int(bd.get("actual_critic_updates", -1)) != int(expected_critic_updates):
            raise RuntimeError(f"实验 2 seed={s} Critic 更新数与实验 3 不一致")

        ev_dir = e2_root / "eval" / "arm_R" / f"seed_{s}"
        recs, meta = load_verified_arm_eval_readonly(
            arm_name="R",
            seed=s,
            eval_dir=ev_dir,
            expected_manifest_sha=e2_mf_sha,
            expected_controller_sha=str(bd["latest_ckpt_sha256"]),
            expected_capability_sha=expected_f0_sha,
            scene_bindings=scene_bindings,
        )
        bind_p = ev_dir / "arm_r_eval_binding.json"
        if bind_p.is_symlink() or not bind_p.is_file():
            raise FileNotFoundError(f"缺少实验 2 seed={s} arm_r_eval_binding.json：{bind_p}")
        bind = json.loads(bind_p.read_text(encoding="utf-8"))
        if bind.get("online_residual_version_sha256") != bd.get("last_active_version_sha256"):
            raise RuntimeError(f"实验 2 seed={s} Arm R 评估残差版本 SHA256 与 branch_r_done 不一致")
        if bind.get("anchor_episode_ids_sha256") != expected_anchor_sha_by_seed[s]:
            raise RuntimeError(f"实验 2 seed={s} Arm R 评估绑定锚点 SHA256 失配")

        r_evals[s] = recs
        r_metas[str(s)] = {
            "controller_ckpt_sha256": meta["controller_ckpt_sha256"],
            "last_active_version_id": bd.get("last_active_version_id"),
            "last_active_version_sha256": bd.get("last_active_version_sha256"),
            "anchor_episode_ids_sha256": bd.get("anchor_episode_ids_sha256"),
        }
        coev_r_p = branch_r_dir / "coevolution_summary.json"
        coev_r = json.loads(coev_r_p.read_text(encoding="utf-8")) if coev_r_p.is_file() else {}
        tsum_r_p = branch_r_dir / "training_summary.json"
        tsum_r = json.loads(tsum_r_p.read_text(encoding="utf-8")) if tsum_r_p.is_file() else {}
        coev_r_wall = copy.deepcopy(coev_r.get("wall_seconds") or {})
        r_overheads[s] = {
            "train_wall_seconds": _finite_float_or_none(bd.get("wall_seconds")),
            "training_loop_elapsed_seconds": _finite_float_or_none(tsum_r.get("training_elapsed_seconds")),
            "eval_wall_seconds": _finite_float_or_none(meta.get("wall_seconds")),
            "sim_steps": copy.deepcopy(bd.get("sim_steps") or coev_r.get("sim_steps") or None),
            "coevolution_wall_seconds": (
                {
                    "rollout_total": _finite_float_or_none(coev_r_wall.get("rollout_total")),
                    "capability_update_total": _finite_float_or_none(coev_r_wall.get("capability_update_total")),
                    "windows_total": _finite_float_or_none(coev_r_wall.get("windows_total")),
                    "priority_index_total": None,
                }
                if coev_r_wall
                else None
            ),
            "storage_overhead_bytes": _collect_storage_overhead_from_branch_dir(
                branch_r_dir,
                snapshot_state_filename="curriculum_state.pt",
                priority_index_arrays_estimated_bytes=None,
            ),
        }
    return r_evals, {"exp02_manifest_sha256": e2_mf_sha, "per_seed": r_metas}, r_overheads


def _fmt_ms(obj: dict[str, Any] | None, *, scale: float = 1.0, digits: int = 2, signed: bool = False) -> str:
    if not obj or obj.get("mean") is None:
        return "N/A"
    m = float(obj["mean"]) * scale
    sd = obj.get("sd")
    sign = "+" if signed else ""
    if sd is None:
        return f"{m:{sign}.{digits}f}"
    return f"{m:{sign}.{digits}f} ± {float(sd)*scale:.{digits}f}"


def _render_exp03_markdown(report: dict[str, Any]) -> str:
    arm = report.get("deploy_arm", "P")
    lines = [
        f"# 实验 3 {arm} 汇总报告（SafeStep OFF）",
        "",
        f"- `run_id`: `{report['run_id']}`",
        f"- `manifest_sha256`: `{report['manifest_sha256']}`",
        f"- `config_sha256`: `{report['config_sha256']}`",
        f"- `online_coevolution_config_sha256`: `{report['online_coevolution_config_sha256']}`",
        f"- `seeds`: `{report['seeds']}` | `smoke`: `{report['smoke']}`",
        "",
    ]
    p_sum = (report.get("arms_summary") or {}).get(arm)
    if p_sum:
        bs = p_sum.get("by_scene") or {}
        lines.extend(
            [
                f"## Arm {arm} 总体与分场景指标（均值 ± 样本标准差）",
                "",
                "| 场景 | CF-SR (%) | CR (%) | Dmg | SR (%) | PL (m) | EC (N·s) |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for sname, sdata in bs.items():
            m = sdata.get("metrics") or {}
            lines.append(
                f"| {sname} | {_fmt_ms(m.get('cf_sr'))} | "
                f"{_fmt_ms(m.get('cr'))} | "
                f"{_fmt_ms(m.get('dmg'), digits=4)} | "
                f"{_fmt_ms(m.get('sr'))} | "
                f"{_fmt_ms(m.get('pl'))} | {_fmt_ms(m.get('ec'), digits=1)} |"
            )
        lines.append("")

    paired = report.get("paired_comparisons") or {}
    if paired:
        lines.extend(["## 配对比较摘要（IID / Continual）", ""])
        lines.append("| 对比 | 套件 | ΔCF-SR (pp) | ΔCR (pp) | ΔDmg | 共同成功 ΔPL (m) | 共同成功 ΔEC (N·s) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for k, cmp_obj in paired.items():
            bs = cmp_obj.get("by_scene") or {}
            for sname in ("iid_confirm_320", "continual_dynamic"):
                if sname not in bs:
                    continue
                d = bs[sname].get("deltas") or {}
                lines.append(
                    f"| {k} | {sname} | {_fmt_ms(d.get('cf_sr'), signed=True)} | "
                    f"{_fmt_ms(d.get('cr'), signed=True)} | "
                    f"{_fmt_ms(d.get('dmg'), digits=4, signed=True)} | "
                    f"{_fmt_ms(bs[sname].get('common_success_pl_delta'), signed=True)} | "
                    f"{_fmt_ms(bs[sname].get('common_success_ec_delta'), digits=1, signed=True)} |"
                )
        lines.append("")

    unseen_miss = report.get("unseen_miss_diagnostics") or {}
    if unseen_miss:
        lines.extend(
            [
                "## 未见评估场景可归属撞损航段漏报代理与回合参考（SafeStep OFF，跨臂统一门控）",
                "",
                "> 注：航段级指标仅覆盖可时间归属的 `damage_events` 撞损代理（不含无时间戳零损撞墙与已访全点后的返航歧义末段）；"
                "回合级列已如实命名，不作为首跳或航段漏报。",
                "",
                "| 臂 | 套件 | 可归属航段撞损漏报率·双门 (%) | 首段撞损漏报率·双门 (%) | 航段撞损漏报率·UCB≤0.25 (%) | 初始选点可行且整回合事故率·双门 (%) | 均值 p_coll_ucb |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for arm_k, um in unseen_miss.items():
            bs = um.get("by_scene") or {}
            for sname in ("iid_confirm_320", "continual_dynamic"):
                if sname not in bs:
                    continue
                m = bs[sname].get("metrics") or {}
                lines.append(
                    f"| {arm_k} | {sname} | {_fmt_ms(m.get('leg_damage_miss_rate_dual'), scale=100.0)} | "
                    f"{_fmt_ms(m.get('first_hop_damage_miss_rate_dual'), scale=100.0)} | "
                    f"{_fmt_ms(m.get('leg_damage_miss_rate_ucb'), scale=100.0)} | "
                    f"{_fmt_ms(m.get('init_decision_feasible_and_episode_accident_rate_dual'), scale=100.0)} | "
                    f"{_fmt_ms(m.get('mean_p_coll_ucb'), digits=4)} |"
                )
        lines.append("")

    paired_miss = report.get("paired_unseen_miss_deltas") or {}
    if paired_miss:
        lines.extend(
            [
                "## 未见场景配对撞损漏报代理差值（跨臂同口径，缺项列 N/A）",
                "",
                "| 对比 | 套件 | Δ可归属航段撞损漏报·双门 (%) | Δ首段撞损漏报·双门 (%) | Δ航段撞损漏报·UCB≤0.25 (%) | Δ均值 p_coll_ucb |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for pk, pm in paired_miss.items():
            bs = pm.get("by_scene") or {}
            for sname in ("iid_confirm_320", "continual_dynamic"):
                if sname not in bs:
                    continue
                d = bs[sname].get("deltas") or {}
                lines.append(
                    f"| {pk} | {sname} | {_fmt_ms(d.get('leg_damage_miss_rate_dual'), scale=100.0, signed=True)} | "
                    f"{_fmt_ms(d.get('first_hop_damage_miss_rate_dual'), scale=100.0, signed=True)} | "
                    f"{_fmt_ms(d.get('leg_damage_miss_rate_ucb'), scale=100.0, signed=True)} | "
                    f"{_fmt_ms(d.get('mean_p_coll_ucb'), digits=4, signed=True)} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_exp03(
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
    midpoint_steps: int = SHARED_MIDPOINT_STEPS,
    total_steps: int = FULL_BUDGET_STEPS,
    snapshot_every: int = 50_000,
    drive_sync_dir: str | Path | None = None,
    local_group_a_root: str | Path | None = None,
    local_exp01_root: str | Path | None = None,
    local_exp02_root: str | Path | None = None,
    local_p_root: str | Path | None = None,
    policy_conditioned: bool = False,
    _read_p_only: bool = False,
    resume: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """实验 3 主入口：支持 export_config / migration_smoke / train / eval / all / aggregate。"""
    t_all = time.perf_counter()
    if mode not in ("export_config", "migration_smoke", "train", "eval", "all", "aggregate"):
        raise ValueError(f"不支持的 mode：{mode}")

    online_cfg, online_cfg_sha, _ = load_online_coevolution_config(online_config_path)

    arm = "P-PC" if policy_conditioned else "P"
    if _read_p_only and (mode != "aggregate" or policy_conditioned):
        raise ValueError("历史 P 仅可只读加载")
    if local_p_root is not None and (mode != "aggregate" or not policy_conditioned):
        raise ValueError("--local-p-root 仅供 P-PC 本地配对汇总")
    if policy_conditioned and output_root is None and mode != "export_config":
        raise ValueError("P-PC 必须显式指定独立输出目录")
    if mode == "export_config":
        cfg_dict = build_exp03_config_dict(
            online_cfg=online_cfg,
            online_cfg_sha256=online_cfg_sha,
            smoke=smoke,
            num_envs=num_envs,
            midpoint_steps=midpoint_steps,
            total_steps=total_steps,
            snapshot_every=snapshot_every,
            f0_sha256=EXPECTED_PURE_F0_SHA256,
            policy_conditioned=policy_conditioned,
        )
        cfg_sha = _canonical_json_sha256(cfg_dict)
        if output_root is not None:
            od = project_path(output_root).resolve()
            od.mkdir(parents=True, exist_ok=True)
            cp = od / "exp03_config.json"
            if (od / "exp03_manifest.json").exists() or (cp.exists() and sha256_file(cp) != cfg_sha):
                raise FileExistsError(f"拒绝覆盖已有实验配置：{cp}")
            atomic_write_json(cp, cfg_dict)
            atomic_write_text(od / "exp03_config.sha256", f"{cfg_sha}  {cp.name}\n")
        return {
            "mode": "export_config",
            "config_sha256": cfg_sha,
            "online_coevolution_config_sha256": online_cfg_sha,
            "config": cfg_dict,
        }

    seed_seq = [int(s) for s in seeds]
    if not seed_seq or len(set(seed_seq)) != len(seed_seq):
        raise ValueError(f"seeds 必须非空且互异：{seed_seq}")

    formal_default_res = project_path(DEFAULT_EXP03_OUT_ROOT).resolve()
    if output_root is None:
        out_root = project_path(DEFAULT_EXP03_SMOKE_OUT_ROOT if smoke else DEFAULT_EXP03_OUT_ROOT).resolve()
    else:
        out_root = project_path(output_root).resolve()
    if smoke and out_root == formal_default_res:
        raise ValueError(f"--smoke 严禁写入正式实验目录：{formal_default_res}")

    in_root = project_path(input_root).resolve()
    in_mf_p = project_path(input_manifest).resolve() if input_manifest is not None else None
    mapper = _build_input_mapper(in_root, in_mf_p, smoke=smoke)
    drive_root = Path(drive_sync_dir).resolve() if drive_sync_dir is not None else None
    eff_run_id = run_id or _default_run_id(mode, seed_seq, smoke)

    if smoke:
        expected_ga_sha = None
        f0_p = mapper.resolve_relpath(REL_F0_CKPT, expect_file=True, verify_hash=True)
        f0_sha = sha256_file(f0_p)
        val_suite_p = mapper.resolve_relpath(REL_VAL_SUITE, expect_file=True, verify_hash=True)
        smoke_bind_path = in_root / "_smoke_scene_bindings.json"
        if smoke_bind_path.is_file():
            scene_bindings = json.loads(smoke_bind_path.read_text(encoding="utf-8"))
        else:
            scene_bindings = _create_smoke_scenes(out_root / "_smoke_scenes")["scene_bindings"]
    else:
        expected_ga_sha = EXPECTED_GROUP_A_MANIFEST_SHA256
        ga_mf_p = mapper.resolve_relpath(REL_GROUP_A_MANIFEST, expect_file=True, verify_hash=True)
        if sha256_file(ga_mf_p) != EXPECTED_GROUP_A_MANIFEST_SHA256:
            raise RuntimeError("输入包内 group_a_manifest.json SHA256 与预期不符")
        f0_p = mapper.resolve_relpath(REL_F0_CKPT, expect_file=True, verify_hash=True)
        f0_sha = sha256_file(f0_p)
        if f0_sha != EXPECTED_PURE_F0_SHA256:
            raise RuntimeError(f"纯净初始 F0 SHA256 失配（禁止使用 CFM_step0）：{f0_sha} != {EXPECTED_PURE_F0_SHA256}")
        val_suite_p = mapper.resolve_relpath(REL_VAL_SUITE, expect_file=True, verify_hash=True)
        p3b_mp = mapper.resolve_relpath(REL_PHASE3B_MANIFEST, expect_file=True, verify_hash=True)
        confirm_root = mapper.resolve_relpath(REL_CONFIRM_SCENE_ROOT, expect_file=False)
        scene_bindings = load_and_verify_confirm_v3_bindings_from_root(confirm_root, p3b_mp)

    exp03_config = build_exp03_config_dict(
        online_cfg=online_cfg,
        online_cfg_sha256=online_cfg_sha,
        smoke=smoke,
        num_envs=num_envs,
        midpoint_steps=midpoint_steps,
        total_steps=total_steps,
        snapshot_every=snapshot_every,
        f0_sha256=f0_sha,
        policy_conditioned=policy_conditioned,
    )
    config_sha = _canonical_json_sha256(exp03_config)
    hp = exp03_config["hyperparams"]
    eff_midpoint_steps = int(hp["midpoint_steps"])
    eff_total_steps = int(hp["total_steps"])
    eff_num_envs = int(hp["num_envs"])
    eff_snap_every = int(hp["snapshot_every"])
    exp_mid_updates = int(hp["expected_midpoint_critic_updates"])
    exp_tot_updates = int(hp["expected_total_critic_updates"])
    eff_triggers = [int(x) for x in hp["trigger_steps"]]
    eff_win_budget = int(hp["window_sim_step_budget"])
    eff_max_seed_sim = int(
        eff_win_budget * len(eff_triggers)
        if smoke
        else online_cfg["shared_online_capability"]["max_seed_sim_steps"]
    )

    if mode == "migration_smoke":
        out_root.mkdir(parents=True, exist_ok=True)
        per_seed_smoke = {}
        for s in seed_seq:
            per_seed_smoke[str(s)] = run_migration_smoke(
                mapper=mapper,
                seed=s,
                f0_path=f0_p,
                val_suite_path=val_suite_p,
                online_cfg=online_cfg,
                online_cfg_sha256=online_cfg_sha,
                output_dir=out_root / "migration_smoke" / eff_run_id,
                device=device,
                policy_conditioned=policy_conditioned,
                expected_midpoint_steps=eff_midpoint_steps,
                expected_midpoint_updates=exp_mid_updates,
                expected_group_a_manifest_sha=expected_ga_sha,
                expected_f0_sha=f0_sha,
            )
        return {
            "mode": "migration_smoke",
            "run_id": eff_run_id,
            "config_sha256": config_sha,
            "online_coevolution_config_sha256": online_cfg_sha,
            "seeds": seed_seq,
            "per_seed": per_seed_smoke,
        }

    s500_by_seed: dict[int, dict[str, Any]] = {}
    d1_by_seed: dict[int, dict[str, Any]] = {}
    anchor_sha_by_seed: dict[int, str] = {}
    sc_cfg = online_cfg["shared_online_capability"]
    for s in seed_seq:
        s500_by_seed[s] = _verify_shared_500k_seed_inputs(
            mapper,
            s,
            expected_group_a_manifest_sha=expected_ga_sha,
            expected_midpoint_steps=eff_midpoint_steps,
            expected_midpoint_updates=exp_mid_updates,
            expected_f0_sha=f0_sha,
        )
        d1_by_seed[s] = _verify_seed_d1_inputs(
            mapper,
            s,
            expected_group_a_manifest_sha=expected_ga_sha,
            expected_s500_ckpt_sha=s500_by_seed[s]["latest_ckpt_sha256"],
        )
        anc_split = build_d1_anchor_split(
            d1_by_seed[s]["d1_npz_path"],
            d1_by_seed[s]["splits_json_path"],
            seed=s,
            anchor_episode_fraction=float(sc_cfg["anchor_episode_fraction"]),
            anchor_split_seed_base=int(sc_cfg["anchor_split_seed_base"]),
        )
        anchor_sha_by_seed[s] = str(anc_split["meta"]["anchor_episode_ids_sha256"])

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
    manifest_path = out_root / "exp03_manifest.json"
    manifest_sha_path = out_root / "exp03_manifest.sha256"
    config_path = out_root / "exp03_config.json"
    config_sha_path = out_root / "exp03_config.sha256"

    if mode == "aggregate":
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
    elif resume:
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"--resume 要求既有且完整的 exp03_manifest.json，禁止在缺失清单时新建或覆盖：{manifest_path}"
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
        if manifest_path.exists():
            raise FileExistsError(
                f"输出目录已存在 exp03_manifest.json（严禁无 --resume 覆盖）：{manifest_path}"
            )
        if out_root.exists():
            existing_entries = [
                p.name for p in out_root.iterdir()
                if not (smoke and p.name == "_smoke_scenes")
            ]
            if existing_entries:
                raise FileExistsError(
                    f"输出目录非空且缺少 exp03_manifest.json（已有 {existing_entries[:5]}），"
                    f"严禁在残留目录上新建覆盖；请核实原进程并按 §8.5 使用全新 output_root / run_id：{out_root}"
                )
        if drive_root is not None and drive_root.exists():
            existing_drive = [p.name for p in drive_root.iterdir()]
            if existing_drive:
                raise FileExistsError(
                    f"Drive 目标目录非空（已有 {existing_drive[:5]}），严禁无 --resume 覆盖；"
                    f"请按 §8.5 使用新目录：{drive_root}"
                )
        out_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(config_path, exp03_config)
        if sha256_file(config_path) != config_sha:
            raise RuntimeError("内部错误：exp03_config.json 落盘 SHA256 与规范哈希不一致")
        atomic_write_text(config_sha_path, f"{config_sha}  {config_path.name}\n")

        manifest = {
            "experiment_id": "exp03_policy_conditioned" if policy_conditioned else "exp03_error_replay",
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
            "input_bundle": {
                "input_id": mapper.input_id,
                "manifest_sha256": mapper.manifest_sha256,
                "original_root": mapper.original_root.as_posix(),
                "mapped_root": str(mapper.mapped_root),
            },
            "upstream": {
                "f0_relpath": REL_F0_CKPT,
                "f0_sha256": f0_sha,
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
            _sync_top_level_manifests_to_drive(out_root, drive_root, eff_run_id)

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
    arm_p_evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    seed_ledgers: dict[str, Any] = {}

    # === 阶段 1：训练（500k → 1M 漏报优先经验回放 + 共享在线残差更新） ===
    for s in seed_seq:
        branch_root = out_root / "train" / "branch_p_1m"
        branch_dir = branch_root / "TD3" / "pi1_finetune" / f"branch_p_1m_s{s}" / "closed" / f"seed_{s}"
        marker_p = branch_dir / "branch_p_done.json"
        s500 = s500_by_seed[s]
        d1_info = d1_by_seed[s]
        branch_env_seed = int(s + POST_BRANCH_ENV_SEED_OFFSET)

        if mode in ("train", "all"):
            if resume and marker_p.is_file():
                ledger = _verify_branch_p_run_portable(
                    branch_dir,
                    expected_seed=s,
                    expected_manifest_sha=manifest_sha,
                    expected_config_sha=config_sha,
                    expected_online_cfg_sha=online_cfg_sha,
                    expected_total_steps=eff_total_steps,
                    expected_critic_updates=exp_tot_updates,
                    expected_f0_sha=f0_sha,
                    expected_f0_relpath=REL_F0_CKPT,
                    expected_env_base_seed=branch_env_seed,
                    expected_num_envs=eff_num_envs,
                    expected_resume_dir_relpath=s500["dir_relpath"],
                    expected_resumed_from_step=eff_midpoint_steps,
                    expected_resume_ckpt_sha256=s500["latest_ckpt_sha256"],
                    expected_resume_buffer_sha256=s500["buffer_npz_sha256"],
                    expected_d1_sha256=d1_info["d1_npz_sha256"],
                    expected_splits_sha256=d1_info["splits_json_sha256"],
                    expected_anchor_ids_sha256=anchor_sha_by_seed[s],
                    expected_max_seed_sim_steps=eff_max_seed_sim,
                    trusted_input_roots=trusted_input_roots,
                    require_done_marker=True,
                )
                print(f"[Exp03:Train] Resume verified complete seed={s}", flush=True)
            else:
                if branch_dir.exists():
                    raise FileExistsError(
                        f"检测到已存在且未完成（缺少 branch_p_done.json）的 branch_p_1m 目录，严禁原地删除覆盖：{branch_dir}。"
                        "请先按 §8.5 确认原进程是否仍在运行并保留既有日志与快照；如需重跑请使用全新 output_root / run_id 从 shared_500k 隔离重启。"
                    )

                cfg = build_ablation_td3_config(
                    stage_label=f"branch_p_1m_s{s}",
                    seed=s,
                    cfm_ckpt=f0_p,
                    val_suite_path=val_suite_p,
                    output_root=branch_root,
                    total_timesteps=eff_total_steps,
                    device=device,
                    num_envs=eff_num_envs,
                    env_seed_override=branch_env_seed,
                    smoke=smoke,
                )
                if smoke:
                    cfg["algorithm"]["batch_size"] = int(hp["batch_size"])
                # 实验 3 训练与验证均关闭规划遗憾与在线偏置校准
                cfg["decision"]["record_regret"] = False
                cfg["decision"]["enable_online_calibration"] = False
                cfg["validation_decision"]["record_regret"] = False
                cfg["validation_decision"]["enable_online_calibration"] = False

                seed_mapper = mapper.to_dict(
                    subset_relpaths=[
                        f"{s500['dir_relpath']}/models/latest.pt",
                        f"{s500['dir_relpath']}/resume_state/trainer_state.pt",
                        f"{s500['dir_relpath']}/resume_state/replay_buffer.npz",
                        f"{s500['dir_relpath']}/config.json",
                        f"{s500['dir_relpath']}/training_summary.json",
                        f"{s500['dir_relpath']}/shared_500k_done.json",
                    ]
                )

                hook = ErrorReplayHook(
                    policy_conditioned=policy_conditioned,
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
                            "experiment": exp03_config["experiment_id"],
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

                t_tr0 = time.perf_counter()
                run_trainer(
                    cfg,
                    "closed",
                    s,
                    run_id=f"branch_p_1m_s{s}",
                    device=device,
                    save_resume_state=False,
                    resume_from=s500["dir_path"],
                    resume_path_mapper=seed_mapper,
                    diagnostic_snapshot_every=eff_snap_every,
                    snapshot_callback=_on_snapshot,
                    coevolution_hook=hook,
                )
                tr_wall = float(time.perf_counter() - t_tr0)

                ledger = _verify_branch_p_run_portable(
                    branch_dir,
                    expected_seed=s,
                    expected_manifest_sha=manifest_sha,
                    expected_config_sha=config_sha,
                    expected_online_cfg_sha=online_cfg_sha,
                    expected_total_steps=eff_total_steps,
                    expected_critic_updates=exp_tot_updates,
                    expected_f0_sha=f0_sha,
                    expected_f0_relpath=REL_F0_CKPT,
                    expected_env_base_seed=branch_env_seed,
                    expected_num_envs=eff_num_envs,
                    expected_resume_dir_relpath=s500["dir_relpath"],
                    expected_resumed_from_step=eff_midpoint_steps,
                    expected_resume_ckpt_sha256=s500["latest_ckpt_sha256"],
                    expected_resume_buffer_sha256=s500["buffer_npz_sha256"],
                    expected_d1_sha256=d1_info["d1_npz_sha256"],
                    expected_splits_sha256=d1_info["splits_json_sha256"],
                    expected_anchor_ids_sha256=anchor_sha_by_seed[s],
                    expected_max_seed_sim_steps=eff_max_seed_sim,
                    trusted_input_roots=trusted_input_roots,
                    require_done_marker=False,
                )
                coev_s = ledger["coevolution"]
                done_payload = {
                    "seed": int(s),
                    "run_id": eff_run_id,
                    "manifest_sha256": manifest_sha,
                    "config_sha256": config_sha,
                    "online_coevolution_config_sha256": online_cfg_sha,
                    "latest_ckpt_sha256": ledger["latest_ckpt_sha256"],
                    "best_ckpt_sha256": ledger["best_ckpt_sha256"],
                    "decision_model_relpath": REL_F0_CKPT,
                    "decision_model_sha256": f0_sha,
                    "d1_npz_relpath": d1_info["d1_npz_relpath"],
                    "d1_npz_sha256": d1_info["d1_npz_sha256"],
                    "d1_splits_relpath": d1_info["splits_json_relpath"],
                    "d1_splits_sha256": d1_info["splits_json_sha256"],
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
                    "resume_source_portable": ledger["resume_source_portable"],
                    "sim_steps": coev_s["sim_steps"],
                    "error_replay_diagnostics": coev_s["error_replay_diagnostics"],
                    "td3_priority_sampling": coev_s["td3_priority_sampling"],
                    "activation_diagnostics": coev_s["activation_diagnostics"],
                    "storage_overhead_bytes": coev_s["storage_overhead_bytes"],
                    "wall_seconds": tr_wall,
                }
                atomic_write_json(marker_p, done_payload)
                ledger["train_wall_seconds"] = float(tr_wall)
                if drive_root is not None:
                    sync_batch_to_drive_atomic(
                        branch_dir,
                        drive_root / "train" / "branch_p_1m" / "TD3" / "pi1_finetune"
                        / f"branch_p_1m_s{s}" / "closed" / f"seed_{s}",
                        batch_meta={
                            "experiment": exp03_config["experiment_id"],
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
            ledger = _verify_branch_p_run_portable(
                branch_dir,
                expected_seed=s,
                expected_manifest_sha=manifest_sha,
                expected_config_sha=config_sha,
                expected_online_cfg_sha=online_cfg_sha,
                expected_total_steps=eff_total_steps,
                expected_critic_updates=exp_tot_updates,
                expected_f0_sha=f0_sha,
                expected_f0_relpath=REL_F0_CKPT,
                expected_env_base_seed=branch_env_seed,
                expected_num_envs=eff_num_envs,
                expected_resume_dir_relpath=s500["dir_relpath"],
                expected_resumed_from_step=eff_midpoint_steps,
                expected_resume_ckpt_sha256=s500["latest_ckpt_sha256"],
                expected_resume_buffer_sha256=s500["buffer_npz_sha256"],
                expected_d1_sha256=d1_info["d1_npz_sha256"],
                expected_splits_sha256=d1_info["splits_json_sha256"],
                expected_anchor_ids_sha256=anchor_sha_by_seed[s],
                expected_max_seed_sim_steps=eff_max_seed_sim,
                trusted_input_roots=trusted_input_roots,
                require_done_marker=True,
            )

        if policy_conditioned:
            ledger["probe_sha256"] = verify_policy_binding(
                branch_dir / "online_capability" / "policy_probes.pt", ledger["last_active_version_path"],
                s, eff_midpoint_steps, ledger["coevolution"]["updater"]["window_reports"])
        branch_ledgers[s] = ledger
        seed_ledgers[str(s)] = {
            "branch_p_1m": {k: v for k, v in ledger.items() if k != "coevolution"},
            "coevolution_summary": ledger["coevolution"],
        }

    # === 阶段 2：部署评估 Arm P（仅 eval / all 执行；aggregate 严格只读加载） ===
    if mode in ("eval", "all", "aggregate"):
        for s in seed_seq:
            bl = branch_ledgers[s]
            eval_dir_p = out_root / "eval" / f"arm_{arm}" / f"seed_{s}"
            if mode == "aggregate":
                recs_p, meta_p = load_verified_arm_eval_readonly(
                    arm_name=arm,
                    seed=s,
                    eval_dir=eval_dir_p,
                    expected_manifest_sha=manifest_sha,
                    expected_controller_sha=bl["latest_ckpt_sha256"],
                    expected_capability_sha=f0_sha,
                    scene_bindings=scene_bindings,
                )
            else:
                dec_p = make_coevo_decision_config(
                    "coevo_cfm",
                    f0_p,
                    device=device,
                    replan_mode="closed_loop",
                    enable_midleg_replan=False,
                    enable_online_calibration=False,
                    enable_nearfield_stress=False,
                    seed=0,
                )
                dec_p["online_residual_path"] = str(Path(bl["last_active_version_path"]).resolve())
                dec_p["record_regret"] = False
                drive_ev = (drive_root / "eval" / f"arm_{arm}" / f"seed_{s}") if drive_root is not None else None
                recs_p, meta_p = evaluate_arm_seed(
                    arm_name=arm,
                    seed=s,
                    controller_ckpt=Path(bl["latest_ckpt"]),
                    capability_ckpt=f0_p,
                    scene_bindings=scene_bindings,
                    eval_dir=eval_dir_p,
                    manifest_sha=manifest_sha,
                    device=device,
                    resume=resume,
                    decision_config_override=dec_p,
                    drive_eval_sync_dir=drive_ev,
                )
                bind_payload = {
                    "arm": arm,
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
                atomic_write_json(eval_dir_p / "arm_p_eval_binding.json", bind_payload)
                if drive_ev is not None:
                    sync_batch_to_drive_atomic(
                        eval_dir_p,
                        drive_ev,
                        batch_meta={"arm": arm, "seed": int(s), "status": "complete_with_binding"},
                    )

            bind_verified = _verify_arm_p_eval_binding_readonly(
                eval_dir_p,
                recs_p,
                meta_p,
                seed=s,
                expected_version_id=bl["last_active_version_id"],
                expected_version_relpath=bl["last_active_version_relpath"],
                expected_version_sha256=bl["last_active_version_sha256"],
                expected_online_cfg_sha256=online_cfg_sha,
                expected_anchor_ids_sha256=bl["anchor_episode_ids_sha256"],
            )
            arm_p_evals[s] = recs_p
            seed_ledgers[str(s)][f"arm_{arm}_eval"] = {
                "wall_seconds": meta_p.get("wall_seconds"),
                "binding": bind_verified,
            }

    if _read_p_only:
        # 复用 P 的训练及评估溯源校验，在写报告之前返回，历史目录完全只读。
        return {"episodes": arm_p_evals, "manifest_sha256": manifest_sha, "config_sha256": config_sha}

    # === 阶段 3：汇总、未见场景漏报变化与跨分支严格只读配对比较 ===
    arms_summary: dict[str, Any] = {}
    paired_comparisons: dict[str, Any] = {}
    external_bindings: dict[str, Any] = {}
    unseen_miss_diagnostics: dict[str, Any] = {}
    paired_unseen_miss_deltas: dict[str, Any] = {}
    overhead_comparison: dict[str, Any] = {}

    if arm_p_evals:
        arms_summary[arm] = compute_arm_summary(arm_p_evals, seed_seq, smoke=smoke)
        unseen_miss_diagnostics[arm] = compute_unseen_miss_diagnostics(arm_p_evals, seed_seq)

        # 单列实验 3 时间、存储与额外仿真开销（与 Arm R 严格同口径：外层 branch_*_done.wall_seconds、内层 training_elapsed_seconds、缺失记 None）
        p_overhead_per_seed: dict[str, Any] = {}
        for s in seed_seq:
            coev_p = branch_ledgers[s]["coevolution"]
            p_branch_dir = Path(branch_ledgers[s]["run_dir"])
            p_coev_wall = copy.deepcopy(coev_p.get("wall_seconds") or {})
            p_est_arr = (coev_p.get("storage_overhead_bytes") or {}).get("priority_index_arrays_bytes")
            p_overhead_per_seed[f"seed_{s}"] = {
                "train_wall_seconds": _finite_float_or_none(branch_ledgers[s].get("train_wall_seconds")),
                "training_loop_elapsed_seconds": _finite_float_or_none(
                    branch_ledgers[s].get("training_loop_elapsed_seconds")
                ),
                "eval_wall_seconds": _finite_float_or_none(seed_ledgers[str(s)][f"arm_{arm}_eval"].get("wall_seconds")),
                "sim_steps": copy.deepcopy(coev_p.get("sim_steps")),
                "coevolution_wall_seconds": (
                    {
                        "rollout_total": _finite_float_or_none(p_coev_wall.get("rollout_total")),
                        "capability_update_total": _finite_float_or_none(p_coev_wall.get("capability_update_total")),
                        "windows_total": _finite_float_or_none(p_coev_wall.get("windows_total")),
                        "priority_index_total": _finite_float_or_none(p_coev_wall.get("priority_index_total")),
                    }
                    if p_coev_wall
                    else None
                ),
                "storage_overhead_bytes": _collect_storage_overhead_from_branch_dir(
                    p_branch_dir,
                    snapshot_state_filename="priority_index_state.pt",
                    priority_index_arrays_estimated_bytes=p_est_arr,
                ),
            }
        overhead_comparison[arm] = p_overhead_per_seed
        if local_p_root is not None:
            original = run_exp03(
                mode="aggregate", input_root=in_root, input_manifest=in_mf_p, output_root=local_p_root,
                online_config_path=online_config_path, seeds=seed_seq, device="cpu", num_envs=num_envs,
                midpoint_steps=midpoint_steps, total_steps=total_steps, snapshot_every=snapshot_every,
                smoke=smoke, _read_p_only=True,
            )
            control = original.pop("episodes")
            external_bindings["original_P"] = original
            arms_summary["P"] = compute_arm_summary(control, seed_seq, smoke=smoke)
            paired_comparisons["P-PC_minus_P"] = compute_paired_comparison(
                arm_p_evals, control, seed_seq, label_first=arm, label_second="P")
            unseen_miss_diagnostics["P"] = compute_unseen_miss_diagnostics(control, seed_seq)
            paired_unseen_miss_deltas["P-PC_minus_P"] = compute_paired_unseen_miss_deltas(
                unseen_miss_diagnostics[arm], unseen_miss_diagnostics["P"], seed_seq, pair_label="P-PC - P")

        if local_exp01_root is not None:
            f_evals, f_bind = _load_readonly_exp01_arm_f(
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
            paired_comparisons[f"{arm}_minus_F"] = compute_paired_comparison(
                arm_p_evals, f_evals, seed_seq, label_first=arm, label_second="F"
            )
            unseen_miss_diagnostics["F"] = compute_unseen_miss_diagnostics(f_evals, seed_seq)
            paired_unseen_miss_deltas[f"{arm}_minus_F"] = compute_paired_unseen_miss_deltas(
                unseen_miss_diagnostics[arm], unseen_miss_diagnostics["F"], seed_seq, pair_label=f"{arm} - F"
            )

        if local_group_a_root is not None:
            a_evals, a_bind = _load_readonly_group_a_evals(
                project_path(local_group_a_root), seed_seq, scene_bindings, smoke=smoke
            )
            external_bindings["group_a"] = a_bind
            arms_summary["A"] = compute_arm_summary(a_evals, seed_seq, smoke=smoke)
            paired_comparisons[f"{arm}_minus_A"] = compute_paired_comparison(
                arm_p_evals, a_evals, seed_seq, label_first=arm, label_second="A"
            )
            unseen_miss_diagnostics["A"] = compute_unseen_miss_diagnostics(a_evals, seed_seq)
            paired_unseen_miss_deltas[f"{arm}_minus_A"] = compute_paired_unseen_miss_deltas(
                unseen_miss_diagnostics[arm], unseen_miss_diagnostics["A"], seed_seq, pair_label=f"{arm} - A"
            )

        if local_exp02_root is not None:
            r_evals, r_bind, r_overheads = _load_readonly_exp02_arm_r(
                project_path(local_exp02_root),
                seed_seq,
                scene_bindings,
                expected_f0_sha=f0_sha,
                expected_online_cfg_sha=online_cfg_sha,
                expected_anchor_sha_by_seed=anchor_sha_by_seed,
                expected_total_steps=eff_total_steps,
                expected_critic_updates=exp_tot_updates,
                expected_scene_digest=scene_digest,
            )
            external_bindings["exp02_arm_R"] = r_bind
            arms_summary["R"] = compute_arm_summary(r_evals, seed_seq, smoke=smoke)
            # 按 §1 口径报告 R − P（方向：R 减 P）
            paired_comparisons[f"R_minus_{arm}"] = compute_paired_comparison(
                r_evals, arm_p_evals, seed_seq, label_first="R", label_second=arm
            )
            unseen_miss_diagnostics["R"] = compute_unseen_miss_diagnostics(r_evals, seed_seq)
            paired_unseen_miss_deltas[f"R_minus_{arm}"] = compute_paired_unseen_miss_deltas(
                unseen_miss_diagnostics["R"], unseen_miss_diagnostics[arm], seed_seq, pair_label=f"R - {arm}"
            )
            overhead_comparison["R"] = {f"seed_{s}": r_overheads[s] for s in seed_seq}
            # 同口径 R - P 开销差值（任一臂缺失字段记 None，绝不以 0 代替缺失）
            rp_ov_deltas: dict[str, Any] = {}
            for metric_name, getter in (
                ("train_wall_seconds", lambda o: o.get("train_wall_seconds")),
                ("training_loop_elapsed_seconds", lambda o: o.get("training_loop_elapsed_seconds")),
                ("eval_wall_seconds", lambda o: o.get("eval_wall_seconds")),
                ("sim_steps_total_used", lambda o: (o.get("sim_steps") or {}).get("total_used")),
                ("versions_dir_disk_bytes", lambda o: (o.get("storage_overhead_bytes") or {}).get("versions_dir_disk_bytes")),
                (
                    "latest_snapshot_state_file_bytes",
                    lambda o: (o.get("storage_overhead_bytes") or {}).get("latest_snapshot_state_file_bytes"),
                ),
            ):
                diffs = []
                for s in seed_seq:
                    vr = _finite_float_or_none(getter(r_overheads[s]))
                    vp = _finite_float_or_none(getter(p_overhead_per_seed[f"seed_{s}"]))
                    if vr is None or vp is None:
                        diffs = []
                        break
                    diffs.append(vr - vp)
                rp_ov_deltas[metric_name] = _mean_sd(diffs) if len(diffs) == len(seed_seq) else None
            overhead_comparison[f"R_minus_{arm}_deltas"] = rp_ov_deltas

    report: dict[str, Any] = {
        "experiment_id": "exp03_policy_conditioned" if policy_conditioned else "exp03_error_replay",
        "run_id": eff_run_id,
        "mode": mode,
        "manifest_sha256": manifest_sha,
        "config_sha256": config_sha,
        "online_coevolution_config_sha256": online_cfg_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "safestep_enabled": False,
        "seeds": seed_seq,
        "anchor_episode_ids_sha256_by_seed": {str(s): anchor_sha_by_seed[s] for s in seed_seq},
        "deploy_arm": arm,
        "external_bindings": external_bindings,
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
    report_path = per_run_dir / f"exp03_report_{mode}.json"
    atomic_write_json(report_path, report)
    report_sha = sha256_file(report_path)
    atomic_write_text(report_path.with_suffix(".sha256"), f"{report_sha}  {report_path.name}\n")
    summary_md_path: Path | None = None
    if arms_summary:
        summary_md_path = per_run_dir / "exp03_summary.md"
        atomic_write_text(summary_md_path, _render_exp03_markdown(report))
    if drive_root is not None:
        _sync_immutable_run_reports(
            out_root=out_root,
            drive_root=drive_root,
            run_id=eff_run_id,
            report_path=report_path,
            summary_md_path=summary_md_path,
        )
    print(f"\n[Exp03-DONE] mode={mode} run_id={eff_run_id} report={report_path} (sha256={report_sha[:12]}...)", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CoEvoLoop 实验 3（exp/03-error-replay）执行器")
    parser.add_argument(
        "--mode",
        choices=("export_config", "migration_smoke", "train", "eval", "all", "aggregate"),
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
    parser.add_argument("--midpoint-steps", type=int, default=SHARED_MIDPOINT_STEPS)
    parser.add_argument("--total-steps", type=int, default=FULL_BUDGET_STEPS)
    parser.add_argument("--snapshot-every", type=int, default=50_000)
    parser.add_argument("--drive-sync-dir", default=None)
    parser.add_argument("--local-group-a-root", default=None)
    parser.add_argument("--local-exp01-root", default=None)
    parser.add_argument("--local-exp02-root", default=None)
    parser.add_argument("--policy-conditioned", action="store_true", help="启用 P-PC 策略指纹")
    parser.add_argument("--local-p-root", help="只读对照 P 的已归档目录")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    res = run_exp03(
        mode=args.mode,
        input_root=args.input_root,
        input_manifest=args.input_manifest,
        output_root=args.output_root,
        online_config_path=args.online_config,
        run_id=args.run_id,
        seeds=args.seeds,
        device=args.device,
        num_envs=args.num_envs,
        midpoint_steps=args.midpoint_steps,
        total_steps=args.total_steps,
        snapshot_every=args.snapshot_every,
        drive_sync_dir=args.drive_sync_dir,
        local_group_a_root=args.local_group_a_root,
        local_exp01_root=args.local_exp01_root,
        local_exp02_root=args.local_exp02_root,
        local_p_root=args.local_p_root,
        policy_conditioned=args.policy_conditioned,
        resume=args.resume,
        smoke=args.smoke,
    )
    if args.mode == "export_config":
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
