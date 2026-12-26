"""实验 1（exp/01-frozen-attribution）：交替更新的配对归因执行器（全程 SafeStep OFF）。

对齐 experiments/CoEvoLoopExperiments.md §1–2、§6–8 与 experiments/AblationDesign.md §3–5：
  1. 只读复用经核验的 500k 分叉点（shared_500k 全状态）、纯净初始 F0（禁止 CFM_step0）、
     同种子 F1、Phase 3A G（nn_ecs 1M latest.pt）与 11 份 confirm_v3_600k 冻结场景；
  2. 通过 RestrictedPathMapper 支持本机或 Colab T4 只读副本的受限路径映射与逐文件 SHA256 强校验；
  3. 跨机器只读溯源校验（_verify_branch_fixed_run_portable）：按受信源根、相对路径与 SHA256 核验
     branch_fixed_done.json、training_summary.json 与 latest.pt，不改写历史记录，支持本地换根汇总；
  4. 每种子仅续训 1 条冻结 F0 后半程分支（500k → 1M，env_seed_override = s + 5000，精确 487,500 次 Critic 更新）；
     唯一 1M latest.pt 严格共权部署于 E（+ F1）与 F（+ F0），G 复用同种子 nn_ecs 1M latest.pt + F1；
  5. 严格模式隔离：
     - --mode export_config：纯离线导出正式配置与 SHA256；
     - --mode migration_smoke：跨平台固定输入迁移一致性核对（绝不触碰确认集）；
     - --mode train / eval / all：--resume 在写任何文件前先强校验清单/输入包/配置/源码哈希；
       Drive 同步仅限不可变小报告包与排除 snapshots/ 的训练分支，严禁扫描活动 launcher 日志或重复大快照；
     - --mode aggregate：100% 只读校验汇总，严禁触发模型推理、重训或重写原配置/清单；
       缺少清单、分支完成标记、A/E/F 评估或哈希失配时明确报错，仅 G 可按缺失单列原因。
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

from Decision.coevo.selector import clear_model_cache
from Env.env import ENV_PHYSICS_VERSION
from Env.vec_env import compute_worker_seed
from experiments.coevo_benchmark.eval_ablation_suite import (
    compute_arm_summary,
    compute_paired_comparison,
    evaluate_arm_seed,
    load_and_verify_confirm_v3_bindings_from_root,
    load_verified_arm_eval_readonly,
    verify_additive_decomposition,
)
from experiments.coevo_benchmark.eval_coevo import make_coevo_decision_config
from experiments.coevo_benchmark.input_migration import (
    RestrictedPathMapper,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    sync_batch_to_drive_atomic,
    verify_portable_path_matches_relpath,
)
from experiments.coevo_benchmark.run_ablation_group_a import (
    EXPECTED_PURE_F0_SHA256,
    FULL_BUDGET_STEPS,
    POST_BRANCH_ENV_SEED_OFFSET,
    SHARED_MIDPOINT_STEPS,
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
from runtime import build_env, create_agent, create_encoder, project_path, resolve_device
from trainer import train as run_trainer

EXPECTED_GROUP_A_MANIFEST_SHA256 = "18be6d5160c7cff2147bd91f034012a4eee4bb423d4be7e9f7291d3cd07f212e"
DEFAULT_EXP01_OUT_ROOT = "Results/coevo_experiments/colab/exp01_frozen_attribution"
DEFAULT_EXP01_SMOKE_OUT_ROOT = "Results/coevo_experiments/colab/exp01_frozen_attribution_smoke"
DEFAULT_LOCAL_GROUP_A_ROOT = "Results/coevo_experiments/ablation_wosafestep"

REL_F0_CKPT = "Results/coevo_experiments/fair_v2/models/r0/coevo_cfm.pt"
REL_VAL_SUITE = "Results/shared_scenes/dynamic_v2/full/core/val_dynamic_8.json"
REL_CONFIRM_SCENE_ROOT = "Results/shared_scenes/dynamic_v2_confirm_v3_600k"
REL_PHASE3B_MANIFEST = "Results/coevo_experiments/fair_v2/coevo_v3_phase3b_confirmation/phase3b_confirmation_manifest.json"
REL_GROUP_A_MANIFEST = "Results/coevo_experiments/ablation_wosafestep/group_a_manifest.json"

EXP01_CORE_DEPENDENCY_FILES: tuple[str, ...] = (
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
    "experiments/coevo_benchmark/colab_launcher.py",
    "experiments/coevo_benchmark/eval_ablation_suite.py",
    "experiments/coevo_benchmark/run_ablation_group_a.py",
    "experiments/coevo_benchmark/run_exp01_frozen_attribution.py",
)


def _rel_shared_500k_dir(seed: int) -> str:
    return (
        f"Results/coevo_experiments/ablation_wosafestep/train/shared_500k/"
        f"TD3/pi1_finetune/shared_500k_s{int(seed)}/closed/seed_{int(seed)}"
    )


def _rel_midpoint_f1_dir(seed: int) -> str:
    return f"Results/coevo_experiments/ablation_wosafestep/midpoint_f1/seed_{int(seed)}"


def _rel_g_nn_ecs_latest(seed: int) -> str:
    return (
        f"Results/coevo_experiments/fair_v2/coevo_v3_phase3a_multiseed/train/nn_ecs/"
        f"TD3/pi1_finetune/nn_ecs_seed{int(seed)}/closed/seed_{int(seed)}/models/latest.pt"
    )


def _default_run_id(mode: str, seeds: list[int], smoke: bool) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_sha = (_git_info().get("head") or "nogit")[:7]
    s_tag = "s" + "".join(str(s) for s in seeds)
    prefix = "smoke_" if smoke else ""
    return f"{prefix}exp01_{mode}_{s_tag}_{ts}_{short_sha}"


def build_exp01_config_dict(
    *,
    smoke: bool = False,
    num_envs: int = 8,
    midpoint_steps: int = SHARED_MIDPOINT_STEPS,
    total_steps: int = FULL_BUDGET_STEPS,
    snapshot_every: int = 50_000,
    f0_sha256: str = EXPECTED_PURE_F0_SHA256,
) -> dict[str, Any]:
    """构造规范化实验 1 配置字典（离线可复现，供送审绑定配置 SHA256）。"""
    eff_midpoint_steps = int(midpoint_steps) if (not smoke or midpoint_steps < 1000) else 16
    eff_total_steps = int(total_steps) if (not smoke or total_steps < 2000) else 32
    eff_num_envs = 2 if smoke else int(num_envs)
    eff_snap_every = (min(int(snapshot_every), 8) if snapshot_every > 0 else 0) if smoke else int(snapshot_every)
    lstarts = 8 if smoke else int(PHASE1B_TRAINING_SPEC["learning_starts"])
    bsz = 8 if smoke else int(PHASE1B_TRAINING_SPEC["batch_size"])
    tfreq = eff_num_envs if eff_num_envs > 1 else 1
    gsteps = max(1, eff_num_envs // 2) if eff_num_envs > 1 else 1
    exp_mid_updates = _expected_critic_updates_exact(eff_midpoint_steps, lstarts, bsz, tfreq, gsteps)
    exp_full_updates = _expected_critic_updates_exact(eff_total_steps, lstarts, bsz, tfreq, gsteps)
    return {
        "experiment_id": "exp01_frozen_attribution",
        "branch": "exp/01-frozen-attribution",
        "physics_version": ENV_PHYSICS_VERSION,
        "safestep_enabled": False,
        "smoke": bool(smoke),
        "hyperparams": {
            "transfer_mode": "actor_only",
            "learning_reward": copy.deepcopy(REWARD_PROFILES_PHASE1B["ctrl_legacy_plus_ecs"]),
            "num_envs": eff_num_envs,
            "learning_starts": lstarts,
            "batch_size": bsz,
            "train_freq": tfreq,
            "gradient_steps": gsteps,
            "midpoint_steps": eff_midpoint_steps,
            "total_steps": eff_total_steps,
            "expected_midpoint_critic_updates": exp_mid_updates,
            "expected_full_critic_updates": exp_full_updates,
            "post_branch_env_seed_offset": POST_BRANCH_ENV_SEED_OFFSET,
            "snapshot_every": eff_snap_every,
            "frozen_capability_model_relpath": REL_F0_CKPT,
            "frozen_capability_model_sha256": str(f0_sha256),
        },
        "selection_policy": "latest_1m_only",
        "arms_protocol": {
            "E": "branch_fixed_1m latest.pt + seed F1 + CapRoute (SafeStep OFF)",
            "F": "branch_fixed_1m latest.pt (EXACT SAME WEIGHTS AS E) + pure F0 + CapRoute (SafeStep OFF)",
            "G": "Phase 3A nn_ecs 1M latest.pt + seed F1 + CapRoute (SafeStep OFF)",
        },
    }


def _canonical_json_sha256(payload: dict[str, Any]) -> str:
    import hashlib

    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _build_input_mapper(
    input_root: Path,
    input_manifest: Path | None,
    *,
    smoke: bool,
) -> RestrictedPathMapper:
    in_root = input_root.resolve()
    if input_manifest is not None:
        return RestrictedPathMapper.from_manifest(in_root, input_manifest)
    cand_in = in_root / "input_manifest.json"
    if cand_in.is_file():
        return RestrictedPathMapper.from_manifest(in_root, cand_in)
    cand_local = in_root / "Results/coevo_experiments/colab/inputs/coevo_exp_inputs_v1/input_manifest.json"
    if (not smoke) and cand_local.is_file():
        return RestrictedPathMapper.from_manifest(in_root, cand_local)
    return RestrictedPathMapper(original_root=str(in_root), mapped_root=in_root)


def _verify_shared_500k_seed_inputs(
    mapper: RestrictedPathMapper,
    seed: int,
    *,
    expected_group_a_manifest_sha: str | None,
    expected_midpoint_steps: int,
    expected_midpoint_updates: int,
    expected_f0_sha: str,
) -> dict[str, Any]:
    """核验单种子 shared_500k 只读输入包（done 标记、latest.pt、trainer_state.pt、replay_buffer.npz）。"""
    base_rel = _rel_shared_500k_dir(seed)
    done_rel = f"{base_rel}/shared_500k_done.json"
    latest_rel = f"{base_rel}/models/latest.pt"
    tstate_rel = f"{base_rel}/resume_state/trainer_state.pt"
    buf_rel = f"{base_rel}/resume_state/replay_buffer.npz"

    done_p = mapper.resolve_relpath(done_rel, expect_file=True, verify_hash=True)
    latest_p = mapper.resolve_relpath(latest_rel, expect_file=True, verify_hash=True)
    tstate_p = mapper.resolve_relpath(tstate_rel, expect_file=True, verify_hash=True)
    buf_p = mapper.resolve_relpath(buf_rel, expect_file=True, verify_hash=True)
    run_dir = mapper.resolve_relpath(base_rel, expect_file=False)

    done = json.loads(done_p.read_text(encoding="utf-8"))
    if expected_group_a_manifest_sha is not None and done.get("manifest_sha256") != expected_group_a_manifest_sha:
        raise RuntimeError(
            f"shared_500k seed={seed} manifest_sha256 失配：{done.get('manifest_sha256')} != {expected_group_a_manifest_sha}"
        )
    if int(done.get("seed", -999)) != int(seed):
        raise RuntimeError(f"shared_500k_done seed 失配：{done.get('seed')} != {seed}")
    if int(done.get("actual_new_env_steps", -1)) != int(expected_midpoint_steps):
        raise RuntimeError(
            f"shared_500k_done 步数失配：{done.get('actual_new_env_steps')} != {expected_midpoint_steps}"
        )
    if int(done.get("actual_critic_updates", -1)) != int(expected_midpoint_updates):
        raise RuntimeError(
            f"shared_500k_done Critic 更新数失配：{done.get('actual_critic_updates')} != {expected_midpoint_updates}"
        )
    if done.get("decision_model_sha256") != expected_f0_sha:
        raise RuntimeError(
            f"shared_500k_done F0 哈希失配：{done.get('decision_model_sha256')} != {expected_f0_sha}"
        )

    mapper.map_path(done["run_dir"], expected_relpath=base_rel, expect_file=False)
    mapper.map_path(done["latest_ckpt"], expected_relpath=latest_rel, expect_file=True, verify_hash=True)

    got_latest_sha = sha256_file(latest_p)
    got_tstate_sha = sha256_file(tstate_p)
    got_buf_sha = sha256_file(buf_p)
    if got_latest_sha != done.get("latest_ckpt_sha256"):
        raise RuntimeError(f"shared_500k seed={seed} latest.pt SHA256 与 done 标记不一致")
    if got_tstate_sha != done.get("resume_trainer_state_sha256"):
        raise RuntimeError(f"shared_500k seed={seed} trainer_state.pt SHA256 与 done 标记不一致")
    if got_buf_sha != done.get("resume_buffer_sha256"):
        raise RuntimeError(f"shared_500k seed={seed} replay_buffer.npz SHA256 与 done 标记不一致")

    return {
        "seed": int(seed),
        "run_dir": run_dir,
        "run_dir_relpath": base_rel,
        "latest_ckpt": latest_p,
        "latest_ckpt_relpath": latest_rel,
        "latest_ckpt_sha256": got_latest_sha,
        "trainer_state_path": tstate_p,
        "trainer_state_sha256": got_tstate_sha,
        "replay_buffer_path": buf_p,
        "replay_buffer_sha256": got_buf_sha,
        "done_sha256": sha256_file(done_p),
    }


def _verify_f1_seed_inputs(
    mapper: RestrictedPathMapper,
    seed: int,
    *,
    expected_group_a_manifest_sha: str | None,
    expected_source_500k_ckpt_sha: str,
) -> dict[str, Any]:
    """核验同种子 F1 权重、splits 与 midpoint_f1_done.json 来源一致性。"""
    base_rel = _rel_midpoint_f1_dir(seed)
    done_rel = f"{base_rel}/midpoint_f1_done.json"
    f1_rel = f"{base_rel}/f1_s{int(seed)}.pt"
    splits_rel = f"{base_rel}/f1_s{int(seed)}.splits.json"

    done_p = mapper.resolve_relpath(done_rel, expect_file=True, verify_hash=True)
    f1_p = mapper.resolve_relpath(f1_rel, expect_file=True, verify_hash=True)
    splits_p = mapper.resolve_relpath(splits_rel, expect_file=True, verify_hash=True)

    done = json.loads(done_p.read_text(encoding="utf-8"))
    if expected_group_a_manifest_sha is not None and done.get("manifest_sha256") != expected_group_a_manifest_sha:
        raise RuntimeError(f"midpoint_f1 seed={seed} manifest_sha256 失配")
    if int(done.get("seed", -999)) != int(seed):
        raise RuntimeError(f"midpoint_f1 seed 失配：{done.get('seed')} != {seed}")
    if done.get("source_500k_ckpt_sha256") != expected_source_500k_ckpt_sha:
        raise RuntimeError(
            f"midpoint_f1 seed={seed} source_500k_ckpt_sha256 失配：{done.get('source_500k_ckpt_sha256')} != {expected_source_500k_ckpt_sha}"
        )
    mapper.map_path(done["f1_ckpt_path"], expected_relpath=f1_rel, expect_file=True, verify_hash=True)
    mapper.map_path(done["f1_splits_path"], expected_relpath=splits_rel, expect_file=True, verify_hash=True)

    got_f1_sha = sha256_file(f1_p)
    got_splits_sha = sha256_file(splits_p)
    if got_f1_sha != done.get("f1_ckpt_sha256"):
        raise RuntimeError(f"midpoint_f1 seed={seed} F1 权重 SHA256 与 done 标记不一致")
    if got_splits_sha != done.get("f1_splits_sha256"):
        raise RuntimeError(f"midpoint_f1 seed={seed} splits SHA256 与 done 标记不一致")

    return {
        "seed": int(seed),
        "f1_ckpt": f1_p,
        "f1_ckpt_sha256": got_f1_sha,
        "f1_splits_path": splits_p,
        "f1_splits_sha256": got_splits_sha,
        "done_sha256": sha256_file(done_p),
    }


def _verify_g_seed_input(
    mapper: RestrictedPathMapper,
    seed: int,
    *,
    expected_total_steps: int,
    expected_total_updates: int,
) -> tuple[dict[str, Any] | None, str | None]:
    """核验 G 组（Phase 3A nn_ecs 1M latest.pt）；若不合格返回错误原因，不阻塞 A/E/F 主分析。"""
    rel = _rel_g_nn_ecs_latest(seed)
    try:
        gp = mapper.resolve_relpath(rel, expect_file=True, verify_hash=True)
        obj = torch.load(gp, map_location="cpu", weights_only=True)
        meta = obj.get("metadata") or {}
        if int(meta.get("seed", -999)) != int(seed):
            return None, f"G seed={seed} metadata.seed={meta.get('seed')} 不一致"
        if int(meta.get("global_step", -1)) != int(expected_total_steps):
            return None, f"G seed={seed} global_step={meta.get('global_step')} != {expected_total_steps}"
        if int(obj.get("update_count", -1)) != int(expected_total_updates):
            return None, f"G seed={seed} update_count={obj.get('update_count')} != {expected_total_updates}"
        if str(meta.get("task", "")) != "closed":
            return None, f"G seed={seed} task={meta.get('task')!r} != 'closed'"
        if str(meta.get("experiment", "")) != "pi1_finetune":
            return None, f"G seed={seed} experiment={meta.get('experiment')!r} != 'pi1_finetune'"
        return {
            "seed": int(seed),
            "ckpt_path": gp,
            "ckpt_sha256": sha256_file(gp),
            "global_step": int(meta["global_step"]),
            "update_count": int(obj["update_count"]),
        }, None
    except Exception as exc:
        return None, f"G seed={seed} 输入核验失败：{exc}"


def _verify_branch_fixed_run_portable(
    branch_dir: Path,
    *,
    expected_seed: int,
    expected_manifest_sha: str,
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
    trusted_input_roots: list[str],
    require_done_marker: bool = True,
) -> dict[str, Any]:
    """跨机器只读核验冻结 F0 分支训练产物（按受信源根、相对路径与 SHA256 验证，不依赖旧机器绝对路径存在）。"""
    exp_dir = branch_dir.resolve()
    latest_p = exp_dir / "models" / "latest.pt"
    best_p = exp_dir / "models" / "best.pt"
    tsum_p = exp_dir / "training_summary.json"
    marker_p = exp_dir / "branch_fixed_done.json"

    req_paths = [exp_dir, latest_p, best_p, tsum_p]
    if require_done_marker:
        req_paths.append(marker_p)
    for p in req_paths:
        if p.is_symlink() or not p.exists():
            raise FileNotFoundError(f"冻结分支训练产物缺失或含非法符号链接：{p}")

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
        raise RuntimeError(f"latest.pt metadata.global_step 失配：{latest_meta.get('global_step')} != {expected_total_steps}")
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
            raise RuntimeError(
                f"worker[{i}] 能力模型 SHA256 与 F0 失配：{w.get('decision_model_sha256')} != {expected_f0_sha}"
            )
        verify_portable_path_matches_relpath(
            w.get("decision_model_path", ""),
            expected_f0_relpath,
            trusted_input_roots,
            label=f"worker[{i}].decision_model_path",
        )

    rsrc = tsum.get("resume_source") or {}
    if int(rsrc.get("resumed_from_step", -1)) != int(expected_resumed_from_step):
        raise RuntimeError(
            f"branch 续训起点步数失配：{rsrc.get('resumed_from_step')} != {expected_resumed_from_step}"
        )
    if rsrc.get("checkpoint_sha256") != expected_resume_ckpt_sha256:
        raise RuntimeError(
            f"branch 续训来源检查点 SHA256 失配：{rsrc.get('checkpoint_sha256')} != {expected_resume_ckpt_sha256}"
        )
    if rsrc.get("buffer_npz_sha256") != expected_resume_buffer_sha256:
        raise RuntimeError(
            f"branch 续训来源回放池 SHA256 失配：{rsrc.get('buffer_npz_sha256')} != {expected_resume_buffer_sha256}"
        )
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

    got_latest_sha = sha256_file(latest_p)
    got_best_sha = sha256_file(best_p)
    if require_done_marker:
        mk = json.loads(marker_p.read_text(encoding="utf-8"))
        if mk.get("manifest_sha256") != expected_manifest_sha:
            raise RuntimeError(
                f"branch_fixed_done.json manifest_sha256 失配：{mk.get('manifest_sha256')} != {expected_manifest_sha}"
            )
        if int(mk.get("seed", -999)) != int(expected_seed):
            raise RuntimeError(f"branch_fixed_done.json seed 失配：{mk.get('seed')} != {expected_seed}")
        if mk.get("latest_ckpt_sha256") != got_latest_sha:
            raise RuntimeError("branch_fixed_done.json latest_ckpt_sha256 与磁盘文件不一致")
        if mk.get("best_ckpt_sha256") != got_best_sha:
            raise RuntimeError("branch_fixed_done.json best_ckpt_sha256 与磁盘文件不一致")
        if mk.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError("branch_fixed_done.json decision_model_sha256 与 F0 不一致")
        if int(mk.get("actual_new_env_steps", -1)) != int(expected_total_steps):
            raise RuntimeError("branch_fixed_done.json actual_new_env_steps 失配")
        if int(mk.get("actual_critic_updates", -1)) != int(expected_critic_updates):
            raise RuntimeError("branch_fixed_done.json actual_critic_updates 失配")
        if list(mk.get("worker_seeds") or []) != exp_wseeds:
            raise RuntimeError("branch_fixed_done.json worker_seeds 失配")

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
        "worker_seeds": got_wseeds,
        "training_wall_seconds": float(tsum.get("training_elapsed_seconds", 0.0)),
        "resume_source_portable": {
            "resume_dir_relpath": expected_resume_dir_relpath,
            "resumed_from_step": int(rsrc["resumed_from_step"]),
            "checkpoint_sha256": rsrc["checkpoint_sha256"],
            "buffer_npz_sha256": rsrc["buffer_npz_sha256"],
        },
    }


def run_migration_smoke(
    *,
    mapper: RestrictedPathMapper,
    seed: int,
    f0_path: Path,
    val_suite_path: Path,
    output_dir: Path,
    device: str,
    expected_midpoint_steps: int,
    expected_midpoint_updates: int,
    expected_group_a_manifest_sha: str | None,
    expected_f0_sha: str,
) -> dict[str, Any]:
    """固定输入迁移一致性冒烟：核对动作、初始回放抽样、步数、首个更新与 F0 决策输出（绝不碰确认集）。"""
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

    cfg = build_ablation_td3_config(
        stage_label="migration_smoke",
        seed=seed,
        cfm_ckpt=f0_path,
        val_suite_path=val_suite_path,
        output_root=output_dir / "_tmp_cfg",
        total_timesteps=expected_midpoint_steps * 2,
        device=str(dev),
        num_envs=8,
        env_seed_override=seed + POST_BRANCH_ENV_SEED_OFFSET,
        smoke=(expected_midpoint_steps < 1000),
    )
    probe_env = build_env(cfg, "closed")
    try:
        encoder = create_encoder(probe_env, cfg.get("observation"))
        agent = create_agent(cfg, encoder.state_dim, dev, seed)
        loaded_meta = agent.load(ckpt_mapped)
        agent.load_training_state(s500["run_dir"] / "resume_state", rstate["agent_state"])

        assert int(loaded_meta["global_step"]) == int(expected_midpoint_steps)
        assert int(agent.update_count) == int(expected_midpoint_updates)
        assert agent.buffer is not None and len(agent.buffer) == int(expected_midpoint_steps)

        fix_rng = np.random.default_rng(20261226)
        fixed_states = fix_rng.uniform(-0.5, 0.5, size=(8, encoder.state_dim)).astype(np.float32)
        det_actions = agent.act_batch(fixed_states, deterministic=True).astype(np.float64)

        buf_rng_backup = copy.deepcopy(agent.buffer.rng.bit_generator.state)
        batch = agent.buffer.sample(int(agent.config["batch_size"]))
        agent.buffer.rng.bit_generator.state = buf_rng_backup
        first_batch_digest = {
            "batch_size": int(batch["state"].shape[0]),
            "states_mean": float(np.mean(batch["state"])),
            "states_l2": float(np.linalg.norm(batch["state"])),
            "actions_mean": float(np.mean(batch["action"])),
            "rewards_mean": float(np.mean(batch["reward"])),
            "rewards_sum": float(np.sum(batch["reward"])),
            "terminated_sum": float(np.sum(batch["terminated"])),
            "truncated_sum": float(np.sum(batch["truncated"])),
        }

        before_params = [p.detach().float().cpu().clone() for p in agent.critic.parameters()]
        upd_metrics = agent.update()
        after_params = [p.detach().float().cpu().clone() for p in agent.critic.parameters()]
        max_param_delta = max(float((a - b).abs().max().item()) for a, b in zip(after_params, before_params))
        after_actions = agent.act_batch(fixed_states, deterministic=True).astype(np.float64)

        clear_model_cache()
        val_suite = json.loads(val_suite_path.read_text(encoding="utf-8"))
        dec_cfg = make_coevo_decision_config(
            "coevo_cfm",
            f0_path,
            device=str(dev),
            replan_mode="closed_loop",
            enable_midleg_replan=False,
            enable_online_calibration=False,
            enable_nearfield_stress=False,
            seed=0,
        )
        decision_outputs = []
        dec_env_cfg = copy.deepcopy(cfg)
        dec_env_cfg["decision"] = copy.deepcopy(dec_cfg)
        for c in val_suite["cases"][:4]:
            d_env = build_env(dec_env_cfg, "closed", scene=copy.deepcopy(c["scene"]))
            try:
                d_env.reset(seed=int(c["seed"]))
                tr = (d_env.decision_trace or [{}])[0]
                dsm = d_env.decision_summary or {}
                decision_outputs.append(
                    {
                        "case_id": str(c.get("case_id", c["seed"])),
                        "seed": int(c["seed"]),
                        "chosen": int(tr["chosen"]) if "chosen" in tr else int(d_env._target_index),
                        "planned_tour": list(tr.get("planned_tour", [])),
                        "p_coll_ucb": float(tr.get("p_coll_ucb", -1.0)),
                        "dmg_ucb": float(tr.get("dmg_ucb", -1.0)),
                        "fallback_count": int(dsm.get("fallback_count", 0)),
                        "infeasible_candidates": int(dsm.get("infeasible_candidates", 0)),
                    }
                )
            finally:
                d_env.close()
    finally:
        probe_env.close()

    report = {
        "mode": "migration_smoke",
        "seed": int(seed),
        "runtime_env_fingerprint": collect_runtime_env_fingerprint(str(dev)),
        "cuda_rng_restored": bool(cuda_rng_restored),
        "input_manifest_sha256": mapper.manifest_sha256,
        "shared_500k_ckpt_sha256": s500["latest_ckpt_sha256"],
        "shared_500k_buffer_sha256": s500["replay_buffer_sha256"],
        "f0_ckpt_sha256": sha256_file(f0_path),
        "verified_step": int(expected_midpoint_steps),
        "verified_update_count_before": int(expected_midpoint_updates),
        "verified_update_count_after": int(agent.update_count),
        "verified_buffer_size": int(len(agent.buffer)),
        "deterministic_actions": [[round(float(x), 7) for x in row] for row in det_actions.tolist()],
        "deterministic_actions_after_1_update": [[round(float(x), 7) for x in row] for row in after_actions.tolist()],
        "first_replay_batch": first_batch_digest,
        "first_update_metrics": {k: float(v.item() if isinstance(v, torch.Tensor) else v) for k, v in upd_metrics.items()},
        "first_update_critic_max_abs_delta": float(max_param_delta),
        "f0_caproute_dev_decisions": decision_outputs,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    out_path = output_dir / f"migration_smoke_seed{seed}.json"
    atomic_write_json(out_path, report)
    print(f"[Exp01-MigrationSmoke] PASS seed={seed} -> {out_path} ({report['wall_seconds']:.2f}s)", flush=True)
    return report


def _render_exp01_markdown(report: dict[str, Any]) -> str:
    seeds = report["seeds"]
    arms = report.get("arms_summary", {})
    pairs = report.get("paired_comparisons", {})
    lines = [
        "# 实验 1（exp/01-frozen-attribution）配对归因汇总（w/o SafeStep）",
        "",
        f"- 种子：`{seeds}`，主分析统一 1M 末点 `latest.pt`，全程 `SafeStep OFF`。",
        "- E 与 F 严格共用本种子冻结 `F0` 分支唯一 1M TD3 权重；A 与 E 共用本种子 `F1`；G 复用 Phase 3A `nn_ecs` 1M 末点 + `F1`。",
        "- 均值 ± 样本标准差（ddof=1）；连续部署先轨内汇总再 10 轨等权平均。",
        "",
        "## 1. 各臂总体指标（IID 320 / 连续部署 10×8）",
        "",
        "| 组别 | 场景 | CF-SR (%) ↑ | CR (%) ↓ | Dmg ↓ | PL (m) ↓ | EC (N·s) ↓ | SR (%) ↑ |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _fmt(m: dict[str, Any], k: str, dec: int) -> str:
        if k not in m or m[k] is None:
            return "-"
        return f"{m[k]['mean']:.{dec}f} ± {m[k]['sd']:.{dec}f}"

    for arm in ("A", "E", "F", "G"):
        if arm not in arms or arms[arm] is None:
            continue
        for sc in ("iid_confirm_320", "continual_dynamic"):
            if sc not in arms[arm]["by_scene"]:
                continue
            m = arms[arm]["by_scene"][sc]["metrics"]
            lines.append(
                f"| **{arm}** | `{sc}` | {_fmt(m, 'cf_sr', 2)} | {_fmt(m, 'cr', 2)} | {_fmt(m, 'dmg', 4)} | "
                f"{_fmt(m, 'pl', 2)} | {_fmt(m, 'ec', 0)} | {_fmt(m, 'sr', 2)} |"
            )

    if pairs:
        lines.extend(
            [
                "",
                "## 2. 配对差值（第一组 − 第二组）",
                "",
                "| 配对 | 场景 | ΔCF-SR (pp) | ΔCR (pp) | ΔDmg | 共同成功 ΔPL (m) [n] | 共同成功 ΔEC [n] | 0→1 / 1→0 翻转 | 首跳改变率 |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
            ]
        )
        for pkey in ("A_minus_F", "A_minus_E", "E_minus_F", "A_minus_G", "E_minus_G"):
            if pkey not in pairs or pairs[pkey] is None:
                continue
            pr = pairs[pkey]
            for sc in ("iid_confirm_320", "continual_dynamic"):
                sinfo = pr["by_scene"][sc]
                dm = sinfo["deltas"]
                n_com = sum(sinfo["common_success_n_per_seed"])
                cpl = _fmt(sinfo, "common_success_pl_delta", 2)
                cec = _fmt(sinfo, "common_success_ec_delta", 0)
                fh = (
                    f"{sinfo['first_hop_change_rate']['mean'] * 100:.2f}%"
                    if sinfo.get("first_hop_change_rate") is not None
                    else "-"
                )
                lines.append(
                    f"| `{pr['pair']}` | `{sc}` | {_fmt(dm, 'cf_sr', 2)} | {_fmt(dm, 'cr', 2)} | {_fmt(dm, 'dmg', 4)} | "
                    f"{cpl} [{n_com}] | {cec} [{n_com}] | "
                    f"+{sinfo['fail_to_cf_success_total']} / -{sinfo['cf_success_to_fail_total']} | {fh} |"
                )

    decomp = report.get("additive_decomposition_check")
    if decomp:
        lines.extend(["", "## 3. CF-SR 加法恒等校验 `(A − F) == (A − E) + (E − F)`", ""])
        for sc, info in decomp.items():
            lines.append(
                f"- `{sc}`: `A−F={info['a_minus_f_mean']:+.4f}`, `A−E={info['a_minus_e_mean']:+.4f}`, "
                f"`E−F={info['e_minus_f_mean']:+.4f}`, `max_abs_err={info['max_abs_err']:.2e}` (`PASS`)"
            )
    return "\n".join(lines) + "\n"


def _load_local_group_a_episodes(
    local_group_a_root: Path,
    seeds: list[int],
    scene_bindings: dict[str, Any],
    *,
    smoke: bool,
) -> tuple[dict[int, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """只读读取本地已完成 Group A 逐航次记录并核对清单、F1 与场景键完整性。"""
    root = local_group_a_root.resolve()
    mf_p = root / "group_a_manifest.json"
    if mf_p.is_symlink() or not mf_p.is_file():
        raise FileNotFoundError(f"缺少本地 Group A 清单：{mf_p}")
    mf_sha = sha256_file(mf_p)
    if (not smoke) and mf_sha != EXPECTED_GROUP_A_MANIFEST_SHA256:
        raise RuntimeError(f"本地 Group A 清单 SHA256 失配：{mf_sha} != {EXPECTED_GROUP_A_MANIFEST_SHA256}")

    exp_iid = [(str(cid), int(sd)) for cid, sd in scene_bindings["iid_confirm_320"]["expected_keys"]]
    exp_cont = [(str(cid), int(sd)) for cid, sd in scene_bindings["continual_dynamic"]["expected_keys"]]
    evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    metas: dict[str, Any] = {}
    for s in seeds:
        ed = root / "eval" / "group_a" / f"seed_{s}"
        mp = ed / "eval_meta.json"
        iid_p = ed / "iid_confirm_320" / "episodes.json"
        cont_p = ed / "continual_dynamic" / "episodes.json"
        for p in (mp, iid_p, cont_p):
            if p.is_symlink() or not p.is_file():
                raise FileNotFoundError(f"本地 Group A seed={s} 评估产物缺失：{p}")
        em = json.loads(mp.read_text(encoding="utf-8"))
        if em.get("manifest_sha256") != mf_sha or em.get("safestep_enabled") is not False:
            raise RuntimeError(f"本地 Group A seed={s} eval_meta 指纹异常")
        if sha256_file(iid_p) != em["iid_episodes_sha256"] or sha256_file(cont_p) != em["continual_episodes_sha256"]:
            raise RuntimeError(f"本地 Group A seed={s} episodes.json SHA256 校验失败")
        iid_recs = json.loads(iid_p.read_text(encoding="utf-8"))
        cont_recs = json.loads(cont_p.read_text(encoding="utf-8"))
        if [(str(r["case_id"]), int(r["seed"])) for r in iid_recs] != exp_iid:
            raise RuntimeError(f"本地 Group A seed={s} IID 键序列与当前场景绑定失配")
        if [(str(r["case_id"]), int(r["seed"])) for r in cont_recs] != exp_cont:
            raise RuntimeError(f"本地 Group A seed={s} continual 键序列与当前场景绑定失配")
        evals[s] = {"iid_confirm_320": iid_recs, "continual_dynamic": cont_recs}
        metas[f"seed_{s}"] = em
    return evals, {"group_a_manifest_sha256": mf_sha, "per_seed_eval_meta": metas}


def _load_and_verify_existing_manifest(
    out_root: Path,
    *,
    expected_config_sha: str,
    expected_input_manifest_sha: str | None,
    expected_hyperparams: dict[str, Any],
    expected_scene_bindings_digest: dict[str, Any],
    expected_code_sha: dict[str, str] | None,
    expected_smoke: bool,
    strict_code_match: bool,
) -> tuple[dict[str, Any], str]:
    """在写入任何文件前先严格核验已有 exp01_manifest.json、.sha256、config、输入清单与源码哈希。"""
    manifest_path = out_root / "exp01_manifest.json"
    manifest_sha_path = out_root / "exp01_manifest.sha256"
    config_path = out_root / "exp01_config.json"
    config_sha_path = out_root / "exp01_config.sha256"
    for p in (manifest_path, manifest_sha_path, config_path):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"缺少或非法既有实验 1 清单/配置文件：{p}")
    rec_sha = manifest_sha_path.read_text(encoding="utf-8").strip().split()[0]
    got_sha = sha256_file(manifest_path)
    if rec_sha != got_sha:
        raise RuntimeError(f"exp01_manifest.json SHA256 校验失败：{got_sha} != {rec_sha}")
    got_cfg_sha = sha256_file(config_path)
    if config_sha_path.is_file():
        rec_cfg_sha = config_sha_path.read_text(encoding="utf-8").strip().split()[0]
        if rec_cfg_sha != got_cfg_sha:
            raise RuntimeError(f"exp01_config.json SHA256 校验失败：{got_cfg_sha} != {rec_cfg_sha}")

    old_mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    if old_mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"既有清单 physics_version 失配：{old_mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if bool(old_mf.get("smoke")) != bool(expected_smoke):
        raise RuntimeError(f"既有清单 smoke 标志失配：{old_mf.get('smoke')} != {expected_smoke}")
    if old_mf.get("config_sha256") != got_cfg_sha or old_mf.get("config_sha256") != expected_config_sha:
        raise RuntimeError(
            f"既有清单 config_sha256 失配：manifest={old_mf.get('config_sha256')}, disk={got_cfg_sha}, cur={expected_config_sha}"
        )
    if old_mf.get("hyperparams") != expected_hyperparams:
        raise RuntimeError("既有清单 hyperparams 与当前参数不一致，拒绝续跑/混用")
    if old_mf.get("scene_bindings") != expected_scene_bindings_digest:
        raise RuntimeError("既有清单 scene_bindings 与当前场景绑定不一致，拒绝续跑/混用")
    old_in_mf_sha = (old_mf.get("input_bundle") or {}).get("manifest_sha256")
    if expected_input_manifest_sha is not None and old_in_mf_sha is not None and old_in_mf_sha != expected_input_manifest_sha:
        raise RuntimeError(
            f"既有清单 input_manifest_sha256 失配：{old_in_mf_sha} != {expected_input_manifest_sha}"
        )
    if strict_code_match and expected_code_sha is not None and old_mf.get("code_sha256") != expected_code_sha:
        raise RuntimeError("既有清单 code_sha256 与当前代码版本不一致，拒绝续跑")
    return old_mf, got_sha


def _sync_immutable_run_reports(
    *,
    out_root: Path,
    drive_root: Path,
    run_id: str,
    report_path: Path,
    summary_md_path: Path | None,
) -> dict[str, Any]:
    """仅打包不可变小报告与清单同步至 Drive，绝不包含活动 launcher 日志、心跳或大快照。"""
    bundle_dir = out_root / "reports" / run_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    to_copy = [
        out_root / "exp01_config.json",
        out_root / "exp01_config.sha256",
        out_root / "exp01_manifest.json",
        out_root / "exp01_manifest.sha256",
        report_path,
        report_path.with_suffix(".sha256"),
    ]
    if summary_md_path is not None and summary_md_path.is_file():
        to_copy.append(summary_md_path)
    for src in to_copy:
        dst = bundle_dir / src.name
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
    # 同步不可变顶层清单副本（4 个小文件）与独立 per-run 报告包
    mf_stage = out_root / "reports" / "_manifests_immutable"
    mf_stage.mkdir(parents=True, exist_ok=True)
    for name in ("exp01_config.json", "exp01_config.sha256", "exp01_manifest.json", "exp01_manifest.sha256"):
        shutil.copy2(out_root / name, mf_stage / name)
    sync_batch_to_drive_atomic(
        mf_stage,
        drive_root / "manifests",
        batch_meta={"kind": "immutable_manifests", "run_id": run_id},
    )
    # 同步 4 个不可变顶层清单副本到 drive_root 根目录（逐文件核验 SHA256 后原子落盘），
    # 使得从 Drive 整目录下载到本地后无需手动搬迁即可直接运行 --mode aggregate
    for name in ("exp01_config.json", "exp01_config.sha256", "exp01_manifest.json", "exp01_manifest.sha256"):
        src_f = out_root / name
        dst_f = drive_root / name
        exp_sha = sha256_file(src_f)
        if not dst_f.is_file() or sha256_file(dst_f) != exp_sha:
            atomic_write_text(dst_f, src_f.read_text(encoding="utf-8"))
            if sha256_file(dst_f) != exp_sha:
                raise RuntimeError(f"Drive 顶层不可变清单回读校验失败：{dst_f}")
    return sync_batch_to_drive_atomic(
        bundle_dir,
        drive_root / "reports" / run_id,
        batch_meta={"kind": "immutable_run_report", "run_id": run_id, "report_name": report_path.name},
    )


def run_exp01(
    *,
    mode: str = "all",
    input_root: str | Path = ".",
    input_manifest: str | Path | None = None,
    output_root: str | Path | None = None,
    run_id: str | None = None,
    seeds: list[int] | tuple[int, ...] = PHASE3A_SEEDS,
    arms: list[str] | tuple[str, ...] = ("E", "F", "G"),
    device: str = "cuda",
    num_envs: int = 8,
    midpoint_steps: int = SHARED_MIDPOINT_STEPS,
    total_steps: int = FULL_BUDGET_STEPS,
    snapshot_every: int = 50_000,
    drive_sync_dir: str | Path | None = None,
    local_group_a_root: str | Path | None = None,
    resume: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """实验 1 主入口：支持 export_config / migration_smoke / train / eval / all / aggregate。"""
    t_all = time.perf_counter()
    if mode not in ("export_config", "migration_smoke", "train", "eval", "all", "aggregate"):
        raise ValueError(f"不支持的 mode：{mode}")

    # --- 纯离线导出正式配置与 SHA256 ---
    if mode == "export_config":
        cfg_dict = build_exp01_config_dict(
            smoke=smoke,
            num_envs=num_envs,
            midpoint_steps=midpoint_steps,
            total_steps=total_steps,
            snapshot_every=snapshot_every,
            f0_sha256=EXPECTED_PURE_F0_SHA256,
        )
        cfg_sha = _canonical_json_sha256(cfg_dict)
        if output_root is not None:
            od = project_path(output_root).resolve()
            od.mkdir(parents=True, exist_ok=True)
            cp = od / "exp01_config.json"
            atomic_write_json(cp, cfg_dict)
            atomic_write_text(od / "exp01_config.sha256", f"{cfg_sha}  {cp.name}\n")
        return {"mode": "export_config", "config_sha256": cfg_sha, "config": cfg_dict}

    seed_seq = [int(s) for s in seeds]
    if not seed_seq or len(set(seed_seq)) != len(seed_seq):
        raise ValueError(f"seeds 必须非空且互异：{seed_seq}")
    arm_seq = [str(a).upper() for a in arms]
    if any(a not in ("E", "F", "G") for a in arm_seq):
        raise ValueError(f"arms 仅支持 E / F / G：{arm_seq}")

    formal_default_res = project_path(DEFAULT_EXP01_OUT_ROOT).resolve()
    if output_root is None:
        out_root = project_path(DEFAULT_EXP01_SMOKE_OUT_ROOT if smoke else DEFAULT_EXP01_OUT_ROOT).resolve()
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

    exp01_config = build_exp01_config_dict(
        smoke=smoke,
        num_envs=num_envs,
        midpoint_steps=midpoint_steps,
        total_steps=total_steps,
        snapshot_every=snapshot_every,
        f0_sha256=f0_sha,
    )
    config_sha = _canonical_json_sha256(exp01_config)
    hp = exp01_config["hyperparams"]
    eff_midpoint_steps = int(hp["midpoint_steps"])
    eff_total_steps = int(hp["total_steps"])
    eff_num_envs = int(hp["num_envs"])
    eff_snap_every = int(hp["snapshot_every"])
    exp_mid_updates = int(hp["expected_midpoint_critic_updates"])
    exp_full_updates = int(hp["expected_full_critic_updates"])

    # --- 模式 1：跨设备迁移一致性冒烟 ---
    if mode == "migration_smoke":
        dev_str = str(resolve_device(device))
        out_root.mkdir(parents=True, exist_ok=True)
        res = {
            f"seed_{s}": run_migration_smoke(
                mapper=mapper,
                seed=s,
                f0_path=f0_p,
                val_suite_path=val_suite_p,
                output_dir=out_root / "migration_smoke",
                device=dev_str,
                expected_midpoint_steps=eff_midpoint_steps,
                expected_midpoint_updates=exp_mid_updates,
                expected_group_a_manifest_sha=expected_ga_sha,
                expected_f0_sha=f0_sha,
            )
            for s in seed_seq
        }
        return {"mode": "migration_smoke", "run_id": eff_run_id, "results": res}

    scene_bindings_digest = {
        "phase3b_manifest_sha256": scene_bindings.get("phase3b_manifest_sha256"),
        "num_scene_files": scene_bindings["num_scene_files"],
        "iid_sha256": scene_bindings["iid_confirm_320"]["sha256"],
        "continual_tracks": [
            {"track_id": tr["track_id"], "sha256": tr["sha256"], "num_cases": tr["num_cases"]}
            for tr in scene_bindings["continual_dynamic"]["tracks"]
        ],
    }
    code_sha = {rel: sha256_file(project_path(rel)) for rel in EXP01_CORE_DEPENDENCY_FILES}

    # --- 模式 2：100% 严格只读本地配对汇总（绝不重训、绝不补算、绝不重写原配置/清单） ---
    if mode == "aggregate":
        old_mf, manifest_sha = _load_and_verify_existing_manifest(
            out_root,
            expected_config_sha=config_sha,
            expected_input_manifest_sha=mapper.manifest_sha256,
            expected_hyperparams=hp,
            expected_scene_bindings_digest=scene_bindings_digest,
            expected_code_sha=None,
            expected_smoke=smoke,
            strict_code_match=False,
        )
        old_in = old_mf.get("input_bundle") or {}
        trusted_roots = [
            mapper.original_root.as_posix(),
            str(mapper.mapped_root),
            str(old_in.get("original_root") or ""),
            str(old_in.get("mapped_root") or ""),
        ]

        ga_root_cand = project_path(local_group_a_root).resolve() if local_group_a_root is not None else project_path(DEFAULT_LOCAL_GROUP_A_ROOT).resolve()
        if not (ga_root_cand / "eval" / "group_a").is_dir():
            raise FileNotFoundError(f"aggregate 缺少必需的本地只读 A 组评估目录：{ga_root_cand / 'eval' / 'group_a'}")
        a_evals, group_a_binding = _load_local_group_a_episodes(
            ga_root_cand, seed_seq, scene_bindings, smoke=smoke
        )

        arm_evals_ro: dict[str, dict[int, dict[str, list[dict[str, Any]]]]] = {"E": {}, "F": {}, "G": {}}
        g_missing_reasons: dict[str, str] = {}
        seed_ledgers_ro: dict[str, Any] = {}

        for s in seed_seq:
            s500 = _verify_shared_500k_seed_inputs(
                mapper,
                s,
                expected_group_a_manifest_sha=expected_ga_sha,
                expected_midpoint_steps=eff_midpoint_steps,
                expected_midpoint_updates=exp_mid_updates,
                expected_f0_sha=f0_sha,
            )
            f1_info = _verify_f1_seed_inputs(
                mapper,
                s,
                expected_group_a_manifest_sha=expected_ga_sha,
                expected_source_500k_ckpt_sha=s500["latest_ckpt_sha256"],
            )
            a_f1_sha = group_a_binding["per_seed_eval_meta"][f"seed_{s}"]["f1_ckpt_sha256"]
            if a_f1_sha != f1_info["f1_ckpt_sha256"]:
                raise RuntimeError(f"seed={s} A 组与输入包 F1 SHA256 不一致：{a_f1_sha} != {f1_info['f1_ckpt_sha256']}")

            branch_dir = (
                out_root / "train" / "branch_fixed_1m" / "TD3" / "pi1_finetune" / f"branch_fixed_s{s}" / "closed" / f"seed_{s}"
            )
            branch_ledger = _verify_branch_fixed_run_portable(
                branch_dir,
                expected_seed=s,
                expected_manifest_sha=manifest_sha,
                expected_total_steps=eff_total_steps,
                expected_critic_updates=exp_full_updates,
                expected_f0_sha=f0_sha,
                expected_f0_relpath=REL_F0_CKPT,
                expected_env_base_seed=int(s) + POST_BRANCH_ENV_SEED_OFFSET,
                expected_num_envs=eff_num_envs,
                expected_resume_dir_relpath=s500["run_dir_relpath"],
                expected_resumed_from_step=eff_midpoint_steps,
                expected_resume_ckpt_sha256=s500["latest_ckpt_sha256"],
                expected_resume_buffer_sha256=s500["replay_buffer_sha256"],
                trusted_input_roots=trusted_roots,
                require_done_marker=True,
            )
            fixed_sha = branch_ledger["latest_ckpt_sha256"]

            e_recs, e_meta = load_verified_arm_eval_readonly(
                arm_name="E",
                seed=s,
                eval_dir=out_root / "eval" / "group_e" / f"seed_{s}",
                expected_manifest_sha=manifest_sha,
                expected_controller_sha=fixed_sha,
                expected_capability_sha=f1_info["f1_ckpt_sha256"],
                scene_bindings=scene_bindings,
            )
            f_recs, f_meta = load_verified_arm_eval_readonly(
                arm_name="F",
                seed=s,
                eval_dir=out_root / "eval" / "group_f" / f"seed_{s}",
                expected_manifest_sha=manifest_sha,
                expected_controller_sha=fixed_sha,
                expected_capability_sha=f0_sha,
                scene_bindings=scene_bindings,
            )
            if e_meta["controller_ckpt_sha256"] != f_meta["controller_ckpt_sha256"]:
                raise RuntimeError(f"seed={s} 违反硬约束：E 与 F 控制器 SHA256 不一致")
            if e_meta["capability_ckpt_sha256"] != a_f1_sha:
                raise RuntimeError(f"seed={s} 违反硬约束：A 与 E 的 F1 能力模型 SHA256 不一致")
            arm_evals_ro["E"][s] = e_recs
            arm_evals_ro["F"][s] = f_recs
            eval_metas_s: dict[str, Any] = {"E": e_meta, "F": f_meta}

            g_eval_dir = out_root / "eval" / "group_g" / f"seed_{s}"
            g_info, g_err = _verify_g_seed_input(
                mapper, s, expected_total_steps=eff_total_steps, expected_total_updates=exp_full_updates
            )
            if g_info is None:
                if g_eval_dir.exists():
                    raise RuntimeError(f"seed={s} G 输入不合法但磁盘存在 G 评估目录：{g_eval_dir} ({g_err})")
                g_missing_reasons[f"seed_{s}"] = str(g_err)
            elif not g_eval_dir.exists():
                g_missing_reasons[f"seed_{s}"] = f"G seed={s} 尚未产出评估目录：{g_eval_dir}"
            else:
                g_recs, g_meta = load_verified_arm_eval_readonly(
                    arm_name="G",
                    seed=s,
                    eval_dir=g_eval_dir,
                    expected_manifest_sha=manifest_sha,
                    expected_controller_sha=g_info["ckpt_sha256"],
                    expected_capability_sha=f1_info["f1_ckpt_sha256"],
                    scene_bindings=scene_bindings,
                )
                arm_evals_ro["G"][s] = g_recs
                eval_metas_s["G"] = g_meta

            seed_ledgers_ro[f"seed_{s}"] = {
                "shared_500k": {
                    "run_dir_relpath": s500["run_dir_relpath"],
                    "latest_ckpt_sha256": s500["latest_ckpt_sha256"],
                    "trainer_state_sha256": s500["trainer_state_sha256"],
                    "replay_buffer_sha256": s500["replay_buffer_sha256"],
                },
                "midpoint_f1": {
                    "f1_ckpt_sha256": f1_info["f1_ckpt_sha256"],
                    "f1_splits_sha256": f1_info["f1_splits_sha256"],
                },
                "branch_fixed_1m": branch_ledger,
                "eval_metas": eval_metas_s,
            }

        arms_summary_ro: dict[str, Any] = {
            "A": compute_arm_summary(a_evals, seed_seq, smoke=smoke),
            "E": compute_arm_summary(arm_evals_ro["E"], seed_seq, smoke=smoke),
            "F": compute_arm_summary(arm_evals_ro["F"], seed_seq, smoke=smoke),
        }
        if len(arm_evals_ro["G"]) == len(seed_seq):
            arms_summary_ro["G"] = compute_arm_summary(arm_evals_ro["G"], seed_seq, smoke=smoke)

        paired_ro: dict[str, Any] = {
            "A_minus_F": compute_paired_comparison(a_evals, arm_evals_ro["F"], seed_seq, label_first="A", label_second="F"),
            "A_minus_E": compute_paired_comparison(a_evals, arm_evals_ro["E"], seed_seq, label_first="A", label_second="E"),
            "E_minus_F": compute_paired_comparison(arm_evals_ro["E"], arm_evals_ro["F"], seed_seq, label_first="E", label_second="F"),
        }
        if "G" in arms_summary_ro:
            paired_ro["A_minus_G"] = compute_paired_comparison(a_evals, arm_evals_ro["G"], seed_seq, label_first="A", label_second="G")
            paired_ro["E_minus_G"] = compute_paired_comparison(arm_evals_ro["E"], arm_evals_ro["G"], seed_seq, label_first="E", label_second="G")
        decomp = verify_additive_decomposition(
            paired_ro["A_minus_F"], paired_ro["A_minus_E"], paired_ro["E_minus_F"]
        )

        agg_report = {
            "experiment_id": "exp01_frozen_attribution",
            "run_id": eff_run_id,
            "mode": "aggregate",
            "manifest_sha256": manifest_sha,
            "config_sha256": config_sha,
            "physics_version": ENV_PHYSICS_VERSION,
            "smoke": bool(smoke),
            "safestep_enabled": False,
            "seeds": seed_seq,
            "g_missing_reasons": g_missing_reasons,
            "group_a_binding": group_a_binding,
            "seed_ledgers": seed_ledgers_ro,
            "arms_summary": arms_summary_ro,
            "paired_comparisons": paired_ro,
            "additive_decomposition_check": decomp,
            "total_wall_seconds": float(time.perf_counter() - t_all),
        }
        agg_path = out_root / "exp01_aggregate_report.json"
        atomic_write_json(agg_path, agg_report)
        agg_sha = sha256_file(agg_path)
        atomic_write_text(agg_path.with_suffix(".sha256"), f"{agg_sha}  {agg_path.name}\n")
        atomic_write_text(out_root / "exp01_aggregate_summary.md", _render_exp01_markdown(agg_report))
        print(f"\n[Exp01-Aggregate-DONE] report={agg_path} (sha256={agg_sha[:12]}...)", flush=True)
        return agg_report

    # --- 模式 3：train / eval / all（先强校验既有清单/输入包/配置/代码再写入任何文件） ---
    dev_str = str(resolve_device(device))
    manifest_path = out_root / "exp01_manifest.json"
    manifest_sha_path = out_root / "exp01_manifest.sha256"
    config_path = out_root / "exp01_config.json"

    if manifest_path.exists():
        if not resume and mode != "eval":
            raise FileExistsError(f"目标目录已存在实验 1 清单，未传 --resume 拒绝覆写：{manifest_path}")
        manifest, manifest_sha = _load_and_verify_existing_manifest(
            out_root,
            expected_config_sha=config_sha,
            expected_input_manifest_sha=mapper.manifest_sha256,
            expected_hyperparams=hp,
            expected_scene_bindings_digest=scene_bindings_digest,
            expected_code_sha=code_sha,
            expected_smoke=smoke,
            strict_code_match=True,
        )
    else:
        if mode == "eval":
            raise FileNotFoundError(f"eval 模式要求已有经训练生成的 exp01_manifest.json：{manifest_path}")
        out_root.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)
        atomic_write_json(config_path, exp01_config)
        atomic_write_text(out_root / "exp01_config.sha256", f"{config_sha}  {config_path.name}\n")
        manifest = {
            "experiment_id": "exp01_frozen_attribution",
            "initial_run_id": eff_run_id,
            "design_docs": ["experiments/CoEvoLoopExperiments.md", "experiments/AblationDesign.md"],
            "physics_version": ENV_PHYSICS_VERSION,
            "smoke": bool(smoke),
            "safestep_enabled": False,
            "git": _git_info(),
            "config_sha256": config_sha,
            "input_bundle": {
                "input_id": mapper.input_id,
                "manifest_sha256": mapper.manifest_sha256,
                "original_root": mapper.original_root.as_posix(),
                "mapped_root": str(mapper.mapped_root),
                "group_a_manifest_sha256": expected_ga_sha,
                "f0_sha256": f0_sha,
                "val_suite_sha256": sha256_file(val_suite_p),
            },
            "hyperparams": hp,
            "scene_bindings": scene_bindings_digest,
            "train_runtime_env_fingerprint": _stable_training_runtime_fingerprint(dev_str),
            "eval_runtime_env_fingerprint": collect_runtime_env_fingerprint(dev_str),
            "code_sha256": code_sha,
        }
        atomic_write_json(manifest_path, manifest)
        manifest_sha = sha256_file(manifest_path)
        atomic_write_text(manifest_sha_path, f"{manifest_sha}  {manifest_path.name}\n")

    old_in = manifest.get("input_bundle") or {}
    trusted_roots = [
        mapper.original_root.as_posix(),
        str(mapper.mapped_root),
        str(old_in.get("original_root") or ""),
        str(old_in.get("mapped_root") or ""),
    ]

    runs_log_path = out_root / "run_registry.jsonl"
    with runs_log_path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "run_id": eff_run_id,
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "mode": mode,
                    "seeds": seed_seq,
                    "arms": arm_seq,
                    "manifest_sha256": manifest_sha,
                    "git_head": _git_info().get("head"),
                    "device": dev_str,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    seed_ledgers: dict[str, Any] = {}
    arm_evals: dict[str, dict[int, dict[str, list[dict[str, Any]]]]] = {"E": {}, "F": {}, "G": {}}
    g_missing_reasons: dict[str, str] = {}

    for s in seed_seq:
        print(f"\n==================== [Exp01] Seed {s} (mode={mode}) ====================", flush=True)
        s500 = _verify_shared_500k_seed_inputs(
            mapper,
            s,
            expected_group_a_manifest_sha=expected_ga_sha,
            expected_midpoint_steps=eff_midpoint_steps,
            expected_midpoint_updates=exp_mid_updates,
            expected_f0_sha=f0_sha,
        )
        f1_info = _verify_f1_seed_inputs(
            mapper,
            s,
            expected_group_a_manifest_sha=expected_ga_sha,
            expected_source_500k_ckpt_sha=s500["latest_ckpt_sha256"],
        )

        # ---------------- Step 1: 冻结 F0 后半程续训（500k -> 1M） ----------------
        branch_root = out_root / "train" / "branch_fixed_1m"
        branch_run_id = f"branch_fixed_s{s}"
        branch_dir = branch_root / "TD3" / "pi1_finetune" / branch_run_id / "closed" / f"seed_{s}"
        branch_marker = branch_dir / "branch_fixed_done.json"
        post_branch_seed = int(s) + POST_BRANCH_ENV_SEED_OFFSET
        branch_ledger: dict[str, Any] | None = None

        if mode in ("train", "all"):
            if resume and branch_marker.is_file():
                branch_ledger = _verify_branch_fixed_run_portable(
                    branch_dir,
                    expected_seed=s,
                    expected_manifest_sha=manifest_sha,
                    expected_total_steps=eff_total_steps,
                    expected_critic_updates=exp_full_updates,
                    expected_f0_sha=f0_sha,
                    expected_f0_relpath=REL_F0_CKPT,
                    expected_env_base_seed=post_branch_seed,
                    expected_num_envs=eff_num_envs,
                    expected_resume_dir_relpath=s500["run_dir_relpath"],
                    expected_resumed_from_step=eff_midpoint_steps,
                    expected_resume_ckpt_sha256=s500["latest_ckpt_sha256"],
                    expected_resume_buffer_sha256=s500["replay_buffer_sha256"],
                    trusted_input_roots=trusted_roots,
                    require_done_marker=True,
                )
                print(
                    f"[Exp01-Train] Resume verified seed={s}: steps={branch_ledger['actual_new_env_steps']}, "
                    f"upd={branch_ledger['actual_critic_updates']}",
                    flush=True,
                )
            else:
                if branch_dir.exists():
                    raise FileExistsError(
                        f"发现未完成或未标记的 branch_fixed 目录（按协议禁止拼接，请核查后以新 run/目录重跑）：{branch_dir}"
                    )
                cfg_fixed = build_ablation_td3_config(
                    stage_label="branch_fixed_500k_to_1m_f0",
                    seed=s,
                    cfm_ckpt=f0_p,
                    val_suite_path=val_suite_p,
                    output_root=branch_root,
                    total_timesteps=eff_total_steps,
                    device=dev_str,
                    num_envs=eff_num_envs,
                    env_seed_override=post_branch_seed,
                    smoke=smoke,
                )
                resume_mapper_spec = mapper.to_dict(
                    subset_relpaths=[
                        s500["latest_ckpt_relpath"],
                        f"{s500['run_dir_relpath']}/resume_state/trainer_state.pt",
                        f"{s500['run_dir_relpath']}/resume_state/replay_buffer.npz",
                    ]
                )
                resume_mapper_spec["expected_checkpoint_relpath"] = s500["latest_ckpt_relpath"]

                def _on_snapshot(snap_manifest: dict[str, Any]) -> None:
                    print(
                        f"[Exp01-Snap] seed={s} step={snap_manifest['step']} upd={snap_manifest['update_count']} "
                        f"pending={snap_manifest.get('pending_updates', 0)} "
                        f"exact_midrun_resume={snap_manifest['exact_midrun_resume_supported']}",
                        flush=True,
                    )
                    if drive_root is not None:
                        dst_snap = (
                            drive_root
                            / "snapshots"
                            / f"seed_{s}"
                            / f"step_{int(snap_manifest['step']):09d}"
                        )
                        sync_batch_to_drive_atomic(
                            Path(snap_manifest["snapshot_dir"]),
                            dst_snap,
                            batch_meta={"seed": s, "step": int(snap_manifest["step"]), "run_id": eff_run_id},
                        )

                ret_dir = run_trainer(
                    cfg_fixed,
                    "closed",
                    s,
                    run_id=branch_run_id,
                    device=dev_str,
                    pretrained=None,
                    save_resume_state=False,
                    resume_from=s500["run_dir"],
                    resume_path_mapper=resume_mapper_spec,
                    diagnostic_snapshot_every=eff_snap_every if eff_snap_every > 0 else None,
                    snapshot_callback=_on_snapshot,
                )
                if Path(ret_dir).resolve() != branch_dir.resolve():
                    raise RuntimeError(f"branch_fixed 输出目录与预期不一致：{ret_dir} != {branch_dir}")
                branch_ledger = _verify_branch_fixed_run_portable(
                    branch_dir,
                    expected_seed=s,
                    expected_manifest_sha=manifest_sha,
                    expected_total_steps=eff_total_steps,
                    expected_critic_updates=exp_full_updates,
                    expected_f0_sha=f0_sha,
                    expected_f0_relpath=REL_F0_CKPT,
                    expected_env_base_seed=post_branch_seed,
                    expected_num_envs=eff_num_envs,
                    expected_resume_dir_relpath=s500["run_dir_relpath"],
                    expected_resumed_from_step=eff_midpoint_steps,
                    expected_resume_ckpt_sha256=s500["latest_ckpt_sha256"],
                    expected_resume_buffer_sha256=s500["replay_buffer_sha256"],
                    trusted_input_roots=trusted_roots,
                    require_done_marker=False,
                )
                atomic_write_json(
                    branch_marker,
                    {"manifest_sha256": manifest_sha, "run_id": eff_run_id, **branch_ledger},
                )
                if drive_root is not None:
                    # 排除 snapshots/ 避免重复拷贝已分批同步的 50k 大快照，并保持与本地 aggregate 一致的目录结构
                    sync_batch_to_drive_atomic(
                        branch_dir,
                        drive_root
                        / "train"
                        / "branch_fixed_1m"
                        / "TD3"
                        / "pi1_finetune"
                        / branch_run_id
                        / "closed"
                        / f"seed_{s}",
                        batch_meta={"seed": s, "stage": "branch_fixed_1m_complete", "run_id": eff_run_id},
                        exclude_dirs=("snapshots",),
                    )
        else:
            # eval 模式同样严格核验 branch_fixed_done.json 内容与跨机器来源
            if any(a in ("E", "F") for a in arm_seq):
                branch_ledger = _verify_branch_fixed_run_portable(
                    branch_dir,
                    expected_seed=s,
                    expected_manifest_sha=manifest_sha,
                    expected_total_steps=eff_total_steps,
                    expected_critic_updates=exp_full_updates,
                    expected_f0_sha=f0_sha,
                    expected_f0_relpath=REL_F0_CKPT,
                    expected_env_base_seed=post_branch_seed,
                    expected_num_envs=eff_num_envs,
                    expected_resume_dir_relpath=s500["run_dir_relpath"],
                    expected_resumed_from_step=eff_midpoint_steps,
                    expected_resume_ckpt_sha256=s500["latest_ckpt_sha256"],
                    expected_resume_buffer_sha256=s500["replay_buffer_sha256"],
                    trusted_input_roots=trusted_roots,
                    require_done_marker=True,
                )

        # ---------------- Step 2: 评估 E / F / G（严格 SafeStep OFF） ----------------
        eval_metas: dict[str, Any] = {}
        if mode in ("eval", "all"):
            need_fixed_ctrl = any(a in ("E", "F") for a in arm_seq)
            fixed_latest_ckpt: Path | None = None
            fixed_latest_sha: str | None = None
            if need_fixed_ctrl:
                assert branch_ledger is not None
                fixed_latest_ckpt = Path(branch_ledger["latest_ckpt"])
                fixed_latest_sha = sha256_file(fixed_latest_ckpt)
                if fixed_latest_sha != branch_ledger["latest_ckpt_sha256"]:
                    raise RuntimeError(f"seed={s} branch_fixed latest.pt 哈希漂移")

            if "E" in arm_seq:
                assert fixed_latest_ckpt is not None
                e_recs, e_meta = evaluate_arm_seed(
                    arm_name="E",
                    seed=s,
                    controller_ckpt=fixed_latest_ckpt,
                    capability_ckpt=f1_info["f1_ckpt"],
                    scene_bindings=scene_bindings,
                    eval_dir=out_root / "eval" / "group_e" / f"seed_{s}",
                    manifest_sha=manifest_sha,
                    device=dev_str,
                    resume=bool(resume),
                    drive_eval_sync_dir=(drive_root / "eval" / "group_e" / f"seed_{s}") if drive_root else None,
                )
                arm_evals["E"][s] = e_recs
                eval_metas["E"] = e_meta

            if "F" in arm_seq:
                assert fixed_latest_ckpt is not None
                f_recs, f_meta = evaluate_arm_seed(
                    arm_name="F",
                    seed=s,
                    controller_ckpt=fixed_latest_ckpt,
                    capability_ckpt=f0_p,
                    scene_bindings=scene_bindings,
                    eval_dir=out_root / "eval" / "group_f" / f"seed_{s}",
                    manifest_sha=manifest_sha,
                    device=dev_str,
                    resume=bool(resume),
                    drive_eval_sync_dir=(drive_root / "eval" / "group_f" / f"seed_{s}") if drive_root else None,
                )
                arm_evals["F"][s] = f_recs
                eval_metas["F"] = f_meta

            if "E" in eval_metas and "F" in eval_metas:
                if eval_metas["E"]["controller_ckpt_sha256"] != eval_metas["F"]["controller_ckpt_sha256"]:
                    raise RuntimeError(f"seed={s} 违反硬约束：E 与 F 未使用同一份冻结分支 TD3 权重！")
                if eval_metas["E"]["controller_ckpt_sha256"] != fixed_latest_sha:
                    raise RuntimeError(f"seed={s} E/F 评估权重与冻结分支 1M latest.pt 不一致")

            if "G" in arm_seq:
                g_info, g_err = _verify_g_seed_input(
                    mapper,
                    s,
                    expected_total_steps=eff_total_steps,
                    expected_total_updates=exp_full_updates,
                )
                if g_info is None:
                    g_missing_reasons[f"seed_{s}"] = str(g_err)
                    print(f"[Exp01-G] WARNING skipped seed={s}: {g_err}", flush=True)
                else:
                    g_recs, g_meta = evaluate_arm_seed(
                        arm_name="G",
                        seed=s,
                        controller_ckpt=g_info["ckpt_path"],
                        capability_ckpt=f1_info["f1_ckpt"],
                        scene_bindings=scene_bindings,
                        eval_dir=out_root / "eval" / "group_g" / f"seed_{s}",
                        manifest_sha=manifest_sha,
                        device=dev_str,
                        resume=bool(resume),
                        drive_eval_sync_dir=(drive_root / "eval" / "group_g" / f"seed_{s}") if drive_root else None,
                    )
                    arm_evals["G"][s] = g_recs
                    eval_metas["G"] = g_meta

        seed_ledgers[f"seed_{s}"] = {
            "shared_500k": {
                "run_dir_relpath": s500["run_dir_relpath"],
                "latest_ckpt_sha256": s500["latest_ckpt_sha256"],
                "trainer_state_sha256": s500["trainer_state_sha256"],
                "replay_buffer_sha256": s500["replay_buffer_sha256"],
            },
            "midpoint_f1": {
                "f1_ckpt_sha256": f1_info["f1_ckpt_sha256"],
                "f1_splits_sha256": f1_info["f1_splits_sha256"],
            },
            "branch_fixed_1m": branch_ledger,
            "eval_metas": eval_metas,
        }

    arms_summary: dict[str, Any] = {}
    for arm in ("E", "F", "G"):
        if len(arm_evals[arm]) == len(seed_seq):
            arms_summary[arm] = compute_arm_summary(arm_evals[arm], seed_seq, smoke=smoke)

    paired_comparisons: dict[str, Any] = {}
    if "E" in arms_summary and "F" in arms_summary:
        paired_comparisons["E_minus_F"] = compute_paired_comparison(
            arm_evals["E"], arm_evals["F"], seed_seq, label_first="E", label_second="F"
        )
    if "E" in arms_summary and "G" in arms_summary:
        paired_comparisons["E_minus_G"] = compute_paired_comparison(
            arm_evals["E"], arm_evals["G"], seed_seq, label_first="E", label_second="G"
        )

    additive_check: dict[str, Any] | None = None
    group_a_binding: dict[str, Any] | None = None
    if local_group_a_root is not None:
        ga_root_cand = project_path(local_group_a_root).resolve()
        a_evals, group_a_binding = _load_local_group_a_episodes(
            ga_root_cand, seed_seq, scene_bindings, smoke=smoke
        )
        for s in seed_seq:
            a_f1_sha = group_a_binding["per_seed_eval_meta"][f"seed_{s}"]["f1_ckpt_sha256"]
            e_meta = seed_ledgers[f"seed_{s}"]["eval_metas"].get("E")
            if e_meta is not None and e_meta["capability_ckpt_sha256"] != a_f1_sha:
                raise RuntimeError(f"seed={s} 违反硬约束：A 与 E 的 F1 能力模型 SHA256 不一致")
        arms_summary["A"] = compute_arm_summary(a_evals, seed_seq, smoke=smoke)
        if "F" in arms_summary:
            paired_comparisons["A_minus_F"] = compute_paired_comparison(
                a_evals, arm_evals["F"], seed_seq, label_first="A", label_second="F"
            )
        if "E" in arms_summary:
            paired_comparisons["A_minus_E"] = compute_paired_comparison(
                a_evals, arm_evals["E"], seed_seq, label_first="A", label_second="E"
            )
        if "G" in arms_summary:
            paired_comparisons["A_minus_G"] = compute_paired_comparison(
                a_evals, arm_evals["G"], seed_seq, label_first="A", label_second="G"
            )
        if all(k in paired_comparisons for k in ("A_minus_F", "A_minus_E", "E_minus_F")):
            additive_check = verify_additive_decomposition(
                paired_comparisons["A_minus_F"],
                paired_comparisons["A_minus_E"],
                paired_comparisons["E_minus_F"],
            )

    report: dict[str, Any] = {
        "experiment_id": "exp01_frozen_attribution",
        "run_id": eff_run_id,
        "mode": mode,
        "manifest_sha256": manifest_sha,
        "config_sha256": config_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "safestep_enabled": False,
        "seeds": seed_seq,
        "arms_requested": arm_seq,
        "g_missing_reasons": g_missing_reasons,
        "group_a_binding": group_a_binding,
        "seed_ledgers": seed_ledgers,
        "arms_summary": arms_summary,
        "paired_comparisons": paired_comparisons,
        "additive_decomposition_check": additive_check,
        "total_wall_seconds": float(time.perf_counter() - t_all),
    }

    # 按 run_id 独立落盘，防止多轮按种子 --resume 相互覆盖历史报告
    per_run_dir = out_root / "reports" / eff_run_id
    per_run_dir.mkdir(parents=True, exist_ok=True)
    report_path = per_run_dir / f"exp01_report_{mode}.json"
    atomic_write_json(report_path, report)
    report_sha = sha256_file(report_path)
    atomic_write_text(report_path.with_suffix(".sha256"), f"{report_sha}  {report_path.name}\n")
    summary_md_path: Path | None = None
    if arms_summary:
        summary_md_path = per_run_dir / "exp01_summary.md"
        atomic_write_text(summary_md_path, _render_exp01_markdown(report))
    if drive_root is not None:
        _sync_immutable_run_reports(
            out_root=out_root,
            drive_root=drive_root,
            run_id=eff_run_id,
            report_path=report_path,
            summary_md_path=summary_md_path,
        )
    print(f"\n[Exp01-DONE] mode={mode} run_id={eff_run_id} report={report_path} (sha256={report_sha[:12]}...)", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CoEvoLoop 实验 1（exp/01-frozen-attribution）执行器")
    parser.add_argument(
        "--mode",
        choices=("export_config", "migration_smoke", "train", "eval", "all", "aggregate"),
        default="all",
    )
    parser.add_argument("--input-root", default=".")
    parser.add_argument("--input-manifest", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(PHASE3A_SEEDS))
    parser.add_argument("--arms", nargs="+", default=["E", "F", "G"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--midpoint-steps", type=int, default=SHARED_MIDPOINT_STEPS)
    parser.add_argument("--total-steps", type=int, default=FULL_BUDGET_STEPS)
    parser.add_argument("--snapshot-every", type=int, default=50_000)
    parser.add_argument("--drive-sync-dir", default=None)
    parser.add_argument("--local-group-a-root", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    res = run_exp01(
        mode=args.mode,
        input_root=args.input_root,
        input_manifest=args.input_manifest,
        output_root=args.output_root,
        run_id=args.run_id,
        seeds=args.seeds,
        arms=args.arms,
        device=args.device,
        num_envs=args.num_envs,
        midpoint_steps=args.midpoint_steps,
        total_steps=args.total_steps,
        snapshot_every=args.snapshot_every,
        drive_sync_dir=args.drive_sync_dir,
        local_group_a_root=args.local_group_a_root,
        resume=args.resume,
        smoke=args.smoke,
    )
    if args.mode == "export_config":
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
