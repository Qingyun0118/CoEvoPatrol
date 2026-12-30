"""实验 5（exp/05-capflow-caproute-ablation）全流程编排、T4 预检、串行评估与流式聚合入口。

严格对齐 experiments/CapFlowCapRouteAblation.md v1.1（2026-12-30）：
  1. 3×2 消融矩阵：V-Route / V-Greedy / F0-Route / F0-Greedy / Det-Route / Det-Greedy × 3 个 P 末点控制器（seed 0,1,2），
     全程 SafeStep OFF，新增 TD3 训练步数为零；
  2. 正式阶段（非 --smoke 的 train_detreg* / d0_holdout_diag / eval_unit / eval / all）强制执行 Colab T4 平台门禁
     （独立 T4 设备名标记 + 干净 Git clone 校验），拒绝在本机 3060 或 CPU 上启动正式训练与确认集评估；
  3. 严格单进程串行：编排器按阶段与单 (arm, seed) 顺序拉起独立子进程退出释放显存/主存，
     结合 fcntl.flock 防重叠锁、ResourceGuard 事前/事中资源检查与 OOM 安全暂停（保留已完成进度，不降配、不重试、不杀外部进程）；
  4. 可迁移只读输入根（RestrictedPathMapper，相对 Results/... 布局）、实例工作盘（/content/runs/<run_id>）与
     可选 Drive 原子持久化（sync_batch_to_drive_atomic）+ 断线重启后经 SHA256 验真恢复已完成阶段/IID 批次/完整连续轨迹；
  5. 评估与续跑在 eval_meta / batch_done / track_XX.done 上强绑定组别、种子、规范化决策配置哈希、有效残差哈希
     （无残差显式标记为 "NONE"）、模型/代码/数据与同批静态 T4 平台签名，杜绝 V/F0 四格错用缓存；
  6. 严格只读流式聚合（aggregate）：逐 (arm, seed) 读取、归约并立即释放原始 episodes，避免全套逐候选日志常驻内存；
     报告六类独立场景、IID 320、连续部署、预指定 8 组配对、共同成功 PL/EC 差值、交互效应、CF-SR 加法恒等校验、
     同初始态首跳/越限诊断及 D0 留出离线诊断（所有成功率严格按 0–100 百分数输出，绝不二次乘 100）。
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

from Decision.coevo.selector import clear_model_cache
from Env.env import ENV_PHYSICS_VERSION
from evaluator import evaluate_suite
from experiments.coevo_benchmark.eval_ablation_suite import (
    ALL_METRIC_KEYS,
    evaluate_arm_seed,
    load_and_verify_confirm_v3_bindings_from_root,
    load_verified_arm_eval_readonly,
)
from experiments.coevo_benchmark.eval_coevo import make_coevo_decision_config
from experiments.coevo_benchmark.exp05_oom_guard import (
    DEFAULT_MIN_DISK_FREE_MIB,
    DEFAULT_MIN_RAM_AVAIL_MIB,
    DEFAULT_MIN_VRAM_FREE_MIB,
    InsufficientResourceError,
    ResourceGuard,
    RunDirectoryLock,
    assert_platform_compatible,
    collect_exp05_platform_fingerprint,
    configure_exp05_runtime,
    enforce_formal_t4_gate,
    ensure_drive_batch_synced,
    read_pid_rss_mib,
    release_memory,
    sample_resource_snapshot,
    static_platform_signature,
)
from experiments.coevo_benchmark.input_migration import (
    RestrictedPathMapper,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    sync_batch_to_drive_atomic,
)
from experiments.coevo_benchmark.run_ablation_group_a import (
    IID_CATEGORIES_ORDER,
    _calc_continual_track_level,
    _calc_subset_metrics,
    _mean_sd,
)
from experiments.coevo_benchmark.train_detreg import (
    DETREG_ARCH,
    DETREG_TRAIN_HPARAMS,
    EXPECTED_DETREG_NUM_PARAMS,
    EXPECTED_F0_NUM_PARAMS,
    _verify_sidecar_sha256,
    run_d0_holdout_diagnostics,
    run_detreg_formal_training,
    run_detreg_temp_calibration,
)
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, load_checkpoint, project_path

EXP05_SEEDS: tuple[int, ...] = (0, 1, 2)
EXP05_ARMS: tuple[str, ...] = (
    "V-Route",
    "V-Greedy",
    "F0-Route",
    "F0-Greedy",
    "Det-Route",
    "Det-Greedy",
)

EXP05_ARM_SPECS: dict[str, dict[str, Any]] = {
    "V-Route": {"row": "V", "model_type": "coevo_cfm", "planner_mode": "caproute", "use_residual": True, "rng_align": False},
    "V-Greedy": {"row": "V", "model_type": "coevo_cfm", "planner_mode": "greedy_cap", "use_residual": True, "rng_align": True},
    "F0-Route": {"row": "F0", "model_type": "coevo_cfm", "planner_mode": "caproute", "use_residual": False, "rng_align": False},
    "F0-Greedy": {"row": "F0", "model_type": "coevo_cfm", "planner_mode": "greedy_cap", "use_residual": False, "rng_align": True},
    "Det-Route": {"row": "DetReg", "model_type": "coevo_detreg", "planner_mode": "caproute", "use_residual": False, "rng_align": False},
    "Det-Greedy": {"row": "DetReg", "model_type": "coevo_detreg", "planner_mode": "greedy_cap", "use_residual": False, "rng_align": False},
}

EXP05_PRESPECIFIED_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("main_caproute", "V-Route", "V-Greedy"),
    ("main_capflow", "F0-Route", "Det-Route"),
    ("supp_residual_route", "V-Route", "F0-Route"),
    ("supp_residual_greedy", "V-Greedy", "F0-Greedy"),
    ("supp_alt_f0_route_vs_greedy", "F0-Route", "F0-Greedy"),
    ("supp_alt_det_route_vs_greedy", "Det-Route", "Det-Greedy"),
    ("supp_alt_greedy_f0_vs_det", "F0-Greedy", "Det-Greedy"),
    ("supp_full_replacement", "V-Route", "Det-Route"),
)

EXPECTED_EXP03_MANIFEST_SHA256 = "72847fb6ae4ebc790b7e2863ccd190e525e244c10db34c842de780286cc029fc"
EXPECTED_D0_NPZ_SHA256 = "2ce4b59737a2fa11b191a355badf679d24ea3ab3f2ec94c21d5c5d89e3bd1874"
EXPECTED_F0_CKPT_SHA256 = "fe3dd4f51e9b767108b731aa13f7403bf0fac13b4a89c542562b10305df936a4"
EXPECTED_D0_SPLITS_SHA256 = "507b39921a4f552d2b32acabd3050098f5ff3bcc1d74475258b99c837cec71ee"
EXPECTED_PHASE3B_MANIFEST_SHA256 = "f2555f3387f3f1c0d82ea6133efc4c7977fe542e6af1e64508513e91887b23bb"

EXPECTED_P_SEED_HASHES: dict[int, dict[str, str]] = {
    0: {
        "latest": "beda76f6f5356033f257b3ad51a41bd4825d794150d69dbf7037cc1bf6071e60",
        "v009": "032597fe3ed28ee516629ac06e12242f562e870eb41e0af847be838bda17bd93",
    },
    1: {
        "latest": "b272d83c9cd30037157a2885cb3df4471b0e8428a1cbfe6ac563bd716374c2ff",
        "v009": "948645e0f36224402bd97c304c064ef8044bb395256b8924315f3e92fb76e7cd",
    },
    2: {
        "latest": "0978147d8ddfc1849897ac0e89ccde311890cee4543dcd70558281fa5daaf566",
        "v009": "23e3462a751453fc67bada1b4e3ad3ff45de822818031b0889cc3e25a426954b",
    },
}

REL_EXP03_MANIFEST = "Results/coevo_experiments/colab/exp03_5fb63d58/exp03_manifest.json"
REL_EXP03_CONFIG = "Results/coevo_experiments/colab/exp03_5fb63d58/exp03_config.json"
REL_D0_NPZ = "Results/coevo_experiments/fair_v2/datasets/d0_nominal_24k.npz"
REL_F0_CKPT = "Results/coevo_experiments/fair_v2/models/r0/coevo_cfm.pt"
REL_D0_SPLITS = "Results/coevo_experiments/colab/exp03_p0_9427dd49/d0_f0_splits.json"
REL_PHASE3B_MANIFEST = "Results/coevo_experiments/fair_v2/coevo_v3_phase3b_confirmation/phase3b_confirmation_manifest.json"
REL_CONFIRM_SCENE_ROOT = "Results/shared_scenes/dynamic_v2_confirm_v3_600k"
REL_VAL_SUITE = "Results/shared_scenes/dynamic_v2/full/core/val_dynamic_8.json"

DEFAULT_FORMAL_LOCAL_ARCHIVE_BASE = "Results/coevo_experiments/exp05_capflow_caproute"
COLAB_DRIVE_MOUNT_ROOT = Path("/content/drive")
COLAB_MYDRIVE_ROOT = Path("/content/drive/MyDrive")
MAX_EVAL_WORKERS = 8
DEFAULT_PER_WORKER_RAM_RESERVE_MIB = 2048.0
DEFAULT_PER_WORKER_VRAM_RESERVE_MIB = 384.0

EXP05_CORE_DEPENDENCY_FILES: tuple[str, ...] = (
    "Env/env.py",
    "Env/domain_evolution.py",
    "Env/observation.py",
    "Decision/__init__.py",
    "Decision/coevo/__init__.py",
    "Decision/coevo/features.py",
    "Decision/coevo/models.py",
    "Decision/coevo/selector.py",
    "Decision/coevo/tour_solver.py",
    "runtime.py",
    "evaluator.py",
    "experiments/coevo_benchmark/input_migration.py",
    "experiments/coevo_benchmark/eval_ablation_suite.py",
    "experiments/coevo_benchmark/eval_coevo.py",
    "experiments/coevo_benchmark/train_capability.py",
    "experiments/coevo_benchmark/exp05_oom_guard.py",
    "experiments/coevo_benchmark/train_detreg.py",
    "experiments/coevo_benchmark/run_exp05_capflow_caproute.py",
)

# 禁止同步到 Drive 的锁文件与瞬态运行标记
_DRIVE_SYNC_EXCLUDE = ("exp05_active.flock", "exp05_active.lock.json", ".active_eval_compute")


def _rel_p_binding(seed: int) -> str:
    return f"Results/coevo_experiments/colab/exp03_5fb63d58/eval/arm_P/seed_{int(seed)}/arm_p_eval_binding.json"


def _rel_p_eval_meta(seed: int) -> str:
    return f"Results/coevo_experiments/colab/exp03_5fb63d58/eval/arm_P/seed_{int(seed)}/eval_meta.json"


def _rel_p_branch_done(seed: int) -> str:
    return f"Results/coevo_experiments/colab/exp03_5fb63d58/train/branch_p_1m/TD3/pi1_finetune/branch_p_1m_s{int(seed)}/closed/seed_{int(seed)}/branch_p_done.json"


def _rel_p_latest_ckpt(seed: int) -> str:
    return f"Results/coevo_experiments/colab/exp03_5fb63d58/train/branch_p_1m/TD3/pi1_finetune/branch_p_1m_s{int(seed)}/closed/seed_{int(seed)}/models/latest.pt"


def _rel_p_v009_ckpt(seed: int) -> str:
    return f"Results/coevo_experiments/colab/exp03_5fb63d58/train/branch_p_1m/TD3/pi1_finetune/branch_p_1m_s{int(seed)}/closed/seed_{int(seed)}/online_capability/versions/v009.pt"


def _canonical_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def collect_code_sha256(repo_root: Path | None = None) -> dict[str, str]:
    root = (repo_root or project_path(".")).resolve()
    out: dict[str, str] = {}
    for rel in EXP05_CORE_DEPENDENCY_FILES:
        p = root / rel
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"缺少核心源码文件或为符号链接：{p}")
        out[rel] = sha256_file(p)
    return out


def collect_git_info(*, require_clean_formal: bool = False, expected_sha: str | None = None) -> dict[str, Any]:
    root = project_path(".").resolve()
    git_dir = root / ".git"
    if not git_dir.exists():
        if require_clean_formal:
            raise RuntimeError(f"正式运行要求干净 git clone 仓库，当前目录缺少 .git：{root}")
        return {"git_present": False, "branch": None, "head": None, "status_short": None}

    def _run(args: list[str]) -> str:
        res = subprocess.run(args, cwd=root, capture_output=True, text=True)
        return res.stdout.strip() if res.returncode == 0 else ""

    head = _run(["git", "rev-parse", "HEAD"])
    branch = _run(["git", "branch", "--show-current"])
    status_short = _run(["git", "status", "--porcelain"])
    if expected_sha and head != str(expected_sha).strip():
        raise RuntimeError(f"Git HEAD 失配：{head} != {expected_sha}")
    if require_clean_formal:
        if not head or len(head) != 40:
            raise RuntimeError(f"正式运行无法读取完整 40 位 Git SHA：{head!r}")
        if status_short:
            raise RuntimeError(f"正式运行要求干净工作树，当前存在未提交变更：\n{status_short}")
    return {"git_present": True, "branch": branch or "HEAD(detached)", "head": head, "status_short": status_short}


def build_input_mapper(
    input_root: str | Path,
    input_manifest: str | Path | None = None,
    *,
    expected_input_manifest_sha: str | None = None,
) -> RestrictedPathMapper:
    """构建只读输入映射器：有 input_manifest 时走全白名单强校验，否则按 input_root 相对布局解析。"""
    in_root = Path(input_root)
    if in_root.is_symlink() or not in_root.is_dir():
        raise FileNotFoundError(f"只读输入根目录不存在或为符号链接：{in_root}")
    if input_manifest is not None:
        return RestrictedPathMapper.from_manifest(
            in_root,
            input_manifest,
            expected_manifest_sha256=expected_input_manifest_sha,
        )
    return RestrictedPathMapper(
        original_root=str(project_path(".").resolve()),
        mapped_root=in_root.resolve(),
    )


def verify_exp05_inputs(
    mapper: RestrictedPathMapper,
    seeds: list[int] | tuple[int, ...] = EXP05_SEEDS,
) -> dict[str, Any]:
    """全量核验实验 5 固定输入：五项协议文件、11 份确认场景及 3 种子 P 权重/残差双向核对。"""
    bundle_summary = mapper.verify_bundle() if mapper.file_hashes else None

    def _check_file(rel: str, expected_sha: str | None = None) -> tuple[Path, str, int]:
        p = mapper.resolve_relpath(rel, expect_file=True, verify_hash=True)
        got = sha256_file(p)
        if expected_sha is not None and got != expected_sha:
            raise RuntimeError(f"输入文件 SHA256 失配：{rel} ({got} != {expected_sha})")
        return p, got, int(p.stat().st_size)

    exp03_mf_p, exp03_mf_sha, exp03_mf_sz = _check_file(REL_EXP03_MANIFEST, EXPECTED_EXP03_MANIFEST_SHA256)
    d0_p, d0_sha, d0_sz = _check_file(REL_D0_NPZ, EXPECTED_D0_NPZ_SHA256)
    f0_p, f0_sha, f0_sz = _check_file(REL_F0_CKPT, EXPECTED_F0_CKPT_SHA256)
    d0_sp_p, d0_sp_sha, d0_sp_sz = _check_file(REL_D0_SPLITS, EXPECTED_D0_SPLITS_SHA256)
    p3b_mf_p, p3b_mf_sha, p3b_mf_sz = _check_file(REL_PHASE3B_MANIFEST, EXPECTED_PHASE3B_MANIFEST_SHA256)
    val_p, val_sha, val_sz = _check_file(REL_VAL_SUITE, None)

    scene_root_p = mapper.resolve_relpath(REL_CONFIRM_SCENE_ROOT, expect_file=False, verify_hash=False)
    scene_bindings = load_and_verify_confirm_v3_bindings_from_root(scene_root_p, p3b_mf_p)

    # 校验每个种子的 arm_p_eval_binding.json <-> branch_p_done.json <-> 磁盘 latest.pt / v009.pt 双向一致
    seed_assets: dict[int, dict[str, Any]] = {}
    for s in [int(x) for x in seeds]:
        if s not in EXPECTED_P_SEED_HASHES:
            raise ValueError(f"不支持的 P 训练种子：{s}（仅允许 0, 1, 2）")
        exp_h = EXPECTED_P_SEED_HASHES[s]
        bind_p, bind_sha, bind_sz = _check_file(_rel_p_binding(s))
        done_p, done_sha, done_sz = _check_file(_rel_p_branch_done(s))
        lat_p, lat_sha, lat_sz = _check_file(_rel_p_latest_ckpt(s), exp_h["latest"])
        v09_p, v09_sha, v09_sz = _check_file(_rel_p_v009_ckpt(s), exp_h["v009"])

        bind = json.loads(bind_p.read_text(encoding="utf-8"))
        done = json.loads(done_p.read_text(encoding="utf-8"))
        if int(bind.get("seed", -1)) != s or int(done.get("seed", -1)) != s:
            raise RuntimeError(f"seed={s} 绑定或完成标记中种子编号失配")
        if bind.get("manifest_sha256") != exp03_mf_sha or done.get("manifest_sha256") != exp03_mf_sha:
            raise RuntimeError(f"seed={s} exp03 manifest_sha256 双向核对失败")
        if bind.get("base_f0_sha256") != f0_sha or done.get("decision_model_sha256") != f0_sha:
            raise RuntimeError(f"seed={s} F0 SHA256 双向核对失败")
        if bind.get("controller_ckpt_sha256") != lat_sha or done.get("latest_ckpt_sha256") != lat_sha:
            raise RuntimeError(f"seed={s} latest.pt SHA256 双向核对失败")
        if int(bind.get("online_residual_version_id", -1)) != 9 or int(done.get("last_active_version_id", -1)) != 9:
            raise RuntimeError(f"seed={s} 最终生效残差版本非 v009")
        if bind.get("online_residual_version_sha256") != v09_sha or done.get("last_active_version_sha256") != v09_sha:
            raise RuntimeError(f"seed={s} v009.pt SHA256 双向核对失败")

        # 核对磁盘 latest.pt 内嵌元数据确实为同种子 1M 末点，禁止误载 best 或跨种子权重
        lat_obj = torch.load(lat_p, map_location="cpu", weights_only=True)
        lat_meta = lat_obj.get("metadata") or {}
        if int(lat_meta.get("seed", -999)) != s:
            raise RuntimeError(f"seed={s} latest.pt 内嵌 metadata.seed 失配：{lat_meta.get('seed')}")
        if int(lat_meta.get("global_step", -1)) != 1_000_000:
            raise RuntimeError(f"seed={s} latest.pt 非 1M 末点：global_step={lat_meta.get('global_step')}")
        del lat_obj

        seed_assets[s] = {
            "seed": s,
            "binding": {"relpath": _rel_p_binding(s), "path": str(bind_p), "sha256": bind_sha, "bytes": bind_sz},
            "branch_done": {"relpath": _rel_p_branch_done(s), "path": str(done_p), "sha256": done_sha, "bytes": done_sz},
            "latest_ckpt": {"relpath": _rel_p_latest_ckpt(s), "path": str(lat_p), "sha256": lat_sha, "bytes": lat_sz},
            "v009_ckpt": {"relpath": _rel_p_v009_ckpt(s), "path": str(v09_p), "sha256": v09_sha, "bytes": v09_sz},
        }

    return {
        "input_root": str(mapper.mapped_root),
        "input_manifest_sha256": mapper.manifest_sha256,
        "input_id": mapper.input_id,
        "bundle_summary": bundle_summary,
        "protocol_files": {
            "exp03_manifest": {"relpath": REL_EXP03_MANIFEST, "path": str(exp03_mf_p), "sha256": exp03_mf_sha, "bytes": exp03_mf_sz},
            "d0_npz": {"relpath": REL_D0_NPZ, "path": str(d0_p), "sha256": d0_sha, "bytes": d0_sz},
            "f0_ckpt": {"relpath": REL_F0_CKPT, "path": str(f0_p), "sha256": f0_sha, "bytes": f0_sz},
            "d0_splits": {"relpath": REL_D0_SPLITS, "path": str(d0_sp_p), "sha256": d0_sp_sha, "bytes": d0_sp_sz},
            "phase3b_manifest": {"relpath": REL_PHASE3B_MANIFEST, "path": str(p3b_mf_p), "sha256": p3b_mf_sha, "bytes": p3b_mf_sz},
            "val_dynamic_8": {"relpath": REL_VAL_SUITE, "path": str(val_p), "sha256": val_sha, "bytes": val_sz},
        },
        "scene_bindings": scene_bindings,
        "seed_assets": seed_assets,
        "data_sha256": {
            "d0_npz": d0_sha,
            "d0_splits": d0_sp_sha,
            "phase3b_manifest": p3b_mf_sha,
            "iid_confirm_320": scene_bindings["iid_confirm_320"]["sha256"],
            "continual_tracks": {t["track_id"]: t["sha256"] for t in scene_bindings["continual_dynamic"]["tracks"]},
        },
    }


def build_arm_decision_config(
    arm: str,
    *,
    f0_path: Path,
    detreg_path: Path | None,
    v009_path: Path | None,
    device: str,
    gpu_sync_timing: bool = True,
    record_candidate_diagnostics: bool = True,
) -> tuple[dict[str, Any], Path, str]:
    """为 6 个实验组构造统一、严防越界与残差误用的决策配置，返回 (dec_cfg, capability_ckpt_path, effective_residual_sha256)。"""
    if arm not in EXP05_ARM_SPECS:
        raise ValueError(f"未知实验 5 组别：{arm!r}")
    spec = EXP05_ARM_SPECS[arm]
    model_type = str(spec["model_type"])
    planner_mode = str(spec["planner_mode"])
    use_residual = bool(spec["use_residual"])

    if model_type == "coevo_detreg":
        if detreg_path is None:
            raise ValueError(f"组别 {arm} 需要正式 DetReg 权重路径")
        cap_p = Path(detreg_path).resolve()
    else:
        cap_p = Path(f0_path).resolve()

    dec_cfg = make_coevo_decision_config(
        model_type,
        cap_p,
        device=str(device),
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        keep_online_state=False,
        use_arrival_chaining=True,
        cvar_alpha=0.25,
        geom_soft_weight=0.75,
        risk_weight=3.5,
        damage_weight=4.0,
        kappa=0.75,
        coll_threshold=0.25,
        enable_nearfield_stress=False,
        seed=0,
    )
    dec_cfg["record_regret"] = False
    dec_cfg["planner_mode"] = planner_mode
    dec_cfg["greedy_rng_align"] = bool(spec["rng_align"])
    dec_cfg["record_candidate_diagnostics"] = bool(record_candidate_diagnostics)
    dec_cfg["gpu_sync_timing"] = bool(gpu_sync_timing and str(device).startswith("cuda"))

    if use_residual:
        if v009_path is None or not Path(v009_path).is_file():
            raise FileNotFoundError(f"组别 {arm} 缺少必需的同种子 v009 残差文件：{v009_path}")
        res_p = Path(v009_path).resolve()
        dec_cfg["online_residual_path"] = str(res_p)
        eff_res_sha = sha256_file(res_p)
    else:
        dec_cfg["online_residual_path"] = None
        eff_res_sha = "NONE"

    return dec_cfg, cap_p, eff_res_sha


def canonical_decision_config_sha256(
    dec_cfg: dict[str, Any],
    *,
    capability_ckpt_sha256: str,
    effective_residual_sha256: str,
) -> str:
    """规范化决策配置哈希：用内容 SHA256 取代本机绝对路径，完整绑定策略、选路器、残差及全部评分超参。"""
    norm = copy.deepcopy(dec_cfg)
    norm.pop("model_path", None)
    norm.pop("online_residual_path", None)
    norm.pop("closedloop_adapter_path", None)
    norm["capability_ckpt_sha256"] = str(capability_ckpt_sha256)
    norm["effective_residual_sha256"] = str(effective_residual_sha256)
    return _canonical_json_sha256(norm)


def build_eval_extra_binding(
    *,
    arm: str,
    seed: int,
    dec_cfg: dict[str, Any],
    controller_ckpt_sha256: str,
    capability_ckpt_sha256: str,
    effective_residual_sha256: str,
    code_sha256: dict[str, str],
    data_sha256: dict[str, Any],
    platform_fp: dict[str, Any],
) -> dict[str, Any]:
    """构造强校验续跑与汇总绑定字典（覆盖验收项 4 的全部防错缓存字段）。"""
    spec = EXP05_ARM_SPECS[arm]
    return {
        "schema_version": 1,
        "arm": str(arm),
        "seed": int(seed),
        "row": str(spec["row"]),
        "model_type": str(spec["model_type"]),
        "planner_mode": str(spec["planner_mode"]),
        "safestep_enabled": False,
        "controller_ckpt_sha256": str(controller_ckpt_sha256),
        "capability_ckpt_sha256": str(capability_ckpt_sha256),
        "effective_residual_sha256": str(effective_residual_sha256),
        "canonical_decision_config_sha256": canonical_decision_config_sha256(
            dec_cfg,
            capability_ckpt_sha256=capability_ckpt_sha256,
            effective_residual_sha256=effective_residual_sha256,
        ),
        "code_sha256_digest": _canonical_json_sha256(code_sha256),
        "data_sha256_digest": _canonical_json_sha256(data_sha256),
        "platform_signature": static_platform_signature(platform_fp),
    }


def _verify_drive_batch_integrity(drive_batch_dir: Path) -> list[dict[str, Any]] | None:
    """校验 Drive 批次目录的 _SYNC_DONE.json 与逐文件字节数/SHA256，完整通过返回文件清单否则返回 None。"""
    done_p = drive_batch_dir / "_SYNC_DONE.json"
    mf_p = drive_batch_dir / "drive_batch_manifest.json"
    mf_sha_p = drive_batch_dir / "drive_batch_manifest.sha256"
    if not (done_p.is_file() and mf_p.is_file() and mf_sha_p.is_file()):
        return None
    done_obj = json.loads(done_p.read_text(encoding="utf-8"))
    if done_obj.get("status") != "verified":
        return None
    got_mf_sha = sha256_file(mf_p)
    rec_mf_sha = mf_sha_p.read_text(encoding="utf-8").strip().split()[0]
    if got_mf_sha != rec_mf_sha or got_mf_sha != done_obj.get("manifest_sha256"):
        raise RuntimeError(f"Drive 批次清单 SHA256 校验失败：{drive_batch_dir}")
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    files = mf.get("files") or []
    for item in files:
        fp = drive_batch_dir / item["relpath"]
        if fp.is_symlink() or not fp.is_file():
            raise RuntimeError(f"Drive 批次文件缺失或非法：{fp}")
        if fp.stat().st_size != int(item["bytes"]):
            raise RuntimeError(f"Drive 批次文件字节数失配：{fp}")
        if sha256_file(fp) != str(item["sha256"]):
            raise RuntimeError(f"Drive 批次文件 SHA256 失配：{fp}")
    return files


def restore_verified_subdir_from_drive(
    drive_sub: Path,
    local_sub: Path,
) -> dict[str, Any]:
    """断线重连后从已验真的 Drive 批次原子恢复本地子目录（仅在本地缺失或不完整时恢复）。"""
    if not drive_sub.is_dir():
        return {"restored": False, "reason": "drive_missing"}
    files = _verify_drive_batch_integrity(drive_sub)
    if files is None:
        return {"restored": False, "reason": "drive_incomplete"}

    # 检查本地是否已全部一致
    all_local_ok = True
    for item in files:
        lp = local_sub / item["relpath"]
        if lp.is_symlink() or not lp.is_file() or lp.stat().st_size != int(item["bytes"]) or sha256_file(lp) != str(item["sha256"]):
            all_local_ok = False
            break
    if all_local_ok and files:
        return {"restored": False, "reason": "local_already_verified", "file_count": len(files)}

    local_sub.mkdir(parents=True, exist_ok=True)
    restored_n = 0
    for item in files:
        src = drive_sub / item["relpath"]
        dst = local_sub / item["relpath"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.restore_{os.getpid()}.tmp"
        shutil.copy2(src, tmp)
        if sha256_file(tmp) != str(item["sha256"]):
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"从 Drive 恢复后 SHA256 校验失败：{dst}")
        os.replace(tmp, dst)
        restored_n += 1
    return {"restored": True, "file_count": restored_n, "source": str(drive_sub)}


def restore_exp05_from_drive_if_needed(
    local_root: Path,
    drive_root: Path | None,
    *,
    arms: list[str] | tuple[str, ...],
    seeds: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    """当 --resume 且提供 --drive-root 时，按阶段、IID 整批与连续轨迹边界逐项验真拉回本地。"""
    if drive_root is None or not Path(drive_root).is_dir():
        return {"drive_root": str(drive_root) if drive_root else None, "restored_units": []}
    dr = Path(drive_root)
    restored: list[dict[str, Any]] = []
    fixed_subs = (
        "manifests",
        "detreg/temp_calib",
        "detreg/formal",
        "detreg/d0_holdout_diag",
    )
    for rel in fixed_subs:
        res = restore_verified_subdir_from_drive(dr / rel, local_root / rel)
        if res.get("restored"):
            restored.append({"subdir": rel, **res})
    for arm in arms:
        for s in seeds:
            base_rel = f"eval/{arm}/seed_{int(s)}"
            # 优先尝试恢复整臂完成目录，否则分别恢复已完成的 IID 批次和连续轨迹目录
            r_all = restore_verified_subdir_from_drive(dr / base_rel, local_root / base_rel)
            if r_all.get("restored"):
                restored.append({"subdir": base_rel, **r_all})
            else:
                for sub_rel in (f"{base_rel}/iid_confirm_320", f"{base_rel}/continual_dynamic/tracks"):
                    r_sub = restore_verified_subdir_from_drive(dr / sub_rel, local_root / sub_rel)
                    if r_sub.get("restored"):
                        restored.append({"subdir": sub_rel, **r_sub})
    return {"drive_root": str(dr), "restored_units": restored}


def build_exp05_config(
    *,
    seeds: list[int] | tuple[int, ...] = EXP05_SEEDS,
    arms: list[str] | tuple[str, ...] = EXP05_ARMS,
    detreg_epochs: int = 60,
    detreg_batch_size: int = 256,
    smoke: bool = False,
) -> dict[str, Any]:
    return {
        "experiment_id": "exp05_capflow_caproute_ablation",
        "schema_version": 1,
        "design_doc": "experiments/CapFlowCapRouteAblation.md",
        "physics_version": ENV_PHYSICS_VERSION,
        "safestep_enabled": False,
        "smoke": bool(smoke),
        "seeds": [int(s) for s in seeds],
        "arms": [str(a) for a in arms],
        "arm_specs": copy.deepcopy(EXP05_ARM_SPECS),
        "prespecified_pairs": [
            {"id": pid, "first": a, "second": b} for pid, a, b in EXP05_PRESPECIFIED_PAIRS
        ],
        "detreg_arch": copy.deepcopy(DETREG_ARCH),
        "detreg_train_hparams": {
            **copy.deepcopy(DETREG_TRAIN_HPARAMS),
            "epochs": int(detreg_epochs),
            "batch_size": int(detreg_batch_size),
        },
        "expected_param_counts": {
            "f0_cfm": EXPECTED_F0_NUM_PARAMS,
            "detreg": EXPECTED_DETREG_NUM_PARAMS,
        },
        "eval_protocol": {
            "capflow_sampling_seed": 0,
            "keep_online_state": False,
            "replan_mode": "closed_loop",
            "enable_online_calibration": False,
            "enable_midleg_replan": False,
            "enable_nearfield_stress": False,
            "record_regret": False,
            "record_candidate_diagnostics": True,
            "cfm_samples_immediate": 8,
            "cfm_samples_future": 6,
            "cfm_steps": 4,
            "cvar_alpha": 0.25,
            "kappa": 0.75,
            "coll_threshold": 0.25,
            "damage_margin": 0.10,
            "infeasible_penalty": 25.0,
            "geom_soft_weight": 0.75,
        },
    }


def _create_smoke_eval_suite(
    smoke_scene_dir: Path,
    val_dynamic_8_path: Path,
) -> dict[str, Any]:
    """用开发场景 val_dynamic_8（2 个 8 点场景）+ 1 个最大规模 15 点合成场景 + 2 条 2 航次开发轨迹构建隔离冒烟套件。

    若目标场景文件均已由父进程落盘，则直接只读加载并计算绑定哈希，避免多并行子进程重复改写同一冒烟场景文件。
    """
    smoke_scene_dir.mkdir(parents=True, exist_ok=True)
    iid_path = smoke_scene_dir / "smoke_iid.json"
    cont_dir = smoke_scene_dir / "continual"
    track_paths = [cont_dir / f"track_{t_idx:02d}.json" for t_idx in range(2)]
    if iid_path.is_file() and all(tp.is_file() for tp in track_paths):
        iid_obj = json.loads(iid_path.read_text(encoding="utf-8"))
        iid_cases = iid_obj["cases"]
        tracks = []
        cont_keys: list[list[Any]] = []
        cont_track_map: dict[str, str] = {}
        for t_idx, tp in enumerate(track_paths):
            tid = f"track_{t_idx:02d}"
            t_cases = json.loads(tp.read_text(encoding="utf-8"))["cases"]
            for c in t_cases:
                cont_keys.append([c["case_id"], int(c["seed"])])
                cont_track_map[f"{c['case_id']}::{int(c['seed'])}"] = tid
            tracks.append(
                {
                    "track_id": tid,
                    "path": str(tp.resolve()),
                    "sha256": sha256_file(tp),
                    "num_cases": len(t_cases),
                    "expected_keys": [[c["case_id"], int(c["seed"])] for c in t_cases],
                }
            )
        return {
            "phase3b_manifest_path": None,
            "phase3b_manifest_sha256": None,
            "num_scene_files": 1 + len(tracks),
            "iid_confirm_320": {
                "path": str(iid_path.resolve()),
                "sha256": sha256_file(iid_path),
                "num_cases": len(iid_cases),
                "expected_keys": [[c["case_id"], int(c["seed"])] for c in iid_cases],
            },
            "continual_dynamic": {
                "tracks": tracks,
                "total_cases": len(cont_keys),
                "expected_keys": cont_keys,
                "expected_track_by_key": cont_track_map,
            },
        }

    val_obj = json.loads(val_dynamic_8_path.read_text(encoding="utf-8"))
    val_cases = val_obj["cases"]

    # 1) 独立开发冒烟场景：2 个 8 点（取自 val_dynamic_8，截短 max_steps=60 控时）+ 1 个 15 点最大规模场景（验证 225 未来边显存峰值）
    iid_cases = []
    for idx, cat in enumerate(("random_dynamic_8", "ood_dynamic_8")):
        c = copy.deepcopy(val_cases[idx])
        c["case_id"] = f"smoke_dev_{cat}_{idx:02d}"
        c["category"] = cat
        c["env_overrides"] = {"max_steps": 60}
        iid_cases.append(c)

    cfg15 = make_dynamic_patrol_task(num_waypoints=15, max_steps=60)
    env15 = build_env(cfg15, "closed")
    try:
        env15.reset(seed=915001)
        sc15 = env15.get_scene()
        sc15["initial_heading"] = float(env15.robot.theta)
    finally:
        env15.close()
    iid_cases.append(
        {
            "case_id": "smoke_dev_scale_dynamic_15_00",
            "seed": 915001,
            "category": "scale_dynamic_15",
            "scene": sc15,
            "env_overrides": {"num_waypoints": 15, "max_steps": 60},
        }
    )

    iid_path = smoke_scene_dir / "smoke_iid.json"
    atomic_write_json(
        iid_path,
        {
            "task": "closed",
            "env": copy.deepcopy(val_obj["env"]),
            "seeds": [int(c["seed"]) for c in iid_cases],
            "cases": iid_cases,
        },
    )

    # 2) 开发连续部署冒烟：2 条轨迹 × 2 航次（取自 val_dynamic_8 后段场景）
    cont_dir = smoke_scene_dir / "continual"
    cont_dir.mkdir(parents=True, exist_ok=True)
    tracks = []
    cont_keys: list[list[Any]] = []
    cont_track_map: dict[str, str] = {}
    for t_idx in range(2):
        tid = f"track_{t_idx:02d}"
        t_cases = []
        for v_idx in range(2):
            src_c = copy.deepcopy(val_cases[4 + t_idx * 2 + v_idx])
            cid = f"smoke_{tid}_v{v_idx}"
            src_c["case_id"] = cid
            src_c["category"] = "continual_dynamic"
            src_c["env_overrides"] = {"max_steps": 60}
            t_cases.append(src_c)
            cont_keys.append([cid, int(src_c["seed"])])
            cont_track_map[f"{cid}::{int(src_c['seed'])}"] = tid
        tp = cont_dir / f"{tid}.json"
        atomic_write_json(
            tp,
            {
                "task": "closed",
                "env": copy.deepcopy(val_obj["env"]),
                "seeds": [int(c["seed"]) for c in t_cases],
                "cases": t_cases,
            },
        )
        tracks.append(
            {
                "track_id": tid,
                "path": str(tp.resolve()),
                "sha256": sha256_file(tp),
                "num_cases": len(t_cases),
                "expected_keys": [[c["case_id"], int(c["seed"])] for c in t_cases],
            }
        )

    return {
        "phase3b_manifest_path": None,
        "phase3b_manifest_sha256": None,
        "num_scene_files": 1 + len(tracks),
        "iid_confirm_320": {
            "path": str(iid_path.resolve()),
            "sha256": sha256_file(iid_path),
            "num_cases": len(iid_cases),
            "expected_keys": [[c["case_id"], int(c["seed"])] for c in iid_cases],
        },
        "continual_dynamic": {
            "tracks": tracks,
            "total_cases": len(cont_keys),
            "expected_keys": cont_keys,
            "expected_track_by_key": cont_track_map,
        },
    }


def _validate_drive_root_mount_and_overwrite(
    drive_root: Path | None,
    *,
    require_drive: bool,
    allow_existing: bool,
    label: str,
) -> None:
    """校验 Drive 挂载真实可用（正式模式强锁 /content/drive/MyDrive 内子目录，严禁误传 /tmp 或造假 Drive），无 --resume 拒绝覆写已有同名 run。"""
    if drive_root is None:
        if require_drive:
            raise ValueError(f"[{label}] 正式阶段必须显式指定 --drive-root")
        return
    dr = Path(os.path.abspath(str(drive_root)))
    mount_root = Path(os.path.abspath(str(COLAB_DRIVE_MOUNT_ROOT)))
    mydrive = Path(os.path.abspath(str(COLAB_MYDRIVE_ROOT)))

    if dr.is_symlink():
        raise RuntimeError(f"[{label}] --drive-root 不得为符号链接：{dr}")

    # 判断路径是否位于 /content/drive 之下（含正式模式强制要求位于 /content/drive/MyDrive 之下）
    try:
        dr.relative_to(mount_root)
        under_mount_root = True
    except ValueError:
        under_mount_root = False

    if require_drive:
        if not os.path.ismount(str(mount_root)) or mydrive.is_symlink() or not mydrive.is_dir():
            raise RuntimeError(
                f"[{label}] 正式阶段要求真实挂载的 Google Drive（{mount_root} 必须为挂载点且 {mydrive} 存在）"
            )
        try:
            rel_in_mydrive = dr.relative_to(mydrive)
        except ValueError as exc:
            raise RuntimeError(
                f"[{label}] 正式阶段 --drive-root 必须位于已挂载的 {mydrive} 子目录内，禁止传本地路径：{dr}"
            ) from exc
        if len(rel_in_mydrive.parts) == 0:
            raise RuntimeError(f"[{label}] 正式阶段 --drive-root 不能直接使用 {mydrive} 根目录，必须指定独立 run 子目录")
        # 逐级检查 MyDrive 至目标目录之间不存在符号链接逃逸
        cur = mydrive
        for part in rel_in_mydrive.parts:
            cur = cur / part
            if cur.is_symlink():
                raise RuntimeError(f"[{label}] --drive-root 路径包含符号链接，拒绝写入：{cur}")
    elif under_mount_root:
        if not os.path.ismount(str(mount_root)) or mydrive.is_symlink() or not mydrive.is_dir():
            raise RuntimeError(
                f"[{label}] 拒绝写入未挂载的 Drive 路径：{dr}（{mount_root} 非真实挂载点或 {mydrive} 不存在）"
            )

    if not dr.parent.is_dir():
        raise FileNotFoundError(
            f"[{label}] --drive-root 上级目录不存在，拒绝自动创建假挂载路径：{dr.parent}"
        )
    if require_drive:
        try:
            dr.parent.resolve().relative_to(mydrive.resolve())
        except ValueError as exc:
            raise RuntimeError(
                f"[{label}] --drive-root 解析后的上级目录逃逸 {mydrive}：{dr.parent.resolve()}"
            ) from exc
    if (not allow_existing) and dr.exists():
        existing_entries = [p.name for p in dr.iterdir() if p.name != ".exp05_preflight_probe.json"]
        if existing_entries:
            raise FileExistsError(
                f"[{label}] Drive 同名 run 目录已存在且非空（示例 {existing_entries[:5]}），"
                f"未传 --resume 拒绝覆盖：{dr}"
            )


def _enforce_formal_cli_contracts(
    *,
    mode: str,
    smoke: bool,
    resume: bool,
    seeds: list[int],
    arms: list[str],
    detreg_epochs: int,
    detreg_batch_size: int,
    input_manifest: Path | None,
    expected_input_manifest_sha: str | None,
    expected_git_sha: str | None,
    drive_root: Path | None,
    verified_smoke_dir: Path | None,
    eval_workers: int = 1,
) -> None:
    """正式阶段强制契约兜底：固定参数、必传清单/SHA/Drive、挂载核验、并发上限与前置冒烟门禁。"""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds 必须非空且不可重复：{seeds}")
    if not arms or len(set(arms)) != len(arms):
        raise ValueError(f"arms 必须非空且不可重复：{arms}")
    if not (1 <= int(eval_workers) <= MAX_EVAL_WORKERS):
        raise ValueError(f"--eval-workers 必须在 1..{MAX_EVAL_WORKERS} 范围内，实得 {eval_workers}")
    if smoke:
        return

    if mode in ("preflight", "train_detreg_temp", "train_detreg_formal", "d0_holdout_diag", "train_detreg", "eval_unit", "eval", "all"):
        if not expected_git_sha or len(str(expected_git_sha).strip()) != 40:
            raise ValueError(f"正式阶段 [{mode}] 必须指定完整 40 位 --expected-git-sha")
        if input_manifest is None or not expected_input_manifest_sha or len(str(expected_input_manifest_sha).strip()) != 64:
            raise ValueError(f"正式阶段 [{mode}] 必须同时指定 --input-manifest 与 64 位 --expected-input-manifest-sha")
        allow_existing_drive = bool(
            resume or mode in ("preflight", "train_detreg_temp", "train_detreg_formal", "d0_holdout_diag", "eval_unit")
        )
        _validate_drive_root_mount_and_overwrite(
            drive_root,
            require_drive=True,
            allow_existing=allow_existing_drive,
            label=mode,
        )

    if mode == "aggregate" and drive_root is not None:
        _validate_drive_root_mount_and_overwrite(
            drive_root,
            require_drive=True,
            allow_existing=True,
            label="aggregate",
        )

    if mode in ("train_detreg_temp", "train_detreg_formal", "train_detreg", "all"):
        if int(detreg_epochs) != int(DETREG_TRAIN_HPARAMS["epochs"]) or int(detreg_batch_size) != int(DETREG_TRAIN_HPARAMS["batch_size"]):
            raise ValueError(
                f"正式阶段 [{mode}] 固定为 detreg_epochs=60, detreg_batch_size=256，禁止修改："
                f"got epochs={detreg_epochs}, batch_size={detreg_batch_size}"
            )

    if mode in ("train_detreg", "eval", "all", "aggregate"):
        if list(seeds) != list(EXP05_SEEDS):
            raise ValueError(f"正式阶段 [{mode}] 固定要求全部 3 个种子 {list(EXP05_SEEDS)}，实得 {seeds}")
        if list(arms) != list(EXP05_ARMS):
            raise ValueError(f"正式阶段 [{mode}] 固定要求全部 6 组 {list(EXP05_ARMS)}，实得 {arms}")

    if mode in ("train_detreg_temp", "train_detreg_formal", "d0_holdout_diag", "train_detreg", "eval_unit", "eval", "all"):
        if verified_smoke_dir is None:
            raise ValueError(
                f"正式阶段 [{mode}] 必须先在同平台完成隔离开发冒烟并传入 --verified-smoke-dir"
            )


def _verify_prerequisite_smoke(
    smoke_dir: Path,
    *,
    expected_code_sha: dict[str, str],
    expected_git_head: str | None,
    expected_input_manifest_sha: str | None,
    platform_fp: dict[str, Any],
    requested_eval_workers: int = 1,
) -> dict[str, Any]:
    """核验同平台、同代码提交、同输入清单与不低于正式并发度的开发/15点峰值冒烟已通过。"""
    sd = Path(smoke_dir)
    sv_p = sd / "smoke_verified.json"
    sv_sha_p = sd / "smoke_verified.sha256"
    _verify_sidecar_sha256(sv_p, sv_sha_p, label="prerequisite_smoke")
    sv = json.loads(sv_p.read_text(encoding="utf-8"))
    if sv.get("status") != "passed" or sv.get("smoke") is not True or sv.get("max_scale_15_verified") is not True:
        raise RuntimeError(f"前置开发冒烟未通过或缺少 15 点峰值核验：{sv_p}")
    if sv.get("code_sha256_digest") != _canonical_json_sha256(expected_code_sha):
        raise RuntimeError("前置开发冒烟代码哈希与当前审定代码不一致，请先重跑冒烟")
    if expected_git_head and sv.get("git_head") != expected_git_head:
        raise RuntimeError(f"前置开发冒烟 Git HEAD 失配：{sv.get('git_head')} != {expected_git_head}")
    if expected_input_manifest_sha and sv.get("input_manifest_sha256") != expected_input_manifest_sha:
        raise RuntimeError("前置开发冒烟输入清单哈希与当前输入包不一致")
    verified_workers = int(sv.get("verified_eval_workers", 1))
    if int(requested_eval_workers) > verified_workers:
        raise RuntimeError(
            f"正式评估并发数 --eval-workers={requested_eval_workers} 超过前置冒烟实测验证上限 "
            f"verified_eval_workers={verified_workers}；请先以 >= {requested_eval_workers} 重跑隔离冒烟"
        )
    assert_platform_compatible(sv["platform_fingerprint"], platform_fp, label="prerequisite_smoke_platform")
    return sv


def _load_and_verify_existing_manifest(
    *,
    out_root: Path,
    expected_smoke: bool,
    expected_run_id: str | None,
    expected_code_sha: dict[str, str],
    expected_git_info: dict[str, Any],
    inputs_info: dict[str, Any],
    expected_data_sha: dict[str, Any] | None,
    platform_fp: dict[str, Any] | None,
    label: str,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """统一核验运行清单与配置 sidecar、run_id、smoke、代码/提交、输入与平台指纹。"""
    mf_dir = out_root / "manifests"
    mf_p = mf_dir / "exp05_manifest.json"
    mf_sha_p = mf_dir / "exp05_manifest.sha256"
    cfg_p = mf_dir / "exp05_config.json"
    cfg_sha_p = mf_dir / "exp05_config.sha256"

    mf_sha = _verify_sidecar_sha256(mf_p, mf_sha_p, label=f"{label}:manifest")
    _verify_sidecar_sha256(cfg_p, cfg_sha_p, label=f"{label}:config")
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))

    if _canonical_json_sha256(cfg) != mf.get("config_sha256"):
        raise RuntimeError(f"[{label}] exp05_config.json 规范化哈希与 exp05_manifest.json 不一致")
    if bool(mf.get("smoke")) != bool(expected_smoke) or bool(cfg.get("smoke")) != bool(expected_smoke):
        raise RuntimeError(
            f"[{label}] smoke 标志失配（禁止正式清单与开发冒烟混用）："
            f"manifest={mf.get('smoke')}, config={cfg.get('smoke')}, current={expected_smoke}"
        )
    if expected_run_id is not None and mf.get("run_id") != str(expected_run_id):
        raise RuntimeError(f"[{label}] run_id 失配：{mf.get('run_id')!r} != {expected_run_id!r}")
    if mf.get("code_sha256") != expected_code_sha:
        raise RuntimeError(f"[{label}] 当前源码 code_sha256 与运行清单不一致")
    if expected_git_info.get("git_present") and (mf.get("git") or {}).get("head") != expected_git_info.get("head"):
        raise RuntimeError(
            f"[{label}] Git HEAD 与运行清单不一致：{(mf.get('git') or {}).get('head')} != {expected_git_info.get('head')}"
        )
    if (mf.get("input_bundle") or {}).get("input_manifest_sha256") != inputs_info.get("input_manifest_sha256"):
        raise RuntimeError(f"[{label}] 输入清单 SHA256 与运行清单不一致")
    cur_proto = {
        k: {"relpath": v["relpath"], "sha256": v["sha256"], "bytes": v["bytes"]}
        for k, v in inputs_info["protocol_files"].items()
    }
    if mf.get("protocol_files") != cur_proto:
        raise RuntimeError(f"[{label}] protocol_files 与运行清单不一致")
    for s, sa in inputs_info["seed_assets"].items():
        cur_sa = {ak: {"relpath": av["relpath"], "sha256": av["sha256"], "bytes": av["bytes"]} for ak, av in sa.items() if ak != "seed"}
        if (mf.get("seed_assets") or {}).get(str(s)) != cur_sa:
            raise RuntimeError(f"[{label}] seed={s} 权重/残差输入与运行清单不一致")
    if expected_data_sha is not None and mf.get("data_sha256") != expected_data_sha:
        raise RuntimeError(f"[{label}] data_sha256（场景/D0 绑定）与运行清单不一致")
    if platform_fp is not None:
        assert_platform_compatible(mf["platform_fingerprint"], platform_fp, label=f"{label}:platform")
    return mf, mf_sha, cfg


def _init_or_verify_run_manifest(
    *,
    out_root: Path,
    drive_root: Path | None,
    run_id: str,
    config: dict[str, Any],
    inputs_info: dict[str, Any],
    scene_bindings: dict[str, Any],
    code_sha: dict[str, str],
    git_info: dict[str, Any],
    platform_fp: dict[str, Any],
    resume: bool,
    smoke: bool,
) -> tuple[dict[str, Any], str, str]:
    mf_dir = out_root / "manifests"
    mf_dir.mkdir(parents=True, exist_ok=True)
    cfg_p = mf_dir / "exp05_config.json"
    cfg_sha_p = mf_dir / "exp05_config.sha256"
    mf_p = mf_dir / "exp05_manifest.json"
    mf_sha_p = mf_dir / "exp05_manifest.sha256"

    cfg_sha = _canonical_json_sha256(config)
    data_sha = {
        "d0_npz": inputs_info["protocol_files"]["d0_npz"]["sha256"],
        "d0_splits": inputs_info["protocol_files"]["d0_splits"]["sha256"],
        "phase3b_manifest": scene_bindings.get("phase3b_manifest_sha256"),
        "iid_confirm_320": scene_bindings["iid_confirm_320"]["sha256"],
        "continual_tracks": {t["track_id"]: t["sha256"] for t in scene_bindings["continual_dynamic"]["tracks"]},
    }
    manifest = {
        "experiment_id": "exp05_capflow_caproute_ablation",
        "schema_version": 1,
        "run_id": str(run_id),
        "smoke": bool(smoke),
        "safestep_enabled": False,
        "physics_version": ENV_PHYSICS_VERSION,
        "config_sha256": cfg_sha,
        "git": git_info,
        "code_sha256": code_sha,
        "platform_fingerprint": platform_fp,
        "platform_signature": static_platform_signature(platform_fp),
        "input_bundle": {
            "input_id": inputs_info.get("input_id"),
            "input_manifest_sha256": inputs_info.get("input_manifest_sha256"),
            "bundle_summary": inputs_info.get("bundle_summary"),
        },
        "protocol_files": {
            k: {"relpath": v["relpath"], "sha256": v["sha256"], "bytes": v["bytes"]}
            for k, v in inputs_info["protocol_files"].items()
        },
        "seed_assets": {
            str(s): {
                ak: {"relpath": av["relpath"], "sha256": av["sha256"], "bytes": av["bytes"]}
                for ak, av in sa.items()
                if ak != "seed"
            }
            for s, sa in inputs_info["seed_assets"].items()
        },
        "data_sha256": data_sha,
    }

    if mf_p.is_file():
        if not resume:
            raise FileExistsError(f"目标输出目录已存在清单，未传 --resume 拒绝覆写：{mf_p}")
        old_mf, got_sha, old_cfg = _load_and_verify_existing_manifest(
            out_root=out_root,
            expected_smoke=smoke,
            expected_run_id=None,
            expected_code_sha=code_sha,
            expected_git_info=git_info,
            inputs_info=inputs_info,
            expected_data_sha=data_sha,
            platform_fp=platform_fp,
            label="manifest_resume",
        )
        if old_mf.get("config_sha256") != cfg_sha:
            raise RuntimeError(f"--resume 拒绝执行：exp05_config.json 配置已变更 ({old_mf.get('config_sha256')} != {cfg_sha})")
        if drive_root is not None:
            ensure_drive_batch_synced(
                mf_dir,
                Path(drive_root) / "manifests",
                batch_meta={"stage": "manifests", "run_id": old_mf.get("run_id", run_id), "manifest_sha256": got_sha},
                exclude_dirs=_DRIVE_SYNC_EXCLUDE,
            )
        return old_mf, got_sha, cfg_sha

    atomic_write_json(cfg_p, config)
    cfg_file_sha = sha256_file(cfg_p)
    atomic_write_text(cfg_sha_p, f"{cfg_file_sha}  {cfg_p.name}\n")
    atomic_write_json(mf_p, manifest)
    mf_sha = sha256_file(mf_p)
    atomic_write_text(mf_sha_p, f"{mf_sha}  {mf_p.name}\n")

    if drive_root is not None:
        sync_batch_to_drive_atomic(
            mf_dir,
            Path(drive_root) / "manifests",
            batch_meta={"stage": "manifests", "run_id": run_id, "manifest_sha256": mf_sha},
            exclude_dirs=_DRIVE_SYNC_EXCLUDE,
        )
    return manifest, mf_sha, cfg_sha


def _record_pause_or_oom(
    out_root: Path,
    drive_root: Path | None,
    *,
    stage: str,
    exc: BaseException,
    resource_summary: dict[str, Any] | None = None,
) -> Path:
    err_dir = out_root / "status"
    err_dir.mkdir(parents=True, exist_ok=True)
    kind = "insufficient_resource_pause" if isinstance(exc, InsufficientResourceError) else (
        "oom_error" if isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError)) else "runtime_error"
    )
    payload = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "kind": kind,
        "error_type": type(exc).__name__,
        "message": str(exc),
        "resource_summary": resource_summary,
        "note": "已完成阶段/批次/完整轨迹均已保留；请核查余量后按 --resume 恢复，严禁自动降配或无限重试。",
    }
    p = err_dir / f"pause_or_error_{stage}.json"
    atomic_write_json(p, payload)
    if drive_root is not None:
        try:
            # 按唯一文件名原子单文件同步至 Drive status 目录，避免并行子进程同时出错时竞争批次清单
            dr_status = Path(drive_root) / "status"
            dr_status.mkdir(parents=True, exist_ok=True)
            dst = dr_status / p.name
            tmp = dr_status / f".{p.name}.sync_{os.getpid()}.tmp"
            shutil.copy2(p, tmp)
            os.replace(tmp, dst)
        except Exception:
            pass
    return p


def _run_preflight(
    *,
    input_root: Path,
    input_manifest: Path | None,
    expected_input_manifest_sha: str | None,
    out_root: Path,
    drive_root: Path | None,
    seeds: list[int],
    device: str,
    smoke: bool,
    expected_git_sha: str | None,
    min_ram_mib: float,
    min_vram_mib: float,
    min_disk_mib: float,
) -> dict[str, Any]:
    """第 7 节预检：验证 GPU/T4 门禁、Drive 读写回读、33 份只读输入包、11 场景、3 种子双向权重与余量。"""
    dev, platform_fp = enforce_formal_t4_gate(device, smoke=smoke, stage_name="preflight")
    git_info = collect_git_info(require_clean_formal=(not smoke), expected_sha=expected_git_sha)
    code_sha = collect_code_sha256()

    out_root.mkdir(parents=True, exist_ok=True)
    drive_check: dict[str, Any] = {"configured": drive_root is not None, "readback_verified": False}
    if drive_root is not None:
        _validate_drive_root_mount_and_overwrite(
            drive_root,
            require_drive=(not smoke),
            allow_existing=True,
            label="preflight",
        )
        dr = Path(drive_root)
        dr.mkdir(parents=True, exist_ok=True)
        probe_p = dr / ".exp05_preflight_probe.json"
        probe_token = f"exp05_probe_{os.getpid()}_{time.time_ns()}"
        t_io0 = time.perf_counter()
        atomic_write_json(probe_p, {"token": probe_token})
        got = json.loads(probe_p.read_text(encoding="utf-8"))
        if got.get("token") != probe_token:
            raise RuntimeError(f"Drive 挂载目录回读校验失败：{probe_p}")
        probe_p.unlink(missing_ok=True)
        drive_check = {
            "configured": True,
            "drive_root": str(dr.resolve()),
            "readback_verified": True,
            "roundtrip_ms": round((time.perf_counter() - t_io0) * 1000.0, 2),
        }

    watch_paths = [out_root] + ([Path(drive_root)] if drive_root is not None else [])
    guard = ResourceGuard(
        device=dev,
        watch_paths=watch_paths,
        min_ram_avail_mib=min_ram_mib,
        min_vram_free_mib=min_vram_mib,
        min_disk_free_mib=min_disk_mib,
    )
    guard.record("preflight_start", enforce=True)

    mapper = build_input_mapper(
        input_root,
        input_manifest,
        expected_input_manifest_sha=expected_input_manifest_sha,
    )
    inputs_info = verify_exp05_inputs(mapper, seeds=seeds)
    guard.record("preflight_after_inputs", enforce=True)

    report = {
        "stage": "preflight",
        "smoke": bool(smoke),
        "utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info,
        "code_sha256_digest": _canonical_json_sha256(code_sha),
        "platform_fingerprint": platform_fp,
        "platform_signature": static_platform_signature(platform_fp),
        "drive_check": drive_check,
        "verified_input_bundle": inputs_info.get("bundle_summary"),
        "verified_protocol_files": {k: v["sha256"] for k, v in inputs_info["protocol_files"].items()},
        "verified_scene_files": inputs_info["scene_bindings"]["num_scene_files"],
        "verified_seeds": [int(s) for s in seeds],
        "resource_summary": guard.summary(),
    }
    pf_dir = out_root / "preflight"
    pf_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(pf_dir / "preflight_report.json", report)
    if drive_root is not None:
        sync_batch_to_drive_atomic(
            pf_dir,
            Path(drive_root) / "preflight",
            batch_meta={"stage": "preflight"},
            exclude_dirs=_DRIVE_SYNC_EXCLUDE,
        )
    print(f"[Preflight] Verified OK | gpu={platform_fp['gpu_name']} | seeds={seeds}", flush=True)
    return report


def _run_eval_unit(
    *,
    arm: str,
    seed: int,
    input_root: Path,
    input_manifest: Path | None,
    expected_input_manifest_sha: str | None,
    out_root: Path,
    drive_root: Path | None,
    run_id: str,
    device: str,
    smoke: bool,
    resume: bool,
    expected_git_sha: str | None,
    detreg_epochs: int,
    detreg_batch_size: int,
    min_ram_mib: float,
    min_vram_mib: float,
    min_disk_mib: float,
) -> dict[str, Any]:
    """在独立进程内执行单个 (arm, seed) 的全部航次评估，带强指纹绑定、OOM 保护与 Drive 原子同步。"""
    dev, platform_fp = enforce_formal_t4_gate(device, smoke=smoke, stage_name=f"eval_unit:{arm}:s{seed}")
    git_info = collect_git_info(require_clean_formal=(not smoke), expected_sha=expected_git_sha)
    code_sha = collect_code_sha256()

    if resume and drive_root is not None:
        restore_exp05_from_drive_if_needed(out_root, drive_root, arms=[arm], seeds=[seed])

    mapper = build_input_mapper(input_root, input_manifest, expected_input_manifest_sha=expected_input_manifest_sha)
    inputs_info = verify_exp05_inputs(mapper, seeds=[seed])
    scene_bindings = (
        _create_smoke_eval_suite(out_root / "_smoke_scenes", Path(inputs_info["protocol_files"]["val_dynamic_8"]["path"]))
        if smoke
        else inputs_info["scene_bindings"]
    )
    expected_data_sha = {
        "d0_npz": inputs_info["protocol_files"]["d0_npz"]["sha256"],
        "d0_splits": inputs_info["protocol_files"]["d0_splits"]["sha256"],
        "phase3b_manifest": scene_bindings.get("phase3b_manifest_sha256"),
        "iid_confirm_320": scene_bindings["iid_confirm_320"]["sha256"],
        "continual_tracks": {t["track_id"]: t["sha256"] for t in scene_bindings["continual_dynamic"]["tracks"]},
    }
    manifest, manifest_sha, _ = _load_and_verify_existing_manifest(
        out_root=out_root,
        expected_smoke=smoke,
        expected_run_id=run_id,
        expected_code_sha=code_sha,
        expected_git_info=git_info,
        inputs_info=inputs_info,
        expected_data_sha=expected_data_sha,
        platform_fp=platform_fp,
        label=f"eval_unit[{arm},s={seed}]",
    )

    detreg_ckpt_p: Path | None = None
    if EXP05_ARM_SPECS[arm]["model_type"] == "coevo_detreg":
        formal_done_p = out_root / "detreg" / "formal" / "detreg_formal_done.json"
        _verify_sidecar_sha256(formal_done_p, formal_done_p.with_suffix(".sha256"), label="eval_unit_detreg_done")
        fd_obj = json.loads(formal_done_p.read_text(encoding="utf-8"))
        if (
            fd_obj.get("manifest_sha256") != manifest_sha
            or fd_obj.get("code_sha256") != code_sha
            or bool(fd_obj.get("smoke")) != bool(smoke)
        ):
            raise RuntimeError("detreg_formal_done.json manifest/code/smoke 与当前批次不一致")
        assert_platform_compatible(fd_obj["platform_fingerprint"], platform_fp, label="detreg_vs_eval_platform")
        detreg_ckpt_p = out_root / "detreg" / "formal" / str(fd_obj["detreg_ckpt_name"])
        got_det_sha = _verify_sidecar_sha256(detreg_ckpt_p, out_root / "detreg" / "formal" / "coevo_detreg.sha256", label="eval_unit_detreg_ckpt")
        if got_det_sha != fd_obj["detreg_ckpt_sha256"]:
            raise RuntimeError(f"DetReg 权重 SHA256 校验失败：{detreg_ckpt_p}")

    f0_p = Path(inputs_info["protocol_files"]["f0_ckpt"]["path"])
    ctrl_p = Path(inputs_info["seed_assets"][int(seed)]["latest_ckpt"]["path"])
    v09_p = Path(inputs_info["seed_assets"][int(seed)]["v009_ckpt"]["path"])

    dec_cfg, cap_p, eff_res_sha = build_arm_decision_config(
        arm,
        f0_path=f0_p,
        detreg_path=detreg_ckpt_p,
        v009_path=v09_p,
        device=str(dev),
        gpu_sync_timing=(dev.type == "cuda"),
        record_candidate_diagnostics=True,
    )
    extra_binding = build_eval_extra_binding(
        arm=arm,
        seed=int(seed),
        dec_cfg=dec_cfg,
        controller_ckpt_sha256=sha256_file(ctrl_p),
        capability_ckpt_sha256=sha256_file(cap_p),
        effective_residual_sha256=eff_res_sha,
        code_sha256=code_sha,
        data_sha256=manifest["data_sha256"],
        platform_fp=platform_fp,
    )

    eval_dir = out_root / "eval" / arm / f"seed_{int(seed)}"
    drive_eval_dir = (Path(drive_root) / "eval" / arm / f"seed_{int(seed)}") if drive_root is not None else None
    watch_paths = [out_root] + ([Path(drive_root)] if drive_root is not None else [])
    guard = ResourceGuard(
        device=dev,
        watch_paths=watch_paths,
        min_ram_avail_mib=min_ram_mib,
        min_vram_free_mib=min_vram_mib,
        min_disk_free_mib=min_disk_mib,
    )

    active_marker_dir = out_root / ".active_eval_compute"
    active_marker_path = active_marker_dir / f"{arm}__s{int(seed)}__{os.getpid()}.json"
    compute_intervals: list[list[float]] = []
    enter_stack: list[float] = []

    def _on_compute_lifecycle(evt: str) -> None:
        if evt == "compute_enter":
            t_now = time.time()
            enter_stack.append(t_now)
            active_marker_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                active_marker_path,
                {
                    "arm": arm,
                    "seed": int(seed),
                    "pid": int(os.getpid()),
                    "entered_epoch": t_now,
                },
            )
        elif evt == "compute_exit":
            t_end = time.time()
            try:
                active_marker_path.unlink(missing_ok=True)
            except OSError:
                pass
            if enter_stack:
                t_start = enter_stack.pop()
                if t_end > t_start:
                    compute_intervals.append([float(t_start), float(t_end)])

    try:
        recs, meta = evaluate_arm_seed(
            arm_name=arm,
            seed=int(seed),
            controller_ckpt=ctrl_p,
            capability_ckpt=cap_p,
            scene_bindings=scene_bindings,
            eval_dir=eval_dir,
            manifest_sha=manifest_sha,
            device=str(dev),
            resume=resume,
            decision_config_override=dec_cfg,
            drive_eval_sync_dir=drive_eval_dir,
            extra_binding=extra_binding,
            resource_check_callback=lambda st: guard.record(st, enforce=True),
            inference_mode=True,
            runtime_fingerprint_override=platform_fp,
            compute_lifecycle_callback=_on_compute_lifecycle,
        )
        del recs
        clear_model_cache()
        release_memory(dev)

        did_compute = len(compute_intervals) > 0
        res_path = eval_dir / "resource_summary.json"
        if (not did_compute) and res_path.is_file():
            # 纯缓存命中恢复：严禁覆写原真实评估资源证据与计算区间，仅确保已同步至 Drive
            res_summary = json.loads(res_path.read_text(encoding="utf-8"))
            if drive_eval_dir is not None:
                ensure_drive_batch_synced(
                    eval_dir,
                    drive_eval_dir,
                    batch_meta={"arm": arm, "seed": int(seed), "status": "complete_with_resources"},
                    exclude_dirs=_DRIVE_SYNC_EXCLUDE,
                )
        else:
            guard.record(f"{arm}_s{seed}_released", enforce=False)
            res_summary = guard.summary()
            prev_intervals: list[list[float]] = []
            if res_path.is_file():
                try:
                    prev_rs = json.loads(res_path.read_text(encoding="utf-8"))
                    prev_intervals = list(prev_rs.get("compute_intervals") or [])
                    for max_k in ("peak_rss_mib", "peak_cuda_allocated_mib", "peak_cuda_reserved_mib", "cuda_total_mib"):
                        if prev_rs.get(max_k) is not None:
                            cur_v = res_summary.get(max_k)
                            res_summary[max_k] = float(prev_rs[max_k]) if cur_v is None else max(float(cur_v), float(prev_rs[max_k]))
                    for min_k in ("min_host_mem_available_mib", "min_cgroup_mem_available_mib", "min_effective_mem_available_mib", "min_cuda_free_mib"):
                        if prev_rs.get(min_k) is not None:
                            cur_v = res_summary.get(min_k)
                            res_summary[min_k] = float(prev_rs[min_k]) if cur_v is None else min(float(cur_v), float(prev_rs[min_k]))
                except Exception:
                    prev_intervals = []
            merged_intervals = prev_intervals + compute_intervals
            res_summary["did_compute"] = bool(did_compute or bool(prev_intervals))
            res_summary["compute_intervals"] = merged_intervals
            res_summary["compute_wall_seconds"] = round(
                sum(float(b) - float(a) for a, b in merged_intervals if float(b) > float(a)),
                4,
            )
            atomic_write_json(res_path, res_summary)
            if drive_eval_dir is not None:
                sync_batch_to_drive_atomic(
                    eval_dir,
                    drive_eval_dir,
                    batch_meta={"arm": arm, "seed": int(seed), "status": "complete_with_resources"},
                    exclude_dirs=_DRIVE_SYNC_EXCLUDE,
                )
        return {
            "arm": arm,
            "seed": int(seed),
            "did_compute": did_compute,
            "wall_seconds": meta.get("wall_seconds"),
            "extra_binding": extra_binding,
            "resource_summary": res_summary,
        }
    except (InsufficientResourceError, torch.cuda.OutOfMemoryError, MemoryError) as exc:
        clear_model_cache()
        release_memory(dev)
        _record_pause_or_oom(
            out_root,
            drive_root,
            stage=f"eval_unit_{arm}_s{seed}",
            exc=exc,
            resource_summary=guard.summary(),
        )
        raise
    finally:
        try:
            active_marker_path.unlink(missing_ok=True)
        except OSError:
            pass


def _spawn_child_stage(
    args_list: list[str],
    *,
    lock: RunDirectoryLock,
) -> None:
    """以独立子进程顺序执行子阶段，子进程继承真实内核锁描述符并在退出时由 OS 彻底回收显存与宿主内存。"""
    env = os.environ.copy()
    env.update(lock.child_env_overrides())
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
    env["PYTHONUNBUFFERED"] = "1"
    pass_fds = lock.child_pass_fds()
    cmd = [sys.executable, "-m", "experiments.coevo_benchmark.run_exp05_capflow_caproute", *args_list]
    res = subprocess.run(cmd, cwd=str(project_path(".").resolve()), env=env, pass_fds=pass_fds)
    if res.returncode != 0:
        raise RuntimeError(f"独立子进程执行失败（returncode={res.returncode}）：{' '.join(args_list)}")


def _compute_max_interval_overlap(intervals: list[tuple[float, float]]) -> int:
    """精确扫描线计算真实模型评估区间 `[t_start, t_end]` 的最大同时活跃并发数（端点相接不计重叠）。"""
    events: list[tuple[float, int]] = []
    for s, e in intervals:
        sf, ef = float(s), float(e)
        if ef > sf:
            events.append((sf, 1))
            events.append((ef, -1))
    if not events:
        return 0
    # 同一时刻结束 (-1) 排在开始 (+1) 之前，确保严格串行相邻区间不误判为并发
    events.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    best = 0
    for _, delta in events:
        cur += delta
        if cur > best:
            best = cur
    return int(best)


def check_parallel_admission_headroom(
    snap: dict[str, Any],
    *,
    active_workers_info: list[dict[str, Any]],
    min_ram_mib: float,
    min_vram_mib: float,
    min_disk_mib: float,
    per_worker_ram_reserve_mib: float = DEFAULT_PER_WORKER_RAM_RESERVE_MIB,
    per_worker_vram_reserve_mib: float = DEFAULT_PER_WORKER_VRAM_RESERVE_MIB,
    vram_warmup_seconds: float = 10.0,
) -> tuple[bool, str, dict[str, float | None]]:
    """并行派发前资源准入核查：扣除已派发但尚未占满内存/显存的在途预留，杜绝短时超发。"""
    is_first = len(active_workers_info) == 0
    pending_ram_mib = 0.0
    pending_vram_mib = 0.0
    if not is_first:
        for w in active_workers_info:
            cur_rss = max(0.0, float(w.get("cur_rss_mib") or 0.0))
            pending_ram_mib += max(0.0, float(per_worker_ram_reserve_mib) - cur_rss)
            if float(w.get("age_seconds") or 0.0) < float(vram_warmup_seconds):
                pending_vram_mib += float(per_worker_vram_reserve_mib)

    eff_ram = snap.get("effective_mem_available_mib")
    projected_ram = (float(eff_ram) - pending_ram_mib) if eff_ram is not None else None
    c_free = snap.get("cuda_free_mib")
    projected_vram = (float(c_free) - pending_vram_mib) if c_free is not None else None

    ram_req = float(min_ram_mib) if is_first else (float(min_ram_mib) + float(per_worker_ram_reserve_mib))
    vram_req = float(min_vram_mib) if is_first else (float(min_vram_mib) + float(per_worker_vram_reserve_mib))
    diag = {
        "effective_mem_available_mib": float(eff_ram) if eff_ram is not None else None,
        "pending_ram_reserve_mib": round(pending_ram_mib, 2),
        "projected_ram_available_mib": round(projected_ram, 2) if projected_ram is not None else None,
        "ram_required_mib": round(ram_req, 2),
        "cuda_free_mib": float(c_free) if c_free is not None else None,
        "pending_vram_reserve_mib": round(pending_vram_mib, 2),
        "projected_vram_free_mib": round(projected_vram, 2) if projected_vram is not None else None,
        "vram_required_mib": round(vram_req, 2),
    }
    if projected_ram is not None and projected_ram < ram_req:
        return (
            False,
            f"projected_ram={projected_ram:.1f} MiB (raw={float(eff_ram):.1f} - pending={pending_ram_mib:.1f}) < {ram_req:.1f} MiB",
            diag,
        )
    if projected_vram is not None and projected_vram < vram_req:
        return (
            False,
            f"projected_vram={projected_vram:.1f} MiB (raw={float(c_free):.1f} - pending={pending_vram_mib:.1f}) < {vram_req:.1f} MiB",
            diag,
        )
    for dp, dfree in (snap.get("disks_free_mib") or {}).items():
        if float(dfree) < float(min_disk_mib):
            return False, f"disk_free[{dp}]={float(dfree):.1f} MiB < {float(min_disk_mib):.1f} MiB", diag
    return True, "", diag


def _collect_unit_compute_intervals(
    out_root: Path,
    units: list[tuple[str, int]],
    *,
    since_epoch: float | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[str], list[str]]:
    """汇总各评估单元 resource_summary.json 中真实模型评估区间，区分本轮实算与纯缓存命中单元。"""
    all_intervals: list[tuple[float, float]] = []
    this_run_intervals: list[tuple[float, float]] = []
    computed_this_run: list[str] = []
    cache_hit_this_run: list[str] = []
    for arm, s in units:
        tag = f"{arm}/seed_{int(s)}"
        rp = out_root / "eval" / arm / f"seed_{int(s)}" / "resource_summary.json"
        if not rp.is_file():
            cache_hit_this_run.append(tag)
            continue
        try:
            rs = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            cache_hit_this_run.append(tag)
            continue
        raw_ivs = rs.get("compute_intervals") or []
        unit_ran_now = False
        for iv in raw_ivs:
            if isinstance(iv, (list, tuple)) and len(iv) == 2:
                a, b = float(iv[0]), float(iv[1])
                if b > a:
                    all_intervals.append((a, b))
                    if since_epoch is None or b >= float(since_epoch):
                        this_run_intervals.append((a, b))
                        unit_ran_now = True
        if unit_ran_now:
            computed_this_run.append(tag)
        else:
            cache_hit_this_run.append(tag)
    return all_intervals, this_run_intervals, computed_this_run, cache_hit_this_run


def _run_eval_units_parallel(
    units: list[tuple[str, int]],
    *,
    common_flags: list[str],
    lock: RunDirectoryLock,
    out_root: Path,
    drive_root: Path | None,
    device: str | torch.device,
    eval_workers: int,
    min_ram_mib: float,
    min_vram_mib: float,
    min_disk_mib: float,
    per_worker_ram_reserve_mib: float = DEFAULT_PER_WORKER_RAM_RESERVE_MIB,
    per_worker_vram_reserve_mib: float = DEFAULT_PER_WORKER_VRAM_RESERVE_MIB,
    stagger_seconds: float = 0.5,
) -> dict[str, Any]:
    """受控并行调度独立 `(arm, seed)` 评估子进程，带未兑现内存预留扣减、异常收尾与真实计算并发审计。

    安全不变量：
      - 每个 `(arm, seed)` 继承父进程真实内核 `flock` 描述符（`pass_fds`）且绝不提前解锁，
        即使父进程异常崩溃，在途子进程退出前同目录 `--resume` 仍被内核排他锁拦截；
      - 派发循环处于 `try/except BaseException` 保护中：发生中断或异常时立即停止派发、终止并收拢本进程派发的在途子进程；
      - 准入控制扣除已派发子进程尚未兑现的 RAM/VRAM 预留，避免启动期短时超发 OOM；
      - 并发度严格基于真正执行 `evaluate_suite` 的重叠区间与实时 `.active_eval_compute` 标记核算，
        排除进程启动、纯缓存命中与 Drive 同步；纯缓存恢复不覆写原始调度资源记录。
    """
    eff_workers = max(1, min(int(eval_workers), MAX_EVAL_WORKERS, max(1, len(units))))
    t0 = time.perf_counter()
    dispatch_start_epoch = time.time()
    watch_paths = [out_root] + ([Path(drive_root)] if drive_root is not None else [])
    dev_obj = torch.device(device)
    active_marker_dir = out_root / ".active_eval_compute"
    st_dir = out_root / "status"
    disp_path = st_dir / "eval_dispatch_summary.json"
    prev_dispatch_summary: dict[str, Any] | None = None
    if disp_path.is_file():
        try:
            prev_dispatch_summary = json.loads(disp_path.read_text(encoding="utf-8"))
        except Exception:
            prev_dispatch_summary = None

    if eff_workers == 1:
        for arm, s in units:
            _spawn_child_stage(
                ["--mode", "eval_unit", "--arm", arm, "--seed", str(s), *common_flags],
                lock=lock,
            )
        all_ivs, this_ivs, computed_now, cache_hit_now = _collect_unit_compute_intervals(
            out_root, units, since_epoch=dispatch_start_epoch
        )
        sweep_all = _compute_max_interval_overlap(all_ivs)
        sweep_now = _compute_max_interval_overlap(this_ivs)
        summary = {
            "requested_eval_workers": int(eval_workers),
            "effective_eval_workers_cap": 1,
            "observed_max_concurrent_spawned_workers": 1 if units else 0,
            "live_max_concurrent_compute_workers": 1 if computed_now else 0,
            "sweep_this_run_compute_workers": int(sweep_now),
            "sweep_all_units_compute_workers": int(sweep_all),
            "observed_max_concurrent_compute_workers": int(sweep_all),
            "observed_max_concurrent_workers": int(sweep_all),
            "num_units_total": len(units),
            "num_units_completed": len(units),
            "units_computed_this_run": computed_now,
            "units_cache_hit_this_run": cache_hit_now,
            "admission_throttles": 0,
            "peak_concurrent_total_rss_mib": None,
            "min_host_mem_available_mib": None,
            "min_cgroup_mem_available_mib": None,
            "min_effective_mem_available_mib": None,
            "min_cuda_free_mib": None,
            "cuda_total_mib": None,
            "wall_seconds": round(float(time.perf_counter() - t0), 3),
        }
        if (not computed_now) and prev_dispatch_summary is not None:
            # 纯缓存命中恢复：保留原真实评估调度记录，仅追加恢复审计字段
            preserved = copy.deepcopy(prev_dispatch_summary)
            preserved["last_cache_only_resume"] = {
                "utc": datetime.now(timezone.utc).isoformat(),
                "requested_eval_workers": int(eval_workers),
                "units_cache_hit_count": len(cache_hit_now),
            }
            summary_to_write = preserved
        else:
            summary_to_write = summary
        st_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(disp_path, summary_to_write)
        if drive_root is not None:
            sync_batch_to_drive_atomic(
                st_dir,
                Path(drive_root) / "status",
                batch_meta={"stage": "eval_dispatch_summary"},
                exclude_dirs=_DRIVE_SYNC_EXCLUDE,
            )
        return summary

    env = os.environ.copy()
    env.update(lock.child_env_overrides())
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
    env["PYTHONUNBUFFERED"] = "1"
    pass_fds = lock.child_pass_fds()
    cwd_str = str(project_path(".").resolve())

    pending = list(units)
    active: list[dict[str, Any]] = []
    completed: list[tuple[str, int]] = []
    failed: list[dict[str, Any]] = []
    max_spawned_concurrent = 0
    live_max_compute_concurrent = 0
    admission_throttles = 0
    last_spawn_ts = 0.0
    last_throttle_log_ts = 0.0

    peak_total_rss: float | None = None
    min_host_avail: float | None = None
    min_cg_avail: float | None = None
    min_eff_avail: float | None = None
    min_cuda_free: float | None = None
    cuda_total: float | None = None

    def _count_live_computing_workers() -> int:
        if not active or not active_marker_dir.is_dir():
            return 0
        active_pids = {int(item["proc"].pid) for item in active if item["proc"].poll() is None}
        if not active_pids:
            return 0
        cnt = 0
        try:
            for mp in active_marker_dir.iterdir():
                if not mp.is_file() or mp.suffix != ".json":
                    continue
                parts = mp.stem.rsplit("__", 1)
                if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) in active_pids:
                    cnt += 1
        except OSError:
            pass
        return cnt

    def _sample_concurrent(tag: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        nonlocal peak_total_rss, min_host_avail, min_cg_avail, min_eff_avail, min_cuda_free, cuda_total
        nonlocal live_max_compute_concurrent
        snap = sample_resource_snapshot(tag, device=dev_obj, watch_paths=watch_paths)
        now_m = time.monotonic()
        workers_info: list[dict[str, Any]] = []
        child_rss_sum = 0.0
        for item in active:
            if item["proc"].poll() is not None:
                continue
            rss_i = read_pid_rss_mib(item["proc"].pid)
            child_rss_sum += rss_i
            workers_info.append(
                {
                    "pid": int(item["proc"].pid),
                    "cur_rss_mib": rss_i,
                    "age_seconds": max(0.0, now_m - float(item["started_at"])),
                }
            )
        live_comp = _count_live_computing_workers()
        if live_comp > live_max_compute_concurrent:
            live_max_compute_concurrent = live_comp
        # 仅在确有活跃真实计算子进程（或作为准入检查）时记录并发资源峰值，避免纯缓存读覆盖
        if live_comp > 0:
            total_rss = round(float(snap.get("rss_current_mib") or 0.0) + float(child_rss_sum), 2)
            if peak_total_rss is None or total_rss > peak_total_rss:
                peak_total_rss = total_rss
            if snap.get("host_mem_available_mib") is not None:
                v = float(snap["host_mem_available_mib"])
                min_host_avail = v if min_host_avail is None else min(min_host_avail, v)
            if snap.get("cgroup_mem_available_mib") is not None:
                v = float(snap["cgroup_mem_available_mib"])
                min_cg_avail = v if min_cg_avail is None else min(min_cg_avail, v)
            if snap.get("effective_mem_available_mib") is not None:
                v = float(snap["effective_mem_available_mib"])
                min_eff_avail = v if min_eff_avail is None else min(min_eff_avail, v)
            if snap.get("cuda_free_mib") is not None:
                v = float(snap["cuda_free_mib"])
                min_cuda_free = v if min_cuda_free is None else min(min_cuda_free, v)
            if snap.get("cuda_total_mib") is not None:
                v = float(snap["cuda_total_mib"])
                cuda_total = v if cuda_total is None else max(cuda_total, v)
        return snap, workers_info

    print(
        f"[EvalDispatch] Starting parallel eval: units={len(units)}, requested_eval_workers={eval_workers}, "
        f"cap={eff_workers}, ram_reserve={per_worker_ram_reserve_mib:.0f} MiB/worker",
        flush=True,
    )

    try:
        while pending or active:
            # 1) 回收已完成子进程
            still_active: list[dict[str, Any]] = []
            for item in active:
                rc = item["proc"].poll()
                if rc is None:
                    still_active.append(item)
                elif rc == 0:
                    completed.append((item["arm"], item["seed"]))
                else:
                    failed.append(
                        {
                            "arm": item["arm"],
                            "seed": item["seed"],
                            "returncode": int(rc),
                            "pid": int(item["proc"].pid),
                        }
                    )
            active = still_active

            # 若已有子进程失败，停止派发新单元，仅等待在途子进程优雅完成原子批次
            if failed:
                pending.clear()

            # 2) 按动态资源准入规则（含在途未兑现预留扣减）派发新评估子进程
            while pending and (len(active) < eff_workers):
                now = time.monotonic()
                if active and (now - last_spawn_ts) < float(stagger_seconds):
                    break
                snap, workers_info = _sample_concurrent("eval_dispatch_admission")
                ok_admit, reason, _ = check_parallel_admission_headroom(
                    snap,
                    active_workers_info=workers_info,
                    min_ram_mib=min_ram_mib,
                    min_vram_mib=min_vram_mib,
                    min_disk_mib=min_disk_mib,
                    per_worker_ram_reserve_mib=per_worker_ram_reserve_mib,
                    per_worker_vram_reserve_mib=per_worker_vram_reserve_mib,
                )
                if not ok_admit:
                    if len(active) == 0:
                        exc = InsufficientResourceError(f"[eval_dispatch_admission] 基础余量不足，安全暂停：{reason}")
                        _record_pause_or_oom(out_root, drive_root, stage="eval_parallel", exc=exc)
                        raise exc
                    admission_throttles += 1
                    if (now - last_throttle_log_ts) >= 10.0:
                        print(
                            f"[EvalDispatch] Dynamic admission throttle (active={len(active)}/{eff_workers}): {reason}",
                            flush=True,
                        )
                        last_throttle_log_ts = now
                    break
                arm, s = pending.pop(0)
                args_list = ["--mode", "eval_unit", "--arm", arm, "--seed", str(s), *common_flags]
                cmd = [sys.executable, "-m", "experiments.coevo_benchmark.run_exp05_capflow_caproute", *args_list]
                proc = subprocess.Popen(cmd, cwd=cwd_str, env=env, pass_fds=pass_fds)
                active.append({"arm": arm, "seed": int(s), "proc": proc, "started_at": time.monotonic()})
                last_spawn_ts = time.monotonic()
                if len(active) > max_spawned_concurrent:
                    max_spawned_concurrent = len(active)
                print(
                    f"[EvalDispatch] Spawned eval_unit ({arm}, seed={s}) pid={proc.pid} "
                    f"[active={len(active)}/{eff_workers}, remaining={len(pending)}]",
                    flush=True,
                )

            if active:
                _sample_concurrent("eval_dispatch_running")
                time.sleep(0.2)
    except BaseException:
        # 父进程中断、派发异常或退出收尾：停止派发，温和收拢本进程派发的在途子进程；
        # 若仍有子进程未能及时退出，严禁删除锁元数据，交由子进程继承的真实 flock 描述符维持互斥。
        pending.clear()
        for item in active:
            if item["proc"].poll() is None:
                try:
                    item["proc"].terminate()
                except OSError:
                    pass
        deadline = time.monotonic() + 15.0
        for item in active:
            if item["proc"].poll() is None:
                rem = max(0.1, deadline - time.monotonic())
                try:
                    item["proc"].wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    pass
        if any(item["proc"].poll() is None for item in active):
            lock.mark_children_alive()
        raise

    all_ivs, this_ivs, computed_now, cache_hit_now = _collect_unit_compute_intervals(
        out_root, units, since_epoch=dispatch_start_epoch
    )
    sweep_all = _compute_max_interval_overlap(all_ivs)
    sweep_now = _compute_max_interval_overlap(this_ivs)
    observed_compute_concurrent = max(int(live_max_compute_concurrent), int(sweep_all))

    summary = {
        "requested_eval_workers": int(eval_workers),
        "effective_eval_workers_cap": int(eff_workers),
        "observed_max_concurrent_spawned_workers": int(max_spawned_concurrent),
        "live_max_concurrent_compute_workers": int(live_max_compute_concurrent),
        "sweep_this_run_compute_workers": int(sweep_now),
        "sweep_all_units_compute_workers": int(sweep_all),
        "observed_max_concurrent_compute_workers": int(observed_compute_concurrent),
        "observed_max_concurrent_workers": int(observed_compute_concurrent),
        "num_units_total": len(units),
        "num_units_completed": len(completed),
        "num_units_failed": len(failed),
        "failed_units": failed,
        "units_computed_this_run": computed_now,
        "units_cache_hit_this_run": cache_hit_now,
        "admission_throttles": int(admission_throttles),
        "peak_concurrent_total_rss_mib": peak_total_rss,
        "min_host_mem_available_mib": min_host_avail,
        "min_cgroup_mem_available_mib": min_cg_avail,
        "min_effective_mem_available_mib": min_eff_avail,
        "min_cuda_free_mib": min_cuda_free,
        "cuda_total_mib": cuda_total,
        "wall_seconds": round(float(time.perf_counter() - t0), 3),
    }

    if (not computed_now) and prev_dispatch_summary is not None:
        # 纯缓存恢复严禁覆盖原真实评估并发峰值与调度证据
        preserved = copy.deepcopy(prev_dispatch_summary)
        preserved["last_cache_only_resume"] = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "requested_eval_workers": int(eval_workers),
            "spawned_cache_workers": int(max_spawned_concurrent),
            "units_cache_hit_count": len(cache_hit_now),
        }
        summary_to_write = preserved
    else:
        summary_to_write = summary

    st_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(disp_path, summary_to_write)
    if drive_root is not None:
        sync_batch_to_drive_atomic(
            st_dir,
            Path(drive_root) / "status",
            batch_meta={"stage": "eval_dispatch_summary"},
            exclude_dirs=_DRIVE_SYNC_EXCLUDE,
        )

    if failed:
        err = RuntimeError(
            f"并行评估有 {len(failed)} 个单元失败（其余在途单元已等待完成并保留到 Drive）：{failed}"
        )
        _record_pause_or_oom(out_root, drive_root, stage="eval_parallel", exc=err, resource_summary=summary)
        raise err

    print(
        f"[EvalDispatch] Completed all {len(completed)}/{len(units)} eval units in {summary['wall_seconds']:.1f}s "
        f"(computed={len(computed_now)}, cache_hit={len(cache_hit_now)}, "
        f"compute_concurrent={observed_compute_concurrent} [live={live_max_compute_concurrent}, sweep={sweep_all}], "
        f"peak_total_rss={peak_total_rss} MiB, min_eff_ram={min_eff_avail} MiB, "
        f"min_cuda_free={min_cuda_free} MiB, throttles={admission_throttles})",
        flush=True,
    )
    return summary


# =============================================================================
# 严格只读流式聚合（单臂逐个读取归约，即刻释放原始逐候选日志，杜绝内存常驻）
# =============================================================================


def _compact_episode(rec: dict[str, Any], *, is_continual: bool) -> dict[str, Any]:
    """从原始单航次记录提取紧凑摘要并丢弃大体积非必要字段。"""
    dsm = (rec.get("decision") or {}).get("summary") or {}
    trace = (rec.get("decision") or {}).get("trace") or []
    first_tr = trace[0] if trace else {}
    first_cands = first_tr.get("candidates")
    compact_first_cands = None
    if isinstance(first_cands, list):
        compact_first_cands = [
            {
                "waypoint_id": int(c["waypoint_id"]),
                "imm_score": float(c["imm_score"]),
                "p_coll_ucb": float(c["p_coll_ucb"]),
                "dmg_ucb": float(c["dmg_ucb"]),
                "coll_exceeded": bool(c["coll_exceeded"]),
                "dmg_exceeded": bool(c["dmg_exceeded"]),
                "feasible": bool(c["feasible"]),
                "violation_reason": str(c["violation_reason"]),
            }
            for c in first_cands
        ]
    mt_dec = 0
    mt_all_infeas = 0
    for ti in trace:
        if ti.get("is_multi_target") is True or len(ti.get("remaining") or []) >= 2:
            mt_dec += 1
            if bool(ti.get("all_candidates_infeasible", False)):
                mt_all_infeas += 1
    return {
        "case_id": str(rec["case_id"]),
        "seed": int(rec["seed"]),
        "category": str(rec.get("category", "continual_dynamic" if is_continual else "")),
        "track_id": str(rec["track_id"]) if is_continual else None,
        "success": bool(rec.get("success", False)),
        "collision": bool(rec.get("collision", False)),
        "cf_success": bool(rec.get("success", False)) and (not bool(rec.get("collision", False))),
        "paralyzed": bool(rec.get("paralyzed", False)) or rec.get("termination_reason") == "paralyzed",
        "termination_reason": str(rec.get("termination_reason", "")),
        "damage": float(rec.get("damage", 0.0)),
        "path_length": float(rec.get("path_length", 0.0)),
        "elapsed_time": float(rec.get("elapsed_time", 0.0)),
        "energy_proxy": float(rec.get("energy_proxy", 0.0)),
        "path_smoothness": float(rec.get("path_smoothness", 0.0)),
        "decision_count": int(dsm.get("decision_count", len(trace))),
        "multi_target_decision_count": int(dsm.get("multi_target_decision_count", mt_dec)),
        "multi_target_candidate_count": int(dsm.get("multi_target_candidate_count", 0)),
        "infeasible_candidates": int(dsm.get("infeasible_candidates", 0)),
        "fallback_count": int(dsm.get("fallback_count", mt_all_infeas)),
        "planning_seconds": float(dsm.get("planning_seconds", 0.0)),
        "rng_align_seconds": float(dsm.get("rng_align_seconds", 0.0)),
        "total_decision_wall_seconds": float(dsm.get("total_decision_wall_seconds", dsm.get("planning_seconds", 0.0))),
        "first_chosen": int(first_tr["chosen"]) if "chosen" in first_tr else None,
        "first_all_infeasible": bool(first_tr["all_candidates_infeasible"]) if "all_candidates_infeasible" in first_tr else None,
        "first_candidates": compact_first_cands,
    }


def _calc_compact_metrics(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """从紧凑航次记录计算与 eval_ablation_suite 严格一致的指标（成功率严格为 0–100 百分数）。"""
    n = len(recs)
    if n == 0:
        raise ValueError("评估子集为空")
    succ = [r for r in recs if r["success"]]
    cf = sum(1 for r in recs if r["cf_success"])
    cr = sum(1 for r in recs if r["collision"])
    par = sum(1 for r in recs if r["paralyzed"])
    dmg = sum(float(r["damage"]) for r in recs) / n
    pl = (sum(float(r["path_length"]) for r in succ) / len(succ)) if succ else None
    pt = (sum(float(r["elapsed_time"]) for r in succ) / len(succ)) if succ else None
    ec = (sum(float(r["energy_proxy"]) for r in succ) / len(succ)) if succ else None
    sm = (sum(float(r["path_smoothness"]) for r in succ) / len(succ)) if succ else None
    tot_dec = sum(int(r["decision_count"]) for r in recs)
    tot_mt_dec = sum(int(r["multi_target_decision_count"]) for r in recs)
    tot_mt_cand = sum(int(r["multi_target_candidate_count"]) for r in recs)
    tot_infeas_cand = sum(int(r["infeasible_candidates"]) for r in recs)
    tot_fb = sum(int(r["fallback_count"]) for r in recs)
    tot_plan_s = sum(float(r["planning_seconds"]) for r in recs)
    tot_rng_s = sum(float(r["rng_align_seconds"]) for r in recs)
    tot_wall_s = sum(float(r["total_decision_wall_seconds"]) for r in recs)

    sr_pct = len(succ) / n * 100.0
    cf_sr_pct = cf / n * 100.0
    cr_pct = cr / n * 100.0
    par_pct = par / n * 100.0
    for pct_val in (sr_pct, cf_sr_pct, cr_pct, par_pct):
        if not (0.0 <= pct_val <= 100.0 + 1e-9):
            raise RuntimeError(f"百分比指标越界：{pct_val}")
    return {
        "n": int(n),
        "success_count": int(len(succ)),
        "sr": sr_pct,
        "cf_sr": cf_sr_pct,
        "cr": cr_pct,
        "par": par_pct,
        "dmg": dmg,
        "pl": pl,
        "pt": pt,
        "ec": ec,
        "sm": sm,
        "it_dec": tot_plan_s * 1000.0 / max(1, tot_dec),
        "rng_align_ms_per_dec": tot_rng_s * 1000.0 / max(1, tot_dec),
        "total_dec_ms_per_dec": tot_wall_s * 1000.0 / max(1, tot_dec),
        "planning_seconds_total": tot_plan_s,
        "rng_align_seconds_total": tot_rng_s,
        "total_decision_wall_seconds_total": tot_wall_s,
        "multi_target_decisions": int(tot_mt_dec),
        "all_infeasible_decision_rate_pct": (tot_fb / tot_mt_dec * 100.0) if tot_mt_dec > 0 else 0.0,
        "infeasible_candidate_rate_pct": (tot_infeas_cand / tot_mt_cand * 100.0) if tot_mt_cand > 0 else 0.0,
    }


def _calc_compact_continual(recs: list[dict[str, Any]]) -> dict[str, Any]:
    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_track.setdefault(str(r["track_id"]), []).append(r)
    per_track = {tid: _calc_compact_metrics(by_track[tid]) for tid in sorted(by_track)}
    metric_keys = (
        "sr",
        "cf_sr",
        "cr",
        "par",
        "dmg",
        "pl",
        "pt",
        "ec",
        "sm",
        "it_dec",
        "rng_align_ms_per_dec",
        "total_dec_ms_per_dec",
        "all_infeasible_decision_rate_pct",
        "infeasible_candidate_rate_pct",
    )
    agg: dict[str, Any] = {
        "num_tracks": len(per_track),
        "total_voyages": len(recs),
        "planning_seconds_total": sum(float(per_track[t]["planning_seconds_total"]) for t in per_track),
        "rng_align_seconds_total": sum(float(per_track[t]["rng_align_seconds_total"]) for t in per_track),
        "total_decision_wall_seconds_total": sum(float(per_track[t]["total_decision_wall_seconds_total"]) for t in per_track),
    }
    for k in metric_keys:
        vals = [float(per_track[t][k]) for t in sorted(per_track) if per_track[t][k] is not None]
        agg[k] = (sum(vals) / len(vals)) if vals else None
    agg["per_track"] = per_track
    return agg


def summarize_arm_compact(
    compact_by_seed: dict[int, dict[str, list[dict[str, Any]]]],
    seeds: list[int],
) -> dict[str, Any]:
    """按种子先计算指标、再汇总跨种子均值 ± 样本标准差（ddof=1）。"""
    categories = sorted(
        {str(r["category"]) for s in seeds for r in compact_by_seed[s]["iid_confirm_320"]},
        key=lambda c: IID_CATEGORIES_ORDER.index(c) if c in IID_CATEGORIES_ORDER else 999,
    )
    report_keys = (
        "cf_sr",
        "sr",
        "cr",
        "par",
        "dmg",
        "pl",
        "pt",
        "ec",
        "sm",
        "it_dec",
        "rng_align_ms_per_dec",
        "total_dec_ms_per_dec",
        "all_infeasible_decision_rate_pct",
        "infeasible_candidate_rate_pct",
    )
    by_scene: dict[str, Any] = {}
    for cat in categories:
        ps = [_calc_compact_metrics([r for r in compact_by_seed[s]["iid_confirm_320"] if r["category"] == cat]) for s in seeds]
        by_scene[cat] = {
            "n_per_seed": int(ps[0]["n"]),
            "metrics": {k: _mean_sd([float(m[k]) for m in ps]) for k in report_keys if all(m[k] is not None for m in ps)},
        }
    iid_ps = [_calc_compact_metrics(compact_by_seed[s]["iid_confirm_320"]) for s in seeds]
    by_scene["iid_confirm_320"] = {
        "n_per_seed": int(iid_ps[0]["n"]),
        "metrics": {k: _mean_sd([float(m[k]) for m in iid_ps]) for k in report_keys if all(m[k] is not None for m in iid_ps)},
    }
    cont_ps = [_calc_compact_continual(compact_by_seed[s]["continual_dynamic"]) for s in seeds]
    by_scene["continual_dynamic"] = {
        "num_tracks_per_seed": int(cont_ps[0]["num_tracks"]),
        "total_voyages_per_seed": int(cont_ps[0]["total_voyages"]),
        "metrics": {k: _mean_sd([float(m[k]) for m in cont_ps]) for k in report_keys if all(m[k] is not None for m in cont_ps)},
    }
    return {"seeds": [int(s) for s in seeds], "sd_ddof": 1, "by_scene": by_scene}


def _pair_compact_subset_seed(
    recs_a: list[dict[str, Any]],
    recs_b: list[dict[str, Any]],
    *,
    is_continual: bool,
    label: str,
) -> dict[str, Any]:
    def _key(r: dict[str, Any]) -> tuple[str, str, int]:
        return (str(r["track_id"]) if is_continual else str(r["category"]), str(r["case_id"]), int(r["seed"]))

    ka = [_key(r) for r in recs_a]
    kb = [_key(r) for r in recs_b]
    if len(ka) != len(set(ka)):
        raise RuntimeError(f"{label} 左臂存在重复配对键")
    if len(kb) != len(set(kb)):
        raise RuntimeError(f"{label} 右臂存在重复配对键")
    if ka != kb:
        raise RuntimeError(f"{label} 配对键或顺序不一致：len=({len(ka)}, {len(kb)})")

    ma = _calc_compact_continual(recs_a) if is_continual else _calc_compact_metrics(recs_a)
    mb = _calc_compact_continual(recs_b) if is_continual else _calc_compact_metrics(recs_b)

    fail_to_cf = 0
    cf_to_fail = 0
    fh_compared = 0
    fh_changed = 0
    first_imm_score_diffs: list[float] = []
    reason_counts_a: dict[str, int] = {"none": 0, "coll_only": 0, "dmg_only": 0, "both": 0}
    reason_counts_b: dict[str, int] = {"none": 0, "coll_only": 0, "dmg_only": 0, "both": 0}

    common_pl_diffs: list[float] = []
    common_ec_diffs: list[float] = []
    for ra, rb in zip(recs_a, recs_b):
        if ra["cf_success"] and not rb["cf_success"]:
            fail_to_cf += 1
        elif rb["cf_success"] and not ra["cf_success"]:
            cf_to_fail += 1
        if ra["success"] and rb["success"]:
            common_pl_diffs.append(float(ra["path_length"]) - float(rb["path_length"]))
            common_ec_diffs.append(float(ra["energy_proxy"]) - float(rb["energy_proxy"]))
        if ra["first_chosen"] is not None and rb["first_chosen"] is not None:
            fh_compared += 1
            if int(ra["first_chosen"]) != int(rb["first_chosen"]):
                fh_changed += 1
        if ra["first_candidates"] and rb["first_candidates"]:
            map_a = {int(c["waypoint_id"]): c for c in ra["first_candidates"]}
            map_b = {int(c["waypoint_id"]): c for c in rb["first_candidates"]}
            for wid, ca in map_a.items():
                reason_counts_a[ca["violation_reason"]] = reason_counts_a.get(ca["violation_reason"], 0) + 1
                if wid in map_b:
                    first_imm_score_diffs.append(abs(float(ca["imm_score"]) - float(map_b[wid]["imm_score"])))
            for cb in map_b.values():
                reason_counts_b[cb["violation_reason"]] = reason_counts_b.get(cb["violation_reason"], 0) + 1

    if is_continual:
        by_tr: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        for ra, rb in zip(recs_a, recs_b):
            by_tr.setdefault(str(ra["track_id"]), []).append((ra, rb))
        tr_pl, tr_ec = [], []
        for tid in sorted(by_tr):
            tpl = [float(a["path_length"]) - float(b["path_length"]) for a, b in by_tr[tid] if a["success"] and b["success"]]
            tec = [float(a["energy_proxy"]) - float(b["energy_proxy"]) for a, b in by_tr[tid] if a["success"] and b["success"]]
            if tpl:
                tr_pl.append(sum(tpl) / len(tpl))
                tr_ec.append(sum(tec) / len(tec))
        common_pl_delta = (sum(tr_pl) / len(tr_pl)) if tr_pl else None
        common_ec_delta = (sum(tr_ec) / len(tr_ec)) if tr_ec else None
    else:
        common_pl_delta = (sum(common_pl_diffs) / len(common_pl_diffs)) if common_pl_diffs else None
        common_ec_delta = (sum(common_ec_diffs) / len(common_ec_diffs)) if common_ec_diffs else None

    delta_keys = (
        "cf_sr",
        "sr",
        "cr",
        "par",
        "dmg",
        "pl",
        "pt",
        "ec",
        "sm",
        "it_dec",
        "all_infeasible_decision_rate_pct",
    )
    deltas = {
        k: ((float(ma[k]) - float(mb[k])) if (ma.get(k) is not None and mb.get(k) is not None) else None)
        for k in delta_keys
    }
    return {
        "n_paired": len(recs_a),
        "deltas": deltas,
        "common_success_n": len(common_pl_diffs),
        "common_success_pl_delta": common_pl_delta,
        "common_success_ec_delta": common_ec_delta,
        "fail_to_cf_success_count": int(fail_to_cf),
        "cf_success_to_fail_count": int(cf_to_fail),
        "first_hop_compared": int(fh_compared),
        "first_hop_changed": int(fh_changed),
        "first_hop_change_rate_pct": (fh_changed / fh_compared * 100.0) if fh_compared > 0 else None,
        "first_state_mean_abs_imm_score_diff": (
            sum(first_imm_score_diffs) / len(first_imm_score_diffs) if first_imm_score_diffs else None
        ),
        "first_state_violation_reasons_first": reason_counts_a,
        "first_state_violation_reasons_second": reason_counts_b,
    }


def compute_paired_compact(
    compact_first: dict[int, dict[str, list[dict[str, Any]]]],
    compact_second: dict[int, dict[str, list[dict[str, Any]]]],
    seeds: list[int],
    *,
    label_first: str,
    label_second: str,
) -> dict[str, Any]:
    """基于紧凑航次记录计算配对差值、翻转数、共同成功 PL/EC（空集报 None）与首跳诊断。"""
    pair_name = f"{label_first} - {label_second}"
    categories = sorted(
        {str(r["category"]) for s in seeds for r in compact_first[s]["iid_confirm_320"]},
        key=lambda c: IID_CATEGORIES_ORDER.index(c) if c in IID_CATEGORIES_ORDER else 999,
    )

    def _agg(ps: dict[int, dict[str, Any]]) -> dict[str, Any]:
        d_keys = tuple(ps[seeds[0]]["deltas"].keys())
        d_agg = {}
        for k in d_keys:
            vals = [ps[s]["deltas"][k] for s in seeds]
            d_agg[k] = _mean_sd([float(v) for v in vals]) if all(v is not None for v in vals) else None
        cpl = [ps[s]["common_success_pl_delta"] for s in seeds]
        cec = [ps[s]["common_success_ec_delta"] for s in seeds]
        fh = [ps[s]["first_hop_change_rate_pct"] for s in seeds]
        return {
            "n_paired_per_seed": [int(ps[s]["n_paired"]) for s in seeds],
            "deltas": d_agg,
            "common_success_n_per_seed": [int(ps[s]["common_success_n"]) for s in seeds],
            "common_success_pl_delta": _mean_sd([float(v) for v in cpl]) if all(v is not None for v in cpl) else None,
            "common_success_ec_delta": _mean_sd([float(v) for v in cec]) if all(v is not None for v in cec) else None,
            "fail_to_cf_success_per_seed": [int(ps[s]["fail_to_cf_success_count"]) for s in seeds],
            "cf_success_to_fail_per_seed": [int(ps[s]["cf_success_to_fail_count"]) for s in seeds],
            "fail_to_cf_success_total": int(sum(ps[s]["fail_to_cf_success_count"] for s in seeds)),
            "cf_success_to_fail_total": int(sum(ps[s]["cf_success_to_fail_count"] for s in seeds)),
            "first_hop_change_rate_pct": _mean_sd([float(v) for v in fh]) if all(v is not None for v in fh) else None,
            "per_seed": {f"seed_{s}": ps[s] for s in seeds},
        }

    by_scene: dict[str, Any] = {}
    for cat in categories:
        ps = {
            s: _pair_compact_subset_seed(
                [r for r in compact_first[s]["iid_confirm_320"] if r["category"] == cat],
                [r for r in compact_second[s]["iid_confirm_320"] if r["category"] == cat],
                is_continual=False,
                label=f"{pair_name}[{cat},s={s}]",
            )
            for s in seeds
        }
        by_scene[cat] = _agg(ps)

    by_scene["iid_confirm_320"] = _agg(
        {
            s: _pair_compact_subset_seed(
                compact_first[s]["iid_confirm_320"],
                compact_second[s]["iid_confirm_320"],
                is_continual=False,
                label=f"{pair_name}[iid,s={s}]",
            )
            for s in seeds
        }
    )
    by_scene["continual_dynamic"] = _agg(
        {
            s: _pair_compact_subset_seed(
                compact_first[s]["continual_dynamic"],
                compact_second[s]["continual_dynamic"],
                is_continual=True,
                label=f"{pair_name}[continual,s={s}]",
            )
            for s in seeds
        }
    )
    return {"pair": pair_name, "first": label_first, "second": label_second, "seeds": [int(s) for s in seeds], "by_scene": by_scene}


def compute_interaction_effect(
    f0_route_minus_det_route: dict[str, Any],
    f0_greedy_minus_det_greedy: dict[str, Any],
    seeds: list[int],
) -> dict[str, Any]:
    """计算交互效应 (F0-Route − Det-Route) − (F0-Greedy − Det-Greedy)（单位：百分点，正值表示 CapRoute 下 CapFlow 增益更大）。"""
    scenes = [sc for sc in f0_route_minus_det_route["by_scene"] if sc in f0_greedy_minus_det_greedy["by_scene"]]
    out: dict[str, Any] = {}
    for sc in scenes:
        r_ps = f0_route_minus_det_route["by_scene"][sc]["deltas"]["cf_sr"]["per_seed"]
        g_ps = f0_greedy_minus_det_greedy["by_scene"][sc]["deltas"]["cf_sr"]["per_seed"]
        inter_ps = [float(a) - float(b) for a, b in zip(r_ps, g_ps)]
        out[sc] = _mean_sd(inter_ps)
    return {
        "formula": "(F0-Route - Det-Route) - (F0-Greedy - Det-Greedy)",
        "unit": "percentage_points",
        "seeds": [int(s) for s in seeds],
        "by_scene": out,
    }


def verify_exp05_additive_identity(
    v_minus_det: dict[str, Any],
    v_minus_f0: dict[str, Any],
    f0_minus_det: dict[str, Any],
    *,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """校验同一批航次 CF-SR 恒等式：V-Route − Det-Route == (V-Route − F0-Route) + (F0-Route − Det-Route)。"""
    checks: dict[str, Any] = {}
    for sc in v_minus_det["by_scene"]:
        lhs = v_minus_det["by_scene"][sc]["deltas"]["cf_sr"]
        rhs1 = v_minus_f0["by_scene"][sc]["deltas"]["cf_sr"]
        rhs2 = f0_minus_det["by_scene"][sc]["deltas"]["cf_sr"]
        errs = [
            abs(float(x) - (float(y) + float(z)))
            for x, y, z in zip(lhs["per_seed"], rhs1["per_seed"], rhs2["per_seed"])
        ]
        mean_err = abs(float(lhs["mean"]) - (float(rhs1["mean"]) + float(rhs2["mean"])))
        max_err = max([mean_err, *errs])
        if not math.isfinite(max_err) or max_err > tol:
            raise RuntimeError(f"CF-SR 加法恒等校验失败 [{sc}]：max_err={max_err:.3e} > {tol:.1e}")
        checks[sc] = {
            "max_abs_err": float(max_err),
            "lhs_mean": float(lhs["mean"]),
            "rhs_sum_mean": float(rhs1["mean"]) + float(rhs2["mean"]),
            "passed": True,
        }
    return checks


def render_exp05_markdown(report: dict[str, Any]) -> str:
    """渲染实验 5 中文汇总报告（显式校验 0–100 百分数口径，严禁二次乘 100）。"""
    seeds = report["seeds"]
    arms = report["arms"]
    arm_sums = report["arm_summaries"]
    pairs = report["paired_comparisons"]

    def _fmt(ms: dict[str, Any] | None, dec: int = 2, signed: bool = False) -> str:
        if ms is None:
            return "缺失"
        m = float(ms["mean"])
        s = float(ms["sd"])
        return f"{m:+.{dec}f} ± {s:.{dec}f}" if signed else f"{m:.{dec}f} ± {s:.{dec}f}"

    dispatch = report.get("eval_dispatch_summary")
    if isinstance(dispatch, dict) and int(dispatch.get("observed_max_concurrent_workers", 1)) > 1:
        dispatch_note = (
            f"- 评估调度：独立子进程并行（`requested_eval_workers={dispatch.get('requested_eval_workers')}`，"
            f"`observed_max_concurrent_workers={dispatch.get('observed_max_concurrent_workers')}`；"
            f"训练与流式汇总严格单进程串行不重叠；物理与决策结果与单进程串行逐位等价，"
            f"毫秒级 `IT/dec` 含轻度同卡共享调度开销，已按并发度如实披露）"
        )
    else:
        dispatch_note = "- 评估调度：严格单进程串行（`eval_workers=1`）"

    lines = [
        "# 实验 5 ｜ 固定 P 控制器的 CapFlow 与 CapRoute 消融结果汇总",
        "",
        f"- `run_id`: `{report['run_id']}` | `manifest_sha256`: `{report['manifest_sha256'][:16]}...` | `smoke`: `{report['smoke']}`",
        f"- 训练种子：`{seeds}`（TD3 重复数 `n={len(seeds)}`，共享同一 F₀ 与同一正式 DetReg；全程 `SafeStep OFF`）",
        f"- 运行平台：`{report['platform_signature'].get('gpu_name')}` / PyTorch `{report['platform_signature'].get('torch_version')}` / `threads={report['platform_signature'].get('torch_num_threads')}` / `{report['platform_signature'].get('dtype')}`",
        dispatch_note,
        "- 指标单位：`CF-SR / SR / CR / PAR` 为 `0–100` 百分数（`%`），差值为百分点（pp）；`PL`（m）、`PT`（s）、`EC`（N·s）为成功航次均值；`IT/dec` 与 `RNG对齐` 独立计时（ms）。",
        "",
        "## 1. 主结果总表（IID 独立场景与连续部署）",
        "",
        "| 组别 | 场景 | CF-SR (%) ↑ | SR (%) ↑ | CR (%) ↓ | PAR (%) ↓ | Dmg ↓ | PL (m) ↓ | PT (s) ↓ | EC (N·s) ↓ | IT/dec (ms) ↓ | RNG对齐 (ms) | 全越限 (%) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sc in ("iid_confirm_320", "continual_dynamic"):
        for arm in arms:
            if arm not in arm_sums or sc not in arm_sums[arm]["by_scene"]:
                continue
            m = arm_sums[arm]["by_scene"][sc]["metrics"]
            for pct_k in ("cf_sr", "sr", "cr", "par"):
                if pct_k in m and float(m[pct_k]["mean"]) > 100.0 + 1e-6:
                    raise RuntimeError(f"检测到非法百分比数值（疑似二次乘 100）：{arm}/{sc}/{pct_k}={m[pct_k]['mean']}")
            lines.append(
                f"| `{arm}` | `{sc}` | {_fmt(m.get('cf_sr'), 2)} | {_fmt(m.get('sr'), 2)} | {_fmt(m.get('cr'), 2)} | "
                f"{_fmt(m.get('par'), 2)} | {_fmt(m.get('dmg'), 4)} | {_fmt(m.get('pl'), 2)} | {_fmt(m.get('pt'), 2)} | "
                f"{_fmt(m.get('ec'), 0)} | {_fmt(m.get('it_dec'), 2)} | {_fmt(m.get('rng_align_ms_per_dec'), 2)} | "
                f"{_fmt(m.get('all_infeasible_decision_rate_pct'), 2)} |"
            )

    if pairs:
        lines.extend(
            [
                "",
                "## 2. 预指定配对比较（左 − 右）",
                "",
                "| 配对 | 场景 | ΔCF-SR (pp) | 翻转 (+/−) | 共同成功数 | ΔPL_common (m) | ΔEC_common (N·s) | 首跳改变 (%) |",
                "| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |",
            ]
        )
        for pid, p_obj in pairs.items():
            for sc in ("iid_confirm_320", "continual_dynamic"):
                if sc not in p_obj["by_scene"]:
                    continue
                s_obj = p_obj["by_scene"][sc]
                flips = f"+{s_obj['fail_to_cf_success_total']} / -{s_obj['cf_success_to_fail_total']}"
                cs_n = "/".join(str(x) for x in s_obj["common_success_n_per_seed"])
                lines.append(
                    f"| `{p_obj['pair']}` | `{sc}` | {_fmt(s_obj['deltas'].get('cf_sr'), 2, signed=True)} | "
                    f"{flips} | {cs_n} | {_fmt(s_obj.get('common_success_pl_delta'), 2, signed=True)} | "
                    f"{_fmt(s_obj.get('common_success_ec_delta'), 0, signed=True)} | "
                    f"{_fmt(s_obj.get('first_hop_change_rate_pct'), 2)} |"
                )

    if report.get("interaction_effect"):
        inter = report["interaction_effect"]["by_scene"]
        lines.extend(["", "## 3. CapFlow × CapRoute 交互效应 `(F0-Route − Det-Route) − (F0-Greedy − Det-Greedy)`", ""])
        for sc in ("iid_confirm_320", "continual_dynamic"):
            if sc in inter:
                lines.append(f"- `{sc}`: **{_fmt(inter[sc], 2, signed=True)} pp**（逐种子：`{[round(x, 2) for x in inter[sc]['per_seed']]}`）")

    if report.get("additive_identity_check"):
        lines.extend(["", "## 4. CF-SR 加法恒等校验 `V-Route − Det-Route == (V-Route − F0-Route) + (F0-Route − Det-Route)`", ""])
        for sc in ("iid_confirm_320", "continual_dynamic"):
            if sc in report["additive_identity_check"]:
                chk = report["additive_identity_check"][sc]
                lines.append(f"- `{sc}`: `passed={chk['passed']}` (`max_abs_err={chk['max_abs_err']:.2e}`)")

    if report.get("d0_holdout_diagnostics"):
        hd = report["d0_holdout_diagnostics"]
        lines.extend(
            [
                "",
                "## 5. D0 历史留出集离线诊断（仅诊断，不用于重选温度或轮次）",
                "",
                "| 模型 | 参数量 | 温度 T | 均值轨迹 ADE | PL MAE (m) | PT MAE (s) | 碰撞 Brier | 碰撞 AUROC | 碰撞 NLL | UCB@0.25 漏报 | UCB@0.25 误报 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for lbl, m in (("DetReg (加温前)", hd.get("detreg_before_temperature")), ("DetReg (锁定 T)", hd.get("detreg_after_temperature")), ("F0 (CapFlow)", hd.get("f0_holdout"))):
            if not m:
                continue
            def _v(k: str, dec: int = 4) -> str:
                val = m.get(k)
                return "-" if val is None else f"{float(val):.{dec}f}"
            lines.append(
                f"| `{lbl}` | {m.get('num_params', '-')} | {_v('temperature', 2)} | {_v('mean_traj_ade_norm', 4)} | "
                f"{_v('pl_mae_m', 2)} | {_v('pt_mae_s', 2)} | {_v('coll_brier', 5)} | {_v('coll_auroc', 4)} | "
                f"{_v('coll_nll', 4)} | {_v('coll_ucb_fnr_at_025', 4)} | {_v('coll_ucb_fpr_at_025', 4)} |"
            )

    return "\n".join(lines) + "\n"


def run_streaming_aggregate(
    *,
    input_root: Path,
    input_manifest: Path | None,
    expected_input_manifest_sha: str | None,
    out_root: Path,
    drive_root: Path | None,
    arms: list[str],
    seeds: list[int],
    smoke: bool,
    expected_run_id: str | None = None,
    expected_git_sha: str | None = None,
) -> dict[str, Any]:
    """严格只读流式聚合：全量核验清单/上游训练血缘/每臂强绑定与同批平台，逐 (arm, seed) 读取归约并立即释放。"""
    t0 = time.perf_counter()
    git_info = collect_git_info(require_clean_formal=False, expected_sha=expected_git_sha)
    code_sha = collect_code_sha256()

    mapper = build_input_mapper(input_root, input_manifest, expected_input_manifest_sha=expected_input_manifest_sha)
    inputs_info = verify_exp05_inputs(mapper, seeds=seeds)
    scene_bindings = (
        _create_smoke_eval_suite(out_root / "_smoke_scenes", Path(inputs_info["protocol_files"]["val_dynamic_8"]["path"]))
        if smoke
        else inputs_info["scene_bindings"]
    )
    expected_data_sha = {
        "d0_npz": inputs_info["protocol_files"]["d0_npz"]["sha256"],
        "d0_splits": inputs_info["protocol_files"]["d0_splits"]["sha256"],
        "phase3b_manifest": scene_bindings.get("phase3b_manifest_sha256"),
        "iid_confirm_320": scene_bindings["iid_confirm_320"]["sha256"],
        "continual_tracks": {t["track_id"]: t["sha256"] for t in scene_bindings["continual_dynamic"]["tracks"]},
    }
    manifest, manifest_sha, cfg = _load_and_verify_existing_manifest(
        out_root=out_root,
        expected_smoke=smoke,
        expected_run_id=expected_run_id,
        expected_code_sha=code_sha,
        expected_git_info=git_info,
        inputs_info=inputs_info,
        expected_data_sha=expected_data_sha,
        platform_fp=None,
        label="aggregate",
    )
    expected_platform_fp = manifest["platform_fingerprint"]
    if (not smoke) and expected_git_sha and (manifest.get("git") or {}).get("head") != str(expected_git_sha).strip():
        raise RuntimeError(
            f"aggregate 清单 Git HEAD 失配：{(manifest.get('git') or {}).get('head')} != {expected_git_sha}"
        )

    f0_p = Path(inputs_info["protocol_files"]["f0_ckpt"]["path"])
    f0_sha = inputs_info["protocol_files"]["f0_ckpt"]["sha256"]

    # 严格核验上游三阶段血缘：temp_calib_done -> detreg_formal_done -> d0_holdout_diag_done
    need_detreg_lineage = (not smoke) or any(EXP05_ARM_SPECS[a]["model_type"] == "coevo_detreg" for a in arms)
    temp_done_p = out_root / "detreg" / "temp_calib" / "temp_calib_done.json"
    formal_done_p = out_root / "detreg" / "formal" / "detreg_formal_done.json"
    d0_diag_p = out_root / "detreg" / "d0_holdout_diag" / "d0_holdout_diag_done.json"

    detreg_ckpt_p: Path | None = None
    detreg_ckpt_sha: str | None = None
    detreg_formal_summary: dict[str, Any] | None = None
    d0_holdout_diag: dict[str, Any] | None = None
    temp_done_sha: str | None = None

    if need_detreg_lineage or temp_done_p.is_file():
        temp_done_sha = _verify_sidecar_sha256(temp_done_p, temp_done_p.with_suffix(".sha256"), label="agg_temp_calib")
        tc_obj = json.loads(temp_done_p.read_text(encoding="utf-8"))
        if (
            tc_obj.get("manifest_sha256") != manifest_sha
            or tc_obj.get("code_sha256") != code_sha
            or bool(tc_obj.get("smoke")) != bool(smoke)
            or (tc_obj.get("d0_split_meta") or {}).get("d0_npz_sha256") != expected_data_sha["d0_npz"]
            or (tc_obj.get("d0_split_meta") or {}).get("d0_splits_sha256") != expected_data_sha["d0_splits"]
            or (tc_obj.get("d0_split_meta") or {}).get("f0_ckpt_sha256") != f0_sha
        ):
            raise RuntimeError("aggregate 校验 temp_calib_done.json 上游血缘/manifest/code/smoke 失败")
        assert_platform_compatible(expected_platform_fp, tc_obj["platform_fingerprint"], label="agg_temp_calib_platform")
        locked_t_from_temp = float(tc_obj["calibration"]["best_temperature"])
    else:
        locked_t_from_temp = None

    if need_detreg_lineage or formal_done_p.is_file():
        _verify_sidecar_sha256(formal_done_p, formal_done_p.with_suffix(".sha256"), label="agg_detreg_formal")
        detreg_formal_summary = json.loads(formal_done_p.read_text(encoding="utf-8"))
        if (
            detreg_formal_summary.get("manifest_sha256") != manifest_sha
            or detreg_formal_summary.get("code_sha256") != code_sha
            or bool(detreg_formal_summary.get("smoke")) != bool(smoke)
            or (temp_done_sha is not None and detreg_formal_summary.get("temp_calib_done_sha256") != temp_done_sha)
            or (
                locked_t_from_temp is not None
                and float(detreg_formal_summary.get("locked_temperature", -1.0)) != locked_t_from_temp
            )
        ):
            raise RuntimeError("aggregate 校验 detreg_formal_done.json 与上游 temp_calib/manifest 血缘失败")
        assert_platform_compatible(expected_platform_fp, detreg_formal_summary["platform_fingerprint"], label="agg_detreg_formal")
        detreg_ckpt_p = out_root / "detreg" / "formal" / str(detreg_formal_summary["detreg_ckpt_name"])
        detreg_ckpt_sha = _verify_sidecar_sha256(
            detreg_ckpt_p, out_root / "detreg" / "formal" / "coevo_detreg.sha256", label="agg_detreg_ckpt"
        )
        if detreg_ckpt_sha != detreg_formal_summary["detreg_ckpt_sha256"]:
            raise RuntimeError("aggregate 校验正式 DetReg 权重 SHA256 失败")

    if need_detreg_lineage or d0_diag_p.is_file():
        _verify_sidecar_sha256(d0_diag_p, d0_diag_p.with_suffix(".sha256"), label="agg_d0_diag")
        d0_holdout_diag = json.loads(d0_diag_p.read_text(encoding="utf-8"))
        if (
            d0_holdout_diag.get("manifest_sha256") != manifest_sha
            or d0_holdout_diag.get("code_sha256") != code_sha
            or bool(d0_holdout_diag.get("smoke")) != bool(smoke)
            or (detreg_ckpt_sha is not None and d0_holdout_diag.get("detreg_ckpt_sha256") != detreg_ckpt_sha)
            or d0_holdout_diag.get("f0_ckpt_sha256") != f0_sha
        ):
            raise RuntimeError("aggregate 校验 d0_holdout_diag_done.json 与 DetReg/F0/manifest 血缘失败")
        assert_platform_compatible(expected_platform_fp, d0_holdout_diag["platform_fingerprint"], label="agg_d0_diag")

    # Pass 1: 逐 (arm, seed) 流式只读加载、强校验并立刻压成紧凑记录，释放原 episodes
    compact_store: dict[str, dict[int, dict[str, list[dict[str, Any]]]]] = {}
    eval_meta_ledgers: dict[str, dict[str, Any]] = {}
    eval_device_str = str(expected_platform_fp["resolved_device"])
    if eval_device_str.startswith("cuda"):
        eval_device_str = "cuda"

    for arm in arms:
        compact_store[arm] = {}
        eval_meta_ledgers[arm] = {}
        spec = EXP05_ARM_SPECS[arm]
        for s in seeds:
            ctrl_p = Path(inputs_info["seed_assets"][int(s)]["latest_ckpt"]["path"])
            ctrl_sha = inputs_info["seed_assets"][int(s)]["latest_ckpt"]["sha256"]
            v09_p = Path(inputs_info["seed_assets"][int(s)]["v009_ckpt"]["path"])
            cap_p = detreg_ckpt_p if spec["model_type"] == "coevo_detreg" else f0_p
            cap_sha = detreg_ckpt_sha if spec["model_type"] == "coevo_detreg" else f0_sha
            if cap_p is None or cap_sha is None:
                raise FileNotFoundError(f"aggregate 缺少 {arm} 所需能力模型权重")

            dec_cfg, _, eff_res_sha = build_arm_decision_config(
                arm,
                f0_path=f0_p,
                detreg_path=detreg_ckpt_p,
                v009_path=v09_p,
                device=eval_device_str,
                gpu_sync_timing=(eval_device_str == "cuda"),
                record_candidate_diagnostics=True,
            )
            exp_binding = build_eval_extra_binding(
                arm=arm,
                seed=int(s),
                dec_cfg=dec_cfg,
                controller_ckpt_sha256=ctrl_sha,
                capability_ckpt_sha256=cap_sha,
                effective_residual_sha256=eff_res_sha,
                code_sha256=code_sha,
                data_sha256=manifest["data_sha256"],
                platform_fp=expected_platform_fp,
            )
            eval_dir = out_root / "eval" / arm / f"seed_{int(s)}"
            recs, meta = load_verified_arm_eval_readonly(
                arm_name=arm,
                seed=int(s),
                eval_dir=eval_dir,
                expected_manifest_sha=manifest_sha,
                expected_controller_sha=ctrl_sha,
                expected_capability_sha=cap_sha,
                scene_bindings=scene_bindings,
                expected_extra_binding=exp_binding,
            )
            assert_platform_compatible(
                expected_platform_fp,
                meta["runtime_env_fingerprint"],
                label=f"agg_platform[{arm},s={s}]",
            )
            compact_store[arm][int(s)] = {
                "iid_confirm_320": [_compact_episode(r, is_continual=False) for r in recs["iid_confirm_320"]],
                "continual_dynamic": [_compact_episode(r, is_continual=True) for r in recs["continual_dynamic"]],
            }
            eval_meta_ledgers[arm][f"seed_{int(s)}"] = {
                "wall_seconds": meta.get("wall_seconds"),
                "iid_episodes_sha256": meta.get("iid_episodes_sha256"),
                "continual_episodes_sha256": meta.get("continual_episodes_sha256"),
                "extra_binding": meta.get("extra_binding"),
            }
            # 立即释放当前臂原始 episodes，确保内存不堆积
            del recs, meta
            gc.collect()

    arm_summaries = {arm: summarize_arm_compact(compact_store[arm], seeds) for arm in arms}

    paired_comparisons: dict[str, Any] = {}
    for pid, a1, a2 in EXP05_PRESPECIFIED_PAIRS:
        if a1 in compact_store and a2 in compact_store:
            paired_comparisons[pid] = compute_paired_compact(
                compact_store[a1],
                compact_store[a2],
                seeds,
                label_first=a1,
                label_second=a2,
            )

    interaction_effect = None
    if "main_capflow" in paired_comparisons and "supp_alt_greedy_f0_vs_det" in paired_comparisons:
        interaction_effect = compute_interaction_effect(
            paired_comparisons["main_capflow"],
            paired_comparisons["supp_alt_greedy_f0_vs_det"],
            seeds,
        )

    additive_check = None
    if (
        "supp_full_replacement" in paired_comparisons
        and "supp_residual_route" in paired_comparisons
        and "main_capflow" in paired_comparisons
    ):
        additive_check = verify_exp05_additive_identity(
            paired_comparisons["supp_full_replacement"],
            paired_comparisons["supp_residual_route"],
            paired_comparisons["main_capflow"],
        )

    # 汇总评估覆盖计数（正式阶段强校验 18 单元 = 5,760 独立 + 1,440 连续 = 7,200 航次）
    total_iid_voyages = sum(len(compact_store[a][s]["iid_confirm_320"]) for a in arms for s in seeds)
    total_cont_voyages = sum(len(compact_store[a][s]["continual_dynamic"]) for a in arms for s in seeds)
    if not smoke:
        if len(arms) != 6 or len(seeds) != 3 or total_iid_voyages != 5760 or total_cont_voyages != 1440:
            raise RuntimeError(
                f"正式聚合航次覆盖异常：units={len(arms)}x{len(seeds)}, "
                f"iid={total_iid_voyages} (预期 5760), continual={total_cont_voyages} (预期 1440)"
            )

    eval_dispatch_summary = None
    disp_p = out_root / "status" / "eval_dispatch_summary.json"
    if disp_p.is_file():
        try:
            eval_dispatch_summary = json.loads(disp_p.read_text(encoding="utf-8"))
        except Exception:
            eval_dispatch_summary = None

    report = {
        "experiment_id": "exp05_capflow_caproute_ablation",
        "run_id": manifest["run_id"],
        "manifest_sha256": manifest_sha,
        "smoke": bool(smoke),
        "safestep_enabled": False,
        "seeds": [int(s) for s in seeds],
        "arms": list(arms),
        "platform_signature": static_platform_signature(expected_platform_fp),
        "eval_dispatch_summary": eval_dispatch_summary,
        "coverage": {
            "num_arm_seed_units": len(arms) * len(seeds),
            "total_iid_voyages": int(total_iid_voyages),
            "total_continual_voyages": int(total_cont_voyages),
            "total_voyages": int(total_iid_voyages + total_cont_voyages),
        },
        "eval_meta_ledgers": eval_meta_ledgers,
        "arm_summaries": arm_summaries,
        "paired_comparisons": paired_comparisons,
        "interaction_effect": interaction_effect,
        "additive_identity_check": additive_check,
        "d0_holdout_diagnostics": d0_holdout_diag,
        "detreg_formal_summary": (
            {k: v for k, v in detreg_formal_summary.items() if k != "train_log"}
            if detreg_formal_summary is not None
            else None
        ),
        "aggregate_wall_seconds": float(time.perf_counter() - t0),
    }

    rep_dir = out_root / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_json = rep_dir / "exp05_report.json"
    rep_md = rep_dir / "exp05_summary.md"
    atomic_write_json(rep_json, report)
    rep_sha = sha256_file(rep_json)
    atomic_write_text(rep_dir / "exp05_report.sha256", f"{rep_sha}  {rep_json.name}\n")
    md_text = render_exp05_markdown(report)
    atomic_write_text(rep_md, md_text)

    if drive_root is not None:
        sync_batch_to_drive_atomic(
            rep_dir,
            Path(drive_root) / "reports",
            batch_meta={"stage": "reports", "manifest_sha256": manifest_sha},
            exclude_dirs=_DRIVE_SYNC_EXCLUDE,
        )
    print(
        f"[Aggregate] Written {rep_json} (iid={total_iid_voyages}, cont={total_cont_voyages}, "
        f"wall={report['aggregate_wall_seconds']:.2f}s)",
        flush=True,
    )
    return report


def run_exp05(
    *,
    mode: str,
    input_root: str | Path = ".",
    input_manifest: str | Path | None = None,
    expected_input_manifest_sha: str | None = None,
    output_root: str | Path,
    drive_root: str | Path | None = None,
    run_id: str | None = None,
    seeds: list[int] | tuple[int, ...] = EXP05_SEEDS,
    arms: list[str] | tuple[str, ...] = EXP05_ARMS,
    single_arm: str | None = None,
    single_seed: int | None = None,
    device: str = "cuda",
    detreg_epochs: int = 60,
    detreg_batch_size: int = 256,
    smoke: bool = False,
    resume: bool = False,
    expected_git_sha: str | None = None,
    verified_smoke_dir: str | Path | None = None,
    eval_workers: int = 1,
    min_ram_mib: float = DEFAULT_MIN_RAM_AVAIL_MIB,
    min_vram_mib: float = DEFAULT_MIN_VRAM_FREE_MIB,
    min_disk_mib: float = DEFAULT_MIN_DISK_FREE_MIB,
) -> dict[str, Any]:
    """实验 5 统一调度入口（训练与汇总严格单进程串行，评估支持受控 --eval-workers 独立子进程并行、T4 门禁与 Drive 恢复）。"""
    out_p = Path(output_root).resolve()
    in_p = Path(input_root).resolve()
    in_mf_p = Path(input_manifest).resolve() if input_manifest is not None else None
    dr_p = Path(os.path.abspath(str(drive_root))) if drive_root is not None else None
    vsd_p = Path(verified_smoke_dir).resolve() if verified_smoke_dir is not None else None

    seed_seq = [int(s) for s in seeds]
    arm_seq = [str(a) for a in arms]
    for a in arm_seq:
        if a not in EXP05_ARM_SPECS:
            raise ValueError(f"未知实验组别：{a!r}")

    eff_smoke = bool(smoke or mode == "smoke")
    if eff_smoke:
        formal_archive_res = project_path(DEFAULT_FORMAL_LOCAL_ARCHIVE_BASE).resolve()
        try:
            out_p.relative_to(formal_archive_res)
            raise ValueError(f"--smoke 严禁写入正式归档目录 {formal_archive_res}，请指定隔离目录")
        except ValueError as exc:
            if "严禁写入" in str(exc):
                raise

    eff_epochs = min(2, int(detreg_epochs)) if eff_smoke else int(detreg_epochs)
    eff_bsz = int(detreg_batch_size)
    _enforce_formal_cli_contracts(
        mode=mode,
        smoke=eff_smoke,
        resume=resume,
        seeds=seed_seq,
        arms=arm_seq,
        detreg_epochs=eff_epochs,
        detreg_batch_size=eff_bsz,
        input_manifest=in_mf_p,
        expected_input_manifest_sha=expected_input_manifest_sha,
        expected_git_sha=expected_git_sha,
        drive_root=dr_p,
        verified_smoke_dir=vsd_p,
        eval_workers=int(eval_workers),
    )
    eff_run_id = run_id or f"exp05_{'smoke_' if eff_smoke else ''}{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%SZ')}"

    if mode == "export_config":
        cfg = build_exp05_config(seeds=seed_seq, arms=arm_seq, detreg_epochs=eff_epochs, detreg_batch_size=eff_bsz, smoke=eff_smoke)
        out_p.mkdir(parents=True, exist_ok=True)
        cfg_path = out_p / "exp05_config.json"
        atomic_write_json(cfg_path, cfg)
        cfg_sha = sha256_file(cfg_path)
        atomic_write_text(out_p / "exp05_config.sha256", f"{cfg_sha}  {cfg_path.name}\n")
        return {"config_path": str(cfg_path), "config_sha256": cfg_sha, "config": cfg}

    if mode == "preflight":
        return _run_preflight(
            input_root=in_p,
            input_manifest=in_mf_p,
            expected_input_manifest_sha=expected_input_manifest_sha,
            out_root=out_p,
            drive_root=dr_p,
            seeds=seed_seq,
            device=device,
            smoke=eff_smoke,
            expected_git_sha=expected_git_sha,
            min_ram_mib=min_ram_mib,
            min_vram_mib=min_vram_mib,
            min_disk_mib=min_disk_mib,
        )

    if mode == "aggregate":
        if resume and dr_p is not None:
            restore_exp05_from_drive_if_needed(out_p, dr_p, arms=arm_seq, seeds=seed_seq)
        return run_streaming_aggregate(
            input_root=in_p,
            input_manifest=in_mf_p,
            expected_input_manifest_sha=expected_input_manifest_sha,
            out_root=out_p,
            drive_root=dr_p,
            arms=arm_seq,
            seeds=seed_seq,
            smoke=eff_smoke,
            expected_run_id=run_id,
            expected_git_sha=expected_git_sha,
        )

    # 其余训练/评估/编排模式均持有运行目录内核原子锁，杜绝并发重叠
    with RunDirectoryLock(out_p, run_id=eff_run_id, stage=mode) as lock:
        if mode == "eval_unit":
            if single_arm is None or single_seed is None:
                raise ValueError("--mode eval_unit 必须指定 --arm 与 --seed")
            if not eff_smoke:
                _, pf_chk = enforce_formal_t4_gate(device, smoke=False, stage_name="eval_unit_precheck")
                gi_chk = collect_git_info(require_clean_formal=True, expected_sha=expected_git_sha)
                _verify_prerequisite_smoke(
                    vsd_p,
                    expected_code_sha=collect_code_sha256(),
                    expected_git_head=gi_chk.get("head"),
                    expected_input_manifest_sha=expected_input_manifest_sha,
                    platform_fp=pf_chk,
                    requested_eval_workers=1,
                )
            return _run_eval_unit(
                arm=str(single_arm),
                seed=int(single_seed),
                input_root=in_p,
                input_manifest=in_mf_p,
                expected_input_manifest_sha=expected_input_manifest_sha,
                out_root=out_p,
                drive_root=dr_p,
                run_id=run_id,
                device=device,
                smoke=eff_smoke,
                resume=resume,
                expected_git_sha=expected_git_sha,
                detreg_epochs=eff_epochs,
                detreg_batch_size=eff_bsz,
                min_ram_mib=min_ram_mib,
                min_vram_mib=min_vram_mib,
                min_disk_mib=min_disk_mib,
            )

        if mode in ("train_detreg_temp", "train_detreg_formal", "d0_holdout_diag"):
            dev, platform_fp = enforce_formal_t4_gate(device, smoke=eff_smoke, stage_name=mode)
            git_info = collect_git_info(require_clean_formal=(not eff_smoke), expected_sha=expected_git_sha)
            code_sha = collect_code_sha256()
            if not eff_smoke:
                _verify_prerequisite_smoke(
                    vsd_p,
                    expected_code_sha=code_sha,
                    expected_git_head=git_info.get("head"),
                    expected_input_manifest_sha=expected_input_manifest_sha,
                    platform_fp=platform_fp,
                    requested_eval_workers=1,
                )
            if resume and dr_p is not None:
                restore_exp05_from_drive_if_needed(out_p, dr_p, arms=[], seeds=[])
            mapper = build_input_mapper(in_p, in_mf_p, expected_input_manifest_sha=expected_input_manifest_sha)
            inputs_info = verify_exp05_inputs(mapper, seeds=seed_seq)
            scene_bindings = (
                _create_smoke_eval_suite(out_p / "_smoke_scenes", Path(inputs_info["protocol_files"]["val_dynamic_8"]["path"]))
                if eff_smoke
                else inputs_info["scene_bindings"]
            )
            expected_data_sha = {
                "d0_npz": inputs_info["protocol_files"]["d0_npz"]["sha256"],
                "d0_splits": inputs_info["protocol_files"]["d0_splits"]["sha256"],
                "phase3b_manifest": scene_bindings.get("phase3b_manifest_sha256"),
                "iid_confirm_320": scene_bindings["iid_confirm_320"]["sha256"],
                "continual_tracks": {t["track_id"]: t["sha256"] for t in scene_bindings["continual_dynamic"]["tracks"]},
            }
            manifest, manifest_sha, _ = _load_and_verify_existing_manifest(
                out_root=out_p,
                expected_smoke=eff_smoke,
                expected_run_id=run_id,
                expected_code_sha=code_sha,
                expected_git_info=git_info,
                inputs_info=inputs_info,
                expected_data_sha=expected_data_sha,
                platform_fp=platform_fp,
                label=mode,
            )
            d0_p = Path(inputs_info["protocol_files"]["d0_npz"]["path"])
            sp_p = Path(inputs_info["protocol_files"]["d0_splits"]["path"])
            f0_p = Path(inputs_info["protocol_files"]["f0_ckpt"]["path"])

            try:
                if mode == "train_detreg_temp":
                    return run_detreg_temp_calibration(
                        d0_npz_path=d0_p,
                        splits_json_path=sp_p,
                        f0_ckpt_path=f0_p,
                        stage_dir=out_p / "detreg" / "temp_calib",
                        manifest_sha=manifest_sha,
                        code_sha=code_sha,
                        device=str(dev),
                        epochs=eff_epochs,
                        batch_size=eff_bsz,
                        smoke=eff_smoke,
                        resume=resume,
                        expected_platform_fp=manifest["platform_fingerprint"],
                        drive_stage_dir=(dr_p / "detreg" / "temp_calib") if dr_p else None,
                        min_ram_mib=min_ram_mib,
                        min_vram_mib=min_vram_mib,
                        min_disk_mib=min_disk_mib,
                    )
                if mode == "train_detreg_formal":
                    return run_detreg_formal_training(
                        d0_npz_path=d0_p,
                        splits_json_path=sp_p,
                        f0_ckpt_path=f0_p,
                        temp_calib_done_path=out_p / "detreg" / "temp_calib" / "temp_calib_done.json",
                        stage_dir=out_p / "detreg" / "formal",
                        manifest_sha=manifest_sha,
                        code_sha=code_sha,
                        device=str(dev),
                        epochs=eff_epochs,
                        batch_size=eff_bsz,
                        smoke=eff_smoke,
                        resume=resume,
                        expected_platform_fp=manifest["platform_fingerprint"],
                        drive_stage_dir=(dr_p / "detreg" / "formal") if dr_p else None,
                        min_ram_mib=min_ram_mib,
                        min_vram_mib=min_vram_mib,
                        min_disk_mib=min_disk_mib,
                    )
                return run_d0_holdout_diagnostics(
                    d0_npz_path=d0_p,
                    splits_json_path=sp_p,
                    f0_ckpt_path=f0_p,
                    detreg_ckpt_path=out_p / "detreg" / "formal" / "coevo_detreg.pt",
                    stage_dir=out_p / "detreg" / "d0_holdout_diag",
                    manifest_sha=manifest_sha,
                    code_sha=code_sha,
                    device=str(dev),
                    smoke=eff_smoke,
                    resume=resume,
                    expected_platform_fp=manifest["platform_fingerprint"],
                    drive_stage_dir=(dr_p / "detreg" / "d0_holdout_diag") if dr_p else None,
                    min_ram_mib=min_ram_mib,
                    min_vram_mib=min_vram_mib,
                    min_disk_mib=min_disk_mib,
                )
            except (InsufficientResourceError, torch.cuda.OutOfMemoryError, MemoryError) as exc:
                release_memory(dev)
                _record_pause_or_oom(out_p, dr_p, stage=mode, exc=exc)
                raise

        # 高层编排模式：train_detreg / eval / all / smoke
        dev, platform_fp = enforce_formal_t4_gate(device, smoke=eff_smoke, stage_name=mode)
        git_info = collect_git_info(require_clean_formal=(not eff_smoke), expected_sha=expected_git_sha)
        code_sha = collect_code_sha256()
        if not eff_smoke:
            req_w = int(eval_workers) if mode in ("eval", "all") else 1
            _verify_prerequisite_smoke(
                vsd_p,
                expected_code_sha=code_sha,
                expected_git_head=git_info.get("head"),
                expected_input_manifest_sha=expected_input_manifest_sha,
                platform_fp=platform_fp,
                requested_eval_workers=req_w,
            )

        if resume and dr_p is not None:
            restore_exp05_from_drive_if_needed(out_p, dr_p, arms=arm_seq, seeds=seed_seq)

        if dr_p is not None:
            _validate_drive_root_mount_and_overwrite(
                dr_p,
                require_drive=(not eff_smoke),
                allow_existing=resume,
                label=mode,
            )

        mapper = build_input_mapper(in_p, in_mf_p, expected_input_manifest_sha=expected_input_manifest_sha)
        inputs_info = verify_exp05_inputs(mapper, seeds=seed_seq)
        scene_bindings = (
            _create_smoke_eval_suite(out_p / "_smoke_scenes", Path(inputs_info["protocol_files"]["val_dynamic_8"]["path"]))
            if eff_smoke
            else inputs_info["scene_bindings"]
        )
        cfg = build_exp05_config(
            seeds=seed_seq,
            arms=arm_seq,
            detreg_epochs=eff_epochs,
            detreg_batch_size=eff_bsz,
            smoke=eff_smoke,
        )
        manifest, manifest_sha, cfg_sha = _init_or_verify_run_manifest(
            out_root=out_p,
            drive_root=dr_p,
            run_id=eff_run_id,
            config=cfg,
            inputs_info=inputs_info,
            scene_bindings=scene_bindings,
            code_sha=code_sha,
            git_info=git_info,
            platform_fp=platform_fp,
            resume=resume,
            smoke=eff_smoke,
        )
        eff_run_id = str(manifest["run_id"])
        # 释放编排器自身非必要对象，由顺序独立子进程逐阶段执行并退出释放
        del mapper, inputs_info, scene_bindings
        release_memory(dev)

        def _common_child_flags() -> list[str]:
            flags = [
                "--input-root",
                str(in_p),
                "--output-root",
                str(out_p),
                "--run-id",
                eff_run_id,
                "--device",
                str(device),
                "--detreg-epochs",
                str(eff_epochs),
                "--detreg-batch-size",
                str(eff_bsz),
                "--min-ram-mib",
                str(min_ram_mib),
                "--min-vram-mib",
                str(min_vram_mib),
                "--min-disk-mib",
                str(min_disk_mib),
                "--seeds",
                *[str(s) for s in seed_seq],
                "--arms",
                *arm_seq,
            ]
            if in_mf_p is not None:
                flags.extend(["--input-manifest", str(in_mf_p)])
            if expected_input_manifest_sha:
                flags.extend(["--expected-input-manifest-sha", str(expected_input_manifest_sha)])
            if dr_p is not None:
                flags.extend(["--drive-root", str(dr_p)])
            if expected_git_sha:
                flags.extend(["--expected-git-sha", str(expected_git_sha)])
            if vsd_p is not None:
                flags.extend(["--verified-smoke-dir", str(vsd_p)])
            if eff_smoke:
                flags.append("--smoke")
            if resume:
                flags.append("--resume")
            return flags

        common_flags = _common_child_flags()

        if mode in ("train_detreg", "all", "smoke"):
            if mode in ("all", "smoke"):
                _spawn_child_stage(["--mode", "preflight", *common_flags], lock=lock)
            for sub_stage in ("train_detreg_temp", "train_detreg_formal", "d0_holdout_diag"):
                _spawn_child_stage(["--mode", sub_stage, *common_flags], lock=lock)

        eval_dispatch_summary: dict[str, Any] | None = None
        if mode in ("eval", "all", "smoke"):
            units = [(arm, int(s)) for arm in arm_seq for s in seed_seq]
            eval_dispatch_summary = _run_eval_units_parallel(
                units,
                common_flags=common_flags,
                lock=lock,
                out_root=out_p,
                drive_root=dr_p,
                device=dev,
                eval_workers=int(eval_workers),
                min_ram_mib=min_ram_mib,
                min_vram_mib=min_vram_mib,
                min_disk_mib=min_disk_mib,
            )

        if mode in ("all", "smoke"):
            _spawn_child_stage(["--mode", "aggregate", *common_flags], lock=lock)
            rep_p = out_p / "reports" / "exp05_report.json"
            rep_obj = json.loads(rep_p.read_text(encoding="utf-8"))
            if eff_smoke:
                # 汇总全部阶段与 15 点评估峰值资源（仅凭真实模型计算区间授予并发度，绝不凭缓存恢复提升上限或覆盖原始证据）
                sv_p = out_p / "smoke_verified.json"
                sv_sha_p = out_p / "smoke_verified.sha256"
                prev_sv: dict[str, Any] | None = None
                if resume and sv_p.is_file() and sv_sha_p.is_file():
                    try:
                        _verify_sidecar_sha256(sv_p, sv_sha_p, label="prev_smoke_verified")
                        cand_sv = json.loads(sv_p.read_text(encoding="utf-8"))
                        if (
                            cand_sv.get("manifest_sha256") == manifest_sha
                            and cand_sv.get("code_sha256_digest") == _canonical_json_sha256(code_sha)
                        ):
                            assert_platform_compatible(
                                cand_sv["platform_fingerprint"], platform_fp, label="prev_smoke_platform"
                            )
                            prev_sv = cand_sv
                    except Exception:
                        prev_sv = None

                computed_this_run = list((eval_dispatch_summary or {}).get("units_computed_this_run") or [])
                if (len(computed_this_run) == 0) and prev_sv is not None:
                    # 纯缓存命中恢复：原样保留既有真实评估验证结果，不覆盖资源峰值、不提升并发上限
                    rep_obj["smoke_verified"] = prev_sv
                    return rep_obj

                stage_res: dict[str, Any] = {}
                for lbl, rp in (
                    ("temp_calib", out_p / "detreg" / "temp_calib" / "temp_calib_done.json"),
                    ("formal_detreg", out_p / "detreg" / "formal" / "detreg_formal_done.json"),
                    ("d0_holdout_diag", out_p / "detreg" / "d0_holdout_diag" / "d0_holdout_diag_done.json"),
                ):
                    if rp.is_file():
                        stage_res[lbl] = json.loads(rp.read_text(encoding="utf-8")).get("resource_summary")
                for arm in arm_seq:
                    for s in seed_seq:
                        erp = out_p / "eval" / arm / f"seed_{s}" / "resource_summary.json"
                        if erp.is_file():
                            stage_res[f"eval_{arm}_s{s}"] = json.loads(erp.read_text(encoding="utf-8"))
                # 仅当本轮确有真实模型计算时，才把并发调度采样纳入资源峰值汇总
                if eval_dispatch_summary is not None and len(computed_this_run) > 0:
                    stage_res["eval_concurrent_dispatch"] = eval_dispatch_summary

                def _agg_stat(key: str, fn) -> float | None:
                    vals = [float(v[key]) for v in stage_res.values() if isinstance(v, dict) and v.get(key) is not None]
                    return fn(vals) if vals else None

                # 严格依据全单元真实 evaluate_suite 区间扫描线 + 实时活跃计算标记授予并发度（绝不按已启动进程数放行）
                obs_compute_workers = int((eval_dispatch_summary or {}).get("observed_max_concurrent_compute_workers", 0))
                if obs_compute_workers <= 0:
                    # 兜底：若无记录的区间则仅授予 1（串行）
                    verified_workers = 1
                else:
                    verified_workers = max(1, min(int(eval_workers), obs_compute_workers))
                if prev_sv is not None:
                    verified_workers = max(int(prev_sv.get("verified_eval_workers", 1)), verified_workers)

                smoke_verified = {
                    "status": "passed",
                    "smoke": True,
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "run_id": eff_run_id,
                    "manifest_sha256": manifest_sha,
                    "report_sha256": sha256_file(rep_p),
                    "git_head": git_info.get("head"),
                    "code_sha256_digest": _canonical_json_sha256(code_sha),
                    "input_manifest_sha256": (manifest.get("input_bundle") or {}).get("input_manifest_sha256"),
                    "platform_fingerprint": platform_fp,
                    "platform_signature": static_platform_signature(platform_fp),
                    "max_scale_15_verified": "scale_dynamic_15" in rep_obj["arm_summaries"][arm_seq[0]]["by_scene"],
                    "requested_eval_workers": int(eval_workers),
                    "observed_max_concurrent_workers": obs_compute_workers,
                    "observed_max_concurrent_compute_workers": obs_compute_workers,
                    "verified_eval_workers": verified_workers,
                    "eval_dispatch_summary": eval_dispatch_summary,
                    "overall_resource_peaks": {
                        "peak_rss_mib": _agg_stat("peak_rss_mib", max),
                        "peak_concurrent_total_rss_mib": (
                            (eval_dispatch_summary or {}).get("peak_concurrent_total_rss_mib")
                            if len(computed_this_run) > 0
                            else (prev_sv.get("overall_resource_peaks", {}).get("peak_concurrent_total_rss_mib") if prev_sv else None)
                        ),
                        "min_host_mem_available_mib": _agg_stat("min_host_mem_available_mib", min),
                        "min_cgroup_mem_available_mib": _agg_stat("min_cgroup_mem_available_mib", min),
                        "min_effective_mem_available_mib": _agg_stat("min_effective_mem_available_mib", min),
                        "peak_cuda_allocated_mib": _agg_stat("peak_cuda_allocated_mib", max),
                        "peak_cuda_reserved_mib": _agg_stat("peak_cuda_reserved_mib", max),
                        "min_cuda_free_mib": _agg_stat("min_cuda_free_mib", min),
                        "cuda_total_mib": _agg_stat("cuda_total_mib", max),
                    },
                    "per_stage_resource_peaks": {
                        k: {sk: sv for sk, sv in v.items() if sk != "samples"}
                        for k, v in stage_res.items()
                        if isinstance(v, dict)
                    },
                }
                atomic_write_json(sv_p, smoke_verified)
                sv_sha = sha256_file(sv_p)
                atomic_write_text(sv_sha_p, f"{sv_sha}  {sv_p.name}\n")
                rep_obj["smoke_verified"] = smoke_verified
            return rep_obj

        return {
            "mode": mode,
            "run_id": eff_run_id,
            "manifest_sha256": manifest_sha,
            "config_sha256": cfg_sha,
            "output_root": str(out_p),
            "status": "completed",
        }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="实验 5（CapFlow 与 CapRoute 3×2 消融）统一编排与流式汇总入口")
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "export_config",
            "preflight",
            "smoke",
            "train_detreg_temp",
            "train_detreg_formal",
            "d0_holdout_diag",
            "train_detreg",
            "eval_unit",
            "eval",
            "aggregate",
            "all",
        ),
    )
    parser.add_argument("--input-root", default=".")
    parser.add_argument("--input-manifest", default=None)
    parser.add_argument("--expected-input-manifest-sha", default=None)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(EXP05_SEEDS))
    parser.add_argument("--arms", nargs="+", default=list(EXP05_ARMS))
    parser.add_argument("--arm", default=None, help="仅 --mode eval_unit 使用")
    parser.add_argument("--seed", type=int, default=None, help="仅 --mode eval_unit 使用")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--detreg-epochs", type=int, default=60)
    parser.add_argument("--detreg-batch-size", type=int, default=256)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--expected-git-sha", default=None)
    parser.add_argument("--verified-smoke-dir", default=None)
    parser.add_argument("--eval-workers", type=int, default=1, help="评估阶段独立 (arm, seed) 子进程并行数（默认 1，最大 8；需 <= 前置冒烟实测并发度）")
    parser.add_argument("--min-ram-mib", type=float, default=DEFAULT_MIN_RAM_AVAIL_MIB)
    parser.add_argument("--min-vram-mib", type=float, default=DEFAULT_MIN_VRAM_FREE_MIB)
    parser.add_argument("--min-disk-mib", type=float, default=DEFAULT_MIN_DISK_FREE_MIB)
    args = parser.parse_args(argv)

    run_exp05(
        mode=args.mode,
        input_root=args.input_root,
        input_manifest=args.input_manifest,
        expected_input_manifest_sha=args.expected_input_manifest_sha,
        output_root=args.output_root,
        drive_root=args.drive_root,
        run_id=args.run_id,
        seeds=args.seeds,
        arms=args.arms,
        single_arm=args.arm,
        single_seed=args.seed,
        device=args.device,
        detreg_epochs=args.detreg_epochs,
        detreg_batch_size=args.detreg_batch_size,
        smoke=args.smoke,
        resume=args.resume,
        expected_git_sha=args.expected_git_sha,
        verified_smoke_dir=args.verified_smoke_dir,
        eval_workers=args.eval_workers,
        min_ram_mib=args.min_ram_mib,
        min_vram_mib=args.min_vram_mib,
        min_disk_mib=args.min_disk_mib,
    )


if __name__ == "__main__":
    main()
