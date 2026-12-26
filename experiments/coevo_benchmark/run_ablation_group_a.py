"""最小消融实验（w/o SafeStep）A 组全流程执行脚本（对应 experiments/AblationDesign.md）。

核心设计约束与审计纪律（AbalationExp 分支）：
  1. 全程 SafeStep（RH-MPR）关闭：训练、中点航段采集、周期验证与最终评估均不挂接动作修正器；
  2. 纯净初始能力模型 F0：固定使用 Results/coevo_experiments/fair_v2/models/r0/coevo_cfm.pt
     （由 Stage 1 pretrain_base 采集的 d0_nominal_24k.npz 训练，不含旧 Dream r1 数据）；
  3. 严格 1M 同预算分叉训练架构（按微调种子 s ∈ {0, 1, 2} 独立闭环）：
     - 前 50 万步（共享主干 shared_500k）：从 Stage 1 pretrain_base（actor_only）出发，在 F0 + CapRoute 引导下
       训练至 500,000 步（精确 237,500 次 Critic 更新），结清 pending_updates 后完整保存可分叉训练态
       （weights + optimizers + 500k ReplayBuffer + 3 套独立 RNG + trainer 状态），供 A 组与未来 E/F 组原样分叉；
     - 中点能力刷新（midpoint_f1）：用 shared_500k 末点 TD3 权重按 collect_legs.py 同分布采集 24,000 条动态航段
       （独立无重叠种子段 1,500,000 + s * 20,000，采集后强制审计全部真实 episode_id 与历史/验证/测试/confirm_v3_600k
       零重叠），从零按严格 4-way 整回合划分训练本种子专属 F1^(s)（记录完整指纹与 splits.json，供未来 DetReg 对齐）；
     - 后 50 万步（A 组分叉 branch_a_1m）：从 shared_500k 完整续训态恢复（严禁重新 actor_only 或二次预热），
       以统一后半程环境种子（seed + 5000）重建 ParallelVecEnv 并核验全部 worker 真实加载 F1^(s)，续训至
       1,000,000 步（精确 487,500 次 Critic 更新），明确记录中点统一重置环境与旧 G 组连续训练的差异，不声称逐物理状态连续；
  4. 最终评估（仅评 A 组，使用 1M 末点 latest.pt）：
     - 严格绑定 Phase 3B confirm_v3_600k 的全部 11 份原始场景文件 SHA256 与 (case_id, seed, track_id) 精确对齐；
     - 按 AblationDesign.md 汇总 3 种子均值 ± 样本标准差（CF-SR, CR, Dmg, PL, EC 及补充指标 SR, PAR, PT, Sm, IT/dec）；
     - --smoke 模式完全隔离在临时/自定义目录中运行，绝不触碰 confirm_v3_600k 或正式产物目录。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import torch

from Decision.coevo.selector import clear_model_cache
from Env.env import ENV_PHYSICS_VERSION
from Env.vec_env import compute_worker_seed
from evaluator import evaluate_suite
from experiments.coevo_benchmark.collect_legs import collect_leg_dataset
from experiments.coevo_benchmark.eval_coevo import make_coevo_decision_config
from experiments.coevo_benchmark.eval_harness import DEFAULT_SUITE_ROOT, resolve_suite_paths
from experiments.coevo_benchmark.run_phase1_ecs_control import (
    DEFAULT_PRETRAIN_CKPT,
    PHASE1B_TRAINING_SPEC,
    REWARD_PROFILES_PHASE1B,
    _inspect_trained_run_accounting,
)
from experiments.coevo_benchmark.run_phase3a_multiseed_train import (
    EXPECTED_PRETRAIN_BASE_SHA256,
    PHASE3A_SEEDS,
    _expected_critic_updates_exact,
    _stable_training_runtime_fingerprint,
)
from experiments.coevo_benchmark.run_phase3b_confirmation import (
    CONFIRM_V3_CONTINUAL_OCEAN_SEED_BASE,
    CONFIRM_V3_CONTINUAL_RESET_SEED_BASE,
    CONFIRM_V3_DETOUR_ATTEMPT_SEED_BASE,
    CONFIRM_V3_IID_DRAW_SEED,
    CONFIRM_V3_IID_OCEAN_SEED_BASE,
    CONFIRM_V3_IID_RESET_SEED_BASE,
    CONFIRM_V3_STRUCTURED_LAYOUT_SEED_BASE,
    CONFIRM_V3_STRUCTURED_OCEAN_SEED_BASE,
    DEFAULT_CONFIRM_V3_SCENE_ROOT,
    DEFAULT_PHASE3B_OUT_ROOT,
)
from experiments.coevo_benchmark.run_step2b_holdout import sha256_file
from experiments.coevo_benchmark.run_step3a_orthogonal import collect_runtime_env_fingerprint
from experiments.coevo_benchmark.run_step4_confirmation import (
    CONFIRM_CONTINUAL_OCEAN_SEED_BASE,
    CONFIRM_CONTINUAL_RESET_SEED_BASE,
    CONFIRM_IID_DRAW_SEED,
    CONFIRM_IID_OCEAN_SEED_BASE,
    CONFIRM_IID_RESET_SEED_BASE,
)
from experiments.coevo_benchmark.train_capability import train_capability_model
from experiments.dynamic_benchmark.run_baselines import _base_td3_algorithm
from experiments.dynamic_benchmark.seed_registry import (
    DYNAMIC_SEED_RANGES,
    seed_list,
    validate_worker_seeds,
)
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, load_checkpoint, project_path, resolve_device, write_json
from trainer import train as run_trainer

DEFAULT_ABLATION_OUT_ROOT = "Results/coevo_experiments/ablation_wosafestep"
DEFAULT_ABLATION_SMOKE_OUT_ROOT = "Results/coevo_experiments/ablation_wosafestep_smoke"
DEFAULT_PURE_F0_CKPT = "Results/coevo_experiments/fair_v2/models/r0/coevo_cfm.pt"
DEFAULT_PURE_D0_DATASET = "Results/coevo_experiments/fair_v2/datasets/d0_nominal_24k.npz"

EXPECTED_PURE_F0_SHA256 = "fe3dd4f51e9b767108b731aa13f7403bf0fac13b4a89c542562b10305df936a4"
EXPECTED_PURE_D0_SHA256 = "2ce4b59737a2fa11b191a355badf679d24ea3ab3f2ec94c21d5c5d89e3bd1874"
EXPECTED_PHASE3B_MANIFEST_SHA256 = "f2555f3387f3f1c0d82ea6133efc4c7977fe542e6af1e64508513e91887b23bb"

SHARED_MIDPOINT_STEPS = 500_000
FULL_BUDGET_STEPS = 1_000_000
POST_BRANCH_ENV_SEED_OFFSET = 5000
MIDPOINT_D1_NUM_LEGS = 24_000
MIDPOINT_D1_SEED_BASE = 1_500_000
MIDPOINT_D1_SEED_STRIDE_PER_SEED = 20_000
MIDPOINT_F1_EPOCHS = 60
MIDPOINT_F1_BATCH_SIZE = 256
MIDPOINT_F1_LR = 1e-3

IID_CATEGORIES_ORDER: tuple[str, ...] = (
    "random_dynamic_8",
    "structured_dynamic_8",
    "scale_dynamic_10",
    "scale_dynamic_12",
    "scale_dynamic_15",
    "ood_dynamic_8",
)

GROUP_A_CORE_DEPENDENCY_FILES: tuple[str, ...] = (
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
    "experiments/coevo_benchmark/collect_legs.py",
    "experiments/coevo_benchmark/train_capability.py",
    "experiments/coevo_benchmark/run_ablation_group_a.py",
)


def _git_info() -> dict[str, Any]:
    root = project_path(".")
    def _run(args: list[str]) -> str:
        res = subprocess.run(args, cwd=root, capture_output=True, text=True)
        return res.stdout.strip() if res.returncode == 0 else ""

    return {
        "branch": _run(["git", "branch", "--show-current"]),
        "head": _run(["git", "rev-parse", "HEAD"]),
        "status_short": _run(["git", "status", "--short"]),
    }


def _collect_forbidden_d1_seeds(
    d0_dataset_path: Path | None,
    phase3b_scene_manifest: dict[str, Any] | None,
) -> dict[str, set[int]]:
    """收集 D1 航段采集严禁重叠的全部历史、注册、留出与确认集种子集合。"""
    forbidden: dict[str, set[int]] = {}
    for k, (lo, hi) in DYNAMIC_SEED_RANGES.items():
        forbidden[f"registry:{k}"] = set(range(int(lo), int(hi)))
    # 留出集 holdout50k / step3b_probe / confirm_400k / confirm_v3_600k 主段保守封禁
    forbidden["holdout_and_probe_window"] = set(range(250_000, 360_000))
    forbidden["confirm_400k_window"] = set(range(CONFIRM_IID_DRAW_SEED, CONFIRM_CONTINUAL_OCEAN_SEED_BASE + 20_000))
    forbidden["confirm_v3_600k_window"] = set(
        range(CONFIRM_V3_IID_DRAW_SEED, CONFIRM_V3_CONTINUAL_OCEAN_SEED_BASE + 20_000)
    )
    forbidden["old_coevolution_window"] = set(range(700_000, 800_000))
    if d0_dataset_path is not None and d0_dataset_path.is_file():
        with np.load(d0_dataset_path) as d0:
            if "episode_id" in d0:
                forbidden["d0_nominal_24k"] = {int(x) for x in np.unique(d0["episode_id"]).tolist()}
    if phase3b_scene_manifest is not None:
        scene_seeds: set[int] = set()
        iid_p = Path(phase3b_scene_manifest["iid_confirm_320"]["path"])
        if iid_p.is_file():
            iid_obj = json.loads(iid_p.read_text(encoding="utf-8"))
            scene_seeds.update(int(c["seed"]) for c in iid_obj["cases"])
        for tr in phase3b_scene_manifest["continual_dynamic"]["tracks"]:
            tp = Path(tr["path"])
            if tp.is_file():
                t_obj = json.loads(tp.read_text(encoding="utf-8"))
                scene_seeds.update(int(c["seed"]) for c in t_obj["cases"])
        forbidden["confirm_v3_600k_actual_case_seeds"] = scene_seeds
    return forbidden


def audit_d1_episode_ids(
    d1_npz_path: Path,
    *,
    seed: int,
    expected_seed_start: int,
    expected_num_legs: int | None = None,
    seed_upper_exclusive: int | None = None,
    d0_dataset_path: Path | None,
    phase3b_scene_manifest: dict[str, Any] | None,
    prior_d1_episode_ids: set[int] | None = None,
) -> dict[str, Any]:
    """强制审计 D1 实际航段数与全部 episode_id（含种子窗口上下界）与历史/注册/确认集及跨种子 D1 严格零重叠。"""
    if d1_npz_path.is_symlink() or not d1_npz_path.is_file():
        raise FileNotFoundError(f"D1 数据集不存在或为符号链接：{d1_npz_path}")
    with np.load(d1_npz_path) as d1:
        if "episode_id" not in d1:
            raise ValueError(f"D1 数据集缺少 episode_id 字段：{d1_npz_path}")
        ep_arr = d1["episode_id"].astype(np.int64)
        uniq_eps = sorted({int(x) for x in np.unique(ep_arr).tolist()})
        n_legs = int(len(ep_arr))
    if not uniq_eps:
        raise ValueError(f"D1 数据集为空：{d1_npz_path}")
    if expected_num_legs is not None and n_legs != int(expected_num_legs):
        raise RuntimeError(
            f"D1 seed={seed} 航段总数失配：got={n_legs} != expected={expected_num_legs} ({d1_npz_path})"
        )
    if min(uniq_eps) < int(expected_seed_start):
        raise RuntimeError(
            f"D1 seed={seed} 最小 episode_id={min(uniq_eps)} 小于预期下界 {expected_seed_start}"
        )
    upper_ex = (
        int(seed_upper_exclusive)
        if seed_upper_exclusive is not None
        else int(expected_seed_start) + MIDPOINT_D1_SEED_STRIDE_PER_SEED
    )
    if max(uniq_eps) >= upper_ex:
        raise RuntimeError(
            f"D1 seed={seed} 最大 episode_id={max(uniq_eps)} 越出本种子独占窗口上界 {upper_ex}"
        )
    ep_set = set(uniq_eps)
    forbidden = _collect_forbidden_d1_seeds(d0_dataset_path, phase3b_scene_manifest)
    if prior_d1_episode_ids:
        forbidden["other_ablation_seeds_d1"] = set(prior_d1_episode_ids)
    for label, fset in forbidden.items():
        overlap = ep_set & fset
        if overlap:
            raise RuntimeError(
                f"D1 seed={seed} 实际 episode_id 与 {label} 发生重叠（共 {len(overlap)} 个，示例 {sorted(overlap)[:5]}）"
            )
    # 同步核验高段 structured/detour 确认集命名空间未被意外触碰
    for hi_base in (
        CONFIRM_V3_STRUCTURED_LAYOUT_SEED_BASE,
        CONFIRM_V3_STRUCTURED_OCEAN_SEED_BASE,
        CONFIRM_V3_DETOUR_ATTEMPT_SEED_BASE,
    ):
        if any(hi_base <= eid < hi_base + 10_000_000 for eid in uniq_eps):
            raise RuntimeError(f"D1 seed={seed} episode_id 触碰 confirm_v3 高段种子空间 {hi_base}")
    return {
        "seed": int(seed),
        "dataset_path": str(d1_npz_path.resolve()),
        "dataset_sha256": sha256_file(d1_npz_path),
        "num_legs": n_legs,
        "num_unique_episodes": len(uniq_eps),
        "min_episode_id": int(uniq_eps[0]),
        "max_episode_id": int(uniq_eps[-1]),
        "expected_seed_start": int(expected_seed_start),
        "zero_overlap_verified_against": sorted(forbidden.keys()),
    }


def load_and_verify_confirm_v3_scene_bindings(
    scene_root: Path,
    phase3b_out_root: Path,
) -> dict[str, Any]:
    """严格绑定并核验 Phase 3B confirm_v3_600k 的全部 11 份原始场景文件 SHA256 与 (case_id, seed, track_id)。"""
    p3b_manifest_path = phase3b_out_root / "phase3b_confirmation_manifest.json"
    if not p3b_manifest_path.is_file():
        raise FileNotFoundError(f"缺少 Phase 3B 冻结清单：{p3b_manifest_path}")
    p3b_manifest_sha = sha256_file(p3b_manifest_path)
    if p3b_manifest_sha != EXPECTED_PHASE3B_MANIFEST_SHA256:
        raise RuntimeError(
            f"Phase 3B 清单 SHA256 失配：{p3b_manifest_sha} != {EXPECTED_PHASE3B_MANIFEST_SHA256}"
        )
    p3b_mf = json.loads(p3b_manifest_path.read_text(encoding="utf-8"))

    iid_path = (scene_root / "iid_confirm_320.json").resolve()
    if iid_path.is_symlink() or not iid_path.is_file():
        raise FileNotFoundError(f"缺少或非法 IID 场景文件：{iid_path}")
    exp_iid_sha = str(p3b_mf["iid_confirm_320"]["sha256"])
    got_iid_sha = sha256_file(iid_path)
    if got_iid_sha != exp_iid_sha:
        raise RuntimeError(f"iid_confirm_320.json SHA256 失配：{got_iid_sha} != {exp_iid_sha}")
    iid_obj = json.loads(iid_path.read_text(encoding="utf-8"))
    iid_keys = [(str(c["case_id"]), int(c["seed"])) for c in iid_obj["cases"]]
    if len(iid_keys) != 320 or len(set(iid_keys)) != 320:
        raise RuntimeError(f"iid_confirm_320 案例数异常：{len(iid_keys)}")

    tracks_out: list[dict[str, Any]] = []
    cont_keys: list[tuple[str, int]] = []
    cont_track_by_key: dict[tuple[str, int], str] = {}
    p3b_tracks = p3b_mf["continual_dynamic"]["tracks"]
    if len(p3b_tracks) != 10:
        raise RuntimeError(f"预期 10 条 continual 轨迹，实得 {len(p3b_tracks)}")
    for tr in p3b_tracks:
        tid = str(tr["track_id"])
        exp_t_sha = str(tr["sha256"])
        tp = (scene_root / "continual" / f"{tid}.json").resolve()
        if tp.is_symlink() or not tp.is_file():
            raise FileNotFoundError(f"缺少或非法 continual 场景文件：{tp}")
        got_t_sha = sha256_file(tp)
        if got_t_sha != exp_t_sha:
            raise RuntimeError(f"{tid}.json SHA256 失配：{got_t_sha} != {exp_t_sha}")
        t_obj = json.loads(tp.read_text(encoding="utf-8"))
        t_keys = [(str(c["case_id"]), int(c["seed"])) for c in t_obj["cases"]]
        if len(t_keys) != 8:
            raise RuntimeError(f"{tid} 航次数异常：{len(t_keys)}")
        for ck in t_keys:
            if ck in cont_track_by_key:
                raise RuntimeError(f"continual 存在重复 (case_id, seed)：{ck}")
            cont_track_by_key[ck] = tid
        cont_keys.extend(t_keys)
        tracks_out.append({"track_id": tid, "path": str(tp), "sha256": got_t_sha, "num_cases": len(t_keys)})

    return {
        "phase3b_manifest_path": str(p3b_manifest_path.resolve()),
        "phase3b_manifest_sha256": p3b_manifest_sha,
        "num_scene_files": 11,
        "iid_confirm_320": {
            "path": str(iid_path),
            "sha256": got_iid_sha,
            "num_cases": len(iid_keys),
            "expected_keys": [[cid, sd] for cid, sd in iid_keys],
        },
        "continual_dynamic": {
            "tracks": tracks_out,
            "total_cases": len(cont_keys),
            "expected_keys": [[cid, sd] for cid, sd in cont_keys],
            "expected_track_by_key": {f"{cid}::{sd}": tid for (cid, sd), tid in cont_track_by_key.items()},
        },
    }


def _create_smoke_scenes(smoke_scene_root: Path) -> dict[str, Any]:
    """仅供 --smoke 开发自测在临时目录生成迷你验证/测试套件，绝不读取 confirm_v3_600k。"""
    smoke_scene_root.mkdir(parents=True, exist_ok=True)
    val_cases = []
    for idx, sd in enumerate((90101, 90102)):
        cfg = make_dynamic_patrol_task(num_waypoints=4, max_steps=15)
        env = build_env(cfg, "closed")
        try:
            env.reset(seed=sd)
            sc = env.get_scene()
            sc["initial_heading"] = float(env.robot.theta)
        finally:
            env.close()
        val_cases.append({"case_id": f"smoke_val_{idx:02d}", "seed": sd, "scene": sc})
    val_path = smoke_scene_root / "smoke_val.json"
    write_json(
        val_path,
        {
            "task": "closed",
            "env": make_dynamic_patrol_task(num_waypoints=4, max_steps=15)["env"],
            "seeds": [c["seed"] for c in val_cases],
            "cases": val_cases,
        },
    )

    iid_cases = []
    for idx, (cat, n_wp) in enumerate((("random_dynamic_8", 4), ("ood_dynamic_8", 4))):
        sd = 90200 + idx
        cfg = make_dynamic_patrol_task(num_waypoints=n_wp, max_steps=15)
        env = build_env(cfg, "closed")
        try:
            env.reset(seed=sd)
            sc = env.get_scene()
            sc["initial_heading"] = float(env.robot.theta)
        finally:
            env.close()
        iid_cases.append({"case_id": f"smoke_iid_{idx:02d}", "seed": sd, "category": cat, "scene": sc})
    iid_path = smoke_scene_root / "smoke_iid.json"
    write_json(
        iid_path,
        {
            "task": "closed",
            "env": make_dynamic_patrol_task(num_waypoints=4, max_steps=15)["env"],
            "seeds": [c["seed"] for c in iid_cases],
            "cases": iid_cases,
        },
    )

    cont_dir = smoke_scene_root / "continual"
    cont_dir.mkdir(parents=True, exist_ok=True)
    tracks = []
    cont_keys: list[list[Any]] = []
    cont_track_map: dict[str, str] = {}
    for t_idx in range(2):
        tid = f"track_{t_idx:02d}"
        t_cases = []
        for v_idx in range(2):
            sd = 90300 + t_idx * 10 + v_idx
            cfg = make_dynamic_patrol_task(num_waypoints=4, max_steps=15)
            env = build_env(cfg, "closed")
            try:
                env.reset(seed=sd)
                sc = env.get_scene()
                sc["initial_heading"] = float(env.robot.theta)
            finally:
                env.close()
            cid = f"smoke_{tid}_v{v_idx}"
            t_cases.append({"case_id": cid, "seed": sd, "category": "continual_dynamic", "scene": sc})
            cont_keys.append([cid, sd])
            cont_track_map[f"{cid}::{sd}"] = tid
        tp = cont_dir / f"{tid}.json"
        write_json(
            tp,
            {
                "task": "closed",
                "env": make_dynamic_patrol_task(num_waypoints=4, max_steps=15)["env"],
                "seeds": [c["seed"] for c in t_cases],
                "cases": t_cases,
            },
        )
        tracks.append({"track_id": tid, "path": str(tp.resolve()), "sha256": sha256_file(tp), "num_cases": len(t_cases)})

    return {
        "val_suite_path": str(val_path.resolve()),
        "scene_bindings": {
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
        },
    }


def build_ablation_td3_config(
    *,
    stage_label: str,
    seed: int,
    cfm_ckpt: Path,
    val_suite_path: Path,
    output_root: Path,
    total_timesteps: int,
    device: str = "cuda",
    num_envs: int = 8,
    env_seed_override: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """构造严格对齐 Phase 3A nn_ecs/coevo_ecs 超参的消融微调配置（全程 SafeStep OFF）。"""
    n_envs = 2 if smoke else int(num_envs)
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
    task_cfg = make_dynamic_patrol_task(num_waypoints=val_num_wp if smoke else 8, max_steps=val_max_steps if smoke else 2000)
    steps = int(total_timesteps)
    lstarts = 8 if smoke else int(PHASE1B_TRAINING_SPEC["learning_starts"])
    efreq = max(8, steps // 2) if smoke else int(PHASE1B_TRAINING_SPEC["eval_freq"])
    scalar_interval = 8 if smoke else 100
    test_seeds = seed_list("random_dynamic_8", 6 if smoke else 100)

    env_cfg = copy.deepcopy(task_cfg["env"])
    train_env_cfg = copy.deepcopy(env_cfg)
    if smoke:
        train_env_cfg["max_steps"] = min(15, val_max_steps)

    # Worker 进程与周期验证统一使用 CPU 跑对应阶段的能力模型（F0 或 F1），SafeStep 全程 OFF
    dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        cfm_ckpt,
        device="cpu",
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
        seed=int(seed),
    )

    algo_cfg = _base_td3_algorithm()
    if n_envs > 1:
        algo_cfg["batch_size"] = 8 if smoke else int(PHASE1B_TRAINING_SPEC["batch_size"])
        train_freq = n_envs
        gradient_steps = max(1, n_envs // 2)
    else:
        if smoke:
            algo_cfg["batch_size"] = 8
        train_freq = 1
        gradient_steps = 1

    final_task = {
        "task": "closed",
        "env": copy.deepcopy(env_cfg),
        "evaluation": {
            "validation_seeds": val_seeds,
            "test_seeds": test_seeds,
            "suite_root": str(val_suite_file.parent),
        },
    }
    training_cfg: dict[str, Any] = {
        "total_timesteps": int(steps),
        "learning_starts": int(lstarts),
        "train_freq": int(train_freq),
        "gradient_steps": int(gradient_steps),
        "num_envs": int(n_envs),
        "torch_num_threads": 1,
        "warmup_action_source": "policy",
        "learning_reward": copy.deepcopy(REWARD_PROFILES_PHASE1B["ctrl_legacy_plus_ecs"]),
    }
    if env_seed_override is not None:
        training_cfg["env_seed_override"] = int(env_seed_override)

    return {
        "seeds": [int(seed)],
        "device": str(device),
        "smoke": bool(smoke),
        "algorithm": algo_cfg,
        "env": copy.deepcopy(env_cfg),
        "final_task": final_task,
        "training_stages": [{"name": "finetune", "task": "closed", "env": train_env_cfg}],
        "training": training_cfg,
        "observation": {"profile": "local_goal"},
        "experiment": {
            "name": "pi1_finetune",
            "transfer_mode": "actor_only",
            "ablation_stage": str(stage_label),
        },
        "decision": copy.deepcopy(dec_cfg),
        "validation_decision": copy.deepcopy(dec_cfg),
        "evaluation": {
            "frequency": int(efreq),
            "include_sketch": False,
            "skip_final_test": True,
            "selection_profile": "collision_free_success",
            "suite_root": str(val_suite_file.parent),
            "validation_suite_path": str(val_suite_file),
            "validation_seeds": val_seeds,
            "test_seeds": test_seeds,
        },
        "logging": {
            "scalar_interval": int(scalar_interval),
            "flush_secs": 30,
            "max_queue": 1000,
        },
        "output": {"root": str(output_root.resolve())},
    }


def _validate_training_run(
    run_dir: Path,
    *,
    expected_seed: int,
    expected_total_steps: int,
    expected_critic_updates: int,
    expected_model_path: Path,
    expected_env_base_seed: int,
    expected_num_envs: int,
    require_resume_state: bool = False,
    expected_resume_from_dir: Path | None = None,
    expected_resumed_from_step: int | None = None,
    expected_resume_ckpt_sha256: str | None = None,
    expected_resume_buffer_sha256: str | None = None,
) -> dict[str, Any]:
    """对前 500k 共享主干与后 500k 分叉续训结果执行统一严格账本、权重元数据与 worker 能力模型核验。"""
    exp_dir = run_dir.resolve()
    latest_p = exp_dir / "models" / "latest.pt"
    best_p = exp_dir / "models" / "best.pt"
    tsum_p = exp_dir / "training_summary.json"
    for p in (exp_dir, latest_p, best_p, tsum_p):
        if p.is_symlink() or not p.exists():
            raise RuntimeError(f"训练产物缺失或含符号链接：{p}")

    tsum = json.loads(tsum_p.read_text(encoding="utf-8"))
    if not bool(tsum.get("training_completed")):
        raise RuntimeError(f"training_summary 未标记 training_completed=True：{tsum_p}")
    if int(tsum.get("seed", -999)) != int(expected_seed):
        raise RuntimeError(f"training_summary seed 失配：{tsum.get('seed')} != {expected_seed} ({tsum_p})")

    # 直接核对磁盘 latest.pt 内嵌元数据中的 seed、global_step 与 update_count
    latest_obj = torch.load(latest_p, map_location="cpu", weights_only=True)
    latest_meta = latest_obj.get("metadata") or {}
    if int(latest_meta.get("seed", -999)) != int(expected_seed):
        raise RuntimeError(f"latest.pt metadata.seed 失配：{latest_meta.get('seed')} != {expected_seed} ({latest_p})")
    if int(latest_meta.get("global_step", -1)) != int(expected_total_steps):
        raise RuntimeError(
            f"latest.pt metadata.global_step 失配：{latest_meta.get('global_step')} != {expected_total_steps}"
        )
    if int(latest_obj.get("update_count", -1)) != int(expected_critic_updates):
        raise RuntimeError(
            f"latest.pt update_count 失配：{latest_obj.get('update_count')} != {expected_critic_updates}"
        )

    acct = _inspect_trained_run_accounting(exp_dir, best_p)
    if int(acct["actual_new_env_steps"]) != int(expected_total_steps):
        raise RuntimeError(
            f"实际训练步数失配：{acct['actual_new_env_steps']} != {expected_total_steps} ({exp_dir})"
        )
    if int(acct["actual_critic_updates"]) != int(expected_critic_updates):
        raise RuntimeError(
            f"实际 Critic 更新数失配：{acct['actual_critic_updates']} != {expected_critic_updates} ({exp_dir})"
        )

    exp_model_res = str(expected_model_path.resolve())
    exp_model_sha = sha256_file(expected_model_path)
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
        if w.get("decision_model_path") != exp_model_res or w.get("decision_model_sha256") != exp_model_sha:
            raise RuntimeError(
                f"worker[{i}] 实际能力模型 SHA256 与预期不一致：{w.get('decision_model_sha256')} != {exp_model_sha}"
            )

    out: dict[str, Any] = {
        "seed": int(expected_seed),
        "run_dir": str(exp_dir),
        "latest_ckpt": str(latest_p.resolve()),
        "latest_ckpt_sha256": sha256_file(latest_p),
        "best_ckpt": str(best_p.resolve()),
        "best_ckpt_sha256": sha256_file(best_p),
        "actual_new_env_steps": int(acct["actual_new_env_steps"]),
        "actual_critic_updates": int(acct["actual_critic_updates"]),
        "decision_model_path": exp_model_res,
        "decision_model_sha256": exp_model_sha,
        "worker_seeds": got_wseeds,
        "training_wall_seconds": float(tsum.get("training_elapsed_seconds", 0.0)),
    }

    if require_resume_state:
        rinfo = tsum.get("resume_state") or {}
        rstate_dir = exp_dir / "resume_state"
        tstate_p = rstate_dir / "trainer_state.pt"
        buf_p = rstate_dir / "replay_buffer.npz"
        for p in (rstate_dir, tstate_p, buf_p):
            if p.is_symlink() or not p.exists():
                raise RuntimeError(f"缺少中点可分叉续训状态：{p}")
        if int(rinfo.get("step", -1)) != int(expected_total_steps):
            raise RuntimeError(f"resume_state.step 失配：{rinfo.get('step')} != {expected_total_steps}")
        if int(rinfo.get("update_count", -1)) != int(expected_critic_updates):
            raise RuntimeError(
                f"resume_state.update_count 失配：{rinfo.get('update_count')} != {expected_critic_updates}"
            )
        if int(rinfo.get("buffer_size", -1)) != int(expected_total_steps):
            raise RuntimeError(
                f"resume_state.buffer_size 失配：{rinfo.get('buffer_size')} != {expected_total_steps}"
            )
        got_buf_sha = sha256_file(buf_p)
        if rinfo.get("checkpoint_sha256") != out["latest_ckpt_sha256"] or rinfo.get("buffer_npz_sha256") != got_buf_sha:
            raise RuntimeError(f"resume_state 记录的检查点或回放池 SHA256 与磁盘文件不一致：{exp_dir}")
        out["resume_state_dir"] = str(rstate_dir.resolve())
        out["resume_buffer_sha256"] = got_buf_sha
        out["resume_trainer_state_sha256"] = sha256_file(tstate_p)

    if expected_resume_from_dir is not None:
        rsrc = tsum.get("resume_source") or {}
        if Path(str(rsrc.get("resume_run_dir", ""))).resolve() != expected_resume_from_dir.resolve():
            raise RuntimeError(f"branch 续训来源目录失配：{rsrc.get('resume_run_dir')} != {expected_resume_from_dir}")
        if expected_resumed_from_step is not None and int(rsrc.get("resumed_from_step", -1)) != int(expected_resumed_from_step):
            raise RuntimeError(
                f"branch 续训起点步数失配：{rsrc.get('resumed_from_step')} != {expected_resumed_from_step}"
            )
        if expected_resume_ckpt_sha256 is not None and rsrc.get("checkpoint_sha256") != expected_resume_ckpt_sha256:
            raise RuntimeError(
                f"branch 续训来源检查点 SHA256 失配：{rsrc.get('checkpoint_sha256')} != {expected_resume_ckpt_sha256}"
            )
        if expected_resume_buffer_sha256 is not None and rsrc.get("buffer_npz_sha256") != expected_resume_buffer_sha256:
            raise RuntimeError(
                f"branch 续训来源回放池 SHA256 失配：{rsrc.get('buffer_npz_sha256')} != {expected_resume_buffer_sha256}"
            )
        out["resume_source"] = copy.deepcopy(rsrc)
    return out


def _calc_subset_metrics(recs: list[dict[str, Any]]) -> dict[str, float | int | None]:
    n = len(recs)
    if n == 0:
        raise ValueError("评估子集为空")
    succ = [e for e in recs if e.get("success")]
    cf = sum(1 for e in recs if e.get("success") and not e.get("collision"))
    cr = sum(1 for e in recs if e.get("collision"))
    par = sum(1 for e in recs if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed")
    dmg = sum(float(e.get("damage", 0.0)) for e in recs) / n
    pl = (sum(float(e["path_length"]) for e in succ) / len(succ)) if succ else None
    pt = (sum(float(e["elapsed_time"]) for e in succ) / len(succ)) if succ else None
    ec = (sum(float(e["energy_proxy"]) for e in succ) / len(succ)) if succ else None
    sm = (sum(float(e["path_smoothness"]) for e in succ) / len(succ)) if succ else None
    tot_plan_ms = 0.0
    tot_dec = 0
    for e in recs:
        dsm = (e.get("decision") or {}).get("summary") or {}
        tot_plan_ms += float(dsm.get("planning_seconds", 0.0)) * 1000.0
        tot_dec += int(dsm.get("decision_count", 0))
    it_dec = tot_plan_ms / max(1, tot_dec)
    return {
        "n": int(n),
        "success_count": int(len(succ)),
        "sr": len(succ) / n * 100.0,
        "cf_sr": cf / n * 100.0,
        "cr": cr / n * 100.0,
        "par": par / n * 100.0,
        "dmg": dmg,
        "pl": pl,
        "pt": pt,
        "ec": ec,
        "sm": sm,
        "it_dec": it_dec,
    }


def _calc_continual_track_level(recs: list[dict[str, Any]]) -> dict[str, Any]:
    by_track: dict[str, list[dict[str, Any]]] = {}
    for e in recs:
        by_track.setdefault(str(e["track_id"]), []).append(e)
    per_track = {tid: _calc_subset_metrics(by_track[tid]) for tid in sorted(by_track)}
    metric_keys = ("sr", "cf_sr", "cr", "par", "dmg", "pl", "pt", "ec", "sm", "it_dec")
    agg: dict[str, Any] = {"num_tracks": len(per_track), "total_voyages": len(recs)}
    for k in metric_keys:
        vals = [float(per_track[tid][k]) for tid in sorted(per_track) if per_track[tid][k] is not None]
        agg[k] = (sum(vals) / len(vals)) if vals else None
    agg["per_track"] = per_track
    return agg


def _mean_sd(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "per_seed": vals, "mean": m, "sd": sd, "min": min(vals), "max": max(vals)}


def _aggregate_group_a_across_seeds(
    per_seed_evals: dict[int, dict[str, list[dict[str, Any]]]],
    seeds: list[int],
    *,
    smoke: bool,
) -> dict[str, Any]:
    """按 AblationDesign.md 第 4 节汇总分场景与总体指标（先种子内统计，再跨种子均值±样本标准差）。"""
    metric_keys = ("cf_sr", "cr", "dmg", "pl", "ec", "sr", "par", "pt", "sm", "it_dec")
    categories = sorted(
        {str(r.get("category")) for s in seeds for r in per_seed_evals[s]["iid_confirm_320"]},
        key=lambda c: IID_CATEGORIES_ORDER.index(c) if c in IID_CATEGORIES_ORDER else 999,
    )

    by_scene: dict[str, Any] = {}
    # 1) 各 IID 子场景
    for cat in categories:
        per_seed_m = [
            _calc_subset_metrics([r for r in per_seed_evals[s]["iid_confirm_320"] if str(r.get("category")) == cat])
            for s in seeds
        ]
        by_scene[cat] = {
            "n_per_seed": int(per_seed_m[0]["n"]),
            "metrics": {
                k: _mean_sd([float(m[k]) for m in per_seed_m])
                for k in metric_keys
                if all(m[k] is not None for m in per_seed_m)
            },
        }
    # 2) IID 汇总（320 例）
    iid_per_seed = [_calc_subset_metrics(per_seed_evals[s]["iid_confirm_320"]) for s in seeds]
    by_scene["iid_confirm_320"] = {
        "n_per_seed": int(iid_per_seed[0]["n"]),
        "metrics": {
            k: _mean_sd([float(m[k]) for m in iid_per_seed])
            for k in metric_keys
            if all(m[k] is not None for m in iid_per_seed)
        },
    }
    # 3) 连续部署（轨级均值）
    cont_per_seed = [_calc_continual_track_level(per_seed_evals[s]["continual_dynamic"]) for s in seeds]
    by_scene["continual_dynamic"] = {
        "num_tracks_per_seed": int(cont_per_seed[0]["num_tracks"]),
        "total_voyages_per_seed": int(cont_per_seed[0]["total_voyages"]),
        "metrics": {
            k: _mean_sd([float(m[k]) for m in cont_per_seed])
            for k in metric_keys
            if all(m[k] is not None for m in cont_per_seed)
        },
    }
    return {
        "seeds": [int(s) for s in seeds],
        "sd_ddof": 1,
        "smoke": bool(smoke),
        "by_scene": by_scene,
    }


def _render_group_a_markdown(report: dict[str, Any]) -> str:
    agg = report["group_a_metrics"]
    seeds = agg["seeds"]
    by_scene = agg["by_scene"]
    lines = [
        "# 最小消融实验（w/o SafeStep）— A 组结果汇总",
        "",
        f"- 种子：`{seeds}`，均采用 1M 末点 `latest.pt` + 各自种子中点刷新的 `F1` + `CapRoute`（全程 `SafeStep OFF`）。",
        "- 均值 ± 样本标准差（ddof=1）；`PL / EC / PT / Sm` 为成功航次均值；`continual_dynamic` 按 10 条轨迹先轨内汇总再轨间等权平均。",
        "",
        "| 场景 | 每种子航次 | CF-SR (%) ↑ | CR (%) ↓ | Dmg ↓ | PL (m) ↓ | EC (N·s) ↓ | SR (%) ↑ | Sm ↓ | IT/dec (ms) ↓ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _fmt(m: dict[str, Any], key: str, dec: int) -> str:
        if key not in m:
            return "-"
        return f"{m[key]['mean']:.{dec}f} ± {m[key]['sd']:.{dec}f}"

    order = [c for c in IID_CATEGORIES_ORDER if c in by_scene] + [
        c for c in by_scene if c not in IID_CATEGORIES_ORDER and c not in ("continual_dynamic", "iid_confirm_320")
    ] + ["continual_dynamic", "iid_confirm_320"]
    for sc in order:
        if sc not in by_scene:
            continue
        info = by_scene[sc]
        m = info["metrics"]
        n_str = (
            f"{info['num_tracks_per_seed']}×{info['total_voyages_per_seed'] // max(1, info['num_tracks_per_seed'])}"
            if sc == "continual_dynamic"
            else str(info["n_per_seed"])
        )
        lines.append(
            f"| `{sc}` | {n_str} | {_fmt(m, 'cf_sr', 2)} | {_fmt(m, 'cr', 2)} | {_fmt(m, 'dmg', 4)} | "
            f"{_fmt(m, 'pl', 2)} | {_fmt(m, 'ec', 0)} | {_fmt(m, 'sr', 2)} | {_fmt(m, 'sm', 2)} | {_fmt(m, 'it_dec', 2)} |"
        )
    return "\n".join(lines) + "\n"


def _evaluate_group_a_seed(
    *,
    seed: int,
    latest_ckpt: Path,
    f1_ckpt: Path,
    scene_bindings: dict[str, Any],
    eval_dir: Path,
    manifest_sha: str,
    runtime_fp: dict[str, Any],
    device: str,
    resume: bool,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """按 Phase 3B 逐项一致口径评估单种子 A 组（w/o SafeStep），带严格键校验与 --resume 保护。"""
    meta_path = eval_dir / "eval_meta.json"
    iid_ep_path = eval_dir / "iid_confirm_320" / "episodes.json"
    cont_ep_path = eval_dir / "continual_dynamic" / "episodes.json"

    exp_iid_keys = [(str(cid), int(sd)) for cid, sd in scene_bindings["iid_confirm_320"]["expected_keys"]]
    exp_cont_keys = [(str(cid), int(sd)) for cid, sd in scene_bindings["continual_dynamic"]["expected_keys"]]
    exp_track_map = dict(scene_bindings["continual_dynamic"]["expected_track_by_key"])

    ckpt_sha = sha256_file(latest_ckpt)
    f1_sha = sha256_file(f1_ckpt)

    def _verify_loaded(iid_recs: list[dict[str, Any]], cont_recs: list[dict[str, Any]]) -> None:
        got_iid = [(str(r.get("case_id")), int(r.get("seed", -1))) for r in iid_recs]
        if got_iid != exp_iid_keys:
            raise RuntimeError(f"Group A seed={seed} IID (case_id, seed) 键序列与冻结场景不匹配")
        got_cont = [(str(r.get("case_id")), int(r.get("seed", -1))) for r in cont_recs]
        if got_cont != exp_cont_keys:
            raise RuntimeError(f"Group A seed={seed} continual (case_id, seed) 键序列与冻结场景不匹配")
        for r in cont_recs:
            k = f"{r['case_id']}::{int(r['seed'])}"
            if str(r.get("track_id", "")) != exp_track_map.get(k):
                raise RuntimeError(f"Group A seed={seed} continual track_id 失配：{k}")

    if resume and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("manifest_sha256") != manifest_sha
            or meta.get("controller_ckpt_sha256") != ckpt_sha
            or meta.get("f1_ckpt_sha256") != f1_sha
            or meta.get("safestep_enabled") is not False
        ):
            raise RuntimeError(f"Group A seed={seed} 既有评估指纹失配，拒绝静默复用：{meta_path}")
        if sha256_file(iid_ep_path) != meta["iid_episodes_sha256"] or sha256_file(cont_ep_path) != meta["continual_episodes_sha256"]:
            raise RuntimeError(f"Group A seed={seed} 既有评估 episodes.json SHA256 校验失败")
        iid_recs = json.loads(iid_ep_path.read_text(encoding="utf-8"))
        cont_recs = json.loads(cont_ep_path.read_text(encoding="utf-8"))
        _verify_loaded(iid_recs, cont_recs)
        print(f"[GroupA-Eval] Resume verified seed={seed}", flush=True)
        return {"iid_confirm_320": iid_recs, "continual_dynamic": cont_recs}, meta

    t0 = time.perf_counter()
    # 开评前实时复核全部场景文件 SHA256，防止长训期间磁盘场景文件被替换
    iid_scene_p = Path(scene_bindings["iid_confirm_320"]["path"])
    if iid_scene_p.is_symlink() or not iid_scene_p.is_file():
        raise FileNotFoundError(f"评估前核验失败，IID 场景缺失或为符号链接：{iid_scene_p}")
    if sha256_file(iid_scene_p) != str(scene_bindings["iid_confirm_320"]["sha256"]):
        raise RuntimeError(f"评估前复核失败，IID 场景文件 SHA256 已变化：{iid_scene_p}")
    for tr in scene_bindings["continual_dynamic"]["tracks"]:
        tp = Path(tr["path"])
        if tp.is_symlink() or not tp.is_file():
            raise FileNotFoundError(f"评估前核验失败，continual 场景缺失或为符号链接：{tp}")
        if sha256_file(tp) != str(tr["sha256"]):
            raise RuntimeError(f"评估前复核失败，continual 场景文件 SHA256 已变化：{tp}")

    clear_model_cache()
    # 纯 TD3 控制器（不包装 ShieldedControlAgent，确保 SafeStep 100% OFF）
    agent, encoder, ckpt_meta = load_checkpoint(latest_ckpt, device)
    dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        f1_ckpt,
        device=device,
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
        seed=0,
    )

    iid_suite_obj = json.loads(iid_scene_p.read_text(encoding="utf-8"))
    _, iid_recs = evaluate_suite(
        agent,
        encoder,
        iid_suite_obj,
        decision_config=copy.deepcopy(dec_cfg),
        output_dir=None,
        save_trajectories=False,
        keep_online_state=False,
    )
    cat_by_id = {c["case_id"]: c.get("category") for c in iid_suite_obj["cases"]}
    tag_by_id = {c["case_id"]: c.get("stage_tag") for c in iid_suite_obj["cases"]}
    for r in iid_recs:
        cid = r.get("case_id")
        if cid in cat_by_id:
            r["category"] = cat_by_id[cid]
        if cid in tag_by_id:
            r["stage_tag"] = tag_by_id[cid]

    cont_recs: list[dict[str, Any]] = []
    for tr in scene_bindings["continual_dynamic"]["tracks"]:
        tid = str(tr["track_id"])
        t_suite = json.loads(Path(tr["path"]).read_text(encoding="utf-8"))
        _, trecs = evaluate_suite(
            agent,
            encoder,
            t_suite,
            decision_config=copy.deepcopy(dec_cfg),
            output_dir=None,
            save_trajectories=False,
            keep_online_state=False,
        )
        t_cat = {c["case_id"]: c.get("category") for c in t_suite["cases"]}
        t_tag = {c["case_id"]: c.get("stage_tag") for c in t_suite["cases"]}
        for r in trecs:
            r["track_id"] = tid
            cid = r.get("case_id")
            if cid in t_cat:
                r["category"] = t_cat[cid]
            if cid in t_tag:
                r["stage_tag"] = t_tag[cid]
        cont_recs.extend(trecs)

    _verify_loaded(iid_recs, cont_recs)
    write_json(iid_ep_path, iid_recs)
    write_json(cont_ep_path, cont_recs)
    meta = {
        "group": "A",
        "seed": int(seed),
        "manifest_sha256": manifest_sha,
        "runtime_env_fingerprint": runtime_fp,
        "safestep_enabled": False,
        "controller_variant": "latest_1m",
        "controller_ckpt_path": str(latest_ckpt.resolve()),
        "controller_ckpt_sha256": ckpt_sha,
        "controller_global_step": int(ckpt_meta.get("global_step", -1)),
        "f1_ckpt_path": str(f1_ckpt.resolve()),
        "f1_ckpt_sha256": f1_sha,
        "decision_config": dec_cfg,
        "iid_episodes_sha256": sha256_file(iid_ep_path),
        "continual_episodes_sha256": sha256_file(cont_ep_path),
        "wall_seconds": float(time.perf_counter() - t0),
    }
    write_json(meta_path, meta)
    print(
        f"[GroupA-Eval] Finished seed={seed} in {meta['wall_seconds']:.1f}s "
        f"(iid={len(iid_recs)}, cont={len(cont_recs)})",
        flush=True,
    )
    return {"iid_confirm_320": iid_recs, "continual_dynamic": cont_recs}, meta


def run_ablation_group_a(
    *,
    output_root: str | Path | None = None,
    pretrain_ckpt: str | Path = DEFAULT_PRETRAIN_CKPT,
    f0_ckpt: str | Path = DEFAULT_PURE_F0_CKPT,
    d0_dataset: str | Path = DEFAULT_PURE_D0_DATASET,
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    confirm_v3_scene_root: str | Path = DEFAULT_CONFIRM_V3_SCENE_ROOT,
    phase3b_out_root: str | Path = DEFAULT_PHASE3B_OUT_ROOT,
    seeds: list[int] | tuple[int, ...] = PHASE3A_SEEDS,
    device: str = "cuda",
    num_envs: int = 8,
    collect_workers: int = 8,
    midpoint_steps: int = SHARED_MIDPOINT_STEPS,
    total_steps: int = FULL_BUDGET_STEPS,
    d1_num_legs: int = MIDPOINT_D1_NUM_LEGS,
    f1_epochs: int = MIDPOINT_F1_EPOCHS,
    resume: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """执行最小消融实验（w/o SafeStep）A 组全流程：共享 500k → 中点刷新 F1 → 后 500k 分叉 → confirm_v3_600k 评估。"""
    t_all = time.perf_counter()
    formal_default_res = project_path(DEFAULT_ABLATION_OUT_ROOT).resolve()
    if output_root is None:
        out_root = project_path(DEFAULT_ABLATION_SMOKE_OUT_ROOT if smoke else DEFAULT_ABLATION_OUT_ROOT).resolve()
    else:
        out_root = project_path(output_root).resolve()
    if smoke and out_root == formal_default_res:
        raise ValueError(f"--smoke 严禁写入正式实验目录 {formal_default_res}，请指定独立临时/冒烟目录")

    manifest_path = out_root / "group_a_manifest.json"
    manifest_sha_path = out_root / "group_a_manifest.sha256"
    report_path = out_root / "group_a_report.json"
    if not resume and (manifest_path.exists() or report_path.exists()):
        raise FileExistsError(
            f"目标目录已存在正式/历史清单或报告，未传 --resume 拒绝覆写：{out_root}"
        )
    out_root.mkdir(parents=True, exist_ok=True)
    seed_seq = [int(s) for s in seeds]
    if not seed_seq or len(set(seed_seq)) != len(seed_seq):
        raise ValueError(f"seeds 必须非空且互异：{seed_seq}")

    pretrain_p = project_path(pretrain_ckpt).resolve()
    f0_p = project_path(f0_ckpt).resolve()
    d0_p = project_path(d0_dataset).resolve()
    for p in (pretrain_p, f0_p):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"上游检查点不存在或为符号链接：{p}")
    pretrain_sha = sha256_file(pretrain_p)
    f0_sha = sha256_file(f0_p)
    d0_sha = sha256_file(d0_p) if d0_p.is_file() else None

    if not smoke:
        if pretrain_sha != EXPECTED_PRETRAIN_BASE_SHA256:
            raise RuntimeError(f"pretrain_base SHA256 失配：{pretrain_sha} != {EXPECTED_PRETRAIN_BASE_SHA256}")
        if f0_sha != EXPECTED_PURE_F0_SHA256:
            raise RuntimeError(f"纯净初始 F0 SHA256 失配：{f0_sha} != {EXPECTED_PURE_F0_SHA256}")
        if d0_p.is_symlink() or not d0_p.is_file():
            raise FileNotFoundError(f"缺少纯净初始 D0 航段数据集（用于零重叠审计）：{d0_p}")
        if d0_sha != EXPECTED_PURE_D0_SHA256:
            raise RuntimeError(f"纯净初始 D0 SHA256 失配：{d0_sha} != {EXPECTED_PURE_D0_SHA256}")
        suite_paths = resolve_suite_paths(suite_root)
        val_suite_p = suite_paths["val_dynamic_8"].resolve()
        scene_bindings = load_and_verify_confirm_v3_scene_bindings(
            project_path(confirm_v3_scene_root).resolve(),
            project_path(phase3b_out_root).resolve(),
        )
        eff_midpoint_steps = int(midpoint_steps)
        eff_total_steps = int(total_steps)
        eff_d1_legs = int(d1_num_legs)
        eff_f1_epochs = int(f1_epochs)
        eff_num_envs = int(num_envs)
        eff_collect_workers = int(collect_workers)
    else:
        smoke_assets = _create_smoke_scenes(out_root / "_smoke_scenes")
        val_suite_p = Path(smoke_assets["val_suite_path"])
        scene_bindings = smoke_assets["scene_bindings"]
        eff_midpoint_steps = 16
        eff_total_steps = 32
        eff_d1_legs = 32
        eff_f1_epochs = 2
        eff_num_envs = 2
        eff_collect_workers = 1

    if not (0 < eff_midpoint_steps < eff_total_steps):
        raise ValueError(f"必须满足 0 < midpoint_steps({eff_midpoint_steps}) < total_steps({eff_total_steps})")

    dev_str = str(resolve_device(device))
    train_runtime_fp = _stable_training_runtime_fingerprint(dev_str)
    eval_runtime_fp = collect_runtime_env_fingerprint(dev_str)

    # 预计算理论 Critic 更新数（正式 500k -> 237,500，1M -> 487,500）
    lstarts = 8 if smoke else int(PHASE1B_TRAINING_SPEC["learning_starts"])
    bsz = 8 if smoke else int(PHASE1B_TRAINING_SPEC["batch_size"])
    tfreq = eff_num_envs if eff_num_envs > 1 else 1
    gsteps = max(1, eff_num_envs // 2) if eff_num_envs > 1 else 1
    exp_mid_updates = _expected_critic_updates_exact(eff_midpoint_steps, lstarts, bsz, tfreq, gsteps)
    exp_full_updates = _expected_critic_updates_exact(eff_total_steps, lstarts, bsz, tfreq, gsteps)

    code_sha = {rel: sha256_file(project_path(rel)) for rel in GROUP_A_CORE_DEPENDENCY_FILES}
    manifest: dict[str, Any] = {
        "benchmark": "ablation_wosafestep_group_a",
        "design_doc": "experiments/AblationDesign.md",
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "git": _git_info(),
        "seeds": seed_seq,
        "safestep_enabled": False,
        "protocol_notes": {
            "midpoint_branching": (
                "前 50 万步与未来 E/F 组完全共享同一训练状态（TD3 权重、优化器、500k ReplayBuffer 与三套独立 RNG）；"
                "后 50 万步在中点统一按 env_seed_override = seed + 5000 重建 ParallelVecEnv 并切换 F1（未来 E/F 组用相同"
                "后半程种子与恢复方式但保持 F0）。明确记录此中点环境重置与旧 G 组连续 1M 训练的区别，不声称逐物理状态连续。"
            ),
            "f1_training_protocol": (
                "每个种子独立使用本种子 shared_500k 末点 TD3 权重按 collect_legs.py 常规分布采集 24,000 条航段 D1，"
                "从零初始化（init_from=None）按严格 4-way 整回合划分训练 F1（保留完整 D1 与 splits.json 供未来 DetReg 对齐）。"
            ),
            "evaluation_scope": "仅评估 A 组（3 种子 1M 末点 latest.pt + 本种子 F1 + CapRoute + SafeStep OFF）。",
        },
        "upstream": {
            "pretrain_base": {"path": str(pretrain_p), "sha256": pretrain_sha},
            "f0_pure_initial": {"path": str(f0_p), "sha256": f0_sha},
            "d0_pure_initial": {"path": str(d0_p) if d0_p.is_file() else None, "sha256": d0_sha},
            "val_suite": {"path": str(val_suite_p), "sha256": sha256_file(val_suite_p)},
        },
        "hyperparams": {
            "transfer_mode": "actor_only",
            "learning_reward": copy.deepcopy(REWARD_PROFILES_PHASE1B["ctrl_legacy_plus_ecs"]),
            "num_envs": eff_num_envs,
            "collect_workers": eff_collect_workers,
            "learning_starts": lstarts,
            "batch_size": bsz,
            "train_freq": tfreq,
            "gradient_steps": gsteps,
            "midpoint_steps": eff_midpoint_steps,
            "total_steps": eff_total_steps,
            "expected_midpoint_critic_updates": exp_mid_updates,
            "expected_full_critic_updates": exp_full_updates,
            "post_branch_env_seed_offset": POST_BRANCH_ENV_SEED_OFFSET,
            "d1_num_legs": eff_d1_legs,
            "d1_seed_base": MIDPOINT_D1_SEED_BASE,
            "d1_seed_stride_per_seed": MIDPOINT_D1_SEED_STRIDE_PER_SEED,
            "f1_epochs": eff_f1_epochs,
            "f1_batch_size": MIDPOINT_F1_BATCH_SIZE,
            "f1_lr": MIDPOINT_F1_LR,
            "f1_init_from": None,
        },
        "scene_bindings": scene_bindings,
        "train_runtime_env_fingerprint": train_runtime_fp,
        "eval_runtime_env_fingerprint": eval_runtime_fp,
        "code_sha256": code_sha,
    }

    if resume and manifest_path.is_file():
        if manifest_path.is_symlink() or manifest_sha_path.is_symlink():
            raise RuntimeError(f"严禁符号链接污染清单文件：{manifest_path}")
        if not manifest_sha_path.is_file():
            raise FileNotFoundError(f"--resume 缺少清单校验文件：{manifest_sha_path}")
        recorded_sha = manifest_sha_path.read_text(encoding="utf-8").strip().split()[0]
        actual_sha = sha256_file(manifest_path)
        if recorded_sha != actual_sha:
            raise RuntimeError(f"--resume 拒绝执行：group_a_manifest.json 原始 SHA256 校验失败 ({actual_sha} != {recorded_sha})")
        old_mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("physics_version", "smoke", "seeds", "upstream", "hyperparams", "scene_bindings", "code_sha256"):
            if old_mf.get(key) != manifest.get(key):
                raise RuntimeError(f"--resume 拒绝执行：group_a_manifest.json 字段 {key} 发生变更")
        manifest = old_mf
        manifest_sha = actual_sha
    else:
        write_json(manifest_path, manifest)
        manifest_sha = sha256_file(manifest_path)
        manifest_sha_path.write_text(f"{manifest_sha}  {manifest_path.name}\n", encoding="utf-8")

    seed_ledgers: dict[str, Any] = {}
    per_seed_evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    prior_d1_eps: set[int] = set()

    for s in seed_seq:
        print(f"\n==================== [Group A] Seed {s} ====================", flush=True)
        # ---------------- Step 1: 共享前 50 万步（F0 + CapRoute） ----------------
        shared_root = out_root / "train" / "shared_500k"
        shared_run_id = f"shared_500k_s{s}"
        shared_run_dir = shared_root / "TD3" / "pi1_finetune" / shared_run_id / "closed" / f"seed_{s}"
        shared_marker = shared_run_dir / "shared_500k_done.json"

        if resume and shared_marker.is_file():
            m_rec = json.loads(shared_marker.read_text(encoding="utf-8"))
            if m_rec.get("manifest_sha256") != manifest_sha:
                raise RuntimeError(f"shared_500k seed={s} 清单 SHA256 失配")
            shared_ledger = _validate_training_run(
                shared_run_dir,
                expected_seed=s,
                expected_total_steps=eff_midpoint_steps,
                expected_critic_updates=exp_mid_updates,
                expected_model_path=f0_p,
                expected_env_base_seed=s,
                expected_num_envs=eff_num_envs,
                require_resume_state=True,
            )
            for k_sha in ("latest_ckpt_sha256", "best_ckpt_sha256", "resume_buffer_sha256", "resume_trainer_state_sha256"):
                if m_rec.get(k_sha) != shared_ledger.get(k_sha):
                    raise RuntimeError(
                        f"shared_500k seed={s} 标记 {k_sha} 与磁盘文件不一致：{m_rec.get(k_sha)} != {shared_ledger.get(k_sha)}"
                    )
            print(f"[Shared-500k] Resume verified seed={s}: steps={shared_ledger['actual_new_env_steps']}, upd={shared_ledger['actual_critic_updates']}", flush=True)
        else:
            if shared_run_dir.exists():
                raise FileExistsError(f"发现未完成或未标记的 shared_500k 目录，请手动检查清理后再跑：{shared_run_dir}")
            cfg_s1 = build_ablation_td3_config(
                stage_label="shared_500k_f0",
                seed=s,
                cfm_ckpt=f0_p,
                val_suite_path=val_suite_p,
                output_root=shared_root,
                total_timesteps=eff_midpoint_steps,
                device=dev_str,
                num_envs=eff_num_envs,
                env_seed_override=None,
                smoke=smoke,
            )
            ret_dir = run_trainer(
                cfg_s1,
                "closed",
                s,
                run_id=shared_run_id,
                device=dev_str,
                pretrained=str(pretrain_p),
                save_resume_state=True,
                resume_from=None,
            )
            if Path(ret_dir).resolve() != shared_run_dir.resolve():
                raise RuntimeError(f"shared_500k 输出目录与预期不一致：{ret_dir} != {shared_run_dir}")
            shared_ledger = _validate_training_run(
                shared_run_dir,
                expected_seed=s,
                expected_total_steps=eff_midpoint_steps,
                expected_critic_updates=exp_mid_updates,
                expected_model_path=f0_p,
                expected_env_base_seed=s,
                expected_num_envs=eff_num_envs,
                require_resume_state=True,
            )
            write_json(shared_marker, {"manifest_sha256": manifest_sha, **shared_ledger})

        # ---------------- Step 2: 中点采航段 D1 与从零拟合 F1^(s) ----------------
        mid_dir = out_root / "midpoint_f1" / f"seed_{s}"
        mid_dir.mkdir(parents=True, exist_ok=True)
        d1_path = mid_dir / f"d1_s{s}_{'smoke' if smoke else '24k'}.npz"
        f1_path = mid_dir / f"f1_s{s}.pt"
        f1_splits_p = f1_path.with_suffix(".splits.json")
        d1_marker = mid_dir / "d1_collect_done.json"
        mid_marker = mid_dir / "midpoint_f1_done.json"
        d1_seed_start = MIDPOINT_D1_SEED_BASE + s * MIDPOINT_D1_SEED_STRIDE_PER_SEED

        if resume and mid_marker.is_file():
            mid_ledger = json.loads(mid_marker.read_text(encoding="utf-8"))
            for chk_p in (d1_path, f1_path, f1_splits_p):
                if chk_p.is_symlink() or not chk_p.is_file():
                    raise RuntimeError(f"midpoint_f1 seed={s} 产物缺失或为符号链接：{chk_p}")
            if (
                mid_ledger.get("manifest_sha256") != manifest_sha
                or mid_ledger.get("source_500k_ckpt_sha256") != shared_ledger["latest_ckpt_sha256"]
                or sha256_file(d1_path) != mid_ledger.get("d1_dataset_sha256")
                or sha256_file(f1_path) != mid_ledger.get("f1_ckpt_sha256")
                or sha256_file(f1_splits_p) != mid_ledger.get("f1_splits_sha256")
            ):
                raise RuntimeError(f"midpoint_f1 seed={s} 指纹失配，拒绝复用：{mid_marker}")
            audit_d1_episode_ids(
                d1_path,
                seed=s,
                expected_seed_start=d1_seed_start,
                expected_num_legs=eff_d1_legs,
                d0_dataset_path=d0_p if d0_p.is_file() else None,
                phase3b_scene_manifest=None if smoke else scene_bindings,
                prior_d1_episode_ids=prior_d1_eps,
            )
            print(f"[Midpoint-F1] Resume verified seed={s}: f1={f1_path.name}", flush=True)
        else:
            t_mid = time.perf_counter()
            reuse_d1 = False
            if resume and d1_marker.is_file():
                d1_m = json.loads(d1_marker.read_text(encoding="utf-8"))
                if (
                    d1_m.get("manifest_sha256") != manifest_sha
                    or d1_m.get("source_500k_ckpt_sha256") != shared_ledger["latest_ckpt_sha256"]
                    or int(d1_m.get("num_legs", -1)) != int(eff_d1_legs)
                    or int(d1_m.get("seed_start", -1)) != int(d1_seed_start)
                    or not d1_path.is_file()
                    or d1_path.is_symlink()
                    or sha256_file(d1_path) != d1_m.get("d1_dataset_sha256")
                ):
                    raise RuntimeError(f"midpoint D1 seed={s} 采集标记指纹失配，拒绝复用：{d1_marker}")
                reuse_d1 = True
                print(f"[Midpoint-D1] Resume verified seed={s}: {d1_path.name}", flush=True)
            elif d1_path.exists():
                raise FileExistsError(
                    f"发现未带有效采集来源标记的孤立 D1 文件，拒绝静默复用，请核查清理：{d1_path}"
                )

            if not reuse_d1:
                collect_leg_dataset(
                    shared_ledger["latest_ckpt"],
                    d1_path,
                    num_legs=eff_d1_legs,
                    num_workers=eff_collect_workers,
                    seed_start=d1_seed_start,
                    include_perturbed=False,
                )
            ep_audit = audit_d1_episode_ids(
                d1_path,
                seed=s,
                expected_seed_start=d1_seed_start,
                expected_num_legs=eff_d1_legs,
                d0_dataset_path=d0_p if d0_p.is_file() else None,
                phase3b_scene_manifest=None if smoke else scene_bindings,
                prior_d1_episode_ids=prior_d1_eps,
            )
            write_json(mid_dir / "episode_audit.json", ep_audit)
            if not reuse_d1:
                write_json(
                    d1_marker,
                    {
                        "manifest_sha256": manifest_sha,
                        "seed": int(s),
                        "source_500k_ckpt": shared_ledger["latest_ckpt"],
                        "source_500k_ckpt_sha256": shared_ledger["latest_ckpt_sha256"],
                        "d1_dataset_path": str(d1_path.resolve()),
                        "d1_dataset_sha256": ep_audit["dataset_sha256"],
                        "num_legs": int(eff_d1_legs),
                        "seed_start": int(d1_seed_start),
                        "collect_workers": int(eff_collect_workers),
                    },
                )

            f1_metrics = train_capability_model(
                "coevo_cfm",
                [d1_path],
                f1_path,
                device=dev_str,
                epochs=eff_f1_epochs,
                batch_size=min(16, MIDPOINT_F1_BATCH_SIZE) if smoke else MIDPOINT_F1_BATCH_SIZE,
                lr=MIDPOINT_F1_LR,
                seed=s,
                init_from=None,
                round_idx=1,
            )
            mid_ledger = {
                "manifest_sha256": manifest_sha,
                "seed": int(s),
                "source_500k_ckpt": shared_ledger["latest_ckpt"],
                "source_500k_ckpt_sha256": shared_ledger["latest_ckpt_sha256"],
                "d1_dataset_path": str(d1_path.resolve()),
                "d1_dataset_sha256": sha256_file(d1_path),
                "d1_episode_audit": ep_audit,
                "f1_ckpt_path": str(f1_path.resolve()),
                "f1_ckpt_sha256": sha256_file(f1_path),
                "f1_splits_path": str(f1_splits_p.resolve()),
                "f1_splits_sha256": sha256_file(f1_splits_p),
                "f1_init_from": None,
                "f1_offline_metrics": f1_metrics,
                "wall_seconds": float(time.perf_counter() - t_mid),
            }
            write_json(mid_marker, mid_ledger)

        with np.load(d1_path) as d1_arr:
            prior_d1_eps.update(int(x) for x in np.unique(d1_arr["episode_id"]).tolist())

        # ---------------- Step 3: 后 50 万步 A 组分叉（切换 F1^(s) 续训至 1M） ----------------
        branch_a_root = out_root / "train" / "branch_a_1m"
        branch_a_run_id = f"branch_a_s{s}"
        branch_a_dir = branch_a_root / "TD3" / "pi1_finetune" / branch_a_run_id / "closed" / f"seed_{s}"
        branch_a_marker = branch_a_dir / "branch_a_done.json"
        post_branch_seed = int(s) + POST_BRANCH_ENV_SEED_OFFSET

        if resume and branch_a_marker.is_file():
            b_rec = json.loads(branch_a_marker.read_text(encoding="utf-8"))
            if (
                b_rec.get("manifest_sha256") != manifest_sha
                or b_rec.get("decision_model_sha256") != mid_ledger["f1_ckpt_sha256"]
            ):
                raise RuntimeError(f"branch_a seed={s} 清单或 F1 SHA256 失配")
            branch_a_ledger = _validate_training_run(
                branch_a_dir,
                expected_seed=s,
                expected_total_steps=eff_total_steps,
                expected_critic_updates=exp_full_updates,
                expected_model_path=f1_path,
                expected_env_base_seed=post_branch_seed,
                expected_num_envs=eff_num_envs,
                require_resume_state=False,
                expected_resume_from_dir=shared_run_dir,
                expected_resumed_from_step=eff_midpoint_steps,
                expected_resume_ckpt_sha256=shared_ledger["latest_ckpt_sha256"],
                expected_resume_buffer_sha256=shared_ledger["resume_buffer_sha256"],
            )
            for k_sha in ("latest_ckpt_sha256", "best_ckpt_sha256"):
                if b_rec.get(k_sha) != branch_a_ledger.get(k_sha):
                    raise RuntimeError(
                        f"branch_a seed={s} 标记 {k_sha} 与磁盘文件不一致：{b_rec.get(k_sha)} != {branch_a_ledger.get(k_sha)}"
                    )
            print(f"[Branch-A-1M] Resume verified seed={s}: steps={branch_a_ledger['actual_new_env_steps']}, upd={branch_a_ledger['actual_critic_updates']}", flush=True)
        else:
            if branch_a_dir.exists():
                raise FileExistsError(f"发现未完成或未标记的 branch_a 目录，请手动检查清理后再跑：{branch_a_dir}")
            cfg_s2 = build_ablation_td3_config(
                stage_label="branch_a_500k_to_1m_f1",
                seed=s,
                cfm_ckpt=f1_path,
                val_suite_path=val_suite_p,
                output_root=branch_a_root,
                total_timesteps=eff_total_steps,
                device=dev_str,
                num_envs=eff_num_envs,
                env_seed_override=post_branch_seed,
                smoke=smoke,
            )
            ret_dir = run_trainer(
                cfg_s2,
                "closed",
                s,
                run_id=branch_a_run_id,
                device=dev_str,
                pretrained=None,
                save_resume_state=False,
                resume_from=shared_run_dir,
            )
            if Path(ret_dir).resolve() != branch_a_dir.resolve():
                raise RuntimeError(f"branch_a 输出目录与预期不一致：{ret_dir} != {branch_a_dir}")
            branch_a_ledger = _validate_training_run(
                branch_a_dir,
                expected_seed=s,
                expected_total_steps=eff_total_steps,
                expected_critic_updates=exp_full_updates,
                expected_model_path=f1_path,
                expected_env_base_seed=post_branch_seed,
                expected_num_envs=eff_num_envs,
                require_resume_state=False,
                expected_resume_from_dir=shared_run_dir,
                expected_resumed_from_step=eff_midpoint_steps,
                expected_resume_ckpt_sha256=shared_ledger["latest_ckpt_sha256"],
                expected_resume_buffer_sha256=shared_ledger["resume_buffer_sha256"],
            )
            write_json(branch_a_marker, {"manifest_sha256": manifest_sha, **branch_a_ledger})

        # ---------------- Step 4: 仅评估 A 组（1M 末点 latest.pt + F1 + CapRoute + SafeStep OFF） ----------------
        eval_dir = out_root / "eval" / "group_a" / f"seed_{s}"
        eval_recs, eval_meta = _evaluate_group_a_seed(
            seed=s,
            latest_ckpt=Path(branch_a_ledger["latest_ckpt"]),
            f1_ckpt=f1_path,
            scene_bindings=scene_bindings,
            eval_dir=eval_dir,
            manifest_sha=manifest_sha,
            runtime_fp=eval_runtime_fp,
            device=dev_str,
            resume=resume,
        )
        per_seed_evals[s] = eval_recs
        seed_ledgers[f"seed_{s}"] = {
            "shared_500k": shared_ledger,
            "midpoint_f1": mid_ledger,
            "branch_a_1m": branch_a_ledger,
            "eval_group_a": eval_meta,
        }

    group_a_metrics = _aggregate_group_a_across_seeds(per_seed_evals, seed_seq, smoke=smoke)
    report: dict[str, Any] = {
        "benchmark": "ablation_wosafestep_group_a",
        "manifest_sha256": manifest_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "safestep_enabled": False,
        "total_wall_seconds": float(time.perf_counter() - t_all),
        "seeds": seed_seq,
        "seed_ledgers": seed_ledgers,
        "group_a_metrics": group_a_metrics,
    }
    report_path = out_root / "group_a_report.json"
    write_json(report_path, report)
    report_sha = sha256_file(report_path)
    (out_root / "group_a_report.sha256").write_text(f"{report_sha}  {report_path.name}\n", encoding="utf-8")
    summary_md = _render_group_a_markdown(report)
    (out_root / "group_a_summary.md").write_text(summary_md, encoding="utf-8")
    print(f"\n[DONE] Group A report written to {report_path} (sha256={report_sha[:12]}...)", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CoEvoPatrol 最小消融（w/o SafeStep）A 组全流程执行器")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--pretrain-ckpt", default=DEFAULT_PRETRAIN_CKPT)
    parser.add_argument("--f0-ckpt", default=DEFAULT_PURE_F0_CKPT)
    parser.add_argument("--d0-dataset", default=DEFAULT_PURE_D0_DATASET)
    parser.add_argument("--suite-root", default=DEFAULT_SUITE_ROOT)
    parser.add_argument("--confirm-v3-scene-root", default=DEFAULT_CONFIRM_V3_SCENE_ROOT)
    parser.add_argument("--phase3b-out-root", default=DEFAULT_PHASE3B_OUT_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(PHASE3A_SEEDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--collect-workers", type=int, default=8)
    parser.add_argument("--midpoint-steps", type=int, default=SHARED_MIDPOINT_STEPS)
    parser.add_argument("--total-steps", type=int, default=FULL_BUDGET_STEPS)
    parser.add_argument("--d1-num-legs", type=int, default=MIDPOINT_D1_NUM_LEGS)
    parser.add_argument("--f1-epochs", type=int, default=MIDPOINT_F1_EPOCHS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    run_ablation_group_a(
        output_root=args.output_root,
        pretrain_ckpt=args.pretrain_ckpt,
        f0_ckpt=args.f0_ckpt,
        d0_dataset=args.d0_dataset,
        suite_root=args.suite_root,
        confirm_v3_scene_root=args.confirm_v3_scene_root,
        phase3b_out_root=args.phase3b_out_root,
        seeds=args.seeds,
        device=args.device,
        num_envs=args.num_envs,
        collect_workers=args.collect_workers,
        midpoint_steps=args.midpoint_steps,
        total_steps=args.total_steps,
        d1_num_legs=args.d1_num_legs,
        f1_epochs=args.f1_epochs,
        resume=args.resume,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
