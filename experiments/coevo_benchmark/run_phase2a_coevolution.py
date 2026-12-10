"""CoEvo v3 Phase 2A：Control → Decision 闭环能力协同进化（开发集 dynamic_v2 受控对照）。

核心研究问题与公平协议（Antigravity + Codex 共识）：
  1. 冻结执行栈：Phase 1B `ctrl_legacy_plus_ecs/best.pt`（960k）+ 固定 RH-MPR（`H=4/hold=1`）+ 冻结 `CFM_step0`；
     全程禁止更新 TD3 与 RH-MPR 权重，不引入缓存优化，外部基线保持原生（SFF* 仅作只读参考而非选模目标）。
  2. 全新 180 个名义 patrol8 宿主（`[72000, 72180)`，按宿主严格切分 `110 train / 25 val_select / 25 val_calib / 20 offline_eval`）：
     校验与历史 RL 训练 worker 种子、seed_registry 受保护段、holdout50k、step3b_probe、confirm400k 零种子重叠，
     并校验场景几何指纹与 val_dynamic_8 / dynamic_v2 零碰撞；不混入 OOD 场景。
  3. 生产闭环精确子步结算与 80/20 探索采集：
     通过包裹生产 `CoEvoDreamSelector` 在 `USVEnv` 精确选点物理子步提取特征并在下一决策子步/终止子步结算真实累计增量、
     原生碰撞/损耗、本航段物理子步 4m 低净空面积与本航段 RH-MPR 实际介入率；正确处理顺路访问、回基地与失败到达。
     当默认首跳与同批 CFM 输出的去风险低成本首跳不同时，以独立探索流按 80% 默认 / 20% 探索执行并分报统计。
  4. 三臂同数据严格对照（全部复用同一冻结 `ECS_best + RH-MPR`）：
     - `p2a_ref_cfm0`：100% 冻结旧 `CFM_step0`；
     - `p2a_calib_only`：冻结 `CFM_step0` 权重，仅拟合全局效率正斜率仿射校准 + 独立宿主级 CP95 保守上界与部署同口径样本级二分全局软风险偏移
       （保留原始 `+25` 不可行硬门与到达链时钟，远期边共享同一预先锁定软风险系数并显式声明为远期评分假设）；
     - `p2a_closedloop_cfm`：在完全相同的全局校准之上，仅对实时首跳边叠加轻量状态相关残差头（效率 4 维残差 + 独立非负有上界的
       RH-MPR 介入/低净空压力软代价）；并预登记 `p2a_closedloop_eff_only`（压力权重置零）作内部消融。
  5. 职责隔离与一次开发诊断比较：
     先在 `val_select` 同批 CFM 样本上输出各项代价分解、竞争线路分差、重排率与 0.25 硬门翻转数，在 `offline_eval`
     报告离线拟合指标，再在 dev `dynamic_v2`（400 例，绝不触碰 holdout50k/step3b_probe/confirm400k）一次性评估并配对比较。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from Decision.coevo.closedloop_adapter import (
    EFF_DIM,
    apply_global_calibrator_to_samples,
    build_adapter_summary_tensor,
    fit_closedloop_global_calibrator,
    load_closedloop_adapter,
    save_closedloop_adapter,
    train_closedloop_residual_head,
)
from Decision.coevo.features import (
    DEFAULT_SYSID_STATE,
    _obstacles_to_array,
    extract_context_leg_batch,
)
from Decision.coevo.selector import CoEvoDreamSelector, clear_model_cache
from Decision.coevo.tour_solver import solve_open_tsp, solve_open_tsp_all_first_hops
from Env.env import ENV_PHYSICS_VERSION
from Env.vec_env import compute_worker_seed
from evaluator import evaluate_suite, summarize_records
from experiments.coevo_benchmark.eval_coevo import (
    ShieldedControlAgent,
    make_coevo_decision_config,
)
from experiments.coevo_benchmark.eval_harness import (
    ALL_TEST_SUITES,
    DEFAULT_SUITE_ROOT,
    resolve_suite_paths,
)
from experiments.coevo_benchmark.run_step2b_holdout import (
    _index_episodes_strict,
    clopper_pearson_ci,
    sha256_file,
)
from experiments.coevo_benchmark.run_step3a_orthogonal import (
    DEFAULT_CFM_STEP0_CKPT,
    LEAN_SHIELD_CONFIG,
    STEP3A_CORE_DEPENDENCY_FILES,
    _summarize_arm_pair_step3a,
    collect_runtime_env_fingerprint,
    summarize_three_axis_timing,
)
from experiments.dynamic_benchmark.seed_registry import DYNAMIC_SEED_RANGES, get_protected_seeds
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, json_value, load_checkpoint, project_path, resolve_device, write_json

DEFAULT_PHASE2A_OUT_ROOT = "Results/coevo_experiments/fair_v2/coevo_v3_phase2a_coevolution"
DEFAULT_ECS_BEST_CKPT = (
    "Results/coevo_experiments/fair_v2/coevo_v3_phase1b_ecs/train/ctrl_legacy_plus_ecs/"
    "TD3/pi1_finetune/ctrl_legacy_plus_ecs_seed0/closed/seed_0/models/best.pt"
)
DEFAULT_NATIVE_SFF_EVAL_ROOT = "Results/dynamic_v2_nowall_baselines/evaluations/full/seed_0"

PHASE2A_HOST_SEED_START = 72000
PHASE2A_SPLIT_COUNTS: dict[str, int] = {
    "train": 110,
    "val_select": 25,
    "val_calib": 25,
    "offline_eval": 20,
}
PHASE2A_EXPLORE_PROB = 0.20
PHASE2A_STRESS_CLEAR_THRESH_M = 4.0
PHASE2A_STRESS_WEIGHT = 0.60

PHASE2A_CORE_DEPENDENCY_FILES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *STEP3A_CORE_DEPENDENCY_FILES,
            "Decision/coevo/closedloop_adapter.py",
            "experiments/coevo_benchmark/run_phase2a_coevolution.py",
        )
    )
)

PHASE2A_PROTOCOL: dict[str, Any] = {
    "inference_role": "dev_diagnostic_only_not_confirmation",
    "research_question": (
        "在冻结 Phase 1B 底层执行栈（ctrl_legacy_plus_ecs best.pt + RH-MPR H=4/hold=1）的前提下，"
        "基于全新名义闭环航段实测，状态相关闭环效率与底层干预/低净空压力残差（p2a_closedloop_cfm）"
        "能否在同数据、同全局校准底、同硬门规则下实质胜过状态无关全局闭环校准（p2a_calib_only）与未对齐旧高层（p2a_ref_cfm0）。"
    ),
    "host_split_spec": {
        "seed_start": PHASE2A_HOST_SEED_START,
        "counts": copy.deepcopy(PHASE2A_SPLIT_COUNTS),
        "nominal_only_no_ood_in_training": True,
        "explore_lowcost_prob_when_discordant": PHASE2A_EXPLORE_PROB,
    },
    "adapter_invariants": {
        "ot_cfm_frozen": True,
        "hard_gate_25_uses_raw_cfm_step0_only": True,
        "arrival_chaining_and_geom_soft_clock_uses_raw_cfm_step0_only": True,
        "state_residual_immediate_edges_only": True,
        "stress_penalty_nonnegative_bounded_soft_only": True,
        "stress_weight": PHASE2A_STRESS_WEIGHT,
        "stress_clear_threshold_m": PHASE2A_STRESS_CLEAR_THRESH_M,
        "apply_global_soft_risk_to_future_assumption": True,
        "no_inference_caching_added": True,
    },
    "primary_comparison": "p2a_closedloop_cfm_vs_calib_only_all400",
    "preregistered_internal_ablation": "p2a_closedloop_eff_only（同次运行复用同一冻结残差头、stress_weight=0 直接随主比较一并归因）",
    "practical_thresholds_dev": {
        "min_meaningful_pl_saving_m": 6.0,
        "max_allowed_cf_sr_drop_pp": 1.0,
        "max_allowed_net_par_increase": 0,
    },
}


def _scene_geometry_fingerprint(scene: dict[str, Any]) -> str:
    """对场景核心几何与流场布局生成确定性 SHA256 指纹，用于检验与既有评估集零场景撞车。"""
    payload = {
        "start": [round(float(x), 4) for x in scene.get("start", [])],
        "goal": [round(float(x), 4) for x in scene.get("goal", [])],
        "waypoints": [[round(float(v), 4) for v in wp] for wp in scene.get("waypoints", [])],
        "obstacles": [
            [
                round(float(o["x"]), 4),
                round(float(o["y"]), 4),
                round(float(o["radius"]), 4),
            ]
            for o in scene.get("obstacles", [])
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _collect_forbidden_seeds(*, require_historical: bool = False) -> tuple[set[int], dict[str, Any]]:
    """汇总全部受保护种子、历史 RL worker 种子及三份历史冻结清单（holdout50k/step3b_probe/confirm400k）的主种子与派生种子。"""
    forbidden: set[int] = set(get_protected_seeds())
    for k, (lo, hi) in DYNAMIC_SEED_RANGES.items():
        if k != "controller_train":
            forbidden.update(range(lo, hi))
    # 排除历史 RL 训练常用主种子 0..31 及其 16 worker 派生种子
    for base_s in range(32):
        for w_idx in range(16):
            forbidden.add(int(compute_worker_seed(base_s, w_idx)))

    hist_specs = (
        ("holdout50k", "Results/shared_scenes/dynamic_v2_holdout50k/holdout_manifest.json"),
        ("step3b_probe", "Results/coevo_experiments/fair_v2/dpw_step3b_probe/step3b_probe_manifest.json"),
        ("confirm400k", "Results/coevo_experiments/fair_v2/dpw_step4_confirmation/step4_confirmation_manifest.json"),
    )
    audit: dict[str, Any] = {}

    def _harvest_ints(obj: Any, sink: set[int]) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            sink.add(int(obj))
        elif isinstance(obj, dict):
            for v in obj.values():
                _harvest_ints(v, sink)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _harvest_ints(item, sink)

    def _harvest_suite_file(sp: Path, sink: set[int]) -> None:
        if not sp.exists():
            return
        sobj = json.loads(sp.read_text(encoding="utf-8"))
        _harvest_ints(sobj.get("seeds", []), sink)
        for c in sobj.get("cases", []):
            if "seed" in c and not isinstance(c["seed"], bool):
                sink.add(int(c["seed"]))
            meta = c.get("meta")
            if isinstance(meta, dict) and "rng_seeds" in meta:
                _harvest_ints(meta["rng_seeds"], sink)

    for label, rel in hist_specs:
        p = project_path(rel)
        if not p.exists():
            if require_historical:
                raise FileNotFoundError(f"缺少历史冻结清单，无法完成隔离排重：{p}")
            audit[label] = {"path": str(p), "found": False, "num_seeds": 0}
            continue
        mf = json.loads(p.read_text(encoding="utf-8"))
        seeds_here: set[int] = set()
        # 1) suites 字典（holdout50k / step3b_probe）
        for smeta in (mf.get("suites") or {}).values():
            if isinstance(smeta, dict) and "path" in smeta:
                _harvest_suite_file(Path(smeta["path"]), seeds_here)
            elif isinstance(smeta, dict) and "tracks" in smeta:
                for tm in smeta["tracks"]:
                    if "path" in tm:
                        _harvest_suite_file(Path(tm["path"]), seeds_here)
        # 2) Step 4 专属顶层键（iid_confirm_320 / continual_dynamic / rng_stream_audit）
        iid_meta = mf.get("iid_confirm_320")
        if isinstance(iid_meta, dict) and "path" in iid_meta:
            _harvest_suite_file(Path(iid_meta["path"]), seeds_here)
        cont_meta = mf.get("continual_dynamic")
        if isinstance(cont_meta, dict) and "tracks" in cont_meta:
            for tm in cont_meta["tracks"]:
                if "path" in tm:
                    _harvest_suite_file(Path(tm["path"]), seeds_here)
        rng_audit = mf.get("rng_stream_audit")
        if isinstance(rng_audit, dict):
            for v in rng_audit.values():
                if isinstance(v, int):
                    seeds_here.add(int(v))
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, int):
                            seeds_here.add(int(item))
        # 3) 派生种子列表（structured_derived_seeds）
        s_der = mf.get("structured_derived_seeds")
        if isinstance(s_der, list):
            for item in s_der:
                if isinstance(item, int):
                    seeds_here.add(int(item))
                elif isinstance(item, dict):
                    for fv in item.values():
                        if isinstance(fv, int):
                            seeds_here.add(int(fv))
        forbidden.update(seeds_here)
        audit[label] = {
            "path": str(p.resolve()),
            "found": True,
            "manifest_sha256": sha256_file(p),
            "num_seeds_audited": len(seeds_here),
        }
    return forbidden, audit


def _collect_existing_dev_scene_fingerprints(suite_root: Path) -> set[str]:
    """收集 val_dynamic_8 与 dev dynamic_v2 全部 7 套件的场景几何指纹以核验零重复场景。"""
    fps: set[str] = set()
    suite_paths = resolve_suite_paths(suite_root)
    val_p = suite_root / "full" / "core" / "val_dynamic_8.json"
    if val_p.exists():
        vobj = json.loads(val_p.read_text(encoding="utf-8"))
        for c in vobj.get("cases", []):
            fps.add(_scene_geometry_fingerprint(c["scene"]))
    for sname in ALL_TEST_SUITES:
        sp = suite_paths[sname]
        if sname == "continual_dynamic":
            for tp in sp:
                tobj = json.loads(tp.read_text(encoding="utf-8"))
                for c in tobj.get("cases", []):
                    fps.add(_scene_geometry_fingerprint(c["scene"]))
        else:
            sobj = json.loads(sp.read_text(encoding="utf-8"))
            for c in sobj.get("cases", []):
                fps.add(_scene_geometry_fingerprint(c["scene"]))
    return fps


def generate_and_freeze_phase2a_manifest(
    out_dir: str | Path = DEFAULT_PHASE2A_OUT_ROOT,
    *,
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    ecs_ckpt: str | Path = DEFAULT_ECS_BEST_CKPT,
    cfm_step0_ckpt: str | Path = DEFAULT_CFM_STEP0_CKPT,
    smoke: bool = False,
) -> tuple[Path, str]:
    """生成并冻结 180 个隔离名义 patrol8 宿主场景与 Phase 2A 完整清单及独立 SHA256。"""
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    suite_root_p = project_path(suite_root).resolve()
    suite_paths = resolve_suite_paths(suite_root_p)

    split_counts = (
        {"train": 4, "val_select": 2, "val_calib": 2, "offline_eval": 2}
        if smoke
        else dict(PHASE2A_SPLIT_COUNTS)
    )
    total_hosts = sum(split_counts.values())
    host_seeds = list(range(PHASE2A_HOST_SEED_START, PHASE2A_HOST_SEED_START + total_hosts))

    forbidden, hist_audit = _collect_forbidden_seeds(require_historical=(not smoke))
    overlap = sorted(set(host_seeds) & forbidden)
    if overlap:
        raise RuntimeError(f"Phase 2A 名义宿主种子与历史/受保护段重叠：{overlap[:10]}")
    for s in host_seeds:
        if not (0 <= s < 100000):
            raise RuntimeError(f"Phase 2A 宿主种子 {s} 超出 [0, 100000) 训练域范围")

    existing_fps = _collect_existing_dev_scene_fingerprints(suite_root_p)
    task_cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=32 if smoke else 2000)
    env_probe = build_env(task_cfg, "closed")
    cases: list[dict[str, Any]] = []
    seen_host_fps: set[str] = set()
    try:
        offset = 0
        for split_name, cnt in split_counts.items():
            for local_i in range(cnt):
                sd = host_seeds[offset]
                offset += 1
                env_probe.reset(seed=int(sd))
                scene = json_value(env_probe.get_scene())
                scene["initial_heading"] = float(env_probe.robot.theta)
                fp = _scene_geometry_fingerprint(scene)
                if fp in existing_fps or fp in seen_host_fps:
                    raise RuntimeError(f"Phase 2A 宿主种子 {sd} 场景几何指纹与既有套件或同池宿主撞车！")
                seen_host_fps.add(fp)
                cases.append(
                    {
                        "case_id": f"p2a_{split_name}_{local_i:03d}_seed_{sd}",
                        "split": split_name,
                        "host_idx": offset - 1,
                        "seed": int(sd),
                        "scene_fingerprint": fp,
                        "scene": scene,
                    }
                )
    finally:
        env_probe.close()

    hosts_suite = {
        "schema_version": 3,
        "name": "phase2a_nominal_hosts_180" if not smoke else "phase2a_nominal_hosts_smoke",
        "physics_version": ENV_PHYSICS_VERSION,
        "task": "closed",
        "env": copy.deepcopy(task_cfg["env"]),
        "split_counts": split_counts,
        "seeds": host_seeds,
        "cases": cases,
    }
    hosts_path = out_root / "phase2a_nominal_hosts.json"
    write_json(hosts_path, hosts_suite)
    hosts_sha = sha256_file(hosts_path)

    dev_suites_meta: dict[str, Any] = {}
    total_dev_eps = 0
    for sname in ALL_TEST_SUITES:
        sp = suite_paths[sname]
        if sname == "continual_dynamic":
            tracks = []
            n_cases = 0
            for tp in sp:
                data = json.loads(tp.read_text(encoding="utf-8"))
                cs = data["cases"][:2] if smoke else data["cases"]
                n_cases += len(cs)
                tracks.append({"path": str(tp.resolve()), "num_cases": len(cs), "sha256": sha256_file(tp)})
            dev_suites_meta[sname] = {"tracks": tracks, "num_cases": n_cases}
            total_dev_eps += n_cases
        else:
            data = json.loads(sp.read_text(encoding="utf-8"))
            cs = data["cases"][:2] if smoke else data["cases"]
            dev_suites_meta[sname] = {"path": str(sp.resolve()), "num_cases": len(cs), "sha256": sha256_file(sp)}
            total_dev_eps += len(cs)

    ecs_p = project_path(ecs_ckpt).resolve()
    cfm_p = project_path(cfm_step0_ckpt).resolve()
    manifest = {
        "version": 1,
        "benchmark": "coevo_v3_phase2a_closedloop_coevolution",
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "seed_and_scene_disjointness_verified": True,
        "historical_seed_audit": hist_audit,
        "nominal_hosts_suite": {
            "path": str(hosts_path.resolve()),
            "sha256": hosts_sha,
            "total_hosts": total_hosts,
            "split_counts": split_counts,
            "seed_range": [host_seeds[0], host_seeds[-1]],
        },
        "dev_suite_root": str(suite_root_p),
        "total_dev_episodes_per_arm": int(total_dev_eps),
        "dev_suites": dev_suites_meta,
        "checkpoints": {
            "ecs_best": {"path": str(ecs_p), "sha256": sha256_file(ecs_p)},
            "cfm_step0": {"path": str(cfm_p), "sha256": sha256_file(cfm_p)},
        },
        "code_sha256": {rel: sha256_file(project_path(rel)) for rel in PHASE2A_CORE_DEPENDENCY_FILES},
        "refine_config": copy.deepcopy(LEAN_SHIELD_CONFIG),
        "preregistered_protocol": copy.deepcopy(PHASE2A_PROTOCOL),
    }
    mp = out_root / "phase2a_coevolution_manifest.json"
    write_json(mp, manifest)
    msha = sha256_file(mp)
    (out_root / "phase2a_coevolution_manifest.sha256").write_text(f"{msha}  {mp.name}\n", encoding="utf-8")
    return mp, msha


def verify_phase2a_manifest(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    """严格核验 Phase 2A 冻结清单 SHA256、180 宿主场景文件、dev 场景、检查点、代码依赖与协议不变量。"""
    mp = project_path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"Phase 2A 清单不存在：{mp}")
    exp = str(expected_manifest_sha256 or "").strip().lower()
    if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
        raise RuntimeError(f"必须提供合法 64 位 expected_manifest_sha256：{expected_manifest_sha256!r}")
    actual = sha256_file(mp)
    if actual != exp:
        raise RuntimeError(f"Phase 2A 清单 SHA256 失配：{actual} != {exp}")

    mf = json.loads(mp.read_text(encoding="utf-8"))
    if mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"物理版本失配：{mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if mf.get("refine_config") != LEAN_SHIELD_CONFIG:
        raise RuntimeError("清单 refine_config 与代码锁定 LEAN_SHIELD_CONFIG 不一致")
    if mf.get("preregistered_protocol") != PHASE2A_PROTOCOL:
        raise RuntimeError("清单 preregistered_protocol 与代码锁定 PHASE2A_PROTOCOL 不一致")
    hmeta = mf["nominal_hosts_suite"]
    if sha256_file(hmeta["path"]) != hmeta["sha256"]:
        raise RuntimeError("Phase 2A 名义宿主场景文件 SHA256 失配")
    for sname, smeta in mf["dev_suites"].items():
        if sname == "continual_dynamic":
            for tm in smeta["tracks"]:
                if sha256_file(tm["path"]) != tm["sha256"]:
                    raise RuntimeError(f"dev continual 场景 SHA256 失配：{tm['path']}")
        else:
            if sha256_file(smeta["path"]) != smeta["sha256"]:
                raise RuntimeError(f"dev 场景 SHA256 失配：{sname}")
    for k, cmeta in mf["checkpoints"].items():
        if sha256_file(cmeta["path"]) != cmeta["sha256"]:
            raise RuntimeError(f"检查点 SHA256 失配：{k}")
    cmap = mf.get("code_sha256", {})
    missing = [f for f in PHASE2A_CORE_DEPENDENCY_FILES if f not in cmap]
    if missing:
        raise RuntimeError(f"清单缺少核心代码依赖：{missing}")
    for rel, h in cmap.items():
        if sha256_file(project_path(rel)) != h:
            raise RuntimeError(f"代码文件 SHA256 失配：{rel}")
    return mf, actual


def compute_leg_substep_clearance_metrics(
    traj_xy: np.ndarray,
    domain_runtime: Any,
    fallback_obstacles: list[Any],
    boat_radius: float,
    *,
    t_start: float,
    dt: float = 0.05,
    stress_clear_thresh: float = PHASE2A_STRESS_CLEAR_THRESH_M,
) -> dict[str, float]:
    """按本航段 (t_start, t_end] 真实执行物理子步的分离后轨迹计算局部表面净空代理指标（严禁读取全回合 running min）。

    注意：env.trajectory 记录的是刚体碰撞分离后的位置，因此明确命名为 post_sep_* 代理；
    真实碰撞标签严格独立由 decision_context['collision_substeps'] 在 (t_start, t_end] 增量给出。
    """
    pts = np.asarray(traj_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return {
            "post_sep_min_clear_m": 100.0,
            "post_sep_low_clear_frac_4m": 0.0,
            "post_sep_low_clear_area_4m": 0.0,
        }
    boat_r = float(boat_radius)
    thresh = float(stress_clear_thresh)
    has_dyn = domain_runtime is not None and getattr(domain_runtime, "has_moving_obstacles", False)

    if not has_dyn:
        if not fallback_obstacles:
            return {
                "post_sep_min_clear_m": 100.0,
                "post_sep_low_clear_frac_4m": 0.0,
                "post_sep_low_clear_area_4m": 0.0,
            }
        obs_xy = np.array([[float(o.x), float(o.y)] for o in fallback_obstacles], dtype=np.float64)
        obs_r = np.array([float(o.radius) for o in fallback_obstacles], dtype=np.float64)
        diff = pts[:, None, :] - obs_xy[None, :, :]
        clears = np.hypot(diff[..., 0], diff[..., 1]) - (obs_r[None, :] + boat_r)
        min_per_step = np.min(clears, axis=1)
    else:
        min_per_step = np.empty(len(pts), dtype=np.float64)
        t0 = float(t_start)
        dt_f = float(dt)
        any_obs = False
        for k in range(len(pts)):
            obs_pos, _, obs_rad = domain_runtime.evaluate_obstacles_arrays(t0 + k * dt_f)
            if len(obs_pos) == 0:
                min_per_step[k] = 100.0
                continue
            any_obs = True
            diff = obs_pos - pts[k][None, :]
            min_per_step[k] = float(np.min(np.hypot(diff[:, 0], diff[:, 1]) - (obs_rad + boat_r)))
        if not any_obs:
            return {
                "post_sep_min_clear_m": 100.0,
                "post_sep_low_clear_frac_4m": 0.0,
                "post_sep_low_clear_area_4m": 0.0,
            }

    low_mask = min_per_step < thresh
    low_depth = np.clip((thresh - min_per_step) / max(1e-6, thresh), 0.0, 1.0)
    return {
        "post_sep_min_clear_m": float(np.min(min_per_step)),
        "post_sep_low_clear_frac_4m": float(np.mean(low_mask)),
        "post_sep_low_clear_area_4m": float(np.mean(low_depth)),
    }


def compute_leg_stress_target(
    *,
    rh_interventions: int,
    ctrl_steps: int,
    low_clear_area_4m: float,
    leg_coll: bool,
    dmg_delta: float,
) -> float:
    """将单航段因果 RH-MPR 介入率、4m 低净空面积与真实碰撞/损耗映射为有界非负压力监督目标 ∈ [0, 2.0]。"""
    int_rate = float(rh_interventions) / max(1.0, float(ctrl_steps))
    stress = (
        0.5 * (int_rate / 0.15)
        + 0.5 * float(np.clip(low_clear_area_4m, 0.0, 1.0))
        + (1.0 if leg_coll else 0.0)
        + float(max(0.0, dmg_delta))
    )
    return float(np.clip(stress, 0.0, 2.0))


class _Phase2ACollectionSelector:
    """精确物理子步决策边界闭环采集选择器（包裹冻结 CFM_step0，支持 80/20 探索与零泄露结算）。"""

    def __init__(
        self,
        base_selector: CoEvoDreamSelector,
        env: Any,
        *,
        host_idx: int,
        host_seed: int,
        split: str,
        explore_prob: float = PHASE2A_EXPLORE_PROB,
        record_val_select_snapshots: bool = False,
    ) -> None:
        self.base = base_selector
        self.env = env
        self.host_idx = int(host_idx)
        self.host_seed = int(host_seed)
        self.split = str(split)
        self.explore_prob = float(explore_prob)
        self.record_val_select_snapshots = bool(record_val_select_snapshots)
        self.explore_rng = np.random.default_rng(20260910 + int(host_seed))

        self.strategy = base_selector.strategy
        self.config = base_selector.config
        self.trace: list[dict[str, Any]] = []
        self.leg_records: list[dict[str, Any]] = []
        self.val_select_snapshots: list[dict[str, Any]] = []
        self._active_leg: dict[str, Any] | None = None
        self._rh_step_counters = {
            "ctrl_steps": 0,
            "triggers": 0,
            "interventions": 0,
            "action_delta_l2_sum": 0.0,
            "timeout_fallbacks": 0,
        }

    def record_control_step(
        self,
        *,
        triggered: bool,
        intervened: bool,
        action_delta_l2: float,
        timeout_fallback: bool,
    ) -> None:
        """在每个真实控制步后将 RH-MPR 干预负荷归属到本控制步起点的活跃航段。"""
        if self._active_leg is None:
            return
        self._rh_step_counters["ctrl_steps"] += 1
        self._rh_step_counters["triggers"] += int(bool(triggered))
        self._rh_step_counters["interventions"] += int(bool(intervened))
        self._rh_step_counters["action_delta_l2_sum"] += float(action_delta_l2)
        self._rh_step_counters["timeout_fallbacks"] += int(bool(timeout_fallback))

    def _settle_active_leg(self, context: dict[str, Any], *, is_episode_end: bool) -> None:
        if self._active_leg is None:
            return
        snap = self._active_leg
        self._active_leg = None

        metrics = context.get("metrics", {})
        cur_pl = float(metrics.get("path_length", self.env.path_length))
        cur_pt = float(metrics.get("elapsed_time", self.env.elapsed_time))
        cur_ec = float(metrics.get("energy_proxy", self.env.energy_proxy))
        cur_sm = float(metrics.get("path_smoothness", self.env.path_smoothness))
        cur_dmg = float(context.get("damage", self.env.damage))
        cur_coll_substeps = int(context.get("collision_substeps", getattr(self.env, "_collision_substeps", 0)))
        cur_visited = np.asarray(context["visited"], dtype=np.int8)

        d_pl = max(0.0, cur_pl - snap["start_pl"])
        d_pt = max(0.0, cur_pt - snap["start_pt"])
        d_ec = max(0.0, cur_ec - snap["start_ec"])
        d_sm = max(0.0, cur_sm - snap["start_sm"])
        d_dmg = max(0.0, cur_dmg - snap["start_dmg"])

        traj_end_idx = len(self.env.trajectory)
        # 跳过零时长退化航段（例如同子步瞬时切换），不写入无效样本
        if d_pt <= 1e-9 and traj_end_idx <= int(snap["start_traj_idx"]):
            self._rh_step_counters = {
                "ctrl_steps": 0,
                "triggers": 0,
                "interventions": 0,
                "action_delta_l2_sum": 0.0,
                "timeout_fallbacks": 0,
            }
            return

        # 严格只取本航段 (t_start, t_end] 真实新执行的物理子步，不重复计入起点
        traj_slice = np.asarray(self.env.trajectory[int(snap["start_traj_idx"]) : traj_end_idx], dtype=np.float64)
        clr_info = compute_leg_substep_clearance_metrics(
            traj_slice[:, :2] if len(traj_slice) > 0 else np.zeros((0, 2)),
            getattr(self.env, "_domain_runtime", None),
            self.env._active_obstacles(),
            float(self.env.robot.r),
            t_start=float(snap["start_pt"]) + float(self.env.robot.dt),
            dt=float(self.env.robot.dt),
        )
        # 严格判定是否到达本航段预定目标（顺路访问其他点绝不记作本目标到达）
        intended_wp = int(snap["chosen_wp"])
        if intended_wp == -1:
            reached_intended = bool(is_episode_end and getattr(self.env, "_reason", None) == "success")
            incidental_visit = False
        else:
            reached_intended = bool(cur_visited[intended_wp] == 1)
            newly_visited = np.flatnonzero((cur_visited == 1) & (snap["start_visited"] == 0))
            incidental_visit = bool((not reached_intended) and len(newly_visited) > 0)

        # 使用实时物理子步级 collision_substeps 结算 (t_start, t_end] 真实碰撞，避免控制步末延迟错归下一航段
        leg_coll_substeps = int(cur_coll_substeps - snap["start_coll_substeps"])
        leg_coll = bool(leg_coll_substeps > 0 or d_dmg > 1e-6)
        leg_fail = not reached_intended
        rh = dict(self._rh_step_counters)
        self._rh_step_counters = {
            "ctrl_steps": 0,
            "triggers": 0,
            "interventions": 0,
            "action_delta_l2_sum": 0.0,
            "timeout_fallbacks": 0,
        }
        y_stress = compute_leg_stress_target(
            rh_interventions=rh["interventions"],
            ctrl_steps=rh["ctrl_steps"],
            low_clear_area_4m=clr_info["post_sep_low_clear_area_4m"],
            leg_coll=leg_coll,
            dmg_delta=d_dmg,
        )

        # 严格复用 train_capability.py:_transform_cost_raw 口径：Sm(idx=3) 先 log1p 再按 norm_stats 标准化！
        ns = self.base.model_meta.get("norm_stats", {})
        c_mean = np.asarray(ns.get("cost_mean", [60.0, 25.0, 40000.0, 2.0, 0.0]), dtype=np.float64)
        c_std = np.asarray(ns.get("cost_std", [30.0, 15.0, 25000.0, 3.0, 1.0]), dtype=np.float64)
        cost_raw_4 = np.array([d_pl, d_pt, d_ec, d_sm], dtype=np.float64)
        cost_trans_4 = np.array([d_pl, d_pt, d_ec, math.log1p(max(0.0, d_sm))], dtype=np.float64)
        cost_norm_4 = (cost_trans_4 - c_mean[:EFF_DIM]) / np.maximum(c_std[:EFF_DIM], 1e-6)

        self.leg_records.append(
            {
                "host_idx": self.host_idx,
                "host_seed": self.host_seed,
                "split": self.split,
                "decision_idx": int(snap["decision_idx"]),
                "t_start": float(snap["start_pt"]),
                "t_end": float(cur_pt),
                "chosen_wp": intended_wp,
                "g_cfm_wp": int(snap["g_cfm_wp"]),
                "g_lowcost_wp": int(snap["g_lowcost_wp"]),
                "behavior": str(snap["behavior"]),
                "choose_prob": float(snap["choose_prob"]),
                "is_return_goal": bool(intended_wp == -1),
                "reached_intended": bool(reached_intended),
                "incidental_visit": bool(incidental_visit),
                "leg_coll": bool(leg_coll),
                "leg_coll_substeps": int(leg_coll_substeps),
                "leg_fail": bool(leg_fail),
                "dmg_delta": float(d_dmg),
                "cost_raw_4": cost_raw_4.astype(np.float32),
                "cost_norm_4": cost_norm_4.astype(np.float32),
                "post_sep_min_clear_m": float(clr_info["post_sep_min_clear_m"]),
                "post_sep_low_clear_frac_4m": float(clr_info["post_sep_low_clear_frac_4m"]),
                "post_sep_low_clear_area_4m": float(clr_info["post_sep_low_clear_area_4m"]),
                "rh_ctrl_steps": int(rh["ctrl_steps"]),
                "rh_triggers": int(rh["triggers"]),
                "rh_interventions": int(rh["interventions"]),
                "rh_action_delta_l2_sum": float(rh["action_delta_l2_sum"]),
                "rh_timeout_fallbacks": int(rh["timeout_fallbacks"]),
                "y_stress": float(y_stress),
                # 冻结 CFM_step0 在精确选点子步的原始表征与预测
                "h_leg": snap["h_leg"].astype(np.float32),
                "cost_mean_raw": snap["cost_mean_raw"].astype(np.float32),
                "cost_ucb_raw": snap["cost_ucb_raw"].astype(np.float32),
                "p_coll_mean_raw": float(snap["p_coll_mean_raw"]),
                "p_coll_ucb_raw": float(snap["p_coll_ucb_raw"]),
                "p_fail_mean_raw": float(snap["p_fail_mean_raw"]),
                "dmg_mean_raw": float(snap["dmg_mean_raw"]),
                "dmg_ucb_raw": float(snap["dmg_ucb_raw"]),
                # 样本级原始输出（用于精确样本级校准评估）
                "cost_s_raw": snap["cost_s_raw"].astype(np.float32),
                "coll_logit_s": snap["coll_logit_s"].astype(np.float32),
                "fail_logit_s": snap["fail_logit_s"].astype(np.float32),
                "dmg_s": snap["dmg_s"].astype(np.float32),
                "ver_dmg_raw_s": snap["ver_dmg_raw_s"].astype(np.float32),
            }
        )

    def _predict_with_samples(
        self,
        context: dict[str, Any],
        pairs: list[tuple[np.ndarray, np.ndarray, bool]],
        *,
        num_samples: int,
        pair_init_states: list[dict[str, Any] | None] | None = None,
    ) -> dict[str, np.ndarray]:
        """复用冻结 CFM_step0 同一次前向采样，同时保留样本级中间量供精确校准与诊断。"""
        egos, obs_b, mask_b = extract_context_leg_batch(
            context, pairs, sysid_state=DEFAULT_SYSID_STATE, pair_init_states=pair_init_states
        )
        t_ego = torch.as_tensor(egos, dtype=torch.float32, device=self.base.device)
        t_obs = torch.as_tensor(obs_b, dtype=torch.float32, device=self.base.device)
        t_mask = torch.as_tensor(mask_b, dtype=torch.float32, device=self.base.device)
        model = self.base.model
        with torch.no_grad():
            h_leg = model.encoder(t_ego, t_obs, t_mask)
            B = int(h_leg.shape[0])
            K = int(num_samples)
            samples = model.sample_joint(
                h_leg,
                num_samples=K,
                num_steps=int(self.base.config["cfm_steps"]),
                generator=self.base._rng_gen,
            )
            traj_s = samples[:, :, :32]
            arr_s = samples[:, :, 32:39]
            cost_s = samples[:, :, 39:44]
            dmg_log_s = samples[:, :, 44].clamp(0.0, 2.8)
            dmg_s = torch.expm1(dmg_log_s) / 10.0

            h_rep = h_leg.unsqueeze(1).expand(B, K, -1)
            ver_in = torch.cat([h_rep, traj_s], dim=-1).reshape(B * K, -1)
            ver_out = model.real_verifier(ver_in).view(B, K, 3)
            prior_out = model.prior_risk_head(h_leg)
            temp = float(model.coll_temperature.item())
            coll_logit_s = 0.6 * ver_out[:, :, 0] + 0.4 * prior_out[:, 0:1]
            fail_logit_s = 0.6 * ver_out[:, :, 1] + 0.4 * prior_out[:, 1:2]
            ver_dmg_raw_s = torch.expm1(torch.nn.functional.softplus(ver_out[:, :, 2]).clamp(0.0, 2.8)) / 10.0

            ident_cal = {
                "eff_slope": [1.0, 1.0, 1.0, 1.0],
                "eff_intercept": [0.0, 0.0, 0.0, 0.0],
                "coll_logit_offset": 0.0,
                "fail_logit_offset": 0.0,
                "dmg_scale": 1.0,
                "apply_soft_risk_to_future": False,
            }
            agg = apply_global_calibrator_to_samples(
                cost_s=cost_s,
                coll_logit_s=coll_logit_s,
                fail_logit_s=fail_logit_s,
                dmg_s=dmg_s,
                ver_dmg_raw_s=ver_dmg_raw_s,
                temp=temp,
                online_risk_bias=0.0,
                kappa=float(self.base.config["kappa"]),
                cvar_alpha=float(self.base.config["cvar_alpha"]),
                calibrator=ident_cal,
                is_future_batch=False,
            )
            agg["arrival_mean"] = arr_s.mean(dim=1)
            agg["traj_samples"] = traj_s
            agg["h_leg"] = h_leg
            agg["cost_s_raw"] = cost_s
            agg["coll_logit_s"] = coll_logit_s
            agg["fail_logit_s"] = fail_logit_s
            agg["dmg_s"] = dmg_s
            agg["ver_dmg_raw_s"] = ver_dmg_raw_s
            return {k: v.detach().cpu().numpy() for k, v in agg.items()}

    def __call__(self, context: dict[str, Any]) -> int:
        # 先在精确选点子步结算上一段活跃航段
        self._settle_active_leg(context, is_episode_end=False)

        visited = np.asarray(context["visited"], dtype=np.int8)
        remaining = np.flatnonzero(visited == 0)
        pos = np.asarray(context["position"], dtype=np.float64).reshape(2)
        wps = np.asarray(context["waypoints"], dtype=np.float64)
        goal = np.asarray(context["goal"], dtype=np.float64).reshape(2)
        cur_dmg = float(context.get("damage", 0.0))
        metrics = context.get("metrics", {})
        dec_idx = len(self.trace)

        if len(remaining) == 0:
            # 回基地末段：同样采集真实闭环特征与标签
            imm_pairs = [(pos, goal, True)]
            imm_pred = self._predict_with_samples(
                context, imm_pairs, num_samples=int(self.base.config["cfm_samples_immediate"])
            )
            chosen_wp = -1
            g_cfm_wp = -1
            g_lowcost_wp = -1
            behavior = "identical_or_forced"
            choose_prob = 1.0
            chosen_local = 0
        else:
            n = len(remaining)
            node_pos = [pos] + [wps[int(idx)] for idx in remaining] + [goal]
            dim = n + 2
            imm_pairs = [(node_pos[0], node_pos[j], True) for j in range(1, n + 1)]
            imm_pred = self._predict_with_samples(
                context, imm_pairs, num_samples=int(self.base.config["cfm_samples_immediate"])
            )
            c_risk_imm, imm_feas = self.base._score_edges(
                imm_pred, cur_dmg, context=context, pairs=imm_pairs, include_risk=True
            )
            c_opt_imm, _ = self.base._score_edges(
                imm_pred, cur_dmg, context=context, pairs=imm_pairs, include_risk=False
            )

            fut_pairs: list[tuple[np.ndarray, np.ndarray, bool]] = []
            fut_coords: list[tuple[int, int]] = []
            for i in range(1, n + 1):
                for j in range(1, dim):
                    if i == j:
                        continue
                    fut_pairs.append((node_pos[i], node_pos[j], False))
                    fut_coords.append((i, j))

            fut_pred = None
            if fut_pairs:
                from Decision.coevo.features import decode_arrival_local_to_world

                cur_vec = np.asarray(context["current"], dtype=np.float64).reshape(2)
                ns = self.base.model_meta.get("norm_stats", {})
                pt_mean = float(ns.get("cost_mean", [0, 30, 0, 0, 0])[1])
                pt_std = float(ns.get("cost_std", [1, 20, 1, 1, 1])[1])
                arr_by_node: dict[int, dict[str, Any]] = {}
                for k_idx in range(n):
                    node_id = k_idx + 1
                    w_arr = decode_arrival_local_to_world(
                        imm_pred["arrival_mean"][k_idx], node_pos[0], node_pos[node_id], cur_vec
                    )
                    w_arr["damage"] = float(np.clip(cur_dmg + float(imm_pred["dmg_mean_raw"][k_idx]), 0.0, 0.99))
                    w_arr["time_offset"] = max(2.0, float(imm_pred["cost_mean_raw"][k_idx, 1]) * pt_std + pt_mean)
                    arr_by_node[node_id] = w_arr
                fut_inits = [arr_by_node.get(u) for (u, _) in fut_coords]
                fut_pred = self._predict_with_samples(
                    context,
                    fut_pairs,
                    num_samples=int(self.base.config["cfm_samples_future"]),
                    pair_init_states=fut_inits,
                )
                c_risk_fut, _ = self.base._score_edges(
                    fut_pred, cur_dmg, context=context, pairs=fut_pairs, include_risk=True, is_future_batch=True
                )
                c_opt_fut, _ = self.base._score_edges(
                    fut_pred, cur_dmg, context=context, pairs=fut_pairs, include_risk=False, is_future_batch=True
                )
            else:
                c_risk_fut = np.zeros(0, dtype=np.float64)
                c_opt_fut = np.zeros(0, dtype=np.float64)

            risk_mat = np.full((dim, dim), 1e9, dtype=np.float64)
            opt_mat = np.full((dim, dim), 1e9, dtype=np.float64)
            np.fill_diagonal(risk_mat, 0.0)
            np.fill_diagonal(opt_mat, 0.0)
            for idx_e, j_node in enumerate(range(1, n + 1)):
                risk_mat[0, j_node] = float(c_risk_imm[idx_e])
                opt_mat[0, j_node] = float(c_opt_imm[idx_e])
            for idx_e, (u, v) in enumerate(fut_coords):
                risk_mat[u, v] = float(c_risk_fut[idx_e])
                opt_mat[u, v] = float(c_opt_fut[idx_e])

            tour_cfm, _ = solve_open_tsp(risk_mat)
            tour_opt, _ = solve_open_tsp(opt_mat)
            cfm_local = int(tour_cfm[0] - 1) if len(tour_cfm) >= 1 else 0
            opt_local = int(tour_opt[0] - 1) if len(tour_opt) >= 1 else 0
            g_cfm_wp = int(remaining[cfm_local])
            g_lowcost_wp = int(remaining[opt_local])

            if len(remaining) >= 2 and g_cfm_wp != g_lowcost_wp and self.explore_prob > 0.0:
                if float(self.explore_rng.random()) < self.explore_prob:
                    chosen_local = opt_local
                    chosen_wp = g_lowcost_wp
                    behavior = "explore_lowcost"
                    choose_prob = float(self.explore_prob)
                else:
                    chosen_local = cfm_local
                    chosen_wp = g_cfm_wp
                    behavior = "default"
                    choose_prob = float(1.0 - self.explore_prob)
            else:
                chosen_local = cfm_local
                chosen_wp = g_cfm_wp
                behavior = "identical_or_forced"
                choose_prob = 1.0

            # 在 val_select 上保存同批 CFM 样本快照，供三臂精确重排/分差/硬门翻转诊断（无需重跑环境）
            if self.record_val_select_snapshots and len(remaining) >= 2:
                self.val_select_snapshots.append(
                    {
                        "host_idx": self.host_idx,
                        "decision_idx": dec_idx,
                        "cur_damage": cur_dmg,
                        "remaining": [int(x) for x in remaining],
                        "context_light": {
                            "boat_radius": float(context["boat_radius"]),
                            "current": np.asarray(context["current"], dtype=np.float64).copy(),
                            "obstacles": copy.deepcopy(context["obstacles"]),
                        },
                        "imm_pairs": [(np.asarray(a, dtype=np.float64).copy(), np.asarray(b, dtype=np.float64).copy(), bool(fl)) for a, b, fl in imm_pairs],
                        "fut_pairs": [(np.asarray(a, dtype=np.float64).copy(), np.asarray(b, dtype=np.float64).copy(), bool(fl)) for a, b, fl in fut_pairs],
                        "fut_coords": list(fut_coords),
                        "imm_pred_raw": copy.deepcopy(imm_pred),
                        "fut_pred_raw": copy.deepcopy(fut_pred),
                    }
                )

        self._active_leg = {
            "decision_idx": dec_idx,
            "chosen_wp": chosen_wp,
            "g_cfm_wp": g_cfm_wp,
            "g_lowcost_wp": g_lowcost_wp,
            "behavior": behavior,
            "choose_prob": choose_prob,
            "start_pl": float(metrics.get("path_length", self.env.path_length)),
            "start_pt": float(metrics.get("elapsed_time", self.env.elapsed_time)),
            "start_ec": float(metrics.get("energy_proxy", self.env.energy_proxy)),
            "start_sm": float(metrics.get("path_smoothness", self.env.path_smoothness)),
            "start_dmg": cur_dmg,
            "start_coll_substeps": int(context.get("collision_substeps", getattr(self.env, "_collision_substeps", 0))),
            "start_traj_idx": len(self.env.trajectory),
            "start_visited": visited.copy(),
            "h_leg": imm_pred["h_leg"][chosen_local].copy(),
            "cost_mean_raw": imm_pred["cost_mean_raw"][chosen_local].copy(),
            "cost_ucb_raw": imm_pred["cost_ucb_raw"][chosen_local].copy(),
            "p_coll_mean_raw": float(imm_pred["p_coll_mean_raw"][chosen_local]),
            "p_coll_ucb_raw": float(imm_pred["p_coll_ucb_raw"][chosen_local]),
            "p_fail_mean_raw": float(imm_pred["p_fail_mean_raw"][chosen_local]),
            "dmg_mean_raw": float(imm_pred["dmg_mean_raw"][chosen_local]),
            "dmg_ucb_raw": float(imm_pred["dmg_ucb_raw"][chosen_local]),
            "cost_s_raw": imm_pred["cost_s_raw"][chosen_local].copy(),
            "coll_logit_s": imm_pred["coll_logit_s"][chosen_local].copy(),
            "fail_logit_s": imm_pred["fail_logit_s"][chosen_local].copy(),
            "dmg_s": imm_pred["dmg_s"][chosen_local].copy(),
            "ver_dmg_raw_s": imm_pred["ver_dmg_raw_s"][chosen_local].copy(),
        }
        self.trace.append(
            {
                "elapsed_time": float(context.get("elapsed_time", 0.0)),
                "chosen": int(chosen_wp),
                "g_cfm": int(g_cfm_wp),
                "g_lowcost": int(g_lowcost_wp),
                "behavior": behavior,
                "choose_prob": float(choose_prob),
            }
        )
        return int(chosen_wp)

    def finish(self, context: dict[str, Any]) -> None:
        self._settle_active_leg(context, is_episode_end=True)

    def summary(self) -> dict[str, Any]:
        return {"decision_count": len(self.trace), "legs_settled": len(self.leg_records)}


def collect_phase2a_closedloop_dataset(
    hosts_suite: dict[str, Any],
    *,
    ecs_ckpt: Path,
    cfm_ckpt: Path,
    device: str,
    refine_config: dict[str, Any],
    explore_prob: float = PHASE2A_EXPLORE_PROB,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """在 180 个隔离名义宿主上运行冻结 `ECS_best + RH-MPR`，采集精确子步闭环航段数据集。"""
    base_agent, encoder, _ = load_checkpoint(ecs_ckpt, device)
    clear_model_cache()
    all_legs: list[dict[str, Any]] = []
    val_select_snaps: list[dict[str, Any]] = []
    total_ctrl_steps = 0
    total_substeps = 0
    host_outcomes: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for case in hosts_suite["cases"]:
        sd = int(case["seed"])
        h_idx = int(case["host_idx"])
        split = str(case["split"])
        dec_cfg = make_coevo_decision_config(
            "coevo_cfm",
            cfm_ckpt,
            device=device,
            replan_mode="closed_loop",
            enable_midleg_replan=False,
            enable_online_calibration=False,
            enable_nearfield_stress=False,
            seed=0,
        )
        base_sel = CoEvoDreamSelector(dec_cfg)
        env = build_env({"task": "closed", "env": copy.deepcopy(hosts_suite["env"])}, "closed", scene=case["scene"])
        col_sel = _Phase2ACollectionSelector(
            base_sel,
            env,
            host_idx=h_idx,
            host_seed=sd,
            split=split,
            explore_prob=explore_prob if split == "train" else 0.0,
            record_val_select_snapshots=(split == "val_select"),
        )
        env.target_selector = col_sel
        agent = ShieldedControlAgent(
            base_agent,
            base_agent,
            encoder,
            mode=str(refine_config.get("shield_mode", "rollout")),
            horizon_steps=int(refine_config.get("shield_horizon", 4)),
            escape_hold_steps=int(refine_config.get("shield_escape_hold", 1)),
            trigger_clear_m=float(refine_config.get("shield_trigger_clear", 7.5)),
            trigger_proj_s=float(refine_config.get("shield_trigger_proj_s", 2.0)),
            d_safe=float(refine_config.get("shield_d_safe", 1.2)),
            radius_inflate=float(refine_config.get("shield_radius_inflate", 1.25)),
            timeout_ms=float(refine_config.get("shield_timeout_ms", 8.0)),
        )
        try:
            agent.prepare_episode(keep_state=False)
            obs, _ = env.reset(seed=sd)
            agent.on_episode_start(obs, keep_state=False)
            terminated = truncated = False
            while not (terminated or truncated):
                prev_obs = obs
                state = encoder(prev_obs)
                tr_b = int(agent.shield._triggers)
                int_b = int(agent.shield._interventions)
                fb_b = int(agent.shield._timeout_fallbacks)
                a_nom = np.asarray(base_agent.act(state, deterministic=True), dtype=np.float32)
                action = np.asarray(agent.act(state, deterministic=True, obs=prev_obs), dtype=np.float32)
                did_tr = int(agent.shield._triggers) > tr_b
                did_int = int(agent.shield._interventions) > int_b
                did_fb = int(agent.shield._timeout_fallbacks) > fb_b
                a_delta = float(np.linalg.norm(action - a_nom))
                # 归属到本控制步起点的活跃航段（env.step 内部若到点会触发下一个航段切换）
                col_sel.record_control_step(
                    triggered=did_tr,
                    intervened=did_int,
                    action_delta_l2=a_delta,
                    timeout_fallback=did_fb,
                )
                obs, _, terminated, truncated, info = env.step(action)
                agent.on_step_end(prev_obs, action, obs, info)
                total_ctrl_steps += 1
            total_substeps += max(0, len(env.trajectory) - 1)
            all_legs.extend(col_sel.leg_records)
            val_select_snaps.extend(col_sel.val_select_snapshots)
            host_outcomes.append(
                {
                    "host_idx": h_idx,
                    "seed": sd,
                    "split": split,
                    "success": bool(info["success"]),
                    "collision": bool(info["collision"]),
                    "paralyzed": bool(info.get("paralyzed", False)),
                    "damage": float(info.get("damage", 0.0)),
                    "step_count": int(info["step_count"]),
                    "legs_settled": len(col_sel.leg_records),
                }
            )
        finally:
            env.close()

    # 按 split 与行为组（default / explore_lowcost / identical_or_forced）分项统计采集账本
    def _group_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
        if not recs:
            return {"n_legs": 0, "n_hosts": 0}
        return {
            "n_legs": len(recs),
            "n_hosts": len({r["host_idx"] for r in recs}),
            "reached_intended_rate": float(np.mean([1.0 if r["reached_intended"] else 0.0 for r in recs])),
            "incidental_visit_rate": float(np.mean([1.0 if r["incidental_visit"] else 0.0 for r in recs])),
            "coll_count": int(sum(1 for r in recs if r["leg_coll"])),
            "coll_rate": float(np.mean([1.0 if r["leg_coll"] else 0.0 for r in recs])),
            "dmg_mean": float(np.mean([r["dmg_delta"] for r in recs])),
            "rh_intervention_legs": int(sum(1 for r in recs if r["rh_interventions"] > 0)),
            "stress_mean": float(np.mean([r["y_stress"] for r in recs])),
            "stress_p90": float(np.quantile([r["y_stress"] for r in recs], 0.90)),
            "post_sep_low_clear_area_4m_mean": float(np.mean([r["post_sep_low_clear_area_4m"] for r in recs])),
        }

    by_split = {sp: _group_stats([r for r in all_legs if r["split"] == sp]) for sp in PHASE2A_SPLIT_COUNTS}
    train_legs = [r for r in all_legs if r["split"] == "train"]
    train_by_behavior = {
        bh: _group_stats([r for r in train_legs if r["behavior"] == bh])
        for bh in ("default", "explore_lowcost", "identical_or_forced")
    }
    ledger = {
        "total_hosts": len(host_outcomes),
        "total_legs": len(all_legs),
        "total_control_steps": int(total_ctrl_steps),
        "total_physics_substeps": int(total_substeps),
        "wall_seconds": float(time.perf_counter() - t0),
        "train_split_note": "训练标签仅覆盖实际执行航段（train 组含 80/20 分歧探索，其余组 100% 生产默认），不宣称全候选支持。",
        "by_split": by_split,
        "train_by_behavior": train_by_behavior,
        "host_cf_sr_by_split": {
            sp: float(
                np.mean([1.0 if (h["success"] and not h["collision"]) else 0.0 for h in host_outcomes if h["split"] == sp])
            )
            for sp in PHASE2A_SPLIT_COUNTS
            if any(h["split"] == sp for h in host_outcomes)
        },
    }
    return all_legs, val_select_snaps, ledger


def _score_val_select_snapshots_comparison(
    snaps: list[dict[str, Any]],
    *,
    cfm_ckpt: Path,
    adapter_bundles: dict[str, dict[str, Any] | None],
    device: str,
) -> dict[str, Any]:
    """在完全同一批 val_select CFM 生成样本上对比各臂各项代价、竞争线路分差、重排率与 0.25 硬门翻转数。"""
    if not snaps:
        return {"num_decisions": 0}
    dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        cfm_ckpt,
        device=device,
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
        seed=0,
    )
    sel = CoEvoDreamSelector(dec_cfg)
    temp = float(sel.model.coll_temperature.item())
    kappa = float(sel.config["kappa"])
    cvar_alpha = float(sel.config["cvar_alpha"])
    dev_t = torch.device(device)

    arm_choices: dict[str, list[int]] = {k: [] for k in adapter_bundles}
    arm_stats: dict[str, dict[str, list[float]]] = {
        k: {
            "eff": [],
            "soft_risk": [],
            "infeas_pen": [],
            "stress_pen": [],
            "margin": [],
            "infeas_count": [],
            "hard_gate_flips": [],
        }
        for k in adapter_bundles
    }
    raw_infeas_flags_per_dec: list[np.ndarray] = []

    for sn in snaps:
        n = len(sn["remaining"])
        dim = n + 2
        cur_dmg = float(sn["cur_damage"])
        ctx_l = sn["context_light"]
        imm_raw = sn["imm_pred_raw"]
        fut_raw = sn["fut_pred_raw"]

        raw_feas_ref = (
            np.clip(imm_raw["p_coll_ucb_raw"], 1e-4, 0.999) <= float(sel.config["coll_threshold"])
        ) & (cur_dmg + np.clip(imm_raw["dmg_ucb_raw"], 0.0, 1.5) < 1.0 - float(sel.config["damage_margin"]))
        raw_infeas_flags_per_dec.append(raw_feas_ref)

        for aname, bundle in adapter_bundles.items():
            sel.adapter_bundle = bundle
            if bundle is None:
                imm_p = imm_raw
                fut_p = fut_raw
            else:
                with torch.no_grad():
                    imm_t = apply_global_calibrator_to_samples(
                        cost_s=torch.as_tensor(imm_raw["cost_s_raw"], device=dev_t),
                        coll_logit_s=torch.as_tensor(imm_raw["coll_logit_s"], device=dev_t),
                        fail_logit_s=torch.as_tensor(imm_raw["fail_logit_s"], device=dev_t),
                        dmg_s=torch.as_tensor(imm_raw["dmg_s"], device=dev_t),
                        ver_dmg_raw_s=torch.as_tensor(imm_raw["ver_dmg_raw_s"], device=dev_t),
                        temp=temp,
                        online_risk_bias=0.0,
                        kappa=kappa,
                        cvar_alpha=cvar_alpha,
                        calibrator=bundle["calibrator"],
                        is_future_batch=False,
                    )
                    imm_t["traj_samples"] = torch.as_tensor(imm_raw["traj_samples"], device=dev_t)
                    imm_t["stress_pred"] = torch.zeros((n,), device=dev_t, dtype=torch.float32)
                    rh = bundle.get("residual_head")
                    if rh is not None and bundle.get("mode") in ("closedloop_full", "closedloop_eff_only"):
                        h_t = torch.as_tensor(imm_raw["h_leg"], device=dev_t)
                        sm_t = build_adapter_summary_tensor(
                            imm_t["cost_mean"], imm_t["cost_ucb"], imm_t["p_coll_ucb"], imm_t["dmg_ucb"]
                        )
                        de, sp = rh(h_t, sm_t)
                        pad0 = torch.zeros((n, 1), device=dev_t, dtype=de.dtype)
                        d5 = torch.cat([de, pad0], dim=-1)
                        imm_t["cost_mean"] = imm_t["cost_mean"] + d5
                        imm_t["cost_ucb"] = imm_t["cost_ucb"] + d5
                        if bundle.get("mode") == "closedloop_full":
                            imm_t["stress_pred"] = sp
                    imm_p = {k: v.detach().cpu().numpy() for k, v in imm_t.items()}

                    if fut_raw is not None:
                        fut_t = apply_global_calibrator_to_samples(
                            cost_s=torch.as_tensor(fut_raw["cost_s_raw"], device=dev_t),
                            coll_logit_s=torch.as_tensor(fut_raw["coll_logit_s"], device=dev_t),
                            fail_logit_s=torch.as_tensor(fut_raw["fail_logit_s"], device=dev_t),
                            dmg_s=torch.as_tensor(fut_raw["dmg_s"], device=dev_t),
                            ver_dmg_raw_s=torch.as_tensor(fut_raw["ver_dmg_raw_s"], device=dev_t),
                            temp=temp,
                            online_risk_bias=0.0,
                            kappa=kappa,
                            cvar_alpha=cvar_alpha,
                            calibrator=bundle["calibrator"],
                            is_future_batch=True,
                        )
                        fut_p = {k: v.detach().cpu().numpy() for k, v in fut_t.items()}
                    else:
                        fut_p = None

            c_eff_imm, _ = sel._score_edges(imm_p, cur_dmg, context=ctx_l, pairs=sn["imm_pairs"], include_risk=False)
            c_tot_imm, feas_imm = sel._score_edges(imm_p, cur_dmg, context=ctx_l, pairs=sn["imm_pairs"], include_risk=True)
            infeas_pen_v = np.where(feas_imm, 0.0, float(sel.config["infeasible_penalty"]))
            stress_pen_v = (
                float(bundle.get("stress_weight", 0.0)) * np.clip(imm_p.get("stress_pred", 0.0), 0.0, 2.0)
                if (bundle is not None and "stress_pred" in imm_p)
                else np.zeros(n, dtype=np.float64)
            )
            soft_risk_v = c_tot_imm - c_eff_imm - infeas_pen_v - stress_pen_v

            mat = np.full((dim, dim), 1e9, dtype=np.float64)
            np.fill_diagonal(mat, 0.0)
            for idx_e, j_node in enumerate(range(1, n + 1)):
                mat[0, j_node] = float(c_tot_imm[idx_e])
            if fut_p is not None:
                c_tot_fut, _ = sel._score_edges(
                    fut_p, cur_dmg, context=ctx_l, pairs=sn["fut_pairs"], include_risk=True, is_future_batch=True
                )
                for idx_e, (u, v) in enumerate(sn["fut_coords"]):
                    mat[u, v] = float(c_tot_fut[idx_e])

            best_tour, best_total, _, cont_costs = solve_open_tsp_all_first_hops(mat)
            if cont_costs is not None:
                hop_totals = [(j_node, float(mat[0, j_node]) + float(cont_costs[j_node])) for j_node in range(1, n + 1)]
                ranked = sorted(hop_totals, key=lambda kv: (kv[1], kv[0]))
                best_node = int(ranked[0][0])
                margin = float(ranked[1][1] - ranked[0][1]) if len(ranked) >= 2 else 0.0
            else:
                best_node = int(best_tour[0]) if best_tour else 1
                margin = 0.0
            arm_choices[aname].append(int(sn["remaining"][best_node - 1]))
            arm_stats[aname]["eff"].append(float(np.mean(c_eff_imm)))
            arm_stats[aname]["soft_risk"].append(float(np.mean(soft_risk_v)))
            arm_stats[aname]["infeas_pen"].append(float(np.mean(infeas_pen_v)))
            arm_stats[aname]["stress_pen"].append(float(np.mean(stress_pen_v)))
            arm_stats[aname]["margin"].append(margin)
            arm_stats[aname]["infeas_count"].append(float(np.sum(~feas_imm)))
            arm_stats[aname]["hard_gate_flips"].append(float(np.sum(feas_imm != raw_feas_ref)))

    ref_ch = arm_choices.get("p2a_ref_cfm0", [])
    cal_ch = arm_choices.get("p2a_calib_only", [])
    out: dict[str, Any] = {"num_decisions": len(snaps), "arms": {}}
    for aname in adapter_bundles:
        st = arm_stats[aname]
        ch = arm_choices[aname]
        out["arms"][aname] = {
            "mean_eff_cost": float(np.mean(st["eff"])),
            "mean_soft_risk": float(np.mean(st["soft_risk"])),
            "mean_infeas_pen": float(np.mean(st["infeas_pen"])),
            "mean_stress_pen": float(np.mean(st["stress_pen"])),
            "mean_competing_route_margin": float(np.mean(st["margin"])),
            "total_hard_infeasible_edges": int(round(sum(st["infeas_count"]))),
            "hard_gate_flips_vs_ref": int(round(sum(st["hard_gate_flips"]))),
            "rerank_rate_vs_ref": float(np.mean([1.0 if a != b else 0.0 for a, b in zip(ch, ref_ch)])) if ref_ch else 0.0,
            "rerank_rate_vs_calib_only": float(np.mean([1.0 if a != b else 0.0 for a, b in zip(ch, cal_ch)])) if cal_ch else 0.0,
        }
    return out


def _compute_calibrated_leg_arrays(
    legs: list[dict[str, Any]],
    *,
    calibrator: dict[str, Any],
    temp: float,
    kappa: float,
    cvar_alpha: float,
) -> dict[str, np.ndarray]:
    """用共享全局校准器在样本级前推一批闭环航段，返回供残差头训练与离线评估的数组。"""
    n = len(legs)
    if n == 0:
        return {}
    cost_s = torch.as_tensor(np.stack([r["cost_s_raw"] for r in legs], axis=0), dtype=torch.float32)
    coll_ls = torch.as_tensor(np.stack([r["coll_logit_s"] for r in legs], axis=0), dtype=torch.float32)
    fail_ls = torch.as_tensor(np.stack([r["fail_logit_s"] for r in legs], axis=0), dtype=torch.float32)
    dmg_s = torch.as_tensor(np.stack([r["dmg_s"] for r in legs], axis=0), dtype=torch.float32)
    ver_d = torch.as_tensor(np.stack([r["ver_dmg_raw_s"] for r in legs], axis=0), dtype=torch.float32)

    with torch.no_grad():
        agg = apply_global_calibrator_to_samples(
            cost_s=cost_s,
            coll_logit_s=coll_ls,
            fail_logit_s=fail_ls,
            dmg_s=dmg_s,
            ver_dmg_raw_s=ver_d,
            temp=temp,
            online_risk_bias=0.0,
            kappa=kappa,
            cvar_alpha=cvar_alpha,
            calibrator=calibrator,
            is_future_batch=False,
        )
        summary = build_adapter_summary_tensor(
            agg["cost_mean"], agg["cost_ucb"], agg["p_coll_ucb"], agg["dmg_ucb"]
        )

    cost_true = np.stack([r["cost_norm_4"] for r in legs], axis=0).astype(np.float32)
    cost_mean_cal = agg["cost_mean"].numpy()[:, :EFF_DIM].astype(np.float32)
    cost_mean_raw = agg["cost_mean_raw"].numpy()[:, :EFF_DIM].astype(np.float32)
    return {
        "h_leg": np.stack([r["h_leg"] for r in legs], axis=0).astype(np.float32),
        "summary": summary.numpy().astype(np.float32),
        "cost_true_norm": cost_true,
        "cost_mean_raw": cost_mean_raw,
        "cost_mean_cal": cost_mean_cal,
        "eff_res_target": (cost_true - cost_mean_cal).astype(np.float32),
        "succ_mask": np.array([1.0 if r["reached_intended"] else 0.0 for r in legs], dtype=np.float32),
        "y_coll": np.array([1.0 if r["leg_coll"] else 0.0 for r in legs], dtype=np.float32),
        "y_fail": np.array([1.0 if r["leg_fail"] else 0.0 for r in legs], dtype=np.float32),
        "y_dmg": np.array([float(r["dmg_delta"]) for r in legs], dtype=np.float32),
        "y_stress": np.array([float(r["y_stress"]) for r in legs], dtype=np.float32),
        "p_coll_raw": agg["p_coll_mean_raw"].numpy().astype(np.float32),
        "p_coll_cal": agg["p_coll_mean"].numpy().astype(np.float32),
        "p_fail_raw": agg["p_fail_mean_raw"].numpy().astype(np.float32),
        "p_fail_cal": agg["p_fail_mean"].numpy().astype(np.float32),
        "dmg_raw": agg["dmg_mean_raw"].numpy().astype(np.float32),
        "dmg_cal": agg["dmg_mean"].numpy().astype(np.float32),
        "host_ids": np.array([int(r["host_idx"]) for r in legs], dtype=np.int64),
    }


def _evaluate_offline_split(
    arr: dict[str, np.ndarray],
    residual_head: Any,
    device: str,
) -> dict[str, Any]:
    """在独立切分（val_calib / offline_eval）上对比 ref / calib_only / closedloop_cfm 离线拟合精度。"""
    if not arr:
        return {}
    succ = arr["succ_mask"] > 0.5
    with torch.no_grad():
        de, sp = residual_head(
            torch.as_tensor(arr["h_leg"], device=device),
            torch.as_tensor(arr["summary"], device=device),
        )
        de_np = de.detach().cpu().numpy()
        sp_np = sp.detach().cpu().numpy()

    pred_cl = arr["cost_mean_cal"] + de_np

    def _eff_rmse(pred_4: np.ndarray) -> dict[str, float]:
        if not np.any(succ):
            return {"mean_rmse": 0.0}
        diff = pred_4[succ] - arr["cost_true_norm"][succ]
        per_dim = np.sqrt(np.mean(diff ** 2, axis=0))
        return {
            "pl_norm_rmse": float(per_dim[0]),
            "pt_norm_rmse": float(per_dim[1]),
            "ec_norm_rmse": float(per_dim[2]),
            "sm_norm_rmse": float(per_dim[3]),
            "mean_rmse": float(np.mean(per_dim)),
        }

    st_true = arr["y_stress"]
    st_mae = float(np.mean(np.abs(sp_np - st_true)))
    st_corr = (
        float(np.corrcoef(sp_np, st_true)[0, 1])
        if (len(st_true) >= 3 and np.std(sp_np) > 1e-8 and np.std(st_true) > 1e-8)
        else 0.0
    )
    return {
        "n_legs": int(len(arr["y_coll"])),
        "n_succ_legs": int(np.sum(succ)),
        "eff_rmse_ref": _eff_rmse(arr["cost_mean_raw"]),
        "eff_rmse_calib_only": _eff_rmse(arr["cost_mean_cal"]),
        "eff_rmse_closedloop": _eff_rmse(pred_cl),
        "risk_mean_comparison": {
            "emp_coll_rate": float(np.mean(arr["y_coll"])),
            "ref_p_coll_mean": float(np.mean(arr["p_coll_raw"])),
            "cal_p_coll_mean": float(np.mean(arr["p_coll_cal"])),
            "emp_dmg_mean": float(np.mean(arr["y_dmg"])),
            "ref_dmg_mean": float(np.mean(arr["dmg_raw"])),
            "cal_dmg_mean": float(np.mean(arr["dmg_cal"])),
        },
        "stress_prediction": {
            "true_mean": float(np.mean(st_true)),
            "pred_mean": float(np.mean(sp_np)),
            "mae": st_mae,
            "pearson_r": st_corr,
        },
    }


def _eval_phase2a_dev_arm(
    arm_name: str,
    *,
    adapter_path: Path | None,
    mode_override: str | None,
    manifest: dict[str, Any],
    arm_dir: Path,
    manifest_sha: str,
    base_agent: Any,
    encoder: Any,
    device: str,
    runtime_env_fp: dict[str, Any],
    resume: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    suite_names = list(ALL_TEST_SUITES)
    smoke = bool(manifest.get("smoke", False))
    adapter_sha = sha256_file(adapter_path) if adapter_path is not None else "none"
    meta_path = arm_dir / "arm_meta.json"
    if resume and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("runtime_env_fingerprint") != runtime_env_fp:
            raise RuntimeError(f"Phase 2A resume 计时硬件环境指纹失配：{arm_name}")
        if (
            meta.get("manifest_sha256") == manifest_sha
            and meta.get("adapter_sha256") == adapter_sha
            and meta.get("mode_override") == mode_override
        ):
            ep_hashes = meta.get("episode_file_sha256", {})
            loaded: dict[str, list[dict[str, Any]]] = {}
            ok = True
            for sname in suite_names:
                ep_p = arm_dir / sname / "episodes.json"
                if not ep_p.exists() or ep_hashes.get(sname) != sha256_file(ep_p):
                    ok = False
                    break
                eps = json.loads(ep_p.read_text(encoding="utf-8"))
                if len(eps) != int(manifest["dev_suites"][sname]["num_cases"]):
                    ok = False
                    break
                loaded[sname] = eps
            if ok:
                _index_episodes_strict(loaded, suite_names)
                print(f"[Phase2A] Resume verified dev arm: {arm_name}", flush=True)
                return loaded

    clear_model_cache()
    rcfg = manifest["refine_config"]
    agent = ShieldedControlAgent(
        base_agent,
        base_agent,
        encoder,
        mode=str(rcfg.get("shield_mode", "rollout")),
        horizon_steps=int(rcfg.get("shield_horizon", 4)),
        escape_hold_steps=int(rcfg.get("shield_escape_hold", 1)),
        trigger_clear_m=float(rcfg.get("shield_trigger_clear", 7.5)),
        trigger_proj_s=float(rcfg.get("shield_trigger_proj_s", 2.0)),
        d_safe=float(rcfg.get("shield_d_safe", 1.2)),
        radius_inflate=float(rcfg.get("shield_radius_inflate", 1.25)),
        timeout_ms=float(rcfg.get("shield_timeout_ms", 8.0)),
    )
    dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        manifest["checkpoints"]["cfm_step0"]["path"],
        device=device,
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
        seed=0,
    )
    if adapter_path is not None:
        dec_cfg["closedloop_adapter_path"] = str(adapter_path.resolve())
        dec_cfg["closedloop_adapter_mode_override"] = mode_override

    arm_dir.mkdir(parents=True, exist_ok=True)
    arm_eps: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    print(f"\n[Phase2A] Evaluating dev arm {arm_name} ...", flush=True)
    for sname in suite_names:
        s_out = arm_dir / sname
        s_out.mkdir(parents=True, exist_ok=True)
        if sname == "continual_dynamic":
            all_recs: list[dict[str, Any]] = []
            for t_idx, tmeta in enumerate(manifest["dev_suites"][sname]["tracks"]):
                sobj = json.loads(Path(tmeta["path"]).read_text(encoding="utf-8"))
                if smoke:
                    sobj = copy.deepcopy(sobj)
                    sobj["cases"] = sobj["cases"][:2]
                _, recs = evaluate_suite(
                    agent,
                    encoder,
                    sobj,
                    decision_config=copy.deepcopy(dec_cfg),
                    output_dir=s_out / f"track_{t_idx:02d}",
                    save_trajectories=False,
                    keep_online_state=False,
                )
                for rec, case in zip(recs, sobj["cases"]):
                    rec["category"] = case.get("category")
                    rec["stage_tag"] = case.get("stage_tag")
                    rec["track_id"] = f"track_{t_idx:02d}"
                all_recs.extend(recs)
            write_json(s_out / "episodes.json", all_recs)
            write_json(s_out / "summary.json", summarize_records(all_recs))
            arm_eps[sname] = all_recs
        else:
            sobj = json.loads(Path(manifest["dev_suites"][sname]["path"]).read_text(encoding="utf-8"))
            if smoke:
                sobj = copy.deepcopy(sobj)
                sobj["cases"] = sobj["cases"][:2]
            s_sum, recs = evaluate_suite(
                agent,
                encoder,
                sobj,
                decision_config=copy.deepcopy(dec_cfg),
                output_dir=s_out,
                save_trajectories=False,
                keep_online_state=False,
            )
            write_json(s_out / "episodes.json", recs)
            write_json(s_out / "summary.json", s_sum)
            arm_eps[sname] = recs

    _index_episodes_strict(arm_eps, suite_names)
    ep_shas = {sname: sha256_file(arm_dir / sname / "episodes.json") for sname in suite_names}
    write_json(
        meta_path,
        {
            "manifest_sha256": manifest_sha,
            "arm_name": arm_name,
            "adapter_path": str(adapter_path.resolve()) if adapter_path is not None else None,
            "adapter_sha256": adapter_sha,
            "mode_override": mode_override,
            "runtime_env_fingerprint": runtime_env_fp,
            "episode_file_sha256": ep_shas,
            "wall_seconds": float(time.perf_counter() - t0),
        },
    )
    return arm_eps


def _summarize_dev_arm(eps_by_suite: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    suite_names = list(ALL_TEST_SUITES)
    all_eps = [e for s in suite_names for e in eps_by_suite[s]]
    n = len(all_eps)
    cf = sum(1 for e in all_eps if e.get("success") and not e.get("collision"))
    sr = sum(1 for e in all_eps if e.get("success"))
    cr = sum(1 for e in all_eps if e.get("collision"))
    par = sum(1 for e in all_eps if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed")
    to = sum(1 for e in all_eps if e.get("termination_reason") == "time_limit")
    succ = [e for e in all_eps if e.get("success")]
    lo_cp, hi_cp = clopper_pearson_ci(cf, n, alpha=0.05)
    per_suite = {}
    for s in suite_names:
        se = eps_by_suite[s]
        ss = [e for e in se if e.get("success")]
        per_suite[s] = {
            "n": len(se),
            "cf_sr": float(sum(1 for e in se if e.get("success") and not e.get("collision")) / max(1, len(se))),
            "par_count": sum(1 for e in se if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed"),
            "damage_mean": float(np.mean([float(e.get("damage", 0.0)) for e in se])) if se else 0.0,
            "pl_mean": float(np.mean([float(e["path_length"]) for e in ss])) if ss else None,
            "pt_mean": float(np.mean([float(e["elapsed_time"]) for e in ss])) if ss else None,
            "ec_mean": float(np.mean([float(e["energy_proxy"]) for e in ss])) if ss else None,
            "sm_mean": float(np.mean([float(e["path_smoothness"]) for e in ss])) if ss else None,
        }
    return {
        "n_episodes": n,
        "cf_sr_count": cf,
        "cf_sr": float(cf / max(1, n)),
        "cf_sr_cp_ci95_desc": [lo_cp, hi_cp],
        "sr": float(sr / max(1, n)),
        "cr": float(cr / max(1, n)),
        "par_count": par,
        "timeout_count": to,
        "damage_mean": float(np.mean([float(e.get("damage", 0.0)) for e in all_eps])) if all_eps else 0.0,
        "succ_pl_mean": float(np.mean([float(e["path_length"]) for e in succ])) if succ else None,
        "succ_pt_mean": float(np.mean([float(e["elapsed_time"]) for e in succ])) if succ else None,
        "succ_ec_mean": float(np.mean([float(e["energy_proxy"]) for e in succ])) if succ else None,
        "succ_sm_mean": float(np.mean([float(e["path_smoothness"]) for e in succ])) if succ else None,
        "timing_overall": summarize_three_axis_timing(eps_by_suite, suite_names)["overall"],
        "per_suite": per_suite,
    }


def _both_cf_success_efficiency_diff(
    eps_a: dict[str, list[dict[str, Any]]],
    eps_b: dict[str, list[dict[str, Any]]],
    suite_names: list[str],
) -> dict[str, Any]:
    """补充报告共同无撞成功配对子集的效率差（与全回合安全、共同成功效率并报）。"""
    idx_a = _index_episodes_strict(eps_a, suite_names)
    idx_b = _index_episodes_strict(eps_b, suite_names)
    d_pl, d_pt, d_ec, d_sm = [], [], [], []
    for k, ea in idx_a.items():
        eb = idx_b[k]
        if (ea.get("success") and not ea.get("collision")) and (eb.get("success") and not eb.get("collision")):
            d_pl.append(float(ea["path_length"]) - float(eb["path_length"]))
            d_pt.append(float(ea["elapsed_time"]) - float(eb["elapsed_time"]))
            d_ec.append(float(ea["energy_proxy"]) - float(eb["energy_proxy"]))
            d_sm.append(float(ea["path_smoothness"]) - float(eb["path_smoothness"]))
    return {
        "both_cf_success_n": len(d_pl),
        "both_cf_delta_pl_m": float(np.mean(d_pl)) if d_pl else None,
        "both_cf_delta_pt_s": float(np.mean(d_pt)) if d_pt else None,
        "both_cf_delta_ec": float(np.mean(d_ec)) if d_ec else None,
        "both_cf_delta_sm": float(np.mean(d_sm)) if d_sm else None,
    }


def _try_load_native_sff_reference(
    suite_names: list[str],
    manifest: dict[str, Any],
) -> dict[str, list[dict[str, Any]]] | None:
    """只读加载原生 SFF* dev dynamic_v2 历史回合日志作参考对照（绝不参与选模）。"""
    if manifest.get("smoke"):
        return None
    root = project_path(DEFAULT_NATIVE_SFF_EVAL_ROOT)
    loaded: dict[str, list[dict[str, Any]]] = {}
    for s in suite_names:
        p = root / s / "sff" / "episodes.json"
        if not p.exists():
            return None
        eps = json.loads(p.read_text(encoding="utf-8"))
        if len(eps) != int(manifest["dev_suites"][s]["num_cases"]):
            return None
        loaded[s] = eps
    return loaded


def _save_collected_legs_artifact(out_root: Path, all_legs: list[dict[str, Any]]) -> tuple[Path, str]:
    """将 180 宿主闭环采集航段与标签持久化落盘并生成 SHA256，保障离线审计与同 head 消融可复现。"""
    ds_path = out_root / "phase2a_collected_legs.npz"
    if not all_legs:
        np.savez_compressed(ds_path, n_legs=np.array([0], dtype=np.int64))
    else:
        np.savez_compressed(
            ds_path,
            host_idx=np.array([int(r["host_idx"]) for r in all_legs], dtype=np.int64),
            host_seed=np.array([int(r["host_seed"]) for r in all_legs], dtype=np.int64),
            split=np.array([str(r["split"]) for r in all_legs]),
            decision_idx=np.array([int(r["decision_idx"]) for r in all_legs], dtype=np.int32),
            t_start=np.array([float(r["t_start"]) for r in all_legs], dtype=np.float64),
            t_end=np.array([float(r["t_end"]) for r in all_legs], dtype=np.float64),
            chosen_wp=np.array([int(r["chosen_wp"]) for r in all_legs], dtype=np.int32),
            g_cfm_wp=np.array([int(r["g_cfm_wp"]) for r in all_legs], dtype=np.int32),
            g_lowcost_wp=np.array([int(r["g_lowcost_wp"]) for r in all_legs], dtype=np.int32),
            behavior=np.array([str(r["behavior"]) for r in all_legs]),
            choose_prob=np.array([float(r["choose_prob"]) for r in all_legs], dtype=np.float32),
            reached_intended=np.array([bool(r["reached_intended"]) for r in all_legs], dtype=np.bool_),
            incidental_visit=np.array([bool(r["incidental_visit"]) for r in all_legs], dtype=np.bool_),
            leg_coll=np.array([bool(r["leg_coll"]) for r in all_legs], dtype=np.bool_),
            leg_coll_substeps=np.array([int(r["leg_coll_substeps"]) for r in all_legs], dtype=np.int32),
            leg_fail=np.array([bool(r["leg_fail"]) for r in all_legs], dtype=np.bool_),
            dmg_delta=np.array([float(r["dmg_delta"]) for r in all_legs], dtype=np.float32),
            cost_raw_4=np.stack([r["cost_raw_4"] for r in all_legs], axis=0).astype(np.float32),
            cost_norm_4=np.stack([r["cost_norm_4"] for r in all_legs], axis=0).astype(np.float32),
            post_sep_min_clear_m=np.array([float(r["post_sep_min_clear_m"]) for r in all_legs], dtype=np.float32),
            post_sep_low_clear_frac_4m=np.array([float(r["post_sep_low_clear_frac_4m"]) for r in all_legs], dtype=np.float32),
            post_sep_low_clear_area_4m=np.array([float(r["post_sep_low_clear_area_4m"]) for r in all_legs], dtype=np.float32),
            rh_ctrl_steps=np.array([int(r["rh_ctrl_steps"]) for r in all_legs], dtype=np.int32),
            rh_triggers=np.array([int(r["rh_triggers"]) for r in all_legs], dtype=np.int32),
            rh_interventions=np.array([int(r["rh_interventions"]) for r in all_legs], dtype=np.int32),
            y_stress=np.array([float(r["y_stress"]) for r in all_legs], dtype=np.float32),
            h_leg=np.stack([r["h_leg"] for r in all_legs], axis=0).astype(np.float32),
            cost_mean_raw=np.stack([r["cost_mean_raw"] for r in all_legs], axis=0).astype(np.float32),
            cost_ucb_raw=np.stack([r["cost_ucb_raw"] for r in all_legs], axis=0).astype(np.float32),
            p_coll_mean_raw=np.array([float(r["p_coll_mean_raw"]) for r in all_legs], dtype=np.float32),
            p_coll_ucb_raw=np.array([float(r["p_coll_ucb_raw"]) for r in all_legs], dtype=np.float32),
            p_fail_mean_raw=np.array([float(r["p_fail_mean_raw"]) for r in all_legs], dtype=np.float32),
            dmg_mean_raw=np.array([float(r["dmg_mean_raw"]) for r in all_legs], dtype=np.float32),
            dmg_ucb_raw=np.array([float(r["dmg_ucb_raw"]) for r in all_legs], dtype=np.float32),
        )
    ds_sha = sha256_file(ds_path)
    (out_root / "phase2a_collected_legs.sha256").write_text(f"{ds_sha}  {ds_path.name}\n", encoding="utf-8")
    return ds_path, ds_sha


def run_phase2a_coevolution(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    out_dir: str | Path = DEFAULT_PHASE2A_OUT_ROOT,
    device: str = "cuda",
    include_eff_only_ablation: bool = True,
    resume: bool = False,
) -> dict[str, Any]:
    """核验冻结清单后端到端执行 Phase 2A 闭环采集、全局校准、残差头训练与 400 例开发诊断比较（默认同冻结 head 一并跑 4 臂）。"""
    manifest, verified_sha = verify_phase2a_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    dev = str(resolve_device(device))
    runtime_fp = collect_runtime_env_fingerprint(dev)
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    smoke = bool(manifest.get("smoke", False))
    ecs_p = Path(manifest["checkpoints"]["ecs_best"]["path"])
    cfm_p = Path(manifest["checkpoints"]["cfm_step0"]["path"])
    hosts_suite = json.loads(Path(manifest["nominal_hosts_suite"]["path"]).read_text(encoding="utf-8"))
    t_all0 = time.perf_counter()

    # 1) 180 名义宿主闭环采集并持久化落盘（便于审计与复现）
    print(f"\n[Phase2A] Collecting closed-loop legs on {len(hosts_suite['cases'])} nominal hosts ...", flush=True)
    all_legs, val_select_snaps, coll_ledger = collect_phase2a_closedloop_dataset(
        hosts_suite,
        ecs_ckpt=ecs_p,
        cfm_ckpt=cfm_p,
        device=dev,
        refine_config=manifest["refine_config"],
        explore_prob=PHASE2A_EXPLORE_PROB,
    )
    ds_path, ds_sha = _save_collected_legs_artifact(out_root, all_legs)
    coll_ledger["persisted_dataset"] = {"path": str(ds_path.resolve()), "sha256": ds_sha}

    # 2) 读取冻结 CFM_step0 温度与参数，按职责隔离切分数据
    clear_model_cache()
    sel_probe = CoEvoDreamSelector(
        make_coevo_decision_config(
            "coevo_cfm", cfm_p, device=dev, enable_online_calibration=False, enable_nearfield_stress=False
        )
    )
    cfm_temp = float(sel_probe.model.coll_temperature.item())
    cfm_kappa = float(sel_probe.config["kappa"])
    cfm_cvar = float(sel_probe.config["cvar_alpha"])

    train_legs = [r for r in all_legs if r["split"] == "train"]
    val_sel_legs = [r for r in all_legs if r["split"] == "val_select"]
    val_cal_legs = [r for r in all_legs if r["split"] == "val_calib"]
    off_eval_legs = [r for r in all_legs if r["split"] == "offline_eval"]

    # 3) 仅在 train 组拟合全局闭环校准器（使用样本级 logit_s 在部署同口径精确二分对齐，p2a_calib_only 与 p2a_closedloop_cfm 严格共用）
    calibrator = fit_closedloop_global_calibrator(
        cost_pred_mean_norm=np.stack([r["cost_mean_raw"] for r in train_legs], axis=0),
        cost_true_norm=np.stack([r["cost_norm_4"] for r in train_legs], axis=0),
        succ_mask=np.array([r["reached_intended"] for r in train_legs], dtype=bool),
        p_coll_pred_mean=np.array([r["p_coll_mean_raw"] for r in train_legs], dtype=np.float64),
        y_coll=np.array([1.0 if r["leg_coll"] else 0.0 for r in train_legs], dtype=np.float64),
        p_fail_pred_mean=np.array([r["p_fail_mean_raw"] for r in train_legs], dtype=np.float64),
        y_fail=np.array([1.0 if r["leg_fail"] else 0.0 for r in train_legs], dtype=np.float64),
        dmg_pred_mean=np.array([r["dmg_mean_raw"] for r in train_legs], dtype=np.float64),
        y_dmg=np.array([float(r["dmg_delta"]) for r in train_legs], dtype=np.float64),
        host_ids=np.array([int(r["host_idx"]) for r in train_legs], dtype=np.int64),
        coll_logit_s=np.stack([r["coll_logit_s"] for r in train_legs], axis=0),
        fail_logit_s=np.stack([r["fail_logit_s"] for r in train_legs], axis=0),
        temp=cfm_temp,
        apply_soft_risk_to_future=True,
        min_hosts_for_risk_shift=2 if smoke else 20,
    )
    calib_adapter_p = save_closedloop_adapter(
        out_root / "adapters" / "p2a_calib_only.pt",
        mode="calib_only",
        calibrator=calibrator,
        residual_head=None,
        stress_weight=0.0,
        metadata={"manifest_sha256": verified_sha, "role": "p2a_calib_only"},
    )

    # 4) 在完全相同全局校准底上训练轻量状态相关残差头（train 训练，val_select 选模）
    arr_tr = _compute_calibrated_leg_arrays(
        train_legs, calibrator=calibrator, temp=cfm_temp, kappa=cfm_kappa, cvar_alpha=cfm_cvar
    )
    arr_vs = _compute_calibrated_leg_arrays(
        val_sel_legs, calibrator=calibrator, temp=cfm_temp, kappa=cfm_kappa, cvar_alpha=cfm_cvar
    )
    arr_vc = _compute_calibrated_leg_arrays(
        val_cal_legs, calibrator=calibrator, temp=cfm_temp, kappa=cfm_kappa, cvar_alpha=cfm_cvar
    )
    arr_oe = _compute_calibrated_leg_arrays(
        off_eval_legs, calibrator=calibrator, temp=cfm_temp, kappa=cfm_kappa, cvar_alpha=cfm_cvar
    )

    res_head, res_train_hist = train_closedloop_residual_head(
        h_train=arr_tr["h_leg"],
        summary_train=arr_tr["summary"],
        eff_target_res_train=arr_tr["eff_res_target"],
        succ_mask_train=arr_tr["succ_mask"],
        stress_target_train=arr_tr["y_stress"],
        h_val=arr_vs["h_leg"],
        summary_val=arr_vs["summary"],
        eff_target_res_val=arr_vs["eff_res_target"],
        succ_mask_val=arr_vs["succ_mask"],
        stress_target_val=arr_vs["y_stress"],
        device=dev,
        seed=20260901,
        epochs=10 if smoke else 100,
        batch_size=16 if smoke else 64,
    )
    cl_adapter_p = save_closedloop_adapter(
        out_root / "adapters" / "p2a_closedloop_cfm.pt",
        mode="closedloop_full",
        calibrator=calibrator,
        residual_head=res_head,
        stress_weight=PHASE2A_STRESS_WEIGHT,
        metadata={"manifest_sha256": verified_sha, "role": "p2a_closedloop_cfm", "train_history": res_train_hist},
    )

    offline_diag = {
        "val_calib": _evaluate_offline_split(arr_vc, res_head, dev),
        "offline_eval": _evaluate_offline_split(arr_oe, res_head, dev),
    }

    # 5) 在同一批 val_select CFM 样本上输出各项代价分解、竞争线路分差、重排率与硬门翻转数
    bundle_cal = load_closedloop_adapter(calib_adapter_p, device=dev)
    bundle_cl = load_closedloop_adapter(cl_adapter_p, device=dev)
    bundle_eff = dict(bundle_cl, mode="closedloop_eff_only")
    val_select_routing_diag = _score_val_select_snapshots_comparison(
        val_select_snaps,
        cfm_ckpt=cfm_p,
        adapter_bundles={
            "p2a_ref_cfm0": None,
            "p2a_calib_only": bundle_cal,
            "p2a_closedloop_cfm": bundle_cl,
            "p2a_closedloop_eff_only": bundle_eff,
        },
        device=dev,
    )

    # 6) 在开发集 dynamic_v2 (400 例) 一次运行三主臂（及可选预登记内部消融 p2a_closedloop_eff_only）
    base_agent, encoder, _ = load_checkpoint(ecs_p, dev)
    eval_specs: list[tuple[str, Path | None, str | None]] = [
        ("p2a_ref_cfm0", None, None),
        ("p2a_calib_only", calib_adapter_p, None),
        ("p2a_closedloop_cfm", cl_adapter_p, None),
    ]
    if include_eff_only_ablation:
        eval_specs.append(("p2a_closedloop_eff_only", cl_adapter_p, "closedloop_eff_only"))

    eval_episodes: dict[str, dict[str, list[dict[str, Any]]]] = {}
    eval_summaries: dict[str, Any] = {}
    for aname, ap, mov in eval_specs:
        eps_map = _eval_phase2a_dev_arm(
            aname,
            adapter_path=ap,
            mode_override=mov,
            manifest=manifest,
            arm_dir=out_root / "eval_dev" / aname,
            manifest_sha=verified_sha,
            base_agent=base_agent,
            encoder=encoder,
            device=dev,
            runtime_env_fp=runtime_fp,
            resume=resume,
        )
        eval_episodes[aname] = eps_map
        eval_summaries[aname] = _summarize_dev_arm(eps_map)

    suite_names = list(ALL_TEST_SUITES)
    core_suites = [s for s in suite_names if s != "continual_dynamic"]
    paired: dict[str, Any] = {}
    pair_defs = [
        ("p2a_closedloop_cfm_vs_calib_only_all400", "p2a_closedloop_cfm", "p2a_calib_only", suite_names),
        ("p2a_closedloop_cfm_vs_calib_only_core320", "p2a_closedloop_cfm", "p2a_calib_only", core_suites),
        ("p2a_closedloop_cfm_vs_ref_all400", "p2a_closedloop_cfm", "p2a_ref_cfm0", suite_names),
        ("p2a_calib_only_vs_ref_all400", "p2a_calib_only", "p2a_ref_cfm0", suite_names),
    ]
    if include_eff_only_ablation:
        pair_defs.append(("p2a_closedloop_cfm_vs_eff_only_all400", "p2a_closedloop_cfm", "p2a_closedloop_eff_only", suite_names))
        pair_defs.append(("p2a_closedloop_eff_only_vs_calib_only_all400", "p2a_closedloop_eff_only", "p2a_calib_only", suite_names))

    for idx, (pname, a_k, b_k, s_list) in enumerate(pair_defs):
        res_p = _summarize_arm_pair_step3a(
            pname,
            "phase2a_dev_coevolution",
            eval_episodes[a_k],
            eval_episodes[b_k],
            s_list,
            min_meaningful_gain=0.03,
            boot_seed=20260921 + idx * 17,
        )
        res_p["both_cf_success_sensitivity"] = _both_cf_success_efficiency_diff(
            eval_episodes[a_k], eval_episodes[b_k], s_list
        )
        paired[pname] = res_p

    # 只读参考：相对原生 SFF* 的共同成功与共同无撞配对差距（绝不作选模目标）
    native_sff_ref: dict[str, Any] = {}
    sff_eps = _try_load_native_sff_reference(suite_names, manifest)
    if sff_eps is not None:
        for idx, aname in enumerate(eval_episodes.keys()):
            r_sff = _summarize_arm_pair_step3a(
                f"{aname}_vs_native_sff_ref_all400",
                "phase2a_readonly_native_sff_reference",
                eval_episodes[aname],
                sff_eps,
                suite_names,
                min_meaningful_gain=0.03,
                boot_seed=20260981 + idx * 13,
            )
            r_sff["both_cf_success_sensitivity"] = _both_cf_success_efficiency_diff(
                eval_episodes[aname], sff_eps, suite_names
            )
            native_sff_ref[aname] = r_sff

    report = {
        "benchmark": "coevo_v3_phase2a_closedloop_coevolution",
        "inference_role": "dev_diagnostic_only_not_confirmation",
        "manifest_sha256": verified_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "runtime_env_fingerprint": runtime_fp,
        "total_wall_seconds": float(time.perf_counter() - t_all0),
        "collection_ledger": coll_ledger,
        "global_calibrator": calibrator,
        "residual_head_training": res_train_hist,
        "adapter_artifacts": {
            "p2a_calib_only": {"path": str(calib_adapter_p.resolve()), "sha256": sha256_file(calib_adapter_p)},
            "p2a_closedloop_cfm": {"path": str(cl_adapter_p.resolve()), "sha256": sha256_file(cl_adapter_p)},
        },
        "offline_split_diagnostics": offline_diag,
        "val_select_same_sample_routing_diagnostics": val_select_routing_diag,
        "dev_eval_arms": eval_summaries,
        "paired_comparisons": paired,
        "readonly_native_sff_reference": native_sff_ref,
    }
    rep_path = out_root / "phase2a_coevolution_report.json"
    write_json(rep_path, report)
    rep_sha = sha256_file(rep_path)
    (out_root / "phase2a_coevolution_report.sha256").write_text(f"{rep_sha}  {rep_path.name}\n", encoding="utf-8")
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CoEvo v3 Phase 2A Control->Decision 闭环能力协同进化")
    parser.add_argument("--freeze-manifest", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--expected-manifest-sha256", default="")
    parser.add_argument("--out-dir", default=DEFAULT_PHASE2A_OUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-eff-only-ablation", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    mp = project_path(args.out_dir) / "phase2a_coevolution_manifest.json"
    if args.freeze_manifest:
        mpath, msha = generate_and_freeze_phase2a_manifest(args.out_dir, smoke=args.smoke)
        print(f"[Phase2A] 冻结清单已生成：{mpath}", flush=True)
        print(f"[Phase2A] 独立 SHA256：{msha}", flush=True)
        return
    if args.run_all:
        if not args.expected_manifest_sha256:
            parser.error("--run-all 必须显式传入 --expected-manifest-sha256")
        rep = run_phase2a_coevolution(
            mp,
            expected_manifest_sha256=args.expected_manifest_sha256,
            out_dir=args.out_dir,
            device=args.device,
            include_eff_only_ablation=(not args.skip_eff_only_ablation),
            resume=args.resume,
        )
        print(f"\n[Phase2A DONE] wall={rep['total_wall_seconds']:.1f}s", flush=True)
        for aname, s in rep["dev_eval_arms"].items():
            tm = s["timing_overall"]
            pl_s = f"{s['succ_pl_mean']:.1f}m" if s["succ_pl_mean"] is not None else "N/A"
            pt_s = f"{s['succ_pt_mean']:.1f}s" if s["succ_pt_mean"] is not None else "N/A"
            ec_s = f"{s['succ_ec_mean']/1e3:.1f}k" if s["succ_ec_mean"] is not None else "N/A"
            sm_s = f"{s['succ_sm_mean']:.2f}" if s["succ_sm_mean"] is not None else "N/A"
            print(
                f"  {aname:24s} | CF-SR={s['cf_sr']*100:5.2f}% ({s['cf_sr_count']:3d}/{s['n_episodes']}) "
                f"PAR={s['par_count']:2d} Dmg={s['damage_mean']:.4f} PL={pl_s} PT={pt_s} EC={ec_s} Sm={sm_s} "
                f"| plan={tm['plan_ep_mean_ms']:.1f}ms refine={tm['shield_ep_mean_ms']:.1f}ms tot={tm['total_plan_plus_shield_ep_mean_ms']:.1f}ms",
                flush=True,
            )
        return
    parser.error("请显式指定 --freeze-manifest 或 --run-all")


if __name__ == "__main__":
    main()
