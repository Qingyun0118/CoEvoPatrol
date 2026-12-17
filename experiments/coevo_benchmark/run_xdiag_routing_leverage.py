"""CoEvo v3 X-Diag：独立名义路由杠杆拆解 + 仅翻转边同状态 CRN 2×2 真值分叉诊断（零 dev 触碰）。

设计边界与公平约束（Antigravity + Codex 共识）：
  1. 30 个全新隔离名义 patrol8 宿主（`[73000, 73030)`，预冻结清单）：
     严格排重 seed_registry、历史 RL worker 种子、holdout50k、step3b_probe、confirm400k（含全部 843+ 实测海况/重置 RNG）、
     以及 Phase 2A 180 宿主（`[72000, 72180)`），并校验场景几何指纹与 val_dynamic_8 / dynamic_v2 / Phase 2A 零碰撞；
     全程不触碰 dev dynamic_v2 或任何确认集。
  2. 同批冻结生产 CFM_step0 样本 + 完整落盘：
     每决策完整保存候选矩阵、逐样本 logits/cost/dmg、到达态与候选 ID（`xdiag_snapshots.npz` + `.sha256`），
     由生产 `solve_open_tsp` 判定赢家，并由单趟反向 DP `solve_open_tsp_all_first_hops` 计算每个固定首跳的完整续程分差；
     诚实报告全部快照/宿主分母与零翻转情况。
  3. 四个零训练单因素/递进候选（严格区分 `within_025` 与 `cross_025` 翻转，门控单因素对比严格为 `X2 vs X3`）：
     - `ref`：冻结旧 `CFM_step0`（`risk_weight=3.5, blockage_detour_m=14.0, coll_threshold=0.25`）
     - `X0_half_coll_risk`：仅将碰撞软代价权重减半（`risk_weight: 3.5 -> 1.75`）
     - `X1_lower_block_pen`：仅将固定阻塞惩罚由 `14.0 -> 4.0`（保留原 `1.5*pen`，不宣称圆弧路径）
     - `X2_soft_plus_block`：`X0 + X1`（保持 `+25` 有限惩罚门 `coll_threshold=0.25` 不变）
     - `X3_gate_045`：`X2 + coll_threshold: 0.25 -> 0.45`（保持 `+25` 有限惩罚与原始 `damage_margin`，单因素对比 `X3 vs X2`）
  4. 预注册首次翻转同状态 CRN 2×2 真值分叉（只依冻结评分挑样、每宿主每对照至多 1 主快照、绝不刷种子）：
     - 主 2×2：`ecs_off` vs `ecs_on`（同一 `ECS_best` 控制器关闭/开启 RH-MPR，严格隔离短时域滚动预测模块带来的选边价值变化）；
     - 组合栈对照：`td3_naked`（旧裸 `td3_latest`、RH-MPR OFF）vs `ecs_on`（明确标注为控制器+滚动预测组合变化）；
     - 复用 `env.fork_for_rollout(..., freeze_domain_at_current_time=False)` 保留精确持推力残余子步、同源冷却窗、感知 RNG 与非冻结动态演化；
     - 先做单航段精确到达子步锁存筛查（并单独报整控制步末指标、顺路访问、终止/截断、RH-MPR 墙钟回退），再对完全同一批预注册主快照跑
       同冻结 `ref` 规划策略续跑至共同回基地终点的全航次验证，实测是否兑现总航程/时间/能耗收益。
  5. 历史 Phase 2A 负结果归因（仅在旧 25 个 `val_select` 宿主离线拆解 `only_eff_affine` vs `only_pos_risk_offset`，与 X-Diag 30 新宿主严格隔离）。
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from Decision.coevo.closedloop_adapter import apply_global_calibrator_to_samples, load_closedloop_adapter
from Decision.coevo.features import (
    DEFAULT_SYSID_STATE,
    decode_arrival_local_to_world,
    extract_context_leg_batch,
)
from Decision.coevo.selector import CoEvoDreamSelector, clear_model_cache
from Decision.coevo.tour_solver import solve_open_tsp, solve_open_tsp_all_first_hops
from Env.env import ENV_PHYSICS_VERSION
from experiments.coevo_benchmark.eval_coevo import ShieldedControlAgent, make_coevo_decision_config
from experiments.coevo_benchmark.eval_harness import DEFAULT_SUITE_ROOT
from experiments.coevo_benchmark.run_phase2a_coevolution import (
    DEFAULT_ECS_BEST_CKPT,
    PHASE2A_CORE_DEPENDENCY_FILES,
    _collect_existing_dev_scene_fingerprints,
    _collect_forbidden_seeds,
    _scene_geometry_fingerprint,
)
from experiments.coevo_benchmark.run_step2b_holdout import sha256_file
from experiments.coevo_benchmark.run_step3a_orthogonal import (
    DEFAULT_CFM_STEP0_CKPT,
    LEAN_SHIELD_CONFIG,
    collect_runtime_env_fingerprint,
)
from experiments.coevo_benchmark.run_step3b_capability_probe import DEFAULT_TD3_CKPT
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, json_value, load_checkpoint, project_path, resolve_device, write_json

DEFAULT_XDIAG_OUT_ROOT = "Results/coevo_experiments/fair_v2/coevo_v3_xdiag"
DEFAULT_PHASE2A_HOSTS_PATH = "Results/coevo_experiments/fair_v2/coevo_v3_phase2a_coevolution/phase2a_nominal_hosts.json"
DEFAULT_PHASE2A_CALIB_ADAPTER = "Results/coevo_experiments/fair_v2/coevo_v3_phase2a_coevolution/adapters/p2a_calib_only.pt"

XDIAG_HOST_SEED_START = 73000
XDIAG_NUM_HOSTS = 30
XDIAG_MAX_LEG_STEPS = 160
XDIAG_MAX_LEG_SUBSTEPS = 1600
XDIAG_MAX_CONT_STEPS = 2000
XDIAG_MAX_CONT_SUBSTEPS = 20000
XDIAG_MAX_CONT_HOSTS_PER_CONTRAST = 8

XDIAG_RULE_OVERRIDES: dict[str, dict[str, Any]] = {
    "ref": {
        "risk_weight": 3.5,
        "blockage_detour_m": 14.0,
        "coll_threshold": 0.25,
    },
    "X0_half_coll_risk": {
        "risk_weight": 1.75,
        "blockage_detour_m": 14.0,
        "coll_threshold": 0.25,
    },
    "X1_lower_block_pen": {
        "risk_weight": 3.5,
        "blockage_detour_m": 4.0,
        "coll_threshold": 0.25,
    },
    "X2_soft_plus_block": {
        "risk_weight": 1.75,
        "blockage_detour_m": 4.0,
        "coll_threshold": 0.25,
    },
    "X3_gate_045": {
        "risk_weight": 1.75,
        "blockage_detour_m": 4.0,
        "coll_threshold": 0.45,
    },
}

# 严格单因素对照：X3 门控独立对比为 X3 vs X2（绝不以 ref vs X3 宣称门控独立作用）
XDIAG_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("X0_vs_ref", "ref", "X0_half_coll_risk"),
    ("X1_vs_ref", "ref", "X1_lower_block_pen"),
    ("X2_vs_ref", "ref", "X2_soft_plus_block"),
    ("X3_vs_X2", "X2_soft_plus_block", "X3_gate_045"),
)

XDIAG_CORE_DEPENDENCY_FILES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *PHASE2A_CORE_DEPENDENCY_FILES,
            "experiments/coevo_benchmark/run_xdiag_routing_leverage.py",
        )
    )
)

XDIAG_PROTOCOL: dict[str, Any] = {
    "inference_role": "independent_nominal_diagnostic_only_zero_dev_touch",
    "host_pool": {
        "seed_start": XDIAG_HOST_SEED_START,
        "num_hosts": XDIAG_NUM_HOSTS,
        "task": "patrol8_nominal_closed",
        "disjoint_from": [
            "seed_registry_protected",
            "rl_train_workers",
            "val_dynamic_8",
            "dynamic_v2_dev",
            "holdout50k",
            "step3b_probe",
            "confirm400k_with_all_runtime_rngs",
            "phase2a_nominal_hosts_180",
        ],
    },
    "rule_overrides": copy.deepcopy(XDIAG_RULE_OVERRIDES),
    "contrasts": [list(c) for c in XDIAG_CONTRASTS],
    "fork_selection_rule": {
        "selector": "first_chronological_qualifying_flip_per_host_per_contrast_by_frozen_score_only",
        "max_primary_snapshots_per_host_per_contrast": 1,
        "max_continuation_hosts_per_contrast_ordered_by_host_idx": XDIAG_MAX_CONT_HOSTS_PER_CONTRAST,
        "paired_atomic_continuation_reservation": True,
        "no_future_peeking_or_seed_cherry_picking": True,
        "single_leg_max_control_steps": XDIAG_MAX_LEG_STEPS,
        "single_leg_max_physics_substeps": XDIAG_MAX_LEG_SUBSTEPS,
        "continuation_max_control_steps": XDIAG_MAX_CONT_STEPS,
        "continuation_max_physics_substeps": XDIAG_MAX_CONT_SUBSTEPS,
        "freeze_domain_at_current_time": False,
    },
    "execution_stack_contrasts": {
        "primary_2x2_rh_mpr_isolation": ["ecs_off", "ecs_on"],
        "secondary_2x2_combined_stack_shift": ["td3_naked", "ecs_on"],
        "secondary_note": "td3_naked vs ecs_on 明确估计 (td3_latest -> ECS_best) + (RH-MPR OFF -> ON) 组合变化，不单独归因滚动模块。",
    },
    "x1_terminology_note": "X1 仅修改直线阻塞固定附加项 blockage_detour_m (14.0 -> 4.0)，保留原 1.5*pen 穿入项，不宣称物理圆弧绕障实现。",
    "x3_gate_note": "X3 仅作候选提名离线门槛对照（X3 vs X2），保持 +25 有限惩罚与原始 damage_margin，绝不据此少量无撞即全局放宽硬门。",
}


def _collect_xdiag_forbidden_seeds(*, require_historical: bool = True) -> tuple[set[int], dict[str, Any]]:
    """在 Phase 2A 全历史排重基础上，额外纳入 Phase 2A 180 宿主种子。"""
    forbidden, audit = _collect_forbidden_seeds(require_historical=require_historical)
    p2a_p = project_path(DEFAULT_PHASE2A_HOSTS_PATH)
    if p2a_p.exists():
        obj = json.loads(p2a_p.read_text(encoding="utf-8"))
        p2a_seeds = {int(s) for s in obj.get("seeds", [])}
        for c in obj.get("cases", []):
            if "seed" in c:
                p2a_seeds.add(int(c["seed"]))
        forbidden.update(p2a_seeds)
        audit["phase2a_nominal_hosts"] = {
            "path": str(p2a_p.resolve()),
            "found": True,
            "sha256": sha256_file(p2a_p),
            "num_seeds_audited": len(p2a_seeds),
        }
    elif require_historical:
        raise FileNotFoundError(f"缺少 Phase 2A 宿主文件，无法完成 X-Diag 隔离排重：{p2a_p}")
    else:
        audit["phase2a_nominal_hosts"] = {"path": str(p2a_p), "found": False, "num_seeds_audited": 0}
    return forbidden, audit


def _collect_xdiag_existing_fingerprints(suite_root: Path) -> set[str]:
    fps = _collect_existing_dev_scene_fingerprints(suite_root)
    p2a_p = project_path(DEFAULT_PHASE2A_HOSTS_PATH)
    if p2a_p.exists():
        obj = json.loads(p2a_p.read_text(encoding="utf-8"))
        for c in obj.get("cases", []):
            if "scene" in c:
                fps.add(_scene_geometry_fingerprint(c["scene"]))
    return fps


def generate_and_freeze_xdiag_manifest(
    out_dir: str | Path = DEFAULT_XDIAG_OUT_ROOT,
    *,
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    ecs_ckpt: str | Path = DEFAULT_ECS_BEST_CKPT,
    td3_ckpt: str | Path = DEFAULT_TD3_CKPT,
    cfm_step0_ckpt: str | Path = DEFAULT_CFM_STEP0_CKPT,
    p2a_calib_adapter: str | Path = DEFAULT_PHASE2A_CALIB_ADAPTER,
    p2a_hosts_path: str | Path = DEFAULT_PHASE2A_HOSTS_PATH,
    smoke: bool = False,
) -> tuple[Path, str]:
    """生成并冻结 30 个全新隔离名义 patrol8 宿主与 X-Diag 清单及独立 SHA256。"""
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    suite_root_p = project_path(suite_root).resolve()

    num_hosts = 4 if smoke else XDIAG_NUM_HOSTS
    host_seeds = list(range(XDIAG_HOST_SEED_START, XDIAG_HOST_SEED_START + num_hosts))
    forbidden, hist_audit = _collect_xdiag_forbidden_seeds(require_historical=(not smoke))
    overlap = sorted(set(host_seeds) & forbidden)
    if overlap:
        raise RuntimeError(f"X-Diag 宿主种子与历史/受保护段重叠：{overlap[:10]}")
    for s in host_seeds:
        if not (0 <= s < 100000):
            raise RuntimeError(f"X-Diag 宿主种子 {s} 超出 [0, 100000) 训练名义范围")

    existing_fps = _collect_xdiag_existing_fingerprints(suite_root_p)
    task_cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=40 if smoke else XDIAG_MAX_CONT_STEPS)
    env_probe = build_env(task_cfg, "closed")
    cases: list[dict[str, Any]] = []
    seen_fps: set[str] = set()
    try:
        for i, sd in enumerate(host_seeds):
            env_probe.reset(seed=int(sd))
            scene = json_value(env_probe.get_scene())
            scene["initial_heading"] = float(env_probe.robot.theta)
            fp = _scene_geometry_fingerprint(scene)
            if fp in existing_fps or fp in seen_fps:
                raise RuntimeError(f"X-Diag 宿主种子 {sd} 场景几何指纹与既有套件撞车！")
            seen_fps.add(fp)
            cases.append(
                {
                    "case_id": f"xdiag_nom_{i:02d}_seed_{sd}",
                    "host_idx": i,
                    "seed": int(sd),
                    "scene_fingerprint": fp,
                    "scene": scene,
                }
            )
    finally:
        env_probe.close()

    hosts_suite = {
        "schema_version": 3,
        "name": "xdiag_nominal_hosts_smoke" if smoke else "xdiag_nominal_hosts_30",
        "physics_version": ENV_PHYSICS_VERSION,
        "task": "closed",
        "env": copy.deepcopy(task_cfg["env"]),
        "seeds": host_seeds,
        "cases": cases,
    }
    hosts_path = out_root / "xdiag_nominal_hosts_30.json"
    write_json(hosts_path, hosts_suite)
    hosts_sha = sha256_file(hosts_path)

    ecs_p = project_path(ecs_ckpt).resolve()
    td3_p = project_path(td3_ckpt).resolve()
    cfm_p = project_path(cfm_step0_ckpt).resolve()
    ckpts: dict[str, Any] = {
        "ecs_best": {"path": str(ecs_p), "sha256": sha256_file(ecs_p)},
        "td3_latest": {"path": str(td3_p), "sha256": sha256_file(td3_p)},
        "cfm_step0": {"path": str(cfm_p), "sha256": sha256_file(cfm_p)},
    }
    p2a_ap = project_path(p2a_calib_adapter)
    p2a_hp = project_path(p2a_hosts_path)
    hist_p2a_meta: dict[str, Any] = {"available": False}
    if p2a_ap.exists() and p2a_hp.exists():
        hist_p2a_meta = {
            "available": True,
            "calib_adapter_path": str(p2a_ap.resolve()),
            "calib_adapter_sha256": sha256_file(p2a_ap),
            "p2a_hosts_path": str(p2a_hp.resolve()),
            "p2a_hosts_sha256": sha256_file(p2a_hp),
        }

    manifest = {
        "version": 1,
        "benchmark": "coevo_v3_xdiag_routing_leverage_and_2x2_forks",
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "seed_and_scene_disjointness_verified": True,
        "historical_seed_audit": hist_audit,
        "nominal_hosts_suite": {
            "path": str(hosts_path.resolve()),
            "sha256": hosts_sha,
            "num_hosts": num_hosts,
            "seed_range": [host_seeds[0], host_seeds[-1]],
        },
        "historical_phase2a_attribution_inputs": hist_p2a_meta,
        "checkpoints": ckpts,
        "code_sha256": {rel: sha256_file(project_path(rel)) for rel in XDIAG_CORE_DEPENDENCY_FILES},
        "refine_config": copy.deepcopy(LEAN_SHIELD_CONFIG),
        "preregistered_protocol": copy.deepcopy(XDIAG_PROTOCOL),
    }
    mp = out_root / "xdiag_manifest.json"
    write_json(mp, manifest)
    msha = sha256_file(mp)
    (out_root / "xdiag_manifest.sha256").write_text(f"{msha}  {mp.name}\n", encoding="utf-8")
    return mp, msha


def verify_xdiag_manifest(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    """严格核验 X-Diag 冻结清单、30 宿主场景文件、检查点、代码依赖与预注册协议。"""
    mp = project_path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"X-Diag 清单不存在：{mp}")
    exp = str(expected_manifest_sha256 or "").strip().lower()
    if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
        raise RuntimeError(f"必须提供合法 64 位 expected_manifest_sha256：{expected_manifest_sha256!r}")
    actual = sha256_file(mp)
    if actual != exp:
        raise RuntimeError(f"X-Diag 清单 SHA256 失配：{actual} != {exp}")
    mf = json.loads(mp.read_text(encoding="utf-8"))
    if mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"物理版本失配：{mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if mf.get("refine_config") != LEAN_SHIELD_CONFIG:
        raise RuntimeError("清单 refine_config 与锁定 LEAN_SHIELD_CONFIG 不一致")
    if mf.get("preregistered_protocol") != XDIAG_PROTOCOL:
        raise RuntimeError("清单 preregistered_protocol 与锁定 XDIAG_PROTOCOL 不一致")
    hmeta = mf["nominal_hosts_suite"]
    if sha256_file(hmeta["path"]) != hmeta["sha256"]:
        raise RuntimeError("X-Diag 宿主场景文件 SHA256 失配")
    for k, cmeta in mf["checkpoints"].items():
        if sha256_file(cmeta["path"]) != cmeta["sha256"]:
            raise RuntimeError(f"检查点 SHA256 失配：{k}")
    h2a = mf.get("historical_phase2a_attribution_inputs", {})
    if h2a.get("available"):
        if sha256_file(h2a["calib_adapter_path"]) != h2a["calib_adapter_sha256"]:
            raise RuntimeError("历史 Phase 2A 校准器 SHA256 失配")
        if sha256_file(h2a["p2a_hosts_path"]) != h2a["p2a_hosts_sha256"]:
            raise RuntimeError("历史 Phase 2A 宿主文件 SHA256 失配")
    cmap = mf.get("code_sha256", {})
    missing = [f for f in XDIAG_CORE_DEPENDENCY_FILES if f not in cmap]
    if missing:
        raise RuntimeError(f"清单缺少核心代码依赖：{missing}")
    for rel, h in cmap.items():
        if sha256_file(project_path(rel)) != h:
            raise RuntimeError(f"代码文件 SHA256 失配：{rel}")
    return mf, actual


def _predict_cfm_with_raw_samples(
    sel: CoEvoDreamSelector,
    context: dict[str, Any],
    pairs: list[tuple[np.ndarray, np.ndarray, bool]],
    *,
    num_samples: int,
    pair_init_states: list[dict[str, Any] | None] | None = None,
) -> dict[str, np.ndarray]:
    """用冻结生产 CFM_step0 执行单次前向采样，保留全部逐样本原始张量供零偏差落盘与同批评分。"""
    egos, obs_b, mask_b = extract_context_leg_batch(
        context, pairs, sysid_state=DEFAULT_SYSID_STATE, pair_init_states=pair_init_states
    )
    t_ego = torch.as_tensor(egos, dtype=torch.float32, device=sel.device)
    t_obs = torch.as_tensor(obs_b, dtype=torch.float32, device=sel.device)
    t_mask = torch.as_tensor(mask_b, dtype=torch.float32, device=sel.device)
    model = sel.model
    with torch.no_grad():
        h_leg = model.encoder(t_ego, t_obs, t_mask)
        B = int(h_leg.shape[0])
        K = int(num_samples)
        samples = model.sample_joint(
            h_leg,
            num_samples=K,
            num_steps=int(sel.config["cfm_steps"]),
            generator=sel._rng_gen,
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
            kappa=float(sel.config["kappa"]),
            cvar_alpha=float(sel.config["cvar_alpha"]),
            calibrator=ident_cal,
            is_future_batch=False,
        )
        agg["arrival_mean"] = arr_s.mean(dim=1)
        agg["traj_samples"] = traj_s
        agg["cost_s_raw"] = cost_s
        agg["coll_logit_s"] = coll_logit_s
        agg["fail_logit_s"] = fail_logit_s
        agg["dmg_s"] = dmg_s
        agg["ver_dmg_raw_s"] = ver_dmg_raw_s
        return {k: v.detach().cpu().numpy() for k, v in agg.items()}


def _score_rule_on_snapshot(
    rule_sel: CoEvoDreamSelector,
    *,
    context: dict[str, Any],
    remaining: np.ndarray,
    imm_pairs: list[tuple[np.ndarray, np.ndarray, bool]],
    fut_pairs: list[tuple[np.ndarray, np.ndarray, bool]],
    fut_coords: list[tuple[int, int]],
    imm_pred: dict[str, np.ndarray],
    fut_pred: dict[str, np.ndarray] | None,
) -> dict[str, Any]:
    """用生产 _score_edges + solve_open_tsp + solve_open_tsp_all_first_hops 在完全同样本上求解完整续程矩阵与赢家。"""
    n = len(remaining)
    dim = n + 2
    cur_dmg = float(context.get("damage", 0.0))
    c_imm, feas_imm = rule_sel._score_edges(
        imm_pred, cur_dmg, context=context, pairs=imm_pairs, include_risk=True, is_future_batch=False
    )
    mat = np.full((dim, dim), 1e9, dtype=np.float64)
    np.fill_diagonal(mat, 0.0)
    for idx_e, j_node in enumerate(range(1, n + 1)):
        mat[0, j_node] = float(c_imm[idx_e])
    if fut_pred is not None and fut_coords:
        c_fut, _ = rule_sel._score_edges(
            fut_pred, cur_dmg, context=context, pairs=fut_pairs, include_risk=True, is_future_batch=True
        )
        for idx_e, (u, v) in enumerate(fut_coords):
            mat[u, v] = float(c_fut[idx_e])

    # 生产 solver 定赢家，单趟反向 DP 给每个固定首跳的完整总代价 = 首跳 mat[0, j] + 续程 cont_costs_map[j]
    tour_prod, cost_prod = solve_open_tsp(mat)
    _, _, _, cont_costs_map = solve_open_tsp_all_first_hops(mat)
    winner_local = int(tour_prod[0] - 1) if len(tour_prod) >= 1 else 0
    winner_wp = int(remaining[winner_local])

    first_hop_totals = np.array(
        [float(mat[0, j] + cont_costs_map[j]) for j in range(1, n + 1)],
        dtype=np.float64,
    )
    sorted_totals = np.sort(first_hop_totals)
    margin_1_2 = float(sorted_totals[1] - sorted_totals[0]) if n >= 2 else 0.0

    return {
        "matrix": mat,
        "imm_costs": c_imm.astype(np.float64),
        "imm_feasible": feas_imm.astype(bool),
        "first_hop_totals": first_hop_totals,
        "winner_local": winner_local,
        "winner_wp": winner_wp,
        "best_total_cost": float(cost_prod),
        "margin_1_2": margin_1_2,
    }


def _make_fork_agent(
    base_agent: Any,
    encoder: Any,
    *,
    enable_rh_mpr: bool,
    refine_config: dict[str, Any],
    init_obs: dict[str, Any],
    init_damage: float,
) -> Any:
    if not enable_rh_mpr:
        return base_agent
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
    agent.prepare_episode(keep_state=False)
    agent.on_episode_start(init_obs, keep_state=False)
    agent._cur_damage = float(init_damage)
    return agent


class _FixedFirstHopArrivalLatch:
    """单航段分叉选择器：首调固定候选目标，并在目标到达的精确物理子步立刻锁存结局（不受步末剩余子步污染）。"""

    def __init__(self, cand_wp: int, init_visited: np.ndarray) -> None:
        self.cand_wp = int(cand_wp)
        self.init_visited = np.asarray(init_visited, dtype=bool).copy()
        self.call_count = 0
        self.arrival_snapshot: dict[str, Any] | None = None

    def __call__(self, context: dict[str, Any]) -> int:
        self.call_count += 1
        visited = np.asarray(context["visited"], dtype=bool)
        if self.call_count == 1:
            return self.cand_wp
        if self.arrival_snapshot is None and bool(visited[self.cand_wp]):
            metrics = context.get("metrics", {})
            incidental = [
                int(idx)
                for idx in range(len(self.init_visited))
                if idx != self.cand_wp and (not bool(self.init_visited[idx])) and bool(visited[idx])
            ]
            self.arrival_snapshot = {
                "path_length": float(metrics.get("path_length", 0.0)),
                "elapsed_time": float(metrics.get("elapsed_time", 0.0)),
                "energy_proxy": float(metrics.get("energy_proxy", 0.0)),
                "path_smoothness": float(metrics.get("path_smoothness", 0.0)),
                "damage": float(context.get("damage", 0.0)),
                # 注意：Env/env.py:945 在 fork 起点将 _collision_substeps 清零，故此处即为 (t_fork, t_arrive] 精确碰撞子步数
                "collision_substeps": int(context.get("collision_substeps", 0)),
                "incidental_visits": incidental,
            }
        rem = np.flatnonzero(~visited)
        return int(rem[0]) if len(rem) > 0 else -1


def run_single_leg_exact_fork(
    host_env: Any,
    *,
    cand_wp: int,
    base_agent: Any,
    encoder: Any,
    enable_rh_mpr: bool,
    refine_config: dict[str, Any],
    max_leg_steps: int = XDIAG_MAX_LEG_STEPS,
    max_leg_substeps: int = XDIAG_MAX_LEG_SUBSTEPS,
) -> dict[str, Any]:
    """在精确决策点分叉单航段，不冻结外生演进，同时返回到达子步精确锁存结局与整控制步末指标。"""
    init_pl = float(host_env.path_length)
    init_pt = float(host_env.elapsed_time)
    init_ec = float(host_env.energy_proxy)
    init_sm = float(host_env.path_smoothness)
    init_dmg = float(host_env.damage)
    init_visited = np.asarray(host_env.visited, dtype=bool).copy()
    init_next_substep = getattr(host_env, "_next_control_substep", None)
    hold_substeps = 0 if init_next_substep is None else max(0, int(host_env.robot.N) - int(init_next_substep))

    latch = _FixedFirstHopArrivalLatch(cand_wp, init_visited)
    fork, obs, info = host_env.fork_for_rollout(latch, freeze_domain_at_current_time=False)
    try:
        dt_sub = float(getattr(fork.robot, "dt", 0.05))
        post_fork_pt = float(fork.elapsed_time)
        init_partial_substeps = max(0, int(round((post_fork_pt - init_pt) / max(dt_sub, 1e-6))))
        agent = _make_fork_agent(
            base_agent,
            encoder,
            enable_rh_mpr=enable_rh_mpr,
            refine_config=refine_config,
            init_obs=obs,
            init_damage=float(info.get("damage", fork.damage)),
        )
        env_steps = 0
        terminated = bool(info.get("termination_reason") in ("success", "paralyzed"))
        truncated = bool(info.get("termination_reason") == "time_limit")
        hit_leg_budget = False
        step_n = int(getattr(fork.robot, "N", 10))
        while (not bool(fork.visited[cand_wp])) and (not terminated) and (not truncated):
            cur_substeps = max(0, int(round((float(fork.elapsed_time) - init_pt) / max(dt_sub, 1e-6))))
            # 严格校验下一整控制步（cur_substeps + step_n）是否会越过 max_leg_substeps 上限
            if env_steps >= int(max_leg_steps) or (cur_substeps + step_n) > int(max_leg_substeps):
                hit_leg_budget = True
                break
            prev_obs = obs
            state = encoder(prev_obs)
            if enable_rh_mpr:
                action = np.asarray(agent.act(state, deterministic=True, obs=prev_obs), dtype=np.float32)
            else:
                action = np.asarray(agent.act(state, deterministic=True), dtype=np.float32)
            obs, _, terminated, truncated, info = fork.step(action)
            if enable_rh_mpr:
                agent.on_step_end(prev_obs, action, obs, info)
            env_steps += 1

        reached = bool(fork.visited[cand_wp])
        step_end_coll_substeps = int(getattr(fork, "_collision_substeps", 0))
        step_end_dmg_delta = max(0.0, float(fork.damage) - init_dmg)
        step_end_coll = bool(fork.collision or step_end_coll_substeps > 0 or step_end_dmg_delta > 1e-6)
        step_end_incidental = [
            int(idx)
            for idx in range(len(init_visited))
            if idx != int(cand_wp) and (not bool(init_visited[idx])) and bool(fork.visited[idx])
        ]
        actual_substeps = max(0, int(round((float(fork.elapsed_time) - init_pt) / max(dt_sub, 1e-6))))
        sh_sum = agent.summary() if enable_rh_mpr else {}

        # 若到达时锁存到了精确物理子步，使用到达子步结局；否则（未达/瘫痪/超时）回落至终止子步指标
        snap = latch.arrival_snapshot
        if reached and snap is not None:
            arr_coll_sub = int(snap["collision_substeps"])
            arr_dmg_delta = max(0.0, float(snap["damage"]) - init_dmg)
            arr_coll = bool(arr_coll_sub > 0 or arr_dmg_delta > 1e-6)
            arrival_exact = {
                "latched_at_exact_substep": True,
                "reached": True,
                "collision": arr_coll,
                "collision_substeps": arr_coll_sub,
                "paralyzed": False,  # Env/env.py:1224 瘫痪立即 break，先于到达判定，故到达锁存子步必未瘫痪
                "safe_reached": bool(not arr_coll),
                "damage_delta": arr_dmg_delta,
                "leg_pl_m": max(0.0, float(snap["path_length"]) - init_pl),
                "leg_pt_s": max(0.0, float(snap["elapsed_time"]) - init_pt),
                "leg_ec": max(0.0, float(snap["energy_proxy"]) - init_ec),
                "leg_sm": max(0.0, float(snap["path_smoothness"]) - init_sm),
                "incidental_visits": list(snap["incidental_visits"]),
            }
        else:
            arrival_exact = {
                "latched_at_exact_substep": False,
                "reached": reached,
                "collision": step_end_coll,
                "collision_substeps": step_end_coll_substeps,
                "paralyzed": bool(fork.paralyzed),
                "safe_reached": bool(reached and (not step_end_coll)),
                "damage_delta": step_end_dmg_delta,
                "leg_pl_m": max(0.0, float(info["path_length"]) - init_pl),
                "leg_pt_s": max(0.0, float(info["elapsed_time"]) - init_pt),
                "leg_ec": max(0.0, float(info["energy_proxy"]) - init_ec),
                "leg_sm": max(0.0, float(info["path_smoothness"]) - init_sm),
                "incidental_visits": step_end_incidental,
            }

        return {
            "cand_wp": int(cand_wp),
            "hold_substeps": int(hold_substeps),
            "init_partial_substeps": int(init_partial_substeps),
            "env_steps": int(env_steps),
            "actual_substeps": int(actual_substeps),
            "hit_leg_budget": bool(hit_leg_budget),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "termination_reason": info.get("termination_reason"),
            "paralyzed": bool(fork.paralyzed),
            "arrival_exact": arrival_exact,
            "step_end": {
                "reached": reached,
                "collision": step_end_coll,
                "collision_substeps": step_end_coll_substeps,
                "paralyzed": bool(fork.paralyzed),
                "safe_reached": bool(reached and (not step_end_coll)),
                "damage_delta": step_end_dmg_delta,
                "end_damage": float(fork.damage),
                "leg_pl_m": max(0.0, float(info["path_length"]) - init_pl),
                "leg_pt_s": max(0.0, float(info["elapsed_time"]) - init_pt),
                "leg_ec": max(0.0, float(info["energy_proxy"]) - init_ec),
                "leg_sm": max(0.0, float(info["path_smoothness"]) - init_sm),
                "incidental_visits": step_end_incidental,
            },
            "rh_triggers": int(sh_sum.get("shield_triggers", 0)),
            "rh_interventions": int(sh_sum.get("shield_interventions", 0)),
            "rh_deadline_misses": int(sh_sum.get("shield_deadline_misses", 0)),
            "rh_timeout_fallbacks": int(sh_sum.get("shield_timeout_fallbacks", 0)),
        }
    finally:
        fork.close()


class _ForcedFirstHopThenFrozenRefSelector:
    """全航次续跑选择器：第 1 次强制选择指定首跳，后续全部决策委托完全相同的冻结 ref 规划器至共同回基地终点。"""

    def __init__(self, first_wp: int, continuation_selector: CoEvoDreamSelector) -> None:
        self.first_wp = int(first_wp)
        self.cont = continuation_selector
        self.call_count = 0

    def __call__(self, context: dict[str, Any]) -> int:
        self.call_count += 1
        if self.call_count == 1:
            return self.first_wp
        return int(self.cont(context))


def run_full_continuation_fork(
    host_env: Any,
    *,
    cand_wp: int,
    cfm_ckpt: Path,
    continuation_seed: int,
    base_agent: Any,
    encoder: Any,
    enable_rh_mpr: bool,
    refine_config: dict[str, Any],
    device: str,
    max_cont_steps: int = XDIAG_MAX_CONT_STEPS,
    max_cont_substeps: int = XDIAG_MAX_CONT_SUBSTEPS,
) -> dict[str, Any]:
    """从精确决策点强制执行指定首跳，随后沿完全相同的冻结 ref 策略续跑至共同回基地任务终点。"""
    init_pl = float(host_env.path_length)
    init_pt = float(host_env.elapsed_time)
    init_ec = float(host_env.energy_proxy)
    init_sm = float(host_env.path_smoothness)
    init_dmg = float(host_env.damage)
    init_next_substep = getattr(host_env, "_next_control_substep", None)
    hold_substeps = 0 if init_next_substep is None else max(0, int(host_env.robot.N) - int(init_next_substep))

    cont_cfg = make_coevo_decision_config(
        "coevo_cfm",
        cfm_ckpt,
        device=device,
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
        seed=int(continuation_seed),
    )
    cont_sel = CoEvoDreamSelector(cont_cfg)
    forced_sel = _ForcedFirstHopThenFrozenRefSelector(cand_wp, cont_sel)
    fork, obs, info = host_env.fork_for_rollout(forced_sel, freeze_domain_at_current_time=False)
    try:
        dt_sub = float(getattr(fork.robot, "dt", 0.05))
        step_n = int(getattr(fork.robot, "N", 10))
        post_fork_pt = float(fork.elapsed_time)
        init_partial_substeps = max(0, int(round((post_fork_pt - init_pt) / max(dt_sub, 1e-6))))
        agent = _make_fork_agent(
            base_agent,
            encoder,
            enable_rh_mpr=enable_rh_mpr,
            refine_config=refine_config,
            init_obs=obs,
            init_damage=float(info.get("damage", fork.damage)),
        )
        env_steps = 0
        terminated = bool(info.get("termination_reason") in ("success", "paralyzed"))
        truncated = bool(info.get("termination_reason") == "time_limit")
        hit_cont_budget = False
        while (not terminated) and (not truncated):
            cur_substeps = max(0, int(round((float(fork.elapsed_time) - init_pt) / max(dt_sub, 1e-6))))
            if env_steps >= int(max_cont_steps) or (cur_substeps + step_n) > int(max_cont_substeps):
                hit_cont_budget = True
                break
            prev_obs = obs
            state = encoder(prev_obs)
            if enable_rh_mpr:
                action = np.asarray(agent.act(state, deterministic=True, obs=prev_obs), dtype=np.float32)
            else:
                action = np.asarray(agent.act(state, deterministic=True), dtype=np.float32)
            obs, _, terminated, truncated, info = fork.step(action)
            if enable_rh_mpr:
                agent.on_step_end(prev_obs, action, obs, info)
            env_steps += 1

        actual_substeps = max(0, int(round((float(fork.elapsed_time) - init_pt) / max(dt_sub, 1e-6))))
        coll_sub = int(getattr(fork, "_collision_substeps", 0))
        dmg_delta = max(0.0, float(fork.damage) - init_dmg)
        coll_after_fork = bool(fork.collision or coll_sub > 0 or dmg_delta > 1e-6)
        success = bool(info.get("success", False))
        sh_sum = agent.summary() if enable_rh_mpr else {}
        return {
            "cand_wp": int(cand_wp),
            "hold_substeps": int(hold_substeps),
            "init_partial_substeps": int(init_partial_substeps),
            "env_steps": int(env_steps),
            "actual_substeps": int(actual_substeps),
            "hit_cont_budget": bool(hit_cont_budget),
            "success": success,
            "collision_after_fork": coll_after_fork,
            "collision_substeps_after_fork": coll_sub,
            "cf_success_after_fork": bool(success and (not coll_after_fork)),
            "paralyzed": bool(fork.paralyzed),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "termination_reason": info.get("termination_reason"),
            "damage_delta": dmg_delta,
            "rem_pl_m": max(0.0, float(info["path_length"]) - init_pl),
            "rem_pt_s": max(0.0, float(info["elapsed_time"]) - init_pt),
            "rem_ec": max(0.0, float(info["energy_proxy"]) - init_ec),
            "rem_sm": max(0.0, float(info["path_smoothness"]) - init_sm),
            "total_pl_m": float(info["path_length"]),
            "total_pt_s": float(info["elapsed_time"]),
            "total_ec": float(info["energy_proxy"]),
            "total_sm": float(info["path_smoothness"]),
            "rh_triggers": int(sh_sum.get("shield_triggers", 0)),
            "rh_interventions": int(sh_sum.get("shield_interventions", 0)),
            "rh_deadline_misses": int(sh_sum.get("shield_deadline_misses", 0)),
            "rh_timeout_fallbacks": int(sh_sum.get("shield_timeout_fallbacks", 0)),
        }
    finally:
        fork.close()


class _XDiagHostCollector:
    """运行冻结 ref 主轨迹，记录全量快照并按预注册首翻规则现场执行同状态 CRN 真值分叉。"""

    def __init__(
        self,
        *,
        host_env: Any,
        host_idx: int,
        host_seed: int,
        cfm_ckpt: Path,
        rule_selectors: dict[str, CoEvoDreamSelector],
        stacks: dict[str, tuple[Any, Any, bool]],
        refine_config: dict[str, Any],
        device: str,
        enable_forks: bool = True,
        max_leg_steps: int = XDIAG_MAX_LEG_STEPS,
        max_leg_substeps: int = XDIAG_MAX_LEG_SUBSTEPS,
        max_cont_steps: int = XDIAG_MAX_CONT_STEPS,
        max_cont_substeps: int = XDIAG_MAX_CONT_SUBSTEPS,
        cont_remaining_quota_by_contrast: dict[str, int] | None = None,
    ) -> None:
        self.env = host_env
        self.host_idx = int(host_idx)
        self.host_seed = int(host_seed)
        self.cfm_ckpt = cfm_ckpt
        self.rule_selectors = rule_selectors
        self.ref_sel = rule_selectors["ref"]
        self.stacks = stacks
        self.refine_config = refine_config
        self.device = device
        self.enable_forks = bool(enable_forks)
        self.max_leg_steps = int(max_leg_steps)
        self.max_leg_substeps = int(max_leg_substeps)
        self.max_cont_steps = int(max_cont_steps)
        self.max_cont_substeps = int(max_cont_substeps)
        self.cont_remaining_quota_by_contrast = cont_remaining_quota_by_contrast

        self.decision_count = 0
        self.snapshots_meta: list[dict[str, Any]] = []
        self.snapshots_arrays: list[dict[str, np.ndarray]] = []
        self.primary_flip_by_contrast: dict[str, dict[str, Any]] = {}
        self.unique_leg_forks: dict[tuple[int, int, int, str], dict[str, Any]] = {}
        self.unique_cont_forks: dict[tuple[int, int, int, str], dict[str, Any]] = {}

    def __call__(self, context: dict[str, Any]) -> int:
        visited = np.asarray(context["visited"], dtype=np.int8)
        remaining = np.flatnonzero(visited == 0)
        dec_idx = self.decision_count
        self.decision_count += 1
        if len(remaining) == 0:
            return -1
        if len(remaining) == 1:
            return int(remaining[0])

        pos = np.asarray(context["position"], dtype=np.float64).reshape(2)
        wps = np.asarray(context["waypoints"], dtype=np.float64)
        goal = np.asarray(context["goal"], dtype=np.float64).reshape(2)
        cur_dmg = float(context.get("damage", 0.0))
        elapsed = float(context.get("elapsed_time", 0.0))
        init_next_substep = getattr(self.env, "_next_control_substep", None)
        hold_substeps = 0 if init_next_substep is None else max(0, int(self.env.robot.N) - int(init_next_substep))

        n = len(remaining)
        node_pos = [pos] + [wps[int(idx)] for idx in remaining] + [goal]
        dim = n + 2
        imm_pairs = [(node_pos[0], node_pos[j], True) for j in range(1, n + 1)]
        imm_pred = _predict_cfm_with_raw_samples(
            self.ref_sel, context, imm_pairs, num_samples=int(self.ref_sel.config["cfm_samples_immediate"])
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
            cur_vec = np.asarray(context["current"], dtype=np.float64).reshape(2)
            ns = self.ref_sel.model_meta.get("norm_stats", {})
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
            fut_pred = _predict_cfm_with_raw_samples(
                self.ref_sel,
                context,
                fut_pairs,
                num_samples=int(self.ref_sel.config["cfm_samples_future"]),
                pair_init_states=fut_inits,
            )

        rule_res: dict[str, dict[str, Any]] = {}
        for rname, rsel in self.rule_selectors.items():
            rule_res[rname] = _score_rule_on_snapshot(
                rsel,
                context=context,
                remaining=remaining,
                imm_pairs=imm_pairs,
                fut_pairs=fut_pairs,
                fut_coords=fut_coords,
                imm_pred=imm_pred,
                fut_pred=fut_pred,
            )

        p_coll_ucb_raw = np.clip(imm_pred["p_coll_ucb_raw"], 1e-4, 0.999)
        dmg_ucb_raw = np.clip(imm_pred["dmg_ucb_raw"], 0.0, 1.5)
        ref_feas = rule_res["ref"]["imm_feasible"]

        contrast_events: dict[str, Any] = {}
        cands_for_leg_here: set[int] = set()
        cands_for_cont_here: set[int] = set()
        triggered_contrasts_here: list[tuple[str, str, str, int, int, int, int, bool]] = []
        for cname, base_r, alt_r in XDIAG_CONTRASTS:
            w_b = int(rule_res[base_r]["winner_wp"])
            w_a = int(rule_res[alt_r]["winner_wp"])
            lb = int(rule_res[base_r]["winner_local"])
            la = int(rule_res[alt_r]["winner_local"])
            flipped = bool(w_b != w_a)
            base_above_025 = bool(float(p_coll_ucb_raw[lb]) > 0.25)
            alt_above_025 = bool(float(p_coll_ucb_raw[la]) > 0.25)
            both_within_025 = bool(flipped and (not base_above_025) and (not alt_above_025))
            alt_above_only = bool(flipped and (not base_above_025) and alt_above_025)
            base_above_only = bool(flipped and base_above_025 and (not alt_above_025))
            both_above_025 = bool(flipped and base_above_025 and alt_above_025)
            any_above_025 = bool(flipped and (base_above_025 or alt_above_025))
            base_rule_feas_on_alt = bool(rule_res[base_r]["imm_feasible"][la])
            alt_rule_feas_on_alt = bool(rule_res[alt_r]["imm_feasible"][la])
            alt_genuinely_unblocked = bool(flipped and (not base_rule_feas_on_alt) and alt_rule_feas_on_alt)

            # 完整总代价（含首跳 + 续程）分差（在基准规则与替代规则下分别报告）
            margin_under_base = float(rule_res[base_r]["first_hop_totals"][la] - rule_res[base_r]["first_hop_totals"][lb])
            margin_under_alt = float(rule_res[alt_r]["first_hop_totals"][lb] - rule_res[alt_r]["first_hop_totals"][la])
            contrast_events[cname] = {
                "flipped": flipped,
                "base_wp": w_b,
                "alt_wp": w_a,
                "base_p_coll_ucb": float(p_coll_ucb_raw[lb]),
                "alt_p_coll_ucb": float(p_coll_ucb_raw[la]),
                "base_dmg_ucb": float(dmg_ucb_raw[lb]),
                "alt_dmg_ucb": float(dmg_ucb_raw[la]),
                "base_ref_feasible": bool(ref_feas[lb]),
                "alt_ref_feasible": bool(ref_feas[la]),
                "base_rule_feasible_on_alt": base_rule_feas_on_alt,
                "alt_rule_feasible_on_alt": alt_rule_feas_on_alt,
                "alt_genuinely_unblocked_by_alt_rule": alt_genuinely_unblocked,
                "flip_both_within_025": both_within_025,
                "flip_alt_above_025_only": alt_above_only,
                "flip_base_above_025_only": base_above_only,
                "flip_both_above_025": both_above_025,
                "flip_any_above_025": any_above_025,
                "full_tour_margin_under_base": margin_under_base,
                "full_tour_margin_under_alt": margin_under_alt,
            }
            if flipped and (cname not in self.primary_flip_by_contrast):
                run_cont_for_this = True
                if self.cont_remaining_quota_by_contrast is not None:
                    rem_q = int(self.cont_remaining_quota_by_contrast.get(cname, 0))
                    if rem_q > 0:
                        self.cont_remaining_quota_by_contrast[cname] = rem_q - 1
                        run_cont_for_this = True
                    else:
                        run_cont_for_this = False
                triggered_contrasts_here.append((cname, base_r, alt_r, w_b, w_a, lb, la, run_cont_for_this))
                cands_for_leg_here.add(w_b)
                cands_for_leg_here.add(w_a)
                if run_cont_for_this:
                    cands_for_cont_here.add(w_b)
                    cands_for_cont_here.add(w_a)

        # 完整保存本决策点的元数据与逐样本张量/候选矩阵
        snap_id = f"h{self.host_idx:02d}_d{dec_idx:02d}"
        self.snapshots_meta.append(
            {
                "snapshot_id": snap_id,
                "host_idx": self.host_idx,
                "host_seed": self.host_seed,
                "decision_idx": dec_idx,
                "elapsed_time": elapsed,
                "cur_damage": cur_dmg,
                "hold_substeps": hold_substeps,
                "remaining": [int(x) for x in remaining],
                "num_remaining": int(n),
                "num_ref_infeasible_edges": int(np.sum(~ref_feas)),
                "rules": {
                    rn: {
                        "winner_wp": int(rr["winner_wp"]),
                        "winner_local": int(rr["winner_local"]),
                        "best_total_cost": float(rr["best_total_cost"]),
                        "margin_1_2": float(rr["margin_1_2"]),
                        "first_hop_totals": [float(x) for x in rr["first_hop_totals"]],
                        "imm_feasible": [bool(x) for x in rr["imm_feasible"]],
                    }
                    for rn, rr in rule_res.items()
                },
                "contrasts": contrast_events,
            }
        )
        arr_pack: dict[str, np.ndarray] = {
            "remaining": remaining.astype(np.int32),
            "imm_cost_s_raw": imm_pred["cost_s_raw"].astype(np.float32),
            "imm_coll_logit_s": imm_pred["coll_logit_s"].astype(np.float32),
            "imm_fail_logit_s": imm_pred["fail_logit_s"].astype(np.float32),
            "imm_dmg_s": imm_pred["dmg_s"].astype(np.float32),
            "imm_ver_dmg_raw_s": imm_pred["ver_dmg_raw_s"].astype(np.float32),
            "imm_arrival_mean": imm_pred["arrival_mean"].astype(np.float32),
            "imm_p_coll_ucb_raw": p_coll_ucb_raw.astype(np.float32),
            "imm_dmg_ucb_raw": dmg_ucb_raw.astype(np.float32),
        }
        if fut_pred is not None:
            arr_pack["fut_coll_logit_s"] = fut_pred["coll_logit_s"].astype(np.float32)
            arr_pack["fut_fail_logit_s"] = fut_pred["fail_logit_s"].astype(np.float32)
            arr_pack["fut_cost_s_raw"] = fut_pred["cost_s_raw"].astype(np.float32)
        for rn, rr in rule_res.items():
            # 保留 float64 候选矩阵以精确重放近似并列
            arr_pack[f"mat_{rn}"] = rr["matrix"].astype(np.float64)
        self.snapshots_arrays.append(arr_pack)

        # 按预注册首次翻转规则现场执行同状态 CRN 真值分叉（去重候选，整组配对预留，零未来窥视，零宿主污染）
        if self.enable_forks and cands_for_leg_here:
            cont_seed = int(self.host_seed) * 1000 + int(dec_idx)
            for wp_cand in sorted(cands_for_leg_here):
                for sname, (s_agent, s_enc, s_rh) in self.stacks.items():
                    key = (self.host_idx, dec_idx, int(wp_cand), sname)
                    if key not in self.unique_leg_forks:
                        self.unique_leg_forks[key] = run_single_leg_exact_fork(
                            self.env,
                            cand_wp=int(wp_cand),
                            base_agent=s_agent,
                            encoder=s_enc,
                            enable_rh_mpr=bool(s_rh),
                            refine_config=self.refine_config,
                            max_leg_steps=self.max_leg_steps,
                            max_leg_substeps=self.max_leg_substeps,
                        )
                    if int(wp_cand) in cands_for_cont_here and key not in self.unique_cont_forks:
                        self.unique_cont_forks[key] = run_full_continuation_fork(
                            self.env,
                            cand_wp=int(wp_cand),
                            cfm_ckpt=self.cfm_ckpt,
                            continuation_seed=cont_seed,
                            base_agent=s_agent,
                            encoder=s_enc,
                            enable_rh_mpr=bool(s_rh),
                            refine_config=self.refine_config,
                            device=self.device,
                            max_cont_steps=self.max_cont_steps,
                            max_cont_substeps=self.max_cont_substeps,
                        )
            for cname, base_r, alt_r, w_b, w_a, lb, la, did_cont in triggered_contrasts_here:
                ce = contrast_events[cname]
                self.primary_flip_by_contrast[cname] = {
                    "snapshot_id": snap_id,
                    "host_idx": self.host_idx,
                    "host_seed": self.host_seed,
                    "decision_idx": dec_idx,
                    "elapsed_time": elapsed,
                    "cur_damage": cur_dmg,
                    "hold_substeps": hold_substeps,
                    "base_rule": base_r,
                    "alt_rule": alt_r,
                    "base_wp": w_b,
                    "alt_wp": w_a,
                    "base_p_coll_ucb": float(p_coll_ucb_raw[lb]),
                    "alt_p_coll_ucb": float(p_coll_ucb_raw[la]),
                    "flip_both_within_025": bool(ce["flip_both_within_025"]),
                    "flip_alt_above_025_only": bool(ce["flip_alt_above_025_only"]),
                    "flip_base_above_025_only": bool(ce["flip_base_above_025_only"]),
                    "flip_both_above_025": bool(ce["flip_both_above_025"]),
                    "flip_any_above_025": bool(ce["flip_any_above_025"]),
                    "alt_genuinely_unblocked_by_alt_rule": bool(ce["alt_genuinely_unblocked_by_alt_rule"]),
                    "continuation_executed": bool(did_cont),
                    "leg_forks": {
                        sname: {
                            "base": self.unique_leg_forks[(self.host_idx, dec_idx, w_b, sname)],
                            "alt": self.unique_leg_forks[(self.host_idx, dec_idx, w_a, sname)],
                        }
                        for sname in self.stacks
                    },
                    "cont_forks": (
                        {
                            sname: {
                                "base": self.unique_cont_forks[(self.host_idx, dec_idx, w_b, sname)],
                                "alt": self.unique_cont_forks[(self.host_idx, dec_idx, w_a, sname)],
                            }
                            for sname in self.stacks
                        }
                        if did_cont
                        else None
                    ),
                }

        return int(rule_res["ref"]["winner_wp"])


def _summarize_2x2_contrast(
    flip_records: list[dict[str, Any]],
    *,
    stack_a: str,
    stack_b: str,
    contrast_label: str,
) -> dict[str, Any]:
    """按宿主汇总 2×2（旧执行栈 A vs 新执行栈 B × 原首跳 base vs 新首跳 alt）的单段精确到达与全航次续跑对照。"""
    n = len(flip_records)
    if n == 0:
        return {
            "label": contrast_label,
            "stack_a": stack_a,
            "stack_b": stack_b,
            "n_primary_hosts": 0,
            "single_leg_exact": {},
            "full_continuation": {},
        }

    def _agg_leg(recs: list[dict[str, Any]], sname: str) -> dict[str, Any]:
        b_arr = [r["leg_forks"][sname]["base"]["arrival_exact"] for r in recs]
        a_arr = [r["leg_forks"][sname]["alt"]["arrival_exact"] for r in recs]
        b_full = [r["leg_forks"][sname]["base"] for r in recs]
        a_full = [r["leg_forks"][sname]["alt"] for r in recs]
        both_r = [(a, b) for a, b in zip(a_arr, b_arr) if a["reached"] and b["reached"]]
        both_sr = [(a, b) for a, b in zip(a_arr, b_arr) if a["safe_reached"] and b["safe_reached"]]
        return {
            "n_hosts": len(recs),
            "base_safe_reached": sum(1 for x in b_arr if x["safe_reached"]),
            "alt_safe_reached": sum(1 for x in a_arr if x["safe_reached"]),
            "base_coll": sum(1 for x in b_arr if x["collision"]),
            "alt_coll": sum(1 for x in a_arr if x["collision"]),
            "base_par": sum(1 for x in b_arr if x.get("paralyzed", False)),
            "alt_par": sum(1 for x in a_arr if x.get("paralyzed", False)),
            "base_step_end_par": sum(1 for x in b_full if x["paralyzed"]),
            "alt_step_end_par": sum(1 for x in a_full if x["paralyzed"]),
            "base_dmg_mean": float(np.mean([x["damage_delta"] for x in b_arr])),
            "alt_dmg_mean": float(np.mean([x["damage_delta"] for x in a_arr])),
            "base_incidental_legs": sum(1 for x in b_arr if len(x["incidental_visits"]) > 0),
            "alt_incidental_legs": sum(1 for x in a_arr if len(x["incidental_visits"]) > 0),
            "base_budget_or_trunc": sum(1 for x in b_full if x["hit_leg_budget"] or x["truncated"]),
            "alt_budget_or_trunc": sum(1 for x in a_full if x["hit_leg_budget"] or x["truncated"]),
            "base_rh_interventions_total": sum(int(x["rh_interventions"]) for x in b_full),
            "alt_rh_interventions_total": sum(int(x["rh_interventions"]) for x in a_full),
            "base_rh_timeout_fallbacks": sum(int(x["rh_timeout_fallbacks"]) for x in b_full),
            "alt_rh_timeout_fallbacks": sum(int(x["rh_timeout_fallbacks"]) for x in a_full),
            "both_reached_n": len(both_r),
            "both_safe_reached_n": len(both_sr),
            "both_reached_delta_pl_m_note": "单段终点不同，单段航程差仅供诊断，航次收益以 full_continuation 共同终点为准。",
            "both_reached_delta_pl_m": float(np.mean([a["leg_pl_m"] - b["leg_pl_m"] for a, b in both_r])) if both_r else None,
            "both_safe_delta_pl_m": float(np.mean([a["leg_pl_m"] - b["leg_pl_m"] for a, b in both_sr])) if both_sr else None,
        }

    def _agg_cont(recs: list[dict[str, Any]], sname: str) -> dict[str, Any]:
        c_recs = [r for r in recs if r.get("cont_forks") is not None]
        if not c_recs:
            return {"n_hosts": 0}
        b_c = [r["cont_forks"][sname]["base"] for r in c_recs]
        a_c = [r["cont_forks"][sname]["alt"] for r in c_recs]
        both_succ = [(a, b) for a, b in zip(a_c, b_c) if a["success"] and b["success"]]
        both_cf = [(a, b) for a, b in zip(a_c, b_c) if a["cf_success_after_fork"] and b["cf_success_after_fork"]]
        return {
            "n_hosts": len(c_recs),
            "base_cf_success": sum(1 for x in b_c if x["cf_success_after_fork"]),
            "alt_cf_success": sum(1 for x in a_c if x["cf_success_after_fork"]),
            "base_coll": sum(1 for x in b_c if x["collision_after_fork"]),
            "alt_coll": sum(1 for x in a_c if x["collision_after_fork"]),
            "base_par": sum(1 for x in b_c if x["paralyzed"]),
            "alt_par": sum(1 for x in a_c if x["paralyzed"]),
            "base_trunc_or_budget": sum(1 for x in b_c if x["truncated"] or x.get("hit_cont_budget", False)),
            "alt_trunc_or_budget": sum(1 for x in a_c if x["truncated"] or x.get("hit_cont_budget", False)),
            "base_dmg_mean": float(np.mean([x["damage_delta"] for x in b_c])),
            "alt_dmg_mean": float(np.mean([x["damage_delta"] for x in a_c])),
            "base_rh_interventions_total": sum(int(x["rh_interventions"]) for x in b_c),
            "alt_rh_interventions_total": sum(int(x["rh_interventions"]) for x in a_c),
            "base_rh_timeout_fallbacks": sum(int(x["rh_timeout_fallbacks"]) for x in b_c),
            "alt_rh_timeout_fallbacks": sum(int(x["rh_timeout_fallbacks"]) for x in a_c),
            "both_success_n": len(both_succ),
            "both_success_delta_rem_pl_m": float(np.mean([a["rem_pl_m"] - b["rem_pl_m"] for a, b in both_succ])) if both_succ else None,
            "both_success_delta_rem_pt_s": float(np.mean([a["rem_pt_s"] - b["rem_pt_s"] for a, b in both_succ])) if both_succ else None,
            "both_success_delta_rem_ec": float(np.mean([a["rem_ec"] - b["rem_ec"] for a, b in both_succ])) if both_succ else None,
            "both_success_delta_rem_sm": float(np.mean([a["rem_sm"] - b["rem_sm"] for a, b in both_succ])) if both_succ else None,
            "both_cf_n": len(both_cf),
            "both_cf_delta_rem_pl_m": float(np.mean([a["rem_pl_m"] - b["rem_pl_m"] for a, b in both_cf])) if both_cf else None,
            "both_cf_delta_rem_pt_s": float(np.mean([a["rem_pt_s"] - b["rem_pt_s"] for a, b in both_cf])) if both_cf else None,
            "both_cf_delta_rem_ec": float(np.mean([a["rem_ec"] - b["rem_ec"] for a, b in both_cf])) if both_cf else None,
            "both_cf_delta_rem_sm": float(np.mean([a["rem_sm"] - b["rem_sm"] for a, b in both_cf])) if both_cf else None,
        }

    # 严格安全机制定义：排除纯预算截断/超时！
    # 1) 单段安全救援：统一使用到达精确子步端点（arrival_exact.collision / arrival_exact.paralyzed），不受步末残余子步污染
    leg_true_safety_rescue_on_alt = sum(
        1
        for r in flip_records
        if (
            r["leg_forks"][stack_a]["alt"]["arrival_exact"]["collision"]
            or r["leg_forks"][stack_a]["alt"]["arrival_exact"].get("paralyzed", False)
        )
        and r["leg_forks"][stack_b]["alt"]["arrival_exact"]["safe_reached"]
    )
    leg_old_stack_budget_or_trunc_only_on_alt = sum(
        1
        for r in flip_records
        if (not r["leg_forks"][stack_a]["alt"]["arrival_exact"]["collision"])
        and (not r["leg_forks"][stack_a]["alt"]["arrival_exact"].get("paralyzed", False))
        and (
            r["leg_forks"][stack_a]["alt"]["hit_leg_budget"]
            or r["leg_forks"][stack_a]["alt"]["truncated"]
        )
    )

    cont_recs = [r for r in flip_records if r.get("cont_forks") is not None]
    # 2) 全航次真正安全排序翻转：旧栈 A 中 base 明确无撞成功 且 alt 明确观测到碰撞/瘫痪（非超时/预算截断），
    #    同时新栈 B 中 base 与 alt 均无撞成功 且 alt 剩余航程更短！
    cont_true_safety_rank_flip_hosts = sum(
        1
        for r in cont_recs
        if r["cont_forks"][stack_a]["base"]["cf_success_after_fork"]
        and (
            r["cont_forks"][stack_a]["alt"]["collision_after_fork"]
            or r["cont_forks"][stack_a]["alt"]["paralyzed"]
        )
        and r["cont_forks"][stack_b]["base"]["cf_success_after_fork"]
        and r["cont_forks"][stack_b]["alt"]["cf_success_after_fork"]
        and (r["cont_forks"][stack_b]["alt"]["rem_pl_m"] < r["cont_forks"][stack_b]["base"]["rem_pl_m"])
    )
    cont_old_stack_budget_or_trunc_hosts = sum(
        1
        for r in cont_recs
        if any(
            (not r["cont_forks"][stack_a][side]["collision_after_fork"])
            and (not r["cont_forks"][stack_a][side]["paralyzed"])
            and (
                r["cont_forks"][stack_a][side]["truncated"]
                or r["cont_forks"][stack_a][side].get("hit_cont_budget", False)
            )
            for side in ("base", "alt")
        )
    )
    cont_in_b_both_cf_alt_shorter_hosts = sum(
        1
        for r in cont_recs
        if r["cont_forks"][stack_b]["alt"]["cf_success_after_fork"]
        and r["cont_forks"][stack_b]["base"]["cf_success_after_fork"]
        and (r["cont_forks"][stack_b]["alt"]["rem_pl_m"] < r["cont_forks"][stack_b]["base"]["rem_pl_m"])
    )

    # 完整四支差分（DiD），显式覆盖全部交互模式而非仅单一翻转计数
    if cont_recs:
        a_b_cf = sum(1 for r in cont_recs if r["cont_forks"][stack_a]["base"]["cf_success_after_fork"])
        a_a_cf = sum(1 for r in cont_recs if r["cont_forks"][stack_a]["alt"]["cf_success_after_fork"])
        b_b_cf = sum(1 for r in cont_recs if r["cont_forks"][stack_b]["base"]["cf_success_after_fork"])
        b_a_cf = sum(1 for r in cont_recs if r["cont_forks"][stack_b]["alt"]["cf_success_after_fork"])
        four_cell_did = {
            "n_cont_hosts": len(cont_recs),
            "stack_a_base_cf": a_b_cf,
            "stack_a_alt_cf": a_a_cf,
            "stack_b_base_cf": b_b_cf,
            "stack_b_alt_cf": b_a_cf,
            "alt_minus_base_cf_in_a": a_a_cf - a_b_cf,
            "alt_minus_base_cf_in_b": b_a_cf - b_b_cf,
            "did_cf_count_b_minus_a": (b_a_cf - b_b_cf) - (a_a_cf - a_b_cf),
        }
    else:
        four_cell_did = {"n_cont_hosts": 0}

    return {
        "label": contrast_label,
        "stack_a": stack_a,
        "stack_b": stack_b,
        "n_primary_hosts": n,
        "n_continuation_covered_hosts": len(cont_recs),
        "n_continuation_skipped_over_budget": n - len(cont_recs),
        "n_both_within_025": sum(1 for r in flip_records if r["flip_both_within_025"]),
        "n_alt_above_025_only": sum(1 for r in flip_records if r["flip_alt_above_025_only"]),
        "n_base_above_025_only": sum(1 for r in flip_records if r["flip_base_above_025_only"]),
        "n_both_above_025": sum(1 for r in flip_records if r["flip_both_above_025"]),
        "n_alt_genuinely_unblocked": sum(1 for r in flip_records if r["alt_genuinely_unblocked_by_alt_rule"]),
        "leg_true_safety_rescue_on_alt": int(leg_true_safety_rescue_on_alt),
        "leg_old_stack_budget_or_trunc_only_on_alt": int(leg_old_stack_budget_or_trunc_only_on_alt),
        "cont_true_safety_rank_flip_hosts": int(cont_true_safety_rank_flip_hosts),
        "cont_old_stack_budget_or_trunc_hosts": int(cont_old_stack_budget_or_trunc_hosts),
        "cont_in_b_both_cf_alt_shorter_hosts": int(cont_in_b_both_cf_alt_shorter_hosts),
        "cont_four_cell_did": four_cell_did,
        "single_leg_exact": {
            stack_a: _agg_leg(flip_records, stack_a),
            stack_b: _agg_leg(flip_records, stack_b),
        },
        "full_continuation": {
            stack_a: _agg_cont(flip_records, stack_a),
            stack_b: _agg_cont(flip_records, stack_b),
        },
    }


def _run_historical_phase2a_attribution(
    *,
    p2a_hosts_path: Path,
    p2a_calib_adapter_path: Path,
    ecs_ckpt: Path,
    cfm_ckpt: Path,
    refine_config: dict[str, Any],
    device: str,
    smoke: bool = False,
) -> dict[str, Any]:
    """仅作历史负结果归因：在旧 Phase 2A 25 个 val_select 宿主同批样本上拆解 only_eff_affine vs only_pos_risk_offset。"""
    hosts_obj = json.loads(p2a_hosts_path.read_text(encoding="utf-8"))
    val_cases = [c for c in hosts_obj["cases"] if c.get("split") == "val_select"]
    if smoke:
        val_cases = val_cases[:2]
    if not val_cases:
        return {"ran": False, "reason": "no_val_select_cases"}

    cal_bundle = load_closedloop_adapter(p2a_calib_adapter_path, device=device)
    full_cal = dict(cal_bundle["calibrator"])
    cal_variants: dict[str, dict[str, Any] | None] = {
        "p2a_ref_cfm0": None,
        "p2a_only_eff_affine": {
            **full_cal,
            "coll_logit_offset": 0.0,
            "fail_logit_offset": 0.0,
            "dmg_scale": 1.0,
        },
        "p2a_only_pos_risk_offset": {
            **full_cal,
            "eff_slope": [1.0, 1.0, 1.0, 1.0],
            "eff_intercept": [0.0, 0.0, 0.0, 0.0],
        },
        "p2a_full_calib_only": full_cal,
    }

    base_agent, encoder, _ = load_checkpoint(ecs_ckpt, device)
    clear_model_cache()
    dev_t = torch.device(device)
    choices: dict[str, list[int]] = {k: [] for k in cal_variants}
    mean_eff_list: dict[str, list[float]] = {k: [] for k in cal_variants}
    mean_soft_risk_list: dict[str, list[float]] = {k: [] for k in cal_variants}
    n_decs = 0
    hist_substeps = 0

    for case in val_cases:
        sd = int(case["seed"])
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

        env_cfg = copy.deepcopy(hosts_obj["env"])
        if smoke:
            env_cfg["max_steps"] = 30
        env = build_env({"task": "closed", "env": env_cfg}, "closed", scene=case["scene"])

        def _hist_selector(ctx: dict[str, Any]) -> int:
            nonlocal n_decs
            visited = np.asarray(ctx["visited"], dtype=np.int8)
            rem = np.flatnonzero(visited == 0)
            if len(rem) == 0:
                return -1
            if len(rem) == 1:
                return int(rem[0])
            n = len(rem)
            pos = np.asarray(ctx["position"], dtype=np.float64).reshape(2)
            wps = np.asarray(ctx["waypoints"], dtype=np.float64)
            goal = np.asarray(ctx["goal"], dtype=np.float64).reshape(2)
            cur_dmg = float(ctx.get("damage", 0.0))
            node_pos = [pos] + [wps[int(idx)] for idx in rem] + [goal]
            dim = n + 2
            imm_pairs = [(node_pos[0], node_pos[j], True) for j in range(1, n + 1)]
            imm_raw = _predict_cfm_with_raw_samples(
                sel, ctx, imm_pairs, num_samples=int(sel.config["cfm_samples_immediate"])
            )
            fut_pairs: list[tuple[np.ndarray, np.ndarray, bool]] = []
            fut_coords: list[tuple[int, int]] = []
            for i in range(1, n + 1):
                for j in range(1, dim):
                    if i != j:
                        fut_pairs.append((node_pos[i], node_pos[j], False))
                        fut_coords.append((i, j))
            fut_raw = None
            if fut_pairs:
                cur_vec = np.asarray(ctx["current"], dtype=np.float64).reshape(2)
                ns = sel.model_meta.get("norm_stats", {})
                pt_mean = float(ns.get("cost_mean", [0, 30, 0, 0, 0])[1])
                pt_std = float(ns.get("cost_std", [1, 20, 1, 1, 1])[1])
                arr_by = {}
                for k_idx in range(n):
                    w_a = decode_arrival_local_to_world(
                        imm_raw["arrival_mean"][k_idx], node_pos[0], node_pos[k_idx + 1], cur_vec
                    )
                    w_a["damage"] = float(np.clip(cur_dmg + float(imm_raw["dmg_mean_raw"][k_idx]), 0.0, 0.99))
                    w_a["time_offset"] = max(2.0, float(imm_raw["cost_mean_raw"][k_idx, 1]) * pt_std + pt_mean)
                    arr_by[k_idx + 1] = w_a
                fut_raw = _predict_cfm_with_raw_samples(
                    sel,
                    ctx,
                    fut_pairs,
                    num_samples=int(sel.config["cfm_samples_future"]),
                    pair_init_states=[arr_by.get(u) for (u, _) in fut_coords],
                )

            ref_winner = int(rem[0])
            for vname, vcal in cal_variants.items():
                if vcal is None:
                    ip, fp = imm_raw, fut_raw
                else:
                    with torch.no_grad():
                        it = apply_global_calibrator_to_samples(
                            cost_s=torch.as_tensor(imm_raw["cost_s_raw"], device=dev_t),
                            coll_logit_s=torch.as_tensor(imm_raw["coll_logit_s"], device=dev_t),
                            fail_logit_s=torch.as_tensor(imm_raw["fail_logit_s"], device=dev_t),
                            dmg_s=torch.as_tensor(imm_raw["dmg_s"], device=dev_t),
                            ver_dmg_raw_s=torch.as_tensor(imm_raw["ver_dmg_raw_s"], device=dev_t),
                            temp=temp,
                            online_risk_bias=0.0,
                            kappa=kappa,
                            cvar_alpha=cvar_alpha,
                            calibrator=vcal,
                            is_future_batch=False,
                        )
                        it["traj_samples"] = torch.as_tensor(imm_raw["traj_samples"], device=dev_t)
                        ip = {k: v.detach().cpu().numpy() for k, v in it.items()}
                        if fut_raw is not None:
                            ft = apply_global_calibrator_to_samples(
                                cost_s=torch.as_tensor(fut_raw["cost_s_raw"], device=dev_t),
                                coll_logit_s=torch.as_tensor(fut_raw["coll_logit_s"], device=dev_t),
                                fail_logit_s=torch.as_tensor(fut_raw["fail_logit_s"], device=dev_t),
                                dmg_s=torch.as_tensor(fut_raw["dmg_s"], device=dev_t),
                                ver_dmg_raw_s=torch.as_tensor(fut_raw["ver_dmg_raw_s"], device=dev_t),
                                temp=temp,
                                online_risk_bias=0.0,
                                kappa=kappa,
                                cvar_alpha=cvar_alpha,
                                calibrator=vcal,
                                is_future_batch=True,
                            )
                            fp = {k: v.detach().cpu().numpy() for k, v in ft.items()}
                        else:
                            fp = None
                ce, _ = sel._score_edges(ip, cur_dmg, context=ctx, pairs=imm_pairs, include_risk=False)
                ct, feas = sel._score_edges(ip, cur_dmg, context=ctx, pairs=imm_pairs, include_risk=True)
                infeas_p = np.where(feas, 0.0, float(sel.config["infeasible_penalty"]))
                sr = ct - ce - infeas_p
                mean_eff_list[vname].append(float(np.mean(ce)))
                mean_soft_risk_list[vname].append(float(np.mean(sr)))
                rr = _score_rule_on_snapshot(
                    sel,
                    context=ctx,
                    remaining=rem,
                    imm_pairs=imm_pairs,
                    fut_pairs=fut_pairs,
                    fut_coords=fut_coords,
                    imm_pred=ip,
                    fut_pred=fp,
                )
                choices[vname].append(int(rr["winner_wp"]))
                if vname == "p2a_ref_cfm0":
                    ref_winner = int(rr["winner_wp"])
            n_decs += 1
            return ref_winner

        env.target_selector = _hist_selector
        try:
            obs, _ = env.reset(seed=sd)
            agent = _make_fork_agent(
                base_agent,
                encoder,
                enable_rh_mpr=True,
                refine_config=refine_config,
                init_obs=obs,
                init_damage=0.0,
            )
            terminated = truncated = False
            while not (terminated or truncated):
                prev_obs = obs
                st = encoder(prev_obs)
                act = np.asarray(agent.act(st, deterministic=True, obs=prev_obs), dtype=np.float32)
                obs, _, terminated, truncated, info = env.step(act)
                agent.on_step_end(prev_obs, act, obs, info)
            hist_substeps += max(0, len(env.trajectory) - 1)
        finally:
            env.close()

    ref_ch = choices["p2a_ref_cfm0"]
    full_ch = choices["p2a_full_calib_only"]
    out_vars = {}
    for vn in cal_variants:
        ch = choices[vn]
        out_vars[vn] = {
            "mean_eff_cost": float(np.mean(mean_eff_list[vn])) if mean_eff_list[vn] else 0.0,
            "mean_soft_risk": float(np.mean(mean_soft_risk_list[vn])) if mean_soft_risk_list[vn] else 0.0,
            "rerank_rate_vs_ref": float(np.mean([a != b for a, b in zip(ch, ref_ch)])) if n_decs > 0 else 0.0,
            "rerank_count_vs_ref": int(sum(1 for a, b in zip(ch, ref_ch) if a != b)),
            "agreement_with_full_calib_only": float(np.mean([a == b for a, b in zip(ch, full_ch)])) if n_decs > 0 else 0.0,
        }
    return {
        "ran": True,
        "role": "historical_phase2a_negative_result_attribution_only_not_for_xdiag_selection",
        "num_old_val_select_hosts": len(val_cases),
        "num_decisions": int(n_decs),
        "actual_substeps": int(hist_substeps),
        "variants": out_vars,
    }


def _save_xdiag_snapshots_npz(
    out_root: Path,
    snapshots_meta: list[dict[str, Any]],
    snapshots_arrays: list[dict[str, np.ndarray]],
) -> tuple[Path, str, Path, str]:
    """将全量候选矩阵、逐样本 logits 与决策快照元数据落盘并输出独立 SHA256。"""
    npz_path = out_root / "xdiag_snapshots.npz"
    flat: dict[str, np.ndarray] = {"num_snapshots": np.array([len(snapshots_meta)], dtype=np.int64)}
    for i, ap in enumerate(snapshots_arrays):
        for k, arr in ap.items():
            flat[f"s{i:04d}_{k}"] = arr
    np.savez_compressed(npz_path, **flat)
    npz_sha = sha256_file(npz_path)
    (out_root / "xdiag_snapshots.sha256").write_text(f"{npz_sha}  {npz_path.name}\n", encoding="utf-8")

    meta_path = out_root / "xdiag_snapshots_meta.json"
    write_json(meta_path, {"num_snapshots": len(snapshots_meta), "snapshots": snapshots_meta})
    meta_sha = sha256_file(meta_path)
    return npz_path, npz_sha, meta_path, meta_sha


def run_xdiag_routing_leverage(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    out_dir: str | Path = DEFAULT_XDIAG_OUT_ROOT,
    device: str = "cuda",
) -> dict[str, Any]:
    """核验冻结清单后运行 X-Diag：30 新宿主路由杠杆拆解 + 首次翻转 2×2 CRN 单段与全航次分叉 + 历史 Phase 2A 归因。"""
    manifest, verified_sha = verify_xdiag_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    dev = str(resolve_device(device))
    runtime_fp = collect_runtime_env_fingerprint(dev)
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    smoke = bool(manifest.get("smoke", False))
    t0 = time.perf_counter()

    ecs_p = Path(manifest["checkpoints"]["ecs_best"]["path"])
    td3_p = Path(manifest["checkpoints"]["td3_latest"]["path"])
    cfm_p = Path(manifest["checkpoints"]["cfm_step0"]["path"])
    hosts_suite = json.loads(Path(manifest["nominal_hosts_suite"]["path"]).read_text(encoding="utf-8"))
    refine_cfg = manifest["refine_config"]

    ecs_agent, ecs_enc, _ = load_checkpoint(ecs_p, dev)
    td3_agent, td3_enc, _ = load_checkpoint(td3_p, dev)
    stacks: dict[str, tuple[Any, Any, bool]] = {
        "ecs_off": (ecs_agent, ecs_enc, False),
        "ecs_on": (ecs_agent, ecs_enc, True),
        "td3_naked": (td3_agent, td3_enc, False),
    }

    max_leg_steps = 15 if smoke else XDIAG_MAX_LEG_STEPS
    max_leg_substeps = 150 if smoke else XDIAG_MAX_LEG_SUBSTEPS
    max_cont_steps = 40 if smoke else XDIAG_MAX_CONT_STEPS
    max_cont_substeps = 400 if smoke else XDIAG_MAX_CONT_SUBSTEPS
    cont_quota_cap = 2 if smoke else XDIAG_MAX_CONT_HOSTS_PER_CONTRAST
    cont_remaining_quota = {c[0]: cont_quota_cap for c in XDIAG_CONTRASTS}

    all_snaps_meta: list[dict[str, Any]] = []
    all_snaps_arrays: list[dict[str, np.ndarray]] = []
    primary_flips_by_contrast: dict[str, list[dict[str, Any]]] = {c[0]: [] for c in XDIAG_CONTRASTS}
    host_outcomes: list[dict[str, Any]] = []
    total_unique_leg_forks = 0
    total_unique_cont_forks = 0
    host_rollout_substeps = 0
    single_leg_fork_substeps = 0
    continuation_fork_substeps = 0

    print(f"\n[X-Diag] Running on {len(hosts_suite['cases'])} fresh isolated nominal hosts ...", flush=True)
    clear_model_cache()
    for case in hosts_suite["cases"]:
        sd = int(case["seed"])
        h_idx = int(case["host_idx"])
        rule_selectors: dict[str, CoEvoDreamSelector] = {}
        for rname, ov in XDIAG_RULE_OVERRIDES.items():
            cfg = make_coevo_decision_config(
                "coevo_cfm",
                cfm_p,
                device=dev,
                replan_mode="closed_loop",
                enable_midleg_replan=False,
                enable_online_calibration=False,
                enable_nearfield_stress=False,
                seed=0,
            )
            cfg.update(ov)
            rule_selectors[rname] = CoEvoDreamSelector(cfg)

        env = build_env({"task": "closed", "env": copy.deepcopy(hosts_suite["env"])}, "closed", scene=case["scene"])
        col = _XDiagHostCollector(
            host_env=env,
            host_idx=h_idx,
            host_seed=sd,
            cfm_ckpt=cfm_p,
            rule_selectors=rule_selectors,
            stacks=stacks,
            refine_config=refine_cfg,
            device=dev,
            enable_forks=True,
            max_leg_steps=max_leg_steps,
            max_leg_substeps=max_leg_substeps,
            max_cont_steps=max_cont_steps,
            max_cont_substeps=max_cont_substeps,
            cont_remaining_quota_by_contrast=cont_remaining_quota,
        )
        env.target_selector = col
        try:
            obs, _ = env.reset(seed=sd)
            host_agent = _make_fork_agent(
                ecs_agent,
                ecs_enc,
                enable_rh_mpr=True,
                refine_config=refine_cfg,
                init_obs=obs,
                init_damage=0.0,
            )
            terminated = truncated = False
            while not (terminated or truncated):
                prev_obs = obs
                st = ecs_enc(prev_obs)
                act = np.asarray(host_agent.act(st, deterministic=True, obs=prev_obs), dtype=np.float32)
                obs, _, terminated, truncated, info = env.step(act)
                host_agent.on_step_end(prev_obs, act, obs, info)
            host_sub = max(0, len(env.trajectory) - 1)
            host_rollout_substeps += host_sub
            host_outcomes.append(
                {
                    "host_idx": h_idx,
                    "seed": sd,
                    "success": bool(info["success"]),
                    "collision": bool(info["collision"]),
                    "paralyzed": bool(info.get("paralyzed", False)),
                    "damage": float(info.get("damage", 0.0)),
                    "step_count": int(info["step_count"]),
                    "actual_substeps": int(host_sub),
                    "num_snapshots": len(col.snapshots_meta),
                }
            )
            all_snaps_meta.extend(col.snapshots_meta)
            all_snaps_arrays.extend(col.snapshots_arrays)
            total_unique_leg_forks += len(col.unique_leg_forks)
            total_unique_cont_forks += len(col.unique_cont_forks)
            single_leg_fork_substeps += sum(int(v["actual_substeps"]) for v in col.unique_leg_forks.values())
            continuation_fork_substeps += sum(int(v["actual_substeps"]) for v in col.unique_cont_forks.values())
            for cname, frec in col.primary_flip_by_contrast.items():
                primary_flips_by_contrast[cname].append(frec)
        finally:
            env.close()

    npz_p, npz_sha, meta_p, meta_sha = _save_xdiag_snapshots_npz(out_root, all_snaps_meta, all_snaps_arrays)

    # 汇总全量快照级与宿主级路由杠杆统计（零翻转如实记录）
    n_snaps = len(all_snaps_meta)
    n_hosts = len(host_outcomes)
    routing_summary: dict[str, Any] = {
        "total_hosts": n_hosts,
        "total_multi_candidate_snapshots": n_snaps,
        "host_ref_cf_sr": float(np.mean([1.0 if (h["success"] and not h["collision"]) else 0.0 for h in host_outcomes])) if n_hosts else 0.0,
        "snapshots_with_any_ref_infeasible_edge": sum(1 for s in all_snaps_meta if s["num_ref_infeasible_edges"] > 0),
        "total_ref_infeasible_edges": sum(int(s["num_ref_infeasible_edges"]) for s in all_snaps_meta),
        "rules_mean_margin_1_2": {
            rn: float(np.mean([s["rules"][rn]["margin_1_2"] for s in all_snaps_meta])) if n_snaps else 0.0
            for rn in XDIAG_RULE_OVERRIDES
        },
        "contrasts": {},
    }
    for cname, base_r, alt_r in XDIAG_CONTRASTS:
        flips = [s for s in all_snaps_meta if s["contrasts"][cname]["flipped"]]
        hosts_with_flip = sorted({int(s["host_idx"]) for s in flips})
        both_in = [s for s in flips if s["contrasts"][cname]["flip_both_within_025"]]
        alt_ov = [s for s in flips if s["contrasts"][cname]["flip_alt_above_025_only"]]
        base_ov = [s for s in flips if s["contrasts"][cname]["flip_base_above_025_only"]]
        both_ov = [s for s in flips if s["contrasts"][cname]["flip_both_above_025"]]
        unblk = [s for s in flips if s["contrasts"][cname]["alt_genuinely_unblocked_by_alt_rule"]]
        routing_summary["contrasts"][cname] = {
            "base_rule": base_r,
            "alt_rule": alt_r,
            "total_snapshots": n_snaps,
            "flip_snapshots": len(flips),
            "flip_rate_snapshots": float(len(flips) / max(1, n_snaps)),
            "total_hosts": n_hosts,
            "hosts_with_at_least_one_flip": len(hosts_with_flip),
            "flip_rate_hosts": float(len(hosts_with_flip) / max(1, n_hosts)),
            "flip_both_within_025_snapshots": len(both_in),
            "flip_alt_above_025_only_snapshots": len(alt_ov),
            "flip_base_above_025_only_snapshots": len(base_ov),
            "flip_both_above_025_snapshots": len(both_ov),
            "flip_any_above_025_snapshots": len(alt_ov) + len(base_ov) + len(both_ov),
            "alt_genuinely_unblocked_snapshots": len(unblk),
            "mean_margin_under_base_on_flips": float(np.mean([s["contrasts"][cname]["full_tour_margin_under_base"] for s in flips])) if flips else None,
            "mean_margin_under_alt_on_flips": float(np.mean([s["contrasts"][cname]["full_tour_margin_under_alt"] for s in flips])) if flips else None,
            "primary_first_flip_hosts_selected": len(primary_flips_by_contrast[cname]),
            "continuation_covered_hosts": sum(1 for r in primary_flips_by_contrast[cname] if r["continuation_executed"]),
            "continuation_skipped_over_budget_hosts": sum(1 for r in primary_flips_by_contrast[cname] if not r["continuation_executed"]),
        }

    # 汇总 2×2 同状态 CRN 真值分叉（主：ecs_off vs ecs_on；组合栈：td3_naked vs ecs_on）
    fork_2x2_summary: dict[str, Any] = {}
    for cname, _, _ in XDIAG_CONTRASTS:
        frecs = primary_flips_by_contrast[cname]
        fork_2x2_summary[cname] = {
            "primary_rh_mpr_isolation_ecs_off_vs_ecs_on": _summarize_2x2_contrast(
                frecs, stack_a="ecs_off", stack_b="ecs_on", contrast_label=f"{cname}:ecs_off_vs_ecs_on"
            ),
            "secondary_combined_stack_td3_naked_vs_ecs_on": _summarize_2x2_contrast(
                frecs, stack_a="td3_naked", stack_b="ecs_on", contrast_label=f"{cname}:td3_naked_vs_ecs_on"
            ),
            "logical_4fork_count_primary_2x2": 4 * len(frecs),
            "logical_6fork_count_all_3_stacks": 6 * len(frecs),
        }

    # 历史 Phase 2A 负结果单因素归因（仅读旧 25 val_select，与 X-Diag 30 新宿主严格分离）
    h2a_meta = manifest.get("historical_phase2a_attribution_inputs", {})
    if h2a_meta.get("available"):
        print("[X-Diag] Running historical Phase 2A offline single-factor attribution (old 25 val_select) ...", flush=True)
        hist_p2a_attr = _run_historical_phase2a_attribution(
            p2a_hosts_path=Path(h2a_meta["p2a_hosts_path"]),
            p2a_calib_adapter_path=Path(h2a_meta["calib_adapter_path"]),
            ecs_ckpt=ecs_p,
            cfm_ckpt=cfm_p,
            refine_config=refine_cfg,
            device=dev,
            smoke=smoke,
        )
    else:
        hist_p2a_attr = {"ran": False, "reason": "phase2a_artifacts_not_found"}

    hist_substeps_total = int(hist_p2a_attr.get("actual_substeps", 0)) if hist_p2a_attr.get("ran") else 0
    total_sim_substeps = host_rollout_substeps + single_leg_fork_substeps + continuation_fork_substeps + hist_substeps_total
    report = {
        "benchmark": "coevo_v3_xdiag_routing_leverage_and_2x2_forks",
        "inference_role": "independent_nominal_diagnostic_only_zero_dev_touch",
        "manifest_sha256": verified_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "runtime_env_fingerprint": runtime_fp,
        "total_wall_seconds": float(time.perf_counter() - t0),
        "artifacts": {
            "snapshots_npz": {"path": str(npz_p.resolve()), "sha256": npz_sha},
            "snapshots_meta_json": {"path": str(meta_p.resolve()), "sha256": meta_sha},
        },
        "fork_budget_ledger": {
            "single_leg_max_control_steps": max_leg_steps,
            "single_leg_max_physics_substeps": max_leg_substeps,
            "continuation_max_control_steps": max_cont_steps,
            "continuation_max_physics_substeps": max_cont_substeps,
            "continuation_host_quota_per_contrast": cont_quota_cap,
            "unique_single_leg_forks_executed": int(total_unique_leg_forks),
            "unique_continuation_forks_executed": int(total_unique_cont_forks),
            "primary_hosts_per_contrast": {k: len(v) for k, v in primary_flips_by_contrast.items()},
            "continuation_coverage_per_contrast": {
                k: {
                    "covered_hosts": sum(1 for r in v if r["continuation_executed"]),
                    "skipped_over_budget_hosts": sum(1 for r in v if not r["continuation_executed"]),
                }
                for k, v in primary_flips_by_contrast.items()
            },
            "actual_substeps_ledger": {
                "host_rollout_substeps": int(host_rollout_substeps),
                "single_leg_fork_substeps": int(single_leg_fork_substeps),
                "continuation_fork_substeps": int(continuation_fork_substeps),
                "historical_phase2a_substeps": int(hist_substeps_total),
                "total_simulation_substeps": int(total_sim_substeps),
            },
        },
        "host_outcomes": host_outcomes,
        "routing_leverage_summary": routing_summary,
        "crn_2x2_fork_summary": fork_2x2_summary,
        "primary_flip_records": primary_flips_by_contrast,
        "historical_phase2a_attribution": hist_p2a_attr,
    }
    rep_p = out_root / "xdiag_report.json"
    write_json(rep_p, report)
    rep_sha = sha256_file(rep_p)
    (out_root / "xdiag_report.sha256").write_text(f"{rep_sha}  {rep_p.name}\n", encoding="utf-8")
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CoEvo v3 X-Diag 独立名义路由杠杆与 2x2 CRN 真值分叉诊断")
    parser.add_argument("--freeze-manifest", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--expected-manifest-sha256", default="")
    parser.add_argument("--out-dir", default=DEFAULT_XDIAG_OUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    mp = project_path(args.out_dir) / "xdiag_manifest.json"
    if args.freeze_manifest:
        mpath, msha = generate_and_freeze_xdiag_manifest(args.out_dir, smoke=args.smoke)
        print(f"[X-Diag] 冻结清单已生成：{mpath}", flush=True)
        print(f"[X-Diag] 独立 SHA256：{msha}", flush=True)
        return
    if args.run_all:
        if not args.expected_manifest_sha256:
            parser.error("--run-all 必须显式传入 --expected-manifest-sha256")
        rep = run_xdiag_routing_leverage(
            mp,
            expected_manifest_sha256=args.expected_manifest_sha256,
            out_dir=args.out_dir,
            device=args.device,
        )
        print(f"\n[X-Diag DONE] wall={rep['total_wall_seconds']:.1f}s", flush=True)
        rs = rep["routing_leverage_summary"]
        print(f"  Hosts={rs['total_hosts']} Snaps={rs['total_multi_candidate_snapshots']} Ref_CF-SR={rs['host_ref_cf_sr']*100:.1f}%", flush=True)
        for cname, cstat in rs["contrasts"].items():
            f2 = rep["crn_2x2_fork_summary"][cname]["primary_rh_mpr_isolation_ecs_off_vs_ecs_on"]
            c_on = f2["full_continuation"].get("ecs_on", {})
            c_off = f2["full_continuation"].get("ecs_off", {})
            dpl_on = c_on.get("both_cf_delta_rem_pl_m")
            dpl_s = f"{dpl_on:+.1f}m" if dpl_on is not None else "N/A"
            print(
                f"  {cname:10s} | flips={cstat['flip_snapshots']:3d}/{cstat['total_snapshots']} ({cstat['flip_rate_snapshots']*100:4.1f}%) "
                f"hosts={cstat['hosts_with_at_least_one_flip']:2d}/{cstat['total_hosts']} "
                f"[both<=0.25:{cstat['flip_both_within_025_snapshots']}, alt>0.25:{cstat['flip_alt_above_025_only_snapshots']}, unblk:{cstat['alt_genuinely_unblocked_snapshots']}] "
                f"| cont_cov={cstat['continuation_covered_hosts']}/{cstat['primary_first_flip_hosts_selected']} "
                f"ecs_off CF(b/a)={c_off.get('base_cf_success',0)}/{c_off.get('alt_cf_success',0)} "
                f"ecs_on CF(b/a)={c_on.get('base_cf_success',0)}/{c_on.get('alt_cf_success',0)} "
                f"true_flip={f2.get('cont_true_safety_rank_flip_hosts',0)} cont_bothCF_dPL(on)={dpl_s}",
                flush=True,
            )
        return
    parser.error("请显式指定 --freeze-manifest 或 --run-all")


if __name__ == "__main__":
    main()
