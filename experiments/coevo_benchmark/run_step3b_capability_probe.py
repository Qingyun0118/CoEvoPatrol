"""DPW-CoEvo Step 3B（路线 2 前置诊断门控）：小预算、不相交探针种子的盾后能力迁移与选边翻转诊断。

核心设计原则（Antigravity + Codex 共识协议，零重训前置门控）：
  1. 严格种子隔离：使用与全局注册表（DYNAMIC_SEED_RANGES）、dynamic_v2 与 holdout50k 均零重叠的
     独立探针种子段（300000..330999；含 structured 派生种子全量审计），落盘至独立目录
     Results/coevo_experiments/fair_v2/dpw_step3b_probe/，绝不触碰 dynamic_v2 或 holdout50k。
  2. 严格因果快照与同外生 CRN 真值对照：
     - 宿主回合使用冻结 TD3_latest + 精简护盾 (H=4, hold=1) + CFM_step0（无在线校准、零 SysID）；
     - 每回合至多采集 2 个真实因果决策快照：step=0 首决策（与控制器/护盾无关）与 mid_mission（到达
       第 3 个途径点且剩余 >= 4 点，完整保留真实非零速度、推力、已演化海流/漂移障碍、历史损耗、
       子步锁相 _next_control_substep、同源碰撞冷却 _last_damage_time 与 _sensor_rng）；
     - 在每个快照处，对最多 M=4 条确定性 shortlisted 候选首跳边（CFM 实选、纯效率最优、去 CFM 风险最优、
       最近高风险/次近几何点）分别执行 fork_for_rollout(..., freeze_domain_at_current_time=False) 的
       盾 OFF（裸 TD3_latest）vs 盾 ON（TD3_latest + 精简 H=4/hold=1 护盾）单航段真值推演，
       全程精确计数并报告宿主步与分叉真值步预算。
  3. 无漂移评分分解（运行时强制 rtol=0.0, atol=1e-6 核对 CoEvoDreamSelector._score_edges）：
     - 精确拆解为：geom_eff_pure（无阻塞绕行）、geom_blockage_delta（blockage_detour_m=14m）、
       neural_eff（0.28 权重）、cfm_risk_term（risk_weight/damage_weight/fail_weight）、
       geom_soft_term（geom_soft_weight=0.75）、infeasible_term（+25.0 悬崖）；
     - 同时给出固定续程 V_rem 下的反事实整航程选边（去悬崖 / 去 CFM 风险 / 去 geom_soft / 纯效率 /
       去阻塞纯效率 / 真实 OFF 预言 / 真实 ON 预言），直接回答“盾后是否真的产生更短且无撞的选边翻转”
       以及“CFM 多绕路的根因究竟来自 CFM 风险过悲观、+25 悬崖、geom_soft 还是 0.72 几何锚定”。
  4. 明确 Go/No-Go 门控（开跑前冻结于清单）：若无明确盾后选边翻转证据，则保留可移植护盾结论，暂缓重训。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from Decision.coevo.features import DEFAULT_SYSID_STATE, _obstacles_to_array
from Decision.coevo.selector import CoEvoDreamSelector, _compute_soft_dynamic_geom_risk, clear_model_cache
from Decision.coevo.tour_solver import solve_open_tsp
from Env.domain_evolution import DYNAMIC_OOD_CONDITIONS, make_dynamic_ocean_spec, make_dynamic_ood_spec
from Env.env import ENV_PHYSICS_VERSION
from experiments.coevo_benchmark.eval_coevo import ShieldedControlAgent, make_coevo_decision_config
from experiments.coevo_benchmark.run_step2b_holdout import (
    CORE_DEPENDENCY_FILES as STEP2B_CORE_DEPENDENCY_FILES,
    DEFAULT_CFM_CKPT,
    DEFAULT_HOLDOUT_SCENE_ROOT,
    DEFAULT_TD3_CKPT,
    _generate_holdout_ood_suite,
    _generate_holdout_structured_suite,
    sha256_file,
)
from experiments.coevo_benchmark.run_step3a_orthogonal import (
    LEAN_SHIELD_CONFIG,
    collect_runtime_env_fingerprint,
    paired_bootstrap_ci,
)
from experiments.coevo_benchmark.train_capability import _binary_auroc
from experiments.dynamic_benchmark.seed_registry import validate_seed_disjointness
from experiments.dynamic_benchmark.suites import (
    DYNAMIC_SUITE_SCHEMA_VERSION,
    _build_standard_suite,
    _canonical,
    _clean_suite_env,
    _snapshot_env_case,
)
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, load_checkpoint, project_path, resolve_device, write_json

DEFAULT_STEP3B_OUT_ROOT = "Results/coevo_experiments/fair_v2/dpw_step3b_probe"
PROBE_SEED_OFFSET = 100000

PROBE_SUITES: tuple[str, ...] = (
    "probe_random_8",
    "probe_structured_8",
    "probe_ood_8",
)

STEP3B_CORE_DEPENDENCY_FILES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *STEP2B_CORE_DEPENDENCY_FILES,
            "experiments/coevo_benchmark/run_step3a_orthogonal.py",
            "experiments/coevo_benchmark/run_step3b_capability_probe.py",
        )
    )
)

STEP3B_PROBE_CONFIG: dict[str, Any] = {
    "probe_seed_offset": PROBE_SEED_OFFSET,
    "num_random": 10,
    "num_structured_order": 4,
    "num_structured_turn": 3,
    "num_structured_detour": 3,
    "num_ood_per_condition": 1,
    "max_snapshots_per_episode": 2,
    "mid_snapshot_visited_target": 3,
    "min_remaining_for_snapshot": 4,
    "shortlist_min_candidates": 4,
    "max_leg_steps": 400,
    "shorter_flip_pl_margin_m": 5.0,
    "shorter_flip_tour_margin": 0.08,
    "host_uses_shield": True,
    "shield_config": copy.deepcopy(LEAN_SHIELD_CONFIG),
}

STEP3B_PROBE_PROTOCOL: dict[str, Any] = {
    "scope_statement": (
        "Step 3B 为零重训、小预算的盾后能力迁移与选边翻转开发诊断探针，运行于 30 例与 dynamic_v2、"
        "holdout50k 及全局注册表均严格不相交的探针种子（300000..330999），不用于最终泛化宣称。"
        "首跳真值叠加静态续程矩阵 V_rem 为续程代理（非整航次真值；沿途附带访问 incidental_visits 可能改变"
        "后续路径），安全效率比较限制在双方均于 ON 下实际安全到达的快照，并按 30 个独立宿主回合聚类汇总。"
    ),
    "fork_audit_guarantees": (
        "在每个真实因果决策快照（step=0 与 mid_mission）处，OFF/ON 候选航段均从完全相同的 env "
        "状态经 fork_for_rollout(..., freeze_domain_at_current_time=False) 分叉，共享完全相同的 "
        "robot 状态、elapsed_time、子步锁相 _next_control_substep、历史损耗 damage、同源冷却 "
        "_last_damage_time、damage_events、flow_history、_sensor_rng 与外生非平稳域演化；"
        "候选到达后若同一控制步尚有残余子步且仍有未访点，锁点回调返回确定性最近剩余合法点以安全完成该控制步，"
        "外层循环随即终止单航段（记录 incidental_visits）；ON 护盾以分叉初始真实 info['damage'] 初始化 _cur_damage；"
        "所有 step() 调用数与按实际 elapsed_time 折算的真实物理子步总量（含早期瘫痪/到达的残余子步）均计入 budget_ledger。"
    ),
    "go_no_go_rules": {
        "paired_shift_evidence": (
            "以同候选航段的成对碰撞率下降（paired_coll_drop_off_to_on = true_coll_rate_off - true_coll_rate_on >= 0.05）"
            "与成对救援/退化计数（shield_rescued_legs > shield_regressed_legs）作为盾后能力迁移证据；"
            "因同一 p_coll_mean 下均值偏差变化 (p_mean - coll_on) - (p_mean - coll_off) 与碰撞率下降代数等价，"
            "是否确实过悲观须另行依据 pmean_calib_bias_on 及边级校准指标（brier/ece10/auroc）判断。"
            "同时将不可行标定航段拆分为 already_safe_off_and_on / shield_rescued_infeasible / still_unsafe_on 三类，"
            "绝不把无盾本就安全的航段混计为盾后迁移证据。UCB 与 +25 悬崖仅用于选边代价归因。"
        ),
        "proceed_to_lightweight_recalib_or_weight_ablation": (
            "仅当满足：(a) 成立上述成对盾后能力迁移证据；且 (b) 至少一条风险/悬崖消融规则（no_infeas 或 no_cfm_risk）"
            "相对生产 orig 满足 ON 净安全收益非负（rescued_on >= harmed_on）且按宿主回合聚类后的盾后新增更短安全改善率"
            " episodes_shield_induced_improved / n_episodes >= 0.10（一般更短安全率 episodes_improved_safe_on_rate 仅作独立诊断），"
            "才进入开发集轻量风险重校准/权重消融对照（Go 仍只进入轻量开发对照，不构成确认结论）。"
        ),
        "proceed_to_shield_aware_retrain": (
            "仅当轻量风险重校准后，ON 航段真实排序/代价仍存在显著错配且可由盾后数据重训修正时才启动受控重训。"
        ),
        "defer_retraining_keep_portable_shield": (
            "若未满足上述成对能力迁移与盾后净收益判据（或偏差主要由非 CFM 几何锚定/开闭环节奏主导），则判 No-Go / 暂缓重训，"
            "诚实保留“可移植因果预测安全护盾”核心结论。"
        ),
    },
    "attribution_notes": {
        "no_cfm_risk_nested": "no_cfm_risk 同时移除 CFM 风险项（cfm_risk_term）与 +25 不可行悬崖（infeasible_term），应与仅去悬崖的 no_infeas 作嵌套对照解读。",
        "no_blockage_eff_scope": "no_blockage_eff 仅拆 14m 直线走廊阻塞绕行项（geom_blockage_delta），0.72 几何锚定（geom_anchor_weight=0.72）仍然生效，不能由该消融单独判定 0.72 权重该不该改。",
        "capability_shift_vs_overpessimism": "相同 p_coll_mean 下 OFF→ON 均值偏差变化与 paired_coll_drop_off_to_on 代数等价，仅表述为能力迁移；是否过悲观以 pmean_calib_bias_on 及边级校准指标为准。",
    },
}


def _collect_holdout50k_excluded_seeds() -> set[int]:
    """读取冻结的 holdout50k 清单（只读种子集合校验，不触碰评估数据）以确保探针种子严格不相交。"""
    excluded: set[int] = set()
    mp = project_path(DEFAULT_HOLDOUT_SCENE_ROOT) / "holdout_manifest.json"
    if not mp.exists():
        return excluded
    mf = json.loads(mp.read_text(encoding="utf-8"))
    for smeta in mf.get("suites", {}).values():
        smin = int(smeta.get("seed_min", 0))
        smax = int(smeta.get("seed_max", -1))
        if smax >= smin:
            excluded.update(range(smin, smax + 1))
    for ds in mf.get("structured_derived_seeds", []):
        excluded.add(int(ds))
    return excluded


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(probs))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(probs[mask])) - float(np.mean(labels[mask])))
    return float(ece)


def decompose_immediate_edge_scores(
    selector: CoEvoDreamSelector,
    pred: dict[str, np.ndarray],
    cur_damage: float,
    context: dict[str, Any],
    pairs: list[tuple[np.ndarray, np.ndarray, bool]],
) -> dict[str, np.ndarray]:
    """精确拆解 CoEvoDreamSelector._score_edges 的每一项标量贡献（零近似、零漂移）。"""
    B = int(pred["cost_ucb"].shape[0])
    cost_vec = pred["cost_ucb"]
    neural_eff_raw = cost_vec @ selector.cost_weights
    neural_eff = neural_eff_raw.astype(np.float64)

    geom_anchor_w = float(selector.config.get("geom_anchor_weight", 0.72))
    obs_arr = _obstacles_to_array(context["obstacles"])
    boat_r = float(context["boat_radius"])
    cur = np.asarray(context["current"], dtype=np.float64).reshape(2)
    block_m = float(selector.config.get("blockage_detour_m", 14.0))

    euclid_dist = np.zeros(B, dtype=np.float64)
    geom_eff_pure = np.zeros(B, dtype=np.float64)
    geom_eff = np.zeros(B, dtype=np.float64)
    geom_blockage_delta = np.zeros(B, dtype=np.float64)

    for i, (p0, pt, is_imm) in enumerate(pairs):
        p0_arr = np.asarray(p0, dtype=np.float64)
        pt_arr = np.asarray(pt, dtype=np.float64)
        d_vec = pt_arr - p0_arr
        dist = float(np.hypot(d_vec[0], d_vec[1]))
        euclid_dist[i] = dist
        if dist < 1e-6:
            continue
        u_hat = d_vec / dist
        v_eff = max(0.8, 2.2 + 0.6 * float(np.dot(cur, u_hat)))
        detour_m = 0.0
        if len(obs_arr) > 0:
            rel = obs_arr[:, :2] - p0_arr[None, :]
            proj = rel @ u_hat
            in_seg = (proj > -2.0) & (proj < dist + 2.0)
            if np.any(in_seg):
                idx = np.flatnonzero(in_seg)
                p_check = obs_arr[idx, :2].copy()
                if is_imm:
                    t_p = np.clip(proj[idx] / v_eff, 0.0, 45.0)
                    p_check += obs_arr[idx, 4:6] * t_p[:, None]
                rel_c = p_check - p0_arr[None, :]
                s_c = np.clip(rel_c @ u_hat, 0.0, dist)
                closest = s_c[:, None] * u_hat[None, :]
                perp_d = np.linalg.norm(rel_c - closest, axis=1)
                comb_r = obs_arr[idx, 2] + boat_r + 1.8
                pen = np.maximum(0.0, comb_r - perp_d)
                n_blk = float(np.sum(pen > 0.0))
                detour_m = n_blk * block_m + 1.5 * float(np.sum(pen))
        est_len_pure = dist
        est_time_pure = est_len_pure / v_eff
        geom_eff_pure[i] = 0.55 * (est_len_pure / 60.0) + 0.45 * (est_time_pure / 25.0)
        est_len = dist + detour_m
        est_time = est_len / v_eff
        geom_eff[i] = 0.55 * (est_len / 60.0) + 0.45 * (est_time / 25.0)
        geom_blockage_delta[i] = geom_eff[i] - geom_eff_pure[i]

    if geom_anchor_w > 0.0:
        eff_cost_raw = geom_anchor_w * geom_eff + (1.0 - geom_anchor_w) * neural_eff_raw
        eff_cost_no_blockage_raw = geom_anchor_w * geom_eff_pure + (1.0 - geom_anchor_w) * neural_eff_raw
    else:
        eff_cost_raw = neural_eff_raw.copy()
        eff_cost_no_blockage_raw = neural_eff_raw.copy()
    eff_cost = eff_cost_raw.astype(np.float64)
    eff_cost_no_blockage = eff_cost_no_blockage_raw.astype(np.float64)

    p_coll_u = np.clip(pred["p_coll_ucb"], 1e-4, 0.999)
    p_fail = np.clip(pred["p_fail_mean"], 1e-4, 0.999)
    dmg_u = np.clip(pred["dmg_ucb"], 0.0, 1.5)

    # 严格在生产原 dtype（通常为 float32）上复现 selector._score_edges 的风险累加与原位 += 量化操作，
    # 并将量化后的实际增量记为 geom_soft_term，保证高风险边下与生产总分零漂移。
    cfm_risk_raw = (
        float(selector.config["risk_weight"]) * (-np.log(1.0 - p_coll_u))
        + float(selector.config["damage_weight"]) * dmg_u
        + float(selector.config["fail_weight"]) * (-np.log(1.0 - p_fail))
    )
    risk_term_raw = cfm_risk_raw.copy()

    geom_soft_w = float(selector.config.get("geom_soft_weight", 0.0))
    if selector.strategy == "coevo_cfm" and geom_soft_w > 0.0 and "traj_samples" in pred:
        norm_stats = selector.model_meta.get("norm_stats", {})
        pt_mean = float(norm_stats.get("cost_mean", [0, 30, 0, 0, 0])[1])
        pt_std = float(norm_stats.get("cost_std", [1, 20, 1, 1, 1])[1])
        for i, (p0, pt, is_imm) in enumerate(pairs):
            if not is_imm:
                continue
            est_pt = max(5.0, float(pred["cost_mean"][i, 1]) * pt_std + pt_mean)
            durs = np.full(pred["traj_samples"].shape[1], est_pt, dtype=np.float64)
            g_risk = _compute_soft_dynamic_geom_risk(
                pred["traj_samples"][i], p0, pt, durs, obs_arr, boat_r
            )
            risk_term_raw[i] += geom_soft_w * g_risk

    cfm_risk_term = cfm_risk_raw.astype(np.float64)
    geom_soft_term = (risk_term_raw.astype(np.float64) - cfm_risk_term).astype(np.float64)

    feasible = (p_coll_u <= float(selector.config["coll_threshold"])) & (
        float(cur_damage) + dmg_u < 1.0 - float(selector.config["damage_margin"])
    )
    infeasible_raw = np.where(feasible, 0.0, float(selector.config["infeasible_penalty"]))
    infeasible_term = infeasible_raw.astype(np.float64)
    # 与 selector._score_edges L482/L499 逐 dtype 与逐运算顺序完全一致
    total_cost = (eff_cost_raw + risk_term_raw + infeasible_raw).astype(np.float64)

    return {
        "euclid_dist": euclid_dist,
        "geom_eff_pure": geom_eff_pure,
        "geom_blockage_delta": geom_blockage_delta,
        "geom_eff": geom_eff,
        "neural_eff": neural_eff,
        "eff_cost": eff_cost,
        "eff_cost_no_blockage": eff_cost_no_blockage,
        "cfm_risk_term": cfm_risk_term,
        "geom_soft_term": geom_soft_term,
        "infeasible_term": infeasible_term,
        "feasible": feasible,
        "total_cost": total_cost,
    }


def _generate_probe_suites(scene_root: Path, *, smoke: bool = False) -> tuple[dict[str, Any], list[int]]:
    """生成 30 例与全局注册表、dynamic_v2 与 holdout50k 严格零重叠的探针场景套件。"""
    scene_root.mkdir(parents=True, exist_ok=True)
    cfg = STEP3B_PROBE_CONFIG
    n_rand = 2 if smoke else int(cfg["num_random"])
    n_ord = 1 if smoke else int(cfg["num_structured_order"])
    n_turn = 1 if smoke else int(cfg["num_structured_turn"])
    n_det = 1 if smoke else int(cfg["num_structured_detour"])
    n_ood_each = 1

    rand_seeds = [300000 + i for i in range(n_rand)]
    ord_seeds = [310000 + i for i in range(n_ord)]
    turn_seeds = [310000 + n_ord + i for i in range(n_turn)]
    det_seeds = [310000 + n_ord + n_turn + i for i in range(n_det)]
    ood_conds = list(DYNAMIC_OOD_CONDITIONS)[: (2 if smoke else len(DYNAMIC_OOD_CONDITIONS))]
    ood_seeds = [330000 + c_idx * 100 + j for c_idx in range(len(ood_conds)) for j in range(n_ood_each)]

    # 生成 probe_random_8
    base_task = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
    rand_suite = _build_standard_suite(
        name="probe_random_8",
        task_cfg=base_task,
        seeds=rand_seeds,
        prefix="probe_rand8",
        category="probe_random_8",
    )

    # 生成 probe_structured_8（复用经审计的筛选器并记录全部派生种子）
    struct_suite, derived_seeds = _generate_holdout_structured_suite(ord_seeds, turn_seeds, det_seeds)
    struct_suite["name"] = "probe_structured_8"
    for c in struct_suite["cases"]:
        c["case_id"] = str(c["case_id"]).replace("holdout_", "probe_")

    # 生成 probe_ood_8（复用经审计的 OOD 套件生成器以严格保留 storm_dense / adversarial_mix 等环境覆写）
    ood_suite = _generate_holdout_ood_suite(330000, n_each=n_ood_each)
    ood_suite["name"] = "probe_ood_8"
    if smoke:
        ood_suite["cases"] = ood_suite["cases"][:2]
        ood_suite["seeds"] = [int(c["seed"]) for c in ood_suite["cases"]]
        ood_seeds = list(ood_suite["seeds"])
    for c in ood_suite["cases"]:
        c["case_id"] = str(c["case_id"]).replace("holdout_", "probe_")

    # 严格审计：与全局注册表 + holdout50k 零重叠
    holdout_excl = _collect_holdout50k_excluded_seeds()
    extra_check: dict[str, Any] = {
        "probe_random_8": rand_seeds,
        "probe_structured_and_derived": set(ord_seeds + turn_seeds + det_seeds) | set(derived_seeds),
        "probe_ood_8": ood_seeds,
    }
    if holdout_excl:
        extra_check["holdout50k_excluded"] = holdout_excl
    validate_seed_disjointness(extra_ranges=extra_check)

    suite_objs = {
        "probe_random_8": rand_suite,
        "probe_structured_8": struct_suite,
        "probe_ood_8": ood_suite,
    }
    suites_meta: dict[str, Any] = {}
    for sname, sobj in suite_objs.items():
        spath = scene_root / f"{sname}.json"
        write_json(spath, sobj)
        seeds = [int(c["seed"]) for c in sobj["cases"]]
        suites_meta[sname] = {
            "path": str(spath.resolve()),
            "num_cases": len(sobj["cases"]),
            "seed_min": min(seeds),
            "seed_max": max(seeds),
            "sha256": sha256_file(spath),
        }
    return suites_meta, derived_seeds


def generate_and_freeze_step3b_manifest(
    out_dir: str | Path = DEFAULT_STEP3B_OUT_ROOT,
    *,
    td3_ckpt: str | Path = DEFAULT_TD3_CKPT,
    cfm_ckpt: str | Path = DEFAULT_CFM_CKPT,
    smoke: bool = False,
) -> tuple[Path, str]:
    """生成 30 例不相交探针场景并冻结 step3b_probe_manifest.json 与独立 SHA256。"""
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    suites_meta, derived_seeds = _generate_probe_suites(out_root / "scenes", smoke=smoke)

    td3_p = project_path(td3_ckpt).resolve()
    cfm_p = project_path(cfm_ckpt).resolve()
    manifest = {
        "version": 1,
        "benchmark": "step3b_capability_shift_probe",
        "physics_version": ENV_PHYSICS_VERSION,
        "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
        "smoke": bool(smoke),
        "total_episodes": int(sum(v["num_cases"] for v in suites_meta.values())),
        "suites": suites_meta,
        "structured_derived_seeds": [int(x) for x in derived_seeds],
        "seed_disjointness_verified": True,
        "checkpoints": {
            "td3_ckpt": str(td3_p),
            "td3_sha256": sha256_file(td3_p),
            "cfm_ckpt": str(cfm_p),
            "cfm_sha256": sha256_file(cfm_p),
        },
        "code_sha256": {rel: sha256_file(project_path(rel)) for rel in STEP3B_CORE_DEPENDENCY_FILES},
        "probe_config": copy.deepcopy(STEP3B_PROBE_CONFIG),
        "preregistered_protocol": copy.deepcopy(STEP3B_PROBE_PROTOCOL),
    }
    mp = out_root / "step3b_probe_manifest.json"
    write_json(mp, manifest)
    msha = sha256_file(mp)
    (out_root / "step3b_probe_manifest.sha256").write_text(f"{msha}  {mp.name}\n", encoding="utf-8")
    return mp, msha


def verify_step3b_manifest(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    """严格核验 Step 3B 探针清单 SHA256、探针配置/协议、场景文件、检查点与全部代码依赖。"""
    mp = project_path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"Step 3B 探针清单不存在：{mp}")
    exp = str(expected_manifest_sha256 or "").strip().lower()
    if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
        raise RuntimeError(f"必须提供合法 64 位 expected_manifest_sha256：{expected_manifest_sha256!r}")
    actual = sha256_file(mp)
    if actual != exp:
        raise RuntimeError(f"Step 3B 清单 SHA256 失配：{actual} != {exp}")

    mf = json.loads(mp.read_text(encoding="utf-8"))
    if mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"物理版本失配：{mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if mf.get("probe_config") != STEP3B_PROBE_CONFIG:
        raise RuntimeError("清单 probe_config 与代码锁定配置不一致")
    if mf.get("preregistered_protocol") != STEP3B_PROBE_PROTOCOL:
        raise RuntimeError("清单 preregistered_protocol 与代码锁定协议不一致")
    for sname, smeta in mf["suites"].items():
        if sha256_file(smeta["path"]) != smeta["sha256"]:
            raise RuntimeError(f"探针场景 SHA256 失配：{sname}")
    for kp, kh in (("td3_ckpt", "td3_sha256"), ("cfm_ckpt", "cfm_sha256")):
        if sha256_file(mf["checkpoints"][kp]) != mf["checkpoints"][kh]:
            raise RuntimeError(f"检查点 SHA256 失配：{kp}")
    cmap = mf.get("code_sha256", {})
    missing = [f for f in STEP3B_CORE_DEPENDENCY_FILES if f not in cmap]
    if missing:
        raise RuntimeError(f"清单缺少核心代码依赖：{missing}")
    for rel, h in cmap.items():
        if sha256_file(project_path(rel)) != h:
            raise RuntimeError(f"代码文件 SHA256 失配：{rel}")
    return mf, actual


def _run_forked_single_leg(
    env: Any,
    cand_wp_idx: int,
    base_agent: Any,
    encoder: Any,
    *,
    enable_shield: bool,
    shield_cfg: dict[str, Any],
    max_leg_steps: int,
) -> dict[str, Any]:
    """在当前精确因果决策点分叉真实环境，执行单航段 OFF 或 ON 推演并返回真值与步预算。"""
    init_visited = env.visited.copy()
    init_damage = float(env.damage)
    init_pl = float(env.path_length)
    init_pt = float(env.elapsed_time)
    init_ec = float(env.energy_proxy)
    init_sm = float(env.path_smoothness)
    init_substep = env._next_control_substep

    def _locked_selector(ctx: dict[str, Any], _j: int = int(cand_wp_idx)) -> int:
        visited_arr = np.asarray(ctx["visited"])
        if not bool(visited_arr[_j]):
            return _j
        # 候选点已在控制步中间被访问：按 Env/env.py 要求返回确定性最近剩余合法点以完成该控制步残余子步，
        # 外层 while 循环检测到 fork.visited[cand_wp_idx] == True 后立即结束单航段。
        rem_idx = [int(i) for i in np.flatnonzero(visited_arr == 0)]
        if not rem_idx:
            return -1
        pos = np.asarray(ctx["position"], dtype=np.float64).reshape(2)
        wps = np.asarray(ctx["waypoints"], dtype=np.float64)
        return min(rem_idx, key=lambda idx: (float(np.linalg.norm(wps[idx] - pos)), idx))

    fork, obs, info = env.fork_for_rollout(_locked_selector, freeze_domain_at_current_time=False)
    try:
        dt_sub = float(getattr(fork.robot, "dt", 0.05))
        post_fork_pt = float(fork.elapsed_time)
        init_partial_substeps = max(0, int(round((post_fork_pt - init_pt) / max(dt_sub, 1e-6))))
        if enable_shield:
            agent: Any = ShieldedControlAgent(
                base_agent,
                base_agent,
                encoder,
                mode=str(shield_cfg.get("shield_mode", "rollout")),
                horizon_steps=int(shield_cfg.get("shield_horizon", 4)),
                escape_hold_steps=int(shield_cfg.get("shield_escape_hold", 1)),
                trigger_clear_m=float(shield_cfg.get("shield_trigger_clear", 7.5)),
                trigger_proj_s=float(shield_cfg.get("shield_trigger_proj_s", 2.0)),
                d_safe=float(shield_cfg.get("shield_d_safe", 1.2)),
                radius_inflate=float(shield_cfg.get("shield_radius_inflate", 1.25)),
                timeout_ms=float(shield_cfg.get("shield_timeout_ms", 8.0)),
            )
            agent.prepare_episode(keep_state=False)
            agent.on_episode_start(obs, keep_state=False)
            # 严格继承分叉初始因果历史损耗（含 mid-step 残余子步更新后的最新损耗）
            agent._cur_damage = float(info.get("damage", fork.damage))
        else:
            agent = base_agent

        env_steps = 0
        terminated = bool(info.get("termination_reason") in ("success", "paralyzed"))
        truncated = bool(info.get("termination_reason") == "time_limit")
        while (not bool(fork.visited[cand_wp_idx])) and (not terminated) and (not truncated) and (env_steps < int(max_leg_steps)):
            prev_obs = obs
            state = encoder(prev_obs)
            if enable_shield:
                action = np.asarray(agent.act(state, deterministic=True, obs=prev_obs), dtype=np.float32)
            else:
                action = np.asarray(agent.act(state, deterministic=True), dtype=np.float32)
            obs, _, terminated, truncated, info = fork.step(action)
            if enable_shield:
                agent.on_step_end(prev_obs, action, obs, info)
            env_steps += 1

        reached = bool(fork.visited[cand_wp_idx])
        actual_substeps = max(0, int(round((float(fork.elapsed_time) - init_pt) / max(dt_sub, 1e-6))))
        incidental = [
            int(idx)
            for idx in range(len(init_visited))
            if idx != int(cand_wp_idx) and (not bool(init_visited[idx])) and bool(fork.visited[idx])
        ]
        sh_sum = agent.summary() if enable_shield else {}
        return {
            "reached": reached,
            "collision": bool(fork.collision),
            "safe_reached": bool(reached and (not bool(fork.collision))),
            "paralyzed": bool(fork.paralyzed),
            "damage_delta": max(0.0, float(fork.damage) - init_damage),
            "end_damage": float(fork.damage),
            "leg_pl_m": max(0.0, float(info["path_length"]) - init_pl),
            "leg_pt_s": max(0.0, float(info["elapsed_time"]) - init_pt),
            "leg_ec": max(0.0, float(info["energy_proxy"]) - init_ec),
            "leg_sm": max(0.0, float(info["path_smoothness"]) - init_sm),
            "min_clear": min(float(fork.min_obstacle_clearance), 0.0) if bool(fork.collision) else float(fork.min_obstacle_clearance),
            "incidental_visits": incidental,
            "env_steps": int(env_steps),
            "init_partial_substeps": int(init_partial_substeps),
            "actual_substeps": int(actual_substeps),
            "init_next_control_substep": init_substep,
            "shield_triggers": int(sh_sum.get("shield_triggers", 0)),
            "shield_interventions": int(sh_sum.get("shield_interventions", 0)),
            "shield_deadline_misses": int(sh_sum.get("shield_deadline_misses", 0)),
            "shield_timeout_fallbacks": int(sh_sum.get("shield_timeout_fallbacks", 0)),
        }
    finally:
        fork.close()


def _select_shortlist_indices(
    remaining: np.ndarray,
    decomp: dict[str, np.ndarray],
    pred: dict[str, np.ndarray],
    required_ks: tuple[int, ...],
    min_candidates: int,
) -> list[int]:
    """确定性筛选候选局部下标 k：保证全部反事实规则全集合 argmin 均被纳入，不足 min_candidates 时按最近高风险/最近距离补齐。"""
    n = len(remaining)
    selected: list[int] = []
    for k in required_ks:
        if 0 <= int(k) < n and int(k) not in selected:
            selected.append(int(k))
    # 若唯一反事实候选不足 min_candidates，优先补入最近且 CFM 判为有风险（p_coll_ucb >= 0.15）的未选候选，再按距离补齐
    rem_k = [k for k in range(n) if k not in selected]
    risky_short = sorted([k for k in rem_k if float(pred["p_coll_ucb"][k]) >= 0.15], key=lambda k: float(decomp["euclid_dist"][k]))
    for k in risky_short:
        if len(selected) >= min_candidates:
            break
        selected.append(int(k))
    nearest_rem = sorted([k for k in range(n) if k not in selected], key=lambda k: float(decomp["euclid_dist"][k]))
    for k in nearest_rem:
        if len(selected) >= min_candidates:
            break
        selected.append(int(k))
    return selected


def _build_pure_geom_future_matrix(context: dict[str, Any], remaining: np.ndarray) -> np.ndarray:
    """构建与 _true_norm_eff 完全同量纲的纯几何续程矩阵（0.55*(dist/60)+0.45*(dist/v_eff/25)）。"""
    pos = np.asarray(context["position"], dtype=np.float64).reshape(2)
    wps = np.asarray(context["waypoints"], dtype=np.float64)
    goal = np.asarray(context["goal"], dtype=np.float64).reshape(2)
    cur = np.asarray(context["current"], dtype=np.float64).reshape(2)
    n = len(remaining)
    node_pos = [pos] + [wps[int(idx)] for idx in remaining] + [goal]
    dim = n + 2
    mat = np.full((dim, dim), 1e9, dtype=np.float64)
    np.fill_diagonal(mat, 0.0)
    for u in range(dim - 1):
        for v in range(1, dim):
            if u == v or (u == 0 and v == dim - 1):
                continue
            d_vec = node_pos[v] - node_pos[u]
            dist = float(np.hypot(d_vec[0], d_vec[1]))
            if dist < 1e-6:
                mat[u, v] = 0.0
                continue
            u_hat = d_vec / dist
            v_eff = max(0.8, 2.2 + 0.6 * float(np.dot(cur, u_hat)))
            mat[u, v] = 0.55 * (dist / 60.0) + 0.45 * ((dist / v_eff) / 25.0)
    return mat


def _solve_first_hop_with_prod_tie(base_mat: np.ndarray, imm_row: np.ndarray) -> int:
    """使用与生产 CoEvoDreamSelector 完全一致的 solve_open_tsp 求解替换首跳行后的首跳局部下标 k (0..n-1)。"""
    n = int(base_mat.shape[0]) - 2
    if n <= 0:
        return -1
    mat_cf = base_mat.copy()
    mat_cf[0, 1 : n + 1] = np.asarray(imm_row, dtype=np.float64)
    order, _ = solve_open_tsp(mat_cf)
    return int(order[0]) - 1


def run_step3b_capability_probe(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    out_dir: str | Path = DEFAULT_STEP3B_OUT_ROOT,
    device: str = "cuda",
) -> dict[str, Any]:
    """核验冻结清单后运行 Step 3B 小预算能力迁移与选边翻转诊断探针。"""
    manifest, verified_sha = verify_step3b_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    t_start = time.perf_counter()
    dev = str(resolve_device(device))
    runtime_fp = collect_runtime_env_fingerprint(dev)
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pcfg = manifest["probe_config"]
    sh_cfg = pcfg["shield_config"]

    base_agent, encoder, _ = load_checkpoint(manifest["checkpoints"]["td3_ckpt"], dev)
    clear_model_cache()
    dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        manifest["checkpoints"]["cfm_ckpt"],
        device=dev,
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        keep_online_state=False,
        enable_nearfield_stress=False,
    )
    dec_cfg["record_regret"] = True  # 同时产出 mat_opt（零风险理想矩阵），不改变 mat_risk 与 RNG

    host_step_calls = 0
    host_substeps = 0
    fork_off_step_calls = 0
    fork_on_step_calls = 0
    fork_off_substeps = 0
    fork_on_substeps = 0
    fork_off_init_partial_substeps = 0
    fork_on_init_partial_substeps = 0
    snapshot_records: list[dict[str, Any]] = []

    for sname in PROBE_SUITES:
        suite_obj = json.loads(Path(manifest["suites"][sname]["path"]).read_text(encoding="utf-8"))
        print(f"\n[Step3B Probe] Running suite {sname} ({len(suite_obj['cases'])} cases) ...", flush=True)
        for case in suite_obj["cases"]:
            case_id = str(case["case_id"])
            seed = int(case["seed"])
            category = str(case.get("category", sname))

            overrides = case.get("env_overrides") or {}
            env_cfg = {
                "task": suite_obj["task"],
                "env": {**copy.deepcopy(suite_obj["env"]), **copy.deepcopy(overrides)},
            }
            inner_sel = CoEvoDreamSelector(copy.deepcopy(dec_cfg))
            captured_in_ep: list[dict[str, Any]] = []
            stop_host_flag = {"done": False}
            env_holder: dict[str, Any] = {"env": None}

            class _ProbeHookSelector:
                def __init__(self) -> None:
                    self.config = inner_sel.config
                    self.strategy = inner_sel.strategy

                def reset(self) -> None:
                    if hasattr(inner_sel, "reset"):
                        inner_sel.reset()

                def __call__(self, context: dict[str, Any]) -> int:
                    nonlocal fork_off_step_calls, fork_on_step_calls
                    nonlocal fork_off_substeps, fork_on_substeps
                    nonlocal fork_off_init_partial_substeps, fork_on_init_partial_substeps
                    env_ref = env_holder["env"]
                    remaining = np.flatnonzero(np.asarray(context["visited"]) == 0)
                    visited_cnt = int(np.sum(np.asarray(context["visited"]) != 0))
                    is_step0 = int(context.get("step_count", 0)) == 0 and len(captured_in_ep) == 0
                    is_mid = (
                        len(captured_in_ep) == 1
                        and visited_cnt >= int(pcfg["mid_snapshot_visited_target"])
                        and len(remaining) >= int(pcfg["min_remaining_for_snapshot"])
                    )
                    should_probe = (
                        env_ref is not None
                        and len(captured_in_ep) < int(pcfg["max_snapshots_per_episode"])
                        and len(remaining) >= int(pcfg["min_remaining_for_snapshot"])
                        and (is_step0 or is_mid)
                    )
                    snap_kind = "step0" if is_step0 else "mid_mission"

                    if not should_probe:
                        return int(inner_sel(context))

                    # 先保存 _rng_gen 获取与生产逐位一致的矩阵与预测，再恢复 _rng_gen 并执行真实生产 inner_sel(context)
                    rng_state = inner_sel._rng_gen.get_state()
                    infeas_before = int(inner_sel._infeasible_candidates)
                    fb_before = int(inner_sel._fallback_count)
                    sysid = dict(DEFAULT_SYSID_STATE)
                    cur_dmg = float(context.get("damage", 0.0))
                    mat_risk, mat_opt, _, imm_pred, imm_pairs = inner_sel._build_matrices(context, remaining, sysid)
                    inner_sel._infeasible_candidates = infeas_before
                    inner_sel._fallback_count = fb_before
                    inner_sel._rng_gen.set_state(rng_state)

                    # 锁定生产真实选点（含生产 solve_open_tsp 的精确并列打破）
                    chosen_prod_wp = int(inner_sel(context))
                    orig_matches_idx = np.flatnonzero(remaining == chosen_prod_wp)
                    if len(orig_matches_idx) != 1:
                        raise RuntimeError(f"生产选点 {chosen_prod_wp} 不在剩余途径点集合 {remaining.tolist()} 中")
                    k_orig = int(orig_matches_idx[0])

                    decomp = decompose_immediate_edge_scores(inner_sel, imm_pred, cur_dmg, context, imm_pairs)
                    n_rem = len(remaining)
                    # 运行时以严格 rtol=0.0, atol=1e-6（零相对宽容）核对与 selector._score_edges 的绝对误差
                    max_abs_err = float(np.max(np.abs(decomp["total_cost"] - mat_risk[0, 1 : n_rem + 1])))
                    if not np.allclose(decomp["total_cost"], mat_risk[0, 1 : n_rem + 1], rtol=0.0, atol=1e-6):
                        raise RuntimeError(f"Step 3B 评分拆解与 selector._score_edges 存在漂移：max_abs_err={max_abs_err}")

                    # 计算每个首跳对应的精确续程代价 V_rem_risk、V_rem_eff 与同量纲纯几何 V_rem_geom
                    mat_geom = _build_pure_geom_future_matrix(context, remaining)
                    v_rem_risk = np.zeros(n_rem, dtype=np.float64)
                    v_rem_eff = np.zeros(n_rem, dtype=np.float64)
                    v_rem_geom = np.zeros(n_rem, dtype=np.float64)
                    for k_i in range(n_rem):
                        _, vr = inner_sel._solve_continuation_from_node(mat_risk, k_i + 1)
                        _, ve = inner_sel._solve_continuation_from_node(mat_opt, k_i + 1)
                        _, vg = inner_sel._solve_continuation_from_node(mat_geom, k_i + 1)
                        v_rem_risk[k_i] = float(vr)
                        v_rem_eff[k_i] = float(ve)
                        v_rem_geom[k_i] = float(vg)

                    imm_no_infeas = decomp["eff_cost"] + decomp["cfm_risk_term"] + decomp["geom_soft_term"]
                    imm_no_cfm_risk = decomp["eff_cost"] + decomp["geom_soft_term"]
                    imm_no_geom_soft = decomp["eff_cost"] + decomp["cfm_risk_term"] + decomp["infeasible_term"]
                    imm_eff_only = decomp["eff_cost"]
                    imm_no_blk_eff = decomp["eff_cost_no_blockage"]

                    tour_orig = decomp["total_cost"] + v_rem_risk
                    tour_no_infeas = imm_no_infeas + v_rem_risk
                    tour_no_cfm_risk = imm_no_cfm_risk + v_rem_risk
                    tour_no_geom_soft = imm_no_geom_soft + v_rem_risk
                    tour_eff_only = imm_eff_only + v_rem_eff
                    tour_no_blockage_eff = imm_no_blk_eff + v_rem_eff

                    # 所有反事实规则均走同一生产 solve_open_tsp（保证与生产完全一致的并列打破）
                    k_orig_check = _solve_first_hop_with_prod_tie(mat_risk, mat_risk[0, 1 : n_rem + 1])
                    if k_orig_check != k_orig:
                        raise RuntimeError(f"生产选点复现失配：solve_open_tsp={k_orig_check} vs actual={k_orig}")
                    k_no_infeas = _solve_first_hop_with_prod_tie(mat_risk, imm_no_infeas)
                    k_no_cfm_risk = _solve_first_hop_with_prod_tie(mat_risk, imm_no_cfm_risk)
                    k_no_geom_soft = _solve_first_hop_with_prod_tie(mat_risk, imm_no_geom_soft)
                    k_eff_only = _solve_first_hop_with_prod_tie(mat_opt, imm_eff_only)
                    k_no_blk_eff = _solve_first_hop_with_prod_tie(mat_opt, imm_no_blk_eff)

                    shortlist_ks = _select_shortlist_indices(
                        remaining,
                        decomp,
                        imm_pred,
                        (k_orig, k_no_infeas, k_no_cfm_risk, k_no_geom_soft, k_eff_only, k_no_blk_eff),
                        int(pcfg["shortlist_min_candidates"]),
                    )

                    norm_stats = inner_sel.model_meta.get("norm_stats", {})
                    pl_mean = float(norm_stats.get("cost_mean", [80, 30, 0, 0, 0])[0])
                    pl_std = float(norm_stats.get("cost_std", [40, 20, 1, 1, 1])[0])
                    pt_mean = float(norm_stats.get("cost_mean", [80, 30, 0, 0, 0])[1])
                    pt_std = float(norm_stats.get("cost_std", [40, 20, 1, 1, 1])[1])

                    cand_rows = []
                    for k_i in shortlist_ks:
                        wp_idx = int(remaining[k_i])
                        res_off = _run_forked_single_leg(
                            env_ref,
                            wp_idx,
                            base_agent,
                            encoder,
                            enable_shield=False,
                            shield_cfg=sh_cfg,
                            max_leg_steps=int(pcfg["max_leg_steps"]),
                        )
                        res_on = _run_forked_single_leg(
                            env_ref,
                            wp_idx,
                            base_agent,
                            encoder,
                            enable_shield=True,
                            shield_cfg=sh_cfg,
                            max_leg_steps=int(pcfg["max_leg_steps"]),
                        )
                        fork_off_step_calls += int(res_off["env_steps"])
                        fork_on_step_calls += int(res_on["env_steps"])
                        fork_off_substeps += int(res_off["actual_substeps"])
                        fork_on_substeps += int(res_on["actual_substeps"])
                        fork_off_init_partial_substeps += int(res_off["init_partial_substeps"])
                        fork_on_init_partial_substeps += int(res_on["init_partial_substeps"])

                        pred_pl = max(0.0, float(imm_pred["cost_mean"][k_i, 0]) * pl_std + pl_mean)
                        pred_pt = max(0.0, float(imm_pred["cost_mean"][k_i, 1]) * pt_std + pt_mean)
                        cand_rows.append(
                            {
                                "local_k": int(k_i),
                                "waypoint_idx": wp_idx,
                                "euclid_dist_m": float(decomp["euclid_dist"][k_i]),
                                "pred_p_coll_mean": float(imm_pred["p_coll_mean"][k_i]),
                                "pred_p_coll_ucb": float(imm_pred["p_coll_ucb"][k_i]),
                                "pred_dmg_mean": float(imm_pred["dmg_mean"][k_i]),
                                "pred_dmg_ucb": float(imm_pred["dmg_ucb"][k_i]),
                                "pred_p_fail_mean": float(imm_pred["p_fail_mean"][k_i]),
                                "pred_pl_m": float(pred_pl),
                                "pred_pt_s": float(pred_pt),
                                "score_decomp": {
                                    "geom_eff_pure": float(decomp["geom_eff_pure"][k_i]),
                                    "geom_blockage_delta": float(decomp["geom_blockage_delta"][k_i]),
                                    "geom_eff": float(decomp["geom_eff"][k_i]),
                                    "neural_eff": float(decomp["neural_eff"][k_i]),
                                    "eff_cost": float(decomp["eff_cost"][k_i]),
                                    "eff_cost_no_blockage": float(decomp["eff_cost_no_blockage"][k_i]),
                                    "cfm_risk_term": float(decomp["cfm_risk_term"][k_i]),
                                    "geom_soft_term": float(decomp["geom_soft_term"][k_i]),
                                    "infeasible_term": float(decomp["infeasible_term"][k_i]),
                                    "feasible": bool(decomp["feasible"][k_i]),
                                    "total_edge_cost": float(decomp["total_cost"][k_i]),
                                    "v_rem_risk": float(v_rem_risk[k_i]),
                                    "v_rem_eff": float(v_rem_eff[k_i]),
                                    "v_rem_geom": float(v_rem_geom[k_i]),
                                    "tour_orig": float(tour_orig[k_i]),
                                    "tour_no_infeas": float(tour_no_infeas[k_i]),
                                    "tour_no_cfm_risk": float(tour_no_cfm_risk[k_i]),
                                    "tour_no_geom_soft": float(tour_no_geom_soft[k_i]),
                                    "tour_eff_only": float(tour_eff_only[k_i]),
                                    "tour_no_blockage_eff": float(tour_no_blockage_eff[k_i]),
                                },
                                "truth_off": res_off,
                                "truth_on": res_on,
                            }
                        )

                    snap_rec = {
                        "episode_key": f"{sname}::{case_id}::{seed}",
                        "suite": sname,
                        "case_id": case_id,
                        "seed": seed,
                        "category": category,
                        "snapshot_kind": snap_kind,
                        "elapsed_time": float(env_ref.elapsed_time),
                        "step_count": int(context.get("step_count", 0)),
                        "init_damage": cur_dmg,
                        "init_next_control_substep": env_ref._next_control_substep,
                        "num_remaining": int(n_rem),
                        "decomp_max_abs_err": max_abs_err,
                        "selector_actual_chosen_wp": chosen_prod_wp,
                        "chosen_orig_wp": chosen_prod_wp,
                        "chosen_no_infeas_wp": int(remaining[k_no_infeas]),
                        "chosen_no_cfm_risk_wp": int(remaining[k_no_cfm_risk]),
                        "chosen_no_geom_soft_wp": int(remaining[k_no_geom_soft]),
                        "chosen_eff_only_wp": int(remaining[k_eff_only]),
                        "chosen_no_blockage_eff_wp": int(remaining[k_no_blk_eff]),
                        "candidates": cand_rows,
                    }
                    captured_in_ep.append(snap_rec)
                    if len(captured_in_ep) >= int(pcfg["max_snapshots_per_episode"]):
                        stop_host_flag["done"] = True
                    return chosen_prod_wp

                def summary(self) -> dict[str, Any]:
                    return inner_sel.summary()

            env = build_env(env_cfg, suite_obj["task"], scene=case["scene"])
            env.target_selector = _ProbeHookSelector()
            env_holder["env"] = env
            try:
                host_agent: Any = ShieldedControlAgent(
                    base_agent,
                    base_agent,
                    encoder,
                    mode=str(sh_cfg.get("shield_mode", "rollout")),
                    horizon_steps=int(sh_cfg.get("shield_horizon", 4)),
                    escape_hold_steps=int(sh_cfg.get("shield_escape_hold", 1)),
                    trigger_clear_m=float(sh_cfg.get("shield_trigger_clear", 7.5)),
                    trigger_proj_s=float(sh_cfg.get("shield_trigger_proj_s", 2.0)),
                    d_safe=float(sh_cfg.get("shield_d_safe", 1.2)),
                    radius_inflate=float(sh_cfg.get("shield_radius_inflate", 1.25)),
                    timeout_ms=float(sh_cfg.get("shield_timeout_ms", 8.0)),
                )
                host_agent.prepare_episode(keep_state=False)
                obs, _ = env.reset(seed=seed)
                host_agent.on_episode_start(obs, keep_state=False)
                terminated = truncated = False
                while (not terminated) and (not truncated) and (not stop_host_flag["done"]):
                    prev_obs = obs
                    state = encoder(prev_obs)
                    action = np.asarray(host_agent.act(state, deterministic=True, obs=prev_obs), dtype=np.float32)
                    obs, _, terminated, truncated, info = env.step(action)
                    host_agent.on_step_end(prev_obs, action, obs, info)
                    host_step_calls += 1
                dt_sub = float(getattr(env.robot, "dt", 0.05))
                host_substeps += max(0, int(round(float(env.elapsed_time) / max(dt_sub, 1e-6))))
            finally:
                env.close()
            snapshot_records.extend(captured_in_ep)

    total_substeps = int(host_substeps + fork_off_substeps + fork_on_substeps)
    summary = _analyze_probe_snapshots(snapshot_records, pcfg)
    report = {
        "manifest_path": str(project_path(manifest_path).resolve()),
        "manifest_sha256": verified_sha,
        "runtime_env_fingerprint": runtime_fp,
        "budget_ledger": {
            "num_episodes": int(manifest["total_episodes"]),
            "num_snapshots": len(snapshot_records),
            "num_shortlisted_legs": int(sum(len(s["candidates"]) for s in snapshot_records)),
            "host_step_calls": int(host_step_calls),
            "fork_off_step_calls": int(fork_off_step_calls),
            "fork_on_step_calls": int(fork_on_step_calls),
            "total_step_calls": int(host_step_calls + fork_off_step_calls + fork_on_step_calls),
            "host_physics_substeps": int(host_substeps),
            "fork_off_physics_substeps": int(fork_off_substeps),
            "fork_on_physics_substeps": int(fork_on_substeps),
            "fork_off_init_partial_substeps": int(fork_off_init_partial_substeps),
            "fork_on_init_partial_substeps": int(fork_on_init_partial_substeps),
            "total_physics_substeps": total_substeps,
            "equivalent_control_steps": float(total_substeps / 10.0),
            "wall_seconds": float(time.perf_counter() - t_start),
        },
        "summary": summary,
        "snapshots": snapshot_records,
    }
    write_json(out_root / "step3b_capability_probe_report.json", report)
    return report


def _true_norm_eff(leg_res: dict[str, Any]) -> float:
    return 0.55 * (float(leg_res["leg_pl_m"]) / 60.0) + 0.45 * (float(leg_res["leg_pt_s"]) / 25.0)


def _analyze_probe_snapshots(
    snapshots: list[dict[str, Any]],
    pcfg: dict[str, Any],
) -> dict[str, Any]:
    """按成对盾后迁移判据汇总 p_coll_mean 校准偏移、三桶不可行归因、净安全/效率翻转及宿主回合聚类诊断。"""
    pl_margin = float(pcfg["shorter_flip_pl_margin_m"])
    tour_margin = float(pcfg["shorter_flip_tour_margin"])

    all_cands = [c for s in snapshots for c in s["candidates"]]
    n_legs = len(all_cands)
    if n_legs == 0:
        return {"n_snapshots": 0, "n_legs": 0}

    p_mean = np.array([c["pred_p_coll_mean"] for c in all_cands], dtype=np.float64)
    p_ucb = np.array([c["pred_p_coll_ucb"] for c in all_cands], dtype=np.float64)
    safe_off_arr = np.array([1.0 if c["truth_off"]["safe_reached"] else 0.0 for c in all_cands], dtype=np.float64)
    safe_on_arr = np.array([1.0 if c["truth_on"]["safe_reached"] else 0.0 for c in all_cands], dtype=np.float64)
    coll_off = np.array([1.0 if c["truth_off"]["collision"] else 0.0 for c in all_cands], dtype=np.float64)
    coll_on = np.array([1.0 if c["truth_on"]["collision"] else 0.0 for c in all_cands], dtype=np.float64)
    infeas_mask = np.array([not bool(c["score_decomp"]["feasible"]) for c in all_cands], dtype=bool)
    n_infeas = int(np.sum(infeas_mask))

    rescued_legs = int(np.sum((safe_off_arr == 0.0) & (safe_on_arr == 1.0)))
    regressed_legs = int(np.sum((safe_off_arr == 1.0) & (safe_on_arr == 0.0)))
    incidental_off_rate = float(np.mean([1.0 if c["truth_off"].get("incidental_visits") else 0.0 for c in all_cands]))
    incidental_on_rate = float(np.mean([1.0 if c["truth_on"].get("incidental_visits") else 0.0 for c in all_cands]))

    # 不可行标定航段严格三桶拆分（避免把无盾本就安全的航段混计为盾后过悲观）
    infeas_already_safe_both = int(np.sum(infeas_mask & (safe_off_arr == 1.0) & (safe_on_arr == 1.0)))
    infeas_shield_rescued = int(np.sum(infeas_mask & (safe_off_arr == 0.0) & (safe_on_arr == 1.0)))
    infeas_still_unsafe_on = int(np.sum(infeas_mask & (safe_on_arr == 0.0)))

    # 预测路径长误差（仅在到达航段上统计）
    pl_err_off = [float(c["pred_pl_m"]) - float(c["truth_off"]["leg_pl_m"]) for c in all_cands if c["truth_off"]["reached"]]
    pl_err_on = [float(c["pred_pl_m"]) - float(c["truth_on"]["leg_pl_m"]) for c in all_cands if c["truth_on"]["reached"]]

    auroc_off_raw = _binary_auroc(coll_off, p_mean)
    auroc_on_raw = _binary_auroc(coll_on, p_mean)
    true_coll_off = float(np.mean(coll_off))
    true_coll_on = float(np.mean(coll_on))
    mean_p_mean = float(np.mean(p_mean))
    calibration = {
        "n_legs": n_legs,
        "mean_pred_p_coll_mean": mean_p_mean,
        "mean_pred_p_coll_ucb_cost_only": float(np.mean(p_ucb)),
        "true_coll_rate_off": true_coll_off,
        "true_coll_rate_on": true_coll_on,
        "paired_coll_drop_off_to_on": float(true_coll_off - true_coll_on),
        "pmean_calib_bias_off": float(mean_p_mean - true_coll_off),
        "pmean_calib_bias_on": float(mean_p_mean - true_coll_on),
        "true_safe_reached_rate_off": float(np.mean(safe_off_arr)),
        "true_safe_reached_rate_on": float(np.mean(safe_on_arr)),
        "brier_pmean_vs_coll_off": float(np.mean((p_mean - coll_off) ** 2)),
        "brier_pmean_vs_coll_on": float(np.mean((p_mean - coll_on) ** 2)),
        "ece10_pmean_vs_coll_off": _compute_ece(p_mean, coll_off),
        "ece10_pmean_vs_coll_on": _compute_ece(p_mean, coll_on),
        "auroc_pmean_vs_coll_off": None if auroc_off_raw is None else float(auroc_off_raw),
        "auroc_pmean_vs_coll_on": None if auroc_on_raw is None else float(auroc_on_raw),
        "infeasible_flagged_n": n_infeas,
        "infeasible_flagged_rate": float(n_infeas / n_legs),
        "infeasible_breakdown": {
            "already_safe_off_and_on": infeas_already_safe_both,
            "shield_rescued_infeasible": infeas_shield_rescued,
            "still_unsafe_on": infeas_still_unsafe_on,
            "shield_rescued_share_of_infeasible": float(infeas_shield_rescued / n_infeas) if n_infeas > 0 else None,
        },
        "shield_rescued_legs": rescued_legs,
        "shield_regressed_legs": regressed_legs,
        "incidental_visit_rate_off": incidental_off_rate,
        "incidental_visit_rate_on": incidental_on_rate,
        "pred_pl_mae_off_m": float(np.mean(np.abs(pl_err_off))) if pl_err_off else None,
        "pred_pl_bias_off_m": float(np.mean(pl_err_off)) if pl_err_off else None,
        "pred_pl_mae_on_m": float(np.mean(np.abs(pl_err_on))) if pl_err_on else None,
        "pred_pl_bias_on_m": float(np.mean(pl_err_on)) if pl_err_on else None,
    }

    # 快照级与宿主回合级分析：orig 严格取生产 selector_actual_chosen_wp，每条消融规则按其冻结全集选点字段核对
    n_snap = len(snapshots)
    ep_keys_all = sorted({str(s.get("episode_key", f"{s.get('suite')}::{s.get('case_id')}::{s.get('seed')}")) for s in snapshots})
    n_episodes = len(ep_keys_all)
    leg_shorter_flips = 0
    tour_eff_shorter_flips = 0
    tour_geom_shorter_flips = 0
    tour_risk_shorter_flips = 0

    rule_field_map = {
        "orig": "selector_actual_chosen_wp",
        "no_infeas": "chosen_no_infeas_wp",
        "no_cfm_risk": "chosen_no_cfm_risk_wp",
        "no_geom_soft": "chosen_no_geom_soft_wp",
        "eff_only": "chosen_eff_only_wp",
        "no_blockage_eff": "chosen_no_blockage_eff_wp",
    }
    all_rule_names = (*rule_field_map.keys(), "oracle_off_tour_geom", "oracle_on_tour_geom")
    policy_stats: dict[str, dict[str, Any]] = {
        key: {
            "safe_off": [],
            "safe_on": [],
            "changed_vs_orig": 0,
            "rescued_on_vs_orig": 0,
            "harmed_on_vs_orig": 0,
            "shorter_both_safe_on": 0,
            "shield_induced_shorter_safe_on": 0,
            "both_safe_on_pl_diffs": [],
            "both_safe_on_tour_geom_diffs": [],
            "ep_improved_safe_on": set(),
            "ep_shield_induced_improved": set(),
            "ep_harmed_on": set(),
            "ep_both_safe_pl_diffs": {},
            "pl_safe_off": [],
            "pl_safe_on": [],
        }
        for key in all_rule_names
    }

    def _oracle_tour_cost(c: dict[str, Any], side: str, vrem_key: str) -> float:
        res = c[f"truth_{side}"]
        pen = 0.0 if res["safe_reached"] else 25.0
        return _true_norm_eff(res) + pen + float(c["score_decomp"][vrem_key])

    for snap in snapshots:
        cands = snap["candidates"]
        if len(cands) < 2:
            continue
        by_wp = {int(c["waypoint_idx"]): c for c in cands}
        ep_key = str(snap.get("episode_key", f"{snap.get('suite')}::{snap.get('case_id')}::{snap.get('seed')}"))

        # 1) 航段级最短安全边翻转（OFF vs ON）
        safe_off = [c for c in cands if c["truth_off"]["safe_reached"]]
        safe_on = [c for c in cands if c["truth_on"]["safe_reached"]]
        if safe_on:
            best_leg_on = min(safe_on, key=lambda c: float(c["truth_on"]["leg_pl_m"]))
            if not safe_off:
                leg_shorter_flips += 1
            else:
                best_leg_off = min(safe_off, key=lambda c: float(c["truth_off"]["leg_pl_m"]))
                if (
                    best_leg_on["waypoint_idx"] != best_leg_off["waypoint_idx"]
                    and float(best_leg_on["truth_on"]["leg_pl_m"]) <= float(best_leg_off["truth_off"]["leg_pl_m"]) - pl_margin
                ):
                    leg_shorter_flips += 1

        # 2) 续程代理整航程翻转（标注为续程代理，非整航次真值）
        best_te_off = min(cands, key=lambda c: _oracle_tour_cost(c, "off", "v_rem_eff"))
        best_te_on = min(cands, key=lambda c: _oracle_tour_cost(c, "on", "v_rem_eff"))
        if (
            best_te_on["truth_on"]["safe_reached"]
            and best_te_on["waypoint_idx"] != best_te_off["waypoint_idx"]
            and (
                (not best_te_off["truth_off"]["safe_reached"])
                or (_oracle_tour_cost(best_te_on, "on", "v_rem_eff") <= _oracle_tour_cost(best_te_off, "off", "v_rem_eff") - tour_margin)
            )
        ):
            tour_eff_shorter_flips += 1

        best_tg_off = min(cands, key=lambda c: _oracle_tour_cost(c, "off", "v_rem_geom"))
        best_tg_on = min(cands, key=lambda c: _oracle_tour_cost(c, "on", "v_rem_geom"))
        if (
            best_tg_on["truth_on"]["safe_reached"]
            and best_tg_on["waypoint_idx"] != best_tg_off["waypoint_idx"]
            and (
                (not best_tg_off["truth_off"]["safe_reached"])
                or (_oracle_tour_cost(best_tg_on, "on", "v_rem_geom") <= _oracle_tour_cost(best_tg_off, "off", "v_rem_geom") - tour_margin)
            )
        ):
            tour_geom_shorter_flips += 1

        best_tr_off = min(cands, key=lambda c: _oracle_tour_cost(c, "off", "v_rem_risk"))
        best_tr_on = min(cands, key=lambda c: _oracle_tour_cost(c, "on", "v_rem_risk"))
        if (
            best_tr_on["truth_on"]["safe_reached"]
            and best_tr_on["waypoint_idx"] != best_tr_off["waypoint_idx"]
            and (
                (not best_tr_off["truth_off"]["safe_reached"])
                or (_oracle_tour_cost(best_tr_on, "on", "v_rem_risk") <= _oracle_tour_cost(best_tr_off, "off", "v_rem_risk") - tour_margin)
            )
        ):
            tour_risk_shorter_flips += 1

        # 3) 严格按冻结生产选点与冻结反事实全集选点查表（绝不重算 argmin 覆盖生产并列规则）
        chosen_by_rule: dict[str, dict[str, Any]] = {}
        for rname, field in rule_field_map.items():
            if field in snap and int(snap[field]) in by_wp:
                chosen_by_rule[rname] = by_wp[int(snap[field])]
            else:
                raise KeyError(f"快照缺少规则 {rname} 对应的冻结选点字段 {field} 或其未入 shortlisted 候选")
        chosen_by_rule["oracle_off_tour_geom"] = best_tg_off
        chosen_by_rule["oracle_on_tour_geom"] = best_tg_on

        c_orig = chosen_by_rule["orig"]
        orig_safe_on = bool(c_orig["truth_on"]["safe_reached"])
        orig_tg_on = _oracle_tour_cost(c_orig, "on", "v_rem_geom")

        for rname, c_sel in chosen_by_rule.items():
            ps = policy_stats[rname]
            sel_safe_off = bool(c_sel["truth_off"]["safe_reached"])
            sel_safe_on = bool(c_sel["truth_on"]["safe_reached"])
            ps["safe_off"].append(1.0 if sel_safe_off else 0.0)
            ps["safe_on"].append(1.0 if sel_safe_on else 0.0)
            if sel_safe_off:
                ps["pl_safe_off"].append(float(c_sel["truth_off"]["leg_pl_m"]))
            if sel_safe_on:
                ps["pl_safe_on"].append(float(c_sel["truth_on"]["leg_pl_m"]))

            if c_sel["waypoint_idx"] != c_orig["waypoint_idx"]:
                ps["changed_vs_orig"] += 1
            if sel_safe_on and (not orig_safe_on):
                ps["rescued_on_vs_orig"] += 1
            if orig_safe_on and (not sel_safe_on):
                ps["harmed_on_vs_orig"] += 1
                ps["ep_harmed_on"].add(ep_key)

            # 仅限双方均于 ON 下实际安全到达的快照比较效率（避免未安全完成样本污染长度差）
            if sel_safe_on and orig_safe_on:
                d_pl = float(c_sel["truth_on"]["leg_pl_m"]) - float(c_orig["truth_on"]["leg_pl_m"])
                d_tg = _oracle_tour_cost(c_sel, "on", "v_rem_geom") - orig_tg_on
                ps["both_safe_on_pl_diffs"].append(d_pl)
                ps["both_safe_on_tour_geom_diffs"].append(d_tg)
                ps["ep_both_safe_pl_diffs"].setdefault(ep_key, []).append(d_pl)
                is_shorter = (
                    c_sel["waypoint_idx"] != c_orig["waypoint_idx"]
                    and ((d_tg <= -tour_margin) or (d_pl <= -pl_margin and d_tg <= 0.0))
                )
                if is_shorter:
                    ps["shorter_both_safe_on"] += 1
                    ps["ep_improved_safe_on"].add(ep_key)
                    # 严格归因为“盾后新解锁的更短安全翻转”：备选在 OFF 下不安全，但在 ON 下安全且更短
                    if not sel_safe_off:
                        ps["shield_induced_shorter_safe_on"] += 1
                        ps["ep_shield_induced_improved"].add(ep_key)

    policy_summary = {}
    for rname, ps in policy_stats.items():
        dpl = ps["both_safe_on_pl_diffs"]
        dtg = ps["both_safe_on_tour_geom_diffs"]
        ep_pl_means = [float(np.mean(v)) for v in ps["ep_both_safe_pl_diffs"].values() if v]
        net_safe = int(ps["rescued_on_vs_orig"] - ps["harmed_on_vs_orig"])
        policy_summary[rname] = {
            "n_snapshots": len(ps["safe_on"]),
            "changed_vs_orig_snapshots": int(ps["changed_vs_orig"]),
            "safe_reached_rate_off": float(np.mean(ps["safe_off"])) if ps["safe_off"] else 0.0,
            "safe_reached_rate_on": float(np.mean(ps["safe_on"])) if ps["safe_on"] else 0.0,
            "rescued_on_vs_orig": int(ps["rescued_on_vs_orig"]),
            "harmed_on_vs_orig": int(ps["harmed_on_vs_orig"]),
            "net_safe_on_vs_orig": net_safe,
            "shorter_both_safe_on_snapshots": int(ps["shorter_both_safe_on"]),
            "shield_induced_shorter_safe_on_snapshots": int(ps["shield_induced_shorter_safe_on"]),
            "episodes_improved_safe_on": len(ps["ep_improved_safe_on"]),
            "episodes_improved_safe_on_rate": float(len(ps["ep_improved_safe_on"]) / max(1, n_episodes)),
            "episodes_shield_induced_improved": len(ps["ep_shield_induced_improved"]),
            "episodes_shield_induced_improved_rate": float(len(ps["ep_shield_induced_improved"]) / max(1, n_episodes)),
            "episodes_harmed_on": len(ps["ep_harmed_on"]),
            "both_safe_on_n": len(dpl),
            "both_safe_on_mean_delta_pl_m": float(np.mean(dpl)) if dpl else None,
            "both_safe_on_mean_delta_tour_geom": float(np.mean(dtg)) if dtg else None,
            "episode_cluster_delta_pl_boot95_descriptive": (
                list(paired_bootstrap_ci(ep_pl_means, n_boot=2000, seed=20260310) or [0.0, 0.0]) if ep_pl_means else None
            ),
            "mean_safe_leg_pl_off_m": float(np.mean(ps["pl_safe_off"])) if ps["pl_safe_off"] else None,
            "mean_safe_leg_pl_on_m": float(np.mean(ps["pl_safe_on"])) if ps["pl_safe_on"] else None,
        }

    # 按冻结成对能力迁移与宿主回合聚类盾后新增改善率判据给出明确 Go / No-Go 诊断建议
    # 注：paired_coll_drop_off_to_on 与同一 p_mean 下均值偏差变化代数等价，仅表述为能力迁移；
    #     是否确实过悲观另以 calibration["pmean_calib_bias_on"] 及边级校准指标判断；Go 仍只进入轻量开发对照。
    has_paired_shift = (rescued_legs > regressed_legs) and ((true_coll_off - true_coll_on) >= 0.05)
    qualifying_risk_rules = [
        r
        for r in ("no_infeas", "no_cfm_risk")
        if policy_summary[r]["net_safe_on_vs_orig"] >= 0
        and policy_summary[r]["episodes_shield_induced_improved_rate"] >= 0.10
    ]
    go_decision = (
        "go_lightweight_recalib_or_weight_ablation"
        if (has_paired_shift and len(qualifying_risk_rules) > 0)
        else "no_go_defer_retraining"
    )

    by_suite: dict[str, Any] = {}
    for sname in PROBE_SUITES:
        sc = [c for s in snapshots if s["suite"] == sname for c in s["candidates"]]
        if not sc:
            continue
        sp_m = np.array([c["pred_p_coll_mean"] for c in sc], dtype=np.float64)
        sc_off = np.array([1.0 if c["truth_off"]["collision"] else 0.0 for c in sc], dtype=np.float64)
        sc_on = np.array([1.0 if c["truth_on"]["collision"] else 0.0 for c in sc], dtype=np.float64)
        so_off = np.array([1.0 if c["truth_off"]["safe_reached"] else 0.0 for c in sc], dtype=np.float64)
        so_on = np.array([1.0 if c["truth_on"]["safe_reached"] else 0.0 for c in sc], dtype=np.float64)
        by_suite[sname] = {
            "n_legs": len(sc),
            "mean_pred_p_coll_mean": float(np.mean(sp_m)),
            "true_coll_rate_off": float(np.mean(sc_off)),
            "true_coll_rate_on": float(np.mean(sc_on)),
            "shield_rescued_legs": int(np.sum((so_off == 0.0) & (so_on == 1.0))),
            "shield_regressed_legs": int(np.sum((so_off == 1.0) & (so_on == 0.0))),
        }

    return {
        "n_episodes": n_episodes,
        "n_snapshots": n_snap,
        "proxy_caveat": "首跳真值 + 静态 V_rem 为续程代理（非整航次真值，附带访问 incidental_visits 可改变续程）。",
        "attribution_notes": copy.deepcopy(STEP3B_PROBE_PROTOCOL["attribution_notes"]),
        "calibration": calibration,
        "flips": {
            "leg_level_shorter_safe_flips": leg_shorter_flips,
            "leg_level_shorter_safe_flip_rate": float(leg_shorter_flips / max(1, n_snap)),
            "tour_eff_proxy_shorter_safe_flips": tour_eff_shorter_flips,
            "tour_eff_proxy_shorter_safe_flip_rate": float(tour_eff_shorter_flips / max(1, n_snap)),
            "tour_geom_proxy_shorter_safe_flips": tour_geom_shorter_flips,
            "tour_geom_proxy_shorter_safe_flip_rate": float(tour_geom_shorter_flips / max(1, n_snap)),
            "tour_risk_proxy_shorter_safe_flips": tour_risk_shorter_flips,
            "tour_risk_proxy_shorter_safe_flip_rate": float(tour_risk_shorter_flips / max(1, n_snap)),
        },
        "counterfactual_policies": policy_summary,
        "go_no_go_assessment": {
            "has_paired_shield_shift": bool(has_paired_shift),
            "qualifying_risk_rules": qualifying_risk_rules,
            "decision": go_decision,
        },
        "by_suite": by_suite,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="DPW-CoEvo Step 3B 盾后能力迁移与选边翻转诊断探针（零重训）")
    parser.add_argument("--freeze-manifest", action="store_true", help="生成不相交探针场景并冻结清单与独立 SHA256")
    parser.add_argument("--run-probe", action="store_true", help="核验冻结清单后执行小预算 ON/OFF 配对能力迁移探针")
    parser.add_argument("--expected-manifest-sha256", default="", help="--run-probe 强制要求传入锁定 64 位 SHA256")
    parser.add_argument("--out-dir", default=DEFAULT_STEP3B_OUT_ROOT)
    parser.add_argument("--td3-ckpt", default=DEFAULT_TD3_CKPT)
    parser.add_argument("--cfm-ckpt", default=DEFAULT_CFM_CKPT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    mp = project_path(args.out_dir) / "step3b_probe_manifest.json"
    if args.freeze_manifest:
        mpath, msha = generate_and_freeze_step3b_manifest(
            args.out_dir,
            td3_ckpt=args.td3_ckpt,
            cfm_ckpt=args.cfm_ckpt,
            smoke=args.smoke,
        )
        print(f"[Step3B] 冻结探针清单已生成：{mpath}", flush=True)
        print(f"[Step3B] 独立清单 SHA256：{msha}", flush=True)
        return
    if args.run_probe:
        if not args.expected_manifest_sha256:
            parser.error("--run-probe 必须显式传入 --expected-manifest-sha256 <经审查清单SHA256>")
        rep = run_step3b_capability_probe(
            mp,
            expected_manifest_sha256=args.expected_manifest_sha256,
            out_dir=args.out_dir,
            device=args.device,
        )
        bl = rep["budget_ledger"]
        sm = rep["summary"]
        print(
            f"\n[Step3B Probe DONE] eps={bl['num_episodes']} snaps={bl['num_snapshots']} legs={bl['num_shortlisted_legs']} "
            f"step_calls={bl['total_step_calls']} (host={bl['host_step_calls']}, off={bl['fork_off_step_calls']}, on={bl['fork_on_step_calls']}) "
            f"phys_substeps={bl['total_physics_substeps']} (eq_ctrl_steps={bl['equivalent_control_steps']:.1f}) wall={bl['wall_seconds']:.1f}s",
            flush=True,
        )
        cal = sm["calibration"]
        fl = sm["flips"]
        gng = sm["go_no_go_assessment"]
        print(
            f"  CapabilityShift(p_mean): mean_pred={cal['mean_pred_p_coll_mean']:.3f}, coll_off={cal['true_coll_rate_off']:.3f}, "
            f"coll_on={cal['true_coll_rate_on']:.3f}, shift={cal['paired_coll_drop_off_to_on']:+.3f}, "
            f"bias_on={cal['pmean_calib_bias_on']:+.3f}, "
            f"infeas_3bucket={cal['infeasible_breakdown']}, rescued={cal['shield_rescued_legs']}, regressed={cal['shield_regressed_legs']}",
            flush=True,
        )
        print(
            f"  Flips: leg={fl['leg_level_shorter_safe_flips']}/{sm['n_snapshots']}, "
            f"tour_geom_proxy={fl['tour_geom_proxy_shorter_safe_flips']}/{sm['n_snapshots']}, "
            f"Go/No-Go={gng['decision']} (qualifying={gng['qualifying_risk_rules']})",
            flush=True,
        )
        return
    parser.error("请显式指定 --freeze-manifest 或 --run-probe")


if __name__ == "__main__":
    main()
