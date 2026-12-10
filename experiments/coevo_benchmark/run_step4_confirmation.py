"""DPW-CoEvo Step 4：全新单次盲测独立确认套件（320 IID 混合确认 + 10×8 连续部署轨级支持，14 臂正交矩阵）。

核心科学原则与统计纪律（Antigravity + Codex 联合预注册设计）：
  1. 严格单次解盲、用途隔离随机流与种子零重叠：
     - 场景落盘至独立目录 Results/shared_scenes/dynamic_v2_confirm400k/，产物落盘至
       Results/coevo_experiments/fair_v2/dpw_step4_confirmation/；
     - 8 个用途隔离的确定性 RNG 命名空间（族抽样 400000、IID reset 410000..410319、IID 海况 420000..420319、
       structured 试采布局 410_000_000+、structured 试采海况 420_000_000+、detour 几何试采 430_000_000+、
       continual reset 450000..450907、continual 海况 460000..460907），全部实际消费种子（含所有试采种子）
       经程序强制核验彼此两两不重叠，且与 DYNAMIC_SEED_RANGES、holdout50k、step3b_probe 零重叠；
     - 320 例独立确认航次严格按预注册混合概率（random:structured:scale10:scale12:scale15:ood = 100:30:30:30:30:100）
       以冻结主种子 400000 一次性 IID 独立抽取，族内均匀抽取预定义子类（structured 3 子类、OOD 10 子类），
       严禁依据实现后的族计数重抽；
     - 10 条全新 continual track × 8 连续航次（80 例）严格与 320 IID 分离，仅作独立轨级支持性分析，
       绝不并入逐回合精确 McNemar / Clopper-Pearson 推断（每轨与汇总仅报点估计，不确定性只来自轨级统计）；
     - 封闭盲态暂存与单次解盲闭环：运行中分臂结果仅暂存在受控内部目录 `.blind_staging/`，公开进度与恢复元数据
       不含任何分数；仅在全部 14 臂于同一硬件指纹下核验完成后一次性发布 `published_arms/` 与
       `step4_confirmation_report.json`；最终报告一旦落盘，再次触发运行默认直接拒绝覆盖（可显式只读返回）。
  2. 严格家族拆分与有限样本 FWER<=0.05（绝不混用跨表区间覆盖）：
     - 主确证家族（仅 Table 1，m=4，320 IID 航次，全局 FWER<=0.05）：
       共享冻结 TD3_latest 下 {CFM_step0, SFF*, NAR4TSP, LKH-3} 各自护盾 ON − OFF CF-SR 配对对照；
       采用精确 Holm-McNemar（alpha_zero=0.025, m=4）+ 同步精确 Clopper-Pearson 联合区间（alpha_ci=0.025/4）
       + 8 态对称判定（实践门槛 +3.0 pp）；仅当 4 项全部确立正向才宣称“在该组四规划器上可移植”，
       并逐臂如实报告 +3.0 pp 实践判定。
     - 预注册支持性家族（Table 2，m=3，320 IID 航次，表内独立口径）：
       各自原生微调 best.pt TD3 下 {SFF*, NAR4TSP, LKH-3} 各自护盾 ON − OFF 对照；
       仅按表内家族（m=3, alpha_zero=0.025, alpha_ci=0.025/3）解读，不宣称与 Table 1 跨表联合区间覆盖；
       同时记录来自 Table 1 四项全正的方向性门控状态以供参考。
     - 预注册次要估计（320 IID 航次，非确证，绝不将未显著写成等效）：
       Table 1 同盾规划器对比（另附 OFF 参考）与 Table 2 跨系统对比（显式标注控制器与开/闭环节奏差异）。
     - 连续部署轨级支持性分析（10 条独立轨 × 8 航次）：
       以 track 为独立样本单位（n=10），报告轨级均值、正/平/负计数、精确轨级符号检验与描述性配对 Bootstrap 95% 区间。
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

from Decision.coevo.selector import clear_model_cache
from Decision.geometry import ReferencePlanner
from Env.domain_evolution import (
    DYNAMIC_OOD_CONDITIONS,
    make_dynamic_ocean_spec,
    make_dynamic_ood_spec,
)
from Env.env import ENV_PHYSICS_VERSION
from evaluator import evaluate_suite, summarize_records
from experiments.coevo_benchmark.eval_coevo import ShieldedControlAgent
from experiments.coevo_benchmark.run_step2b_holdout import (
    FAMILY_ALPHA_CI,
    FAMILY_ALPHA_ZERO,
    FAMILY_FWER_ALPHA,
    _index_episodes_strict,
    classify_paired_verdict,
    clopper_pearson_ci,
    holm_bonferroni_adjust,
    mcnemar_exact,
    paired_diff_exact_cp_ci,
    sha256_file,
    wilson_ci,
)
from experiments.coevo_benchmark.run_step3a_orthogonal import (
    DEFAULT_CFM_STEP0_CKPT,
    DEFAULT_EXT_MODELS_DIR,
    DEFAULT_FT_LKH3_CKPT,
    DEFAULT_FT_NAR4TSP_CKPT,
    DEFAULT_FT_SFF_CKPT,
    DEFAULT_TD3_LATEST_CKPT,
    LEAN_SHIELD_CONFIG,
    PRE_REGISTERED_ARMS_STEP3A,
    STEP3A_CORE_DEPENDENCY_FILES,
    _build_arm_decision_config,
    collect_runtime_env_fingerprint,
    paired_bootstrap_ci,
    summarize_three_axis_timing,
)
from experiments.coevo_benchmark.run_step3b_capability_probe import (
    DEFAULT_STEP3B_OUT_ROOT,
    _collect_holdout50k_excluded_seeds,
)
from experiments.dynamic_benchmark.seed_registry import validate_seed_disjointness
from experiments.dynamic_benchmark.suites import (
    DYNAMIC_SUITE_SCHEMA_VERSION,
    _canonical,
    _clean_suite_env,
    _exact_euclidean_tour_length,
    _max_nominal_turn_score,
    _nearest_tour_length,
    _snapshot_env_case,
    validate_dynamic_suite,
)
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, load_checkpoint, project_path, resolve_device, write_json

DEFAULT_CONFIRM_SCENE_ROOT = "Results/shared_scenes/dynamic_v2_confirm400k"
DEFAULT_STEP4_OUT_ROOT = "Results/coevo_experiments/fair_v2/dpw_step4_confirmation"

# 8 个严格用途隔离的确定性 RNG 命名空间（绝不跨用途或跨试采复用）
CONFIRM_IID_DRAW_SEED = 400000
CONFIRM_IID_RESET_SEED_BASE = 410000
CONFIRM_IID_OCEAN_SEED_BASE = 420000
CONFIRM_CONTINUAL_RESET_SEED_BASE = 450000
CONFIRM_CONTINUAL_OCEAN_SEED_BASE = 460000
CONFIRM_STRUCTURED_LAYOUT_SEED_BASE = 410_000_000
CONFIRM_STRUCTURED_OCEAN_SEED_BASE = 420_000_000
CONFIRM_DETOUR_ATTEMPT_SEED_BASE = 430_000_000

CONFIRM_IID_NUM_EPISODES = 320
CONFIRM_CONTINUAL_NUM_TRACKS = 10
CONFIRM_CONTINUAL_VOYAGES_PER_TRACK = 8

IID_MIXTURE_FAMILIES: tuple[str, ...] = (
    "random_dynamic_8",
    "structured_dynamic_8",
    "scale_dynamic_10",
    "scale_dynamic_12",
    "scale_dynamic_15",
    "ood_dynamic_8",
)
IID_MIXTURE_WEIGHTS: dict[str, int] = {
    "random_dynamic_8": 100,
    "structured_dynamic_8": 30,
    "scale_dynamic_10": 30,
    "scale_dynamic_12": 30,
    "scale_dynamic_15": 30,
    "ood_dynamic_8": 100,
}
STRUCTURED_SUBTYPES: tuple[str, ...] = ("order", "turn", "detour")

CONTINUAL_TRACK_PLAN: tuple[tuple[str, str | None], ...] = (
    ("nominal_init", None),
    ("nonstationary", "abrupt_reversal"),
    ("nonstationary", "thruster_degradation"),
    ("nominal_return", None),
    ("nonstationary", "storm_dense"),
    ("nonstationary", "asymmetric_thruster_fault"),
    ("nonstationary", "gust_oscillation"),
    ("nominal_return", None),
)

STEP4_CORE_DEPENDENCY_FILES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *STEP3A_CORE_DEPENDENCY_FILES,
            "experiments/coevo_benchmark/run_step3b_capability_probe.py",
            "experiments/coevo_benchmark/run_step4_confirmation.py",
        )
    )
)

PRE_REGISTERED_ARMS_STEP4: dict[str, dict[str, Any]] = copy.deepcopy(PRE_REGISTERED_ARMS_STEP3A)

STEP4_CONFIRMATION_PROTOCOL: dict[str, Any] = {
    "scope_statement": (
        "Step 4 为全新单次盲测独立确认套件（dynamic_v2_confirm400k），总计 400 航次/臂 × 14 臂 = 5,600 航次，"
        "严格分离为 320 个 IID 混合抽样独立确认航次（exact finite-sample FWER<=0.05 推断）与 "
        "10 条全新 continual track × 8 航次（80 例，独立轨级支持性分析，绝不并入逐回合 McNemar/CP）。"
        "全部 8 类用途隔离 RNG 种子流（含抽样、reset、海况、structured 全部试采与 track）跑前冻结并核验彼此"
        "及与 DYNAMIC_SEED_RANGES、holdout50k、step3b_probe 严格零重叠；分臂结果暂存于封闭盲态目录，"
        "所有 14 臂完成后一次性解盲发布，最终报告落盘后默认拒绝覆盖重跑。"
    ),
    "iid_sampling_design": {
        "draw_rng_seed": CONFIRM_IID_DRAW_SEED,
        "purpose_separated_rng_bases": {
            "draw_schedule": CONFIRM_IID_DRAW_SEED,
            "iid_env_reset": CONFIRM_IID_RESET_SEED_BASE,
            "iid_ocean": CONFIRM_IID_OCEAN_SEED_BASE,
            "structured_trial_layout": CONFIRM_STRUCTURED_LAYOUT_SEED_BASE,
            "structured_trial_ocean": CONFIRM_STRUCTURED_OCEAN_SEED_BASE,
            "structured_detour_attempt": CONFIRM_DETOUR_ATTEMPT_SEED_BASE,
            "continual_env_reset": CONFIRM_CONTINUAL_RESET_SEED_BASE,
            "continual_ocean": CONFIRM_CONTINUAL_OCEAN_SEED_BASE,
        },
        "num_iid_episodes": CONFIRM_IID_NUM_EPISODES,
        "family_weights": dict(IID_MIXTURE_WEIGHTS),
        "structured_subtype_distribution": "uniform_over_order_turn_detour",
        "ood_subtype_distribution": "uniform_over_10_DYNAMIC_OOD_CONDITIONS",
        "no_posthoc_resampling": True,
        "estimand": "在预注册 6 族混合分布 P_mix（权重 100:30:30:30:30:100）下的总体配对 CF-SR 期望差 Δ_mix。",
    },
    "continual_supportive_design": {
        "num_tracks": CONFIRM_CONTINUAL_NUM_TRACKS,
        "voyages_per_track": CONFIRM_CONTINUAL_VOYAGES_PER_TRACK,
        "analysis_unit": "independent_track (n=10)",
        "never_pooled_into_episode_mcnemar_cp": True,
        "episode_level_ci_suppressed": True,
    },
    "primary_confirmatory_family": {
        "name": "table1_shield_portability_primary",
        "table": "table1_shared_td3",
        "dataset": "iid_confirm_320 (n=320 IID)",
        "contrasts": [
            ["t1_cfm_on_vs_off", "t1_cfm_on", "t1_cfm_off"],
            ["t1_sff_on_vs_off", "t1_sff_on", "t1_sff_off"],
            ["t1_nar4tsp_on_vs_off", "t1_nar4tsp_on", "t1_nar4tsp_off"],
            ["t1_lkh3_on_vs_off", "t1_lkh3_on", "t1_lkh3_off"],
        ],
        "family_size_m": 4,
        "family_fwer_alpha": FAMILY_FWER_ALPHA,
        "alpha_zero_holm_mcnemar": FAMILY_ALPHA_ZERO,
        "alpha_ci_simultaneous_cp_total": FAMILY_ALPHA_CI,
        "practical_margin_cf_sr": 0.03,
        "portability_claim_rule": (
            "仅当 Table 1 四项护盾 ON−OFF 对照全部确立正向（与 8 态判定同口径：holm_p < 0.025 且 b10 > b01，"
            "或同步 CP 下界 ci_lo > 0）才宣称精简因果预测安全护盾在该组四规划器上可移植；每臂单独报告 +3.0 pp 实用效应 8 态判定。"
        ),
    },
    "supportive_table2_family": {
        "name": "table2_native_shield_supportive",
        "table": "table2_native_td3",
        "dataset": "iid_confirm_320 (n=320 IID)",
        "inference_role": "pre_registered_supportive_table2_family_within_table_only",
        "contrasts": [
            ["t2_sff_own_on_vs_off", "t2_sff_own_on", "t2_sff_own_off"],
            ["t2_nar4tsp_own_on_vs_off", "t2_nar4tsp_own_on", "t2_nar4tsp_own_off"],
            ["t2_lkh3_own_on_vs_off", "t2_lkh3_own_on", "t2_lkh3_own_off"],
        ],
        "family_size_m": 3,
        "within_table_alpha_zero": FAMILY_ALPHA_ZERO,
        "within_table_alpha_ci_total": FAMILY_ALPHA_CI,
        "practical_margin_cf_sr": 0.03,
        "cross_table_coverage_caveat": (
            "Table 2 保持支持性定位，其同步区间与 +3 pp 判定仅在 Table 2 表内家族（m=3）独立解读，"
            "绝不宣称与 Table 1 构成跨两表全部区间及实践判定的联合覆盖；另仅记录来自 Table 1 四项全正的方向性门控状态。"
        ),
    },
    "secondary_estimates": {
        "table1_same_shield_planner_secondary": [
            ["t1_cfm_on_vs_t1_sff_on", "t1_cfm_on", "t1_sff_on"],
            ["t1_cfm_on_vs_t1_nar4tsp_on", "t1_cfm_on", "t1_nar4tsp_on"],
            ["t1_cfm_on_vs_t1_lkh3_on", "t1_cfm_on", "t1_lkh3_on"],
        ],
        "table1_unshielded_planner_reference": [
            ["t1_cfm_off_vs_t1_sff_off", "t1_cfm_off", "t1_sff_off"],
            ["t1_cfm_off_vs_t1_nar4tsp_off", "t1_cfm_off", "t1_nar4tsp_off"],
            ["t1_cfm_off_vs_t1_lkh3_off", "t1_cfm_off", "t1_lkh3_off"],
        ],
        "table2_cross_system_secondary": [
            ["t2_sff_own_on_vs_t1_cfm_on", "t2_sff_own_on", "t1_cfm_on"],
            ["t2_nar4tsp_own_on_vs_t1_cfm_on", "t2_nar4tsp_own_on", "t1_cfm_on"],
            ["t2_lkh3_own_on_vs_t1_cfm_on", "t2_lkh3_own_on", "t1_cfm_on"],
        ],
        "interpretation_rules": (
            "次要估计报告配对 CF-SR 差、单对照精确 95% 区间、共同成功效率差（PL/PT/EC/Sm）与三轴耗时；"
            "绝不把未显著写成等效；Table 2 跨系统比较显式并列控制器差异（ft_*_best vs TD3_latest）与开/闭环规划节奏差异。"
        ),
    },
}


def _collect_step3b_excluded_seeds() -> set[int]:
    """只读读取 Step 3B 探针清单中所有主种子与派生种子，确保 Step 4 严格零重叠。"""
    excluded: set[int] = set()
    mp = project_path(DEFAULT_STEP3B_OUT_ROOT) / "step3b_probe_manifest.json"
    if not mp.exists():
        return excluded
    mf = json.loads(mp.read_text(encoding="utf-8"))
    for smeta in mf.get("suites", {}).values():
        smin = int(smeta.get("seed_min", 0))
        smax = int(smeta.get("seed_max", -1))
        if smax >= smin:
            excluded.update(range(smin, smax + 1))
        spath = Path(str(smeta.get("path", "")))
        if spath.is_file():
            sobj = json.loads(spath.read_text(encoding="utf-8"))
            for c in sobj.get("cases", []):
                if "seed" in c:
                    excluded.add(int(c["seed"]))
                ds = (c.get("meta") or {}).get("derived_seed")
                if ds is not None:
                    excluded.add(int(ds))
    for ds in mf.get("structured_derived_seeds", []):
        excluded.add(int(ds))
    return excluded


def _compute_env_overrides(base_env: dict[str, Any], case_env: dict[str, Any]) -> dict[str, Any] | None:
    """计算单个用例相对套件基准环境的最小覆写字典（仅保留差异键，忽略随机/场景覆盖键）。"""
    ignore = {
        "domain_evolution",
        "random_background_current",
        "initial_heading_range",
        "num_waypoints",
        "num_obstacles",
        "num_vortices",
    }
    base_clean = _clean_suite_env(base_env)
    case_clean = _clean_suite_env(case_env)
    ov: dict[str, Any] = {}
    for k, v in case_clean.items():
        if k in ignore:
            continue
        if base_clean.get(k) != v:
            ov[k] = v
    return ov or None


def _build_step4_detour_case(
    draw_idx: int,
    env_reset_seed: int,
    ocean_rng_seed: int,
    base_task: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """用途隔离 RNG 版本的复合岛绕行场景构造器（几何标准与 dynamic_v2 _build_detour_island_case 100% 一致）。"""
    boat_r = float(np.hypot(5.0, 2.5) / 2.0)
    obs_r = 4.0
    inflated_r = obs_r + boat_r + 1.0
    min_outer_width = 30.0
    min_island_edge_margin = inflated_r + boat_r + min_outer_width
    min_island_static_center_dist = 2.0 * inflated_r + min_outer_width
    margin_wp = boat_r + 2.0 + 5.0
    map_size = np.array([200.0, 200.0], dtype=np.float64)
    start = np.array([5.0, 5.0], dtype=np.float64)

    tried_attempt_seeds: list[int] = []
    for attempt in range(600):
        att_seed = CONFIRM_DETOUR_ATTEMPT_SEED_BASE + int(draw_idx) * 1000 + attempt
        tried_attempt_seeds.append(int(att_seed))
        rng = np.random.default_rng(att_seed)

        center = rng.uniform([65.0, 65.0], [135.0, 135.0])
        ang = float(rng.uniform(0.0, math.pi))
        tangent = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        normal = np.array([-math.sin(ang), math.cos(ang)], dtype=np.float64)
        island = []
        for offset in (-17.2, -8.6, 0.0, 8.6, 17.2):
            bend = -3.0 * (abs(offset) / 17.2) ** 2
            pt = center + offset * tangent + bend * normal
            island.append({"x": float(pt[0]), "y": float(pt[1]), "radius": obs_r})
        if not all(
            min_island_edge_margin <= o["x"] <= 200.0 - min_island_edge_margin
            and min_island_edge_margin <= o["y"] <= 200.0 - min_island_edge_margin
            for o in island
        ):
            continue

        wp_a = center + normal * float(rng.uniform(18.0, 26.0))
        wp_b = center - normal * float(rng.uniform(18.0, 26.0))
        if not (
            margin_wp <= wp_a[0] <= 200.0 - margin_wp
            and margin_wp <= wp_a[1] <= 200.0 - margin_wp
            and margin_wp <= wp_b[0] <= 200.0 - margin_wp
            and margin_wp <= wp_b[1] <= 200.0 - margin_wp
        ):
            continue
        wps = [wp_a, wp_b]
        ok_wp = True
        for _ in range(6):
            placed = False
            for _ in range(200):
                cand = rng.uniform(margin_wp, 200.0 - margin_wp, size=2)
                if (
                    all(np.linalg.norm(cand - p) >= 12.0 for p in [start, *wps])
                    and all(np.linalg.norm(cand - np.array([o["x"], o["y"]])) > obs_r + boat_r + 10.0 for o in island)
                ):
                    wps.append(cand)
                    placed = True
                    break
            if not placed:
                ok_wp = False
                break
        if not ok_wp:
            continue

        all_pts = [start, *wps]
        obstacles = list(island)
        ok_obs = True
        for obs_idx in range(15):
            placed = False
            for _ in range(400):
                cand = rng.uniform(obs_r + 2.0, 200.0 - obs_r - 2.0, size=2)
                if not all(np.linalg.norm(cand - p) > obs_r + boat_r + 10.0 for p in all_pts):
                    continue
                if obs_idx < 5:
                    if not all(
                        np.linalg.norm(cand - np.array([o["x"], o["y"]])) >= min_island_static_center_dist
                        for o in island
                    ):
                        continue
                    if not all(np.linalg.norm(cand - np.array([o["x"], o["y"]])) > 2 * obs_r + 10.0 for o in obstacles[5:]):
                        continue
                else:
                    if not all(np.linalg.norm(cand - np.array([o["x"], o["y"]])) > 2 * obs_r + 10.0 for o in obstacles):
                        continue
                obstacles.append({"x": float(cand[0]), "y": float(cand[1]), "radius": obs_r})
                placed = True
                break
            if not placed:
                ok_obs = False
                break
        if not ok_obs:
            continue

        static_extra = obstacles[5:10]
        obs_clearances = [
            float(np.linalg.norm(np.array([o1["x"], o1["y"]]) - np.array([o2["x"], o2["y"]])) - 2.0 * inflated_r)
            for o1 in island
            for o2 in static_extra
        ]
        edge_clearances = [
            min(
                o["x"] - boat_r - inflated_r,
                200.0 - boat_r - o["x"] - inflated_r,
                o["y"] - boat_r - inflated_r,
                200.0 - boat_r - o["y"] - inflated_r,
            )
            for o in island
        ]
        min_inflated_clear = float(min(obs_clearances + edge_clearances))
        if min_inflated_clear < min_outer_width - 1e-6:
            continue

        planner = ReferencePlanner(
            {"map_size": map_size, "boat_radius": boat_r, "obstacles": obstacles[:10]},
            resolution=2.0,
            safety_margin=1.0,
        )
        ref_path = planner.path(wp_a, wp_b)
        if ref_path is None or len(ref_path) < 2:
            continue
        a_len = float(np.sum(np.linalg.norm(np.diff(ref_path, axis=0), axis=1)))
        e_len = float(np.linalg.norm(wp_b - wp_a))
        ratio = a_len / max(e_len, 1e-6)
        if ratio < 1.22:
            continue

        cfg = copy.deepcopy(base_task)
        evo = make_dynamic_ocean_spec(rng=np.random.default_rng(int(ocean_rng_seed)), moving_obstacle_fraction=0.5)
        evo["obstacle_movable"] = [False] * 10 + [True] * 10
        cfg["env"]["waypoints"] = [p.tolist() for p in wps]
        cfg["env"]["obstacles"] = obstacles
        cfg["env"]["num_waypoints"] = 8
        cfg["env"]["num_obstacles"] = 20
        cfg["env"]["domain_evolution"] = evo
        case = _snapshot_env_case(
            cfg,
            int(env_reset_seed),
            f"iid_{draw_idx:03d}_structured_detour_seed_{int(env_reset_seed)}",
            category="structured_dynamic_8",
            stage_tag="detour",
            meta={
                "iid_draw_index": int(draw_idx),
                "family": "structured_dynamic_8",
                "subtype": "detour",
                "detour_ratio": round(float(ratio), 4),
                "min_inflated_clearance": round(float(min_inflated_clear), 3),
                "rng_seeds": {
                    "env_reset_seed": int(env_reset_seed),
                    "ocean_rng_seed": int(ocean_rng_seed),
                    "detour_attempt_seed": int(att_seed),
                },
            },
        )
        return case, {
            "iid_ocean_seed": int(ocean_rng_seed),
            "detour_attempt_selected": int(att_seed),
            "detour_attempts_all_tried": tried_attempt_seeds,
        }

    raise RuntimeError(f"未能为 Step 4 detour 槽位 draw_idx={draw_idx} 生成满足几何条件的动态复合岛场景")


def _build_single_structured_case(
    draw_idx: int,
    env_reset_seed: int,
    ocean_rng_seed: int,
    subtype: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """按严格用途隔离 RNG 生成单个结构化动态场景（order / turn / detour）。"""
    base_task = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)

    if subtype == "order":
        tried_layout: list[int] = []
        tried_ocean: list[int] = []
        for trial in range(500):
            cand_layout = CONFIRM_STRUCTURED_LAYOUT_SEED_BASE + int(draw_idx) * 1000 + trial
            cand_ocean = CONFIRM_STRUCTURED_OCEAN_SEED_BASE + int(draw_idx) * 1000 + trial
            tried_layout.append(int(cand_layout))
            tried_ocean.append(int(cand_ocean))
            cfg = copy.deepcopy(base_task)
            cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(
                rng=np.random.default_rng(cand_ocean), moving_obstacle_fraction=0.5
            )
            env = build_env(cfg, "closed")
            try:
                env.reset(seed=cand_layout)
                nn_len = _nearest_tour_length(env.start, env.waypoints)
                opt_len = _exact_euclidean_tour_length(env.start, env.waypoints)
                ratio = nn_len / max(opt_len, 1e-6)
                if ratio >= 1.20:
                    scene = _canonical(env.get_scene())
                    scene["initial_heading"] = float(env.robot.theta)
                    return (
                        {
                            "case_id": f"iid_{draw_idx:03d}_structured_order_seed_{int(env_reset_seed)}",
                            "seed": int(env_reset_seed),
                            "category": "structured_dynamic_8",
                            "stage_tag": "order",
                            "scene": scene,
                            "meta": {
                                "iid_draw_index": int(draw_idx),
                                "family": "structured_dynamic_8",
                                "subtype": "order",
                                "nn_opt_ratio": round(float(ratio), 4),
                                "rng_seeds": {
                                    "env_reset_seed": int(env_reset_seed),
                                    "trial_layout_seed": int(cand_layout),
                                    "ocean_rng_seed": int(cand_ocean),
                                },
                            },
                        },
                        {
                            "trial_layout_selected": int(cand_layout),
                            "trial_layout_all_tried": tried_layout,
                            "trial_ocean_selected": int(cand_ocean),
                            "trial_ocean_all_tried": tried_ocean,
                        },
                    )
            finally:
                env.close()
        raise RuntimeError(f"未能筛选出满足条件的 Step 4 order 场景：draw_idx={draw_idx}")

    if subtype == "turn":
        tried_layout = []
        tried_ocean = []
        for trial in range(500):
            cand_layout = CONFIRM_STRUCTURED_LAYOUT_SEED_BASE + int(draw_idx) * 1000 + trial
            cand_ocean = CONFIRM_STRUCTURED_OCEAN_SEED_BASE + int(draw_idx) * 1000 + trial
            tried_layout.append(int(cand_layout))
            tried_ocean.append(int(cand_ocean))
            cfg = copy.deepcopy(base_task)
            cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(
                rng=np.random.default_rng(cand_ocean), moving_obstacle_fraction=0.5
            )
            env = build_env(cfg, "closed")
            try:
                env.reset(seed=cand_layout)
                max_deg = _max_nominal_turn_score(env.start, float(env.robot.theta), env.waypoints)
                if max_deg >= 135.0:
                    scene = _canonical(env.get_scene())
                    scene["initial_heading"] = float(env.robot.theta)
                    return (
                        {
                            "case_id": f"iid_{draw_idx:03d}_structured_turn_seed_{int(env_reset_seed)}",
                            "seed": int(env_reset_seed),
                            "category": "structured_dynamic_8",
                            "stage_tag": "turn",
                            "scene": scene,
                            "meta": {
                                "iid_draw_index": int(draw_idx),
                                "family": "structured_dynamic_8",
                                "subtype": "turn",
                                "max_turn_deg": round(float(max_deg), 2),
                                "rng_seeds": {
                                    "env_reset_seed": int(env_reset_seed),
                                    "trial_layout_seed": int(cand_layout),
                                    "ocean_rng_seed": int(cand_ocean),
                                },
                            },
                        },
                        {
                            "trial_layout_selected": int(cand_layout),
                            "trial_layout_all_tried": tried_layout,
                            "trial_ocean_selected": int(cand_ocean),
                            "trial_ocean_all_tried": tried_ocean,
                        },
                    )
            finally:
                env.close()
        raise RuntimeError(f"未能筛选出满足条件的 Step 4 turn 场景：draw_idx={draw_idx}")

    if subtype == "detour":
        return _build_step4_detour_case(draw_idx, env_reset_seed, ocean_rng_seed, base_task)

    raise ValueError(f"未知 structured 子类：{subtype}")


def _build_single_iid_case(
    draw_idx: int,
    env_reset_seed: int,
    ocean_rng_seed: int,
    family: str,
    subtype: str,
    base_env: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """按冻结 (draw_idx, env_reset_seed, ocean_rng_seed, family, subtype) 生成单条用途隔离 RNG 的 IID 用例。"""
    if family == "random_dynamic_8":
        cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
        cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(
            rng=np.random.default_rng(int(ocean_rng_seed)), moving_obstacle_fraction=0.5
        )
        ov = _compute_env_overrides(base_env, cfg["env"])
        case = _snapshot_env_case(
            cfg,
            int(env_reset_seed),
            f"iid_{draw_idx:03d}_random8_seed_{int(env_reset_seed)}",
            category="random_dynamic_8",
            stage_tag="nominal",
            env_overrides=ov,
            meta={
                "iid_draw_index": int(draw_idx),
                "family": family,
                "subtype": "nominal",
                "rng_seeds": {
                    "env_reset_seed": int(env_reset_seed),
                    "ocean_rng_seed": int(ocean_rng_seed),
                },
            },
        )
        return case, {"iid_ocean_seed": int(ocean_rng_seed)}

    if family == "structured_dynamic_8":
        return _build_single_structured_case(draw_idx, env_reset_seed, ocean_rng_seed, subtype)

    if family in ("scale_dynamic_10", "scale_dynamic_12", "scale_dynamic_15"):
        wp_map = {"scale_dynamic_10": (10, 2600), "scale_dynamic_12": (12, 3000), "scale_dynamic_15": (15, 3600)}
        n_wp, max_steps = wp_map[family]
        cfg = make_dynamic_patrol_task(num_waypoints=n_wp, max_steps=max_steps)
        cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(
            rng=np.random.default_rng(int(ocean_rng_seed)), moving_obstacle_fraction=0.5
        )
        ov = _compute_env_overrides(base_env, cfg["env"])
        case = _snapshot_env_case(
            cfg,
            int(env_reset_seed),
            f"iid_{draw_idx:03d}_scale{n_wp}_seed_{int(env_reset_seed)}",
            category=family,
            stage_tag=f"scale_{n_wp}",
            env_overrides=ov,
            meta={
                "iid_draw_index": int(draw_idx),
                "family": family,
                "subtype": f"scale_{n_wp}",
                "rng_seeds": {
                    "env_reset_seed": int(env_reset_seed),
                    "ocean_rng_seed": int(ocean_rng_seed),
                },
            },
        )
        return case, {"iid_ocean_seed": int(ocean_rng_seed)}

    if family == "ood_dynamic_8":
        cond = str(subtype)
        evo_spec = make_dynamic_ood_spec(cond, rng=np.random.default_rng(int(ocean_rng_seed)))
        if cond == "storm_dense":
            cfg = make_dynamic_patrol_task(
                num_waypoints=8,
                num_obstacles=30,
                num_vortices=12,
                obstacle_radius=4.2,
                clearance=7.5,
                max_steps=2600,
                domain_evolution=evo_spec,
            )
        elif cond == "scale_12_joint":
            cfg = make_dynamic_patrol_task(
                num_waypoints=12,
                num_obstacles=20,
                num_vortices=8,
                max_steps=3000,
                domain_evolution=evo_spec,
            )
        else:
            cfg = make_dynamic_patrol_task(
                num_waypoints=8,
                num_obstacles=20,
                num_vortices=8,
                max_steps=2400,
                domain_evolution=evo_spec,
            )
        ov = _compute_env_overrides(base_env, cfg["env"])
        case = _snapshot_env_case(
            cfg,
            int(env_reset_seed),
            f"iid_{draw_idx:03d}_ood_{cond}_seed_{int(env_reset_seed)}",
            category="ood_dynamic_8",
            stage_tag=cond,
            env_overrides=ov,
            meta={
                "iid_draw_index": int(draw_idx),
                "family": family,
                "subtype": cond,
                "rng_seeds": {
                    "env_reset_seed": int(env_reset_seed),
                    "ocean_rng_seed": int(ocean_rng_seed),
                },
            },
        )
        return case, {"iid_ocean_seed": int(ocean_rng_seed)}

    raise ValueError(f"未知 IID 场景族：{family}")


def generate_confirmation_scenes(
    scene_root: str | Path = DEFAULT_CONFIRM_SCENE_ROOT,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """生成 Step 4 全新单次盲测场景（320 IID + 10×8 连续轨），并强制审计全部 8 类用途隔离 RNG 流零重叠。"""
    root = project_path(scene_root)
    root.mkdir(parents=True, exist_ok=True)
    n_iid = 12 if smoke else CONFIRM_IID_NUM_EPISODES
    n_tracks = 2 if smoke else CONFIRM_CONTINUAL_NUM_TRACKS
    track_plan = CONTINUAL_TRACK_PLAN[:2] if smoke else CONTINUAL_TRACK_PLAN

    # 1) 沿用同一冻结主种子 400000 一次性 IID 抽样 family/subtype 日程（绝不按实现计数重抽）
    draw_rng = np.random.default_rng(CONFIRM_IID_DRAW_SEED)
    fam_names = list(IID_MIXTURE_FAMILIES)
    probs = np.array([IID_MIXTURE_WEIGHTS[f] for f in fam_names], dtype=np.float64)
    probs = probs / np.sum(probs)

    base_task_iid = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
    iid_cases: list[dict[str, Any]] = []
    iid_reset_seeds: list[int] = []
    iid_ocean_seeds: list[int] = []
    trial_layout_selected: list[int] = []
    trial_layout_all_tried: list[int] = []
    trial_ocean_selected: list[int] = []
    trial_ocean_all_tried: list[int] = []
    detour_attempt_selected: list[int] = []
    detour_attempts_all_tried: list[int] = []

    realized_family_counts: dict[str, int] = {f: 0 for f in fam_names}
    realized_structured_subtypes: dict[str, int] = {s: 0 for s in STRUCTURED_SUBTYPES}
    realized_ood_conditions: dict[str, int] = {c: 0 for c in DYNAMIC_OOD_CONDITIONS}
    draw_schedule: list[dict[str, Any]] = []

    for draw_idx in range(n_iid):
        env_reset_seed = CONFIRM_IID_RESET_SEED_BASE + draw_idx
        ocean_rng_seed = CONFIRM_IID_OCEAN_SEED_BASE + draw_idx
        fam = str(draw_rng.choice(fam_names, p=probs))
        if fam == "structured_dynamic_8":
            sub = str(draw_rng.choice(list(STRUCTURED_SUBTYPES)))
            realized_structured_subtypes[sub] += 1
        elif fam == "ood_dynamic_8":
            sub = str(draw_rng.choice(list(DYNAMIC_OOD_CONDITIONS)))
            realized_ood_conditions[sub] += 1
        elif fam == "random_dynamic_8":
            sub = "nominal"
        else:
            sub = fam.replace("scale_dynamic_", "scale_")
        realized_family_counts[fam] += 1

        case, rng_info = _build_single_iid_case(draw_idx, env_reset_seed, ocean_rng_seed, fam, sub, base_task_iid["env"])
        iid_cases.append(case)
        iid_reset_seeds.append(int(env_reset_seed))
        if "iid_ocean_seed" in rng_info:
            iid_ocean_seeds.append(int(rng_info["iid_ocean_seed"]))
        if "trial_layout_selected" in rng_info:
            trial_layout_selected.append(int(rng_info["trial_layout_selected"]))
            trial_layout_all_tried.extend(int(x) for x in rng_info["trial_layout_all_tried"])
            trial_ocean_selected.append(int(rng_info["trial_ocean_selected"]))
            trial_ocean_all_tried.extend(int(x) for x in rng_info["trial_ocean_all_tried"])
        if "detour_attempt_selected" in rng_info:
            detour_attempt_selected.append(int(rng_info["detour_attempt_selected"]))
            detour_attempts_all_tried.extend(int(x) for x in rng_info["detour_attempts_all_tried"])

        draw_schedule.append(
            {
                "draw_idx": int(draw_idx),
                "family": fam,
                "subtype": sub,
                "case_id": str(case["case_id"]),
                "rng_seeds": copy.deepcopy(case["meta"]["rng_seeds"]),
            }
        )

    iid_suite_path = root / "iid_confirm_320.json"
    iid_suite_obj = {
        "version": 1,
        "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
        "name": "iid_confirm_320",
        "task": "closed",
        "env": _clean_suite_env(base_task_iid["env"]),
        "seeds": iid_reset_seeds,
        "cases": iid_cases,
    }
    write_json(iid_suite_path, iid_suite_obj)
    iid_validation = validate_dynamic_suite(iid_suite_path)

    # 2) 生成 10 条全新 continual track × 8 航次（env reset 与海况 RNG 严格分离）
    cont_dir = root / "continual"
    cont_dir.mkdir(parents=True, exist_ok=True)
    base_task_cont = make_dynamic_patrol_task(num_waypoints=8, max_steps=2400)
    continual_tracks_meta: list[dict[str, Any]] = []
    continual_reset_seeds: list[int] = []
    continual_ocean_seeds: list[int] = []

    for t_idx in range(n_tracks):
        t_cases: list[dict[str, Any]] = []
        t_seeds: list[int] = []
        for v_idx, (phase, cond) in enumerate(track_plan):
            sd_reset = CONFIRM_CONTINUAL_RESET_SEED_BASE + t_idx * 100 + v_idx
            sd_ocean = CONFIRM_CONTINUAL_OCEAN_SEED_BASE + t_idx * 100 + v_idx
            rng_ocean = np.random.default_rng(int(sd_ocean))
            if cond is None:
                evo_spec = make_dynamic_ocean_spec(rng=rng_ocean, moving_obstacle_fraction=0.5)
                cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000, domain_evolution=evo_spec)
            else:
                evo_spec = make_dynamic_ood_spec(cond, rng=rng_ocean)
                if cond == "storm_dense":
                    cfg = make_dynamic_patrol_task(
                        num_waypoints=8,
                        num_obstacles=30,
                        num_vortices=12,
                        obstacle_radius=4.2,
                        clearance=7.5,
                        max_steps=2600,
                        domain_evolution=evo_spec,
                    )
                else:
                    cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2400, domain_evolution=evo_spec)
            ov = _compute_env_overrides(base_task_cont["env"], cfg["env"])
            t_cases.append(
                _snapshot_env_case(
                    cfg,
                    int(sd_reset),
                    f"c400k_t{t_idx:02d}_v{v_idx:02d}_{phase}_{cond or 'nominal'}_seed_{int(sd_reset)}",
                    category=phase,
                    stage_tag=cond or "nominal_dynamic",
                    env_overrides=ov,
                    meta={
                        "track_id": f"track_{t_idx:02d}",
                        "voyage_idx": int(v_idx),
                        "rng_seeds": {
                            "env_reset_seed": int(sd_reset),
                            "ocean_rng_seed": int(sd_ocean),
                        },
                    },
                )
            )
            t_seeds.append(int(sd_reset))
            continual_reset_seeds.append(int(sd_reset))
            continual_ocean_seeds.append(int(sd_ocean))

        t_path = cont_dir / f"track_{t_idx:02d}.json"
        t_suite = {
            "version": 1,
            "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
            "name": f"confirm_continual_track_{t_idx:02d}",
            "task": "closed",
            "env": _clean_suite_env(base_task_cont["env"]),
            "seeds": t_seeds,
            "cases": t_cases,
        }
        write_json(t_path, t_suite)
        t_val = validate_dynamic_suite(t_path)
        continual_tracks_meta.append(
            {
                "track_id": f"track_{t_idx:02d}",
                "path": str(t_path.resolve()),
                "num_cases": len(t_cases),
                "seed_min": min(t_seeds),
                "seed_max": max(t_seeds),
                "sha256": sha256_file(t_path),
                "validation": t_val,
            }
        )

    # 3) 全部 8 个用途隔离 RNG 流（含所有试采种子）的流内唯一性与跨流/跨全局零重叠审计
    stream_lists: dict[str, list[int]] = {
        "draw_schedule_rng": [CONFIRM_IID_DRAW_SEED],
        "iid_env_reset_rng": iid_reset_seeds,
        "iid_ocean_rng": iid_ocean_seeds,
        "structured_trial_layout_all_tried_rng": trial_layout_all_tried,
        "structured_trial_ocean_all_tried_rng": trial_ocean_all_tried,
        "structured_detour_attempt_all_tried_rng": detour_attempts_all_tried,
        "continual_env_reset_rng": continual_reset_seeds,
        "continual_ocean_rng": continual_ocean_seeds,
    }
    for sname, vals in stream_lists.items():
        if len(set(vals)) != len(vals):
            raise RuntimeError(f"Step 4 RNG 流内存在重复种子：{sname} (len={len(vals)}, unique={len(set(vals))})")

    holdout_excl = _collect_holdout50k_excluded_seeds()
    step3b_excl = _collect_step3b_excluded_seeds()
    extra_check: dict[str, Any] = {k: set(v) for k, v in stream_lists.items() if v}
    if holdout_excl:
        extra_check["holdout50k_excluded"] = holdout_excl
    if step3b_excl:
        extra_check["step3b_probe_excluded"] = step3b_excl
    validate_seed_disjointness(extra_ranges=extra_check)

    rng_stream_audit = {
        "all_purpose_streams_pairwise_disjoint": True,
        "checked_against_dynamic_seed_registry": True,
        "holdout50k_excluded_count": len(holdout_excl),
        "step3b_probe_excluded_count": len(step3b_excl),
        "stream_counts": {k: len(v) for k, v in stream_lists.items()},
        "draw_schedule_rng_seed": CONFIRM_IID_DRAW_SEED,
        "iid_env_reset_seed_range": [min(iid_reset_seeds), max(iid_reset_seeds)],
        "iid_ocean_seed_range": [min(iid_ocean_seeds), max(iid_ocean_seeds)] if iid_ocean_seeds else None,
        "structured_trial_layout_selected": trial_layout_selected,
        "structured_trial_ocean_selected": trial_ocean_selected,
        "structured_detour_attempt_selected": detour_attempt_selected,
        "structured_trial_layout_all_tried_count": len(trial_layout_all_tried),
        "structured_trial_ocean_all_tried_count": len(trial_ocean_all_tried),
        "structured_detour_attempt_all_tried_count": len(detour_attempts_all_tried),
        "continual_env_reset_seed_range": [min(continual_reset_seeds), max(continual_reset_seeds)],
        "continual_ocean_seed_range": [min(continual_ocean_seeds), max(continual_ocean_seeds)],
    }

    return {
        "scene_root": str(root.resolve()),
        "iid_confirm_320": {
            "path": str(iid_suite_path.resolve()),
            "num_cases": len(iid_cases),
            "seed_min": min(iid_reset_seeds),
            "seed_max": max(iid_reset_seeds),
            "sha256": sha256_file(iid_suite_path),
            "validation": iid_validation,
            "realized_family_counts": realized_family_counts,
            "realized_structured_subtypes": realized_structured_subtypes,
            "realized_ood_conditions": realized_ood_conditions,
            "draw_schedule": draw_schedule,
        },
        "continual_dynamic": {
            "num_tracks": len(continual_tracks_meta),
            "num_cases": int(sum(t["num_cases"] for t in continual_tracks_meta)),
            "tracks": continual_tracks_meta,
        },
        "rng_stream_audit": rng_stream_audit,
    }


def generate_and_freeze_step4_manifest(
    out_dir: str | Path = DEFAULT_STEP4_OUT_ROOT,
    *,
    scene_root: str | Path = DEFAULT_CONFIRM_SCENE_ROOT,
    td3_latest_ckpt: str | Path = DEFAULT_TD3_LATEST_CKPT,
    cfm_step0_ckpt: str | Path = DEFAULT_CFM_STEP0_CKPT,
    ext_models_dir: str | Path = DEFAULT_EXT_MODELS_DIR,
    ft_sff_ckpt: str | Path = DEFAULT_FT_SFF_CKPT,
    ft_nar4tsp_ckpt: str | Path = DEFAULT_FT_NAR4TSP_CKPT,
    ft_lkh3_ckpt: str | Path = DEFAULT_FT_LKH3_CKPT,
    smoke: bool = False,
) -> tuple[Path, str]:
    """生成全新 400 例盲测场景并冻结 step4_confirmation_manifest.json 与独立 SHA256。"""
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    scenes_info = generate_confirmation_scenes(scene_root, smoke=smoke)

    ext_dir = project_path(ext_models_dir).resolve()
    nar_ckpt = (ext_dir / "nar4tsp.pt").resolve()
    ckpt_paths = {
        "td3_latest": project_path(td3_latest_ckpt).resolve(),
        "cfm_step0": project_path(cfm_step0_ckpt).resolve(),
        "nar4tsp_model": nar_ckpt,
        "ft_sff_best": project_path(ft_sff_ckpt).resolve(),
        "ft_nar4tsp_best": project_path(ft_nar4tsp_ckpt).resolve(),
        "ft_lkh3_best": project_path(ft_lkh3_ckpt).resolve(),
    }
    checkpoints_meta = {}
    for k, p in ckpt_paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Step 4 确认清单缺少必要权重文件 {k}：{p}")
        checkpoints_meta[k] = {"path": str(p), "sha256": sha256_file(p)}

    code_sha = {rel: sha256_file(project_path(rel)) for rel in STEP4_CORE_DEPENDENCY_FILES}
    total_eps = int(scenes_info["iid_confirm_320"]["num_cases"]) + int(scenes_info["continual_dynamic"]["num_cases"])

    manifest = {
        "version": 2,
        "benchmark": "step4_unblinded_independent_confirmation",
        "physics_version": ENV_PHYSICS_VERSION,
        "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
        "smoke": bool(smoke),
        "scene_root": scenes_info["scene_root"],
        "ext_models_dir": str(ext_dir),
        "total_episodes_per_arm": total_eps,
        "total_arms": len(PRE_REGISTERED_ARMS_STEP4),
        "total_episodes_all_arms": total_eps * len(PRE_REGISTERED_ARMS_STEP4),
        "iid_confirm_320": scenes_info["iid_confirm_320"],
        "continual_dynamic": scenes_info["continual_dynamic"],
        "rng_stream_audit": scenes_info["rng_stream_audit"],
        "checkpoints": checkpoints_meta,
        "code_sha256": code_sha,
        "lean_shield_config": copy.deepcopy(LEAN_SHIELD_CONFIG),
        "arms": copy.deepcopy(PRE_REGISTERED_ARMS_STEP4),
        "preregistered_protocol": copy.deepcopy(STEP4_CONFIRMATION_PROTOCOL),
    }
    mp = out_root / "step4_confirmation_manifest.json"
    write_json(mp, manifest)
    msha = sha256_file(mp)
    (out_root / "step4_confirmation_manifest.sha256").write_text(f"{msha}  {mp.name}\n", encoding="utf-8")
    return mp, msha


def verify_step4_manifest(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    """严格核验 Step 4 盲测确认清单 SHA256、场景文件、用途隔离 RNG、检查点、代码依赖、14 臂与预注册协议。"""
    mp = project_path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"Step 4 确认清单不存在：{mp}")
    exp = str(expected_manifest_sha256 or "").strip().lower()
    if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
        raise RuntimeError(f"必须提供合法 64 位 expected_manifest_sha256：{expected_manifest_sha256!r}")
    actual = sha256_file(mp)
    if actual != exp:
        raise RuntimeError(f"Step 4 清单 SHA256 失配：{actual} != {exp}")

    mf = json.loads(mp.read_text(encoding="utf-8"))
    if mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"物理版本失配：{mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if "ext_models_dir" not in mf or not Path(str(mf["ext_models_dir"])).is_dir():
        raise RuntimeError("清单缺少有效 ext_models_dir")
    if Path(mf["checkpoints"]["nar4tsp_model"]["path"]).parent.resolve() != Path(mf["ext_models_dir"]).resolve():
        raise RuntimeError("nar4tsp_model 检查点未指向 ext_models_dir 锁定目录")
    if mf.get("arms") != PRE_REGISTERED_ARMS_STEP4:
        raise RuntimeError("清单 arms 与代码锁定 PRE_REGISTERED_ARMS_STEP4 不一致")
    if mf.get("preregistered_protocol") != STEP4_CONFIRMATION_PROTOCOL:
        raise RuntimeError("清单 preregistered_protocol 与代码锁定 STEP4_CONFIRMATION_PROTOCOL 不一致")

    iid_meta = mf["iid_confirm_320"]
    if sha256_file(iid_meta["path"]) != iid_meta["sha256"]:
        raise RuntimeError("iid_confirm_320 场景 SHA256 失配")
    for tmeta in mf["continual_dynamic"]["tracks"]:
        if sha256_file(tmeta["path"]) != tmeta["sha256"]:
            raise RuntimeError(f"continual track SHA256 失配：{tmeta['track_id']}")

    # 现场复核所有已落盘场景中实际记录的 RNG 标识零复用（含 draw / reset / ocean / trial_layout / detour_attempt）
    iid_obj = json.loads(Path(iid_meta["path"]).read_text(encoding="utf-8"))
    used_all: list[int] = [int(mf["rng_stream_audit"]["draw_schedule_rng_seed"])]
    for c in iid_obj["cases"]:
        rs = (c.get("meta") or {}).get("rng_seeds") or {}
        if not rs or "env_reset_seed" not in rs or "ocean_rng_seed" not in rs:
            raise RuntimeError(f"IID 场景缺少用途隔离 rng_seeds 元数据：{c.get('case_id')}")
        for v in rs.values():
            used_all.append(int(v))
    for tmeta in mf["continual_dynamic"]["tracks"]:
        tobj = json.loads(Path(tmeta["path"]).read_text(encoding="utf-8"))
        for c in tobj["cases"]:
            rs = (c.get("meta") or {}).get("rng_seeds") or {}
            if not rs or "env_reset_seed" not in rs or "ocean_rng_seed" not in rs:
                raise RuntimeError(f"Continual 场景缺少用途隔离 rng_seeds 元数据：{c.get('case_id')}")
            for v in rs.values():
                used_all.append(int(v))
    if len(set(used_all)) != len(used_all):
        raise RuntimeError("Step 4 场景内实际记录的 RNG 种子存在跨用例或跨用途复用！")

    for k, cmeta in mf["checkpoints"].items():
        if sha256_file(cmeta["path"]) != cmeta["sha256"]:
            raise RuntimeError(f"检查点 SHA256 失配：{k}")
    cmap = mf.get("code_sha256", {})
    missing = [f for f in STEP4_CORE_DEPENDENCY_FILES if f not in cmap]
    if missing:
        raise RuntimeError(f"清单缺少核心代码依赖：{missing}")
    for rel, h in cmap.items():
        if sha256_file(project_path(rel)) != h:
            raise RuntimeError(f"代码文件 SHA256 失配：{rel}")
    return mf, actual


def _summarize_episode_metrics(eps: list[dict[str, Any]], *, include_iid_ci: bool = True) -> dict[str, Any]:
    n = len(eps)
    cf_cnt = sum(1 for e in eps if e.get("success") and not e.get("collision"))
    sr_cnt = sum(1 for e in eps if e.get("success"))
    cr_cnt = sum(1 for e in eps if e.get("collision"))
    par_cnt = sum(1 for e in eps if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed")
    to_cnt = sum(1 for e in eps if e.get("termination_reason") == "time_limit")
    succ = [e for e in eps if e.get("success")]
    min_clears = [
        min(float(e.get("min_obstacle_clearance", 0.0)), 0.0) if bool(e.get("collision")) else float(e.get("min_obstacle_clearance", 0.0))
        for e in eps
    ]
    out: dict[str, Any] = {
        "n": n,
        "cf_success_count": cf_cnt,
        "cf_sr": float(cf_cnt / max(1, n)),
        "sr": float(sr_cnt / max(1, n)),
        "cr": float(cr_cnt / max(1, n)),
        "cr_count": cr_cnt,
        "par_count": par_cnt,
        "par_rate": float(par_cnt / max(1, n)),
        "timeout_count": to_cnt,
        "timeout_rate": float(to_cnt / max(1, n)),
        "damage_mean": float(np.mean([float(e.get("damage", 0.0)) for e in eps])) if eps else 0.0,
        "min_clear_mean": float(np.mean(min_clears)) if min_clears else 0.0,
        "pl_cond_success_mean": float(np.mean([float(e["path_length"]) for e in succ])) if succ else None,
        "pt_cond_success_mean": float(np.mean([float(e["elapsed_time"]) for e in succ])) if succ else None,
        "ec_cond_success_mean": float(np.mean([float(e["energy_proxy"]) for e in succ])) if succ else None,
        "sm_cond_success_mean": float(np.mean([float(e["path_smoothness"]) for e in succ])) if succ else None,
    }
    if include_iid_ci:
        lo_cp, hi_cp = clopper_pearson_ci(cf_cnt, n, alpha=0.05)
        lo_w, hi_w = wilson_ci(cf_cnt, n)
        out["cf_sr_exact_cp_ci95"] = [lo_cp, hi_cp]
        out["cf_sr_wilson_ci95_desc"] = [lo_w, hi_w]
    return out


def _compute_iid_paired_contrast(
    name: str,
    family: str,
    eps_a: list[dict[str, Any]],
    eps_b: list[dict[str, Any]],
    *,
    min_meaningful_gain: float = 0.03,
    n_boot: int = 4000,
    boot_seed: int = 20260401,
) -> dict[str, Any]:
    """严格按 (suite, case_id, seed) 对齐 320 例 IID 独立航次，计算精确 McNemar、精确 CP 区间与共同成功效率差。"""
    ia = _index_episodes_strict({"iid_confirm_320": eps_a}, ["iid_confirm_320"])
    ib = _index_episodes_strict({"iid_confirm_320": eps_b}, ["iid_confirm_320"])
    if set(ia.keys()) != set(ib.keys()):
        raise ValueError(f"Step 4 IID 配对键集不一致：{name}")
    keys = sorted(ia.keys())
    n = len(keys)
    b10 = b01 = 0
    dmg_diffs: list[float] = []
    par_a = par_b = to_a = to_b = 0
    both_pl, both_pt, both_ec, both_sm = [], [], [], []
    per_family: dict[str, dict[str, int]] = {f: {"n": 0, "b10": 0, "b01": 0, "net": 0} for f in IID_MIXTURE_FAMILIES}

    for k in keys:
        x = ia[k]
        y = ib[k]
        fam = str(x.get("category", "unknown"))
        if fam not in per_family:
            per_family[fam] = {"n": 0, "b10": 0, "b01": 0, "net": 0}
        xa = bool(x.get("success") and not x.get("collision"))
        yb = bool(y.get("success") and not y.get("collision"))
        per_family[fam]["n"] += 1
        if xa and not yb:
            b10 += 1
            per_family[fam]["b10"] += 1
        elif yb and not xa:
            b01 += 1
            per_family[fam]["b01"] += 1
        dmg_diffs.append(float(x.get("damage", 0.0)) - float(y.get("damage", 0.0)))
        if bool(x.get("paralyzed")) or x.get("termination_reason") == "paralyzed":
            par_a += 1
        if bool(y.get("paralyzed")) or y.get("termination_reason") == "paralyzed":
            par_b += 1
        if x.get("termination_reason") == "time_limit":
            to_a += 1
        if y.get("termination_reason") == "time_limit":
            to_b += 1
        if bool(x.get("success")) and bool(y.get("success")):
            both_pl.append(float(x["path_length"]) - float(y["path_length"]))
            both_pt.append(float(x["elapsed_time"]) - float(y["elapsed_time"]))
            both_ec.append(float(x["energy_proxy"]) - float(y["energy_proxy"]))
            both_sm.append(float(x["path_smoothness"]) - float(y["path_smoothness"]))

    for st in per_family.values():
        st["net"] = st["b10"] - st["b01"]

    lo_per, hi_per = paired_diff_exact_cp_ci(b10, b01, n, alpha=0.05)
    return {
        "name": name,
        "family": family,
        "n": n,
        "b10_a_wins": b10,
        "b01_b_wins": b01,
        "net_diff": b10 - b01,
        "cf_sr_diff": float((b10 - b01) / max(1, n)),
        "cf_sr_diff_per_comp_exact_ci95": [lo_per, hi_per],
        "mcnemar_exact_p": mcnemar_exact(b10, b01),
        "min_meaningful_cf_sr_gain": float(min_meaningful_gain),
        "delta_damage_mean": float(np.mean(dmg_diffs)) if dmg_diffs else 0.0,
        "delta_damage_boot95_descriptive": list(paired_bootstrap_ci(dmg_diffs, n_boot=n_boot, seed=boot_seed) or [0.0, 0.0]),
        "delta_par_count": int(par_a - par_b),
        "delta_timeout_count": int(to_a - to_b),
        "both_success_n": len(both_pl),
        "both_success_delta_pl_m": float(np.mean(both_pl)) if both_pl else None,
        "both_success_delta_pl_boot95_descriptive": list(paired_bootstrap_ci(both_pl, n_boot=n_boot, seed=boot_seed + 1)) if both_pl else None,
        "both_success_delta_pt_s": float(np.mean(both_pt)) if both_pt else None,
        "both_success_delta_pt_boot95_descriptive": list(paired_bootstrap_ci(both_pt, n_boot=n_boot, seed=boot_seed + 2)) if both_pt else None,
        "both_success_delta_ec": float(np.mean(both_ec)) if both_ec else None,
        "both_success_delta_ec_boot95_descriptive": list(paired_bootstrap_ci(both_ec, n_boot=n_boot, seed=boot_seed + 3)) if both_ec else None,
        "both_success_delta_sm": float(np.mean(both_sm)) if both_sm else None,
        "both_success_delta_sm_boot95_descriptive": list(paired_bootstrap_ci(both_sm, n_boot=n_boot, seed=boot_seed + 4)) if both_sm else None,
        "per_family_pairs": per_family,
    }


def _apply_exact_family_inference(
    rows: list[dict[str, Any]],
    *,
    alpha_zero: float = FAMILY_ALPHA_ZERO,
    alpha_ci_total: float = FAMILY_ALPHA_CI,
) -> list[dict[str, Any]]:
    """对同家族 m 条 IID 配对对照施加精确 Holm-McNemar + 同步精确 Clopper-Pearson + 8 态判定。"""
    m = len(rows)
    if m == 0:
        return rows
    holm_ps = holm_bonferroni_adjust([float(r["mcnemar_exact_p"]) for r in rows])
    alpha_ci_each = float(alpha_ci_total) / m
    for r, hp in zip(rows, holm_ps):
        b10 = int(r["b10_a_wins"])
        b01 = int(r["b01_b_wins"])
        lo_f, hi_f = paired_diff_exact_cp_ci(b10, b01, int(r["n"]), alpha=alpha_ci_each)
        r["family_size_m"] = m
        r["mcnemar_holm_p"] = float(hp)
        r["family_alpha_zero"] = float(alpha_zero)
        r["family_alpha_ci_each"] = float(alpha_ci_each)
        r["cf_sr_diff_family_exact_ci"] = [lo_f, hi_f]
        r["verdict"] = classify_paired_verdict(
            b10=b10,
            b01=b01,
            holm_p=float(hp),
            family_ci_lo=lo_f,
            family_ci_hi=hi_f,
            min_gain=float(r["min_meaningful_cf_sr_gain"]),
            alpha_zero=float(alpha_zero),
        )
        r["directional_positive_confirmed"] = bool(
            r["verdict"] in ("superior_practical", "superior_practical_uncertain", "superior_practically_small")
        )
    return rows


def _exact_sign_test_two_sided(n_pos: int, n_neg: int) -> float:
    n_nz = int(n_pos + n_neg)
    if n_nz == 0:
        return 1.0
    k = min(int(n_pos), int(n_neg))
    return min(1.0, sum(math.comb(n_nz, i) for i in range(k + 1)) * (0.5 ** n_nz) * 2.0)


def _compute_continual_track_contrast(
    name: str,
    eps_a: list[dict[str, Any]],
    eps_b: list[dict[str, Any]],
    *,
    n_boot: int = 4000,
    boot_seed: int = 20260450,
) -> dict[str, Any]:
    """严格以独立 continual track（n=10）为单位计算轨级支持性对比，绝不并入逐回合 McNemar/CP。"""
    ia = _index_episodes_strict({"continual_dynamic": eps_a}, ["continual_dynamic"])
    ib = _index_episodes_strict({"continual_dynamic": eps_b}, ["continual_dynamic"])
    if set(ia.keys()) != set(ib.keys()):
        raise ValueError(f"Step 4 continual 配对键集不一致：{name}")

    by_track: dict[str, dict[str, list[float]]] = {}
    for k in sorted(ia.keys()):
        x = ia[k]
        y = ib[k]
        tid = str(x.get("track_id", "unknown"))
        st = by_track.setdefault(tid, {"cf_a": [], "cf_b": [], "cf_diff": [], "dmg_diff": [], "both_pl": []})
        xa = 1.0 if (x.get("success") and not x.get("collision")) else 0.0
        yb = 1.0 if (y.get("success") and not y.get("collision")) else 0.0
        st["cf_a"].append(xa)
        st["cf_b"].append(yb)
        st["cf_diff"].append(xa - yb)
        st["dmg_diff"].append(float(x.get("damage", 0.0)) - float(y.get("damage", 0.0)))
        if bool(x.get("success")) and bool(y.get("success")):
            st["both_pl"].append(float(x["path_length"]) - float(y["path_length"]))

    tids = sorted(by_track.keys())
    track_cf_diffs = [float(np.mean(by_track[t]["cf_diff"])) for t in tids]
    track_dmg_diffs = [float(np.mean(by_track[t]["dmg_diff"])) for t in tids]
    track_pl_diffs = [float(np.mean(by_track[t]["both_pl"])) for t in tids if by_track[t]["both_pl"]]
    n_pos = sum(1 for v in track_cf_diffs if v > 1e-12)
    n_neg = sum(1 for v in track_cf_diffs if v < -1e-12)
    n_tie = len(track_cf_diffs) - n_pos - n_neg

    return {
        "name": name,
        "inference_role": "continual_track_level_supportive_only",
        "num_tracks": len(tids),
        "track_mean_cf_sr_diff": float(np.mean(track_cf_diffs)) if track_cf_diffs else 0.0,
        "track_sd_cf_sr_diff": float(np.std(track_cf_diffs, ddof=1)) if len(track_cf_diffs) > 1 else 0.0,
        "track_cf_sr_diff_boot95_descriptive": list(paired_bootstrap_ci(track_cf_diffs, n_boot=n_boot, seed=boot_seed) or [0.0, 0.0]),
        "tracks_a_better": int(n_pos),
        "tracks_b_better": int(n_neg),
        "tracks_tied": int(n_tie),
        "track_sign_test_exact_p_supportive": _exact_sign_test_two_sided(n_pos, n_neg),
        "track_mean_damage_diff": float(np.mean(track_dmg_diffs)) if track_dmg_diffs else 0.0,
        "track_damage_diff_boot95_descriptive": list(paired_bootstrap_ci(track_dmg_diffs, n_boot=n_boot, seed=boot_seed + 1) or [0.0, 0.0]),
        "track_both_success_tracks_n": len(track_pl_diffs),
        "track_mean_both_success_pl_diff_m": float(np.mean(track_pl_diffs)) if track_pl_diffs else None,
        "per_track": {
            t: {
                "n_voyages": len(by_track[t]["cf_diff"]),
                "cf_sr_a": float(np.mean(by_track[t]["cf_a"])),
                "cf_sr_b": float(np.mean(by_track[t]["cf_b"])),
                "cf_sr_diff": float(np.mean(by_track[t]["cf_diff"])),
                "damage_diff": float(np.mean(by_track[t]["dmg_diff"])),
            }
            for t in tids
        },
    }


def _evaluate_one_confirm_arm(
    arm_name: str,
    acfg: dict[str, Any],
    manifest: dict[str, Any],
    *,
    staging_arm_dir: Path,
    manifest_sha: str,
    device: str,
    controller_cache: dict[str, tuple[Any, Any]],
    runtime_env_fp: dict[str, Any],
    resume: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """在封闭盲态暂存目录中执行单个臂（绝不提前向公开目录写出分数或单臂汇总）。"""
    suite_keys = ["iid_confirm_320", "continual_dynamic"]
    expected_counts = {
        "iid_confirm_320": int(manifest["iid_confirm_320"]["num_cases"]),
        "continual_dynamic": int(manifest["continual_dynamic"]["num_cases"]),
    }
    meta_path = staging_arm_dir / "staging_meta.json"
    if resume and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("manifest_sha256") != manifest_sha:
            raise RuntimeError(f"拒绝 --resume 复用臂 {arm_name}：清单 SHA256 失配")
        if meta.get("runtime_env_fingerprint") != runtime_env_fp:
            raise RuntimeError(
                f"拒绝 --resume 复用臂 {arm_name}：运行/计时环境指纹失配（缓存={meta.get('runtime_env_fingerprint')} vs 当前={runtime_env_fp}）"
            )
        if meta.get("arm_name") != arm_name or meta.get("suite_keys") != suite_keys:
            raise RuntimeError(f"拒绝 --resume 复用臂 {arm_name}：元数据不一致")
        ep_hashes = meta.get("staged_file_sha256", {})
        loaded: dict[str, list[dict[str, Any]]] = {}
        for sk in suite_keys:
            ep_p = staging_arm_dir / sk / "staged_records.json"
            if not ep_p.exists() or ep_hashes.get(sk) != sha256_file(ep_p):
                raise RuntimeError(f"拒绝 --resume 复用臂 {arm_name}：{ep_p} 缺失或 SHA256 校验失败")
            recs = json.loads(ep_p.read_text(encoding="utf-8"))
            if len(recs) != expected_counts[sk]:
                raise RuntimeError(f"拒绝 --resume 复用臂 {arm_name}：{sk} 回合数 {len(recs)} != {expected_counts[sk]}")
            loaded[sk] = recs
        _index_episodes_strict(loaded, suite_keys)
        print(f"[Step4] Blind resume verified staged arm: {arm_name} ({runtime_env_fp['resolved_device']})", flush=True)
        return loaded, meta

    ckey = str(acfg["controller_key"])
    if ckey not in controller_cache:
        ckpt_path = manifest["checkpoints"][ckey]["path"]
        base_agent, encoder, _ = load_checkpoint(ckpt_path, device)
        controller_cache[ckey] = (base_agent, encoder)
    base_agent, encoder = controller_cache[ckey]

    clear_model_cache()
    if acfg.get("enable_safety_shield", False):
        agent: Any = ShieldedControlAgent(
            base_agent,
            base_agent,
            encoder,
            mode=str(acfg.get("shield_mode", "rollout")),
            horizon_steps=int(acfg.get("shield_horizon", 4)),
            escape_hold_steps=int(acfg.get("shield_escape_hold", 1)),
            trigger_clear_m=float(acfg.get("shield_trigger_clear", 7.5)),
            trigger_proj_s=float(acfg.get("shield_trigger_proj_s", 2.0)),
            d_safe=float(acfg.get("shield_d_safe", 1.2)),
            radius_inflate=float(acfg.get("shield_radius_inflate", 1.25)),
            timeout_ms=float(acfg.get("shield_timeout_ms", 8.0)),
        )
    else:
        agent = base_agent

    dec_cfg = _build_arm_decision_config(acfg, manifest, device=device)
    staging_arm_dir.mkdir(parents=True, exist_ok=True)
    arm_eps: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    print(f"\n[Step4] Blind staging {arm_name} ({acfg['planner']}, ctrl={ckey}, shield={acfg['enable_safety_shield']}) ...", flush=True)

    # 1) 320 IID 独立确认航次（output_dir=None，绝不提前写公开 summary.json）
    iid_suite_obj = json.loads(Path(manifest["iid_confirm_320"]["path"]).read_text(encoding="utf-8"))
    _, iid_recs = evaluate_suite(
        agent,
        encoder,
        iid_suite_obj,
        decision_config=copy.deepcopy(dec_cfg),
        output_dir=None,
        save_trajectories=False,
        keep_online_state=False,
        prepare_env=None,
    )
    for rec, case in zip(iid_recs, iid_suite_obj["cases"]):
        rec["category"] = case.get("category")
        rec["stage_tag"] = case.get("stage_tag")
        rec["iid_draw_index"] = int((case.get("meta") or {}).get("iid_draw_index", -1))
    iid_stage_dir = staging_arm_dir / "iid_confirm_320"
    iid_stage_dir.mkdir(parents=True, exist_ok=True)
    write_json(iid_stage_dir / "staged_records.json", iid_recs)
    arm_eps["iid_confirm_320"] = iid_recs

    # 2) 10 条全新 continual track × 8 航次
    cont_all_recs: list[dict[str, Any]] = []
    for tmeta in manifest["continual_dynamic"]["tracks"]:
        tid = str(tmeta["track_id"])
        t_suite = json.loads(Path(tmeta["path"]).read_text(encoding="utf-8"))
        _, t_recs = evaluate_suite(
            agent,
            encoder,
            t_suite,
            decision_config=copy.deepcopy(dec_cfg),
            output_dir=None,
            save_trajectories=False,
            keep_online_state=False,
            prepare_env=None,
        )
        for rec, case in zip(t_recs, t_suite["cases"]):
            rec["category"] = case.get("category")
            rec["stage_tag"] = case.get("stage_tag")
            rec["track_id"] = tid
        cont_all_recs.extend(t_recs)
    cont_stage_dir = staging_arm_dir / "continual_dynamic"
    cont_stage_dir.mkdir(parents=True, exist_ok=True)
    write_json(cont_stage_dir / "staged_records.json", cont_all_recs)
    arm_eps["continual_dynamic"] = cont_all_recs

    _index_episodes_strict(arm_eps, suite_keys)
    ep_sha = {sk: sha256_file(staging_arm_dir / sk / "staged_records.json") for sk in suite_keys}
    # 恢复元数据严格不含任何分数/汇总（保持真正盲态直至全部 14 臂完成）
    staging_meta = {
        "manifest_sha256": manifest_sha,
        "arm_name": arm_name,
        "suite_keys": suite_keys,
        "runtime_env_fingerprint": runtime_env_fp,
        "staged_file_sha256": ep_sha,
        "episode_counts": {sk: len(arm_eps[sk]) for sk in suite_keys},
        "episode_failures_or_exceptions": 0,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    write_json(meta_path, staging_meta)
    print(
        f"[Step4] Staged {arm_name} (blind; eps={staging_meta['episode_counts']}, failures=0, wall={staging_meta['wall_seconds']:.1f}s)",
        flush=True,
    )
    return arm_eps, staging_meta


def _publish_all_arms_on_unblind(
    out_root: Path,
    arm_episodes: dict[str, dict[str, list[dict[str, Any]]]],
    arm_staging_meta: dict[str, dict[str, Any]],
) -> None:
    """全部 14 臂验证完成后，统一从封闭暂存发布至 published_arms/ 供后续独立审计。"""
    pub_root = out_root / "published_arms"
    pub_root.mkdir(parents=True, exist_ok=True)
    for arm_name, eps_map in arm_episodes.items():
        adir = pub_root / arm_name
        per_suite_reports: dict[str, Any] = {}
        ep_shas: dict[str, str] = {}
        for sk in ("iid_confirm_320", "continual_dynamic"):
            sdir = adir / sk
            sdir.mkdir(parents=True, exist_ok=True)
            recs = eps_map[sk]
            ep_p = sdir / "episodes.json"
            write_json(ep_p, recs)
            s_sum = summarize_records(recs)
            write_json(sdir / "summary.json", s_sum)
            per_suite_reports[sk] = s_sum
            ep_shas[sk] = sha256_file(ep_p)
        smeta = arm_staging_meta[arm_name]
        write_json(
            adir / "arm_meta.json",
            {
                "manifest_sha256": smeta["manifest_sha256"],
                "arm_name": arm_name,
                "suite_keys": smeta["suite_keys"],
                "runtime_env_fingerprint": smeta["runtime_env_fingerprint"],
                "episode_file_sha256": ep_shas,
                "episode_failures_or_exceptions": int(smeta.get("episode_failures_or_exceptions", 0)),
                "wall_seconds": float(smeta.get("wall_seconds", 0.0)),
                "per_suite_reports": per_suite_reports,
            },
        )


def _validate_all_arms_against_manifest(
    arm_episodes: dict[str, dict[str, list[dict[str, Any]]]],
    manifest: dict[str, Any],
) -> None:
    """在任何公开发布前，强制核验全部 14 臂的 (suite, case_id, seed) 键与 continual track_id 均严格对齐冻结场景清单。"""
    expected_arms = list(manifest["arms"].keys())
    missing_arms = [a for a in expected_arms if a not in arm_episodes]
    if missing_arms:
        raise RuntimeError(f"单次解盲保护：缺少未完成臂 {missing_arms}，禁止部分解盲或发布。")

    iid_obj = json.loads(Path(manifest["iid_confirm_320"]["path"]).read_text(encoding="utf-8"))
    expected_iid_keys = {("iid_confirm_320", str(c["case_id"]), int(c["seed"])) for c in iid_obj["cases"]}
    expected_cont_track_by_key: dict[tuple[str, str, int], str] = {}
    for tmeta in manifest["continual_dynamic"]["tracks"]:
        tid = str(tmeta["track_id"])
        tobj = json.loads(Path(tmeta["path"]).read_text(encoding="utf-8"))
        for c in tobj["cases"]:
            expected_cont_track_by_key[("continual_dynamic", str(c["case_id"]), int(c["seed"]))] = tid
    expected_cont_keys = set(expected_cont_track_by_key.keys())

    for arm_name in expected_arms:
        eps_map = arm_episodes[arm_name]
        iid_idx = _index_episodes_strict({"iid_confirm_320": eps_map["iid_confirm_320"]}, ["iid_confirm_320"])
        if set(iid_idx.keys()) != expected_iid_keys:
            only_arm = sorted(set(iid_idx.keys()) - expected_iid_keys)[:3]
            only_mf = sorted(expected_iid_keys - set(iid_idx.keys()))[:3]
            raise ValueError(
                f"Step 4 IID 键与冻结清单不一致（arm={arm_name}）：only_arm={only_arm}, only_manifest={only_mf}"
            )
        cont_idx = _index_episodes_strict({"continual_dynamic": eps_map["continual_dynamic"]}, ["continual_dynamic"])
        if set(cont_idx.keys()) != expected_cont_keys:
            only_arm = sorted(set(cont_idx.keys()) - expected_cont_keys)[:3]
            only_mf = sorted(expected_cont_keys - set(cont_idx.keys()))[:3]
            raise ValueError(
                f"Step 4 Continual 键与冻结清单不一致（arm={arm_name}）：only_arm={only_arm}, only_manifest={only_mf}"
            )
        for k, expected_tid in expected_cont_track_by_key.items():
            actual_tid = str(cont_idx[k].get("track_id", ""))
            if actual_tid != expected_tid:
                raise ValueError(
                    f"Step 4 Continual track_id 归属不一致（arm={arm_name}, key={k}）：{actual_tid!r} != {expected_tid!r}"
                )


def analyze_step4_confirmation_results(
    arm_episodes: dict[str, dict[str, list[dict[str, Any]]]],
    manifest: dict[str, Any],
    *,
    manifest_sha: str,
    runtime_env_fp: dict[str, Any],
) -> dict[str, Any]:
    """全部 14 臂完成后一次性解盲分析：生成主确证家族（Table 1）、支持性 Table 2、次要估计与 continual 轨级报告。"""
    _validate_all_arms_against_manifest(arm_episodes, manifest)
    expected_arms = list(manifest["arms"].keys())

    arm_summaries: dict[str, Any] = {}
    for arm_name in expected_arms:
        acfg = manifest["arms"][arm_name]
        iid_eps = arm_episodes[arm_name]["iid_confirm_320"]
        cont_eps = arm_episodes[arm_name]["continual_dynamic"]
        by_fam: dict[str, Any] = {}
        for fam in IID_MIXTURE_FAMILIES:
            fe = [e for e in iid_eps if e.get("category") == fam]
            if fe:
                by_fam[fam] = _summarize_episode_metrics(fe, include_iid_ci=True)
        by_track: dict[str, Any] = {}
        track_cf_vals: list[float] = []
        for tmeta in manifest["continual_dynamic"]["tracks"]:
            tid = str(tmeta["track_id"])
            te = [e for e in cont_eps if e.get("track_id") == tid]
            # 连续任务单轨与合并描述仅输出点估计（不附逐回合 CP/Wilson 区间）
            tm = _summarize_episode_metrics(te, include_iid_ci=False)
            by_track[tid] = tm
            track_cf_vals.append(float(tm["cf_sr"]))
        timing_iid = summarize_three_axis_timing({"iid_confirm_320": iid_eps}, ["iid_confirm_320"])["overall"]
        timing_cont = summarize_three_axis_timing({"continual_dynamic": cont_eps}, ["continual_dynamic"])["overall"]
        arm_summaries[arm_name] = {
            "config": acfg,
            "episode_failures_or_exceptions": 0,
            "iid_confirm_320": {
                **_summarize_episode_metrics(iid_eps, include_iid_ci=True),
                "timing": timing_iid,
                "per_family": by_fam,
            },
            "continual_dynamic_track_level": {
                "num_tracks": len(track_cf_vals),
                "num_episodes_total": len(cont_eps),
                "track_mean_cf_sr": float(np.mean(track_cf_vals)) if track_cf_vals else 0.0,
                "track_sd_cf_sr": float(np.std(track_cf_vals, ddof=1)) if len(track_cf_vals) > 1 else 0.0,
                "episode_pooled_point_estimates_only": _summarize_episode_metrics(cont_eps, include_iid_ci=False),
                "timing": timing_cont,
                "per_track": by_track,
            },
        }

    proto = manifest["preregistered_protocol"]

    # 1) Primary Confirmatory Family: Table 1 shared TD3, m=4, exact finite-sample FWER<=0.05 on n=320 IID
    p_cfg = proto["primary_confirmatory_family"]
    primary_rows = [
        _compute_iid_paired_contrast(
            cname,
            p_cfg["name"],
            arm_episodes[arm_a]["iid_confirm_320"],
            arm_episodes[arm_b]["iid_confirm_320"],
            min_meaningful_gain=float(p_cfg["practical_margin_cf_sr"]),
            boot_seed=20260401 + idx * 10,
        )
        for idx, (cname, arm_a, arm_b) in enumerate(p_cfg["contrasts"])
    ]
    _apply_exact_family_inference(
        primary_rows,
        alpha_zero=float(p_cfg["alpha_zero_holm_mcnemar"]),
        alpha_ci_total=float(p_cfg["alpha_ci_simultaneous_cp_total"]),
    )
    all_four_positive = all(bool(r["directional_positive_confirmed"]) for r in primary_rows)
    all_four_practical = all(r["verdict"] == "superior_practical" for r in primary_rows)

    # 2) Pre-registered Supportive Family: Table 2 native controllers, m=3, within-table family only
    t2_cfg = proto["supportive_table2_family"]
    table2_rows = [
        _compute_iid_paired_contrast(
            cname,
            t2_cfg["name"],
            arm_episodes[arm_a]["iid_confirm_320"],
            arm_episodes[arm_b]["iid_confirm_320"],
            min_meaningful_gain=float(t2_cfg["practical_margin_cf_sr"]),
            boot_seed=20260441 + idx * 10,
        )
        for idx, (cname, arm_a, arm_b) in enumerate(t2_cfg["contrasts"])
    ]
    _apply_exact_family_inference(
        table2_rows,
        alpha_zero=float(t2_cfg["within_table_alpha_zero"]),
        alpha_ci_total=float(t2_cfg["within_table_alpha_ci_total"]),
    )
    for r in table2_rows:
        r["inference_role"] = t2_cfg["inference_role"]
        r["directional_gate_from_table1_open"] = bool(all_four_positive)
    all_three_t2_positive = all(bool(r["directional_positive_confirmed"]) for r in table2_rows)

    # 3) Pre-registered Secondary Estimates (n=320 IID, non-confirmatory, no equivalence claims)
    sec_cfg = proto["secondary_estimates"]
    sec_t1_on = []
    for idx, (cname, arm_a, arm_b) in enumerate(sec_cfg["table1_same_shield_planner_secondary"]):
        row = _compute_iid_paired_contrast(
            cname,
            "table1_same_shield_planner_secondary",
            arm_episodes[arm_a]["iid_confirm_320"],
            arm_episodes[arm_b]["iid_confirm_320"],
            min_meaningful_gain=0.03,
            boot_seed=20260501 + idx * 10,
        )
        row["inference_role"] = "pre_registered_secondary_estimate_no_equivalence_claim"
        row["cadence_note"] = (
            f"{arm_a} ({manifest['arms'][arm_a]['replan_mode']}) vs {arm_b} ({manifest['arms'][arm_b]['replan_mode']})"
        )
        row["timing_a_iid"] = arm_summaries[arm_a]["iid_confirm_320"]["timing"]
        row["timing_b_iid"] = arm_summaries[arm_b]["iid_confirm_320"]["timing"]
        sec_t1_on.append(row)

    sec_t1_off = []
    for idx, (cname, arm_a, arm_b) in enumerate(sec_cfg["table1_unshielded_planner_reference"]):
        row = _compute_iid_paired_contrast(
            cname,
            "table1_unshielded_planner_reference",
            arm_episodes[arm_a]["iid_confirm_320"],
            arm_episodes[arm_b]["iid_confirm_320"],
            min_meaningful_gain=0.03,
            boot_seed=20260541 + idx * 10,
        )
        row["inference_role"] = "pre_registered_secondary_reference_unshielded"
        sec_t1_off.append(row)

    sec_t2_cross = []
    for idx, (cname, arm_a, arm_b) in enumerate(sec_cfg["table2_cross_system_secondary"]):
        row = _compute_iid_paired_contrast(
            cname,
            "table2_cross_system_secondary",
            arm_episodes[arm_a]["iid_confirm_320"],
            arm_episodes[arm_b]["iid_confirm_320"],
            min_meaningful_gain=0.03,
            boot_seed=20260581 + idx * 10,
        )
        row["inference_role"] = "pre_registered_secondary_cross_system_not_planner_attribution"
        row["system_diff_note"] = (
            f"控制器差异：{manifest['arms'][arm_a]['controller_key']} vs {manifest['arms'][arm_b]['controller_key']}；"
            f"规划节奏差异：{manifest['arms'][arm_a]['replan_mode']} vs {manifest['arms'][arm_b]['replan_mode']}"
        )
        row["timing_a_iid"] = arm_summaries[arm_a]["iid_confirm_320"]["timing"]
        row["timing_b_iid"] = arm_summaries[arm_b]["iid_confirm_320"]["timing"]
        sec_t2_cross.append(row)

    # 4) Track-level Supportive Continual Analysis (10 independent tracks, never pooled into 320 IID)
    track_contrasts: dict[str, Any] = {}
    for idx, (cname, arm_a, arm_b) in enumerate(
        [*p_cfg["contrasts"], *t2_cfg["contrasts"], *sec_cfg["table1_same_shield_planner_secondary"]]
    ):
        track_contrasts[cname] = _compute_continual_track_contrast(
            cname,
            arm_episodes[arm_a]["continual_dynamic"],
            arm_episodes[arm_b]["continual_dynamic"],
            boot_seed=20260650 + idx * 10,
        )

    return {
        "benchmark": "step4_unblinded_independent_confirmation",
        "manifest_sha256": manifest_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "runtime_env_fingerprint": runtime_env_fp,
        "unblinded_once_all_14_arms_complete": True,
        "iid_realized_composition": {
            "num_episodes": int(manifest["iid_confirm_320"]["num_cases"]),
            "realized_family_counts": manifest["iid_confirm_320"]["realized_family_counts"],
            "realized_structured_subtypes": manifest["iid_confirm_320"]["realized_structured_subtypes"],
            "realized_ood_conditions": manifest["iid_confirm_320"]["realized_ood_conditions"],
        },
        "arm_summaries": arm_summaries,
        "primary_confirmatory_table1": {
            "family_name": p_cfg["name"],
            "n_iid": int(manifest["iid_confirm_320"]["num_cases"]),
            "family_fwer_alpha": FAMILY_FWER_ALPHA,
            "all_four_positive_confirmed": bool(all_four_positive),
            "all_four_practical_3pp_confirmed": bool(all_four_practical),
            "portability_verdict": (
                "confirmed_portable_across_all_4_planners_shared_td3"
                if all_four_positive
                else "not_all_4_planners_confirmed_positive"
            ),
            "contrasts": primary_rows,
        },
        "supportive_table2_native": {
            "family_name": t2_cfg["name"],
            "inference_role": t2_cfg["inference_role"],
            "directional_gate_from_table1_open": bool(all_four_positive),
            "all_three_within_table_positive": bool(all_three_t2_positive),
            "cross_table_coverage_caveat": t2_cfg["cross_table_coverage_caveat"],
            "contrasts": table2_rows,
        },
        "secondary_estimates_iid": {
            "interpretation_rules": sec_cfg["interpretation_rules"],
            "table1_same_shield_planner": sec_t1_on,
            "table1_unshielded_planner_reference": sec_t1_off,
            "table2_cross_system": sec_t2_cross,
        },
        "continual_track_level_supportive": {
            "num_tracks": int(manifest["continual_dynamic"]["num_tracks"]),
            "voyages_per_track": int(
                manifest["continual_dynamic"]["num_cases"] // max(1, int(manifest["continual_dynamic"]["num_tracks"]))
            ),
            "never_pooled_into_iid_mcnemar_cp": True,
            "episode_level_ci_suppressed": True,
            "contrasts": track_contrasts,
        },
    }


def run_step4_confirmation_benchmark(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    out_dir: str | Path = DEFAULT_STEP4_OUT_ROOT,
    arms: list[str] | None = None,
    device: str = "cuda",
    resume: bool = False,
    read_only_if_finalized: bool = False,
) -> dict[str, Any]:
    """核验冻结清单后在盲态暂存区运行全部 14 臂，全部完成后一次性解盲发布；已解盲目录默认拒绝重跑覆盖。"""
    manifest, verified_sha = verify_step4_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    out_root = project_path(out_dir)
    rep_path = out_root / "step4_confirmation_report.json"
    rep_sha_path = out_root / "step4_confirmation_report.sha256"
    pub_root = out_root / "published_arms"

    # 单次解盲闭环保护：一旦进入发布态（published_arms）或最终报告/SHA 已存在，绝不重评估覆盖；
    # 只读返回必须同时具备完整报告与匹配 SHA256。
    if rep_path.exists() or rep_sha_path.exists() or pub_root.exists():
        if read_only_if_finalized and rep_path.exists() and rep_sha_path.exists():
            recorded = rep_sha_path.read_text(encoding="utf-8").strip().split()[0].lower()
            actual_rep_sha = sha256_file(rep_path)
            if actual_rep_sha != recorded:
                raise RuntimeError(f"已解盲报告 SHA256 校验失败：{actual_rep_sha} != {recorded}")
            existing = json.loads(rep_path.read_text(encoding="utf-8"))
            if existing.get("manifest_sha256") != verified_sha:
                raise RuntimeError("已解盲报告的 manifest_sha256 与当前请求清单不一致")
            return existing
        raise RuntimeError(
            f"Step 4 目录已存在发布/解盲产物（report={rep_path.exists()}, sha={rep_sha_path.exists()}, "
            f"published_arms={pub_root.exists()}），禁止再次运行或覆盖；"
            "如需只读加载已完整签名的最终报告请显式传 read_only_if_finalized=True。"
        )

    dev = str(resolve_device(device))
    runtime_fp = collect_runtime_env_fingerprint(dev)
    out_root.mkdir(parents=True, exist_ok=True)
    staging_root = out_root / ".blind_staging"
    staging_root.mkdir(parents=True, exist_ok=True)

    all_arms = list(manifest["arms"].keys())
    run_arms = list(arms) if arms is not None else all_arms
    for a in run_arms:
        if a not in manifest["arms"]:
            raise ValueError(f"未在 Step 4 冻结清单中注册的实验臂：{a}")

    controller_cache: dict[str, tuple[Any, Any]] = {}
    arm_episodes: dict[str, dict[str, list[dict[str, Any]]]] = {}
    arm_staging_meta: dict[str, dict[str, Any]] = {}
    t_all0 = time.perf_counter()

    for arm_name in run_arms:
        acfg = manifest["arms"][arm_name]
        eps_map, smeta = _evaluate_one_confirm_arm(
            arm_name,
            acfg,
            manifest,
            staging_arm_dir=staging_root / arm_name,
            manifest_sha=verified_sha,
            device=dev,
            controller_cache=controller_cache,
            runtime_env_fp=runtime_fp,
            resume=resume,
        )
        arm_episodes[arm_name] = eps_map
        arm_staging_meta[arm_name] = smeta

    # 公开进度账本严格不含任何分数（仅列出已完成臂名、回合数与失败计数）
    staged_progress = {
        "status": "blind_staging_in_progress",
        "manifest_sha256": verified_sha,
        "runtime_env_fingerprint": runtime_fp,
        "completed_arms_in_this_call": sorted(arm_episodes.keys()),
        "episode_counts_by_arm": {a: arm_staging_meta[a]["episode_counts"] for a in sorted(arm_episodes.keys())},
        "total_failures_or_exceptions": int(sum(int(m["episode_failures_or_exceptions"]) for m in arm_staging_meta.values())),
        "unblinded": False,
    }
    write_json(out_root / "blind_progress.json", staged_progress)

    if arms is not None or set(arm_episodes.keys()) != set(all_arms):
        return {
            "status": "partial_arms_staged_blind",
            "completed_arms": sorted(arm_episodes.keys()),
            "remaining_arms": [a for a in all_arms if a not in arm_episodes],
            "episode_counts_by_arm": staged_progress["episode_counts_by_arm"],
            "total_failures_or_exceptions": staged_progress["total_failures_or_exceptions"],
            "wall_seconds": float(time.perf_counter() - t_all0),
        }

    # 先完成全 14 臂与冻结清单的逐键/轨标校验及完整统计分析（零公开写入），全部通过后再一次性发布并落盘报告
    _validate_all_arms_against_manifest(arm_episodes, manifest)
    report = analyze_step4_confirmation_results(
        arm_episodes,
        manifest,
        manifest_sha=verified_sha,
        runtime_env_fp=runtime_fp,
    )
    report["total_wall_seconds"] = float(time.perf_counter() - t_all0)
    _publish_all_arms_on_unblind(out_root, arm_episodes, arm_staging_meta)
    write_json(rep_path, report)
    rep_sha = sha256_file(rep_path)
    rep_sha_path.write_text(f"{rep_sha}  {rep_path.name}\n", encoding="utf-8")
    write_json(
        out_root / "blind_progress.json",
        {
            "status": "unblinded_finalized",
            "manifest_sha256": verified_sha,
            "report_sha256": rep_sha,
            "runtime_env_fingerprint": runtime_fp,
            "completed_arms": all_arms,
            "total_failures_or_exceptions": 0,
            "unblinded": True,
        },
    )
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="DPW-CoEvo Step 4 全新单次盲测独立确认套件（320 IID + 10×8 Continual）")
    parser.add_argument("--freeze-manifest", action="store_true", help="生成全新 400 例盲测场景并冻结清单与独立 SHA256")
    parser.add_argument("--run-all", action="store_true", help="核验冻结清单后运行全部 14 臂并一次性解盲")
    parser.add_argument("--expected-manifest-sha256", default="", help="--run-all 强制传入锁定 64 位 SHA256")
    parser.add_argument("--scene-root", default=DEFAULT_CONFIRM_SCENE_ROOT)
    parser.add_argument("--out-dir", default=DEFAULT_STEP4_OUT_ROOT)
    parser.add_argument("--arms", nargs="*", default=None, help="可选仅盲态暂存指定臂（不解盲、不公开分数）")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--read-only-if-finalized", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    mp = project_path(args.out_dir) / "step4_confirmation_manifest.json"
    if args.freeze_manifest:
        mpath, msha = generate_and_freeze_step4_manifest(
            args.out_dir,
            scene_root=args.scene_root,
            smoke=args.smoke,
        )
        print(f"[Step4] 冻结盲测确认清单已生成：{mpath}", flush=True)
        print(f"[Step4] 独立清单 SHA256：{msha}", flush=True)
        return

    if args.run_all:
        if not args.expected_manifest_sha256:
            parser.error("--run-all 必须显式传入 --expected-manifest-sha256 <经审查清单SHA256>")
        rep = run_step4_confirmation_benchmark(
            mp,
            expected_manifest_sha256=args.expected_manifest_sha256,
            out_dir=args.out_dir,
            arms=args.arms,
            device=args.device,
            resume=args.resume,
            read_only_if_finalized=args.read_only_if_finalized,
        )
        if rep.get("status") == "partial_arms_staged_blind":
            print(f"[Step4] 已盲态暂存部分臂（无分数公开、未解盲）：{rep}", flush=True)
            return
        p1 = rep["primary_confirmatory_table1"]
        t2 = rep["supportive_table2_native"]
        print(
            f"\n[Step4 CONFIRMATION DONE] wall={rep['total_wall_seconds']:.1f}s | "
            f"Table1 portability={p1['portability_verdict']} (all4_pos={p1['all_four_positive_confirmed']}, "
            f"all4_3pp={p1['all_four_practical_3pp_confirmed']})",
            flush=True,
        )
        for r in p1["contrasts"]:
            ci = r["cf_sr_diff_family_exact_ci"]
            print(
                f"  [Primary T1] {r['name']}: diff={r['cf_sr_diff']*100:+.2f}pp "
                f"(+{r['b10_a_wins']}/-{r['b01_b_wins']}), famCI=[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]pp, "
                f"Holm_p={r['mcnemar_holm_p']:.3e}, verdict={r['verdict']}",
                flush=True,
            )
        for r in t2["contrasts"]:
            ci = r["cf_sr_diff_family_exact_ci"]
            print(
                f"  [Support T2] {r['name']}: diff={r['cf_sr_diff']*100:+.2f}pp "
                f"(+{r['b10_a_wins']}/-{r['b01_b_wins']}), t2CI=[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]pp, "
                f"Holm_p={r['mcnemar_holm_p']:.3e}, verdict={r['verdict']}",
                flush=True,
            )
        return

    parser.error("请显式指定 --freeze-manifest 或 --run-all")


if __name__ == "__main__":
    main()
