"""CoEvo v3 Phase 3B：全新未见单次盲测独立确证基准（confirm_v3_600k，320 IID + 10×8 连续轨，28 臂全矩阵）。

核心科学原则、公平边界与统计纪律（Antigravity + Codex 联合预注册设计）：
  1. 严格术语与零外挂原则：
     - 底层基于模型短时域滚动预测机制统一称为 **RH-MPR（Receding-Horizon Model Predictive Refinement）**，
       作为本方法内部模块通过内部 ON/OFF 消融验证；
     - 全部 7 个 Liu TVT 外部对比基线（SFF*、NAR4TSP、LKH-3、GA、POMO、AM、GRL-EF†）严格保持 100% 原生配置
       （各自原生微调 best.pt + 原生高层决策器，**绝不叠加 RH-MPR**）；其中 GRL-EF† 严格区分高层决策规划耗时
       `planning_seconds` 与因果冻结 t0 仿真重排耗时 `rollout_seconds`。
  2. 全新未见种子段与严格单次解盲：
     - 场景落盘至独立目录 `Results/shared_scenes/dynamic_v2_confirm_v3_600k/`，产物落盘至
       `Results/coevo_experiments/fair_v2/coevo_v3_phase3b_confirmation/`；
     - 8 个用途隔离的确定性 RNG 命名空间（主抽样 600000、IID reset 610000+、IID 海况 620000+、
       continual reset 650000+、continual 海况 660000+、structured 试采布局 610M+、structured 试采海况 620M+、
       detour 几何试采 630M+），全部实际消费种子（含所有试采拒绝种子）经程序强制核验两两不重叠，
       且与 `DYNAMIC_SEED_RANGES`、`holdout50k`、`step3b_probe`、`confirm400k`、`phase2a/xdiag` 严格零重叠；
     - 320 例未见 IID 航次以冻结主种子 600000 按混合概率 `100:30:30:30:30:100` 一次性独立抽取，族内均匀抽子类，
       严禁依据实现计数重抽；10 条未见 continual track × 8 连续航次（80 例）严格隔离，仅在独立轨级（n=10）作支持性分析；
     - 封闭盲态暂存 `.blind_staging/` + 抗符号链接/全例键对齐核验 `--resume` + 全部 28 臂完成后一次性解盲发布
       `published_arms/` 与 `phase3b_confirmation_report.json`（及 `.sha256`），发布后默认拒绝覆盖重跑。
  3. 完整 28 臂正交矩阵（7 外部原生 + 21 内部跨 3 配对训练种子）：
     - 7 外部原生基线：`ext_sff, ext_nar4tsp, ext_lkh3, ext_ga, ext_pomo, ext_am, ext_grl_ef`（均 RH-MPR OFF）；
     - 主方法（3 种子）：`coevo_ecs_cfm_on_s{0,1,2}`（`coevo_ecs` + 冻结 `CFM_step0` + `RH-MPR ON`）；
     - 内部 RH-MPR 消融（3 种子）：`coevo_ecs_cfm_off_s{0,1,2}`；
     - 内部 ECS 奖励消融（6 臂）：`scheme_b_cfm_on_s{0,1,2}` 与 `scheme_b_cfm_off_s{0,1,2}`；
     - Decision→Control × Deploy-Planner 2×2 交互矩阵（补齐其余 3 格 × 3 种子 = 9 臂，均 RH-MPR ON）：
       `coevo_ecs_nn_on_s{0,1,2}`（Train=CFM, Deploy=NN）、
       `nn_ecs_cfm_on_s{0,1,2}`（Train=NN, Deploy=CFM）、
       `nn_ecs_nn_on_s{0,1,2}`（Train=NN, Deploy=NN）。
  4. 严格分层的多重比较控制与层级分析单位（绝不将 3×320 伪池化为 960 独立样本）：
     - 主确证家族（仅外部前三强，m=3，320 IID，全局有限样本 FWER <= 0.05）：
       `coevo_ecs_cfm_on_s0` 对照 `{ext_sff, ext_nar4tsp, ext_lkh3}`，采用精确 Holm-McNemar（alpha_zero=0.025）+
       族内同步精确 Clopper-Pearson 联合区间（alpha_ci=0.025/3）+ 8 态对称判定（实用门槛 +3.0 pp）；
     - 次要外部家族（其余 4 原生基线，m=4，独立表内口径，不与主家族混用联合覆盖）：
       `coevo_ecs_cfm_on_s0` 对照 `{ext_ga, ext_pomo, ext_am, ext_grl_ef}`；
     - 次要内部消融家族（canonical seed=0，m=6，独立表内口径）+ 2×2 交互分解；
     - 跨训练种子稳健性汇总（独立样本单位严格为训练种子 n=3：报逐种子明细、种子级均值±标准差与 [min, max]）；
     - 连续部署支持性分析（独立样本单位严格为连续轨 n=10：绝不并入逐回合 McNemar/CP）；
     - 所有配对对照均同时报告 `both_success` 与 `both_cf_success` 效率差（PL/PT/EC/Sm + 描述性 Bootstrap 95% CI）与三轴耗时。
"""

from __future__ import annotations

import argparse
import copy
from functools import partial
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from Decision.coevo.selector import clear_model_cache
from Decision.geometry import ReferencePlanner
from Env.domain_evolution import (
    DYNAMIC_OOD_CONDITIONS,
    make_dynamic_ocean_spec,
    make_dynamic_ood_spec,
)
from Env.env import ENV_PHYSICS_VERSION
from evaluator import evaluate_suite, summarize_records
from experiments.coevo_benchmark.eval_coevo import ShieldedControlAgent, make_coevo_decision_config
from experiments.coevo_benchmark.run_phase3a_multiseed_train import (
    DEFAULT_PHASE3A_OUT_ROOT,
    PHASE3A_CORE_DEPENDENCY_FILES,
    PHASE3A_SEEDS,
)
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
    LEAN_SHIELD_CONFIG,
    collect_runtime_env_fingerprint,
    paired_bootstrap_ci,
    summarize_three_axis_timing,
)
from experiments.coevo_benchmark.run_step3b_capability_probe import _collect_holdout50k_excluded_seeds
from experiments.coevo_benchmark.run_step4_confirmation import (
    CONTINUAL_TRACK_PLAN,
    DEFAULT_STEP4_OUT_ROOT,
    IID_MIXTURE_FAMILIES,
    IID_MIXTURE_WEIGHTS,
    STRUCTURED_SUBTYPES,
    _apply_exact_family_inference,
    _collect_step3b_excluded_seeds,
    _compute_env_overrides,
    _exact_sign_test_two_sided,
)
from experiments.dynamic_benchmark.run_baselines import (
    LIU_ROLLOUT_STRATEGY,
    _bind_causal_grlef_ranker,
    build_baseline_decision_config,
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

DEFAULT_CONFIRM_V3_SCENE_ROOT = "Results/shared_scenes/dynamic_v2_confirm_v3_600k"
DEFAULT_PHASE3B_OUT_ROOT = "Results/coevo_experiments/fair_v2/coevo_v3_phase3b_confirmation"
DEFAULT_FT_BASELINES_ROOT = "Results/dynamic_v2_nowall_baselines/finetune/TD3/pi1_external_baseline"

EXPECTED_PHASE3A_MANIFEST_SHA256 = "ad1a962b1be26ae048fda61c6e465ec21748baab21bccb5940a6c4762571578e"
EXPECTED_PHASE3A_REPORT_SHA256 = "5521595aaee9f13678165949ad878b96894b57d34b45d8652431f670ffe6af99"

# 8 个严格用途隔离的全新确定性 RNG 命名空间（与所有历史种子段完全不相交）
CONFIRM_V3_IID_DRAW_SEED = 600000
CONFIRM_V3_IID_RESET_SEED_BASE = 610000
CONFIRM_V3_IID_OCEAN_SEED_BASE = 620000
CONFIRM_V3_CONTINUAL_RESET_SEED_BASE = 650000
CONFIRM_V3_CONTINUAL_OCEAN_SEED_BASE = 660000
CONFIRM_V3_STRUCTURED_LAYOUT_SEED_BASE = 610_000_000
CONFIRM_V3_STRUCTURED_OCEAN_SEED_BASE = 620_000_000
CONFIRM_V3_DETOUR_ATTEMPT_SEED_BASE = 630_000_000

CONFIRM_V3_IID_NUM_EPISODES = 320
CONFIRM_V3_CONTINUAL_NUM_TRACKS = 10
CONFIRM_V3_CONTINUAL_VOYAGES_PER_TRACK = 8

# 冻结的 RH-MPR（基于模型短时域滚动预测机制）超参（与 dev 验证一致，零未见集调参）
FROZEN_RH_MPR_CONFIG: dict[str, Any] = copy.deepcopy(LEAN_SHIELD_CONFIG)

# 7 个原生外部对比基线定义（100% 原生，绝不叠加 RH-MPR）
EXTERNAL_BASELINE_SPECS: tuple[dict[str, str], ...] = (
    {"arm_name": "ext_sff", "method_name": "SFF*", "ft_dir": "ft_sff_full", "ckpt_key": "ft_sff_best"},
    {"arm_name": "ext_nar4tsp", "method_name": "NAR4TSP", "ft_dir": "ft_nar4tsp_full", "ckpt_key": "ft_nar4tsp_best"},
    {"arm_name": "ext_lkh3", "method_name": "LKH-3", "ft_dir": "ft_lkh3_full", "ckpt_key": "ft_lkh3_best"},
    {"arm_name": "ext_ga", "method_name": "GA", "ft_dir": "ft_ga_full", "ckpt_key": "ft_ga_best"},
    {"arm_name": "ext_pomo", "method_name": "POMO", "ft_dir": "ft_pomo_full", "ckpt_key": "ft_pomo_best"},
    {"arm_name": "ext_am", "method_name": "AM", "ft_dir": "ft_am_full", "ckpt_key": "ft_am_best"},
    {"arm_name": "ext_grl_ef", "method_name": "GRL-EF†", "ft_dir": "ft_grl_ef_full", "ckpt_key": "ft_grl_ef_best"},
)

# 7 组内部配置模板 × 3 训练种子 = 21 个内部臂
INTERNAL_GROUP_SPECS: tuple[dict[str, Any], ...] = (
    {
        "group_name": "coevo_ecs_cfm_on",
        "phase3a_arm": "coevo_ecs",
        "deploy_planner": "CFM_step0",
        "enable_rh_mpr": True,
        "train_planner_label": "CFM",
        "deploy_planner_label": "CFM",
        "description": "主方法：coevo_ecs 控制器 + 冻结 CFM_step0 闭环路由 + RH-MPR ON（H=4/hold=1）",
    },
    {
        "group_name": "coevo_ecs_cfm_off",
        "phase3a_arm": "coevo_ecs",
        "deploy_planner": "CFM_step0",
        "enable_rh_mpr": False,
        "train_planner_label": "CFM",
        "deploy_planner_label": "CFM",
        "description": "内部 RH-MPR 消融：coevo_ecs 控制器 + 冻结 CFM_step0 闭环路由 + RH-MPR OFF",
    },
    {
        "group_name": "scheme_b_cfm_on",
        "phase3a_arm": "ctrl_scheme_b",
        "deploy_planner": "CFM_step0",
        "enable_rh_mpr": True,
        "train_planner_label": "CFM",
        "deploy_planner_label": "CFM",
        "description": "内部 ECS 奖励消融（RH-MPR ON）：ctrl_scheme_b 控制器 + 冻结 CFM_step0 + RH-MPR ON",
    },
    {
        "group_name": "scheme_b_cfm_off",
        "phase3a_arm": "ctrl_scheme_b",
        "deploy_planner": "CFM_step0",
        "enable_rh_mpr": False,
        "train_planner_label": "CFM",
        "deploy_planner_label": "CFM",
        "description": "内部 ECS 奖励消融（RH-MPR OFF）：ctrl_scheme_b 控制器 + 冻结 CFM_step0 + RH-MPR OFF",
    },
    {
        "group_name": "coevo_ecs_nn_on",
        "phase3a_arm": "coevo_ecs",
        "deploy_planner": "NN",
        "enable_rh_mpr": True,
        "train_planner_label": "CFM",
        "deploy_planner_label": "NN",
        "description": "2×2 交互格 (Train=CFM, Deploy=NN)：coevo_ecs 控制器 + 原生最近邻 + RH-MPR ON",
    },
    {
        "group_name": "nn_ecs_cfm_on",
        "phase3a_arm": "nn_ecs",
        "deploy_planner": "CFM_step0",
        "enable_rh_mpr": True,
        "train_planner_label": "NN",
        "deploy_planner_label": "CFM",
        "description": "2×2 交互格 (Train=NN, Deploy=CFM)：nn_ecs 控制器 + 冻结 CFM_step0 + RH-MPR ON",
    },
    {
        "group_name": "nn_ecs_nn_on",
        "phase3a_arm": "nn_ecs",
        "deploy_planner": "NN",
        "enable_rh_mpr": True,
        "train_planner_label": "NN",
        "deploy_planner_label": "NN",
        "description": "2×2 交互格 (Train=NN, Deploy=NN)：nn_ecs 控制器 + 原生最近邻 + RH-MPR ON",
    },
)

# 2 组对称 latest.pt (@1M 步) 敏感性配置 × 3 训练种子 = 6 个敏感性臂（严格位于主确证家族之外，透明缓解 val_dynamic_8 选模方差，如 coevo_ecs s1 best@0）
LATEST1M_SENSITIVITY_GROUP_SPECS: tuple[dict[str, Any], ...] = (
    {
        "group_name": "coevo_ecs_cfm_on_latest",
        "phase3a_arm": "coevo_ecs",
        "deploy_planner": "CFM_step0",
        "enable_rh_mpr": True,
        "checkpoint_variant": "latest",
        "description": "1M 末点敏感性（对称全3种子）：coevo_ecs latest.pt(@1M) + 冻结 CFM_step0 + RH-MPR ON",
    },
    {
        "group_name": "nn_ecs_cfm_on_latest",
        "phase3a_arm": "nn_ecs",
        "deploy_planner": "CFM_step0",
        "enable_rh_mpr": True,
        "checkpoint_variant": "latest",
        "description": "1M 末点敏感性（对称全3种子）：nn_ecs latest.pt(@1M) + 冻结 CFM_step0 + RH-MPR ON",
    },
)

PHASE3B_CORE_DEPENDENCY_FILES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *PHASE3A_CORE_DEPENDENCY_FILES,
            "experiments/dynamic_benchmark/suites.py",
            "experiments/coevo_benchmark/run_step3b_capability_probe.py",
            "experiments/coevo_benchmark/run_step4_confirmation.py",
            "experiments/coevo_benchmark/run_phase3b_confirmation.py",
        )
    )
)


def build_phase3b_arm_registry(seeds: tuple[int, ...] = PHASE3A_SEEDS) -> dict[str, dict[str, Any]]:
    """构建 Phase 3B 全部 34 臂注册表（7 外部原生 + 21 内部 best.pt + 6 对称 latest.pt@1M 敏感性）。"""
    arms: dict[str, dict[str, Any]] = {}
    for ext in EXTERNAL_BASELINE_SPECS:
        arms[ext["arm_name"]] = {
            "arm_role": "native_external_baseline",
            "method_name": ext["method_name"],
            "planner": ext["method_name"],
            "controller_key": ext["ckpt_key"],
            "checkpoint_variant": "best",
            "replan_mode": "open_loop",
            "enable_rh_mpr": False,
            "training_seed": 0,
            "description": f"原生外部对比基线 {ext['method_name']}（自带微调 best.pt + 原生开环规划器，RH-MPR OFF）",
        }
    for grp in INTERNAL_GROUP_SPECS:
        for sd in seeds:
            aname = f"{grp['group_name']}_s{int(sd)}"
            arms[aname] = {
                "arm_role": "internal_method_or_ablation",
                "group_name": grp["group_name"],
                "phase3a_arm": grp["phase3a_arm"],
                "training_seed": int(sd),
                "planner": grp["deploy_planner"],
                "controller_key": f"p3a_{grp['phase3a_arm']}_s{int(sd)}_best",
                "checkpoint_variant": "best",
                "replan_mode": "closed_loop" if grp["deploy_planner"] == "CFM_step0" else "native_nearest",
                "enable_rh_mpr": bool(grp["enable_rh_mpr"]),
                "train_planner_label": grp["train_planner_label"],
                "deploy_planner_label": grp["deploy_planner_label"],
                **(copy.deepcopy(FROZEN_RH_MPR_CONFIG) if grp["enable_rh_mpr"] else {}),
                "description": f"{grp['description']} [seed={int(sd)}]",
            }
    for grp in LATEST1M_SENSITIVITY_GROUP_SPECS:
        for sd in seeds:
            aname = f"{grp['group_name']}_s{int(sd)}"
            arms[aname] = {
                "arm_role": "internal_latest1m_sensitivity",
                "group_name": grp["group_name"],
                "phase3a_arm": grp["phase3a_arm"],
                "training_seed": int(sd),
                "planner": grp["deploy_planner"],
                "controller_key": f"p3a_{grp['phase3a_arm']}_s{int(sd)}_latest",
                "checkpoint_variant": "latest",
                "replan_mode": "closed_loop",
                "enable_rh_mpr": True,
                **copy.deepcopy(FROZEN_RH_MPR_CONFIG),
                "description": f"{grp['description']} [seed={int(sd)}]",
            }
    return arms


PHASE3B_CONFIRMATION_PROTOCOL: dict[str, Any] = {
    "scope_statement": (
        "CoEvo v3 Phase 3B 为全新未见单次盲测独立确证基准（dynamic_v2_confirm_v3_600k），总计 400 航次/臂 × 34 臂 "
        "（7 外部原生 + 21 核心内部 best.pt + 6 对称 latest.pt@1M 敏感性）= 13,600 未见航次，"
        "严格分离为 320 个 IID 混合抽样独立确证航次（exact finite-sample FWER<=0.05 推断）与 "
        "10 条全新 continual track × 8 航次（80 例，独立轨级支持性分析，绝不并入逐回合 McNemar/CP）。"
        "全部 7 个外部对比基线严格保持 100% 原生（零 RH-MPR）；RH-MPR 作为本方法内部基于模型短时域滚动预测模块，"
        "仅在内部 ON/OFF 消融与 2×2 训练/部署路由交互矩阵中评估。"
    ),
    "terminology_convention": (
        "底层基于模型模块统一称为 Event-Triggered Receding-Horizon Model Predictive Refinement (RH-MPR) / "
        "Hybrid Model-Free–Model-Based Low-Level Control。"
    ),
    "iid_sampling_design": {
        "draw_rng_seed": CONFIRM_V3_IID_DRAW_SEED,
        "purpose_separated_rng_bases": {
            "draw_schedule": CONFIRM_V3_IID_DRAW_SEED,
            "iid_env_reset": CONFIRM_V3_IID_RESET_SEED_BASE,
            "iid_ocean": CONFIRM_V3_IID_OCEAN_SEED_BASE,
            "structured_trial_layout": CONFIRM_V3_STRUCTURED_LAYOUT_SEED_BASE,
            "structured_trial_ocean": CONFIRM_V3_STRUCTURED_OCEAN_SEED_BASE,
            "structured_detour_attempt": CONFIRM_V3_DETOUR_ATTEMPT_SEED_BASE,
            "continual_env_reset": CONFIRM_V3_CONTINUAL_RESET_SEED_BASE,
            "continual_ocean": CONFIRM_V3_CONTINUAL_OCEAN_SEED_BASE,
        },
        "num_iid_episodes": CONFIRM_V3_IID_NUM_EPISODES,
        "family_weights": dict(IID_MIXTURE_WEIGHTS),
        "structured_subtype_distribution": "uniform_over_order_turn_detour",
        "ood_subtype_distribution": "uniform_over_10_DYNAMIC_OOD_CONDITIONS",
        "no_posthoc_resampling": True,
        "estimand": "在预注册 6 族混合分布 P_mix（权重 100:30:30:30:30:100）下的总体配对 CF-SR 期望差 Δ_mix。",
    },
    "continual_supportive_design": {
        "num_tracks": CONFIRM_V3_CONTINUAL_NUM_TRACKS,
        "voyages_per_track": CONFIRM_V3_CONTINUAL_VOYAGES_PER_TRACK,
        "analysis_unit": "independent_track (n=10)",
        "never_pooled_into_episode_mcnemar_cp": True,
        "episode_level_ci_suppressed": True,
    },
    "primary_confirmatory_family": {
        "name": "primary_vs_native_external_big3",
        "dataset": "iid_confirm_320 (n=320 IID)",
        "canonical_seed": 0,
        "contrasts": [
            ["primary_vs_ext_sff", "coevo_ecs_cfm_on_s0", "ext_sff"],
            ["primary_vs_ext_nar4tsp", "coevo_ecs_cfm_on_s0", "ext_nar4tsp"],
            ["primary_vs_ext_lkh3", "coevo_ecs_cfm_on_s0", "ext_lkh3"],
        ],
        "family_size_m": 3,
        "family_fwer_alpha": FAMILY_FWER_ALPHA,
        "alpha_zero_holm_mcnemar": FAMILY_ALPHA_ZERO,
        "alpha_ci_simultaneous_cp_total": FAMILY_ALPHA_CI,
        "practical_margin_cf_sr": 0.03,
        "confirmation_rule": (
            "仅当主确证家族 m=3（coevo_ecs_cfm_on_s0 对照 3 个原生外部前三强基线 SFF*/NAR4TSP/LKH-3）"
            "在全局有限样本 FWER<=0.05（Holm-McNemar alpha_zero=0.025 + 同步精确 CP alpha_ci=0.025/3）下全部确立正向，"
            "才宣称主方法在全新未见基准上超越原生外部前三强；每组单独报告 +3.0 pp 8 态实用效应判定与 both_success / both_cf_success 效率。"
        ),
    },
    "secondary_external_family": {
        "name": "secondary_vs_native_external_remaining4",
        "dataset": "iid_confirm_320 (n=320 IID)",
        "inference_role": "pre_registered_secondary_within_family_only",
        "contrasts": [
            ["secondary_vs_ext_ga", "coevo_ecs_cfm_on_s0", "ext_ga"],
            ["secondary_vs_ext_pomo", "coevo_ecs_cfm_on_s0", "ext_pomo"],
            ["secondary_vs_ext_am", "coevo_ecs_cfm_on_s0", "ext_am"],
            ["secondary_vs_ext_grl_ef", "coevo_ecs_cfm_on_s0", "ext_grl_ef"],
        ],
        "family_size_m": 4,
        "within_family_alpha_zero": FAMILY_ALPHA_ZERO,
        "within_family_alpha_ci_total": FAMILY_ALPHA_CI,
        "practical_margin_cf_sr": 0.03,
        "scope_caveat": "仅在次要外部家族（m=4）内独立解读，不与主确证家族混用跨表联合区间覆盖。",
    },
    "secondary_internal_ablation_family": {
        "name": "secondary_internal_ablations_seed0",
        "dataset": "iid_confirm_320 (n=320 IID)",
        "inference_role": "pre_registered_secondary_internal_ablation_within_family_only",
        "contrasts": [
            ["ablation_rh_mpr_on_vs_off", "coevo_ecs_cfm_on_s0", "coevo_ecs_cfm_off_s0"],
            ["ablation_ecs_vs_scheme_b_on", "coevo_ecs_cfm_on_s0", "scheme_b_cfm_on_s0"],
            ["ablation_ecs_vs_scheme_b_off", "coevo_ecs_cfm_off_s0", "scheme_b_cfm_off_s0"],
            ["ablation_deploy_cfm_vs_nn", "coevo_ecs_cfm_on_s0", "coevo_ecs_nn_on_s0"],
            ["ablation_train_cfm_vs_nn_under_cfm", "coevo_ecs_cfm_on_s0", "nn_ecs_cfm_on_s0"],
            ["ablation_full_vs_nn_nn", "coevo_ecs_cfm_on_s0", "nn_ecs_nn_on_s0"],
        ],
        "family_size_m": 6,
        "within_family_alpha_zero": FAMILY_ALPHA_ZERO,
        "within_family_alpha_ci_total": FAMILY_ALPHA_CI,
        "practical_margin_cf_sr": 0.03,
        "scope_caveat": "仅在次要内部消融家族（m=6）内独立解读；另附 2×2 (Train-Planner × Deploy-Planner) 交互分解与 n=3 跨种子稳健性。",
    },
    "cross_seed_robustness_policy": {
        "analysis_unit": "training_seed (n=3 paired fine-tuning seeds on shared Stage 1 pretrain_base)",
        "never_pool_3x320_as_960_iid": True,
        "reports": "逐种子明细 (s0, s1, s2)、种子级 mean ± sd 与 [min, max]，以及全部内部组与外部基线的逐种子配对差。",
        "latest1m_symmetric_sensitivity": (
            "因 coevo_ecs seed_1 在 val_dynamic_8(30) 上平分选得 best@0（等价于 Stage 1 pretrain_base），"
            "预注册对称纳入 coevo_ecs 与 nn_ecs 全部 3 种子的 latest.pt(@1M 实训末点) 敏感性臂（严格位于主确证家族外，不挑单种子）。"
        ),
    },
    "grl_ef_timing_policy": (
        "GRL-EF† 的 planning_seconds（IT/ep、IT/dec）仅计高层决策规划耗时（三点 Simpson 边矩阵 + GAT-POMO 前向解码），"
        "因果冻结 t0 仿真重排耗时单独记录于 rollout_rerank_ep_mean_ms。"
    ),
    "zero_branching_guarantee": (
        "全零 OOD 标签、场景族或途径点数分支；零全图流场作弊（除原生外部基线 GRL-EF† 按原论文冻结 t0 流场）；"
        "零 env.fork 生产推理（除原生外部基线 GRL-EF†）；零未见确证集调参。"
    ),
}


def _collect_confirm400k_excluded_seeds(step4_out_root: str | Path = DEFAULT_STEP4_OUT_ROOT) -> set[int]:
    """汇总 Step 4 confirm400k 消费过的全部种子（含所有试采种子与连续轨种子）。"""
    out: set[int] = set()
    root = project_path(step4_out_root)
    mp = root / "step4_confirmation_manifest.json"
    if not mp.exists():
        # 即使 manifest 不存在，也将 confirm400k 的固定段纳入静态保留区
        out.add(400000)
        out.update(range(410000, 411000))
        out.update(range(420000, 421000))
        out.update(range(450000, 452000))
        out.update(range(460000, 462000))
        return out
    mf = json.loads(mp.read_text(encoding="utf-8"))
    audit = mf.get("rng_stream_audit") or {}
    if "draw_schedule_rng_seed" in audit:
        out.add(int(audit["draw_schedule_rng_seed"]))
    for key in (
        "iid_env_reset_seed_range",
        "iid_ocean_seed_range",
        "continual_env_reset_seed_range",
        "continual_ocean_seed_range",
    ):
        rng = audit.get(key)
        if isinstance(rng, list) and len(rng) == 2:
            out.update(range(int(rng[0]), int(rng[1]) + 1))
    for key in (
        "structured_trial_layout_selected",
        "structured_trial_ocean_selected",
        "structured_detour_attempt_selected",
    ):
        for v in audit.get(key) or []:
            out.add(int(v))
    # 同步纳入 410M/420M/430M 已使用槽位区间（draw_idx < 400 × 1000）
    iid_meta = mf.get("iid_confirm_320") or {}
    for item in iid_meta.get("draw_schedule") or []:
        for v in (item.get("rng_seeds") or {}).values():
            out.add(int(v))
    return out


def _collect_phase2a_xdiag_excluded_seeds() -> set[int]:
    """保留 Phase 2A 闭环收集（80k-89k）与 X-Diag 路由杠杆（73k）曾用种子段。"""
    out: set[int] = set()
    out.update(range(73000, 74000))
    out.update(range(80000, 90000))
    return out


def _build_v3_detour_case(
    draw_idx: int,
    env_reset_seed: int,
    ocean_rng_seed: int,
    base_task: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """用途隔离 RNG（630M+）版本的复合岛绕行场景构造器（几何标准与 dynamic_v2 / confirm400k 100% 一致）。"""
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
        att_seed = CONFIRM_V3_DETOUR_ATTEMPT_SEED_BASE + int(draw_idx) * 1000 + attempt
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
            f"v3iid_{draw_idx:03d}_structured_detour_seed_{int(env_reset_seed)}",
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

    raise RuntimeError(f"未能为 confirm_v3_600k detour 槽位 draw_idx={draw_idx} 生成满足几何条件的动态复合岛场景")


def _build_v3_structured_case(
    draw_idx: int,
    env_reset_seed: int,
    ocean_rng_seed: int,
    subtype: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """按严格用途隔离 RNG（610M+/620M+/630M+）生成单个结构化动态场景（order / turn / detour）。"""
    base_task = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)

    if subtype == "order":
        tried_layout: list[int] = []
        tried_ocean: list[int] = []
        for trial in range(500):
            cand_layout = CONFIRM_V3_STRUCTURED_LAYOUT_SEED_BASE + int(draw_idx) * 1000 + trial
            cand_ocean = CONFIRM_V3_STRUCTURED_OCEAN_SEED_BASE + int(draw_idx) * 1000 + trial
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
                            "case_id": f"v3iid_{draw_idx:03d}_structured_order_seed_{int(env_reset_seed)}",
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
        raise RuntimeError(f"未能筛选出满足条件的 confirm_v3_600k order 场景：draw_idx={draw_idx}")

    if subtype == "turn":
        tried_layout = []
        tried_ocean = []
        for trial in range(500):
            cand_layout = CONFIRM_V3_STRUCTURED_LAYOUT_SEED_BASE + int(draw_idx) * 1000 + trial
            cand_ocean = CONFIRM_V3_STRUCTURED_OCEAN_SEED_BASE + int(draw_idx) * 1000 + trial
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
                            "case_id": f"v3iid_{draw_idx:03d}_structured_turn_seed_{int(env_reset_seed)}",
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
        raise RuntimeError(f"未能筛选出满足条件的 confirm_v3_600k turn 场景：draw_idx={draw_idx}")

    if subtype == "detour":
        return _build_v3_detour_case(draw_idx, env_reset_seed, ocean_rng_seed, base_task)

    raise ValueError(f"未知 structured 子类：{subtype}")


def _build_v3_single_iid_case(
    draw_idx: int,
    env_reset_seed: int,
    ocean_rng_seed: int,
    family: str,
    subtype: str,
    base_env: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """按冻结 (draw_idx, env_reset_seed, ocean_rng_seed, family, subtype) 生成单条 confirm_v3_600k IID 用例。"""
    if family == "random_dynamic_8":
        cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
        cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(
            rng=np.random.default_rng(int(ocean_rng_seed)), moving_obstacle_fraction=0.5
        )
        ov = _compute_env_overrides(base_env, cfg["env"])
        case = _snapshot_env_case(
            cfg,
            int(env_reset_seed),
            f"v3iid_{draw_idx:03d}_random8_seed_{int(env_reset_seed)}",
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
        return _build_v3_structured_case(draw_idx, env_reset_seed, ocean_rng_seed, subtype)

    if family in ("scale_dynamic_10", "scale_dynamic_12", "scale_dynamic_15"):
        n_wp, m_steps = {
            "scale_dynamic_10": (10, 2400),
            "scale_dynamic_12": (12, 2800),
            "scale_dynamic_15": (15, 3400),
        }[family]
        cfg = make_dynamic_patrol_task(num_waypoints=n_wp, max_steps=m_steps)
        cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(
            rng=np.random.default_rng(int(ocean_rng_seed)), moving_obstacle_fraction=0.5
        )
        ov = _compute_env_overrides(base_env, cfg["env"])
        case = _snapshot_env_case(
            cfg,
            int(env_reset_seed),
            f"v3iid_{draw_idx:03d}_scale{n_wp}_seed_{int(env_reset_seed)}",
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
            f"v3iid_{draw_idx:03d}_ood_{cond}_seed_{int(env_reset_seed)}",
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


def generate_confirm_v3_scenes(
    scene_root: str | Path = DEFAULT_CONFIRM_V3_SCENE_ROOT,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """生成 Phase 3B 全新未见盲测场景（confirm_v3_600k：320 IID + 10×8 连续轨）并审计全部 8 类 RNG 流零重叠。"""
    root = project_path(scene_root)
    root.mkdir(parents=True, exist_ok=True)
    n_iid = 8 if smoke else CONFIRM_V3_IID_NUM_EPISODES
    n_tracks = 2 if smoke else CONFIRM_V3_CONTINUAL_NUM_TRACKS
    track_plan = CONTINUAL_TRACK_PLAN[:2] if smoke else CONTINUAL_TRACK_PLAN

    draw_rng = np.random.default_rng(CONFIRM_V3_IID_DRAW_SEED)
    fam_names = list(IID_MIXTURE_FAMILIES)
    probs = np.array([IID_MIXTURE_WEIGHTS[f] for f in fam_names], dtype=np.float64)
    probs = probs / np.sum(probs)

    base_task_iid = make_dynamic_patrol_task(num_waypoints=8, max_steps=40 if smoke else 2000)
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
        env_reset_seed = CONFIRM_V3_IID_RESET_SEED_BASE + draw_idx
        ocean_rng_seed = CONFIRM_V3_IID_OCEAN_SEED_BASE + draw_idx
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

        case, rng_info = _build_v3_single_iid_case(
            draw_idx, env_reset_seed, ocean_rng_seed, fam, sub, base_task_iid["env"]
        )
        if smoke:
            case.setdefault("env_overrides", {})["max_steps"] = 40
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
        "name": "confirm_v3_600k_iid_320",
        "task": "closed",
        "env": _clean_suite_env(base_task_iid["env"]),
        "seeds": iid_reset_seeds,
        "cases": iid_cases,
    }
    write_json(iid_suite_path, iid_suite_obj)
    iid_validation = validate_dynamic_suite(iid_suite_path)

    # 2) 生成 10 条全新 continual track × 8 航次
    cont_dir = root / "continual"
    cont_dir.mkdir(parents=True, exist_ok=True)
    base_task_cont = make_dynamic_patrol_task(num_waypoints=8, max_steps=40 if smoke else 2400)
    continual_tracks_meta: list[dict[str, Any]] = []
    continual_reset_seeds: list[int] = []
    continual_ocean_seeds: list[int] = []

    for t_idx in range(n_tracks):
        t_cases: list[dict[str, Any]] = []
        t_seeds: list[int] = []
        for v_idx, (phase, cond) in enumerate(track_plan):
            sd_reset = CONFIRM_V3_CONTINUAL_RESET_SEED_BASE + t_idx * 100 + v_idx
            sd_ocean = CONFIRM_V3_CONTINUAL_OCEAN_SEED_BASE + t_idx * 100 + v_idx
            rng_ocean = np.random.default_rng(int(sd_ocean))
            if cond is None:
                evo_spec = make_dynamic_ocean_spec(rng=rng_ocean, moving_obstacle_fraction=0.5)
                cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=40 if smoke else 2000, domain_evolution=evo_spec)
            else:
                evo_spec = make_dynamic_ood_spec(cond, rng=rng_ocean)
                if cond == "storm_dense":
                    cfg = make_dynamic_patrol_task(
                        num_waypoints=8,
                        num_obstacles=30,
                        num_vortices=12,
                        obstacle_radius=4.2,
                        clearance=7.5,
                        max_steps=40 if smoke else 2600,
                        domain_evolution=evo_spec,
                    )
                else:
                    cfg = make_dynamic_patrol_task(
                        num_waypoints=8, max_steps=40 if smoke else 2400, domain_evolution=evo_spec
                    )
            ov = _compute_env_overrides(base_task_cont["env"], cfg["env"])
            t_cases.append(
                _snapshot_env_case(
                    cfg,
                    int(sd_reset),
                    f"c600k_t{t_idx:02d}_v{v_idx:02d}_{phase}_{cond or 'nominal'}_seed_{int(sd_reset)}",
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
            "name": f"confirm_v3_600k_continual_track_{t_idx:02d}",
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

    # 3) 全部 8 个用途隔离 RNG 流（含所有试采拒绝种子）与全部历史种子段的零重叠审计
    stream_lists: dict[str, list[int]] = {
        "draw_schedule_rng": [CONFIRM_V3_IID_DRAW_SEED],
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
            raise RuntimeError(f"confirm_v3_600k RNG 流内存在重复种子：{sname} (len={len(vals)}, unique={len(set(vals))})")

    holdout_excl = _collect_holdout50k_excluded_seeds()
    step3b_excl = _collect_step3b_excluded_seeds()
    confirm400k_excl = _collect_confirm400k_excluded_seeds()
    p2a_xdiag_excl = _collect_phase2a_xdiag_excluded_seeds()
    extra_check: dict[str, Any] = {k: set(v) for k, v in stream_lists.items() if v}
    if holdout_excl:
        extra_check["holdout50k_excluded"] = holdout_excl
    if step3b_excl:
        extra_check["step3b_probe_excluded"] = step3b_excl
    if confirm400k_excl:
        extra_check["confirm400k_excluded"] = confirm400k_excl
    validate_seed_disjointness(extra_ranges=extra_check)
    all_v3_seeds: set[int] = set()
    for vals in stream_lists.values():
        all_v3_seeds.update(int(x) for x in vals)
    overlap_p2a = all_v3_seeds & p2a_xdiag_excl
    if overlap_p2a:
        raise RuntimeError(f"confirm_v3_600k 与 phase2a/xdiag 历史种子段存在重叠：{sorted(overlap_p2a)[:5]}")

    rng_stream_audit = {
        "all_purpose_streams_pairwise_disjoint": True,
        "checked_against_dynamic_seed_registry": True,
        "holdout50k_excluded_count": len(holdout_excl),
        "step3b_probe_excluded_count": len(step3b_excl),
        "confirm400k_excluded_count": len(confirm400k_excl),
        "phase2a_xdiag_excluded_count": len(p2a_xdiag_excl),
        "stream_counts": {k: len(v) for k, v in stream_lists.items()},
        "draw_schedule_rng_seed": CONFIRM_V3_IID_DRAW_SEED,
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


def _load_verified_phase3a_report(
    phase3a_root: str | Path,
    *,
    expected_phase3a_report_sha256: str | None = None,
    seeds: tuple[int, ...] = PHASE3A_SEEDS,
) -> tuple[dict[str, Any], str]:
    """核验并加载 Phase 3A 已完成报告与全部 9 组 (arm, seed) best/latest 权重哈希。"""
    p3a_root = project_path(phase3a_root).resolve()
    rp = p3a_root / "phase3a_multiseed_report.json"
    rp_sha_p = p3a_root / "phase3a_multiseed_report.sha256"
    if not rp.exists():
        raise FileNotFoundError(f"缺少 Phase 3A 报告，无法冻结 Phase 3B 清单：{rp}")
    actual_sha = sha256_file(rp)
    if rp_sha_p.exists():
        recorded_sha = rp_sha_p.read_text(encoding="utf-8").strip().split()[0].lower()
        if recorded_sha != actual_sha:
            raise RuntimeError(f"Phase 3A 报告 .sha256 校验失败：{actual_sha} != {recorded_sha}")
    if expected_phase3a_report_sha256 is not None:
        exp = str(expected_phase3a_report_sha256).strip().lower()
        if actual_sha != exp:
            raise RuntimeError(f"Phase 3A 报告 SHA256 与预期不符：{actual_sha} != {exp}")
    rep = json.loads(rp.read_text(encoding="utf-8"))
    ledgers = rep.get("arm_ledgers") or {}
    for arm_key in ("coevo_ecs", "ctrl_scheme_b", "nn_ecs"):
        if arm_key not in ledgers:
            raise RuntimeError(f"Phase 3A 报告缺少训练臂：{arm_key}")
        for sd in seeds:
            sd_key = f"seed_{int(sd)}"
            rec = ledgers[arm_key].get(sd_key)
            if not isinstance(rec, dict):
                raise RuntimeError(f"Phase 3A 报告缺少 ({arm_key}, {sd_key})")
            bp = Path(str(rec["best_ckpt"]))
            lp = Path(str(rec["latest_ckpt"]))
            if bp.is_symlink() or lp.is_symlink():
                raise RuntimeError(f"Phase 3A 权重不得为符号链接：{bp} / {lp}")
            if sha256_file(bp) != rec["best_ckpt_sha256"]:
                raise RuntimeError(f"Phase 3A ({arm_key}, {sd_key}) best.pt SHA256 失配")
            if sha256_file(lp) != rec["latest_ckpt_sha256"]:
                raise RuntimeError(f"Phase 3A ({arm_key}, {sd_key}) latest.pt SHA256 失配")
    return rep, actual_sha


def generate_and_freeze_phase3b_manifest(
    out_dir: str | Path = DEFAULT_PHASE3B_OUT_ROOT,
    *,
    scene_root: str | Path = DEFAULT_CONFIRM_V3_SCENE_ROOT,
    phase3a_root: str | Path = DEFAULT_PHASE3A_OUT_ROOT,
    expected_phase3a_report_sha256: str | None = None,
    cfm_step0_ckpt: str | Path = DEFAULT_CFM_STEP0_CKPT,
    ext_models_dir: str | Path = DEFAULT_EXT_MODELS_DIR,
    ft_baselines_root: str | Path = DEFAULT_FT_BASELINES_ROOT,
    seeds: tuple[int, ...] = PHASE3A_SEEDS,
    smoke: bool = False,
) -> tuple[Path, str]:
    """生成全新 400 例 confirm_v3_600k 盲测场景并冻结 phase3b_confirmation_manifest.json 与独立 SHA256。"""
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    p3a_rep, p3a_rep_sha = _load_verified_phase3a_report(
        phase3a_root,
        expected_phase3a_report_sha256=(
            expected_phase3a_report_sha256
            if expected_phase3a_report_sha256 is not None
            else (None if smoke else EXPECTED_PHASE3A_REPORT_SHA256)
        ),
        seeds=seeds,
    )
    if (not smoke) and str(p3a_rep.get("manifest_sha256", "")) != EXPECTED_PHASE3A_MANIFEST_SHA256:
        raise RuntimeError(
            f"Phase 3A 清单 SHA256 与已审计版本不一致：{p3a_rep.get('manifest_sha256')} != {EXPECTED_PHASE3A_MANIFEST_SHA256}"
        )
    scenes_info = generate_confirm_v3_scenes(scene_root, smoke=smoke)

    ext_dir = project_path(ext_models_dir).resolve()
    ft_root = project_path(ft_baselines_root).resolve()

    ckpt_paths: dict[str, Path] = {
        "cfm_step0": project_path(cfm_step0_ckpt).resolve(),
        "ext_model_am": (ext_dir / "am.pt").resolve(),
        "ext_model_pomo": (ext_dir / "pomo.pt").resolve(),
        "ext_model_nar4tsp": (ext_dir / "nar4tsp.pt").resolve(),
        "ext_model_grl_ef": (ext_dir / "liu_gat_pomo_simpson.pt").resolve(),
    }
    for ext in EXTERNAL_BASELINE_SPECS:
        ckpt_paths[ext["ckpt_key"]] = (ft_root / ext["ft_dir"] / "closed" / "seed_0" / "models" / "best.pt").resolve()

    for arm_key in ("coevo_ecs", "ctrl_scheme_b", "nn_ecs"):
        for sd in seeds:
            rec = p3a_rep["arm_ledgers"][arm_key][f"seed_{int(sd)}"]
            ckpt_paths[f"p3a_{arm_key}_s{int(sd)}_best"] = Path(str(rec["best_ckpt"])).resolve()
            ckpt_paths[f"p3a_{arm_key}_s{int(sd)}_latest"] = Path(str(rec["latest_ckpt"])).resolve()

    checkpoints_meta: dict[str, dict[str, str]] = {}
    for k, p in ckpt_paths.items():
        if not p.exists():
            raise FileNotFoundError(f"缺少 Phase 3B 必需权重：{k} -> {p}")
        checkpoints_meta[k] = {"path": str(p), "sha256": sha256_file(p)}

    code_hashes = {rel: sha256_file(project_path(rel)) for rel in PHASE3B_CORE_DEPENDENCY_FILES}
    arms = build_phase3b_arm_registry(seeds=seeds)
    # 硬断言：所有外部原生基线绝不允许开启 RH-MPR
    for ext in EXTERNAL_BASELINE_SPECS:
        assert arms[ext["arm_name"]]["enable_rh_mpr"] is False

    manifest = {
        "version": 1,
        "benchmark": "coevo_v3_phase3b_unblinded_confirmation_600k",
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "seeds": [int(s) for s in seeds],
        "phase3a_provenance": {
            "report_path": str((project_path(phase3a_root) / "phase3a_multiseed_report.json").resolve()),
            "report_sha256": p3a_rep_sha,
            "manifest_sha256": str(p3a_rep.get("manifest_sha256", "")),
        },
        "scene_root": scenes_info["scene_root"],
        "iid_confirm_320": scenes_info["iid_confirm_320"],
        "continual_dynamic": scenes_info["continual_dynamic"],
        "rng_stream_audit": scenes_info["rng_stream_audit"],
        "ext_models_dir": str(ext_dir),
        "checkpoints": checkpoints_meta,
        "code_sha256": code_hashes,
        "rh_mpr_config": copy.deepcopy(FROZEN_RH_MPR_CONFIG),
        "arms": arms,
        "arm_order": list(arms.keys()),
        "preregistered_protocol": copy.deepcopy(PHASE3B_CONFIRMATION_PROTOCOL),
    }

    mp = out_root / "phase3b_confirmation_manifest.json"
    write_json(mp, manifest)
    msha = sha256_file(mp)
    (out_root / "phase3b_confirmation_manifest.sha256").write_text(f"{msha}  {mp.name}\n", encoding="utf-8")
    return mp, msha


def verify_phase3b_manifest(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    """严格核验 Phase 3B 冻结清单、场景 SHA256、全部权重（含 Phase 3A 与 7 外部原生基线）及代码依赖。"""
    mp = project_path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"Phase 3B 清单不存在：{mp}")
    exp = str(expected_manifest_sha256 or "").strip().lower()
    if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
        raise RuntimeError(f"必须提供合法 64 位 expected_manifest_sha256：{expected_manifest_sha256!r}")
    actual = sha256_file(mp)
    if actual != exp:
        raise RuntimeError(f"Phase 3B 清单 SHA256 失配：{actual} != {exp}")

    mf = json.loads(mp.read_text(encoding="utf-8"))
    if mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"物理版本失配：{mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if mf.get("preregistered_protocol") != PHASE3B_CONFIRMATION_PROTOCOL:
        raise RuntimeError("清单 preregistered_protocol 与锁定协议不一致")
    if mf.get("rh_mpr_config") != FROZEN_RH_MPR_CONFIG:
        raise RuntimeError("清单 rh_mpr_config 与锁定 RH-MPR 超参不一致")

    seeds = tuple(int(s) for s in mf.get("seeds", []))
    expected_arms = build_phase3b_arm_registry(seeds=seeds)
    if mf.get("arms") != expected_arms or mf.get("arm_order") != list(expected_arms.keys()):
        raise RuntimeError("清单 28 臂注册表与锁定定义不一致")
    for ext in EXTERNAL_BASELINE_SPECS:
        if bool(mf["arms"][ext["arm_name"]].get("enable_rh_mpr")):
            raise RuntimeError(f"外部原生基线严禁启用 RH-MPR：{ext['arm_name']}")

    # 校验 Phase 3A 上游报告与 RNG 审计标志
    p3a_prov = mf.get("phase3a_provenance") or {}
    p3a_rp = Path(str(p3a_prov.get("report_path") or ""))
    if (not p3a_rp.exists()) or sha256_file(p3a_rp) != p3a_prov.get("report_sha256"):
        raise RuntimeError("Phase 3A 上游报告缺失或 SHA256 失配")
    if not mf.get("smoke"):
        if p3a_prov.get("report_sha256") != EXPECTED_PHASE3A_REPORT_SHA256:
            raise RuntimeError("Phase 3A 上游报告 SHA256 与已审计批准版本不一致")
        if p3a_prov.get("manifest_sha256") != EXPECTED_PHASE3A_MANIFEST_SHA256:
            raise RuntimeError("Phase 3A 上游清单 SHA256 与已审计批准版本不一致")
    rng_audit = mf.get("rng_stream_audit") or {}
    if not bool(rng_audit.get("all_purpose_streams_pairwise_disjoint")) or not bool(
        rng_audit.get("checked_against_dynamic_seed_registry")
    ):
        raise RuntimeError("清单缺少通过校验的 8 命名空间 RNG 零重叠审计")
    if int(rng_audit.get("confirm400k_excluded_count", 0)) <= 0:
        raise RuntimeError("清单未将 confirm400k 纳入排除种子审计")

    # 校验场景文件 SHA256（禁止符号链接）
    iid_meta = mf["iid_confirm_320"]
    iid_p = Path(str(iid_meta["path"]))
    if iid_p.is_symlink() or sha256_file(iid_p) != iid_meta["sha256"]:
        raise RuntimeError("iid_confirm_320.json 为符号链接或 SHA256 失配")
    for tr in mf["continual_dynamic"]["tracks"]:
        tr_p = Path(str(tr["path"]))
        if tr_p.is_symlink() or sha256_file(tr_p) != tr["sha256"]:
            raise RuntimeError(f"continual track 为符号链接或 SHA256 失配：{tr['track_id']}")

    # 校验所有检查点 SHA256
    for k, cmeta in mf["checkpoints"].items():
        cp = Path(str(cmeta["path"]))
        if cp.is_symlink():
            raise RuntimeError(f"权重路径不得为符号链接：{k} -> {cp}")
        if sha256_file(cp) != cmeta["sha256"]:
            raise RuntimeError(f"权重 SHA256 失配：{k}")

    # 校验代码依赖 SHA256
    cmap = mf.get("code_sha256", {})
    missing = [f for f in PHASE3B_CORE_DEPENDENCY_FILES if f not in cmap]
    if missing:
        raise RuntimeError(f"清单缺少核心代码依赖：{missing}")
    for rel, h in cmap.items():
        if sha256_file(project_path(rel)) != h:
            raise RuntimeError(f"代码文件 SHA256 失配：{rel}")

    return mf, actual


def _expected_suite_case_keys(manifest: dict[str, Any]) -> dict[str, list[tuple[str, int]]]:
    """从冻结场景清单提取每个套件预期的精确 (case_id, seed) 有序键列表。"""
    iid_obj = json.loads(Path(manifest["iid_confirm_320"]["path"]).read_text(encoding="utf-8"))
    iid_keys = [(str(c["case_id"]), int(c["seed"])) for c in iid_obj["cases"]]
    cont_keys: list[tuple[str, int]] = []
    for tr in manifest["continual_dynamic"]["tracks"]:
        tobj = json.loads(Path(tr["path"]).read_text(encoding="utf-8"))
        for c in tobj["cases"]:
            cont_keys.append((str(c["case_id"]), int(c["seed"])))
    return {"iid_confirm_320": iid_keys, "continual_dynamic": cont_keys}


def _expected_continual_track_by_key(manifest: dict[str, Any]) -> dict[tuple[str, int], str]:
    """从冻结场景清单构造 continual_dynamic 的精确 (case_id, seed) -> track_id 映射。"""
    mapping: dict[tuple[str, int], str] = {}
    for tr in manifest["continual_dynamic"]["tracks"]:
        tid = str(tr["track_id"])
        tobj = json.loads(Path(tr["path"]).read_text(encoding="utf-8"))
        for c in tobj["cases"]:
            key = (str(c["case_id"]), int(c["seed"]))
            if key in mapping:
                raise RuntimeError(f"冻结清单 continual_dynamic 存在重复键：{key}")
            mapping[key] = tid
    return mapping


def _summarize_rollout_rerank_ms(eps: list[dict[str, Any]]) -> float:
    """提取 GRL-EF† 单独记录的因果仿真重排耗时（毫秒/回合），与 planning_seconds 严格分离。"""
    vals: list[float] = []
    for ep in eps:
        sm = (ep.get("decision") or {}).get("summary") or {}
        if "rollout_seconds" in sm:
            vals.append(float(sm["rollout_seconds"]) * 1000.0)
        else:
            tr = (ep.get("decision") or {}).get("trace") or []
            vals.append(float(sum(float(it.get("rollout_seconds", 0.0)) * 1000.0 for it in tr)))
    return float(np.mean(vals)) if vals else 0.0


def _summarize_iid_arm(eps: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总单臂在 320 例未见 IID 上的全部安全、效率与三轴耗时指标。"""
    n = len(eps)
    cf = sum(1 for e in eps if e.get("success") and not e.get("collision"))
    sr = sum(1 for e in eps if e.get("success"))
    cr = sum(1 for e in eps if e.get("collision"))
    par = sum(1 for e in eps if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed")
    to = sum(1 for e in eps if e.get("termination_reason") == "time_limit")
    succ = [e for e in eps if e.get("success")]
    cf_eps = [e for e in eps if e.get("success") and not e.get("collision")]

    lo_cp, hi_cp = clopper_pearson_ci(cf, n, alpha=0.05)
    lo_w, hi_w = wilson_ci(cf, n)

    per_family: dict[str, dict[str, Any]] = {}
    for fam in IID_MIXTURE_FAMILIES:
        fe = [e for e in eps if str(e.get("category")) == fam]
        if not fe:
            continue
        fcf = sum(1 for e in fe if e.get("success") and not e.get("collision"))
        fsr = sum(1 for e in fe if e.get("success"))
        fpar = sum(1 for e in fe if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed")
        fsucc = [e for e in fe if e.get("success")]
        per_family[fam] = {
            "n": len(fe),
            "cf_sr_count": fcf,
            "cf_sr": float(fcf / len(fe)),
            "sr": float(fsr / len(fe)),
            "par_count": fpar,
            "damage_mean": float(np.mean([float(e.get("damage", 0.0)) for e in fe])),
            "succ_pl_mean": float(np.mean([float(e["path_length"]) for e in fsucc])) if fsucc else None,
            "succ_pt_mean": float(np.mean([float(e["elapsed_time"]) for e in fsucc])) if fsucc else None,
            "succ_ec_mean": float(np.mean([float(e["energy_proxy"]) for e in fsucc])) if fsucc else None,
            "succ_sm_mean": float(np.mean([float(e["path_smoothness"]) for e in fsucc])) if fsucc else None,
        }

    timing = summarize_three_axis_timing({"iid_confirm_320": eps}, ["iid_confirm_320"])["overall"]
    timing["rollout_rerank_ep_mean_ms"] = _summarize_rollout_rerank_ms(eps)

    tsr_vals = []
    for e in eps:
        sc = e.get("scene") or {}
        n_wp = int(sc["num_waypoints"]) if "num_waypoints" in sc else len(sc.get("waypoints", []))
        tsr_vals.append(min(1.0, float(e.get("num_visited", 0)) / float(max(1, n_wp))))

    return {
        "n": n,
        "cf_success_count": cf,
        "cf_sr": float(cf / max(1, n)),
        "cf_sr_cp_ci95": [lo_cp, hi_cp],
        "cf_sr_wilson_ci95_desc": [lo_w, hi_w],
        "sr": float(sr / max(1, n)),
        "cr": float(cr / max(1, n)),
        "cr_count": cr,
        "tsr": float(np.mean(tsr_vals)) if tsr_vals else 0.0,
        "par_count": par,
        "par_rate": float(par / max(1, n)),
        "timeout_count": to,
        "damage_mean": float(np.mean([float(e.get("damage", 0.0)) for e in eps])) if eps else 0.0,
        "min_clear_mean": float(np.mean([float(e.get("min_obstacle_clearance", 0.0)) for e in eps])) if eps else 0.0,
        "succ_n": len(succ),
        "succ_pl_mean": float(np.mean([float(e["path_length"]) for e in succ])) if succ else None,
        "succ_pt_mean": float(np.mean([float(e["elapsed_time"]) for e in succ])) if succ else None,
        "succ_ec_mean": float(np.mean([float(e["energy_proxy"]) for e in succ])) if succ else None,
        "succ_sm_mean": float(np.mean([float(e["path_smoothness"]) for e in succ])) if succ else None,
        "cf_n": len(cf_eps),
        "cf_pl_mean": float(np.mean([float(e["path_length"]) for e in cf_eps])) if cf_eps else None,
        "cf_pt_mean": float(np.mean([float(e["elapsed_time"]) for e in cf_eps])) if cf_eps else None,
        "cf_ec_mean": float(np.mean([float(e["energy_proxy"]) for e in cf_eps])) if cf_eps else None,
        "cf_sm_mean": float(np.mean([float(e["path_smoothness"]) for e in cf_eps])) if cf_eps else None,
        "timing_overall": timing,
        "per_family": per_family,
    }


def _summarize_continual_arm_track_level(eps: list[dict[str, Any]]) -> dict[str, Any]:
    """仅以独立 track 为样本单位（n=10）汇总 continual 支持性指标（绝不报逐回合二项 CI）。"""
    by_track: dict[str, list[dict[str, Any]]] = {}
    for e in eps:
        tid = str(e.get("track_id", "unknown"))
        by_track.setdefault(tid, []).append(e)
    tids = sorted(by_track.keys())
    track_cf: list[float] = []
    track_sr: list[float] = []
    track_par: list[int] = []
    track_dmg: list[float] = []
    per_track: dict[str, dict[str, Any]] = {}
    for t in tids:
        te = by_track[t]
        t_cf = float(np.mean([1.0 if (e.get("success") and not e.get("collision")) else 0.0 for e in te]))
        t_sr = float(np.mean([1.0 if e.get("success") else 0.0 for e in te]))
        t_par = sum(1 for e in te if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed")
        t_dmg = float(np.mean([float(e.get("damage", 0.0)) for e in te]))
        track_cf.append(t_cf)
        track_sr.append(t_sr)
        track_par.append(t_par)
        track_dmg.append(t_dmg)
        per_track[t] = {
            "n_voyages": len(te),
            "cf_sr": t_cf,
            "sr": t_sr,
            "par_count": t_par,
            "damage_mean": t_dmg,
        }
    return {
        "inference_role": "continual_track_level_supportive_only_no_episode_ci",
        "num_tracks": len(tids),
        "total_voyages": len(eps),
        "track_mean_cf_sr": float(np.mean(track_cf)) if track_cf else 0.0,
        "track_sd_cf_sr": float(np.std(track_cf, ddof=1)) if len(track_cf) > 1 else 0.0,
        "track_mean_sr": float(np.mean(track_sr)) if track_sr else 0.0,
        "total_par_count": int(sum(track_par)),
        "track_mean_damage": float(np.mean(track_dmg)) if track_dmg else 0.0,
        "per_track": per_track,
    }


def _compute_iid_paired_contrast_v3(
    name: str,
    family: str,
    eps_a: list[dict[str, Any]],
    eps_b: list[dict[str, Any]],
    *,
    min_meaningful_gain: float = 0.03,
    n_boot: int = 4000,
    boot_seed: int = 20260601,
) -> dict[str, Any]:
    """严格按 (suite, case_id, seed) 对齐 320 例 IID，计算精确 McNemar/CP 及 both_success + both_cf_success 双口径效率差。"""
    ia = _index_episodes_strict({"iid_confirm_320": eps_a}, ["iid_confirm_320"])
    ib = _index_episodes_strict({"iid_confirm_320": eps_b}, ["iid_confirm_320"])
    if set(ia.keys()) != set(ib.keys()):
        raise ValueError(f"Phase 3B IID 配对键集不一致：{name}")
    keys = sorted(ia.keys())
    n = len(keys)
    b10 = b01 = 0
    dmg_diffs: list[float] = []
    par_a = par_b = to_a = to_b = 0
    both_pl, both_pt, both_ec, both_sm = [], [], [], []
    cf_pl, cf_pt, cf_ec, cf_sm = [], [], [], []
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
        if xa and yb:
            cf_pl.append(float(x["path_length"]) - float(y["path_length"]))
            cf_pt.append(float(x["elapsed_time"]) - float(y["elapsed_time"]))
            cf_ec.append(float(x["energy_proxy"]) - float(y["energy_proxy"]))
            cf_sm.append(float(x["path_smoothness"]) - float(y["path_smoothness"]))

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
        "both_cf_success_n": len(cf_pl),
        "both_cf_success_delta_pl_m": float(np.mean(cf_pl)) if cf_pl else None,
        "both_cf_success_delta_pl_boot95_descriptive": list(paired_bootstrap_ci(cf_pl, n_boot=n_boot, seed=boot_seed + 5)) if cf_pl else None,
        "both_cf_success_delta_pt_s": float(np.mean(cf_pt)) if cf_pt else None,
        "both_cf_success_delta_pt_boot95_descriptive": list(paired_bootstrap_ci(cf_pt, n_boot=n_boot, seed=boot_seed + 6)) if cf_pt else None,
        "both_cf_success_delta_ec": float(np.mean(cf_ec)) if cf_ec else None,
        "both_cf_success_delta_ec_boot95_descriptive": list(paired_bootstrap_ci(cf_ec, n_boot=n_boot, seed=boot_seed + 7)) if cf_ec else None,
        "both_cf_success_delta_sm": float(np.mean(cf_sm)) if cf_sm else None,
        "both_cf_success_delta_sm_boot95_descriptive": list(paired_bootstrap_ci(cf_sm, n_boot=n_boot, seed=boot_seed + 8)) if cf_sm else None,
        "per_family_pairs": per_family,
    }


def _compute_continual_track_contrast_v3(
    name: str,
    eps_a: list[dict[str, Any]],
    eps_b: list[dict[str, Any]],
    *,
    expected_track_by_key: dict[tuple[str, int], str] | None = None,
    n_boot: int = 4000,
    boot_seed: int = 20260650,
) -> dict[str, Any]:
    """严格以独立 continual track（n=10）为单位计算轨级支持性对比，绝不并入逐回合 McNemar/CP。"""
    ia = _index_episodes_strict({"continual_dynamic": eps_a}, ["continual_dynamic"])
    ib = _index_episodes_strict({"continual_dynamic": eps_b}, ["continual_dynamic"])
    if set(ia.keys()) != set(ib.keys()):
        raise ValueError(f"Phase 3B continual 配对键集不一致：{name}")

    by_track: dict[str, dict[str, list[float]]] = {}
    for k in sorted(ia.keys()):
        x = ia[k]
        y = ib[k]
        tid_a = str(x.get("track_id", ""))
        tid_b = str(y.get("track_id", ""))
        if not tid_a or tid_a != tid_b:
            raise ValueError(f"Phase 3B continual 双方 track_id 不一致（{name}, key={k}）：{tid_a!r} != {tid_b!r}")
        if expected_track_by_key is not None:
            ckey = (str(x.get("case_id")), int(x.get("seed", -1)))
            exp_tid = expected_track_by_key.get(ckey)
            if exp_tid is None or tid_a != exp_tid:
                raise ValueError(
                    f"Phase 3B continual track_id 与冻结清单不匹配（{name}, key={ckey}）：got={tid_a!r} vs exp={exp_tid!r}"
                )
        tid = tid_a
        st = by_track.setdefault(tid, {"cf_a": [], "cf_b": [], "cf_diff": [], "dmg_diff": [], "both_pl": [], "cf_pl": []})
        xa = 1.0 if (x.get("success") and not x.get("collision")) else 0.0
        yb = 1.0 if (y.get("success") and not y.get("collision")) else 0.0
        st["cf_a"].append(xa)
        st["cf_b"].append(yb)
        st["cf_diff"].append(xa - yb)
        st["dmg_diff"].append(float(x.get("damage", 0.0)) - float(y.get("damage", 0.0)))
        if bool(x.get("success")) and bool(y.get("success")):
            st["both_pl"].append(float(x["path_length"]) - float(y["path_length"]))
        if xa > 0.5 and yb > 0.5:
            st["cf_pl"].append(float(x["path_length"]) - float(y["path_length"]))

    tids = sorted(by_track.keys())
    track_cf_diffs = [float(np.mean(by_track[t]["cf_diff"])) for t in tids]
    track_dmg_diffs = [float(np.mean(by_track[t]["dmg_diff"])) for t in tids]
    track_pl_diffs = [float(np.mean(by_track[t]["both_pl"])) for t in tids if by_track[t]["both_pl"]]
    track_cf_pl_diffs = [float(np.mean(by_track[t]["cf_pl"])) for t in tids if by_track[t]["cf_pl"]]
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
        "track_both_cf_success_tracks_n": len(track_cf_pl_diffs),
        "track_mean_both_cf_success_pl_diff_m": float(np.mean(track_cf_pl_diffs)) if track_cf_pl_diffs else None,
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


def _seed_level_stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n_seeds": int(len(arr)),
        "per_seed": [float(x) for x in arr],
        "mean": float(np.mean(arr)) if len(arr) else None,
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)) if len(arr) else None,
        "max": float(np.max(arr)) if len(arr) else None,
    }


def _build_arm_runtime_decision_and_prepare(
    acfg: dict[str, Any],
    manifest: dict[str, Any],
    *,
    base_agent: Any,
    encoder: Any,
    device: str,
) -> tuple[dict[str, Any] | None, Any]:
    """根据臂定义构造决策器配置与 prepare_env 回调（含 GRL-EF† 因果冻结 t0 仿真重排器）。"""
    role = acfg["arm_role"]
    if role == "native_external_baseline":
        method_name = str(acfg["method_name"])
        ext_dir = Path(manifest["ext_models_dir"])
        dec_cfg = build_baseline_decision_config(
            method_name,
            external_models_dir=ext_dir,
            device=device,
            for_evaluation=True,
            replan_mode="open_loop",
        )
        prepare_env = (
            partial(_bind_causal_grlef_ranker, base_agent, encoder, None)
            if dec_cfg.get("strategy") == LIU_ROLLOUT_STRATEGY
            else None
        )
        return dec_cfg, prepare_env

    # 内部臂：CFM_step0（与 Phase 1B / Phase 2B-X0 生产参考臂一致，使用本次运行的 device，如 cuda；无在线校准/无中段重规划）或 NN (decision_config=None)
    planner = str(acfg["planner"])
    if planner == "NN":
        return None, None
    if planner == "CFM_step0":
        cfm_path = manifest["checkpoints"]["cfm_step0"]["path"]
        dec_cfg = make_coevo_decision_config(
            "coevo_cfm",
            cfm_path,
            device=device,
            replan_mode="closed_loop",
            enable_midleg_replan=False,
            enable_online_calibration=False,
            enable_nearfield_stress=False,
            seed=0,
        )
        return dec_cfg, None
    raise ValueError(f"未知 Phase 3B 规划器：{planner}")


def _validate_staged_arm_files(
    *,
    arm_name: str,
    staging_arm_dir: Path,
    manifest_sha: str,
    runtime_env_fp: dict[str, Any],
    expected_keys_by_suite: dict[str, list[tuple[str, int]]],
    expected_track_by_key: dict[tuple[str, int], str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """抗符号链接、全例 (case_id, seed) 精确对齐与 continual track_id 强绑定的盲态暂存核验（初次落盘与 --resume 严格共用）。"""
    suite_keys = ["iid_confirm_320", "continual_dynamic"]
    meta_path = staging_arm_dir / "staging_meta.json"
    if staging_arm_dir.is_symlink() or meta_path.is_symlink():
        raise RuntimeError(f"严禁符号链接污染盲态暂存目录：{staging_arm_dir}")
    if not meta_path.exists():
        raise FileNotFoundError(f"缺少盲态暂存元数据：{meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("manifest_sha256") != manifest_sha:
        raise RuntimeError(f"拒绝复用臂 {arm_name}：清单 SHA256 失配")
    if meta.get("runtime_env_fingerprint") != runtime_env_fp:
        raise RuntimeError(f"拒绝复用臂 {arm_name}：运行/计时环境指纹失配")
    if meta.get("arm_name") != arm_name or meta.get("suite_keys") != suite_keys:
        raise RuntimeError(f"拒绝复用臂 {arm_name}：arm_name 或 suite_keys 不一致")
    ep_hashes = meta.get("staged_file_sha256") or {}
    loaded: dict[str, list[dict[str, Any]]] = {}
    for sk in suite_keys:
        sdir = staging_arm_dir / sk
        ep_p = sdir / "staged_records.json"
        if sdir.is_symlink() or ep_p.is_symlink():
            raise RuntimeError(f"严禁符号链接污染盲态记录：{ep_p}")
        if (not ep_p.exists()) or ep_hashes.get(sk) != sha256_file(ep_p):
            raise RuntimeError(f"拒绝复用臂 {arm_name}：{ep_p} 缺失或 SHA256 失配")
        recs = json.loads(ep_p.read_text(encoding="utf-8"))
        exp_keys = expected_keys_by_suite[sk]
        got_keys = [(str(r.get("case_id")), int(r.get("seed", -1))) for r in recs]
        if len(recs) != len(exp_keys) or got_keys != exp_keys:
            raise RuntimeError(
                f"拒绝复用臂 {arm_name}：{sk} 的 (case_id, seed) 键序列与冻结清单不一致（got={len(recs)} vs exp={len(exp_keys)}）"
            )
        if sk == "continual_dynamic":
            for r in recs:
                ckey = (str(r.get("case_id")), int(r.get("seed", -1)))
                got_tid = str(r.get("track_id", ""))
                exp_tid = expected_track_by_key.get(ckey)
                if exp_tid is None or got_tid != exp_tid:
                    raise RuntimeError(
                        f"拒绝复用臂 {arm_name}：continual_dynamic 轨标签 track_id 失配（key={ckey}，got={got_tid!r} vs exp={exp_tid!r}）"
                    )
        loaded[sk] = recs
    _index_episodes_strict(loaded, suite_keys)
    return loaded, meta


def _validate_all_phase3b_arms_against_manifest(
    all_eps: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    arm_order: list[str],
    expected_keys_by_suite: dict[str, list[tuple[str, int]]],
    expected_track_by_key: dict[tuple[str, int], str],
) -> None:
    """解盲统计前对全部臂执行完整场景键与 continual track_id 强校验。"""
    if list(all_eps.keys()) != arm_order and set(all_eps.keys()) != set(arm_order):
        raise RuntimeError(f"解盲前臂集合不完整：got={len(all_eps)} vs exp={len(arm_order)}")
    for arm_name in arm_order:
        ep_map = all_eps[arm_name]
        for sk in ("iid_confirm_320", "continual_dynamic"):
            recs = ep_map.get(sk)
            if not isinstance(recs, list):
                raise RuntimeError(f"臂 {arm_name} 缺少套件 {sk}")
            exp_keys = expected_keys_by_suite[sk]
            got_keys = [(str(r.get("case_id")), int(r.get("seed", -1))) for r in recs]
            if len(recs) != len(exp_keys) or got_keys != exp_keys:
                raise RuntimeError(f"臂 {arm_name} 套件 {sk} 键序列失配")
            if sk == "continual_dynamic":
                for r in recs:
                    ckey = (str(r.get("case_id")), int(r.get("seed", -1)))
                    got_tid = str(r.get("track_id", ""))
                    exp_tid = expected_track_by_key.get(ckey)
                    if exp_tid is None or got_tid != exp_tid:
                        raise RuntimeError(
                            f"臂 {arm_name} continual track_id 失配（key={ckey}，got={got_tid!r} vs exp={exp_tid!r}）"
                        )
        _index_episodes_strict(ep_map, ["iid_confirm_320", "continual_dynamic"])


def _evaluate_one_phase3b_arm(
    arm_name: str,
    acfg: dict[str, Any],
    manifest: dict[str, Any],
    *,
    staging_arm_dir: Path,
    manifest_sha: str,
    device: str,
    controller_cache: dict[str, tuple[Any, Any]],
    runtime_env_fp: dict[str, Any],
    expected_keys_by_suite: dict[str, list[tuple[str, int]]],
    expected_track_by_key: dict[tuple[str, int], str],
    resume: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """在封闭盲态暂存目录中执行单个 Phase 3B 臂（绝不提前打印或写出任何公开分数）。"""
    meta_path = staging_arm_dir / "staging_meta.json"
    if resume and meta_path.exists():
        loaded, meta = _validate_staged_arm_files(
            arm_name=arm_name,
            staging_arm_dir=staging_arm_dir,
            manifest_sha=manifest_sha,
            runtime_env_fp=runtime_env_fp,
            expected_keys_by_suite=expected_keys_by_suite,
            expected_track_by_key=expected_track_by_key,
        )
        print(f"[Phase3B] Blind resume verified staged arm: {arm_name} ({runtime_env_fp['resolved_device']})", flush=True)
        return loaded, meta

    if acfg["arm_role"] == "native_external_baseline" and bool(acfg.get("enable_rh_mpr")):
        raise RuntimeError(f"外部原生基线严禁启用 RH-MPR：{arm_name}")

    ckey = str(acfg["controller_key"])
    if ckey not in controller_cache:
        ckpt_path = manifest["checkpoints"][ckey]["path"]
        base_agent, encoder, _ = load_checkpoint(ckpt_path, device)
        controller_cache[ckey] = (base_agent, encoder)
    base_agent, encoder = controller_cache[ckey]

    clear_model_cache()
    if acfg.get("enable_rh_mpr", False):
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

    dec_cfg, prepare_env = _build_arm_runtime_decision_and_prepare(
        acfg, manifest, base_agent=base_agent, encoder=encoder, device=device
    )

    staging_arm_dir.mkdir(parents=True, exist_ok=True)
    arm_eps: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    print(
        f"[Phase3B] Blind staging {arm_name} "
        f"(role={acfg['arm_role']}, planner={acfg['planner']}, ctrl={ckey}, rh_mpr={acfg['enable_rh_mpr']}) ...",
        flush=True,
    )

    # 1) 320 未见 IID 独立确证航次（output_dir=None，绝不提前写公开 summary）
    iid_suite_obj = json.loads(Path(manifest["iid_confirm_320"]["path"]).read_text(encoding="utf-8"))
    _, iid_recs = evaluate_suite(
        agent,
        encoder,
        iid_suite_obj,
        decision_config=copy.deepcopy(dec_cfg) if dec_cfg is not None else None,
        output_dir=None,
        save_trajectories=False,
        keep_online_state=False,
        prepare_env=prepare_env,
    )
    cat_by_id = {c["case_id"]: c.get("category") for c in iid_suite_obj["cases"]}
    tag_by_id = {c["case_id"]: c.get("stage_tag") for c in iid_suite_obj["cases"]}
    for r in iid_recs:
        cid = r.get("case_id")
        if cid in cat_by_id:
            r["category"] = cat_by_id[cid]
        if cid in tag_by_id:
            r["stage_tag"] = tag_by_id[cid]
    arm_eps["iid_confirm_320"] = iid_recs

    # 2) 10 条未见 continual track × 8 航次
    cont_recs: list[dict[str, Any]] = []
    for tr in manifest["continual_dynamic"]["tracks"]:
        tid = str(tr["track_id"])
        t_suite = json.loads(Path(tr["path"]).read_text(encoding="utf-8"))
        _, trecs = evaluate_suite(
            agent,
            encoder,
            t_suite,
            decision_config=copy.deepcopy(dec_cfg) if dec_cfg is not None else None,
            output_dir=None,
            save_trajectories=False,
            keep_online_state=False,
            prepare_env=prepare_env,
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
    arm_eps["continual_dynamic"] = cont_recs

    wall_s = float(time.perf_counter() - t0)
    staged_hashes: dict[str, str] = {}
    for sk, recs in arm_eps.items():
        sp = staging_arm_dir / sk / "staged_records.json"
        write_json(sp, recs)
        staged_hashes[sk] = sha256_file(sp)

    # 盲态元数据不含任何分数
    meta_out = {
        "arm_name": arm_name,
        "manifest_sha256": manifest_sha,
        "runtime_env_fingerprint": runtime_env_fp,
        "suite_keys": ["iid_confirm_320", "continual_dynamic"],
        "episode_counts": {k: len(v) for k, v in arm_eps.items()},
        "staged_file_sha256": staged_hashes,
        "wall_seconds": wall_s,
        "blind_staged": True,
    }
    write_json(meta_path, meta_out)
    # 落盘后即用同一核验器验证
    _validate_staged_arm_files(
        arm_name=arm_name,
        staging_arm_dir=staging_arm_dir,
        manifest_sha=manifest_sha,
        runtime_env_fp=runtime_env_fp,
        expected_keys_by_suite=expected_keys_by_suite,
        expected_track_by_key=expected_track_by_key,
    )
    print(f"[Phase3B] Blind staged {arm_name} complete ({wall_s:.1f}s, scores withheld until all arms finish)", flush=True)
    return arm_eps, meta_out


def _build_phase3b_unblinded_report(
    *,
    manifest: dict[str, Any],
    verified_sha: str,
    runtime_env_fp: dict[str, Any],
    all_eps: dict[str, dict[str, list[dict[str, Any]]]],
    arm_wall: dict[str, float],
    total_wall_seconds: float,
    expected_keys_by_suite: dict[str, list[tuple[str, int]]],
    expected_track_by_key: dict[tuple[str, int], str],
) -> dict[str, Any]:
    """在写出任何公开文件前，先在内存中完成全臂核验、全部确证/次要/跨种子/轨级统计及可序列化校验。"""
    arm_order = list(manifest["arm_order"])
    _validate_all_phase3b_arms_against_manifest(
        all_eps,
        arm_order=arm_order,
        expected_keys_by_suite=expected_keys_by_suite,
        expected_track_by_key=expected_track_by_key,
    )
    arm_summaries: dict[str, Any] = {}
    for arm_name in arm_order:
        arm_summaries[arm_name] = {
            "config": copy.deepcopy(manifest["arms"][arm_name]),
            "wall_seconds": arm_wall[arm_name],
            "iid_confirm_320": _summarize_iid_arm(all_eps[arm_name]["iid_confirm_320"]),
            "continual_track_supportive": _summarize_continual_arm_track_level(all_eps[arm_name]["continual_dynamic"]),
        }

    seeds = [int(s) for s in manifest["seeds"]]
    canon_s = 0 if 0 in seeds else seeds[0]
    proto = manifest["preregistered_protocol"]

    # 1) 主确证家族（m=3：coevo_ecs_cfm_on_s{canon} vs 外部前三强原生基线）
    primary_rows = []
    for idx, (cname, arm_a, arm_b) in enumerate(proto["primary_confirmatory_family"]["contrasts"]):
        aa = arm_a.replace("_s0", f"_s{canon_s}")
        primary_rows.append(
            _compute_iid_paired_contrast_v3(
                cname,
                "primary_vs_native_external_big3",
                all_eps[aa]["iid_confirm_320"],
                all_eps[arm_b]["iid_confirm_320"],
                min_meaningful_gain=float(proto["primary_confirmatory_family"]["practical_margin_cf_sr"]),
                boot_seed=20260610 + idx * 20,
            )
        )
    primary_rows = _apply_exact_family_inference(
        primary_rows, alpha_zero=FAMILY_ALPHA_ZERO, alpha_ci_total=FAMILY_ALPHA_CI
    )
    primary_all_positive = all(bool(r["directional_positive_confirmed"]) for r in primary_rows)
    primary_all_practical = all(r["verdict"] == "superior_practical" for r in primary_rows)

    # 2) 次要外部家族（m=4：剩余 4 个外部原生基线）
    sec_ext_rows = []
    for idx, (cname, arm_a, arm_b) in enumerate(proto["secondary_external_family"]["contrasts"]):
        aa = arm_a.replace("_s0", f"_s{canon_s}")
        sec_ext_rows.append(
            _compute_iid_paired_contrast_v3(
                cname,
                "secondary_vs_native_external_remaining4",
                all_eps[aa]["iid_confirm_320"],
                all_eps[arm_b]["iid_confirm_320"],
                min_meaningful_gain=float(proto["secondary_external_family"]["practical_margin_cf_sr"]),
                boot_seed=20260710 + idx * 20,
            )
        )
    sec_ext_rows = _apply_exact_family_inference(
        sec_ext_rows, alpha_zero=FAMILY_ALPHA_ZERO, alpha_ci_total=FAMILY_ALPHA_CI
    )

    # 3) 次要内部消融家族（m=6，canonical seed）
    sec_abl_rows = []
    for idx, (cname, arm_a, arm_b) in enumerate(proto["secondary_internal_ablation_family"]["contrasts"]):
        aa = arm_a.replace("_s0", f"_s{canon_s}")
        bb = arm_b.replace("_s0", f"_s{canon_s}")
        sec_abl_rows.append(
            _compute_iid_paired_contrast_v3(
                cname,
                "secondary_internal_ablations_seed0",
                all_eps[aa]["iid_confirm_320"],
                all_eps[bb]["iid_confirm_320"],
                min_meaningful_gain=float(proto["secondary_internal_ablation_family"]["practical_margin_cf_sr"]),
                boot_seed=20260810 + idx * 20,
            )
        )
    sec_abl_rows = _apply_exact_family_inference(
        sec_abl_rows, alpha_zero=FAMILY_ALPHA_ZERO, alpha_ci_total=FAMILY_ALPHA_CI
    )

    # 4) 2×2 (Train-Planner × Deploy-Planner) 交互矩阵分解（逐种子 + 种子级均值）
    two_by_two_per_seed: dict[str, Any] = {}
    did_cf_sr_vals: list[float] = []
    did_dmg_vals: list[float] = []
    for sd in seeds:
        c_cc = arm_summaries[f"coevo_ecs_cfm_on_s{sd}"]["iid_confirm_320"]
        c_cn = arm_summaries[f"coevo_ecs_nn_on_s{sd}"]["iid_confirm_320"]
        c_nc = arm_summaries[f"nn_ecs_cfm_on_s{sd}"]["iid_confirm_320"]
        c_nn = arm_summaries[f"nn_ecs_nn_on_s{sd}"]["iid_confirm_320"]
        deploy_given_cfm = float(c_cc["cf_sr"] - c_cn["cf_sr"])
        deploy_given_nn = float(c_nc["cf_sr"] - c_nn["cf_sr"])
        train_given_cfm = float(c_cc["cf_sr"] - c_nc["cf_sr"])
        train_given_nn = float(c_cn["cf_sr"] - c_nn["cf_sr"])
        interaction_cf_sr = float(deploy_given_cfm - deploy_given_nn)
        interaction_dmg = float((c_cc["damage_mean"] - c_cn["damage_mean"]) - (c_nc["damage_mean"] - c_nn["damage_mean"]))
        did_cf_sr_vals.append(interaction_cf_sr)
        did_dmg_vals.append(interaction_dmg)
        two_by_two_per_seed[f"seed_{sd}"] = {
            "cells_cf_sr": {
                "train_CFM_deploy_CFM": c_cc["cf_sr"],
                "train_CFM_deploy_NN": c_cn["cf_sr"],
                "train_NN_deploy_CFM": c_nc["cf_sr"],
                "train_NN_deploy_NN": c_nn["cf_sr"],
            },
            "cells_succ_pl_m": {
                "train_CFM_deploy_CFM": c_cc["succ_pl_mean"],
                "train_CFM_deploy_NN": c_cn["succ_pl_mean"],
                "train_NN_deploy_CFM": c_nc["succ_pl_mean"],
                "train_NN_deploy_NN": c_nn["succ_pl_mean"],
            },
            "cells_damage_mean": {
                "train_CFM_deploy_CFM": c_cc["damage_mean"],
                "train_CFM_deploy_NN": c_cn["damage_mean"],
                "train_NN_deploy_CFM": c_nc["damage_mean"],
                "train_NN_deploy_NN": c_nn["damage_mean"],
            },
            "deploy_effect_given_train_CFM_cf_sr": deploy_given_cfm,
            "deploy_effect_given_train_NN_cf_sr": deploy_given_nn,
            "train_effect_given_deploy_CFM_cf_sr": train_given_cfm,
            "train_effect_given_deploy_NN_cf_sr": train_given_nn,
            "interaction_did_cf_sr": interaction_cf_sr,
            "interaction_did_damage": interaction_dmg,
        }

    # 5) 跨训练种子稳健性汇总（严格种子级单位 n=len(seeds)，含全部内部组、全部外部对照及 6 项内部消融的逐种子配对明细）
    cross_seed_groups: dict[str, Any] = {}
    for grp in INTERNAL_GROUP_SPECS:
        gname = grp["group_name"]
        s_objs = [arm_summaries[f"{gname}_s{sd}"]["iid_confirm_320"] for sd in seeds]
        c_objs = [arm_summaries[f"{gname}_s{sd}"]["continual_track_supportive"] for sd in seeds]
        cross_seed_groups[gname] = {
            "seeds": seeds,
            "iid_cf_sr": _seed_level_stats([x["cf_sr"] for x in s_objs]),
            "iid_sr": _seed_level_stats([x["sr"] for x in s_objs]),
            "iid_par_count": _seed_level_stats([float(x["par_count"]) for x in s_objs]),
            "iid_damage_mean": _seed_level_stats([x["damage_mean"] for x in s_objs]),
            "iid_succ_pl_mean": _seed_level_stats([x["succ_pl_mean"] for x in s_objs if x["succ_pl_mean"] is not None]),
            "iid_succ_pt_mean": _seed_level_stats([x["succ_pt_mean"] for x in s_objs if x["succ_pt_mean"] is not None]),
            "iid_succ_ec_mean": _seed_level_stats([x["succ_ec_mean"] for x in s_objs if x["succ_ec_mean"] is not None]),
            "iid_succ_sm_mean": _seed_level_stats([x["succ_sm_mean"] for x in s_objs if x["succ_sm_mean"] is not None]),
            "continual_track_mean_cf_sr": _seed_level_stats([x["track_mean_cf_sr"] for x in c_objs]),
        }

    cross_seed_vs_external: dict[str, Any] = {}
    for ext in EXTERNAL_BASELINE_SPECS:
        ename = ext["arm_name"]
        per_sd_rows = []
        for idx_s, sd in enumerate(seeds):
            per_sd_rows.append(
                _compute_iid_paired_contrast_v3(
                    f"coevo_ecs_cfm_on_s{sd}_vs_{ename}",
                    "cross_seed_robustness_descriptive",
                    all_eps[f"coevo_ecs_cfm_on_s{sd}"]["iid_confirm_320"],
                    all_eps[ename]["iid_confirm_320"],
                    min_meaningful_gain=0.03,
                    boot_seed=20260900 + idx_s * 10,
                )
            )
        cross_seed_vs_external[ename] = {
            "cf_sr_diff_seed_level": _seed_level_stats([r["cf_sr_diff"] for r in per_sd_rows]),
            "delta_damage_seed_level": _seed_level_stats([r["delta_damage_mean"] for r in per_sd_rows]),
            "both_success_dpl_seed_level": _seed_level_stats(
                [r["both_success_delta_pl_m"] for r in per_sd_rows if r["both_success_delta_pl_m"] is not None]
            ),
            "both_cf_success_dpl_seed_level": _seed_level_stats(
                [r["both_cf_success_delta_pl_m"] for r in per_sd_rows if r["both_cf_success_delta_pl_m"] is not None]
            ),
            "per_seed_contrasts": {f"seed_{sd}": r for sd, r in zip(seeds, per_sd_rows)},
        }

    cross_seed_internal_ablations: dict[str, Any] = {}
    for idx_c, (cname, arm_a_t, arm_b_t) in enumerate(proto["secondary_internal_ablation_family"]["contrasts"]):
        per_sd_abl = []
        for idx_s, sd in enumerate(seeds):
            aa = arm_a_t.replace("_s0", f"_s{sd}")
            bb = arm_b_t.replace("_s0", f"_s{sd}")
            per_sd_abl.append(
                _compute_iid_paired_contrast_v3(
                    f"{cname}_s{sd}",
                    "cross_seed_internal_ablation_descriptive",
                    all_eps[aa]["iid_confirm_320"],
                    all_eps[bb]["iid_confirm_320"],
                    min_meaningful_gain=float(proto["secondary_internal_ablation_family"]["practical_margin_cf_sr"]),
                    boot_seed=20261200 + idx_c * 30 + idx_s * 10,
                )
            )
        cross_seed_internal_ablations[cname] = {
            "cf_sr_diff_seed_level": _seed_level_stats([r["cf_sr_diff"] for r in per_sd_abl]),
            "delta_damage_seed_level": _seed_level_stats([r["delta_damage_mean"] for r in per_sd_abl]),
            "both_success_dpl_seed_level": _seed_level_stats(
                [r["both_success_delta_pl_m"] for r in per_sd_abl if r["both_success_delta_pl_m"] is not None]
            ),
            "both_cf_success_dpl_seed_level": _seed_level_stats(
                [r["both_cf_success_delta_pl_m"] for r in per_sd_abl if r["both_cf_success_delta_pl_m"] is not None]
            ),
            "both_success_dsm_seed_level": _seed_level_stats(
                [r["both_success_delta_sm"] for r in per_sd_abl if r["both_success_delta_sm"] is not None]
            ),
            "both_cf_success_dsm_seed_level": _seed_level_stats(
                [r["both_cf_success_delta_sm"] for r in per_sd_abl if r["both_cf_success_delta_sm"] is not None]
            ),
            "per_seed_contrasts": {f"seed_{sd}": r for sd, r in zip(seeds, per_sd_abl)},
        }

    # 5b) 对称 latest.pt (@1M 步实训末点) 跨种子敏感性汇总（严格位于主确证家族之外）
    latest1m_groups: dict[str, Any] = {}
    for grp in LATEST1M_SENSITIVITY_GROUP_SPECS:
        gname = grp["group_name"]
        s_objs = [arm_summaries[f"{gname}_s{sd}"]["iid_confirm_320"] for sd in seeds]
        c_objs = [arm_summaries[f"{gname}_s{sd}"]["continual_track_supportive"] for sd in seeds]
        latest1m_groups[gname] = {
            "seeds": seeds,
            "iid_cf_sr": _seed_level_stats([x["cf_sr"] for x in s_objs]),
            "iid_sr": _seed_level_stats([x["sr"] for x in s_objs]),
            "iid_par_count": _seed_level_stats([float(x["par_count"]) for x in s_objs]),
            "iid_damage_mean": _seed_level_stats([x["damage_mean"] for x in s_objs]),
            "iid_succ_pl_mean": _seed_level_stats([x["succ_pl_mean"] for x in s_objs if x["succ_pl_mean"] is not None]),
            "iid_succ_pt_mean": _seed_level_stats([x["succ_pt_mean"] for x in s_objs if x["succ_pt_mean"] is not None]),
            "iid_succ_ec_mean": _seed_level_stats([x["succ_ec_mean"] for x in s_objs if x["succ_ec_mean"] is not None]),
            "iid_succ_sm_mean": _seed_level_stats([x["succ_sm_mean"] for x in s_objs if x["succ_sm_mean"] is not None]),
            "continual_track_mean_cf_sr": _seed_level_stats([x["track_mean_cf_sr"] for x in c_objs]),
        }

    latest1m_coevo_vs_nn: list[dict[str, Any]] = []
    for idx_s, sd in enumerate(seeds):
        latest1m_coevo_vs_nn.append(
            _compute_iid_paired_contrast_v3(
                f"latest1m_coevo_vs_nn_s{sd}",
                "latest1m_sensitivity_descriptive",
                all_eps[f"coevo_ecs_cfm_on_latest_s{sd}"]["iid_confirm_320"],
                all_eps[f"nn_ecs_cfm_on_latest_s{sd}"]["iid_confirm_320"],
                min_meaningful_gain=0.03,
                boot_seed=20261000 + idx_s * 10,
            )
        )
    latest1m_vs_big3: dict[str, Any] = {}
    for ename in ("ext_sff", "ext_nar4tsp", "ext_lkh3"):
        per_sd = []
        for idx_s, sd in enumerate(seeds):
            per_sd.append(
                _compute_iid_paired_contrast_v3(
                    f"latest1m_coevo_s{sd}_vs_{ename}",
                    "latest1m_sensitivity_descriptive",
                    all_eps[f"coevo_ecs_cfm_on_latest_s{sd}"]["iid_confirm_320"],
                    all_eps[ename]["iid_confirm_320"],
                    min_meaningful_gain=0.03,
                    boot_seed=20261050 + idx_s * 10,
                )
            )
        latest1m_vs_big3[ename] = {
            "cf_sr_diff_seed_level": _seed_level_stats([r["cf_sr_diff"] for r in per_sd]),
            "both_success_dpl_seed_level": _seed_level_stats(
                [r["both_success_delta_pl_m"] for r in per_sd if r["both_success_delta_pl_m"] is not None]
            ),
            "per_seed_contrasts": {f"seed_{sd}": r for sd, r in zip(seeds, per_sd)},
        }

    # 6) 连续部署轨级支持性对照（n=10 tracks，绝不并入逐回合 McNemar/CP）
    continual_track_contrasts: list[dict[str, Any]] = []
    cont_pairs = [
        ("cont_primary_vs_ext_sff", f"coevo_ecs_cfm_on_s{canon_s}", "ext_sff"),
        ("cont_primary_vs_ext_nar4tsp", f"coevo_ecs_cfm_on_s{canon_s}", "ext_nar4tsp"),
        ("cont_primary_vs_ext_lkh3", f"coevo_ecs_cfm_on_s{canon_s}", "ext_lkh3"),
        ("cont_ablation_rh_mpr_on_vs_off", f"coevo_ecs_cfm_on_s{canon_s}", f"coevo_ecs_cfm_off_s{canon_s}"),
        ("cont_ablation_ecs_vs_scheme_b_on", f"coevo_ecs_cfm_on_s{canon_s}", f"scheme_b_cfm_on_s{canon_s}"),
        ("cont_ablation_deploy_cfm_vs_nn", f"coevo_ecs_cfm_on_s{canon_s}", f"coevo_ecs_nn_on_s{canon_s}"),
        ("cont_ablation_train_cfm_vs_nn", f"coevo_ecs_cfm_on_s{canon_s}", f"nn_ecs_cfm_on_s{canon_s}"),
    ]
    for idx, (cname, arm_a, arm_b) in enumerate(cont_pairs):
        continual_track_contrasts.append(
            _compute_continual_track_contrast_v3(
                cname,
                all_eps[arm_a]["continual_dynamic"],
                all_eps[arm_b]["continual_dynamic"],
                expected_track_by_key=expected_track_by_key,
                boot_seed=20261100 + idx * 10,
            )
        )

    report = {
        "benchmark": "coevo_v3_phase3b_unblinded_confirmation_600k",
        "manifest_sha256": verified_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(manifest.get("smoke", False)),
        "runtime_env_fingerprint": runtime_env_fp,
        "unblinded_once_all_arms_complete": True,
        "num_arms": len(arm_order),
        "total_wall_seconds": float(total_wall_seconds),
        "iid_realized_composition": {
            "num_episodes": int(manifest["iid_confirm_320"]["num_cases"]),
            "realized_family_counts": copy.deepcopy(manifest["iid_confirm_320"]["realized_family_counts"]),
            "realized_structured_subtypes": copy.deepcopy(manifest["iid_confirm_320"]["realized_structured_subtypes"]),
            "realized_ood_conditions": copy.deepcopy(manifest["iid_confirm_320"]["realized_ood_conditions"]),
        },
        "primary_confirmatory_verdict": {
            "family_name": "primary_vs_native_external_big3",
            "canonical_seed": canon_s,
            "all_3_directional_positive_confirmed": primary_all_positive,
            "all_3_superior_practical_ge_3pp": primary_all_practical,
            "contrasts": primary_rows,
        },
        "secondary_external_remaining4": {
            "inference_role": "pre_registered_secondary_within_family_only",
            "contrasts": sec_ext_rows,
        },
        "secondary_internal_ablations_seed0": {
            "inference_role": "pre_registered_secondary_internal_ablation_within_family_only",
            "contrasts": sec_abl_rows,
        },
        "two_by_two_train_deploy_interaction": {
            "analysis_unit": "per_seed_and_seed_level_n3",
            "per_seed": two_by_two_per_seed,
            "interaction_did_cf_sr_seed_level": _seed_level_stats(did_cf_sr_vals),
            "interaction_did_damage_seed_level": _seed_level_stats(did_dmg_vals),
        },
        "cross_seed_robustness_n3": {
            "analysis_unit": "training_seed (never pooled as 960 iid episodes)",
            "internal_groups": cross_seed_groups,
            "main_method_vs_all_7_external": cross_seed_vs_external,
            "internal_ablations_per_seed_and_seed_level": cross_seed_internal_ablations,
        },
        "latest1m_sensitivity_n3": {
            "inference_role": "pre_registered_symmetric_latest1m_sensitivity_outside_primary_family",
            "analysis_unit": "training_seed (n=3)",
            "groups": latest1m_groups,
            "coevo_ecs_vs_nn_ecs_per_seed": {f"seed_{sd}": r for sd, r in zip(seeds, latest1m_coevo_vs_nn)},
            "coevo_ecs_vs_nn_ecs_seed_level": {
                "cf_sr_diff": _seed_level_stats([r["cf_sr_diff"] for r in latest1m_coevo_vs_nn]),
                "both_success_dpl_m": _seed_level_stats(
                    [r["both_success_delta_pl_m"] for r in latest1m_coevo_vs_nn if r["both_success_delta_pl_m"] is not None]
                ),
                "both_cf_success_dpl_m": _seed_level_stats(
                    [r["both_cf_success_delta_pl_m"] for r in latest1m_coevo_vs_nn if r["both_cf_success_delta_pl_m"] is not None]
                ),
                "both_success_dsm": _seed_level_stats(
                    [r["both_success_delta_sm"] for r in latest1m_coevo_vs_nn if r["both_success_delta_sm"] is not None]
                ),
            },
            "coevo_ecs_latest_vs_external_big3": latest1m_vs_big3,
        },
        "continual_track_supportive_n10": {
            "analysis_unit": "independent_track (n=10)",
            "contrasts": continual_track_contrasts,
        },
        "arm_summaries": arm_summaries,
    }
    # 写盘前先验证完整 JSON 无 NaN/Inf 可序列化
    json.dumps(report, allow_nan=False)
    return report


def run_phase3b_confirmation(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    out_dir: str | Path = DEFAULT_PHASE3B_OUT_ROOT,
    device: str = "cuda",
    resume: bool = False,
    allow_read_published: bool = False,
) -> dict[str, Any]:
    """按冻结清单执行 Phase 3B 34 臂封闭盲测暂存，先完成全内存统计与校验再一次性解盲发布确证报告。"""
    manifest, verified_sha = verify_phase3b_manifest(
        manifest_path, expected_manifest_sha256=expected_manifest_sha256
    )
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    published_root = out_root / "published_arms"
    report_path = out_root / "phase3b_confirmation_report.json"
    report_sha_path = out_root / "phase3b_confirmation_report.sha256"

    any_published_artifact = any(p.exists() or p.is_symlink() for p in (published_root, report_path, report_sha_path))
    if any_published_artifact:
        if allow_read_published:
            if (
                not report_path.exists()
                or report_path.is_symlink()
                or not report_sha_path.exists()
                or report_sha_path.is_symlink()
            ):
                raise RuntimeError(
                    f"检测到不完整或被符号链接污染的已发布痕迹（拒绝只读返回）：{out_root}"
                )
            recorded_sha = report_sha_path.read_text(encoding="utf-8").strip().split()[0].lower()
            actual_rsha = sha256_file(report_path)
            if actual_rsha != recorded_sha:
                raise RuntimeError(f"已发布报告 SHA256 校验失败：{actual_rsha} != {recorded_sha}")
            pub_rep = json.loads(report_path.read_text(encoding="utf-8"))
            if pub_rep.get("manifest_sha256") != verified_sha:
                raise RuntimeError(
                    f"已发布报告 manifest_sha256 与当前核验清单不一致：{pub_rep.get('manifest_sha256')} != {verified_sha}"
                )
            return pub_rep
        raise RuntimeError(
            f"检测到已解盲发布痕迹（published_arms / report / .sha256），严格禁止覆盖重跑：{out_root}。"
            "（如需只读读取已发布报告，请传入 allow_read_published=True。）"
        )

    dev = str(resolve_device(device))
    # 与 load_checkpoint 保持完全一致的单线程 CPU 绑定，避免第 1 臂加载检查点前后 torch_num_threads 漂移影响计时与 --resume 指纹
    torch.set_num_threads(1)
    runtime_env_fp = collect_runtime_env_fingerprint(dev)
    expected_keys_by_suite = _expected_suite_case_keys(manifest)
    expected_track_by_key = _expected_continual_track_by_key(manifest)
    staging_root = out_root / ".blind_staging"
    if staging_root.is_symlink():
        raise RuntimeError(f"严禁符号链接污染盲态暂存根目录：{staging_root}")
    staging_root.mkdir(parents=True, exist_ok=True)

    controller_cache: dict[str, tuple[Any, Any]] = {}
    all_eps: dict[str, dict[str, list[dict[str, Any]]]] = {}
    arm_wall: dict[str, float] = {}
    arm_order = list(manifest["arm_order"])
    t_all0 = time.perf_counter()

    for arm_name in arm_order:
        acfg = manifest["arms"][arm_name]
        recs, meta = _evaluate_one_phase3b_arm(
            arm_name,
            acfg,
            manifest,
            staging_arm_dir=staging_root / arm_name,
            manifest_sha=verified_sha,
            device=dev,
            controller_cache=controller_cache,
            runtime_env_fp=runtime_env_fp,
            expected_keys_by_suite=expected_keys_by_suite,
            expected_track_by_key=expected_track_by_key,
            resume=resume,
        )
        all_eps[arm_name] = recs
        arm_wall[arm_name] = float(meta["wall_seconds"])

    # === 全部 34 臂完成：先在内存中完成全臂校验与全部统计分析，再一次性解盲写盘 ===
    total_wall_s = float(time.perf_counter() - t_all0)
    report = _build_phase3b_unblinded_report(
        manifest=manifest,
        verified_sha=verified_sha,
        runtime_env_fp=runtime_env_fp,
        all_eps=all_eps,
        arm_wall=arm_wall,
        total_wall_seconds=total_wall_s,
        expected_keys_by_suite=expected_keys_by_suite,
        expected_track_by_key=expected_track_by_key,
    )

    published_root.mkdir(parents=True, exist_ok=False)
    for arm_name in arm_order:
        pdir = published_root / arm_name
        write_json(pdir / "iid_confirm_320" / "episodes.json", all_eps[arm_name]["iid_confirm_320"])
        write_json(pdir / "iid_confirm_320" / "summary.json", summarize_records(all_eps[arm_name]["iid_confirm_320"]))
        write_json(pdir / "continual_dynamic" / "episodes.json", all_eps[arm_name]["continual_dynamic"])
        write_json(pdir / "continual_dynamic" / "summary.json", summarize_records(all_eps[arm_name]["continual_dynamic"]))
    write_json(report_path, report)
    rsha = sha256_file(report_path)
    report_sha_path.write_text(f"{rsha}  {report_path.name}\n", encoding="utf-8")
    print(f"\n[Phase3B] One-shot unblinded report published: {report_path} (SHA256={rsha})", flush=True)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CoEvo v3 Phase 3B：confirm_v3_600k 单次盲测确证基准（28 臂）")
    p.add_argument("--freeze-manifest", action="store_true", help="生成 confirm_v3_600k 场景并冻结清单")
    p.add_argument("--run-all", action="store_true", help="核验冻结清单后盲态暂存全部 28 臂并一次性解盲")
    p.add_argument("--expected-manifest-sha256", type=str, default=None, help="冻结清单 SHA256")
    p.add_argument("--expected-phase3a-report-sha256", type=str, default=None, help="已审计 Phase 3A 报告 SHA256")
    p.add_argument("--phase3a-root", type=str, default=DEFAULT_PHASE3A_OUT_ROOT, help="Phase 3A 输出根目录")
    p.add_argument("--scene-root", type=str, default=DEFAULT_CONFIRM_V3_SCENE_ROOT, help="confirm_v3_600k 场景根目录")
    p.add_argument("--out-dir", type=str, default=DEFAULT_PHASE3B_OUT_ROOT, help="Phase 3B 输出根目录")
    p.add_argument("--device", type=str, default="cuda", help="执行设备（cuda / cpu）")
    p.add_argument("--resume", action="store_true", help="安全恢复已通过核验的盲态暂存臂")
    p.add_argument("--smoke", action="store_true", help="轻量烟测模式")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root = project_path(args.out_dir)
    mp = out_root / "phase3b_confirmation_manifest.json"
    if args.freeze_manifest:
        mpath, msha = generate_and_freeze_phase3b_manifest(
            out_dir=out_root,
            scene_root=args.scene_root,
            phase3a_root=args.phase3a_root,
            expected_phase3a_report_sha256=args.expected_phase3a_report_sha256,
            smoke=args.smoke,
        )
        print(f"[Phase3B] 冻结清单已生成：{mpath}", flush=True)
        print(f"[Phase3B] 独立 SHA256：{msha}", flush=True)
        return
    if args.run_all:
        if not args.expected_manifest_sha256:
            raise RuntimeError("--run-all 必须提供 --expected-manifest-sha256")
        run_phase3b_confirmation(
            mp,
            expected_manifest_sha256=args.expected_manifest_sha256,
            out_dir=out_root,
            device=args.device,
            resume=args.resume,
        )
        return
    raise SystemExit("请指定 --freeze-manifest 或 --run-all")


if __name__ == "__main__":
    main()
