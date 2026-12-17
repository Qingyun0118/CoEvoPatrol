"""DPW-CoEvo Step 3A（路线 1）：dynamic_v2 七套件（400 例）正交公平对照矩阵（零新训练）。

严格科学口径与变量控制（Antigravity + Codex 共识方案）：
  1. 严格保护 holdout50k 不再复用：本脚本仅在已知 dev 套件 dynamic_v2（7 套件 400 例）上执行正交归因与
     系统级诊断，不触碰 Results/shared_scenes/dynamic_v2_holdout50k/，不作最终未揭盲独立确认结论。
  2. 两张严格分离的矩阵，绝不混淆“规划器归因”与“底层控制器差异”：
     - Table 1（规划器归因表，共享同一冻结 TD3_latest，8 臂）：
         {CFM_step0, SFF*, NAR4TSP, LKH-3} × {无护盾 OFF, 同一精简 H=4/hold=1 护盾 ON}
     - Table 2（系统级对照表，各自原生微调 best.pt TD3，6 臂）：
         {SFF*, NAR4TSP, LKH-3} × {无护盾 OFF, 同一精简 H=4/hold=1 护盾 ON}
  3. 统一环境、局部观测、CRN 与零特权边界：
     - 全程零在线校准（enable_online_calibration=False）、零在线 SysID、keep_online_state=False、
       零中途重规划、零近场压力推演；
     - 所有护盾 ON 臂共享完全相同的 Step 3 默认精简护盾（H=4 / 2.0s, escape_hold=1, trigger_clear=7.5m,
       trigger_proj_s=2.0s, d_safe=1.2m, radius_inflate=1.25, timeout_ms=8.0ms）；
     - 每个规划器保持原生重规划节奏（CFM_step0 闭环每点重规划；SFF*/NAR4TSP/LKH-3 开环首帧规划），
       统一并列报告：每航次决策次数、单决策高层耗时（IT/dec mean/p50/p95）、每航次累计高层规划耗时
       （IT/ep mean/p50/p95）、护盾单步/触发/每航次累计耗时，以及高层+护盾每航次总开销。
  4. 统计与防篡改口径：
     - 跑前冻结 step3a_manifest.json + 独立 step3a_manifest.sha256，锁齐全部 7 套件（含 continual 全部 track）、
       全部 6 个权重检查点、全部核心代码依赖（含外部规划器）、14 臂配置与预注册统计协议；--run-all 强制校验
       --expected-manifest-sha256；
     - 合并 400 例推断对应 dynamic_v2 固定配额混合分布（100/30/30/30/30/100/80），同时完整保留 7 场景族分列；
     - 各预注册家族分别在配对二项/固定配额混合抽样模型下独立控制有限样本 FWER<=0.05（alpha_zero=0.025
       Holm-McNemar + alpha_ci=0.025/m 同步精确 Clopper-Pearson 联合区间 + 8 态对称判定）；
     - Planner × Shield 交互项 DiD 作为开发诊断，报告四臂配对点估计、7 套件分列、按固定配额分层的描述性配对
       Bootstrap 95% 区间及 continual_dynamic 按 track 聚类的敏感性汇总（不以符号翻转置换作一般均值交互的
       确证检验）。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import torch

from Decision.coevo.selector import clear_model_cache
from Env.env import ENV_PHYSICS_VERSION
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
    CORE_DEPENDENCY_FILES as STEP2B_CORE_DEPENDENCY_FILES,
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
from experiments.dynamic_benchmark.run_baselines import build_baseline_decision_config
from runtime import load_checkpoint, project_path, resolve_device, write_json

DEFAULT_TD3_LATEST_CKPT = "Results/coevo_experiments/fair_v2/coevolution_fulltask_dream/round_1/td3/latest.pt"
DEFAULT_CFM_STEP0_CKPT = "Results/coevo_experiments/fair_v2/dpw_step0/coevo_cfm_step0.pt"
DEFAULT_EXT_MODELS_DIR = "Results/dynamic_v2_nowall_baselines/external_models/full/seed_0_steps_800"
DEFAULT_FT_SFF_CKPT = (
    "Results/dynamic_v2_nowall_baselines/finetune/TD3/pi1_external_baseline/ft_sff_full/closed/seed_0/models/best.pt"
)
DEFAULT_FT_NAR4TSP_CKPT = (
    "Results/dynamic_v2_nowall_baselines/finetune/TD3/pi1_external_baseline/ft_nar4tsp_full/closed/seed_0/models/best.pt"
)
DEFAULT_FT_LKH3_CKPT = (
    "Results/dynamic_v2_nowall_baselines/finetune/TD3/pi1_external_baseline/ft_lkh3_full/closed/seed_0/models/best.pt"
)
DEFAULT_STEP3A_OUT_ROOT = "Results/coevo_experiments/fair_v2/dpw_step3a_orthogonal"

# Step 3 默认精简护盾配置（经 Step 2B 冻结结果锁定 H=4, hold=1）
LEAN_SHIELD_CONFIG: dict[str, Any] = {
    "shield_mode": "rollout",
    "shield_horizon": 4,
    "shield_escape_hold": 1,
    "shield_trigger_clear": 7.5,
    "shield_trigger_proj_s": 2.0,
    "shield_d_safe": 1.2,
    "shield_radius_inflate": 1.25,
    "shield_timeout_ms": 8.0,
}

# 纳入 Step 3A 版本指纹的全部核心代码依赖（在 Step 2B 18 文件基础上补齐外部规划器与统一评估脚手架）
STEP3A_CORE_DEPENDENCY_FILES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *STEP2B_CORE_DEPENDENCY_FILES,
            "Decision/geometry.py",
            "Decision/external/__init__.py",
            "Decision/external/cost_models.py",
            "Decision/external/traditional.py",
            "Decision/external/neural_models.py",
            "Decision/external/neural_selectors.py",
            "experiments/dynamic_benchmark/run_baselines.py",
            "experiments/coevo_benchmark/eval_harness.py",
            "experiments/coevo_benchmark/run_step3a_orthogonal.py",
        )
    )
)


def _make_arm(
    *,
    table: str,
    planner: str,
    controller_key: str,
    enable_shield: bool,
    replan_mode: str,
    description: str,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "table": table,
        "planner": planner,
        "controller_key": controller_key,
        "replan_mode": replan_mode,
        "enable_safety_shield": bool(enable_shield),
        "description": description,
    }
    if enable_shield:
        cfg.update(LEAN_SHIELD_CONFIG)
    return cfg


# 预注册 14 臂冻结矩阵（Table 1: 8 臂共享 TD3_latest 规划器归因；Table 2: 6 臂各自原生微调 TD3 系统级对照）
PRE_REGISTERED_ARMS_STEP3A: dict[str, dict[str, Any]] = {
    # Table 1: Shared TD3_latest
    "t1_cfm_off": _make_arm(
        table="table1_shared_td3",
        planner="CFM_step0",
        controller_key="td3_latest",
        enable_shield=False,
        replan_mode="closed_loop",
        description="Table1 共享 TD3_latest + CFM_step0（闭环原生，无在线校准，无护盾）",
    ),
    "t1_cfm_on": _make_arm(
        table="table1_shared_td3",
        planner="CFM_step0",
        controller_key="td3_latest",
        enable_shield=True,
        replan_mode="closed_loop",
        description="Table1 共享 TD3_latest + CFM_step0（闭环原生）+ 精简护盾 H=4/hold=1",
    ),
    "t1_sff_off": _make_arm(
        table="table1_shared_td3",
        planner="SFF*",
        controller_key="td3_latest",
        enable_shield=False,
        replan_mode="open_loop",
        description="Table1 共享 TD3_latest + SFF*（开环原生，无护盾）",
    ),
    "t1_sff_on": _make_arm(
        table="table1_shared_td3",
        planner="SFF*",
        controller_key="td3_latest",
        enable_shield=True,
        replan_mode="open_loop",
        description="Table1 共享 TD3_latest + SFF*（开环原生）+ 精简护盾 H=4/hold=1",
    ),
    "t1_nar4tsp_off": _make_arm(
        table="table1_shared_td3",
        planner="NAR4TSP",
        controller_key="td3_latest",
        enable_shield=False,
        replan_mode="open_loop",
        description="Table1 共享 TD3_latest + NAR4TSP（开环原生，无护盾）",
    ),
    "t1_nar4tsp_on": _make_arm(
        table="table1_shared_td3",
        planner="NAR4TSP",
        controller_key="td3_latest",
        enable_shield=True,
        replan_mode="open_loop",
        description="Table1 共享 TD3_latest + NAR4TSP（开环原生）+ 精简护盾 H=4/hold=1",
    ),
    "t1_lkh3_off": _make_arm(
        table="table1_shared_td3",
        planner="LKH-3",
        controller_key="td3_latest",
        enable_shield=False,
        replan_mode="open_loop",
        description="Table1 共享 TD3_latest + LKH-3（开环原生，无护盾）",
    ),
    "t1_lkh3_on": _make_arm(
        table="table1_shared_td3",
        planner="LKH-3",
        controller_key="td3_latest",
        enable_shield=True,
        replan_mode="open_loop",
        description="Table1 共享 TD3_latest + LKH-3（开环原生）+ 精简护盾 H=4/hold=1",
    ),
    # Table 2: Native finetuned best.pt TD3 (system-level only, not planner attribution)
    "t2_sff_own_off": _make_arm(
        table="table2_native_td3",
        planner="SFF*",
        controller_key="ft_sff_best",
        enable_shield=False,
        replan_mode="open_loop",
        description="Table2 原生微调 TD3 (ft_sff_full/best.pt) + SFF*（开环，无护盾）",
    ),
    "t2_sff_own_on": _make_arm(
        table="table2_native_td3",
        planner="SFF*",
        controller_key="ft_sff_best",
        enable_shield=True,
        replan_mode="open_loop",
        description="Table2 原生微调 TD3 (ft_sff_full/best.pt) + SFF* + 精简护盾 H=4/hold=1",
    ),
    "t2_nar4tsp_own_off": _make_arm(
        table="table2_native_td3",
        planner="NAR4TSP",
        controller_key="ft_nar4tsp_best",
        enable_shield=False,
        replan_mode="open_loop",
        description="Table2 原生微调 TD3 (ft_nar4tsp_full/best.pt) + NAR4TSP（开环，无护盾）",
    ),
    "t2_nar4tsp_own_on": _make_arm(
        table="table2_native_td3",
        planner="NAR4TSP",
        controller_key="ft_nar4tsp_best",
        enable_shield=True,
        replan_mode="open_loop",
        description="Table2 原生微调 TD3 (ft_nar4tsp_full/best.pt) + NAR4TSP + 精简护盾 H=4/hold=1",
    ),
    "t2_lkh3_own_off": _make_arm(
        table="table2_native_td3",
        planner="LKH-3",
        controller_key="ft_lkh3_best",
        enable_shield=False,
        replan_mode="open_loop",
        description="Table2 原生微调 TD3 (ft_lkh3_full/best.pt) + LKH-3（开环，无护盾）",
    ),
    "t2_lkh3_own_on": _make_arm(
        table="table2_native_td3",
        planner="LKH-3",
        controller_key="ft_lkh3_best",
        enable_shield=True,
        replan_mode="open_loop",
        description="Table2 原生微调 TD3 (ft_lkh3_full/best.pt) + LKH-3 + 精简护盾 H=4/hold=1",
    ),
}

STEP3A_PROTOCOL: dict[str, Any] = {
    "scope_statement": (
        "Step 3A 仅在既有 dev 套件 dynamic_v2（7 套件 400 例，固定配额 100/30/30/30/30/100/80）上执行"
        "正交规划器/护盾归因诊断与系统级对照；严格不触碰 holdout50k，不作为 Step 3 最终未揭盲独立确认。"
        "Table 1（共享 TD3_latest）用于分离护盾增益、同护盾规划器差异与交互项，其中规划器间差异天然包含各自"
        "原生开环/闭环重规划节奏差异；Table 2（各自微调 TD3）仅作系统级对照，不据此归因规划器。"
        "统一并列报告非缓存真实求解次数、单次求解 IT/dec、含缓存开销的每航次累计 IT/ep、全部选点回调次数与"
        "护盾每航次总开销，绝不以单次 IT/dec 推断系统级加速倍数。"
    ),
    "multiplicity_control": (
        "五个普通配对比较家族在对应的配对二项/固定配额混合抽样模型假设下，各自独立控制家族有限样本 FWER <= 0.05"
        "（不跨家族合并声明全局 FWER，亦不将其表述为脱离抽样模型的无条件保证；所有结论均附 7 场景族分列）："
        "家族内 alpha_zero=0.025 分配给双向精确 McNemar 的 Holm-Bonferroni 校正，"
        "alpha_ci=0.025 分配给 Bonferroni 同步精确 Clopper-Pearson 联合区间（每组 alpha_k=0.025/m，"
        "每格 alpha_cell=0.025/(2m)）。连续指标（Dmg/PL/PT/EC/Sm）与 Planner×Shield 交互项 DiD 采用按固定"
        "场景配额分层的描述性配对 Bootstrap 95% 区间，并对 continual_dynamic 附 10-track 聚类敏感性汇总；"
        "DiD 仅作开发探索诊断，不报告基于强对称零假设的符号翻转确证 p 值。"
    ),
    "family_fwer_alpha": FAMILY_FWER_ALPHA,
    "family_alpha_zero": FAMILY_ALPHA_ZERO,
    "family_alpha_ci": FAMILY_ALPHA_CI,
    "bootstrap_samples": 4000,
    "bootstrap_seed": 20260301,
    "paired_comparisons": [
        # Family 1: Table 1 shield gain per planner (m=4)
        {"name": "t1_shield_gain_cfm", "family": "t1_shield_gain", "a": "t1_cfm_on", "b": "t1_cfm_off", "min_meaningful_cf_sr_gain": 0.030},
        {"name": "t1_shield_gain_sff", "family": "t1_shield_gain", "a": "t1_sff_on", "b": "t1_sff_off", "min_meaningful_cf_sr_gain": 0.030},
        {"name": "t1_shield_gain_nar4tsp", "family": "t1_shield_gain", "a": "t1_nar4tsp_on", "b": "t1_nar4tsp_off", "min_meaningful_cf_sr_gain": 0.030},
        {"name": "t1_shield_gain_lkh3", "family": "t1_shield_gain", "a": "t1_lkh3_on", "b": "t1_lkh3_off", "min_meaningful_cf_sr_gain": 0.030},
        # Family 2: Table 1 same-shield planner attribution (m=3)
        {"name": "t1_on_cfm_vs_sff", "family": "t1_same_shield_planner", "a": "t1_cfm_on", "b": "t1_sff_on", "min_meaningful_cf_sr_gain": 0.015},
        {"name": "t1_on_cfm_vs_nar4tsp", "family": "t1_same_shield_planner", "a": "t1_cfm_on", "b": "t1_nar4tsp_on", "min_meaningful_cf_sr_gain": 0.015},
        {"name": "t1_on_cfm_vs_lkh3", "family": "t1_same_shield_planner", "a": "t1_cfm_on", "b": "t1_lkh3_on", "min_meaningful_cf_sr_gain": 0.015},
        # Family 3: Table 1 unshielded planner baseline (m=3)
        {"name": "t1_off_cfm_vs_sff", "family": "t1_unshielded_planner", "a": "t1_cfm_off", "b": "t1_sff_off", "min_meaningful_cf_sr_gain": 0.015},
        {"name": "t1_off_cfm_vs_nar4tsp", "family": "t1_unshielded_planner", "a": "t1_cfm_off", "b": "t1_nar4tsp_off", "min_meaningful_cf_sr_gain": 0.015},
        {"name": "t1_off_cfm_vs_lkh3", "family": "t1_unshielded_planner", "a": "t1_cfm_off", "b": "t1_lkh3_off", "min_meaningful_cf_sr_gain": 0.015},
        # Family 4: Table 2 native TD3 system-level shield gain (m=3)
        {"name": "t2_shield_gain_sff_own", "family": "t2_system_shield_gain", "a": "t2_sff_own_on", "b": "t2_sff_own_off", "min_meaningful_cf_sr_gain": 0.030},
        {"name": "t2_shield_gain_nar4tsp_own", "family": "t2_system_shield_gain", "a": "t2_nar4tsp_own_on", "b": "t2_nar4tsp_own_off", "min_meaningful_cf_sr_gain": 0.030},
        {"name": "t2_shield_gain_lkh3_own", "family": "t2_system_shield_gain", "a": "t2_lkh3_own_on", "b": "t2_lkh3_own_off", "min_meaningful_cf_sr_gain": 0.030},
        # Family 5: System-level t1_cfm_on vs Table 2 native shielded baselines (m=3, system-level only)
        {"name": "sys_cfm_on_vs_sff_own_on", "family": "t2_system_vs_ours", "a": "t1_cfm_on", "b": "t2_sff_own_on", "min_meaningful_cf_sr_gain": 0.015},
        {"name": "sys_cfm_on_vs_nar4tsp_own_on", "family": "t2_system_vs_ours", "a": "t1_cfm_on", "b": "t2_nar4tsp_own_on", "min_meaningful_cf_sr_gain": 0.015},
        {"name": "sys_cfm_on_vs_lkh3_own_on", "family": "t2_system_vs_ours", "a": "t1_cfm_on", "b": "t2_lkh3_own_on", "min_meaningful_cf_sr_gain": 0.015},
    ],
    "interaction_contrasts": [
        {"name": "did_cfm_vs_sff", "family": "t1_interaction_did", "a_on": "t1_cfm_on", "a_off": "t1_cfm_off", "b_on": "t1_sff_on", "b_off": "t1_sff_off"},
        {"name": "did_cfm_vs_nar4tsp", "family": "t1_interaction_did", "a_on": "t1_cfm_on", "a_off": "t1_cfm_off", "b_on": "t1_nar4tsp_on", "b_off": "t1_nar4tsp_off"},
        {"name": "did_cfm_vs_lkh3", "family": "t1_interaction_did", "a_on": "t1_cfm_on", "a_off": "t1_cfm_off", "b_on": "t1_lkh3_on", "b_off": "t1_lkh3_off"},
    ],
}


def collect_runtime_env_fingerprint(device: str) -> dict[str, Any]:
    """采集可区分设备与计时硬件的运行环境指纹（用于 --resume 严格一致性校验，防止跨设备混入缓存）。"""
    dev = torch.device(resolve_device(device))
    if dev.type == "cuda":
        idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        norm_dev = f"cuda:{idx}"
        gpu_name: str | None = str(torch.cuda.get_device_name(idx))
    else:
        norm_dev = str(dev.type)
        gpu_name = None
    return {
        "resolved_device": norm_dev,
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "torch_num_threads": int(torch.get_num_threads()),
        "cpu_count": int(os.cpu_count() or 0),
        "machine": str(platform.machine()),
        "hostname": str(platform.node()),
    }


def paired_bootstrap_ci(
    diffs: list[float] | np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 20260301,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """对逐样本/逐聚类配对差值计算确定性百分位 Bootstrap 95% 区间（描述性参考）。"""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n <= 0:
        return None
    if n == 1:
        val = float(arr[0])
        return (val, val)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (0.5 * alpha)))
    hi = float(np.percentile(means, 100.0 * (1.0 - 0.5 * alpha)))
    return (lo, hi)


def stratified_paired_bootstrap_ci(
    diffs_by_stratum: dict[str, list[float]],
    *,
    n_boot: int = 4000,
    seed: int = 20260301,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """按固定场景配额分层重抽样的配对 Bootstrap 95% 区间（描述性参考，保持各套件样本量严格不变）。"""
    strata = [(k, np.asarray(v, dtype=np.float64)) for k, v in sorted(diffs_by_stratum.items()) if len(v) > 0]
    total_n = sum(int(arr.size) for _, arr in strata)
    if total_n <= 0:
        return None
    if total_n == 1:
        val = float(strata[0][1][0])
        return (val, val)
    rng = np.random.default_rng(int(seed))
    boot_sums = np.zeros(int(n_boot), dtype=np.float64)
    for _, arr in strata:
        ns = int(arr.size)
        if ns == 1:
            boot_sums += float(arr[0])
        else:
            idx = rng.integers(0, ns, size=(int(n_boot), ns))
            boot_sums += arr[idx].sum(axis=1)
    boot_means = boot_sums / float(total_n)
    lo = float(np.percentile(boot_means, 100.0 * (0.5 * alpha)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - 0.5 * alpha)))
    return (lo, hi)


def _extract_continual_track_id(ep: dict[str, Any]) -> str:
    if ep.get("track_id"):
        return str(ep["track_id"])
    cid = str(ep.get("case_id", ""))
    return cid.split("_", 1)[0] if "_" in cid else cid


def _continual_track_sensitivity(
    track_cf_diffs: dict[str, list[float]],
    track_dmg_diffs: dict[str, list[float]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any] | None:
    tracks = sorted(track_cf_diffs.keys())
    if not tracks:
        return None
    cf_means = [float(np.mean(track_cf_diffs[t])) for t in tracks]
    dmg_means = [float(np.mean(track_dmg_diffs[t])) for t in tracks]
    return {
        "num_tracks": len(tracks),
        "track_mean_cf_sr_diff": float(np.mean(cf_means)),
        "track_cluster_cf_sr_boot95_descriptive": list(paired_bootstrap_ci(cf_means, n_boot=n_boot, seed=seed) or [0.0, 0.0]),
        "track_mean_damage_diff": float(np.mean(dmg_means)),
        "track_cluster_damage_boot95_descriptive": list(paired_bootstrap_ci(dmg_means, n_boot=n_boot, seed=seed + 1) or [0.0, 0.0]),
        "per_track_cf_sr_diff": {t: float(m) for t, m in zip(tracks, cf_means)},
    }


def summarize_three_axis_timing(
    suite_episodes: dict[str, list[dict[str, Any]]],
    suite_names: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """三轴统一耗时与调用频次统计（严格区分真实非缓存规划求解 vs 开环缓存取点回调）：

    - decisions_per_episode / IT/dec (dec_mean/p50/p95_ms)：仅计入非缓存真实规划求解（排除 open_loop_cached
      与 forced_goal），并与 decision.summary['decision_count'] 逐回合核对；缺 trace 时仅报累计均值，分位数置 None。
    - selector_callbacks_per_episode：另列全部选点回调次数（含开环缓存取点）。
    - plan_ep_mean/p50/p95_ms（IT/ep）：计入整回合全部真实高层规划与缓存查询累计耗时（取自 summary['planning_seconds']）。
    - shield_step_mean_ms / shield_trig_mean_ms / shield_ep_mean_ms 与 total_plan_plus_shield_ep_mean_ms：独立统计护盾开销。
    """
    all_solve_ms: list[float] = []
    all_plan_ep_ms: list[float] = []
    all_shield_ep_ms: list[float] = []
    all_total_ep_ms: list[float] = []
    tot_eps = 0
    tot_decisions = 0
    tot_callbacks = 0
    tot_missing_trace_solve_ms = 0.0
    any_missing_trace = False
    tot_checks = tot_trigs = tot_intervs = tot_dm = tot_to = 0
    tot_sh_all_sec = tot_sh_trig_sec = 0.0
    per_suite: dict[str, Any] = {}

    for sname in suite_names:
        eps = suite_episodes[sname]
        n_ep = len(eps)
        s_solve_ms: list[float] = []
        s_plan_ep_ms: list[float] = []
        s_shield_ep_ms: list[float] = []
        s_total_ep_ms: list[float] = []
        s_num_decisions = 0
        s_num_callbacks = 0
        s_missing_trace_solve_ms = 0.0
        s_has_missing_trace = False
        sc = st = si = sdm = sto = 0
        s_sh_all_sec = s_sh_trig_sec = 0.0

        for ep in eps:
            dec_obj = ep.get("decision") or {}
            trace = dec_obj.get("trace") or []
            sm = dec_obj.get("summary") or {}
            s_num_callbacks += len(trace)

            trace_timed = [it for it in trace if "planning_seconds" in it]
            if trace_timed:
                ep_solve_ms = [
                    float(it["planning_seconds"]) * 1000.0
                    for it in trace_timed
                    if not bool(it.get("open_loop_cached", False)) and not bool(it.get("forced_goal", False))
                ]
                if "decision_count" in sm and int(sm["decision_count"]) != len(ep_solve_ms):
                    raise ValueError(
                        f"非缓存真实求解条数({len(ep_solve_ms)})与 decision_count({sm['decision_count']})不一致："
                        f"suite={sname}, case_id={ep.get('case_id')}, seed={ep.get('seed')}"
                    )
                s_solve_ms.extend(ep_solve_ms)
                s_num_decisions += len(ep_solve_ms)
                if "planning_seconds" in sm:
                    ep_plan_ms = float(sm["planning_seconds"]) * 1000.0
                else:
                    ep_plan_ms = float(sum(float(it["planning_seconds"]) * 1000.0 for it in trace_timed))
            else:
                dc = int(sm.get("decision_count", 0))
                ep_plan_ms = float(sm.get("planning_seconds", 0.0)) * 1000.0
                s_num_decisions += dc
                if dc > 0:
                    s_missing_trace_solve_ms += ep_plan_ms
                    s_has_missing_trace = True
            s_plan_ep_ms.append(ep_plan_ms)

            oc = ep.get("online_control") or {}
            ep_sh_sec = 0.0
            if "shield_checks" in oc:
                sc += int(oc["shield_checks"])
                st += int(oc["shield_triggers"])
                si += int(oc["shield_interventions"])
                sdm += int(oc.get("shield_deadline_misses", 0))
                sto += int(oc["shield_timeout_fallbacks"])
                ep_sh_sec = float(oc.get("shield_total_seconds", oc.get("shield_seconds", 0.0)))
                s_sh_all_sec += ep_sh_sec
                s_sh_trig_sec += float(oc.get("shield_trig_seconds", oc.get("shield_seconds", 0.0)))
            ep_sh_ms = ep_sh_sec * 1000.0
            s_shield_ep_ms.append(ep_sh_ms)
            s_total_ep_ms.append(ep_plan_ms + ep_sh_ms)

        all_solve_ms.extend(s_solve_ms)
        all_plan_ep_ms.extend(s_plan_ep_ms)
        all_shield_ep_ms.extend(s_shield_ep_ms)
        all_total_ep_ms.extend(s_total_ep_ms)
        tot_eps += n_ep
        tot_decisions += s_num_decisions
        tot_callbacks += s_num_callbacks
        tot_missing_trace_solve_ms += s_missing_trace_solve_ms
        any_missing_trace = any_missing_trace or s_has_missing_trace
        tot_checks += sc
        tot_trigs += st
        tot_intervs += si
        tot_dm += sdm
        tot_to += sto
        tot_sh_all_sec += s_sh_all_sec
        tot_sh_trig_sec += s_sh_trig_sec

        s_dec_mean = (
            float((sum(s_solve_ms) + s_missing_trace_solve_ms) / s_num_decisions)
            if s_num_decisions > 0
            else None
        )
        per_suite[sname] = {
            "num_episodes": n_ep,
            "num_decisions": s_num_decisions,
            "decisions_per_episode": float(s_num_decisions / max(1, n_ep)),
            "selector_callbacks_per_episode": float(s_num_callbacks / max(1, n_ep)),
            "dec_mean_ms": s_dec_mean,
            "dec_p50_ms": float(np.percentile(s_solve_ms, 50)) if (s_solve_ms and not s_has_missing_trace) else None,
            "dec_p95_ms": float(np.percentile(s_solve_ms, 95)) if (s_solve_ms and not s_has_missing_trace) else None,
            "plan_ep_mean_ms": float(np.mean(s_plan_ep_ms)) if s_plan_ep_ms else 0.0,
            "plan_ep_p50_ms": float(np.percentile(s_plan_ep_ms, 50)) if s_plan_ep_ms else 0.0,
            "plan_ep_p95_ms": float(np.percentile(s_plan_ep_ms, 95)) if s_plan_ep_ms else 0.0,
            "shield_checks": sc,
            "shield_triggers": st,
            "shield_interventions": si,
            "shield_trigger_rate": float(st / sc) if sc else 0.0,
            "shield_intervention_rate": float(si / sc) if sc else 0.0,
            "shield_deadline_miss_rate": float(sdm / st) if st else 0.0,
            "shield_timeout_fallback_rate": float(sto / st) if st else 0.0,
            "shield_step_mean_ms": float(s_sh_all_sec * 1000.0 / sc) if sc else 0.0,
            "shield_trig_mean_ms": float(s_sh_trig_sec * 1000.0 / st) if st else 0.0,
            "shield_ep_mean_ms": float(np.mean(s_shield_ep_ms)) if s_shield_ep_ms else 0.0,
            "total_plan_plus_shield_ep_mean_ms": float(np.mean(s_total_ep_ms)) if s_total_ep_ms else 0.0,
        }

    ov_dec_mean = (
        float((sum(all_solve_ms) + tot_missing_trace_solve_ms) / tot_decisions)
        if tot_decisions > 0
        else None
    )
    overall = {
        "num_episodes": tot_eps,
        "num_decisions": tot_decisions,
        "decisions_per_episode": float(tot_decisions / max(1, tot_eps)),
        "selector_callbacks_per_episode": float(tot_callbacks / max(1, tot_eps)),
        "dec_mean_ms": ov_dec_mean,
        "dec_p50_ms": float(np.percentile(all_solve_ms, 50)) if (all_solve_ms and not any_missing_trace) else None,
        "dec_p95_ms": float(np.percentile(all_solve_ms, 95)) if (all_solve_ms and not any_missing_trace) else None,
        "plan_ep_mean_ms": float(np.mean(all_plan_ep_ms)) if all_plan_ep_ms else 0.0,
        "plan_ep_p50_ms": float(np.percentile(all_plan_ep_ms, 50)) if all_plan_ep_ms else 0.0,
        "plan_ep_p95_ms": float(np.percentile(all_plan_ep_ms, 95)) if all_plan_ep_ms else 0.0,
        "shield_checks": tot_checks,
        "shield_triggers": tot_trigs,
        "shield_interventions": tot_intervs,
        "shield_deadline_misses": tot_dm,
        "shield_timeout_fallbacks": tot_to,
        "shield_trigger_rate": float(tot_trigs / tot_checks) if tot_checks else 0.0,
        "shield_intervention_rate": float(tot_intervs / tot_checks) if tot_checks else 0.0,
        "shield_deadline_miss_rate": float(tot_dm / tot_trigs) if tot_trigs else 0.0,
        "shield_timeout_fallback_rate": float(tot_to / tot_trigs) if tot_trigs else 0.0,
        "shield_step_mean_ms": float(tot_sh_all_sec * 1000.0 / tot_checks) if tot_checks else 0.0,
        "shield_trig_mean_ms": float(tot_sh_trig_sec * 1000.0 / tot_trigs) if tot_trigs else 0.0,
        "shield_ep_mean_ms": float(np.mean(all_shield_ep_ms)) if all_shield_ep_ms else 0.0,
        "total_plan_plus_shield_ep_mean_ms": float(np.mean(all_total_ep_ms)) if all_total_ep_ms else 0.0,
    }
    return {"overall": overall, "per_suite": per_suite}


def generate_and_freeze_step3a_manifest(
    out_dir: str | Path = DEFAULT_STEP3A_OUT_ROOT,
    *,
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    td3_latest_ckpt: str | Path = DEFAULT_TD3_LATEST_CKPT,
    cfm_step0_ckpt: str | Path = DEFAULT_CFM_STEP0_CKPT,
    ext_models_dir: str | Path = DEFAULT_EXT_MODELS_DIR,
    ft_sff_ckpt: str | Path = DEFAULT_FT_SFF_CKPT,
    ft_nar4tsp_ckpt: str | Path = DEFAULT_FT_NAR4TSP_CKPT,
    ft_lkh3_ckpt: str | Path = DEFAULT_FT_LKH3_CKPT,
    smoke: bool = False,
) -> tuple[Path, str]:
    """冻结 Step 3A dynamic_v2 七套件、全部权重检查点、核心代码依赖与预注册 14 臂协议清单。"""
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    suite_paths = resolve_suite_paths(suite_root)

    suites_meta: dict[str, Any] = {}
    total_episodes = 0
    for sname in ALL_TEST_SUITES:
        sp = suite_paths[sname]
        if sname == "continual_dynamic":
            tracks = []
            n_cases = 0
            for tp in sp:
                data = json.loads(tp.read_text(encoding="utf-8"))
                cases = data["cases"][:2] if smoke else data["cases"]
                n_cases += len(cases)
                tracks.append(
                    {
                        "path": str(tp.resolve()),
                        "num_cases": len(cases),
                        "sha256": sha256_file(tp),
                    }
                )
            suites_meta[sname] = {"tracks": tracks, "num_cases": n_cases}
            total_episodes += n_cases
        else:
            data = json.loads(sp.read_text(encoding="utf-8"))
            cases = data["cases"][:2] if smoke else data["cases"]
            suites_meta[sname] = {
                "path": str(sp.resolve()),
                "num_cases": len(cases),
                "sha256": sha256_file(sp),
            }
            total_episodes += len(cases)

    ext_dir = project_path(ext_models_dir).resolve()
    nar4tsp_ckpt = ext_dir / "nar4tsp.pt"
    ckpt_paths = {
        "td3_latest": project_path(td3_latest_ckpt).resolve(),
        "cfm_step0": project_path(cfm_step0_ckpt).resolve(),
        "nar4tsp_model": nar4tsp_ckpt,
        "ft_sff_best": project_path(ft_sff_ckpt).resolve(),
        "ft_nar4tsp_best": project_path(ft_nar4tsp_ckpt).resolve(),
        "ft_lkh3_best": project_path(ft_lkh3_ckpt).resolve(),
    }
    checkpoints_meta = {
        key: {"path": str(p), "sha256": sha256_file(p)}
        for key, p in ckpt_paths.items()
    }
    code_hashes = {rel: sha256_file(project_path(rel)) for rel in STEP3A_CORE_DEPENDENCY_FILES}

    manifest = {
        "version": 1,
        "benchmark": "step3a_orthogonal_dynamic_v2",
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "suite_root": str(project_path(suite_root).resolve()),
        "ext_models_dir": str(ext_dir),
        "total_episodes": int(total_episodes),
        "suites": suites_meta,
        "checkpoints": checkpoints_meta,
        "code_sha256": code_hashes,
        "arms": copy.deepcopy(PRE_REGISTERED_ARMS_STEP3A),
        "preregistered_protocol": copy.deepcopy(STEP3A_PROTOCOL),
    }
    manifest_path = out_root / "step3a_manifest.json"
    write_json(manifest_path, manifest)
    manifest_sha = sha256_file(manifest_path)
    (out_root / "step3a_manifest.sha256").write_text(f"{manifest_sha}  {manifest_path.name}\n", encoding="utf-8")
    return manifest_path, manifest_sha


def verify_step3a_manifest(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    """严格核验 Step 3A 清单 SHA256、14 臂与协议一致性、7 套件文件、6 个检查点及全部代码依赖。"""
    mp = project_path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"Step 3A 冻结清单不存在：{mp}")
    exp_sha = str(expected_manifest_sha256 or "").strip().lower()
    if len(exp_sha) != 64 or any(c not in "0123456789abcdef" for c in exp_sha):
        raise RuntimeError(f"必须提供合法的 64 位 expected_manifest_sha256，当前为：{expected_manifest_sha256!r}")
    actual_sha = sha256_file(mp)
    if actual_sha != exp_sha:
        raise RuntimeError(f"Step 3A 清单自身 SHA256 失配：{actual_sha} != {exp_sha}")

    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"物理版本失配：{manifest.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if manifest.get("arms") != PRE_REGISTERED_ARMS_STEP3A:
        raise RuntimeError("清单中的 arms 配置与代码中预注册 14 臂配置不一致")
    if manifest.get("preregistered_protocol") != STEP3A_PROTOCOL:
        raise RuntimeError("清单中的 preregistered_protocol 与代码中预注册协议不一致")

    for sname, smeta in manifest["suites"].items():
        if sname == "continual_dynamic":
            for tmeta in smeta["tracks"]:
                actual = sha256_file(tmeta["path"])
                if actual != tmeta["sha256"]:
                    raise RuntimeError(f"continual track SHA256 失配（{tmeta['path']}）：{actual} != {tmeta['sha256']}")
        else:
            actual = sha256_file(smeta["path"])
            if actual != smeta["sha256"]:
                raise RuntimeError(f"场景套件 SHA256 失配（{sname}）：{actual} != {smeta['sha256']}")

    for ckey, cmeta in manifest["checkpoints"].items():
        actual = sha256_file(cmeta["path"])
        if actual != cmeta["sha256"]:
            raise RuntimeError(f"检查点 SHA256 失配（{ckey}）：{actual} != {cmeta['sha256']}")

    code_map = manifest.get("code_sha256", {})
    missing = [f for f in STEP3A_CORE_DEPENDENCY_FILES if f not in code_map]
    if missing:
        raise RuntimeError(f"清单缺少核心代码依赖指纹：{missing}")
    for rel_f, expected_h in code_map.items():
        actual = sha256_file(project_path(rel_f))
        if actual != expected_h:
            raise RuntimeError(f"代码文件 SHA256 失配（{rel_f}）：{actual} != {expected_h}")
    return manifest, actual_sha


def _build_arm_decision_config(
    acfg: dict[str, Any],
    manifest: dict[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    planner = str(acfg["planner"])
    replan_mode = str(acfg["replan_mode"])
    if planner == "CFM_step0":
        return make_coevo_decision_config(
            "coevo_cfm",
            manifest["checkpoints"]["cfm_step0"]["path"],
            device=device,
            replan_mode=replan_mode,
            enable_midleg_replan=False,
            enable_online_calibration=False,
            keep_online_state=False,
            enable_nearfield_stress=False,
        )
    return build_baseline_decision_config(
        planner,
        external_models_dir=Path(manifest["ext_models_dir"]),
        device=device,
        for_evaluation=True,
        replan_mode=replan_mode,
    )


def _summarize_arm_pair_step3a(
    name: str,
    family: str,
    suite_eps_a: dict[str, list[dict[str, Any]]],
    suite_eps_b: dict[str, list[dict[str, Any]]],
    suite_names: list[str],
    min_meaningful_gain: float,
    *,
    n_boot: int = 4000,
    boot_seed: int = 20260301,
) -> dict[str, Any]:
    idx_a = _index_episodes_strict(suite_eps_a, suite_names)
    idx_b = _index_episodes_strict(suite_eps_b, suite_names)
    if set(idx_a.keys()) != set(idx_b.keys()):
        only_a = sorted(set(idx_a.keys()) - set(idx_b.keys()))[:3]
        only_b = sorted(set(idx_b.keys()) - set(idx_a.keys()))[:3]
        raise ValueError(f"配对键集不一致（{name}）：only_a={only_a}, only_b={only_b}")

    keys = sorted(idx_a.keys())
    n = len(keys)
    b10 = b01 = 0
    dmg_diffs: list[float] = []
    dmg_by_suite: dict[str, list[float]] = {s: [] for s in suite_names}
    par_a = par_b = to_a = to_b = 0
    both_pl_d, both_pt_d, both_ec_d, both_sm_d = [], [], [], []
    both_pl_by_s: dict[str, list[float]] = {s: [] for s in suite_names}
    both_pt_by_s: dict[str, list[float]] = {s: [] for s in suite_names}
    both_ec_by_s: dict[str, list[float]] = {s: [] for s in suite_names}
    both_sm_by_s: dict[str, list[float]] = {s: [] for s in suite_names}
    cont_track_cf: dict[str, list[float]] = {}
    cont_track_dmg: dict[str, list[float]] = {}
    per_suite_pairs: dict[str, dict[str, int]] = {s: {"n": 0, "b10": 0, "b01": 0, "net": 0} for s in suite_names}

    for k in keys:
        sname = k[0]
        x = idx_a[k]
        y = idx_b[k]
        xa = bool(x.get("success") and not x.get("collision"))
        yb = bool(y.get("success") and not y.get("collision"))
        per_suite_pairs[sname]["n"] += 1
        if xa and not yb:
            b10 += 1
            per_suite_pairs[sname]["b10"] += 1
        elif yb and not xa:
            b01 += 1
            per_suite_pairs[sname]["b01"] += 1
        ddmg = float(x.get("damage", 0.0)) - float(y.get("damage", 0.0))
        dmg_diffs.append(ddmg)
        dmg_by_suite[sname].append(ddmg)
        if sname == "continual_dynamic":
            tid = _extract_continual_track_id(x)
            cont_track_cf.setdefault(tid, []).append((1.0 if xa else 0.0) - (1.0 if yb else 0.0))
            cont_track_dmg.setdefault(tid, []).append(ddmg)
        if bool(x.get("paralyzed")) or x.get("termination_reason") == "paralyzed":
            par_a += 1
        if bool(y.get("paralyzed")) or y.get("termination_reason") == "paralyzed":
            par_b += 1
        if x.get("termination_reason") == "time_limit":
            to_a += 1
        if y.get("termination_reason") == "time_limit":
            to_b += 1
        if bool(x.get("success")) and bool(y.get("success")):
            dpl = float(x["path_length"]) - float(y["path_length"])
            dpt = float(x["elapsed_time"]) - float(y["elapsed_time"])
            dec = float(x["energy_proxy"]) - float(y["energy_proxy"])
            dsm = float(x["path_smoothness"]) - float(y["path_smoothness"])
            both_pl_d.append(dpl)
            both_pt_d.append(dpt)
            both_ec_d.append(dec)
            both_sm_d.append(dsm)
            both_pl_by_s[sname].append(dpl)
            both_pt_by_s[sname].append(dpt)
            both_ec_by_s[sname].append(dec)
            both_sm_by_s[sname].append(dsm)

    for s in suite_names:
        per_suite_pairs[s]["net"] = per_suite_pairs[s]["b10"] - per_suite_pairs[s]["b01"]

    lo_per, hi_per = paired_diff_exact_cp_ci(b10, b01, n, alpha=0.05)
    return {
        "name": name,
        "family": family,
        "n": n,
        "b10_a_wins": b10,
        "b01_b_wins": b01,
        "net_diff": b10 - b01,
        "cf_sr_diff": (b10 - b01) / max(1, n),
        "cf_sr_diff_per_comp_exact_ci95": [lo_per, hi_per],
        "mcnemar_exact_p": mcnemar_exact(b10, b01),
        "min_meaningful_cf_sr_gain": float(min_meaningful_gain),
        "delta_damage_mean": float(np.mean(dmg_diffs)) if dmg_diffs else 0.0,
        "delta_damage_stratified_boot95_descriptive": list(stratified_paired_bootstrap_ci(dmg_by_suite, n_boot=n_boot, seed=boot_seed) or [0.0, 0.0]),
        "delta_par_count": int(par_a - par_b),
        "delta_timeout_count": int(to_a - to_b),
        "both_success_n": len(both_pl_d),
        "both_success_delta_pl_m": float(np.mean(both_pl_d)) if both_pl_d else None,
        "both_success_delta_pl_stratified_boot95_descriptive": list(stratified_paired_bootstrap_ci(both_pl_by_s, n_boot=n_boot, seed=boot_seed + 1)) if both_pl_d else None,
        "both_success_delta_pt_s": float(np.mean(both_pt_d)) if both_pt_d else None,
        "both_success_delta_pt_stratified_boot95_descriptive": list(stratified_paired_bootstrap_ci(both_pt_by_s, n_boot=n_boot, seed=boot_seed + 2)) if both_pt_d else None,
        "both_success_delta_ec": float(np.mean(both_ec_d)) if both_ec_d else None,
        "both_success_delta_ec_stratified_boot95_descriptive": list(stratified_paired_bootstrap_ci(both_ec_by_s, n_boot=n_boot, seed=boot_seed + 3)) if both_ec_d else None,
        "both_success_delta_sm": float(np.mean(both_sm_d)) if both_sm_d else None,
        "both_success_delta_sm_stratified_boot95_descriptive": list(stratified_paired_bootstrap_ci(both_sm_by_s, n_boot=n_boot, seed=boot_seed + 4)) if both_sm_d else None,
        "per_suite_pairs": per_suite_pairs,
        "continual_track_sensitivity": _continual_track_sensitivity(cont_track_cf, cont_track_dmg, n_boot=n_boot, seed=boot_seed + 5),
    }


def compute_interaction_did(
    name: str,
    family: str,
    eps_a_on: dict[str, list[dict[str, Any]]],
    eps_a_off: dict[str, list[dict[str, Any]]],
    eps_b_on: dict[str, list[dict[str, Any]]],
    eps_b_off: dict[str, list[dict[str, Any]]],
    suite_names: list[str],
    *,
    n_boot: int = 4000,
    boot_seed: int = 20260301,
) -> dict[str, Any]:
    """开发探索诊断：计算 Planner × Shield 四臂配对差分交互项、7 套件分列、固定配额分层描述性区间与 continual 轨级敏感性。"""
    ia_on = _index_episodes_strict(eps_a_on, suite_names)
    ia_off = _index_episodes_strict(eps_a_off, suite_names)
    ib_on = _index_episodes_strict(eps_b_on, suite_names)
    ib_off = _index_episodes_strict(eps_b_off, suite_names)
    key_set = set(ia_on.keys())
    if not (key_set == set(ia_off.keys()) == set(ib_on.keys()) == set(ib_off.keys())):
        raise ValueError(f"交互项四臂配对键集不一致：{name}")

    keys = sorted(key_set)
    did_cf: list[float] = []
    did_dmg: list[float] = []
    gain_a_list: list[float] = []
    gain_b_list: list[float] = []
    did_cf_by_s: dict[str, list[float]] = {s: [] for s in suite_names}
    did_dmg_by_s: dict[str, list[float]] = {s: [] for s in suite_names}
    gain_a_by_s: dict[str, list[float]] = {s: [] for s in suite_names}
    gain_b_by_s: dict[str, list[float]] = {s: [] for s in suite_names}
    cont_track_cf: dict[str, list[float]] = {}
    cont_track_dmg: dict[str, list[float]] = {}

    for k in keys:
        sname = k[0]
        ya1 = 1.0 if (ia_on[k].get("success") and not ia_on[k].get("collision")) else 0.0
        ya0 = 1.0 if (ia_off[k].get("success") and not ia_off[k].get("collision")) else 0.0
        yb1 = 1.0 if (ib_on[k].get("success") and not ib_on[k].get("collision")) else 0.0
        yb0 = 1.0 if (ib_off[k].get("success") and not ib_off[k].get("collision")) else 0.0
        ga = ya1 - ya0
        gb = yb1 - yb0
        d_cf = ga - gb
        da = float(ia_on[k].get("damage", 0.0)) - float(ia_off[k].get("damage", 0.0))
        db = float(ib_on[k].get("damage", 0.0)) - float(ib_off[k].get("damage", 0.0))
        d_dmg = da - db
        gain_a_list.append(ga)
        gain_b_list.append(gb)
        did_cf.append(d_cf)
        did_dmg.append(d_dmg)
        gain_a_by_s[sname].append(ga)
        gain_b_by_s[sname].append(gb)
        did_cf_by_s[sname].append(d_cf)
        did_dmg_by_s[sname].append(d_dmg)
        if sname == "continual_dynamic":
            tid = _extract_continual_track_id(ia_on[k])
            cont_track_cf.setdefault(tid, []).append(d_cf)
            cont_track_dmg.setdefault(tid, []).append(d_dmg)

    per_suite_did = {
        s: {
            "n": len(did_cf_by_s[s]),
            "gain_a_cf_sr": float(np.mean(gain_a_by_s[s])) if gain_a_by_s[s] else 0.0,
            "gain_b_cf_sr": float(np.mean(gain_b_by_s[s])) if gain_b_by_s[s] else 0.0,
            "did_cf_sr": float(np.mean(did_cf_by_s[s])) if did_cf_by_s[s] else 0.0,
            "did_damage_mean": float(np.mean(did_dmg_by_s[s])) if did_dmg_by_s[s] else 0.0,
        }
        for s in suite_names
    }
    return {
        "name": name,
        "family": family,
        "inference_role": "exploratory_dev_diagnostic_only",
        "n": len(keys),
        "gain_a_cf_sr": float(np.mean(gain_a_list)),
        "gain_b_cf_sr": float(np.mean(gain_b_list)),
        "did_cf_sr": float(np.mean(did_cf)),
        "did_cf_sr_stratified_boot95_descriptive": list(stratified_paired_bootstrap_ci(did_cf_by_s, n_boot=n_boot, seed=boot_seed) or [0.0, 0.0]),
        "did_damage_mean": float(np.mean(did_dmg)),
        "did_damage_stratified_boot95_descriptive": list(stratified_paired_bootstrap_ci(did_dmg_by_s, n_boot=n_boot, seed=boot_seed + 10) or [0.0, 0.0]),
        "per_suite_did": per_suite_did,
        "continual_track_sensitivity": _continual_track_sensitivity(cont_track_cf, cont_track_dmg, n_boot=n_boot, seed=boot_seed + 20),
    }


def _evaluate_one_arm(
    arm_name: str,
    acfg: dict[str, Any],
    manifest: dict[str, Any],
    *,
    arm_dir: Path,
    manifest_sha: str,
    device: str,
    controller_cache: dict[str, tuple[Any, Any]],
    runtime_env_fp: dict[str, Any] | None = None,
    resume: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    suite_names = list(ALL_TEST_SUITES)
    smoke = bool(manifest.get("smoke", False))
    cur_runtime_fp = runtime_env_fp if runtime_env_fp is not None else collect_runtime_env_fingerprint(device)
    meta_path = arm_dir / "arm_meta.json"
    if resume and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("manifest_sha256") != manifest_sha:
            raise RuntimeError(
                f"拒绝 --resume 复用臂 {arm_name}：清单 SHA256 失配（缓存={meta.get('manifest_sha256')} vs 当前={manifest_sha}）"
            )
        if meta.get("runtime_env_fingerprint") != cur_runtime_fp:
            raise RuntimeError(
                f"拒绝 --resume 复用臂 {arm_name}：运行/计时环境指纹失配（缓存={meta.get('runtime_env_fingerprint')} vs 当前={cur_runtime_fp}）；"
                "请使用新输出目录或移除 --resume 在当前设备上全量重跑。"
            )
        if meta.get("arm_name") != arm_name or meta.get("suite_names") != suite_names:
            raise RuntimeError(f"拒绝 --resume 复用臂 {arm_name}：arm_name 或 suite_names 元数据不一致")
        ep_hashes = meta.get("episode_file_sha256", {})
        loaded_eps: dict[str, list[dict[str, Any]]] = {}
        for sname in suite_names:
            ep_file = arm_dir / sname / "episodes.json"
            if not ep_file.exists():
                raise RuntimeError(f"拒绝 --resume 复用臂 {arm_name}：缺少 {ep_file}")
            if ep_hashes.get(sname) != sha256_file(ep_file):
                raise RuntimeError(f"拒绝 --resume 复用臂 {arm_name}：{ep_file} SHA256 校验失败")
            eps = json.loads(ep_file.read_text(encoding="utf-8"))
            if len(eps) != int(manifest["suites"][sname]["num_cases"]):
                raise RuntimeError(
                    f"拒绝 --resume 复用臂 {arm_name}：{sname} 回合数 {len(eps)} != 清单 {manifest['suites'][sname]['num_cases']}"
                )
            loaded_eps[sname] = eps
        _index_episodes_strict(loaded_eps, suite_names)
        print(f"[Step3A] Resume verified completed arm: {arm_name} ({cur_runtime_fp['resolved_device']})", flush=True)
        return loaded_eps, meta["per_suite_reports"]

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
    arm_dir.mkdir(parents=True, exist_ok=True)
    arm_eps: dict[str, list[dict[str, Any]]] = {}
    per_suite_reports: dict[str, Any] = {}
    t_arm0 = time.perf_counter()
    print(f"\n[Step3A] Running {arm_name} ({acfg['planner']}, ctrl={ckey}, shield={acfg['enable_safety_shield']}) ...", flush=True)

    for sname in suite_names:
        s_out = arm_dir / sname
        s_out.mkdir(parents=True, exist_ok=True)
        if sname == "continual_dynamic":
            all_recs: list[dict[str, Any]] = []
            for t_idx, tmeta in enumerate(manifest["suites"][sname]["tracks"]):
                suite_obj = json.loads(Path(tmeta["path"]).read_text(encoding="utf-8"))
                if smoke:
                    suite_obj = copy.deepcopy(suite_obj)
                    suite_obj["cases"] = suite_obj["cases"][:2]
                _, recs = evaluate_suite(
                    agent,
                    encoder,
                    suite_obj,
                    decision_config=copy.deepcopy(dec_cfg),
                    output_dir=s_out / f"track_{t_idx:02d}",
                    save_trajectories=False,
                    keep_online_state=False,
                    prepare_env=None,
                )
                for rec, case in zip(recs, suite_obj["cases"]):
                    rec["category"] = case.get("category")
                    rec["stage_tag"] = case.get("stage_tag")
                    rec["track_id"] = f"track_{t_idx:02d}"
                all_recs.extend(recs)
            s_sum = summarize_records(all_recs)
            write_json(s_out / "episodes.json", all_recs)
            write_json(s_out / "summary.json", s_sum)
            arm_eps[sname] = all_recs
            per_suite_reports[sname] = s_sum
        else:
            suite_obj = json.loads(Path(manifest["suites"][sname]["path"]).read_text(encoding="utf-8"))
            if smoke:
                suite_obj = copy.deepcopy(suite_obj)
                suite_obj["cases"] = suite_obj["cases"][:2]
            s_sum, recs = evaluate_suite(
                agent,
                encoder,
                suite_obj,
                decision_config=copy.deepcopy(dec_cfg),
                output_dir=s_out,
                save_trajectories=False,
                keep_online_state=False,
                prepare_env=None,
            )
            arm_eps[sname] = recs
            per_suite_reports[sname] = s_sum

    _index_episodes_strict(arm_eps, suite_names)
    ep_sha_map = {sname: sha256_file(arm_dir / sname / "episodes.json") for sname in suite_names}
    write_json(
        meta_path,
        {
            "manifest_sha256": manifest_sha,
            "arm_name": arm_name,
            "suite_names": suite_names,
            "runtime_env_fingerprint": cur_runtime_fp,
            "episode_file_sha256": ep_sha_map,
            "wall_seconds": float(time.perf_counter() - t_arm0),
            "per_suite_reports": per_suite_reports,
        },
    )
    return arm_eps, per_suite_reports


def run_step3a_orthogonal_benchmark(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    out_dir: str | Path = DEFAULT_STEP3A_OUT_ROOT,
    arms: list[str] | None = None,
    tables: list[str] | None = None,
    device: str = "cuda",
    resume: bool = False,
) -> dict[str, Any]:
    """核验冻结清单后运行 Step 3A 正交对照矩阵并生成完整统计报告。"""
    manifest, verified_sha = verify_step3a_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    dev = str(resolve_device(device))
    runtime_fp = collect_runtime_env_fingerprint(dev)
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    suite_names = list(ALL_TEST_SUITES)

    if arms is not None:
        run_arms = list(arms)
    elif tables is not None:
        table_set = set(tables)
        run_arms = [k for k, v in manifest["arms"].items() if v["table"] in table_set]
    else:
        run_arms = list(manifest["arms"].keys())
    if not run_arms:
        raise ValueError("未选中任何有效实验臂")

    controller_cache: dict[str, tuple[Any, Any]] = {}
    arm_episodes: dict[str, dict[str, list[dict[str, Any]]]] = {}
    arm_summaries: dict[str, Any] = {}

    for arm_name in run_arms:
        if arm_name not in manifest["arms"]:
            raise ValueError(f"未在 Step 3A 冻结清单中注册的实验臂：{arm_name}")
        acfg = manifest["arms"][arm_name]
        arm_dir = out_root / arm_name
        eps_by_suite, suite_reports = _evaluate_one_arm(
            arm_name,
            acfg,
            manifest,
            arm_dir=arm_dir,
            manifest_sha=verified_sha,
            device=dev,
            controller_cache=controller_cache,
            runtime_env_fp=runtime_fp,
            resume=resume,
        )
        arm_episodes[arm_name] = eps_by_suite

        all_eps = [ep for s in suite_names for ep in eps_by_suite[s]]
        n_all = len(all_eps)
        cf_cnt = sum(1 for e in all_eps if e.get("success") and not e.get("collision"))
        sr_cnt = sum(1 for e in all_eps if e.get("success"))
        cr_cnt = sum(1 for e in all_eps if e.get("collision"))
        par_cnt = sum(1 for e in all_eps if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed")
        to_cnt = sum(1 for e in all_eps if e.get("termination_reason") == "time_limit")
        succ_eps = [e for e in all_eps if e.get("success")]
        lo_cp, hi_cp = clopper_pearson_ci(cf_cnt, n_all, alpha=0.05)
        lo_w, hi_w = wilson_ci(cf_cnt, n_all)
        min_clears = [
            min(float(e.get("min_obstacle_clearance", 0.0)), 0.0) if bool(e.get("collision")) else float(e.get("min_obstacle_clearance", 0.0))
            for e in all_eps
        ]
        timing = summarize_three_axis_timing(eps_by_suite, suite_names)
        per_suite_cf = {}
        for s in suite_names:
            seps = eps_by_suite[s]
            scf = sum(1 for e in seps if e.get("success") and not e.get("collision"))
            per_suite_cf[s] = {
                "n": len(seps),
                "cf_sr_count": scf,
                "cf_sr": scf / max(1, len(seps)),
                "sr": sum(1 for e in seps if e.get("success")) / max(1, len(seps)),
                "cr": sum(1 for e in seps if e.get("collision")) / max(1, len(seps)),
                "par_count": sum(1 for e in seps if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed"),
                "timeout_count": sum(1 for e in seps if e.get("termination_reason") == "time_limit"),
                "damage_mean": float(np.mean([float(e.get("damage", 0.0)) for e in seps])),
                "succ_pl_mean": float(np.mean([float(e["path_length"]) for e in seps if e.get("success")])) if any(e.get("success") for e in seps) else None,
                "succ_pt_mean": float(np.mean([float(e["elapsed_time"]) for e in seps if e.get("success")])) if any(e.get("success") for e in seps) else None,
                "succ_ec_mean": float(np.mean([float(e["energy_proxy"]) for e in seps if e.get("success")])) if any(e.get("success") for e in seps) else None,
                "succ_sm_mean": float(np.mean([float(e["path_smoothness"]) for e in seps if e.get("success")])) if any(e.get("success") for e in seps) else None,
                "timing": timing["per_suite"][s],
            }
        arm_summaries[arm_name] = {
            "config": acfg,
            "n_episodes": n_all,
            "cf_sr_count": cf_cnt,
            "cf_sr": cf_cnt / max(1, n_all),
            "cf_sr_exact_cp95": [lo_cp, hi_cp],
            "cf_sr_wilson95_nominal": [lo_w, hi_w],
            "sr": sr_cnt / max(1, n_all),
            "cr": cr_cnt / max(1, n_all),
            "par_count": par_cnt,
            "par": par_cnt / max(1, n_all),
            "timeout_count": to_cnt,
            "damage_mean": float(np.mean([float(e.get("damage", 0.0)) for e in all_eps])),
            "min_clear_mean": float(np.mean(min_clears)),
            "succ_pl_mean": float(np.mean([float(e["path_length"]) for e in succ_eps])) if succ_eps else None,
            "succ_pt_mean": float(np.mean([float(e["elapsed_time"]) for e in succ_eps])) if succ_eps else None,
            "succ_ec_mean": float(np.mean([float(e["energy_proxy"]) for e in succ_eps])) if succ_eps else None,
            "succ_sm_mean": float(np.mean([float(e["path_smoothness"]) for e in succ_eps])) if succ_eps else None,
            "timing_overall": timing["overall"],
            "per_suite": per_suite_cf,
            "per_suite_raw": suite_reports,
        }
        ov_t = timing["overall"]
        pl_s = f"{arm_summaries[arm_name]['succ_pl_mean']:.1f}m" if arm_summaries[arm_name]["succ_pl_mean"] is not None else "N/A"
        dec_s = f"{ov_t['dec_mean_ms']:.1f}ms" if ov_t["dec_mean_ms"] is not None else "N/A"
        print(
            f"  -> [{arm_name}] CF-SR={cf_cnt}/{n_all} ({100*cf_cnt/n_all:.2f}%, CP95 [{100*lo_cp:.1f},{100*hi_cp:.1f}]%), "
            f"SR={100*sr_cnt/n_all:.2f}%, CR={cr_cnt}, PAR={par_cnt}, TO={to_cnt}, Dmg={arm_summaries[arm_name]['damage_mean']:.4f}, "
            f"PL={pl_s} | dec/ep={ov_t['decisions_per_episode']:.2f} (cb/ep={ov_t['selector_callbacks_per_episode']:.2f}), "
            f"IT/dec={dec_s}, IT/ep={ov_t['plan_ep_mean_ms']:.1f}ms, sh/ep={ov_t['shield_ep_mean_ms']:.1f}ms",
            flush=True,
        )

    proto = manifest["preregistered_protocol"]
    n_boot = int(proto["bootstrap_samples"])
    boot_seed = int(proto["bootstrap_seed"])
    alpha_zero = float(proto["family_alpha_zero"])
    alpha_ci = float(proto["family_alpha_ci"])

    paired_comparisons: list[dict[str, Any]] = []
    for idx_c, cmp_spec in enumerate(proto["paired_comparisons"]):
        a_name, b_name = cmp_spec["a"], cmp_spec["b"]
        if a_name in arm_episodes and b_name in arm_episodes:
            row = _summarize_arm_pair_step3a(
                cmp_spec["name"],
                cmp_spec["family"],
                arm_episodes[a_name],
                arm_episodes[b_name],
                suite_names,
                float(cmp_spec["min_meaningful_cf_sr_gain"]),
                n_boot=n_boot,
                boot_seed=boot_seed + idx_c * 31,
            )
            row["arm_a"] = a_name
            row["arm_b"] = b_name
            paired_comparisons.append(row)

    families = list(dict.fromkeys(c["family"] for c in proto["paired_comparisons"]))
    for fam in families:
        fam_full_m = sum(1 for c in proto["paired_comparisons"] if c["family"] == fam)
        fam_rows = [r for r in paired_comparisons if r["family"] == fam]
        if not fam_rows:
            continue
        adj_ps = holm_bonferroni_adjust([float(r["mcnemar_exact_p"]) for r in fam_rows])
        if len(fam_rows) < fam_full_m:
            adj_ps = [min(1.0, float(r["mcnemar_exact_p"]) * fam_full_m) for r in fam_rows]
        comp_ci_alpha = alpha_ci / max(1, fam_full_m)
        for row, hp in zip(fam_rows, adj_ps):
            lo_fam, hi_fam = paired_diff_exact_cp_ci(
                int(row["b10_a_wins"]),
                int(row["b01_b_wins"]),
                int(row["n"]),
                alpha=comp_ci_alpha,
            )
            row["family_size_m"] = int(fam_full_m)
            row["family_alpha_zero"] = alpha_zero
            row["family_ci_alpha_per_comp"] = comp_ci_alpha
            row["family_holm_p"] = float(hp)
            row["cf_sr_diff_family_exact_ci"] = [lo_fam, hi_fam]
            row["verdict"] = classify_paired_verdict(
                int(row["b10_a_wins"]),
                int(row["b01_b_wins"]),
                float(hp),
                float(lo_fam),
                float(hi_fam),
                float(row["min_meaningful_cf_sr_gain"]),
                alpha_zero=alpha_zero,
            )

    interaction_rows: list[dict[str, Any]] = []
    for idx_i, ispec in enumerate(proto["interaction_contrasts"]):
        req = (ispec["a_on"], ispec["a_off"], ispec["b_on"], ispec["b_off"])
        if all(r in arm_episodes for r in req):
            row = compute_interaction_did(
                ispec["name"],
                ispec["family"],
                arm_episodes[ispec["a_on"]],
                arm_episodes[ispec["a_off"]],
                arm_episodes[ispec["b_on"]],
                arm_episodes[ispec["b_off"]],
                suite_names,
                n_boot=n_boot,
                boot_seed=boot_seed + 1000 + idx_i * 37,
            )
            row.update({k: ispec[k] for k in ("a_on", "a_off", "b_on", "b_off")})
            interaction_rows.append(row)

    report = {
        "manifest_path": str(project_path(manifest_path).resolve()),
        "manifest_sha256": verified_sha,
        "runtime_env_fingerprint": runtime_fp,
        "arms": arm_summaries,
        "paired_comparisons": paired_comparisons,
        "interaction_contrasts": interaction_rows,
    }
    write_json(out_root / "step3a_orthogonal_report.json", report)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="DPW-CoEvo Step 3A（路线 1）正交公平对照矩阵（dynamic_v2 400 例）")
    parser.add_argument("--freeze-manifest", action="store_true", help="仅生成并冻结 step3a_manifest.json 与独立 SHA256（不跑评估）")
    parser.add_argument("--run-all", action="store_true", help="核验冻结清单 SHA256 与全部依赖后执行预注册实验臂")
    parser.add_argument("--expected-manifest-sha256", default="", help="--run-all 强制要求传入经审查锁定的 64 位 SHA256")
    parser.add_argument("--out-dir", default=DEFAULT_STEP3A_OUT_ROOT)
    parser.add_argument("--suite-root", default=DEFAULT_SUITE_ROOT)
    parser.add_argument("--arms", nargs="+", default=None)
    parser.add_argument("--tables", nargs="+", choices=("table1_shared_td3", "table2_native_td3"), default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="跳过已完成且 manifest_sha256 严格一致的实验臂")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    manifest_path = project_path(args.out_dir) / "step3a_manifest.json"
    if args.freeze_manifest:
        mp, msha = generate_and_freeze_step3a_manifest(
            args.out_dir,
            suite_root=args.suite_root,
            smoke=args.smoke,
        )
        print(f"[Step3A] 冻结清单已生成：{mp}", flush=True)
        print(f"[Step3A] 独立清单 SHA256：{msha}", flush=True)
        return
    if args.run_all:
        if not args.expected_manifest_sha256:
            parser.error("--run-all 必须显式传入 --expected-manifest-sha256 <经审查清单SHA256>")
        run_step3a_orthogonal_benchmark(
            manifest_path,
            expected_manifest_sha256=args.expected_manifest_sha256,
            out_dir=args.out_dir,
            arms=args.arms,
            tables=args.tables,
            device=args.device,
            resume=args.resume,
        )
        return
    parser.error("请显式指定 --freeze-manifest 或 --run-all")


if __name__ == "__main__":
    main()
