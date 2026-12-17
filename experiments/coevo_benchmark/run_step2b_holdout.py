"""DPW-CoEvo Step 2B：五臂机制必要性消融与独立未见种子（seed+50000，290 例）冻结泛化验证入口。

严格科学口径与可辨识性设计：
  1. 五臂共享完全一致的冻结 TD3_latest + coevo_cfm_step0.pt（--no-online-calib，零 SysID）、
     同一份带噪局部观测 obs、同一解耦触发条件（trigger_clear_m=7.5m, trigger_proj_s=2.0s）、
     同一半径均值偏差补偿（radius_inflate=1.25 + 近贴上界）、同一 d_safe=1.2m 与 8.0ms 接受阈值：
       - arm0_off      : 无护盾基线；
       - arm1_ttc_brake: 简单局部 TTC 制动/背转规则（无多步 3-DOF 推演）；
       - arm2_h1_hold1 : 单步 3-DOF 护盾（H=1 / 0.5s, escape_hold=1, 同 13 动作扇与 3 层安全分层）；
       - arm3_h4_hold1 : 多步 3-DOF 护盾（H=4 / 2.0s, escape_hold=1）—— 与 arm2 精确孤立预测时域增量；
       - arm4_h4_hold2 : 冻结版 Step 2A v2 完整策略包（H=4 / 2.0s, escape_hold=2）—— 与 arm3 孤立 hold=2 延续。
  2. 独立未见实例生成：使用与全局注册表及 dynamic_v2 完全不相交的 seed+50000 段重新生成全部几何布局、
     动态海洋演化与结构化筛选派生种子，落盘至独立目录 Results/shared_scenes/dynamic_v2_holdout50k/，
     并在跑分前固化只读 holdout_manifest.json（含全部场景内容 SHA256、权重与代码 SHA256、预注册主比较）。
  3. 结论边界明示：本基准验证 5 类场景族在未见几何布局与未见动态海况实现上的样本外泛化与机制归因，
     不含 continual 跨航次序列，不据此推断跨航次迁移或未知新故障族泛化。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from Decision.coevo.selector import clear_model_cache
from Env.domain_evolution import DYNAMIC_OOD_CONDITIONS, make_dynamic_ocean_spec, make_dynamic_ood_spec
from Env.env import ENV_PHYSICS_VERSION
from evaluator import evaluate_suite
from experiments.coevo_benchmark.eval_coevo import (
    ShieldedControlAgent,
    make_coevo_decision_config,
    summarize_pooled_decision_latency,
    summarize_shield_stats,
)
from experiments.dynamic_benchmark.seed_registry import DYNAMIC_SEED_RANGES, validate_seed_disjointness
from experiments.dynamic_benchmark.suites import (
    DYNAMIC_SUITE_SCHEMA_VERSION,
    _build_detour_island_case,
    _build_standard_suite,
    _canonical,
    _clean_suite_env,
    _exact_euclidean_tour_length,
    _max_nominal_turn_score,
    _nearest_tour_length,
    _snapshot_env_case,
)
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, load_checkpoint, project_path, resolve_device, write_json

DEFAULT_TD3_CKPT = "Results/coevo_experiments/fair_v2/coevolution_fulltask_dream/round_1/td3/latest.pt"
DEFAULT_CFM_CKPT = "Results/coevo_experiments/fair_v2/dpw_step0/coevo_cfm_step0.pt"
DEFAULT_HOLDOUT_SCENE_ROOT = "Results/shared_scenes/dynamic_v2_holdout50k"
DEFAULT_HOLDOUT_OUT_ROOT = "Results/coevo_experiments/fair_v2/dpw_step2b_holdout50k"

HOLDOUT_SEED_OFFSET = 50000
HOLDOUT_SUITES: tuple[str, ...] = (
    "holdout_random_dynamic_8",
    "holdout_structured_dynamic_8",
    "holdout_scale_dynamic_12",
    "holdout_scale_dynamic_15",
    "holdout_ood_dynamic_8",
)

# 纳入版本指纹的全部实际执行核心依赖文件（物理、域演化、观测、评估、TD3、能力模型与护盾）
CORE_DEPENDENCY_FILES: tuple[str, ...] = (
    "Env/env.py",
    "Env/domain_evolution.py",
    "Env/observation.py",
    "evaluator.py",
    "runtime.py",
    "Baseline/common.py",
    "Baseline/TD3/agent.py",
    "Baseline/TD3/networks.py",
    "Decision/__init__.py",
    "Decision/coevo/features.py",
    "Decision/coevo/models.py",
    "Decision/coevo/tour_solver.py",
    "Decision/coevo/sysid.py",
    "Decision/coevo/selector.py",
    "Decision/coevo/nearfield_gpu.py",
    "Decision/coevo/safety_shield.py",
    "experiments/coevo_benchmark/eval_coevo.py",
    "experiments/coevo_benchmark/run_step2b_holdout.py",
)

# 家族级总 FWER=0.05 显式拆分：零差异精确 McNemar-Holm 占 0.025，家族联合精确 Clopper-Pearson 区间占 0.025
FAMILY_FWER_ALPHA: float = 0.05
FAMILY_ALPHA_ZERO: float = 0.025
FAMILY_ALPHA_CI: float = 0.025

# 跑前冻结的预注册统计与判定协议（与清单强一致绑定，任何修改均被 verify_holdout_manifest 拒绝）
PREREGISTERED_PROTOCOL: dict[str, Any] = {
    "scope_statement": (
        "验证冻结版 Step 2A v2 及消融臂在 5 类动态场景族全新未见几何布局与未见动态海洋实现上的"
        "样本外泛化与机制归因；不含 continual 跨航次序列，不据此宣称跨航次迁移或未知新故障族泛化。"
    ),
    "multiplicity_control": (
        "采用主/辅助两层独立家族，每层家族总有限样本 FWER 严格控制于 alpha=0.05（主确证家族 m=2：full_vs_off, "
        "full_vs_ttc；辅助机制归因家族 m=3：horizon_4_vs_1, hold2_vs_hold1, h4_hold1_vs_ttc）。"
        "在每个家族内通过联合界显式拆分总误差预算：alpha_zero=0.025 分配给零差异双向精确 McNemar 检验的族内 "
        "Holm-Bonferroni 校正；alpha_ci=0.025 分配给族内全部 m 组比较的 Bonferroni 联合精确 Clopper-Pearson "
        "区间（每组 alpha_k=0.025/m，每格 alpha_cell=0.025/(2m)）。由 Boole 不等式，族内所有方向性显著判定与"
        "所有实用幅度/等效区间判定的联合有限样本 FWER <= 0.025 + 0.025 = 0.05。"
    ),
    "family_fwer_alpha": FAMILY_FWER_ALPHA,
    "family_alpha_zero": FAMILY_ALPHA_ZERO,
    "family_alpha_ci": FAMILY_ALPHA_CI,
    "paired_ci_method": (
        "对两个独占分歧格 (b10, b01) 分别构造精确有限样本 Clopper-Pearson 置信区间 [L10,U10] 与 [L01,U01]，"
        "取 [max(-1, L10-U01), min(1, U10-L01)] 作为 delta=p10-p01 的精确有限样本联合置信区间。"
        "确认性判定仅使用家族同步精确区间 cf_sr_diff_family_exact_ci（alpha_k=0.025/m，族内联合有限样本覆盖率 >= 97.5%）；"
        "另附逐比较精确 95% 区间 cf_sr_diff_per_comp_exact_ci95（alpha=0.05，仅作单比较描述参考，不用于族级确认判定）。"
    ),
    "decision_rules": {
        "superior_practical": "确认正向优势且家族同步精确区间下界 ci_lo >= +min_meaningful_cf_sr_gain（统计学与实用幅值均成立）",
        "superior_practically_small": "确认正向优势（family_holm_p < 0.025 且 b10 > b01，或 ci_lo > 0）且家族同步精确区间上界 ci_hi < +min_meaningful_cf_sr_gain（显著但幅度小于实用阈值）",
        "superior_practical_uncertain": "确认正向优势（family_holm_p < 0.025 且 b10 > b01，或 ci_lo > 0）但家族同步精确区间跨越或包含 +min_meaningful_cf_sr_gain（优势成立，实用幅度待定）",
        "inferior_practical": "确认负向劣化且家族同步精确区间上界 ci_hi <= -min_meaningful_cf_sr_gain（统计学与实用级劣化均成立）",
        "inferior_practically_small": "确认负向劣化（family_holm_p < 0.025 且 b01 > b10，或 ci_hi < 0）且家族同步精确区间下界 ci_lo > -min_meaningful_cf_sr_gain（显著劣化但幅度小于实用阈值）",
        "inferior_practical_uncertain": "确认负向劣化（family_holm_p < 0.025 且 b01 > b10，或 ci_hi < 0）但家族同步精确区间跨越或包含 -min_meaningful_cf_sr_gain（劣化成立，实用幅度待定）",
        "equivalent_within_margin": "未触发方向性显著，且整个家族同步精确区间严格落入 [-min_meaningful_cf_sr_gain, +min_meaningful_cf_sr_gain]",
        "inconclusive": "其余情形（既未确立方向性差异，家族同步精确区间也未完全落入等效带内）",
    },
    "primary_comparisons": [
        {"name": "full_vs_off", "tier": "primary", "a": "arm4_h4_hold2", "b": "arm0_off", "min_meaningful_cf_sr_gain": 0.030},
        {"name": "full_vs_ttc", "tier": "primary", "a": "arm4_h4_hold2", "b": "arm1_ttc_brake", "min_meaningful_cf_sr_gain": 0.015},
        {"name": "horizon_4_vs_1", "tier": "secondary", "a": "arm3_h4_hold1", "b": "arm2_h1_hold1", "min_meaningful_cf_sr_gain": 0.015},
        {"name": "hold2_vs_hold1", "tier": "secondary", "a": "arm4_h4_hold2", "b": "arm3_h4_hold1", "min_meaningful_cf_sr_gain": 0.010},
        {"name": "h4_hold1_vs_ttc", "tier": "secondary", "a": "arm3_h4_hold1", "b": "arm1_ttc_brake", "min_meaningful_cf_sr_gain": 0.015},
    ],
    "metrics": [
        "CF-SR (exact Clopper-Pearson 95% CI + nominal Wilson 95% CI)",
        "Paired CF-SR diff (exact McNemar p + Holm-Bonferroni p [alpha_zero=0.025] + family simultaneous exact Clopper-Pearson CI [alpha_ci=0.025/m] + descriptive per-comparison exact 95% CI)",
        "SR, CR, PAR, Timeout, Dmg, MinClear",
        "PL, PT, EC, Sm (conditional on success + both-success paired deltas aligned by (suite, case_id, seed))",
        "Pooled IT/dec (mean/p50/p95) + separate-numerator shield step_mean_ms / trig_mean_ms / deadline_miss_rate / fallback_rate",
    ],
    "zero_branching_guarantee": "无 OOD 标签、场景家族或途径点数分支；护盾仅读当前带噪局部 obs、固定 map_size/sensor_range 与因果上步 damage。",
}

# 预注册 5 臂冻结配置（零调参）
PRE_REGISTERED_ARMS: dict[str, dict[str, Any]] = {
    "arm0_off": {
        "description": "无护盾基线（冻结 TD3_latest + coevo_cfm_step0, --no-online-calib, 零 SysID）",
        "enable_safety_shield": False,
    },
    "arm1_ttc_brake": {
        "description": "简单局部 TTC 制动/背转规则（同 obs、同 7.5m/2.0s 触发、同 r_eval/d_safe，无多步 3-DOF）",
        "enable_safety_shield": True,
        "shield_mode": "ttc_brake",
        "shield_horizon": 1,
        "shield_escape_hold": 1,
        "shield_trigger_clear": 7.5,
        "shield_trigger_proj_s": 2.0,
        "shield_d_safe": 1.2,
        "shield_radius_inflate": 1.25,
        "shield_timeout_ms": 8.0,
    },
    "arm2_h1_hold1": {
        "description": "单步 3-DOF 护盾（H=1/0.5s, escape_hold=1, 同 13 动作扇与 2.0s 触发）",
        "enable_safety_shield": True,
        "shield_mode": "rollout",
        "shield_horizon": 1,
        "shield_escape_hold": 1,
        "shield_trigger_clear": 7.5,
        "shield_trigger_proj_s": 2.0,
        "shield_d_safe": 1.2,
        "shield_radius_inflate": 1.25,
        "shield_timeout_ms": 8.0,
    },
    "arm3_h4_hold1": {
        "description": "多步 3-DOF 护盾（H=4/2.0s, escape_hold=1, 与 arm2 严格仅差预测时域 H）",
        "enable_safety_shield": True,
        "shield_mode": "rollout",
        "shield_horizon": 4,
        "shield_escape_hold": 1,
        "shield_trigger_clear": 7.5,
        "shield_trigger_proj_s": 2.0,
        "shield_d_safe": 1.2,
        "shield_radius_inflate": 1.25,
        "shield_timeout_ms": 8.0,
    },
    "arm4_h4_hold2": {
        "description": "冻结版 Step 2A v2 完整多步 3-DOF 护盾（H=4/2.0s, escape_hold=2）",
        "enable_safety_shield": True,
        "shield_mode": "rollout",
        "shield_horizon": 4,
        "shield_escape_hold": 2,
        "shield_trigger_clear": 7.5,
        "shield_trigger_proj_s": 2.0,
        "shield_d_safe": 1.2,
        "shield_radius_inflate": 1.25,
        "shield_timeout_ms": 8.0,
    },
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """二项比例的名义 Wilson 近似置信区间（仅作描述参考）。"""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _binom_tail_ge(k: int, n: int, p: float) -> float:
    """精确计算 Bin(n, p) 的右尾概率 P(X >= k)。"""
    if k <= 0:
        return 1.0
    if k > n or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp = math.log(p)
    lq = math.log(1.0 - p)
    ln_n = math.lgamma(n + 1)
    total = 0.0
    for i in range(k, n + 1):
        log_term = ln_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        total += math.exp(min(0.0, log_term))
    return min(1.0, total)


def _binom_tail_le(k: int, n: int, p: float) -> float:
    """精确计算 Bin(n, p) 的左尾概率 P(X <= k)。"""
    if k >= n:
        return 1.0
    if k < 0 or p >= 1.0:
        return 0.0
    if p <= 0.0:
        return 1.0
    lp = math.log(p)
    lq = math.log(1.0 - p)
    ln_n = math.lgamma(n + 1)
    total = 0.0
    for i in range(0, k + 1):
        log_term = ln_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        total += math.exp(min(0.0, log_term))
    return min(1.0, total)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """二项比例的精确有限样本 Clopper-Pearson 双侧 (1 - alpha) 置信区间。"""
    if n <= 0:
        return (0.0, 1.0)
    if not (0 <= k <= n):
        raise ValueError(f"非法二项计数：k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha 必须位于 (0, 1)：{alpha}")
    tail = 0.5 * float(alpha)
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, k / n
        for _ in range(70):
            mid = 0.5 * (a + b)
            if _binom_tail_ge(k, n, mid) > tail:
                b = mid
            else:
                a = mid
        lo = a
    if k == n:
        hi = 1.0
    else:
        a, b = k / n, 1.0
        for _ in range(70):
            mid = 0.5 * (a + b)
            if _binom_tail_le(k, n, mid) > tail:
                a = mid
            else:
                b = mid
        hi = b
    return (max(0.0, lo), min(1.0, hi))


def paired_diff_exact_cp_ci(
    b10: int,
    b01: int,
    n: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """配对比例差 delta = p10 - p01 的精确有限样本 Clopper-Pearson 联合 (1 - alpha) 区间。

    通过 Bonferroni 拆分（各格 alpha/2），由 Boole 不等式对任意有限样本 n 与任意多项分布严格满足：
      P(p10 - p01 in [max(-1, L10 - U01), min(1, U10 - L01)]) >= 1 - alpha。
    """
    if n <= 0:
        return (-1.0, 1.0)
    if b10 < 0 or b01 < 0 or (b10 + b01) > n:
        raise ValueError(f"非法配对分歧计数：b10={b10}, b01={b01}, n={n}")
    l10, u10 = clopper_pearson_ci(b10, n, alpha=0.5 * float(alpha))
    l01, u01 = clopper_pearson_ci(b01, n, alpha=0.5 * float(alpha))
    return (max(-1.0, l10 - u01), min(1.0, u10 - l01))


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """对一组 p 值执行标准 Holm-Bonferroni 步降多重性校正，保持输入顺序返回。"""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def classify_paired_verdict(
    b10: int,
    b01: int,
    holm_p: float,
    family_ci_lo: float,
    family_ci_hi: float,
    min_gain: float,
    *,
    alpha_zero: float = FAMILY_ALPHA_ZERO,
) -> str:
    """按预注册有限样本家族 FWER<=0.05 协议判定配对统计与实用结论（8 态对称完备分类）。

    - 方向性优势/劣化由族内 Holm-McNemar（alpha_zero=0.025）或族内同步精确 Clopper-Pearson 区间
      排除 0（alpha_ci=0.025/m）触发；
    - 实用幅度与等效带仅由族内同步精确 Clopper-Pearson 区间 [family_ci_lo, family_ci_hi] 判定，
      严格区分“优势成立但实用幅度待定”与“上界低于实用阈值”，并对称检出明确劣化。
    """
    if min_gain <= 0.0:
        raise ValueError(f"min_gain 必须为正数：{min_gain}")
    is_superior = (holm_p < alpha_zero and b10 > b01) or (family_ci_lo > 0.0)
    is_inferior = (holm_p < alpha_zero and b01 > b10) or (family_ci_hi < 0.0)
    if is_superior:
        if family_ci_lo >= min_gain:
            return "superior_practical"
        if family_ci_hi < min_gain:
            return "superior_practically_small"
        return "superior_practical_uncertain"
    if is_inferior:
        if family_ci_hi <= -min_gain:
            return "inferior_practical"
        if family_ci_lo > -min_gain:
            return "inferior_practically_small"
        return "inferior_practical_uncertain"
    if family_ci_lo >= -min_gain and family_ci_hi <= min_gain:
        return "equivalent_within_margin"
    return "inconclusive"


def mcnemar_exact(b10: int, b01: int) -> float:
    n = b10 + b01
    if n == 0:
        return 1.0
    k = min(b10, b01)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)


def _generate_holdout_structured_suite(seeds_order: list[int], seeds_turn: list[int], seeds_detour: list[int]) -> tuple[dict[str, Any], list[int]]:
    base_task = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
    cases: list[dict[str, Any]] = []
    derived_seeds: list[int] = []

    for idx, target_seed in enumerate(seeds_order):
        found = None
        for trial in range(500):
            cand_seed = int(target_seed) * 1000 + trial
            rng = np.random.default_rng(int(target_seed) + trial * 13 + 5)
            cfg = copy.deepcopy(base_task)
            cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(rng=rng, moving_obstacle_fraction=0.5)
            env = build_env(cfg, "closed")
            try:
                env.reset(seed=cand_seed)
                nn_len = _nearest_tour_length(env.start, env.waypoints)
                opt_len = _exact_euclidean_tour_length(env.start, env.waypoints)
                ratio = nn_len / max(opt_len, 1e-6)
                if ratio >= 1.20:
                    scene = _canonical(env.get_scene())
                    scene["initial_heading"] = float(env.robot.theta)
                    found = {
                        "case_id": f"holdout_order_{idx + 1:02d}_seed_{target_seed}",
                        "seed": int(target_seed),
                        "category": "order",
                        "scene": scene,
                        "meta": {"nn_opt_ratio": round(ratio, 4), "derived_seed": int(cand_seed)},
                    }
                    derived_seeds.append(int(cand_seed))
                    break
            finally:
                env.close()
        if found is None:
            raise RuntimeError(f"未能筛选出满足条件的 holdout order 场景：{target_seed}")
        cases.append(found)

    for idx, target_seed in enumerate(seeds_turn):
        found = None
        for trial in range(500):
            cand_seed = int(target_seed) * 1000 + trial
            rng = np.random.default_rng(int(target_seed) + trial * 17 + 11)
            cfg = copy.deepcopy(base_task)
            cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(rng=rng, moving_obstacle_fraction=0.5)
            env = build_env(cfg, "closed")
            try:
                env.reset(seed=cand_seed)
                max_deg = _max_nominal_turn_score(env.start, float(env.robot.theta), env.waypoints)
                if max_deg >= 135.0:
                    scene = _canonical(env.get_scene())
                    scene["initial_heading"] = float(env.robot.theta)
                    found = {
                        "case_id": f"holdout_turn_{idx + 1:02d}_seed_{target_seed}",
                        "seed": int(target_seed),
                        "category": "turn",
                        "scene": scene,
                        "meta": {"max_turn_deg": round(max_deg, 2), "derived_seed": int(cand_seed)},
                    }
                    derived_seeds.append(int(cand_seed))
                    break
            finally:
                env.close()
        if found is None:
            raise RuntimeError(f"未能筛选出满足条件的 holdout turn 场景：{target_seed}")
        cases.append(found)

    for idx, target_seed in enumerate(seeds_detour):
        case, _ = _build_detour_island_case(int(target_seed), base_task)
        case["case_id"] = f"holdout_detour_{idx + 1:02d}_seed_{target_seed}"
        case.setdefault("meta", {})["derived_seed"] = int(target_seed)
        derived_seeds.append(int(target_seed))
        cases.append(case)

    suite = {
        "version": 1,
        "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
        "name": "holdout_structured_dynamic_8",
        "task": "closed",
        "env": _clean_suite_env(base_task["env"]),
        "seeds": [int(c["seed"]) for c in cases],
        "cases": cases,
    }
    return suite, derived_seeds


def _generate_holdout_ood_suite(base_seed_start: int, n_each: int = 10) -> dict[str, Any]:
    base_task = make_dynamic_patrol_task(num_waypoints=8, max_steps=2400)
    cases: list[dict[str, Any]] = []
    for c_idx, cond in enumerate(DYNAMIC_OOD_CONDITIONS):
        for k in range(n_each):
            sd = int(base_seed_start) + c_idx * 100 + k
            rng = np.random.default_rng(sd + 5521)
            evo_spec = make_dynamic_ood_spec(cond, rng=rng)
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
            overrides = (
                {"max_steps": int(cfg["env"]["max_steps"])}
                if int(cfg["env"]["max_steps"]) != int(base_task["env"]["max_steps"])
                else None
            )
            cases.append(
                _snapshot_env_case(
                    cfg,
                    sd,
                    f"holdout_{cond}_{k:02d}_seed_{sd}",
                    category=cond,
                    env_overrides=overrides,
                )
            )
    return {
        "version": 1,
        "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
        "name": "holdout_ood_dynamic_8",
        "task": "closed",
        "env": _clean_suite_env(base_task["env"]),
        "seeds": [int(c["seed"]) for c in cases],
        "cases": cases,
    }


def generate_and_freeze_holdout_suites(
    scene_root: str | Path = DEFAULT_HOLDOUT_SCENE_ROOT,
    *,
    td3_ckpt: str | Path = DEFAULT_TD3_CKPT,
    cfm_ckpt: str | Path = DEFAULT_CFM_CKPT,
    seed_offset: int = HOLDOUT_SEED_OFFSET,
    smoke: bool = False,
    reuse_existing_scenes: bool = False,
) -> tuple[Path, str]:
    """生成（或复用未评估的）seed+50000 独立未见实例套件并落盘 holdout_manifest.json 及其独立 SHA256。"""
    root = project_path(scene_root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "holdout_manifest.json"
    if manifest_path.is_file() and not reuse_existing_scenes:
        raise FileExistsError(f"冻结清单已存在，禁止静默覆盖：{manifest_path}")

    n_rand = 2 if smoke else 100
    n_struct_each = 1 if smoke else 10
    n_scale = 2 if smoke else 30
    n_ood_each = 1 if smoke else 10

    off = int(seed_offset)
    seeds_map = {
        "holdout_random_dynamic_8": list(range(200000 + off, 200000 + off + n_rand)),
        "holdout_structured_order": list(range(210000 + off, 210000 + off + n_struct_each)),
        "holdout_structured_turn": list(range(210010 + off, 210010 + off + n_struct_each)),
        "holdout_structured_detour": list(range(210020 + off, 210020 + off + n_struct_each)),
        "holdout_scale_dynamic_12": list(range(221000 + off, 221000 + off + n_scale)),
        "holdout_scale_dynamic_15": list(range(222000 + off, 222000 + off + n_scale)),
        "holdout_ood_dynamic_8": [
            230000 + off + c_idx * 100 + k
            for c_idx in range(len(DYNAMIC_OOD_CONDITIONS))
            for k in range(n_ood_each)
        ],
    }

    # 1) 审计与全局种子注册表严格零重叠
    validate_seed_disjointness(extra_ranges=seeds_map)

    # 2) 生成或复用全部 5 个独立套件的几何布局与动态演化快照
    suite_objs: dict[str, dict[str, Any]] = {}
    if reuse_existing_scenes:
        for sname in HOLDOUT_SUITES:
            sp = root / f"{sname}.json"
            if not sp.is_file():
                raise FileNotFoundError(f"reuse_existing_scenes=True 但缺少场景文件：{sp}")
            suite_objs[sname] = json.loads(sp.read_text(encoding="utf-8"))
        derived_struct_seeds = [
            int(c["meta"]["derived_seed"]) for c in suite_objs["holdout_structured_dynamic_8"]["cases"]
        ]
    else:
        suite_objs["holdout_random_dynamic_8"] = _build_standard_suite(
            name="holdout_random_dynamic_8",
            task_cfg=make_dynamic_patrol_task(num_waypoints=8, max_steps=2000),
            seeds=seeds_map["holdout_random_dynamic_8"],
            prefix="holdout_rand8",
            category="holdout_random_dynamic_8",
        )
        struct_suite, derived_struct_seeds = _generate_holdout_structured_suite(
            seeds_map["holdout_structured_order"],
            seeds_map["holdout_structured_turn"],
            seeds_map["holdout_structured_detour"],
        )
        suite_objs["holdout_structured_dynamic_8"] = struct_suite
        suite_objs["holdout_scale_dynamic_12"] = _build_standard_suite(
            name="holdout_scale_dynamic_12",
            task_cfg=make_dynamic_patrol_task(num_waypoints=12, max_steps=2800),
            seeds=seeds_map["holdout_scale_dynamic_12"],
            prefix="holdout_scale12",
            category="holdout_scale_dynamic_12",
        )
        suite_objs["holdout_scale_dynamic_15"] = _build_standard_suite(
            name="holdout_scale_dynamic_15",
            task_cfg=make_dynamic_patrol_task(num_waypoints=15, max_steps=3200),
            seeds=seeds_map["holdout_scale_dynamic_15"],
            prefix="holdout_scale15",
            category="holdout_scale_dynamic_15",
        )
        suite_objs["holdout_ood_dynamic_8"] = _generate_holdout_ood_suite(230000 + off, n_each=n_ood_each)

    # 3) 审计结构化派生种子与注册表、旧 dynamic_v2 结构化派生种子零重叠
    old_struct_derived = {
        s * 1000 + t for s in range(210000, 210020) for t in range(500)
    } | set(range(210020, 210030))
    registered_all = {s for lo, hi in DYNAMIC_SEED_RANGES.values() for s in range(lo, hi)}
    overlap_derived = set(derived_struct_seeds) & (old_struct_derived | registered_all)
    if overlap_derived:
        raise ValueError(f"结构化派生种子存在重叠：{sorted(overlap_derived)[:5]}")
    if len(set(derived_struct_seeds)) != len(derived_struct_seeds):
        raise ValueError("结构化派生种子内部存在重复")

    # 4) 落盘场景 JSON 并计算内容 SHA256
    suites_meta: dict[str, Any] = {}
    total_episodes = 0
    for sname in HOLDOUT_SUITES:
        obj = suite_objs[sname]
        sp = root / f"{sname}.json"
        if not reuse_existing_scenes:
            write_json(sp, obj)
        total_episodes += len(obj["cases"])
        suites_meta[sname] = {
            "path": str(sp.resolve()),
            "num_cases": len(obj["cases"]),
            "seed_min": int(min(obj["seeds"])),
            "seed_max": int(max(obj["seeds"])),
            "sha256": sha256_file(sp),
        }

    manifest = {
        "version": 2,
        "physics_version": ENV_PHYSICS_VERSION,
        "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
        "seed_offset": off,
        "smoke": bool(smoke),
        "total_episodes": int(total_episodes),
        "suites": suites_meta,
        "structured_derived_seeds": [int(s) for s in derived_struct_seeds],
        "seed_disjointness_verified": True,
        "checkpoints": {
            "td3_ckpt": str(project_path(td3_ckpt).resolve()),
            "td3_sha256": sha256_file(project_path(td3_ckpt)),
            "cfm_ckpt": str(project_path(cfm_ckpt).resolve()),
            "cfm_sha256": sha256_file(project_path(cfm_ckpt)),
        },
        "code_sha256": {f: sha256_file(project_path(f)) for f in CORE_DEPENDENCY_FILES},
        "arms": copy.deepcopy(PRE_REGISTERED_ARMS),
        "preregistered_protocol": copy.deepcopy(PREREGISTERED_PROTOCOL),
    }
    write_json(manifest_path, manifest)
    manifest_sha = sha256_file(manifest_path)
    (root / "holdout_manifest.sha256").write_text(f"{manifest_sha}  holdout_manifest.json\n", encoding="utf-8")
    return manifest_path, manifest_sha


def verify_holdout_manifest(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    """跑前强制核验：清单自身 SHA256、实验臂/统计方案代码锁、以及全部场景/权重/核心代码依赖 SHA256。"""
    if not expected_manifest_sha256 or len(expected_manifest_sha256.strip()) != 64:
        raise RuntimeError("必须提供有效的 64 位 expected_manifest_sha256 以锁定经审查的冻结清单")
    mp = project_path(manifest_path)
    actual_manifest_sha = sha256_file(mp)
    if actual_manifest_sha != expected_manifest_sha256.strip().lower():
        raise RuntimeError(
            f"冻结清单 SHA256 失配（清单本身被改动，包括 arms 或 protocol）："
            f"{actual_manifest_sha} != {expected_manifest_sha256.strip().lower()}"
        )
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"物理版本失配：{manifest.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if manifest.get("arms") != PRE_REGISTERED_ARMS:
        raise RuntimeError("清单中的 arms 配置与代码中预注册冻结配置不一致")
    if manifest.get("preregistered_protocol") != PREREGISTERED_PROTOCOL:
        raise RuntimeError("清单中的 preregistered_protocol 与代码中预注册统计方案不一致")
    for sname, smeta in manifest["suites"].items():
        actual = sha256_file(smeta["path"])
        if actual != smeta["sha256"]:
            raise RuntimeError(f"场景文件 SHA256 失配（{sname}）：{actual} != {smeta['sha256']}")
    for key_p, key_h in (("td3_ckpt", "td3_sha256"), ("cfm_ckpt", "cfm_sha256")):
        actual = sha256_file(manifest["checkpoints"][key_p])
        if actual != manifest["checkpoints"][key_h]:
            raise RuntimeError(f"检查点 SHA256 失配（{key_p}）：{actual} != {manifest['checkpoints'][key_h]}")
    code_map = manifest.get("code_sha256", {})
    missing_deps = [f for f in CORE_DEPENDENCY_FILES if f not in code_map]
    if missing_deps:
        raise RuntimeError(f"清单缺少关键执行依赖指纹：{missing_deps}")
    for rel_f, expected_h in code_map.items():
        actual = sha256_file(project_path(rel_f))
        if actual != expected_h:
            raise RuntimeError(f"代码文件 SHA256 失配（{rel_f}）：{actual} != {expected_h}")
    return manifest, actual_manifest_sha


def _index_episodes_strict(
    suite_episodes: dict[str, list[dict[str, Any]]],
    suite_names: list[str],
) -> dict[tuple[str, str, int], dict[str, Any]]:
    """校验 (suite, case_id, seed) 键全局唯一并建立严格对齐索引。"""
    indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
    for sname in suite_names:
        for ep in suite_episodes[sname]:
            if "case_id" not in ep or "seed" not in ep:
                raise ValueError(f"回合记录缺少 case_id 或 seed（suite={sname}）")
            key = (str(sname), str(ep["case_id"]), int(ep["seed"]))
            if key in indexed:
                raise ValueError(f"发现重复回合键：{key}")
            indexed[key] = ep
    return indexed


def _summarize_arm_pair(
    name: str,
    tier: str,
    suite_eps_a: dict[str, list[dict[str, Any]]],
    suite_eps_b: dict[str, list[dict[str, Any]]],
    suite_names: list[str],
    min_meaningful_gain: float,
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
    both_pl_d, both_pt_d, both_ec_d, both_sm_d = [], [], [], []
    for k in keys:
        x = idx_a[k]
        y = idx_b[k]
        xa = bool(x.get("success") and not x.get("collision"))
        yb = bool(y.get("success") and not y.get("collision"))
        if xa and not yb:
            b10 += 1
        elif yb and not xa:
            b01 += 1
        if bool(x.get("success")) and bool(y.get("success")):
            both_pl_d.append(float(x["path_length"]) - float(y["path_length"]))
            both_pt_d.append(float(x["elapsed_time"]) - float(y["elapsed_time"]))
            both_ec_d.append(float(x["energy_proxy"]) - float(y["energy_proxy"]))
            both_sm_d.append(float(x["path_smoothness"]) - float(y["path_smoothness"]))
    lo_per, hi_per = paired_diff_exact_cp_ci(b10, b01, n, alpha=0.05)
    return {
        "name": name,
        "tier": tier,
        "n": n,
        "b10_a_wins": b10,
        "b01_b_wins": b01,
        "net_diff": b10 - b01,
        "cf_sr_diff": (b10 - b01) / max(1, n),
        "cf_sr_diff_per_comp_exact_ci95": [lo_per, hi_per],
        "mcnemar_exact_p": mcnemar_exact(b10, b01),
        "min_meaningful_cf_sr_gain": float(min_meaningful_gain),
        "both_success_n": len(both_pl_d),
        "both_success_delta_pl_m": float(np.mean(both_pl_d)) if both_pl_d else None,
        "both_success_delta_pt_s": float(np.mean(both_pt_d)) if both_pt_d else None,
        "both_success_delta_ec": float(np.mean(both_ec_d)) if both_ec_d else None,
        "both_success_delta_sm": float(np.mean(both_sm_d)) if both_sm_d else None,
    }


def run_frozen_holdout_benchmark(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    out_dir: str | Path = DEFAULT_HOLDOUT_OUT_ROOT,
    arms: list[str] | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """严格校验冻结清单自身 SHA256 与全部依赖 SHA256 后，运行预注册 5 臂对照并生成完整统计报告。"""
    manifest, verified_manifest_sha = verify_holdout_manifest(
        manifest_path, expected_manifest_sha256=expected_manifest_sha256
    )
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dev = str(resolve_device(device))
    td3_ckpt = manifest["checkpoints"]["td3_ckpt"]
    cfm_ckpt = manifest["checkpoints"]["cfm_ckpt"]
    suite_names = list(manifest["suites"].keys())
    run_arms = list(arms) if arms else list(manifest["arms"].keys())

    base_agent, encoder, _ = load_checkpoint(td3_ckpt, dev)
    dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        cfm_ckpt,
        device=dev,
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        keep_online_state=False,
        enable_nearfield_stress=False,
    )

    arm_episodes: dict[str, dict[str, list[dict[str, Any]]]] = {}
    arm_summaries: dict[str, Any] = {}

    for arm_name in run_arms:
        if arm_name not in manifest["arms"]:
            raise ValueError(f"未在冻结清单中注册的实验臂：{arm_name}")
        acfg = manifest["arms"][arm_name]
        clear_model_cache()
        if acfg.get("enable_safety_shield", False):
            agent: Any = ShieldedControlAgent(
                base_agent,
                base_agent,
                encoder,
                mode=str(acfg.get("shield_mode", "rollout")),
                horizon_steps=int(acfg.get("shield_horizon", 4)),
                escape_hold_steps=int(acfg.get("shield_escape_hold", 2)),
                trigger_clear_m=float(acfg.get("shield_trigger_clear", 7.5)),
                trigger_proj_s=float(acfg.get("shield_trigger_proj_s", 2.0)),
                d_safe=float(acfg.get("shield_d_safe", 1.2)),
                radius_inflate=float(acfg.get("shield_radius_inflate", 1.25)),
                timeout_ms=float(acfg.get("shield_timeout_ms", 8.0)),
            )
        else:
            agent = base_agent

        arm_dir = out_root / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        arm_episodes[arm_name] = {}
        suite_reports: dict[str, Any] = {}
        print(f"\n[Step2B Holdout] Running {arm_name} on {suite_names} ...", flush=True)
        for sname in suite_names:
            spath = Path(manifest["suites"][sname]["path"])
            suite_obj = json.loads(spath.read_text(encoding="utf-8"))
            s_out = arm_dir / sname
            s_out.mkdir(parents=True, exist_ok=True)
            s_sum, s_eps = evaluate_suite(
                agent,
                encoder,
                suite_obj,
                decision_config=copy.deepcopy(dec_cfg),
                output_dir=s_out,
                save_trajectories=False,
                keep_online_state=False,
                prepare_env=None,
            )
            suite_reports[sname] = s_sum
            arm_episodes[arm_name][sname] = s_eps

        all_eps = [ep for s in suite_names for ep in arm_episodes[arm_name][s]]
        n_all = len(all_eps)
        cf_cnt = sum(1 for e in all_eps if e.get("success") and not e.get("collision"))
        sr_cnt = sum(1 for e in all_eps if e.get("success"))
        cr_cnt = sum(1 for e in all_eps if e.get("collision"))
        par_cnt = sum(1 for e in all_eps if e.get("paralyzed"))
        to_cnt = sum(1 for e in all_eps if e.get("termination_reason") == "time_limit")
        succ_eps = [e for e in all_eps if e.get("success")]
        lo_cp, hi_cp = clopper_pearson_ci(cf_cnt, n_all, alpha=0.05)
        lo_w, hi_w = wilson_ci(cf_cnt, n_all)
        pooled_lat = summarize_pooled_decision_latency(arm_dir, suite_names)
        sh_stats = summarize_shield_stats(arm_dir, suite_names) if acfg.get("enable_safety_shield", False) else None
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
            "min_clear_mean": float(np.mean([float(e.get("min_obstacle_clearance", 0.0)) for e in all_eps])),
            "succ_pl_mean": float(np.mean([float(e["path_length"]) for e in succ_eps])) if succ_eps else None,
            "succ_pt_mean": float(np.mean([float(e["elapsed_time"]) for e in succ_eps])) if succ_eps else None,
            "succ_ec_mean": float(np.mean([float(e["energy_proxy"]) for e in succ_eps])) if succ_eps else None,
            "succ_sm_mean": float(np.mean([float(e["path_smoothness"]) for e in succ_eps])) if succ_eps else None,
            "per_suite": suite_reports,
            "pooled_decision_latency": pooled_lat["overall"],
            "shield_stats": sh_stats["overall"] if sh_stats else None,
        }
        print(
            f"  -> [{arm_name}] CF-SR={cf_cnt}/{n_all} ({100*cf_cnt/n_all:.2f}%, exact CP95 [{100*lo_cp:.1f}%, {100*hi_cp:.1f}%]), "
            f"SR={100*sr_cnt/n_all:.2f}%, CR={cr_cnt}, PAR={par_cnt}, TO={to_cnt}, Dmg={arm_summaries[arm_name]['damage_mean']:.4f}",
            flush=True,
        )

    paired_comparisons = []
    for cmp_spec in manifest["preregistered_protocol"]["primary_comparisons"]:
        a_name, b_name = cmp_spec["a"], cmp_spec["b"]
        if a_name in arm_episodes and b_name in arm_episodes:
            row = _summarize_arm_pair(
                cmp_spec["name"],
                str(cmp_spec.get("tier", "secondary")),
                arm_episodes[a_name],
                arm_episodes[b_name],
                suite_names,
                float(cmp_spec["min_meaningful_cf_sr_gain"]),
            )
            row["arm_a"] = a_name
            row["arm_b"] = b_name
            paired_comparisons.append(row)

    # 按主/辅助层级分别执行有限样本 FWER<=0.05 联合统计校正与 8 态对称判定
    proto = manifest["preregistered_protocol"]
    alpha_zero = float(proto["family_alpha_zero"])
    alpha_ci = float(proto["family_alpha_ci"])
    for tier_name in ("primary", "secondary"):
        tier_full_m = sum(1 for c in proto["primary_comparisons"] if str(c.get("tier", "secondary")) == tier_name)
        tier_rows = [r for r in paired_comparisons if r["tier"] == tier_name]
        if not tier_rows:
            continue
        # 若仅运行子集臂，Holm 乘数仍以完整预注册家族大小 tier_full_m 兜底，不削弱多重性惩罚
        adj_ps = holm_bonferroni_adjust([float(r["mcnemar_exact_p"]) for r in tier_rows])
        if len(tier_rows) < tier_full_m:
            adj_ps = [min(1.0, float(r["mcnemar_exact_p"]) * tier_full_m) for r in tier_rows]
        comp_ci_alpha = alpha_ci / max(1, tier_full_m)
        for row, hp in zip(tier_rows, adj_ps):
            lo_fam, hi_fam = paired_diff_exact_cp_ci(
                int(row["b10_a_wins"]),
                int(row["b01_b_wins"]),
                int(row["n"]),
                alpha=comp_ci_alpha,
            )
            row["family_size_m"] = int(tier_full_m)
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

    report = {
        "manifest_path": str(project_path(manifest_path).resolve()),
        "manifest_sha256": verified_manifest_sha,
        "arms": arm_summaries,
        "paired_comparisons": paired_comparisons,
    }
    write_json(out_root / "step2b_holdout_report.json", report)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="DPW-CoEvo Step 2B 五臂机制消融与独立未见种子冻结泛化验证")
    parser.add_argument("--generate-only", action="store_true", help="仅生成独立未见种子套件并写入清单与独立 SHA256（不跑评估）")
    parser.add_argument("--reuse-existing-scenes", action="store_true", help="复用已生成且未评估的 5 份场景 JSON 重新生成清单与 SHA256")
    parser.add_argument("--run-all", action="store_true", help="核验冻结清单 SHA256 及全部依赖后运行全部预注册实验臂")
    parser.add_argument("--expected-manifest-sha256", default="", help="--run-all 强制要求传入经审查锁定的清单 64 位 SHA256")
    parser.add_argument("--scene-root", default=DEFAULT_HOLDOUT_SCENE_ROOT)
    parser.add_argument("--out-dir", default=DEFAULT_HOLDOUT_OUT_ROOT)
    parser.add_argument("--td3-ckpt", default=DEFAULT_TD3_CKPT)
    parser.add_argument("--cfm-ckpt", default=DEFAULT_CFM_CKPT)
    parser.add_argument("--arms", nargs="+", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    manifest_path = project_path(args.scene_root) / "holdout_manifest.json"
    if args.generate_only:
        mp, msha = generate_and_freeze_holdout_suites(
            args.scene_root,
            td3_ckpt=args.td3_ckpt,
            cfm_ckpt=args.cfm_ckpt,
            smoke=args.smoke,
            reuse_existing_scenes=args.reuse_existing_scenes,
        )
        print(f"[Step2B] 冻结独立未见种子清单已生成：{mp}", flush=True)
        print(f"[Step2B] 独立清单 SHA256：{msha}", flush=True)
        return
    if args.run_all:
        if not args.expected_manifest_sha256:
            parser.error("--run-all 必须显式传入 --expected-manifest-sha256 <经审查清单SHA256>")
        run_frozen_holdout_benchmark(
            manifest_path,
            expected_manifest_sha256=args.expected_manifest_sha256,
            out_dir=args.out_dir,
            arms=args.arms,
            device=args.device,
        )
        return
    parser.error("请显式指定 --generate-only 或 --run-all")


if __name__ == "__main__":
    main()
