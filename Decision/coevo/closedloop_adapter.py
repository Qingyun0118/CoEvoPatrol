"""CoEvo v3 Phase 2A：闭环能力全局校准器与状态相关残差适配器（Control → Decision 协同进化）。

设计边界与公平约束（严格对齐 Phase 2A 协议）：
  1. 不解冻、不修改底层 `JointFlowMatchingCapability` (OT-CFM) 权重；
  2. 原始 `CFM_step0` 的生成输出（`cost_mean_raw`, `arrival_mean`, `traj_samples`, `p_coll_ucb_raw`, `dmg_ucb_raw`）
     完整保留给到达态串联时钟、几何软净空检验与 `+25` 不可行硬门，绝不污染物理时钟或私自放宽硬门；
  3. 全局校准层（`ClosedLoopGlobalCalibrator`，由 `p2a_calib_only` 与 `p2a_closedloop_cfm` 严格共用）：
     - 效率 4 维 `[PL, PT, EC, Sm]` 采用正斜率受限仿射校准（仅在成功到达的真实闭环航段上拟合）；
     - 软风险采用独立宿主级 Clopper-Pearson 95% 保守上界与部署同口径样本级精确二分求全局 logit 偏移
       （含独立宿主覆盖门槛回退与保守下界；仅作用于软风险评分，绝不改动 `+25` 硬门）；
     - 远期边若启用同一预先锁定的全局软风险系数，显式声明为远期评分假设而非远期校准。
  4. 状态相关残差头（`ClosedLoopResidualHead`，仅 `p2a_closedloop_cfm` 叠加在完全相同的全局校准之上，首轮仅作用于实时首跳边）：
     - 输入为冻结编码器表征 `h_leg`（128 维）与全局校准后基础预测摘要（10 维），零初始化输出层（训练第 0 步严格等价于 `p2a_calib_only`）；
     - 效率残差头：预测归一化空间 `[PL, PT, EC, Sm]` 状态相关残差（`1.5 * tanh` 有界），仅在成功到达航段监督；
     - 底层压力残差头：预测独立、非负、有上界（`[0, 2.0]`）的闭环压力软代价（联合监督真实碰撞/损耗 + 稠密因果 RH-MPR
       实际介入率与 4m 低净空面积），在推理期仅作为独立非负软偏好 `+ w_stress * stress_pred`，绝不降低碰撞概率、损耗上界或解封边。
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


EFF_DIM = 4  # [PL, PT, EC, Sm]（保留 idx=4 S_hinge 原样不变）
ADAPTER_SUMMARY_DIM = 10  # [cost_mean_cal(4), cost_ucb_cal(4), p_coll_soft_ucb(1), dmg_soft_ucb(1)]


def _logit(p: float) -> float:
    pc = float(np.clip(p, 1e-5, 1.0 - 1e-5))
    return float(math.log(pc / (1.0 - pc)))


def fit_positive_affine_1d(
    x: np.ndarray,
    y: np.ndarray,
    *,
    slope_bounds: tuple[float, float] = (0.25, 2.0),
    intercept_bounds: tuple[float, float] = (-1.5, 1.5),
    ridge: float = 1e-2,
) -> tuple[float, float]:
    """拟合带正斜率区间与 L2 向 (1, 0) 收缩的一维仿射校准 y ≈ a * x + b。"""
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(xv) < 4:
        return 1.0, 0.0
    # 围绕 (a=1, b=0) 求解带岭正则的最小二乘：min ||a x + b - y||^2 + ridge * ((a-1)^2 + b^2)
    n = float(len(xv))
    s_xx = float(np.sum(xv * xv)) + ridge * n
    s_x = float(np.sum(xv))
    s_1 = n + ridge * n
    s_xy = float(np.sum(xv * yv)) + ridge * n * 1.0
    s_y = float(np.sum(yv))
    det = s_xx * s_1 - s_x * s_x
    if abs(det) < 1e-12:
        a_hat, b_hat = 1.0, 0.0
    else:
        a_hat = (s_1 * s_xy - s_x * s_y) / det
        b_hat = (s_xx * s_y - s_x * s_xy) / det
    a_clamped = float(np.clip(a_hat, slope_bounds[0], slope_bounds[1]))
    # 斜率截断后在给定 a_clamped 下重解最优截距
    b_opt = (float(np.sum(yv - a_clamped * xv))) / (n + ridge * n)
    b_clamped = float(np.clip(b_opt, intercept_bounds[0], intercept_bounds[1]))
    return a_clamped, b_clamped


def _clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """有限样本独立二项试验精确 Clopper-Pearson 单侧/双侧 95% 上界（k=0 时为 1 - (alpha/2)^(1/n)）。"""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k <= 0:
        return float(1.0 - (alpha / 2.0) ** (1.0 / float(n)))
    # 利用二项尾概率单调二分求精确 P(Bin(n, p) <= k) = alpha/2 的上界
    lo, hi = float(k) / float(n), 1.0
    target = float(alpha) / 2.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        # 计算 P(X <= k)
        log_q = math.log(max(1e-15, 1.0 - mid))
        log_p = math.log(max(1e-15, mid))
        cdf = 0.0
        for j in range(k + 1):
            lc = math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
            cdf += math.exp(lc + j * log_p + (n - j) * log_q)
        if cdf > target:
            lo = mid
        else:
            hi = mid
    return float(hi)


def deployed_edge_mean_probs_np(scaled_logits: np.ndarray, delta: float = 0.0) -> np.ndarray:
    """与部署 `apply_global_calibrator_to_samples` 逐行一致的每边均值概率（先对 K 样本求均值，再逐边裁剪至 [1e-4, 0.999]）。"""
    z = np.asarray(scaled_logits, dtype=np.float64)
    if z.size == 0:
        return np.zeros(0, dtype=np.float64)
    x = np.clip(z + float(delta), -40.0, 40.0)
    sig = 1.0 / (1.0 + np.exp(-x))
    edge_mean = np.mean(sig, axis=-1) if sig.ndim >= 2 else sig.reshape(-1)
    return np.clip(edge_mean, 1e-4, 0.999)


def host_equal_weight_mean_np(values_per_leg: np.ndarray, host_ids: np.ndarray) -> float:
    """按独立宿主等权聚合：先求每个宿主内航段均值，再对所有独立宿主取等权平均。"""
    vals = np.asarray(values_per_leg, dtype=np.float64).reshape(-1)
    h_arr = np.asarray(host_ids, dtype=np.int64).reshape(-1)
    if len(vals) == 0:
        return 0.0
    uniq = np.unique(h_arr)
    return float(np.mean([float(np.mean(vals[h_arr == hi])) for hi in uniq]))


def _solve_deployment_parity_logit_offset(
    scaled_logits: np.ndarray,
    host_ids: np.ndarray,
    target_host_equal_prob: float,
    *,
    bounds: tuple[float, float] = (-2.0, 1.0),
) -> tuple[float, float, float]:
    """在与部署完全一致的逐边裁剪 + 独立宿主等权聚合口径下精确二分求全局 logit 偏移。"""
    z = np.asarray(scaled_logits, dtype=np.float64)
    if z.size == 0:
        return 0.0, 0.0, 0.0

    def _host_mean_prob(delta: float) -> float:
        edge_p = deployed_edge_mean_probs_np(z, delta)
        return host_equal_weight_mean_np(edge_p, host_ids)

    p_before = _host_mean_prob(0.0)
    lo, hi = float(bounds[0]), float(bounds[1])
    if _host_mean_prob(lo) >= target_host_equal_prob:
        return lo, p_before, _host_mean_prob(lo)
    if _host_mean_prob(hi) <= target_host_equal_prob:
        return hi, p_before, _host_mean_prob(hi)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _host_mean_prob(mid) < target_host_equal_prob:
            lo = mid
        else:
            hi = mid
    opt = 0.5 * (lo + hi)
    return float(opt), p_before, _host_mean_prob(opt)


def fit_closedloop_global_calibrator(
    *,
    cost_pred_mean_norm: np.ndarray,
    cost_true_norm: np.ndarray,
    succ_mask: np.ndarray,
    p_coll_pred_mean: np.ndarray,
    y_coll: np.ndarray,
    p_fail_pred_mean: np.ndarray,
    y_fail: np.ndarray,
    dmg_pred_mean: np.ndarray,
    y_dmg: np.ndarray,
    host_ids: np.ndarray,
    coll_logit_s: np.ndarray | None = None,
    fail_logit_s: np.ndarray | None = None,
    temp: float = 1.0,
    apply_soft_risk_to_future: bool = True,
    logit_offset_bounds: tuple[float, float] = (-2.0, 1.0),
    dmg_scale_bounds: tuple[float, float] = (0.25, 2.0),
    prob_floor: float = 0.01,
    dmg_floor: float = 0.003,
    min_hosts_for_risk_shift: int = 20,
    min_pos_hosts_for_dmg_scale: int = 5,
    host_shrink_prior: float = 30.0,
) -> dict[str, Any]:
    """基于训练闭环航段拟合状态无关全局效率仿射校准与独立宿主等权软风险校准。

    核心统计约定（无宿主内独立假设）：
      - 估计目标（二元碰撞/失败）：每宿主等权随机一段风险 E_i[C_i / L_i]。对任意宿主 i 逐点成立
        C_i / L_i <= 1(C_i > 0)，故无任何同宿主独立假设即可严格成立
        E_i[C_i / L_i] <= P(C_i > 0) <= CP95_upper(pos_hosts, n_hosts)（绝不除以平均航段数 L）；
      - 当 n_hosts < min_hosts_for_risk_shift 时严格回退 offset=0.0；满足独立宿主数门槛时，
        以与部署完全一致的 `deployed_edge_mean_probs_np`（先 K 均值再逐边 clip [1e-4, 0.999]）
        + 独立宿主等权均值在限幅区间 `logit_offset_bounds`（默认 `[-2.0, 1.0]`）内精确二分对齐至
        `p_target = max(prob_floor, host_mean_emp, p_host_cp95)`（下调向零温和收缩，上调不收缩）；
        注意该偏移属限幅软评分校准，若原始概率极低导致右端 `+1.0` 饱和仍低于 `p_target`，
        不作“无条件达到保守上界”的承诺，而是显式落盘 `target_met=False`、`upper_offset_saturated=True`、
        `target_shortfall` 与 `fit_status="upper_bound_saturated_below_target"`；
      - 连续损耗幅度（dmg_scale）：独立设置阳性宿主覆盖门槛 `dmg_pos_hosts >= min_pos_hosts_for_dmg_scale`
        （默认 5 个独立有损宿主）；未达门槛严格回退 `dmg_scale = 1.0`（保留宿主 CP95 作描述，不做跨口径折算）；
      - 全部软风险参数仅作用于软风险评分，绝不修改 `+25` 硬门判定。
    """
    succ = np.asarray(succ_mask, dtype=bool).reshape(-1)
    n_total = int(len(succ))
    n_succ = int(np.sum(succ))
    h_arr = np.asarray(host_ids, dtype=np.int64).reshape(-1)
    unique_hosts = np.unique(h_arr)
    n_hosts = int(len(unique_hosts))
    shrink = float(n_hosts) / max(1.0, float(n_hosts) + float(host_shrink_prior))
    t_safe = max(0.2, float(temp))

    # 1) 效率 4 维正斜率仿射校准（仅在成功到达航段上拟合，Sm 与 CFM 均位于 log1p 归一化空间）
    eff_slope = np.ones(EFF_DIM, dtype=np.float64)
    eff_intercept = np.zeros(EFF_DIM, dtype=np.float64)
    if n_succ >= 8:
        x_eff = np.asarray(cost_pred_mean_norm[succ, :EFF_DIM], dtype=np.float64)
        y_eff = np.asarray(cost_true_norm[succ, :EFF_DIM], dtype=np.float64)
        for j in range(EFF_DIM):
            a_j, b_j = fit_positive_affine_1d(x_eff[:, j], y_eff[:, j])
            eff_slope[j] = a_j
            eff_intercept[j] = b_j

    def _fit_deployment_parity_risk_offset(
        p_pred: np.ndarray,
        y_bin: np.ndarray,
        logit_samples: np.ndarray | None,
    ) -> dict[str, Any]:
        yv = np.asarray(y_bin, dtype=np.float64).reshape(-1)
        pv = np.clip(np.asarray(p_pred, dtype=np.float64).reshape(-1), 1e-4, 0.999)
        k_leg = int(np.sum(yv > 0.5))
        pos_hosts = int(len(np.unique(h_arr[yv > 0.5])))
        neg_hosts = int(n_hosts - pos_hosts)
        p_host_cp95 = _clopper_pearson_upper(pos_hosts, n_hosts, alpha=0.05)
        host_mean_emp = host_equal_weight_mean_np(yv, h_arr)
        # 严格合法的宿主等权保守上界：E[C_i / L_i] <= P(C_i > 0) <= CP95_upper(pos_hosts, n_hosts)（不除以 L）
        p_target = max(float(prob_floor), float(host_mean_emp), float(p_host_cp95))

        if logit_samples is not None and np.asarray(logit_samples).size > 0:
            scaled_z = np.asarray(logit_samples, dtype=np.float64) / t_safe
            used_samples = True
        else:
            scaled_z = np.log(pv / (1.0 - pv))
            used_samples = False
        p_before = host_equal_weight_mean_np(deployed_edge_mean_probs_np(scaled_z, 0.0), h_arr)

        if n_hosts < int(min_hosts_for_risk_shift):
            return {
                "logit_offset": 0.0,
                "raw_solved_offset": 0.0,
                "fallback_triggered": True,
                "fallback_reason": f"independent_hosts_{n_hosts}_below_min_{int(min_hosts_for_risk_shift)}",
                "fit_status": "fallback",
                "target_met": bool(p_before >= p_target - 1e-6),
                "upper_offset_saturated": False,
                "lower_offset_saturated": False,
                "target_shortfall": float(max(0.0, p_target - p_before)),
                "n_legs": n_total,
                "k_pos_legs": k_leg,
                "n_hosts": n_hosts,
                "n_pos_hosts": pos_hosts,
                "n_neg_hosts": neg_hosts,
                "host_equal_emp_rate": float(host_mean_emp),
                "p_host_cp95_upper": float(p_host_cp95),
                "p_target_host_equal_conservative": float(p_target),
                "deployed_host_equal_mean_before": float(p_before),
                "deployed_host_equal_mean_after": float(p_before),
                "used_sample_level_parity": bool(used_samples),
            }

        raw_delta, p_before_solved, _ = _solve_deployment_parity_logit_offset(
            scaled_z, h_arr, p_target, bounds=logit_offset_bounds
        )
        # 下调（raw_delta < 0）温和收缩；上调（raw_delta >= 0）不收缩，仍受 logit_offset_bounds 限幅约束
        eff_delta = shrink * raw_delta if raw_delta < 0.0 else raw_delta
        final_delta = float(np.clip(eff_delta, logit_offset_bounds[0], logit_offset_bounds[1]))
        p_after = host_equal_weight_mean_np(deployed_edge_mean_probs_np(scaled_z, final_delta), h_arr)
        shortfall = float(max(0.0, p_target - p_after))
        target_met = bool(shortfall <= 1e-6)
        upper_sat = bool((final_delta >= float(logit_offset_bounds[1]) - 1e-9) and (not target_met))
        lower_sat = bool((final_delta <= float(logit_offset_bounds[0]) + 1e-9) and (p_after > p_target + 1e-6))
        if upper_sat:
            fit_status = "upper_bound_saturated_below_target"
        elif lower_sat:
            fit_status = "lower_bound_saturated_above_target"
        else:
            fit_status = "target_met"
        return {
            "logit_offset": final_delta,
            "raw_solved_offset": float(raw_delta),
            "fallback_triggered": False,
            "fallback_reason": None,
            "fit_status": fit_status,
            "target_met": target_met,
            "upper_offset_saturated": upper_sat,
            "lower_offset_saturated": lower_sat,
            "target_shortfall": shortfall,
            "n_legs": n_total,
            "k_pos_legs": k_leg,
            "n_hosts": n_hosts,
            "n_pos_hosts": pos_hosts,
            "n_neg_hosts": neg_hosts,
            "host_equal_emp_rate": float(host_mean_emp),
            "p_host_cp95_upper": float(p_host_cp95),
            "p_target_host_equal_conservative": float(p_target),
            "deployed_host_equal_mean_before": float(p_before_solved),
            "deployed_host_equal_mean_after": float(p_after),
            "used_sample_level_parity": bool(used_samples),
        }

    coll_fit = _fit_deployment_parity_risk_offset(p_coll_pred_mean, y_coll, coll_logit_s)
    fail_fit = _fit_deployment_parity_risk_offset(p_fail_pred_mean, y_fail, fail_logit_s)

    # 2) 连续损耗幅度校准：严格要求独立有损宿主覆盖（dmg_pos_hosts >= min_pos_hosts_for_dmg_scale），否则回退 dmg_scale=1.0
    yv_d = np.asarray(y_dmg, dtype=np.float64).reshape(-1)
    pv_d = np.clip(np.asarray(dmg_pred_mean, dtype=np.float64).reshape(-1), 0.0, 1.5)
    dmg_pos_hosts = int(len(np.unique(h_arr[yv_d > 1e-6])))
    p_host_dmg_cp95 = _clopper_pearson_upper(dmg_pos_hosts, n_hosts, alpha=0.05)
    host_dmg_means = np.array([float(np.mean(yv_d[h_arr == hi])) for hi in unique_hosts], dtype=np.float64) if n_hosts > 0 else np.zeros(0)
    mean_dmg_true_host = float(np.mean(host_dmg_means)) if n_hosts > 0 else 0.0
    mean_dmg_pred_host = host_equal_weight_mean_np(pv_d, h_arr)
    if n_hosts < int(min_hosts_for_risk_shift):
        dmg_scale = 1.0
        dmg_fallback = True
        dmg_fb_reason = f"independent_hosts_{n_hosts}_below_min_{int(min_hosts_for_risk_shift)}"
        dmg_target = mean_dmg_pred_host
    elif dmg_pos_hosts < int(min_pos_hosts_for_dmg_scale):
        dmg_scale = 1.0
        dmg_fallback = True
        dmg_fb_reason = f"positive_damage_hosts_{dmg_pos_hosts}_below_min_{int(min_pos_hosts_for_dmg_scale)}"
        dmg_target = mean_dmg_pred_host
    else:
        se_host = float(np.std(host_dmg_means, ddof=1) / math.sqrt(n_hosts)) if n_hosts > 1 else 0.0
        dmg_target = max(float(dmg_floor), mean_dmg_true_host + 1.96 * se_host)
        raw_ratio = dmg_target / max(float(dmg_floor), mean_dmg_pred_host)
        log_r = math.log(max(1e-4, raw_ratio))
        eff_log_r = shrink * log_r if log_r < 0.0 else log_r
        dmg_scale = float(np.clip(math.exp(eff_log_r), dmg_scale_bounds[0], dmg_scale_bounds[1]))
        dmg_fallback = False
        dmg_fb_reason = None

    return {
        "version": 1,
        "smoothing_method": "host_equal_weight_cp95_upper_bound_and_pos_host_dmg_gate",
        "estimand": "host_equal_weight_random_leg_risk_with_assumption_free_bound_E_Ci_over_Li_le_P_Ci_gt_0",
        "eff_slope": eff_slope.tolist(),
        "eff_intercept": eff_intercept.tolist(),
        "coll_logit_offset": float(coll_fit["logit_offset"]),
        "fail_logit_offset": float(fail_fit["logit_offset"]),
        "dmg_scale": float(dmg_scale),
        "apply_soft_risk_to_future": bool(apply_soft_risk_to_future),
        "future_soft_risk_note": (
            "远期边共享同一预先锁定的全局软风险系数（作为远期评分假设），"
            "不宣称为远期 K=6 合成输入的独立校准；状态相关残差首轮仅作用于实时首跳边。"
        ),
        "fit_diagnostics": {
            "n_total_legs": n_total,
            "n_succ_legs": n_succ,
            "n_hosts": n_hosts,
            "min_hosts_for_risk_shift": int(min_hosts_for_risk_shift),
            "min_pos_hosts_for_dmg_scale": int(min_pos_hosts_for_dmg_scale),
            "host_shrink_weight": float(shrink),
            "coll": coll_fit,
            "fail": fail_fit,
            "dmg": {
                "host_equal_mean_true": mean_dmg_true_host,
                "host_equal_mean_old_pred": mean_dmg_pred_host,
                "p_host_dmg_cp95_upper_descriptive": float(p_host_dmg_cp95),
                "dmg_target_conservative": float(dmg_target),
                "dmg_scale": float(dmg_scale),
                "n_pos_hosts": dmg_pos_hosts,
                "fallback_triggered": bool(dmg_fallback),
                "fallback_reason": dmg_fb_reason,
            },
        },
    }


class ClosedLoopResidualHead(nn.Module):
    """轻量状态相关闭环残差头（仅叠加于实时首跳边，不解冻 OT-CFM）。

    输出：
      - `delta_eff`: `(B, 4)`，归一化空间 `[PL, PT, EC, Sm]` 状态相关残差，严格有界 `[-1.5, 1.5]`；
      - `stress_pred`: `(B,)`，独立、非负、有上界 `[0.0, 2.0]` 的闭环干预/低净空压力预测。
    """

    def __init__(
        self,
        h_dim: int = 128,
        summary_dim: int = ADAPTER_SUMMARY_DIM,
        hidden_dim: int = 64,
        eff_bound: float = 1.5,
        stress_bound: float = 2.0,
    ) -> None:
        super().__init__()
        self.h_dim = int(h_dim)
        self.summary_dim = int(summary_dim)
        self.hidden_dim = int(hidden_dim)
        self.eff_bound = float(eff_bound)
        self.stress_bound = float(stress_bound)

        in_dim = self.h_dim + self.summary_dim
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.eff_head = nn.Linear(self.hidden_dim, EFF_DIM)
        self.stress_head = nn.Linear(self.hidden_dim, 1)

        # 零初始化效率残差头，确保第 0 步与全局校准基线零偏差
        nn.init.zeros_(self.eff_head.weight)
        nn.init.zeros_(self.eff_head.bias)
        nn.init.zeros_(self.stress_head.weight)
        nn.init.constant_(self.stress_head.bias, -2.5)

    def forward(self, h_leg: torch.Tensor, base_summary: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([h_leg, base_summary], dim=-1)
        feat = self.trunk(x)
        delta_eff = self.eff_bound * torch.tanh(self.eff_head(feat))
        stress_pred = self.stress_bound * torch.sigmoid(self.stress_head(feat)).squeeze(-1)
        return delta_eff, stress_pred


def build_adapter_summary_tensor(
    cost_mean_cal: torch.Tensor,
    cost_ucb_cal: torch.Tensor,
    p_coll_soft_ucb: torch.Tensor,
    dmg_soft_ucb: torch.Tensor,
) -> torch.Tensor:
    """组装 10 维基础预测摘要供状态相关残差头输入。"""
    return torch.cat(
        [
            cost_mean_cal[:, :EFF_DIM],
            cost_ucb_cal[:, :EFF_DIM],
            p_coll_soft_ucb.unsqueeze(-1),
            dmg_soft_ucb.unsqueeze(-1),
        ],
        dim=-1,
    )


def apply_global_calibrator_to_samples(
    *,
    cost_s: torch.Tensor,
    coll_logit_s: torch.Tensor,
    fail_logit_s: torch.Tensor,
    dmg_s: torch.Tensor,
    ver_dmg_raw_s: torch.Tensor,
    temp: float,
    online_risk_bias: float,
    kappa: float,
    cvar_alpha: float,
    calibrator: dict[str, Any],
    is_future_batch: bool,
) -> dict[str, torch.Tensor]:
    """在生成样本级施加共享全局校准，再按完全相同的 K 路径 CVaR/UCB 规则聚合。

    返回同时包含原始未改动的 `*_raw`（供到达链、几何软检验时钟与 `+25` 硬门）
    与校准后的 `cost_mean / cost_ucb / p_coll_mean / p_coll_ucb / p_fail_mean / dmg_mean / dmg_ucb`。
    """
    K = int(cost_s.shape[1])
    k_tail = max(1, int(math.ceil(K * float(cvar_alpha))))
    t_safe = max(0.2, float(temp))

    # 1) 原始未改动聚合（与 JointFlowMatchingCapability.predict 严格数值等价）
    p_coll_raw_s = torch.sigmoid((coll_logit_s + float(online_risk_bias)) / t_safe)
    p_fail_raw_s = torch.sigmoid((fail_logit_s + float(online_risk_bias)) / t_safe)
    dmg_raw_comb_s = 0.5 * dmg_s + 0.5 * (p_coll_raw_s * ver_dmg_raw_s)

    cost_mean_raw = cost_s.mean(dim=1)
    cost_std_raw = cost_s.std(dim=1, unbiased=False)
    cost_cvar_raw = torch.topk(cost_s, k_tail, dim=1).values.mean(dim=1)
    cost_ucb_raw = 0.5 * cost_cvar_raw + 0.5 * (cost_mean_raw + float(kappa) * cost_std_raw)

    p_coll_mean_raw = p_coll_raw_s.mean(dim=1).clamp(1e-4, 0.999)
    p_coll_cvar_raw = torch.topk(p_coll_raw_s, k_tail, dim=1).values.mean(dim=1)
    p_coll_ucb_raw = (
        0.5 * p_coll_cvar_raw + 0.5 * (p_coll_mean_raw + float(kappa) * p_coll_raw_s.std(dim=1, unbiased=False))
    ).clamp(1e-4, 0.999)
    p_fail_mean_raw = p_fail_raw_s.mean(dim=1).clamp(1e-4, 0.999)
    dmg_mean_raw = dmg_raw_comb_s.mean(dim=1).clamp(0.0, 1.5)
    dmg_cvar_raw = torch.topk(dmg_raw_comb_s, k_tail, dim=1).values.mean(dim=1).clamp(0.0, 1.5)
    dmg_ucb_raw = (
        0.6 * dmg_cvar_raw + 0.4 * (dmg_mean_raw + float(kappa) * dmg_raw_comb_s.std(dim=1, unbiased=False))
    ).clamp(0.0, 1.5)

    # 2) 全局效率仿射校准（仅改变前 4 维，idx=4 S_hinge 保持原样）
    device = cost_s.device
    dtype = cost_s.dtype
    slope = torch.ones((1, 1, cost_s.shape[-1]), device=device, dtype=dtype)
    inter = torch.zeros((1, 1, cost_s.shape[-1]), device=device, dtype=dtype)
    slope[0, 0, :EFF_DIM] = torch.as_tensor(calibrator["eff_slope"], device=device, dtype=dtype)
    inter[0, 0, :EFF_DIM] = torch.as_tensor(calibrator["eff_intercept"], device=device, dtype=dtype)
    cost_cal_s = cost_s * slope + inter

    cost_mean_cal = cost_cal_s.mean(dim=1)
    cost_std_cal = cost_cal_s.std(dim=1, unbiased=False)
    cost_cvar_cal = torch.topk(cost_cal_s, k_tail, dim=1).values.mean(dim=1)
    cost_ucb_cal = 0.5 * cost_cvar_cal + 0.5 * (cost_mean_cal + float(kappa) * cost_std_cal)

    # 3) 全局软风险样本级偏移（再按原 K 路径聚合）；若远期禁用软风险偏移则保持原软风险
    apply_risk = (not is_future_batch) or bool(calibrator.get("apply_soft_risk_to_future", True))
    if apply_risk:
        c_off = float(calibrator.get("coll_logit_offset", 0.0))
        f_off = float(calibrator.get("fail_logit_offset", 0.0))
        d_sc = float(calibrator.get("dmg_scale", 1.0))
        # 在已温度缩放的 logit 空间加全局偏移（等价于对概率做固定赔率倍率平移，避免与温度 T 耦合）
        p_coll_cal_s = torch.sigmoid((coll_logit_s + float(online_risk_bias)) / t_safe + c_off)
        p_fail_cal_s = torch.sigmoid((fail_logit_s + float(online_risk_bias)) / t_safe + f_off)
        dmg_cal_comb_s = (dmg_raw_comb_s * d_sc).clamp(0.0, 1.5)

        p_coll_mean_cal = p_coll_cal_s.mean(dim=1).clamp(1e-4, 0.999)
        p_coll_cvar_cal = torch.topk(p_coll_cal_s, k_tail, dim=1).values.mean(dim=1)
        p_coll_ucb_cal = (
            0.5 * p_coll_cvar_cal + 0.5 * (p_coll_mean_cal + float(kappa) * p_coll_cal_s.std(dim=1, unbiased=False))
        ).clamp(1e-4, 0.999)
        p_fail_mean_cal = p_fail_cal_s.mean(dim=1).clamp(1e-4, 0.999)
        dmg_mean_cal = dmg_cal_comb_s.mean(dim=1).clamp(0.0, 1.5)
        dmg_cvar_cal = torch.topk(dmg_cal_comb_s, k_tail, dim=1).values.mean(dim=1).clamp(0.0, 1.5)
        dmg_ucb_cal = (
            0.6 * dmg_cvar_cal + 0.4 * (dmg_mean_cal + float(kappa) * dmg_cal_comb_s.std(dim=1, unbiased=False))
        ).clamp(0.0, 1.5)
    else:
        p_coll_mean_cal = p_coll_mean_raw
        p_coll_ucb_cal = p_coll_ucb_raw
        p_fail_mean_cal = p_fail_mean_raw
        dmg_mean_cal = dmg_mean_raw
        dmg_ucb_cal = dmg_ucb_raw

    return {
        "cost_mean_raw": cost_mean_raw,
        "cost_ucb_raw": cost_ucb_raw,
        "p_coll_mean_raw": p_coll_mean_raw,
        "p_coll_ucb_raw": p_coll_ucb_raw,
        "p_fail_mean_raw": p_fail_mean_raw,
        "dmg_mean_raw": dmg_mean_raw,
        "dmg_ucb_raw": dmg_ucb_raw,
        "cost_mean": cost_mean_cal,
        "cost_ucb": cost_ucb_cal,
        "cost_epi_std": cost_std_cal,
        "p_coll_mean": p_coll_mean_cal,
        "p_coll_ucb": p_coll_ucb_cal,
        "p_fail_mean": p_fail_mean_cal,
        "dmg_mean": dmg_mean_cal,
        "dmg_ucb": dmg_ucb_cal,
        "epistemic_score": (cost_std_raw.mean(dim=-1) + 2.0 * p_coll_raw_s.std(dim=1, unbiased=False)),
    }


@torch.no_grad()
def predict_cfm_with_adapter(
    model: nn.Module,
    ego: torch.Tensor,
    obs: torch.Tensor,
    obs_mask: torch.Tensor,
    *,
    adapter_bundle: dict[str, Any],
    is_future_batch: bool,
    kappa: float = 1.0,
    num_samples: int = 8,
    num_steps: int = 4,
    cvar_alpha: float = 0.25,
    online_risk_bias: float = 0.0,
    online_cost_scale: float = 1.0,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """使用冻结 OT-CFM 模型与闭环适配器执行一次前向推理。

    - 与 `model.predict()` 严格共享相同的 `sample_joint` 随机数消费次序；
    - 仅对实时首跳边（`not is_future_batch`）叠加状态相关残差头（当 `adapter_bundle["mode"]` 启用时）。
    """
    h_leg = model.encoder(ego, obs, obs_mask)
    B = int(h_leg.shape[0])
    K = int(num_samples)
    samples = model.sample_joint(h_leg, num_samples=K, num_steps=num_steps, generator=generator)

    traj_s = samples[:, :, :32]
    arr_s = samples[:, :, 32:39]
    cost_s = samples[:, :, 39:44] * float(online_cost_scale)
    dmg_log_s = samples[:, :, 44].clamp(0.0, 2.8)
    dmg_s = torch.expm1(dmg_log_s) / 10.0

    h_rep = h_leg.unsqueeze(1).expand(B, K, -1)
    ver_in = torch.cat([h_rep, traj_s], dim=-1).reshape(B * K, -1)
    ver_out = model.real_verifier(ver_in).view(B, K, 3)
    prior_out = model.prior_risk_head(h_leg)
    temp = float(model.coll_temperature.item())
    coll_logit_s = 0.6 * ver_out[:, :, 0] + 0.4 * prior_out[:, 0:1]
    fail_logit_s = 0.6 * ver_out[:, :, 1] + 0.4 * prior_out[:, 1:2]
    ver_dmg_raw_s = torch.expm1(F.softplus(ver_out[:, :, 2]).clamp(0.0, 2.8)) / 10.0

    out = apply_global_calibrator_to_samples(
        cost_s=cost_s,
        coll_logit_s=coll_logit_s,
        fail_logit_s=fail_logit_s,
        dmg_s=dmg_s,
        ver_dmg_raw_s=ver_dmg_raw_s,
        temp=temp,
        online_risk_bias=online_risk_bias,
        kappa=kappa,
        cvar_alpha=cvar_alpha,
        calibrator=adapter_bundle["calibrator"],
        is_future_batch=is_future_batch,
    )
    out["arrival_mean"] = arr_s.mean(dim=1)
    out["traj_samples"] = traj_s
    out["h_leg"] = h_leg
    out["stress_pred"] = torch.zeros((B,), device=h_leg.device, dtype=h_leg.dtype)

    res_head: ClosedLoopResidualHead | None = adapter_bundle.get("residual_head")
    mode = str(adapter_bundle.get("mode", "calib_only"))
    if (not is_future_batch) and res_head is not None and mode in ("closedloop_full", "closedloop_eff_only"):
        summary = build_adapter_summary_tensor(
            out["cost_mean"], out["cost_ucb"], out["p_coll_ucb"], out["dmg_ucb"]
        )
        delta_eff, stress_pred = res_head(h_leg, summary)
        pad_zero = torch.zeros((B, 1), device=h_leg.device, dtype=h_leg.dtype)
        delta_5 = torch.cat([delta_eff, pad_zero], dim=-1)
        out["cost_mean"] = out["cost_mean"] + delta_5
        out["cost_ucb"] = out["cost_ucb"] + delta_5
        out["delta_eff"] = delta_eff
        if mode == "closedloop_full":
            out["stress_pred"] = stress_pred
    return out


def save_closedloop_adapter(
    path: str | Path,
    *,
    mode: str,
    calibrator: dict[str, Any],
    residual_head: ClosedLoopResidualHead | None = None,
    stress_weight: float = 0.60,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """持久化闭环能力适配器（全局校准参数 + 可选轻量状态相关残差头）。"""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": 1,
        "mode": str(mode),
        "stress_weight": float(stress_weight),
        "calibrator": copy.deepcopy(calibrator),
        "residual_head_config": (
            {
                "h_dim": residual_head.h_dim,
                "summary_dim": residual_head.summary_dim,
                "hidden_dim": residual_head.hidden_dim,
                "eff_bound": residual_head.eff_bound,
                "stress_bound": residual_head.stress_bound,
            }
            if residual_head is not None
            else None
        ),
        "residual_head_state": (
            {k: v.detach().cpu() for k, v in residual_head.state_dict().items()}
            if residual_head is not None
            else None
        ),
        "metadata": copy.deepcopy(metadata or {}),
    }
    torch.save(payload, out_p)
    return out_p


def load_closedloop_adapter(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    """加载闭环能力适配器并置于 eval 模式。"""
    p = Path(path).resolve()
    payload = torch.load(p, map_location="cpu", weights_only=False)
    res_head = None
    if payload.get("residual_head_config") is not None and payload.get("residual_head_state") is not None:
        rc = payload["residual_head_config"]
        res_head = ClosedLoopResidualHead(**rc).to(device)
        res_head.load_state_dict(payload["residual_head_state"])
        res_head.eval()
    return {
        "path": str(p),
        "version": int(payload.get("version", 1)),
        "mode": str(payload.get("mode", "calib_only")),
        "stress_weight": float(payload.get("stress_weight", 0.60)),
        "calibrator": copy.deepcopy(payload["calibrator"]),
        "residual_head": res_head,
        "metadata": copy.deepcopy(payload.get("metadata") or {}),
    }


def train_closedloop_residual_head(
    *,
    h_train: np.ndarray,
    summary_train: np.ndarray,
    eff_target_res_train: np.ndarray,
    succ_mask_train: np.ndarray,
    stress_target_train: np.ndarray,
    h_val: np.ndarray,
    summary_val: np.ndarray,
    eff_target_res_val: np.ndarray,
    succ_mask_val: np.ndarray,
    stress_target_val: np.ndarray,
    device: str = "cpu",
    seed: int = 20260901,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    stress_loss_weight: float = 1.0,
    hidden_dim: int = 64,
) -> tuple[ClosedLoopResidualHead, dict[str, Any]]:
    """训练轻量状态相关闭环残差头，并严格按 `val_select` 联合验证损失选模。"""
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = torch.device(device)

    head = ClosedLoopResidualHead(
        h_dim=int(h_train.shape[1]),
        summary_dim=int(summary_train.shape[1]),
        hidden_dim=int(hidden_dim),
    ).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    ht = torch.as_tensor(h_train, dtype=torch.float32, device=dev)
    st = torch.as_tensor(summary_train, dtype=torch.float32, device=dev)
    et = torch.as_tensor(eff_target_res_train, dtype=torch.float32, device=dev)
    mt = torch.as_tensor(succ_mask_train, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(stress_target_train, dtype=torch.float32, device=dev)

    hv = torch.as_tensor(h_val, dtype=torch.float32, device=dev)
    sv = torch.as_tensor(summary_val, dtype=torch.float32, device=dev)
    ev = torch.as_tensor(eff_target_res_val, dtype=torch.float32, device=dev)
    mv = torch.as_tensor(succ_mask_val, dtype=torch.float32, device=dev)
    yv = torch.as_tensor(stress_target_val, dtype=torch.float32, device=dev)

    def _eval_loss(
        h_x: torch.Tensor,
        s_x: torch.Tensor,
        e_y: torch.Tensor,
        m_y: torch.Tensor,
        str_y: torch.Tensor,
    ) -> tuple[torch.Tensor, float, float]:
        de, sp = head(h_x, s_x)
        if float(m_y.sum()) > 0.5:
            eff_per = F.smooth_l1_loss(de, e_y, reduction="none", beta=0.5).mean(dim=-1)
            eff_l = (eff_per * m_y).sum() / m_y.sum().clamp_min(1.0)
        else:
            eff_l = torch.zeros((), device=dev)
        str_l = F.smooth_l1_loss(sp, str_y, reduction="mean", beta=0.2)
        tot = eff_l + float(stress_loss_weight) * str_l
        return tot, float(eff_l.detach().cpu()), float(str_l.detach().cpu())

    n_tr = int(len(h_train))
    best_state = copy.deepcopy(head.state_dict())
    head.eval()
    with torch.no_grad():
        v_tot0, v_eff0, v_str0 = _eval_loss(hv, sv, ev, mv, yv)
    best_val_loss = float(v_tot0.detach().cpu())
    best_epoch = 0
    best_metrics = {"val_total": best_val_loss, "val_eff": v_eff0, "val_stress": v_str0}

    for ep in range(1, int(epochs) + 1):
        head.train()
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=dev)
            loss, _, _ = _eval_loss(ht[idx_t], st[idx_t], et[idx_t], mt[idx_t], yt[idx_t])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()

        head.eval()
        with torch.no_grad():
            v_tot, v_eff, v_str = _eval_loss(hv, sv, ev, mv, yv)
            v_tot_f = float(v_tot.detach().cpu())
            if v_tot_f < best_val_loss:
                best_val_loss = v_tot_f
                best_epoch = int(ep)
                best_state = copy.deepcopy(head.state_dict())
                best_metrics = {"val_total": v_tot_f, "val_eff": v_eff, "val_stress": v_str}

    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        tr_tot, tr_eff, tr_str = _eval_loss(ht, st, et, mt, yt)
    history = {
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "init_val_total": float(v_tot0.detach().cpu()),
        "init_val_eff": float(v_eff0),
        "init_val_stress": float(v_str0),
        "best_val_total": float(best_metrics["val_total"]),
        "best_val_eff": float(best_metrics["val_eff"]),
        "best_val_stress": float(best_metrics["val_stress"]),
        "final_train_total": float(tr_tot.detach().cpu()),
        "final_train_eff": float(tr_eff),
        "final_train_stress": float(tr_str),
        "num_train_legs": n_tr,
        "num_train_succ_legs": int(np.sum(succ_mask_train)),
        "num_val_legs": int(len(h_val)),
        "num_val_succ_legs": int(np.sum(succ_mask_val)),
    }
    return head, history
