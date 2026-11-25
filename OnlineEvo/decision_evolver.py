"""决策层部署期在线协同演化器（Intermediate/Slow Scale）。

通过非侵入式包装既有 CapabilityEnsemble 与 PointerTourSelector/CapabilityTourSelector，
实现从离线底座向部署期非平稳环境的无缝在线协同进化：
  1. 时空核衰减流场记忆（Temporal Decay Flow Belief）：
     用 exp(-(t - t_k) / tau_t) 对历史当地流速记录按年龄衰减，避免时变海洋中过期流速污染规划；
  2. 航段级能力残差在线校准头（OnlineCalibratedEnsemble, 36 参数）：
     冻结离线 CapabilityEnsemble，每完成一个真实航段即利用零成本闭环反馈
     (PL, PT, EC, S_sm, collision) 更新对数代价与碰撞 logit 残差头，并施加信任域与旧域锚点巩固；
  3. 显式控制→决策耦合通道（Control-to-Decision Coupling）：
     将底层 OnlineControlAdapter 实时遥测 (d_t^m, 1 - h̄_t, ||φ_t||_F, g_t^{flow}) 注入校准头，
     在强流/推力衰减刚发生、尚未完成整段航行时即可先觉上调高阻/高密航段风险与代价；
  4. 可选漂移触发中途重规划开关（midleg_replan，默认 False）：
     在持续漂移超阈或航段严重滞后时触发带冷却时间、距离下限与得分滞回保护的安全中途改道。
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable

import numpy as np

from Decision.capability.features import COST_METRICS

BASE_ENV_METRICS = ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")
CALIB_CTX_DIM = 6


DEFAULT_DECISION_EVO_CONFIG: dict[str, Any] = {
    "enabled": True,
    "mode": "campe_coevo",           # campe_coevo / direct_finetune / source_only
    "use_temporal_flow_decay": True, # 消融开关：时空流场记忆衰减
    "flow_decay_tau": 65.0,          # 流场记忆时间衰减常数（s）
    "flow_min_weight": 0.05,         # 丢弃过旧流场记忆的最小权重阈值
    "use_leg_calibration": True,     # 消融开关：航段级能力残差在线校准
    "use_control_coupling": True,    # 消融开关：底层控制遥测→高层风险/代价耦合
    "use_anchor": True,              # 消融开关：旧域锚点巩固与防遗忘
    "use_trust_region": True,        # 消融开关：校准参数信任域投影
    "eta_cost": 0.42,                # 对数代价残差校准步长
    "eta_risk": 0.65,                # 碰撞风险 logit 残差校准步长
    "r_psi": 0.24,                   # 单航段校准参数信任域半径（Frobenius 范数）
    "psi_norm_cap": 1.35,            # 校准参数全局范数上限
    "anchor_drift_th": 0.28,         # 巩固决策锚点的最大漂移阈值
    "anchor_consolidate_rate": 0.08,
    "coupling_cost_gain": 0.22,      # 先觉控制→决策代价放大系数（作用于逆流/拥挤航段）
    "coupling_risk_gain": 1.05,      # 先觉控制→决策碰撞 logit 抬升系数
    "coupling_drift_deadzone": 0.18, # 低于该漂移阈值时不触发先觉耦合（保证静态零回退）
    # 可选漂移触发中途重规划开关（默认 False，严格保持到点重规划）
    "midleg_replan": False,
    "midleg_cooldown_steps": 30,     # 距上次决策最小间隔步数（15s）
    "midleg_min_target_dist": 25.0,  # 距当前目标小于该距离时不中途换点（m）
    "midleg_persist_steps": 8,       # 漂移/流场创新需连续超阈步数
    "midleg_drift_th": 0.48,         # 触发中途重规划的漂移门限
    "midleg_flow_th": 0.60,          # 触发中途重规划的流场创新门限
    "midleg_time_overrun_ratio": 1.55,  # 实际已耗时超过出发前预测 PT 的倍率门限
    "midleg_hysteresis_margin": 0.18,   # 切换目标所需的最优巡回得分相对改善幅度
    "midleg_max_switches_per_episode": 3,  # 单回合中途改道次数上限，防止反复横跳
}


def resolve_decision_evo_config(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """校验并补全决策层在线协同演化配置。"""
    cfg = copy.deepcopy(DEFAULT_DECISION_EVO_CONFIG)
    if settings:
        cfg.update(copy.deepcopy(settings))
    mode = str(cfg.get("mode", "campe_coevo"))
    if mode not in ("campe_coevo", "direct_finetune", "source_only"):
        raise ValueError(f"未知决策演化模式：{mode}")
    cfg["mode"] = mode
    cfg["flow_decay_tau"] = max(1.0, float(cfg["flow_decay_tau"]))
    cfg["midleg_cooldown_steps"] = max(1, int(cfg["midleg_cooldown_steps"]))
    cfg["midleg_persist_steps"] = max(1, int(cfg["midleg_persist_steps"]))
    return cfg


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p_c / (1.0 - p_c))


def build_leg_calibration_context(vec_batch: np.ndarray, telemetry: dict[str, Any] | None) -> np.ndarray:
    """从航段特征向量与底层控制遥测构造 6 维校准上下文 z ∈ R^6。

    同时兼容 v1 (23 维) 与 v2 (33 维) 航段特征，仅读取前 23 维共享索引：
      - vec[:, 8]: cur_loc_x / 5.0（沿程流速，负值为逆流）
      - vec[:, 9]: cur_loc_y / 5.0（横流）
      - vec[:, 13]: num_blocking / 10.0（障碍阻挡数）
    """
    v = np.asarray(vec_batch, dtype=np.float64)
    if v.ndim == 1:
        v = v[None, :]
    n = v.shape[0]
    headwind = np.clip(-v[:, 8] * (5.0 / 1.5), 0.0, 2.0)
    crosswind = np.clip(np.abs(v[:, 9]) * (5.0 / 1.5), 0.0, 2.0)
    clutter = np.clip(v[:, 13], 0.0, 2.0)
    if telemetry is None:
        d_m = 0.0
        ctrl_load = 0.0
    else:
        d_m = float(np.clip(telemetry.get("d_m", 0.0), 0.0, 1.5))
        eff_def = float(np.clip(telemetry.get("eff_deficit", 0.0), 0.0, 1.0))
        phi_n = float(np.clip(telemetry.get("phi_norm", 0.0), 0.0, 1.5))
        ctrl_load = float(np.clip(eff_def + 0.5 * phi_n, 0.0, 1.5))
    return np.column_stack(
        [
            np.ones(n, dtype=np.float64),
            headwind,
            crosswind,
            clutter,
            np.full(n, d_m, dtype=np.float64),
            np.full(n, ctrl_load, dtype=np.float64),
        ]
    )


class OnlineCalibratedEnsemble:
    """冻结 CapabilityEnsemble 之上的轻量在线残差校准代理（36 参数 + 控制→决策耦合）。"""

    def __init__(
        self,
        base_ensemble,
        config: dict[str, Any] | None = None,
        telemetry_fn: Callable[[], dict[str, Any]] | None = None,
    ):
        self.base_ensemble = base_ensemble
        self.config = resolve_decision_evo_config(config)
        self.telemetry_fn = telemetry_fn
        # 透传底层只读元数据，100% 兼容 PointerTourSelector / CapabilityTourSelector / build_capability_graph
        self.feature_version = int(getattr(base_ensemble, "feature_version", 1))
        self.vec_dim = int(getattr(base_ensemble, "vec_dim", 23))
        self.grid_channels = int(getattr(base_ensemble, "grid_channels", 3))
        self.grid_shape = getattr(base_ensemble, "grid_shape", None)
        self.cost_scales = np.asarray(base_ensemble.cost_scales, dtype=np.float32)
        self.safety_calibration = copy.deepcopy(base_ensemble.safety_calibration)
        self.metadata = copy.deepcopy(getattr(base_ensemble, "metadata", {}))
        self.reset_adapter(keep_state=False)

    def reset_adapter(self, *, keep_state: bool = False) -> None:
        if not keep_state or not hasattr(self, "psi_cost"):
            self.psi_cost = np.zeros((CALIB_CTX_DIM, len(COST_METRICS)), dtype=np.float64)
            self.psi_risk = np.zeros((CALIB_CTX_DIM,), dtype=np.float64)
            self.psi_cost_anchor = np.zeros_like(self.psi_cost)
            self.psi_risk_anchor = np.zeros_like(self.psi_risk)
        self._first_pass_cache: dict[str, Any] | None = None
        self._stats = {
            "leg_updates": 0,
            "cumulative_update_norm": 0.0,
            "sum_cost_rel_err": 0.0,
            "coll_feedback_count": 0,
        }

    def begin_decision_cycle(self) -> None:
        """在一次决策开始时清空 Pass 1 缓存，确保 Pass 2 二阶推理不会覆盖首段特征。"""
        self._first_pass_cache = None

    def _get_telemetry(self) -> dict[str, Any]:
        if self.telemetry_fn is None:
            return {"d_m": 0.0, "eff_deficit": 0.0, "phi_norm": 0.0, "flow_innov": 0.0, "obs_risk": 0.0}
        return self.telemetry_fn()

    def predict(
        self,
        vec_batch: np.ndarray,
        grid_batch: np.ndarray,
        *,
        kappa: float | None = None,
        batch_size: int = 1024,
    ) -> dict[str, np.ndarray]:
        """在冻结主干预测基础上叠加在线残差校准与先觉控制→决策风险耦合。"""
        base_pred = self.base_ensemble.predict(vec_batch, grid_batch, kappa=kappa, batch_size=batch_size)
        if not self.config["enabled"] or self.config["mode"] == "source_only" or len(base_pred["cost_mean"]) == 0:
            return base_pred

        tel = self._get_telemetry() if self.config["use_control_coupling"] else None
        z = build_leg_calibration_context(vec_batch, tel)  # (N, 6)
        k_val = float(self.safety_calibration.get("kappa", 1.0) if kappa is None else kappa)

        out = {k: v.copy() for k, v in base_pred.items()}
        scales = np.maximum(self.cost_scales.astype(np.float64), 1e-6)

        # 1. 学习到的航段级残差校准项
        delta_log_cost = np.zeros((len(z), len(COST_METRICS)), dtype=np.float64)
        delta_coll_logit = np.zeros((len(z),), dtype=np.float64)
        if self.config["use_leg_calibration"]:
            delta_log_cost = delta_log_cost + np.clip(z @ self.psi_cost, -0.75, 0.95)
            delta_coll_logit = delta_coll_logit + np.clip(z @ self.psi_risk, -2.0, 2.5)

        # 2. 先觉控制→决策耦合项（底层控制器在非平稳强流/衰减中吃力时即时上调高逆流/拥挤航段代价与风险）
        if self.config["use_control_coupling"] and tel is not None:
            dead = float(self.config["coupling_drift_deadzone"])
            excess_drift = max(0.0, float(tel.get("d_m", 0.0)) - dead)
            eff_def = max(0.0, float(tel.get("eff_deficit", 0.0)) - 0.04)
            flow_in = max(0.0, float(tel.get("flow_innov", 0.0)) - 0.25)
            severity_sig = min(1.5, excess_drift + 1.15 * eff_def + 0.50 * flow_in)
            if severity_sig > 1e-6:
                # 逆流、横流、障碍拥挤越重的航段受非平稳漂移放大越明显
                leg_exposure = 0.30 + 0.45 * z[:, 1] + 0.25 * z[:, 2] + 0.45 * z[:, 3]
                c_gain = float(self.config["coupling_cost_gain"]) * severity_sig * leg_exposure
                # 前 4 项 (PL, PT, EC, S_sm) 及安全铰链同步上调
                delta_log_cost[:, :4] += c_gain[:, None] * np.array([[0.7, 1.0, 1.1, 0.9]])
                delta_log_cost[:, 4] += 1.25 * c_gain
                delta_coll_logit += float(self.config["coupling_risk_gain"]) * severity_sig * (0.25 + 0.55 * z[:, 3] + 0.40 * z[:, 1] + 0.25 * z[:, 2])

        # 应用校准至代价、碰撞概率与安全净空
        base_c_norm = np.maximum(out["cost_mean"].astype(np.float64) / scales[None, :], 0.0)
        adj_log = np.clip(np.log1p(base_c_norm) + delta_log_cost, 0.0, 10.0)
        adj_c_norm = np.expm1(adj_log)
        cost_ratio = np.clip((adj_c_norm + 1e-6) / (base_c_norm + 1e-6), 0.35, 3.0)
        out["cost_norm_mean"] = adj_c_norm.astype(np.float32)
        out["cost_mean"] = (adj_c_norm * scales[None, :]).astype(np.float32)
        out["cost_std"] = (out["cost_std"].astype(np.float64) * cost_ratio).astype(np.float32)
        out["cost_norm_std"] = (out["cost_norm_std"].astype(np.float64) * cost_ratio).astype(np.float32)

        adj_p_coll = _sigmoid(_logit(out["p_coll_mean"].astype(np.float64)) + delta_coll_logit)
        out["p_coll_mean"] = adj_p_coll.astype(np.float32)
        out["p_coll_upper"] = np.clip(adj_p_coll + k_val * out["p_coll_std"].astype(np.float64), 0.0, 1.0).astype(np.float32)

        # 高风险校准同步保守压缩最小净空估计
        clear_shift = np.maximum(0.0, delta_coll_logit) * 0.9
        out["min_clear_mean"] = (out["min_clear_mean"].astype(np.float64) - clear_shift).astype(np.float32)
        out["min_clear_lower"] = (out["min_clear_lower"].astype(np.float64) - clear_shift).astype(np.float32)

        # 仅缓存本次决策周期内首次（Pass 1）前向批次，保证首段 (pos0 -> remaining[j]) 索引精确对应
        if self._first_pass_cache is None:
            self._first_pass_cache = {
                "z": z,
                "base_cost_mean": base_pred["cost_mean"].astype(np.float64),
                "base_p_coll": base_pred["p_coll_mean"].astype(np.float64),
            }
        return out

    def update_from_completed_leg(
        self,
        z_leg: np.ndarray,
        base_cost_pred: np.ndarray,
        base_p_coll_pred: float,
        actual_costs4: np.ndarray,
        actual_collided: bool,
        *,
        telemetry: dict[str, Any] | None = None,
        update_cost: bool = True,
    ) -> None:
        """利用真实完成航段的闭环反馈保守更新 36 参数校准头（带信任域与旧域锚点）。

        当 update_cost=False（例如超时未完成航段但发生碰撞）时，跳过部分航程代价回归，仅更新风险头。
        """
        if not self.config["enabled"] or not self.config["use_leg_calibration"] or self.config["mode"] == "source_only":
            return
        z = np.asarray(z_leg, dtype=np.float64).reshape(CALIB_CTX_DIM)
        scales = np.maximum(self.cost_scales.astype(np.float64), 1e-6)

        # 1. 前 4 项物理代价对数残差目标（仅完整到达航段参与代价校准）
        pred_norm4 = np.maximum(np.asarray(base_cost_pred[:4], dtype=np.float64) / scales[:4], 0.0)
        act_norm4 = np.maximum(np.asarray(actual_costs4[:4], dtype=np.float64) / scales[:4], 0.0)
        target_delta4 = np.clip(np.log1p(act_norm4) - np.log1p(pred_norm4), -0.9, 1.1)
        # 第 5 项安全铰链代理：碰撞时给予正向残差监督
        target_delta5 = 0.45 if actual_collided else -0.05
        target_delta = np.concatenate([target_delta4, [target_delta5]])

        # 2. 碰撞风险 logit 残差梯度（二元交叉熵对 logit 的梯度即 p_hat - y）
        pred_logit = float(_logit(np.array([base_p_coll_pred]))[0] + z @ self.psi_risk)
        pred_prob = float(_sigmoid(np.array([pred_logit]))[0])
        y_coll = 1.0 if actual_collided else 0.0
        risk_grad = (pred_prob - y_coll) * z  # 若真实碰撞且预测低，grad < 0 -> 更新抬升 logit

        # 统计相对误差用于诊断
        if update_cost:
            rel_err = float(np.mean(np.abs(act_norm4 - pred_norm4) / np.maximum(pred_norm4, 0.2)))
            self._stats["sum_cost_rel_err"] += rel_err
        if actual_collided:
            self._stats["coll_feedback_count"] += 1

        if self.config["mode"] == "direct_finetune":
            if update_cost:
                err_c = (z @ self.psi_cost) - target_delta
                self.psi_cost = np.clip(self.psi_cost - 0.35 * np.outer(z, err_c), -2.5, 2.5)
            self.psi_risk = np.clip(self.psi_risk - 0.55 * risk_grad, -3.0, 3.0)
            self._stats["leg_updates"] += 1
            return

        # 归一化步长以防长上下文向量引发梯度爆炸
        z_norm2 = float(np.dot(z, z)) + 1e-6
        d_m = 0.0 if telemetry is None else float(telemetry.get("d_m", 0.0))
        # 非平稳漂移越大或发生真实碰撞时，门控权重更高
        gate = float(np.clip(0.45 + 0.45 * min(d_m, 1.0) + (0.25 if actual_collided else 0.0), 0.35, 1.0))

        if update_cost:
            err_c = (z @ self.psi_cost) - target_delta
            psi_c_new = self.psi_cost - (float(self.config["eta_cost"]) * gate / z_norm2) * np.outer(z, err_c)
        else:
            psi_c_new = self.psi_cost.copy()
        psi_r_new = self.psi_risk - (float(self.config["eta_risk"]) * gate / z_norm2) * risk_grad

        # 低漂移旧域锚点吸引（防连续部署灾难性遗忘）
        if self.config["use_anchor"]:
            th_anc = float(self.config["anchor_drift_th"])
            lam = 0.015 + 0.06 * float(np.clip((th_anc - d_m) / max(th_anc, 1e-6), 0.0, 1.0))
            psi_c_new = psi_c_new - lam * (psi_c_new - self.psi_cost_anchor)
            psi_r_new = psi_r_new - lam * (psi_r_new - self.psi_risk_anchor)

        # 参数空间信任域投影
        if self.config["use_trust_region"]:
            r_psi = float(self.config["r_psi"])
            dc = psi_c_new - self.psi_cost
            dr = psi_r_new - self.psi_risk
            step_norm = math.sqrt(float(np.sum(dc * dc) + np.sum(dr * dr)))
            if step_norm > r_psi:
                scale_tr = r_psi / step_norm
                psi_c_new = self.psi_cost + dc * scale_tr
                psi_r_new = self.psi_risk + dr * scale_tr
            cap = float(self.config["psi_norm_cap"])
            tot_norm = math.sqrt(float(np.sum(psi_c_new * psi_c_new) + np.sum(psi_r_new * psi_r_new)))
            if tot_norm > cap:
                scale_cap = cap / tot_norm
                psi_c_new = psi_c_new * scale_cap
                psi_r_new = psi_r_new * scale_cap

        upd_norm = math.sqrt(
            float(np.sum((psi_c_new - self.psi_cost) ** 2) + np.sum((psi_r_new - self.psi_risk) ** 2))
        )
        self.psi_cost = psi_c_new
        self.psi_risk = psi_r_new
        self._stats["leg_updates"] += 1
        self._stats["cumulative_update_norm"] += upd_norm

        # 低漂移、无碰撞稳态下巩固锚点
        if self.config["use_anchor"] and (not actual_collided) and d_m < float(self.config["anchor_drift_th"]):
            beta = float(self.config["anchor_consolidate_rate"])
            self.psi_cost_anchor = (1.0 - beta) * self.psi_cost_anchor + beta * self.psi_cost
            self.psi_risk_anchor = (1.0 - beta) * self.psi_risk_anchor + beta * self.psi_risk

    def summary(self) -> dict[str, Any]:
        u = max(1, int(self._stats["leg_updates"]))
        return {
            "leg_updates": int(self._stats["leg_updates"]),
            "cumulative_update_norm": float(self._stats["cumulative_update_norm"]),
            "mean_cost_rel_err": float(self._stats["sum_cost_rel_err"]) / float(u),
            "coll_feedback_count": int(self._stats["coll_feedback_count"]),
            "psi_norm": float(math.sqrt(float(np.sum(self.psi_cost ** 2) + np.sum(self.psi_risk ** 2)))),
            "anchor_dist": float(
                math.sqrt(
                    float(
                        np.sum((self.psi_cost - self.psi_cost_anchor) ** 2)
                        + np.sum((self.psi_risk - self.psi_risk_anchor) ** 2)
                    )
                )
            ),
        }


def apply_temporal_flow_decay(
    context: dict[str, Any],
    *,
    tau: float = 65.0,
    min_weight: float = 0.05,
) -> dict[str, Any]:
    """基于 flow_history_times 与 elapsed_time 为流场记忆附加指数时间衰减权重（第 5 列）。"""
    fh = context.get("flow_history")
    ft = context.get("flow_history_times")
    if fh is None or ft is None:
        return context
    hist = np.asarray(fh, dtype=np.float64)
    times = np.asarray(ft, dtype=np.float64).reshape(-1)
    if hist.size == 0 or len(times) != len(hist):
        return context
    hist4 = hist[:, :4] if hist.ndim == 2 and hist.shape[1] >= 4 else hist.reshape(-1, 4)
    t_now = float(context.get("elapsed_time", float(times[-1]) if len(times) else 0.0))
    ages = np.maximum(0.0, t_now - times)
    weights = np.exp(-ages / max(float(tau), 1e-3))
    # 始终保留最近一条实测记录，同时过滤掉过旧权重低于阈值的陈旧观测
    keep = weights >= float(min_weight)
    keep[-1] = True
    decayed = np.column_stack([hist4[keep], weights[keep]]).astype(np.float32)
    out = dict(context)
    out["flow_history"] = decayed
    return out


class OnlineDecisionEvolver:
    """部署期决策层在线协同演化包装器（兼容 USVEnv target_selector 全部协议）。"""

    def __init__(
        self,
        base_selector,
        config: dict[str, Any] | None = None,
        telemetry_fn: Callable[[], dict[str, Any]] | None = None,
    ):
        self.base_selector = base_selector
        self.config = resolve_decision_evo_config(config)
        self.telemetry_fn = telemetry_fn
        self.strategy = f"{getattr(base_selector, 'strategy', 'decision')}_online_evo"
        # 将底层 selector 的 ensemble 替换为 OnlineCalibratedEnsemble 代理
        if hasattr(base_selector, "ensemble") and base_selector.ensemble is not None:
            raw_ens = getattr(base_selector.ensemble, "base_ensemble", base_selector.ensemble)
            self.calibrated_ensemble = OnlineCalibratedEnsemble(
                raw_ens, config=self.config, telemetry_fn=telemetry_fn
            )
            base_selector.ensemble = self.calibrated_ensemble
        else:
            self.calibrated_ensemble = None
        self.keep_state_on_reset = False
        self._init_episode_tracking()

    def _init_episode_tracking(self) -> None:
        self._pending_leg: dict[str, Any] | None = None
        self._last_decision_step = -1000
        self._persist_counter = 0
        self._midleg_replan_triggers = 0
        self._midleg_switches = 0
        self._in_midleg_call = False

    def reset(self, *, keep_state: bool | None = None) -> None:
        """与 USVEnv.reset() 对齐；连续部署模式下通过 keep_state_on_reset=True 保留校准参数。"""
        keep = self.keep_state_on_reset if keep_state is None else bool(keep_state)
        if hasattr(self.base_selector, "reset"):
            self.base_selector.reset()
        if self.calibrated_ensemble is not None:
            self.calibrated_ensemble.reset_adapter(keep_state=keep)
        self._init_episode_tracking()

    @property
    def trace(self):
        return getattr(self.base_selector, "trace", [])

    def _get_telemetry(self) -> dict[str, Any]:
        if self.telemetry_fn is None:
            return {"d_m": 0.0, "eff_deficit": 0.0, "phi_norm": 0.0, "flow_innov": 0.0, "obs_risk": 0.0}
        return self.telemetry_fn()

    @staticmethod
    def _collision_counter(context: dict[str, Any]) -> int:
        """读取精确到物理子步的因果碰撞累计计数，避免同一步先撞后到时碰撞归属错位。"""
        if "collision_substeps" in context:
            return int(context["collision_substeps"])
        return int(context.get("collision_steps", 0)) + int(bool(context.get("step_collision", False)))

    def _close_and_calibrate_leg(self, context: dict[str, Any]) -> None:
        """航段结束时回收真实闭环代价与碰撞标志，驱动能力残差头在线校准。

        仅当目标真正到达时才执行代价回归，防止超时未完成航段的部分代价被错学为低成本；
        未完成但确实发生碰撞的航段仅更新碰撞风险头。
        """
        if self._pending_leg is None or self.calibrated_ensemble is None:
            self._pending_leg = None
            return
        pend = self._pending_leg
        self._pending_leg = None
        # 至少推进 2 步才算有效闭环航段反馈
        step_delta = int(context.get("step_count", 0)) - int(pend["start_step"])
        if step_delta < 2:
            return
        chosen = int(pend["chosen"])
        visited = np.asarray(context.get("visited", []))
        if chosen >= 0:
            reached = bool(chosen < len(visited) and visited[chosen])
        else:
            reached = bool(context.get("success", False))

        coll_now = self._collision_counter(context)
        collided = coll_now > int(pend["coll_counter_before"])
        if (not reached) and (not collided):
            # 超时截断且未到达、未碰撞：绝不拿未完成的残缺航程更新代价模型
            return

        actual4 = np.array(
            [max(0.0, float(context["metrics"][m]) - pend["metrics_before"][i]) for i, m in enumerate(BASE_ENV_METRICS)],
            dtype=np.float64,
        )
        self.calibrated_ensemble.update_from_completed_leg(
            pend["z_leg"],
            pend["base_cost_pred"],
            pend["base_p_coll_pred"],
            actual4,
            collided,
            telemetry=self._get_telemetry(),
            update_cost=reached,
        )

    def should_replan(self, context: dict[str, Any]) -> bool:
        """可选漂移触发中途重规划判定（默认 midleg_replan=False 时恒返回 False）。"""
        if not self.config["enabled"] or not self.config["midleg_replan"]:
            return False
        if self._midleg_switches >= int(self.config.get("midleg_max_switches_per_episode", 3)):
            return False
        remaining = np.flatnonzero(np.asarray(context["visited"]) == 0)
        if len(remaining) < 2:
            self._persist_counter = 0
            return False
        step_now = int(context.get("step_count", 0))
        if step_now - self._last_decision_step < int(self.config["midleg_cooldown_steps"]):
            return False
        cur_target = int(context.get("target_index", -1))
        if cur_target < 0 or cur_target not in remaining:
            return False
        pos = np.asarray(context["position"], dtype=np.float64).reshape(2)
        tgt_pos = np.asarray(context["waypoints"], dtype=np.float64)[cur_target]
        if float(np.linalg.norm(tgt_pos - pos)) < float(self.config["midleg_min_target_dist"]):
            self._persist_counter = 0
            return False

        tel = self._get_telemetry()
        drift_hit = (
            float(tel.get("d_m", 0.0)) >= float(self.config["midleg_drift_th"])
            or float(tel.get("flow_innov", 0.0)) >= float(self.config["midleg_flow_th"])
        )
        overrun_hit = False
        if self._pending_leg is not None and self._pending_leg["pred_pt"] > 5.0:
            elapsed_leg = float(context["metrics"]["elapsed_time"]) - float(self._pending_leg["metrics_before"][1])
            overrun_hit = elapsed_leg > float(self.config["midleg_time_overrun_ratio"]) * float(self._pending_leg["pred_pt"])

        if drift_hit or overrun_hit:
            self._persist_counter += 1
        else:
            self._persist_counter = max(0, self._persist_counter - 1)

        if self._persist_counter >= int(self.config["midleg_persist_steps"]):
            self._persist_counter = 0
            self._midleg_replan_triggers += 1
            self._in_midleg_call = True
            return True
        return False

    def __call__(self, context: dict[str, Any]) -> int:
        is_midleg = self._in_midleg_call
        self._in_midleg_call = False
        cur_target_before = int(context.get("target_index", -1))

        # 仅在常规到点（非中途重规划）时闭环结算上一完整航段；中途换点时直接丢弃未完成航段
        if not is_midleg:
            self._close_and_calibrate_leg(context)
        else:
            self._pending_leg = None

        # 应用时空衰减流场记忆
        dec_ctx = (
            apply_temporal_flow_decay(
                context,
                tau=float(self.config["flow_decay_tau"]),
                min_weight=float(self.config["flow_min_weight"]),
            )
            if (self.config["enabled"] and self.config["use_temporal_flow_decay"] and self.config["mode"] != "source_only")
            else context
        )

        if self.calibrated_ensemble is not None:
            self.calibrated_ensemble.begin_decision_cycle()
        selected = int(self.base_selector(dec_ctx))
        self._last_decision_step = int(context.get("step_count", 0))

        # 中途重规划滞回保护：仅当替代目标的完整巡回得分相对继续当前目标改善足够显著才切换
        if is_midleg and cur_target_before >= 0 and selected != cur_target_before:
            trace = getattr(self.base_selector, "trace", [])
            if trace:
                last_ev = trace[-1]
                cand_list = last_ev.get("candidate_costs", [])
                cur_cand = next((c for c in cand_list if int(c["index"]) == cur_target_before), None)
                new_cand = next((c for c in cand_list if int(c["index"]) == selected), None)
                if cur_cand is not None and new_cand is not None:
                    def _cand_tour_score(c: dict) -> float:
                        for k in ("best_tour_score", "tour_score", "score"):
                            if c.get(k) is not None:
                                return float(c[k])
                        return 0.0

                    def _cand_tour_feasible(c: dict) -> bool:
                        if c.get("best_tour_violations") is not None:
                            return int(c["best_tour_violations"]) == 0
                        return bool(c.get("feasible", True))

                    cur_s = _cand_tour_score(cur_cand)
                    new_s = _cand_tour_score(new_cand)
                    cur_feas = _cand_tour_feasible(cur_cand)
                    new_feas = _cand_tour_feasible(new_cand)
                    rel_gain = (cur_s - new_s) / max(abs(cur_s), 1.0)
                    # 若当前目标仍可行且新目标收益未达滞回门槛，保持原目标防振荡，并同步底层 trace
                    if cur_feas and new_feas and rel_gain < float(self.config["midleg_hysteresis_margin"]):
                        rejected = int(selected)
                        selected = cur_target_before
                        last_ev["chosen_index"] = int(selected)
                        if "costs" in cur_cand:
                            last_ev["costs"] = copy.deepcopy(cur_cand["costs"])
                        if "score" in cur_cand:
                            last_ev["score"] = float(cur_cand["score"])
                        last_ev["tour_score"] = float(cur_s)
                        if cur_cand.get("best_tour_violations") is not None:
                            last_ev["tour_violations"] = int(cur_cand["best_tour_violations"])
                        elif "violations" in cur_cand:
                            last_ev["tour_violations"] = int(cur_cand["violations"])
                        # 重写首步路线与拒绝标记，保持 trace、待结算记录与实际目标一致
                        old_plan = list(last_ev.get("planned_sequence", []))
                        if selected in old_plan:
                            old_plan.remove(selected)
                            last_ev["planned_sequence"] = [selected] + old_plan
                        else:
                            last_ev["planned_sequence"] = [selected]
                        last_ev["hysteresis_kept_current"] = True
                        last_ev["hysteresis_rejected_index"] = rejected
                    else:
                        self._midleg_switches += 1
                else:
                    self._midleg_switches += 1

        # 记录新航段出发前快照，供到达后闭环校准使用
        if self.calibrated_ensemble is not None:
            remaining = sorted(int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0))
            cache = self.calibrated_ensemble._first_pass_cache
            if cache is not None and len(cache["z"]) > 0:
                if selected in remaining:
                    local_idx = remaining.index(selected)
                else:
                    local_idx = 0
                if local_idx < len(cache["z"]):
                    self._pending_leg = {
                        "chosen": selected,
                        "start_step": int(context.get("step_count", 0)),
                        "metrics_before": [float(context["metrics"][m]) for m in BASE_ENV_METRICS],
                        "coll_counter_before": self._collision_counter(context),
                        "z_leg": cache["z"][local_idx].copy(),
                        "base_cost_pred": cache["base_cost_mean"][local_idx].copy(),
                        "base_p_coll_pred": float(cache["base_p_coll"][local_idx]),
                        "pred_pt": float(cache["base_cost_mean"][local_idx][1]),
                    }
        return selected

    def finish(self, context: dict[str, Any]) -> None:
        self._close_and_calibrate_leg(context)
        if hasattr(self.base_selector, "finish"):
            self.base_selector.finish(context)

    def summary(self) -> dict[str, Any]:
        base_sum = self.base_selector.summary() if hasattr(self.base_selector, "summary") else {}
        cal_sum = self.calibrated_ensemble.summary() if self.calibrated_ensemble is not None else {}
        return {
            **base_sum,
            "strategy": self.strategy,
            "online_evo_mode": self.config["mode"],
            "midleg_replan_enabled": bool(self.config["midleg_replan"]),
            "midleg_replan_triggers": int(self._midleg_replan_triggers),
            "midleg_switches": int(self._midleg_switches),
            "calibration": cal_sum,
        }
