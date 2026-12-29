"""CoEvoPatrol 统一梦境决策器：支持路线 A（概率能力集成）与路线 B（无 AE 联合流匹配 OT-CFM）。

特性：
  1. 严格因果：仅消耗 decision_context + 在线物理辨识上下文 sysid_state；
  2. 双阶段选点：实时动力学首跳评估 + 全矩阵能力感知全局非对称 TSP 规划；
  3. 防抖事件触发中途重规划（冷却期 + 距离门控 + 风险突增/偏离异常 + 滞回切换门槛）；
  4. 航次内/跨航次在线贝叶斯风险与代价残差校准；
  5. 内置全局规划遗憾与瓶颈边日志记录，直接驱动协同进化闭环。
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import torch

from Decision.geometry import ReferencePlanner, obstacles_signature
from runtime import project_path, resolve_device

from .closedloop_adapter import load_closedloop_adapter, predict_cfm_with_adapter
from .features import (
    COST_DIM,
    DEFAULT_SYSID_STATE,
    JOINT_U_DIM,
    _obstacles_to_array,
    decode_arrival_local_to_world,
    decode_local_trajectory_to_world,
    extract_context_leg_batch,
)
from .models import (
    DeterministicCapabilityRegressor,
    JointFlowMatchingCapability,
    OnlineResidualCapabilityHead,
    ProbabilisticCapabilityEnsemble,
)
from .nearfield_gpu import SIGMA_WEIGHTS, rollout_nearfield_stress
from .tour_solver import (
    compute_planning_regret,
    polish_fixed_first_hop,
    solve_open_tsp,
    solve_open_tsp_all_first_hops,
)

COEVO_STRATEGIES: tuple[str, ...] = ("coevo_ensemble", "coevo_cfm", "coevo_detreg")
COEVO_PLANNER_MODES: tuple[str, ...] = ("caproute", "greedy_cap")

# 缓存已加载的能力模型与闭环适配器，避免每回合重复磁盘 I/O
_MODEL_CACHE: dict[tuple[str, str], tuple[torch.nn.Module, dict[str, Any]]] = {}
_ADAPTER_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}


def clear_model_cache() -> None:
    _MODEL_CACHE.clear()
    _ADAPTER_CACHE.clear()


def resolve_coevo_config(config: dict[str, Any]) -> dict[str, Any]:
    """校验并补全 CoEvo 梦境决策器配置默认值。"""
    resolved = copy.deepcopy(config)
    strategy = str(resolved.get("strategy", ""))
    if strategy not in COEVO_STRATEGIES:
        raise ValueError(f"未知 CoEvo 决策策略：{strategy}")
    if not resolved.get("model_path"):
        raise ValueError(f"CoEvo 策略 {strategy} 必须指定 model_path")

    defaults: dict[str, Any] = {
        "version": 1,
        "device": "auto",
        "replan_mode": "closed_loop",  # closed_loop（到点重规划）或 open_loop（消融对照）
        # 效率权重 [PL, PT, EC, Sm, S_hinge]（归一化空间内）
        "cost_weights": [0.30, 0.30, 0.20, 0.05, 0.15],
        "geom_anchor_weight": 0.72,   # 精确几何距离 + 走廊阻塞绕行基线锚定权重
        "geom_distance_mode": "straight_blockage",  # "straight_blockage"（默认直线+阻塞）或 "static_astar"（静态岛礁精确A*）
        "static_astar_resolution": 2.0,
        "static_astar_margin": 1.0,
        "blockage_detour_m": 14.0,    # 每颗阻塞直连走廊的障碍等效绕行长度 (m)
        "risk_weight": 3.5,           # -log(1 - p_coll) 系数
        "damage_weight": 4.0,         # 预期损耗增量惩罚系数
        "fail_weight": 2.4,           # 失败概率惩罚系数
        "kappa": 0.75,                # 认知不确定性悲观系数
        "coll_threshold": 0.25,       # 实时首跳软可行域碰撞概率上界（对齐校准后离线工作点）
        "damage_margin": 0.10,        # 防瘫痪余量：D_0 + dmg_ucb < 1 - damage_margin
        "infeasible_penalty": 25.0,   # 首跳超出安全阈值时的保底排序惩罚偏移
        # 路线 B 专属采样、到达态串联与物理一致性软校验参数
        "cfm_samples_immediate": 8,
        "cfm_samples_future": 6,
        "cfm_steps": 4,
        "cvar_alpha": 0.25,
        "geom_soft_weight": 0.75,     # 路线 B 生成轨迹对动态外推障碍的软净空惩罚权重
        "use_arrival_chaining": True, # 将首跳梦境生成的到达艏向/速度/损耗/时间真正串联到第二跳远期边
        # 训练期宏观梦境能力边界探索参数（测试期默认关闭，绝不影响测试口径）
        "train_frontier_explore": False,
        "train_frontier_epi_bonus": 0.85,
        "train_frontier_risk_bonus": 0.65,
        # 防抖事件触发中途重规划参数
        "enable_midleg_replan": False,
        "replan_cooldown": 12.0,
        "min_dist_to_replan": 18.0,
        "max_midleg_replans": 4,
        "abort_coll_threshold": 0.55,
        "sysid_jump_threshold": 0.14,
        "hysteresis_margin": 0.45,
        # 在线残差校准参数
        "enable_online_calibration": True,
        "keep_online_state": False,
        "online_lr": 0.20,
        # DPW-CoEvo v2 近场确定性 5-Sigma 连续净空物理压力推演参数（默认关闭以保持向后兼容）
        "enable_nearfield_stress": False,
        "nearfield_top_k": 4,
        "nearfield_horizon": 10,
        # 近场+接缝重排接受阈值 (ms)：超过该墙钟阈值则拒绝重排并回退粗排（不可中止调用的实际耗时仍 100% 计入 IT/dec）
        "nearfield_timeout_ms": 20.0,
        "nearfield_d_safe": 2.0,
        "nearfield_tau_clear": 0.5,
        "nearfield_beta_clear": 1.8,
        "nearfield_beta_dmg": 6.0,
        "nearfield_beta_coll": 12.0,
        "nearfield_beta_par": 35.0,
        "nearfield_beta_wall": 1.5,
        "nearfield_risk_alpha": 0.4,
        "nearfield_seam_samples": 4,
        "record_regret": False,
        "seed": 0,
        # CoEvo v3 Phase 2A 闭环能力适配器（默认 None，向后兼容零影响）
        "closedloop_adapter_path": None,
        "closedloop_adapter_mode_override": None,
        # 实验 2/3 共用冻结 F0 有界在线残差头路径（默认 None，向后兼容零影响）
        "online_residual_path": None,
        # 实验 5 CapRoute vs Greedy-Cap 选路模式与只读诊断开关（默认保持原生 CapRoute 零影响）
        "planner_mode": "caproute",
        "greedy_rng_align": True,
        "record_candidate_diagnostics": False,
        "gpu_sync_timing": False,
    }
    for k, v in defaults.items():
        resolved.setdefault(k, copy.deepcopy(v))
    planner_mode = str(resolved.get("planner_mode", "caproute"))
    if planner_mode not in COEVO_PLANNER_MODES:
        raise ValueError(f"未知 planner_mode：{planner_mode!r}（仅允许 {COEVO_PLANNER_MODES}）")
    resolved["planner_mode"] = planner_mode
    if strategy == "coevo_detreg":
        if resolved.get("online_residual_path"):
            raise ValueError("coevo_detreg 禁止加载 online_residual_path")
        if resolved.get("closedloop_adapter_path"):
            raise ValueError("coevo_detreg 禁止加载 closedloop_adapter_path")
    if planner_mode == "greedy_cap":
        if str(resolved.get("replan_mode", "closed_loop")) != "closed_loop":
            raise ValueError("greedy_cap 模式仅支持 replan_mode='closed_loop'")
        if bool(resolved.get("enable_nearfield_stress", False)):
            raise ValueError("greedy_cap 模式下禁止启用 enable_nearfield_stress")
        if bool(resolved.get("record_regret", False)):
            raise ValueError("greedy_cap 模式下禁止启用 record_regret")
        if bool(resolved.get("enable_midleg_replan", False)):
            raise ValueError("greedy_cap 模式下禁止启用 enable_midleg_replan")
    return resolved


def load_coevo_model(model_path: str | Path, device: str | torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """按路径与设备加载并缓存路线 A 或路线 B 能力模型。"""
    resolved_path = str(project_path(model_path).resolve())
    dev = resolve_device(device)
    cache_key = (resolved_path, str(dev))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    payload = torch.load(resolved_path, map_location="cpu", weights_only=False)
    model_type = str(payload["model_type"])
    arch = payload.get("arch", {})
    if model_type == "coevo_ensemble":
        model: torch.nn.Module = ProbabilisticCapabilityEnsemble(
            num_members=int(arch.get("num_members", 5)),
            hidden_dim=int(arch.get("hidden_dim", 128)),
            num_modes=int(arch.get("num_modes", 3)),
        )
    elif model_type == "coevo_cfm":
        model = JointFlowMatchingCapability(
            hidden_dim=int(arch.get("hidden_dim", 128)),
            flow_dim=int(arch.get("flow_dim", 256)),
            num_blocks=int(arch.get("num_blocks", 4)),
        )
    elif model_type == "coevo_detreg":
        model = DeterministicCapabilityRegressor(
            hidden_dim=int(arch.get("hidden_dim", 128)),
            flow_dim=int(arch.get("flow_dim", 256)),
            num_blocks=int(arch.get("num_blocks", 4)),
        )
    else:
        raise ValueError(f"未知 CoEvo 模型类型：{model_type}")

    model.load_state_dict(payload["state_dict"])
    model.to(dev)
    model.eval()
    meta = {
        "model_type": model_type,
        "norm_stats": payload.get("norm_stats", {}),
        "arch": arch,
        "round": int(payload.get("round", 0)),
    }
    _MODEL_CACHE[cache_key] = (model, meta)
    return model, meta


def _compute_soft_dynamic_geom_risk(
    traj_samples_local: np.ndarray,
    start_pos: np.ndarray,
    target_pos: np.ndarray,
    est_durations: np.ndarray,
    obs_arr: np.ndarray,
    boat_radius: float,
    d0: float = 4.0,
) -> float:
    """对路线 B 生成的 K 条梦境轨迹计算动态外推障碍下的软净空违约均值（绝不做硬截断）。"""
    if len(obs_arr) == 0 or traj_samples_local.size == 0:
        return 0.0
    world_trajs = decode_local_trajectory_to_world(traj_samples_local, start_pos, target_pos)  # (K, P, 2)
    K, P, _ = world_trajs.shape
    fracs = np.linspace(0.0, 1.0, P, dtype=np.float64)
    obs_p0 = obs_arr[:, :2]  # (M, 2)
    obs_v = obs_arr[:, 4:6]  # (M, 2)
    comb_r = obs_arr[:, 2] + float(boat_radius)  # (M,)

    penalties = np.zeros(K, dtype=np.float64)
    for k in range(K):
        dur = float(np.clip(est_durations[k], 5.0, 80.0))
        ts = fracs * dur  # (P,)
        # (P, M, 2)
        obs_t = obs_p0[None, :, :] + obs_v[None, :, :] * ts[:, None, None]
        diff = world_trajs[k, :, None, :] - obs_t
        clears = np.hypot(diff[..., 0], diff[..., 1]) - comb_r[None, :]  # (P, M)
        min_c = np.min(clears, axis=1)  # (P,)
        viol = np.maximum(0.0, float(d0) - min_c) / float(d0)
        penalties[k] = float(np.mean(viol ** 2))
    return float(np.mean(penalties))


class CoEvoDreamSelector:
    """CoEvoPatrol 统一高层梦境决策器，满足 Env/env.py target_selector 全部协议。"""

    def __init__(self, config: dict[str, Any]):
        self.config = resolve_coevo_config(config)
        self.strategy = str(self.config["strategy"])
        self.planner_mode = str(self.config["planner_mode"])
        self.device = resolve_device(self.config["device"])
        self.model, self.model_meta = load_coevo_model(self.config["model_path"], self.device)
        loaded_type = str(self.model_meta.get("model_type", ""))
        if loaded_type != self.strategy:
            raise ValueError(
                f"策略与能力模型检查点类型不匹配：strategy={self.strategy!r} != checkpoint model_type={loaded_type!r}"
            )
        self.cost_weights = np.asarray(self.config["cost_weights"], dtype=np.float64)
        self.cost_weights = self.cost_weights / max(1e-9, float(np.sum(self.cost_weights)))
        self._sysid_provider: Callable[[], dict[str, float]] | None = None
        self._actor_provider: Callable[[], torch.nn.Module | None] | None = None
        self._telemetry_provider: Callable[[float, np.ndarray], dict[str, Any]] | None = None
        self._rng_gen = torch.Generator(device=self.device).manual_seed(int(self.config["seed"]))
        # 近场接缝专用独立随机流，严禁消耗粗排 _rng_gen 以保证 ON/OFF 配对粗排严格一致
        self._seam_rng_gen = torch.Generator(device=self.device).manual_seed(int(self.config["seed"]) + 100003)

        # 可选 Phase 2A 闭环能力适配器（全局校准 + 可选实时边轻量状态相关残差头）
        self.adapter_bundle: dict[str, Any] | None = None
        adapter_path_cfg = self.config.get("closedloop_adapter_path")
        if adapter_path_cfg:
            resolved_ap = str(project_path(adapter_path_cfg).resolve())
            mode_ov = str(self.config.get("closedloop_adapter_mode_override") or "")
            cache_key = (resolved_ap, str(self.device), mode_ov)
            if cache_key not in _ADAPTER_CACHE:
                bundle = load_closedloop_adapter(resolved_ap, device=self.device)
                if mode_ov:
                    bundle = dict(bundle, mode=mode_ov)
                _ADAPTER_CACHE[cache_key] = bundle
            self.adapter_bundle = _ADAPTER_CACHE[cache_key]

        # 实验 2/3 冻结 F0 上的不可变版本化在线残差头（支持下一次选点原子切换，当前航段沿用原预测快照）
        self._online_residual_head: OnlineResidualCapabilityHead | None = None
        self._online_residual_version: int = 0
        self._online_residual_sha256: str | None = None
        self._online_residual_path: str | None = None
        self._staged_online_residual: dict[str, Any] | None = None
        self._pending_version_applied_events: list[dict[str, Any]] = []
        res_path_cfg = self.config.get("online_residual_path")
        if res_path_cfg:
            self.load_online_residual_immediate(res_path_cfg)

        # 跨回合/回合内状态
        self._online_risk_bias = 0.0
        self._online_cost_scale = 1.0
        self._online_calib_updates = 0
        self._reset_episode_state(keep_online=False)

    def _load_residual_checkpoint(
        self,
        residual_path: str | Path,
        expected_sha256: str | None = None,
    ) -> tuple[OnlineResidualCapabilityHead, int, str, str]:
        import hashlib as _hashlib

        rp = project_path(residual_path).resolve()
        if rp.is_symlink() or not rp.is_file():
            raise FileNotFoundError(f"在线残差版本文件不存在或为符号链接：{rp}")
        h = _hashlib.sha256()
        with rp.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        got_sha = h.hexdigest()
        if expected_sha256 is not None and got_sha != str(expected_sha256):
            raise RuntimeError(f"在线残差版本 SHA256 失配：{got_sha} != {expected_sha256} ({rp})")
        payload = torch.load(rp, map_location="cpu", weights_only=True)
        arch = payload.get("arch") or {}
        head = OnlineResidualCapabilityHead(
            hidden_dim=int(arch.get("hidden_dim", 128)),
            bottleneck_dim=int(arch.get("bottleneck_dim", 64)),
            eff_bound=float(arch.get("eff_bound", 0.5)),
            coll_bound=float(arch.get("coll_bound", 0.5)),
        )
        head.load_state_dict(payload["state_dict"])
        head.to(self.device)
        head.eval()
        ver_id = int(payload.get("version_id", 0))
        return head, ver_id, got_sha, str(rp)

    def load_online_residual_immediate(
        self,
        residual_path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """部署或初始化期立即加载已发布在线残差头。"""
        if self.strategy != "coevo_cfm":
            raise ValueError(f"仅 coevo_cfm 允许加载在线残差头，当前策略：{self.strategy!r}")
        head, ver_id, got_sha, rp_str = self._load_residual_checkpoint(residual_path, expected_sha256)
        self._online_residual_head = head
        self._online_residual_version = ver_id
        self._online_residual_sha256 = got_sha
        self._online_residual_path = rp_str
        return {"version_id": ver_id, "version_sha256": got_sha, "path": rp_str}

    def stage_online_residual(
        self,
        residual_path: str | Path,
        *,
        expected_version_id: int | None = None,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """暂存不可变在线残差版本，在当前 worker 下一次选点时原子生效（当前航段沿用原预测快照）。"""
        if self.strategy != "coevo_cfm":
            raise ValueError(f"仅 coevo_cfm 允许暂存在线残差头，当前策略：{self.strategy!r}")
        head, ver_id, got_sha, rp_str = self._load_residual_checkpoint(residual_path, expected_sha256)
        if expected_version_id is not None and ver_id != int(expected_version_id):
            raise RuntimeError(f"在线残差版本号失配：{ver_id} != {expected_version_id}")
        self._staged_online_residual = {
            "head": head,
            "version_id": ver_id,
            "version_sha256": got_sha,
            "path": rp_str,
        }
        return {"version_id": ver_id, "version_sha256": got_sha, "path": rp_str}

    def pop_version_applied_events(self) -> list[dict[str, Any]]:
        ev = list(self._pending_version_applied_events)
        self._pending_version_applied_events.clear()
        return ev

    def set_sysid_provider(self, fn: Callable[[], dict[str, float]] | None) -> None:
        self._sysid_provider = fn

    def set_actor_provider(self, fn: Callable[[], torch.nn.Module | None] | None) -> None:
        """注入底层实时 TD3 Actor 提供器，供 DPW-CoEvo 近场物理压力推演使用。"""
        self._actor_provider = fn

    def set_telemetry_provider(self, fn: Callable[[float, np.ndarray], dict[str, Any]] | None) -> None:
        """注入严格因果的局部感知快照、历史碰撞冷却与逆补偿配置提供器。"""
        self._telemetry_provider = fn

    def get_online_state(self) -> dict[str, Any]:
        """导出宏观梦境在线校准状态，供跨航次持久化传递。"""
        return {
            "online_risk_bias": float(self._online_risk_bias),
            "online_cost_scale": float(self._online_cost_scale),
            "online_calib_updates": int(self._online_calib_updates),
        }

    def load_online_state(self, state: dict[str, Any], *, decay: float = 0.85) -> None:
        """从上一航次恢复宏观梦境在线校准状态（温和衰减防过拟合上一航次）。"""
        if not state:
            return
        d = float(np.clip(decay, 0.0, 1.0))
        self._online_risk_bias = float(np.clip(float(state.get("online_risk_bias", 0.0)) * d, -0.5, 1.4))
        prev_scale = float(state.get("online_cost_scale", 1.0))
        self._online_cost_scale = float(np.clip(1.0 + d * (prev_scale - 1.0), 0.75, 1.65))
        self._online_calib_updates = int(state.get("online_calib_updates", 0))

    def _reset_episode_state(self, *, keep_online: bool) -> None:
        self.trace: list[dict[str, Any]] = []
        self._open_loop_plan: list[int] | None = None
        self._decision_count = 0
        self._multi_target_decision_count = 0
        self._multi_target_candidate_count = 0
        self._planning_seconds = 0.0
        self._rng_align_seconds = 0.0
        self._total_decision_wall_seconds = 0.0
        self._monitor_checks = 0
        self._monitor_seconds = 0.0
        self._infeasible_candidates = 0
        self._fallback_count = 0
        self._midleg_triggers = 0
        self._nearfield_calls = 0
        self._nearfield_seconds = 0.0
        self._nearfield_timeout_fallbacks = 0
        self._nearfield_rerank_flips = 0
        self._static_planner: ReferencePlanner | None = None
        self._static_obs_sig: tuple[tuple[float, float, float], ...] | None = None
        self._static_path_len_cache: dict[tuple[tuple[float, float], tuple[float, float]], float | None] = {}
        self._static_astar_seconds = 0.0
        self._static_astar_fallbacks = 0
        self._decision_ms_list: list[float] = []
        self._rng_align_ms_list: list[float] = []
        self._nearfield_ms_list: list[float] = []
        self._pending_replan: dict[str, Any] | None = None
        self._last_elapsed = -1.0
        self._last_decision_time = -1e9
        self._last_sysid_at_plan = copy.deepcopy(DEFAULT_SYSID_STATE)
        self._active_leg_pred: dict[str, Any] | None = None
        self._active_dream_guidance: dict[str, Any] | None = None
        self._last_metrics_snap: dict[str, float] | None = None
        self._last_coll_steps = 0
        self._last_damage = 0.0
        if not keep_online:
            self._online_risk_bias = 0.0
            self._online_cost_scale = 1.0
            self._online_calib_updates = 0
        else:
            # 跨航次温和衰减，保留同域适应同时防止在新工况锁死
            self._online_risk_bias *= 0.85
            self._online_cost_scale = 1.0 + 0.85 * (self._online_cost_scale - 1.0)

    def _current_sysid(self) -> dict[str, float]:
        if self._sysid_provider is None:
            return DEFAULT_SYSID_STATE
        try:
            return dict(self._sysid_provider())
        except Exception:
            return DEFAULT_SYSID_STATE

    def _maybe_detect_new_episode(self, context: dict[str, Any]) -> None:
        et = float(context.get("elapsed_time", 0.0))
        if self._last_elapsed >= 0.0 and et < self._last_elapsed - 1e-6:
            self._reset_episode_state(keep_online=bool(self.config.get("keep_online_state", False)))
        self._last_elapsed = et

    def _update_online_calibration(self, context: dict[str, Any]) -> None:
        """上一段航程到达后，比较预测代价/碰撞与真实观测，执行轻量贝叶斯偏置校准。"""
        if not self.config.get("enable_online_calibration", True):
            return
        if self._active_leg_pred is None or self._last_metrics_snap is None:
            return
        metrics = context.get("metrics", {})
        actual_pt = max(0.0, float(metrics.get("elapsed_time", 0.0)) - self._last_metrics_snap["elapsed_time"])
        actual_pl = max(0.0, float(metrics.get("path_length", 0.0)) - self._last_metrics_snap["path_length"])
        if actual_pt < 0.5 and actual_pl < 1.0:
            return
        actual_coll = 1.0 if int(context.get("collision_steps", 0)) > self._last_coll_steps else 0.0
        actual_dmg = max(0.0, float(context.get("damage", 0.0)) - self._last_damage)

        pred_p_coll = float(self._active_leg_pred["p_coll_mean"])
        pred_pt_raw = float(self._active_leg_pred["pred_pt_raw"])
        lr = float(self.config["online_lr"])

        # 碰撞残差更新风险 logit 偏置（若意外碰撞或受损则快速提高警惕，安全完成则缓慢回落）
        risk_err = max(actual_coll, min(1.0, actual_dmg * 3.0)) - pred_p_coll
        step_bias = lr * (2.0 * risk_err if risk_err > 0 else 0.35 * risk_err)
        self._online_risk_bias = float(np.clip(self._online_risk_bias + step_bias, -0.5, 1.4))

        # 航时比更新代价尺度（捕捉未知逆流/阻尼导致的整体变慢）
        if pred_pt_raw > 3.0:
            ratio = float(np.clip(actual_pt / pred_pt_raw, 0.65, 1.80))
            self._online_cost_scale = float(
                np.clip((1.0 - lr * 0.5) * self._online_cost_scale + (lr * 0.5) * ratio, 0.75, 1.65)
            )
        self._online_calib_updates += 1

    def _predict_edges(
        self,
        context: dict[str, Any],
        pairs: list[tuple[np.ndarray, np.ndarray, bool]],
        sysid: dict[str, float],
        *,
        num_samples_override: int | None = None,
        pair_init_states: list[dict[str, Any] | None] | None = None,
        generator_override: torch.Generator | None = None,
        is_future_batch: bool = False,
    ) -> dict[str, np.ndarray]:
        egos, obs_b, mask_b = extract_context_leg_batch(
            context, pairs, sysid_state=sysid, pair_init_states=pair_init_states
        )
        t_ego = torch.as_tensor(egos, dtype=torch.float32, device=self.device)
        t_obs = torch.as_tensor(obs_b, dtype=torch.float32, device=self.device)
        t_mask = torch.as_tensor(mask_b, dtype=torch.float32, device=self.device)

        if self.strategy == "coevo_ensemble":
            out = self.model.predict(
                t_ego,
                t_obs,
                t_mask,
                kappa=float(self.config["kappa"]),
                online_risk_bias=self._online_risk_bias,
                online_cost_scale=self._online_cost_scale,
            )
        elif self.strategy == "coevo_detreg":
            out = self.model.predict(
                t_ego,
                t_obs,
                t_mask,
                online_risk_bias=self._online_risk_bias,
                online_cost_scale=self._online_cost_scale,
            )
        else:
            ns = int(num_samples_override or self.config["cfm_samples_immediate"])
            gen = self._rng_gen if generator_override is None else generator_override
            if self.adapter_bundle is not None:
                out = predict_cfm_with_adapter(
                    self.model,
                    t_ego,
                    t_obs,
                    t_mask,
                    adapter_bundle=self.adapter_bundle,
                    is_future_batch=bool(is_future_batch),
                    kappa=float(self.config["kappa"]),
                    num_samples=ns,
                    num_steps=int(self.config["cfm_steps"]),
                    cvar_alpha=float(self.config["cvar_alpha"]),
                    online_risk_bias=self._online_risk_bias,
                    online_cost_scale=self._online_cost_scale,
                    generator=gen,
                )
            else:
                res_head = None if is_future_batch else self._online_residual_head
                out = self.model.predict(
                    t_ego,
                    t_obs,
                    t_mask,
                    kappa=float(self.config["kappa"]),
                    num_samples=ns,
                    num_steps=int(self.config["cfm_steps"]),
                    cvar_alpha=float(self.config["cvar_alpha"]),
                    online_risk_bias=self._online_risk_bias,
                    online_cost_scale=self._online_cost_scale,
                    generator=gen,
                    residual_head=res_head,
                )
        return {k: v.detach().cpu().numpy() for k, v in out.items()}

    def _get_static_astar_planner(self, context: dict[str, Any]) -> ReferencePlanner:
        """基于当前 context 中的静态障碍（vx=vy=0）构建并缓存带船体净空的静态 A* 规划器（同外部基线静态地图权限，严格计入规划耗时）。"""
        t0 = time.perf_counter()
        raw_obs = context.get("obstacles", ())
        static_obs = [
            o
            for o in raw_obs
            if ((not bool(o["movable"])) if "movable" in o else (math.hypot(float(o.get("vx", 0.0)), float(o.get("vy", 0.0))) <= 1e-6))
        ]
        sig = obstacles_signature(static_obs)
        if self._static_planner is None or sig != self._static_obs_sig:
            static_ctx = {
                "map_size": context["map_size"],
                "boat_radius": context["boat_radius"],
                "obstacles": static_obs,
            }
            self._static_planner = ReferencePlanner(
                static_ctx,
                resolution=float(self.config.get("static_astar_resolution", 2.0)),
                safety_margin=float(self.config.get("static_astar_margin", 1.0)),
            )
            self._static_obs_sig = sig
            self._static_path_len_cache.clear()
        self._static_astar_seconds += float(time.perf_counter() - t0)
        return self._static_planner

    def _query_static_astar_length(
        self,
        planner: ReferencePlanner,
        p0: np.ndarray,
        pt: np.ndarray,
    ) -> float | None:
        """查询并缓存无向静态 A* 折线路径长度，严格计入 _static_astar_seconds。"""
        t0 = time.perf_counter()
        ka = (round(float(p0[0]), 4), round(float(p0[1]), 4))
        kb = (round(float(pt[0]), 4), round(float(pt[1]), 4))
        key = (ka, kb) if ka <= kb else (kb, ka)
        if key not in self._static_path_len_cache:
            rp = planner.path(p0, pt)
            if rp is None or len(rp) < 2:
                self._static_path_len_cache[key] = None
            else:
                self._static_path_len_cache[key] = float(np.sum(np.linalg.norm(np.diff(rp, axis=0), axis=1)))
        self._static_astar_seconds += float(time.perf_counter() - t0)
        return self._static_path_len_cache[key]

    def _score_edges(
        self,
        pred: dict[str, np.ndarray],
        cur_damage: float,
        *,
        context: dict[str, Any] | None = None,
        pairs: list[tuple[np.ndarray, np.ndarray, bool]] | None = None,
        include_risk: bool = True,
        is_future_batch: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """根据能力预测 + 精确几何走廊锚定计算每条边的标量代价与可行标志。

        实时首跳采用高保真 CVaR 尾风险 + 动态轨迹软净空 + 软可行域约束；
        远期成对边采用平滑期望风险（无硬悬崖），避免小样本尾部方差拉爆全局 TSP 路径长。
        """
        B = pred["cost_ucb"].shape[0]
        cost_vec = pred["cost_mean"] if is_future_batch else pred["cost_ucb"]
        neural_eff = cost_vec @ self.cost_weights  # (B,)

        # 精确几何距离基线锚定：默认直线+走廊阻塞，可选静态岛礁精确 A*（static_astar，零动态未来信息）
        geom_w = float(self.config.get("geom_anchor_weight", 0.72))
        geom_mode = str(self.config.get("geom_distance_mode", "straight_blockage"))
        if geom_mode not in ("straight_blockage", "static_astar"):
            raise ValueError(f"未知 geom_distance_mode：{geom_mode}")
        if geom_w > 0.0 and context is not None and pairs is not None:
            obs_arr = _obstacles_to_array(context["obstacles"])
            boat_r = float(context["boat_radius"])
            cur = np.asarray(context["current"], dtype=np.float64).reshape(2)
            block_m = float(self.config.get("blockage_detour_m", 14.0))
            static_planner = self._get_static_astar_planner(context) if geom_mode == "static_astar" else None
            geom_eff = np.zeros(B, dtype=np.float64)
            for i, (p0, pt, is_imm) in enumerate(pairs):
                p0_arr = np.asarray(p0, dtype=np.float64)
                pt_arr = np.asarray(pt, dtype=np.float64)
                d_vec = pt_arr - p0_arr
                dist = float(np.hypot(d_vec[0], d_vec[1]))
                if dist < 1e-6:
                    continue
                u_hat = d_vec / dist
                v_eff = max(0.8, 2.2 + 0.6 * float(np.dot(cur, u_hat)))
                a_len = (
                    self._query_static_astar_length(static_planner, p0_arr, pt_arr)
                    if static_planner is not None
                    else None
                )
                if a_len is not None:
                    est_len = float(a_len)
                else:
                    if static_planner is not None:
                        # 静图 A* 无法生成净空路径时，严禁降价回退为直线距离，必须沿用原走廊阻塞估计兜底并计数
                        self._static_astar_fallbacks += 1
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

                    est_len = dist + detour_m
                est_time = est_len / v_eff
                geom_eff[i] = 0.55 * (est_len / 60.0) + 0.45 * (est_time / 25.0)
            eff_cost = geom_w * geom_eff + (1.0 - geom_w) * neural_eff
        else:
            eff_cost = neural_eff

        if not include_risk:
            return eff_cost.astype(np.float64), np.ones(B, dtype=bool)

        if is_future_batch:
            # 远期成对边使用平滑均衡风险（保留全额风险权重但无 +25 硬悬崖，兼顾短路径与高安全）
            p_coll_u = np.clip(0.55 * pred["p_coll_mean"] + 0.45 * pred["p_coll_ucb"], 1e-4, 0.999)
            p_fail = np.clip(pred["p_fail_mean"], 1e-4, 0.999)
            dmg_u = np.clip(0.55 * pred["dmg_mean"] + 0.45 * pred["dmg_ucb"], 0.0, 1.5)
            risk_term = (
                float(self.config["risk_weight"]) * (-np.log(1.0 - p_coll_u))
                + float(self.config["damage_weight"]) * dmg_u
                + float(self.config["fail_weight"]) * (-np.log(1.0 - p_fail))
            )
            return (eff_cost + risk_term).astype(np.float64), np.ones(B, dtype=bool)

        p_coll_u = np.clip(pred["p_coll_ucb"], 1e-4, 0.999)
        p_fail = np.clip(pred["p_fail_mean"], 1e-4, 0.999)
        dmg_u = np.clip(pred["dmg_ucb"], 0.0, 1.5)

        risk_term = (
            float(self.config["risk_weight"]) * (-np.log(1.0 - p_coll_u))
            + float(self.config["damage_weight"]) * dmg_u
            + float(self.config["fail_weight"]) * (-np.log(1.0 - p_fail))
        )

        # 路线 B（CapFlow）与 DetReg 单轨迹动态外推障碍软净空校验（仅对实时首跳启用）
        geom_w = float(self.config.get("geom_soft_weight", 0.0))
        supports_geom_risk = bool(getattr(self.model, "supports_dynamic_geom_risk", self.strategy == "coevo_cfm"))
        if (
            supports_geom_risk
            and geom_w > 0.0
            and context is not None
            and pairs is not None
            and "traj_samples" in pred
        ):
            obs_arr = _obstacles_to_array(context["obstacles"])
            boat_r = float(context["boat_radius"])
            norm_stats = self.model_meta.get("norm_stats", {})
            pt_mean = float(norm_stats.get("cost_mean", [0, 30, 0, 0, 0])[1])
            pt_std = float(norm_stats.get("cost_std", [1, 20, 1, 1, 1])[1])
            for i, (p0, pt, is_imm) in enumerate(pairs):
                if not is_imm:
                    continue
                # 严格沿用原始未改动生成时钟，避免效率残差污染动态障碍外推时钟
                cost_for_clock = pred.get("cost_mean_raw", pred["cost_mean"])
                est_pt = max(5.0, float(cost_for_clock[i, 1]) * pt_std + pt_mean)
                durs = np.full(pred["traj_samples"].shape[1], est_pt, dtype=np.float64)
                g_risk = _compute_soft_dynamic_geom_risk(
                    pred["traj_samples"][i], p0, pt, durs, obs_arr, boat_r
                )
                risk_term[i] += geom_w * g_risk

        # +25 不可行硬门严格保留原始 CFM_step0 碰撞/损耗上界，绝不由软校准或压力头私自解封边
        p_coll_gate = np.clip(pred.get("p_coll_ucb_raw", p_coll_u), 1e-4, 0.999)
        dmg_gate = np.clip(pred.get("dmg_ucb_raw", dmg_u), 0.0, 1.5)
        feasible = (p_coll_gate <= float(self.config["coll_threshold"])) & (
            cur_damage + dmg_gate < 1.0 - float(self.config["damage_margin"])
        )
        total = eff_cost + risk_term + np.where(feasible, 0.0, float(self.config["infeasible_penalty"]))

        # 独立、非负、有上界的闭环干预/低净空压力软代价（仅作用于实时首跳边，只能偏好低压边）
        if (not is_future_batch) and self.adapter_bundle is not None and ("stress_pred" in pred):
            stress_w = max(0.0, float(self.adapter_bundle.get("stress_weight", 0.0)))
            if stress_w > 0.0:
                stress_v = np.clip(np.asarray(pred["stress_pred"], dtype=np.float64), 0.0, 2.0)
                total = total + stress_w * stress_v

        # 训练期宏观梦境“能力边界探索”：仅在训练期显式开启时，对处于可控能力边界 (p_coll in [0.05, 0.32])
        # 且高认知不确定性的首跳边给予适度探索激励，打破全任务选择偏差遗忘
        if bool(self.config.get("train_frontier_explore", False)) and not is_future_batch:
            epi = np.clip(pred.get("epistemic_score", np.zeros(B, dtype=np.float64)), 0.0, 1.5)
            # 高斯核聚焦可控学习边界 p_coll ≈ 0.16，避开零风险开阔直路与 >0.40 必撞边
            bnd_kernel = np.exp(-0.5 * ((p_coll_u - 0.16) / 0.09) ** 2) * (p_coll_u <= 0.38)
            safe_for_explore = (cur_damage + dmg_u) < (1.0 - float(self.config["damage_margin"]))
            bonus = np.where(
                safe_for_explore,
                float(self.config.get("train_frontier_epi_bonus", 0.85)) * epi
                + float(self.config.get("train_frontier_risk_bonus", 0.65)) * bnd_kernel,
                0.0,
            )
            total = total - bonus

        return total.astype(np.float64), feasible

    def _build_matrices(
        self,
        context: dict[str, Any],
        remaining: np.ndarray,
        sysid: dict[str, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], list[tuple[np.ndarray, np.ndarray, bool]]]:
        """构建 (n+2)x(n+2) 风险感知代价矩阵与零风险理想代价矩阵（节点 0=当前位置, 1..n=未访点, n+1=基地）。"""
        pos = np.asarray(context["position"], dtype=np.float64).reshape(2)
        wps = np.asarray(context["waypoints"], dtype=np.float64)
        goal = np.asarray(context["goal"], dtype=np.float64).reshape(2)
        cur_dmg = float(context.get("damage", 0.0))

        n = len(remaining)
        node_pos = [pos] + [wps[int(idx)] for idx in remaining] + [goal]
        dim = n + 2

        imm_pairs: list[tuple[np.ndarray, np.ndarray, bool]] = []
        imm_coords: list[tuple[int, int]] = []
        fut_pairs: list[tuple[np.ndarray, np.ndarray, bool]] = []
        fut_coords: list[tuple[int, int]] = []

        for j in range(1, n + 1):
            imm_pairs.append((node_pos[0], node_pos[j], True))
            imm_coords.append((0, j))
        for i in range(1, n + 1):
            for j in range(1, dim):
                if i == j:
                    continue
                fut_pairs.append((node_pos[i], node_pos[j], False))
                fut_coords.append((i, j))

        need_opt = bool(self.config.get("record_regret", False))
        use_chain = bool(self.config.get("use_arrival_chaining", True))
        cur_vec = np.asarray(context["current"], dtype=np.float64).reshape(2)
        norm_stats = self.model_meta.get("norm_stats", {})
        pt_mean = float(norm_stats.get("cost_mean", [0, 30, 0, 0, 0])[1])
        pt_std = float(norm_stats.get("cost_std", [1, 20, 1, 1, 1])[1])

        def _build_chained_fut_inits(imm_out: dict[str, np.ndarray]) -> list[dict[str, Any] | None] | None:
            if not use_chain or "arrival_mean" not in imm_out:
                return None
            # 将首跳 (0 -> i) 生成的到达艏向、速度、累积损耗与到达时间偏移真正串联到所有出边 (i -> j)
            arr_by_node: dict[int, dict[str, Any]] = {}
            for k_idx in range(n):
                node_id = k_idx + 1
                w_arr = decode_arrival_local_to_world(
                    imm_out["arrival_mean"][k_idx], node_pos[0], node_pos[node_id], cur_vec
                )
                cost_chain_src = imm_out.get("cost_mean_raw", imm_out["cost_mean"])
                dmg_chain_src = imm_out.get("dmg_mean_raw", imm_out["dmg_mean"])
                pred_pt_i = max(2.0, float(cost_chain_src[k_idx, 1]) * pt_std + pt_mean)
                w_arr["damage"] = float(np.clip(cur_dmg + float(dmg_chain_src[k_idx]), 0.0, 0.99))
                w_arr["time_offset"] = pred_pt_i
                arr_by_node[node_id] = w_arr
            return [arr_by_node.get(u) for (u, _) in fut_coords]

        # 先批量评估实时首跳 (0 -> i)，再用生成的到达态串联评估远期成对边 (i -> j)
        imm_ns = int(self.config["cfm_samples_immediate"]) if self.strategy == "coevo_cfm" else None
        imm_pred = self._predict_edges(
            context, imm_pairs, sysid, num_samples_override=imm_ns, is_future_batch=False
        )
        c_risk_imm, imm_feas = self._score_edges(
            imm_pred, cur_dmg, context=context, pairs=imm_pairs, include_risk=True
        )
        if need_opt:
            c_opt_imm, _ = self._score_edges(
                imm_pred, cur_dmg, context=context, pairs=imm_pairs, include_risk=False
            )
        else:
            c_opt_imm = c_risk_imm

        if fut_pairs:
            fut_inits = _build_chained_fut_inits(imm_pred)
            fut_ns = int(self.config["cfm_samples_future"]) if self.strategy == "coevo_cfm" else None
            fut_pred = self._predict_edges(
                context,
                fut_pairs,
                sysid,
                num_samples_override=fut_ns,
                pair_init_states=fut_inits,
                is_future_batch=True,
            )
            c_risk_fut, _ = self._score_edges(
                fut_pred, cur_dmg, context=context, pairs=fut_pairs, include_risk=True, is_future_batch=True
            )
            if need_opt:
                c_opt_fut, _ = self._score_edges(
                    fut_pred, cur_dmg, context=context, pairs=fut_pairs, include_risk=False, is_future_batch=True
                )
            else:
                c_opt_fut = c_risk_fut
            c_risk_vals = np.concatenate([c_risk_imm, c_risk_fut])
            c_opt_vals = np.concatenate([c_opt_imm, c_opt_fut])
            p_coll_vals = np.concatenate([imm_pred["p_coll_ucb"], fut_pred["p_coll_mean"]])
        else:
            c_risk_vals, c_opt_vals, p_coll_vals = c_risk_imm, c_opt_imm, imm_pred["p_coll_ucb"]
        coord_list = imm_coords + fut_coords

        inf = 1e9
        mat_risk = np.full((dim, dim), inf, dtype=np.float64)
        mat_opt = np.full((dim, dim), inf, dtype=np.float64)
        mat_pcoll = np.zeros((dim, dim), dtype=np.float64)
        np.fill_diagonal(mat_risk, 0.0)
        np.fill_diagonal(mat_opt, 0.0)

        for idx, (u, v) in enumerate(coord_list):
            mat_risk[u, v] = float(c_risk_vals[idx])
            mat_opt[u, v] = float(c_opt_vals[idx])
            mat_pcoll[u, v] = float(p_coll_vals[idx])

        # 记录首跳不可行计数与兜底统计
        self._infeasible_candidates += int(np.sum(~imm_feas))
        if not bool(np.any(imm_feas)):
            self._fallback_count += 1
        return mat_risk, mat_opt, mat_pcoll, imm_pred, imm_pairs

    @staticmethod
    def _solve_continuation_from_node(mat_risk: np.ndarray, first_node: int) -> tuple[list[int], float]:
        """计算选定首跳节点 first_node (1..n) 之后，访问其余未访点并返回终点 n+1 的最优续程与代价。"""
        n = int(mat_risk.shape[0]) - 2
        goal = n + 1
        others = [k for k in range(1, n + 1) if k != first_node]
        if not others:
            return [], float(mat_risk[first_node, goal])
        idx_map = [first_node] + others + [goal]
        sub_mat = mat_risk[np.ix_(idx_map, idx_map)]
        sub_tour, sub_cost = solve_open_tsp(sub_mat)
        mapped = [others[int(u) - 1] for u in sub_tour]
        return mapped, float(sub_cost)

    @staticmethod
    def _continuation_cost_of_tour(mat_risk: np.ndarray, first_node: int, cont_nodes: list[int]) -> float:
        """按给定续程节点序列计算 first_node -> cont_nodes -> goal 的精确续程代价。"""
        goal = int(mat_risk.shape[0]) - 1
        if not cont_nodes:
            return float(mat_risk[first_node, goal])
        total = float(mat_risk[first_node, cont_nodes[0]])
        for i in range(len(cont_nodes) - 1):
            total += float(mat_risk[cont_nodes[i], cont_nodes[i + 1]])
        total += float(mat_risk[cont_nodes[-1], goal])
        return total

    @staticmethod
    def _shift_context_obstacles(context: dict[str, Any], dt_shift: float) -> dict[str, Any]:
        """构造近场末态时刻的浅拷贝上下文（将快照障碍严格线性外推 dt_shift 秒并做边界裁剪）。"""
        seam_ctx = dict(context)
        raw_obs = context.get("obstacles", [])
        if not raw_obs or dt_shift <= 0.0:
            return seam_ctx
        map_size = np.asarray(context["map_size"], dtype=np.float64).reshape(2)
        mw, mh = float(map_size[0]), float(map_size[1])
        shifted: list[dict[str, Any]] = []
        for o in raw_obs:
            if isinstance(o, dict):
                ox, oy, orad = float(o["x"]), float(o["y"]), float(o["radius"])
                ovx, ovy = float(o.get("vx", 0.0)), float(o.get("vy", 0.0))
                mov = bool(o.get("movable", abs(ovx) > 1e-6 or abs(ovy) > 1e-6))
            else:
                ox, oy, orad = float(o.x), float(o.y), float(o.radius)
                ovx, ovy = float(getattr(o, "vx", 0.0)), float(getattr(o, "vy", 0.0))
                mov = bool(getattr(o, "movable", abs(ovx) > 1e-6 or abs(ovy) > 1e-6))
            nx = float(np.clip(ox + ovx * dt_shift, orad, mw - orad))
            ny = float(np.clip(oy + ovy * dt_shift, orad, mh - orad))
            shifted.append({"x": nx, "y": ny, "radius": orad, "vx": ovx, "vy": ovy, "movable": mov})
        seam_ctx["obstacles"] = shifted
        return seam_ctx

    def _refine_with_nearfield_stress(
        self,
        context: dict[str, Any],
        remaining: np.ndarray,
        sysid: dict[str, float],
        mat_risk: np.ndarray,
        coarse_tour_local: list[int],
    ) -> tuple[list[int], dict[str, Any]]:
        """DPW-CoEvo v2 近场 5-Sigma 连续净空压力重排与精确非重叠接缝（严格安全分层 + 前后双超时复核 + 独立随机流）。"""
        if self._actor_provider is None:
            return coarse_tour_local, {"used": False, "reason": "no_actor_provider"}
        actor = self._actor_provider()
        if actor is None:
            return coarse_tour_local, {"used": False, "reason": "actor_is_none"}

        # 若已绑定遥测提供器（生产评估路径），缺合法带噪传感器快照（如 env.reset 首决策）或遥测异常时，
        # 严格原样回退粗排并记录 no_sensor_snapshot / telemetry_error，绝不偷偷读取未加噪环境真值障碍
        telem: dict[str, Any] = {}
        if self._telemetry_provider is not None:
            try:
                telem = dict(
                    self._telemetry_provider(
                        float(context.get("elapsed_time", 0.0)),
                        np.asarray(context["map_size"], dtype=np.float64).reshape(2),
                    )
                )
            except Exception:
                return coarse_tour_local, {"used": False, "reason": "telemetry_error"}
            if telem.get("observed_obstacles") is None:
                return coarse_tour_local, {"used": False, "reason": "no_sensor_snapshot"}

        t_nf0 = time.perf_counter()
        n = len(remaining)
        top_k = max(1, min(n, int(self.config.get("nearfield_top_k", 4))))
        coarse_best = int(coarse_tour_local[0])
        # 始终原样保留与 NF=OFF 严格同源的 coarse_tour_local 及其续程，绝不因反向 DP 并列打破差异导致退化偏离
        cont_tours: dict[int, list[int]] = {coarse_best: [int(x) for x in coarse_tour_local[1:]]}
        cont_costs: dict[int, float] = {
            coarse_best: self._continuation_cost_of_tour(mat_risk, coarse_best, cont_tours[coarse_best])
        }

        if n <= 10:
            # 单趟反向 DP 仅为其余候选 j != coarse_best 一次性提供精确续程与代价
            _, _, all_ct, all_cc = solve_open_tsp_all_first_hops(mat_risk, exact_limit=10)
            ranked_others: list[tuple[float, int]] = []
            for j in range(1, n + 1):
                if j == coarse_best:
                    continue
                cont_tours[j] = list(all_ct[j]) if all_ct is not None else []
                cont_costs[j] = float(all_cc[j]) if all_cc is not None else 0.0
                ranked_others.append((float(mat_risk[0, j]) + cont_costs[j], j))
            ranked_others.sort(key=lambda item: (item[0], item[1]))
            shortlist_nodes = [coarse_best] + [j for _, j in ranked_others[: top_k - 1]]
        else:
            # 大规模场景（n > 10）：首跳 + 最短出边下界快筛 Top-C，再对 C-1 个候选做轻量固定首跳精炼
            goal = n + 1
            lb_others: list[tuple[float, int]] = []
            for j in range(1, n + 1):
                if j == coarse_best:
                    continue
                row_j = mat_risk[j, 1 : goal + 1]
                valid_mask = np.ones(len(row_j), dtype=bool)
                valid_mask[j - 1] = False
                min_out = float(np.min(row_j[valid_mask])) if np.any(valid_mask) else 0.0
                lb_others.append((float(mat_risk[0, j]) + min_out, j))
            lb_others.sort(key=lambda item: (item[0], item[1]))
            shortlist_nodes = [coarse_best] + [j for _, j in lb_others[: top_k - 1]]
            for j in shortlist_nodes[1:]:
                ct_j, cc_j = polish_fixed_first_hop(mat_risk, j, coarse_tour_local, max_rounds=2)
                cont_tours[j] = ct_j
                cont_costs[j] = cc_j

        wps = np.asarray(context["waypoints"], dtype=np.float64)
        cand_targets = np.asarray([wps[int(remaining[j - 1])] for j in shortlist_nodes], dtype=np.float32)

        horizon = int(self.config.get("nearfield_horizon", 10))
        timeout_ms = float(self.config.get("nearfield_timeout_ms", 20.0))
        alpha_stress = float(sysid.get("alpha_stress", 1.0))
        sensor_range = float(context.get("sensor_range", 20.0))

        nf = rollout_nearfield_stress(
            actor,
            context,
            cand_targets,
            sysid_state=sysid,
            alpha_stress=alpha_stress,
            horizon_steps=horizon,
            sensor_range=sensor_range,
            observed_obstacles=telem.get("observed_obstacles"),
            recent_damage_events=telem.get("recent_damage_events"),
            last_known_damage=telem.get("last_known_damage"),
            enable_compensation=bool(telem.get("enable_compensation", False)),
            asym_deadzone=float(telem.get("asym_deadzone", 0.08)),
            d_safe=float(self.config.get("nearfield_d_safe", 2.0)),
            tau_clear=float(self.config.get("nearfield_tau_clear", 0.5)),
            beta_clear=float(self.config.get("nearfield_beta_clear", 1.8)),
            beta_dmg=float(self.config.get("nearfield_beta_dmg", 6.0)),
            beta_coll=float(self.config.get("nearfield_beta_coll", 12.0)),
            beta_par=float(self.config.get("nearfield_beta_par", 35.0)),
            beta_wall=float(self.config.get("nearfield_beta_wall", 1.5)),
        )

        # 超时检查 1（接缝前快速止损，避免已超阈值时再消耗远场接缝推理）
        dt_rollout_ms = (time.perf_counter() - t_nf0) * 1000.0
        if timeout_ms > 0.0 and dt_rollout_ms > timeout_ms:
            self._nearfield_calls += 1
            self._nearfield_timeout_fallbacks += 1
            self._nearfield_seconds += dt_rollout_ms / 1000.0
            self._nearfield_ms_list.append(dt_rollout_ms)
            return coarse_tour_local, {
                "used": False,
                "timeout": True,
                "timeout_stage": "pre_seam",
                "nearfield_ms": dt_rollout_ms,
                "alpha_stress": alpha_stress,
                "num_local_obstacles": int(nf.get("num_local_obstacles", 0)),
                "hold_substeps": int(nf.get("hold_substeps", 0)),
            }

        C, K = nf["collided"].shape
        c_eff_near = (
            0.55 * (nf["path_len_m"].astype(np.float64) / 60.0)
            + 0.45 * (nf["elapsed_s"].astype(np.float64) / 25.0)
        )
        stress_cost = nf["stress_cost"].astype(np.float64)
        fail_mask = nf["collided"] | nf["paralyzed"]
        reach_mask = nf["reached"] & (~fail_mask)
        alive_mask = nf["alive_unreached"]
        inf_pen = float(self.config.get("infeasible_penalty", 25.0))

        # 每个存在 alive_unreached 分支的候选，取最小净空（最保守）存活末态作为远场 [t_end->g] 代表态，
        # 使用独立随机流 _seam_rng_gen，绝不污染粗排 _rng_gen
        seam_pairs: list[tuple[np.ndarray, np.ndarray, bool]] = []
        seam_inits: list[dict[str, Any]] = []
        seam_cands: list[int] = []
        alive_branch_count = int(np.sum(alive_mask))
        for ci in range(C):
            alive_ks = np.flatnonzero(alive_mask[ci])
            if len(alive_ks) == 0:
                continue
            k_rep = int(alive_ks[int(np.argmin(nf["min_signed_clear"][ci, alive_ks]))])
            tgt_xy = cand_targets[ci].astype(np.float64)
            seam_pairs.append((nf["end_pos"][ci, k_rep].astype(np.float64), tgt_xy, True))
            seam_inits.append({
                "heading": float(nf["end_heading"][ci, k_rep]),
                "velocity": np.array(
                    [float(nf["end_vel"][ci, k_rep, 0]), float(nf["end_vel"][ci, k_rep, 1]), float(nf["end_yaw_r"][ci, k_rep])],
                    dtype=np.float64,
                ),
                "velocity_r": np.array(
                    [float(nf["end_vel_r"][ci, k_rep, 0]), float(nf["end_vel_r"][ci, k_rep, 1]), float(nf["end_yaw_r"][ci, k_rep])],
                    dtype=np.float64,
                ),
                "left_thrust": float(nf["end_thrust"][ci, k_rep, 0]),
                "right_thrust": float(nf["end_thrust"][ci, k_rep, 1]),
                "damage": float(nf["end_damage"][ci, k_rep]),
                "time_offset": 0.0,  # 障碍已在 seam_ctx 中精确推进 dt_seam，避免二次外推
            })
            seam_cands.append(ci)

        seam_cost_by_cand: dict[int, float] = {}
        if seam_pairs:
            # 精确对齐 hold_substeps + horizon*10 的实际物理推演时长
            dt_seam = float(np.mean(nf["elapsed_s"][alive_mask]))
            seam_ctx = self._shift_context_obstacles(context, dt_seam)
            cur_dmg = float(context.get("damage", 0.0))
            seam_ns = int(self.config.get("nearfield_seam_samples", 4)) if self.strategy == "coevo_cfm" else None
            seam_pred = self._predict_edges(
                seam_ctx,
                seam_pairs,
                sysid,
                num_samples_override=seam_ns,
                pair_init_states=seam_inits,
                generator_override=self._seam_rng_gen,
            )
            seam_edge_costs, _ = self._score_edges(
                seam_pred, cur_dmg, context=seam_ctx, pairs=seam_pairs, include_risk=True
            )
            for idx_s, ci in enumerate(seam_cands):
                seam_cost_by_cand[ci] = float(seam_edge_costs[idx_s])

        # 超时检查 2（提交重排前复核整段近场+接缝墙钟总耗时；实际已消耗时间仍 100% 计入 nearfield_seconds/planning_seconds）
        dt_total_ms = (time.perf_counter() - t_nf0) * 1000.0
        if timeout_ms > 0.0 and dt_total_ms > timeout_ms:
            self._nearfield_calls += 1
            self._nearfield_timeout_fallbacks += 1
            self._nearfield_seconds += dt_total_ms / 1000.0
            self._nearfield_ms_list.append(dt_total_ms)
            return coarse_tour_local, {
                "used": False,
                "timeout": True,
                "timeout_stage": "post_seam",
                "nearfield_ms": dt_total_ms,
                "alpha_stress": alpha_stress,
                "num_local_obstacles": int(nf.get("num_local_obstacles", 0)),
                "hold_substeps": int(nf.get("hold_substeps", 0)),
            }

        branch_total = np.zeros((C, K), dtype=np.float64)
        for ci, j in enumerate(shortlist_nodes):
            cc_j = float(cont_costs[j])
            sc_j = seam_cost_by_cand.get(ci, 0.0)
            # 非截断底线：近场提前撞障绝不能通过免除剩余航段代价获得“截断折扣”
            fail_leg_floor = max(float(mat_risk[0, j]), sc_j)
            for k in range(K):
                if bool(fail_mask[ci, k]):
                    # 结局 1（近场撞障/瘫痪）：近场失败惩罚 + 非截断航段底线 + 续程基线
                    branch_total[ci, k] = c_eff_near[ci, k] + stress_cost[ci, k] + fail_leg_floor + inf_pen + cc_j
                elif bool(reach_mask[ci, k]):
                    # 结局 2（近场安全到达）：首跳已完成，直接衔接续程 Open-TSP，零远场重复计费
                    branch_total[ci, k] = c_eff_near[ci, k] + stress_cost[ci, k] + cc_j
                else:
                    # 结局 3（近场安全存活未到达）：近场成本 + 远场 [t_end->g] 接缝成本 + 续程 Open-TSP
                    branch_total[ci, k] = c_eff_near[ci, k] + stress_cost[ci, k] + sc_j + cc_j

        w_sig = np.asarray(SIGMA_WEIGHTS, dtype=np.float64)
        alpha_r = float(np.clip(self.config.get("nearfield_risk_alpha", 0.4), 0.0, 1.0))
        cand_scores = (1.0 - alpha_r) * (branch_total @ w_sig) + alpha_r * np.max(branch_total, axis=1)

        # 严格字典序安全分层优先级：
        #   Tier 0: 全部 5 个 Sigma 点近场无碰撞且无瘫痪 (fail_frac == 0)
        #   Tier 1: 标称点安全 (not fail_mask[ci, 0])，仅少数扰动应力点碰撞 (0 < fail_frac < 1)
        #   Tier 2: 标称点碰撞或全 5 点碰撞（组内按瘫痪率 -> 碰撞率 -> 综合得分排序）
        # 严格杜绝全碰撞候选借接缝截断或高远场估计排到全安全候选之前！
        rank_keys: list[tuple[int, float, float, float, int]] = []
        for ci in range(C):
            fail_frac = float(np.dot(w_sig, fail_mask[ci].astype(np.float64)))
            par_frac = float(np.dot(w_sig, nf["paralyzed"][ci].astype(np.float64)))
            nom_fail = bool(fail_mask[ci, 0])
            if fail_frac <= 1e-12:
                tier = 0
            elif (not nom_fail) and fail_frac < 1.0 - 1e-9:
                tier = 1
            else:
                tier = 2
            rank_keys.append((tier, par_frac, fail_frac, float(cand_scores[ci]), ci))
        best_ci = min(rank_keys)[4]
        best_j = int(shortlist_nodes[best_ci])
        best_tour_local = [best_j] + list(cont_tours[best_j])
        flipped = best_j != coarse_best

        dt_nf = float(time.perf_counter() - t_nf0)
        self._nearfield_calls += 1
        self._nearfield_seconds += dt_nf
        self._nearfield_rerank_flips += int(flipped)
        self._nearfield_ms_list.append(dt_nf * 1000.0)
        return best_tour_local, {
            "used": True,
            "timeout": False,
            "flipped": bool(flipped),
            "nearfield_ms": dt_nf * 1000.0,
            "alpha_stress": alpha_stress,
            "chosen_tier": int(rank_keys[best_ci][0]),
            "chosen_min_clear": float(np.min(nf["min_signed_clear"][best_ci])),
            "chosen_coll_frac": float(np.mean(fail_mask[best_ci])),
            "alive_seam_edges": int(alive_branch_count),
            "seam_eval_batch": int(len(seam_pairs)),
            "num_local_obstacles": int(nf.get("num_local_obstacles", 0)),
            "hold_substeps": int(nf.get("hold_substeps", 0)),
        }

    def _sync_cuda_if_timing(self) -> None:
        if bool(self.config.get("gpu_sync_timing", False)) and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _consume_future_rng_align(self, n_remaining: int) -> float:
        """Greedy-Cap 多目标决策后按原 CapRoute 未来边形状消费并丢弃随机数，对齐后续选点随机流。"""
        if (
            self.planner_mode != "greedy_cap"
            or self.strategy != "coevo_cfm"
            or not bool(self.config.get("greedy_rng_align", True))
            or int(n_remaining) < 2
        ):
            return 0.0
        fut_ns = int(self.config["cfm_samples_future"])
        n_fut_edges = int(n_remaining) * int(n_remaining)
        self._sync_cuda_if_timing()
        t_rng0 = time.perf_counter()
        _discard = torch.randn(
            (n_fut_edges * fut_ns, JOINT_U_DIM),
            device=self.device,
            dtype=torch.float32,
            generator=self._rng_gen,
        )
        del _discard
        self._sync_cuda_if_timing()
        return float(time.perf_counter() - t_rng0)

    def _build_candidate_diagnostics(
        self,
        remaining: np.ndarray,
        c_risk_imm: np.ndarray,
        imm_pred: dict[str, np.ndarray],
        cur_dmg: float,
    ) -> tuple[list[dict[str, Any]], bool]:
        """只读构造多目标即时候选诊断明细（与 _score_edges 原向量化门控语义逐元素一致，不消耗 RNG）。"""
        p_coll_gate = np.clip(imm_pred.get("p_coll_ucb_raw", imm_pred["p_coll_ucb"]), 1e-4, 0.999)
        dmg_gate = np.clip(imm_pred.get("dmg_ucb_raw", imm_pred["dmg_ucb"]), 0.0, 1.5)
        coll_thr = float(self.config["coll_threshold"])
        dmg_lim = 1.0 - float(self.config["damage_margin"])
        # 与 _score_edges 严格复用同一向量化 dtype 语义，避免 float32 0.9 边界在转 Python float 后分叉
        coll_ok = p_coll_gate <= coll_thr
        dmg_ok = (cur_dmg + dmg_gate) < dmg_lim
        feas_arr = coll_ok & dmg_ok
        cand_rows: list[dict[str, Any]] = []
        for i in range(len(remaining)):
            coll_ex = bool(not bool(coll_ok[i]))
            dmg_ex = bool(not bool(dmg_ok[i]))
            feas = bool(feas_arr[i])
            pc_u = float(p_coll_gate[i])
            dg_u = float(dmg_gate[i])
            cum_d = float(cur_dmg + dmg_gate[i])
            if feas:
                reason = "none"
            elif coll_ex and dmg_ex:
                reason = "both"
            elif coll_ex:
                reason = "coll_only"
            else:
                reason = "dmg_only"
            cand_rows.append(
                {
                    "waypoint_id": int(remaining[i]),
                    "imm_score": float(c_risk_imm[i]),
                    "p_coll_ucb": pc_u,
                    "dmg_ucb": dg_u,
                    "cum_dmg_ucb": cum_d,
                    "coll_exceeded": coll_ex,
                    "dmg_exceeded": dmg_ex,
                    "feasible": feas,
                    "violation_reason": reason,
                }
            )
        return cand_rows, bool(not bool(np.any(feas_arr)))

    def __call__(self, context: dict[str, Any]) -> int:
        self._maybe_detect_new_episode(context)
        self._update_online_calibration(context)

        # 在新选点前原子激活已暂存的在线残差版本（当前航段绝不中途改版，下一次选点立即生效）
        if self._staged_online_residual is not None:
            st = self._staged_online_residual
            self._staged_online_residual = None
            self._online_residual_head = st["head"]
            self._online_residual_version = int(st["version_id"])
            self._online_residual_sha256 = str(st["version_sha256"])
            self._online_residual_path = str(st["path"])
            self._pending_version_applied_events.append(
                {
                    "version_id": int(self._online_residual_version),
                    "version_sha256": self._online_residual_sha256,
                    "elapsed_time": float(context.get("elapsed_time", 0.0)),
                    "step_count": int(context.get("step_count", 0)),
                    "decision_index": int(self._decision_count),
                }
            )

        visited = np.asarray(context["visited"], dtype=np.int8)
        remaining = np.flatnonzero(visited == 0)
        if len(remaining) == 0:
            return -1

        # 开环消融模式：复用首轮顺序
        if self.config.get("replan_mode") == "open_loop" and self._open_loop_plan is not None:
            for wp_idx in self._open_loop_plan:
                if wp_idx >= 0 and not visited[wp_idx]:
                    return int(wp_idx)

        et_now = float(context.get("elapsed_time", 0.0))
        pending = self._pending_replan
        self._pending_replan = None

        # 若刚由 should_replan 通过滞回验证触发中途重规划，直接消费已验证的目标与预测快照，严禁二次随机采样漂移
        cand_diag_rows: list[dict[str, Any]] | None = None
        all_cand_infeasible: bool | None = None
        is_multi_target = bool(len(remaining) >= 2)
        rng_align_dt = 0.0
        if (
            pending is not None
            and abs(float(pending["elapsed_time"]) - et_now) < 1e-6
            and int(pending["chosen"]) in remaining
        ):
            chosen = int(pending["chosen"])
            chosen_local = int(pending["chosen_local"])
            tour_wp = list(pending["tour_wp"])
            imm_pred = pending["imm_pred"]
            sysid = copy.deepcopy(pending["sysid"])
            elapsed = float(pending["replan_seconds"])
            total_wall_elapsed = elapsed
            regret_info = None
            nf_info = None
        else:
            self._sync_cuda_if_timing()
            t0 = time.perf_counter()
            sysid = self._current_sysid()
            nf_info: dict[str, Any] | None = None
            if len(remaining) == 1:
                chosen = int(remaining[0])
                imm_pred = self._predict_edges(
                    context,
                    [(np.asarray(context["position"], dtype=np.float64), np.asarray(context["waypoints"][chosen], dtype=np.float64), True)],
                    sysid,
                )
                chosen_local = 0
                tour_wp = [chosen]
                regret_info = None
                self._sync_cuda_if_timing()
                elapsed = float(time.perf_counter() - t0)
                total_wall_elapsed = elapsed
            elif self.planner_mode == "greedy_cap":
                self._multi_target_decision_count += 1
                self._multi_target_candidate_count += int(len(remaining))
                pos_now = np.asarray(context["position"], dtype=np.float64).reshape(2)
                wps_arr = np.asarray(context["waypoints"], dtype=np.float64)
                cur_dmg_now = float(context.get("damage", 0.0))
                imm_pairs = [(pos_now, wps_arr[int(idx)], True) for idx in remaining]
                imm_ns = int(self.config["cfm_samples_immediate"]) if self.strategy == "coevo_cfm" else None
                imm_pred = self._predict_edges(
                    context, imm_pairs, sysid, num_samples_override=imm_ns, is_future_batch=False
                )
                c_risk_imm, imm_feas = self._score_edges(
                    imm_pred, cur_dmg_now, context=context, pairs=imm_pairs, include_risk=True, is_future_batch=False
                )
                self._infeasible_candidates += int(np.sum(~imm_feas))
                if not bool(np.any(imm_feas)):
                    self._fallback_count += 1
                # 同分按原始航点编号升序打破平局
                chosen_local = int(
                    min(range(len(remaining)), key=lambda i: (float(c_risk_imm[i]), int(remaining[i])))
                )
                chosen = int(remaining[chosen_local])
                tour_wp = [chosen]
                regret_info = None
                if bool(self.config.get("record_candidate_diagnostics", False)):
                    cand_diag_rows, all_cand_infeasible = self._build_candidate_diagnostics(
                        remaining, c_risk_imm, imm_pred, cur_dmg_now
                    )
                self._sync_cuda_if_timing()
                elapsed = float(time.perf_counter() - t0)
                rng_align_dt = self._consume_future_rng_align(len(remaining))
                total_wall_elapsed = float(time.perf_counter() - t0)
            else:
                self._multi_target_decision_count += 1
                self._multi_target_candidate_count += int(len(remaining))
                mat_risk, mat_opt, mat_pcoll, imm_pred, _ = self._build_matrices(context, remaining, sysid)
                if self.config.get("record_regret", False):
                    regret_info = compute_planning_regret(mat_risk, mat_opt, mat_pcoll)
                    tour_local = regret_info["tour_risk"]
                else:
                    # ON/OFF 两臂共享完全一致的粗排求解器与并列打破顺序，确保回退与不翻盘严格配对一致
                    tour_local, _ = solve_open_tsp(mat_risk)
                    regret_info = None
                if bool(self.config.get("enable_nearfield_stress", False)):
                    tour_local, nf_info = self._refine_with_nearfield_stress(
                        context, remaining, sysid, mat_risk, tour_local
                    )
                chosen_local = int(tour_local[0]) - 1
                chosen = int(remaining[chosen_local])
                tour_wp = [int(remaining[int(node) - 1]) for node in tour_local]
                if bool(self.config.get("record_candidate_diagnostics", False)):
                    c_risk_imm_ro = mat_risk[0, 1 : len(remaining) + 1]
                    cand_diag_rows, all_cand_infeasible = self._build_candidate_diagnostics(
                        remaining, c_risk_imm_ro, imm_pred, float(context.get("damage", 0.0))
                    )
                self._sync_cuda_if_timing()
                elapsed = float(time.perf_counter() - t0)
                total_wall_elapsed = elapsed

        self._decision_count += 1
        self._planning_seconds += elapsed
        self._rng_align_seconds += rng_align_dt
        self._total_decision_wall_seconds += total_wall_elapsed
        self._decision_ms_list.append(elapsed * 1000.0)
        if rng_align_dt > 0.0:
            self._rng_align_ms_list.append(rng_align_dt * 1000.0)
        self._last_decision_time = et_now
        self._last_sysid_at_plan = copy.deepcopy(sysid)

        if self.config.get("replan_mode") == "open_loop" and self._open_loop_plan is None:
            self._open_loop_plan = list(tour_wp)

        # 保存本段预测快照，供到达后在线校准、中途防抖检测与实验 2/3 漏报/版本追溯使用
        norm_stats = self.model_meta.get("norm_stats", {})
        pt_mean = float(norm_stats.get("cost_mean", [0, 30, 0, 0, 0])[1])
        pt_std = float(norm_stats.get("cost_std", [1, 20, 1, 1, 1])[1])
        cur_dmg_dec = float(context.get("damage", 0.0))
        chosen_p_coll_mean = float(imm_pred["p_coll_mean"][chosen_local])
        chosen_p_coll_ucb = float(imm_pred["p_coll_ucb"][chosen_local])
        chosen_dmg_ucb = float(imm_pred["dmg_ucb"][chosen_local])
        chosen_feasible = bool(
            (chosen_p_coll_ucb <= float(self.config["coll_threshold"]))
            and (cur_dmg_dec + chosen_dmg_ucb < 1.0 - float(self.config["damage_margin"]))
        )
        self._active_leg_pred = {
            "target_index": chosen,
            "p_coll_mean": chosen_p_coll_mean,
            "p_coll_ucb": chosen_p_coll_ucb,
            "dmg_ucb": chosen_dmg_ucb,
            "cur_damage": cur_dmg_dec,
            "feasible": chosen_feasible,
            "pred_pt_raw": max(2.0, float(imm_pred["cost_mean"][chosen_local, 1]) * pt_std + pt_mean),
            "epistemic": float(imm_pred["epistemic_score"][chosen_local]),
            "predictor_version": int(self._online_residual_version),
            "predictor_sha256": self._online_residual_sha256,
        }
        # 导出当前激活航段的梦境轨迹与下一跳方向，供训练期势能型奖励引导使用（零额外前向开销）
        p0_now = np.asarray(context["position"], dtype=np.float64).reshape(2)
        wps_all = np.asarray(context["waypoints"], dtype=np.float64)
        goal_now = np.asarray(context["goal"], dtype=np.float64).reshape(2)
        pt_chosen = wps_all[chosen]
        next_pt = wps_all[tour_wp[1]] if len(tour_wp) >= 2 else goal_now
        d_next = next_pt - pt_chosen
        dn_norm = float(np.hypot(d_next[0], d_next[1]))
        next_dir = (d_next / dn_norm) if dn_norm > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
        dream_traj_w = None
        if "traj_samples" in imm_pred and imm_pred["traj_samples"].size > 0:
            # 取均值梦境轨迹解码到世界坐标 (16, 2)
            mean_loc = np.mean(imm_pred["traj_samples"][chosen_local], axis=0)
            dream_traj_w = decode_local_trajectory_to_world(mean_loc, p0_now, pt_chosen)
        self._active_dream_guidance = {
            "target_index": chosen,
            "dream_traj_world": dream_traj_w,
            "next_leg_dir": next_dir,
            "p_coll_ucb": float(imm_pred["p_coll_ucb"][chosen_local]),
            "epistemic": float(imm_pred["epistemic_score"][chosen_local]),
        }
        metrics = context.get("metrics", {})
        self._last_metrics_snap = {
            "elapsed_time": float(metrics.get("elapsed_time", 0.0)),
            "path_length": float(metrics.get("path_length", 0.0)),
        }
        self._last_coll_steps = int(context.get("collision_steps", 0))
        self._last_damage = float(context.get("damage", 0.0))

        trace_item: dict[str, Any] = {
            "elapsed_time": float(context.get("elapsed_time", 0.0)),
            "chosen": chosen,
            "remaining": [int(x) for x in remaining],
            "planned_tour": tour_wp,
            "p_coll_mean": chosen_p_coll_mean,
            "p_coll_ucb": chosen_p_coll_ucb,
            "dmg_ucb": chosen_dmg_ucb,
            "feasible": chosen_feasible,
            "predictor_version": int(self._online_residual_version),
            "predictor_sha256": self._online_residual_sha256,
            "online_risk_bias": float(self._online_risk_bias),
            "online_cost_scale": float(self._online_cost_scale),
            "planning_seconds": elapsed,
        }
        if bool(self.config.get("record_candidate_diagnostics", False)) or self.planner_mode == "greedy_cap":
            trace_item["planner_mode"] = self.planner_mode
            trace_item["is_multi_target"] = is_multi_target
            trace_item["rng_align_seconds"] = rng_align_dt
            trace_item["total_decision_wall_seconds"] = total_wall_elapsed
        if cand_diag_rows is not None:
            trace_item["feasible"] = bool(cand_diag_rows[chosen_local]["feasible"])
            trace_item["cur_damage"] = cur_dmg_dec
            trace_item["candidates"] = cand_diag_rows
            trace_item["all_candidates_infeasible"] = bool(all_cand_infeasible)
        if nf_info is not None:
            trace_item["nearfield"] = nf_info
        if regret_info is not None:
            # 将节点编号映射回原始途径点索引，供协同进化瓶颈采集使用
            mapped_bn = []
            for bn in regret_info["bottlenecks"]:
                u_i, v_i = int(bn["from"]), int(bn["to"])
                mapped_bn.append({
                    "from_wp": -2 if u_i == 0 else int(remaining[u_i - 1]),
                    "to_wp": -1 if v_i > len(remaining) else int(remaining[v_i - 1]),
                    "p_coll": float(bn["p_coll"]),
                    "regret": float(bn["regret"]),
                })
            opt_tour_wp = [int(remaining[int(node) - 1]) for node in regret_info["tour_opt"]]
            trace_item["regret"] = float(regret_info["regret"])
            trace_item["opt_tour"] = opt_tour_wp
            trace_item["opt_first_hop"] = int(opt_tour_wp[0]) if opt_tour_wp else chosen
            trace_item["bottlenecks"] = mapped_bn
        self.trace.append(trace_item)
        return chosen

    def should_replan(self, context: dict[str, Any]) -> bool:
        """事件触发防抖中途重规划：仅在冷却满足且当前航段出现风险突增或动力学失配突跃时触发。"""
        if not self.config.get("enable_midleg_replan", False):
            return False
        if self.config.get("replan_mode") == "open_loop":
            return False
        if self._midleg_triggers >= int(self.config["max_midleg_replans"]):
            return False

        et = float(context.get("elapsed_time", 0.0))
        if et - self._last_decision_time < float(self.config["replan_cooldown"]):
            return False

        cur_idx = int(context.get("target_index", -1))
        visited = np.asarray(context["visited"], dtype=np.int8)
        remaining = np.flatnonzero(visited == 0)
        if cur_idx < 0 or cur_idx not in remaining or len(remaining) < 2:
            return False

        pos = np.asarray(context["position"], dtype=np.float64).reshape(2)
        cur_target = np.asarray(context["waypoints"][cur_idx], dtype=np.float64).reshape(2)
        dist_cur = float(np.linalg.norm(cur_target - pos))
        if dist_cur < float(self.config["min_dist_to_replan"]):
            return False

        # 每 4 个控制步（2s）检查一次轻量首跳风险，避免每 0.5s 频繁跑推理
        if int(context.get("step_count", 0)) % 4 != 0:
            return False

        t0 = time.perf_counter()
        self._monitor_checks += 1
        sysid = self._current_sysid()
        sysid_jump = (
            abs(sysid.get("eta_left", 1.0) - self._last_sysid_at_plan.get("eta_left", 1.0))
            + abs(sysid.get("eta_right", 1.0) - self._last_sysid_at_plan.get("eta_right", 1.0))
            + 0.5 * abs(sysid.get("damping_scale", 1.0) - self._last_sysid_at_plan.get("damping_scale", 1.0))
        )

        # 仅评估当前活动航段的风险是否突增（极快，单条边 ~1 ms），耗时独立计入 monitor_seconds
        pred_cur = self._predict_edges(context, [(pos, cur_target, True)], sysid, num_samples_override=4)
        cur_dmg = float(context.get("damage", 0.0))
        cur_p_coll = float(pred_cur["p_coll_ucb"][0])
        cur_dmg_u = float(pred_cur["dmg_ucb"][0])
        risk_surge = (cur_p_coll > float(self.config["abort_coll_threshold"])) or (
            cur_dmg + cur_dmg_u >= 1.0 - float(self.config["damage_margin"])
        )
        anomaly = risk_surge or (sysid_jump > float(self.config["sysid_jump_threshold"]))

        if not anomaly:
            self._monitor_seconds += float(time.perf_counter() - t0)
            return False

        # 滞回验证：确认存在明显更优且更安全的替代目标才真正触发切换，并缓存结果供紧随其后的 __call__ 直接消费
        t_plan0 = time.perf_counter()
        mat_risk, _, _, imm_pred, _ = self._build_matrices(context, remaining, sysid)
        tour_local, best_val = solve_open_tsp(mat_risk)
        new_local = int(tour_local[0]) - 1
        new_idx = int(remaining[new_local])
        replan_dt = float(time.perf_counter() - t_plan0)
        if new_idx == cur_idx:
            self._monitor_seconds += float(time.perf_counter() - t0)
            self._last_decision_time = et
            self._last_sysid_at_plan = copy.deepcopy(sysid)
            return False

        cur_local = int(np.flatnonzero(remaining == cur_idx)[0]) + 1
        mat_forced = mat_risk.copy()
        for j in range(1, len(remaining) + 1):
            if j != cur_local:
                mat_forced[0, j] = 1e8
        _, stay_val = solve_open_tsp(mat_forced)
        if risk_surge or (stay_val - best_val > float(self.config["hysteresis_margin"])):
            self._monitor_seconds += float(t_plan0 - t0)
            self._midleg_triggers += 1
            tour_wp = [int(remaining[int(node) - 1]) for node in tour_local]
            self._pending_replan = {
                "elapsed_time": et,
                "chosen": new_idx,
                "chosen_local": new_local,
                "tour_wp": tour_wp,
                "imm_pred": imm_pred,
                "sysid": copy.deepcopy(sysid),
                "replan_seconds": replan_dt,
            }
            return True

        self._monitor_seconds += float(time.perf_counter() - t0)
        self._last_decision_time = et
        self._last_sysid_at_plan = copy.deepcopy(sysid)
        return False

    def get_active_dream_guidance(self) -> dict[str, Any] | None:
        """返回当前航段的宏观梦境参考轨迹与下一跳方向（仅训练期势能引导读取）。"""
        return self._active_dream_guidance

    def finish(self, context: dict[str, Any]) -> None:
        self._update_online_calibration(context)

    def summary(self) -> dict[str, Any]:
        dec_ms = np.asarray(self._decision_ms_list, dtype=np.float64)
        nf_ms = np.asarray(self._nearfield_ms_list, dtype=np.float64)
        return {
            "strategy": self.strategy,
            "planner_mode": self.planner_mode,
            "decision_count": int(self._decision_count),
            "multi_target_decision_count": int(self._multi_target_decision_count),
            "multi_target_candidate_count": int(self._multi_target_candidate_count),
            "planning_seconds": float(self._planning_seconds),
            "rng_align_seconds": float(self._rng_align_seconds),
            "total_decision_wall_seconds": float(self._total_decision_wall_seconds),
            "decision_p50_ms": float(np.percentile(dec_ms, 50)) if len(dec_ms) else 0.0,
            "decision_p95_ms": float(np.percentile(dec_ms, 95)) if len(dec_ms) else 0.0,
            "nearfield_calls": int(self._nearfield_calls),
            "nearfield_seconds": float(self._nearfield_seconds),
            "nearfield_p50_ms": float(np.percentile(nf_ms, 50)) if len(nf_ms) else 0.0,
            "nearfield_p95_ms": float(np.percentile(nf_ms, 95)) if len(nf_ms) else 0.0,
            "nearfield_timeout_fallbacks": int(self._nearfield_timeout_fallbacks),
            "nearfield_rerank_flips": int(self._nearfield_rerank_flips),
            "static_astar_seconds": float(self._static_astar_seconds),
            "static_astar_fallbacks": int(self._static_astar_fallbacks),
            "monitor_checks": int(self._monitor_checks),
            "monitor_seconds": float(self._monitor_seconds),
            "total_high_level_seconds": float(self._planning_seconds + self._monitor_seconds),
            "infeasible_candidates": int(self._infeasible_candidates),
            "fallback_count": int(self._fallback_count),
            "midleg_triggers": int(self._midleg_triggers),
            "online_risk_bias": float(self._online_risk_bias),
            "online_cost_scale": float(self._online_cost_scale),
            "online_calib_updates": int(self._online_calib_updates),
            "online_residual_version": int(self._online_residual_version),
            "online_residual_sha256": self._online_residual_sha256,
        }
