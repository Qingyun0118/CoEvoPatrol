"""CoEvoPatrol 路线 B（无 AE 联合流匹配 OT-CFM）公平控制变量评估与部署期双尺度状态持久化入口。"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from Decision.coevo.safety_shield import CausalPredictiveSafetyShield
from Decision.coevo.selector import clear_model_cache
from Decision.coevo.sysid import CausalNearfieldTelemetry, CoEvoOnlineAgent
from experiments.coevo_benchmark.eval_harness import (
    ALL_TEST_SUITES,
    DEFAULT_COEVO_OUT_ROOT,
    DEFAULT_PRETRAIN_CKPT,
    _sha256_file,
    evaluate_method_on_suites,
    print_comparison_markdown,
)
from runtime import load_checkpoint, project_path, resolve_device, write_json


def make_coevo_decision_config(
    strategy: str,
    model_path: str | Path,
    *,
    device: str = "cuda",
    replan_mode: str = "closed_loop",
    enable_midleg_replan: bool = False,
    enable_online_calibration: bool = True,
    keep_online_state: bool = False,
    use_arrival_chaining: bool = True,
    cvar_alpha: float = 0.25,
    geom_soft_weight: float = 0.75,
    risk_weight: float = 3.5,
    damage_weight: float = 4.0,
    kappa: float = 0.75,
    coll_threshold: float = 0.25,
    enable_nearfield_stress: bool = False,
    nearfield_top_k: int = 4,
    nearfield_horizon: int = 10,
    nearfield_timeout_ms: float = 20.0,
    nearfield_beta_clear: float = 1.8,
    nearfield_risk_alpha: float = 0.4,
    seed: int = 0,
) -> dict[str, Any]:
    return {
        "strategy": str(strategy),
        "version": 1,
        "model_path": str(project_path(model_path).resolve()),
        "device": str(device),
        "replan_mode": str(replan_mode),
        "enable_midleg_replan": bool(enable_midleg_replan),
        "enable_online_calibration": bool(enable_online_calibration),
        "keep_online_state": bool(keep_online_state),
        "use_arrival_chaining": bool(use_arrival_chaining),
        "cvar_alpha": float(cvar_alpha),
        "geom_soft_weight": float(geom_soft_weight),
        "risk_weight": float(risk_weight),
        "damage_weight": float(damage_weight),
        "kappa": float(kappa),
        "coll_threshold": float(coll_threshold),
        "enable_nearfield_stress": bool(enable_nearfield_stress),
        "nearfield_top_k": int(nearfield_top_k),
        "nearfield_horizon": int(nearfield_horizon),
        "nearfield_timeout_ms": float(nearfield_timeout_ms),
        "nearfield_beta_clear": float(nearfield_beta_clear),
        "nearfield_risk_alpha": float(nearfield_risk_alpha),
        "seed": int(seed),
    }


def bind_sysid_to_selector(online_agent: CoEvoOnlineAgent, env: Any) -> None:
    """将在线物理辨识上下文实时注入高层梦境决策器；若为持续部署代理，同时持久化跨航次宏观梦境校准状态。"""
    sel = getattr(env, "target_selector", None)
    if sel is None:
        return
    if hasattr(sel, "set_sysid_provider"):
        sel.set_sysid_provider(online_agent.get_sysid_state)
    if isinstance(online_agent, DeploymentDreamContinualAgent):
        online_agent.attach_selector(sel)


class ReadOnlyTelemetryAgent:
    """零副作用只读观测遥测包装器（零 SysID 模式启用近场压力推演时使用，不改写动作、不消耗环境 RNG）。"""

    def __init__(self, base_agent: Any):
        self.base_agent = base_agent
        self.telemetry = CausalNearfieldTelemetry()

    def prepare_episode(self, keep_state: bool = False) -> None:
        self.telemetry.reset()

    def on_episode_start(self, observation: dict[str, Any], keep_state: bool = False) -> None:
        self.telemetry.record_observation(observation, elapsed_time=0.0)

    def act(self, state: np.ndarray, deterministic: bool = True, obs: dict[str, Any] | None = None) -> np.ndarray:
        return self.base_agent.act(state, deterministic=deterministic)

    def on_step_end(
        self,
        prev_obs: dict[str, Any],
        action: np.ndarray,
        next_obs: dict[str, Any],
        info: dict[str, Any],
    ) -> None:
        self.telemetry.record_step_end(next_obs, info)

    def get_nearfield_telemetry(
        self,
        t_dec: float,
        map_size: np.ndarray | tuple[float, float],
    ) -> dict[str, Any]:
        snap = self.telemetry.get_nearfield_snapshot(t_dec, map_size)
        snap["enable_compensation"] = False
        return snap

    def summary(self) -> dict[str, Any]:
        return {"readonly_telemetry": True, "enable_compensation": False}


class ShieldedControlAgent:
    """因果局部感知预测安全护盾包装器：兼容零 SysID 裸 TD3 与 +SysID/持续部署代理，零全局地图权限。"""

    def __init__(
        self,
        inner_agent: Any,
        base_agent: Any,
        encoder: Any,
        *,
        mode: str = "rollout",
        horizon_steps: int = 4,
        escape_hold_steps: int = 2,
        trigger_clear_m: float = 7.5,
        trigger_proj_s: float = 2.0,
        d_safe: float = 1.2,
        radius_inflate: float = 1.25,
        timeout_ms: float = 8.0,
    ) -> None:
        self.inner_agent = inner_agent
        self.base_agent = base_agent
        self.encoder = encoder
        ms = getattr(encoder, "map_size", (200.0, 200.0))
        sr = float(getattr(encoder, "sensor_range", 20.0))
        self.shield = CausalPredictiveSafetyShield(
            mode=mode,
            map_size=(float(ms[0]), float(ms[1])),
            sensor_range=sr,
            horizon_steps=horizon_steps,
            escape_hold_steps=escape_hold_steps,
            trigger_clear_m=trigger_clear_m,
            trigger_proj_s=trigger_proj_s,
            d_safe=d_safe,
            radius_inflate=radius_inflate,
            timeout_ms=timeout_ms,
        )
        self._cur_damage = 0.0

    def prepare_episode(self, keep_state: bool = False) -> None:
        if hasattr(self.inner_agent, "prepare_episode"):
            self.inner_agent.prepare_episode(keep_state=keep_state)
        self.shield.reset_episode()
        self._cur_damage = 0.0

    def on_episode_start(self, observation: dict[str, Any], keep_state: bool = False) -> None:
        if hasattr(self.inner_agent, "on_episode_start"):
            self.inner_agent.on_episode_start(observation, keep_state=keep_state)

    def act(self, state: np.ndarray, deterministic: bool = True, obs: dict[str, Any] | None = None) -> np.ndarray:
        if hasattr(self.inner_agent, "on_episode_start"):
            a_nom = np.asarray(self.inner_agent.act(state, deterministic=deterministic, obs=obs), dtype=np.float32)
        else:
            a_nom = np.asarray(self.inner_agent.act(state, deterministic=deterministic), dtype=np.float32)
        if obs is None or not hasattr(self.base_agent, "actor"):
            return a_nom
        sid = self.inner_agent.get_sysid_state() if hasattr(self.inner_agent, "get_sysid_state") else None
        enable_comp = bool(getattr(self.inner_agent, "enable_compensation", False))
        dz = float(getattr(getattr(self.inner_agent, "compensator", None), "asym_deadzone", 0.08))
        return self.shield.filter_action(
            a_nom,
            obs,
            self.base_agent.actor,
            sysid_state=sid,
            damage=self._cur_damage,
            enable_compensation=enable_comp,
            asym_deadzone=dz,
        )

    def on_step_end(
        self,
        prev_obs: dict[str, Any],
        action: np.ndarray,
        next_obs: dict[str, Any],
        info: dict[str, Any],
    ) -> None:
        self._cur_damage = float(info.get("damage", 0.0))
        if hasattr(self.inner_agent, "on_step_end"):
            self.inner_agent.on_step_end(prev_obs, action, next_obs, info)

    def get_sysid_state(self) -> dict[str, float]:
        if hasattr(self.inner_agent, "get_sysid_state"):
            return self.inner_agent.get_sysid_state()
        return {}

    def get_nearfield_telemetry(
        self,
        t_dec: float,
        map_size: np.ndarray | tuple[float, float],
    ) -> dict[str, Any]:
        if hasattr(self.inner_agent, "get_nearfield_telemetry"):
            return self.inner_agent.get_nearfield_telemetry(t_dec, map_size)
        return {"observed_obstacles": None, "recent_damage_events": [], "last_known_damage": self._cur_damage, "enable_compensation": False}

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if hasattr(self.inner_agent, "summary"):
            out.update(self.inner_agent.summary())
        out.update(self.shield.summary())
        return out


def bind_runtime_to_selector(agent: Any, base_agent: Any, env: Any) -> None:
    """统一将在线物理辨识、因果局部遥测与底层实时 TD3 Actor 注入高层梦境决策器（支持零 SysID、+SysID 与安全护盾模式）。"""
    sel = getattr(env, "target_selector", None)
    if sel is None:
        return
    inner = getattr(agent, "inner_agent", agent)
    if isinstance(inner, CoEvoOnlineAgent):
        bind_sysid_to_selector(inner, env)
    if hasattr(sel, "set_actor_provider") and hasattr(base_agent, "actor"):
        sel.set_actor_provider(lambda _a=base_agent: _a.actor)
    if hasattr(sel, "set_telemetry_provider") and hasattr(agent, "get_nearfield_telemetry"):
        sel.set_telemetry_provider(agent.get_nearfield_telemetry)


def summarize_pooled_decision_latency(run_dir: Path, suite_names: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """按全套件所有回合的逐决策 trace 合并池化统计真实 p50/p95 耗时、超时率与翻盘率（绝不平均回合级 p95）。"""
    pooled_all_dec: list[float] = []
    pooled_all_nf: list[float] = []
    per_suite: dict[str, Any] = {}
    tot_nf_calls = tot_timeouts = tot_flips = 0
    for sname in suite_names:
        ep_file = run_dir / sname / "episodes.json"
        if not ep_file.exists():
            continue
        raw = json.loads(ep_file.read_text(encoding="utf-8"))
        eps = raw["episodes"] if isinstance(raw, dict) and "episodes" in raw else raw
        dec_ms: list[float] = []
        nf_ms: list[float] = []
        s_calls = s_timeouts = s_flips = 0
        for ep in eps:
            trace = ep.get("decision", {}).get("trace", [])
            for item in trace:
                if "planning_seconds" in item:
                    dec_ms.append(float(item["planning_seconds"]) * 1000.0)
                nf = item.get("nearfield")
                if isinstance(nf, dict) and ("nearfield_ms" in nf):
                    s_calls += 1
                    nf_ms.append(float(nf["nearfield_ms"]))
                    if nf.get("timeout"):
                        s_timeouts += 1
                    if nf.get("flipped"):
                        s_flips += 1
        pooled_all_dec.extend(dec_ms)
        pooled_all_nf.extend(nf_ms)
        tot_nf_calls += s_calls
        tot_timeouts += s_timeouts
        tot_flips += s_flips
        per_suite[sname] = {
            "num_decisions": len(dec_ms),
            "dec_mean_ms": float(np.mean(dec_ms)) if dec_ms else 0.0,
            "dec_p50_ms": float(np.percentile(dec_ms, 50)) if dec_ms else 0.0,
            "dec_p95_ms": float(np.percentile(dec_ms, 95)) if dec_ms else 0.0,
            "nf_calls": s_calls,
            "nf_mean_ms": float(np.mean(nf_ms)) if nf_ms else 0.0,
            "nf_p50_ms": float(np.percentile(nf_ms, 50)) if nf_ms else 0.0,
            "nf_p95_ms": float(np.percentile(nf_ms, 95)) if nf_ms else 0.0,
            "nf_timeout_rate": float(s_timeouts / s_calls) if s_calls else 0.0,
            "nf_flip_rate": float(s_flips / s_calls) if s_calls else 0.0,
        }
    return {
        "overall": {
            "num_decisions": len(pooled_all_dec),
            "dec_mean_ms": float(np.mean(pooled_all_dec)) if pooled_all_dec else 0.0,
            "dec_p50_ms": float(np.percentile(pooled_all_dec, 50)) if pooled_all_dec else 0.0,
            "dec_p95_ms": float(np.percentile(pooled_all_dec, 95)) if pooled_all_dec else 0.0,
            "nf_calls": tot_nf_calls,
            "nf_mean_ms": float(np.mean(pooled_all_nf)) if pooled_all_nf else 0.0,
            "nf_p50_ms": float(np.percentile(pooled_all_nf, 50)) if pooled_all_nf else 0.0,
            "nf_p95_ms": float(np.percentile(pooled_all_nf, 95)) if pooled_all_nf else 0.0,
            "nf_timeout_rate": float(tot_timeouts / tot_nf_calls) if tot_nf_calls else 0.0,
            "nf_flip_rate": float(tot_flips / tot_nf_calls) if tot_nf_calls else 0.0,
        },
        "per_suite": per_suite,
    }


def summarize_shield_stats(run_dir: Path, suite_names: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """按全套件逐回合总计数精确汇总安全护盾统计（独立分子：全步耗时 vs 触发耗时，并区分 deadline_misses 与 timeout_fallbacks）。"""
    tot_c = tot_t = tot_i = tot_dm = tot_to = 0
    tot_all_sec = tot_trig_sec = 0.0
    per_suite: dict[str, Any] = {}
    for sname in suite_names:
        ep_file = run_dir / sname / "episodes.json"
        if not ep_file.exists():
            continue
        raw = json.loads(ep_file.read_text(encoding="utf-8"))
        eps = raw["episodes"] if isinstance(raw, dict) and "episodes" in raw else raw
        sc = st = si = sdm = sto = 0
        s_all_sec = s_trig_sec = 0.0
        for ep in eps:
            oc = ep.get("online_control", {})
            if "shield_checks" not in oc:
                continue
            sc += int(oc["shield_checks"])
            st += int(oc["shield_triggers"])
            si += int(oc["shield_interventions"])
            sdm += int(oc.get("shield_deadline_misses", 0))
            sto += int(oc["shield_timeout_fallbacks"])
            s_all_sec += float(oc.get("shield_total_seconds", oc.get("shield_seconds", 0.0)))
            s_trig_sec += float(oc.get("shield_trig_seconds", oc.get("shield_seconds", 0.0)))
        if sc > 0:
            per_suite[sname] = {
                "shield_checks": sc,
                "shield_triggers": st,
                "shield_interventions": si,
                "shield_deadline_misses": sdm,
                "shield_timeout_fallbacks": sto,
                "shield_trigger_rate": float(st / sc),
                "shield_intervention_rate": float(si / sc),
                "shield_deadline_miss_rate": float(sdm / max(1, st)),
                "shield_timeout_fallback_rate": float(sto / max(1, st)),
                "shield_step_mean_ms": float(s_all_sec * 1000.0 / sc),
                "shield_trig_mean_ms": float(s_trig_sec * 1000.0 / max(1, st)),
            }
            tot_c += sc
            tot_t += st
            tot_i += si
            tot_dm += sdm
            tot_to += sto
            tot_all_sec += s_all_sec
            tot_trig_sec += s_trig_sec
    return {
        "overall": {
            "shield_checks": tot_c,
            "shield_triggers": tot_t,
            "shield_interventions": tot_i,
            "shield_deadline_misses": tot_dm,
            "shield_timeout_fallbacks": tot_to,
            "shield_trigger_rate": float(tot_t / max(1, tot_c)),
            "shield_intervention_rate": float(tot_i / max(1, tot_c)),
            "shield_deadline_miss_rate": float(tot_dm / max(1, tot_t)),
            "shield_timeout_fallback_rate": float(tot_to / max(1, tot_t)),
            "shield_step_mean_ms": float(tot_all_sec * 1000.0 / max(1, tot_c)),
            "shield_trig_mean_ms": float(tot_trig_sec * 1000.0 / max(1, tot_t)),
        },
        "per_suite": per_suite,
    }


class DeploymentDreamContinualAgent(CoEvoOnlineAgent):
    """部署期双尺度在线适应代理（零死代码，双向状态跨航次真实持久化）：

      - 微观尺度（控制层）：因果 3-DOF 物理残差 EKF/RLS 辨识 [eta_L, eta_R, k_d] 与偏航优先逆补偿；
        跨航次（keep_state=True）保留已收敛参数均值并适度放大协方差以兼顾新航次初态适应与工况切换。
      - 宏观尺度（决策层）：在 evaluator.py 每航次新建 selector 的框架下，通过 attach_selector 钩子
        跨航次真实继承并回写 CoEvoDreamSelector 的贝叶斯风险偏置与航时代价尺度（online_risk_bias / online_cost_scale）。
    """

    def __init__(
        self,
        base_agent: Any,
        encoder: Any,
        *,
        device: str = "cuda",
        enable_compensation: bool = True,
        enable_spike_filter: bool = False,
        macro_decay: float = 0.85,
    ):
        super().__init__(
            base_agent,
            encoder,
            enable_compensation=enable_compensation,
            enable_spike_filter=enable_spike_filter,
        )
        self.device = resolve_device(device)
        self.macro_decay = float(macro_decay)
        self.macro_memory: dict[str, Any] = {
            "online_risk_bias": 0.0,
            "online_cost_scale": 1.0,
            "online_calib_updates": 0,
        }
        self._active_selector: Any = None
        self._voyage_count = 0
        self._persist_active = False

    def reset_continual_memory(self) -> None:
        self.sysid.reset()
        self.macro_memory = {
            "online_risk_bias": 0.0,
            "online_cost_scale": 1.0,
            "online_calib_updates": 0,
        }
        self._active_selector = None
        self._voyage_count = 0
        self._persist_active = False

    def _harvest_selector_state(self) -> None:
        if self._active_selector is not None and hasattr(self._active_selector, "get_online_state"):
            self.macro_memory = dict(self._active_selector.get_online_state())

    def attach_selector(self, selector: Any) -> None:
        """绑定新航次选择器：先回收上一航次末态校准记忆，再回灌至新航次选择器并在航次结束自动写回。"""
        self._harvest_selector_state()
        self._active_selector = selector
        if self._persist_active and hasattr(selector, "load_online_state"):
            selector.load_online_state(self.macro_memory, decay=self.macro_decay)
        if hasattr(selector, "finish"):
            orig_finish = selector.finish

            def _wrapped_finish(ctx: dict[str, Any], _orig=orig_finish, _sel=selector):
                _orig(ctx)
                if hasattr(_sel, "get_online_state"):
                    self.macro_memory = dict(_sel.get_online_state())

            selector.finish = _wrapped_finish

    def prepare_episode(self, keep_state: bool = False) -> None:
        if not keep_state:
            # 仅重置记忆，不擦除刚由 prepare_env 绑定的当前回合选择器引用
            self.sysid.reset()
            self.macro_memory = {
                "online_risk_bias": 0.0,
                "online_cost_scale": 1.0,
                "online_calib_updates": 0,
            }
            self._voyage_count = 0
            self._persist_active = False
        else:
            # 跨航次保留已收敛物理参数，放大协方差以便新工况快速重跟踪
            self.sysid.cov = np.maximum(self.sysid.cov, np.diag([0.03, 0.03, 0.05]))
            self.sysid._innov_window.clear()
            self.sysid._refresh_stress_scale()
            self.sysid._last_cur_w = None
            self.sysid._obs_tracks = []
            self._persist_active = True
            self._voyage_count += 1
            # 把上一航次结束时写回的 macro_memory 真实回灌至当前航次新建的选择器
            if self._active_selector is not None and hasattr(self._active_selector, "load_online_state"):
                self._active_selector.load_online_state(self.macro_memory, decay=self.macro_decay)
        self.telemetry.reset()
        self._comp_steps = 0
        self._total_steps = 0

    def summary(self) -> dict[str, Any]:
        self._harvest_selector_state()
        st = super().summary()
        st["voyage_count"] = int(self._voyage_count)
        st["macro_memory"] = copy.deepcopy(self.macro_memory)
        return st


def evaluate_coevo_suite(
    td3_ckpt: str | Path,
    cap_model_path: str | Path,
    strategy: str,
    suite_names: list[str] | tuple[str, ...] = ALL_TEST_SUITES,
    *,
    device: str = "cuda",
    replan_mode: str = "closed_loop",
    enable_midleg_replan: bool = False,
    enable_online_sysid: bool = False,
    enable_online_calibration: bool = True,
    keep_online_state_continual: bool = False,
    enable_continual_dual: bool = False,
    enable_spike_filter: bool = False,
    use_arrival_chaining: bool = True,
    cvar_alpha: float = 0.25,
    geom_soft_weight: float = 0.75,
    risk_weight: float = 3.5,
    damage_weight: float = 4.0,
    kappa: float = 0.75,
    coll_threshold: float = 0.25,
    enable_nearfield_stress: bool = False,
    nearfield_top_k: int = 4,
    nearfield_horizon: int = 10,
    nearfield_timeout_ms: float = 20.0,
    nearfield_beta_clear: float = 1.8,
    nearfield_risk_alpha: float = 0.4,
    enable_safety_shield: bool = False,
    shield_mode: str = "rollout",
    shield_horizon: int = 4,
    shield_escape_hold: int = 2,
    shield_trigger_clear: float = 7.5,
    shield_trigger_proj_s: float = 2.0,
    shield_d_safe: float = 1.2,
    shield_radius_inflate: float = 1.25,
    shield_timeout_ms: float = 8.0,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    dev = str(resolve_device(device))
    base_agent, encoder, _ = load_checkpoint(td3_ckpt, dev)
    if enable_continual_dual:
        agent: Any = DeploymentDreamContinualAgent(
            base_agent,
            encoder,
            device=dev,
            enable_compensation=True,
            enable_spike_filter=enable_spike_filter,
        )
    elif enable_online_sysid:
        agent = CoEvoOnlineAgent(
            base_agent,
            encoder,
            enable_compensation=True,
            enable_spike_filter=enable_spike_filter,
        )
    elif enable_nearfield_stress:
        agent = ReadOnlyTelemetryAgent(base_agent)
    else:
        agent = base_agent

    if enable_safety_shield:
        agent = ShieldedControlAgent(
            agent,
            base_agent,
            encoder,
            mode=shield_mode,
            horizon_steps=shield_horizon,
            escape_hold_steps=shield_escape_hold,
            trigger_clear_m=shield_trigger_clear,
            trigger_proj_s=shield_trigger_proj_s,
            d_safe=shield_d_safe,
            radius_inflate=shield_radius_inflate,
            timeout_ms=shield_timeout_ms,
        )

    dec_cfg = make_coevo_decision_config(
        strategy,
        cap_model_path,
        device=dev,
        replan_mode=replan_mode,
        enable_midleg_replan=enable_midleg_replan,
        enable_online_calibration=enable_online_calibration,
        keep_online_state=keep_online_state_continual,
        use_arrival_chaining=use_arrival_chaining,
        cvar_alpha=cvar_alpha,
        geom_soft_weight=geom_soft_weight,
        risk_weight=risk_weight,
        damage_weight=damage_weight,
        kappa=kappa,
        coll_threshold=coll_threshold,
        enable_nearfield_stress=enable_nearfield_stress,
        nearfield_top_k=nearfield_top_k,
        nearfield_horizon=nearfield_horizon,
        nearfield_timeout_ms=nearfield_timeout_ms,
        nearfield_beta_clear=nearfield_beta_clear,
        nearfield_risk_alpha=nearfield_risk_alpha,
    )
    inner_agent = getattr(agent, "inner_agent", agent)
    need_bind = isinstance(inner_agent, CoEvoOnlineAgent) or bool(enable_nearfield_stress)
    prepare_env = (lambda env: bind_runtime_to_selector(agent, base_agent, env)) if need_bind else None

    return evaluate_method_on_suites(
        agent,
        encoder,
        dec_cfg,
        suite_names,
        output_dir=out_dir,
        keep_online_state_continual=keep_online_state_continual,
        allow_midleg_replan=enable_midleg_replan,
        prepare_env=prepare_env,
        audit_meta={
            "strategy": str(strategy),
            "td3_ckpt": str(project_path(td3_ckpt).resolve()),
            "td3_sha256": _sha256_file(td3_ckpt),
            "cap_model_path": str(project_path(cap_model_path).resolve()),
            "cap_model_sha256": _sha256_file(cap_model_path),
            "online_sysid": bool(enable_online_sysid or enable_continual_dual),
            "continual_dual": bool(enable_continual_dual),
            "spike_filter": bool(enable_spike_filter),
            "nearfield_stress": bool(enable_nearfield_stress),
            "nearfield_top_k": int(nearfield_top_k),
            "nearfield_horizon": int(nearfield_horizon),
            "nearfield_timeout_ms": float(nearfield_timeout_ms),
            "safety_shield": bool(enable_safety_shield),
            "shield_mode": str(shield_mode),
            "shield_horizon": int(shield_horizon),
            "shield_escape_hold": int(shield_escape_hold),
            "shield_trigger_clear": float(shield_trigger_clear),
            "shield_trigger_proj_s": float(shield_trigger_proj_s),
            "shield_d_safe": float(shield_d_safe),
            "shield_radius_inflate": float(shield_radius_inflate),
            "shield_timeout_ms": float(shield_timeout_ms),
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="公平评估 CoEvoPatrol 路线 B 在全动态七套件上的表现与单模块消融")
    parser.add_argument("--td3-ckpt", default=DEFAULT_PRETRAIN_CKPT)
    parser.add_argument("--model-b", default="Results/coevo_experiments/fair_v2/models/r0/coevo_cfm.pt")
    parser.add_argument("--suites", nargs="+", default=list(ALL_TEST_SUITES))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--replan-mode", choices=("closed_loop", "open_loop"), default="closed_loop")
    parser.add_argument("--midleg-replan", action="store_true")
    parser.add_argument("--online-sysid", action="store_true")
    parser.add_argument("--keep-online-continual", action="store_true")
    parser.add_argument("--continual-dual", action="store_true")
    parser.add_argument("--no-arrival-chaining", action="store_true")
    parser.add_argument("--no-cvar", action="store_true")
    parser.add_argument("--no-online-calib", action="store_true")
    parser.add_argument("--no-geom-soft", action="store_true")
    parser.add_argument("--risk-weight", type=float, default=3.5)
    parser.add_argument("--damage-weight", type=float, default=4.0)
    parser.add_argument("--kappa", type=float, default=0.75)
    parser.add_argument("--coll-threshold", type=float, default=0.25)
    parser.add_argument("--nearfield-stress", action="store_true")
    parser.add_argument("--nearfield-top-k", type=int, default=4)
    parser.add_argument("--nearfield-horizon", type=int, default=10)
    parser.add_argument("--nearfield-timeout-ms", type=float, default=20.0)
    parser.add_argument("--nearfield-beta-clear", type=float, default=1.8)
    parser.add_argument("--nearfield-risk-alpha", type=float, default=0.4)
    parser.add_argument("--safety-shield", action="store_true")
    parser.add_argument("--shield-mode", choices=("rollout", "ttc_brake"), default="rollout")
    parser.add_argument("--shield-horizon", type=int, default=4)
    parser.add_argument("--shield-escape-hold", type=int, default=2)
    parser.add_argument("--shield-trigger-clear", type=float, default=7.5)
    parser.add_argument("--shield-trigger-proj-s", type=float, default=2.0)
    parser.add_argument("--shield-d-safe", type=float, default=1.2)
    parser.add_argument("--shield-radius-inflate", type=float, default=1.25)
    parser.add_argument("--shield-timeout-ms", type=float, default=8.0)
    parser.add_argument("--tag", default="r0")
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_COEVO_OUT_ROOT) / "fair_v2" / "evals")
    args = parser.parse_args(argv)

    clear_model_cache()
    label = f"CoEvoB_{args.tag}"
    if args.nearfield_stress:
        label += "_dpw"
    if args.safety_shield:
        label += "_shield"
    if args.replan_mode == "open_loop":
        label += "_openloop"
    if args.no_arrival_chaining:
        label += "_nochain"
    if args.no_cvar:
        label += "_nocvar"
    if args.no_online_calib:
        label += "_nocalib"
    if args.no_geom_soft:
        label += "_nogeom"
    if args.online_sysid or args.continual_dual:
        label += "_sysid"
    if args.midleg_replan:
        label += "_midreplan"
    if args.continual_dual:
        label += "_continual"

    print(f"\n[EvalCoEvo] Running {label} on {args.suites} ...", flush=True)
    res = evaluate_coevo_suite(
        args.td3_ckpt,
        args.model_b,
        "coevo_cfm",
        args.suites,
        device=args.device,
        replan_mode=args.replan_mode,
        enable_midleg_replan=args.midleg_replan,
        enable_online_sysid=args.online_sysid,
        enable_online_calibration=not args.no_online_calib,
        keep_online_state_continual=args.keep_online_continual or args.continual_dual,
        enable_continual_dual=args.continual_dual,
        enable_spike_filter=False,
        use_arrival_chaining=not args.no_arrival_chaining,
        cvar_alpha=1.0 if args.no_cvar else 0.25,
        geom_soft_weight=0.0 if args.no_geom_soft else 0.75,
        risk_weight=args.risk_weight,
        damage_weight=args.damage_weight,
        kappa=0.0 if args.no_cvar else args.kappa,
        coll_threshold=args.coll_threshold,
        enable_nearfield_stress=args.nearfield_stress,
        nearfield_top_k=args.nearfield_top_k,
        nearfield_horizon=args.nearfield_horizon,
        nearfield_timeout_ms=args.nearfield_timeout_ms,
        nearfield_beta_clear=args.nearfield_beta_clear,
        nearfield_risk_alpha=args.nearfield_risk_alpha,
        enable_safety_shield=args.safety_shield,
        shield_mode=args.shield_mode,
        shield_horizon=args.shield_horizon,
        shield_escape_hold=args.shield_escape_hold,
        shield_trigger_clear=args.shield_trigger_clear,
        shield_trigger_proj_s=args.shield_trigger_proj_s,
        shield_d_safe=args.shield_d_safe,
        shield_radius_inflate=args.shield_radius_inflate,
        shield_timeout_ms=args.shield_timeout_ms,
        out_dir=project_path(args.out_dir) / label,
    )
    results = {label: res}
    if (project_path(args.out_dir) / label).exists():
        results[label]["pooled_decision_latency"] = summarize_pooled_decision_latency(
            project_path(args.out_dir) / label, args.suites
        )
        if args.safety_shield:
            results[label]["shield_stats"] = summarize_shield_stats(
                project_path(args.out_dir) / label, args.suites
            )
    md = print_comparison_markdown(results, args.suites)
    out_root = project_path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / f"summary_{label}.md").write_text(md, encoding="utf-8")
    write_json(out_root / f"summary_{label}.json", results)


if __name__ == "__main__":
    main()
