"""控制层部署期在线残差演化器（Fast Scale, T_s = 0.5 s）。

核心机制（面向 3-DoF 欠驱动 USV 推进器控制 + 密集障碍避碰重构）：
  1. 冻结离线协同训练的 TD3 Actor 主干 π^0，仅在线维护 8×2 = 16 参数残差矩阵 φ_t；
  2. 构造物理可解释有限候选动作集（始终包含冻结主干 π^0），利用名义 WAM-V 动力学 +
     在线推断的 5-成员 (r_ens, h_ens) 执行短视界（H=4 步 = 2.0 s）批量安全 rollout；
  3. 采用集成不确定性保守评分与“低漂移低风险保守回退”，确保静态标称场景零退化，
     同时在强流推偏、推进衰减或临近障碍风险时果断补偿；
  4. 按动态漂移/风险门控 ρ_t 做一步残差微更新，强制施加：
     - 低漂移旧域锚点巩固（Anchor Consolidation，支持长时连续部署防遗忘）；
     - 参数空间信任域投影 ||φ_{t+1} - φ_t||_F <= r_φ 与动作信任域投影；
  5. 向高层决策协同演化器实时输出因果遥测 telemetry()，打通控制→决策耦合通道。
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from .drift_observer import (
    WAMV_RADIUS,
    CausalDriftObserver,
    nominal_wamv_rollout,
    parse_ego_state,
)


DEFAULT_CONTROL_EVO_CONFIG: dict[str, Any] = {
    "enabled": True,
    "mode": "campe_coevo",        # campe_coevo / direct_finetune / source_only
    "horizon": 4,                 # 短视界前瞻控制步数（4 × 0.5s = 2.0s）
    "rollout_substeps": 4,        # 每步内子步数（dt = 0.125s，毫秒级矢量 rollout）
    "kappa_u": 0.05,              # 集成不确定性保守惩罚系数
    "sigma_0": 0.05,              # 不确定性惩罚死区
    "use_ensemble": True,         # 消融开关：关闭时退化为中心模型预测
    "use_safety_rollout": True,   # 消融开关：关闭时不做障碍安全短视界校验
    "use_dynamic_weight": True,   # 消融开关：关闭时使用固定更新强度
    "use_anchor": True,           # 消融开关：关闭时移除旧域锚点巩固与吸引
    "use_trust_region": True,     # 消融开关：关闭时移除参数/动作信任域投影
    "eta": 0.07,                  # 残差适配器学习率
    "r_phi": 0.05,                # 单步参数信任域半径（Frobenius 范数）
    "phi_norm_cap": 0.65,         # 残差参数全局范数上限，防止长时漂移
    "rho_threshold": 0.12,        # 触发在线微更新的最小门控强度
    "anchor_drift_th": 0.28,      # 巩固锚点的最大漂移阈值
    "anchor_risk_th": 0.45,       # 巩固锚点的最大障碍风险阈值
    "anchor_flow_th": 0.35,       # 巩固锚点的最大流场创新阈值
    "anchor_consolidate_rate": 0.025,
    "source_switch_margin": 0.75, # 非紧急工况下偏离冻结主干 π^0 的保守滞回边距
    "drift_activation_th": 0.26,  # 触发非静态残差补偿的漂移门限
    "safe_clear_margin": 1.85,    # 短视界 rollout 障碍软安全裕度（m）
    "hard_clear_margin": 0.60,    # 短视界 rollout 障碍硬防碰裕度（m）
    "emergency_clear_th": 1.25,   # 仅当冻结主干 π^0 预测净空低于该值时启用紧急绕障安全接管
    "open_water_clear_th": 7.5,   # 仅在开阔水域（最近障碍净空 > 该值）允许非紧急进展型残差微调，绝不劫持 TD3 绕障
    "map_size": [200.0, 200.0],
}


def resolve_control_evo_config(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """校验并补全控制层在线演化配置。"""
    cfg = copy.deepcopy(DEFAULT_CONTROL_EVO_CONFIG)
    if settings:
        cfg.update(copy.deepcopy(settings))
    mode = str(cfg.get("mode", "campe_coevo"))
    if mode not in ("campe_coevo", "direct_finetune", "source_only"):
        raise ValueError(f"未知控制演化模式：{mode}")
    cfg["mode"] = mode
    cfg["horizon"] = max(1, int(cfg["horizon"]))
    cfg["rollout_substeps"] = max(1, int(cfg["rollout_substeps"]))
    return cfg


def _analytic_heading_guard(state: dict[str, Any], h_bar: float) -> np.ndarray:
    """解析抗流/航向恢复护航动作：指向目标点并在推进衰减时适度增强推力。"""
    tb = state["target_body"]
    dist = float(math.hypot(tb[0], tb[1]))
    bearing = float(math.atan2(tb[1], tb[0])) if dist > 1e-6 else 0.0
    # WAM-V 偏航力矩 = (T_L - T_R) * W / 2；正 bearing（艇左前方）需要正偏航率，即 T_L > T_R？
    # 校验 Env/env.py 第 160 行：tau_r = (left - right) * width / 2，正 r 对应 theta 增大（逆时针/向左）。
    # 在艇体系（前 x、左 y，rot^T @ vec）中，bearing = atan2(y_b, x_b) > 0 表示目标在左侧，需正 r，即 left > right！
    yaw_cmd = float(np.clip(1.35 * bearing - 0.55 * state["yaw_rate"], -1.0, 1.0))
    speed_fwd = float(state["v_ground_body"][0])
    desired_speed = float(np.clip(0.45 * dist, 1.0, 2.7))
    eff_boost = float(np.clip(1.0 / max(h_bar, 0.55), 1.0, 1.45))
    surge_cmd = float(np.clip(0.55 * (desired_speed - speed_fwd) * eff_boost, -0.8, 0.95))
    # 将期望推力增量折算到动作空间
    tl_norm = state["left_thrust"] / 1000.0
    tr_norm = state["right_thrust"] / 1000.0
    target_l = float(np.clip(surge_cmd + 0.65 * yaw_cmd, -0.5, 1.0))
    target_r = float(np.clip(surge_cmd - 0.65 * yaw_cmd, -0.5, 1.0))
    return np.clip(np.array([(target_l - tl_norm) * 1.4, (target_r - tr_norm) * 1.4], dtype=np.float64), -1.0, 1.0)


def _extract_visible_obstacles_world(obs: dict[str, Any], state: dict[str, Any]) -> np.ndarray:
    """将传感器范围内可见障碍从艇体系转换到世界系 (M_vis, 3): [ox, oy, obs_r + boat_r]。"""
    mask = np.asarray(obs["obstacle_mask"], dtype=np.int8)
    valid = np.flatnonzero(mask > 0)
    if len(valid) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    rows = np.asarray(obs["obstacles"], dtype=np.float64)[valid]
    rel_world = (state["rot"] @ rows[:, :2].T).T + state["pos"][None, :]
    radii = rows[:, 4] + WAMV_RADIUS
    return np.column_stack([rel_world, radii])


class OnlineControlAdapter:
    """部署期控制层在线残差演化包装器（兼容 Base Agent 的 act 接口）。"""

    def __init__(self, base_agent, encoder=None, config: dict[str, Any] | None = None):
        self.base_agent = base_agent
        self.encoder = encoder
        self.config = resolve_control_evo_config(config)
        self.observer = CausalDriftObserver()
        self.map_size = tuple(float(v) for v in self.config["map_size"])
        self._init_adapter_params()
        self.reset_episode(keep_state=False)

    def _init_adapter_params(self) -> None:
        self.phi = np.zeros((8, 2), dtype=np.float64)
        self.phi_anchor = np.zeros((8, 2), dtype=np.float64)

    def reset_episode(self, *, keep_state: bool = False) -> None:
        """每回合开始调用；keep_state=False 为主评测标准重置，True 为长时连续部署模式。"""
        if not keep_state:
            self._init_adapter_params()
        self.observer.reset(keep_state=keep_state)
        self._prepared_for_episode = False
        self._prev_obs: dict[str, Any] | None = None
        self._prev_action: np.ndarray | None = None
        self._last_source_action = np.zeros(2, dtype=np.float64)
        self._last_exec_action = np.zeros(2, dtype=np.float64)
        self._last_rho = 0.0
        self._last_sigma_q = 0.0
        self._last_chosen_candidate = 0
        self._last_context = np.zeros(8, dtype=np.float64)
        self._stats = {
            "steps": 0,
            "updates": 0,
            "non_source_steps": 0,
            "cumulative_update_norm": 0.0,
            "max_drift": 0.0,
            "sum_drift": 0.0,
            "max_obs_risk": 0.0,
            "min_eff": 1.0,
            "sum_rho": 0.0,
        }

    def prepare_episode(self, *, keep_state: bool = False) -> None:
        """在 env.reset() 之前重置控制适配器状态，确保首轮选点不会读到上一回合的遥测。"""
        self.reset_episode(keep_state=keep_state)
        self._prepared_for_episode = True

    # 与 evaluator.py 可选生命周期钩子对齐的别名
    def on_episode_start(self, obs: dict[str, Any], *, keep_state: bool = False) -> None:
        if not getattr(self, "_prepared_for_episode", False):
            self.reset_episode(keep_state=keep_state)
        self._prepared_for_episode = False
        self.observer.observe_initial(obs)
        self._prev_obs = obs

    def on_step_end(self, prev_obs: dict[str, Any], action: np.ndarray,
                    next_obs: dict[str, Any], info: dict[str, Any] | None = None) -> None:
        """在环境执行完一步后，以严格因果转移更新漂移推断器。"""
        snap = self.observer.update(prev_obs, action, next_obs, map_size=self.map_size)
        self._prev_obs = next_obs
        self._prev_action = np.asarray(action, dtype=np.float64).copy()
        self._stats["max_drift"] = max(self._stats["max_drift"], snap["d_m"])
        self._stats["sum_drift"] += snap["d_m"]
        self._stats["max_obs_risk"] = max(self._stats["max_obs_risk"], snap["obs_risk"])
        self._stats["min_eff"] = min(self._stats["min_eff"], snap["h_bar"])

    def _build_candidates(
        self,
        a0: np.ndarray,
        e_t: np.ndarray,
        state: dict[str, Any],
        snap: dict[str, Any],
    ) -> np.ndarray:
        """构造 11 个围绕冻结主干 π^0 的物理可解释候选动作（索引 0 恒为 π^0）。

        候选分组：
          - 0: 冻结主干 π^0
          - 1..3: 残差适配器修正（半量、全量、平滑）
          - 4..7: 顺向差动绕障转向（大舵左/右、中舵左/右，保持前进不倒车）
          - 8: 抗衰减/抗逆流推进增益补偿
          - 9..10: 紧急减速+大舵转离（左转减速 / 右转减速，避免原地对称死刹拉锯）
        """
        delta_adapt = np.clip(e_t @ self.phi, -0.55, 0.55)  # 限制适配器残差幅值，保持平滑
        a_adapt = np.clip(a0 + delta_adapt, -1.0, 1.0)
        a_half = np.clip(a0 + 0.5 * delta_adapt, -1.0, 1.0)
        a_prev = a0 if self._prev_action is None else self._prev_action
        a_smooth = np.clip(0.7 * a_adapt + 0.3 * a_prev, -1.0, 1.0)
        a_yaw_l1 = np.clip(a0 + np.array([0.55, -0.55]), -1.0, 1.0)
        a_yaw_r1 = np.clip(a0 + np.array([-0.55, 0.55]), -1.0, 1.0)
        a_yaw_l2 = np.clip(a0 + np.array([0.28, -0.28]), -1.0, 1.0)
        a_yaw_r2 = np.clip(a0 + np.array([-0.28, 0.28]), -1.0, 1.0)
        eff_gain = float(np.clip(1.0 / max(snap["h_bar"], 0.55) - 1.0, 0.0, 0.55))
        boost = 0.22 + 0.78 * eff_gain
        a_boost = np.clip(a0 + np.array([boost, boost]), -1.0, 1.0)
        # 紧急减速+转离候选：绝不原地对称倒车死刹，而是边降速边向障碍切线侧转离
        a_evade_l = np.array([0.25, -0.75], dtype=np.float64)
        a_evade_r = np.array([-0.75, 0.25], dtype=np.float64)
        return np.stack(
            [a0, a_half, a_adapt, a_smooth, a_yaw_l1, a_yaw_r1, a_yaw_l2, a_yaw_r2, a_boost, a_evade_l, a_evade_r],
            axis=0,
        )

    def _evaluate_candidates(
        self,
        candidates: np.ndarray,
        obs: dict[str, Any],
        state: dict[str, Any],
        snap: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """批量前向短视界 rollout，返回中心预测效用 Q_nom (K,)、集成离散度 sigma_Q (K,) 与最小障碍净空 min_clear_nom (K,)。"""
        k = candidates.shape[0]
        h_steps = self.config["horizon"]
        substeps = self.config["rollout_substeps"]
        use_ens = bool(self.config["use_ensemble"])
        use_safety = bool(self.config["use_safety_rollout"])

        if use_ens:
            # 1 个中心模型 + M 个集合成员，共 (M+1)*K 并行批量计算
            r_models = np.vstack([snap["r_bar"][None, :], snap["r_ens"]])  # (M+1, 2)
            h_models = np.concatenate([[snap["h_bar"]], snap["h_ens"]])    # (M+1,)
        else:
            r_models = snap["r_bar"][None, :]
            h_models = np.array([snap["h_bar"]], dtype=np.float64)

        m_tot = len(h_models)
        act_batch = np.tile(candidates, (m_tot, 1))                        # ((M+1)*K, 2)
        res_batch = np.repeat(r_models, k, axis=0)                         # ((M+1)*K, 2)
        eff_batch = np.repeat(h_models, k, axis=0)                         # ((M+1)*K,)

        roll = nominal_wamv_rollout(
            state,
            act_batch,
            horizon=h_steps,
            substeps=substeps,
            residual_vel=res_batch,
            effectiveness=eff_batch,
            map_size=self.map_size,
        )
        pos_traj = roll["pos_traj"]      # (B, H, 2)
        end_pos = roll["pos"]            # (B, 2)
        end_theta = roll["theta"]        # (B,)

        # 1. 目标距离进展 + 末态航向对齐
        target_w = state["target_world"]
        dist0 = float(np.linalg.norm(target_w - state["pos"]))
        dist_end = np.linalg.norm(target_w[None, :] - end_pos, axis=1)
        progress = dist0 - dist_end
        to_target = target_w[None, :] - end_pos
        des_th = np.arctan2(to_target[:, 1], to_target[:, 0])
        heading_err = np.abs((des_th - end_theta + math.pi) % (2.0 * math.pi) - math.pi)
        heading_bonus = 0.85 * np.cos(heading_err) * np.minimum(dist0 / 8.0, 1.0)

        # 2. 边界安全惩罚
        w_map, h_map = self.map_size
        b_margin = WAMV_RADIUS + 1.2
        oob_pen = (
            np.maximum(0.0, b_margin - pos_traj[:, :, 0])
            + np.maximum(0.0, pos_traj[:, :, 0] - (w_map - b_margin))
            + np.maximum(0.0, b_margin - pos_traj[:, :, 1])
            + np.maximum(0.0, pos_traj[:, :, 1] - (h_map - b_margin))
        ).sum(axis=1) * 2.5

        # 3. 传感器可见障碍软/硬安全惩罚（短视界安全防护核心）
        obs_pen = np.zeros(act_batch.shape[0], dtype=np.float64)
        min_clear_all = np.full(act_batch.shape[0], 20.0, dtype=np.float64)
        if use_safety:
            vis_obs = _extract_visible_obstacles_world(obs, state)
            if len(vis_obs) > 0:
                # pos_traj: (B, H, 1, 2), vis_obs: (1, 1, O, 2)
                diff = pos_traj[:, :, None, :] - vis_obs[None, None, :, :2]
                dists = np.hypot(diff[:, :, :, 0], diff[:, :, :, 1])
                clear = dists - vis_obs[None, None, :, 2]  # (B, H, O)
                min_clear_per_step = np.min(clear, axis=2)  # (B, H)
                min_clear_all = np.min(min_clear_per_step, axis=1)
                safe_m = float(self.config["safe_clear_margin"])
                hard_m = float(self.config["hard_clear_margin"])
                soft_hinge = np.maximum(0.0, safe_m - min_clear_per_step)
                obs_pen = np.sum(soft_hinge * soft_hinge, axis=1) * 1.45
                obs_pen = obs_pen + np.where(min_clear_all < hard_m, 48.0 + 22.0 * np.maximum(0.0, hard_m - min_clear_all), 0.0)

        # 4. 非紧急状态下抑制倒车与低速滞留 + 控制平滑性微惩罚
        end_vr_w = roll["v_rel_world"]
        c_end = np.cos(end_theta)
        s_end = np.sin(end_theta)
        end_u_r = c_end * end_vr_w[:, 0] + s_end * end_vr_w[:, 1]
        stall_pen = 1.8 * np.maximum(0.0, 0.35 - end_u_r) + 5.0 * np.maximum(0.0, -end_u_r)
        prev_a = candidates[0] if self._prev_action is None else self._prev_action
        effort_pen = 0.08 * np.sum(act_batch * act_batch, axis=1) + 0.14 * np.sum((act_batch - prev_a[None, :]) ** 2, axis=1)

        utility = 1.75 * progress + heading_bonus - obs_pen - oob_pen - stall_pen - effort_pen
        utility = utility.reshape(m_tot, k)
        q_nom = utility[0]
        sigma_q = np.std(utility[1:], axis=0) if m_tot > 1 else np.zeros(k, dtype=np.float64)
        min_clear_nom = min_clear_all.reshape(m_tot, k)[0]
        return q_nom, sigma_q, min_clear_nom

    def _compute_evolution_weight(self, snap: dict[str, Any], sigma_q: float) -> float:
        """基于可观测漂移、流场创新、障碍风险与预测不确定性的有界动态门控 ρ_t。"""
        if not self.config["use_dynamic_weight"]:
            return 0.65
        d_m = snap["d_m"]
        g_flow = snap["flow_innov"]
        r_obs = snap["obs_risk"]
        c_q = math.exp(-1.8 * max(0.0, sigma_q - 0.15))
        s_risk = max(0.20, 1.0 - 0.55 * min(r_obs, 1.2))
        xi = 0.52 + 0.22 * c_q * s_risk + 0.20 * min(d_m, 1.0)
        rho_raw = float(np.clip(xi, 0.35, 0.92))
        th = float(self.config["drift_activation_th"])
        g_d = float(np.clip((d_m - th) / max(0.35, 1.0 - th), 0.0, 1.0))
        g_risk = float(np.clip((r_obs - 0.25) / 0.75, 0.0, 1.0))
        gamma = max(g_d, 0.45 * g_flow, 0.55 * g_risk)
        rho = (1.0 - gamma) * 0.02 + gamma * rho_raw
        return float(np.clip(rho, 0.0, 0.95))

    def act(self, state_vec, *, deterministic: bool = True, obs: dict[str, Any] | None = None) -> np.ndarray:
        """计算在线协同控制动作。

        兼容两种调用方式：
          - 传入 `obs=raw_observation`（在线演化完整路径）；
          - 若未传 `obs`（旧调用路径），自动退回最近缓存 `_prev_obs` 或直接调用冻结主干。
        """
        a0 = np.asarray(self.base_agent.act(state_vec, deterministic=deterministic), dtype=np.float64).reshape(2)
        self._last_source_action = a0.copy()
        self._stats["steps"] += 1

        if not self.config["enabled"] or self.config["mode"] == "source_only":
            self._last_exec_action = a0.copy()
            return a0.astype(np.float32)

        raw_obs = obs if obs is not None else self._prev_obs
        if raw_obs is None:
            self._last_exec_action = a0.copy()
            return a0.astype(np.float32)

        st = parse_ego_state(raw_obs)
        snap = self.observer.snapshot()
        e_t = self.observer.context_vector()
        self._last_context = e_t

        # Direct Fine-tune 基线模式（复现 CAMPE 无门控/无保守防护对照）
        if self.config["mode"] == "direct_finetune":
            a_raw = np.clip(a0 + e_t @ self.phi, -1.0, 1.0)
            a_target = _analytic_heading_guard(st, snap["h_bar"])
            r_target = a_target - a0
            err = (e_t @ self.phi) - r_target
            self.phi = np.clip(self.phi - 0.14 * np.outer(e_t, err), -2.5, 2.5)
            self._stats["updates"] += 1
            self._last_exec_action = a_raw.copy()
            return a_raw.astype(np.float32)

        # 完整保守演化路径（campe_coevo）
        candidates = self._build_candidates(a0, e_t, st, snap)
        q_nom, sigma_q, min_clear_nom = self._evaluate_candidates(candidates, raw_obs, st, snap)
        kappa_u = float(self.config["kappa_u"])
        sigma_0 = float(self.config["sigma_0"])
        scores = q_nom - kappa_u * np.maximum(0.0, sigma_q - sigma_0)

        # 分层接管逻辑：
        # 1) 紧急防碰模式：仅当冻结主干 π^0 预测出现真实碰撞威胁（clear_pi0 < emergency_clear_th），
        #    在全部候选（含顺向大舵绕障 4..7 与减速转离 9..10）中选最安全高分动作；
        # 2) 非紧急漂移补偿模式：仅在开阔水域（min_clear_obs > open_water_clear_th）且存在显著物理漂移/推进衰减时，
        #    才允许启用轻量残差适配器（1..3）与推进/微调补偿（6..8），绝不在障碍近距用短视界进展劫持 TD3 绕障！
        # 3) 标称/近障安全工况：原样透传冻结主干 π^0，保证静态零退化与流畅绕障。
        clear_pi0 = float(min_clear_nom[0])
        emerg_th = float(self.config.get("emergency_clear_th", 1.25))
        in_emergency = bool(self.config["use_safety_rollout"]) and (clear_pi0 < emerg_th)

        eff_deficit = max(0.0, 1.0 - float(snap["h_bar"]))
        has_domain_shift = (
            snap["d_m"] >= float(self.config["drift_activation_th"])
            or eff_deficit >= 0.08
            or snap["flow_innov"] >= 0.48
        )
        in_open_water = float(snap["min_clear_obs"]) >= float(self.config.get("open_water_clear_th", 7.5))

        if in_emergency:
            # 紧急避碰：优先选择预测净空明显大于 π^0 的绕障/转离动作
            best_idx = int(np.argmax(scores))
            if best_idx != 0 and float(scores[best_idx] - scores[0]) < 0.10:
                best_idx = 0
        elif has_domain_shift and in_open_water:
            # 开阔水域漂移补偿：禁止紧急减速转离（9,10）和大舵急转（4,5），仅保留平滑残差与推进/微调补偿
            masked = scores.copy()
            masked[[4, 5, 9, 10]] = -1e9
            best_idx = int(np.argmax(masked))
            margin = float(self.config["source_switch_margin"])
            if best_idx != 0 and float(masked[best_idx] - masked[0]) < margin:
                best_idx = 0
        else:
            best_idx = 0

        a_pseudo = candidates[best_idx].copy()
        self._last_chosen_candidate = best_idx
        self._last_sigma_q = float(sigma_q[best_idx])
        if best_idx != 0:
            self._stats["non_source_steps"] += 1

        # 动作空间信任域投影：仅当选择了非冻结主干候选（best_idx != 0）时限制突跳；
        # 选择 source 候选（best_idx == 0）时严格原样透传冻结主干动作，保证静态/标称工况零改写。
        a_exec = a_pseudo
        if best_idx != 0 and self.config["use_trust_region"] and self._prev_action is not None:
            r_a = 0.85 + 0.95 * min(snap["obs_risk"], 1.2) + 0.55 * snap["flow_innov"] + 0.45 * min(snap["d_m"], 1.0)
            diff_a = a_exec - self._prev_action
            norm_diff = float(np.linalg.norm(diff_a))
            if norm_diff > r_a:
                a_exec = self._prev_action + diff_a * (r_a / norm_diff)
        a_exec = np.clip(a_exec, -1.0, 1.0)

        # 门控微更新 16 参数残差适配器 φ_t
        rho_t = self._compute_evolution_weight(snap, self._last_sigma_q)
        self._last_rho = rho_t
        self._stats["sum_rho"] += rho_t
        if rho_t > float(self.config["rho_threshold"]):
            r_target = a_exec - a0
            err = (e_t @ self.phi) - r_target
            eta = float(self.config["eta"])
            phi_new = self.phi - (eta * rho_t) * np.outer(e_t, err)
            if self.config["use_anchor"]:
                th_anc = float(self.config["anchor_drift_th"])
                lam_anc = 0.002 + 0.008 * float(np.clip((th_anc - snap["d_m"]) / max(th_anc, 1e-6), 0.0, 1.0))
                phi_new = phi_new - lam_anc * (phi_new - self.phi_anchor)
            if self.config["use_trust_region"]:
                delta_phi = phi_new - self.phi
                d_norm = float(np.linalg.norm(delta_phi))
                r_phi = float(self.config["r_phi"])
                if d_norm > r_phi:
                    phi_new = self.phi + delta_phi * (r_phi / d_norm)
                cap = float(self.config["phi_norm_cap"])
                tot_norm = float(np.linalg.norm(phi_new))
                if tot_norm > cap:
                    phi_new = phi_new * (cap / tot_norm)
            self._stats["cumulative_update_norm"] += float(np.linalg.norm(phi_new - self.phi))
            self.phi = phi_new
            self._stats["updates"] += 1

        # 低漂移稳态下缓慢巩固旧域锚点 φ^anc
        if (
            self.config["use_anchor"]
            and snap["d_m"] < float(self.config["anchor_drift_th"])
            and snap["obs_risk"] < float(self.config["anchor_risk_th"])
            and snap["flow_innov"] < float(self.config["anchor_flow_th"])
        ):
            beta = float(self.config["anchor_consolidate_rate"])
            self.phi_anchor = (1.0 - beta) * self.phi_anchor + beta * self.phi

        self._last_exec_action = a_exec.copy()
        return a_exec.astype(np.float32)

    def telemetry(self) -> dict[str, Any]:
        """向高层决策层暴露的严格因果遥测（控制→决策耦合通道）。"""
        snap = self.observer.snapshot()
        return {
            "d_m": float(snap["d_m"]),
            "d_m_inst": float(snap["d_m_inst"]),
            "h_bar": float(snap["h_bar"]),
            "eff_deficit": float(max(0.0, 1.0 - snap["h_bar"])),
            "r_norm": float(np.linalg.norm(snap["r_bar"])),
            "flow_innov": float(snap["flow_innov"]),
            "obs_risk": float(snap["obs_risk"]),
            "min_clear_obs": float(snap["min_clear_obs"]),
            "phi_norm": float(np.linalg.norm(self.phi)),
            "anchor_dist": float(np.linalg.norm(self.phi - self.phi_anchor)),
            "rho": float(self._last_rho),
            "sigma_q": float(self._last_sigma_q),
            "chosen_candidate": int(self._last_chosen_candidate),
        }

    def summary(self) -> dict[str, Any]:
        steps = max(1, int(self._stats["steps"]))
        return {
            "mode": self.config["mode"],
            "enabled": bool(self.config["enabled"]),
            "steps": int(self._stats["steps"]),
            "updates": int(self._stats["updates"]),
            "non_source_ratio": float(self._stats["non_source_steps"]) / float(steps),
            "cumulative_update_norm": float(self._stats["cumulative_update_norm"]),
            "mean_drift": float(self._stats["sum_drift"]) / float(steps),
            "max_drift": float(self._stats["max_drift"]),
            "max_obs_risk": float(self._stats["max_obs_risk"]),
            "min_eff": float(self._stats["min_eff"]),
            "mean_rho": float(self._stats["sum_rho"]) / float(steps),
            "final_phi_norm": float(np.linalg.norm(self.phi)),
            "final_anchor_dist": float(np.linalg.norm(self.phi - self.phi_anchor)),
        }
