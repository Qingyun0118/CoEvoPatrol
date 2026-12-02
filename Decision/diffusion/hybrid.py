"""阶段 B 公平混合架构（B1: D_θ 分布特征 + 判别校准头 C_φ；B2: D_θ 多峰到达边际化 + 阶段 A 判别头）。

设计目标：
1. 消除纯几何阶段 B 的两项实现缺陷：10 倍碰撞误报偏差，以及离线栅格校准与在线障碍几何的口径不一致；
2. 保证训练、校准与在线部署提取完全一致的 18 维轨迹分布摘要特征（均基于走廊栅格 grid[0] 解析评估）；
3. 分别检验：
   - hybrid_cphi_tour（对应原框架 1e 规范实现）：在 (vec, grid) 上拼接 D_θ 采样的 18 维轨迹分布摘要，训练 5 成员校准头 C_φ；
   - hybrid_mc_tour（多峰到达边际化）：Pass 1 用 D_θ 采样 K_arr 个到达状态模态，Pass 2 用阶段 A 校准头对多模态到达状态求期望与风险。
"""

from __future__ import annotations

import copy
from numbers import Number
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from Decision.capability.features import (
    COST_METRICS,
    DEFAULT_OMEGA,
    GRID_CHANNELS,
    OMEGA_INDICES,
    VEC_DIM,
    build_corridor_grid,
    decode_terminal_state,
    extract_leg_vector,
    resolve_omega,
)
from Decision.capability.model import CapabilityEnsemble, CapabilityNet
from Decision.capability_selector import (
    BASE_ENV_METRICS,
    _canonical_state,
    _load_cached_ensemble,
    solve_second_order_tour_dp,
)
from Decision.diffusion_selector import _load_cached_diffusion
from Decision.geometry import ReferencePlanner, obstacles_signature

from .autoencoder import evaluate_decoded_from_grid
from .diffusion_model import LatentTrajectoryModel

TRAJ_DIST_FEAT_DIM = 18
HYBRID_VEC_DIM = VEC_DIM + TRAJ_DIST_FEAT_DIM  # 23 + 18 = 41
_COST_MEANS_REF = np.array([148.31, 74.58, 81320.18, 9.08, 312.97], dtype=np.float32)

_HYBRID_CACHE: dict[tuple[str, str], "HybridCapabilityEnsemble"] = {}


def extract_diffusion_dist_features(
    diffusion_model: LatentTrajectoryModel,
    vec_batch: np.ndarray,
    grid_batch: np.ndarray,
    *,
    num_samples: int = 8,
    ddim_steps: int = 10,
    seed: int | None = 0,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """用冻结 D_θ 采样 K 条轨迹并提取 18 维分布摘要特征（训练、校准与在线部署口径 100% 一致）。"""
    vec_np = np.asarray(vec_batch, dtype=np.float32).reshape(-1, VEC_DIM)
    grid_np = np.asarray(grid_batch, dtype=np.float32).reshape(-1, GRID_CHANNELS, 32, 16)
    n = len(vec_np)
    if n == 0:
        return {
            "traj_feat": np.zeros((0, TRAJ_DIST_FEAT_DIM), dtype=np.float32),
            "term_samples": np.zeros((0, int(num_samples), 7), dtype=np.float32),
            "reach_prob_samples": np.zeros((0, int(num_samples)), dtype=np.float32),
            "z_samples": np.zeros((0, int(num_samples), diffusion_model.autoencoder.latent_dim), dtype=np.float32),
        }

    tr_rec, sc_rec, z_samples = diffusion_model.sample_trajectories(
        vec_np, grid_np, num_samples=num_samples, ddim_steps=ddim_steps, seed=seed, batch_size=batch_size
    )
    use_astar = bool(diffusion_model.metadata.get("use_astar", True))
    ev = evaluate_decoded_from_grid(
        tr_rec, sc_rec, vec_np[:, 0] * 200.0, grid_np[:, 0], use_astar=use_astar,
        traj_resampling=diffusion_model.metadata["traj_resampling"],
    )

    costs = ev["costs_samples"]  # (N, K, 5)
    mc = ev["min_clear_samples"]  # (N, K)
    coll_h = ev["coll_samples"]  # (N, K)
    reach = ev["reach_prob_samples"]  # (N, K)

    c_mean = np.mean(costs, axis=1)
    c_std = np.std(costs, axis=1)
    c_mean_log = np.log1p(np.maximum(c_mean, 0.0) / _COST_MEANS_REF[None, :])
    c_std_log = np.log1p(np.maximum(c_std, 0.0) / _COST_MEANS_REF[None, :])

    smooth_coll = 1.0 / (1.0 + np.exp(np.clip(mc, -15.0, 15.0)))
    p_coll_hard = np.mean(coll_h, axis=1, keepdims=True)
    p_coll_smooth = np.mean(smooth_coll, axis=1, keepdims=True)
    mc_mean = (np.mean(mc, axis=1, keepdims=True) / 15.0)
    mc_q15 = (np.quantile(mc, 0.15, axis=1, keepdims=True) / 15.0)
    mc_std = (np.std(mc, axis=1, keepdims=True) / 15.0)

    r_mean = np.mean(reach, axis=1, keepdims=True)
    r_std = np.std(reach, axis=1, keepdims=True)
    z_center = np.mean(z_samples, axis=1, keepdims=True)
    z_spread = np.mean(np.sqrt(np.sum((z_samples - z_center) ** 2, axis=-1)), axis=1, keepdims=True) / 5.0

    traj_feat = np.concatenate(
        [c_mean_log, c_std_log, p_coll_hard, p_coll_smooth, mc_mean, mc_q15, mc_std, r_mean, r_std, z_spread],
        axis=1,
    ).astype(np.float32)
    assert traj_feat.shape == (n, TRAJ_DIST_FEAT_DIM)

    return {
        "traj_feat": traj_feat,
        "term_samples": ev["term_samples"],
        "reach_prob_samples": reach,
        "z_samples": z_samples,
    }


class HybridCapabilityEnsemble:
    """5 成员校准头 C_φ(vec, grid, D_θ_traj_feat) 集成，与阶段 A CapabilityEnsemble 结构严格对齐。"""

    VERSION = 1

    def __init__(
        self,
        members: list[CapabilityNet],
        *,
        vec_mean: np.ndarray,
        vec_std: np.ndarray,
        cost_scales: np.ndarray,
        safety_calibration: dict | None = None,
        metadata: dict | None = None,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self.members = [m.to(self.device).eval() for m in members]
        self.vec_dim = int(self.members[0].vec_dim)
        self.vec_mean = np.asarray(vec_mean, dtype=np.float32).reshape(self.vec_dim)
        self.vec_std = np.maximum(np.asarray(vec_std, dtype=np.float32).reshape(self.vec_dim), 1e-4)
        self.cost_scales = np.maximum(
            np.asarray(cost_scales, dtype=np.float32).reshape(len(COST_METRICS)), 1e-6
        )
        self._vec_mean_t = torch.as_tensor(self.vec_mean, device=self.device)
        self._vec_std_t = torch.as_tensor(self.vec_std, device=self.device)
        self._cost_scales_t = torch.as_tensor(self.cost_scales, device=self.device)
        self.safety_calibration = copy.deepcopy(
            safety_calibration
            or {
                "kappa": 1.0,
                "collision_threshold": 0.15,
                "reach_threshold": 0.45,
                "min_clear_threshold": -0.5,
            }
        )
        self.metadata = copy.deepcopy(metadata or {})

    @torch.no_grad()
    def predict(
        self,
        aug_vec_batch: np.ndarray,
        grid_batch: np.ndarray,
        *,
        kappa: float | None = None,
        batch_size: int = 1024,
    ) -> dict[str, np.ndarray]:
        vec_np = np.asarray(aug_vec_batch, dtype=np.float32).reshape(-1, self.vec_dim)
        grid_np = np.asarray(grid_batch, dtype=np.float32).reshape(-1, GRID_CHANNELS, 32, 16)
        n = len(vec_np)
        k_val = float(self.safety_calibration.get("kappa", 1.0) if kappa is None else kappa)
        chunks: dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                "cost_mean",
                "cost_std",
                "p_coll_mean",
                "p_coll_std",
                "p_reach_mean",
                "p_reach_std",
                "min_clear_mean",
                "min_clear_std",
                "term_mean",
            )
        }
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            v_t = (torch.as_tensor(vec_np[start:end], device=self.device) - self._vec_mean_t) / self._vec_std_t
            g_t = torch.as_tensor(grid_np[start:end], device=self.device)
            c_list, pc_list, pr_list, mc_list, tm_list = [], [], [], [], []
            for m in self.members:
                out = m(v_t, g_t)
                c_norm = torch.expm1(torch.clamp(out["cost_log"], 0.0, 10.0))
                c_list.append(c_norm * self._cost_scales_t[None, :])
                pc_list.append(torch.sigmoid(out["coll_logit"]))
                pr_list.append(torch.sigmoid(out["reach_logit"]))
                mc_list.append(out["min_clear_scaled"] * 10.0)
                tm_list.append(out["term"])
            c_s = torch.stack(c_list, dim=0)
            pc_s = torch.stack(pc_list, dim=0)
            pr_s = torch.stack(pr_list, dim=0)
            mc_s = torch.stack(mc_list, dim=0)
            tm_m = torch.stack(tm_list, dim=0).mean(dim=0)
            tm_m = torch.cat([torch.nn.functional.normalize(tm_m[:, :2], dim=-1, eps=1e-6), tm_m[:, 2:]], dim=-1)
            chunks["cost_mean"].append(c_s.mean(dim=0).cpu().numpy())
            chunks["cost_std"].append(c_s.std(dim=0, unbiased=False).cpu().numpy())
            chunks["p_coll_mean"].append(pc_s.mean(dim=0).cpu().numpy())
            chunks["p_coll_std"].append(pc_s.std(dim=0, unbiased=False).cpu().numpy())
            chunks["p_reach_mean"].append(pr_s.mean(dim=0).cpu().numpy())
            chunks["p_reach_std"].append(pr_s.std(dim=0, unbiased=False).cpu().numpy())
            chunks["min_clear_mean"].append(mc_s.mean(dim=0).cpu().numpy())
            chunks["min_clear_std"].append(mc_s.std(dim=0, unbiased=False).cpu().numpy())
            chunks["term_mean"].append(tm_m.cpu().numpy())

        res = {k: np.concatenate(v, axis=0) for k, v in chunks.items()}
        res["p_coll_upper"] = np.clip(res["p_coll_mean"] + k_val * res["p_coll_std"], 0.0, 1.0)
        res["p_reach_lower"] = np.clip(res["p_reach_mean"] - k_val * res["p_reach_std"], 0.0, 1.0)
        res["min_clear_lower"] = res["min_clear_mean"] - k_val * res["min_clear_std"]
        return res

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "arch": {
                "vec_dim": self.vec_dim,
                "grid_channels": self.members[0].grid_channels,
                "hidden_dim": self.members[0].hidden_dim,
                "dropout": self.members[0].dropout_rate,
                "num_members": len(self.members),
            },
            "vec_mean": [float(x) for x in self.vec_mean],
            "vec_std": [float(x) for x in self.vec_std],
            "cost_scales": [float(x) for x in self.cost_scales],
            "safety_calibration": copy.deepcopy(self.safety_calibration),
            "metadata": copy.deepcopy(self.metadata),
            "members": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.members],
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "HybridCapabilityEnsemble":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("version") != cls.VERSION:
            raise ValueError(f"不支持的混合能力模型版本：{payload.get('version')}")
        arch = payload["arch"]
        members = []
        for sd in payload["members"]:
            net = CapabilityNet(
                vec_dim=int(arch["vec_dim"]),
                grid_channels=int(arch["grid_channels"]),
                hidden_dim=int(arch["hidden_dim"]),
                dropout=float(arch.get("dropout", 0.05)),
            )
            net.load_state_dict(sd)
            members.append(net)
        return cls(
            members,
            vec_mean=np.asarray(payload["vec_mean"], dtype=np.float32),
            vec_std=np.asarray(payload["vec_std"], dtype=np.float32),
            cost_scales=np.asarray(payload["cost_scales"], dtype=np.float32),
            safety_calibration=payload.get("safety_calibration"),
            metadata=payload.get("metadata"),
            device=device,
        )


def _load_cached_hybrid(path: str, device: str) -> HybridCapabilityEnsemble:
    from runtime import project_path

    resolved = str(project_path(path).resolve())
    key = (resolved, str(device))
    cached = _HYBRID_CACHE.get(key)
    if cached is None:
        cached = HybridCapabilityEnsemble.load(resolved, device=device)
        _HYBRID_CACHE[key] = cached
    return cached


def _pick_diverse_arrival_modes(
    term_samples: np.ndarray,
    reach_probs: np.ndarray,
    k_modes: int,
) -> np.ndarray:
    """从 D_θ 生成的 K 个到达样本中选取 k_modes 个最具代表性的多样化到达状态（优先可达样本）。"""
    bsz, k_total, d_term = term_samples.shape
    k_out = max(1, min(int(k_modes), k_total))
    out = np.empty((bsz, k_out, d_term), dtype=np.float32)
    for i in range(bsz):
        valid = np.flatnonzero(reach_probs[i] >= 0.5)
        pool = valid if len(valid) >= k_out else np.argsort(-reach_probs[i])[: max(k_out, len(valid))]
        # 按到达航向角排序后等间隔取样，覆盖多峰到达方向
        angles = np.arctan2(term_samples[i, pool, 1], term_samples[i, pool, 0])
        order = pool[np.argsort(angles)]
        pick_idx = np.linspace(0, len(order) - 1, k_out).round().astype(int)
        out[i] = term_samples[i, order[pick_idx]]
    return out


DEFAULT_HYBRID_SETTINGS = {
    "strategy": "hybrid_cphi_tour",  # 或 "hybrid_mc_tour"
    "version": 1,
    "diffusion_model_path": None,
    "head_model_path": None,  # hybrid_cphi_tour 指向 HybridCapabilityEnsemble；hybrid_mc_tour 指向 Stage A CapabilityEnsemble
    "device": "cpu",
    "omega": list(DEFAULT_OMEGA),
    "num_samples": 8,
    "ddim_steps": 10,
    "arrival_modes": 4,  # hybrid_mc_tour 专用：Pass 2 边际化的到达模态数
    "sample_seed": 0,
    "grid_resolution": 2.0,
    "safety_margin": 1.0,
    "max_exact_waypoints": 8,
    "kappa": 1.0,
    "cost_kappa": 0.25,
    "collision_threshold": 0.15,
    "reach_threshold": 0.45,
    "min_clear_threshold": -0.5,
    "reach_penalty_weight": 2.0,
    "collision_penalty_weight": 1.0,
    "score_scales": [148.31, 74.58, 81320.18, 9.08, 312.97],
}


def resolve_hybrid_config(settings=None) -> dict:
    resolved = copy.deepcopy(DEFAULT_HYBRID_SETTINGS)
    if settings:
        resolved.update(copy.deepcopy(settings))
    if resolved.get("version", 1) != 1:
        raise ValueError("不支持的混合决策配置版本")
    if resolved.get("strategy") not in ("hybrid_cphi_tour", "hybrid_mc_tour"):
        raise ValueError(f"未知混合决策策略：{resolved.get('strategy')}")
    resolved["omega"] = resolve_omega(resolved.get("omega")).tolist()
    for key in ("num_samples", "ddim_steps", "arrival_modes", "max_exact_waypoints"):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{key} 必须为正整数")
    for key in ("grid_resolution",):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val) or val <= 0:
            raise ValueError(f"{key} 必须为正有限数")
    return resolved


class HybridTourSelector:
    """支持 B1 (hybrid_cphi_tour) 与 B2 (hybrid_mc_tour) 两种公平混合消融的巡回决策器。"""

    def __init__(self, config: dict):
        self.config = resolve_hybrid_config(config)
        self.strategy = self.config["strategy"]
        self.omega = resolve_omega(self.config["omega"])
        self.device = str(self.config["device"])
        self.diffusion = _load_cached_diffusion(self.config["diffusion_model_path"], self.device)
        if self.strategy == "hybrid_cphi_tour":
            self.head = _load_cached_hybrid(self.config["head_model_path"], self.device)
        else:
            self.head = _load_cached_ensemble(self.config["head_model_path"], self.device)

        self.num_samples = int(self.config["num_samples"])
        self.ddim_steps = int(self.config["ddim_steps"])
        self.arrival_modes = int(self.config["arrival_modes"])
        self.sample_seed = int(self.config["sample_seed"])
        self.kappa = float(self.config["kappa"])
        self.cost_kappa = float(self.config["cost_kappa"])
        self.collision_threshold = float(self.config["collision_threshold"])
        self.reach_threshold = float(self.config["reach_threshold"])
        self.min_clear_threshold = float(self.config["min_clear_threshold"])
        self.reach_penalty_weight = float(self.config["reach_penalty_weight"])
        self.collision_penalty_weight = float(self.config["collision_penalty_weight"])
        self.score_scales = np.maximum(
            np.asarray(self.config["score_scales"], dtype=np.float64).reshape(len(COST_METRICS)), 1e-6
        )
        self.use_astar = bool(self.diffusion.metadata.get("use_astar", True))
        self.traj_velocity_frame = str(self.diffusion.metadata.get("traj_velocity_frame", "ground"))
        self.reset()

    def reset(self):
        self.trace = []
        self._planner = None
        self._obs_sig = None
        self._geom_cache = {}
        self._pending = None
        self._counts = {
            "decision_count": 0,
            "planning_seconds": 0.0,
            "infeasible_candidates": 0,
            "fallback_count": 0,
            "infeasible_tours": 0,
        }

    def _close_previous(self, context: dict):
        if self._pending is None:
            return
        index, before = self._pending
        actual = [float(context["metrics"][m]) - before[i] for i, m in enumerate(BASE_ENV_METRICS)]
        ev = self.trace[index]
        ev["actual_costs"] = actual
        chosen = ev["chosen_index"]
        ev["actual_target_reached"] = (
            bool(np.asarray(context["visited"])[chosen]) if chosen >= 0 else bool(context.get("success", False))
        )
        self._pending = None

    def finish(self, context: dict):
        self._close_previous(context)

    def summary(self) -> dict:
        return {"strategy": self.strategy, "omega": self.omega.tolist(), **self._counts}

    def _pair_geom(self, a: np.ndarray, b: np.ndarray, obstacles, map_size, boat_radius: float):
        key = ((round(float(a[0]), 4), round(float(a[1]), 4)), (round(float(b[0]), 4), round(float(b[1]), 4)))
        cached = self._geom_cache.get(key)
        if cached is not None:
            return cached
        if not self.use_astar:
            gr = build_corridor_grid(a, b, obstacles, map_size, boat_radius, None, use_astar=False)
            self._geom_cache[key] = (None, gr)
            return None, gr
        rp = self._planner.path(a, b)
        gr = build_corridor_grid(a, b, obstacles, map_size, boat_radius, rp, use_astar=True)
        self._geom_cache[key] = (rp, gr)
        return rp, gr

    def _score_from_pred(self, pred: dict[str, np.ndarray], ref_feasible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = list(OMEGA_INDICES)
        scales = self.score_scales[idx][None, :]
        c_pess = (pred["cost_mean"][:, idx] + self.cost_kappa * pred["cost_std"][:, idx]) / scales
        pref_score = c_pess @ self.omega

        p_reach = np.clip(pred["p_reach_lower"], 1e-3, 1.0)
        p_safe = np.clip(1.0 - pred["p_coll_upper"], 1e-3, 1.0)
        risk_score = (
            self.reach_penalty_weight * (-np.log(p_reach))
            + self.collision_penalty_weight * (-np.log(p_safe))
        )
        total_score = (pref_score + risk_score).astype(np.float64)
        viol = (
            (ref_feasible < 0.5).astype(np.int32)
            + (pred["p_coll_upper"] > self.collision_threshold).astype(np.int32)
            + (pred["p_reach_lower"] < self.reach_threshold).astype(np.int32)
            + (pred["min_clear_lower"] < self.min_clear_threshold).astype(np.int32)
        )
        return viol, total_score

    def _predict_batch(self, vecs: np.ndarray, grids: np.ndarray, seed: int) -> tuple[dict[str, np.ndarray], dict | None]:
        if self.strategy == "hybrid_cphi_tour":
            diff_out = extract_diffusion_dist_features(
                self.diffusion, vecs, grids, num_samples=self.num_samples, ddim_steps=self.ddim_steps, seed=seed
            )
            aug = np.concatenate([vecs, diff_out["traj_feat"]], axis=1)
            pred = self.head.predict(aug, grids, kappa=self.kappa)
            return pred, diff_out
        else:
            pred = self.head.predict(vecs, grids, kappa=self.kappa)
            return pred, None

    def __call__(self, context: dict) -> int:
        started = perf_counter()
        remaining = sorted(int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0))
        if len(remaining) > self.config["max_exact_waypoints"]:
            raise ValueError("混合精确巡回剩余途径点超过上限")
        self._close_previous(context)
        obstacles = context["obstacles"]
        obs_sig = obstacles_signature(obstacles)
        if obs_sig != self._obs_sig:
            self._geom_cache.clear()
            self._planner = None
            self._obs_sig = obs_sig
        if self.use_astar and self._planner is None:
            self._planner = ReferencePlanner(
                context, self.config["grid_resolution"], self.config["safety_margin"]
            )
        map_size = np.asarray(context["map_size"], dtype=np.float64)
        boat_r = float(context["boat_radius"])
        current = np.asarray(context["current"], dtype=np.float64).reshape(2)
        pos0 = np.asarray(context["position"], dtype=np.float64).reshape(2)
        points = np.asarray(context["waypoints"], dtype=np.float64).reshape(-1, 2)
        goal_pos = np.asarray(context["goal"], dtype=np.float64).reshape(2)

        m = len(remaining)
        call_seed = self.sample_seed + self._counts["decision_count"] * 31

        if m == 0:
            rp, gr = self._pair_geom(pos0, goal_pos, obstacles, map_size, boat_r)
            vec = extract_leg_vector(context, goal_pos, obstacles, map_size, boat_r, rp, use_astar=self.use_astar)
            pred, _ = self._predict_batch(vec[None, :], gr[None, :], call_seed)
            viol, score = self._score_from_pred(pred, np.array([1.0 if (not self.use_astar or rp is not None) else 0.0]))
            elapsed = perf_counter() - started
            event = {
                "chosen_index": -1,
                "planned_sequence": [-1],
                "planning_seconds": elapsed,
                "fallback_reason": None,
                "costs": pred["cost_mean"][0].tolist(),
                "score": float(score[0]),
                "tour_score": float(score[0]),
                "tour_violations": int(viol[0]),
                "infeasible_candidates": int(viol[0] > 0),
                "step_count": int(context["step_count"]),
                "forced_goal": True,
            }
            self.trace.append(event)
            self._pending = (len(self.trace) - 1, [float(context["metrics"][k]) for k in BASE_ENV_METRICS])
            self._counts["decision_count"] += 1
            self._counts["planning_seconds"] += elapsed
            self._counts["infeasible_candidates"] += int(viol[0] > 0)
            return -1

        rem_pts = [points[i] for i in remaining]

        # ---- Pass 1 ----
        p1_vecs, p1_grids, p1_feas = [], [], []
        for j in range(m):
            rp, gr = self._pair_geom(pos0, rem_pts[j], obstacles, map_size, boat_r)
            p1_vecs.append(extract_leg_vector(context, rem_pts[j], obstacles, map_size, boat_r, rp, use_astar=self.use_astar))
            p1_grids.append(gr)
            p1_feas.append(1.0 if (not self.use_astar or rp is not None) else 0.0)

        pair_indices: list[tuple[int, int]] = []
        if m >= 2:
            for i in range(m):
                for j in range(m):
                    if i == j:
                        continue
                    rp, gr = self._pair_geom(rem_pts[i], rem_pts[j], obstacles, map_size, boat_r)
                    st_i = _canonical_state(rem_pts[i], rp, rem_pts[j], current)
                    p1_vecs.append(extract_leg_vector(st_i, rem_pts[j], obstacles, map_size, boat_r, rp, use_astar=self.use_astar))
                    p1_grids.append(gr)
                    p1_feas.append(1.0 if (not self.use_astar or rp is not None) else 0.0)
                    pair_indices.append((i, j))

        p1_vecs_arr = np.stack(p1_vecs, axis=0)
        p1_grids_arr = np.stack(p1_grids, axis=0)
        p1_pred, p1_diff = self._predict_batch(p1_vecs_arr, p1_grids_arr, call_seed)
        p1_viol, p1_score = self._score_from_pred(p1_pred, np.asarray(p1_feas, dtype=np.float32))

        first_edges = [(int(p1_viol[j]), float(p1_score[j])) for j in range(m)]
        bad_candidates = sum(v > 0 for v, _ in first_edges)

        fallback = None
        infeasible_tours = 0

        if m == 1:
            chosen = remaining[0]
            planned = [chosen, -1]
            tour_viol, tour_score = first_edges[0]
            if tour_viol > 0:
                fallback = "min_risk_candidate"
        else:
            sentinel = m
            if self.strategy == "hybrid_cphi_tour":
                # B1：使用 C_φ 校准预测的到达状态（单模态），Pass 2 用同一 D_θ + C_φ 评估全部二阶边
                arrival_states: dict[tuple[int, int], dict] = {}
                for j in range(m):
                    arrival_states[(sentinel, j)] = decode_terminal_state(
                        pos0, rem_pts[j], p1_pred["term_mean"][j], current
                    )
                for offset, (i, j) in enumerate(pair_indices, start=m):
                    arrival_states[(i, j)] = decode_terminal_state(
                        rem_pts[i], rem_pts[j], p1_pred["term_mean"][offset], current
                    )

                p2_keys, p2_vecs, p2_grids, p2_feas = [], [], [], []
                for (prev, curr), st_curr in arrival_states.items():
                    pos_c = rem_pts[curr]
                    for nxt in range(m):
                        if nxt == curr or nxt == prev:
                            continue
                        rp, gr = self._pair_geom(pos_c, rem_pts[nxt], obstacles, map_size, boat_r)
                        p2_vecs.append(extract_leg_vector(st_curr, rem_pts[nxt], obstacles, map_size, boat_r, rp, use_astar=self.use_astar))
                        p2_grids.append(gr)
                        p2_feas.append(1.0 if (not self.use_astar or rp is not None) else 0.0)
                        p2_keys.append((prev, curr, nxt))
                    rp_g, gr_g = self._pair_geom(pos_c, goal_pos, obstacles, map_size, boat_r)
                    p2_vecs.append(extract_leg_vector(st_curr, goal_pos, obstacles, map_size, boat_r, rp_g, use_astar=self.use_astar))
                    p2_grids.append(gr_g)
                    p2_feas.append(1.0 if (not self.use_astar or rp_g is not None) else 0.0)
                    p2_keys.append((prev, curr, sentinel))

                p2_pred, _ = self._predict_batch(
                    np.stack(p2_vecs, axis=0), np.stack(p2_grids, axis=0), call_seed + 17
                )
                p2_viol, p2_score = self._score_from_pred(p2_pred, np.asarray(p2_feas, dtype=np.float32))
                trans_edges = {key: (int(p2_viol[idx]), float(p2_score[idx])) for idx, key in enumerate(p2_keys)}
            else:
                # B2：Pass 1 用 D_θ 为每条入边采样 K_arr 个多样化到达模态，Pass 2 用阶段 A 校准头对多模态到达求期望与尾部风险！
                diff_p1 = extract_diffusion_dist_features(
                    self.diffusion,
                    p1_vecs_arr,
                    p1_grids_arr,
                    num_samples=self.num_samples,
                    ddim_steps=self.ddim_steps,
                    seed=call_seed,
                )
                k_arr = self.arrival_modes
                arr_modes = _pick_diverse_arrival_modes(
                    diff_p1["term_samples"], diff_p1["reach_prob_samples"], k_arr
                )  # (N_p1, k_arr, 7)

                arrival_mode_states: dict[tuple[int, int], list[dict]] = {}
                for j in range(m):
                    arrival_mode_states[(sentinel, j)] = [
                        decode_terminal_state(
                            pos0, rem_pts[j], arr_modes[j, km], current, velocity_frame=self.traj_velocity_frame
                        )
                        for km in range(k_arr)
                    ]
                for offset, (i, j) in enumerate(pair_indices, start=m):
                    arrival_mode_states[(i, j)] = [
                        decode_terminal_state(
                            rem_pts[i], rem_pts[j], arr_modes[offset, km], current, velocity_frame=self.traj_velocity_frame
                        )
                        for km in range(k_arr)
                    ]

                p2_keys, p2_vecs, p2_grids, p2_feas = [], [], [], []
                for (prev, curr), mode_list in arrival_mode_states.items():
                    pos_c = rem_pts[curr]
                    for nxt in range(m):
                        if nxt == curr or nxt == prev:
                            continue
                        rp, gr = self._pair_geom(pos_c, rem_pts[nxt], obstacles, map_size, boat_r)
                        feas_flag = 1.0 if (not self.use_astar or rp is not None) else 0.0
                        for st_m in mode_list:
                            p2_vecs.append(extract_leg_vector(st_m, rem_pts[nxt], obstacles, map_size, boat_r, rp, use_astar=self.use_astar))
                            p2_grids.append(gr)
                            p2_feas.append(feas_flag)
                        p2_keys.append((prev, curr, nxt))
                    rp_g, gr_g = self._pair_geom(pos_c, goal_pos, obstacles, map_size, boat_r)
                    feas_g = 1.0 if (not self.use_astar or rp_g is not None) else 0.0
                    for st_m in mode_list:
                        p2_vecs.append(extract_leg_vector(st_m, goal_pos, obstacles, map_size, boat_r, rp_g, use_astar=self.use_astar))
                        p2_grids.append(gr_g)
                        p2_feas.append(feas_g)
                    p2_keys.append((prev, curr, sentinel))

                p2_pred_all = self.head.predict(
                    np.stack(p2_vecs, axis=0), np.stack(p2_grids, axis=0), kappa=self.kappa
                )
                n_edges = len(p2_keys)
                # 跨 k_arr 个到达模态边际化：代价/风险取期望，碰撞取均+0.5*标准差，最小净空取均值
                agg_pred = {
                    "cost_mean": p2_pred_all["cost_mean"].reshape(n_edges, k_arr, -1).mean(axis=1),
                    "cost_std": np.sqrt(
                        (p2_pred_all["cost_std"].reshape(n_edges, k_arr, -1) ** 2).mean(axis=1)
                        + p2_pred_all["cost_mean"].reshape(n_edges, k_arr, -1).var(axis=1)
                    ),
                    "p_coll_upper": p2_pred_all["p_coll_upper"].reshape(n_edges, k_arr).mean(axis=1),
                    "p_reach_lower": p2_pred_all["p_reach_lower"].reshape(n_edges, k_arr).mean(axis=1),
                    "min_clear_lower": p2_pred_all["min_clear_lower"].reshape(n_edges, k_arr).mean(axis=1),
                }
                feas_edges = np.asarray(p2_feas, dtype=np.float32).reshape(n_edges, k_arr)[:, 0]
                p2_viol, p2_score = self._score_from_pred(agg_pred, feas_edges)
                trans_edges = {key: (int(p2_viol[idx]), float(p2_score[idx])) for idx, key in enumerate(p2_keys)}

            best_j, seq_local, (tour_viol, tour_score), _ = solve_second_order_tour_dp(m, first_edges, trans_edges)
            chosen = remaining[best_j]
            planned = [(-1 if idx == sentinel else remaining[idx]) for idx in seq_local]
            if tour_viol > 0:
                fallback = "min_risk_tour"
                infeasible_tours = 1

        chosen_local = remaining.index(chosen)
        elapsed = perf_counter() - started
        event = {
            "chosen_index": int(chosen),
            "planned_sequence": planned,
            "planning_seconds": elapsed,
            "fallback_reason": fallback,
            "costs": p1_pred["cost_mean"][chosen_local].tolist(),
            "score": float(first_edges[chosen_local][1]),
            "tour_score": float(tour_score),
            "tour_violations": int(tour_viol),
            "infeasible_candidates": int(bad_candidates),
            "infeasible_tours": int(infeasible_tours),
            "step_count": int(context["step_count"]),
            "forced_goal": False,
        }
        self.trace.append(event)
        self._pending = (len(self.trace) - 1, [float(context["metrics"][k]) for k in BASE_ENV_METRICS])
        self._counts["decision_count"] += 1
        self._counts["planning_seconds"] += elapsed
        self._counts["infeasible_candidates"] += int(bad_candidates)
        self._counts["infeasible_tours"] += int(infeasible_tours)
        self._counts["fallback_count"] += int(fallback is not None)
        return int(chosen)
