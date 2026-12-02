"""阶段 D 细粒度在线周期三元协同进化训练器（π_a ↔ C_ψ ↔ π_H）。

核心机制：
1. 三元同环在线协同（Tri-Level In-Loop Co-Evolution）：
   - 底层 TD3 控制器 π_a^(g) 在环境子进程中执行连续推进器控制；
   - 中层 5 成员能力集成模型 C_ψ^(g) 提供二阶状态感知的 5 维航段代价、不确定性、碰撞/可达风险与末态预测；
   - 高层边偏置图注意力指针网络 π_H^(g) 在二阶能力超图上引导在线序列规划（PointerTourSelector）；
2. 双向闭环反馈耦合（Bidirectional Coupling）：
   - 自顶向下（Top-Down）：
     a) π_H^(g) + C_ψ^(g) 在线驱动每个途径点到达时刻的二阶闭环重规划；
     b) 能力基线自超越奖励（Capability-Baseline Outperformance Bonus）：每当 π_a 完成一段航段，
        将真实 5 维航段代价与该航段出发时刻 C_ψ^(g) 的预测基线对比，对无碰撞超越自身能力基线的执行给予有界正向激励；
   - 自底向上（Bottom-Up）：
     a) 子进程在每次航段切换与回合结束时实时切片真实物理轨迹，提取在线航段样本流与决策快照流回传主进程；
     b) 每 ΔT 步（默认 50,000 步，50 万步共 10 代）自动触发一代三元协同进化：
        量化演进前能力漂移 -> 增量更新能力集成 C_ψ^(g) 并重标定 Conformal 阈值 ->
        基于新 C_ψ^(g) 刷新多尺度二阶能力超图并增量更新指针网络 π_H^(g) ->
        保存代际三元快照并热广播回全部并行环境子进程。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing
from multiprocessing.connection import wait as wait_conns
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from Decision.capability.features import (
    COST_METRICS,
    SAFETY_MARGIN_D0,
    build_corridor_grid,
    compute_leg_safety,
    compute_leg_safety_from_runtime,
    decode_terminal_state,
    encode_terminal_state,
    extract_leg_features,
    extract_leg_vector,
    resolve_omega,
)
from Decision.capability.model import CapabilityEnsemble
from Decision.capability.train import (
    _batch_loss as _cap_batch_loss,
    _compute_train_stats,
    _make_loader as _make_cap_loader,
    _roc_auc,
    _spearman_corr,
)
from Decision.capability_selector import _ENSEMBLE_CACHE
from Decision.geometry import ReferencePlanner, obstacles_signature
from Decision.pointer.graph import (
    EDGE_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    NODE_FEAT_DIM,
    build_capability_graph,
    solve_expert_on_graph,
)
from Decision.pointer.model import CapabilityPointerNet
from Decision.pointer.train import _evaluate_on_split as _eval_pointer_split, _sample_preference
from Decision.pointer_selector import _POINTER_CACHE, PointerTourSelector
from Env.env import USVEnv
from Env.rewards import compute_learning_reward, resolve_learning_reward
from evaluator import evaluate_suite
from experiments.configuration import (
    CAPABILITY_EXPERIMENTS,
    FINETUNE_MODES,
    load_experiment_config,
    resolve_selection_reference,
)
from experiments.scenes import load_or_create_suite
from runtime import (
    build_env,
    create_agent,
    create_encoder,
    initialize_pretrained,
    load_checkpoint,
    project_path,
    resolve_decision_config,
    resolve_device,
    seed_everything,
    smoke_config,
    timestamp,
    write_json,
    write_scalars,
)
from trainer import LossWindow, validation_score


DEFAULT_COEVO_SETTINGS = {
    "enabled": True,
    "sync_interval_steps": 50000,
    "anchor_dataset_path": "Results/capability_stage_d/capability_r1/dataset/legs_dataset.npz",
    "max_online_legs": 4096,
    "max_anchor_train_samples": 2048,
    "min_online_legs_for_sync": 64,
    "online_oversample_ratio": 0.50,
    "cap_update_epochs": 12,
    "cap_batch_size": 128,
    "cap_lr": 3e-4,
    "ptr_update_epochs": 16,
    "ptr_init_epochs": 35,
    "ptr_batch_size": 64,
    "ptr_lr": 5e-4,
    "ptr_scales_n": [6, 8, 10, 12, 15],
    "ptr_anchor_scenes_per_scale": 28,
    "ptr_max_online_contexts": 96,
    "ptr_seed_base": 94000,
    "outperformance_bonus_weight": 2.0,
    "outperformance_metric_weights": [0.25, 0.25, 0.25, 0.15, 0.10],
    "collision_bonus_penalty": -1.0,
}


def resolve_coevo_settings(raw: dict | None = None, *, is_smoke: bool = False) -> dict:
    """校验并冻结细粒度在线协同进化超参数。"""
    cfg = copy.deepcopy(DEFAULT_COEVO_SETTINGS)
    if raw:
        cfg.update(copy.deepcopy(raw))
    cfg["sync_interval_steps"] = max(16, int(cfg["sync_interval_steps"]))
    cfg["max_online_legs"] = max(64, int(cfg["max_online_legs"]))
    cfg["min_online_legs_for_sync"] = max(8, int(cfg["min_online_legs_for_sync"]))
    cfg["cap_update_epochs"] = max(1, int(cfg["cap_update_epochs"]))
    cfg["ptr_update_epochs"] = max(1, int(cfg["ptr_update_epochs"]))
    cfg["ptr_init_epochs"] = max(1, int(cfg["ptr_init_epochs"]))
    cfg["outperformance_bonus_weight"] = float(cfg["outperformance_bonus_weight"])
    mw = np.asarray(cfg["outperformance_metric_weights"], dtype=np.float64).reshape(5)
    cfg["outperformance_metric_weights"] = (mw / max(float(mw.sum()), 1e-8)).tolist()
    if is_smoke:
        cfg["sync_interval_steps"] = 64
        cfg["min_online_legs_for_sync"] = 2
        cfg["max_anchor_train_samples"] = 48
        cfg["cap_update_epochs"] = 2
        cfg["ptr_update_epochs"] = 2
        cfg["ptr_init_epochs"] = 2
        cfg["ptr_scales_n"] = [6, 8]
        cfg["ptr_anchor_scenes_per_scale"] = 2
        cfg["ptr_max_online_contexts"] = 6
    return cfg


class _RemoteEnsembleProxy:
    """子进程内只读能力集成代理：将 predict 请求通过管道转发至主进程 GPU。"""

    def __init__(self, conn, safety_calibration: dict, metadata: dict, cost_scales: np.ndarray):
        self._conn = conn
        self.safety_calibration = copy.deepcopy(safety_calibration)
        self.metadata = copy.deepcopy(metadata)
        self.cost_scales = np.asarray(cost_scales, dtype=np.float32)

    def update_meta(self, safety_calibration: dict, metadata: dict, cost_scales: np.ndarray):
        self.safety_calibration = copy.deepcopy(safety_calibration)
        self.metadata = copy.deepcopy(metadata)
        self.cost_scales = np.asarray(cost_scales, dtype=np.float32)

    def predict(
        self,
        vec_batch: np.ndarray,
        grid_batch: np.ndarray,
        *,
        kappa: float | None = None,
        batch_size: int = 1024,
    ) -> dict[str, np.ndarray]:
        self._conn.send(
            (
                "predict_cap",
                np.asarray(vec_batch, dtype=np.float32),
                np.asarray(grid_batch, dtype=np.float32),
                None if kappa is None else float(kappa),
            )
        )
        return self._conn.recv()


class _RemotePointerProxy:
    """子进程内只读指针网络代理：将 CapabilityGraph 指针推理转发至主进程 GPU。"""

    def __init__(self, conn):
        self._conn = conn

    def predict_graph(self, graph) -> dict[str, np.ndarray]:
        if graph.m == 0:
            return {
                "logits": np.zeros((0,), dtype=np.float64),
                "log_probs": np.zeros((0,), dtype=np.float64),
                "probs": np.zeros((0,), dtype=np.float64),
                "q_delta": np.zeros((0,), dtype=np.float64),
            }
        self._conn.send(
            (
                "predict_ptr",
                np.asarray(graph.node_feats, dtype=np.float32),
                np.asarray(graph.edge_feats, dtype=np.float32),
                np.asarray(graph.global_feats, dtype=np.float32),
            )
        )
        return self._conn.recv()


def _assign_episode_split(episode_id: int) -> int:
    """按回合唯一标识永久确定性分配 0=train (73%) / 1=val (12%) / 2=cal (15%)，杜绝跨代重划分与同回合拆分。"""
    bucket = int(((int(episode_id) * 2654435761) >> 16) % 100)
    if bucket < 12:
        return 1
    if bucket < 27:
        return 2
    return 0


class OnlineLegBuffer:
    """混合管理锚定离线航段（含困难单航段负样本）与在线滑动窗口航段，永久保持回合级 train/val/cal 划分。"""

    FIELDS = ("vec", "grid", "costs", "min_clear", "collision", "reached", "valid_reach", "term")

    def __init__(self, anchor_path: Path | None, max_online: int = 4096):
        self.max_online = int(max_online)
        self.online_records: list[dict[str, np.ndarray]] = []
        self.recent_window_records: list[dict[str, np.ndarray]] = []
        self.episode_splits: dict[int, int] = {}
        self.total_pushed = 0

        self.anchor_data: dict[str, np.ndarray] | None = None
        self.anchor_train_idx = np.zeros((0,), dtype=np.int64)
        self.anchor_val_idx = np.zeros((0,), dtype=np.int64)
        self.anchor_cal_idx = np.zeros((0,), dtype=np.int64)

        if anchor_path is not None and anchor_path.is_file():
            raw = np.load(anchor_path)
            self.anchor_data = {k: raw[k] for k in self.FIELDS if k in raw.files}
            splits = raw["split"]
            self.anchor_train_idx = np.flatnonzero(splits == 0)
            self.anchor_val_idx = np.flatnonzero(splits == 1)
            self.anchor_cal_idx = np.flatnonzero(splits == 2)

    def push_many(self, legs: list[dict]):
        for rec in legs:
            ep_id = int(rec.get("episode_id", self.total_pushed))
            if ep_id not in self.episode_splits:
                self.episode_splits[ep_id] = _assign_episode_split(ep_id)
            split_id = self.episode_splits[ep_id]
            cleaned = {
                "vec": np.asarray(rec["vec"], dtype=np.float32),
                "grid": np.asarray(rec["grid"], dtype=np.float32),
                "costs": np.asarray(rec["costs"], dtype=np.float32),
                "min_clear": np.float32(rec["min_clear"]),
                "collision": np.uint8(rec["collision"]),
                "reached": np.uint8(rec["reached"]),
                "valid_reach": np.uint8(rec["valid_reach"]),
                "term": np.asarray(rec["term"], dtype=np.float32),
                "episode_id": np.int64(ep_id),
                "controller_gen": np.int32(rec.get("controller_gen", 0)),
                "split": np.uint8(split_id),
            }
            self.online_records.append(cleaned)
            self.recent_window_records.append(cleaned)
            self.total_pushed += 1
        if len(self.online_records) > self.max_online:
            self.online_records = self.online_records[-self.max_online :]

    def pack_records(self, records: list[dict]) -> dict[str, np.ndarray] | None:
        if not records:
            return None
        return {
            "vec": np.stack([r["vec"] for r in records], axis=0).astype(np.float32),
            "grid": np.stack([r["grid"] for r in records], axis=0).astype(np.float32),
            "costs": np.stack([r["costs"] for r in records], axis=0).astype(np.float32),
            "min_clear": np.asarray([r["min_clear"] for r in records], dtype=np.float32),
            "collision": np.asarray([r["collision"] for r in records], dtype=np.uint8),
            "reached": np.asarray([r["reached"] for r in records], dtype=np.uint8),
            "valid_reach": np.asarray([r["valid_reach"] for r in records], dtype=np.uint8),
            "term": np.stack([r["term"] for r in records], axis=0).astype(np.float32),
            "episode_id": np.asarray([r.get("episode_id", i) for i, r in enumerate(records)], dtype=np.int64),
            "controller_gen": np.asarray([r.get("controller_gen", 0) for r in records], dtype=np.int32),
            "split": np.asarray([r.get("split", 0) for r in records], dtype=np.uint8),
        }

    def clear_recent_window(self):
        self.recent_window_records = []


class CachedSceneGeometry:
    """缓存单个场景的上下文及预计算走廊栅格（支持 use_astar=True/False），支持新能力模型零重复搜索重构超图。"""

    def __init__(self, base_ctx: dict, *, use_astar: bool = True):
        self.base_ctx = copy.deepcopy(base_ctx)
        self.use_astar = bool(use_astar)
        self.planner = ReferencePlanner(self.base_ctx, 2.0, 1.0) if self.use_astar else None
        self.obstacles = self.base_ctx["obstacles"]
        self.map_size = np.asarray(self.base_ctx["map_size"], dtype=np.float64)
        self.boat_r = float(self.base_ctx["boat_radius"])
        self.geom_cache: dict[tuple[tuple[float, float], tuple[float, float]], tuple[np.ndarray | None, np.ndarray]] = {}

    def pair_geom(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
        ka = (round(float(a[0]), 4), round(float(a[1]), 4))
        kb = (round(float(b[0]), 4), round(float(b[1]), 4))
        key = (ka, kb)
        cached = self.geom_cache.get(key)
        if cached is not None:
            return cached
        if not self.use_astar:
            gr = build_corridor_grid(a, b, self.obstacles, self.map_size, self.boat_r, None, use_astar=False)
            self.geom_cache[key] = (None, gr)
            return None, gr
        rev = self.geom_cache.get((kb, ka))
        if rev is not None:
            rev_rp = rev[0]
            rp = None if rev_rp is None else rev_rp[::-1].copy()
        else:
            rp = self.planner.path(a, b)
        gr = build_corridor_grid(a, b, self.obstacles, self.map_size, self.boat_r, rp, use_astar=True)
        self.geom_cache[key] = (rp, gr)
        return rp, gr


class OnlineHypergraphMentor:
    """管理多尺度锚定场景与在线真实巡航状态，随 C_ψ^(g) 演化刷新二阶专家图数据并增量更新 π_H^(g)。"""

    def __init__(
        self,
        scales_n: list[int],
        scenes_per_scale: int,
        start_seed: int,
        max_online_contexts: int,
        j_base_scales: list[float],
        *,
        use_astar: bool = True,
        planning_score_scales: list[float] | None = None,
    ):
        self.scales_n = [int(n) for n in scales_n]
        self.max_m = max(max(self.scales_n), 8)
        self.scenes_per_scale = int(scenes_per_scale)
        self.start_seed = int(start_seed)
        self.max_online_contexts = int(max_online_contexts)
        self.j_base_scales = [float(x) for x in j_base_scales]
        self.use_astar = bool(use_astar)
        self.planning_score_scales = (
            [float(x) for x in planning_score_scales] if planning_score_scales is not None else None
        )

        self.anchor_scenes: list[tuple[CachedSceneGeometry, int]] = []
        self.online_contexts: list[tuple[dict, int]] = []
        self._online_ctx_counter = 0
        self._init_anchor_scenes()

    def _init_anchor_scenes(self):
        for s_idx, n_wp in enumerate(self.scales_n):
            env = USVEnv(
                num_waypoints=int(n_wp),
                num_obstacles=20,
                num_vortices=8,
                closed_loop=True,
                target_selection="nearest_on_reach",
            )
            try:
                for ep in range(self.scenes_per_scale):
                    scene_seed = int(self.start_seed + s_idx * 2000 + ep)
                    env.reset(seed=scene_seed)
                    split = 1 if (ep % 10 >= 8) else 0
                    cached_scene = CachedSceneGeometry(env.decision_context(), use_astar=self.use_astar)
                    self.anchor_scenes.append((cached_scene, split))
            finally:
                env.close()

    def push_online_contexts(self, ctx_list: list[dict]):
        for ctx in ctx_list:
            rem = np.flatnonzero(np.asarray(ctx["visited"]) == 0)
            if 2 <= len(rem) <= self.max_m:
                ep_id = int(ctx.get("_episode_id", self._online_ctx_counter))
                self._online_ctx_counter += 1
                # 按回合 ID 永久确定性分配在线图上下文的 train/val（~15% val），跨代不重划分
                split_flag = 1 if _assign_episode_split(ep_id) == 1 else 0
                self.online_contexts.append((copy.deepcopy(ctx), split_flag))
        if len(self.online_contexts) > self.max_online_contexts:
            self.online_contexts = self.online_contexts[-self.max_online_contexts :]

    def build_generation_graph_dataset(
        self,
        ensemble: CapabilityEnsemble,
        seed: int,
    ) -> dict[str, np.ndarray]:
        """用当前代 C_ψ^(g) 刷新全部多尺度锚定场景与在线真实状态的二阶专家图标签（固定规划评分尺度）。"""
        rng = np.random.default_rng(seed)
        fixed_scales = (
            self.planning_score_scales
            if self.planning_score_scales is not None
            else list(
                ensemble.metadata.get(
                    "planning_score_scales",
                    ensemble.metadata.get("cost_means", [105.0, 36.0, 62000.0, 1.1, 220.0]),
                )
            )
        )
        j_scales = list(self.j_base_scales) + [float(fixed_scales[4])]
        use_astar = bool(ensemble.metadata.get("use_astar", self.use_astar))
        max_m = self.max_m

        node_list, edge_list, glob_list, mask_list = [], [], [], []
        m_list, target_idx_list, q_delta_list = [], [], []
        first_viol_list, first_score_list, nn_idx_list, split_list = [], [], [], []

        def pack_sample(g, ctx_curr, bf: int, b_by_f: dict, split_flag: int):
            m = g.m
            if m < 2:
                return
            nf_pad = np.zeros((max_m, NODE_FEAT_DIM), dtype=np.float32)
            ef_pad = np.zeros((max_m, max_m, EDGE_FEAT_DIM), dtype=np.float32)
            mk_pad = np.zeros((max_m,), dtype=np.float32)
            qd_pad = np.zeros((max_m,), dtype=np.float32)
            fv_pad = np.full((max_m,), 99, dtype=np.int32)
            fs_pad = np.full((max_m,), 1e6, dtype=np.float32)

            nf_pad[:m] = g.node_feats
            ef_pad[:m, :m] = g.edge_feats
            mk_pad[:m] = 1.0
            fv_pad[:m] = g.first_viol
            fs_pad[:m] = g.first_score.astype(np.float32)

            viols_arr = np.array([float(b_by_f[j][0]) for j in range(m)], dtype=np.float64)
            scores_arr = np.array([float(b_by_f[j][1]) for j in range(m)], dtype=np.float64)
            score_span = float(np.max(scores_arr) - np.min(scores_arr)) if m > 1 else 0.0
            viol_penalty = max(25.0, score_span + 5.0)
            q_raw = scores_arr + viol_penalty * viols_arr
            q_min = float(np.min(q_raw))
            qd_pad[:m] = (q_raw - q_min).astype(np.float32)

            pts = np.asarray(ctx_curr["waypoints"], dtype=np.float64)[g.remaining]
            pos = np.asarray(ctx_curr["position"], dtype=np.float64)
            nn_local = int(np.argmin(np.linalg.norm(pts - pos[None, :], axis=1)))

            node_list.append(nf_pad)
            edge_list.append(ef_pad)
            glob_list.append(g.global_feats)
            mask_list.append(mk_pad)
            m_list.append(int(m))
            target_idx_list.append(int(bf))
            q_delta_list.append(qd_pad)
            first_viol_list.append(fv_pad)
            first_score_list.append(fs_pad)
            nn_idx_list.append(nn_local)
            split_list.append(int(split_flag))

        # 1. 多尺度锚定场景（复用已缓存走廊，无重复搜索）
        for cached_scene, split in self.anchor_scenes:
            base_ctx = cached_scene.base_ctx
            omega, mw, sc = _sample_preference(rng, fixed_scales, j_scales)
            g0 = build_capability_graph(
                base_ctx,
                ensemble,
                cached_scene.pair_geom,
                omega=omega,
                score_scales=sc,
                metric_weights=mw,
                include_second_order=True,
            )
            bf0, planned0, _, bbf0 = solve_expert_on_graph(
                g0, exact_limit=7, beam_width=8, suffix_dp_threshold=5
            )
            pack_sample(g0, base_ctx, bf0, bbf0, split)

            # 沿专家轨迹逐步推演到 1 个中途跨航段状态（保证每步前驱状态与几何走廊起点严格一致）
            seq_wp = [g0.remaining[idx] for idx in planned0[:-1]]
            if len(seq_wp) >= 4:
                k_target = int(rng.integers(1, len(seq_wp) - 1))
                points_all = np.asarray(base_ctx["waypoints"], dtype=np.float64)
                current_loc = np.asarray(base_ctx["current"], dtype=np.float64)
                st_roll = copy.deepcopy(base_ctx)
                for k_step in range(1, k_target + 1):
                    prev_pos = np.asarray(st_roll["position"], dtype=np.float64)
                    curr_wp = seq_wp[k_step - 1]
                    curr_pos = points_all[curr_wp]
                    rp_prev, gr_prev = cached_scene.pair_geom(prev_pos, curr_pos)
                    vec_prev = extract_leg_vector(
                        st_roll,
                        curr_pos,
                        cached_scene.obstacles,
                        cached_scene.map_size,
                        cached_scene.boat_r,
                        rp_prev,
                        use_astar=use_astar,
                    )
                    pred_prev = ensemble.predict(vec_prev[None, :], gr_prev[None, :], kappa=1.0)
                    st_roll = decode_terminal_state(prev_pos, curr_pos, pred_prev["term_mean"][0], current_loc)

                visited_mid = np.zeros(len(points_all), dtype=np.int8)
                for v_wp in seq_wp[:k_target]:
                    visited_mid[v_wp] = 1
                ctx_mid = {
                    **base_ctx,
                    **st_roll,
                    "visited": visited_mid,
                    "step_count": int(k_target * 70),
                }
                omega_m, mw_m, sc_m = _sample_preference(rng, fixed_scales, j_scales)
                g_mid = build_capability_graph(
                    ctx_mid,
                    ensemble,
                    cached_scene.pair_geom,
                    omega=omega_m,
                    score_scales=sc_m,
                    metric_weights=mw_m,
                    include_second_order=True,
                )
                if g_mid.m >= 2:
                    bf_m, _, _, bbf_m = solve_expert_on_graph(
                        g_mid, exact_limit=7, beam_width=8, suffix_dp_threshold=5
                    )
                    pack_sample(g_mid, ctx_mid, bf_m, bbf_m, split)

        # 2. 在线真实巡航决策上下文（永久固定 train/val 划分）
        for o_ctx, split_o in self.online_contexts:
            temp_geom = CachedSceneGeometry(o_ctx, use_astar=use_astar)
            omega_o, mw_o, sc_o = _sample_preference(rng, fixed_scales, j_scales)
            g_o = build_capability_graph(
                o_ctx,
                ensemble,
                temp_geom.pair_geom,
                omega=omega_o,
                score_scales=sc_o,
                metric_weights=mw_o,
                include_second_order=True,
            )
            if g_o.m >= 2:
                bf_o, _, _, bbf_o = solve_expert_on_graph(
                    g_o, exact_limit=7, beam_width=8, suffix_dp_threshold=5
                )
                pack_sample(g_o, o_ctx, bf_o, bbf_o, split_o)

        return {
            "node_feats": np.stack(node_list, axis=0),
            "edge_feats": np.stack(edge_list, axis=0),
            "global_feats": np.stack(glob_list, axis=0),
            "mask": np.stack(mask_list, axis=0),
            "m": np.asarray(m_list, dtype=np.int32),
            "target_idx": np.asarray(target_idx_list, dtype=np.int64),
            "q_delta": np.stack(q_delta_list, axis=0),
            "first_viol": np.stack(first_viol_list, axis=0),
            "first_score": np.stack(first_score_list, axis=0),
            "nn_idx": np.asarray(nn_idx_list, dtype=np.int64),
            "split": np.asarray(split_list, dtype=np.int32),
        }


def _incremental_update_capability(
    ensemble: CapabilityEnsemble,
    leg_buffer: OnlineLegBuffer,
    coevo_cfg: dict,
    generation: int,
    device: torch.device,
    *,
    is_smoke: bool = False,
) -> dict:
    """基于在线真实航段窗口与锚定边界样本增量演化 5 成员能力集成 C_ψ^(g) 并重标定安全阈值。

    严格遵守实验隔离与增量稳定性原则：
    1. 在线航段按回合 ID 永久固定 train/val/cal，非 smoke 运行绝不把 val/cal 回退进训练或把训练集拿来审计；
    2. pre_sync / post_sync 审计严格在独立保留的在线 val+cal 子集上计算，绝不含训练拟合样本；
    3. 冻结内部归一化统计量 (vec_mean/vec_std/cost_scales) 与规划评分尺度 (planning_score_scales)，
       保证增量更新起点不发生人为函数跳变，跨代优化目标严格不变。
    """
    t0 = time.perf_counter()
    recent_pack = leg_buffer.pack_records(leg_buffer.recent_window_records)
    online_pack = leg_buffer.pack_records(leg_buffer.online_records)

    def _select_heldout(pack: dict[str, np.ndarray] | None) -> dict[str, np.ndarray] | None:
        if pack is None:
            return None
        mask = pack["split"] != 0
        if not np.any(mask):
            return None
        return {k: v[mask] for k, v in pack.items()}

    def _audit_pack(pack: dict[str, np.ndarray] | None, *, include_summary: bool) -> dict:
        if pack is None or len(pack["vec"]) < 1:
            return {}
        pred = ensemble.predict(pack["vec"], pack["grid"], kappa=1.0)
        reached_mask = pack["reached"] == 1
        costs_out = {}
        for j, m_name in enumerate(COST_METRICS):
            if np.any(reached_mask):
                t_col = pack["costs"][reached_mask, j]
                p_col = pred["cost_mean"][reached_mask, j]
                costs_out[m_name] = {
                    "mae": float(np.mean(np.abs(p_col - t_col))),
                    "spearman": _spearman_corr(p_col, t_col) if len(t_col) >= 2 else None,
                    "true_mean": float(np.mean(t_col)),
                    "pred_mean": float(np.mean(p_col)),
                }
        res = {
            "num_legs": int(len(pack["vec"])),
            "window_coll_auc": _roc_auc(pack["collision"], pred["p_coll_upper"]),
            "window_min_clear_mae": float(np.mean(np.abs(pred["min_clear_mean"] - pack["min_clear"]))),
            "costs": costs_out,
        }
        if include_summary:
            res["num_window_legs"] = int(len(pack["vec"]))
            res["window_reach_rate"] = float(np.mean(pack["reached"]))
            res["window_collision_rate"] = float(np.mean(pack["collision"]))
        return res

    # 1. 演化前在严格保留的在线 val+cal 子集上量化能力漂移（正式运行绝不回退到训练样本）
    recent_heldout = _select_heldout(recent_pack)
    online_heldout = _select_heldout(online_pack)
    if recent_heldout is not None and len(recent_heldout["vec"]) >= 4:
        eval_pack = recent_heldout
        audit_split_name = "recent_online_heldout_val_cal"
    elif online_heldout is not None and len(online_heldout["vec"]) >= 1:
        eval_pack = online_heldout
        audit_split_name = "buffer_online_heldout_val_cal"
    elif is_smoke:
        eval_pack = recent_pack if recent_pack is not None else online_pack
        audit_split_name = "smoke_only_fallback"
    else:
        eval_pack = None
        audit_split_name = "no_heldout_online_samples"

    pre_audit = _audit_pack(eval_pack, include_summary=True)
    pre_audit["audit_split"] = audit_split_name

    # 2. 按永久回合划分组装混合训练/验证/校准集（绝不将 val/cal 混入 train，正式运行绝不将 train 当作 val/cal）
    rng = np.random.default_rng(10000 + generation * 131)
    if leg_buffer.anchor_data is not None and online_pack is not None:
        on_splits = online_pack["split"]
        on_tr_idx = np.flatnonzero(on_splits == 0)
        on_val_idx = np.flatnonzero(on_splits == 1)
        on_cal_idx = np.flatnonzero(on_splits == 2)

        # 从锚定训练集抽取与在线训练集匹配的样本量（保留单航段边界与障碍碰撞多样性）
        n_anc_tr = len(leg_buffer.anchor_train_idx)
        max_anc = int(coevo_cfg.get("max_anchor_train_samples", 2048))
        target_anc_tr = min(n_anc_tr, max_anc, max(min(512, max_anc), int(max(len(on_tr_idx), 1) * 1.5)))
        anc_tr_sub = rng.choice(leg_buffer.anchor_train_idx, size=target_anc_tr, replace=False)
        anc_val_sub = leg_buffer.anchor_val_idx[: min(len(leg_buffer.anchor_val_idx), max(32, max_anc // 4))]
        anc_cal_sub = leg_buffer.anchor_cal_idx[: min(len(leg_buffer.anchor_cal_idx), max(48, max_anc // 3))]

        # 仅当在线训练子集非空时过采样加入训练，绝不把 val/cal 混入训练
        on_tr_rep = (
            np.tile(on_tr_idx, max(1, int(round(len(anc_tr_sub) / len(on_tr_idx)))))
            if len(on_tr_idx) > 0
            else np.zeros((0,), dtype=np.int64)
        )

        combined = {}
        for k in OnlineLegBuffer.FIELDS:
            parts = [leg_buffer.anchor_data[k][anc_tr_sub]]
            if len(on_tr_rep) > 0:
                parts.append(online_pack[k][on_tr_rep])
            parts.append(leg_buffer.anchor_data[k][anc_val_sub])
            if len(on_val_idx) > 0:
                parts.append(online_pack[k][on_val_idx])
            parts.append(leg_buffer.anchor_data[k][anc_cal_sub])
            if len(on_cal_idx) > 0:
                parts.append(online_pack[k][on_cal_idx])
            combined[k] = np.concatenate(parts, axis=0)
        n_tr = len(anc_tr_sub) + len(on_tr_rep)
        n_val = len(anc_val_sub) + len(on_val_idx)
        n_cal = len(anc_cal_sub) + len(on_cal_idx)
        train_idx = np.arange(0, n_tr, dtype=np.int64)
        val_idx = np.arange(n_tr, n_tr + n_val, dtype=np.int64)
        cal_idx = np.arange(n_tr + n_val, n_tr + n_val + n_cal, dtype=np.int64)
    elif online_pack is not None:
        combined = {k: online_pack[k] for k in OnlineLegBuffer.FIELDS}
        on_splits = online_pack["split"]
        train_idx = np.flatnonzero(on_splits == 0)
        val_idx = np.flatnonzero(on_splits == 1)
        cal_idx = np.flatnonzero(on_splits == 2)
        if not is_smoke and (len(train_idx) == 0 or len(val_idx) == 0 or len(cal_idx) == 0):
            raise RuntimeError(
                f"无锚定数据时在线永久划分不能为空（train={len(train_idx)}, val={len(val_idx)}, cal={len(cal_idx)}），"
                "严禁将验证/校准样本回退至训练集"
            )
        n_all = len(combined["vec"])
        if len(train_idx) == 0:
            train_idx = np.arange(n_all, dtype=np.int64)
        if len(val_idx) == 0:
            val_idx = cal_idx if len(cal_idx) > 0 else train_idx
        if len(cal_idx) == 0:
            cal_idx = val_idx
    else:
        raise RuntimeError("OnlineLegBuffer 为空且无锚定数据集，无法更新能力模型")

    # 3. 保持原网络内部归一化统计量 (vec_mean, vec_std, cost_scales) 与规划评分尺度严格冻结不变，
    #    避免在梯度更新前因更换归一化参数引入人为预测跳变；仅统计观测在线均值作诊断日志
    frozen_planning_scales = np.asarray(
        ensemble.metadata.get(
            "planning_score_scales",
            ensemble.metadata.get("cost_means", ensemble.cost_scales.tolist()),
        ),
        dtype=np.float64,
    ).reshape(len(COST_METRICS))

    vec_mean = np.asarray(ensemble.vec_mean, dtype=np.float32)
    vec_std = np.asarray(ensemble.vec_std, dtype=np.float32)
    cost_scales = np.asarray(ensemble.cost_scales, dtype=np.float32)

    _, _, _, observed_cost_means = _compute_train_stats(
        combined["vec"][train_idx],
        combined["costs"][train_idx],
        combined["reached"][train_idx],
    )
    if online_pack is not None and np.sum(online_pack["reached"] == 1) >= 16:
        on_reached_costs = online_pack["costs"][online_pack["reached"] == 1]
        observed_cost_means = np.maximum(np.mean(on_reached_costs, axis=0), 1e-3).astype(np.float32)

    epochs = int(coevo_cfg["cap_update_epochs"])
    batch_size = int(coevo_cfg["cap_batch_size"])
    lr = float(coevo_cfg["cap_lr"])

    member_val_losses = []
    for m_idx, net in enumerate(ensemble.members):
        m_seed = int(generation * 1000 + m_idx * 97 + 7)
        m_rng = np.random.default_rng(m_seed)
        sampled_tr = m_rng.choice(train_idx, size=len(train_idx), replace=True)
        tr_loader = _make_cap_loader(
            combined, sampled_tr, vec_mean, vec_std, cost_scales, batch_size, True, m_seed
        )
        val_loader = _make_cap_loader(
            combined, val_idx, vec_mean, vec_std, cost_scales, batch_size * 2, False, m_seed
        )

        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
        best_val = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        for _ in range(epochs):
            net.train()
            for batch in tr_loader:
                batch = tuple(t.to(device) for t in batch)
                optimizer.zero_grad(set_to_none=True)
                out = net(batch[0], batch[1])
                loss, _ = _cap_batch_loss(out, batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                optimizer.step()
            scheduler.step()

            net.eval()
            v_losses = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = tuple(t.to(device) for t in batch)
                    out = net(batch[0], batch[1])
                    loss, _ = _cap_batch_loss(out, batch)
                    v_losses.append(float(loss.cpu()) * len(batch[0]))
            v_mean = sum(v_losses) / max(len(val_idx), 1)
            if v_mean < best_val:
                best_val = v_mean
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_state)
        net.eval()
        member_val_losses.append(float(best_val))

    # 4. 在独立校准子集上重跑 Conformal 安全阈值标定并记录裁剪后实际工作点 FNR/FPR
    pred_cal = ensemble.predict(combined["vec"][cal_idx], combined["grid"][cal_idx], kappa=1.0)
    true_coll_cal = combined["collision"][cal_idx].astype(np.int64)
    true_reach_cal = combined["reached"][cal_idx].astype(np.int64)
    valid_reach_cal = combined["valid_reach"][cal_idx] == 1
    coll_auc = _roc_auc(true_coll_cal, pred_cal["p_coll_upper"])
    coll_auc_mean = _roc_auc(true_coll_cal, pred_cal["p_coll_mean"])
    reach_auc = (
        _roc_auc(true_reach_cal[valid_reach_cal], pred_cal["p_reach_mean"][valid_reach_cal])
        if np.any(valid_reach_cal)
        else None
    )
    pos_scores = np.sort(pred_cal["p_coll_upper"][true_coll_cal == 1])
    neg_scores = pred_cal["p_coll_upper"][true_coll_cal == 0]
    operating_points = {}
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.30):
        if len(pos_scores) > 0:
            q_idx = max(0, min(len(pos_scores) - 1, int(np.floor(alpha * (len(pos_scores) + 1))) - 1))
            thresh = float(pos_scores[q_idx])
            fnr = float(np.mean(pos_scores <= thresh))
            fpr = float(np.mean(neg_scores > thresh)) if len(neg_scores) > 0 else 0.0
        else:
            thresh, fnr, fpr = 0.20, 0.0, 0.0
        operating_points[f"alpha_{int(alpha * 100):02d}"] = {
            "threshold": thresh,
            "empirical_fnr": fnr,
            "empirical_fpr": fpr,
        }
    raw_alpha15 = float(operating_points["alpha_15"]["threshold"])
    default_coll_thresh = float(np.clip(raw_alpha15, 0.05, 0.50))
    deployed_fnr = float(np.mean(pos_scores <= default_coll_thresh)) if len(pos_scores) > 0 else 0.0
    deployed_fpr = float(np.mean(neg_scores > default_coll_thresh)) if len(neg_scores) > 0 else 0.0
    safety_cal = {
        "kappa": 1.0,
        "collision_threshold": default_coll_thresh,
        "reach_threshold": 0.45,
        "min_clear_threshold": -0.5,
        "operating_points": operating_points,
        "deployed_operating_point": {
            "threshold": default_coll_thresh,
            "raw_alpha15_threshold": raw_alpha15,
            "clipped": bool(abs(default_coll_thresh - raw_alpha15) > 1e-12),
            "empirical_fnr": deployed_fnr,
            "empirical_fpr": deployed_fpr,
        },
        "cal_num_legs": int(len(cal_idx)),
        "cal_collision_count": int(np.sum(true_coll_cal == 1)),
        "cal_collision_auc_upper": coll_auc,
        "cal_collision_auc_mean": coll_auc_mean,
        "cal_reach_auc": reach_auc,
    }
    ensemble.safety_calibration = safety_cal
    # 保持 cost_means / planning_score_scales 严格冻结不变，单独记录当前代观测到的在线均值
    ensemble.metadata["planning_score_scales"] = frozen_planning_scales.tolist()
    ensemble.metadata["cost_means"] = frozen_planning_scales.tolist()
    ensemble.metadata["observed_online_cost_means"] = observed_cost_means.tolist()
    ensemble.metadata["generation"] = int(generation)
    ensemble.metadata["online_legs_count"] = int(len(leg_buffer.online_records))
    ensemble.metadata["member_val_losses"] = member_val_losses

    # 5. 演化后在同一严格保留的在线 val+cal 子集上复测（Post-Sync Out-of-Sample Alignment Verification）
    post_audit = _audit_pack(eval_pack, include_summary=False)
    post_audit["audit_split"] = audit_split_name

    leg_buffer.clear_recent_window()
    return {
        "generation": int(generation),
        "elapsed_seconds": time.perf_counter() - t0,
        "online_buffer_size": int(len(leg_buffer.online_records)),
        "online_split_counts": {
            "train": int(np.sum(online_pack["split"] == 0)) if online_pack is not None else 0,
            "val": int(np.sum(online_pack["split"] == 1)) if online_pack is not None else 0,
            "cal": int(np.sum(online_pack["split"] == 2)) if online_pack is not None else 0,
        },
        "planning_score_scales": frozen_planning_scales.tolist(),
        "observed_online_cost_means": observed_cost_means.tolist(),
        "new_cost_means": observed_cost_means.tolist(),
        "collision_threshold": float(safety_cal["collision_threshold"]),
        "deployed_operating_point": copy.deepcopy(safety_cal["deployed_operating_point"]),
        "member_val_loss_mean": float(np.mean(member_val_losses)),
        "pre_sync": pre_audit,
        "post_sync": post_audit,
    }


def _incremental_update_pointer(
    pointer_net: CapabilityPointerNet,
    ensemble: CapabilityEnsemble,
    mentor: OnlineHypergraphMentor,
    coevo_cfg: dict,
    generation: int,
    device: torch.device,
    *,
    epochs: int | None = None,
) -> dict:
    """用演化后的 C_ψ^(g) 刷新二阶专家超图并增量演化指针网络 π_H^(g)。"""
    t0 = time.perf_counter()
    data = mentor.build_generation_graph_dataset(ensemble, seed=80000 + generation * 211)
    train_idx = np.flatnonzero(data["split"] == 0)
    val_idx = np.flatnonzero(data["split"] == 1)
    if len(val_idx) == 0:
        val_idx = train_idx

    run_epochs = int(coevo_cfg["ptr_update_epochs"] if epochs is None else epochs)
    batch_size = int(coevo_cfg["ptr_batch_size"])
    lr = float(coevo_cfg["ptr_lr"])
    soft_temp = 0.35

    nf_t = torch.as_tensor(data["node_feats"][train_idx], dtype=torch.float32, device=device)
    ef_t = torch.as_tensor(data["edge_feats"][train_idx], dtype=torch.float32, device=device)
    gf_t = torch.as_tensor(data["global_feats"][train_idx], dtype=torch.float32, device=device)
    mk_t = torch.as_tensor(data["mask"][train_idx], dtype=torch.float32, device=device)
    tg_t = torch.as_tensor(data["target_idx"][train_idx], dtype=torch.long, device=device)
    qd_t = torch.as_tensor(np.clip(data["q_delta"][train_idx], 0.0, 15.0), dtype=torch.float32, device=device)

    pre_val = _eval_pointer_split(pointer_net, data, val_idx, device)
    best_score = (
        -round(pre_val["pointer_mean_q_regret"], 4),
        round(pre_val["pointer_top1_acc"], 4),
        round(pre_val["pointer_top4_recall"], 4),
    )
    best_state = {k: v.detach().cpu().clone() for k, v in pointer_net.state_dict().items()}

    optimizer = torch.optim.AdamW(pointer_net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(run_epochs, 1), eta_min=1e-5)
    rng = np.random.default_rng(9000 + generation * 73)

    for ep in range(1, run_epochs + 1):
        pointer_net.train()
        perm = rng.permutation(len(train_idx))
        for start in range(0, len(train_idx), batch_size):
            b_idx = perm[start : start + batch_size]
            out = pointer_net(nf_t[b_idx], ef_t[b_idx], gf_t[b_idx], mk_t[b_idx])
            ce_loss = F.cross_entropy(out["logits"], tg_t[b_idx])

            soft_logits = (-qd_t[b_idx] / soft_temp).masked_fill(mk_t[b_idx] < 0.5, -1e9)
            p_soft = F.softmax(soft_logits, dim=-1)
            kl_loss = F.kl_div(out["log_probs"], p_soft, reduction="batchmean")

            valid_count = torch.clamp(mk_t[b_idx].sum(), min=1.0)
            q_loss = (F.smooth_l1_loss(out["q_delta"], qd_t[b_idx], reduction="none") * mk_t[b_idx]).sum() / valid_count

            loss = 0.5 * ce_loss + 0.5 * kl_loss + 0.35 * q_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pointer_net.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if ep % 4 == 0 or ep == run_epochs:
            val_m = _eval_pointer_split(pointer_net, data, val_idx, device)
            sc = (
                -round(val_m["pointer_mean_q_regret"], 4),
                round(val_m["pointer_top1_acc"], 4),
                round(val_m["pointer_top4_recall"], 4),
            )
            if sc >= best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in pointer_net.state_dict().items()}

    pointer_net.load_state_dict(best_state)
    pointer_net.eval()
    pointer_net.metadata["generation"] = int(generation)
    pointer_net.metadata["num_graph_samples"] = int(len(data["m"]))
    post_val = _eval_pointer_split(pointer_net, data, val_idx, device)
    return {
        "generation": int(generation),
        "elapsed_seconds": time.perf_counter() - t0,
        "num_graph_samples": int(len(data["m"])),
        "online_contexts_used": int(len(mentor.online_contexts)),
        "pre_val": pre_val,
        "post_val": post_val,
    }


def _coevo_env_worker(
    worker_id: int,
    conn,
    env_config: dict,
    task: str,
    decision_cfg: dict,
    obs_cfg: dict | None,
    learning_reward: dict,
    coevo_cfg: dict,
    ens_meta_pack: dict,
    base_seed: int,
):
    """独立环境子进程：运行物理推进 + 在线航段切片 + 能力基线自超越奖励计算。"""
    torch.set_num_threads(1)
    ens_proxy = _RemoteEnsembleProxy(
        conn,
        ens_meta_pack["safety_calibration"],
        ens_meta_pack["metadata"],
        ens_meta_pack["cost_scales"],
    )
    ptr_proxy = _RemotePointerProxy(conn)
    selector = PointerTourSelector(decision_cfg, ensemble=ens_proxy, pointer_net=ptr_proxy)

    raw_cfg = copy.deepcopy(env_config)
    raw_cfg.pop("decision", None)
    env = build_env(raw_cfg, task)

    # 包装选择器以截获每次到点决策的起始上下文与预测基线，并在上一航段完成时实时切片提取样本
    active_leg: dict | None = None
    pending_completed_legs: list[dict] = []
    pending_online_contexts: list[dict] = []
    use_astar = bool(ens_meta_pack["metadata"].get("use_astar", True))
    planner_cache: list[ReferencePlanner | None] = [None]
    planner_sig_cache: list = [None]
    bonus_weight = float(coevo_cfg["outperformance_bonus_weight"])
    bonus_mw = np.asarray(coevo_cfg["outperformance_metric_weights"], dtype=np.float64).reshape(5)
    coll_bonus_pen = float(coevo_cfg["collision_bonus_penalty"])
    worker_episode_seq = 0
    worker_episode_uid = int(worker_id)
    worker_generation = 0

    def _finalize_active_leg(end_ctx: dict, is_episode_end: bool):
        nonlocal active_leg
        if active_leg is None:
            return
        start_ctx = active_leg["start_ctx"]
        s_idx = int(active_leg["traj_idx"])
        e_idx = len(env.trajectory) - 1
        if e_idx <= s_idx:
            active_leg = None
            return

        chosen = int(active_leg["chosen_index"])
        waypoints = np.asarray(end_ctx["waypoints"], dtype=np.float64).reshape(-1, 2)
        goal_pos = np.asarray(end_ctx["goal"], dtype=np.float64).reshape(2)
        target_pos = goal_pos if chosen < 0 else waypoints[chosen]

        if chosen >= 0:
            reached = bool(np.asarray(end_ctx["visited"])[chosen])
        else:
            reached = bool(end_ctx.get("success", False))
        leg_steps = max(1, int(end_ctx["step_count"]) - int(start_ctx["step_count"]))
        valid_reach = True if not is_episode_end else (reached or leg_steps >= 60)

        traj_slice = np.asarray(env.trajectory[s_idx : e_idx + 1], dtype=np.float64)
        if use_astar:
            obs_sig = obstacles_signature(start_ctx["obstacles"])
            if planner_cache[0] is None or planner_sig_cache[0] != obs_sig:
                planner_cache[0] = ReferencePlanner(start_ctx, resolution=2.0, safety_margin=1.0)
                planner_sig_cache[0] = obs_sig
        vec, grid, _ = extract_leg_features(
            start_ctx,
            target_pos,
            start_ctx["obstacles"],
            start_ctx["map_size"],
            float(start_ctx["boat_radius"]),
            planner=planner_cache[0] if use_astar else None,
            use_astar=use_astar,
        )
        t_start_leg = float(start_ctx.get("metrics", {}).get("elapsed_time", 0.0))
        s_hinge, min_clear, leg_collision = compute_leg_safety_from_runtime(
            traj_slice[:, :2],
            getattr(env, "_domain_runtime", None),
            start_ctx["obstacles"],
            float(start_ctx["boat_radius"]),
            t_start=t_start_leg,
            dt=float(start_ctx["dt"]),
            d0=SAFETY_MARGIN_D0,
        )
        # 刚体位置分离会使分离后轨迹净空略大于 0，须用真实环境 collision_substeps 增量补全碰撞标签
        coll_sub_delta = int(end_ctx.get("collision_substeps", 0)) - int(start_ctx.get("collision_substeps", 0))
        if coll_sub_delta > 0:
            leg_collision = True
            min_clear = min(float(min_clear), 0.0)
            s_hinge = max(float(s_hinge), float(coll_sub_delta) * float(start_ctx["dt"]))
        m0, m1 = start_ctx["metrics"], end_ctx["metrics"]
        actual_costs = np.array(
            [
                max(0.0, float(m1["path_length"]) - float(m0["path_length"])),
                max(0.0, float(m1["elapsed_time"]) - float(m0["elapsed_time"])),
                max(0.0, float(m1["energy_proxy"]) - float(m0["energy_proxy"])),
                max(0.0, float(m1["path_smoothness"]) - float(m0["path_smoothness"])),
                float(s_hinge),
            ],
            dtype=np.float32,
        )
        term = encode_terminal_state(start_ctx["position"], target_pos, end_ctx)

        # 计算能力基线自超越奖励（Capability-Baseline Outperformance Bonus）
        pred_costs = np.asarray(active_leg["pred_costs"], dtype=np.float64).reshape(5)
        scales = np.maximum(np.asarray(selector.score_scales, dtype=np.float64).reshape(5), 1e-6)
        margin = float(np.sum(bonus_mw * ((pred_costs - actual_costs.astype(np.float64)) / scales)))
        if reached and not leg_collision:
            coevo_bonus = float(bonus_weight * np.tanh(margin))
        elif reached and leg_collision:
            coevo_bonus = float(coll_bonus_pen)
        else:
            coevo_bonus = 0.0

        pending_completed_legs.append(
            {
                "vec": vec,
                "grid": grid,
                "costs": actual_costs,
                "min_clear": float(min_clear),
                "collision": int(1 if leg_collision else 0),
                "reached": int(1 if reached else 0),
                "valid_reach": int(1 if valid_reach else 0),
                "term": term,
                "episode_id": int(worker_episode_uid),
                "controller_gen": int(worker_generation),
                "coevo_bonus": coevo_bonus,
                "outperformance_margin": margin,
            }
        )
        active_leg = None

    class _TrackedSelectorWrapper:
        def reset(self):
            nonlocal active_leg
            active_leg = None
            planner_cache[0] = None
            selector.reset()

        def finish(self, context: dict):
            selector.finish(context)

        def summary(self) -> dict:
            return selector.summary()

        @property
        def trace(self):
            return selector.trace

        def __call__(self, context: dict) -> int:
            nonlocal active_leg
            # 若已有上一航段在进行，说明刚到达目标点触发了新决策，立即结算上一航段
            if active_leg is not None:
                _finalize_active_leg(context, is_episode_end=False)
            chosen = int(selector(context))
            ev = selector.trace[-1]
            active_leg = {
                "start_ctx": copy.deepcopy(context),
                "chosen_index": chosen,
                "traj_idx": max(0, len(env.trajectory) - 1),
                "pred_costs": copy.deepcopy(ev["costs"]),
            }
            rem_count = int(np.sum(np.asarray(context["visited"]) == 0))
            if 2 <= rem_count <= 8:
                ctx_copy = copy.deepcopy(context)
                ctx_copy["_episode_id"] = int(worker_episode_uid)
                pending_online_contexts.append(ctx_copy)
            return chosen

    tracked_selector = _TrackedSelectorWrapper()
    env.target_selector = tracked_selector
    encoder = create_encoder(env, obs_cfg)
    augment_reward = learning_reward["profile"] == "legacy_plus_ecs"

    episode_return = 0.0
    reward_totals = {
        "native_return": 0.0,
        "energy_penalty": 0.0,
        "smoothness_penalty": 0.0,
        "coevo_bonus": 0.0,
    }
    try:
        while True:
            cmd = conn.recv()
            op = cmd[0]
            if op == "close":
                break
            elif op == "sync_generation":
                _, new_safety_cal, new_meta, new_scales = cmd
                ens_proxy.update_meta(new_safety_cal, new_meta, new_scales)
                worker_generation = int(new_meta.get("generation", worker_generation + 1))
                # 仅当配置未显式固定阈值时才随标定同步，确保训练与验证/评估阈值口径严格一致
                if selector.config.get("collision_threshold") is None:
                    selector.collision_threshold = float(
                        new_safety_cal.get("collision_threshold", selector.collision_threshold)
                    )
                if selector.config.get("reach_threshold") is None:
                    selector.reach_threshold = float(new_safety_cal.get("reach_threshold", selector.reach_threshold))
                if selector.config.get("min_clear_threshold") is None:
                    selector.min_clear_threshold = float(
                        new_safety_cal.get("min_clear_threshold", selector.min_clear_threshold)
                    )
                # 规划评分尺度已跨代冻结，不随每代观测均值漂移
                conn.send(("sync_ack", worker_id))
            elif op == "reset":
                pending_completed_legs.clear()
                pending_online_contexts.clear()
                worker_episode_seq += 1
                worker_episode_uid = int(worker_episode_seq * 100 + worker_id)
                obs, _ = env.reset(seed=int(cmd[1]))
                episode_return = 0.0
                reward_totals = {
                    "native_return": 0.0,
                    "energy_penalty": 0.0,
                    "smoothness_penalty": 0.0,
                    "coevo_bonus": 0.0,
                }
                conn.send(("obs", encoder(obs)))
            elif op == "step":
                action = cmd[1]
                before_metrics = (
                    {"energy_proxy": float(env.energy_proxy), "path_smoothness": float(env.path_smoothness)}
                    if augment_reward
                    else None
                )
                next_obs, reward, terminated, truncated, info = env.step(action)
                if augment_reward:
                    reward, terms = compute_learning_reward(reward, before_metrics, info, learning_reward)
                    reward_totals["native_return"] += terms["native_reward"]
                    reward_totals["energy_penalty"] += terms["energy_penalty"]
                    reward_totals["smoothness_penalty"] += terms["smoothness_penalty"]

                done = bool(terminated or truncated)
                if done and active_leg is not None:
                    _finalize_active_leg(env.decision_context(), is_episode_end=True)

                # 将本控制步完成的航段对应的能力自超越奖励叠加到学习奖励中
                step_coevo_bonus = sum(float(leg["coevo_bonus"]) for leg in pending_completed_legs)
                if step_coevo_bonus != 0.0:
                    reward = float(reward) + step_coevo_bonus
                    reward_totals["coevo_bonus"] += step_coevo_bonus

                legs_out = list(pending_completed_legs)
                ctxs_out = list(pending_online_contexts)
                pending_completed_legs.clear()
                pending_online_contexts.clear()

                next_state = encoder(next_obs)
                episode_return += float(reward)
                done_payload = None
                reset_state = None
                if done:
                    done_payload = {
                        "episode_return": float(episode_return),
                        "success": bool(info["success"]),
                        "episode_length": int(info["step_count"]),
                        "num_visited": int(info["num_visited"]),
                        "collision": bool(info["collision"]),
                        "collision_steps": int(info["collision_steps"]),
                        "path_length": float(info["path_length"]),
                        "elapsed_time": float(info["elapsed_time"]),
                        "energy_proxy": float(info["energy_proxy"]),
                        "path_smoothness": float(info["path_smoothness"]),
                        "reward": {**reward_totals, "learning_return": float(episode_return)},
                        "decision": copy.deepcopy(env.decision_summary) if env.decision_summary is not None else None,
                    }
                    worker_episode_seq += 1
                    worker_episode_uid = int(worker_episode_seq * 100 + worker_id)
                    obs_new, _ = env.reset()
                    # reset 会触发下一回合首次选点，暂存其初始上下文到下一步回传
                    reset_state = encoder(obs_new)
                    episode_return = 0.0
                    reward_totals = {
                        "native_return": 0.0,
                        "energy_penalty": 0.0,
                        "smoothness_penalty": 0.0,
                        "coevo_bonus": 0.0,
                    }
                conn.send(
                    (
                        "step_done",
                        next_state,
                        float(reward),
                        bool(terminated),
                        bool(truncated),
                        reset_state,
                        done_payload,
                        legs_out,
                        ctxs_out,
                    )
                )
    finally:
        env.close()
        conn.close()


def _wait_coevo_workers(
    conns: list,
    ensemble: CapabilityEnsemble,
    pointer_net: CapabilityPointerNet,
    expected_tag: str,
) -> list[tuple]:
    """事件驱动等待全部子进程完成当前命令，同时实时响应 GPU 能力模型与指针网络推理 RPC。"""
    results: list[tuple | None] = [None] * len(conns)
    conn_to_idx = {c: i for i, c in enumerate(conns)}
    pending = set(conns)
    while pending:
        ready = wait_conns(pending)
        for c in ready:
            msg = c.recv()
            tag = msg[0]
            if tag == "predict_cap":
                _, vec_b, grid_b, kappa = msg
                c.send(ensemble.predict(vec_b, grid_b, kappa=kappa))
            elif tag == "predict_ptr":
                _, nf, ef, gf = msg
                dev = next(pointer_net.parameters()).device
                with torch.no_grad():
                    out = pointer_net(
                        torch.as_tensor(nf[None, ...], dtype=torch.float32, device=dev),
                        torch.as_tensor(ef[None, ...], dtype=torch.float32, device=dev),
                        torch.as_tensor(gf[None, ...], dtype=torch.float32, device=dev),
                    )
                c.send(
                    {
                        "logits": out["logits"][0].cpu().numpy().astype(np.float64),
                        "log_probs": out["log_probs"][0].cpu().numpy().astype(np.float64),
                        "probs": out["probs"][0].cpu().numpy().astype(np.float64),
                        "q_delta": out["q_delta"][0].cpu().numpy().astype(np.float64),
                    }
                )
            elif tag == expected_tag:
                results[conn_to_idx[c]] = msg
                pending.remove(c)
            else:
                raise RuntimeError(f"子进程返回意外消息类型：{tag}（期望 {expected_tag}）")
    return results  # type: ignore[return-value]


def train_inloop_coevo(
    config: dict,
    task: str,
    seed: int,
    *,
    num_envs: int = 4,
    run_id: str | None = None,
    device: str | None = None,
    pretrained: Path | None = None,
) -> Path:
    """运行阶段 D 细粒度在线周期三元协同进化（π_a ↔ C_ψ ↔ π_H）。"""
    config = copy.deepcopy(config)
    is_smoke = bool(config.get("smoke", False))
    coevo_cfg = resolve_coevo_settings(config.get("coevolution"), is_smoke=is_smoke)
    config["coevolution"] = coevo_cfg

    config["evaluation"] = resolve_selection_reference(config["evaluation"], pretrained=pretrained)
    name = config.get("experiment", {}).get("name")
    if name not in CAPABILITY_EXPERIMENTS:
        raise ValueError(f"inloop_coevo_trainer 仅用于能力协同实验，收到：{name}")
    transfer_mode = FINETUNE_MODES[name]
    if pretrained is None:
        raise ValueError(f"{name} 必须指定 --pretrained")
    config["experiment"]["transfer_mode"] = transfer_mode

    n_envs = max(1, min(int(num_envs), 4))
    settings = config["training"]
    settings["parallel_envs"] = n_envs
    learning_reward = resolve_learning_reward(settings.get("learning_reward"))
    if "learning_reward" in settings:
        settings["learning_reward"] = copy.deepcopy(learning_reward)

    total_steps = int(settings["total_timesteps"])
    learning_starts = int(settings["learning_starts"])
    train_freq, gradient_steps = int(settings["train_freq"]), int(settings["gradient_steps"])
    interval, frequency = int(config["logging"]["scalar_interval"]), int(config["evaluation"]["frequency"])
    warmup_source = settings.get("warmup_action_source", "policy")
    sync_interval = int(coevo_cfg["sync_interval_steps"])

    run_id = run_id or (("smoke_" if is_smoke else "") + timestamp())
    run_dir = project_path(config["output"]["root"]) / config["algorithm"]["name"] / name / run_id / task / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "models").mkdir()
    (run_dir / "generations").mkdir()

    # 初始化能力模型与指针模型文件副本到本运行目录 models/ 下
    init_cap_path = project_path(config["decision"]["model_path"]).resolve()
    latest_cap_path = (run_dir / "models" / "capability_latest.pt").resolve()
    best_cap_path = (run_dir / "models" / "capability_best.pt").resolve()
    latest_ptr_path = (run_dir / "models" / "pointer_latest.pt").resolve()
    best_ptr_path = (run_dir / "models" / "pointer_best.pt").resolve()

    # 在 fork 前仅设 CPU 随机种子，确保未加载预训练指针时 cpu_ptr 初始化完全可复现且不提前触发 CUDA
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    cpu_ens = CapabilityEnsemble.load(init_cap_path, device="cpu")
    # 冻结跨代统一的规划评分尺度（固定为初始能力模型的 cost_means 或配置显式给定的 score_scales）
    raw_cfg_scales = config["decision"].get("score_scales")
    if raw_cfg_scales is not None:
        fixed_planning_scales = [float(x) for x in raw_cfg_scales]
    else:
        fixed_planning_scales = [
            float(x)
            for x in cpu_ens.metadata.get("planning_score_scales", cpu_ens.metadata.get("cost_means", cpu_ens.cost_scales.tolist()))
        ]
    use_astar_flag = bool(cpu_ens.metadata.get("use_astar", True))
    cpu_ens.metadata["planning_score_scales"] = list(fixed_planning_scales)
    cpu_ens.metadata["cost_means"] = list(fixed_planning_scales)
    cpu_ens.save(latest_cap_path)
    cpu_ens.save(best_cap_path)
    ens_meta_pack = {
        "safety_calibration": copy.deepcopy(cpu_ens.safety_calibration),
        "metadata": copy.deepcopy(cpu_ens.metadata),
        "cost_scales": cpu_ens.cost_scales.copy(),
    }
    del cpu_ens

    # 若配置提供了已有指针网络则加载，否则在 CPU 上初始化一个新 CapabilityPointerNet（稍后在 step=0 用 C^(0) 预热）
    raw_ptr_path = config["decision"].get("pointer_model_path")
    has_pretrained_ptr = bool(raw_ptr_path and project_path(raw_ptr_path).is_file())
    if has_pretrained_ptr:
        cpu_ptr = CapabilityPointerNet.load(project_path(raw_ptr_path).resolve(), device="cpu")
    else:
        cpu_ptr = CapabilityPointerNet(
            node_dim=NODE_FEAT_DIM,
            edge_dim=EDGE_FEAT_DIM,
            global_dim=GLOBAL_FEAT_DIM,
            d_model=128,
            n_heads=4,
            n_layers=3,
            dropout=0.05,
            metadata={"generation": 0, "source": "inloop_init", "use_astar": use_astar_flag},
        )
    cpu_ptr.save(latest_ptr_path)
    cpu_ptr.save(best_ptr_path)
    del cpu_ptr

    # 将决策配置绑定到本运行内的动态 capability_latest.pt / pointer_latest.pt 并显式冻结规划评分尺度
    decision = copy.deepcopy(config["decision"])
    decision["strategy"] = "pointer_tour"
    decision["model_path"] = str(latest_cap_path)
    decision["pointer_model_path"] = str(latest_ptr_path)
    decision["score_scales"] = list(fixed_planning_scales)
    decision = resolve_decision_config(decision)
    config["decision"] = decision
    write_json(run_dir / "config.json", config)

    # 在初始化任何 CUDA 上下文之前先 fork 并行环境子进程
    ctx = multiprocessing.get_context("fork")
    parent_conns = []
    procs = []
    stage_env_cfg = {**config, "env": config["training_stages"][0]["env"]}
    for w in range(n_envs):
        p_conn, c_conn = ctx.Pipe()
        proc = ctx.Process(
            target=_coevo_env_worker,
            args=(
                w,
                c_conn,
                stage_env_cfg,
                task,
                decision,
                config.get("observation"),
                learning_reward,
                coevo_cfg,
                ens_meta_pack,
                int(seed) + w * 1009,
            ),
            daemon=True,
        )
        proc.start()
        c_conn.close()
        parent_conns.append(p_conn)
        procs.append(proc)

    # 子进程 fork 完成后初始化主进程 CUDA 上下文
    resolved_dev = resolve_device(device or config.get("device", "auto"))
    seed_everything(seed)
    torch.set_num_threads(int(settings.get("torch_num_threads", 1)))
    started = time.perf_counter()

    gpu_ensemble = CapabilityEnsemble.load(latest_cap_path, device=resolved_dev)
    gpu_pointer = CapabilityPointerNet.load(latest_ptr_path, device=resolved_dev)

    # 初始化在线航段经验池与二阶超图导师池（显式传递 use_astar 与冻结规划评分尺度）
    anchor_ds_path = project_path(coevo_cfg["anchor_dataset_path"]) if coevo_cfg.get("anchor_dataset_path") else None
    leg_buffer = OnlineLegBuffer(anchor_ds_path, max_online=int(coevo_cfg["max_online_legs"]))
    j_ref_scales = list(config["evaluation"]["cost_reference"]["scales"])
    graph_mentor = OnlineHypergraphMentor(
        scales_n=coevo_cfg["ptr_scales_n"],
        scenes_per_scale=int(coevo_cfg["ptr_anchor_scenes_per_scale"]),
        start_seed=int(coevo_cfg["ptr_seed_base"]),
        max_online_contexts=int(coevo_cfg["ptr_max_online_contexts"]),
        j_base_scales=j_ref_scales,
        use_astar=use_astar_flag,
        planning_score_scales=fixed_planning_scales,
    )

    # 若未传入预训练指针模型，则在 step=0 基于初始能力模型 C^(0) 快速预热生成第 0 代指针网络 π_H^(0)
    if not has_pretrained_ptr:
        print("[CoEvo Gen-0] 正在基于初始能力模型预热第 0 代图注意力指针网络 π_H^(0)...", flush=True)
        init_ptr_report = _incremental_update_pointer(
            gpu_pointer,
            gpu_ensemble,
            graph_mentor,
            coevo_cfg,
            generation=0,
            device=resolved_dev,
            epochs=int(coevo_cfg["ptr_init_epochs"]),
        )
        gpu_pointer.save(latest_ptr_path)
        gpu_pointer.save(best_ptr_path)
        _POINTER_CACHE.clear()
        print(
            f"[CoEvo Gen-0] π_H^(0) 就绪 ({init_ptr_report['elapsed_seconds']:.1f}s) | "
            f"Top1={init_ptr_report['post_val']['pointer_top1_acc']*100:.1f}% "
            f"Top4={init_ptr_report['post_val']['pointer_top4_recall']*100:.1f}% "
            f"Q-Regret={init_ptr_report['post_val']['pointer_mean_q_regret']:.3f}",
            flush=True,
        )

    # 保存 Gen-0 初始能力与指针不可变快照
    gen0_dir = run_dir / "generations" / "gen_00"
    gen0_dir.mkdir(parents=True, exist_ok=True)
    gen0_cap_path = (gen0_dir / "capability_ensemble.pt").resolve()
    gen0_ptr_path = (gen0_dir / "pointer_policy.pt").resolve()
    gpu_ensemble.save(gen0_cap_path)
    gpu_pointer.save(gen0_ptr_path)

    tmp_cfg = copy.deepcopy(stage_env_cfg)
    tmp_cfg.pop("decision", None)
    tmp_env = build_env(tmp_cfg, task)
    try:
        encoder = create_encoder(tmp_env, config.get("observation"))
    finally:
        tmp_env.close()

    agent = create_agent(config, encoder.state_dim, resolved_dev, seed)
    source_checkpoint = initialize_pretrained(
        agent,
        pretrained,
        encoder,
        transfer_mode,
        allowed_source_experiments=("pi1_direct", "pi1_capability_tour", "pi1_capability_tour_coevo"),
    )
    source_steps = int(source_checkpoint["training_steps"])

    writer = SummaryWriter(
        str(run_dir / "tensorboard"),
        flush_secs=int(config["logging"]["flush_secs"]),
        max_queue=int(config["logging"]["max_queue"]),
    )
    window = LossWindow()
    exploration_rng = np.random.default_rng(seed + 101)
    final_task = config["final_task"]
    validation_seeds = config["evaluation"]["validation_seeds"]
    suite_root = project_path(config["evaluation"]["suite_root"])
    final_suite = load_or_create_suite(final_task, validation_seeds, suite_root / "validation.json")
    scene_records = {"task": task, "validation": [], "test": [], "sketch": [], "stages": {}}
    best_score = None
    best_val_step = None
    best_val_generation = None
    baseline_step0_summary = None
    training_seconds = None
    completed_episodes = 0
    collision_episodes = 0
    current_generation = 0
    generation_history: list[dict] = []

    def _file_sha256(path: Path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def _refresh_selector_caches():
        _ENSEMBLE_CACHE.clear()
        _POINTER_CACHE.clear()

    def metadata(
        step_val: int,
        *,
        use_best_paths: bool = False,
        cap_path_override: Path | None = None,
        ptr_path_override: Path | None = None,
    ) -> dict:
        dec_meta = copy.deepcopy(decision)
        bound_cap = (cap_path_override or (best_cap_path if use_best_paths else latest_cap_path)).resolve()
        bound_ptr = (ptr_path_override or (best_ptr_path if use_best_paths else latest_ptr_path)).resolve()
        dec_meta["model_path"] = str(bound_cap)
        dec_meta["pointer_model_path"] = str(bound_ptr)
        dec_meta["model_sha256"] = _file_sha256(bound_cap) if bound_cap.is_file() else None
        dec_meta["pointer_model_sha256"] = _file_sha256(bound_ptr) if bound_ptr.is_file() else None
        values = {
            "config": config,
            "task": task,
            "seed": int(seed),
            "global_step": int(step_val),
            "device": str(resolved_dev),
            "encoder": encoder.to_dict(),
            "decision": dec_meta,
            "experiment": name,
            "final_task": final_task,
            "evaluation": {key: config["evaluation"][key] for key in ("suite_root", "validation_seeds", "test_seeds")},
            "current_stage": 0,
            "pending_stage": None,
            "stage_name": "inloop_coevo",
            "stage_started_step": 0,
            "stage_history": [{"stage": 0, "name": "inloop_coevo", "step": 0}],
            "curriculum_completed": None,
            "training_budget_steps": total_steps,
            "new_training_steps": int(step_val),
            "source_training_steps": source_steps,
            "cumulative_training_steps": source_steps + int(step_val),
            "source_checkpoint": source_checkpoint,
            "parallel_envs": n_envs,
            "use_astar": use_astar_flag,
            "planning_score_scales": list(fixed_planning_scales),
            "coevolution_generation": int(current_generation),
            "best_val_step": best_val_step,
            "best_val_generation": best_val_generation,
            "coevolution_history": copy.deepcopy(generation_history),
            "training_elapsed_seconds": (time.perf_counter() - started)
            if training_seconds is None
            else training_seconds,
        }
        values["learning_reward"] = copy.deepcopy(learning_reward)
        if config["evaluation"].get("selection_profile") is not None:
            values["evaluation_selection"] = {
                key: copy.deepcopy(config["evaluation"][key])
                for key in ("selection_profile", "cost_reference")
                if key in config["evaluation"]
            }
        return values

    # 保存 Gen-0 初始控制器快照（绑定不可变的 gen_00 能力与指针文件）
    agent.save(
        gen0_dir / "controller.pt",
        metadata(0, cap_path_override=gen0_cap_path, ptr_path_override=gen0_ptr_path),
    )

    def validate(step_val: int) -> dict:
        nonlocal best_score, best_val_step, best_val_generation, baseline_step0_summary
        _refresh_selector_caches()
        output = run_dir / "evaluations" / f"validation_{step_val:09d}"
        eval_dec = copy.deepcopy(decision)
        eval_dec["model_path"] = str(latest_cap_path)
        eval_dec["pointer_model_path"] = str(latest_ptr_path)
        eval_dec["device"] = str(resolved_dev)
        decision_kwargs = {"decision_config": eval_dec}
        if config["evaluation"].get("selection_profile") == "task_cost":
            decision_kwargs["cost_reference"] = config["evaluation"]["cost_reference"]

        summary, records = evaluate_suite(agent, encoder, final_suite, output_dir=output, **decision_kwargs)
        write_scalars(writer, "validation/final", summary, step_val)
        if not scene_records["validation"]:
            scene_records["validation"] = [{"seed": r["seed"], "scene": r["scene"]} for r in records]
        score = validation_score(
            summary,
            eval_dec,
            final_task["env"]["num_waypoints"],
            selection_profile=config["evaluation"].get("selection_profile"),
            cost_reference=config["evaluation"].get("cost_reference"),
        )
        if step_val == 0:
            baseline_step0_summary = copy.deepcopy(summary)
        # 严格保持“验证最佳”定义：step=0 与全部训练步共同参与 best.pt 评选，评估报告再分别单列 best_val 与 final_gen
        if best_score is None or score > best_score:
            best_score = score
            best_val_step = int(step_val)
            best_val_generation = int(current_generation)
            gpu_ensemble.save(best_cap_path)
            gpu_pointer.save(best_ptr_path)
            _refresh_selector_caches()
            agent.save(run_dir / "models" / "best.pt", metadata(step_val, use_best_paths=True))
        agent.save(run_dir / "models" / "latest.pt", metadata(step_val, use_best_paths=False))
        write_json(run_dir / "evaluation_scenes.json", scene_records)
        elapsed_min = (time.perf_counter() - started) / 60.0
        sps = step_val / max(time.perf_counter() - started, 1e-6)
        j_val = summary.get("success_actual_cost_mean")
        j_str = f"{j_val:.3f}" if j_val is not None else "N/A"
        print(
            f"[{name} Gen-{current_generation:02d} x{n_envs}] step={step_val:7d}/{total_steps} "
            f"S={summary['success_rate']:.2f} CF={summary['collision_free_success_rate']:.2f} "
            f"V={summary['num_visited_mean']:.2f} J={j_str} | {elapsed_min:.1f}m ({sps:.0f} step/s)",
            flush=True,
        )
        return summary

    def evolve_generation(step_val: int):
        nonlocal current_generation
        if len(leg_buffer.online_records) < int(coevo_cfg["min_online_legs_for_sync"]):
            return
        current_generation += 1
        gen_t0 = time.perf_counter()
        cap_rep = _incremental_update_capability(
            gpu_ensemble, leg_buffer, coevo_cfg, current_generation, resolved_dev, is_smoke=is_smoke
        )
        ptr_rep = _incremental_update_pointer(
            gpu_pointer, gpu_ensemble, graph_mentor, coevo_cfg, current_generation, resolved_dev
        )
        gpu_ensemble.save(latest_cap_path)
        gpu_pointer.save(latest_ptr_path)
        _refresh_selector_caches()

        # 向全部环境子进程热广播新能力参数与安全阈值（显式固定阈值与冻结评分尺度不会被覆盖）
        new_cal = copy.deepcopy(gpu_ensemble.safety_calibration)
        new_meta = copy.deepcopy(gpu_ensemble.metadata)
        new_scales = np.asarray(gpu_ensemble.cost_scales, dtype=np.float32).copy()
        for c in parent_conns:
            c.send(("sync_generation", new_cal, new_meta, new_scales))
        _wait_coevo_workers(parent_conns, gpu_ensemble, gpu_pointer, "sync_ack")

        gen_dir = run_dir / "generations" / f"gen_{current_generation:02d}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        gen_cap_path = (gen_dir / "capability_ensemble.pt").resolve()
        gen_ptr_path = (gen_dir / "pointer_policy.pt").resolve()
        gpu_ensemble.save(gen_cap_path)
        gpu_pointer.save(gen_ptr_path)

        gen_record = {
            "generation": int(current_generation),
            "step": int(step_val),
            "sync_elapsed_seconds": time.perf_counter() - gen_t0,
            "capability": cap_rep,
            "pointer": ptr_rep,
        }
        generation_history.append(gen_record)
        # 代际检查点绑定不可变的同目录三元快照，杜绝回溯旧代时误加载 mutable latest 文件
        agent.save(
            gen_dir / "controller.pt",
            metadata(step_val, cap_path_override=gen_cap_path, ptr_path_override=gen_ptr_path),
        )
        write_json(gen_dir / "gen_report.json", gen_record)
        write_json(run_dir / "coevolution_history.json", generation_history)

        # 写入 TensorBoard 协同演化时序指标
        tb_coevo = {
            "generation": float(current_generation),
            "online_legs_buffer": float(cap_rep["online_buffer_size"]),
            "cap_val_loss": float(cap_rep["member_val_loss_mean"]),
            "collision_threshold": float(cap_rep["collision_threshold"]),
            "ptr_top1_acc": float(ptr_rep["post_val"]["pointer_top1_acc"]),
            "ptr_top4_recall": float(ptr_rep["post_val"]["pointer_top4_recall"]),
            "ptr_q_regret": float(ptr_rep["post_val"]["pointer_mean_q_regret"]),
        }
        pre_c = cap_rep.get("pre_sync", {}).get("costs", {})
        post_c = cap_rep.get("post_sync", {}).get("costs", {})
        if "elapsed_time" in pre_c and "elapsed_time" in post_c:
            tb_coevo["pt_mae_pre_sync"] = float(pre_c["elapsed_time"]["mae"])
            tb_coevo["pt_mae_post_sync"] = float(post_c["elapsed_time"]["mae"])
            tb_coevo["true_leg_pt_mean"] = float(post_c["elapsed_time"]["true_mean"])
        if "energy_proxy" in pre_c and "energy_proxy" in post_c:
            tb_coevo["ec_mae_pre_sync"] = float(pre_c["energy_proxy"]["mae"])
            tb_coevo["ec_mae_post_sync"] = float(post_c["energy_proxy"]["mae"])
        write_scalars(writer, "coevo", tb_coevo, step_val)

        pre_pt_mae = pre_c.get("elapsed_time", {}).get("mae", 0.0)
        post_pt_mae = post_c.get("elapsed_time", {}).get("mae", 0.0)
        print(
            f"  [CoEvo Sync Gen-{current_generation:02d} @ step={step_val}] "
            f"legs={cap_rep['online_buffer_size']} | PT_MAE: {pre_pt_mae:.2f}s -> {post_pt_mae:.2f}s | "
            f"Ptr Top1: {ptr_rep['pre_val']['pointer_top1_acc']*100:.1f}% -> {ptr_rep['post_val']['pointer_top1_acc']*100:.1f}% "
            f"Regret: {ptr_rep['post_val']['pointer_mean_q_regret']:.3f} ({gen_record['sync_elapsed_seconds']:.1f}s)",
            flush=True,
        )

    print(
        f"细粒度在线三元协同进化目录：{run_dir}\n"
        f"主进程设备：{resolved_dev}，并行环境数：{n_envs}，协同进化周期：每 {sync_interval} 步",
        flush=True,
    )
    step = 0
    next_val_step = frequency
    next_flush_step = interval
    next_coevo_step = sync_interval
    try:
        for w, c in enumerate(parent_conns):
            c.send(("reset", int(seed) + w * 1009))
        init_msgs = _wait_coevo_workers(parent_conns, gpu_ensemble, gpu_pointer, "obs")
        states = [m[1] for m in init_msgs]
        validate(0)

        while step < total_steps:
            batch_n = min(n_envs, total_steps - step)
            active_conns = parent_conns[:batch_n]
            actions = []
            for w in range(batch_n):
                if step + w + 1 <= learning_starts and warmup_source == "uniform":
                    act = exploration_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                else:
                    act = np.asarray(agent.act(states[w]), dtype=np.float32)
                actions.append(act)
                active_conns[w].send(("step", act))

            step_msgs = _wait_coevo_workers(active_conns, gpu_ensemble, gpu_pointer, "step_done")
            updates_to_run = 0
            for w, msg in enumerate(step_msgs):
                _, next_state, reward, terminated, truncated, reset_state, done_payload, legs_out, ctxs_out = msg
                step += 1
                if legs_out:
                    leg_buffer.push_many(legs_out)
                if ctxs_out:
                    graph_mentor.push_online_contexts(ctxs_out)

                agent.observe(
                    {
                        "state": states[w],
                        "action": actions[w],
                        "reward": reward,
                        "next_state": next_state,
                        "terminated": terminated,
                        "truncated": truncated,
                    }
                )
                if step > learning_starts and (step - learning_starts) % train_freq == 0:
                    updates_to_run += gradient_steps
                if done_payload is not None:
                    completed_episodes += 1
                    collision_episodes += int(done_payload["collision"])
                    values = {
                        "episode_return": done_payload["episode_return"],
                        "success": done_payload["success"],
                        "episode_length": done_payload["episode_length"],
                        "num_visited": done_payload["num_visited"],
                        "collision": done_payload["collision"],
                        "collision_steps": done_payload["collision_steps"],
                        "collision_rate": collision_episodes / completed_episodes,
                        "path_length": done_payload["path_length"],
                        "elapsed_time": done_payload["elapsed_time"],
                        "energy_proxy": done_payload["energy_proxy"],
                        "path_smoothness": done_payload["path_smoothness"],
                    }
                    if done_payload["reward"] is not None:
                        values["reward"] = done_payload["reward"]
                    if done_payload["decision"] is not None:
                        values["decision"] = done_payload["decision"]
                    write_scalars(writer, "train", values, step)
                    states[w] = reset_state
                else:
                    states[w] = next_state

            for _ in range(updates_to_run):
                window.add(agent.update())

            if step >= next_flush_step:
                window.flush(writer, step)
                while next_flush_step <= step:
                    next_flush_step += interval

            # 先执行代际协同进化热更新，再跑周期验证，让验证集直接检验最新三元组合 (π_a^(g), C_ψ^(g), π_H^(g))
            if coevo_cfg["enabled"] and step >= next_coevo_step:
                evolve_generation(step)
                while next_coevo_step <= step:
                    next_coevo_step += sync_interval

            if step >= next_val_step:
                validate(step)
                while next_val_step <= step:
                    next_val_step += frequency

        if step % frequency != 0:
            validate(step)
        window.flush(writer, step)
        training_seconds = time.perf_counter() - started
        agent.save(run_dir / "models" / "latest.pt", metadata(step, use_best_paths=False))
        report = metadata(step, use_best_paths=True)
        report.update(
            training_completed=True,
            completed_episodes=completed_episodes,
            collision_episodes=collision_episodes,
            total_online_legs_collected=int(leg_buffer.total_pushed),
            baseline_step0_summary=baseline_step0_summary,
        )
        write_json(run_dir / "training_summary.json", report)

        # 最终在共享随机 100 套件上测试 best.pt（自动使用其绑定的 capability_best.pt 与 pointer_best.pt）
        _refresh_selector_caches()
        test_agent, test_encoder, test_meta = load_checkpoint(run_dir / "models" / "best.pt", resolved_dev)
        test_suite = load_or_create_suite(final_task, config["evaluation"]["test_seeds"], suite_root / "test.json")
        test_dec = copy.deepcopy(test_meta["decision"])
        test_dec["device"] = str(resolved_dev)
        test_kwargs = {"decision_config": test_dec}
        if config["evaluation"].get("selection_profile") == "task_cost":
            test_kwargs["cost_reference"] = config["evaluation"]["cost_reference"]
        summary, records = evaluate_suite(
            test_agent,
            test_encoder,
            test_suite,
            output_dir=run_dir / "evaluations" / "test_random",
            save_trajectories=True,
            **test_kwargs,
        )
        write_scalars(writer, "test/random", summary, total_steps)
        scene_records["test"] = [{"seed": r["seed"], "scene": r["scene"]} for r in records]
        write_json(run_dir / "evaluation_scenes.json", scene_records)
        print(
            f"[FINAL TEST In-Loop CoEvo] S={summary['success_rate']*100:.1f}% C={summary['collision_rate']*100:.1f}% "
            f"CF={summary['collision_free_success_rate']*100:.1f}% J={summary.get('success_actual_cost_mean')}",
            flush=True,
        )
    finally:
        for c in parent_conns:
            try:
                c.send(("close",))
                c.close()
            except Exception:
                pass
        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        window.flush(writer, step)
        writer.close()
    return run_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description="阶段 D 细粒度在线周期三元协同进化入口")
    parser.add_argument("-C", "--config", required=True, type=Path)
    parser.add_argument("--experiment", choices=sorted(CAPABILITY_EXPERIMENTS), default="pi1_capability_tour_coevo")
    parser.add_argument("--pretrained", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--capability-model", type=Path, default=None)
    parser.add_argument("--pointer-model", type=Path, default=None)
    parser.add_argument("--sync-interval", type=int, default=None, help="可选覆盖协同进化步数周期 ΔT")
    parser.add_argument("--num-envs", type=int, default=4, help="并行环境子进程数（安全上限 4）")
    parser.add_argument("--eval-freq", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    config = load_experiment_config(args.config, expected_name=args.experiment)
    decision_cfg = copy.deepcopy(config.get("decision", {}))
    if args.capability_model is not None:
        decision_cfg["model_path"] = str(args.capability_model)
    if args.pointer_model is not None:
        decision_cfg["pointer_model_path"] = str(args.pointer_model)
    config["decision"] = decision_cfg
    if args.sync_interval is not None:
        config.setdefault("coevolution", {})["sync_interval_steps"] = int(args.sync_interval)
    config["evaluation"] = resolve_selection_reference(
        config["evaluation"], calibration_path=args.calibration, pretrained=args.pretrained
    )
    if args.output_root:
        config["output"]["root"] = args.output_root
    if args.eval_freq is not None:
        config["evaluation"]["frequency"] = int(args.eval_freq)
    if args.smoke_test:
        config = smoke_config(config)
    config["device"] = args.device
    run_id = ("smoke_" if args.smoke_test else "") + timestamp()
    return [
        train_inloop_coevo(
            config,
            config["final_task"]["task"],
            int(seed),
            num_envs=args.num_envs,
            run_id=run_id,
            device=args.device,
            pretrained=args.pretrained,
        )
        for seed in config["seeds"]
    ]


if __name__ == "__main__":
    main()
