"""阶段 C 二阶能力转移超图构建、免物理仿真梦境评估与混合二阶搜索算法。

核心功能：
1. 利用冻结的 5 成员能力集成模型 C^(2)，通过最多两次 GPU 批量前向构建自包含的
   二阶能力转移超图 CapabilityGraph（节点特征、有向边特征、全局偏好特征及 3D 二阶转移张量）；
2. 在 CapabilityGraph 上实现零物理仿真的微秒级二阶巡回求值、精确后缀 Held-Karp DP、
   二阶感知 2-opt / Or-opt 局部搜索，以及面向任意规模 N 的专家教师求解器与指针引导束搜索。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from Decision.capability.features import (
    COST_METRICS,
    OMEGA_INDICES,
    attach_flow_memory_channels,
    build_corridor_grid,
    decode_terminal_state,
    extract_leg_vector,
    extract_leg_vector_v2,
    resolve_omega,
    wrap_angle,
)
from Decision.capability.model import CapabilityEnsemble
from Decision.capability_selector import _canonical_state

NODE_FEAT_DIM = 24
EDGE_FEAT_DIM = 16
GLOBAL_FEAT_DIM = 14


@dataclass
class CapabilityGraph:
    """单次决策时刻在剩余未访问点集上构建的二阶能力转移超图。"""

    m: int
    remaining: list[int]
    node_feats: np.ndarray  # (m, NODE_FEAT_DIM) float32
    edge_feats: np.ndarray  # (m, m, EDGE_FEAT_DIM) float32
    global_feats: np.ndarray  # (GLOBAL_FEAT_DIM,) float32
    first_viol: np.ndarray  # (m,) int32
    first_score: np.ndarray  # (m,) float64
    first_costs: np.ndarray  # (m, 5) float64
    first_p_coll: np.ndarray  # (m,) float64
    first_p_reach: np.ndarray  # (m,) float64
    first_min_clear: np.ndarray  # (m,) float64
    pair_viol: np.ndarray  # (m, m) int32
    pair_score: np.ndarray  # (m, m) float64
    goal_viol: np.ndarray  # (m,) int32
    goal_score: np.ndarray  # (m,) float64
    trans_viol: np.ndarray  # (m+1, m, m+1) int32, sentinel=m 代表 START / GOAL
    trans_score: np.ndarray  # (m+1, m, m+1) float64


def _effective_5d_weights(omega: np.ndarray, metric_weights: np.ndarray | None) -> np.ndarray:
    """将 3 维偏好 omega 或 5 维 metric_weights 统一表示为归一化的 5 维代价权重。"""
    if metric_weights is not None:
        w = np.asarray(metric_weights, dtype=np.float64).reshape(5)
        s = float(w.sum())
        return w / s if s > 0 else np.array([0.25, 0.25, 0.25, 0.25, 0.0], dtype=np.float64)
    w = np.zeros(5, dtype=np.float64)
    for k, idx in enumerate(OMEGA_INDICES):
        w[idx] = float(omega[k])
    s = float(w.sum())
    return w / s if s > 0 else w


def build_capability_graph(
    context: dict,
    ensemble: CapabilityEnsemble,
    pair_geom_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray | None, np.ndarray]],
    *,
    omega: np.ndarray,
    score_scales: np.ndarray,
    metric_weights: np.ndarray | None = None,
    kappa: float = 1.0,
    cost_kappa: float = 0.25,
    collision_threshold: float = 0.15,
    reach_threshold: float = 0.45,
    min_clear_threshold: float = -0.5,
    reach_penalty_weight: float = 2.0,
    collision_penalty_weight: float = 1.0,
    include_second_order: bool = True,
) -> CapabilityGraph:
    """通过批量能力模型推理构建当前决策状态的二阶能力转移超图。"""
    remaining = sorted(int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0))
    m = len(remaining)
    obstacles = context["obstacles"]
    map_size = np.asarray(context["map_size"], dtype=np.float64)
    boat_r = float(context["boat_radius"])
    current = np.asarray(context["current"], dtype=np.float64).reshape(2)
    pos0 = np.asarray(context["position"], dtype=np.float64).reshape(2)
    points = np.asarray(context["waypoints"], dtype=np.float64).reshape(-1, 2)
    goal_pos = np.asarray(context["goal"], dtype=np.float64).reshape(2)
    rem_pts = [points[i] for i in remaining]

    w5 = _effective_5d_weights(omega, metric_weights)
    scales = np.maximum(np.asarray(score_scales, dtype=np.float64).reshape(len(COST_METRICS)), 1e-6)

    def score_preds(pred: dict[str, np.ndarray], feas: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c_pess_norm = (pred["cost_mean"] + cost_kappa * pred["cost_std"]) / scales[None, :]
        if metric_weights is not None:
            pref = c_pess_norm @ w5
        else:
            idx = list(OMEGA_INDICES)
            pref = c_pess_norm[:, idx] @ omega
        p_reach = np.clip(pred["p_reach_lower"], 1e-3, 1.0)
        p_safe = np.clip(1.0 - pred["p_coll_upper"], 1e-3, 1.0)
        risk = reach_penalty_weight * (-np.log(p_reach)) + collision_penalty_weight * (-np.log(p_safe))
        total = (pref + risk).astype(np.float64)
        viol = (
            (feas < 0.5).astype(np.int32)
            + (pred["p_coll_upper"] > collision_threshold).astype(np.int32)
            + (pred["p_reach_lower"] < reach_threshold).astype(np.int32)
            + (pred["min_clear_lower"] < min_clear_threshold).astype(np.int32)
        )
        return viol, total, c_pess_norm

    # 全局上下文特征 (14,)
    vel = np.asarray(context.get("velocity", [0.0, 0.0, 0.0]), dtype=np.float64)
    vr = np.asarray(context.get("velocity_r", [0.0, 0.0, 0.0]), dtype=np.float64)
    heading = float(context.get("heading", 0.0))
    last_dir = context.get("last_path_direction")
    cur_dir = heading if last_dir is None else float(last_dir)
    tl = float(context.get("left_thrust", 0.0))
    tr = float(context.get("right_thrust", 0.0))
    global_feats = np.array(
        [
            vel[0] / 5.0,
            vel[1] / 5.0,
            vr[0] / 5.0,
            vr[1] / 5.0,
            vr[2],
            tl / 1000.0,
            tr / 1000.0,
            current[0] / 2.0,
            current[1] / 2.0,
            float(m) / 15.0,
            w5[0] + w5[1] + w5[2],  # 总效率类权重 (PL+PT+EC)
            w5[3],  # 平滑度权重
            w5[4],  # 安全裕度权重
            1.0 if metric_weights is not None else 0.0,
        ],
        dtype=np.float32,
    )

    if m == 0:
        return CapabilityGraph(
            m=0,
            remaining=[],
            node_feats=np.zeros((0, NODE_FEAT_DIM), dtype=np.float32),
            edge_feats=np.zeros((0, 0, EDGE_FEAT_DIM), dtype=np.float32),
            global_feats=global_feats,
            first_viol=np.zeros((0,), dtype=np.int32),
            first_score=np.zeros((0,), dtype=np.float64),
            first_costs=np.zeros((0, 5), dtype=np.float64),
            first_p_coll=np.zeros((0,), dtype=np.float64),
            first_p_reach=np.zeros((0,), dtype=np.float64),
            first_min_clear=np.zeros((0,), dtype=np.float64),
            pair_viol=np.zeros((0, 0), dtype=np.int32),
            pair_score=np.zeros((0, 0), dtype=np.float64),
            goal_viol=np.zeros((0,), dtype=np.int32),
            goal_score=np.zeros((0,), dtype=np.float64),
            trans_viol=np.zeros((1, 0, 1), dtype=np.int32),
            trans_score=np.zeros((1, 0, 1), dtype=np.float64),
        )

    # ---- Pass 1: 首段 (0..m-1) + 规范内段 (m..m+m(m-1)-1) + 规范返航段 (..m+m^2-1) ----
    feature_version = int(getattr(ensemble, "feature_version", 1))
    use_astar = False if feature_version == 2 else bool(ensemble.metadata.get("use_astar", True))
    flow_history = context.get("flow_history")
    step_flow_grids: dict[tuple[tuple[float, float], tuple[float, float]], np.ndarray] = {}

    def _pair_grid(a: np.ndarray, b: np.ndarray, is_ego: bool = False) -> tuple[np.ndarray | None, np.ndarray]:
        rp, gr = pair_geom_fn(a, b)
        if feature_version != 2:
            return rp, gr
        key = ((round(float(a[0]), 4), round(float(a[1]), 4)), (round(float(b[0]), 4), round(float(b[1]), 4)), bool(is_ego))
        g6 = step_flow_grids.get(key)
        if g6 is None:
            g6 = attach_flow_memory_channels(gr, a, b, current, flow_history=flow_history, is_ego_start=is_ego)
            step_flow_grids[key] = g6
        return None, g6

    def _leg_vec(st: dict, tgt: np.ndarray, rp: np.ndarray | None, is_ego: bool = False) -> np.ndarray:
        if feature_version == 2:
            return extract_leg_vector_v2(st, tgt, obstacles, map_size, boat_r, flow_history=flow_history, is_ego_start=is_ego)
        return extract_leg_vector(st, tgt, obstacles, map_size, boat_r, rp, use_astar=use_astar)

    p1_vecs, p1_grids, p1_feas = [], [], []
    first_ref_paths: list[np.ndarray | None] = []
    for j in range(m):
        rp, gr = _pair_grid(pos0, rem_pts[j], is_ego=True)
        first_ref_paths.append(rp)
        p1_vecs.append(_leg_vec(context, rem_pts[j], rp, is_ego=True))
        p1_grids.append(gr)
        p1_feas.append(1.0 if (not use_astar or rp is not None) else 0.0)

    pair_indices: list[tuple[int, int]] = []
    pair_ref_paths: dict[tuple[int, int], np.ndarray | None] = {}
    pair_analytic_detour: dict[tuple[int, int], float] = {}
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            rp, gr = _pair_grid(rem_pts[i], rem_pts[j])
            pair_ref_paths[(i, j)] = rp
            st_i = _canonical_state(rem_pts[i], rp, rem_pts[j], current)
            v_ij = _leg_vec(st_i, rem_pts[j], rp)
            p1_vecs.append(v_ij)
            pair_analytic_detour[(i, j)] = float(v_ij[16])
            p1_grids.append(gr)
            p1_feas.append(1.0 if (not use_astar or rp is not None) else 0.0)
            pair_indices.append((i, j))

    goal_ref_paths: list[np.ndarray | None] = []
    for i in range(m):
        rp_g, gr_g = _pair_grid(rem_pts[i], goal_pos)
        goal_ref_paths.append(rp_g)
        st_ig = _canonical_state(rem_pts[i], rp_g, goal_pos, current)
        p1_vecs.append(_leg_vec(st_ig, goal_pos, rp_g))
        p1_grids.append(gr_g)
        p1_feas.append(1.0 if (not use_astar or rp_g is not None) else 0.0)

    p1_pred = ensemble.predict(np.stack(p1_vecs, axis=0), np.stack(p1_grids, axis=0), kappa=kappa)
    p1_viol, p1_score, p1_cpess = score_preds(p1_pred, np.asarray(p1_feas, dtype=np.float32))

    first_viol = p1_viol[:m].copy()
    first_score = p1_score[:m].copy()
    first_costs = p1_pred["cost_mean"][:m].astype(np.float64)
    first_p_coll = p1_pred["p_coll_upper"][:m].astype(np.float64)
    first_p_reach = p1_pred["p_reach_lower"][:m].astype(np.float64)
    first_min_clear = p1_pred["min_clear_lower"][:m].astype(np.float64)
    first_cpess = p1_cpess[:m]

    num_pairs = m * (m - 1)
    goal_offset = m + num_pairs
    goal_viol = p1_viol[goal_offset : goal_offset + m].copy()
    goal_score = p1_score[goal_offset : goal_offset + m].copy()

    pair_viol = np.zeros((m, m), dtype=np.int32)
    pair_score = np.full((m, m), 1e6, dtype=np.float64)
    pair_cpess = np.zeros((m, m, 5), dtype=np.float64)
    pair_p_coll = np.zeros((m, m), dtype=np.float64)
    pair_p_reach = np.ones((m, m), dtype=np.float64)
    pair_min_clear = np.zeros((m, m), dtype=np.float64)

    for offset, (i, j) in enumerate(pair_indices, start=m):
        pair_viol[i, j] = int(p1_viol[offset])
        pair_score[i, j] = float(p1_score[offset])
        pair_cpess[i, j] = p1_cpess[offset]
        pair_p_coll[i, j] = float(p1_pred["p_coll_upper"][offset])
        pair_p_reach[i, j] = float(p1_pred["p_reach_lower"][offset])
        pair_min_clear[i, j] = float(p1_pred["min_clear_lower"][offset])

    sentinel = m
    trans_viol = np.zeros((m + 1, m, m + 1), dtype=np.int32)
    trans_score = np.full((m + 1, m, m + 1), 1e6, dtype=np.float64)

    # 先以一阶规范边作为缺省值填充 trans_viol / trans_score
    for curr in range(m):
        trans_viol[:, curr, sentinel] = goal_viol[curr]
        trans_score[:, curr, sentinel] = goal_score[curr]
        for nxt in range(m):
            if nxt != curr:
                trans_viol[:, curr, nxt] = pair_viol[curr, nxt]
                trans_score[:, curr, nxt] = pair_score[curr, nxt]

    # ---- Pass 2: 完整二阶转移边 (prev -> curr -> nxt) ----
    if include_second_order and m >= 2:
        arrival_states: dict[tuple[int, int], dict] = {}
        for j in range(m):
            arrival_states[(sentinel, j)] = decode_terminal_state(
                pos0, rem_pts[j], p1_pred["term_mean"][j], current
            )
        for offset, (i, j) in enumerate(pair_indices, start=m):
            arrival_states[(i, j)] = decode_terminal_state(
                rem_pts[i], rem_pts[j], p1_pred["term_mean"][offset], current
            )

        p2_keys: list[tuple[int, int, int]] = []
        p2_vecs, p2_grids, p2_feas = [], [], []
        # 当 m > 8 时，仅对每个节点的 Top-6 低代价入边与 Top-6 低代价出边计算二阶转移修正，
        # 其余远距跨区边直接沿用 Pass 1 一阶规范评分，将 O(m^3) 缩减至 O(36m) 且不损失束搜索分支精度。
        if m > 8:
            allowed_in: dict[int, set[int]] = {}
            allowed_out: dict[int, set[int]] = {}
            for c in range(m):
                in_cands = sorted(
                    [p for p in range(m) if p != c],
                    key=lambda p: (int(pair_viol[p, c]), float(pair_score[p, c])),
                )[:6]
                allowed_in[c] = set(in_cands) | {sentinel}
                out_cands = sorted(
                    [n for n in range(m) if n != c],
                    key=lambda n: (int(pair_viol[c, n]), float(pair_score[c, n])),
                )[:6]
                allowed_out[c] = set(out_cands)

        for (prev, curr), st_curr in arrival_states.items():
            if m > 8 and prev not in allowed_in[curr]:
                continue
            pos_c = rem_pts[curr]
            for nxt in range(m):
                if nxt == curr or nxt == prev:
                    continue
                if m > 8 and prev != sentinel and nxt not in allowed_out[curr]:
                    continue
                rp = pair_ref_paths[(curr, nxt)]
                _, gr = _pair_grid(pos_c, rem_pts[nxt])
                p2_vecs.append(_leg_vec(st_curr, rem_pts[nxt], rp))
                p2_grids.append(gr)
                p2_feas.append(1.0 if (not use_astar or rp is not None) else 0.0)
                p2_keys.append((prev, curr, nxt))
            rp_g = goal_ref_paths[curr]
            _, gr_g = _pair_grid(pos_c, goal_pos)
            p2_vecs.append(_leg_vec(st_curr, goal_pos, rp_g))
            p2_grids.append(gr_g)
            p2_feas.append(1.0 if (not use_astar or rp_g is not None) else 0.0)
            p2_keys.append((prev, curr, sentinel))

        p2_pred = ensemble.predict(np.stack(p2_vecs, axis=0), np.stack(p2_grids, axis=0), kappa=kappa)
        p2_viol, p2_score, _ = score_preds(p2_pred, np.asarray(p2_feas, dtype=np.float32))
        for idx, (prev, curr, nxt) in enumerate(p2_keys):
            trans_viol[prev, curr, nxt] = int(p2_viol[idx])
            trans_score[prev, curr, nxt] = float(p2_score[idx])
    elif m == 1:
        st_0 = decode_terminal_state(pos0, rem_pts[0], p1_pred["term_mean"][0], current)
        rp_g, gr_g = _pair_grid(rem_pts[0], goal_pos)
        v_g = _leg_vec(st_0, goal_pos, rp_g)
        p_g = ensemble.predict(v_g[None, :], gr_g[None, :], kappa=kappa)
        vg, sg, _ = score_preds(p_g, np.array([1.0 if (not use_astar or rp_g is not None) else 0.0], dtype=np.float32))
        trans_viol[sentinel, 0, sentinel] = int(vg[0])
        trans_score[sentinel, 0, sentinel] = float(sg[0])

    # ---- 组装节点特征 (m, 24) 与有向边特征 (m, m, 16) ----
    pts_arr = np.stack(rem_pts, axis=0)
    centroid = np.mean(pts_arr, axis=0)
    node_feats = np.zeros((m, NODE_FEAT_DIM), dtype=np.float32)
    edge_feats = np.zeros((m, m, EDGE_FEAT_DIM), dtype=np.float32)

    for i in range(m):
        pi = rem_pts[i]
        d_start = pi - pos0
        l_start = float(np.hypot(d_start[0], d_start[1]))
        ang_start = float(math.atan2(d_start[1], d_start[0])) if l_start > 1e-9 else 0.0
        rel_ang = wrap_angle(ang_start - cur_dir)
        dir_start = d_start / max(l_start, 1e-6)
        cur_proj = float(np.dot(current, dir_start))

        d_goal = goal_pos - pi
        l_goal = float(np.hypot(d_goal[0], d_goal[1]))

        d_cent = pi - centroid
        ang_cent = float(math.atan2(d_cent[1], d_cent[0])) if float(np.hypot(d_cent[0], d_cent[1])) > 1e-9 else 0.0

        other_out = [pair_score[i, j] for j in range(m) if j != i]
        other_in = [pair_score[j, i] for j in range(m) if j != i]
        min_out = float(min(other_out)) if other_out else float(goal_score[i])
        min_in = float(min(other_in)) if other_in else float(first_score[i])

        node_feats[i, 0:2] = (d_start / 200.0).astype(np.float32)
        node_feats[i, 2] = float(l_start / 200.0)
        node_feats[i, 3] = float(math.cos(rel_ang))
        node_feats[i, 4] = float(math.sin(rel_ang))
        node_feats[i, 5:7] = (d_goal / 200.0).astype(np.float32)
        node_feats[i, 7] = float(l_goal / 200.0)
        node_feats[i, 8] = float(cur_proj / 2.0)
        node_feats[i, 9:14] = np.clip(first_cpess[i], 0.0, 10.0).astype(np.float32)
        node_feats[i, 14] = float(first_p_coll[i])
        node_feats[i, 15] = float(first_p_reach[i])
        node_feats[i, 16] = float(np.clip(first_min_clear[i] / 10.0, -1.0, 4.0))
        node_feats[i, 17] = 1.0 if first_viol[i] == 0 else 0.0
        node_feats[i, 18] = float(np.clip(first_score[i] / 10.0, 0.0, 10.0))
        node_feats[i, 19] = float(np.clip(goal_score[i] / 10.0, 0.0, 10.0))
        node_feats[i, 20] = 1.0 if goal_viol[i] == 0 else 0.0
        node_feats[i, 21] = float(np.clip(min_out / 10.0, 0.0, 10.0))
        node_feats[i, 22] = float(np.clip(min_in / 10.0, 0.0, 10.0))
        node_feats[i, 23] = float(math.cos(ang_cent))

        for j in range(m):
            if i == j:
                continue
            pj = rem_pts[j]
            dij = pj - pi
            lij = float(np.hypot(dij[0], dij[1]))
            dir_ij = dij / max(lij, 1e-6)
            cur_ij = float(np.dot(current, dir_ij))
            rp_ij = pair_ref_paths[(i, j)]
            if not use_astar:
                detour = float(pair_analytic_detour.get((i, j), 0.0))
            elif rp_ij is not None and len(rp_ij) >= 2:
                segs = np.diff(rp_ij, axis=0)
                ref_len = float(np.sum(np.hypot(segs[:, 0], segs[:, 1])))
                detour = float(np.clip(ref_len / max(lij, 1.0) - 1.0, 0.0, 3.0))
            else:
                detour = 3.0

            edge_feats[i, j, 0:2] = (dij / 200.0).astype(np.float32)
            edge_feats[i, j, 2] = float(lij / 200.0)
            edge_feats[i, j, 3] = detour
            edge_feats[i, j, 4] = float(cur_ij / 2.0)
            edge_feats[i, j, 5:10] = np.clip(pair_cpess[i, j], 0.0, 10.0).astype(np.float32)
            edge_feats[i, j, 10] = float(pair_p_coll[i, j])
            edge_feats[i, j, 11] = float(pair_p_reach[i, j])
            edge_feats[i, j, 12] = float(np.clip(pair_min_clear[i, j] / 10.0, -1.0, 4.0))
            edge_feats[i, j, 13] = 1.0 if pair_viol[i, j] == 0 else 0.0
            edge_feats[i, j, 14] = float(np.clip(pair_score[i, j] / 10.0, 0.0, 10.0))
            edge_feats[i, j, 15] = float(np.clip(trans_score[sentinel, i, j] / 10.0, 0.0, 10.0))

    return CapabilityGraph(
        m=m,
        remaining=remaining,
        node_feats=node_feats,
        edge_feats=edge_feats,
        global_feats=global_feats,
        first_viol=first_viol,
        first_score=first_score,
        first_costs=first_costs,
        first_p_coll=first_p_coll,
        first_p_reach=first_p_reach,
        first_min_clear=first_min_clear,
        pair_viol=pair_viol,
        pair_score=pair_score,
        goal_viol=goal_viol,
        goal_score=goal_score,
        trans_viol=trans_viol,
        trans_score=trans_score,
    )


def eval_tour_on_graph(graph: CapabilityGraph, seq_local: list[int] | tuple[int, ...]) -> tuple[int, float]:
    """在 CapabilityGraph 上用 3D 张量快速计算一条巡回序列 (0..m-1 的排列) 的二阶总违约与总代价。"""
    m = graph.m
    if m == 0 or not seq_local:
        return 0, 0.0
    sentinel = m
    first = int(seq_local[0])
    total_v = int(graph.first_viol[first])
    total_s = float(graph.first_score[first])
    prev = sentinel
    curr = first
    tv = graph.trans_viol
    ts = graph.trans_score
    for nxt in seq_local[1:]:
        nxt_i = int(nxt)
        total_v += int(tv[prev, curr, nxt_i])
        total_s += float(ts[prev, curr, nxt_i])
        prev, curr = curr, nxt_i
    total_v += int(tv[prev, curr, sentinel])
    total_s += float(ts[prev, curr, sentinel])
    return total_v, total_s


def solve_exact_dp_on_graph(
    graph: CapabilityGraph,
) -> tuple[int, list[int], tuple[int, float], dict[int, tuple[int, float]]]:
    """在 CapabilityGraph 上用自底向上（反向）二阶 Held-Karp DP 求精确全局最优巡回及全部首动作的精确 Q*(s, j)（m <= 8）。"""
    m = graph.m
    sentinel = m
    if m == 1:
        v = int(graph.first_viol[0]) + int(graph.trans_viol[sentinel, 0, sentinel])
        s = float(graph.first_score[0]) + float(graph.trans_score[sentinel, 0, sentinel])
        return 0, [0, sentinel], (v, s), {0: (v, s)}

    tv = graph.trans_viol
    ts = graph.trans_score

    # 按 mask 中 1 的个数分层：mask_by_cnt[cnt] 保存所有 popcount == cnt 的位掩码
    masks_by_cnt: list[list[int]] = [[] for _ in range(m + 1)]
    for mask in range(1, 1 << m):
        masks_by_cnt[mask.bit_count()].append(mask)

    # rem_v[mask, prev, curr] 与 rem_s[mask, prev, curr] 保存从 (mask, prev, curr) 走完剩余点并回基地的最优剩余代价
    # 为节省内存并支持回溯，仅保留当前层与下一层，并用 choice[cnt][(mask, prev, curr)] 记录最优下一跳 nxt
    choices: list[dict[tuple[int, int, int], int]] = [{} for _ in range(m + 1)]
    nxt_layer: dict[tuple[int, int, int], tuple[int, float]] = {}

    full_mask = (1 << m) - 1
    for curr in range(m):
        for prev in range(m):
            if prev == curr:
                continue
            nxt_layer[(full_mask, prev, curr)] = (
                int(tv[prev, curr, sentinel]),
                float(ts[prev, curr, sentinel]),
            )

    for cnt in range(m - 1, 0, -1):
        cur_layer: dict[tuple[int, int, int], tuple[int, float]] = {}
        cur_choices = choices[cnt]
        for mask in masks_by_cnt[cnt]:
            in_nodes = [u for u in range(m) if (mask & (1 << u))]
            out_nodes = [u for u in range(m) if not (mask & (1 << u))]
            for curr in in_nodes:
                prev_candidates = [sentinel] if cnt == 1 else [p for p in in_nodes if p != curr]
                for prev in prev_candidates:
                    best_v = 10**9
                    best_s = float("inf")
                    best_nxt = out_nodes[0]
                    for nxt in out_nodes:
                        rv, rs = nxt_layer[(mask | (1 << nxt), curr, nxt)]
                        cand_v = int(tv[prev, curr, nxt]) + rv
                        cand_s = float(ts[prev, curr, nxt]) + rs
                        if cand_v < best_v or (
                            cand_v == best_v and (cand_s < best_s - 1e-12 or (abs(cand_s - best_s) <= 1e-12 and nxt < best_nxt))
                        ):
                            best_v, best_s, best_nxt = cand_v, cand_s, nxt
                    key = (mask, prev, curr)
                    cur_layer[key] = (best_v, best_s)
                    cur_choices[key] = best_nxt
        nxt_layer = cur_layer

    best_by_first: dict[int, tuple[int, float]] = {}
    for j in range(m):
        rv, rs = nxt_layer[(1 << j, sentinel, j)]
        best_by_first[j] = (int(graph.first_viol[j]) + rv, float(graph.first_score[j]) + rs)

    best_first = min(range(m), key=lambda j: (best_by_first[j][0], best_by_first[j][1], j))
    best_val = best_by_first[best_first]

    # 正向回溯全局最优序列
    seq = [best_first]
    mask = 1 << best_first
    prev = sentinel
    curr = best_first
    for cnt in range(1, m):
        nxt = choices[cnt][(mask, prev, curr)]
        seq.append(nxt)
        mask |= 1 << nxt
        prev, curr = curr, nxt
    seq.append(sentinel)
    return best_first, seq, best_val, best_by_first


def _solve_exact_suffix(
    tv: np.ndarray,
    ts: np.ndarray,
    sentinel: int,
    prev_node: int,
    curr_node: int,
    rem_nodes: tuple[int, ...],
) -> tuple[int, float, list[int]]:
    """对剩余未访问子集 rem_nodes (|rem_nodes| <= 6) 用精确二阶 DP 求从 (prev_node, curr_node) 出发直到返航的最优后缀。"""
    k = len(rem_nodes)
    if k == 0:
        return int(tv[prev_node, curr_node, sentinel]), float(ts[prev_node, curr_node, sentinel]), []
    if k == 1:
        u = rem_nodes[0]
        v = int(tv[prev_node, curr_node, u]) + int(tv[curr_node, u, sentinel])
        s = float(ts[prev_node, curr_node, u]) + float(ts[curr_node, u, sentinel])
        return v, s, [u]

    layers: list[dict[tuple[int, int, int], tuple[int, float, tuple[int, int, int] | None]]] = [
        {} for _ in range(k + 1)
    ]
    for idx, u in enumerate(rem_nodes):
        layers[1][(1 << idx, curr_node, idx)] = (
            int(tv[prev_node, curr_node, u]),
            float(ts[prev_node, curr_node, u]),
            None,
        )

    for cnt in range(1, k):
        cur_l = layers[cnt]
        nxt_l = layers[cnt + 1]
        for key, (cv, cs, _) in cur_l.items():
            mask, p_node, c_idx = key
            c_node = rem_nodes[c_idx]
            for n_idx, n_node in enumerate(rem_nodes):
                bit = 1 << n_idx
                if mask & bit:
                    continue
                nv = cv + int(tv[p_node, c_node, n_node])
                ns = cs + float(ts[p_node, c_node, n_node])
                nkey = (mask | bit, c_node, n_idx)
                ex = nxt_l.get(nkey)
                if ex is None or nv < ex[0] or (nv == ex[0] and ns < ex[1] - 1e-12):
                    nxt_l[nkey] = (nv, ns, key)

    best_v = 10**9
    best_s = float("inf")
    best_key = None
    for key, (cv, cs, _) in layers[k].items():
        _, p_node, c_idx = key
        c_node = rem_nodes[c_idx]
        tv_end = cv + int(tv[p_node, c_node, sentinel])
        ts_end = cs + float(ts[p_node, c_node, sentinel])
        if tv_end < best_v or (tv_end == best_v and ts_end < best_s - 1e-12):
            best_v, best_s, best_key = tv_end, ts_end, key

    suffix: list[int] = []
    cur = best_key
    l_idx = k
    while cur is not None:
        suffix.append(rem_nodes[cur[2]])
        cur = layers[l_idx][cur][2]
        l_idx -= 1
    suffix.reverse()
    return best_v, best_s, suffix


def second_order_local_search(
    graph: CapabilityGraph,
    init_seq: list[int],
    *,
    keep_first: bool = False,
    max_iters: int = 20,
) -> tuple[list[int], int, float]:
    """在二阶转移张量上执行 2-opt 区间翻转 + Or-opt 单点重插入精修。"""
    seq = [int(x) for x in init_seq if 0 <= int(x) < graph.m]
    m = len(seq)
    best_v, best_s = eval_tour_on_graph(graph, seq)
    if m <= 2:
        return seq, best_v, best_s

    start_idx = 1 if keep_first else 0
    for _ in range(max_iters):
        improved = False
        # 1) 2-opt 区间反转
        for i in range(start_idx, m - 1):
            for j in range(i + 1, m):
                cand = seq[:i] + seq[i : j + 1][::-1] + seq[j + 1 :]
                cv, cs = eval_tour_on_graph(graph, cand)
                if cv < best_v or (cv == best_v and cs < best_s - 1e-9):
                    seq, best_v, best_s = cand, cv, cs
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # 2) Or-opt 单节点重插入
        for i in range(start_idx, m):
            node = seq[i]
            rest = seq[:i] + seq[i + 1 :]
            for pos in range(start_idx, m):
                if pos == i:
                    continue
                cand = rest[:pos] + [node] + rest[pos:]
                cv, cs = eval_tour_on_graph(graph, cand)
                if cv < best_v or (cv == best_v and cs < best_s - 1e-9):
                    seq, best_v, best_s = cand, cv, cs
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    return seq, best_v, best_s


def _beam_rollout_from_first(
    graph: CapabilityGraph,
    first_node: int,
    node_priors: np.ndarray | None = None,
    *,
    beam_width: int = 12,
    branch_k: int = 6,
    suffix_dp_threshold: int = 5,
    prior_weight: float = 0.15,
) -> tuple[list[int], int, float]:
    """强制以 first_node 为首动作，执行二阶受限束搜索 + 精确 DP 后缀 + 二阶局部搜索精修。"""
    m = graph.m
    sentinel = m
    if m == 1:
        v, s = eval_tour_on_graph(graph, [0])
        return [0], v, s

    tv = graph.trans_viol
    ts = graph.trans_score
    full_mask = (1 << m) - 1

    # 束状态：(viol, guide_score, true_score, mask, prev, curr, path_tuple)
    v0 = int(graph.first_viol[first_node])
    s0 = float(graph.first_score[first_node])
    beam: list[tuple[int, float, float, int, int, int, tuple[int, ...]]] = [
        (v0, s0, s0, 1 << first_node, sentinel, first_node, (first_node,))
    ]

    steps_before_suffix = max(1, m - suffix_dp_threshold)
    for _ in range(1, steps_before_suffix):
        candidates_map: dict[tuple[int, int, int], tuple[int, float, float, int, int, int, tuple[int, ...]]] = {}
        for cv, cg, cs, mask, prev, curr, path in beam:
            unvisited = [u for u in range(m) if not (mask & (1 << u))]
            # 计算各候选扩展的引导分（二阶边代价 + 下一跳最小出边前瞻 - 指针先验奖励）
            scored_u = []
            for u in unvisited:
                ev = int(tv[prev, curr, u])
                es = float(ts[prev, curr, u])
                bonus = float(node_priors[u]) * prior_weight if node_priors is not None else 0.0
                scored_u.append((ev, es - bonus, es, u))
            scored_u.sort(key=lambda x: (x[0], x[1]))
            for ev, eg, es, u in scored_u[:branch_k]:
                nv = cv + ev
                ng = cg + eg
                ns = cs + es
                nmask = mask | (1 << u)
                nkey = (nmask, curr, u)
                ex = candidates_map.get(nkey)
                if ex is None or nv < ex[0] or (nv == ex[0] and ng < ex[1] - 1e-12):
                    candidates_map[nkey] = (nv, ng, ns, nmask, curr, u, (*path, u))

        all_cands = list(candidates_map.values())
        all_cands.sort(key=lambda x: (x[0], x[1]))
        beam = all_cands[:beam_width]

    # 对束中的前缀用精确二阶后缀 DP 闭合，并取 Top-3 执行局部搜索精修
    completed: list[tuple[int, float, list[int]]] = []
    for cv, _, cs, mask, prev, curr, path in beam:
        rem_nodes = tuple(u for u in range(m) if not (mask & (1 << u)))
        sv, ss, suffix = _solve_exact_suffix(tv, ts, sentinel, prev, curr, rem_nodes)
        completed.append((cv + sv, cs + ss, [*path, *suffix]))

    completed.sort(key=lambda x: (x[0], x[1]))
    best_v, best_s, best_seq = completed[0]
    for _, _, cand_seq in completed[:3]:
        ls_seq, lv, ls = second_order_local_search(graph, cand_seq, keep_first=True, max_iters=15)
        if lv < best_v or (lv == best_v and ls < best_s - 1e-9):
            best_v, best_s, best_seq = lv, ls, ls_seq

    return best_seq, best_v, best_s


def solve_expert_on_graph(
    graph: CapabilityGraph,
    *,
    exact_limit: int = 8,
    beam_width: int = 12,
    suffix_dp_threshold: int = 5,
) -> tuple[int, list[int], tuple[int, float], dict[int, tuple[int, float]]]:
    """梦境专家教师求解器：m <= exact_limit 时用精确二阶 DP，m > exact_limit 时对每个首动作求二阶束搜索+后缀DP+2-opt最优巡回。"""
    m = graph.m
    sentinel = m
    if m <= exact_limit:
        return solve_exact_dp_on_graph(graph)

    best_by_first: dict[int, tuple[int, float]] = {}
    seqs_by_first: dict[int, list[int]] = {}
    for j in range(m):
        seq, tv, ts = _beam_rollout_from_first(
            graph,
            j,
            node_priors=None,
            beam_width=beam_width,
            branch_k=6,
            suffix_dp_threshold=suffix_dp_threshold,
        )
        best_by_first[j] = (tv, ts)
        seqs_by_first[j] = seq

    # 全局不锁首点的二阶局部搜索精修，看是否能进一步改进并反哺对应首动作
    best_first = min(range(m), key=lambda j: (best_by_first[j][0], best_by_first[j][1], j))
    global_seq, gv, gs = second_order_local_search(
        graph, seqs_by_first[best_first], keep_first=False, max_iters=25
    )
    gf = int(global_seq[0])
    if (gv, gs) < best_by_first[gf]:
        best_by_first[gf] = (gv, gs)
        seqs_by_first[gf] = global_seq

    best_first = min(range(m), key=lambda j: (best_by_first[j][0], best_by_first[j][1], j))
    best_val = best_by_first[best_first]
    best_planned = [*seqs_by_first[best_first], sentinel]
    return best_first, best_planned, best_val, best_by_first


def pointer_guided_search_on_graph(
    graph: CapabilityGraph,
    log_probs: np.ndarray,
    q_preds: np.ndarray,
    *,
    exact_dp_threshold: int = 6,
    beam_width: int = 12,
    top_first_k: int = 4,
    branch_k: int = 5,
    suffix_dp_threshold: int = 5,
) -> tuple[int, list[int], tuple[int, float], dict[int, tuple[int, float]]]:
    """在线指针引导二阶混合规划：
    - 当剩余点数 m <= exact_dp_threshold 时，直接运行精确二阶 Held-Karp DP；
    - 当 m > exact_dp_threshold 时，由指针网络选出 Top-K 首动作候选，并用指针先验引导二阶束搜索 + 精确后缀 DP + 2-opt 精修。
    """
    m = graph.m
    sentinel = m
    if m <= exact_dp_threshold:
        return solve_exact_dp_on_graph(graph)

    # 结合指针策略 log_probs、预测相对代价 q_preds 与首段违约数排序候选首动作
    combined_prior = log_probs - 0.5 * q_preds
    ranked_first = sorted(
        range(m),
        key=lambda j: (int(graph.first_viol[j]), -float(combined_prior[j]), float(graph.first_score[j]), j),
    )
    candidate_firsts = ranked_first[: min(m, max(1, int(top_first_k)))]

    best_by_first: dict[int, tuple[int, float]] = {}
    seqs_by_first: dict[int, list[int]] = {}
    for j in candidate_firsts:
        seq, tv, ts = _beam_rollout_from_first(
            graph,
            j,
            node_priors=combined_prior,
            beam_width=beam_width,
            branch_k=branch_k,
            suffix_dp_threshold=suffix_dp_threshold,
            prior_weight=0.20,
        )
        best_by_first[j] = (tv, ts)
        seqs_by_first[j] = seq

    best_first = min(candidate_firsts, key=lambda j: (best_by_first[j][0], best_by_first[j][1], j))
    # 全局再做一轮不固定首点的 2-opt / Or-opt 精修
    g_seq, gv, gs = second_order_local_search(
        graph, seqs_by_first[best_first], keep_first=False, max_iters=20
    )
    gf = int(g_seq[0])
    if gf not in best_by_first or (gv, gs) < best_by_first[gf]:
        best_by_first[gf] = (gv, gs)
        seqs_by_first[gf] = g_seq
    if (gv, gs) < best_by_first[best_first]:
        best_first = gf

    best_val = best_by_first[best_first]
    planned = [*seqs_by_first[best_first], sentinel]
    return best_first, planned, best_val, best_by_first
