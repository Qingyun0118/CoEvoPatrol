"""阶段 C 免物理仿真梦境数据集生成与边偏置图注意力指针网络训练入口。

核心流程：
1. 在独立种子段（默认 90000 起，与全部验证/测试/标定种子严格隔离）生成 N in {6, 8, 10, 12, 15}
   的多尺度场景，不执行物理子步积分，直接利用阶段 D 收敛的能力模型 C^(2) 构建梦境二阶转移超图；
2. 同时抽取回合初状态与由 C^(2) 终态头推进的中途跨航段状态，调用二阶专家求解器计算各候选首动作的
   最优闭合巡回价值 Q*(s, j)；
3. 采用专家交叉熵 + Boltzmann 软分布 KL 散度 + 相对二阶 Q 值平滑 L1 联合损失训练 CapabilityPointerNet，
   并在独立梦境验证集上对比指针网络、一阶能力贪心与最近邻的 Top-1/Top-2 命中率及二阶巡回相对最优间隙。
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from Decision.capability.features import (
    COST_METRICS,
    attach_flow_memory_channels,
    build_corridor_grid,
    build_static_corridor_grid_v2,
    decode_terminal_state,
    extract_leg_vector,
    extract_leg_vector_v2,
    resolve_omega,
)
from Decision.capability.model import CapabilityEnsemble
from Decision.geometry import ReferencePlanner
from Decision.pointer.graph import (
    EDGE_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    NODE_FEAT_DIM,
    build_capability_graph,
    solve_expert_on_graph,
)
from Decision.pointer.model import CapabilityPointerNet
from Env.env import USVEnv
from runtime import project_path, seed_everything, write_json

DEFAULT_CAPABILITY_MODEL = "Results/capability_stage_d/capability_r2/model/capability_ensemble.pt"
DEFAULT_CALIBRATION = "Results/decision_calibration/pi_a_20_8.json"
DEFAULT_OUTPUT_DIR = "Results/capability_stage_c"


def _sample_preference(rng: np.random.Generator, cost_means: list[float], j_scales: list[float]):
    """在梦境训练中混合采样代表性偏好预设与连续 Dirichlet 偏好。"""
    u = float(rng.random())
    if u < 0.22:
        return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64), None, np.asarray(cost_means, dtype=np.float64)
    if u < 0.38:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64), None, np.asarray(cost_means, dtype=np.float64)
    if u < 0.54:
        return np.array([0.1, 0.0, 0.9], dtype=np.float64), None, np.asarray(cost_means, dtype=np.float64)
    if u < 0.72:
        return (
            np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64),
            np.array([0.25, 0.25, 0.25, 0.25, 0.0], dtype=np.float64),
            np.asarray(j_scales, dtype=np.float64),
        )
    alpha = rng.dirichlet([1.2, 1.2, 1.2])
    return resolve_omega(alpha), None, np.asarray(cost_means, dtype=np.float64)


def collect_dream_dataset(
    capability_model_path: str | Path,
    calibration_path: str | Path,
    output_dir: str | Path,
    *,
    scales_n: tuple[int, ...] = (6, 8, 10, 12, 15),
    scenes_per_scale: int = 110,
    start_seed: int = 90000,
    device: str = "cuda",
    safety_first: bool = False,
    collision_threshold: float = 0.15,
    collision_penalty_weight: float = 1.0,
) -> Path:
    """在冻结能力模型 C^(2) 的梦境超图上采集多尺度二阶专家巡回样本（零物理步仿真）。"""
    t0 = time.perf_counter()
    cap_path = project_path(capability_model_path).resolve()
    cal_data = json.loads(project_path(calibration_path).read_text(encoding="utf-8"))
    ensemble = CapabilityEnsemble.load(cap_path, device=device)
    feature_version = int(getattr(ensemble, "feature_version", 1))
    cost_means = list(ensemble.metadata.get("cost_means", [103.79, 35.22, 61092.52, 1.106, 225.27]))
    j_scales = list(cal_data["scales"]) + [float(cost_means[4])]

    out_dir = project_path(output_dir) / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    max_m = max(scales_n)

    node_list = []
    edge_list = []
    glob_list = []
    mask_list = []
    m_list = []
    target_idx_list = []
    q_delta_list = []
    first_viol_list = []
    first_score_list = []
    nn_idx_list = []
    split_list = []

    rng = np.random.default_rng(start_seed)
    total_scenes = 0

    for s_idx, n_wp in enumerate(scales_n):
        env_std = USVEnv(
            num_waypoints=int(n_wp),
            num_obstacles=20,
            num_vortices=8,
            closed_loop=True,
            target_selection="nearest_on_reach",
        )
        env_dense = (
            USVEnv(
                num_waypoints=int(n_wp),
                num_obstacles=32,
                num_vortices=12,
                obstacle_radius=4.3,
                clearance=7.5,
                vortex_core_radius_range=[5.5, 8.5],
                vortex_edge_speed_range=[1.3, 1.9],
                background_current=[0.30, 0.18],
                closed_loop=True,
                target_selection="nearest_on_reach",
                max_sampling_attempts=10000,
            )
            if safety_first
            else None
        )
        try:
            for ep in range(scenes_per_scale):
                scene_seed = int(start_seed + s_idx * 2000 + ep)
                env = env_dense if (env_dense is not None and (ep % 2 == 1)) else env_std
                env.reset(seed=scene_seed)
                total_scenes += 1
                # 按场景种子严格划分 train (85%) / val (15%)
                split = 1 if (ep % 20 >= 17) else 0

                base_ctx = env.decision_context()
                use_astar = False if feature_version == 2 else bool(ensemble.metadata.get("use_astar", True))
                planner = ReferencePlanner(base_ctx, 2.0, 1.0) if use_astar else None
                obstacles = base_ctx["obstacles"]
                map_size = np.asarray(base_ctx["map_size"], dtype=np.float64)
                boat_r = float(base_ctx["boat_radius"])
                geom_cache: dict[tuple[tuple[float, float], tuple[float, float]], tuple[np.ndarray | None, np.ndarray]] = {}

                def pair_geom(a: np.ndarray, b: np.ndarray):
                    ka = (round(float(a[0]), 4), round(float(a[1]), 4))
                    kb = (round(float(b[0]), 4), round(float(b[1]), 4))
                    key = (ka, kb)
                    cached = geom_cache.get(key)
                    if cached is not None:
                        return cached
                    if feature_version == 2:
                        gr = build_static_corridor_grid_v2(a, b, obstacles, map_size, boat_r)
                        geom_cache[key] = (None, gr)
                        return None, gr
                    if not use_astar:
                        gr = build_corridor_grid(a, b, obstacles, map_size, boat_r, None, use_astar=False)
                        geom_cache[key] = (None, gr)
                        return None, gr
                    rev = geom_cache.get((kb, ka))
                    if rev is not None:
                        rev_rp = rev[0]
                        rp = None if rev_rp is None else rev_rp[::-1].copy()
                    else:
                        rp = planner.path(a, b)
                    gr = build_corridor_grid(a, b, obstacles, map_size, boat_r, rp, use_astar=True)
                    geom_cache[key] = (rp, gr)
                    return rp, gr

                if safety_first:
                    u_pref = float(rng.random())
                    if u_pref < 0.55:
                        omega = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
                        mw = np.array([0.225, 0.225, 0.225, 0.225, 0.10], dtype=np.float64)
                        sc = np.asarray(j_scales, dtype=np.float64)
                    elif u_pref < 0.80:
                        omega = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
                        mw = np.array([0.25, 0.25, 0.25, 0.25, 0.0], dtype=np.float64)
                        sc = np.asarray(j_scales, dtype=np.float64)
                    else:
                        omega = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
                        mw = None
                        sc = np.asarray(cost_means, dtype=np.float64)
                else:
                    omega, mw, sc = _sample_preference(rng, cost_means, j_scales)
                graph0 = build_capability_graph(
                    base_ctx,
                    ensemble,
                    pair_geom,
                    omega=omega,
                    score_scales=sc,
                    metric_weights=mw,
                    collision_threshold=collision_threshold,
                    collision_penalty_weight=collision_penalty_weight,
                    include_second_order=True,
                )
                best_first, planned, _, best_by_first = solve_expert_on_graph(
                    graph0, exact_limit=7, beam_width=10, suffix_dp_threshold=5
                )

                def record_sample(g, ctx_curr, bf, b_by_f):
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
                    # 动态保证违规惩罚严格大于当前图全部候选的代价跨度，使 q_raw 排序与专家词典序 (viol, score) 100% 同序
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
                    split_list.append(int(split))

                record_sample(graph0, base_ctx, best_first, best_by_first)

                # 在梦境中沿专家轨迹逐步推演到 1~2 个中途跨航段状态（保证每段前驱状态与几何走廊起点严格一致）
                seq_wp = [graph0.remaining[idx] for idx in planned[:-1]]
                if len(seq_wp) >= 4:
                    step_choices = {int(rng.integers(1, len(seq_wp) - 1))}
                    if len(seq_wp) >= 9:
                        step_choices.add(int(rng.integers(2, len(seq_wp) - 2)))
                    max_k = max(step_choices)
                    points_all = np.asarray(base_ctx["waypoints"], dtype=np.float64)
                    current_loc = np.asarray(base_ctx["current"], dtype=np.float64)
                    st_roll = copy.deepcopy(base_ctx)
                    dream_flow_hist = list(base_ctx["flow_history"]) if "flow_history" in base_ctx else []
                    for k_step in range(1, max_k + 1):
                        prev_pos = np.asarray(st_roll["position"], dtype=np.float64)
                        curr_wp = seq_wp[k_step - 1]
                        curr_pos = points_all[curr_wp]
                        rp_prev, gr_prev = pair_geom(prev_pos, curr_pos)
                        if feature_version == 2:
                            fh_arr = np.asarray(dream_flow_hist, dtype=np.float32) if dream_flow_hist else None
                            gr_in = attach_flow_memory_channels(gr_prev, prev_pos, curr_pos, st_roll["current"], flow_history=fh_arr)
                            vec_prev = extract_leg_vector_v2(st_roll, curr_pos, obstacles, map_size, boat_r, flow_history=fh_arr)
                        else:
                            gr_in = gr_prev
                            vec_prev = extract_leg_vector(
                                st_roll, curr_pos, obstacles, map_size, boat_r, rp_prev, use_astar=use_astar
                            )
                        pred_prev = ensemble.predict(vec_prev[None, :], gr_in[None, :], kappa=1.0)
                        # 沿已访问梦境航段采沿途真实当地流速，模拟真实巡航的因果流场记忆积累
                        if feature_version == 2:
                            for alpha_s in np.linspace(0.2, 1.0, 5):
                                pt_s = prev_pos + float(alpha_s) * (curr_pos - prev_pos)
                                c_s = env.get_current_velocity(float(pt_s[0]), float(pt_s[1]))
                                dream_flow_hist.append(np.array([pt_s[0], pt_s[1], c_s[0], c_s[1]], dtype=np.float32))
                            cur_at_curr = env.get_current_velocity(float(curr_pos[0]), float(curr_pos[1]))
                        else:
                            cur_at_curr = current_loc
                        st_roll = decode_terminal_state(prev_pos, curr_pos, pred_prev["term_mean"][0], cur_at_curr)
                        if k_step not in step_choices:
                            continue

                        visited_mid = np.zeros(int(n_wp), dtype=np.int8)
                        for v_wp in seq_wp[:k_step]:
                            visited_mid[v_wp] = 1
                        ctx_mid = {
                            **base_ctx,
                            **st_roll,
                            "visited": visited_mid,
                            "step_count": int(k_step * 70),
                        }
                        if feature_version == 2:
                            ctx_mid["flow_history"] = np.asarray(dream_flow_hist, dtype=np.float32)
                        if safety_first:
                            omega_m, mw_m, sc_m = omega, mw, sc
                        else:
                            omega_m, mw_m, sc_m = _sample_preference(rng, cost_means, j_scales)
                        g_mid = build_capability_graph(
                            ctx_mid,
                            ensemble,
                            pair_geom,
                            omega=omega_m,
                            score_scales=sc_m,
                            metric_weights=mw_m,
                            collision_threshold=collision_threshold,
                            collision_penalty_weight=collision_penalty_weight,
                            include_second_order=True,
                        )
                        if g_mid.m >= 2:
                            bf_m, _, _, bbf_m = solve_expert_on_graph(
                                g_mid, exact_limit=7, beam_width=8, suffix_dp_threshold=5
                            )
                            record_sample(g_mid, ctx_mid, bf_m, bbf_m)
        finally:
            env_std.close()
            if env_dense is not None:
                env_dense.close()
        print(
            f"[DreamCollect] N={n_wp:2d} 完成 {scenes_per_scale} 场景，累计梦境状态样本：{len(node_list)}",
            flush=True,
        )

    ds_file = out_dir / "dream_graphs.npz"
    np.savez_compressed(
        ds_file,
        node_feats=np.stack(node_list, axis=0),
        edge_feats=np.stack(edge_list, axis=0),
        global_feats=np.stack(glob_list, axis=0),
        mask=np.stack(mask_list, axis=0),
        m=np.asarray(m_list, dtype=np.int32),
        target_idx=np.asarray(target_idx_list, dtype=np.int64),
        q_delta=np.stack(q_delta_list, axis=0),
        first_viol=np.stack(first_viol_list, axis=0),
        first_score=np.stack(first_score_list, axis=0),
        nn_idx=np.asarray(nn_idx_list, dtype=np.int64),
        split=np.asarray(split_list, dtype=np.int32),
    )
    elapsed = time.perf_counter() - t0
    manifest = {
        "version": 1,
        "dataset_file": "dream_graphs.npz",
        "capability_model": str(cap_path),
        "scales_n": list(scales_n),
        "scenes_per_scale": int(scenes_per_scale),
        "start_seed": int(start_seed),
        "total_scenes": int(total_scenes),
        "total_samples": len(node_list),
        "train_samples": int(np.sum(np.asarray(split_list) == 0)),
        "val_samples": int(np.sum(np.asarray(split_list) == 1)),
        "elapsed_seconds": elapsed,
    }
    write_json(out_dir / "manifest.json", manifest)
    print(f"[DreamCollect] 已保存 {len(node_list)} 条梦境二阶专家图样本 ({elapsed:.1f}s) -> {ds_file}", flush=True)
    return out_dir


def _evaluate_on_split(
    net: CapabilityPointerNet,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
) -> dict:
    """在指定样本子集上评测指针网络、一阶能力贪心与最近邻的二阶专家命中率与相对巡回代价间隙。"""
    net.eval()
    nf = torch.as_tensor(data["node_feats"][indices], dtype=torch.float32, device=device)
    ef = torch.as_tensor(data["edge_feats"][indices], dtype=torch.float32, device=device)
    gf = torch.as_tensor(data["global_feats"][indices], dtype=torch.float32, device=device)
    mk = torch.as_tensor(data["mask"][indices], dtype=torch.float32, device=device)

    with torch.no_grad():
        out = net(nf, ef, gf, mk)
        log_probs = out["log_probs"].cpu().numpy()
        q_pred = out["q_delta"].cpu().numpy()

    m_arr = data["m"][indices]
    targets = data["target_idx"][indices]
    q_true = data["q_delta"][indices]
    f_viol = data["first_viol"][indices]
    f_score = data["first_score"][indices]
    nn_idx = data["nn_idx"][indices]

    ptr_top1, ptr_top2, ptr_top4 = [], [], []
    ptr_q_regret, cap_greedy_top1, cap_greedy_regret, nn_top1, nn_regret = [], [], [], [], []
    by_scale: dict[str, dict[str, list[float]]] = {}

    for i in range(len(indices)):
        m = int(m_arr[i])
        t = int(targets[i])
        comb = log_probs[i, :m] - 0.5 * q_pred[i, :m]
        ranked_ptr = sorted(
            range(m),
            key=lambda j: (int(f_viol[i, j]), -float(comb[j]), float(f_score[i, j]), j),
        )
        p1 = ranked_ptr[0]
        ptr_top1.append(float(p1 == t))
        ptr_top2.append(float(t in ranked_ptr[: min(2, m)]))
        ptr_top4.append(float(t in ranked_ptr[: min(4, m)]))
        ptr_q_regret.append(float(q_true[i, p1]))

        # 一阶能力贪心（选首段 (viol, first_score) 最小）
        cg_choice = min(range(m), key=lambda j: (int(f_viol[i, j]), float(f_score[i, j]), j))
        cap_greedy_top1.append(float(cg_choice == t))
        cap_greedy_regret.append(float(q_true[i, cg_choice]))

        # 最近邻
        nn_c = int(nn_idx[i])
        nn_top1.append(float(nn_c == t))
        nn_regret.append(float(q_true[i, nn_c]))

        s_key = "m_le_8" if m <= 8 else "m_gt_8"
        bucket = by_scale.setdefault(
            s_key,
            {"ptr_top1": [], "ptr_top4": [], "ptr_regret": [], "cg_top1": [], "cg_regret": [], "nn_regret": []},
        )
        bucket["ptr_top1"].append(float(p1 == t))
        bucket["ptr_top4"].append(float(t in ranked_ptr[: min(4, m)]))
        bucket["ptr_regret"].append(float(q_true[i, p1]))
        bucket["cg_top1"].append(float(cg_choice == t))
        bucket["cg_regret"].append(float(q_true[i, cg_choice]))
        bucket["nn_regret"].append(float(q_true[i, nn_c]))

    scale_summary = {
        k: {mk_name: float(np.mean(mv)) for mk_name, mv in v.items()} for k, v in by_scale.items()
    }
    return {
        "num_samples": int(len(indices)),
        "pointer_top1_acc": float(np.mean(ptr_top1)),
        "pointer_top2_acc": float(np.mean(ptr_top2)),
        "pointer_top4_recall": float(np.mean(ptr_top4)),
        "pointer_mean_q_regret": float(np.mean(ptr_q_regret)),
        "cap_greedy_top1_acc": float(np.mean(cap_greedy_top1)),
        "cap_greedy_mean_q_regret": float(np.mean(cap_greedy_regret)),
        "nearest_top1_acc": float(np.mean(nn_top1)),
        "nearest_mean_q_regret": float(np.mean(nn_regret)),
        "by_scale": scale_summary,
    }


def train_pointer_network(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 3,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    soft_temp: float = 0.35,
    seed: int = 0,
    device: str = "cuda",
) -> dict:
    """在梦境二阶专家图数据集上训练 CapabilityPointerNet。"""
    seed_everything(seed)
    t0 = time.perf_counter()
    ds_dir = project_path(dataset_dir)
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    raw = np.load(ds_dir / manifest["dataset_file"])
    data = {k: raw[k] for k in raw.files}

    train_idx = np.flatnonzero(data["split"] == 0)
    val_idx = np.flatnonzero(data["split"] == 1)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    net = CapabilityPointerNet(
        node_dim=NODE_FEAT_DIM,
        edge_dim=EDGE_FEAT_DIM,
        global_dim=GLOBAL_FEAT_DIM,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=0.05,
        metadata={
            "capability_model": manifest["capability_model"],
            "scales_n": manifest["scales_n"],
            "train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
        },
    ).to(dev)

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    nf_t = torch.as_tensor(data["node_feats"][train_idx], dtype=torch.float32, device=dev)
    ef_t = torch.as_tensor(data["edge_feats"][train_idx], dtype=torch.float32, device=dev)
    gf_t = torch.as_tensor(data["global_feats"][train_idx], dtype=torch.float32, device=dev)
    mk_t = torch.as_tensor(data["mask"][train_idx], dtype=torch.float32, device=dev)
    tg_t = torch.as_tensor(data["target_idx"][train_idx], dtype=torch.long, device=dev)
    qd_t = torch.as_tensor(np.clip(data["q_delta"][train_idx], 0.0, 15.0), dtype=torch.float32, device=dev)

    best_score = None
    best_state = None
    best_epoch = 0
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(len(train_idx))
        for start in range(0, len(train_idx), batch_size):
            b_idx = perm[start : start + batch_size]
            nf_b = nf_t[b_idx]
            ef_b = ef_t[b_idx]
            gf_b = gf_t[b_idx]
            mk_b = mk_t[b_idx]
            tg_b = tg_t[b_idx]
            qd_b = qd_t[b_idx]

            out = net(nf_b, ef_b, gf_b, mk_b)
            ce_loss = F.cross_entropy(out["logits"], tg_b)

            # Boltzmann 软标签分布蒸馏
            soft_logits = (-qd_b / soft_temp).masked_fill(mk_b < 0.5, -1e9)
            p_soft = F.softmax(soft_logits, dim=-1)
            kl_loss = F.kl_div(out["log_probs"], p_soft, reduction="batchmean")

            # 二阶巡回相对 Q 值回归损失
            valid_count = torch.clamp(mk_b.sum(), min=1.0)
            q_loss = (F.smooth_l1_loss(out["q_delta"], qd_b, reduction="none") * mk_b).sum() / valid_count

            loss = 0.5 * ce_loss + 0.5 * kl_loss + 0.35 * q_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()

        scheduler.step()
        if epoch % 5 == 0 or epoch == epochs:
            val_metrics = _evaluate_on_split(net, data, val_idx, dev)
            # 按较低的平均 Q 遗憾和较高的 Top-1/Top-4 命中率选优
            score = (
                -round(val_metrics["pointer_mean_q_regret"], 4),
                round(val_metrics["pointer_top1_acc"], 4),
                round(val_metrics["pointer_top4_recall"], 4),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    val_eval = _evaluate_on_split(net, data, val_idx, dev)
    train_eval = _evaluate_on_split(net, data, train_idx, dev)
    elapsed = time.perf_counter() - t0

    ckpt_path = net.save(out_dir / "pointer_policy.pt")
    report = {
        "checkpoint": str(ckpt_path),
        "best_epoch": int(best_epoch),
        "epochs": int(epochs),
        "elapsed_seconds": elapsed,
        "train_evaluation": train_eval,
        "val_evaluation": val_eval,
    }
    write_json(out_dir / "training_report.json", report)
    print(
        f"[PointerTrain] 训练完成 ({elapsed:.1f}s, best_epoch={best_epoch}) | "
        f"Val Top1={val_eval['pointer_top1_acc']*100:.1f}% (vs CapGreedy {val_eval['cap_greedy_top1_acc']*100:.1f}%, "
        f"NN {val_eval['nearest_top1_acc']*100:.1f}%) | "
        f"Top4={val_eval['pointer_top4_recall']*100:.1f}% | "
        f"Regret={val_eval['pointer_mean_q_regret']:.3f} (vs CapGreedy {val_eval['cap_greedy_mean_q_regret']:.3f}, "
        f"NN {val_eval['nearest_mean_q_regret']:.3f})",
        flush=True,
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="阶段 C 梦境数据集采集与边偏置图注意力指针网络训练")
    parser.add_argument("--capability-model", type=Path, default=Path(DEFAULT_CAPABILITY_MODEL))
    parser.add_argument("--calibration", type=Path, default=Path(DEFAULT_CALIBRATION))
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--scenes-per-scale", type=int, default=110)
    parser.add_argument("--start-seed", type=int, default=90000)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-collect", action="store_true")
    args = parser.parse_args(argv)

    out_dir = project_path(args.output_dir)
    ds_dir = out_dir / "dataset"
    model_dir = out_dir / "model"

    if not args.skip_collect or not (ds_dir / "dream_graphs.npz").is_file():
        collect_dream_dataset(
            args.capability_model,
            args.calibration,
            out_dir,
            scenes_per_scale=args.scenes_per_scale,
            start_seed=args.start_seed,
            device=args.device,
        )

    return train_pointer_network(
        ds_dir,
        model_dir,
        epochs=args.epochs,
        device=args.device,
    )


if __name__ == "__main__":
    main()
