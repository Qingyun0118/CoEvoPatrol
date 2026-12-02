"""训练外部神经组合优化基线（AM、POMO、NAR4TSP、Yue Liu Edge-GAT-POMO）。

训练口径：
- 全部 4 个神经基线均在 200m × 200m 巡航任务分布上以混合规模 N ∈ [5, 15] 进行 REINFORCE 强化学习训练至收敛；
- AM / POMO / NAR4TSP 优化欧氏开放路径总长度；
- Yue Liu et al. (Edge-GAT-POMO) 严格按论文式 (4)–(7)、(15)–(19) 在 20 障碍 + 随机流场分布上，
  以并行 POMO 样本均值基线 + 衰减熵正则优化物理代价矩阵总代价 J(σ)。
- 纯图级 RL 训练不消耗物理仿真步，在单张 GPU 上每个模型约 1~2 分钟即可充分收敛。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from runtime import project_path, resolve_device, seed_everything, write_json

from Env.env import USVEnv
from .cost_models import build_liu_sr_matrix
from .neural_models import NAR4TSPNet, OpenAttentionTSPNet


def _sample_euclidean_batch(
    batch_size: int,
    n_waypoints: int,
    rng: np.random.Generator,
    map_size: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    """采样一批固定起终点 (START, wp_1..wp_N, GOAL) 归一化坐标与欧氏距离矩阵。"""
    seq_len = n_waypoints + 2
    xy = np.zeros((batch_size, seq_len, 2), dtype=np.float32)
    for b in range(batch_size):
        # 50% 从基地出发，50% 从中途任意点出发（贴合闭环重规划中途状态分布）
        if float(rng.random()) < 0.5:
            xy[b, 0] = [5.0 / map_size, 5.0 / map_size]
        else:
            xy[b, 0] = rng.uniform(0.05, 0.95, size=2)
        xy[b, 1 : seq_len - 1] = rng.uniform(0.05, 0.95, size=(n_waypoints, 2))
        xy[b, seq_len - 1] = [5.0 / map_size, 5.0 / map_size]
    phys = xy * map_size
    diff = phys[:, :, None, :] - phys[:, None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1).astype(np.float32)
    return xy, dist_mat


def _sample_liu_physical_batch(
    batch_size: int,
    n_waypoints: int,
    rng: np.random.Generator,
    map_size: float = 200.0,
    num_obstacles: int = 20,
    obs_radius: float = 4.0,
    boat_radius: float = 2.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """采样一批带 20 圆形障碍物与海流干扰的场景，按 Yue Liu 式 (4)–(7) 构建物理代价矩阵。"""
    seq_len = n_waypoints + 2
    xy = np.zeros((batch_size, seq_len, 2), dtype=np.float32)
    cost_mats = np.zeros((batch_size, seq_len, seq_len), dtype=np.float32)
    coll_mats = np.zeros((batch_size, seq_len, seq_len), dtype=np.float32)

    for b in range(batch_size):
        obs = np.zeros((num_obstacles, 3), dtype=np.float64)
        obs[:, :2] = rng.uniform(18.0, map_size - 18.0, size=(num_obstacles, 2))
        obs[:, 2] = obs_radius

        nodes = np.zeros((seq_len, 2), dtype=np.float64)
        nodes[0] = (
            np.array([5.0, 5.0])
            if float(rng.random()) < 0.5
            else rng.uniform(12.0, map_size - 12.0, size=2)
        )
        nodes[seq_len - 1] = np.array([5.0, 5.0])
        for i in range(1, seq_len - 1):
            for _ in range(30):
                cand = rng.uniform(12.0, map_size - 12.0, size=2)
                if np.all(np.linalg.norm(obs[:, :2] - cand[None, :], axis=1) > obs_radius + boat_radius + 3.0):
                    nodes[i] = cand
                    break
            else:
                nodes[i] = rng.uniform(12.0, map_size - 12.0, size=2)

        # 采样当地合流（背景流 + 涡旋扰动等效范围 [-1.5, 1.5] m/s）
        cur = rng.normal(loc=[0.2, 0.1], scale=[0.55, 0.55]).clip(-1.5, 1.5)
        c_mat, xi_mat = build_liu_sr_matrix(
            nodes,
            current_local=cur,
            obstacles=obs,
            boat_radius=boat_radius,
            nominal_speed=2.5,
            c_max=400.0,
            alpha=1.5,
            collision_penalty=1e4,
        )
        xy[b] = (nodes / map_size).astype(np.float32)
        cost_mats[b] = c_mat.astype(np.float32)
        coll_mats[b] = xi_mat.astype(np.float32)

    return xy, cost_mats, coll_mats


def _make_simpson_train_env(n_waypoints: int, *, dynamic_ocean: bool = False) -> USVEnv:
    """构建与正式闭环任务同分布的真实 USVEnv（支持静态旧分布或全向动态海洋基座）。"""
    kwargs = dict(
        num_waypoints=int(n_waypoints),
        num_obstacles=20,
        num_vortices=8,
        map_size=[200.0, 200.0],
        start=[5.0, 5.0],
        goal=None,
        closed_loop=True,
        target_selection="nearest_on_reach",
        background_current=[0.2, 0.1],
        obstacle_radius=4.0,
        vortex_core_radius_range=[5.0, 8.0],
        vortex_edge_speed_range=[1.0, 1.5],
        clearance=10.0,
        max_sampling_attempts=10000,
        visit_radius=3.0,
        waypoint_boundary_clearance=5.0,
    )
    if dynamic_ocean:
        from experiments.dynamic_benchmark.tasks import make_dynamic_ocean_template

        kwargs.update(
            background_current=[0.35, 0.0],
            random_background_current={"speed_range": [0.25, 0.65], "angle_range": [0.0, float(2.0 * np.pi)]},
            initial_heading_range=[0.0, float(0.5 * np.pi)],
            # t=0 仅用于构建三点 Simpson 边矩阵，无需消耗长时障碍轨迹预积分
            domain_evolution={**make_dynamic_ocean_template(moving_obstacle_fraction=0.0), "vortex_drift_speed_range": [0.0, 0.0]},
        )
    return USVEnv(**kwargs)


def _sample_liu_simpson_env_batch(
    batch_size: int,
    n_waypoints: int,
    env_pool: dict[int, USVEnv],
    seed_cursor: list[int],
    *,
    dynamic_ocean: bool = False,
    nominal_speed: float = 2.5,
    c_max: float = 400.0,
    alpha: float = 1.5,
    collision_penalty: float = 1e4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从真实 USVEnv 分布采样场景，严格按 Yue Liu 式 (4)–(7) 以三点 Simpson 全流场构建代价矩阵。"""
    n_wp = int(n_waypoints)
    env = env_pool.get(n_wp)
    if env is None:
        env = _make_simpson_train_env(n_wp, dynamic_ocean=dynamic_ocean)
        env_pool[n_wp] = env

    seq_len = n_wp + 2
    xy = np.zeros((batch_size, seq_len, 2), dtype=np.float32)
    cost_mats = np.zeros((batch_size, seq_len, seq_len), dtype=np.float32)
    coll_mats = np.zeros((batch_size, seq_len, seq_len), dtype=np.float32)
    map_size = np.asarray(env.map_size, dtype=np.float64).reshape(1, 2)

    for b in range(batch_size):
        scene_seed = int(seed_cursor[0])
        seed_cursor[0] = scene_seed + 1
        env.reset(seed=scene_seed)
        pos0 = np.asarray(env.robot.position, dtype=np.float64).reshape(1, 2)
        wps = np.asarray(env.waypoints, dtype=np.float64).reshape(n_wp, 2)
        goal = np.asarray(env.goal, dtype=np.float64).reshape(1, 2)
        nodes = np.vstack([pos0, wps, goal])
        cur0 = env.get_current_velocity(float(pos0[0, 0]), float(pos0[0, 1]))
        obs_arr = np.array(
            [[o.x, o.y, o.radius] for o in env.obstacles],
            dtype=np.float64,
        ).reshape(-1, 3)
        c_mat, xi_mat = build_liu_sr_matrix(
            nodes,
            current_local=cur0,
            obstacles=obs_arr,
            boat_radius=float(env.robot.r),
            nominal_speed=nominal_speed,
            c_max=c_max,
            alpha=alpha,
            collision_penalty=collision_penalty,
            oracle_flow_fn=env.get_current_velocity,
        )
        xy[b] = (nodes / map_size).astype(np.float32)
        cost_mats[b] = c_mat.astype(np.float32)
        coll_mats[b] = xi_mat.astype(np.float32)

    return xy, cost_mats, coll_mats


def _batch_tour_costs(cost_mat: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
    """向量化计算 (B, K, M) 序列在 (B, L, L) 代价矩阵上的总开放路径代价 (B, K)。"""
    bsz, k_samp, m = seq.shape
    seq_len = cost_mat.shape[1]
    start_col = torch.zeros((bsz, k_samp, 1), dtype=torch.long, device=seq.device)
    goal_col = torch.full((bsz, k_samp, 1), seq_len - 1, dtype=torch.long, device=seq.device)
    full = torch.cat([start_col, seq, goal_col], dim=-1)  # (B, K, M+2)
    src = full[..., :-1]
    dst = full[..., 1:]
    b_idx = torch.arange(bsz, device=seq.device)[:, None, None].expand_as(src)
    edge_vals = cost_mat[b_idx, src, dst]
    return edge_vals.sum(dim=-1)


def train_single_external_model(
    model_name: str,
    output_dir: str | Path,
    *,
    steps: int = 800,
    batch_size: int = 64,
    lr: float = 3e-4,
    scales_n: tuple[int, ...] = (5, 6, 8, 10, 12, 15),
    pomo_rollouts: int = 16,
    seed: int = 0,
    device: str = "cuda",
    val_num_scenes: int = 64,
    dynamic_ocean: bool = False,
    train_seed_start: int | None = None,
    val_seed_start: int | None = None,
) -> dict:
    """训练单个外部神经组合优化模型并保存自包含检查点。"""
    seed_everything(seed)
    dev = resolve_device(device)
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 4242)
    t0 = time.perf_counter()

    is_simpson = model_name == "liu_gat_pomo_simpson"
    if val_seed_start is None:
        val_seed_start = 800000
    if train_seed_start is None:
        # 每个 seed 独享 1,000,000 连续种子段，与验证段 800000+ 及全部评估保护段严格零重叠
        train_seed_start = 1_000_000 + int(seed) * 1_000_000
    if is_simpson:
        bs_eff_check = max(1, min(batch_size, max(16, batch_size // 2))) if batch_size >= 16 else batch_size
        train_end = int(train_seed_start) + int(steps) * int(bs_eff_check)
        val_end = int(val_seed_start) + int(val_num_scenes)
        if not (train_end <= int(val_seed_start) or val_end <= int(train_seed_start)):
            raise ValueError(
                f"外部神经模型训练种子区间 [{train_seed_start}, {train_end}) 与验证种子区间 "
                f"[{val_seed_start}, {val_end}) 重叠，禁止训练/验证样本泄漏"
            )
    simpson_env_pool: dict[int, USVEnv] = {}

    if model_name == "nar4tsp":
        net: torch.nn.Module = NAR4TSPNet(
            d_model=128,
            n_heads=4,
            n_layers=3,
            metadata={"model_name": "nar4tsp", "scales_n": list(scales_n)},
        ).to(dev)
    elif model_name in ("liu_gat_pomo", "liu_gat_pomo_simpson"):
        meta = {"model_name": model_name, "scales_n": list(scales_n)}
        if is_simpson:
            meta.update(
                {
                    "training_regime": "usvenv_simpson_3pt_full_flowfield",
                    "flowfield_boundary": "full_scene_simpson_3pt",
                    "replan_mode": "open_loop",
                    "sampling_mode": "stochastic_fixed_start",
                    "pomo_rollouts": int(pomo_rollouts),
                    "train_seed_start": int(train_seed_start),
                    "val_seed_start": int(val_seed_start),
                    "val_num_scenes": int(val_num_scenes),
                }
            )
        net = OpenAttentionTSPNet(
            model_type="liu_gat_pomo",
            use_edge_bias=True,
            d_model=128,
            n_heads=8,
            n_layers=3,
            metadata=meta,
        ).to(dev)
    elif model_name in ("am", "pomo"):
        net = OpenAttentionTSPNet(
            model_type=model_name,
            use_edge_bias=False,
            d_model=128,
            n_heads=8,
            n_layers=3,
            metadata={"model_name": model_name, "scales_n": list(scales_n)},
        ).to(dev)
    else:
        raise ValueError(f"未知外部神经模型名：{model_name}")

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1), eta_min=lr * 0.1)

    try:
        # 固定验证集用于监测收敛并选优（simpson 模式使用真实 USVEnv 独立种子 800000+）
        val_rng = np.random.default_rng(99991)
        val_n = 8 if 8 in scales_n else int(scales_n[0])
        if is_simpson:
            val_cursor = [val_seed_start]
            val_xy_np, val_cm_np, val_coll_np = _sample_liu_simpson_env_batch(
                int(val_num_scenes), val_n, simpson_env_pool, val_cursor, dynamic_ocean=dynamic_ocean
            )
            val_coll_t = torch.as_tensor(val_coll_np, dtype=torch.float32, device=dev)
        elif model_name == "liu_gat_pomo":
            val_xy_np, val_cm_np, val_coll_np = _sample_liu_physical_batch(int(val_num_scenes), val_n, val_rng)
            val_coll_t = torch.as_tensor(val_coll_np, dtype=torch.float32, device=dev)
        else:
            val_xy_np, val_cm_np = _sample_euclidean_batch(int(val_num_scenes), val_n, val_rng)
            val_coll_t = None
        val_xy_t = torch.as_tensor(val_xy_np, dtype=torch.float32, device=dev)
        val_cm_t = torch.as_tensor(val_cm_np, dtype=torch.float32, device=dev)

        train_cursor = [train_seed_start]
        other_scales = [int(s) for s in scales_n if int(s) != 8]
        best_val_cost = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        history = []

        for step_idx in range(1, steps + 1):
            net.train()
            if is_simpson and 8 in scales_n and other_scales:
                # 50% 聚焦目标主规模 N=8，50% 覆盖其余混合规模以保持跨规模泛化
                n_wp = 8 if float(rng.random()) < 0.5 else int(other_scales[int(rng.integers(0, len(other_scales)))])
            else:
                n_wp = int(scales_n[int(rng.integers(0, len(scales_n)))])
            # 熵正则按式 (19) 随训练线性衰减
            ent_coef = 0.02 * max(0.0, 1.0 - step_idx / max(steps, 1))

            if is_simpson:
                bs_eff = max(1, min(batch_size, max(16, batch_size // 2))) if batch_size >= 16 else batch_size
                xy_np, cm_np, coll_np = _sample_liu_simpson_env_batch(
                    bs_eff, n_wp, simpson_env_pool, train_cursor, dynamic_ocean=dynamic_ocean
                )
                xy_t = torch.as_tensor(xy_np, dtype=torch.float32, device=dev)
                cm_t = torch.as_tensor(cm_np, dtype=torch.float32, device=dev)
                coll_t = torch.as_tensor(coll_np, dtype=torch.float32, device=dev)
                cm_norm = torch.log1p(cm_t / 100.0)

                # 按原文 Sec. III-B.3：固定起点多轨迹随机采样（无首步强制偏移），保证 Eq. (16)–(18) 无偏策略梯度
                out = net.decode(
                    xy_t,
                    cm_t,
                    coll_t,
                    num_samples=pomo_rollouts,
                    greedy=False,
                    first_step_diverse=False,
                    pomo_greedy_prefix=False,
                )
                costs = _batch_tour_costs(cm_norm, out["seq"])  # (B, K)
                baseline = costs.mean(dim=1, keepdim=True)
                adv = (costs - baseline).detach()
                loss = (adv * out["log_prob_sum"]).mean() - ent_coef * out["entropy_sum"].mean()

            elif model_name == "liu_gat_pomo":
                # 物理矩阵包含障碍循环，批量减半保持高吞吐
                bs_eff = max(16, batch_size // 2)
                xy_np, cm_np, coll_np = _sample_liu_physical_batch(bs_eff, n_wp, rng)
                xy_t = torch.as_tensor(xy_np, dtype=torch.float32, device=dev)
                cm_t = torch.as_tensor(cm_np, dtype=torch.float32, device=dev)
                coll_t = torch.as_tensor(coll_np, dtype=torch.float32, device=dev)
                # 归一化奖励尺度（避免障碍大惩罚 1e4 导致梯度爆炸）
                cm_norm = torch.log1p(cm_t / 100.0)

                out = net.decode(
                    xy_t,
                    cm_t,
                    coll_t,
                    num_samples=pomo_rollouts,
                    greedy=False,
                    first_step_diverse=True,
                )
                costs = _batch_tour_costs(cm_norm, out["seq"])  # (B, P)
                baseline = costs.mean(dim=1, keepdim=True)
                adv = (costs - baseline).detach()
                loss = (adv * out["log_prob_sum"]).mean() - ent_coef * out["entropy_sum"].mean()

            elif model_name == "am":
                xy_np, cm_np = _sample_euclidean_batch(batch_size, n_wp, rng)
                xy_t = torch.as_tensor(xy_np, dtype=torch.float32, device=dev)
                cm_t = torch.as_tensor(cm_np, dtype=torch.float32, device=dev) / 200.0
                out = net.decode(xy_t, num_samples=1, greedy=False)
                with torch.no_grad():
                    out_bl = net.decode(xy_t, num_samples=1, greedy=True)
                    bl_cost = _batch_tour_costs(cm_t, out_bl["seq"])
                costs = _batch_tour_costs(cm_t, out["seq"])
                adv = (costs - bl_cost).detach()
                loss = (adv * out["log_prob_sum"]).mean() - ent_coef * out["entropy_sum"].mean()

            elif model_name == "pomo":
                xy_np, cm_np = _sample_euclidean_batch(batch_size, n_wp, rng)
                xy_t = torch.as_tensor(xy_np, dtype=torch.float32, device=dev)
                cm_t = torch.as_tensor(cm_np, dtype=torch.float32, device=dev) / 200.0
                out = net.decode(
                    xy_t,
                    num_samples=pomo_rollouts,
                    greedy=False,
                    first_step_diverse=True,
                )
                costs = _batch_tour_costs(cm_t, out["seq"])
                baseline = costs.mean(dim=1, keepdim=True)
                adv = (costs - baseline).detach()
                loss = (adv * out["log_prob_sum"]).mean() - ent_coef * out["entropy_sum"].mean()

            else:  # nar4tsp
                xy_np, cm_np = _sample_euclidean_batch(batch_size, n_wp, rng)
                xy_t = torch.as_tensor(xy_np, dtype=torch.float32, device=dev)
                cm_t = torch.as_tensor(cm_np, dtype=torch.float32, device=dev) / 200.0
                out = net.decode(xy_t, num_samples=pomo_rollouts, greedy=False)
                costs = _batch_tour_costs(cm_t, out["seq"])
                baseline = costs.mean(dim=1, keepdim=True)
                adv = (costs - baseline).detach()
                loss = (adv * out["log_prob_sum"]).mean() - ent_coef * out["entropy_sum"].mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            if step_idx % max(1, steps // 8) == 0 or step_idx == steps:
                net.eval()
                with torch.no_grad():
                    if is_simpson:
                        val_gen = torch.Generator(device=dev)
                        val_gen.manual_seed(99991)
                        v_out = net.decode(
                            val_xy_t,
                            val_cm_t,
                            val_coll_t,
                            num_samples=32,
                            greedy=False,
                            first_step_diverse=False,
                            pomo_greedy_prefix=False,
                            generator=val_gen,
                        )
                        v_cost = float(_batch_tour_costs(val_cm_t, v_out["seq"]).min(dim=1).values.mean().cpu())
                    elif model_name == "liu_gat_pomo":
                        v_out = net.decode(
                            val_xy_t, val_cm_t, val_coll_t, num_samples=32, greedy=False, first_step_diverse=True
                        )
                        v_cost = float(_batch_tour_costs(val_cm_t, v_out["seq"]).min(dim=1).values.mean().cpu())
                    elif model_name == "pomo":
                        v_out = net.decode(val_xy_t, num_samples=32, greedy=False, first_step_diverse=True)
                        v_cost = float(_batch_tour_costs(val_cm_t, v_out["seq"]).min(dim=1).values.mean().cpu())
                    else:
                        v_out = net.decode(val_xy_t, num_samples=1, greedy=True)
                        v_cost = float(_batch_tour_costs(val_cm_t, v_out["seq"]).mean().cpu())
                history.append({"step": int(step_idx), "val_cost": v_cost})
                if v_cost < best_val_cost:
                    best_val_cost = v_cost
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                print(
                    f"[ExtTrain {model_name:20s}] step={step_idx:4d}/{steps} val_cost={v_cost:8.2f} "
                    f"(best={best_val_cost:8.2f}) | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    finally:
        for env in simpson_env_pool.values():
            env.close()

    net.load_state_dict(best_state)
    net.eval()
    ckpt_path = net.save(out_dir / f"{model_name}.pt")
    data_source = (
        ("dynamic_usv_env_simpson" if dynamic_ocean else "static_usv_env_simpson")
        if is_simpson
        else ("liu_synthetic_physical" if model_name == "liu_gat_pomo" else "synthetic_euclidean")
    )
    report = {
        "model_name": model_name,
        "checkpoint": str(ckpt_path),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "pomo_rollouts": int(pomo_rollouts),
        "scales_n": [int(x) for x in scales_n],
        "seed": int(seed),
        "training_data_source": data_source,
        "dynamic_ocean": bool(dynamic_ocean) if is_simpson else False,
        "train_seed_start": int(train_seed_start) if is_simpson else None,
        "val_seed_start": int(val_seed_start) if is_simpson else None,
        "val_num_scenes": int(val_num_scenes),
        "best_val_cost": float(best_val_cost),
        "elapsed_seconds": time.perf_counter() - t0,
        "history": history,
    }
    write_json(out_dir / f"{model_name}_report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="训练外部神经组合优化基线（AM / POMO / NAR4TSP / Yue Liu）")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["am", "pomo", "nar4tsp", "liu_gat_pomo"],
        choices=["am", "pomo", "nar4tsp", "liu_gat_pomo", "liu_gat_pomo_simpson"],
    )
    parser.add_argument("--output-dir", type=Path, default=Path("Results/external_baselines/models"))
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pomo-rollouts", type=int, default=16)
    parser.add_argument("--scales-n", type=int, nargs="+", default=[5, 6, 8, 10, 12, 15])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    reports = {}
    for m in args.models:
        reports[m] = train_single_external_model(
            m,
            args.output_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            scales_n=tuple(int(x) for x in args.scales_n),
            pomo_rollouts=args.pomo_rollouts,
            seed=args.seed,
            device=args.device,
        )
    if len(reports) > 1:
        write_json(project_path(args.output_dir) / "all_external_training_reports.json", reports)
    return reports


if __name__ == "__main__":
    main()
