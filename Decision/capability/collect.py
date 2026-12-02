"""使用冻结控制器采集真实航段数据集（同时服务阶段 A 能力模型与阶段 B 轨迹模型）。

严格遵守项目规范：
1. 独立种子段（默认 Patrol8 从 50000 起、单航段从 70000 起），严禁与验证/测试/标定/结构化场景重叠；
2. 不更新控制器权重、不修改环境动力学与奖励；
3. 输入特征严格只使用 context 允许暴露的已知障碍地图与起点当地海流，绝不暴露涡旋或远处流场。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from Decision.distance import DistanceTourSelector
from Decision.geometry import ReferencePlanner, obstacles_signature
from Decision.heuristic import _estimate_resolved, resolve_config as resolve_heuristic_config
from runtime import build_env, json_value, load_checkpoint, project_path, write_json

from .features import (
    COST_METRICS,
    GRID_SHAPE,
    RESAMPLE_POINTS,
    SAFETY_MARGIN_D0,
    TERM_DIM,
    TRAJ_CHANNELS,
    TRAJ_FORMAT_VERSION,
    VEC_DIM,
    compute_leg_safety,
    compute_leg_safety_from_runtime,
    encode_terminal_state,
    extract_leg_features,
    resample_trajectory,
)

from experiments.dynamic_benchmark.seed_registry import get_protected_seeds as _dynamic_protected_seeds

DEFAULT_PATROL_TASK = "experiments/dynamic_benchmark/configs/dynamic_patrol8.json"
DEFAULT_SINGLE_LEG_TASK = "experiments/dynamic_benchmark/configs/dynamic_single_leg.json"
PROTECTED_SEEDS = (
    set(range(10000, 10010))
    | set(range(20000, 20100))
    | set(range(30000, 30100))
    | set(range(40000, 40030))
    | set(range(60000, 60030))
    | set(range(61000, 61030))
    | set(range(62000, 62030))
    | _dynamic_protected_seeds()
)


def validate_collection_seeds(seeds: list[int], metadata: dict | None = None) -> list[int]:
    """确保采集种子无重复且不与验证/测试/标定/结构化固定场景重叠。"""
    cleaned = [int(s) for s in seeds]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("采集种子列表不得包含重复值")
    protected = set(PROTECTED_SEEDS)
    meta = metadata or {}
    cfg = meta.get("config", {})
    for owner in (meta, cfg, meta.get("final_task", {}), cfg.get("final_task", {})):
        ev = owner.get("evaluation", {})
        for key in ("validation_seeds", "test_seeds"):
            protected.update(int(s) for s in ev.get(key, []))
    overlap = sorted(set(cleaned) & protected)
    if overlap:
        raise ValueError(f"采集种子与保留评估/标定种子重叠：{overlap[:10]}")
    return cleaned


class _RolloutPolicySelector:
    """在 Patrol8 采集中提供多样化选点策略，并在每次到点切换时精确切片记录航段。"""

    def __init__(self, mode: str, seed: int, env_ref: list):
        self.mode = mode
        self.rng = np.random.default_rng(int(seed) + 918273)
        self.env_ref = env_ref
        self._dist_selector = DistanceTourSelector({"strategy": "distance_tour"}) if mode == "distance_tour" else None
        self.events: list[dict] = []

    def reset(self):
        self.events = []
        if self._dist_selector is not None:
            self._dist_selector.reset()

    def _pick_target(self, context: dict) -> int:
        remaining = [int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0)]
        if not remaining:
            return -1
        if self.mode == "distance_tour":
            return int(self._dist_selector(context))
        if self.mode == "random":
            return int(remaining[int(self.rng.integers(0, len(remaining)))])
        if self.mode == "eps_nearest":
            if float(self.rng.random()) < 0.5:
                return int(remaining[int(self.rng.integers(0, len(remaining)))])
        # 默认最近邻
        pts = np.asarray(context["waypoints"], dtype=np.float64)[remaining]
        pos = np.asarray(context["position"], dtype=np.float64)
        return int(remaining[int(np.argmin(np.linalg.norm(pts - pos, axis=1)))])

    def __call__(self, context: dict) -> int:
        env = self.env_ref[0]
        traj_idx = len(env.trajectory) - 1
        chosen = self._pick_target(context)
        self.events.append(
            {
                "chosen_index": int(chosen),
                "traj_idx": int(traj_idx),
                "step_count": int(context["step_count"]),
                "context": copy.deepcopy(context),
            }
        )
        return chosen


def _compute_substep_velocity_r(
    env,
    traj_slice: np.ndarray,
    start_ctx: dict,
    end_ctx: dict,
    dt: float,
) -> np.ndarray:
    """计算航段每个物理子步的世界系相对水流速度 (n_raw, 2)，与环境动力学及终态标签口径严格一致。"""
    n_raw = len(traj_slice)
    vr = np.zeros((n_raw, 2), dtype=np.float64)
    if n_raw == 0:
        return vr
    vr[0] = np.asarray(start_ctx["velocity_r"], dtype=np.float64).reshape(3)[:2]
    if n_raw == 1:
        return vr
    for i in range(1, n_raw - 1):
        v_ground = (traj_slice[i + 1, :2] - traj_slice[i, :2]) / float(dt)
        cur = np.asarray(env.get_current_velocity(float(traj_slice[i, 0]), float(traj_slice[i, 1])), dtype=np.float64)
        vr[i] = v_ground - cur[:2]
    vr[-1] = np.asarray(end_ctx["velocity_r"], dtype=np.float64).reshape(3)[:2]
    return vr


def _build_leg_record(
    *,
    start_ctx: dict,
    end_ctx: dict,
    target_pos: np.ndarray,
    chosen_index: int,
    traj_slice: np.ndarray,
    thrust_slice: np.ndarray,
    velocity_r_slice: np.ndarray | None,
    planner: ReferencePlanner | None,
    heuristic_cfg: dict | None,
    scene_seed: int,
    source_kind: int,
    leg_index: int,
    reached: bool,
    valid_reach: bool,
    leg_steps: int,
    use_astar: bool = True,
    domain_runtime=None,
) -> dict:
    """将单段真实执行轨迹打包为统一训练样本。"""
    vec, grid, ref_path = extract_leg_features(
        start_ctx,
        target_pos,
        start_ctx["obstacles"],
        start_ctx["map_size"],
        float(start_ctx["boat_radius"]),
        planner=planner if use_astar else None,
        use_astar=use_astar,
    )
    dt = float(start_ctx["dt"])
    boat_r = float(start_ctx["boat_radius"])
    t_start = float(start_ctx.get("metrics", {}).get("elapsed_time", 0.0))
    s_hinge, min_clear, collision = compute_leg_safety_from_runtime(
        traj_slice[:, :2],
        domain_runtime,
        start_ctx["obstacles"],
        boat_r,
        t_start=t_start,
        dt=dt,
        d0=SAFETY_MARGIN_D0,
    )
    # 刚体弹性碰撞会执行位置分离（轨迹位于障碍表面外侧 ~1e-3 m），必须结合真实 collision_substeps 首尾差判定碰撞
    coll_sub_delta = int(end_ctx.get("collision_substeps", 0)) - int(start_ctx.get("collision_substeps", 0))
    if coll_sub_delta > 0:
        collision = True
        min_clear = min(float(min_clear), 0.0)
        s_hinge = max(float(s_hinge), float(coll_sub_delta) * dt)

    m0, m1 = start_ctx["metrics"], end_ctx["metrics"]
    costs = np.array(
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
    traj_res, traj_len, traj_time = resample_trajectory(
        traj_slice,
        thrust_slice,
        start_ctx["position"],
        target_pos,
        dt=dt,
        num_points=RESAMPLE_POINTS,
        velocity_r_substep=velocity_r_slice,
        uniform_time=True,
    )

    heur_costs = np.full(4, np.nan, dtype=np.float32)
    if heuristic_cfg is not None and planner is not None:
        est = _estimate_resolved(start_ctx, target_pos, heuristic_cfg, planner)
        if est.get("feasible") and est.get("costs") is not None:
            heur_costs = np.asarray(est["costs"], dtype=np.float32)

    obs_raw = np.array(
        [[float(o["x"]), float(o["y"]), float(o["radius"])] for o in start_ctx["obstacles"]],
        dtype=np.float32,
    ).reshape(-1, 3)

    return {
        "vec": vec,
        "grid": grid,
        "costs": costs,
        "min_clear": np.float32(min_clear),
        "collision": np.uint8(1 if collision else 0),
        "reached": np.uint8(1 if reached else 0),
        "valid_reach": np.uint8(1 if valid_reach else 0),
        "term": term,
        "traj": traj_res,
        "traj_scalars": np.array([traj_len, traj_time], dtype=np.float32),
        "heur_costs": heur_costs,
        "leg_start": np.asarray(start_ctx["position"], dtype=np.float32).reshape(2),
        "leg_target": np.asarray(target_pos, dtype=np.float32).reshape(2),
        "boat_radius": np.float32(boat_r),
        "obstacles": obs_raw,
        "scene_seed": np.int64(scene_seed),
        "source_kind": np.uint8(source_kind),  # 0=patrol8, 1=single_leg, 2=single_leg_hard
        "leg_index": np.int32(leg_index),
        "leg_steps": np.int32(leg_steps),
        "chosen_index": np.int32(chosen_index),
    }


def _run_patrol_episode(
    agent,
    encoder,
    patrol_task: dict,
    seed: int,
    rollout_mode: str,
    max_leg_steps: int,
    min_fail_steps: int,
    heuristic_cfg: dict | None,
    use_astar: bool = True,
) -> list[dict]:
    env_ref: list = [None]
    selector = _RolloutPolicySelector(rollout_mode, seed, env_ref)
    cfg = {"task": patrol_task["task"], "env": copy.deepcopy(patrol_task["env"])}
    env = build_env(cfg, patrol_task["task"])
    env.target_selector = selector
    env_ref[0] = env

    records: list[dict] = []
    try:
        obs, _ = env.reset(seed=int(seed))
        # 与 env.trajectory 对齐的每子步推力记录
        thrust_history = [np.array([env.robot.left_thrust, env.robot.right_thrust], dtype=np.float64)]
        terminated = truncated = False
        leg_step_counter = 0
        prev_event_count = len(selector.events)

        while not (terminated or truncated):
            state = encoder(obs)
            action = np.asarray(agent.act(state, deterministic=True), dtype=np.float32)
            len_before = len(env.trajectory)
            obs, _, terminated, truncated, _ = env.step(action)
            added = len(env.trajectory) - len_before
            t_after = np.array([env.robot.left_thrust, env.robot.right_thrust], dtype=np.float64)
            if added > 0:
                # 环境在控制步首子步一次性更新推力并在其余子步保持恒定（阶跃保持，非斜坡插值）
                thrust_history.extend([t_after.copy() for _ in range(added)])

            if len(selector.events) > prev_event_count:
                prev_event_count = len(selector.events)
                leg_step_counter = 0
            else:
                leg_step_counter += 1
                if leg_step_counter >= max_leg_steps:
                    break

        end_ctx = env.decision_context()
        end_traj_idx = len(env.trajectory) - 1
        traj_all = np.asarray(env.trajectory, dtype=np.float64)
        vr_all = (
            np.asarray(env.velocity_r_trajectory, dtype=np.float64)
            if hasattr(env, "velocity_r_trajectory") and len(env.velocity_r_trajectory) == len(traj_all)
            else None
        )
        thrust_all = np.asarray(thrust_history, dtype=np.float64)
        if len(thrust_all) != len(traj_all):
            thrust_all = np.resize(thrust_all, (len(traj_all), 2))

        # 按每航段起点的真实因果障碍地图按需构造/复用 A* 规划器，严禁使用回合结束时的未来障碍地图
        planner: ReferencePlanner | None = None
        planner_obs_sig = None
        events = selector.events
        waypoints = np.asarray(end_ctx["waypoints"], dtype=np.float64).reshape(-1, 2)
        goal_pos = np.asarray(end_ctx["goal"], dtype=np.float64).reshape(2)

        for idx, ev in enumerate(events):
            start_ctx = ev["context"]
            if use_astar:
                obs_sig = obstacles_signature(start_ctx["obstacles"])
                if planner is None or obs_sig != planner_obs_sig:
                    planner = ReferencePlanner(start_ctx, resolution=2.0, safety_margin=1.0)
                    planner_obs_sig = obs_sig
            chosen = int(ev["chosen_index"])
            target_pos = goal_pos if chosen < 0 else waypoints[chosen]
            s_idx = int(ev["traj_idx"])
            if idx + 1 < len(events):
                nxt = events[idx + 1]
                e_idx = int(nxt["traj_idx"])
                e_ctx = nxt["context"]
                reached = bool(np.asarray(e_ctx["visited"])[chosen]) if chosen >= 0 else bool(e_ctx["success"])
                leg_steps = max(1, int(nxt["step_count"]) - int(ev["step_count"]))
                valid_reach = True
            else:
                e_idx = end_traj_idx
                e_ctx = end_ctx
                reached = bool(np.asarray(e_ctx["visited"])[chosen]) if chosen >= 0 else bool(e_ctx["success"])
                leg_steps = max(1, int(e_ctx["step_count"]) - int(ev["step_count"]))
                valid_reach = reached or (leg_steps >= min_fail_steps)

            if e_idx <= s_idx:
                continue
            leg_traj = traj_all[s_idx : e_idx + 1]
            # 优先直接使用环境逐子步记录的真实动力学相对水速（越界裁剪时仍精确），缺失时回退差分估算
            leg_vr = (
                vr_all[s_idx : e_idx + 1]
                if vr_all is not None
                else _compute_substep_velocity_r(env, leg_traj, start_ctx, e_ctx, float(start_ctx["dt"]))
            )
            rec = _build_leg_record(
                start_ctx=start_ctx,
                end_ctx=e_ctx,
                target_pos=target_pos,
                chosen_index=chosen,
                traj_slice=leg_traj,
                thrust_slice=thrust_all[s_idx : e_idx + 1],
                velocity_r_slice=leg_vr,
                planner=planner,
                heuristic_cfg=heuristic_cfg,
                scene_seed=seed,
                source_kind=0,
                leg_index=idx,
                reached=reached,
                valid_reach=valid_reach,
                leg_steps=leg_steps,
                use_astar=use_astar,
                domain_runtime=getattr(env, "_domain_runtime", None),
            )
            records.append(rec)
    finally:
        env.close()
    return records


def _run_single_leg_episode(
    agent,
    encoder,
    single_task: dict,
    seed: int,
    max_leg_steps: int,
    hard_only: bool,
    heuristic_cfg: dict | None,
    use_astar: bool = True,
) -> list[dict]:
    cfg = {"task": single_task["task"], "env": copy.deepcopy(single_task["env"])}
    cfg["env"]["max_steps"] = int(max_leg_steps)
    env = build_env(cfg, single_task["task"])
    try:
        obs, _ = env.reset(seed=int(seed))
        start_ctx = env.decision_context()
        target_pos = np.asarray(start_ctx["goal"], dtype=np.float64).reshape(2)

        # 若为困难过采样模式，先只按几何条件筛选（障碍阻挡直连或初始大角度背向目标）
        if hard_only:
            vec_probe, _, _ = extract_leg_features(
                start_ctx,
                target_pos,
                start_ctx["obstacles"],
                start_ctx["map_size"],
                float(start_ctx["boat_radius"]),
                use_astar=use_astar,
            )
            # vec[12] = straight_min_clear/20, vec[1] = cos(dh), vec[16] = detour_ratio
            is_hard = (vec_probe[12] < 0.25) or (vec_probe[1] < -0.2) or (vec_probe[16] > 0.08)
            if not is_hard:
                return []

        thrust_history = [np.array([env.robot.left_thrust, env.robot.right_thrust], dtype=np.float64)]
        terminated = truncated = False
        while not (terminated or truncated):
            state = encoder(obs)
            action = np.asarray(agent.act(state, deterministic=True), dtype=np.float32)
            len_before = len(env.trajectory)
            obs, _, terminated, truncated, _ = env.step(action)
            added = len(env.trajectory) - len_before
            t_after = np.array([env.robot.left_thrust, env.robot.right_thrust], dtype=np.float64)
            if added > 0:
                thrust_history.extend([t_after.copy() for _ in range(added)])

        end_ctx = env.decision_context()
        traj_all = np.asarray(env.trajectory, dtype=np.float64)
        thrust_all = np.asarray(thrust_history, dtype=np.float64)
        if len(thrust_all) != len(traj_all):
            thrust_all = np.resize(thrust_all, (len(traj_all), 2))
        if len(traj_all) <= 1:
            return []

        planner = ReferencePlanner(start_ctx, resolution=2.0, safety_margin=1.0) if use_astar else None
        reached = bool(end_ctx["success"])
        leg_vr = (
            np.asarray(env.velocity_r_trajectory, dtype=np.float64)
            if hasattr(env, "velocity_r_trajectory") and len(env.velocity_r_trajectory) == len(traj_all)
            else _compute_substep_velocity_r(env, traj_all, start_ctx, end_ctx, float(start_ctx["dt"]))
        )
        rec = _build_leg_record(
            start_ctx=start_ctx,
            end_ctx=end_ctx,
            target_pos=target_pos,
            chosen_index=-1,
            traj_slice=traj_all,
            thrust_slice=thrust_all,
            velocity_r_slice=leg_vr,
            planner=planner,
            heuristic_cfg=heuristic_cfg,
            scene_seed=seed,
            source_kind=2 if hard_only else 1,
            leg_index=0,
            reached=reached,
            valid_reach=True,
            leg_steps=max(1, int(end_ctx["step_count"])),
            use_astar=use_astar,
            domain_runtime=getattr(env, "_domain_runtime", None),
        )
        return [rec]
    finally:
        env.close()


_WORKER_STATE: dict = {}


def _init_worker(pretrained_path: str, patrol_task: dict, single_task: dict,
                 max_leg_steps: int, min_fail_steps: int, heuristic_cfg: dict | None,
                 use_astar: bool = True):
    torch.set_num_threads(1)
    agent, encoder, _ = load_checkpoint(pretrained_path, device="cpu")
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        agent=agent,
        encoder=encoder,
        patrol_task=patrol_task,
        single_task=single_task,
        max_leg_steps=max_leg_steps,
        min_fail_steps=min_fail_steps,
        heuristic_cfg=heuristic_cfg,
        use_astar=bool(use_astar),
    )


def _worker_job(job: tuple) -> tuple[int, list[dict]]:
    job_idx, kind, seed, extra = job
    st = _WORKER_STATE
    if kind == "patrol":
        recs = _run_patrol_episode(
            st["agent"],
            st["encoder"],
            st["patrol_task"],
            seed,
            extra,
            st["max_leg_steps"],
            st["min_fail_steps"],
            st["heuristic_cfg"],
            use_astar=st["use_astar"],
        )
    else:
        recs = _run_single_leg_episode(
            st["agent"],
            st["encoder"],
            st["single_task"],
            seed,
            st["max_leg_steps"],
            bool(extra),
            st["heuristic_cfg"],
            use_astar=st["use_astar"],
        )
    return job_idx, recs


def _load_heuristic_cfg(calibration_path: str | None) -> dict | None:
    if not calibration_path:
        return None
    cal_file = project_path(calibration_path).resolve()
    embedded = json.loads(cal_file.read_text(encoding="utf-8"))
    return resolve_heuristic_config(
        {
            "strategy": "cost_greedy",
            "version": 1,
            "weights": [0.25, 0.25, 0.25, 0.25],
            "calibration": embedded,
        }
    )


def collect_dataset(
    *,
    pretrained: str | Path,
    output_dir: str | Path,
    patrol_episodes: int = 1600,
    single_episodes: int = 2500,
    hard_single_episodes: int = 2500,
    patrol_start_seed: int = 50000,
    single_start_seed: int = 70000,
    max_leg_steps: int = 600,
    min_fail_steps: int = 250,
    patrol_task_path: str | Path = DEFAULT_PATROL_TASK,
    single_task_path: str | Path = DEFAULT_SINGLE_LEG_TASK,
    calibration_path: str | Path | None = None,
    workers: int = 8,
    use_astar: bool = True,
) -> dict:
    """采集并保存阶段 A/B 共用的航段数据集。"""
    t0 = perf_counter()
    pretrained_path = project_path(pretrained).resolve()
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    patrol_task = json.loads(project_path(patrol_task_path).read_text(encoding="utf-8"))
    single_task = json.loads(project_path(single_task_path).read_text(encoding="utf-8"))

    # 先在主进程读取检查点元数据与校验种子隔离
    _, _, meta = load_checkpoint(pretrained_path, device="cpu")
    patrol_seeds = list(range(int(patrol_start_seed), int(patrol_start_seed) + int(patrol_episodes)))
    single_seeds = list(range(int(single_start_seed), int(single_start_seed) + int(single_episodes)))
    hard_start = int(single_start_seed) + int(single_episodes)
    hard_seeds = list(range(hard_start, hard_start + int(hard_single_episodes)))
    validate_collection_seeds(patrol_seeds + single_seeds + hard_seeds, metadata=meta)

    heuristic_cfg = _load_heuristic_cfg(str(calibration_path) if calibration_path else None)

    # Patrol8 多样化选点策略配比：35% random, 25% nearest, 20% distance_tour, 20% eps_nearest
    modes_cycle = (
        ["random"] * 7 + ["nearest"] * 5 + ["distance_tour"] * 4 + ["eps_nearest"] * 4
    )
    jobs: list[tuple] = []
    for i, seed in enumerate(patrol_seeds):
        jobs.append((len(jobs), "patrol", seed, modes_cycle[i % len(modes_cycle)]))
    for seed in single_seeds:
        jobs.append((len(jobs), "single", seed, False))
    for seed in hard_seeds:
        jobs.append((len(jobs), "single", seed, True))

    ordered_results: list[list[dict]] = [[] for _ in range(len(jobs))]
    n_workers = max(1, int(workers))
    if n_workers == 1:
        _init_worker(
            str(pretrained_path), patrol_task, single_task,
            int(max_leg_steps), int(min_fail_steps), heuristic_cfg,
            bool(use_astar),
        )
        for job in jobs:
            j_idx, recs = _worker_job(job)
            ordered_results[j_idx] = recs
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(
                str(pretrained_path),
                patrol_task,
                single_task,
                int(max_leg_steps),
                int(min_fail_steps),
                heuristic_cfg,
                bool(use_astar),
            ),
        ) as pool:
            for j_idx, recs in pool.map(_worker_job, jobs, chunksize=8):
                ordered_results[j_idx] = recs

    all_records = [rec for bucket in ordered_results for rec in bucket]
    if not all_records:
        raise RuntimeError("未采集到任何有效航段样本")

    # 按场景种子确定性划分 80% 训练 / 10% 验证 / 10% 校准保留集，防止同场景跨集合泄漏。
    unique_seeds = np.array(sorted({int(r["scene_seed"]) for r in all_records}), dtype=np.int64)
    split_rng = np.random.default_rng(20261119)
    perm = split_rng.permutation(len(unique_seeds))
    n_val = max(1, int(round(0.10 * len(unique_seeds))))
    n_cal = max(1, int(round(0.10 * len(unique_seeds))))
    val_seeds = set(unique_seeds[perm[:n_val]].tolist())
    cal_seeds = set(unique_seeds[perm[n_val : n_val + n_cal]].tolist())

    splits = np.zeros(len(all_records), dtype=np.uint8)  # 0=train, 1=val, 2=cal
    for idx, rec in enumerate(all_records):
        s = int(rec["scene_seed"])
        if s in val_seeds:
            splits[idx] = 1
        elif s in cal_seeds:
            splits[idx] = 2

    max_obs = max((len(r["obstacles"]) for r in all_records), default=0)
    obstacles_padded = np.zeros((len(all_records), max(max_obs, 1), 3), dtype=np.float32)
    num_obstacles = np.zeros((len(all_records),), dtype=np.int32)
    for idx, rec in enumerate(all_records):
        obs_arr = rec["obstacles"]
        cnt = len(obs_arr)
        num_obstacles[idx] = cnt
        if cnt > 0:
            obstacles_padded[idx, :cnt, :] = obs_arr

    packed = {
        "vec": np.stack([r["vec"] for r in all_records], axis=0),
        "grid": np.stack([r["grid"] for r in all_records], axis=0),
        "costs": np.stack([r["costs"] for r in all_records], axis=0),
        "min_clear": np.array([r["min_clear"] for r in all_records], dtype=np.float32),
        "collision": np.array([r["collision"] for r in all_records], dtype=np.uint8),
        "reached": np.array([r["reached"] for r in all_records], dtype=np.uint8),
        "valid_reach": np.array([r["valid_reach"] for r in all_records], dtype=np.uint8),
        "term": np.stack([r["term"] for r in all_records], axis=0),
        "traj": np.stack([r["traj"] for r in all_records], axis=0),
        "traj_scalars": np.stack([r["traj_scalars"] for r in all_records], axis=0),
        "heur_costs": np.stack([r["heur_costs"] for r in all_records], axis=0),
        "leg_start": np.stack([r["leg_start"] for r in all_records], axis=0),
        "leg_target": np.stack([r["leg_target"] for r in all_records], axis=0),
        "boat_radius": np.array([r["boat_radius"] for r in all_records], dtype=np.float32),
        "obstacles_padded": obstacles_padded,
        "num_obstacles": num_obstacles,
        "scene_seed": np.array([r["scene_seed"] for r in all_records], dtype=np.int64),
        "source_kind": np.array([r["source_kind"] for r in all_records], dtype=np.uint8),
        "leg_index": np.array([r["leg_index"] for r in all_records], dtype=np.int32),
        "leg_steps": np.array([r["leg_steps"] for r in all_records], dtype=np.int32),
        "chosen_index": np.array([r["chosen_index"] for r in all_records], dtype=np.int32),
        "split": splits,
    }
    npz_path = out_dir / "legs_dataset.npz"
    np.savez_compressed(npz_path, **packed)

    reached_mask = packed["reached"] == 1
    valid_mask = packed["valid_reach"] == 1
    coll_mask = packed["collision"] == 1
    elapsed = perf_counter() - t0
    manifest = {
        "version": 1,
        "dataset_file": str(npz_path.name),
        "source_checkpoint": {
            "path": str(pretrained_path),
            "sha256": hashlib.sha256(pretrained_path.read_bytes()).hexdigest(),
            "global_step": int(meta.get("global_step", 0)),
            "experiment": meta.get("experiment"),
        },
        "config": {
            "patrol_episodes": int(patrol_episodes),
            "single_episodes": int(single_episodes),
            "hard_single_episodes": int(hard_single_episodes),
            "patrol_start_seed": int(patrol_start_seed),
            "single_start_seed": int(single_start_seed),
            "max_leg_steps": int(max_leg_steps),
            "min_fail_steps": int(min_fail_steps),
            "safety_margin_d0": float(SAFETY_MARGIN_D0),
            "resample_points": int(RESAMPLE_POINTS),
            "vec_dim": int(VEC_DIM),
            "grid_shape": list(GRID_SHAPE),
            "term_dim": int(TERM_DIM),
            "traj_channels": int(TRAJ_CHANNELS),
            "cost_metrics": list(COST_METRICS),
            "use_astar": bool(use_astar),
            "traj_format_version": int(TRAJ_FORMAT_VERSION),
            "traj_resampling": "uniform_time",
            "traj_velocity_frame": "water",
            "thrust_recording": "step_hold",
        },
        "summary": {
            "num_legs": int(len(all_records)),
            "num_scenes": int(len(unique_seeds)),
            "split_counts": {
                "train": int(np.sum(splits == 0)),
                "val": int(np.sum(splits == 1)),
                "cal": int(np.sum(splits == 2)),
            },
            "source_counts": {
                "patrol8": int(np.sum(packed["source_kind"] == 0)),
                "single_leg": int(np.sum(packed["source_kind"] == 1)),
                "single_leg_hard": int(np.sum(packed["source_kind"] == 2)),
            },
            "reached_count": int(np.sum(reached_mask)),
            "unreached_valid_count": int(np.sum(valid_mask & (~reached_mask))),
            "reach_rate_valid": float(np.mean(reached_mask[valid_mask])) if np.any(valid_mask) else 0.0,
            "collision_count": int(np.sum(coll_mask)),
            "collision_rate": float(np.mean(coll_mask)),
            "reached_cost_medians": {
                name: float(np.median(packed["costs"][reached_mask, i]))
                for i, name in enumerate(COST_METRICS)
            }
            if np.any(reached_mask)
            else {},
            "elapsed_seconds": float(elapsed),
        },
    }
    write_json(out_dir / "manifest.json", json_value(manifest))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="采集阶段 A/B 航段能力模型数据集")
    parser.add_argument("--pretrained", required=True, type=Path, help="冻结控制器检查点路径")
    parser.add_argument("--output-dir", required=True, type=Path, help="数据集输出目录")
    parser.add_argument("--patrol-episodes", type=int, default=1600, help="Patrol8 多点巡航回合数")
    parser.add_argument("--single-episodes", type=int, default=2500, help="常规单航段回合数")
    parser.add_argument("--hard-single-episodes", type=int, default=2500, help="困难单航段候选回合数")
    parser.add_argument("--patrol-start-seed", type=int, default=50000, help="Patrol8 起始种子")
    parser.add_argument("--single-start-seed", type=int, default=70000, help="单航段起始种子")
    parser.add_argument("--max-leg-steps", type=int, default=600, help="单航段最大控制步数")
    parser.add_argument("--min-fail-steps", type=int, default=250, help="Patrol8 截断计为不可达的最小步数")
    parser.add_argument("--calibration", type=Path, default=None, help="可选启发式标定文件（用于同航段基线对比）")
    parser.add_argument("--workers", type=int, default=8, help="并行采样进程数")
    parser.add_argument("--no-astar", action="store_true", help="彻底关闭 A*，采集纯神经无搜索特征")
    args = parser.parse_args(argv)

    manifest = collect_dataset(
        pretrained=args.pretrained,
        output_dir=args.output_dir,
        patrol_episodes=args.patrol_episodes,
        single_episodes=args.single_episodes,
        hard_single_episodes=args.hard_single_episodes,
        patrol_start_seed=args.patrol_start_seed,
        single_start_seed=args.single_start_seed,
        max_leg_steps=args.max_leg_steps,
        min_fail_steps=args.min_fail_steps,
        calibration_path=args.calibration,
        workers=args.workers,
        use_astar=not args.no_astar,
    )
    print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
