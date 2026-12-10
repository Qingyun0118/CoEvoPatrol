"""并行采集动态海洋全能力航段数据集 D0（零种子泄露，覆盖常规/困难/巡航串联/动力学扰动四类分布）。"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from Decision.coevo.features import (
    ARRIVAL_DIM,
    CORRIDOR_MAX_OBSTACLES,
    COST_DIM,
    DEFAULT_SYSID_STATE,
    EGO_FEAT_DIM,
    OBS_FEAT_DIM,
    TRAJ_NUM_POINTS,
    _flow_trend_from_history,
    _obstacles_to_array,
    encode_leg_trajectory_local,
    extract_leg_features,
)
from Decision.coevo.sysid import CoEvoOnlineAgent
from Env.domain_evolution import make_dynamic_ocean_spec
from experiments.dynamic_benchmark.seed_registry import get_protected_seeds
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task, make_dynamic_single_leg_task
from experiments.scoring import SAFETY_MARGIN_D0, compute_leg_safety_from_runtime
from runtime import build_env, load_checkpoint, project_path

# 专属航段采集种子段，与 seed_registry 全部训练/验证/测试段严格零重叠
COEVO_D0_SEED_START = 500000
COEVO_CALIB_SEED_START = 600000


def _encode_arrival_local(
    end_pos: np.ndarray,
    end_heading: float,
    end_vel: np.ndarray,
    start_pos: np.ndarray,
    target_pos: np.ndarray,
) -> np.ndarray:
    """将到达终态编码至航段对齐坐标系（相对于目标点 target_pos）。"""
    p0 = np.asarray(start_pos, dtype=np.float64).reshape(2)
    pt = np.asarray(target_pos, dtype=np.float64).reshape(2)
    pe = np.asarray(end_pos, dtype=np.float64).reshape(2)
    d = pt - p0
    alpha = math.atan2(float(d[1]), float(d[0])) if np.hypot(d[0], d[1]) > 1e-9 else float(end_heading)
    ca, sa = math.cos(alpha), math.sin(alpha)
    rel = pe - pt
    dx = (ca * rel[0] + sa * rel[1]) / 10.0
    dy = (-sa * rel[0] + ca * rel[1]) / 10.0
    v_par = (ca * float(end_vel[0]) + sa * float(end_vel[1])) / 5.0
    v_perp = (-sa * float(end_vel[0]) + ca * float(end_vel[1])) / 5.0
    dth = float(end_heading) - alpha
    yr = float(end_vel[2]) if len(end_vel) >= 3 else 0.0
    return np.array(
        [np.clip(dx, -5.0, 5.0), np.clip(dy, -5.0, 5.0), math.cos(dth), math.sin(dth),
         np.clip(v_par, -2.0, 2.0), np.clip(v_perp, -2.0, 2.0), np.clip(yr, -2.0, 2.0)],
        dtype=np.float32,
    )


def _snapshot_leg_start(env, target_pos: np.ndarray, sysid: dict[str, float], is_immediate: bool = True):
    ctx = env.decision_context()
    obs_arr = _obstacles_to_array(ctx["obstacles"])
    cur = np.asarray(ctx["current"], dtype=np.float64).reshape(2)
    ft, fv = _flow_trend_from_history(cur, ctx.get("flow_history"), ctx.get("flow_history_times"))
    ego, obs_f, mask_f = extract_leg_features(
        ctx["position"],
        target_pos,
        heading=float(ctx["heading"]),
        velocity=np.asarray(ctx["velocity"], dtype=np.float64),
        velocity_r=np.asarray(ctx["velocity_r"], dtype=np.float64),
        left_thrust=float(ctx["left_thrust"]),
        right_thrust=float(ctx["right_thrust"]),
        damage=float(ctx.get("damage", 0.0)),
        current=cur,
        flow_trend=ft,
        flow_vol=fv,
        map_size=np.asarray(ctx["map_size"], dtype=np.float64),
        boat_radius=float(ctx["boat_radius"]),
        obs_array=obs_arr,
        is_immediate=is_immediate,
        sysid_state=sysid,
    )
    return {
        "ego": ego,
        "obs": obs_f,
        "obs_mask": mask_f,
        "start_pos": np.asarray(ctx["position"], dtype=np.float64).copy(),
        "target_pos": np.asarray(target_pos, dtype=np.float64).copy(),
        "t_start": float(env.elapsed_time),
        "traj_idx": len(env.trajectory),
        "pl": float(env.path_length),
        "pt": float(env.elapsed_time),
        "ec": float(env.energy_proxy),
        "sm": float(env.path_smoothness),
        "coll_steps": int(env.collision_steps),
        "damage": float(env.damage),
    }


def _finalize_leg_record(
    env, snap: dict[str, Any], *, leg_success: bool, regime_id: int, episode_id: int
) -> dict[str, Any]:
    traj_slice = np.asarray(env.trajectory[max(0, snap["traj_idx"] - 1):], dtype=np.float64)
    if len(traj_slice) == 0:
        traj_slice = np.asarray([snap["start_pos"], env.robot.position], dtype=np.float64)
    s_hinge, _, traj_coll = compute_leg_safety_from_runtime(
        traj_slice[:, :2],
        getattr(env, "_domain_runtime", None),
        env._active_obstacles(),
        float(env.robot.r),
        t_start=float(snap["t_start"]),
        dt=float(env.robot.dt),
        d0=SAFETY_MARGIN_D0,
    )
    d_pl = max(0.0, float(env.path_length) - snap["pl"])
    d_pt = max(0.0, float(env.elapsed_time) - snap["pt"])
    d_ec = max(0.0, float(env.energy_proxy) - snap["ec"])
    d_sm = max(0.0, float(env.path_smoothness) - snap["sm"])
    d_dmg = max(0.0, float(env.damage) - snap["damage"])
    leg_coll = bool(int(env.collision_steps) > snap["coll_steps"] or d_dmg > 1e-6 or traj_coll)
    leg_fail = not bool(leg_success)

    traj_loc = encode_leg_trajectory_local(traj_slice[:, :2], snap["start_pos"], snap["target_pos"])
    arr = _encode_arrival_local(
        env.robot.position,
        float(env.robot.theta),
        env.robot.velocity,
        snap["start_pos"],
        snap["target_pos"],
    )
    return {
        "ego": snap["ego"],
        "obs": snap["obs"],
        "obs_mask": snap["obs_mask"],
        "cost_raw": np.array([d_pl, d_pt, d_ec, d_sm, float(s_hinge)], dtype=np.float32),
        "y_coll": np.float32(1.0 if leg_coll else 0.0),
        "y_fail": np.float32(1.0 if leg_fail else 0.0),
        "dmg_delta": np.float32(d_dmg),
        "arrival": arr,
        "traj_local": traj_loc,
        "regime_id": np.int32(regime_id),
        "episode_id": np.int64(episode_id),
    }


def _randomize_initial_motion_and_damage(env, rng: np.random.Generator, *, max_damage: float = 0.45) -> None:
    """在单航段起航前随机注入非零航速、推力与历史损耗，覆盖真实巡航串联初始态。"""
    if float(rng.random()) < 0.70:
        speed = float(rng.uniform(0.4, 2.8))
        slip = float(rng.uniform(-0.35, 0.35))
        th = float(env.robot.theta)
        vrx = speed * math.cos(th + slip)
        vry = speed * math.sin(th + slip)
        yaw_r = float(rng.uniform(-0.35, 0.35))
        env.robot.velocity_r = np.array([vrx, vry, yaw_r], dtype=np.float64)
        cur = env.get_current_velocity(*env.robot.position)
        env.robot.update_velocity(cur)
        base_t = float(rng.uniform(100.0, 850.0))
        diff_t = float(rng.uniform(-250.0, 250.0))
        env.robot.left_thrust = float(np.clip(base_t + diff_t, -500.0, 1000.0))
        env.robot.right_thrust = float(np.clip(base_t - diff_t, -500.0, 1000.0))
    if float(rng.random()) < 0.25 and max_damage > 0.0:
        env.damage = float(rng.uniform(0.05, max_damage))


def _worker_collect(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    torch.set_num_threads(1)

    worker_id, ckpt_path, target_legs, seed_start, seed_stride, _include_perturbed = args
    agent, encoder, _ = load_checkpoint(ckpt_path, device="cpu")

    protected = get_protected_seeds()
    rng = np.random.default_rng(int(seed_start) + int(worker_id) * 9973)
    records: list[dict[str, Any]] = []
    ep_counter = 0

    while len(records) < int(target_legs):
        ep_seed = int(seed_start) + int(worker_id) + ep_counter * int(seed_stride)
        ep_counter += 1
        if ep_seed in protected:
            continue

        # 严格公平同分布采集（100% 常规 20 障碍 / 8 涡旋动态海洋，零 OOD 模板、零 30 障碍、零合成故障）：
        #   - regime 0 (55%): 常规单航段（含自然初速/航向/损伤覆盖）
        #   - regime 2 (45%): 常规 8 途径点闭环巡航真实串联航段
        regime = 0 if float(rng.random()) < 0.55 else 2

        if regime == 0:
            cfg = make_dynamic_single_leg_task()
            cfg["env"]["max_steps"] = 360
            env = build_env(cfg, "open")
            try:
                obs, _ = env.reset(seed=ep_seed)
                _randomize_initial_motion_and_damage(env, rng, max_damage=0.45)
                obs = env._get_observation()
                is_imm = bool(float(rng.random()) < 0.75)
                snap = _snapshot_leg_start(env, env.goal, DEFAULT_SYSID_STATE, is_immediate=is_imm)

                done = False
                info: dict[str, Any] = {}
                while not done:
                    act = agent.act(encoder(obs), deterministic=True)
                    obs, _, term, trunc, info = env.step(act)
                    done = bool(term or trunc)

                rec = _finalize_leg_record(
                    env, snap, leg_success=bool(info.get("success", False)), regime_id=0, episode_id=ep_seed
                )
                records.append(rec)
            finally:
                env.close()
        else:
            # 常规闭环 8 途径点巡航：严格仅当到达“当前指定目标”才判定本航段成功，彻底消除顺路误标
            cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=1600)
            env = build_env(cfg, "closed")
            try:
                if float(rng.random()) < 0.5:
                    def _rand_sel(ctx, _r=rng):
                        rem = np.flatnonzero(np.asarray(ctx["visited"]) == 0)
                        return int(_r.choice(rem)) if len(rem) else -1
                    env.target_selector = _rand_sel
                obs, _ = env.reset(seed=ep_seed)
                cur_target_idx = int(env._target_index)
                cur_target = env._target_position().copy()
                is_imm = bool(float(rng.random()) < 0.8)
                snap = _snapshot_leg_start(env, cur_target, DEFAULT_SYSID_STATE, is_immediate=is_imm)
                leg_steps = 0
                done = False
                info = {}
                while not done and len(records) < int(target_legs):
                    act = agent.act(encoder(obs), deterministic=True)
                    obs, _, term, trunc, info = env.step(act)
                    leg_steps += 1
                    done = bool(term or trunc)
                    reached_cmd = (
                        (cur_target_idx >= 0 and int(env.visited[cur_target_idx]) == 1)
                        or (cur_target_idx == -1 and bool(info.get("success", False)))
                    )
                    target_changed = int(env._target_index) != cur_target_idx
                    if reached_cmd or target_changed or done:
                        if leg_steps >= 2:
                            records.append(
                                _finalize_leg_record(
                                    env, snap, leg_success=bool(reached_cmd), regime_id=2, episode_id=ep_seed
                                )
                            )
                        if not done:
                            cur_target_idx = int(env._target_index)
                            cur_target = env._target_position().copy()
                            is_imm = bool(float(rng.random()) < 0.8)
                            snap = _snapshot_leg_start(env, cur_target, DEFAULT_SYSID_STATE, is_immediate=is_imm)
                            leg_steps = 0
            finally:
                env.close()

    return records[: int(target_legs)]


def collect_leg_dataset(
    ckpt_path: str | Path,
    out_path: str | Path,
    *,
    num_legs: int = 24000,
    num_workers: int = 8,
    seed_start: int = COEVO_D0_SEED_START,
    include_perturbed: bool = True,
) -> Path:
    t0 = time.perf_counter()
    ckpt_resolved = str(project_path(ckpt_path).resolve())
    out_file = project_path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    n_w = max(1, int(num_workers))
    per_w = [int(num_legs) // n_w + (1 if i < int(num_legs) % n_w else 0) for i in range(n_w)]
    tasks = [
        (wid, ckpt_resolved, per_w[wid], int(seed_start), n_w, bool(include_perturbed))
        for wid in range(n_w)
        if per_w[wid] > 0
    ]

    if n_w == 1:
        chunks = [_worker_collect(tasks[0])]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_w) as pool:
            chunks = pool.map(_worker_collect, tasks)

    all_recs = [r for ch in chunks for r in ch]
    N = len(all_recs)
    arrays = {
        "ego": np.stack([r["ego"] for r in all_recs], axis=0),
        "obs": np.stack([r["obs"] for r in all_recs], axis=0),
        "obs_mask": np.stack([r["obs_mask"] for r in all_recs], axis=0),
        "cost_raw": np.stack([r["cost_raw"] for r in all_recs], axis=0),
        "y_coll": np.array([r["y_coll"] for r in all_recs], dtype=np.float32),
        "y_fail": np.array([r["y_fail"] for r in all_recs], dtype=np.float32),
        "dmg_delta": np.array([r["dmg_delta"] for r in all_recs], dtype=np.float32),
        "arrival": np.stack([r["arrival"] for r in all_recs], axis=0),
        "traj_local": np.stack([r["traj_local"] for r in all_recs], axis=0),
        "regime_id": np.array([r["regime_id"] for r in all_recs], dtype=np.int32),
        "episode_id": np.array([r["episode_id"] for r in all_recs], dtype=np.int64),
    }
    np.savez_compressed(out_file, **arrays)
    elapsed = time.perf_counter() - t0
    stats = {
        "num_legs": int(N),
        "ckpt_path": ckpt_resolved,
        "seed_start": int(seed_start),
        "elapsed_seconds": float(elapsed),
        "collision_rate": float(np.mean(arrays["y_coll"])),
        "failure_rate": float(np.mean(arrays["y_fail"])),
        "damage_pos_rate": float(np.mean(arrays["dmg_delta"] > 1e-5)),
        "regime_counts": {str(k): int(np.sum(arrays["regime_id"] == k)) for k in range(4)},
        "cost_raw_mean": arrays["cost_raw"].mean(axis=0).tolist(),
    }
    out_file.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[CollectLegs] Saved {N} legs to {out_file} in {elapsed:.1f}s | "
        f"coll={stats['collision_rate']*100:.1f}%, fail={stats['failure_rate']*100:.1f}%, "
        f"dmg+={stats['damage_pos_rate']*100:.1f}%",
        flush=True,
    )
    return out_file


def main(argv=None):
    parser = argparse.ArgumentParser(description="并行采集 CoEvoPatrol 动态航段数据集")
    parser.add_argument(
        "--checkpoint",
        default="Results/dynamic_v2_nowall_baselines/pretrain/TD3/pi1_direct/dynamic_pretrain_scheme_b_damage_full/open/seed_0/models/best.pt",
    )
    parser.add_argument("--out", default="Results/coevo_experiments/datasets/d0_legs_24k.npz")
    parser.add_argument("--num-legs", type=int, default=24000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=COEVO_D0_SEED_START)
    args = parser.parse_args(argv)
    collect_leg_dataset(
        args.checkpoint,
        args.out,
        num_legs=args.num_legs,
        num_workers=args.workers,
        seed_start=args.seed_start,
    )


if __name__ == "__main__":
    main()
