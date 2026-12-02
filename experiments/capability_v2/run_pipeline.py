r"""v2 安全优先决策层端到端训练与全套件对比流水线（冻结同一共享 TD3 控制器 best.pt）。

四阶段流水线：
1. 多难度航段采集：保持共享 TD3 best.pt 完全冻结，在严格隔离种子段 (500000+) 覆盖
   标准/中难/高密强流三档分布采集带因果 flow_history 的 v2 特征数据集 (vec=33, grid=6x64x32)；
2. 训练 CapabilityEnsemble v2（5 成员 CoordConv 残差 CNN + 非对称 Focal 碰撞损失 + 温度校准）；
3. 在统一安全优先（整条巡回生存概率 -\sum log(1-p_coll) + 10% S_hinge）目标下重蒸馏 PointerNet v2；
4. 在全部 7 套测试集（structured_8 / random_8 / scale_10 / 12 / 15 / dense_strong_8 / 12）
   上与原 v1 模型及 GRL-EF† 等全部外部基线做严格对照。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from Decision.capability.collect import _RolloutPolicySelector, validate_collection_seeds
from Decision.capability.features import (
    COST_METRICS,
    GRID_V2_SHAPE,
    SAFETY_MARGIN_D0,
    TERM_DIM,
    VEC_V2_DIM,
    compute_leg_safety,
    compute_leg_safety_from_runtime,
    encode_terminal_state,
    extract_leg_features_v2,
)
from Decision.capability.model import CapabilityEnsemble
from Decision.capability.train import train_capability_ensemble
from Decision.pointer.train import collect_dream_dataset, train_pointer_network
from evaluator import evaluate_suite
from experiments.capability_stage_c.evaluate_stage_c import _ensure_large_scale_suites
from experiments.compare_external_sota import (
    DEFAULT_CALIBRATION,
    DEFAULT_RANDOM8_SUITE,
    DEFAULT_STRUCT8_SUITE,
    _load_cost_reference,
    _summarize_records,
)
from runtime import build_env, json_value, load_checkpoint, project_path, write_json

DEFAULT_CONTROLLER = (
    "Results/clean_v2/inloop_coevo_astar_free/TD3/pi1_capability_tour_coevo/"
    "20261122_005224_401764/closed/seed_0/models/best.pt"
)
DEFAULT_OUT_ROOT = "Results/clean_v2/capability_v2"


def _make_tier_env_config(tier: str, seed: int) -> dict:
    """构造三档难度训练环境（严格隔离测试分布种子，物理动力学与奖励保持原环境）。"""
    rng = np.random.default_rng(int(seed) + 13579)
    base = {
        "num_waypoints": 8,
        "num_obstacles": 20,
        "num_vortices": 8,
        "waypoints": None,
        "obstacles": None,
        "vortices": None,
        "map_size": [200.0, 200.0],
        "start": [5.0, 5.0],
        "goal": None,
        "closed_loop": True,
        "target_selection": "nearest_on_reach",
        "background_current": [0.2, 0.1],
        "obstacle_radius": 4.0,
        "vortex_core_radius_range": [5.0, 8.0],
        "vortex_edge_speed_range": [1.0, 1.5],
        "clearance": 10.0,
        "max_sampling_attempts": 10000,
        "visit_radius": 3.0,
        "waypoint_boundary_clearance": 5.0,
        "max_steps": 2000,
        "sensor_range": 20.0,
        "max_objects": 5,
        "perception_noise": True,
        "timestep_penalty": -0.1,
        "progress_weight": 1.0,
        "waypoint_reward": 10.0,
        "goal_reward": 50.0,
        "collision_penalty": -50.0,
        "boundary_penalty": -1.0,
    }
    if tier == "standard":
        base["num_waypoints"] = 8 if float(rng.random()) < 0.75 else 10
        base["max_steps"] = 2000 if base["num_waypoints"] == 8 else 2400
    elif tier == "medium":
        base["num_waypoints"] = 8 if float(rng.random()) < 0.65 else 10
        base["num_obstacles"] = int(rng.integers(26, 33))
        base["obstacle_radius"] = float(rng.uniform(4.0, 4.4))
        base["clearance"] = float(rng.uniform(7.5, 9.0))
        base["num_vortices"] = int(rng.integers(9, 13))
        base["vortex_core_radius_range"] = [5.5, 8.5]
        base["vortex_edge_speed_range"] = [1.2, 1.8]
        base["background_current"] = [float(rng.uniform(0.15, 0.35)), float(rng.uniform(0.05, 0.22))]
        base["max_steps"] = 2400 if base["num_waypoints"] == 8 else 2600
    else:  # dense_strong
        base["num_waypoints"] = 8 if float(rng.random()) < 0.65 else 12
        base["num_obstacles"] = int(rng.integers(32, 39))
        base["obstacle_radius"] = float(rng.uniform(4.2, 4.7))
        base["clearance"] = float(rng.uniform(6.6, 7.6))
        base["num_vortices"] = int(rng.integers(10, 15))
        base["vortex_core_radius_range"] = [6.0, 9.0]
        base["vortex_edge_speed_range"] = [1.4, 2.05]
        base["background_current"] = [float(rng.uniform(0.20, 0.42)), float(rng.uniform(0.10, 0.28))]
        base["max_steps"] = 2400 if base["num_waypoints"] == 8 else 3000
    return base


def _collect_chunk_worker(args: tuple) -> list[dict]:
    ctrl_path, jobs = args
    torch.set_num_threads(1)
    agent, encoder, _ = load_checkpoint(ctrl_path, device="cpu")
    records: list[dict] = []

    for seed, tier, rollout_mode in jobs:
        env_cfg = _make_tier_env_config(tier, seed)
        # distance_tour 精确枚举容量上限为 8 点；N > 8 时退回 eps_nearest
        eff_mode = "eps_nearest" if (rollout_mode == "distance_tour" and env_cfg["num_waypoints"] > 8) else rollout_mode
        env_ref: list = [None]
        selector = _RolloutPolicySelector(eff_mode, seed, env_ref)
        env = build_env({"task": "closed", "env": env_cfg}, "closed")
        env.target_selector = selector
        env_ref[0] = env
        try:
            obs, _ = env.reset(seed=int(seed))
            done = False
            while not done:
                action = agent.act(encoder(obs), deterministic=True)
                obs, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

            end_ctx = env.decision_context()
            end_traj_idx = len(env.trajectory) - 1
            traj_all = np.asarray(env.trajectory, dtype=np.float64)
            events = selector.events
            for idx, ev in enumerate(events):
                start_ctx = ev["context"]
                s_idx = int(ev["traj_idx"])
                if idx + 1 < len(events):
                    nxt_ctx = events[idx + 1]["context"]
                    e_idx = int(events[idx + 1]["traj_idx"])
                    leg_steps = int(events[idx + 1]["step_count"]) - int(ev["step_count"])
                else:
                    nxt_ctx = end_ctx
                    e_idx = end_traj_idx
                    leg_steps = int(end_ctx["step_count"]) - int(ev["step_count"])

                if e_idx <= s_idx:
                    continue
                chosen = int(ev["chosen_index"])
                target_pos = (
                    np.asarray(start_ctx["goal"], dtype=np.float64)
                    if chosen < 0
                    else np.asarray(start_ctx["waypoints"], dtype=np.float64)[chosen]
                )
                reached = bool(nxt_ctx["success"]) if chosen < 0 else bool(np.asarray(nxt_ctx["visited"])[chosen])
                valid_reach = reached or (leg_steps >= 40)

                traj_slice = traj_all[s_idx : e_idx + 1]
                dt = float(start_ctx["dt"])
                boat_r = float(start_ctx["boat_radius"])
                t_start_leg = float(start_ctx.get("metrics", {}).get("elapsed_time", 0.0))
                s_hinge, min_clear, collision = compute_leg_safety_from_runtime(
                    traj_slice[:, :2],
                    getattr(env, "_domain_runtime", None),
                    start_ctx["obstacles"],
                    boat_r,
                    t_start=t_start_leg,
                    dt=dt,
                    d0=SAFETY_MARGIN_D0,
                )
                coll_sub_delta = int(nxt_ctx.get("collision_substeps", 0)) - int(start_ctx.get("collision_substeps", 0))
                if coll_sub_delta > 0:
                    collision = True
                    min_clear = min(float(min_clear), 0.0)
                    s_hinge = max(float(s_hinge), float(coll_sub_delta) * dt)
                m0, m1 = start_ctx["metrics"], nxt_ctx["metrics"]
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
                vec, grid = extract_leg_features_v2(
                    start_ctx,
                    target_pos,
                    start_ctx["obstacles"],
                    start_ctx["map_size"],
                    boat_r,
                    flow_history=start_ctx.get("flow_history"),
                )
                term = encode_terminal_state(start_ctx["position"], target_pos, nxt_ctx)
                # 按场景种子永久分组划分：70% train (0..13), 15% val (14..16), 15% cal (17..19)
                rem20 = int(seed) % 20
                split_id = 0 if rem20 < 14 else (1 if rem20 < 17 else 2)
                records.append(
                    {
                        "vec": vec,
                        "grid": grid,
                        "costs": costs,
                        "min_clear": np.float32(min_clear),
                        "collision": np.uint8(1 if collision else 0),
                        "reached": np.uint8(1 if reached else 0),
                        "valid_reach": np.uint8(1 if valid_reach else 0),
                        "term": term,
                        "scene_seed": np.int64(seed),
                        "split": np.int8(split_id),
                        "tier_id": np.uint8(0 if tier == "standard" else (1 if tier == "medium" else 2)),
                    }
                )
        finally:
            env.close()
    return records


def _file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verify_cached_source(meta_path: Path, expected_ctrl: str, expected_sha: str, stage_label: str) -> None:
    """复用已有阶段产物前严格校验来源控制器路径与 SHA256，防止不同控制器产物混用。"""
    if not meta_path.is_file():
        raise ValueError(
            f"[{stage_label}] 发现已有产物但缺少来源校验清单 {meta_path}；"
            f"请使用全新的 --output-root 或清理旧产物后再运行。"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cached_sha = meta.get("source_checkpoint_sha256")
    cached_path = meta.get("source_checkpoint")
    if cached_sha is not None:
        if str(cached_sha) != str(expected_sha):
            raise ValueError(
                f"[{stage_label}] 来源控制器 SHA256 不一致（缓存={cached_sha[:12]}，当前={expected_sha[:12]}）；"
                f"禁止复用不同控制器的产物，请指定新的 --output-root。"
            )
    elif cached_path is not None and str(Path(cached_path).resolve()) != str(Path(expected_ctrl).resolve()):
        raise ValueError(
            f"[{stage_label}] 来源控制器路径不一致（缓存={cached_path}，当前={expected_ctrl}）；"
            f"禁止复用不同控制器的产物，请指定新的 --output-root。"
        )


def stage1_collect_v2_dataset(
    ctrl_path: str,
    out_dir: Path,
    *,
    num_episodes: int = 1200,
    start_seed: int = 500000,
    workers: int = 4,
) -> Path:
    ds_dir = out_dir / "dataset"
    manifest_path = ds_dir / "manifest.json"
    ctrl_sha = _file_sha256(ctrl_path)
    if manifest_path.is_file() and (ds_dir / "dataset.npz").is_file():
        _verify_cached_source(manifest_path, ctrl_path, ctrl_sha, "Stage 1")
        print(f"[Stage 1] 复用已有 v2 数据集（来源校验通过）：{ds_dir}", flush=True)
        return ds_dir

    t0 = time.perf_counter()
    seeds = list(range(start_seed, start_seed + int(num_episodes)))
    validate_collection_seeds(seeds)

    n_std = int(round(num_episodes * 0.40))
    n_med = int(round(num_episodes * 0.35))
    rollout_modes = ("eps_nearest", "distance_tour", "random")
    jobs = []
    for idx, s in enumerate(seeds):
        tier = "standard" if idx < n_std else ("medium" if idx < n_std + n_med else "dense_strong")
        mode = rollout_modes[idx % len(rollout_modes)]
        jobs.append((s, tier, mode))

    chunks = [jobs[i::workers] for i in range(workers)]
    all_recs: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_collect_chunk_worker, [(ctrl_path, c) for c in chunks if c]):
            all_recs.extend(part)

    n = len(all_recs)
    arrays = {
        "vec": np.stack([r["vec"] for r in all_recs], axis=0).astype(np.float32),
        "grid": np.stack([r["grid"] for r in all_recs], axis=0).astype(np.float32),
        "costs": np.stack([r["costs"] for r in all_recs], axis=0).astype(np.float32),
        "min_clear": np.array([r["min_clear"] for r in all_recs], dtype=np.float32),
        "collision": np.array([r["collision"] for r in all_recs], dtype=np.uint8),
        "reached": np.array([r["reached"] for r in all_recs], dtype=np.uint8),
        "valid_reach": np.array([r["valid_reach"] for r in all_recs], dtype=np.uint8),
        "term": np.stack([r["term"] for r in all_recs], axis=0).astype(np.float32),
        "heur_costs": np.full((n, 4), np.nan, dtype=np.float32),
        "scene_seed": np.array([r["scene_seed"] for r in all_recs], dtype=np.int64),
        "split": np.array([r["split"] for r in all_recs], dtype=np.int8),
        "tier_id": np.array([r["tier_id"] for r in all_recs], dtype=np.uint8),
    }
    assert arrays["vec"].shape == (n, VEC_V2_DIM)
    assert arrays["grid"].shape == (n, *GRID_V2_SHAPE)

    ds_dir.mkdir(parents=True, exist_ok=True)
    del all_recs
    np.savez(ds_dir / "dataset.npz", **arrays)
    summary = {
        "num_episodes": int(num_episodes),
        "num_legs": int(n),
        "collision_legs": int(np.sum(arrays["collision"] == 1)),
        "collision_rate": float(np.mean(arrays["collision"])),
        "reached_rate": float(np.mean(arrays["reached"])),
        "split_counts": {
            "train": int(np.sum(arrays["split"] == 0)),
            "val": int(np.sum(arrays["split"] == 1)),
            "cal": int(np.sum(arrays["split"] == 2)),
        },
        "tier_counts": {
            "standard": int(np.sum(arrays["tier_id"] == 0)),
            "medium": int(np.sum(arrays["tier_id"] == 1)),
            "dense_strong": int(np.sum(arrays["tier_id"] == 2)),
        },
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    write_json(
        manifest_path,
        {
            "source_checkpoint": ctrl_path,
            "source_checkpoint_sha256": ctrl_sha,
            "dataset_file": "dataset.npz",
            "config": {"use_astar": False, "feature_version": 2, "start_seed": int(start_seed)},
            "summary": summary,
        },
    )
    print(
        f"[Stage 1] 采集完成：{n} 条航段（碰撞率 {summary['collision_rate']*100:.1f}%, "
        f"train/val/cal={summary['split_counts']}）耗时 {summary['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return ds_dir


def stage4_evaluate_all_suites(
    ctrl_path: str,
    cap_v2_path: Path,
    ptr_v2_path: Path,
    cost_ref: dict,
    out_dir: Path,
    device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    ens = CapabilityEnsemble.load(cap_v2_path, device="cpu")
    cost_means = list(ens.metadata.get("planning_score_scales", ens.metadata["cost_means"]))
    j_scales = list(cost_ref["scales"]) + [float(cost_means[4])]

    ptr_common = {
        "strategy": "pointer_tour",
        "version": 1,
        "model_path": str(cap_v2_path.resolve()),
        "pointer_model_path": str(ptr_v2_path.resolve()),
        "device": device,
        "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        "grid_resolution": 2.0,
        "safety_margin": 1.0,
        "max_waypoints": 25,
        "exact_dp_threshold": 6,
        "beam_width": 16,
        "top_first_k": 5,
        "branch_k": 6,
        "suffix_dp_threshold": 5,
        "kappa": 1.0,
        "cost_kappa": 0.25,
        "collision_threshold": 0.99,
        "reach_threshold": 0.45,
        "min_clear_threshold": -0.5,
        "reach_penalty_weight": 2.0,
        "score_scales": j_scales,
    }
    configs = {
        "Ours-v2(safe_bal)": {
            **ptr_common,
            "collision_penalty_weight": 18.0,
            "metric_weights": [0.225, 0.225, 0.225, 0.225, 0.10],
        },
        "Ours-v2(safe_strict)": {
            **ptr_common,
            "collision_penalty_weight": 30.0,
            "metric_weights": [0.2125, 0.2125, 0.2125, 0.2125, 0.15],
        },
    }

    scale_paths = _ensure_large_scale_suites()
    suites = {
        "structured_8": str(project_path(DEFAULT_STRUCT8_SUITE).resolve()),
        "random_8": str(project_path(DEFAULT_RANDOM8_SUITE).resolve()),
        "scale_10": scale_paths["scale_10"],
        "scale_12": scale_paths["scale_12"],
        "scale_15": scale_paths["scale_15"],
        "dense_strong_8": str(project_path("Results/shared_scenes/stress_dense_strong/dense_strong_8.json").resolve()),
        "dense_strong_12": str(project_path("Results/shared_scenes/stress_dense_strong/dense_strong_12.json").resolve()),
    }

    agent, encoder, _ = load_checkpoint(ctrl_path, device=device)
    results: dict[str, dict[str, dict]] = {s: {} for s in suites}

    for sname, spath in suites.items():
        suite = json.loads(Path(spath).read_text(encoding="utf-8"))
        for cname, dcfg in configs.items():
            edir = out_dir / "evaluations" / sname / cname
            summ, recs = evaluate_suite(
                agent,
                encoder,
                suite,
                output_dir=edir,
                save_trajectories=True,
                decision_config=dcfg,
                cost_reference=cost_ref,
            )
            parsed = _summarize_records(edir, recs, summ, cost_ref)
            results[sname][cname] = parsed
            print(
                f"[{sname:15s}] {cname:22s} | SR={parsed['success_rate']*100:5.1f}% CF={parsed['collision_free_success_rate']*100:5.1f}% "
                f"CR={parsed['collision_rate']*100:4.1f}% PL={parsed['success_path_length_mean'] or 0:6.1f} "
                f"PT={parsed['success_elapsed_time_mean'] or 0:5.1f} Sm={parsed['success_path_smoothness_mean'] or 0:5.2f} "
                f"J={parsed['success_actual_cost_mean'] or 0:.3f} IT/ep={parsed['planning_seconds_per_episode'] or 0:.4f}s "
                f"IT/dec={(parsed['seconds_per_decision'] or 0)*1000:5.2f}ms | {time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    # 仅当当前控制器与默认对照报告使用同一冻结检查点时，才合并旧基线对照表；
    # 若使用了自定义非默认控制器，则不混用旧控制器基线，输出当前控制器的独立评测表。
    default_ctrl_resolved = project_path(DEFAULT_CONTROLLER).resolve()
    same_as_default_ctrl = (
        default_ctrl_resolved.is_file()
        and _file_sha256(ctrl_path) == _file_sha256(default_ctrl_resolved)
    )
    paper_rep = None
    stress_rep = None
    if same_as_default_ctrl:
        paper_path = project_path("Results/clean_v2/external_sota_paper_final/external_sota_report.json")
        stress_path = project_path("Results/clean_v2/stress_test_dense_strong/stress_test_report.json")
        if paper_path.is_file() and stress_path.is_file():
            paper_rep = json.loads(paper_path.read_text(encoding="utf-8"))
            stress_rep = json.loads(stress_path.read_text(encoding="utf-8"))

    header_note = (
        "> 共享同一冻结底层 TD3 控制器 `best.pt`（零控制器改动），严格局部因果流速记忆边界，免 A*。"
        if (paper_rep is not None and stress_rep is not None)
        else f"> 独立评测报告（自定义控制器 `{ctrl_path}`，未混入默认控制器的旧外部基线对照数据）。"
    )
    lines = [
        "# CapabilityNet v2 + 安全优先决策层全套件评测报告",
        "",
        header_note,
        "",
    ]
    for sname in suites:
        src = {}
        if paper_rep is not None and stress_rep is not None:
            src = paper_rep["suites"][sname] if sname in paper_rep["suites"] else stress_rep["suites"][sname]
        lines.append(f"## {sname}")
        lines.append("")
        lines.append(
            "| Method | SR (%) | CF-SR (%) | CR (%) | PL (m) | PT (s) | EC (N·s) | Sm (rad²) | J | IT/ep (s) | IT/dec (ms) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        rows = []
        for ref_m in ("ATSP-k-opt (LKH-style)", "POMO", "GRL-EF", "Ours(bal3d)", "Ours(j_aligned)"):
            if ref_m in src:
                rows.append((ref_m, src[ref_m]))
        for cname in configs:
            rows.append((cname, results[sname][cname]))
        for label, s in rows:
            pl = f"{s['success_path_length_mean']:.1f}" if s["success_path_length_mean"] is not None else "N/A"
            pt = f"{s['success_elapsed_time_mean']:.1f}" if s["success_elapsed_time_mean"] is not None else "N/A"
            ec = f"{s['success_energy_proxy_mean']:.0f}" if s["success_energy_proxy_mean"] is not None else "N/A"
            sm = f"{s['success_path_smoothness_mean']:.2f}" if s["success_path_smoothness_mean"] is not None else "N/A"
            jv = f"{s['success_actual_cost_mean']:.3f}" if s["success_actual_cost_mean"] is not None else "N/A"
            if label == "GRL-EF" and "high_level_seconds_per_episode" in s:
                it_ep = f"{s['high_level_seconds_per_episode']:.4f}† ({s['total_planning_seconds_per_episode_incl_rollout']:.2f}s*)"
                it_dec = f"{s['high_level_seconds_per_episode']*1000:.2f}†"
                label = "GRL-EF†"
            else:
                it_ep = f"{s['planning_seconds_per_episode']:.4f}" if s.get("planning_seconds_per_episode") is not None else "N/A"
                it_dec = f"{s['seconds_per_decision']*1000:.2f}" if s.get("seconds_per_decision") is not None else "N/A"
            lines.append(
                f"| {label} | {s['success_rate']*100:.1f} | {s['collision_free_success_rate']*100:.1f} | "
                f"{s['collision_rate']*100:.1f} | {pl} | {pt} | {ec} | {sm} | {jv} | {it_ep} | {it_dec} |"
            )
        lines.append("")

    write_json(out_dir / "eval_v2_report.json", {"suites": results, "controller": ctrl_path, "capability_v2": str(cap_v2_path), "pointer_v2": str(ptr_v2_path)})
    (out_dir / "eval_v2_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[Stage 4] 全套对比报告已保存至：{out_dir / 'eval_v2_tables.md'}", flush=True)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="CapabilityNet v2 + 安全优先决策层端到端流水线")
    parser.add_argument("--controller", type=Path, default=Path(DEFAULT_CONTROLLER))
    parser.add_argument("--calibration", type=Path, default=Path(DEFAULT_CALIBRATION))
    parser.add_argument("--output-root", type=Path, default=Path(DEFAULT_OUT_ROOT))
    parser.add_argument("--num-episodes", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--pointer-epochs", type=int, default=45)
    parser.add_argument("--collect-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    ctrl_path = str(project_path(args.controller).resolve())
    ctrl_sha = _file_sha256(ctrl_path)
    out_root = project_path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cost_ref = _load_cost_reference(args.calibration)

    # Stage 1: 多难度带因果流场记忆的 v2 数据采集（冻结同一 best.pt）
    ds_dir = stage1_collect_v2_dataset(
        ctrl_path, out_root, num_episodes=args.num_episodes, workers=args.collect_workers
    )

    # Stage 2: 训练 5 成员 CapabilityEnsemble v2
    model_dir = out_root / "model"
    cap_ckpt = model_dir / "capability_ensemble.pt"
    cap_source_meta = model_dir / "source_manifest.json"
    if not cap_ckpt.is_file():
        print("[Stage 2] 开始训练 5 成员 CapabilityEnsemble v2 (6x64x32 CoordConv ResCNN)...", flush=True)
        cap_rep = train_capability_ensemble(
            dataset_dir=ds_dir,
            output_dir=model_dir,
            num_members=5,
            epochs=args.epochs,
            batch_size=192,
            lr=1.2e-3,
            hidden_dim=256,
            dropout=0.05,
            kappa=1.0,
            seed=0,
            device=args.device,
        )
        write_json(cap_source_meta, {"source_checkpoint": ctrl_path, "source_checkpoint_sha256": ctrl_sha})
        cal_r = cap_rep["calibration_evaluation"]["risk"]
        print(
            f"[Stage 2] CapabilityEnsemble v2 训练完成 | cal_coll_AUC={cal_r['collision_auc_upper']:.4f} "
            f"brier={cal_r['collision_brier']:.4f} temp={cap_rep['safety_calibration']['coll_temperature']:.2f} "
            f"min_clear_spearman={cal_r['min_clear_spearman']:.4f} | {cap_rep['elapsed_seconds']:.1f}s",
            flush=True,
        )
    else:
        _verify_cached_source(cap_source_meta, ctrl_path, ctrl_sha, "Stage 2")
        print(f"[Stage 2] 复用已有 CapabilityEnsemble v2（来源校验通过）：{cap_ckpt}", flush=True)

    # Stage 3: 在统一安全优先目标下重蒸馏 PointerNet v2
    ptr_root = out_root / "pointer"
    ptr_ckpt = ptr_root / "model" / "pointer_policy.pt"
    ptr_source_meta = ptr_root / "model" / "source_manifest.json"
    if not ptr_ckpt.is_file():
        print("[Stage 3] 开始安全优先梦境数据采集与 PointerNet v2 重蒸馏...", flush=True)
        dream_path = collect_dream_dataset(
            cap_ckpt,
            args.calibration,
            ptr_root,
            scales_n=(6, 8, 10, 12, 15),
            scenes_per_scale=80,
            start_seed=95000,
            device=args.device,
            safety_first=True,
            collision_threshold=0.99,
            collision_penalty_weight=18.0,
        )
        ptr_rep = train_pointer_network(
            dream_path,
            ptr_root / "model",
            epochs=args.pointer_epochs,
            batch_size=64,
            lr=1e-3,
            device=args.device,
        )
        write_json(ptr_source_meta, {"source_checkpoint": ctrl_path, "source_checkpoint_sha256": ctrl_sha})
        print(f"[Stage 3] PointerNet v2 训练完成：{ptr_rep.get('checkpoint')}", flush=True)
    else:
        _verify_cached_source(ptr_source_meta, ctrl_path, ctrl_sha, "Stage 3")
        print(f"[Stage 3] 复用已有 PointerNet v2（来源校验通过）：{ptr_ckpt}", flush=True)

    # Stage 4: 全部 7 套测试集完整对比评测
    stage4_evaluate_all_suites(ctrl_path, cap_ckpt, ptr_ckpt, cost_ref, out_root, device=args.device)


if __name__ == "__main__":
    main()
