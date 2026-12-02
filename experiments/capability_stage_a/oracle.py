"""真实仿真器 Beam-Search Oracle 上界（“完美梦”基线）。

在完全相同的冻结控制器 π_a^0 与完全相同的物理场景（含真实隐藏涡旋）下，
使用真实 USVEnv 仿真状态快照向前推演候选访问次序（宽度 B 的全巡回束搜索），
再通过标准 evaluator.evaluate_suite 重放最优次序，产生与所有基线口径完全一致的
上界结果与轨迹文件。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from Decision.capability.features import (
    DEFAULT_OMEGA,
    SAFETY_MARGIN_D0,
    compute_leg_safety,
    compute_leg_safety_from_runtime,
    compute_trajectory_safety,
    resolve_omega,
)
from evaluator import _run_episode, _finish_evaluation
from runtime import build_env, json_value, load_checkpoint, project_path, write_json

DEFAULT_STRUCTURED_SUITE = "Results/shared_scenes/dynamic_v1/full/structured/structured_dynamic_8.json"
DEFAULT_RANDOM_SUITE = "Results/shared_scenes/dynamic_v1/full/core/random_dynamic_8.json"
FROZEN_TRAIN_MEANS = [148.31, 74.58, 81320.18, 9.08, 312.97]


def _snapshot_env(env) -> dict:
    """精确保存 USVEnv 动力学、任务进度与感知随机源状态。"""
    r = env.robot
    return {
        "x": float(r.x),
        "y": float(r.y),
        "theta": float(r.theta),
        "velocity_r": r.velocity_r.copy(),
        "velocity": r.velocity.copy(),
        "left_thrust": float(r.left_thrust),
        "right_thrust": float(r.right_thrust),
        "visited": env.visited.copy(),
        "visit_order": list(env.visit_order),
        "step_count": int(env.step_count),
        "path_length": float(env.path_length),
        "elapsed_time": float(env.elapsed_time),
        "energy_proxy": float(env.energy_proxy),
        "path_smoothness": float(env.path_smoothness),
        "last_dir": env._last_path_direction,
        "terminated": bool(env._terminated),
        "truncated": bool(env._truncated),
        "reason": env._reason,
        "collision": bool(env.collision),
        "step_collision": bool(env.step_collision),
        "out_of_bounds": bool(env.out_of_bounds),
        "collision_steps": int(env.collision_steps),
        "collision_substeps": int(getattr(env, "_collision_substeps", 0)),
        "wall_collisions": int(getattr(env, "wall_collisions", 0)),
        "damage": float(getattr(env, "damage", 0.0)),
        "step_damage": float(getattr(env, "step_damage", 0.0)),
        "paralyzed": bool(getattr(env, "paralyzed", False)),
        "damage_events": copy.deepcopy(getattr(env, "damage_events", [])),
        "last_damage_time": dict(getattr(env, "_last_damage_time", {})),
        "target_index": int(env._target_index),
        "sensor_rng_state": copy.deepcopy(env._sensor_rng.bit_generator.state),
        "traj_last": env.trajectory[-1].copy(),
        "vel_r_last": env.velocity_r_trajectory[-1].copy() if getattr(env, "velocity_r_trajectory", None) else r.velocity_r[:2].copy(),
        "flow_history": [row.copy() for row in getattr(env, "flow_history", [])],
        "flow_history_times": list(getattr(env, "flow_history_times", [])),
    }


def _restore_env(env, snap: dict):
    """将 USVEnv 精确恢复到指定快照，用于多分支前向推演。"""
    r = env.robot
    r.x, r.y, r.theta = snap["x"], snap["y"], snap["theta"]
    r.velocity_r = snap["velocity_r"].copy()
    r.velocity = snap["velocity"].copy()
    r.left_thrust, r.right_thrust = snap["left_thrust"], snap["right_thrust"]
    env.visited = snap["visited"].copy()
    env.visit_order = list(snap["visit_order"])
    env.step_count = snap["step_count"]
    env.path_length = snap["path_length"]
    env.elapsed_time = snap["elapsed_time"]
    env.energy_proxy = snap["energy_proxy"]
    env.path_smoothness = snap["path_smoothness"]
    env._last_path_direction = snap["last_dir"]
    env._terminated = snap["terminated"]
    env._truncated = snap["truncated"]
    env._reason = snap["reason"]
    env.collision = snap["collision"]
    env.step_collision = snap["step_collision"]
    env.out_of_bounds = snap["out_of_bounds"]
    env.collision_steps = snap["collision_steps"]
    env._collision_substeps = snap["collision_substeps"]
    env.wall_collisions = snap["wall_collisions"]
    env.damage = snap["damage"]
    env.step_damage = snap["step_damage"]
    env.paralyzed = snap["paralyzed"]
    env.damage_events = copy.deepcopy(snap["damage_events"])
    env._last_damage_time = dict(snap["last_damage_time"])
    env._target_index = snap["target_index"]
    env._sensor_rng.bit_generator.state = copy.deepcopy(snap["sensor_rng_state"])
    env.trajectory = [snap["traj_last"].copy()]
    env.velocity_r_trajectory = [snap["vel_r_last"].copy()]
    env.flow_history = [row.copy() for row in snap["flow_history"]]
    env.flow_history_times = list(snap["flow_history_times"])


class _HoldTargetSelector:
    """单段前向推演用：始终锁定指定目标，到达后返回任意合法未访问点以供外层检测切换。"""

    def __init__(self, target_idx: int):
        self.target_idx = int(target_idx)
        self.switched = False

    def reset(self):
        self.switched = False

    def __call__(self, context: dict) -> int:
        visited = np.asarray(context["visited"])
        if self.target_idx >= 0 and visited[self.target_idx] == 0:
            return self.target_idx
        self.switched = True
        rem = np.flatnonzero(visited == 0)
        return int(rem[0]) if len(rem) else -1


def _rollout_one_leg(
    env,
    agent,
    encoder,
    snap: dict,
    target_idx: int,
    max_leg_steps: int,
    prev_s_hinge: float,
) -> tuple[dict, bool, float]:
    """从快照出发，用冻结控制器在真实仿真器中推演至到达 target_idx 或截断。"""
    _restore_env(env, snap)
    holder = _HoldTargetSelector(target_idx)
    env.target_selector = holder
    env._target_index = int(target_idx)
    obs = env._get_observation()
    boat_r = float(env.robot.r)
    t_start_leg = float(env.elapsed_time)
    obs_list = [{"x": o.x, "y": o.y, "radius": o.radius} for o in env.obstacles]

    steps = 0
    terminated = env._terminated
    truncated = env._truncated
    while not (terminated or truncated) and steps < max_leg_steps:
        action = np.asarray(agent.act(encoder(obs), deterministic=True), dtype=np.float32)
        obs, _, terminated, truncated, _ = env.step(action)
        steps += 1
        if target_idx >= 0 and env.visited[target_idx] == 1:
            break
        if target_idx < 0 and terminated:
            break

    reached = bool(env.visited[target_idx] == 1) if target_idx >= 0 else bool(env._reason == "success")
    traj = np.asarray(env.trajectory, dtype=np.float64)
    leg_sh, _, _ = compute_leg_safety_from_runtime(
        traj[:, :2],
        getattr(env, "_domain_runtime", None),
        obs_list,
        boat_r,
        t_start=t_start_leg,
        dt=env.robot.dt,
        d0=SAFETY_MARGIN_D0,
    )
    coll_sub_delta = int(getattr(env, "_collision_substeps", 0)) - int(snap.get("collision_substeps", 0))
    if coll_sub_delta > 0:
        leg_sh = max(float(leg_sh), float(coll_sub_delta) * float(env.robot.dt))
    new_snap = _snapshot_env(env)
    return new_snap, reached, prev_s_hinge + float(leg_sh)


def _remaining_lower_bound(snap: dict, waypoints: np.ndarray, goal: np.ndarray) -> float:
    """估计剩余未访问点到终点的最小欧氏距离下界（用于同层束排序的启发式引导）。"""
    rem = np.flatnonzero(snap["visited"] == 0)
    pos = np.array([snap["x"], snap["y"]], dtype=np.float64)
    if not len(rem):
        return float(np.linalg.norm(goal - pos))
    # 最近邻贪心欧氏下界（极快且无额外仿真开销）
    pts = waypoints[rem]
    unvis = list(range(len(rem)))
    cur = pos
    total = 0.0
    while unvis:
        dists = [float(np.linalg.norm(pts[i] - cur)) for i in unvis]
        best_pos = int(np.argmin(dists))
        total += dists[best_pos]
        cur = pts[unvis.pop(best_pos)]
    total += float(np.linalg.norm(goal - cur))
    return total


def _oracle_beam_search_case(
    env,
    agent,
    encoder,
    seed: int,
    *,
    beam_width: int,
    omega: np.ndarray,
    score_scales: np.ndarray,
    max_leg_steps: int,
) -> tuple[list[int], float]:
    """在真实仿真器上对单个场景执行宽度为 beam_width 的全巡回束搜索。"""
    t0 = perf_counter()
    env.target_selector = None
    env.reset(seed=int(seed))
    root_snap = _snapshot_env(env)
    waypoints = env.waypoints.copy()
    goal = env.goal.copy()
    n_wp = int(env.num_waypoints)

    # beam 节点：(snap, plan_seq, s_hinge, completed_all_wp, failed)
    beams = [(root_snap, [], 0.0, n_wp == 0, False)]
    finished_tours: list[tuple[tuple, list[int]]] = []

    def _node_score(snap: dict, s_hinge: float) -> float:
        # 使用与阶段 A 一致的 3 维线性归一化代价 + 剩余距离下界
        c3 = np.array(
            [
                snap["energy_proxy"] / score_scales[2],
                snap["path_smoothness"] / score_scales[3],
                s_hinge / score_scales[4],
            ],
            dtype=np.float64,
        )
        rem_lb = _remaining_lower_bound(snap, waypoints, goal) / score_scales[0]
        return float(c3 @ omega + omega[0] * rem_lb)

    for _depth in range(n_wp + 1):
        if not beams:
            break
        next_candidates = []
        for snap, seq, s_hinge, all_wp_done, failed in beams:
            if failed:
                continue
            rem = [int(i) for i in np.flatnonzero(snap["visited"] == 0)]
            if not rem:
                # 全部途径点已访问，推演返航段至基地
                end_snap, reached, end_sh = _rollout_one_leg(
                    env, agent, encoder, snap, -1, max_leg_steps, s_hinge
                )
                success = bool(end_snap["reason"] == "success")
                c3 = np.array(
                    [
                        end_snap["energy_proxy"] / score_scales[2],
                        end_snap["path_smoothness"] / score_scales[3],
                        end_sh / score_scales[4],
                    ],
                    dtype=np.float64,
                )
                key = (int(not success), int(end_snap["collision"]), float(c3 @ omega))
                finished_tours.append((key, seq + [-1]))
                continue

            for target_idx in rem:
                nxt_snap, reached, nxt_sh = _rollout_one_leg(
                    env, agent, encoder, snap, target_idx, max_leg_steps, s_hinge
                )
                if not reached:
                    continue
                done_wp = bool(np.all(nxt_snap["visited"] == 1))
                rank_key = (
                    int(nxt_snap["collision"]),
                    _node_score(nxt_snap, nxt_sh),
                    int(nxt_snap["step_count"]),
                )
                next_candidates.append((rank_key, nxt_snap, seq + [target_idx], nxt_sh, done_wp, False))

        # 若某节点已提前顺带访问完所有途径点，直接送入下一轮完成返航；其余保留前 beam_width 个
        next_candidates.sort(key=lambda item: item[0])
        beams = []
        seen_masks = {}
        for item in next_candidates:
            _, nsnap, nseq, nsh, dwp, fl = item
            sig = (tuple(nsnap["visited"].tolist()), nseq[-1])
            # 同已访问集合与同末点去重，保留更优者以增强束多样性
            if sig in seen_masks:
                continue
            seen_masks[sig] = True
            beams.append((nsnap, nseq, nsh, dwp, fl))
            if len(beams) >= beam_width:
                break

    elapsed = perf_counter() - t0
    if finished_tours:
        finished_tours.sort(key=lambda item: item[0])
        return finished_tours[0][1], elapsed
    if beams:
        return beams[0][1], elapsed
    return [], elapsed


class FixedPlanSelector:
    """按 Oracle 搜出的既定顺序依次选择未访问点；仅记录规划耗时与决策计数。"""

    def __init__(self, plan: list[int], planning_seconds: float, strategy: str):
        self.plan = list(plan)
        self.initial_planning_seconds = float(planning_seconds)
        self.strategy = strategy
        self.config = {"strategy": strategy}
        self.reset()

    def reset(self):
        self.trace = []
        self._counts = {
            "decision_count": 0,
            "planning_seconds": self.initial_planning_seconds,
            "infeasible_candidates": 0,
            "fallback_count": 0,
        }

    def finish(self, context: dict):
        pass

    def summary(self) -> dict:
        return {"strategy": self.strategy, **self._counts}

    def __call__(self, context: dict) -> int:
        visited = np.asarray(context["visited"])
        rem = [int(i) for i in np.flatnonzero(visited == 0)]
        chosen = -1
        if rem:
            for idx in self.plan:
                if idx >= 0 and visited[idx] == 0:
                    chosen = int(idx)
                    break
            else:
                pts = np.asarray(context["waypoints"], dtype=np.float64)[rem]
                pos = np.asarray(context["position"], dtype=np.float64)
                chosen = int(rem[int(np.argmin(np.linalg.norm(pts - pos, axis=1)))])
                self._counts["fallback_count"] += 1
        self._counts["decision_count"] += 1
        self.trace.append({"chosen_index": chosen, "step_count": int(context["step_count"])})
        return chosen


def _oracle_case_worker(job: dict) -> tuple[int, dict]:
    torch.set_num_threads(1)
    agent, encoder, _ = load_checkpoint(job["pretrained"], device="cpu")
    task_cfg = {"task": job["task"], "env": job["env"]}
    case = job["case"]
    env = build_env(task_cfg, job["task"], scene=case["scene"])
    try:
        plan, plan_sec = _oracle_beam_search_case(
            env,
            agent,
            encoder,
            int(case["seed"]),
            beam_width=int(job["beam_width"]),
            omega=np.asarray(job["omega"], dtype=np.float64),
            score_scales=np.asarray(job["score_scales"], dtype=np.float64),
            max_leg_steps=int(job["max_leg_steps"]),
        )
    finally:
        env.close()

    # 在全新标准环境中按 evaluator._run_episode 口径完整重放并保存轨迹
    replay_env = build_env(task_cfg, job["task"], scene=case["scene"])
    replay_env.target_selector = FixedPlanSelector(plan, plan_sec, f"oracle_sim_beam{job['beam_width']}")
    try:
        rec = _run_episode(
            agent,
            replay_env,
            encoder,
            int(case["seed"]),
            int(job["episode_idx"]),
            Path(job["output_dir"]),
            True,
            case["case_id"],
        )
    finally:
        replay_env.close()

    boat_r = float(np.hypot(5.0, 2.5) / 2.0)
    traj = np.load(Path(job["output_dir"]) / rec["trajectory_file"])["trajectory"]
    sh, mc, _ = compute_trajectory_safety(traj[:, :2], rec["scene"], boat_r, dt=0.05, d0=SAFETY_MARGIN_D0)
    rec["safety_hinge10"] = float(sh)
    rec["min_clear"] = float(mc)
    rec["oracle_plan"] = plan
    rec["oracle_search_seconds"] = float(plan_sec)
    return int(job["episode_idx"]), rec


def _load_completed_oracle_episode(out_dir: Path, episode_idx: int, seed: int) -> dict | None:
    """复用已完整落盘的单回合 Oracle 结果，避免中断后重算。"""
    ep_dir = out_dir / f"episode_{int(episode_idx):03d}_seed_{int(seed)}"
    rj = ep_dir / "record.json"
    tz = ep_dir / "trajectory.npz"
    if not (rj.is_file() and tz.is_file()):
        return None
    try:
        rec = json.loads(rj.read_text(encoding="utf-8"))
        boat_r = float(np.hypot(5.0, 2.5) / 2.0)
        traj = np.load(tz)["trajectory"]
        sh, mc, _ = compute_trajectory_safety(traj[:, :2], rec["scene"], boat_r, dt=0.05, d0=SAFETY_MARGIN_D0)
        rec["safety_hinge10"] = float(sh)
        rec["min_clear"] = float(mc)
        if "oracle_search_seconds" not in rec:
            rec["oracle_search_seconds"] = float(
                rec.get("decision", {}).get("summary", {}).get("planning_seconds", 0.0)
            )
        return rec
    except Exception:
        return None


def run_oracle_suite(
    *,
    pretrained: str | Path,
    suite_path: str | Path,
    output_dir: str | Path,
    beam_width: int = 4,
    omega: list[float] | None = None,
    score_scales: list[float] | None = None,
    max_leg_steps: int = 550,
    workers: int = 4,
    max_cases: int | None = None,
    resume: bool = False,
) -> dict:
    """在完整测试套件上并行运行真实仿真器 Beam-Search Oracle 上界（支持断点续跑）。"""
    pretrained_abs = str(project_path(pretrained).resolve())
    suite = json.loads(project_path(suite_path).read_text(encoding="utf-8"))
    if max_cases is not None:
        suite["cases"] = suite["cases"][: int(max_cases)]
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    om = resolve_omega(omega if omega is not None else DEFAULT_OMEGA).tolist()
    scales = list(score_scales or FROZEN_TRAIN_MEANS)

    ordered: list[dict | None] = [None] * len(suite["cases"])
    jobs = []
    for idx, case in enumerate(suite["cases"]):
        if resume:
            cached = _load_completed_oracle_episode(out_dir, idx, int(case["seed"]))
            if cached is not None:
                ordered[idx] = cached
                continue
        jobs.append(
            {
                "episode_idx": idx,
                "pretrained": pretrained_abs,
                "task": suite["task"],
                "env": suite["env"],
                "case": case,
                "beam_width": int(beam_width),
                "omega": om,
                "score_scales": scales,
                "max_leg_steps": int(max_leg_steps),
                "output_dir": str(out_dir),
            }
        )

    n_workers = max(1, int(workers))
    if jobs:
        if n_workers == 1:
            for job in jobs:
                i, rec = _oracle_case_worker(job)
                ordered[i] = rec
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=min(n_workers, len(jobs)), mp_context=ctx) as pool:
                for i, rec in pool.map(_oracle_case_worker, jobs):
                    ordered[i] = rec

    records = [r for r in ordered if r is not None]
    write_json(out_dir / "evaluation_scenes.json", suite)
    summary, _ = _finish_evaluation(records, out_dir)
    succ = [r for r in records if r["success"]]
    summary["success_safety_hinge10_mean"] = (
        float(np.mean([r["safety_hinge10"] for r in succ])) if succ else None
    )
    summary["success_min_clear_mean"] = (
        float(np.mean([r["min_clear"] for r in succ])) if succ else None
    )
    summary["oracle_search_seconds_mean"] = float(np.mean([r["oracle_search_seconds"] for r in records]))
    write_json(out_dir / "summary.json", json_value(summary))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="真实仿真器 Beam-Search Oracle 上界评估")
    parser.add_argument("--pretrained", required=True, type=Path)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--omega", type=float, nargs=3, default=list(DEFAULT_OMEGA))
    parser.add_argument("--max-leg-steps", type=int, default=550)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="复用已完成的单回合 Oracle 产物")
    args = parser.parse_args(argv)

    summary = run_oracle_suite(
        pretrained=args.pretrained,
        suite_path=args.suite,
        output_dir=args.output_dir,
        beam_width=args.beam_width,
        omega=args.omega,
        max_leg_steps=args.max_leg_steps,
        workers=args.workers,
        max_cases=args.max_cases,
        resume=args.resume,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
