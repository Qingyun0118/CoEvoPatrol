"""使用真实检查点重放同一个八点巡航场景，供英文补充视频使用。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from Decision.coevo.features import decode_local_trajectory_to_world
from Decision.coevo.safety_shield import _decode_obs_world_state
from Visualization.render_coevo_pipeline_html import (
    _InstrumentedCFMSelector,
    _render_rollout_event,
)
from experiments.coevo_benchmark.eval_coevo import (
    ShieldedControlAgent,
    make_coevo_decision_config,
)
from runtime import build_env, load_checkpoint, project_path


SUITE = Path("Results/shared_scenes/dynamic_v2/full/core/random_dynamic_8.json")
RUNS = Path("Results/coevo_experiments/fair_v2")


def _verified(path, expected):
    """以存档中的哈希校验场景和检查点。"""
    if hashlib.sha256(project_path(path).read_bytes()).hexdigest() != expected:
        raise ValueError(f"存档校验失败：{path}")
    return path


def _pair(name):
    """从已有评估清单读取同一轮的策略和能力模型，允许迁移仓库路径。"""
    manifest = json.loads(project_path(RUNS / "evals" / name / "eval_manifest.json").read_text())
    _verified(SUITE, manifest["suite_sha256"]["random_dynamic_8"])

    def model(key, digest):
        parts = Path(manifest[key]).parts
        return _verified(Path(*parts[parts.index("Results") :]), manifest[digest])

    return model("td3_ckpt", "td3_sha256"), model("cap_model_path", "cap_model_sha256")


class _Selector(_InstrumentedCFMSelector):
    """记录生产规划器的有向代价矩阵，无额外能力采样。"""

    def __call__(self, context):
        target = super().__call__(context)
        if target < 0:  # 返航时不再生成选点记录。
            return target
        record = self.decision_snapshots[-1]
        record.pop("planning_ms")
        cache = self._last_matrix_cache
        if cache is not None:
            matrix = cache["mat_risk"]
            record["matrix"] = matrix.tolist()
            record["remaining"] = cache["remaining"].tolist()
            if record["dec_idx"] == 0:
                for item in record["candidates"]:
                    index = record["remaining"].index(item["wp"])
                    start, end, _ = cache["imm_pairs"][index]
                    item["samples"] = (
                        decode_local_trajectory_to_world(
                            cache["imm_pred"]["traj_samples"][index],
                            start,
                            end,
                        )
                        .round(4)
                        .tolist()
                    )
            # 核对候选列表中的整条巡回代价，包括当前首段和返航段。
            route = [
                0,
                *(record["remaining"].index(w) + 1 for w in record["planned_tour"]),
                len(matrix) - 1,
            ]
            cost = sum(matrix[i, j] for i, j in zip(route, route[1:]))
            costs = {item["wp"]: item["tour_cost"] for item in record["candidates"]}
            if costs[target] != min(costs.values()) or abs(cost - costs[target]) > 0.00501:
                raise ValueError("规划器选择的巡回与展示的候选代价不符")
        return target


def _frame(env):
    """世界系位置（m）、艏向（rad）、仿真时间（s）及推力时间积分（N·s）。"""
    dom = env._current_domain_state()
    return {
        "s": int(env.step_count),
        "t": round(float(env.elapsed_time), 6),
        "x": float(env.robot.x),
        "y": float(env.robot.y),
        "th": float(env.robot.theta),
        "pl": float(env.path_length),
        "ec": float(env.energy_proxy),
        "dmg": float(env.damage),
        "tgt": int(env._target_index),
        "vmask": sum(int(flag) << i for i, flag in enumerate(env.visited)),
        "opos": [[float(o.x), float(o.y)] for o in env._active_obstacles()],
        "bg": np.asarray(dom["background_current"]).tolist(),
        "vtx": [[x, y, (-v if cw else v) * r, r] for x, y, r, v, cw in dom["vortices"]],
    }


def _event(controller, actor, obs, state, action, frame):
    """只在实际修正后复算预测轨迹，以执行动作匹配选中项。"""
    st = _decode_obs_world_state(obs)
    nominal = np.asarray(actor.act(state, deterministic=True), dtype=np.float32).reshape(2)
    fan = _render_rollout_event(
        controller.shield,
        actor.actor,
        st,
        nominal,
        np.asarray(action),
        frame["dmg"],
        intervened=True,
        timed_out=False,
        deadline_missed=False,
    )
    fan["sobs"] = np.column_stack(
        [st[key] for key in ("obs_x", "obs_y", "obs_rad", "obs_vx", "obs_vy")]
    ).tolist()
    return fan


def _run(env, seed, td3, capflow):
    """独立初始化规划器和随机流，关闭推演墙钟截止以稳定离线重现。"""
    actor, encoder, _ = load_checkpoint(td3, "cpu")
    torch.set_num_threads(1)
    selector = _Selector(
        make_coevo_decision_config(
            "coevo_cfm",
            capflow,
            device="cpu",
            seed=0,
            enable_online_calibration=False,
        )
    )
    controller = ShieldedControlAgent(
        actor,
        actor,
        encoder,
        horizon_steps=4,
        escape_hold_steps=1,
        timeout_ms=0.0,
    )
    env.target_selector = selector
    controller.prepare_episode()
    obs, _ = env.reset(seed=seed)
    controller.on_episode_start(obs)
    frames = [_frame(env)]
    fans = {}
    while True:
        state = encoder(obs)
        prior = controller.shield._interventions
        action = controller.act(state, deterministic=True, obs=obs)
        if controller.shield._interventions > prior:
            fans[str(frames[-1]["s"])] = _event(controller, actor, obs, state, action, frames[-1])
        obs_new, _, terminated, truncated, info = env.step(action)
        controller.on_step_end(obs, action, obs_new, info)
        obs = obs_new
        frames.append(_frame(env))
        if terminated or truncated:
            break
    summary = {
        key: info[key]
        for key in (
            "success",
            "termination_reason",
            "elapsed_time",
            "path_length",
            "energy_proxy",
            "damage",
            "visit_order",
            "collision_steps",
            "wall_collisions",
            "path_smoothness",
        )
    }
    summary.update(min_clearance=info["min_obstacle_clearance"], interventions=len(fans))
    # 包含途中经过非当前目标的情况，以物理子步记录首次进入到达圈的准确时刻。
    coords = np.asarray(env.trajectory)[:, :2]
    visits = {}
    for wp in info["visit_order"]:
        inside = np.linalg.norm(coords - env.waypoints[wp], axis=1) <= env.visit_radius
        visits[str(wp)] = round(float(np.flatnonzero(inside)[0] * env.robot.dt), 6)
    print(seed, summary, flush=True)
    return {
        "td3": str(td3),
        "capflow": str(capflow),
        "steps": frames,
        "summary": summary,
        "rh_fans": fans,
        "intervention_steps": list(map(int, fans)),
        "decisions": selector.decision_snapshots,
        "visit_times": visits,
    }


def replay(seed):
    """三组重放只改变策略或能力模型；核验公共时刻的外生环境。"""
    td0, cf0 = _pair("CoEvoB_r0_cl")
    td1, cf1 = _pair("CoEvoB_ft_uniform_r1_cl")
    suite = json.loads(project_path(SUITE).read_text())
    scene = next(c["scene"] for c in suite["cases"] if c["seed"] == seed)
    env = build_env(suite, suite["task"], scene=scene)
    try:
        runs = [_run(env, seed, td, cf) for td, cf in ((td0, cf0), (td1, cf0), (td1, cf1))]
        if runs[0]["decisions"][0] != runs[1]["decisions"][0]:
            raise ValueError("两个初始规划不一致")
        longest = max(runs, key=lambda r: len(r["steps"]))
        for run in runs:
            for a, b in zip(run["steps"], longest["steps"]):
                if a["t"] == b["t"] and any(a[k] != b[k] for k in ("opos", "bg", "vtx")):
                    raise ValueError("外生环境未对齐")
        return {
            "seed": seed,
            "map_w": float(env.map_size[0]),
            "map_h": float(env.map_size[1]),
            "start": scene["start"],
            "goal": scene["goal"],
            "waypoints": scene["waypoints"],
            "visit_r": env.visit_radius,
            "sensor_r": env.sensor_range,
            "boat_r": env.robot.r,
            "obs_meta": [
                dict(id=i, r=o.radius, x0=o.x, y0=o.y, drifting=bool(o.movable))
                for i, o in enumerate(env._active_obstacles(0.0))
            ],
            "runs": runs,
        }
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=200031)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(replay(args.seed), allow_nan=False, ensure_ascii=False), encoding="utf-8"
    )
