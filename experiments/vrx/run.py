"""使用冻结的 CapFlow、CapRoute、TD3 和 SafeStep 在 VRX 中执行一次巡航。"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, astuple
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluator import evaluate
from experiments.coevo_benchmark.eval_coevo import ShieldedControlAgent, make_coevo_decision_config
from experiments.vrx.comm import CommunicationSpec, resolve_communication_override
from experiments.vrx.garden import BASE, BUILD, ROOT, Sample, VrxRobot, make_task, simulation
from experiments.vrx.sea import PHYSICS_DT, Sea, START_TIME
from runtime import load_checkpoint, write_json


MANIFEST = (ROOT / "Results/coevo_experiments/fair_v2/coevo_v3_phase3b_confirmation"
            / "phase3b_confirmation_manifest.json")
DEFAULT_SCENE = Path(__file__).with_name("patrol.json")
DYNAMIC_SCENE = Path(__file__).with_name("drift.json")
OFFSHORE = Path(__file__).with_name("offshore.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archived_pair(seed):
    """按主方法清单配对，迁移仓库后仍使用本地 Results 并核验 SHA-256。"""
    archive = json.loads(MANIFEST.read_text(encoding="utf-8"))
    arm = archive["arms"][f"coevo_ecs_cfm_on_s{seed}"]

    def verify(key):
        item = archive["checkpoints"][key]
        parts = Path(item["path"]).parts
        path = ROOT.joinpath(*parts[parts.index("Results"):])
        if digest(path) != item["sha256"]:
            raise ValueError(f"存档检查点校验失败：{path}")
        return path

    return verify(arm["controller_key"]), verify("cfm_step0")


def run(scene, output, td3, capflow, seed=0, *, sea=Sea(), gui=False, speed=1.0, timeout_ms=8.0,
        communication_radius_m=None, communication=None, max_steps=None, lidar=False, ros2=False):
    lidar = lidar or ros2
    if not np.isfinite(timeout_ms) or timeout_ms < 0:
        raise ValueError("SafeStep 墙钟预算须非负，0 表示关闭截止时间")
    config = json.loads(scene.read_text(encoding="utf-8"))
    if communication_radius_m is not None:
        config["communication_radius_m"] = communication_radius_m
    if communication is not None:
        config["communication"] = CommunicationSpec.from_config(communication).to_dict()
    if max_steps is not None:
        config["max_steps"] = int(max_steps)
    env = make_task(**config, sea=sea)
    actor, encoder, _ = load_checkpoint(td3, "cpu")
    if getattr(encoder, "profile", None) != "local_goal" or encoder.state_dim != 45:
        raise ValueError("需要 45 维 local_goal TD3 检查点")
    # 与 Phase 3B 相同，三组 TD3 共享同一条 CapFlow 采样随机流。
    decision = make_coevo_decision_config(
        "coevo_cfm", capflow, device="cpu", seed=0, enable_online_calibration=False,
    )
    shield = dict(horizon_steps=4, escape_hold_steps=1, timeout_ms=timeout_ms)
    controller = ShieldedControlAgent(actor, actor, encoder, **shield)
    controller.shield.visit_radius = env.visit_radius
    output.mkdir(parents=True, exist_ok=False)
    print(f"VRX 输出目录 {output}", flush=True)
    robot = None
    try:
        with ExitStack() as stack:
            garden = stack.enter_context(simulation(env, output, gui=gui, speed=speed, lidar=lidar))
            tracker = link = None
            if lidar:
                from .lidar import Tracker
                tracker = Tracker([*env._fixed_waypoints, env.goal] if env.station_ids else ())
            if ros2:
                from .ros2 import connect
                link = stack.enter_context(connect(garden, tracker, env.max_steps * env.robot.N))
            robot = VrxRobot(garden, env.map_size, tracker=tracker, link=link)
            env.robot = robot
            write_json(output / "manifest.json", {
                "backend": "VRX 2.3.2 / Gazebo Garden", "seed": seed, "decision": decision,
                "td3": str(td3), "td3_sha256": digest(td3), "capflow_sha256": digest(capflow),
                "urdf_sha256": digest(output / "wamv.urdf"), "sdf_sha256": digest(output / "world.sdf"),
                "water_sha256": digest(output / "coast_waves/model.sdf"),
                "water_mesh_sha256": digest(output / "coast_waves/sea.obj"),
                "server_sha256": digest(BUILD / "vrx_server"),
                "plugins_sha256": {f.name: digest(f) for f in sorted(BUILD.glob("lib*.so"))},
                "sea": asdict(sea), "settle_s": START_TIME, "gui": gui,
                "scene": config, "encoder": encoder.to_dict(),
                "drifter_ids": env.drifter_ids,
                "stations": [asdict(env._fixed_obstacles[i]) for i in env.station_ids],
                "flow_mode": "local_enu" if robot.ocean else "uniform_enu",
                "observation": "gpu_lidar" if lidar else "ground_truth",
                "control": "ros2_async" if ros2 else "synchronous",
                "ros2_namespace": link.namespace if link else None,
                "async_speed": speed if ros2 else None,
                "current": sea.current_mps, "damage_enabled": False,
                "collision_metric": "circumscribed_circle", "physics_dt": PHYSICS_DT,
                "visit_radius_m": env.visit_radius, "gui_speed": speed if gui else None,
                "communication": (env.communication_spec.to_dict()
                                  if env.communication_spec is not None and env.communication_spec.enabled
                                  else None),
                "max_steps": env.max_steps, "time_limit_s": env.max_steps * robot.dt * robot.N,
                "sample_dt": robot.dt, "control_dt": robot.dt * robot.N,
                "shield": shield,
            })
            _, records = evaluate(
                controller, env, encoder, [seed], decision_config=decision,
                output_dir=output, save_trajectories=True,
            )
    except Exception as exc:
        write_json(output / "error.json", {"error": str(exc), "type": type(exc).__name__})
        raise
    finally:
        env.close()
        # 无论是否完成都保留实测遥测，第一行为静浮后初值，推力每个控制步一行。
        if robot is not None and robot.samples:
            data = np.array([astuple(sample) for sample in robot.samples])
            ocean = robot.ocean.arrays() if robot.ocean else {}
            if robot.tracker is not None:
                robot.tracker.save(output / "lidar.npz")
            if robot.link:
                ocean = {key: value[:len(data)] if key != "drifter_ids" else value
                         for key, value in ocean.items()}
                ocean["applied_left_right_N_stamp_s"] = np.asarray(robot.applied).reshape(-1, 3)
            np.savez_compressed(output / "gazebo.npz", **dict(zip(Sample.__annotations__, data.T)),
                                thrust_left_right_N=np.asarray(robot.thrusts).reshape(-1, 2), **ocean)
    record = records[0]
    result = {key: record[key] for key in (
        "success", "termination_reason", "visit_order", "path_length", "elapsed_time",
        "energy_proxy", "min_obstacle_clearance", "collision_steps", "step_count",
    )}
    result["gazebo_contact_windows"] = sum(int(s.contact) for s in robot.samples[1:])
    result["final_distance_m"] = float(np.linalg.norm(robot.position - env.goal))
    result["shield_timeout_fallbacks"] = record["online_control"]["shield_timeout_fallbacks"]
    result["heave_std_m"] = float(np.std(data[:, 3]))
    result["peak_abs_roll_deg"] = float(np.degrees(np.max(np.abs(data[:, 4]))))
    result["peak_abs_pitch_deg"] = float(np.degrees(np.max(np.abs(data[:, 5]))))
    result["time_limit_s"] = float(env.max_steps * robot.dt * robot.N)
    if env.communication:
        result["communication_radius_m"] = env.visit_radius
        if env.communication_tracker is not None:
            comm = env.communication_tracker.summary()
            by_index = {row["index"]: row for row in comm["stations"]}
            result["station_visits"] = [
                {
                    "index": int(i),
                    "time_s": by_index[int(i)]["first_entry_s"],
                    "range_m": by_index[int(i)]["first_entry_range_m"],
                    "completed_s": by_index[int(i)]["completed_s"],
                    "completed_range_m": by_index[int(i)]["completed_range_m"],
                    "entries": by_index[int(i)]["entries"],
                    "disconnects": by_index[int(i)]["disconnects"],
                    "resumes": by_index[int(i)]["resumes"],
                    "in_range_s": by_index[int(i)]["in_range_s"],
                    "transferred_s": by_index[int(i)]["transferred_s"],
                }
                for i in env.visit_order
            ]
            result["communication"] = comm
        else:
            result["station_visits"] = []
            for i in env.visit_order:
                distances = np.linalg.norm(data[1:, 1:3] - env.waypoints[i], axis=1)
                j = int(np.flatnonzero(distances <= env.visit_radius)[0])
                result["station_visits"].append(dict(index=int(i), time_s=float(data[j+1, 0] - START_TIME),
                                                    range_m=float(distances[j])))
        if env.station_ids:
            centers = np.vstack([env.waypoints, env.goal])
            ranges = np.linalg.norm(data[:, None, 1:3] - centers, axis=2)
            result["min_station_clearance_m"] = float(
                ranges.min() - robot.r - env.obstacles[env.station_ids[0]].radius)
    if robot.ocean:
        speed = np.linalg.norm(ocean["current_enu_mps"], axis=1)
        result["local_speed_range_mps"] = [float(speed.min()), float(speed.max())]
    if env.drifter_ids:
        positions = ocean["gazebo_drifter_xy_m"]
        result["max_drift_sync_error_m"] = float(np.linalg.norm(
            positions - ocean["drifter_xy_m"], axis=2).max())
        result["drift_distances_m"] = np.linalg.norm(np.diff(positions, axis=0), axis=2).sum(axis=0).tolist()
        radii = np.array([env.obstacles[i].radius for i in env.drifter_ids])
        result["min_drifter_clearance_m"] = float(np.min(
            np.linalg.norm(positions - data[:, None, 1:3], axis=2) - radii - robot.r))
    if robot.tracker is not None:
        result["lidar_frames"] = len(robot.tracker.frames)
        result["lidar_detections"] = len(robot.tracker.rows)
    if robot.link:
        result.update(robot.link.summary(robot.applied))
    write_json(output / "vrx_result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scenes = parser.add_mutually_exclusive_group()
    scenes.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    scenes.add_argument("--dynamic", action="store_true", help="漂移障碍、监测站、时变流和风浪联合场景")
    parser.add_argument("--output", type=Path, default=BASE / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0, help="主方法训练种子及评估种子")
    parser.add_argument("--td3", type=Path, help="自定义 TD3，需与 --capflow 成对指定")
    parser.add_argument("--capflow", type=Path)
    parser.add_argument("--sea", type=Path, help="独立风浪和基础海流 JSON，覆盖预设")
    parser.add_argument("--communication-radius-m", type=float, help="监测站与返航基站的通信半径（米）")
    parser.add_argument("--handshake-s", type=float, help="单次建链耗时（秒），如 0.5")
    parser.add_argument("--transfer-s", type=float, help="单站累计传输耗时（秒），如 8.0")
    parser.add_argument("--no-resume", action="store_true", help="出圈断链后清空未完成传输进度；默认断点续传")
    parser.add_argument("--max-steps", type=int, help="覆盖场景最大控制步数（每步 0.5 s，例如 900 表示 450 s）")
    parser.add_argument("--lidar", action="store_true", help="用 Garden 三维激光雷达跟踪障碍物")
    parser.add_argument("--ros2", action="store_true", help="启用雷达与 ROS 2 异步闭环")
    parser.add_argument("--gui", action="store_true", help="在 Gazebo Garden 窗口观察本次巡航")
    parser.add_argument("--speed", type=float, default=1, help="窗口或 ROS 2 异步运行的目标仿真倍速")
    parser.add_argument("--shield-timeout-ms", type=float, default=8, help="设为 0 时关闭 SafeStep 墙钟截止")
    args = parser.parse_args()
    if (args.td3 is None) != (args.capflow is None):
        parser.error("--td3 与 --capflow 需成对指定")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps 须为正整数")
    scene_path = DYNAMIC_SCENE if args.dynamic else args.scene
    scene_cfg = json.loads(scene_path.read_text(encoding="utf-8"))
    try:
        comm = resolve_communication_override(
            scene_cfg.get("communication"),
            handshake_s=args.handshake_s, transfer_s=args.transfer_s, no_resume=args.no_resume,
        )
    except ValueError as exc:
        parser.error(str(exc))
    pair = archived_pair(args.seed) if args.td3 is None else (args.td3.resolve(), args.capflow.resolve())
    weather = args.sea or (OFFSHORE if args.dynamic else None)
    sea = Sea(**json.loads(weather.read_text(encoding="utf-8"))) if weather else Sea()
    run(scene_path, args.output.resolve(), *pair, seed=args.seed, sea=sea,
        gui=args.gui, speed=args.speed, timeout_ms=args.shield_timeout_ms,
        communication_radius_m=args.communication_radius_m,
        communication=comm if (args.handshake_s is not None or args.transfer_s is not None or args.no_resume) else None,
        max_steps=args.max_steps, lidar=args.lidar, ros2=args.ros2)


if __name__ == "__main__":
    main()
