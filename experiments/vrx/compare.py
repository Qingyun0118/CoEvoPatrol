"""固定八航点任务，按 TD3 训练种子配对比较基础海况或带监测站的动态海况。"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean

from Env.domain_evolution import make_dynamic_ood_spec
from .comm import resolve_communication_override
from .run import DEFAULT_SCENE, DYNAMIC_SCENE, OFFSHORE, archived_pair, run
from .sea import Sea
from runtime import write_json


def scenarios(sea):
    return {
        "combined": sea,
        "calm": Sea(),
        "wind": replace(sea, current_mps=(0., 0.), wave_gain=0.),
        "wave": replace(sea, current_mps=(0., 0.), wind_mps=0., gust_mps=0.),
        "current": Sea(current_mps=sea.current_mps),
    }


def dynamic_scenes():
    """相同风浪、站体和初始障碍布局。静态对照保留基础均匀海流。"""
    scene = json.loads(DYNAMIC_SCENE.read_text(encoding="utf-8"))
    cases = {"fixed": dict(scene, domain_evolution=None, vortices=[]), "continuous": scene}
    # 只改变海况演化模式，保留各涡旋初值、漂移向量、障碍掩码和随流系数。
    fixed = {k: v for k, v in scene["domain_evolution"].items() if k != "pattern"}
    for name in ("abrupt_reversal", "gust_oscillation"):
        cases[name] = dict(scene, domain_evolution={**make_dynamic_ood_spec(name), **fixed})
    return cases


def summarize(results, waypoint_count=None):
    """成功且两类接触判据均为零才计无碰撞成功。航程和航时包含全部回合。"""
    summary = {
        "episodes": len(results),
        "successes": sum(r["success"] for r in results),
        "collision_free_successes": sum(
            r["success"] and not r["collision_steps"] and not r["gazebo_contact_windows"]
            for r in results),
        "gazebo_contact_windows": sum(r["gazebo_contact_windows"] for r in results),
        "collision_steps": sum(r["collision_steps"] for r in results),
        "path_mean_m": mean(r["path_length"] for r in results),
        "time_mean_s": mean(r["elapsed_time"] for r in results),
        "time_min_s": min(r["elapsed_time"] for r in results),
        "time_max_s": max(r["elapsed_time"] for r in results),
        "energy_proxy_mean_Ns": mean(r["energy_proxy"] for r in results),
        "min_clearance_m": min(r["min_obstacle_clearance"] for r in results),
        "heave_std_mean_m": mean(r["heave_std_m"] for r in results),
        "peak_roll_deg": max(r["peak_abs_roll_deg"] for r in results),
        "peak_pitch_deg": max(r["peak_abs_pitch_deg"] for r in results),
    }
    if waypoint_count is not None:
        summary["all_waypoints_visited"] = sum(len(r["visit_order"]) == waypoint_count for r in results)
        summary["time_limits"] = sum(r["termination_reason"] == "time_limit" for r in results)
    comms = [r["communication"] for r in results if r.get("communication") is not None]
    if comms:
        done_times = [c["all_stations_completed_s"] for c in comms if c["all_stations_completed_s"] is not None]
        summary["communication"] = {
            "spec": comms[0]["spec"],
            "stations_completed_total": sum(c["stations_completed"] for c in comms),
            "stations_total": sum(c["stations_total"] for c in comms),
            "data_completion_ratio_mean": mean(c["data_completion_ratio"] for c in comms),
            "entries_total": sum(c["total_entries"] for c in comms),
            "handshakes_total": sum(c["total_handshakes"] for c in comms),
            "handshake_aborts_total": sum(c["total_handshake_aborts"] for c in comms),
            "disconnects_total": sum(c["total_disconnects"] for c in comms),
            "resumes_total": sum(c["total_resumes"] for c in comms),
            "in_range_mean_s": mean(c["total_in_range_s"] for c in comms),
            "handshake_mean_s": mean(c["total_handshake_s"] for c in comms),
            "transferred_mean_s": mean(c["total_transferred_s"] for c in comms),
            "discarded_transfer_mean_s": mean(c["total_discarded_transfer_s"] for c in comms),
            "all_stations_completed_time_mean_s": mean(done_times) if done_times else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="新的输出目录")
    parser.add_argument("--sea", type=Path)
    parser.add_argument("--dynamic", action="store_true", help="固定对照、连续变化、流向反转、阵流振荡")
    parser.add_argument("--no-stations", action="store_true", help="在动态对照中移除实体站体，保留原航点")
    parser.add_argument("--communication-radius-m", type=float, help="覆盖动态场景的通信半径（米）")
    parser.add_argument("--handshake-s", type=float, help="单次建链耗时（秒），如 0.5")
    parser.add_argument("--transfer-s", type=float, help="单站累计传输耗时（秒），如 8.0")
    parser.add_argument("--no-resume", action="store_true", help="出圈断链后清空未完成传输进度；默认断点续传")
    parser.add_argument("--max-steps", type=int, help="覆盖场景最大控制步数（每步 0.5 s，例如 900 表示 450 s）")
    args = parser.parse_args()
    has_comm_args = args.handshake_s is not None or args.transfer_s is not None or args.no_resume
    if not args.dynamic and (args.no_stations or args.communication_radius_m is not None or has_comm_args):
        parser.error("站点与通信参数仅用于 --dynamic 对照")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps 须为正整数")
    weather = args.sea or (OFFSHORE if args.dynamic else Path(__file__).with_name("breeze.json"))
    sea = Sea(**json.loads(weather.read_text(encoding="utf-8")))
    if args.dynamic:
        scenes = dynamic_scenes()
        conditions = dict.fromkeys(scenes, sea)
        for config in scenes.values():
            if args.no_stations:
                config["stations"] = False
            if args.communication_radius_m is not None:
                config["communication_radius_m"] = args.communication_radius_m
            if has_comm_args:
                try:
                    comm = resolve_communication_override(
                        config.get("communication"),
                        handshake_s=args.handshake_s, transfer_s=args.transfer_s, no_resume=args.no_resume,
                    )
                except ValueError as exc:
                    parser.error(str(exc))
                config["communication"] = comm.to_dict()
            if args.max_steps is not None:
                config["max_steps"] = args.max_steps
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
        for name, config in scenes.items():
            write_json(folder / name / "scene.json", config)
        write_json(folder / "sea.json", asdict(sea))
    else:
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
        conditions = scenarios(sea)
    seeds = [0, 1, 2]
    results = {name: [] for name in conditions}
    for seed in seeds:
        pair = archived_pair(seed)
        for name, setting in conditions.items():
            episode = folder / name / f"seed_{seed}"
            scene = episode.parent / "scene.json" if args.dynamic else DEFAULT_SCENE
            result = run(scene, episode, *pair, seed=seed, sea=setting, timeout_ms=0.,
                         max_steps=None if args.dynamic else args.max_steps)
            results[name].append(result)
    default_scene = json.loads(DEFAULT_SCENE.read_text(encoding="utf-8"))
    if not args.dynamic and args.max_steps is not None:
        default_scene["max_steps"] = args.max_steps
    summary = {name: summarize(entries, len((scenes[name] if args.dynamic else default_scene)["waypoints"]))
               for name, entries in results.items()}
    write_json(folder / "summary.json", {
        **({"scenes": scenes} if args.dynamic else {"scene": default_scene}),
        "seeds": seeds,
        "shield_timeout_ms": 0, "sea": {k: asdict(v) for k, v in conditions.items()},
        "summary": summary, "episodes_by_seed": results,
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
