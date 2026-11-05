"""以冻结单航段策略的独立样本标定启发式代价，不更新策略或读取测试轨迹。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from runtime import build_env, json_value, load_checkpoint, project_path, write_json


METRICS = ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")
DEFAULT_SEEDS = tuple(range(30000, 30100))
SCALE_FLOOR = 1e-6


def resolve_calibration_seeds(*, seeds=None, episodes=100, start_seed=30000, metadata=None):
    """保留固定验证/测试种子，也检查来源检查点声明的评估种子。"""
    if seeds is None:
        if (isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0
                or isinstance(start_seed, bool) or not isinstance(start_seed, int) or start_seed < 0):
            raise ValueError("标定回合数须为正整数，起始种子须为非负整数")
        result = list(range(start_seed, start_seed + episodes))
    else:
        result = list(seeds)
        if (not result or any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
                              or seed < 0 for seed in result)):
            raise ValueError("标定种子须为非空的非负整数列表")
        result = [int(seed) for seed in result]
    if len(set(result)) != len(result):
        raise ValueError("标定种子不得重复")
    protected = set(range(10000, 10010)) | set(range(20000, 20100))
    metadata = metadata or {}
    config = metadata.get("config", {})
    for owner in (metadata, config, metadata.get("final_task", {}), config.get("final_task", {})):
        evaluation = owner.get("evaluation", {})
        for key in ("validation_seeds", "test_seeds"):
            protected.update(int(seed) for seed in evaluation.get(key, []))
    overlap = sorted(set(result) & protected)
    if overlap:
        raise ValueError(f"标定种子与验证/测试种子重叠：{overlap}")
    return result


def single_leg_config(metadata):
    """恢复来源保存的单航段分布，绝不误用完整闭环训练环境。"""
    if metadata.get("experiment") != "pi1_direct":
        raise ValueError("启发式标定来源必须是 pi1_direct 检查点")
    config = copy.deepcopy(metadata["config"])
    stages = config.get("training_stages")
    if stages:
        stage = stages[0]
        if stage.get("task") != "open":
            raise ValueError("pi1_direct 的首阶段必须为 open 单航段")
        env = copy.deepcopy(stage["env"])
    elif "single_leg" in config:
        final = config.get("final_task", metadata.get("final_task", {}))
        env = copy.deepcopy(final.get("env", config["env"]))
        env.update(copy.deepcopy(config["single_leg"]))
        env.update(num_waypoints=0, closed_loop=False, goal=None)
        if env.get("waypoints") is not None:
            env["waypoints"] = []
        if env.get("endpoint_sampling") is not None:
            env["endpoint_sampling"].setdefault("base", copy.deepcopy(env["start"]))
    elif metadata.get("task") == "open" and config["env"].get("num_waypoints") == 0:
        env = copy.deepcopy(config["env"])
    else:
        raise ValueError("来源检查点缺少可恢复的单航段训练分布")
    if env.get("num_waypoints") != 0 or env.get("closed_loop", False):
        raise ValueError("标定环境必须为零途径点 open 单航段")
    config["env"] = env
    config.pop("decision", None)
    return config


def _json_input(value, label):
    """读取显式配置，并保留文件或内联内容的来源摘要。"""
    if isinstance(value, dict):
        result = copy.deepcopy(value)
        encoded = json.dumps(json_value(result), ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        source = {"kind": "inline", "sha256": hashlib.sha256(encoded).hexdigest()}
    else:
        path = project_path(value).resolve()
        encoded = path.read_bytes()
        result = json.loads(encoded)
        source = {"kind": "file", "path": str(path),
                  "sha256": hashlib.sha256(encoded).hexdigest()}
    if not isinstance(result, dict):
        raise ValueError(f"{label}必须为JSON对象")
    return result, source


def _explicit_single_leg_config(metadata, task):
    """允许冻结微调策略在显式单航段分布上标定，不借用其闭环环境。"""
    env = task.get("env")
    if (task.get("task") != "open" or not isinstance(env, dict)
            or isinstance(env.get("num_waypoints"), bool) or env.get("num_waypoints") != 0
            or env.get("closed_loop", False)
            or (env.get("waypoints") is not None and len(env["waypoints"]) != 0)):
        raise ValueError("显式标定任务必须为零途径点、非闭环的open单航段")
    config = copy.deepcopy(metadata["config"])
    config["env"] = copy.deepcopy(env)
    config.pop("decision", None)
    return config


def _fixed_reference(value):
    reference, source = _json_input(value, "固定代价参考")
    scales = np.asarray(reference.get("scales"), dtype=np.float64)
    weights = np.asarray(reference.get("weights"), dtype=np.float64)
    if scales.shape != (4,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("固定代价参考scales必须为四个正有限数")
    if (weights.shape != (4,) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.isclose(weights.sum(), 1.)):
        raise ValueError("固定代价参考weights必须为四个非负有限数且总和为1")
    return scales.tolist(), weights.tolist(), source


def _estimate_leg(context, target, config):
    """延迟导入，避免标定入口参与运行时构建的循环依赖。"""
    from Decision.heuristic import estimate_leg

    return estimate_leg(context, target, config)


def _network_snapshot(agent):
    result = {}
    for name in ("actor", "actor_target", "critic", "critic_target"):
        network = getattr(agent, name, None)
        if network is not None:
            result[name] = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
    return result


def _exploration_snapshot(agent):
    rng = getattr(agent, "_exploration_rng", None)
    return (None if rng is None else
            json.dumps(json_value(rng.bit_generator.state), sort_keys=True, allow_nan=False))


def _metric_vector(context):
    return np.array([context["metrics"][key] for key in METRICS], dtype=np.float64)


def _positive_median(values, label):
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or not np.all(np.isfinite(values)):
        raise ValueError(f"标定缺少有限的{label}运动样本")
    result = float(np.median(values))
    if result <= 0:
        raise ValueError(f"标定的{label}必须为正数")
    return result


def calibrate_checkpoint(pretrained, output=None, *, device="cpu", seeds=None,
                         episodes=100, start_seed=30000, single_leg_task_config=None,
                         fixed_cost_reference=None):
    """采集100个默认独立航段，统计参数和分量倍率；可缩小样本用于CPU检查。"""
    started = perf_counter()
    source_path = project_path(pretrained).resolve()
    if output is not None and project_path(output).resolve() == source_path:
        raise ValueError("标定输出不得覆盖来源检查点")
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    agent, encoder, metadata = load_checkpoint(source_path, device)
    torch.set_num_threads(1)
    if getattr(encoder, "profile", None) != "local_goal" or encoder.state_dim != 45:
        raise ValueError("标定来源必须采用45维 local_goal 编码")
    if single_leg_task_config is None:
        config = single_leg_config(metadata)
        environment_source = {"kind": "checkpoint", "path": str(source_path), "sha256": source_hash}
        task = None
    else:
        task, environment_source = _json_input(single_leg_task_config, "单航段任务配置")
        config = _explicit_single_leg_config(metadata, task)
    selected_seeds = resolve_calibration_seeds(seeds=seeds, episodes=episodes,
                                               start_seed=start_seed, metadata=metadata)
    if task is not None:
        resolve_calibration_seeds(seeds=selected_seeds, metadata=task)
    fixed_scales, weights, reference_source = None, [.25] * 4, None
    if fixed_cost_reference is not None:
        fixed_scales, weights, reference_source = _fixed_reference(fixed_cost_reference)
    env = build_env(config, "open")
    encoder.validate_env(env)
    if agent.buffer is not None:
        raise ValueError("标定策略不得已有经验池")
    networks = _network_snapshot(agent)
    exploration = _exploration_snapshot(agent)
    noise_rng = getattr(agent, "_target_noise_rng", None)
    target_noise = None if noise_rng is None else noise_rng.get_state().clone()
    update_count = agent.update_count
    water_speeds, yaw_rates, thrusts = [], [], []
    samples, records = [], []
    try:
        for episode, seed in enumerate(selected_seeds):
            observation, _ = env.reset(seed=seed)
            scene = copy.deepcopy(env.get_scene())
            contexts = []
            done = False
            while not done:
                context = copy.deepcopy(env.decision_context())
                contexts.append(context)
                water_speed = float(np.linalg.norm(np.asarray(context["velocity_r"])[:2]))
                distance = float(np.linalg.norm(np.asarray(context["goal"]) - context["position"]))
                if water_speed > .2 and distance > 4.:
                    water_speeds.append(water_speed)
                    force = abs(context["left_thrust"]) + abs(context["right_thrust"])
                    if force > 0:
                        thrusts.append(force)
                yaw_rate = abs(float(np.asarray(context["velocity_r"])[2]))
                if yaw_rate > .05:
                    yaw_rates.append(yaw_rate)
                action = agent.act(encoder(observation), deterministic=True)
                observation, _, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
            final_context = env.decision_context()
            records.append({"seed": int(seed), "scene": scene, "success": bool(info["success"]),
                            "termination_reason": info["termination_reason"],
                            "control_steps": len(contexts),
                            "actual_costs": _metric_vector(final_context).tolist()})
            if info["success"]:
                for index in sorted({0, len(contexts) // 2}):
                    context = contexts[index]
                    remaining = _metric_vector(final_context) - _metric_vector(context)
                    if np.any(remaining < -1e-8):
                        raise ValueError("标定的真实累计指标非单调")
                    samples.append({"seed": int(seed), "sample": "initial" if index == 0 else "midpoint",
                                    "context": context, "actual_costs": np.maximum(remaining, 0.).tolist()})
            print(f"标定 {episode + 1}/{len(selected_seeds)}：seed={seed} success={info['success']}", flush=True)
    finally:
        env.close()

    # 原始推理不得写经验、推进更新计数、消耗探索随机源或改变网络。
    if agent.buffer is not None or agent.update_count != update_count:
        raise RuntimeError("标定意外改变了策略训练状态")
    if exploration != _exploration_snapshot(agent):
        raise RuntimeError("标定意外消耗了策略探索随机数")
    if target_noise is not None and not torch.equal(target_noise, noise_rng.get_state()):
        raise RuntimeError("标定意外消耗了目标策略噪声随机数")
    for name, parameters in networks.items():
        current = getattr(agent, name).state_dict()
        if any(not torch.equal(value, current[key].detach().cpu()) for key, value in parameters.items()):
            raise RuntimeError("标定意外改变了策略网络参数")
    if source_hash != hashlib.sha256(source_path.read_bytes()).hexdigest():
        raise RuntimeError("标定期间来源检查点文件发生变化")
    if not samples:
        raise ValueError("标定没有成功航段，无法确定四项真实尺度")

    calibration = {"version": 1,
        "nominal_speed": _positive_median(water_speeds, "相对水速"),
        "nominal_yaw_rate": _positive_median(yaw_rates, "偏航速度"),
        "nominal_thrust": _positive_median(thrusts, "绝对推力和"),
        "multipliers": [1.] * 4, "scales": [1.] * 4, "weights": weights,
        "calibration_environment_source": environment_source,
        "source_checkpoint": {"path": str(source_path), "sha256": source_hash,
                              "global_step": int(metadata["global_step"]),
                              "experiment": metadata["experiment"]}}
    decision = {"strategy": "cost_greedy", "weights": weights,
                "grid_resolution": 2., "safety_margin": 1., "max_exact_waypoints": 8,
                "acceleration": .5, "thrust_rate": 1000., "calibration": calibration}
    usable = []
    for sample in samples:
        estimated = _estimate_leg(sample["context"], sample["context"]["goal"], decision)
        sample.update(feasible=bool(estimated["feasible"]), reason=estimated.get("reason"),
                      raw_costs=estimated["raw_costs"])
        if sample["feasible"]:
            raw = np.asarray(sample["raw_costs"], dtype=np.float64)
            if raw.shape != (4,) or not np.all(np.isfinite(raw)) or np.any(raw < 0):
                raise ValueError("启发式原始标定代价必须为四个有限非负值")
            usable.append(sample)
    if not usable:
        raise ValueError("所有标定样本的参考航段均不可行，无法确定代价比例")
    raw_values = np.array([sample["raw_costs"] for sample in usable])
    true_values = np.array([sample["actual_costs"] for sample in usable])
    raw_median = np.maximum(np.median(raw_values, axis=0), SCALE_FLOOR)
    true_median = np.maximum(np.median(true_values, axis=0), SCALE_FLOOR)
    multipliers = true_median / raw_median
    calibration.update(multipliers=multipliers.tolist(),
                       scales=true_median.tolist() if fixed_scales is None else fixed_scales,
                       metric_order=list(METRICS), units=["m", "s", "N·s", "rad²"],
                       seeds=selected_seeds, environment=config["env"], episodes=records,
                       summary={"num_episodes": len(records),
                           "success_count": sum(record["success"] for record in records),
                           "success_rate": sum(record["success"] for record in records) / len(records),
                           "num_samples": len(samples), "num_usable_samples": len(usable),
                           "nominal_motion_samples": {"speed": len(water_speeds),
                               "yaw_rate": len(yaw_rates), "thrust": len(thrusts)},
                           "raw_medians": raw_median.tolist(), "true_medians": true_median.tolist(),
                           "median_absolute_error_raw": np.median(np.abs(raw_values - true_values), axis=0).tolist(),
                           "median_absolute_error_calibrated": np.median(np.abs(raw_values * multipliers - true_values), axis=0).tolist(),
                           "elapsed_seconds": perf_counter() - started},
                       checks={"weights_unchanged": True, "source_file_unchanged": True,
                           "no_replay_or_update": True, "exploration_rng_unchanged": True,
                           "evaluation_seeds_excluded": True})
    if reference_source is not None:
        calibration["cost_reference_source"] = reference_source
        calibration["checks"]["fixed_cost_reference_unchanged"] = True
    for sample in samples:
        sample["calibrated_costs"] = (None if sample["raw_costs"] is None else
                                        (np.asarray(sample["raw_costs"]) * multipliers).tolist())
    calibration["samples"] = samples
    calibration = json_value(calibration)
    if output is not None:
        write_json(project_path(output), calibration)
    return calibration


def main(argv=None):
    """默认100回合；缩小回合数仅用于流程检查，结果仍记录实际种子与数量。"""
    parser = argparse.ArgumentParser(description="冻结πₐ的启发式航段代价标定")
    parser.add_argument("--pretrained", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=30000)
    parser.add_argument("--single-leg-task-config", type=Path,
                        help="显式零途径点open任务；标定微调检查点时必须提供")
    parser.add_argument("--fixed-cost-reference", type=Path,
                        help="沿用已有J的weights/scales，仅更新预测参数和倍率")
    args = parser.parse_args(argv)
    result = calibrate_checkpoint(args.pretrained, args.output, device=args.device,
                                  episodes=args.episodes, start_seed=args.start_seed,
                                  single_leg_task_config=args.single_leg_task_config,
                                  fixed_cost_reference=args.fixed_cost_reference)
    print(json.dumps({"output": str(project_path(args.output)),
                      "summary": result["summary"], "nominal_speed": result["nominal_speed"],
                      "nominal_yaw_rate": result["nominal_yaw_rate"],
                      "nominal_thrust": result["nominal_thrust"],
                      "multipliers": result["multipliers"], "scales": result["scales"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
