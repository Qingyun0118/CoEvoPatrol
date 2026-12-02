"""解析实验配置和共同最终任务；实验入口不复制训练循环。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from runtime import project_path, resolve_decision_config, smoke_config, timestamp
from experiments.scoring import resolve_cost_reference


FINETUNE_MODES = {"pi1_finetune": "actor_only",
                 "pi1_finetune_actor_critic": "actor_critic",
                 "pi1_heuristic_greedy": "actor_only", "pi1_heuristic_tour": "actor_only",
                 "pi1_distance_tour": "actor_only",
                 "pi1_external_baseline": "actor_only",
                 "pi1_capability_tour": "actor_only",
                 "pi1_capability_tour_coevo": "actor_critic"}
HEURISTIC_EXPERIMENTS = {"pi1_heuristic_greedy": "cost_greedy",
                         "pi1_heuristic_tour": "cost_tour"}
CAPABILITY_EXPERIMENTS = {"pi1_capability_tour", "pi1_capability_tour_coevo"}
EXPERIMENTS = ("pi1_direct", *FINETUNE_MODES, "pi2_curriculum")


def load_experiment_config(path, expected_name=None):
    """解析任务引用，冻结本次运行的完整配置及各训练阶段。"""
    with project_path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    name = config["experiment"]["name"]
    if name not in EXPERIMENTS or (expected_name is not None and name != expected_name):
        raise ValueError("实验配置与训练入口不一致")
    if name in FINETUNE_MODES:
        transfer_mode = config["experiment"].setdefault("transfer_mode", FINETUNE_MODES[name])
        if transfer_mode != FINETUNE_MODES[name]:
            raise ValueError("微调迁移模式与实验入口不一致")
    if name in HEURISTIC_EXPERIMENTS:
        if config.get("decision", {}).get("strategy") != HEURISTIC_EXPERIMENTS[name]:
            raise ValueError("启发式实验名称与决策策略不一致")
    if name == "pi1_distance_tour" and config.get("decision", {}).get("strategy") != "distance_tour":
        raise ValueError("距离巡回实验必须使用distance_tour")
    with project_path(config["task_config"]).open(encoding="utf-8") as handle:
        final_task = json.load(handle)
    config["final_task"] = copy.deepcopy(final_task)
    config["env"] = copy.deepcopy(final_task["env"])
    config["evaluation"] = {**copy.deepcopy(final_task["evaluation"]), **config["evaluation"]}
    config["evaluation"]["include_sketch"] = False
    stages = []

    def add_stage(stage_name, task, num_waypoints, random_leg=False):
        env = copy.deepcopy(final_task["env"])
        env["num_waypoints"] = int(num_waypoints)
        if env.get("waypoints") is not None:
            env["waypoints"] = env["waypoints"][:num_waypoints]
        env["closed_loop"] = task == "closed"
        if random_leg:
            env.update(copy.deepcopy(config["single_leg"]))
            env["endpoint_sampling"].setdefault("base", copy.deepcopy(final_task["env"]["start"]))
            env["goal"] = None
        stages.append({"name": stage_name, "task": task, "env": env})

    if name == "pi1_direct":
        add_stage("single_leg", "open", 0, True)
    elif name in FINETUNE_MODES:
        stages.append({"name": "finetune", "task": final_task["task"],
                       "env": copy.deepcopy(final_task["env"])})
    else:
        for stage in config["curriculum"]["stages"]:
            add_stage(stage["name"], stage["task"], stage["num_waypoints"],
                      stage.get("random_leg", False))
        if (stages[-1]["task"] != final_task["task"]
                or stages[-1]["env"] != final_task["env"]):
            raise ValueError("课程最终阶段必须与共同最终任务完全一致")
    config["training_stages"] = stages
    return config


def resolve_selection_reference(evaluation, calibration_path=None, pretrained=None):
    """为新实验显式选择评分方式，最近邻/距离巡回也能共用标定尺度。"""
    evaluation = copy.deepcopy(evaluation)
    profile = evaluation.get("selection_profile")
    if profile not in (None, "single_leg", "task_cost", "collision_free_success"):
        raise ValueError("未知evaluation.selection_profile")
    if profile != "task_cost":
        return evaluation
    reference = evaluation.get("cost_reference")
    if calibration_path is not None:
        path = project_path(calibration_path).resolve()
        calibration = json.loads(path.read_text(encoding="utf-8"))
        if calibration.get("version") != 1:
            raise ValueError("真实J尺度需要version=1的来源标定")
        reference = {"weights": [.25] * 4, "scales": calibration.get("scales"),
                     "source_checkpoint": calibration.get("source_checkpoint", {}),
                     "calibration_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    reference = resolve_cost_reference(reference)
    if not isinstance(reference.get("calibration_sha256"), str) or len(reference["calibration_sha256"]) != 64:
        raise ValueError("task_cost缺少标定文件SHA256")
    if pretrained is not None:
        source_path = project_path(pretrained)
        source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        expected_hash = reference.get("source_checkpoint", {}).get("sha256")
        if expected_hash != source_hash:
            # 协同演化多轮续训时，追溯检查点元数据链上的原始 pi1_direct 来源 SHA256
            import torch

            try:
                ckpt_meta = torch.load(source_path, map_location="cpu", weights_only=True).get("metadata", {})
            except Exception:
                ckpt_meta = {}
            root_src = ckpt_meta.get("source_checkpoint") or {}
            root_hash = root_src.get("sha256")
            if ckpt_meta.get("experiment") not in CAPABILITY_EXPERIMENTS or root_hash != expected_hash:
                raise ValueError("真实J尺度的来源与预训练检查点SHA256不一致")
    evaluation["cost_reference"] = reference
    return evaluation


def experiment_main(name, argv=None):
    """为每个实验提供独立配置、来源模型参数及相同的训练主循环。"""
    from trainer import train

    parser = argparse.ArgumentParser(description=f"{name} TD3 训练")
    parser.add_argument("-C", "--config", default=f"experiments/{name}/config.json")
    parser.add_argument("-D", "--device", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output-root", help="本次结果根目录，相对路径按项目根目录解析")
    if name in FINETUNE_MODES:
        parser.add_argument("--pretrained", required=True, type=Path,
                            help="pi1_direct 检查点，按当前实验配置迁移在线网络")
    if name in HEURISTIC_EXPERIMENTS:
        parser.add_argument("--calibration", required=True, type=Path,
                            help="同一pi_a的独立标定JSON，训练及评估期间冻结")
    elif name in FINETUNE_MODES:
        parser.add_argument("--calibration", type=Path,
                            help="新task_cost选模配置共用的标定尺度，决策器本身不必使用")
    if name in CAPABILITY_EXPERIMENTS:
        parser.add_argument("--capability-model", type=Path,
                            help="覆盖配置中的能力模型路径（用于协同演化轮次切换）")
        parser.add_argument("--score-scales", type=str,
                            help="逗号分隔的5维能力模型归一化尺度 PL,PT,EC,S_sm,S_hinge10")
        parser.add_argument("--decision-device", type=str,
                            help="覆盖能力决策器推理设备（cpu 或 cuda）")
    args = parser.parse_args(argv)
    config = load_experiment_config(args.config, expected_name=name)
    if name in HEURISTIC_EXPERIMENTS:
        config["decision"] = resolve_decision_config(
            config["decision"], calibration_path=args.calibration, pretrained=args.pretrained)
    elif name in CAPABILITY_EXPERIMENTS:
        decision_cfg = copy.deepcopy(config.get("decision", {}))
        if getattr(args, "capability_model", None) is not None:
            decision_cfg["model_path"] = str(args.capability_model)
        if getattr(args, "score_scales", None):
            decision_cfg["score_scales"] = [float(x.strip()) for x in args.score_scales.split(",")]
        if getattr(args, "decision_device", None):
            decision_cfg["device"] = args.decision_device
        config["decision"] = resolve_decision_config(decision_cfg)
    config["evaluation"] = resolve_selection_reference(
        config["evaluation"], getattr(args, "calibration", None), getattr(args, "pretrained", None))
    if args.output_root:
        config["output"]["root"] = args.output_root
    if args.smoke_test:
        config = smoke_config(config)
    if args.device is not None:
        config["device"] = args.device
    run_id = ("smoke_" if args.smoke_test else "") + timestamp()
    return [train(config, config["final_task"]["task"], int(seed), run_id=run_id,
                  pretrained=getattr(args, "pretrained", None)) for seed in config["seeds"]]
