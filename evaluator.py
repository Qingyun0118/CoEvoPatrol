"""独立评估入口：复用确定性策略，统计环境现有指标并保存真实轨迹。

训练中的周期验证直接调用 evaluate()；该函数不创建算法、不重设全局随机数，
也不写入训练经验池或 TensorBoard。独立命令入口负责模型重建和自己的日志目录。
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from experiments.scoring import actual_cost, resolve_cost_reference


def _plain(value):
    """把环境数组和 NumPy 标量转为可独立保存的 JSON 原生值。"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _check_encoder(encoder, env):
    """在采样前检查模型的途径点数及障碍槽位数，避免不兼容的草图评估。"""
    if hasattr(encoder, "validate_env"):
        encoder.validate_env(env)
        return
    for key, actual in (("num_waypoints", env.num_waypoints), ("max_objects", env.max_objects)):
        expected = int(getattr(encoder, key))
        if expected != actual:
            raise ValueError(f"评估环境 {key}={actual} 与模型编码配置 {expected} 不一致")


def _output_path(output_dir, save_trajectories):
    """统一校验轨迹输出要求。"""
    if save_trajectories and output_dir is None:
        raise ValueError("保存评估轨迹时必须指定 output_dir")
    output_dir = None if output_dir is None else Path(output_dir)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _run_episode(agent, env, encoder, seed, episode, output_dir, save_trajectories, case_id=None,
                 cost_reference=None, keep_online_state=False):
    """训练验证、固定套件及独立比较共用的唯一回合执行循环。"""
    from runtime import write_json

    has_online_hooks = hasattr(agent, "on_episode_start") and hasattr(agent, "on_step_end")
    # 必须在 env.reset() 之前重置控制适配器，确保首轮选点不会读取上一回合的控制遥测。
    if hasattr(agent, "prepare_episode"):
        agent.prepare_episode(keep_state=bool(keep_online_state))
    observation, _ = env.reset(seed=int(seed))
    if has_online_hooks:
        agent.on_episode_start(observation, keep_state=bool(keep_online_state))
    scene = _plain(env.get_scene())
    if hasattr(env, "robot"):
        scene["initial_heading"] = float(env.robot.theta)
    episode_return, actions, rewards = 0.0, [], []
    terminated = truncated = False
    while not (terminated or truncated):
        prev_obs = observation
        state = encoder(prev_obs)
        if has_online_hooks:
            action = np.asarray(agent.act(state, deterministic=True, obs=prev_obs), dtype=np.float32)
        else:
            action = np.asarray(agent.act(state, deterministic=True), dtype=np.float32)
        observation, reward, terminated, truncated, info = env.step(action)
        if has_online_hooks:
            agent.on_step_end(prev_obs, action, observation, info)
        episode_return += float(reward)
        if save_trajectories:
            actions.append(action.copy())
            rewards.append(float(reward))

    # 成功必须取完整任务 success，碰撞则读取累计回合标志。
    record = _plain(info)
    record.update(seed=int(seed), episode_return=episode_return, scene=scene,
                  terminated=bool(terminated), truncated=bool(truncated))
    if has_online_hooks and hasattr(agent, "summary"):
        record["online_control"] = _plain(agent.summary())
    selector = getattr(env, "target_selector", None)
    if selector is not None:
        settings = getattr(selector, "config", {})
        record["decision"] = _plain({
            "strategy": getattr(selector, "strategy", settings.get("strategy")),
            "summary": selector.summary(),
            "trace": getattr(env, "decision_trace", getattr(selector, "trace", [])),
        })
    if case_id is not None:
        record["case_id"] = case_id
    if cost_reference is not None:
        record["actual_cost"] = actual_cost(record, cost_reference)
    if save_trajectories:
        episode_name = f"episode_{episode:03d}_seed_{int(seed)}"
        episode_dir = output_dir / episode_name
        episode_dir.mkdir(parents=True, exist_ok=True)
        record["trajectory_file"] = str(Path(episode_name) / "trajectory.npz")
        write_json(episode_dir / "scene.json", scene)
        write_json(episode_dir / "record.json", record)
        np.savez_compressed(episode_dir / "trajectory.npz",
                            trajectory=np.asarray(env.trajectory, dtype=np.float64),
                            actions=np.asarray(actions, dtype=np.float32),
                            rewards=np.asarray(rewards, dtype=np.float64))
    return record


def summarize_records(records):
    """对原始完整回合统一汇总；无成功时效率均值保持 null。"""
    if not records:
        raise ValueError("评估回合不能为空")
    successes = [record for record in records if record["success"]]
    # collision 是环境累计的回合标志，不能使用末控制步的 step_collision 代替。
    collision_episodes = sum(bool(record["collision"]) for record in records)
    summary = {
        "num_episodes": len(records), "success_count": len(successes),
        "success_rate": len(successes) / len(records),
        "collision_episodes": collision_episodes,
        "collision_rate": collision_episodes / len(records),
        "collision_free_success_rate": sum(r["success"] and not r["collision"] for r in records) / len(records),
        "collision_steps_mean": (float(np.mean([r["collision_steps"] for r in records]))
                                 if all("collision_steps" in r for r in records) else None),
        "timeout_count": sum(r["termination_reason"] == "time_limit" for r in records),
        "paralysis_episodes": sum(bool(r.get("paralyzed")) or r.get("termination_reason") == "paralyzed" for r in records),
        "paralysis_rate": sum(bool(r.get("paralyzed")) or r.get("termination_reason") == "paralyzed" for r in records) / len(records),
        "damage_mean": (float(np.mean([r["damage"] for r in records]))
                        if all("damage" in r for r in records) else None),
        "num_visited_mean": float(np.mean([r["num_visited"] for r in records])),
        "episode_return_mean": float(np.mean([r["episode_return"] for r in records])),
        "failure_counts": dict(Counter(str(r["termination_reason"]) for r in records if not r["success"])),
    }
    for metric in ("path_length", "elapsed_time", "energy_proxy", "path_smoothness"):
        summary[f"success_{metric}_mean"] = (
            float(np.mean([record[metric] for record in successes])) if successes else None)
    if all("actual_cost" in record for record in records):
        summary["success_actual_cost_mean"] = (float(np.mean([r["actual_cost"] for r in successes]))
                                                if successes else None)
    decisions = [record["decision"] for record in records if "decision" in record]
    if decisions:
        totals = {}
        for key in ("decision_count", "planning_seconds", "infeasible_candidates", "fallback_count"):
            aliases = {"planning_seconds": ("planning_seconds", "computation_seconds", "elapsed_seconds")}.get(key, (key,))
            totals[key] = sum(next((d["summary"][alias] for alias in aliases
                                    if alias in d["summary"]), 0) for d in decisions)
        summary["decision"] = {**totals, "num_episodes": len(decisions),
                               "strategy_episodes": dict(Counter(d["strategy"] for d in decisions)),
                               "seconds_per_decision": (totals["planning_seconds"] / totals["decision_count"]
                                                        if totals["decision_count"] else None)}
    return summary


def _finish_evaluation(records, output_dir):
    """保存两种评估入口完全一致的数值产物。"""
    summary = summarize_records(records)
    if output_dir is not None:
        from runtime import write_json
        write_json(output_dir / "summary.json", summary)
        write_json(output_dir / "episodes.json", records)
    return summary, records


def evaluate(agent, eval_env, encoder, seeds, *, output_dir=None, save_trajectories=False,
             decision_config=None, cost_reference=None):
    """确定性评估已有策略；不更新模型、不写经验池、不改探索随机数。"""
    seeds = list(seeds)
    if not seeds:
        raise ValueError("评估种子列表不能为空")
    output_dir = _output_path(output_dir, save_trajectories)
    cost_kwargs = ({} if cost_reference is None else
                   {"cost_reference": resolve_cost_reference(cost_reference)})
    if decision_config is not None:
        from Decision import make_selector
        from runtime import resolve_decision_config

        selector = make_selector(resolve_decision_config(decision_config))
        if selector is not None and eval_env.target_selection != "nearest_on_reach":
            raise ValueError("启发式评估必须采用nearest_on_reach切换时机")
        eval_env.target_selector = selector
    _check_encoder(encoder, eval_env)
    records = [_run_episode(agent, eval_env, encoder, seed, episode, output_dir, save_trajectories,
                            **cost_kwargs)
               for episode, seed in enumerate(seeds)]
    return _finish_evaluation(records, output_dir)


def evaluate_suite(agent, encoder, suite, *, output_dir=None, save_trajectories=False,
                   decision_config=None, cost_reference=None, prepare_env=None,
                   keep_online_state=False):
    """重放共享布局与初始艏向，保证不同策略接受相同的完整任务。"""
    from runtime import build_env, write_json

    if not suite.get("cases"):
        raise ValueError("评估套件不能为空")
    output_dir = _output_path(output_dir, save_trajectories)
    cost_kwargs = ({} if cost_reference is None else
                   {"cost_reference": resolve_cost_reference(cost_reference)})
    task_config = {"task": suite["task"], "env": suite["env"]}
    if decision_config is not None:
        task_config["decision"] = decision_config
    records = []
    for episode, case in enumerate(suite["cases"]):
        case_task_config = task_config
        overrides = case.get("env_overrides")
        if overrides:
            case_task_config = {
                **task_config,
                "env": {**task_config["env"], **overrides},
            }
        env = build_env(case_task_config, suite["task"], scene=case["scene"])
        try:
            _check_encoder(encoder, env)
            if prepare_env is not None:
                prepare_env(env)
            keep_flag = bool(keep_online_state) and episode > 0
            records.append(_run_episode(agent, env, encoder, case["seed"], episode,
                                        output_dir, save_trajectories, case["case_id"],
                                        keep_online_state=keep_flag, **cost_kwargs))
        finally:
            env.close()
    if output_dir is not None:
        write_json(output_dir / "evaluation_scenes.json", suite)
    return _finish_evaluation(records, output_dir)


def main(argv=None):
    """从检查点恢复策略和编码配置，在独立目录中执行评估。"""
    from functools import partial
    from torch.utils.tensorboard import SummaryWriter
    from Decision.external import LIU_ROLLOUT_STRATEGY
    from runtime import PROJECT_ROOT, build_env, load_checkpoint, resolve_device, write_json, write_scalars

    parser = argparse.ArgumentParser(description="FlowPatrol-RL 独立策略评估")
    parser.add_argument("--checkpoint", required=True, type=Path, help="模型检查点路径")
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda")
    parser.add_argument("--split", choices=("validation", "test"), default="test", help="评估种子集合")
    parser.add_argument("--decision-mode", choices=("eval", "train"), default="eval",
                        help="当检查点包含独立评估期高层决策器（如 GRL-EF†）时，选择使用评估期还是训练期决策配置")
    parser.add_argument("--output-dir", type=Path, help="独立评估输出目录")
    parser.add_argument("--no-trajectories", action="store_true", help="只保存数值结果，不保存逐步轨迹")
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint.expanduser()
    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint
    checkpoint = checkpoint.resolve()
    resolved_device = str(resolve_device(args.device))
    agent, encoder, metadata = load_checkpoint(checkpoint, resolved_device)
    config, task = metadata["config"], metadata["task"]
    train_decision = metadata.get("decision", config.get("decision"))
    eval_decision = metadata.get("evaluation_decision", config.get("evaluation_decision"))
    if (
        args.decision_mode == "eval"
        and eval_decision is None
        and isinstance(train_decision, dict)
        and train_decision.get("strategy") == "ext_liu_gat_pomo_oracle"
        and config.get("experiment", {}).get("baseline_method") == "GRL-EF†"
    ):
        eval_decision = {**copy.deepcopy(train_decision), "strategy": LIU_ROLLOUT_STRATEGY}
    decision_config = eval_decision if (args.decision_mode == "eval" and eval_decision is not None) else train_decision
    if decision_config is not None:
        decision_config = copy.deepcopy(decision_config)
        # 同步传播 CLI --device 到高层神经决策器，避免 --device cpu 时高层仍尝试加载 CUDA
        if isinstance(decision_config, dict) and "device" in decision_config:
            decision_config["device"] = resolved_device
    decision_kwargs = {} if decision_config is None else {"decision_config": decision_config}
    cost_reference = config.get("evaluation", {}).get("cost_reference")
    resolved_cost_ref = resolve_cost_reference(cost_reference) if cost_reference is not None else None
    if resolved_cost_ref is not None:
        decision_kwargs["cost_reference"] = resolved_cost_ref
    if isinstance(decision_config, dict) and decision_config.get("strategy") == LIU_ROLLOUT_STRATEGY:
        from experiments.dynamic_benchmark.run_baselines import _bind_causal_grlef_ranker

        decision_kwargs["prepare_env"] = partial(_bind_causal_grlef_ranker, agent, encoder, resolved_cost_ref)
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    output_dir = args.output_dir or checkpoint.parent.parent / "evaluations" / f"standalone_{stamp}"
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    if "final_task" in metadata:
        from experiments.scenes import load_or_create_suite, load_verified_suite

        final_task = metadata["final_task"]
        evaluation = metadata.get("evaluation", final_task.get("evaluation", config["evaluation"]))
        seeds = evaluation[f"{args.split}_seeds"]
        explicit_suite_path = evaluation.get(f"{args.split}_suite_path") or config.get("evaluation", {}).get(f"{args.split}_suite_path")
        if explicit_suite_path:
            suite = load_verified_suite(
                explicit_suite_path,
                final_task["task"],
                seeds,
                expected_env=final_task.get("env"),
            )
        else:
            suite_path = evaluation.get("suite_path")
            if isinstance(suite_path, dict):
                suite_path = suite_path[args.split]
            if suite_path is None:
                suite_path = Path(evaluation["suite_root"]) / f"{args.split}.json"
            suite = load_or_create_suite(final_task, seeds, suite_path)
        logging = config.get("logging", {})
        writer = SummaryWriter(str(output_dir / "tensorboard"),
                               flush_secs=logging.get("flush_secs", 30),
                               max_queue=logging.get("max_queue", 100))
        try:
            summary, _ = evaluate_suite(agent, encoder, suite, output_dir=output_dir / "random",
                                        save_trajectories=not args.no_trajectories, **decision_kwargs)
            write_scalars(writer, f"{args.split}/random", summary, int(metadata["global_step"]))
            write_json(output_dir / "evaluation_scenes.json", suite)
            write_json(output_dir / "summary.json", {"random": summary})
            print(json.dumps({"output_dir": str(output_dir), "task": suite["task"],
                              "results": {"random": summary}}, ensure_ascii=False, indent=2))
        finally:
            writer.close()
        return output_dir
    seeds = config["evaluation"][f"{args.split}_seeds"]
    if not seeds:
        raise ValueError("评估种子列表不能为空")
    if decision_config is not None:
        config = {**config, "decision": decision_config}
    env = build_env(config, task)
    sketch_env = None
    # 先校验所有场景，避免长评估结束后才发现草图的目标数不兼容。
    _check_encoder(encoder, env)
    if config["evaluation"].get("include_sketch", True):
        sketch_env = build_env(config, task, scene="sketch")
        _check_encoder(encoder, sketch_env)
    logging = config.get("logging", {})
    writer = SummaryWriter(str(output_dir / "tensorboard"),
                           flush_secs=logging.get("flush_secs", 30),
                           max_queue=logging.get("max_queue", 100))
    results, scenes = {}, {}
    try:
        cases = [("random", env, seeds)]
        if sketch_env is not None:
            cases.append(("sketch", sketch_env, [seeds[0]]))
        for name, current_env, current_seeds in cases:
            summary, records = evaluate(agent, current_env, encoder, current_seeds,
                output_dir=output_dir / name, save_trajectories=not args.no_trajectories,
                **({"cost_reference": cost_reference} if cost_reference is not None else {}))
            results[name] = summary
            scenes[name] = [{"seed": record["seed"], "scene": record["scene"]} for record in records]
            write_scalars(writer, f"{args.split}/{name}", summary, int(metadata["global_step"]))
        write_json(output_dir / "evaluation_scenes.json", scenes)
        write_json(output_dir / "summary.json", results)
        print(json.dumps({"output_dir": str(output_dir), "task": task, "results": results},
                         ensure_ascii=False, indent=2))
    finally:
        writer.close()
        env.close()
        if sketch_env is not None:
            sketch_env.close()
    return output_dir


if __name__ == "__main__":
    main()
