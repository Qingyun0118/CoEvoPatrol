"""独立评估入口：复用确定性策略，统计环境现有指标并保存真实轨迹。

训练中的周期验证直接调用 evaluate()；该函数不创建算法、不重设全局随机数，
也不写入训练经验池或 TensorBoard。独立命令入口负责模型重建和自己的日志目录。
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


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
    for key, actual in (("num_waypoints", env.num_waypoints), ("max_objects", env.max_objects)):
        expected = int(getattr(encoder, key))
        if expected != actual:
            raise ValueError(f"评估环境 {key}={actual} 与模型编码配置 {expected} 不一致")


def evaluate(agent, eval_env, encoder, seeds, *, output_dir=None, save_trajectories=False):
    """在指定种子列表上评估现有策略，返回 (汇总字典, 逐回合记录)。

    eval_env 必须独立于训练环境；所有动作均调用 deterministic=True。
    航程、用时、能耗代理和平滑度的汇总只统计成功回合；失败原始值仍保留。
    碰撞率按发生过障碍碰撞的回合比例统计，成功回合也可能发生过碰撞。
    save_trajectories=True 时需提供 output_dir，轨迹来自环境真实物理子步。
    """
    seeds = list(seeds)
    if not seeds:
        raise ValueError("评估种子列表不能为空")
    if save_trajectories and output_dir is None:
        raise ValueError("保存评估轨迹时必须指定 output_dir")
    _check_encoder(encoder, eval_env)
    output_dir = None if output_dir is None else Path(output_dir)
    if output_dir is not None:
        from runtime import write_json
        output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for episode, seed in enumerate(seeds):
        observation, _ = eval_env.reset(seed=int(seed))
        scene = _plain(eval_env.get_scene())
        episode_return, actions, rewards = 0.0, [], []
        terminated = truncated = False
        while not (terminated or truncated):
            state = encoder(observation)
            action = np.asarray(agent.act(state, deterministic=True), dtype=np.float32)
            observation, reward, terminated, truncated, info = eval_env.step(action)
            episode_return += float(reward)
            if save_trajectories:
                actions.append(action.copy())
                rewards.append(float(reward))

        # 成功必须取完整任务的 success，不能用“途径点已访问完”代替。
        record = _plain(info)
        record.update(seed=int(seed), episode_return=episode_return, scene=scene,
                      terminated=bool(terminated), truncated=bool(truncated))
        if save_trajectories:
            episode_name = f"episode_{episode:03d}_seed_{int(seed)}"
            episode_dir = output_dir / episode_name
            episode_dir.mkdir(parents=True, exist_ok=True)
            record["trajectory_file"] = str(Path(episode_name) / "trajectory.npz")
            write_json(episode_dir / "scene.json", scene)
            write_json(episode_dir / "record.json", record)
            np.savez_compressed(episode_dir / "trajectory.npz",
                                trajectory=np.asarray(eval_env.trajectory, dtype=np.float64),
                                actions=np.asarray(actions, dtype=np.float32),
                                rewards=np.asarray(rewards, dtype=np.float64))
        records.append(record)

    successes = [record for record in records if record["success"]]
    # collision 是环境累计的回合标志，不能使用末控制步的 step_collision 代替。
    collision_episodes = sum(bool(record["collision"]) for record in records)
    summary = {
        "num_episodes": len(records), "success_count": len(successes),
        "success_rate": len(successes) / len(records),
        "collision_episodes": collision_episodes,
        "collision_rate": collision_episodes / len(records),
        "num_visited_mean": float(np.mean([r["num_visited"] for r in records])),
        "episode_return_mean": float(np.mean([r["episode_return"] for r in records])),
        "failure_counts": dict(Counter(str(r["termination_reason"]) for r in records if not r["success"])),
    }
    for metric in ("path_length", "elapsed_time", "energy_proxy", "path_smoothness"):
        summary[f"success_{metric}_mean"] = (
            float(np.mean([record[metric] for record in successes])) if successes else None)
    if output_dir is not None:
        write_json(output_dir / "summary.json", summary)
        write_json(output_dir / "episodes.json", records)
    return summary, records


def main(argv=None):
    """从检查点恢复策略和编码配置，在独立目录中执行评估。"""
    from torch.utils.tensorboard import SummaryWriter
    from runtime import PROJECT_ROOT, build_env, load_checkpoint, write_json, write_scalars

    parser = argparse.ArgumentParser(description="FlowPatrol-RL 独立策略评估")
    parser.add_argument("--checkpoint", required=True, type=Path, help="模型检查点路径")
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda")
    parser.add_argument("--split", choices=("validation", "test"), default="test", help="评估种子集合")
    parser.add_argument("--output-dir", type=Path, help="独立评估输出目录")
    parser.add_argument("--no-trajectories", action="store_true", help="只保存数值结果，不保存逐步轨迹")
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint.expanduser()
    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint
    checkpoint = checkpoint.resolve()
    agent, encoder, metadata = load_checkpoint(checkpoint, args.device)
    config, task = metadata["config"], metadata["task"]
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    output_dir = args.output_dir or checkpoint.parent.parent / "evaluations" / f"standalone_{stamp}"
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    seeds = config["evaluation"][f"{args.split}_seeds"]
    if not seeds:
        raise ValueError("评估种子列表不能为空")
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
                output_dir=output_dir / name, save_trajectories=not args.no_trajectories)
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
