"""所有基线共用的训练入口；评估回合由 evaluator.py 实现。"""

from __future__ import annotations

import argparse
import copy

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from Env.observation import ObservationEncoder
from evaluator import evaluate
from runtime import (build_env, create_agent, load_config, load_checkpoint, project_path,
                     resolve_device, seed_everything, smoke_config, timestamp,
                     write_json, write_scalars)


class LossWindow:
    """在原设备累计已分离的损失，仅到记录时才发生 CPU 数值读取。"""

    def __init__(self):
        self.totals, self.counts = {}, {}

    def add(self, values):
        for key, value in values.items():
            value = value.detach() if isinstance(value, torch.Tensor) else torch.tensor(float(value))
            if key in self.totals:
                self.totals[key] += value
            else:
                self.totals[key] = value.clone()
                self.counts[key] = 0
            self.counts[key] += 1

    def flush(self, writer, step):
        # 两类损失按各自实际更新次数取均值，Actor 未更新时不会填零。
        means = {key.removesuffix("_loss"): total / self.counts[key]
                 for key, total in self.totals.items()}
        write_scalars(writer, "loss", means, step)
        self.totals.clear()
        self.counts.clear()


def validation_score(summary):
    """模型选择只依赖已约定的环境指标，不混入失败短航程。"""
    length = summary["success_path_length_mean"]
    return (summary["success_rate"], summary["num_visited_mean"],
            -float(length) if length is not None else -float("inf"))


def train(config, task, seed, *, run_id=None, device=None):
    """执行单任务、单种子的独立训练，返回该次运行目录。"""
    config = copy.deepcopy(config)
    device = resolve_device(device or config.get("device", "auto"))
    seed_everything(seed)
    settings = config["training"]
    torch.set_num_threads(int(settings.get("torch_num_threads", 1)))
    total_steps = int(settings["total_timesteps"])
    learning_starts = int(settings["learning_starts"])
    train_freq = int(settings["train_freq"])
    gradient_steps = int(settings["gradient_steps"])
    interval = int(config["logging"]["scalar_interval"])
    frequency = int(config["evaluation"]["frequency"])
    if min(total_steps, train_freq, gradient_steps, interval, frequency) <= 0 or learning_starts < 0:
        raise ValueError("训练步数、更新与记录频率须为正数，预热步数不得为负")
    run_id = run_id or (("smoke_" if config.get("smoke") else "") + timestamp())
    run_dir = (project_path(config["output"]["root"]) / config["algorithm"]["name"] /
               run_id / task / f"seed_{seed}")
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "models").mkdir()
    write_json(run_dir / "config.json", config)

    env = build_env(config, task)
    eval_env = build_env(config, task)
    encoder = ObservationEncoder(env)
    # 草图预设的 N/K 需要在训练开始前与当前模型核对。
    if config["evaluation"].get("include_sketch", True):
        sketch_env = build_env(config, task, scene="sketch")
        if (sketch_env.num_waypoints, sketch_env.max_objects) != (env.num_waypoints, env.max_objects):
            raise ValueError("草图评估的途径点数/障碍槽位与模型不一致，请关闭 include_sketch 或调整配置")
        sketch_env.close()
    agent = create_agent(config, encoder.state_dim, device, seed)
    writer = SummaryWriter(str(run_dir / "tensorboard"),
                           flush_secs=int(config["logging"]["flush_secs"]),
                           max_queue=int(config["logging"]["max_queue"]))
    window = LossWindow()
    exploration_rng = np.random.default_rng(seed + 101)
    validation_seeds = config["evaluation"]["validation_seeds"]
    if not validation_seeds:
        raise ValueError("validation_seeds 不得为空")
    scene_records = {"task": task, "validation": [], "test": [], "sketch": []}
    best_score = None

    def metadata(step):
        return {"config": config, "task": task, "seed": int(seed), "global_step": int(step),
                "device": str(device), "encoder": encoder.to_dict()}

    def validate(step):
        nonlocal best_score
        summary, records = evaluate(agent, eval_env, encoder, validation_seeds,
            output_dir=run_dir / "evaluations" / f"validation_{step:09d}")
        write_scalars(writer, "validation/random", summary, step)
        if not scene_records["validation"]:
            scene_records["validation"] = [{"seed": r["seed"], "scene": r["scene"]} for r in records]
            write_json(run_dir / "evaluation_scenes.json", scene_records)
        score = validation_score(summary)
        if best_score is None or score > best_score:
            best_score = score
            agent.save(run_dir / "models" / "best.pt", metadata(step))
        agent.save(run_dir / "models" / "latest.pt", metadata(step))
        print(f"[{task} seed={seed}] step={step} success={summary['success_rate']:.3f} "
              f"visited={summary['num_visited_mean']:.2f}", flush=True)

    print(f"训练目录：{run_dir}\n实际设备：{device}，输入维度：{encoder.state_dim}", flush=True)
    step = 0
    try:
        obs, _ = env.reset(seed=seed)
        state = encoder(obs)
        episode_return = 0.0
        # 仅按本次训练已经结束的回合统计，验证和测试不进入累计分母。
        completed_episodes = collision_episodes = 0
        validate(0)
        for step in range(1, total_steps + 1):
            action = (exploration_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                      if step <= learning_starts else agent.act(state))
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_state = encoder(next_obs)
            # 终止与截断分别保存，必须先入库，再用新回合观测替换 state。
            agent.observe({"state": state, "action": action, "reward": reward,
                           "next_state": next_state, "terminated": terminated, "truncated": truncated})
            if step > learning_starts and (step - learning_starts) % train_freq == 0:
                for _ in range(gradient_steps):
                    window.add(agent.update())
            episode_return += reward
            state = next_state
            if terminated or truncated:
                completed_episodes += 1
                collision_episodes += int(info["collision"])
                values = {"episode_return": episode_return, "success": info["success"],
                          "episode_length": info["step_count"], "num_visited": info["num_visited"],
                          "collision": info["collision"], "collision_steps": info["collision_steps"],
                          "collision_rate": collision_episodes / completed_episodes}
                values.update({key: info[key] for key in
                               ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")})
                write_scalars(writer, "train", values, step)
                obs, _ = env.reset()
                state, episode_return = encoder(obs), 0.0
            if step % interval == 0:
                window.flush(writer, step)
            if step % frequency == 0:
                validate(step)
        if total_steps % frequency:
            validate(total_steps)
        # 最终测试只读取最佳模型，测试结果不反过来参与模型选择。
        test_agent, test_encoder, _ = load_checkpoint(run_dir / "models" / "best.pt", device)
        summary, records = evaluate(test_agent, eval_env, test_encoder,
            config["evaluation"]["test_seeds"], output_dir=run_dir / "evaluations" / "test_random",
            save_trajectories=True)
        write_scalars(writer, "test/random", summary, total_steps)
        scene_records["test"] = [{"seed": r["seed"], "scene": r["scene"]} for r in records]
        if config["evaluation"].get("include_sketch", True):
            sketch_env = build_env(config, task, scene="sketch")
            try:
                summary, records = evaluate(test_agent, sketch_env, test_encoder, [30000],
                    output_dir=run_dir / "evaluations" / "test_sketch", save_trajectories=True)
            finally:
                sketch_env.close()
            write_scalars(writer, "test/sketch", summary, total_steps)
            scene_records["sketch"] = [{"seed": r["seed"], "scene": r["scene"]} for r in records]
        write_json(run_dir / "evaluation_scenes.json", scene_records)
    finally:
        window.flush(writer, step)
        writer.close()
        env.close()
        eval_env.close()
    return run_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description="FlowPatrol-RL 统一训练入口")
    parser.add_argument("-C", "--config", default="Baseline/TD3/config_0waypoints.json")
    parser.add_argument("--task", choices=("open", "closed", "both"))
    parser.add_argument("-D", "--device", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.smoke_test:
        config = smoke_config(config)
    if args.device is not None:
        config["device"] = args.device
    tasks = (config["training"]["tasks"] if args.task is None else
             ["open", "closed"] if args.task == "both" else [args.task])
    run_id = ("smoke_" if args.smoke_test else "") + timestamp()
    for task in tasks:
        for seed in config["seeds"]:
            train(config, task, int(seed), run_id=run_id)


if __name__ == "__main__":
    main()
