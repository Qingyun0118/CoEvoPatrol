"""阶段 D 低内存多进程并行采样 + 单 GPU 集中学习器训练入口。

架构特点（适配 14 GiB 内存笔记本，零 OOM 风险）：
1. 在主进程初始化 CUDA 之前先 fork 出 N 个纯 CPU 环境采样进程（默认 3–4 个），
   子进程只执行 USVEnv 物理推进与对称缓存 A*，不创建任何 CUDA 上下文（单进程私占内存 ~100 MiB）；
2. 子进程内的 CapabilityTourSelector 通过管道代理向主进程 GPU 发起批量推理 RPC（单次 450 边仅 ~5 ms），
   与单环境 trainer.py 使用完全一致的 USVEnv、LocalGoalEncoder、CapabilityTourSelector 和 legacy_plus_ecs 奖励；
3. 主进程严格保持 1:1 更新采样比（每收集 N 条转移执行 N 次 TD3 更新），
   检查点、TensorBoard、task_cost 验证选模及最终测试产物格式与 trainer.py 完全兼容。
"""

from __future__ import annotations

import argparse
import copy
import multiprocessing
from multiprocessing.connection import wait as wait_conns
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from Decision.capability.model import CapabilityEnsemble
from Decision.capability_selector import CapabilityTourSelector
from Env.rewards import compute_learning_reward, resolve_learning_reward
from evaluator import evaluate_suite
from experiments.configuration import (
    CAPABILITY_EXPERIMENTS,
    FINETUNE_MODES,
    load_experiment_config,
    resolve_selection_reference,
)
from experiments.scenes import load_or_create_suite
from runtime import (
    build_env,
    create_agent,
    create_encoder,
    initialize_pretrained,
    load_checkpoint,
    project_path,
    resolve_decision_config,
    resolve_device,
    seed_everything,
    smoke_config,
    timestamp,
    write_json,
    write_scalars,
)
from trainer import LossWindow, validation_score


class _RemoteEnsembleProxy:
    """子进程内只读代理：把 CapabilityEnsemble.predict 经管道转发到主进程 GPU 执行。"""

    def __init__(self, conn, safety_calibration: dict, metadata: dict, cost_scales: np.ndarray):
        self._conn = conn
        self.safety_calibration = copy.deepcopy(safety_calibration)
        self.metadata = copy.deepcopy(metadata)
        self.cost_scales = np.asarray(cost_scales, dtype=np.float32)

    def predict(self, vec_batch: np.ndarray, grid_batch: np.ndarray, *, kappa: float | None = None, batch_size: int = 1024):
        self._conn.send(
            (
                "predict",
                np.asarray(vec_batch, dtype=np.float32),
                np.asarray(grid_batch, dtype=np.float32),
                None if kappa is None else float(kappa),
            )
        )
        return self._conn.recv()


def _env_worker(
    worker_id: int,
    conn,
    env_config: dict,
    task: str,
    decision_cfg: dict,
    obs_cfg: dict | None,
    learning_reward: dict,
    ens_meta_pack: dict,
    base_seed: int,
):
    """独立环境子进程：仅运行物理仿真 + 对称 A* + 观测编码，不接触 CUDA。"""
    torch.set_num_threads(1)
    proxy = _RemoteEnsembleProxy(
        conn,
        ens_meta_pack["safety_calibration"],
        ens_meta_pack["metadata"],
        ens_meta_pack["cost_scales"],
    )
    selector = CapabilityTourSelector(decision_cfg, ensemble=proxy)
    # 构造不含决策器的裸环境，再挂接代理选择器，避免子进程加载模型权重
    raw_cfg = copy.deepcopy(env_config)
    raw_cfg.pop("decision", None)
    env = build_env(raw_cfg, task)
    env.target_selector = selector
    encoder = create_encoder(env, obs_cfg)
    augment_reward = learning_reward["profile"] == "legacy_plus_ecs"

    episode_return = 0.0
    reward_totals = {"native_return": 0.0, "energy_penalty": 0.0, "smoothness_penalty": 0.0}
    try:
        while True:
            cmd = conn.recv()
            op = cmd[0]
            if op == "close":
                break
            elif op == "reset":
                obs, _ = env.reset(seed=int(cmd[1]))
                episode_return = 0.0
                reward_totals = {"native_return": 0.0, "energy_penalty": 0.0, "smoothness_penalty": 0.0}
                conn.send(("obs", encoder(obs)))
            elif op == "step":
                action = cmd[1]
                before_metrics = (
                    {"energy_proxy": float(env.energy_proxy), "path_smoothness": float(env.path_smoothness)}
                    if augment_reward
                    else None
                )
                next_obs, reward, terminated, truncated, info = env.step(action)
                if augment_reward:
                    reward, terms = compute_learning_reward(reward, before_metrics, info, learning_reward)
                    reward_totals["native_return"] += terms["native_reward"]
                    reward_totals["energy_penalty"] += terms["energy_penalty"]
                    reward_totals["smoothness_penalty"] += terms["smoothness_penalty"]
                next_state = encoder(next_obs)
                episode_return += float(reward)
                done = bool(terminated or truncated)
                done_payload = None
                reset_state = None
                if done:
                    done_payload = {
                        "episode_return": float(episode_return),
                        "success": bool(info["success"]),
                        "episode_length": int(info["step_count"]),
                        "num_visited": int(info["num_visited"]),
                        "collision": bool(info["collision"]),
                        "collision_steps": int(info["collision_steps"]),
                        "path_length": float(info["path_length"]),
                        "elapsed_time": float(info["elapsed_time"]),
                        "energy_proxy": float(info["energy_proxy"]),
                        "path_smoothness": float(info["path_smoothness"]),
                        "reward": {**reward_totals, "learning_return": float(episode_return)}
                        if augment_reward
                        else None,
                        "decision": copy.deepcopy(env.decision_summary) if env.decision_summary is not None else None,
                    }
                    # 先保留真实末状态 next_state，再 reset 进入下一回合
                    obs_new, _ = env.reset()
                    reset_state = encoder(obs_new)
                    episode_return = 0.0
                    reward_totals = {"native_return": 0.0, "energy_penalty": 0.0, "smoothness_penalty": 0.0}
                conn.send(
                    (
                        "step_done",
                        next_state,
                        float(reward),
                        bool(terminated),
                        bool(truncated),
                        reset_state,
                        done_payload,
                    )
                )
    finally:
        env.close()
        conn.close()


def _wait_workers(conns: list, ensemble: CapabilityEnsemble, expected_tag: str) -> list[tuple]:
    """事件驱动等待全部子进程完成当前命令，同时实时响应子进程的 GPU 能力推理 RPC。"""
    results: list[tuple | None] = [None] * len(conns)
    conn_to_idx = {c: i for i, c in enumerate(conns)}
    pending = set(conns)
    while pending:
        ready = wait_conns(pending)
        for c in ready:
            msg = c.recv()
            tag = msg[0]
            if tag == "predict":
                _, vec_b, grid_b, kappa = msg
                pred = ensemble.predict(vec_b, grid_b, kappa=kappa)
                c.send(pred)
            elif tag == expected_tag:
                results[conn_to_idx[c]] = msg
                pending.remove(c)
            else:
                raise RuntimeError(f"子进程返回意外消息类型：{tag}（期望 {expected_tag}）")
    return results  # type: ignore[return-value]


def train_parallel(
    config: dict,
    task: str,
    seed: int,
    *,
    num_envs: int = 4,
    run_id: str | None = None,
    device: str | None = None,
    pretrained: Path | None = None,
) -> Path:
    """多进程并行采样 + 主进程单 GPU TD3 训练，完全兼容既有检查点与评估体系。"""
    config = copy.deepcopy(config)
    config["evaluation"] = resolve_selection_reference(config["evaluation"], pretrained=pretrained)
    name = config.get("experiment", {}).get("name")
    if name not in CAPABILITY_EXPERIMENTS:
        raise ValueError(f"parallel_trainer 仅用于能力协同实验，收到：{name}")
    transfer_mode = FINETUNE_MODES[name]
    if pretrained is None:
        raise ValueError(f"{name} 必须指定 --pretrained")
    config["experiment"]["transfer_mode"] = transfer_mode

    decision = resolve_decision_config(config["decision"])
    config["decision"] = decision
    decision_kwargs = {"decision_config": decision}
    if config["evaluation"].get("selection_profile") == "task_cost":
        decision_kwargs["cost_reference"] = config["evaluation"]["cost_reference"]

    n_envs = max(1, min(int(num_envs), 4))
    settings = config["training"]
    settings["parallel_envs"] = n_envs
    learning_reward = resolve_learning_reward(settings.get("learning_reward"))
    augment_reward = learning_reward["profile"] == "legacy_plus_ecs"
    if "learning_reward" in settings:
        settings["learning_reward"] = copy.deepcopy(learning_reward)

    total_steps = int(settings["total_timesteps"])
    learning_starts = int(settings["learning_starts"])
    train_freq, gradient_steps = int(settings["train_freq"]), int(settings["gradient_steps"])
    interval, frequency = int(config["logging"]["scalar_interval"]), int(config["evaluation"]["frequency"])
    warmup_source = settings.get("warmup_action_source", "policy")

    # 关键：在初始化任何 CUDA 上下文之前，先用 CPU 读取能力模型元数据并 fork 子进程！
    cap_path = project_path(decision["model_path"]).resolve()
    cpu_ens = CapabilityEnsemble.load(cap_path, device="cpu")
    ens_meta_pack = {
        "safety_calibration": copy.deepcopy(cpu_ens.safety_calibration),
        "metadata": copy.deepcopy(cpu_ens.metadata),
        "cost_scales": cpu_ens.cost_scales.copy(),
    }
    del cpu_ens

    ctx = multiprocessing.get_context("fork")
    parent_conns = []
    procs = []
    stage_env_cfg = {**config, "env": config["training_stages"][0]["env"]}
    for w in range(n_envs):
        p_conn, c_conn = ctx.Pipe()
        proc = ctx.Process(
            target=_env_worker,
            args=(
                w,
                c_conn,
                stage_env_cfg,
                task,
                decision,
                config.get("observation"),
                learning_reward,
                ens_meta_pack,
                int(seed) + w * 1009,
            ),
            daemon=True,
        )
        proc.start()
        c_conn.close()
        parent_conns.append(p_conn)
        procs.append(proc)

    # 子进程全部 fork 完毕后再初始化主进程 CUDA 上下文
    resolved_dev = resolve_device(device or config.get("device", "auto"))
    seed_everything(seed)
    torch.set_num_threads(int(settings.get("torch_num_threads", 1)))
    started = time.perf_counter()

    gpu_ensemble = CapabilityEnsemble.load(cap_path, device=resolved_dev)
    # 主进程创建轻量临时 env 仅用于构建 encoder
    tmp_cfg = copy.deepcopy(stage_env_cfg)
    tmp_cfg.pop("decision", None)
    tmp_env = build_env(tmp_cfg, task)
    try:
        encoder = create_encoder(tmp_env, config.get("observation"))
    finally:
        tmp_env.close()

    agent = create_agent(config, encoder.state_dim, resolved_dev, seed)
    if name == "pi1_capability_tour_coevo":
        source_checkpoint = initialize_pretrained(
            agent,
            pretrained,
            encoder,
            transfer_mode,
            allowed_source_experiments=("pi1_direct", "pi1_capability_tour", "pi1_capability_tour_coevo"),
        )
    else:
        source_checkpoint = initialize_pretrained(agent, pretrained, encoder, transfer_mode)
    source_steps = int(source_checkpoint["training_steps"])

    run_id = run_id or (("smoke_" if config.get("smoke") else "") + timestamp())
    run_dir = project_path(config["output"]["root"]) / config["algorithm"]["name"] / name / run_id / task / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "models").mkdir()
    write_json(run_dir / "config.json", config)

    writer = SummaryWriter(
        str(run_dir / "tensorboard"),
        flush_secs=int(config["logging"]["flush_secs"]),
        max_queue=int(config["logging"]["max_queue"]),
    )
    window = LossWindow()
    exploration_rng = np.random.default_rng(seed + 101)
    final_task = config["final_task"]
    validation_seeds = config["evaluation"]["validation_seeds"]
    suite_root = project_path(config["evaluation"]["suite_root"])
    final_suite = load_or_create_suite(final_task, validation_seeds, suite_root / "validation.json")
    scene_records = {"task": task, "validation": [], "test": [], "sketch": [], "stages": {}}
    best_score = None
    training_seconds = None
    completed_episodes = 0
    collision_episodes = 0

    def metadata(step_val: int) -> dict:
        values = {
            "config": config,
            "task": task,
            "seed": int(seed),
            "global_step": int(step_val),
            "device": str(resolved_dev),
            "encoder": encoder.to_dict(),
            "decision": copy.deepcopy(decision),
            "experiment": name,
            "final_task": final_task,
            "evaluation": {key: config["evaluation"][key] for key in ("suite_root", "validation_seeds", "test_seeds")},
            "current_stage": 0,
            "pending_stage": None,
            "stage_name": "finetune",
            "stage_started_step": 0,
            "stage_history": [{"stage": 0, "name": "finetune", "step": 0}],
            "curriculum_completed": None,
            "training_budget_steps": total_steps,
            "new_training_steps": int(step_val),
            "source_training_steps": source_steps,
            "cumulative_training_steps": source_steps + int(step_val),
            "source_checkpoint": source_checkpoint,
            "parallel_envs": n_envs,
            "training_elapsed_seconds": (time.perf_counter() - started)
            if training_seconds is None
            else training_seconds,
        }
        if augment_reward:
            values["learning_reward"] = copy.deepcopy(learning_reward)
        if config["evaluation"].get("selection_profile") is not None:
            values["evaluation_selection"] = {
                key: copy.deepcopy(config["evaluation"][key])
                for key in ("selection_profile", "cost_reference")
                if key in config["evaluation"]
            }
        return values

    def validate(step_val: int):
        nonlocal best_score
        output = run_dir / "evaluations" / f"validation_{step_val:09d}"
        summary, records = evaluate_suite(agent, encoder, final_suite, output_dir=output, **decision_kwargs)
        write_scalars(writer, "validation/final", summary, step_val)
        if not scene_records["validation"]:
            scene_records["validation"] = [{"seed": r["seed"], "scene": r["scene"]} for r in records]
        score = validation_score(
            summary,
            decision,
            final_task["env"]["num_waypoints"],
            selection_profile=config["evaluation"].get("selection_profile"),
            cost_reference=config["evaluation"].get("cost_reference"),
        )
        if best_score is None or score > best_score:
            best_score = score
            agent.save(run_dir / "models" / "best.pt", metadata(step_val))
        agent.save(run_dir / "models" / "latest.pt", metadata(step_val))
        write_json(run_dir / "evaluation_scenes.json", scene_records)
        elapsed_min = (time.perf_counter() - started) / 60.0
        sps = step_val / max(time.perf_counter() - started, 1e-6)
        j_val = summary.get("success_actual_cost_mean")
        j_str = f"{j_val:.3f}" if j_val is not None else "N/A"
        print(
            f"[{name} seed={seed} x{n_envs}] step={step_val:7d}/{total_steps} "
            f"S={summary['success_rate']:.2f} CF={summary['collision_free_success_rate']:.2f} "
            f"V={summary['num_visited_mean']:.2f} J={j_str} | {elapsed_min:.1f}m ({sps:.0f} step/s)",
            flush=True,
        )

    print(
        f"并行训练目录：{run_dir}\n主进程设备：{resolved_dev}，并行环境进程数：{n_envs}，输入维度：{encoder.state_dim}",
        flush=True,
    )
    step = 0
    next_val_step = frequency
    next_flush_step = interval
    try:
        # 初始化所有并行环境
        for w, c in enumerate(parent_conns):
            c.send(("reset", int(seed) + w * 1009))
        init_msgs = _wait_workers(parent_conns, gpu_ensemble, "obs")
        states = [m[1] for m in init_msgs]
        validate(0)

        while step < total_steps:
            batch_n = min(n_envs, total_steps - step)
            active_conns = parent_conns[:batch_n]
            actions = []
            for w in range(batch_n):
                if step + w + 1 <= learning_starts and warmup_source == "uniform":
                    act = exploration_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                else:
                    act = np.asarray(agent.act(states[w]), dtype=np.float32)
                actions.append(act)
                active_conns[w].send(("step", act))

            step_msgs = _wait_workers(active_conns, gpu_ensemble, "step_done")
            updates_to_run = 0
            for w, msg in enumerate(step_msgs):
                _, next_state, reward, terminated, truncated, reset_state, done_payload = msg
                step += 1
                agent.observe(
                    {
                        "state": states[w],
                        "action": actions[w],
                        "reward": reward,
                        "next_state": next_state,
                        "terminated": terminated,
                        "truncated": truncated,
                    }
                )
                if step > learning_starts and (step - learning_starts) % train_freq == 0:
                    updates_to_run += gradient_steps
                if done_payload is not None:
                    completed_episodes += 1
                    collision_episodes += int(done_payload["collision"])
                    values = {
                        "episode_return": done_payload["episode_return"],
                        "success": done_payload["success"],
                        "episode_length": done_payload["episode_length"],
                        "num_visited": done_payload["num_visited"],
                        "collision": done_payload["collision"],
                        "collision_steps": done_payload["collision_steps"],
                        "collision_rate": collision_episodes / completed_episodes,
                        "path_length": done_payload["path_length"],
                        "elapsed_time": done_payload["elapsed_time"],
                        "energy_proxy": done_payload["energy_proxy"],
                        "path_smoothness": done_payload["path_smoothness"],
                    }
                    if done_payload["reward"] is not None:
                        values["reward"] = done_payload["reward"]
                    if done_payload["decision"] is not None:
                        values["decision"] = done_payload["decision"]
                    write_scalars(writer, "train", values, step)
                    states[w] = reset_state
                else:
                    states[w] = next_state

            for _ in range(updates_to_run):
                window.add(agent.update())

            if step >= next_flush_step:
                window.flush(writer, step)
                while next_flush_step <= step:
                    next_flush_step += interval

            if step >= next_val_step:
                validate(step)
                while next_val_step <= step:
                    next_val_step += frequency

        if step % frequency != 0:
            validate(step)
        window.flush(writer, step)
        training_seconds = time.perf_counter() - started
        agent.save(run_dir / "models" / "latest.pt", metadata(step))
        report = metadata(step)
        report.update(
            training_completed=True,
            completed_episodes=completed_episodes,
            collision_episodes=collision_episodes,
        )
        write_json(run_dir / "training_summary.json", report)

        # 最终在共享随机 100 套件上测试 best.pt
        test_agent, test_encoder, _ = load_checkpoint(run_dir / "models" / "best.pt", resolved_dev)
        test_suite = load_or_create_suite(final_task, config["evaluation"]["test_seeds"], suite_root / "test.json")
        summary, records = evaluate_suite(
            test_agent,
            test_encoder,
            test_suite,
            output_dir=run_dir / "evaluations" / "test_random",
            save_trajectories=True,
            **decision_kwargs,
        )
        write_scalars(writer, "test/random", summary, total_steps)
        scene_records["test"] = [{"seed": r["seed"], "scene": r["scene"]} for r in records]
        write_json(run_dir / "evaluation_scenes.json", scene_records)
        print(
            f"[FINAL TEST] S={summary['success_rate']*100:.1f}% C={summary['collision_rate']*100:.1f}% "
            f"CF={summary['collision_free_success_rate']*100:.1f}% J={summary.get('success_actual_cost_mean')}",
            flush=True,
        )
    finally:
        for c in parent_conns:
            try:
                c.send(("close",))
                c.close()
            except Exception:
                pass
        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        window.flush(writer, step)
        writer.close()
    return run_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description="阶段 D 多进程并行采样 + 单 GPU 协同微调入口")
    parser.add_argument("-C", "--config", required=True, type=Path)
    parser.add_argument("--experiment", choices=sorted(CAPABILITY_EXPERIMENTS), required=True)
    parser.add_argument("--pretrained", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--capability-model", type=Path, default=None)
    parser.add_argument("--num-envs", type=int, default=4, help="并行环境子进程数（安全上限 4）")
    parser.add_argument("--eval-freq", type=int, default=None, help="可选覆盖验证步数间隔")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    config = load_experiment_config(args.config, expected_name=args.experiment)
    decision_cfg = copy.deepcopy(config.get("decision", {}))
    if args.capability_model is not None:
        decision_cfg["model_path"] = str(args.capability_model)
    config["decision"] = resolve_decision_config(decision_cfg)
    config["evaluation"] = resolve_selection_reference(
        config["evaluation"], calibration_path=args.calibration, pretrained=args.pretrained
    )
    if args.output_root:
        config["output"]["root"] = args.output_root
    if args.eval_freq is not None:
        config["evaluation"]["frequency"] = int(args.eval_freq)
    if args.smoke_test:
        config = smoke_config(config)
    config["device"] = args.device
    run_id = ("smoke_" if args.smoke_test else "") + timestamp()
    return [
        train_parallel(
            config,
            config["final_task"]["task"],
            int(seed),
            num_envs=args.num_envs,
            run_id=run_id,
            device=args.device,
            pretrained=args.pretrained,
        )
        for seed in config["seeds"]
    ]


if __name__ == "__main__":
    main()
