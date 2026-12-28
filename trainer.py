"""所有基线共用的训练入口；评估回合由 evaluator.py 实现。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from Env.rewards import compute_learning_reward, resolve_learning_reward
from Env.vec_env import _extract_selector_provenance
from evaluator import evaluate, evaluate_suite
from experiments.configuration import FINETUNE_MODES, HEURISTIC_EXPERIMENTS, resolve_selection_reference
from experiments.scoring import resolve_cost_reference, success_cost
from experiments.scenes import load_or_create_suite, load_verified_suite
from runtime import (build_env, create_agent, create_encoder, initialize_pretrained,
                     load_config, load_checkpoint, project_path,
                     resolve_decision_config, resolve_device, seed_everything, smoke_config, timestamp,
                     write_json, write_scalars)


class LossWindow:
    """在原设备累计已分离的损失，仅到记录时才发生 CPU 数值读取。"""

    def __init__(self):
        self.totals, self.counts = {}, {}
        self.last_flushed_means = {}

    def add(self, values):
        for key, value in values.items():
            value = value.detach() if isinstance(value, torch.Tensor) else torch.tensor(float(value))
            if key in self.totals:
                self.totals[key] += value
            else:
                self.totals[key] = value.clone()
                self.counts[key] = 0
            self.counts[key] += 1

    def snapshot_means(self):
        """只读返回当前累计（或最近一次刷新）的标量均值，不清空累计器。"""
        if self.totals:
            out = {}
            for key, total in self.totals.items():
                val = total / self.counts[key]
                out[key.removesuffix("_loss")] = float(val.detach().cpu().item()) if isinstance(val, torch.Tensor) else float(val)
            return out
        return copy.deepcopy(self.last_flushed_means)

    def flush(self, writer, step):
        # 两类损失按各自实际更新次数取均值，Actor 未更新时不会填零。
        if self.totals:
            means = {key.removesuffix("_loss"): total / self.counts[key]
                     for key, total in self.totals.items()}
            self.last_flushed_means = {
                k: float(v.detach().cpu().item()) if isinstance(v, torch.Tensor) else float(v)
                for k, v in means.items()
            }
            write_scalars(writer, "loss", means, step)
            self.totals.clear()
            self.counts.clear()


def validation_score(summary, decision_config=None, num_waypoints=None, *,
                     selection_profile=None, cost_reference=None):
    """模型选择只依赖已约定的环境指标，不混入失败短航程。"""
    if selection_profile == "collision_free_success":
        length = summary["success_path_length_mean"]
        visit_ratio = (
            summary["num_visited_mean"] / max(1, int(num_waypoints))
            if num_waypoints and int(num_waypoints) > 0
            else 0.0
        )
        return (
            summary["collision_free_success_rate"],
            summary["success_rate"],
            visit_ratio,
            -float(length) if length is not None else -float("inf"),
        )
    if selection_profile == "single_leg":
        length = summary["success_path_length_mean"]
        return (summary["success_rate"], summary["collision_free_success_rate"],
                -float(length) if length is not None else -float("inf"))
    if selection_profile == "task_cost":
        cost = success_cost(summary, resolve_cost_reference(cost_reference))
        return (summary["success_rate"], summary["collision_free_success_rate"],
                summary["num_visited_mean"] / max(1, int(num_waypoints or 0)),
                -cost if cost is not None else -float("inf"))
    if selection_profile is not None:
        raise ValueError("未知选模profile")
    if decision_config and decision_config.get("strategy") in ("cost_greedy", "cost_tour"):
        metrics = ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")
        means = [summary[f"success_{key}_mean"] for key in metrics]
        cost = (float(np.dot(np.asarray(decision_config["weights"]),
                             np.asarray(means, dtype=float) /
                             np.asarray(decision_config["calibration"]["scales"])))
                if all(value is not None for value in means) else float("inf"))
        return (summary["success_rate"], summary["collision_free_success_rate"],
                summary["num_visited_mean"] / max(1, int(num_waypoints or 0)), -cost)
    length = summary["success_path_length_mean"]
    return (summary["success_rate"], summary["num_visited_mean"],
            -float(length) if length is not None else -float("inf"))


class TrainingSchedule:
    """只预约一级晋升；调用方仅在回合边界执行，预算末不启动新阶段。"""

    def __init__(self, stages, threshold=None):
        if not stages or (threshold is not None and not 0 <= threshold <= 1):
            raise ValueError("训练阶段不得为空，课程阈值须位于 [0,1]")
        self.stages = copy.deepcopy(stages)
        self.threshold = threshold
        self.current_stage = 0
        self.pending_stage = None
        self.stage_started_step = 0

    def consider(self, success_rate, step, total_steps):
        if (self.threshold is None or step <= 0 or step >= total_steps
                or self.pending_stage is not None or self.current_stage == len(self.stages) - 1):
            return False
        if success_rate >= self.threshold:
            self.pending_stage = self.current_stage + 1
            return True
        return False

    def consider_step(self, step, total_steps):
        if (step <= 0 or step >= total_steps
                or self.pending_stage is not None or self.current_stage == len(self.stages) - 1):
            return False
        switch_step = self.stages[self.current_stage].get("advance_at_step")
        if switch_step is not None and step >= int(switch_step):
            self.pending_stage = self.current_stage + 1
            return True
        return False

    def advance(self, step, total_steps):
        if self.pending_stage is None or step >= total_steps:
            return False
        self.current_stage = self.pending_stage
        self.pending_stage = None
        self.stage_started_step = step
        return True


def _sha256_file(path):
    """流式计算文件 SHA256，供分支断点续训与决策模型加载核验使用。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _encode_py_rng_state(state):
    """将 random.getstate() 转为可被 torch.load(weights_only=True) 安全读取的基本类型。"""
    version, internal, gauss = state
    return [int(version), [int(x) for x in internal], None if gauss is None else float(gauss)]


def _decode_py_rng_state(encoded):
    version, internal, gauss = encoded
    return (int(version), tuple(int(x) for x in internal), None if gauss is None else float(gauss))


def _encode_np_rng_state(state):
    """将 np.random.get_state() 转为可被 torch.load(weights_only=True) 安全读取的基本类型。"""
    algo, keys, pos, has_gauss, cached_gaussian = state
    return [str(algo), [int(x) for x in keys.tolist()], int(pos), int(has_gauss), float(cached_gaussian)]


def _decode_np_rng_state(encoded):
    algo, keys, pos, has_gauss, cached_gaussian = encoded
    return (str(algo), np.asarray(keys, dtype=np.uint32), int(pos), int(has_gauss), float(cached_gaussian))


def _verify_worker_decision_provenance(worker_provenance, decision):
    """核验全部采样环境实际加载的决策器策略与能力模型 SHA256 与配置一致。"""
    exp_strategy = None if not decision else decision.get("strategy", "nearest")
    if exp_strategy in (None, "nearest"):
        for prov in worker_provenance:
            if prov.get("decision_strategy") is not None:
                raise RuntimeError(f"预期环境内置最近邻（target_selector=None），但采样环境加载了 {prov}")
        return
    exp_model_raw = decision.get("model_path")
    exp_model_path = str(project_path(exp_model_raw).resolve()) if exp_model_raw else None
    exp_model_sha = _sha256_file(exp_model_path) if exp_model_path else None
    for idx, prov in enumerate(worker_provenance):
        if prov.get("decision_strategy") != exp_strategy:
            raise RuntimeError(
                f"worker[{idx}] 决策策略失配：{prov.get('decision_strategy')!r} != {exp_strategy!r}"
            )
        if exp_model_path is not None:
            if prov.get("decision_model_path") != exp_model_path or prov.get("decision_model_sha256") != exp_model_sha:
                raise RuntimeError(
                    f"worker[{idx}] 实际加载的能力模型与配置不一致："
                    f"got=({prov.get('decision_model_path')}, {prov.get('decision_model_sha256')}) "
                    f"vs exp=({exp_model_path}, {exp_model_sha})"
                )


def train(config, task, seed, *, run_id=None, device=None, pretrained=None,
          save_resume_state=False, resume_from=None, resume_path_mapper=None,
          diagnostic_snapshot_every=None, snapshot_callback=None, coevolution_hook=None,
          diagnostic_eval_steps=None):
    """共用单次训练循环；实验差异由阶段、观测和验证套件表达。"""
    config = copy.deepcopy(config)
    config["evaluation"] = resolve_selection_reference(config["evaluation"], pretrained=pretrained)
    name = config.get("experiment", {}).get("name")
    transfer_mode = FINETUNE_MODES.get(name)
    if resume_from is not None:
        if pretrained is not None:
            raise ValueError("resume_from 与 pretrained 不得同时指定，防止在续训分支上重复初始化预训练权重")
        if transfer_mode is not None:
            if config["experiment"].get("transfer_mode", transfer_mode) != transfer_mode:
                raise ValueError("微调迁移模式与实验入口不一致")
            config["experiment"]["transfer_mode"] = transfer_mode
    else:
        if transfer_mode is not None:
            if pretrained is None:
                raise ValueError(f"{name} 必须指定 --pretrained，只执行完整任务微调")
            if config["experiment"].get("transfer_mode", transfer_mode) != transfer_mode:
                raise ValueError("微调迁移模式与实验入口不一致")
            config["experiment"]["transfer_mode"] = transfer_mode
        if pretrained is not None and transfer_mode is None:
            raise ValueError("只有微调实验接受预训练模型")
    if name in HEURISTIC_EXPERIMENTS:
        config["decision"] = resolve_decision_config(config.get("decision"), pretrained=pretrained)
        if config["decision"]["strategy"] != HEURISTIC_EXPERIMENTS[name]:
            raise ValueError("实验与决策策略不一致")
    decision = config.get("decision")
    # 支持训练期与周期验证期显式分离决策器（缺省严格回落至 decision，保持既有调用 100% 等价）
    validation_decision = config["validation_decision"] if "validation_decision" in config else decision
    decision_kwargs = {"decision_config": validation_decision} if validation_decision else {}
    if config["evaluation"].get("selection_profile") == "task_cost":
        decision_kwargs["cost_reference"] = config["evaluation"]["cost_reference"]
    device = resolve_device(device or config.get("device", "auto"))
    seed_everything(seed)
    started = time.perf_counter()
    settings = config["training"]
    learning_reward = resolve_learning_reward(settings.get("learning_reward"))
    augment_reward = (
        learning_reward["profile"] == "legacy_plus_ecs"
        or learning_reward.get("sustained_collision_penalty") is not None
        or float(learning_reward.get("damage_coefficient", 0.0)) > 0.0
    )
    if "learning_reward" in settings:
        settings["learning_reward"] = copy.deepcopy(learning_reward)
    torch.set_num_threads(int(settings.get("torch_num_threads", 1)))
    total_steps = int(settings["total_timesteps"])
    learning_starts = int(settings["learning_starts"])
    train_freq, gradient_steps = int(settings["train_freq"]), int(settings["gradient_steps"])
    num_envs = int(settings.get("num_envs", 1))
    interval, frequency = int(config["logging"]["scalar_interval"]), int(config["evaluation"]["frequency"])
    if min(total_steps, train_freq, gradient_steps, num_envs, interval, frequency) <= 0 or learning_starts < 0:
        raise ValueError("训练步数、并行环境数、更新与记录频率须为正数，预热步数不得为负")
    warmup_source = settings.get("warmup_action_source", "uniform")
    if warmup_source not in ("uniform", "policy"):
        raise ValueError("预热动作来源必须为 uniform 或 policy")
    if transfer_mode is not None and warmup_source != "policy":
        raise ValueError("微调收集期必须使用迁移策略，而非均匀随机动作")
    stages = config.get("training_stages", [{"name": "training", "task": task, "env": config["env"]}])
    schedule = TrainingSchedule(stages, config.get("curriculum", {}).get("threshold"))
    run_id = run_id or (("smoke_" if config.get("smoke") else "") + timestamp())
    root = project_path(config["output"]["root"]) / config["algorithm"]["name"]
    if name:
        root = root / name
    run_dir = root / run_id / task / f"seed_{seed}"

    def stage_env():
        stage = schedule.stages[schedule.current_stage]
        return build_env({**config, "env": stage["env"]}, stage["task"])

    env = stage_env()
    initial_num_waypoints = int(env.num_waypoints)
    encoder = create_encoder(env, config.get("observation"))
    agent = create_agent(config, encoder.state_dim, device, seed)
    vec_env = None
    resume_source = None
    resume_rng_payload = None
    start_step = 0
    if resume_from is not None:
        resume_from_path = project_path(resume_from)
        if resume_from_path.is_symlink():
            raise RuntimeError(f"续训来源目录不得为符号链接：{resume_from_path}")
        resume_run_dir = resume_from_path.resolve()
        resume_state_dir = resume_run_dir / "resume_state"
        trainer_state_path = resume_state_dir / "trainer_state.pt"
        if resume_state_dir.is_symlink() or trainer_state_path.is_symlink() or not trainer_state_path.is_file():
            raise FileNotFoundError(f"缺少或非法分支续训状态文件：{trainer_state_path}")
        rstate = torch.load(trainer_state_path, map_location="cpu", weights_only=True)
        if int(rstate.get("format_version", -1)) != 1:
            raise ValueError(f"不支持的续训状态版本：{rstate.get('format_version')!r}")
        expected_local_ckpt = resume_run_dir / "models" / "latest.pt"
        if (resume_run_dir / "models").is_symlink() or expected_local_ckpt.is_symlink():
            raise RuntimeError(f"续训检查点路径包含非法符号链接：{expected_local_ckpt}")
        expected_local_ckpt = expected_local_ckpt.resolve()
        raw_ckpt_str = str(rstate["checkpoint_path"])
        migration_audit = None
        if resume_path_mapper is not None:
            from experiments.coevo_benchmark.input_migration import RestrictedPathMapper

            mapper = RestrictedPathMapper.from_dict(resume_path_mapper)
            ts_rel = trainer_state_path.resolve().relative_to(mapper.mapped_root).as_posix()
            mapper.resolve_relpath(ts_rel, expect_file=True, verify_hash=True)
            expected_ckpt_rel = resume_path_mapper.get("expected_checkpoint_relpath")
            if expected_ckpt_rel is None:
                expected_ckpt_rel = expected_local_ckpt.relative_to(mapper.mapped_root).as_posix()
            ckpt_path = mapper.map_path(
                raw_ckpt_str,
                expected_relpath=expected_ckpt_rel,
                expect_file=True,
                verify_hash=True,
            )
            migration_audit = {
                "original_checkpoint_path": raw_ckpt_str,
                "mapped_checkpoint_path": str(ckpt_path),
                "expected_checkpoint_relpath": expected_ckpt_rel,
                "trainer_state_relpath": ts_rel,
                "original_root": mapper.original_root.as_posix(),
                "mapped_root": str(mapper.mapped_root),
                "input_id": mapper.input_id,
                "manifest_sha256": mapper.manifest_sha256,
            }
        else:
            mapper = None
            ckpt_path = Path(raw_ckpt_str)
            if ckpt_path.is_symlink() or not ckpt_path.is_file():
                raise FileNotFoundError(f"续训检查点不存在或为符号链接：{ckpt_path}")
        if ckpt_path.resolve() != expected_local_ckpt:
            raise RuntimeError(
                f"续训检查点必须位于来源目录内的 models/latest.pt：{ckpt_path.resolve()} != {expected_local_ckpt}"
            )
        if _sha256_file(ckpt_path) != str(rstate["checkpoint_sha256"]):
            raise RuntimeError(f"续训检查点 SHA256 校验失败：{ckpt_path}")
        agent_state = rstate["agent_state"]
        if bool(agent_state.get("has_buffer", False)):
            buf_path = resume_state_dir / str(agent_state["buffer_file"])
            if buf_path.is_symlink() or not buf_path.is_file():
                raise FileNotFoundError(f"续训回放池文件不存在或为符号链接：{buf_path}")
            if mapper is not None:
                buf_rel = buf_path.resolve().relative_to(mapper.mapped_root).as_posix()
                mapper.resolve_relpath(buf_rel, expect_file=True, verify_hash=True)
                migration_audit["buffer_relpath"] = buf_rel
            if _sha256_file(buf_path) != str(rstate["buffer_npz_sha256"]):
                raise RuntimeError(f"续训回放池 SHA256 校验失败：{buf_path}")
        expected_algo_cfg = copy.deepcopy(agent.config)
        loaded_meta = agent.load(ckpt_path)
        if loaded_meta.get("encoder") != encoder.to_dict():
            raise ValueError("续训检查点的观测编码器配置与当前环境不一致")
        if agent.config != expected_algo_cfg:
            raise ValueError(f"续训检查点算法超参与当前配置不一致：{agent.config} != {expected_algo_cfg}")
        start_step = int(rstate["step"])
        if int(loaded_meta.get("seed", -999)) != int(seed):
            raise ValueError(f"续训检查点 seed={loaded_meta.get('seed')} 与当前 seed={seed} 不一致")
        if str(loaded_meta.get("task", "")) != str(task):
            raise ValueError(f"续训检查点 task={loaded_meta.get('task')!r} 与当前 task={task!r} 不一致")
        if loaded_meta.get("experiment") != name:
            raise ValueError(
                f"续训检查点 experiment={loaded_meta.get('experiment')!r} 与当前 experiment={name!r} 不一致"
            )
        if int(loaded_meta.get("global_step", -1)) != start_step:
            raise ValueError(
                f"续训检查点 global_step={loaded_meta.get('global_step')} 与 trainer_state step={start_step} 不一致"
            )
        if int(agent.update_count) != int(rstate["update_count"]):
            raise ValueError(
                f"续训检查点 update_count={agent.update_count} 与 trainer_state={rstate['update_count']} 不一致"
            )
        if "critic_update_count" in rstate and hasattr(agent, "critic_update_count"):
            if int(agent.critic_update_count) != int(rstate["critic_update_count"]):
                raise ValueError(
                    f"续训检查点 critic_update_count={agent.critic_update_count} 与 trainer_state={rstate['critic_update_count']} 不一致"
                )
        if "actor_update_count" in rstate and hasattr(agent, "actor_update_count"):
            if int(agent.actor_update_count) != int(rstate["actor_update_count"]):
                raise ValueError(
                    f"续训检查点 actor_update_count={agent.actor_update_count} 与 trainer_state={rstate['actor_update_count']} 不一致"
                )
        loaded_train_cfg = (loaded_meta.get("config") or {}).get("training") or {}
        loaded_reward = resolve_learning_reward(loaded_train_cfg.get("learning_reward"))
        if loaded_reward != learning_reward:
            raise ValueError(f"续训来源 learning_reward 与当前配置不一致：{loaded_reward} != {learning_reward}")
        for key_t, default_v, cur_val in (
            ("learning_starts", None, learning_starts),
            ("train_freq", None, train_freq),
            ("gradient_steps", None, gradient_steps),
            ("num_envs", 1, num_envs),
            ("warmup_action_source", "uniform", warmup_source),
        ):
            loaded_v = loaded_train_cfg.get(key_t, default_v)
            if loaded_v != cur_val:
                raise ValueError(
                    f"续训来源 training.{key_t}={loaded_v!r} 与当前 {cur_val!r} 不一致"
                )
        agent.load_training_state(resume_state_dir, agent_state)
        if not (0 < start_step < total_steps):
            raise ValueError(f"续训起点步数 start_step={start_step} 必须严格位于 (0, {total_steps}) 内")
        expected_buf_size = min(start_step, int(agent.config["buffer_size"]))
        if agent.buffer is None or len(agent.buffer) != expected_buf_size:
            got_bs = 0 if agent.buffer is None else len(agent.buffer)
            raise ValueError(f"续训回放池大小异常：got={got_bs} != expected={expected_buf_size}")
        source_checkpoint = copy.deepcopy(rstate.get("source_checkpoint"))
        source_steps = int(rstate.get("source_steps", 0))
        resume_source = {
            "resume_run_dir": str(resume_run_dir),
            "checkpoint_path": str(ckpt_path.resolve()),
            "checkpoint_sha256": str(rstate["checkpoint_sha256"]),
            "buffer_npz_sha256": rstate.get("buffer_npz_sha256"),
            "resumed_from_step": int(start_step),
            "resumed_from_update_count": int(agent.update_count),
            "resumed_buffer_size": int(len(agent.buffer)) if agent.buffer is not None else 0,
            "env_base_seed": int(settings.get("env_seed_override", seed)),
        }
        if migration_audit is not None:
            resume_source["path_migration"] = migration_audit
        resume_rng_payload = rstate
    elif pretrained is not None:
        if name == "pi1_capability_tour_coevo":
            source_checkpoint = initialize_pretrained(
                agent, pretrained, encoder, transfer_mode,
                allowed_source_experiments=("pi1_direct", "pi1_capability_tour", "pi1_capability_tour_coevo"))
        else:
            source_checkpoint = initialize_pretrained(agent, pretrained, encoder, transfer_mode)
        source_steps = 0 if source_checkpoint is None else source_checkpoint["training_steps"]
    else:
        source_checkpoint = None
        source_steps = 0
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "models").mkdir()
    write_json(run_dir / "config.json", config)
    writer = SummaryWriter(str(run_dir / "tensorboard"),
                           flush_secs=int(config["logging"]["flush_secs"]),
                           max_queue=int(config["logging"]["max_queue"]))
    window = LossWindow()
    exploration_rng = np.random.default_rng(seed + 101)
    validation_seeds = config["evaluation"]["validation_seeds"]
    if not validation_seeds:
        raise ValueError("validation_seeds 不得为空")
    test_seeds_cfg = config["evaluation"].get("test_seeds") or []
    overlap_vt = sorted({int(s) for s in validation_seeds} & {int(s) for s in test_seeds_cfg})
    if overlap_vt:
        raise ValueError(f"validation_seeds 与 test_seeds 不得重叠：{overlap_vt[:5]}")
    final_task = config.get("final_task")
    final_suite, eval_env = None, None
    stage_suites = {}
    scene_records = {"task": task, "validation": [], "test": [], "sketch": [], "stages": {}}
    stage_history = [{"stage": 0, "name": stages[0]["name"], "step": 0}]
    best_score = None
    last_validated_step = -1
    training_seconds = None
    completed_episodes = collision_episodes = 0
    worker_provenance = []
    diag_eval_steps_sorted = sorted({int(s) for s in diagnostic_eval_steps}) if diagnostic_eval_steps else []
    diag_eval_steps_set = set(diag_eval_steps_sorted)
    diag_eval_recorded: set[int] = set()
    adaptation_diag_records: list[dict] = []
    if resume_rng_payload is not None:
        exploration_rng.bit_generator.state = copy.deepcopy(resume_rng_payload["trainer_exploration_rng_state"])
        completed_episodes = int(resume_rng_payload.get("completed_episodes", 0))
        collision_episodes = int(resume_rng_payload.get("collision_episodes", 0))
        last_validated_step = int(resume_rng_payload.get("last_validated_step", -1))
        stage_history = copy.deepcopy(resume_rng_payload.get("stage_history", stage_history))
        schedule.current_stage = int(resume_rng_payload.get("current_stage", 0))
        schedule.pending_stage = resume_rng_payload.get("pending_stage")
        schedule.stage_started_step = int(resume_rng_payload.get("stage_started_step", 0))

    def metadata(step):
        values = {"config": config, "task": task, "seed": int(seed), "global_step": int(step),
                  "device": str(device), "encoder": encoder.to_dict()}
        if augment_reward:
            values["learning_reward"] = copy.deepcopy(learning_reward)
        if decision:
            values["decision"] = copy.deepcopy(decision)
        if "validation_decision" in config:
            values["validation_decision"] = copy.deepcopy(validation_decision)
        if config.get("evaluation_decision"):
            values["evaluation_decision"] = copy.deepcopy(config["evaluation_decision"])
        if config["evaluation"].get("selection_profile") is not None:
            values["evaluation_selection"] = {key: copy.deepcopy(config["evaluation"][key])
                for key in ("selection_profile", "cost_reference") if key in config["evaluation"]}
        if name:
            eval_meta = {key: config["evaluation"][key] for key in
                         ("suite_root", "validation_seeds", "test_seeds",
                          "validation_suite_path", "test_suite_path")
                         if key in config["evaluation"]}
            values.update(experiment=name, final_task=final_task,
                          evaluation=eval_meta,
                          current_stage=schedule.current_stage, pending_stage=schedule.pending_stage,
                          stage_name=stages[schedule.current_stage]["name"],
                          stage_started_step=schedule.stage_started_step, stage_history=stage_history,
                          curriculum_completed=(schedule.current_stage == len(stages) - 1)
                                               if name == "pi2_curriculum" else None,
                          training_budget_steps=total_steps, new_training_steps=int(step),
                          source_training_steps=source_steps, cumulative_training_steps=source_steps + int(step),
                          source_checkpoint=source_checkpoint,
                          training_elapsed_seconds=(time.perf_counter() - started)
                                                   if training_seconds is None else training_seconds)
        if resume_source is not None:
            values["resume_source"] = copy.deepcopy(resume_source)
            values["branch_new_steps"] = int(step) - int(start_step)
        if worker_provenance:
            values["worker_provenance"] = copy.deepcopy(worker_provenance)
        return values

    def validate(step):
        nonlocal best_score, last_validated_step
        last_validated_step = int(step)
        output = run_dir / "evaluations" / f"validation_{step:09d}"
        cur_dec_kwargs = copy.deepcopy(decision_kwargs)
        if coevolution_hook is not None and hasattr(coevolution_hook, "validation_decision_config"):
            ov = coevolution_hook.validation_decision_config(validation_decision)
            if ov is not None:
                cur_dec_kwargs["decision_config"] = ov
        if name:
            summary, records = evaluate_suite(agent, encoder, final_suite, output_dir=output,
                                              **cur_dec_kwargs)
            write_scalars(writer, "validation/final", summary, step)
        else:
            summary, records = evaluate(agent, eval_env, encoder, validation_seeds, output_dir=output)
            write_scalars(writer, "validation/random", summary, step)
        if not scene_records["validation"]:
            scene_records["validation"] = [{"seed": r["seed"], "scene": r["scene"]} for r in records]
        if schedule.threshold is not None:
            index = schedule.current_stage
            stage = stages[index]
            if stage["task"] == final_task["task"] and stage["env"] == final_task["env"]:
                stage_summary = summary
            else:
                if index not in stage_suites:
                    path = project_path(config["evaluation"]["suite_root"]) / "stages" / f"{index}.json"
                    stage_suites[index] = load_or_create_suite(stage, validation_seeds, path)
                    scene_records["stages"][str(index)] = stage_suites[index]
                stage_summary, _ = evaluate_suite(agent, encoder, stage_suites[index],
                    output_dir=run_dir / "evaluations" / f"stage_{index}_{step:09d}", **cur_dec_kwargs)
            write_scalars(writer, f"validation/stage_{index}", stage_summary, step)
            if schedule.consider(stage_summary["success_rate"], step, total_steps):
                print(f"课程达标：stage={index}，将在当前回合结束后进入 {schedule.pending_stage}", flush=True)
        score = validation_score(summary, validation_decision, final_task["env"]["num_waypoints"]
                                 if final_task is not None else initial_num_waypoints,
                                 selection_profile=config["evaluation"].get("selection_profile"),
                                 cost_reference=config["evaluation"].get("cost_reference"))
        if best_score is None or score > best_score:
            best_score = score
            agent.save(run_dir / "models" / "best.pt", metadata(step))
        agent.save(run_dir / "models" / "latest.pt", metadata(step))
        write_json(run_dir / "evaluation_scenes.json", scene_records)
        cf_sr = summary.get("collision_free_success_rate", 0.0)
        par_r = summary.get("paralysis_rate", 0.0)
        print(f"[{name or task} seed={seed}] step={step} stage={schedule.current_stage} "
              f"success={summary['success_rate']:.3f} cf_sr={cf_sr:.3f} par={par_r:.3f} "
              f"visited={summary['num_visited_mean']:.2f}", flush=True)
        if int(step) in diag_eval_steps_set and int(step) not in diag_eval_recorded:
            diag_eval_recorded.add(int(step))
            diag_rec = {
                "step": int(step),
                "reused_regular_validation": True,
                "pending_updates": 0,
                "update_count": int(agent.update_count),
                "summary": copy.deepcopy(summary),
                "telemetry": window.snapshot_means(),
            }
            if hasattr(agent, "critic_update_count"):
                diag_rec["critic_update_count"] = int(agent.critic_update_count)
            if hasattr(agent, "actor_update_count"):
                diag_rec["actor_update_count"] = int(agent.actor_update_count)
            adaptation_diag_records.append(diag_rec)
            write_json(run_dir / "adaptation_diagnostics" / f"diag_step_{int(step):09d}.json", diag_rec)

    def _run_isolated_diagnostic_eval(diag_step, *, pending_updates_count=0):
        """额外适应期诊断检查：严格隔离执行，不提前 flush pending_updates，不改动任何 RNG、best.pt 或选模状态。"""
        py_state = random.getstate()
        np_state = np.random.get_state()
        cpu_state = torch.random.get_rng_state().clone()
        cuda_state = (
            torch.cuda.get_rng_state(device=device).clone()
            if device.type == "cuda" and torch.cuda.is_available()
            else None
        )
        agent_rng_before = (
            agent.rng.get_state().detach().cpu().clone()
            if hasattr(agent, "rng") and isinstance(agent.rng, torch.Generator)
            else None
        )
        cur_dec_kwargs = copy.deepcopy(decision_kwargs)
        if coevolution_hook is not None and hasattr(coevolution_hook, "validation_decision_config"):
            ov = coevolution_hook.validation_decision_config(validation_decision)
            if ov is not None:
                cur_dec_kwargs["decision_config"] = ov
        try:
            if name:
                summary, _ = evaluate_suite(agent, encoder, final_suite, output_dir=None, **cur_dec_kwargs)
            else:
                summary, _ = evaluate(agent, eval_env, encoder, validation_seeds, output_dir=None)
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.random.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, device=device)
        if agent_rng_before is not None:
            agent_rng_after = agent.rng.get_state().detach().cpu()
            if not torch.equal(agent_rng_before, agent_rng_after):
                raise RuntimeError(f"适应期隔离诊断意外修改了策略独立 RNG（step={diag_step}）")
        diag_eval_recorded.add(int(diag_step))
        diag_rec = {
            "step": int(diag_step),
            "reused_regular_validation": False,
            "pending_updates": int(pending_updates_count),
            "update_count": int(agent.update_count),
            "summary": copy.deepcopy(summary),
            "telemetry": window.snapshot_means(),
        }
        if hasattr(agent, "critic_update_count"):
            diag_rec["critic_update_count"] = int(agent.critic_update_count)
        if hasattr(agent, "actor_update_count"):
            diag_rec["actor_update_count"] = int(agent.actor_update_count)
        adaptation_diag_records.append(diag_rec)
        write_json(run_dir / "adaptation_diagnostics" / f"diag_step_{int(diag_step):09d}.json", diag_rec)
        print(
            f"[Diag:{name or task} seed={seed}] step={diag_step} isolated=True "
            f"cf_sr={summary.get('collision_free_success_rate', 0.0):.3f} "
            f"cr={summary.get('collision_rate', 0.0):.3f} "
            f"dmg={summary.get('damage_mean', 0.0):.4f} "
            f"pending={pending_updates_count}",
            flush=True,
        )

    print(f"训练目录：{run_dir}\n实际设备：{device}，输入维度：{encoder.state_dim}，并行环境：{num_envs}", flush=True)
    step = start_step
    done = False
    env_base_seed = int(settings.get("env_seed_override", seed))
    try:
        if name:
            suite_root = project_path(config["evaluation"]["suite_root"])
            val_suite_path = config["evaluation"].get("validation_suite_path")
            if val_suite_path:
                final_suite = load_verified_suite(
                    val_suite_path,
                    final_task["task"],
                    validation_seeds,
                    expected_env=final_task.get("env"),
                )
            else:
                final_suite = load_or_create_suite(final_task, validation_seeds, suite_root / "validation.json")
        else:
            eval_env = build_env(config, task)
            if config["evaluation"].get("include_sketch", True):
                sketch_env = build_env(config, task, scene="sketch")
                try:
                    encoder.validate_env(sketch_env)
                finally:
                    sketch_env.close()

        def _restore_global_rng_if_resumed():
            if resume_rng_payload is None:
                return
            random.setstate(_decode_py_rng_state(resume_rng_payload["py_rng_state"]))
            np.random.set_state(_decode_np_rng_state(resume_rng_payload["np_rng_state"]))
            torch.random.set_rng_state(resume_rng_payload["torch_cpu_rng_state"].clone())
            if device.type == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA 续训要求可用 CUDA 设备，当前不可用")
                cuda_rng_state = resume_rng_payload.get("torch_cuda_rng_state")
                if cuda_rng_state is None:
                    raise RuntimeError("CUDA 续训缺少 torch_cuda_rng_state，禁止静默重置 RNG")
                try:
                    torch.cuda.set_rng_state(cuda_rng_state.clone(), device=device)
                except Exception as exc:
                    raise RuntimeError(
                        f"CUDA RNG 状态恢复失败（禁止静默重置，请先排查 PyTorch/CUDA 兼容性）：{exc}"
                    ) from exc

        snap_every = int(diagnostic_snapshot_every) if diagnostic_snapshot_every else 0
        if diagnostic_snapshot_every is not None and snap_every <= 0:
            raise ValueError(f"diagnostic_snapshot_every 必须为正整数：{diagnostic_snapshot_every}")
        saved_snapshot_dirs = []

        def _save_diagnostic_snapshot(snap_step, pending_updates_count=0):
            """每 N 步原子落盘诊断快照（禁止因快照额外 flush pending_updates，严格保持原异步调度不变）。"""
            import os as _os
            import shutil as _shutil

            snaps_root = run_dir / "snapshots"
            snaps_root.mkdir(parents=True, exist_ok=True)
            final_dir = snaps_root / f"step_{int(snap_step):09d}"
            tmp_dir = snaps_root / f".step_{int(snap_step):09d}.tmp_{_os.getpid()}"
            if tmp_dir.exists():
                _shutil.rmtree(tmp_dir)
            try:
                (tmp_dir / "models").mkdir(parents=True, exist_ok=True)
                snap_ckpt = tmp_dir / "models" / "latest.pt"
                agent.save(snap_ckpt, metadata(snap_step))
                snap_rstate_dir = tmp_dir / "resume_state"
                snap_agent_state = agent.save_training_state(snap_rstate_dir)
                snap_buf_sha = (
                    _sha256_file(snap_rstate_dir / str(snap_agent_state["buffer_file"]))
                    if bool(snap_agent_state.get("has_buffer", False))
                    else None
                )
                snap_ckpt_sha = _sha256_file(snap_ckpt)
                snap_tstate = {
                    "format_version": 1,
                    "step": int(snap_step),
                    "update_count": int(agent.update_count),
                    "pending_updates": int(pending_updates_count),
                    "checkpoint_path": str((final_dir / "models" / "latest.pt").resolve()),
                    "checkpoint_sha256": snap_ckpt_sha,
                    "buffer_npz_sha256": snap_buf_sha,
                    "agent_state": snap_agent_state,
                    "trainer_exploration_rng_state": copy.deepcopy(exploration_rng.bit_generator.state),
                    "completed_episodes": int(completed_episodes),
                    "collision_episodes": int(collision_episodes),
                    "last_validated_step": int(last_validated_step),
                    "source_checkpoint": copy.deepcopy(source_checkpoint),
                    "source_steps": int(source_steps),
                    "stage_history": copy.deepcopy(stage_history),
                    "current_stage": int(schedule.current_stage),
                    "pending_stage": schedule.pending_stage,
                    "stage_started_step": int(schedule.stage_started_step),
                    "py_rng_state": _encode_py_rng_state(random.getstate()),
                    "np_rng_state": _encode_np_rng_state(np.random.get_state()),
                    "torch_cpu_rng_state": torch.random.get_rng_state().clone(),
                    "torch_cuda_rng_state": (
                        torch.cuda.get_rng_state(device=device).clone()
                        if device.type == "cuda" and torch.cuda.is_available()
                        else None
                    ),
                }
                if hasattr(agent, "critic_update_count"):
                    snap_tstate["critic_update_count"] = int(agent.critic_update_count)
                if hasattr(agent, "actor_update_count"):
                    snap_tstate["actor_update_count"] = int(agent.actor_update_count)
                snap_tstate_path = snap_rstate_dir / "trainer_state.pt"
                torch.save(snap_tstate, snap_tstate_path)
                snap_tstate_sha = _sha256_file(snap_tstate_path)
                snap_manifest = {
                    "step": int(snap_step),
                    "update_count": int(agent.update_count),
                    "pending_updates": int(pending_updates_count),
                    "buffer_size": int(len(agent.buffer)) if agent.buffer is not None else 0,
                    "completed_episodes": int(completed_episodes),
                    "collision_episodes": int(collision_episodes),
                    "exact_midrun_resume_supported": False,
                    "exact_midrun_resume_reason": "未序列化并行子进程 USVEnv/selector 中途运行态；若运行态丢失须按协议从已验证 500k 分叉点以新 run_id 重跑，不拼接训练。",
                    "fallback_restart_anchor": "shared_500k" if resume_source is not None else None,
                    "latest_ckpt_sha256": snap_ckpt_sha,
                    "trainer_state_sha256": snap_tstate_sha,
                    "buffer_npz_sha256": snap_buf_sha,
                    "worker_provenance": copy.deepcopy(worker_provenance),
                    "snapshot_dir": str(final_dir.resolve()),
                }
                if coevolution_hook is not None and hasattr(coevolution_hook, "save_snapshot_extras"):
                    snap_manifest["coevolution_state"] = coevolution_hook.save_snapshot_extras(
                        tmp_dir / "coevolution_state", step=int(snap_step)
                    )
                write_json(tmp_dir / "snapshot_manifest.json", snap_manifest)
                if final_dir.exists():
                    _shutil.rmtree(final_dir)
                _os.replace(tmp_dir, final_dir)
                saved_snapshot_dirs.append(final_dir)
                if snapshot_callback is not None:
                    snapshot_callback(snap_manifest)
                # 新快照验证并回调后，本地仅保留最近 2 份完整诊断快照以控制磁盘占用
                while len(saved_snapshot_dirs) > 2:
                    old_snap = saved_snapshot_dirs.pop(0)
                    if old_snap.exists() and old_snap != final_dir:
                        _shutil.rmtree(old_snap, ignore_errors=True)
            except Exception:
                if tmp_dir.exists():
                    _shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

        if num_envs == 1:
            if coevolution_hook is not None:
                raise ValueError("coevolution_hook 仅支持 ParallelVecEnv（num_envs >= 2）")
            obs, _ = env.reset(seed=env_base_seed)
            worker_provenance = [_extract_selector_provenance(env, env_base_seed)]
            _verify_worker_decision_provenance(worker_provenance, decision)
            state, episode_return = encoder(obs), 0.0
            prev_step_collision = False
            reward_totals = {"native_return": 0., "energy_penalty": 0., "smoothness_penalty": 0.}
            validate(start_step)
            _restore_global_rng_if_resumed()
            for step in range(start_step + 1, total_steps + 1):
                action = (exploration_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                          if step <= learning_starts and warmup_source == "uniform" else agent.act(state))
                before_metrics = ({"energy_proxy": float(env.energy_proxy),
                                   "path_smoothness": float(env.path_smoothness),
                                   "damage": float(getattr(env, "damage", 0.0))}
                                  if augment_reward else None)
                next_obs, reward, terminated, truncated, info = env.step(action)
                if augment_reward:
                    # 环境原奖励完整保留；仅经验池和控制器学习使用调整后的学习奖励。
                    reward, terms = compute_learning_reward(
                        reward,
                        before_metrics,
                        info,
                        learning_reward,
                        prev_step_collision=prev_step_collision,
                        native_collision_penalty=float(env.collision_penalty),
                    )
                    reward_totals["native_return"] += terms["native_reward"]
                    reward_totals["energy_penalty"] += terms["energy_penalty"]
                    reward_totals["smoothness_penalty"] += terms["smoothness_penalty"]
                prev_step_collision = bool(info.get("step_collision", False))
                next_state = encoder(next_obs)
                # 必须先保存当前环境真实末观测，再执行任何 reset 或课程环境切换。
                agent.observe({"state": state, "action": action, "reward": reward,
                               "next_state": next_state, "terminated": terminated, "truncated": truncated})
                if step > learning_starts and (step - learning_starts) % train_freq == 0:
                    for _ in range(gradient_steps):
                        window.add(agent.update())
                state = next_state
                episode_return += reward
                done = terminated or truncated
                if done:
                    completed_episodes += 1
                    collision_episodes += int(info["collision"])
                    values = {"episode_return": episode_return, "success": info["success"],
                              "episode_length": info["step_count"], "num_visited": info["num_visited"],
                              "collision": info["collision"], "collision_steps": info["collision_steps"],
                              "collision_rate": collision_episodes / completed_episodes}
                    values.update({key: info[key] for key in
                                   ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")})
                    if augment_reward:
                        values["reward"] = {**reward_totals, "learning_return": episode_return}
                    if decision and env.decision_summary is not None:
                        values["decision"] = env.decision_summary
                        write_json(run_dir / "decisions" / f"train_{completed_episodes:06d}.json",
                                   {"global_step": step, "terminated": terminated, "truncated": truncated,
                                    "summary": env.decision_summary, "trace": env.decision_trace})
                    write_scalars(writer, "train", values, step)
                    if schedule.threshold is not None:
                        write_scalars(writer, f"train/stage_{schedule.current_stage}", values, step)
                if step % interval == 0:
                    if schedule.threshold is not None:
                        write_scalars(writer, "curriculum", {"stage": schedule.current_stage}, step)
                    window.flush(writer, step)
                if step % frequency == 0:
                    validate(step)
                if step in diag_eval_steps_set and step not in diag_eval_recorded:
                    _run_isolated_diagnostic_eval(step, pending_updates_count=0)
                if snap_every > 0 and step < total_steps and step % snap_every == 0:
                    _save_diagnostic_snapshot(step)
                if schedule.consider_step(step, total_steps):
                    print(f"步数课程达标：step={step}，将在当前回合结束后进入 stage={schedule.pending_stage}", flush=True)
                if done and step < total_steps:
                    if schedule.advance(step, total_steps):
                        env.close()
                        env = stage_env()
                        encoder.validate_env(env)
                        stage_history.append({"stage": schedule.current_stage,
                                              "name": stages[schedule.current_stage]["name"], "step": step})
                        obs, _ = env.reset(seed=seed + schedule.current_stage * 1000)
                        agent.save(run_dir / "models" / "latest.pt", metadata(step))
                        print(f"课程切换：stage={schedule.current_stage}，step={step}", flush=True)
                    else:
                        obs, _ = env.reset()
                    state, episode_return = encoder(obs), 0.0
                    prev_step_collision = False
                    reward_totals = {"native_return": 0., "energy_penalty": 0., "smoothness_penalty": 0.}
        else:
            from Env.vec_env import ParallelVecEnv

            # 关闭主进程临时探针环境，改由 N 个独立子进程并行采样并与 GPU 更新异步重叠。
            env.close()
            env = None
            vec_env = ParallelVecEnv(
                num_envs,
                schedule.stages[schedule.current_stage],
                config.get("observation"),
                decision_cfg=decision,
                learning_reward_cfg=learning_reward,
                augment_reward=augment_reward,
                base_seed=env_base_seed,
                return_step_meta=(coevolution_hook is not None),
                capture_decision_snapshots=bool(getattr(coevolution_hook, "capture_decision_snapshots", False)),
                snapshot_sample_every=int(getattr(coevolution_hook, "snapshot_sample_every", 1)),
            )
            worker_provenance = copy.deepcopy(vec_env.worker_provenance)
            _verify_worker_decision_provenance(worker_provenance, decision)
            if coevolution_hook is not None:
                coevolution_hook.on_training_start(
                    start_step=start_step,
                    run_dir=run_dir,
                    agent=agent,
                    encoder=encoder,
                    vec_env=vec_env,
                    learning_reward_cfg=learning_reward,
                    augment_reward=augment_reward,
                )
            validate(start_step)
            _restore_global_rng_if_resumed()
            states = vec_env.states
            pending_updates = 0
            last_log_bucket = start_step // interval
            last_val_bucket = start_step // frequency
            last_snap_bucket = (start_step // snap_every) if snap_every > 0 else 0
            while step < total_steps:
                prev_states = states
                prev_loop_step = step
                is_expl_action = bool(
                    (step < learning_starts and warmup_source == "uniform")
                    or (float(getattr(agent, "config", {}).get("exploration_noise", 0.0)) > 0.0)
                    or bool(getattr(agent, "uses_stochastic_exploration", False))
                )
                if step < learning_starts and warmup_source == "uniform":
                    actions = exploration_rng.uniform(-1.0, 1.0, size=(num_envs, 2)).astype(np.float32)
                elif hasattr(agent, "act_batch"):
                    actions = agent.act_batch(prev_states)
                else:
                    actions = np.stack([agent.act(s) for s in prev_states], axis=0)

                # 先异步派发 CPU 多进程物理子步，再同步执行上一轮积累的 GPU 梯度更新实现流水线重叠。
                vec_env.step_async(actions)
                if pending_updates > 0:
                    for _ in range(pending_updates):
                        if coevolution_hook is not None:
                            window.add(coevolution_hook.update_agent(agent, current_step=step))
                        else:
                            window.add(agent.update())
                    pending_updates = 0

                if coevolution_hook is not None:
                    term_states, next_rollout_states, rewards, terminateds, truncateds, summaries, step_metas = (
                        vec_env.step_wait_with_meta()
                    )
                else:
                    term_states, next_rollout_states, rewards, terminateds, truncateds, summaries = vec_env.step_wait()
                    step_metas = [None] * num_envs
                batch_n = min(num_envs, total_steps - step)
                any_done = False
                for idx in range(batch_n):
                    step += 1
                    obs_res = agent.observe({
                        "state": prev_states[idx],
                        "action": actions[idx],
                        "reward": float(rewards[idx]),
                        "next_state": term_states[idx],
                        "terminated": bool(terminateds[idx]),
                        "truncated": bool(truncateds[idx]),
                    })
                    if coevolution_hook is not None:
                        slot_i, gen_i = obs_res if isinstance(obs_res, tuple) else (-1, -1)
                        coevolution_hook.on_transition(
                            global_step=step,
                            worker_id=idx,
                            slot=int(slot_i),
                            generation=int(gen_i),
                            prev_state=prev_states[idx],
                            action=actions[idx],
                            reward=float(rewards[idx]),
                            next_state=term_states[idx],
                            terminated=bool(terminateds[idx]),
                            truncated=bool(truncateds[idx]),
                            step_meta=step_metas[idx],
                            is_exploration_action=is_expl_action,
                        )
                    if step > learning_starts and (step - learning_starts) % train_freq == 0:
                        pending_updates += gradient_steps
                    ep_sum = summaries[idx]
                    if ep_sum is not None:
                        any_done = True
                        completed_episodes += 1
                        collision_episodes += int(ep_sum["collision"])
                        values = {
                            "episode_return": ep_sum["episode_return"],
                            "success": ep_sum["success"],
                            "episode_length": ep_sum["episode_length"],
                            "num_visited": ep_sum["num_visited"],
                            "collision": ep_sum["collision"],
                            "collision_steps": ep_sum["collision_steps"],
                            "collision_rate": collision_episodes / completed_episodes,
                            "paralyzed": ep_sum["paralyzed"],
                            "damage": ep_sum["damage"],
                            "path_length": ep_sum["path_length"],
                            "elapsed_time": ep_sum["elapsed_time"],
                            "energy_proxy": ep_sum["energy_proxy"],
                            "path_smoothness": ep_sum["path_smoothness"],
                        }
                        if "reward" in ep_sum:
                            values["reward"] = ep_sum["reward"]
                        if decision and "decision" in ep_sum:
                            values["decision"] = ep_sum["decision"]
                            write_json(
                                run_dir / "decisions" / f"train_{completed_episodes:06d}.json",
                                {
                                    "global_step": step,
                                    "terminated": ep_sum.get("terminated", False),
                                    "truncated": ep_sum.get("truncated", False),
                                    "summary": ep_sum["decision"],
                                    "trace": ep_sum.get("decision_trace", []),
                                },
                            )
                        write_scalars(writer, "train", values, step)
                        if schedule.threshold is not None:
                            write_scalars(writer, f"train/stage_{schedule.current_stage}", values, step)

                states = next_rollout_states
                done = any_done

                log_bucket = step // interval
                if log_bucket > last_log_bucket:
                    last_log_bucket = log_bucket
                    if schedule.threshold is not None:
                        write_scalars(writer, "curriculum", {"stage": schedule.current_stage}, step)
                    window.flush(writer, step)

                val_bucket = step // frequency
                if val_bucket > last_val_bucket:
                    last_val_bucket = val_bucket
                    if pending_updates > 0:
                        for _ in range(pending_updates):
                            if coevolution_hook is not None:
                                window.add(coevolution_hook.update_agent(agent, current_step=step))
                            else:
                                window.add(agent.update())
                        pending_updates = 0
                    validate(step)

                if diag_eval_steps_sorted:
                    for target_diag in diag_eval_steps_sorted:
                        if prev_loop_step < target_diag <= step and target_diag not in diag_eval_recorded:
                            # 严格隔离：不提前 flush pending_updates，不改变异步调度/RNG/选模
                            _run_isolated_diagnostic_eval(step, pending_updates_count=pending_updates)
                            diag_eval_recorded.add(int(target_diag))

                if coevolution_hook is not None and coevolution_hook.should_run_window(step):
                    coevolution_hook.on_window(
                        step=step,
                        agent=agent,
                        vec_env=vec_env,
                        encoder=encoder,
                        run_dir=run_dir,
                    )

                if snap_every > 0 and step < total_steps:
                    snap_bucket = step // snap_every
                    if snap_bucket > last_snap_bucket:
                        last_snap_bucket = snap_bucket
                        # 严禁因诊断快照提前 flush pending_updates，保持与关闭快照时 100% 一致的异步更新调度
                        _save_diagnostic_snapshot(step, pending_updates_count=pending_updates)

                if schedule.consider_step(step, total_steps):
                    print(f"步数课程达标：step={step}，将在当前回合结束后进入 stage={schedule.pending_stage}", flush=True)
                if any_done and step < total_steps and schedule.advance(step, total_steps):
                    stage_history.append({
                        "stage": schedule.current_stage,
                        "name": stages[schedule.current_stage]["name"],
                        "step": step,
                    })
                    states = vec_env.rebuild_stage(
                        schedule.stages[schedule.current_stage],
                        seed + schedule.current_stage * 1000,
                    )
                    agent.save(run_dir / "models" / "latest.pt", metadata(step))
                    print(f"课程切换：stage={schedule.current_stage}，step={step}", flush=True)

            if pending_updates > 0:
                for _ in range(pending_updates):
                    if coevolution_hook is not None:
                        window.add(coevolution_hook.update_agent(agent, current_step=step))
                    else:
                        window.add(agent.update())
                pending_updates = 0
            if coevolution_hook is not None and hasattr(coevolution_hook, "on_training_end"):
                coevolution_hook.on_training_end(step=step, run_dir=run_dir)
        if total_steps % frequency and last_validated_step != total_steps:
            validate(total_steps)
        window.flush(writer, step)
        training_seconds = time.perf_counter() - started
        if decision and env is not None and env.target_selector is not None and not done:
            # 预算终止与环境超时分开记录，末条经验的真实结束标志保持不变。
            env.target_selector.finish(env.decision_context())
            write_json(run_dir / "decisions" / "training_budget_end.json",
                       {"global_step": step, "terminated": False, "truncated": False,
                        "training_budget_end": True, "summary": env.decision_summary,
                        "trace": env.decision_trace})
        latest_path = run_dir / "models" / "latest.pt"
        agent.save(latest_path, metadata(step))
        report = metadata(step)
        if save_resume_state:
            resume_state_dir = run_dir / "resume_state"
            agent_state = agent.save_training_state(resume_state_dir)
            buf_sha = (
                _sha256_file(resume_state_dir / str(agent_state["buffer_file"]))
                if bool(agent_state.get("has_buffer", False))
                else None
            )
            latest_sha = _sha256_file(latest_path)
            trainer_state = {
                "format_version": 1,
                "step": int(step),
                "update_count": int(agent.update_count),
                "checkpoint_path": str(latest_path.resolve()),
                "checkpoint_sha256": latest_sha,
                "buffer_npz_sha256": buf_sha,
                "agent_state": agent_state,
                "trainer_exploration_rng_state": copy.deepcopy(exploration_rng.bit_generator.state),
                "completed_episodes": int(completed_episodes),
                "collision_episodes": int(collision_episodes),
                "last_validated_step": int(last_validated_step),
                "source_checkpoint": copy.deepcopy(source_checkpoint),
                "source_steps": int(source_steps),
                "stage_history": copy.deepcopy(stage_history),
                "current_stage": int(schedule.current_stage),
                "pending_stage": schedule.pending_stage,
                "stage_started_step": int(schedule.stage_started_step),
                "py_rng_state": _encode_py_rng_state(random.getstate()),
                "np_rng_state": _encode_np_rng_state(np.random.get_state()),
                "torch_cpu_rng_state": torch.random.get_rng_state().clone(),
                "torch_cuda_rng_state": (
                    torch.cuda.get_rng_state(device=device).clone()
                    if device.type == "cuda" and torch.cuda.is_available()
                    else None
                ),
            }
            if hasattr(agent, "critic_update_count"):
                trainer_state["critic_update_count"] = int(agent.critic_update_count)
            if hasattr(agent, "actor_update_count"):
                trainer_state["actor_update_count"] = int(agent.actor_update_count)
            trainer_state_path = resume_state_dir / "trainer_state.pt"
            torch.save(trainer_state, trainer_state_path)
            report["resume_state"] = {
                "saved": True,
                "dir": str(resume_state_dir.resolve()),
                "trainer_state_path": str(trainer_state_path.resolve()),
                "checkpoint_sha256": latest_sha,
                "buffer_npz_sha256": buf_sha,
                "step": int(step),
                "update_count": int(agent.update_count),
                "buffer_size": int(len(agent.buffer)) if agent.buffer is not None else 0,
            }
        report.update(
            training_completed=True,
            completed_episodes=completed_episodes,
            collision_episodes=collision_episodes,
            update_count=int(agent.update_count),
        )
        if hasattr(agent, "critic_update_count"):
            report["critic_update_count"] = int(agent.critic_update_count)
        if hasattr(agent, "actor_update_count"):
            report["actor_update_count"] = int(agent.actor_update_count)
        if adaptation_diag_records:
            report["adaptation_diagnostics"] = adaptation_diag_records
            write_json(run_dir / "adaptation_diagnostics" / "summary.json", adaptation_diag_records)
        if coevolution_hook is not None and hasattr(coevolution_hook, "summary"):
            coev_summary = coevolution_hook.summary()
            report["coevolution"] = coev_summary
            write_json(run_dir / "coevolution_summary.json", coev_summary)
        write_json(run_dir / "training_summary.json", report)
        # 最终测试只用最终验证集选出的模型，不参与晋级或选模。
        if not config["evaluation"].get("skip_final_test", False):
            test_agent, test_encoder, _ = load_checkpoint(run_dir / "models" / "best.pt", device)
            if name:
                test_suite_path = config["evaluation"].get("test_suite_path")
                if test_suite_path:
                    test_suite = load_verified_suite(
                        test_suite_path, final_task["task"], config["evaluation"]["test_seeds"]
                    )
                else:
                    test_suite = load_or_create_suite(final_task, config["evaluation"]["test_seeds"],
                                                      suite_root / "test.json")
                summary, records = evaluate_suite(test_agent, test_encoder, test_suite,
                    output_dir=run_dir / "evaluations" / "test_random", save_trajectories=True,
                    **decision_kwargs)
            else:
                summary, records = evaluate(test_agent, eval_env, test_encoder,
                    config["evaluation"]["test_seeds"], output_dir=run_dir / "evaluations" / "test_random",
                    save_trajectories=True)
            write_scalars(writer, "test/random", summary, total_steps)
            scene_records["test"] = [{"seed": r["seed"], "scene": r["scene"]} for r in records]
            if not name and config["evaluation"].get("include_sketch", True):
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
        if env is not None:
            env.close()
        if vec_env is not None:
            vec_env.close()
        if eval_env is not None:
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
