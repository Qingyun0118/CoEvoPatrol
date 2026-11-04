"""验证实验预算、课程边界和仅 Actor 迁移，不启动正式训练。"""

import copy
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Baseline.TD3.agent import Agent
from experiments.configuration import experiment_main, load_experiment_config
from runtime import build_env, create_encoder, initialize_actor, smoke_config
from trainer import TrainingSchedule, train


EXPERIMENT_NAMES = ("pi1_direct", "pi1_finetune", "pi1_finetune_actor_critic", "pi2_curriculum")


def experiment_config(name):
    return load_experiment_config(f"experiments/{name}/config.json", expected_name=name)


class TestExperimentConfiguration(unittest.TestCase):
    def test_experiments_share_final_task_but_resolve_distinct_training(self):
        configs = {name: experiment_config(name) for name in EXPERIMENT_NAMES}
        final_task = configs["pi1_direct"]["final_task"]
        for name, config in configs.items():
            with self.subTest(experiment=name):
                self.assertEqual(config["experiment"]["name"], name)
                self.assertEqual(config["final_task"], final_task)
                self.assertEqual(config["env"], final_task["env"])
                # 课程预算可由实验者调整，解析器须保留文件中的预算。
                source = json.loads((Path(__file__).resolve().parents[1] / "experiments" /
                                     name / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(config["training"]["total_timesteps"],
                                 source["training"]["total_timesteps"])
                self.assertEqual(config["evaluation"]["frequency"], 20_000)
                self.assertEqual(config["evaluation"]["validation_seeds"], list(range(10000, 10010)))
                self.assertEqual(config["evaluation"]["test_seeds"], list(range(20000, 20100)))
        self.assertEqual(configs["pi1_direct"]["observation"]["profile"], "local_goal")
        self.assertEqual(configs["pi1_finetune"]["observation"]["profile"], "local_goal")
        self.assertEqual(configs["pi1_finetune_actor_critic"]["observation"]["profile"], "local_goal")
        self.assertEqual(configs["pi2_curriculum"]["observation"]["profile"], "route_padded")
        self.assertEqual(configs["pi2_curriculum"]["curriculum"]["threshold"], .9)
        direct = configs["pi1_direct"]["training_stages"]
        fine = configs["pi1_finetune"]["training_stages"]
        fine_actor_critic = configs["pi1_finetune_actor_critic"]["training_stages"]
        curriculum = configs["pi2_curriculum"]["training_stages"]
        self.assertEqual([(s["task"], s["env"]["num_waypoints"]) for s in direct], [("open", 0)])
        self.assertEqual([(s["task"], s["env"]["num_waypoints"]) for s in fine], [("closed", 3)])
        self.assertEqual(fine_actor_critic, fine)
        self.assertEqual([(s["task"], s["env"]["num_waypoints"]) for s in curriculum],
                         [("open", 0), ("closed", 1), ("closed", 2), ("closed", 3)])
        self.assertEqual(curriculum[-1]["env"], final_task["env"])
        for stage in direct + fine + fine_actor_critic + curriculum:
            self.assertEqual(stage["env"]["num_obstacles"], 10)
            self.assertEqual(stage["env"]["num_vortices"], 4)
        with self.assertRaises(ValueError):
            load_experiment_config("experiments/pi1_direct/config.json", expected_name="pi1_finetune")
        # 修改解析结果不能污染其他实验的最终任务或再次加载的配置。
        configs["pi1_direct"]["training_stages"][0]["env"]["map_size"][0] = 999
        self.assertEqual(experiment_config("pi1_direct")["env"], final_task["env"])

    def test_smoke_reduces_all_stage_and_final_budgets_in_an_isolated_suite(self):
        for name in EXPERIMENT_NAMES:
            with self.subTest(experiment=name):
                original = experiment_config(name)
                original_budget = original["training"]["total_timesteps"]
                with tempfile.TemporaryDirectory() as directory:
                    original["output"]["root"] = directory
                    reduced = smoke_config(original)
                    self.assertEqual(reduced["training"]["total_timesteps"], 256)
                    self.assertEqual(reduced["training"]["learning_starts"], 32)
                    self.assertEqual(reduced["evaluation"]["frequency"], 128)
                    self.assertEqual(reduced["env"]["max_steps"], 64)
                    self.assertEqual(reduced["final_task"]["env"]["max_steps"], 64)
                    self.assertTrue(all(s["env"]["max_steps"] == 64
                                        for s in reduced["training_stages"]))
                    self.assertTrue(Path(reduced["evaluation"]["suite_root"]).is_relative_to(directory))
                    self.assertEqual(original["training"]["total_timesteps"], original_budget)
                    self.assertEqual(original["final_task"]["env"]["max_steps"], 2000)

    def test_finetune_cli_requires_source_and_dispatches_only_final_task(self):
        for name in ("pi1_finetune", "pi1_finetune_actor_critic"):
            with self.subTest(experiment=name):
                with patch("trainer.train") as training:
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_error:
                        experiment_main(name, ["--device", "cpu"])
                    self.assertEqual(exit_error.exception.code, 2)
                    training.assert_not_called()
                with tempfile.TemporaryDirectory() as directory, \
                        patch("trainer.train", return_value=Path(directory)) as training:
                    experiment_main(name, ["--pretrained", "source.pt", "--device", "cpu",
                                           "--smoke-test", "--output-root", directory])
                self.assertEqual(training.call_count, 1)
                args, kwargs = training.call_args
                self.assertEqual(args[1], "closed")
                self.assertEqual(args[0]["device"], "cpu")
                self.assertEqual(args[0]["training_stages"][0]["task"], "closed")
                self.assertEqual(kwargs["pretrained"], Path("source.pt"))


class TestTrainingSchedule(unittest.TestCase):
    def setUp(self):
        self.stages = [{"name": f"stage_{i}", "task": "open" if i == 0 else "closed", "env": {}}
                       for i in range(4)]

    def test_threshold_requests_promotion_until_episode_boundary(self):
        schedule = TrainingSchedule(self.stages, threshold=.9)
        schedule.consider(1., 0, 100)
        self.assertIsNone(schedule.pending_stage)
        schedule.consider(.8, 20, 100)
        self.assertIsNone(schedule.pending_stage)
        self.assertEqual(schedule.current_stage, 0)
        schedule.consider(.9, 40, 100)
        self.assertEqual(schedule.pending_stage, 1)
        self.assertEqual(schedule.current_stage, 0)
        self.assertEqual(schedule.stage_started_step, 0)
        self.assertTrue(schedule.advance(45, 100))
        self.assertEqual(schedule.current_stage, 1)
        self.assertEqual(schedule.stage_started_step, 45)
        self.assertIsNone(schedule.pending_stage)
        self.assertFalse(schedule.advance(46, 100))

    def test_no_promotion_after_budget_or_from_final_stage(self):
        schedule = TrainingSchedule(self.stages, threshold=.9)
        schedule.consider(1., 100, 100)
        self.assertIsNone(schedule.pending_stage)
        schedule.consider(1., 99, 100)
        self.assertEqual(schedule.pending_stage, 1)
        self.assertFalse(schedule.advance(100, 100))
        self.assertEqual(schedule.current_stage, 0)
        final = TrainingSchedule([self.stages[-1]], threshold=.9)
        final.consider(1., 50, 100)
        self.assertIsNone(final.pending_stage)
        self.assertFalse(final.advance(51, 100))


class TestActorOnlyTransfer(unittest.TestCase):
    def setUp(self):
        self.config = experiment_config("pi1_direct")
        self.config["algorithm"].update(hidden_sizes=[8, 8], batch_size=4, buffer_size=16)
        stage_config = {**self.config, "env": self.config["training_stages"][0]["env"]}
        self.env = build_env(stage_config, "open")
        self.encoder = create_encoder(self.env, self.config["observation"])

    def tearDown(self):
        self.env.close()

    def source_checkpoint(self, path, encoder_metadata=None):
        source = Agent(self.encoder.state_dim, 2, self.config["algorithm"], "cpu", 7)
        # 让来源优化器、更新计数和目标网络均具有真实的非初始状态。
        rng = np.random.default_rng(3)
        for _ in range(4):
            source.observe({"state": rng.normal(size=source.state_dim).astype(np.float32),
                            "action": np.zeros(2, np.float32), "reward": 1.,
                            "next_state": rng.normal(size=source.state_dim).astype(np.float32),
                            "terminated": False, "truncated": False})
        source.update()
        source.update()
        with torch.no_grad():
            for i, parameter in enumerate(source.actor.parameters()):
                parameter.fill_(.1 + i / 100)
            for parameter in source.actor_target.parameters():
                parameter.fill_(-.5)
        source.save(path, {"config": self.config, "task": "open", "seed": 7,
                           "global_step": 1234, "training_budget_steps": 1_000_000,
                           "experiment": "pi1_direct", "encoder": self.encoder.to_dict()
                           if encoder_metadata is None else encoder_metadata})
        return source

    def test_transfer_actor_syncs_target_but_keeps_fresh_critic_and_optimizers(self):
        target = Agent(self.encoder.state_dim, 2, self.config["algorithm"], "cpu", 8)
        critic_before = copy.deepcopy(target.critic.state_dict())
        critic_target_before = copy.deepcopy(target.critic_target.state_dict())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            source = self.source_checkpoint(path)
            result = initialize_actor(target, path, self.encoder)
        for key, source_value in source.actor.state_dict().items():
            torch.testing.assert_close(target.actor.state_dict()[key], source_value)
            torch.testing.assert_close(target.actor_target.state_dict()[key], source_value)
        for key, value in critic_before.items():
            torch.testing.assert_close(target.critic.state_dict()[key], value)
            torch.testing.assert_close(target.critic_target.state_dict()[key], critic_target_before[key])
        self.assertFalse(target.actor_optimizer.state)
        self.assertFalse(target.critic_optimizer.state)
        self.assertIsNone(target.buffer)
        self.assertEqual(target.update_count, 0)
        self.assertEqual(result["global_step"], 1234)
        self.assertEqual(result["training_budget_steps"], 1_000_000)
        self.assertEqual(result["training_steps"], 1234)
        self.assertEqual(result["experiment"], "pi1_direct")
        self.assertEqual(result["transfer_mode"], "actor_only")
        self.assertEqual(result["transferred_components"], ["actor"])

    def test_source_run_summary_distinguishes_training_cost_from_best_checkpoint_step(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models" / "best.pt"
            self.source_checkpoint(path)
            payload = torch.load(path, weights_only=True, map_location="cpu")
            payload["metadata"].update(global_step=12, new_training_steps=12,
                                       training_budget_steps=1000)
            payload["metadata"]["config"]["training"]["total_timesteps"] = 1000
            torch.save(payload, path)
            # best在第12步保存，完整来源运行实际训练了1000步；两项不能混作同一成本。
            summary = copy.deepcopy(payload["metadata"])
            summary.update(global_step=1000, new_training_steps=1000, training_completed=True)
            (Path(directory) / "training_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            target = Agent(self.encoder.state_dim, 2, self.config["algorithm"], "cpu", 8)
            result = initialize_actor(target, path, self.encoder)
        self.assertEqual(result["global_step"], 12)
        self.assertEqual(result["training_budget_steps"], 1000)
        self.assertEqual(result["training_steps"], 1000)

    def test_same_vector_size_does_not_allow_legacy_or_changed_scale_transfer(self):
        # N=0 的旧编码恰好与 local_goal 同维，仍不能用形状相同替代语义校验。
        legacy = create_encoder(self.env).to_dict()
        self.assertEqual(legacy["state_dim"], self.encoder.state_dim)
        wrong_scale = copy.deepcopy(self.encoder.to_dict())
        wrong_scale["scales"]["velocity"] = 10.
        for metadata in (legacy, wrong_scale):
            with self.subTest(metadata=metadata), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "source.pt"
                self.source_checkpoint(path, metadata)
                target = Agent(self.encoder.state_dim, 2, self.config["algorithm"], "cpu", 8)
                actor_before = copy.deepcopy(target.actor.state_dict())
                with self.assertRaises(ValueError):
                    initialize_actor(target, path, self.encoder)
                for key, value in actor_before.items():
                    torch.testing.assert_close(target.actor.state_dict()[key], value)


def evaluation_summary(success_rate=0.):
    """返回足够进行模型选择的真实评估字段，不模拟环境训练转移。"""
    return {"num_episodes": 10, "success_count": round(success_rate * 10),
            "success_rate": success_rate, "num_visited_mean": 0.,
            "episode_return_mean": 0., "failure_counts": {},
            "collision_episodes": 0, "collision_rate": 0.,
            "collision_free_success_rate": success_rate,
            "success_path_length_mean": 100. if success_rate else None,
            "success_elapsed_time_mean": 50. if success_rate else None,
            "success_energy_proxy_mean": 1000. if success_rate else None,
            "success_path_smoothness_mean": 1. if success_rate else None}


def tiny_experiment(name, directory, *, total_steps, episode_steps, learning_starts):
    config = experiment_config(name)
    config["device"] = "cpu"
    config["algorithm"].update(hidden_sizes=[8, 8], batch_size=4,
                               buffer_size=32, exploration_noise=0.)
    config["training"].update(total_timesteps=total_steps, learning_starts=learning_starts,
                              train_freq=1, gradient_steps=1, torch_num_threads=1)
    config["logging"].update(scalar_interval=2, flush_secs=1, max_queue=10)
    config["output"]["root"] = directory
    config["evaluation"].update(frequency=2, validation_seeds=[10000], test_seeds=[20000],
                                suite_root=str(Path(directory) / "scenes"))
    config["final_task"]["evaluation"].update(config["evaluation"])
    for env_config in [config["env"], config["final_task"]["env"]] + [
            stage["env"] for stage in config["training_stages"]]:
        env_config["max_steps"] = episode_steps
    return config


class TestExperimentTrainingLoop(unittest.TestCase):
    def test_curriculum_promotes_after_terminal_transition_without_restarting_updates(self):
        agents, environments, trace = [], [], []

        def capture_agent(config, state_dim, device, seed):
            agent = Agent(state_dim, 2, config["algorithm"], device, seed)
            agents.append(agent)
            real_observe = agent.observe

            def observe(transition):
                trace.append(("observe", transition["next_state"].copy(), transition["truncated"]))
                real_observe(transition)

            agent.observe = observe
            return agent

        def capture_env(config, task, scene=None):
            env = build_env(config, task, scene)
            environments.append(env)
            encoder = create_encoder(env, config["observation"])
            real_reset, real_step = env.reset, env.step

            def reset(**kwargs):
                trace.append(("reset", env.num_waypoints))
                return real_reset(**kwargs)

            def step(action):
                result = real_step(action)
                trace.append(("step", env.num_waypoints, encoder(result[0]).copy()))
                return result

            env.reset, env.step = reset, step
            return env

        final_rates = iter([.2, .4, .3, .5, .1, .2, .3])

        def evaluate(agent, encoder, suite, *, output_dir=None, save_trajectories=False):
            if save_trajectories:
                return evaluation_summary(.5), []
            if suite["env"]["num_waypoints"] == 3:
                return evaluation_summary(next(final_rates)), []
            return evaluation_summary(.9), []

        with tempfile.TemporaryDirectory() as directory:
            config = tiny_experiment("pi2_curriculum", directory, total_steps=12,
                                     episode_steps=4, learning_starts=0)
            with patch("trainer.create_agent", side_effect=capture_agent), \
                    patch("trainer.build_env", side_effect=capture_env), \
                    patch("trainer.evaluate_suite", side_effect=evaluate):
                run_dir = train(config, "closed", 0, run_id="curriculum_unit")
            latest = torch.load(run_dir / "models/latest.pt", weights_only=True, map_location="cpu")
            best = torch.load(run_dir / "models/best.pt", weights_only=True, map_location="cpu")
            self.assertEqual(best["metadata"]["global_step"], 6)
            self.assertEqual(latest["metadata"]["global_step"], 12)
            self.assertEqual(latest["metadata"]["current_stage"], 2)
            self.assertEqual(latest["metadata"]["stage_started_step"], 8)
            self.assertFalse(latest["metadata"]["curriculum_completed"])
            self.assertEqual(latest["metadata"]["new_training_steps"], 12)
            self.assertEqual(latest["metadata"]["cumulative_training_steps"], 12)
        self.assertEqual(len(agents), 1)
        self.assertEqual(len(agents[0].buffer), 12)
        # 前三个样本不足batch，之后连续九次Critic更新；课程切换不清空回放或计数。
        self.assertEqual(agents[0].update_count, 9)
        steps = [item for item in trace if item[0] == "step"]
        self.assertEqual([item[1] for item in steps], [0] * 4 + [1] * 4 + [2] * 4)
        self.assertEqual([item[1] for item in trace if item[0] == "reset"], [0, 1, 2])
        for index, item in enumerate(trace):
            if item[0] != "step":
                continue
            observed = trace[index + 1]
            self.assertEqual(observed[0], "observe")
            np.testing.assert_array_equal(observed[1], item[2])
        self.assertEqual([item[2] for item in trace if item[0] == "observe"],
                         [False, False, False, True] * 3)

    def test_finetune_warmup_uses_transferred_actor_and_only_closed_training(self):
        agents, tasks = [], []

        def capture_agent(config, state_dim, device, seed):
            agent = Agent(state_dim, 2, config["algorithm"], device, seed)
            agent.actions_used = []
            real_act = agent.act

            def act(state, deterministic=False):
                action = real_act(state, deterministic)
                agent.actions_used.append(action.copy())
                return action

            agent.act = act
            agents.append(agent)
            return agent

        def capture_env(config, task, scene=None):
            tasks.append(task)
            return build_env(config, task, scene)

        with tempfile.TemporaryDirectory() as directory:
            config = tiny_experiment("pi1_finetune", directory, total_steps=6,
                                     episode_steps=3, learning_starts=10)
            env = build_env(config, "closed")
            encoder = create_encoder(env, config["observation"])
            env.close()
            source = Agent(encoder.state_dim, 2, config["algorithm"], "cpu", 9)
            with torch.no_grad():
                for parameter in source.actor.parameters():
                    parameter.fill_(.02)
            source_path = Path(directory) / "source.pt"
            source.save(source_path, {"config": config, "task": "open", "seed": 9,
                                     "global_step": 12, "training_budget_steps": 1000,
                                     "experiment": "pi1_direct", "encoder": encoder.to_dict()})
            with patch("trainer.create_agent", side_effect=capture_agent), \
                    patch("trainer.build_env", side_effect=capture_env), \
                    patch("trainer.evaluate_suite", return_value=(evaluation_summary(), [])):
                run_dir = train(config, "closed", 0, run_id="finetune_unit", pretrained=source_path)
            latest = torch.load(run_dir / "models/latest.pt", weights_only=True, map_location="cpu")
            self.assertEqual(latest["metadata"]["source_training_steps"], 12)
            self.assertEqual(latest["metadata"]["new_training_steps"], 6)
            self.assertEqual(latest["metadata"]["cumulative_training_steps"], 18)
            self.assertEqual(latest["metadata"]["source_checkpoint"]["training_budget_steps"], 1000)
        self.assertTrue(tasks)
        self.assertEqual(set(tasks), {"closed"})
        self.assertEqual(len(agents), 1)
        self.assertEqual(len(agents[0].actions_used), 6)
        np.testing.assert_array_equal(agents[0].buffer.data["action"][:6], agents[0].actions_used)
        self.assertEqual(agents[0].update_count, 0)
        self.assertFalse(agents[0].actor_optimizer.state)
        self.assertFalse(agents[0].critic_optimizer.state)


if __name__ == "__main__":
    unittest.main()
