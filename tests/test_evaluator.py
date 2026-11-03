"""独立评估的指标口径、随机数隔离和轨迹产物验证。"""

import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

from Env.env import USVEnv
from Env.observation import ObservationEncoder
from evaluator import evaluate


class ZeroAgent:
    """确定性零动作策略；任何学习调用都会令测试失败。"""

    def __init__(self):
        self.rng = np.random.default_rng(123)
        self.buffer = []

    def act(self, state, deterministic=False):
        if not deterministic:
            raise AssertionError("评估必须禁用探索")
        return np.zeros(2, dtype=np.float32)

    def observe(self, transition):
        raise AssertionError("评估不得写经验池")

    def update(self):
        raise AssertionError("评估不得更新模型")


class ScriptedEnv:
    """为指标汇总提供独立数值基准，避免用被测函数反算预期。"""

    num_waypoints, max_objects = 2, 0

    def reset(self, *, seed):
        self.seed = seed
        self.steps = 0
        return {}, {}

    def get_scene(self):
        return {"fixture_seed": self.seed}

    def step(self, action):
        self.steps += 1
        finished = self.steps == 2
        success = finished and self.seed != 2
        collision = self.seed in (1, 2)
        path = {1: 10.0, 2: 1.0, 3: 20.0}[self.seed]
        info = {"success": success, "num_visited": 2 if success else 1,
                "termination_reason": ("success" if success else "time_limit") if finished else None,
                "collision": collision, "step_collision": collision and self.steps == 1,
                "collision_steps": int(collision), "out_of_bounds": False,
                "path_length": path, "elapsed_time": path / 2,
                "energy_proxy": path * 3, "path_smoothness": path / 10}
        return {}, float(self.seed) / 2, success, finished and not success, info


class FixtureEncoder:
    num_waypoints, max_objects = 2, 0

    def __call__(self, observation):
        return np.zeros(1, dtype=np.float32)


class EvaluatorTests(unittest.TestCase):
    @staticmethod
    def environment(**kwargs):
        return USVEnv(waypoints=[], obstacles=[], vortices=[],
                      background_current=(0, 0), perception_noise=False, **kwargs)

    def test_success_only_metrics_and_all_episode_counts(self):
        summary, records = evaluate(ZeroAgent(), ScriptedEnv(), FixtureEncoder(), [1, 2, 3])
        self.assertEqual(summary["success_count"], 2)
        self.assertAlmostEqual(summary["success_rate"], 2 / 3)
        self.assertAlmostEqual(summary["num_visited_mean"], 5 / 3)
        self.assertEqual(summary["episode_return_mean"], 2.0)
        self.assertEqual(summary["failure_counts"], {"time_limit": 1})
        self.assertEqual(summary["collision_episodes"], 2)
        self.assertAlmostEqual(summary["collision_rate"], 2 / 3)
        self.assertEqual(summary["success_path_length_mean"], 15.0)
        self.assertEqual(summary["success_elapsed_time_mean"], 7.5)
        self.assertEqual(summary["success_energy_proxy_mean"], 45.0)
        self.assertEqual(summary["success_path_smoothness_mean"], 1.5)
        self.assertEqual(records[1]["path_length"], 1.0)
        json.dumps((summary, records), allow_nan=False)

    def test_collision_survives_separation_and_success_in_saved_records(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, records = evaluate(ZeroAgent(), ScriptedEnv(), FixtureEncoder(), [1, 2, 3],
                                        output_dir=directory)
            # 第一步发生碰撞，末步已脱离；成功与累计碰撞必须同时保留。
            self.assertTrue(records[0]["success"] and records[0]["collision"])
            self.assertFalse(records[0]["step_collision"])
            self.assertEqual(records[0]["collision_steps"], 1)
            self.assertTrue(records[0]["terminated"])
            self.assertTrue(records[1]["truncated"])
            self.assertFalse(records[2]["collision"])
            saved_summary = json.loads((Path(directory) / "summary.json").read_text())
            saved_records = json.loads((Path(directory) / "episodes.json").read_text())
            self.assertEqual(saved_summary, summary)
            self.assertEqual(saved_records, records)

    def test_no_success_uses_null_and_retains_final_info(self):
        env = self.environment(max_steps=2)
        summary, records = evaluate(ZeroAgent(), env, ObservationEncoder(env), [10, 11])
        self.assertEqual(summary["success_count"], 0)
        self.assertEqual(summary["collision_episodes"], 0)
        self.assertEqual(summary["collision_rate"], 0.0)
        self.assertEqual(summary["failure_counts"], {"time_limit": 2})
        for metric in ("path_length", "elapsed_time", "energy_proxy", "path_smoothness"):
            self.assertIsNone(summary[f"success_{metric}_mean"])
            self.assertEqual(records[-1][metric], env._get_info()[metric])
        self.assertTrue(records[-1]["truncated"])
        self.assertFalse(records[-1]["terminated"])

    def test_rng_and_training_agent_are_untouched(self):
        env = self.environment(max_steps=2)
        agent = ZeroAgent()
        python_before, numpy_before = random.getstate(), np.random.get_state()
        torch_before = torch.random.get_rng_state().clone()
        exploration_before = copy.deepcopy(agent.rng.bit_generator.state)
        evaluate(agent, env, ObservationEncoder(env), [10, 11])
        self.assertEqual(random.getstate(), python_before)
        numpy_after = np.random.get_state()
        self.assertEqual(numpy_before[0], numpy_after[0])
        np.testing.assert_array_equal(numpy_before[1], numpy_after[1])
        self.assertEqual(numpy_before[2:], numpy_after[2:])
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_before))
        self.assertEqual(agent.rng.bit_generator.state, exploration_before)
        self.assertEqual(agent.buffer, [])

    def test_real_model_parameters_and_buffer_do_not_change(self):
        from Baseline.TD3.agent import Agent
        env = self.environment(max_steps=2)
        encoder = ObservationEncoder(env)
        agent = Agent(encoder.state_dim, 2, {"hidden_sizes": [16, 16], "batch_size": 2,
                                           "buffer_size": 16}, "cpu", 7)
        observation, _ = env.reset(seed=5)
        state = encoder(observation)
        transition = {"state": state, "action": np.zeros(2), "reward": 0.,
                      "next_state": state, "terminated": False, "truncated": False}
        agent.observe(transition)
        parameters = [p.detach().clone() for p in agent.actor.parameters()]
        buffer_size, count = len(agent.buffer), agent.update_count
        rng_state = copy.deepcopy(agent._exploration_rng.bit_generator.state)
        evaluate(agent, env, encoder, [11, 12])
        self.assertEqual(len(agent.buffer), buffer_size)
        self.assertEqual(agent.update_count, count)
        self.assertEqual(agent._exploration_rng.bit_generator.state, rng_state)
        for before, after in zip(parameters, agent.actor.parameters()):
            self.assertTrue(torch.equal(before, after))

    def test_persistence_and_offline_plot(self):
        from Visualization.plot_trajectory import plot_episode
        env = self.environment(closed_loop=True)
        with tempfile.TemporaryDirectory() as directory:
            summary, records = evaluate(ZeroAgent(), env, ObservationEncoder(env), [8],
                                        output_dir=directory, save_trajectories=True)
            directory = Path(directory)
            self.assertEqual(summary["success_count"], 1)
            self.assertEqual(json.loads((directory / "summary.json").read_text()), summary)
            record = json.loads((directory / "episodes.json").read_text())[0]
            self.assertEqual(record, records[0])
            episode_dir = directory / Path(record["trajectory_file"]).parent
            self.assertTrue((episode_dir / "scene.json").exists())
            self.assertTrue((episode_dir / "record.json").exists())
            with np.load(episode_dir / "trajectory.npz", allow_pickle=False) as trajectory:
                np.testing.assert_array_equal(trajectory["trajectory"], np.asarray(env.trajectory))
                self.assertEqual(trajectory["actions"].shape, (1, 2))
                self.assertEqual(trajectory["rewards"].shape, (1,))
            png = plot_episode(episode_dir)
            self.assertTrue(png.exists())
            self.assertGreater(png.stat().st_size, 1000)

    def test_reproducibility_and_dimension_errors(self):
        env = self.environment(max_steps=2)
        encoder = ObservationEncoder(env)
        first = evaluate(ZeroAgent(), env, encoder, [15, 16])
        second = evaluate(ZeroAgent(), env, encoder, [15, 16])
        self.assertEqual(first, second)
        with self.assertRaisesRegex(ValueError, "不能为空"):
            evaluate(ZeroAgent(), env, encoder, [])
        other = USVEnv(num_waypoints=1, obstacles=[], vortices=[])
        with self.assertRaisesRegex(ValueError, "num_waypoints"):
            evaluate(ZeroAgent(), other, encoder, [1])
        with self.assertRaisesRegex(ValueError, "output_dir"):
            evaluate(ZeroAgent(), env, encoder, [1], save_trajectories=True)

    def test_standalone_checkpoint_entry_and_tensorboard(self):
        from evaluator import main
        from runtime import build_env, create_agent, load_config
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        config = load_config("Baseline/TD3/config_0waypoints.json")
        config["algorithm"].update(hidden_sizes=[16, 16], buffer_size=16, batch_size=2)
        config["env"].update(num_waypoints=0, num_obstacles=0, num_vortices=0,
                              waypoints=[], obstacles=[], vortices=[], background_current=[0, 0])
        config["evaluation"].update(test_seeds=[20000, 20001], include_sketch=False)
        env = build_env(config, "closed")
        encoder = ObservationEncoder(env)
        agent = create_agent(config, encoder.state_dim, "cpu", 3)
        metadata = {"config": config, "task": "closed", "seed": 3,
                    "global_step": 7, "encoder": encoder.to_dict()}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "models" / "best.pt"
            agent.save(checkpoint, metadata=metadata)
            output = Path(directory) / "independent_evaluation"
            with redirect_stdout(io.StringIO()):
                main(["--checkpoint", str(checkpoint), "--device", "cpu", "--output-dir", str(output)])
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["random"]["success_count"], 2)
            self.assertEqual(summary["random"]["collision_episodes"], 0)
            self.assertEqual(summary["random"]["collision_rate"], 0.0)
            events = EventAccumulator(str(output / "tensorboard")).Reload()
            event = events.Scalars("test/random/success_rate")[-1]
            self.assertEqual(event.step, 7)
            self.assertEqual(event.value, 1.0)
            for tag in ("test/random/collision_rate", "test/random/collision_episodes"):
                event = events.Scalars(tag)[-1]
                self.assertEqual(event.step, 7)
                self.assertEqual(event.value, 0.0)
            self.assertTrue((output / "evaluation_scenes.json").exists())


if __name__ == "__main__":
    unittest.main()
