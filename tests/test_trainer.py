"""验证训练器编排、检查点和 TensorBoard，不运行正式训练预算。"""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from runtime import build_env, load_config, load_checkpoint, resolve_device, smoke_config
from trainer import LossWindow, train, validation_score


class TestTraining(unittest.TestCase):
    def test_loss_window_averages_only_actual_actor_updates(self):
        class Writer:
            def __init__(self):
                self.values = {}

            def add_scalar(self, tag, value, global_step):
                self.values[tag] = (value, global_step)

        window, writer = LossWindow(), Writer()
        source = torch.tensor(2.0, requires_grad=True)
        window.add({"critic_loss": source})
        window.add({"critic_loss": torch.tensor(4.0), "actor_loss": torch.tensor(8.0)})
        self.assertFalse(window.totals["critic_loss"].requires_grad)
        window.flush(writer, 100)
        self.assertEqual(writer.values["loss/critic"], (3.0, 100))
        self.assertEqual(writer.values["loss/actor"], (8.0, 100))
        self.assertFalse(window.totals)

    def test_model_selection_uses_success_then_visits_then_successful_length(self):
        def summary(success, visits, length):
            return {"success_rate": success, "num_visited_mean": visits,
                    "success_path_length_mean": length}
        self.assertGreater(validation_score(summary(0.5, 2, 500)),
                           validation_score(summary(0, 4, None)))
        self.assertGreater(validation_score(summary(0, 2, None)),
                           validation_score(summary(0, 1, None)))
        self.assertGreater(validation_score(summary(1, 4, 100)),
                           validation_score(summary(1, 4, 200)))

    def test_device_and_smoke_override(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(str(resolve_device("auto")), "cpu")
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")
        original = load_config("Baseline/TD3/config_0waypoints.json")
        config = smoke_config(original)
        self.assertEqual(original["training"]["total_timesteps"], 1_000_000)
        self.assertEqual(config["training"]["total_timesteps"], 256)
        self.assertTrue(config["smoke"])

    def test_short_training_checkpoint_and_events(self):
        config = copy.deepcopy(load_config("Baseline/TD3/config_0waypoints.json"))
        config["algorithm"].update(hidden_sizes=[16, 16], batch_size=4, buffer_size=64)
        config["env"].update(num_waypoints=None, waypoints=[(20, 20)], obstacles=[],
                             num_obstacles=None, vortices=[], num_vortices=None,
                             background_current=[0, 0], max_steps=8, perception_noise=False)
        # 最后保留两个未结束的控制步，验证累计碰撞率只统计五个完整回合。
        config["training"].update(total_timesteps=42, learning_starts=4,
                                   train_freq=1, gradient_steps=1, torch_num_threads=1)
        config["evaluation"].update(frequency=20, validation_seeds=[10000],
                                     test_seeds=[20000], include_sketch=False)
        config["logging"].update(scalar_interval=4, flush_secs=1, max_queue=10)
        config["device"] = "cpu"
        collision_flags = [True, False, True, False, False]
        collision_steps = [2, 0, 3, 0, 0]
        build_count = 0

        def build_training_env(*args, **kwargs):
            nonlocal build_count
            env = build_env(*args, **kwargs)
            build_count += 1
            if build_count == 1:
                # 只给训练回合注入已知指标序列，独立评估仍使用真实环境记录。
                real_step = env.step
                episode_index = 0

                def step(action):
                    nonlocal episode_index
                    observation, reward, terminated, truncated, info = real_step(action)
                    if terminated or truncated:
                        info["collision"] = collision_flags[episode_index]
                        info["collision_steps"] = collision_steps[episode_index]
                        episode_index += 1
                    return observation, reward, terminated, truncated, info

                env.step = step
            return env

        with tempfile.TemporaryDirectory() as directory:
            config["output"]["root"] = directory
            with patch("trainer.build_env", side_effect=build_training_env):
                run_dir = train(config, "closed", 0, run_id="unit_smoke")
            latest = torch.load(run_dir / "models/latest.pt", map_location="cpu", weights_only=True)
            self.assertGreater(latest["update_count"], 0)
            self.assertEqual(latest["metadata"]["global_step"], 42)
            agent, encoder, metadata = load_checkpoint(run_dir / "models/latest.pt", "cpu")
            self.assertEqual(encoder.state_dim, metadata["encoder"]["state_dim"])
            action = agent.act(np.zeros(encoder.state_dim, np.float32), deterministic=True)
            self.assertEqual(action.shape, (2,))
            events = EventAccumulator(str(run_dir / "tensorboard")).Reload()
            scalars = events.Tags()["scalars"]
            for tag in ("loss/critic", "loss/actor", "train/episode_return", "train/num_visited",
                        "train/collision", "train/collision_steps", "train/collision_rate",
                        "validation/random/success_rate", "test/random/success_rate",
                        "validation/random/collision_rate", "test/random/collision_rate"):
                self.assertIn(tag, scalars)
            self.assertEqual([event.step for event in events.Scalars("validation/random/success_rate")],
                             [0, 20, 40, 42])
            self.assertTrue(all(0 <= event.step <= 42 for tag in scalars for event in events.Scalars(tag)))
            self.assertEqual([event.step for event in events.Scalars("train/collision_rate")],
                             [8, 16, 24, 32, 40])
            np.testing.assert_allclose(
                [event.value for event in events.Scalars("train/collision")], collision_flags)
            np.testing.assert_allclose(
                [event.value for event in events.Scalars("train/collision_steps")], collision_steps)
            np.testing.assert_allclose(
                [event.value for event in events.Scalars("train/collision_rate")],
                [1., .5, 2 / 3, .5, .4])
            self.assertTrue(all(event.value == 0 for event in
                                events.Scalars("validation/random/collision_rate")))
            self.assertTrue((run_dir / "evaluations/test_random/summary.json").is_file())
            self.assertFalse(list(Path(directory).rglob("*.csv")))


if __name__ == "__main__":
    unittest.main()
