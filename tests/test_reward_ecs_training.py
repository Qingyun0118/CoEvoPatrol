"""验证补充奖励真实进入经验池、日志与检查点，而非改变环境或选模。"""

import copy
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from Baseline.TD3.agent import Agent
from runtime import build_env, create_encoder, load_checkpoint
from tests.test_decision_training import calibration
from tests.test_experiment_training import evaluation_summary, tiny_experiment
from trainer import train


REWARD = {"profile": "legacy_plus_ecs", "energy_coefficient": .00005,
          "smoothness_coefficient": 1.499683}


class RewardTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_replay_logs_and_checkpoint_preserve_actual_reward_components(self):
        with tempfile.TemporaryDirectory() as directory:
            config = tiny_experiment("pi1_heuristic_tour", directory,
                                    total_steps=8, episode_steps=4, learning_starts=2)
            config["training"]["learning_reward"] = copy.deepcopy(REWARD)
            source_config = tiny_experiment("pi1_direct", directory,
                                           total_steps=8, episode_steps=4, learning_starts=2)
            source_env = build_env(source_config, "open")
            encoder = create_encoder(source_env, source_config["observation"])
            source_env.close()
            source = Agent(45, 2, config["algorithm"], "cpu", 7)
            source_path = Path(directory) / "source.pt"
            source.save(source_path, {"config": source_config, "task": "open", "seed": 7,
                "experiment": "pi1_direct", "encoder": encoder.to_dict(), "global_step": 12,
                "new_training_steps": 12, "training_budget_steps": 1000})
            config["decision"]["calibration"] = calibration(source_path)
            native_steps, transitions, validation_calls = [], [], []
            original_observe = Agent.observe

            def make_training_env(*args, **kwargs):
                env = build_env(*args, **kwargs)
                original_step = env.step

                def step(action):
                    before_energy, before_smoothness = env.energy_proxy, env.path_smoothness
                    result = original_step(action)
                    native_steps.append({"native": result[1],
                        "energy": result[4]["energy_proxy"] - before_energy,
                        "smoothness": result[4]["path_smoothness"] - before_smoothness,
                        "terminated": result[2], "truncated": result[3]})
                    return result

                env.step = step
                return env

            def observe(agent, transition):
                transitions.append(copy.deepcopy(transition))
                return original_observe(agent, transition)

            def evaluate(*args, **kwargs):
                validation_calls.append(kwargs)
                return evaluation_summary(), []

            with patch("trainer.build_env", side_effect=make_training_env), \
                    patch.object(Agent, "observe", observe), \
                    patch("trainer.evaluate_suite", side_effect=evaluate), redirect_stdout(io.StringIO()):
                run = train(config, "closed", 0, run_id="reward_integration", pretrained=source_path)

            self.assertEqual(len(native_steps), len(transitions))
            self.assertEqual(len(transitions), 8)
            self.assertTrue(any(row["energy"] > 0 for row in native_steps))
            expected = []
            for row, transition in zip(native_steps, transitions):
                value = row["native"] - REWARD["energy_coefficient"] * row["energy"] - REWARD["smoothness_coefficient"] * row["smoothness"]
                expected.append(value)
                self.assertAlmostEqual(transition["reward"], value)
                self.assertEqual(transition["terminated"], row["terminated"])
                self.assertEqual(transition["truncated"], row["truncated"])
            # 自然超时仍保留原来的truncated标志，不伪造terminated。
            self.assertTrue(transitions[3]["truncated"] and transitions[7]["truncated"])
            self.assertFalse(any(t["terminated"] for t in transitions))
            agent, _, metadata = load_checkpoint(run / "models/latest.pt", "cpu")
            # 第3步虽已过收集门槛，但尚不足4条batch；实际第4至8步更新。
            self.assertEqual(agent.update_count, 5)
            self.assertEqual(agent.config["gamma"], .99)
            self.assertEqual(metadata["learning_reward"], REWARD)
            self.assertEqual(metadata["config"]["training"]["learning_reward"], REWARD)
            self.assertEqual(metadata["source_checkpoint"]["transferred_components"], ["actor"])
            self.assertEqual(metadata["decision"]["calibration"], config["decision"]["calibration"])
            self.assertTrue(all("learning_reward" not in kwargs for kwargs in validation_calls))

            events = EventAccumulator(str(run / "tensorboard")).Reload()
            expected_logs = {"native_return": [sum(r["native"] for r in native_steps[i:i + 4]) for i in (0, 4)],
                "learning_return": [sum(expected[i:i + 4]) for i in (0, 4)],
                "energy_penalty": [REWARD["energy_coefficient"] * sum(r["energy"] for r in native_steps[i:i + 4]) for i in (0, 4)],
                "smoothness_penalty": [REWARD["smoothness_coefficient"] * sum(r["smoothness"] for r in native_steps[i:i + 4]) for i in (0, 4)]}
            for key, values in expected_logs.items():
                records = events.Scalars("train/reward/" + key)
                self.assertEqual([r.step for r in records], [4, 8])
                np.testing.assert_allclose([r.value for r in records], values, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose([r.value for r in events.Scalars("train/episode_return")],
                                      expected_logs["learning_return"], rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
