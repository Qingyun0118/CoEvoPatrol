"""验证启发式接入不改变动力学、随机流和真实训练经验的语义。"""

import copy
from contextlib import redirect_stdout
import hashlib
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
from runtime import build_env, create_encoder, initialize_pretrained, load_checkpoint, resolve_decision_config
from tests.test_env_targets import make_env, scripted_step
from tests.test_experiment_training import evaluation_summary, tiny_experiment
from trainer import train, validation_score


NAMES = ("pi1_heuristic_greedy", "pi1_heuristic_tour")


def calibration(source=None):
    values = {"version": 1, "nominal_speed": 2.5, "nominal_yaw_rate": .3,
              "nominal_thrust": 1000., "multipliers": [1.] * 4,
              "scales": [100., 50., 50000., 1.]}
    if source is not None:
        values["source_checkpoint"] = {"path": str(source),
            "sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest()}
    return values


class DecisionEnvironmentTests(unittest.TestCase):
    def test_reset_and_substep_context_preserve_real_state_and_reward_reference(self):
        contexts = []

        def select(context):
            contexts.append(context)
            remaining = np.flatnonzero(context["visited"] == 0)
            return int(remaining[-1]) if len(remaining) else -1

        env = make_env(target_selector=select)
        self.assertEqual(env._target_index, 2)
        self.assertEqual(contexts[0]["metrics"]["elapsed_time"], 0)
        env.robot.velocity_r[:] = [1., 2., .4]
        env.robot.left_thrust, env.robot.right_thrust = 400., 600.
        observation, reward, _, _, info = scripted_step(env, [(70., 20.)] + [(49., 25.)] * 9)
        self.assertEqual(info["target_index"], 1)
        self.assertEqual(info["new_waypoints"], [2])
        self.assertEqual(info["step_count"], 1)
        self.assertEqual(contexts[1]["left_thrust"], 400.)
        self.assertEqual(contexts[1]["right_thrust"], 600.)
        np.testing.assert_array_equal(contexts[1]["velocity_r"], [1., 2., .4])
        np.testing.assert_array_equal(contexts[1]["velocity"], [1., 2., .4])
        self.assertAlmostEqual(reward, env.timestep_penalty + 60 - np.hypot(21., 5.) + env.waypoint_reward)
        np.testing.assert_allclose(observation["target"],
                                   (env.waypoints[1] - env.robot.position) @ env.robot.rotation())
        self.assertNotIn("vortices", contexts[1])
        self.assertNotIn("get_current_velocity", contexts[1])
        self.assertGreater(contexts[1]["metrics"]["elapsed_time"], 0)
        env.reset(seed=173)
        self.assertEqual(contexts[-1]["step_count"], 0)
        self.assertEqual(contexts[-1]["metrics"]["path_length"], 0)
        self.assertIsNone(contexts[-1]["last_path_direction"])
        env.close()

    def test_context_reads_do_not_consume_sensor_randomness_or_change_legacy_observations(self):
        def nearest(context):
            remaining = np.flatnonzero(context["visited"] == 0)
            return (int(remaining[np.argmin(np.linalg.norm(context["waypoints"][remaining]
                                                         - context["position"], axis=1))])
                    if len(remaining) else -1)

        old = make_env(perception_noise=True, obstacles=[(50., 40., 4.)])
        new = make_env(perception_noise=True, obstacles=[(50., 40., 4.)], target_selector=nearest)
        try:
            for _ in range(12):
                context = new.decision_context()
                context["position"][:] = -1000
                a, b = old.step([.2, .1]), new.step([.2, .1])
                for key in a[0]:
                    np.testing.assert_array_equal(a[0][key], b[0][key])
                self.assertEqual(a[1:4], b[1:4])
            np.testing.assert_array_equal(old.trajectory, new.trajectory)
        finally:
            old.close()
            new.close()

    def test_callback_validation_and_forced_goal(self):
        with self.assertRaises(ValueError):
            make_env(target_selector=lambda context: 999)
        with self.assertRaises(ValueError):
            make_env(target_selection="nearest_each_step", target_selector=lambda context: 0)
        env = make_env(waypoints=[], closed_loop=True, target_selector=lambda context: 999)
        _, info = env.reset(seed=0)
        self.assertEqual(info["target_index"], -1)
        self.assertTrue(env.step([0., 0.])[2])
        env.close()


class DecisionTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def make_source(self, path):
        config = load_experiment_config("experiments/pi1_direct/config.json")
        config["algorithm"].update(hidden_sizes=[8, 8], batch_size=4, buffer_size=32)
        env = build_env(config, "closed")
        encoder = create_encoder(env, config["observation"])
        env.close()
        source = Agent(45, 2, config["algorithm"], "cpu", 7)
        source.save(path, {"config": config, "task": "open", "seed": 7,
                           "experiment": "pi1_direct", "encoder": encoder.to_dict(),
                           "global_step": 12, "new_training_steps": 12, "training_budget_steps": 1000})
        return source

    def test_configs_require_source_and_calibration_and_only_differ_in_strategy(self):
        configs = [load_experiment_config(f"experiments/{name}/config.json") for name in NAMES]
        for config in configs:
            self.assertEqual(config["training"]["total_timesteps"], 1_000_000)
            self.assertEqual(config["training"]["learning_starts"], 25_000)
            self.assertEqual(config["training"]["warmup_action_source"], "policy")
            self.assertEqual([(s["task"], s["env"]["num_waypoints"]) for s in config["training_stages"]],
                             [("closed", 3)])
            self.assertEqual(config["observation"], {"profile": "local_goal"})
        for config in configs:
            config.pop("experiment")
            config["decision"].pop("strategy")
        self.assertEqual(*configs)
        with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()):
            for name in NAMES:
                with self.assertRaises(SystemExit):
                    experiment_main(name, ["--pretrained", "source.pt"])

    def test_calibration_frozen_and_source_hash_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.pt"
            self.make_source(source)
            path = Path(directory) / "calibration.json"
            data = calibration(source)
            data["samples"] = ["large diagnostic data"]
            path.write_text(json.dumps(data))
            resolved = resolve_decision_config({"strategy": "cost_greedy"}, path, source)
            self.assertNotIn("samples", resolved["calibration"])
            path.unlink()
            self.assertEqual(resolve_decision_config(resolved)["calibration"], resolved["calibration"])
            invalid = copy.deepcopy(resolved)
            invalid["calibration"]["source_checkpoint"]["sha256"] = "wrong"
            with self.assertRaises(ValueError):
                resolve_decision_config(invalid, pretrained=source)

    def test_selection_uses_safety_then_actual_four_metric_cost(self):
        decision = resolve_decision_config({"strategy": "cost_greedy", "calibration": calibration()})
        a = evaluation_summary(1.)
        b = copy.deepcopy(a)
        b["collision_free_success_rate"] = .9
        b["success_path_length_mean"] = 1
        self.assertGreater(validation_score(a, decision, 3), validation_score(b, decision, 3))
        b = copy.deepcopy(a)
        b["success_energy_proxy_mean"] += 100000
        self.assertGreater(validation_score(a, decision, 3), validation_score(b, decision, 3))

    def test_two_finetunes_keep_actor_initialization_and_roundtrip_decision_without_file(self):
        critics = []
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.pt"
            source = self.make_source(source_path)
            for name in NAMES:
                config = tiny_experiment(name, directory, total_steps=5, episode_steps=3, learning_starts=2)
                config["decision"]["calibration"] = calibration(source_path)

                def initialize(agent, path, encoder, mode):
                    result = initialize_pretrained(agent, path, encoder, mode)
                    self.assertEqual(mode, "actor_only")
                    for key, value in source.actor.state_dict().items():
                        torch.testing.assert_close(agent.actor.state_dict()[key], value)
                        torch.testing.assert_close(agent.actor_target.state_dict()[key], value)
                    self.assertEqual(agent.update_count, 0)
                    self.assertIsNone(agent.buffer)
                    self.assertFalse(agent.actor_optimizer.state)
                    self.assertFalse(agent.critic_optimizer.state)
                    critics.append(copy.deepcopy(agent.critic.state_dict()))
                    return result

                with patch("trainer.initialize_pretrained", side_effect=initialize), \
                        patch("trainer.evaluate_suite", return_value=(evaluation_summary(), [])), \
                        redirect_stdout(io.StringIO()):
                    run = train(config, "closed", 0, run_id=name, pretrained=source_path)
                loaded, encoder, metadata = load_checkpoint(run / "models/latest.pt", "cpu")
                self.assertEqual(encoder.state_dim, 45)
                self.assertEqual(loaded.update_count, 2)
                self.assertEqual(metadata["source_checkpoint"]["transferred_components"], ["actor"])
                self.assertEqual(metadata["new_training_steps"], 5)
                self.assertEqual(metadata["cumulative_training_steps"], 17)
                budget_end = json.loads((run / "decisions/training_budget_end.json").read_text())
                self.assertFalse(budget_end["terminated"] or budget_end["truncated"])
                self.assertTrue(budget_end["training_budget_end"])
                restored = build_env({"env": config["env"], "decision": metadata["decision"]}, "closed")
                restored.reset(seed=0)
                self.assertEqual(restored.target_selector.strategy, config["decision"]["strategy"])
                restored.close()
        for key in critics[0]:
            torch.testing.assert_close(critics[0][key], critics[1][key])


if __name__ == "__main__":
    unittest.main()
