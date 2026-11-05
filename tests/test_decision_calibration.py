"""验证标定数据隔离、单航段恢复、真实剩余指标及冻结策略状态。"""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from Decision.calibrate import calibrate_checkpoint, resolve_calibration_seeds, single_leg_config


def source_metadata():
    return {"experiment": "pi1_direct", "global_step": 900000, "task": "closed",
            "config": {"training": {"torch_num_threads": 1},
                       "env": {"num_waypoints": 3, "closed_loop": True},
                       "decision": {"strategy": "cost_tour"},
                       "training_stages": [{"task": "open", "env": {"num_waypoints": 0,
                           "closed_loop": False, "endpoint_sampling": {"mode": "random_leg"},
                           "random_initial_heading": True}}],
                       "evaluation": {"validation_seeds": [41000], "test_seeds": [42000]}}}


class TinyAgent:
    def __init__(self):
        self.actor = torch.nn.Linear(1, 2)
        self.critic = torch.nn.Linear(1, 1)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        self.buffer = None
        self.update_count = 37
        self._exploration_rng = np.random.default_rng(12)
        self._target_noise_rng = torch.Generator().manual_seed(13)
        self.calls = []

    def act(self, state, deterministic=False):
        self.calls.append(deterministic)
        return np.zeros(2, dtype=np.float32)


class TinyEncoder:
    profile = "local_goal"
    state_dim = 45

    def __call__(self, observation):
        return observation

    def validate_env(self, env):
        pass


class TinyEnv:
    def __init__(self):
        self.closed = False

    def reset(self, seed):
        self.seed, self.count = seed, 0
        return np.array([0.]), {}

    def decision_context(self):
        return {"position": np.array([float(self.count), 0.]), "goal": np.array([10., 0.]),
                "velocity_r": np.array([1., 0., .1]), "left_thrust": 10., "right_thrust": 10.,
                "metrics": dict(zip(("path_length", "elapsed_time", "energy_proxy", "path_smoothness"),
                                    [self.count, self.count * .5, self.count * 10., self.count * .1])),
                "step_count": self.count}

    def get_scene(self):
        return {"seed": self.seed, "initial_heading": .5, "start": [0., 0.], "goal": [10., 0.]}

    def step(self, action):
        self.count += 1
        done = self.count == 4
        success = self.seed % 2 == 0
        return np.array([self.count]), 0., done and success, done and not success, {
            "success": done and success, "termination_reason": "success" if success else "time_limit"}

    def close(self):
        self.closed = True


def nominal_estimate(context, target, config):
    remaining = 4 - context["step_count"]
    return {"feasible": True, "raw_costs": [2 * remaining, remaining, 20 * remaining, .2 * remaining],
            "reason": None}


class CalibrationTests(unittest.TestCase):
    def test_default_seeds_and_reserved_splits_are_separate(self):
        self.assertEqual(resolve_calibration_seeds(), list(range(30000, 30100)))
        for seeds in ([10000], [20099], [41000], [42000], [30000, 30000], [True]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                resolve_calibration_seeds(seeds=seeds, metadata=source_metadata())
        with self.assertRaises(ValueError):
            resolve_calibration_seeds(episodes=0)

    def test_recovery_uses_single_leg_stage_and_removes_decision(self):
        metadata = source_metadata()
        result = single_leg_config(metadata)
        self.assertEqual(result["env"]["num_waypoints"], 0)
        self.assertFalse(result["env"]["closed_loop"])
        self.assertTrue(result["env"]["random_initial_heading"])
        self.assertNotIn("decision", result)
        self.assertEqual(metadata["config"]["env"]["num_waypoints"], 3)
        metadata["config"]["training_stages"][0]["task"] = "closed"
        with self.assertRaises(ValueError):
            single_leg_config(metadata)

    def test_fallback_distribution_is_derived_without_full_task(self):
        metadata = source_metadata()
        metadata["config"].pop("training_stages")
        metadata["config"]["env"].update(start=[5., 5.], goal=[5., 5.], waypoints=[[12., 15.]])
        metadata["config"]["single_leg"] = {"endpoint_sampling": {"mode": "random_leg"},
                                                "random_initial_heading": True}
        result = single_leg_config(metadata)
        self.assertIsNone(result["env"]["goal"])
        self.assertEqual(result["env"]["waypoints"], [])
        self.assertEqual(result["env"]["endpoint_sampling"]["base"], [5., 5.])

    def test_true_suffix_labels_and_component_median_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.pt"
            source.write_bytes(b"unchanged-checkpoint")
            output = Path(folder) / "calibration.json"
            agent, env = TinyAgent(), TinyEnv()
            initial_parameters = copy.deepcopy(agent.actor.state_dict())
            with mock.patch("Decision.calibrate.load_checkpoint", return_value=(agent, TinyEncoder(), source_metadata())), \
                    mock.patch("Decision.calibrate.build_env", return_value=env) as build, \
                    mock.patch("Decision.calibrate._estimate_leg", side_effect=nominal_estimate):
                result = calibrate_checkpoint(source, output, episodes=2)
            self.assertEqual(build.call_args.args[1], "open")
            self.assertEqual(build.call_args.args[0]["env"]["num_waypoints"], 0)
            self.assertEqual(result["summary"]["num_episodes"], 2)
            self.assertEqual(result["summary"]["success_count"], 1)
            self.assertEqual(result["summary"]["num_samples"], 2)
            self.assertEqual([sample["context"]["step_count"] for sample in result["samples"]], [0, 2])
            np.testing.assert_allclose(result["samples"][1]["actual_costs"], [2., 1., 20., .2])
            np.testing.assert_allclose(result["multipliers"], [.5] * 4)
            np.testing.assert_allclose(result["scales"], [3., 1.5, 30., .3])
            self.assertTrue(all(agent.calls))
            self.assertTrue(env.closed)
            self.assertIsNone(agent.buffer)
            self.assertEqual(agent.update_count, 37)
            for key, value in initial_parameters.items():
                torch.testing.assert_close(agent.actor.state_dict()[key], value)
            self.assertEqual(json.loads(output.read_text())["seeds"], [30000, 30001])

    def test_finetuned_actor_uses_explicit_task_and_fixed_reference(self):
        metadata = source_metadata()
        metadata["experiment"] = "pi1_heuristic_tour"
        metadata["config"]["env"].update(num_waypoints=8, closed_loop=True)
        task = {"task": "open", "env": {"num_waypoints": 0, "closed_loop": False,
                "num_obstacles": 20, "num_vortices": 8, "random_initial_heading": True}}
        reference = {"scales": [100., 50., 60000., 2.], "weights": [.1, .2, .3, .4]}
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "finetuned.pt"
            source.write_bytes(b"frozen-finetuned")
            task_path, reference_path = Path(folder) / "task.json", Path(folder) / "reference.json"
            task_path.write_text(json.dumps(task), encoding="utf-8")
            reference_path.write_text(json.dumps(reference), encoding="utf-8")
            for task_input, reference_input in ((task, reference), (task_path, reference_path)):
                with self.subTest(path_input=isinstance(task_input, Path)), \
                        mock.patch("Decision.calibrate.load_checkpoint", return_value=(TinyAgent(), TinyEncoder(), metadata)), \
                        mock.patch("Decision.calibrate.build_env", return_value=TinyEnv()) as build, \
                        mock.patch("Decision.calibrate._estimate_leg", side_effect=nominal_estimate) as estimate:
                    result = calibrate_checkpoint(source, episodes=2,
                        single_leg_task_config=task_input, fixed_cost_reference=reference_input)
                self.assertEqual(build.call_args.args[0]["env"], task["env"])
                self.assertNotIn("decision", build.call_args.args[0])
                self.assertEqual(result["source_checkpoint"]["experiment"], "pi1_heuristic_tour")
                self.assertEqual(result["source_checkpoint"]["sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
                self.assertEqual(result["scales"], reference["scales"])
                self.assertEqual(result["weights"], reference["weights"])
                self.assertEqual(estimate.call_args.args[2]["weights"], reference["weights"])
                np.testing.assert_allclose(result["summary"]["true_medians"], [3., 1.5, 30., .3])
                self.assertEqual(result["episodes"][0]["scene"]["seed"], 30000)
                self.assertTrue(result["checks"]["fixed_cost_reference_unchanged"])
                self.assertIn("sha256", result["calibration_environment_source"])
                self.assertIn("sha256", result["cost_reference_source"])
                if isinstance(task_input, Path):
                    self.assertEqual(result["calibration_environment_source"]["sha256"],
                                     hashlib.sha256(task_path.read_bytes()).hexdigest())
                    self.assertEqual(result["cost_reference_source"]["sha256"],
                                     hashlib.sha256(reference_path.read_bytes()).hexdigest())
            self.assertEqual(metadata["config"]["env"]["num_waypoints"], 8)
            self.assertEqual(source.read_bytes(), b"frozen-finetuned")

    def test_finetuned_actor_without_explicit_task_is_rejected(self):
        metadata = source_metadata()
        metadata["experiment"] = "pi1_heuristic_greedy"
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "finetuned.pt"
            source.write_bytes(b"frozen")
            with mock.patch("Decision.calibrate.load_checkpoint", return_value=(TinyAgent(), TinyEncoder(), metadata)), \
                    mock.patch("Decision.calibrate.build_env") as build, \
                    self.assertRaisesRegex(ValueError, "pi1_direct"):
                calibrate_checkpoint(source, episodes=2)
            build.assert_not_called()

    def test_invalid_explicit_task_or_reference_fails_before_rollout(self):
        task = {"task": "open", "env": {"num_waypoints": 0, "closed_loop": False}}
        reference = {"scales": [1.] * 4, "weights": [.25] * 4}
        cases = []
        for key, value in (("task", "closed"), ("num_waypoints", 8), ("num_waypoints", False),
                           ("closed_loop", True), ("waypoints", [[10., 10.]])):
            invalid = copy.deepcopy(task)
            (invalid if key == "task" else invalid["env"])[key] = value
            cases.append((invalid, reference))
        for key, value in (("scales", [0., 1., 1., 1.]), ("scales", [1., 2.]),
                           ("weights", [-1., 1., 1., 0.]), ("weights", [.5] * 4)):
            invalid = copy.deepcopy(reference)
            invalid[key] = value
            cases.append((task, invalid))
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.pt"
            source.write_bytes(b"frozen")
            for invalid_task, invalid_reference in cases:
                with self.subTest(task=invalid_task, reference=invalid_reference), \
                        mock.patch("Decision.calibrate.load_checkpoint", return_value=(TinyAgent(), TinyEncoder(), source_metadata())), \
                        mock.patch("Decision.calibrate.build_env") as build, self.assertRaises(ValueError):
                    calibrate_checkpoint(source, episodes=2, single_leg_task_config=invalid_task,
                                         fixed_cost_reference=invalid_reference)
                build.assert_not_called()
            with self.assertRaisesRegex(ValueError, "不得覆盖来源检查点"):
                calibrate_checkpoint(source, source)
            self.assertEqual(source.read_bytes(), b"frozen")

    def test_explicit_task_validation_split_is_protected(self):
        task = {"task": "open", "env": {"num_waypoints": 0, "closed_loop": False},
                "evaluation": {"test_seeds": [30000]}}
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.pt"
            source.write_bytes(b"frozen")
            with mock.patch("Decision.calibrate.load_checkpoint", return_value=(TinyAgent(), TinyEncoder(), source_metadata())), \
                    mock.patch("Decision.calibrate.build_env") as build, \
                    self.assertRaisesRegex(ValueError, "重叠"):
                calibrate_checkpoint(source, episodes=2, single_leg_task_config=task)
            build.assert_not_called()

    def test_no_success_is_not_given_artificial_zero_scales(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.pt"
            source.write_bytes(b"checkpoint")
            with mock.patch("Decision.calibrate.load_checkpoint", return_value=(TinyAgent(), TinyEncoder(), source_metadata())), \
                    mock.patch("Decision.calibrate.build_env", return_value=TinyEnv()), \
                    self.assertRaisesRegex(ValueError, "没有成功航段"):
                calibrate_checkpoint(source, seeds=[30001])


if __name__ == "__main__":
    unittest.main()
