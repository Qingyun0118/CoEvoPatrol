"""验证欧氏巡回消融的精确性、纯几何输入及独立恢复。"""

import argparse
import copy
from contextlib import redirect_stderr
import hashlib
import io
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Baseline.TD3.agent import Agent
from Decision.heuristic import METRICS, estimate_leg, make_selector, resolve_config
from experiments.compare import decision_for_checkpoint, parse_decisions
from experiments.configuration import experiment_main, load_experiment_config
from runtime import (build_env, create_encoder, initialize_pretrained, load_checkpoint,
                     resolve_decision_config)
from tests.test_heuristic_decision import context


SETTINGS = {"strategy": "distance_tour", "version": 1, "max_exact_waypoints": 8}


def length(state, order):
    """独立逐边计算，返回边仅计入一次。"""
    route = [state["position"], *(state["waypoints"][i] for i in order), state["goal"]]
    return float(sum(np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b in zip(route[:-1], route[1:])))


class DistanceTourTests(unittest.TestCase):
    def test_exact_eight_waypoints_matches_independent_enumeration(self):
        state = context(8)
        state["waypoints"] = np.array([[71, 120], [75, 21], [87, 92], [130, 59],
                                       [145, 113], [29, 78], [39, 155], [165, 150]], dtype=float)
        state["position"] = state["goal"] = np.array([5., 5.])
        orders = itertools.permutations(range(8))
        expected, expected_length = min(((order, length(state, order)) for order in orders), key=lambda pair: pair[1])
        selector = make_selector(SETTINGS)
        self.assertEqual(selector(state), expected[0])
        event = selector.trace[-1]
        self.assertAlmostEqual(event["planned_tour_length"], expected_length)
        self.assertEqual(event["planned_sequence"], [*expected, -1])
        self.assertAlmostEqual(event["planned_tour_length"], 568.124, places=3)

    def test_zero_one_return_once_and_capacity(self):
        state = context(0)
        state["goal"] = np.array([23., 24.])
        selector = make_selector(SETTINGS)
        self.assertEqual(selector(state), -1)
        self.assertEqual(selector.trace[-1]["planned_sequence"], [-1])
        self.assertEqual(selector.trace[-1]["planned_tour_length"], 5.)
        self.assertTrue(selector.trace[-1]["forced_goal"])
        state = context(1)
        selector = make_selector(SETTINGS)
        self.assertEqual(selector(state), 0)
        self.assertEqual(selector.trace[-1]["planned_sequence"], [0, -1])
        self.assertEqual(selector.trace[-1]["planned_tour_length"], 40.)
        with self.assertRaises(ValueError):
            make_selector(SETTINGS)(context(9))
        state = context(9)
        state["visited"][0] = 1
        self.assertNotEqual(make_selector(SETTINGS)(state), 0)

    def test_ties_keep_original_indices_and_replan_after_reach(self):
        state = context(3)
        state["waypoints"] = np.array([[40., 20.], [20., 40.], [40., 40.]])
        selector = make_selector(SETTINGS)
        self.assertEqual(selector(state), 0)
        self.assertEqual(selector.trace[0]["planned_sequence"], [0, 2, 1, -1])
        state["position"] = state["waypoints"][0].copy()
        state["visited"][0] = 1
        state["metrics"] = dict(zip(METRICS, [22., 9., 1000., .1]))
        state["step_count"] = 18
        selector(state)
        self.assertEqual(selector.trace[0]["actual_costs"], [22., 9., 1000., .1])
        self.assertTrue(selector.trace[0]["actual_target_reached"])
        self.assertNotIn(0, selector.trace[-1]["planned_sequence"])
        selector.finish(state)
        selector.finish(state)
        self.assertEqual(selector.trace[-1]["actual_costs"], [0.] * 4)
        self.assertEqual(selector.summary()["decision_count"], 2)
        self.assertGreaterEqual(selector.summary()["planning_seconds"], 0)

    def test_only_geometry_affects_selection_and_no_fake_four_costs(self):
        state = context(3)
        original = copy.deepcopy(state)
        first = make_selector(SETTINGS)
        first(state)
        altered = copy.deepcopy(state)
        altered.update(current=np.array([1000., -1000.]), heading=8., left_thrust=-400.,
                       obstacles=[{"x": 30., "y": 20., "radius": 100.}])
        second = make_selector(SETTINGS)
        second(altered)
        self.assertEqual(first.trace[0]["planned_sequence"], second.trace[0]["planned_sequence"])
        self.assertEqual(first.trace[0]["planned_tour_length"], second.trace[0]["planned_tour_length"])
        for key in ("raw_costs", "costs", "score", "tour_costs", "tour_score"):
            self.assertNotIn(key, first.trace[0])
        for key in ("position", "waypoints", "visited", "velocity", "current"):
            np.testing.assert_array_equal(state[key], original[key])
        with self.assertRaises(ValueError):
            estimate_leg(state, [50., 20.], SETTINGS)

    def test_no_calibration_needed_and_cli_override_works(self):
        resolved = resolve_decision_config(SETTINGS, calibration_path="missing.json", pretrained="missing.pt")
        self.assertEqual(resolved, SETTINGS)
        self.assertEqual(resolve_config(SETTINGS), SETTINGS)
        self.assertNotIn("calibration", decision_for_checkpoint({"decision": SETTINGS}))
        parser = argparse.ArgumentParser()
        self.assertEqual(parse_decisions(parser, ["distance=distance_tour"], {"distance"}),
                         {"distance": "distance_tour"})
        for invalid in ({**SETTINGS, "version": 2}, {**SETTINGS, "max_exact_waypoints": 9},
                        {**SETTINGS, "max_exact_waypoints": True}):
            with self.assertRaises(ValueError):
                resolve_decision_config(invalid)

    def test_independent_entry_requires_only_source_and_dispatches_actor_only(self):
        config = load_experiment_config("experiments/pi1_distance_tour/config.json")
        self.assertEqual(config["decision"], SETTINGS)
        self.assertEqual(config["experiment"]["transfer_mode"], "actor_only")
        with patch("trainer.train") as training:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                experiment_main("pi1_distance_tour", ["--device", "cpu"])
            training.assert_not_called()
        with tempfile.TemporaryDirectory() as directory, patch("trainer.train", return_value=Path(directory)) as training:
            experiment_main("pi1_distance_tour", ["--pretrained", "source.pt", "--device", "cpu",
                                                  "--smoke-test", "--output-root", directory])
            self.assertEqual(training.call_count, 1)
            args, kwargs = training.call_args
            self.assertEqual(args[0]["decision"], SETTINGS)
            self.assertEqual(args[1], "closed")
            self.assertEqual(kwargs["pretrained"], Path("source.pt"))

    def test_checkpoint_restores_distance_and_transfer_provenance_has_sha(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            source_path, path = Path(directory) / "source.pt", Path(directory) / "distance.pt"
            config = load_experiment_config("experiments/pi1_direct/config.json")
            config["algorithm"].update(hidden_sizes=[8, 8], batch_size=4, buffer_size=32)
            env = build_env(config, "closed")
            encoder = create_encoder(env, config["observation"])
            source = Agent(45, 2, config["algorithm"], "cpu", 0)
            source_metadata = {"config": config, "encoder": encoder.to_dict(), "seed": 0,
                               "experiment": "pi1_direct", "global_step": 12,
                               "training_budget_steps": 12, "new_training_steps": 12, "task": "open"}
            source.save(source_path, source_metadata)
            destination = Agent(45, 2, config["algorithm"], "cpu", 1)
            provenance = initialize_pretrained(destination, source_path, encoder)
            self.assertEqual(provenance["sha256"], hashlib.sha256(source_path.read_bytes()).hexdigest())
            metadata = {**source_metadata, "decision": SETTINGS, "experiment": "pi1_distance_tour", "task": "closed"}
            destination.save(path, metadata)
            restored, restored_encoder, restored_metadata = load_checkpoint(path, "cpu")
            self.assertEqual(restored_metadata["decision"], SETTINGS)
            config["decision"] = restored_metadata["decision"]
            target = build_env(config, "closed")
            observation, _ = target.reset(seed=123)
            self.assertEqual(target.target_selector.strategy, "distance_tour")
            state = restored_encoder(observation)
            np.testing.assert_array_equal(restored.act(state, deterministic=True),
                                          destination.act(state, deterministic=True))
            metadata.pop("decision")
            metadata["config"].pop("decision", None)
            destination.save(path, metadata)
            with self.assertRaises(ValueError):
                load_checkpoint(path, "cpu")
            target.close()
            env.close()


if __name__ == "__main__":
    unittest.main()
