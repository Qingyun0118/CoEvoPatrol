"""固定诊断场景只验收几何与复现，不借助任何控制策略筛选。"""

import copy
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.decision_pipeline.design_scenarios import (
    BASE, DEFAULT_OUTPUT, _prefix_clear, generate_case, nearest_order,
    optimal_order, task_config, validate_case, validate_suite,
)
from experiments.scenes import load_or_create_suite
from runtime import PROJECT_ROOT, build_env, create_encoder


class DecisionScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = PROJECT_ROOT / DEFAULT_OUTPUT
        cls.suite = json.loads((cls.folder / "test.json").read_text(encoding="utf-8"))

    def test_all_thirty_cases_pass_complete_geometry_and_mechanism_validation(self):
        checks = validate_suite(copy.deepcopy(self.suite))
        self.assertEqual(len(checks), 30)
        for check in checks.values():
            self.assertEqual(check["object_counts"], [8, 20, 8])
            self.assertTrue(check["reference_connected"])
            self.assertTrue(check["physical_clearance"])
            self.assertTrue(check["mechanism_verified"])
        layouts = {json.dumps(case["scene"], sort_keys=True) for case in self.suite["cases"]}
        self.assertEqual(len(layouts), 30)
        self.assertTrue(self.suite["design_only"])
        self.assertFalse(self.suite["model_evaluation_performed"])

    def test_seeded_regeneration_matches_saved_order_turn_and_detour_cases(self):
        indexed = {case["case_id"]: case for case in self.suite["cases"]}
        for family, number in (("order", 0), ("turn", 9), ("detour", 9)):
            with self.subTest(family=family):
                self.assertEqual(generate_case(family, number), indexed[f"{family}_{number + 1:02d}"])

    def test_existing_suite_reader_and_local_goal_encoder_replay_all_layouts(self):
        config = task_config()
        loaded = load_or_create_suite(config, config["evaluation"]["test_seeds"], self.folder / "test.json")
        self.assertEqual(loaded, self.suite)
        for case in loaded["cases"]:
            with self.subTest(case=case["case_id"]):
                env = build_env(config, "closed", scene=case["scene"])
                try:
                    first, _ = env.reset(seed=case["seed"])
                    encoder = create_encoder(env, {"profile": "local_goal"})
                    self.assertEqual(encoder(first).shape, (45,))
                    self.assertEqual(env.get_scene(), case["scene"])
                    self.assertEqual(env.max_steps, 2000)
                    np.testing.assert_array_equal(env.robot.velocity_r, case["initial_state"]["velocity_r"])
                    np.testing.assert_array_equal(env.robot.velocity, case["initial_state"]["velocity"])
                    self.assertEqual(env.robot.theta, 0.)
                    second, _ = env.reset(seed=case["seed"])
                    for key in first:
                        np.testing.assert_array_equal(first[key], second[key])
                finally:
                    env.close()

    def test_case_files_and_geometric_tour_evidence_are_consistent(self):
        for case in self.suite["cases"]:
            saved = json.loads((self.folder / "cases" / f"{case['case_id']}.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, case)
            if case["design"]["mechanism"] == "order":
                points = np.array(case["scene"]["waypoints"])
                _, near_length = nearest_order(points)
                _, best_length = optimal_order(points)
                self.assertGreaterEqual(near_length / best_length, 1.2)

    def test_invalid_capacity_seed_isolation_and_mechanism_metadata_are_rejected(self):
        broken = copy.deepcopy(self.suite)
        broken["env"]["num_waypoints"] = 7
        with self.assertRaisesRegex(ValueError, "环境参数"):
            validate_suite(broken)
        broken = copy.deepcopy(self.suite)
        broken["seeds"][0] = 10000
        with self.assertRaisesRegex(ValueError, "种子"):
            validate_suite(broken)
        broken = copy.deepcopy(self.suite["cases"][10])
        broken["design"]["angle_bin"] = [0, 10]
        with self.assertRaisesRegex(ValueError, "转向机制"):
            validate_case(broken)

    def test_passive_visits_and_fabricated_clearance_certificate_do_not_pass_unchecked(self):
        points = np.array([(60., 60.), (32.5, 32.5), (160., 30.), (160., 60.),
                           (160., 90.), (160., 120.), (160., 150.), (160., 180.)])
        self.assertFalse(_prefix_clear(points, list(range(8)), 0))
        self.assertLess(np.linalg.norm(points[1] - (BASE + points[0]) / 2), 1e-9)
        case = copy.deepcopy(self.suite["cases"][-1])
        correct = case["design"]["clearance_certificate"]["minimum_gap"]
        case["design"]["clearance_certificate"]["minimum_gap"] = 999.
        validate_case(case)
        self.assertEqual(case["design"]["clearance_certificate"]["minimum_gap"], correct)
        self.assertGreaterEqual(correct, 30.)


if __name__ == "__main__":
    unittest.main()
