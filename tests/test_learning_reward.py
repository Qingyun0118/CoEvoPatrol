"""验证学习奖励叠加真实累计指标差，保留原奖励和环境行为。"""

import copy
import unittest

import numpy as np

from Env.env import Robot
from Env.rewards import compute_learning_reward, resolve_learning_reward
from tests.test_env_collisions import environment
from tests.test_env_targets import make_env, scripted_step


SETTINGS = {"profile": "legacy_plus_ecs", "energy_coefficient": 5e-5,
            "smoothness_coefficient": 1.499683}


def metrics(env):
    """读取已累计的真实指标，不生成新观测或计算近似运动指标。"""
    return {name: getattr(env, name) for name in ("energy_proxy", "path_smoothness")}


class LearningRewardTests(unittest.TestCase):
    def assert_adjustment(self, native, before, after):
        learning, terms = compute_learning_reward(native, before, after, SETTINGS)
        energy = 5e-5 * (after["energy_proxy"] - before["energy_proxy"])
        smoothness = 1.499683 * (after["path_smoothness"] - before["path_smoothness"])
        self.assertAlmostEqual(learning, native - energy - smoothness)
        self.assertEqual(
            set(terms),
            {"native_reward", "learning_reward", "energy_penalty", "smoothness_penalty", "damage_penalty", "collision_relief"},
        )
        self.assertAlmostEqual(terms["native_reward"], native)
        self.assertAlmostEqual(terms["learning_reward"], learning)
        self.assertAlmostEqual(terms["energy_penalty"], energy)
        self.assertAlmostEqual(terms["smoothness_penalty"], smoothness)
        return learning, terms

    def test_legacy_needs_no_metrics_and_zero_coefficients_preserve_native_reward(self):
        expected = {"profile": "legacy", "energy_coefficient": 0., "smoothness_coefficient": 0.}
        self.assertEqual(resolve_learning_reward(), expected)
        self.assertEqual(resolve_learning_reward({"energy_coefficient": -100.}), expected)
        for native in (-72.5, 0., 50.25):
            learning, terms = compute_learning_reward(native)
            self.assertEqual(learning, native)
            self.assertEqual(terms["energy_penalty"], 0.)
            self.assertEqual(terms["smoothness_penalty"], 0.)
            before = {"energy_proxy": 500., "path_smoothness": 1.}
            after = {"energy_proxy": 2000., "path_smoothness": 5.}
            learning, _ = compute_learning_reward(native, before, after, {"profile": "legacy_plus_ecs"})
            self.assertEqual(learning, native)

    def test_configuration_rejects_negative_nonfinite_coefficients_and_unknown_profile(self):
        for name in ("energy_coefficient", "smoothness_coefficient"):
            for value in (-1., float("inf"), float("nan")):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    resolve_learning_reward({**SETTINGS, name: value})
        with self.assertRaises(ValueError):
            resolve_learning_reward({"profile": "unknown"})
        with self.assertRaises(ValueError):
            resolve_learning_reward("legacy_plus_ecs")
        original = copy.deepcopy(SETTINGS)
        self.assertEqual(resolve_learning_reward(SETTINGS), original)
        self.assertEqual(SETTINGS, original)

    def test_only_true_increment_is_penalized_and_inputs_are_unchanged(self):
        before = {"energy_proxy": 5000., "path_smoothness": 11., "path_length": 100.}
        after = {"energy_proxy": 6500., "path_smoothness": 11.25, "path_length": 999.}
        saved = copy.deepcopy((before, after))
        _, terms = self.assert_adjustment(3., before, after)
        self.assertAlmostEqual(terms["energy_penalty"], .075)
        self.assertAlmostEqual(terms["smoothness_penalty"], 1.499683 * .25)
        self.assertEqual((before, after), saved)

    def test_metric_rollback_or_invalid_value_cannot_hide_cross_reset_delta(self):
        before = {"energy_proxy": 500., "path_smoothness": 1.}
        for key in before:
            for value in (0., -1., float("nan"), float("inf")):
                after = {"energy_proxy": 1000., "path_smoothness": 2., key: value}
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    compute_learning_reward(0., before, after, SETTINGS)
        with self.assertRaises(ValueError):
            compute_learning_reward(0., None, {}, SETTINGS)

    def test_energy_and_smoothness_use_every_physical_substep(self):
        env = make_env()
        self.addCleanup(env.close)
        env.robot.left_thrust, env.robot.right_thrust = 400., 600.
        before = metrics(env)
        positions = [(11., 20.), (11., 21.), (12., 21.), (12., 22.), (13., 22.),
                     (13., 23.), (14., 23.), (14., 24.), (15., 24.), (15., 25.)]
        _, native, terminated, truncated, info = scripted_step(env, positions)
        self.assertFalse(terminated or truncated)
        self.assertAlmostEqual(info["energy_proxy"], 1000. * .5)
        self.assertAlmostEqual(info["path_smoothness"], 9 * (np.pi / 2)**2)
        _, terms = self.assert_adjustment(native, before, info)
        self.assertAlmostEqual(terms["energy_penalty"], .025)
        self.assertAlmostEqual(terms["smoothness_penalty"], 1.499683 * 9 * (np.pi / 2)**2)

    def test_native_timestep_progress_visit_success_collision_and_boundary_all_remain(self):
        radius = Robot().r
        env = environment(goal=(radius, 21.), waypoints=[(radius, 21.)],
                          obstacles=[(4., 25., 1.)], progress_weight=1.,
                          rigid_body_collision=False, collision_damage_enabled=False)
        self.addCleanup(env.close)
        env.robot.left_thrust, env.robot.right_thrust = 400., -200.
        before = metrics(env)
        _, native, terminated, truncated, info = scripted_step(env, [(-5., 22.5)])
        self.assertTrue(terminated and not truncated and info["success"])
        self.assertTrue(info["step_collision"] and info["out_of_bounds"])
        self.assertEqual(info["new_waypoints"], [0])
        progress = np.linalg.norm(env.start - env.waypoints[0]) - 1.5
        self.assertAlmostEqual(native, -.1 + progress + 10. + 50. - 50. - 1.)
        learning, _ = self.assert_adjustment(native, before, info)
        self.assertAlmostEqual(learning, native - .0015)

    def test_early_success_penalizes_only_executed_substeps(self):
        env = make_env(waypoints=[], goal=(11., 20.))
        self.addCleanup(env.close)
        env.robot.left_thrust, env.robot.right_thrust = 400., 600.
        before = metrics(env)
        _, native, terminated, truncated, info = scripted_step(env, [(11., 20.)])
        self.assertTrue(terminated and not truncated)
        self.assertAlmostEqual(info["elapsed_time"], .05)
        self.assertAlmostEqual(info["energy_proxy"], 50.)
        _, terms = self.assert_adjustment(native, before, info)
        self.assertAlmostEqual(terms["energy_penalty"], .0025)

    def test_target_switch_does_not_reset_or_double_count_cross_leg_metrics(self):
        env = make_env(waypoints=[(30., 20.), (34., 20.), (28., 30.)])
        self.addCleanup(env.close)
        env.robot.left_thrust, env.robot.right_thrust = 400., 600.
        initial = metrics(env)
        _, first_native, _, _, first = scripted_step(env, [(30., 20.)] + [(28., 26.)] * 9)
        self.assertEqual(first["target_index"], 1)
        self.assertEqual(first["new_waypoints"], [0])
        first_metrics = metrics(env)
        _, second_native, _, _, second = scripted_step(env, [(29., 27.)] + [(29., 27.)] * 9)
        first_learning, first_terms = self.assert_adjustment(first_native, initial, first)
        second_learning, second_terms = self.assert_adjustment(second_native, first_metrics, second)
        self.assertAlmostEqual(first_terms["energy_penalty"] + second_terms["energy_penalty"], .05)
        total_penalty = 5e-5 * second["energy_proxy"] + 1.499683 * second["path_smoothness"]
        self.assertAlmostEqual(first_learning + second_learning, first_native + second_native - total_penalty)

    def test_timeout_keeps_last_control_step_physical_cost_and_reset_starts_at_zero(self):
        env = make_env(max_steps=1)
        self.addCleanup(env.close)
        env.robot.left_thrust, env.robot.right_thrust = 400., 600.
        before = metrics(env)
        _, native, terminated, truncated, info = scripted_step(env, [(11., 20.)] * 10)
        self.assertTrue(truncated and not terminated)
        self.assertEqual(info["termination_reason"], "time_limit")
        self.assertAlmostEqual(info["energy_proxy"], 500.)
        self.assert_adjustment(native, before, info)
        env.reset(seed=173)
        self.assertEqual(metrics(env), {"energy_proxy": 0., "path_smoothness": 0.})
        with self.assertRaisesRegex(ValueError, "跨reset"):
            compute_learning_reward(native, info, metrics(env), SETTINGS)

    def test_reward_calculation_does_not_consume_sensor_rng_or_change_next_observation(self):
        env = make_env(perception_noise=True, obstacles=[(50., 40., 4.)])
        baseline = make_env(perception_noise=True, obstacles=[(50., 40., 4.)])
        self.addCleanup(env.close)
        self.addCleanup(baseline.close)
        for _ in range(5):
            before = metrics(env)
            observed = env.step([.2, .1])
            expected = baseline.step([.2, .1])
            sensor_state = copy.deepcopy(env._sensor_rng.bit_generator.state)
            self.assert_adjustment(observed[1], before, observed[4])
            self.assertEqual(env._sensor_rng.bit_generator.state, sensor_state)
            for key in observed[0]:
                np.testing.assert_array_equal(observed[0][key], expected[0][key])
            self.assertEqual(observed[1:4], expected[1:4])
        np.testing.assert_array_equal(env.trajectory, baseline.trajectory)


if __name__ == "__main__":
    unittest.main()
