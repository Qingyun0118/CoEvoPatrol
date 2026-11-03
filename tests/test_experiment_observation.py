"""验证实验端点分布、初始状态与跨任务观测接口。"""

import copy
import json
import unittest

import numpy as np

from Env.env import USVEnv
from Env.observation import ObservationEncoder, create_encoder, encoder_from_metadata


def environment(count=0, **changes):
    """用稀疏场景隔离起终点采样和编码行为。"""
    options = dict(num_waypoints=count, num_obstacles=0, num_vortices=0,
                   perception_noise=False, target_selection="nearest_on_reach")
    options.update(changes)
    return USVEnv(**options)


def sampling(probabilities):
    """按显式概率选择一种航段角色，便于检查基地与内点约束。"""
    return dict(mode="random_leg", base=[5., 5.], probabilities=probabilities)


class RandomLegTests(unittest.TestCase):
    def test_all_leg_roles_and_fixed_object_clearance(self):
        for kind in range(3):
            probabilities = [float(i == kind) for i in range(3)]
            env = environment(endpoint_sampling=sampling(probabilities),
                              num_obstacles=1, obstacles=[(90., 90., 4.)],
                              num_vortices=1, vortices=[(130., 70., 6., 1., False)])
            for seed in range(5):
                env.reset(seed=seed)
                base = np.array([5., 5.])
                self.assertEqual(np.array_equal(env.start, base), kind == 1)
                self.assertEqual(np.array_equal(env.goal, base), kind == 2)
                self.assertFalse(env.closed_loop)
                self.assertGreaterEqual(np.linalg.norm(env.goal - env.start),
                                        max(env.clearance, 2 * env.visit_radius))
                margin = env.robot.r + env.visit_radius + env.waypoint_boundary_clearance
                for point in (env.start, env.goal):
                    if not np.array_equal(point, base):
                        self.assertTrue(np.all(point >= margin))
                        self.assertTrue(np.all(point <= env.map_size - margin))
                    self.assertGreater(np.linalg.norm(point - [90., 90.]),
                                       4. + env.robot.r + env.clearance)
                    self.assertGreater(np.linalg.norm(point - [130., 70.]), 6. + env.clearance)

    def test_generated_objects_respect_sampled_endpoints(self):
        env = environment(endpoint_sampling=sampling([.5, .25, .25]),
                          num_obstacles=3, num_vortices=2)
        env.reset(seed=71)
        for point in (env.start, env.goal):
            for obstacle in env.obstacles:
                self.assertGreater(np.linalg.norm(point - [obstacle.x, obstacle.y]),
                                   obstacle.radius + env.robot.r + env.clearance)
            for vortex in env.vortices:
                self.assertGreater(np.linalg.norm(point - [vortex.x, vortex.y]),
                                   vortex.core_radius + env.clearance)

    def test_reproducible_layout_and_heading_are_independent_of_steps(self):
        options = dict(endpoint_sampling=sampling([.5, .25, .25]),
                       random_initial_heading=True, num_obstacles=3, num_vortices=2,
                       perception_noise=True)
        first, second = environment(**options), environment(**options)
        first.reset(seed=34)
        second.reset(seed=34)
        self.assertEqual(first.get_scene(), second.get_scene())
        first.step([.2, -.1])
        for _ in range(7):
            first._get_observation()
        first.reset()
        second.reset()
        self.assertEqual(first.get_scene(), second.get_scene())

    def test_snapshot_freezes_endpoints_and_actual_initial_heading(self):
        env = environment(endpoint_sampling=sampling([.5, .25, .25]),
                          random_initial_heading=True)
        observation, _ = env.reset(seed=53)
        theta = float(env.robot.theta)
        np.testing.assert_allclose(observation["ego"][2:4], [np.sin(theta), np.cos(theta)])
        self.assertAlmostEqual(env.trajectory[0][2], theta)
        env.step([1., -1.])
        scene = json.loads(json.dumps(env.get_scene()))
        self.assertAlmostEqual(scene["initial_heading"], theta)
        self.assertIsNone(scene["endpoint_sampling"])
        self.assertFalse(scene["random_initial_heading"])
        restored = USVEnv(**scene, perception_noise=False)
        for seed in (5, 63):
            restored_observation, _ = restored.reset(seed=seed)
            np.testing.assert_array_equal(restored.start, scene["start"])
            np.testing.assert_array_equal(restored.goal, scene["goal"])
            self.assertAlmostEqual(restored.robot.theta, theta)
            np.testing.assert_array_equal(restored_observation["ego"], observation["ego"])

    def test_explicit_heading_precedes_random_and_legacy_heading_is_unchanged(self):
        env = environment(initial_heading=-.7, random_initial_heading=True)
        observation, _ = env.reset(seed=1)
        self.assertAlmostEqual(env.robot.theta, 2 * np.pi - .7)
        self.assertAlmostEqual(env.trajectory[0][2], env.robot.theta)
        np.testing.assert_allclose(observation["ego"][2:4], [np.sin(-.7), np.cos(-.7)])
        legacy = environment()
        legacy.reset(seed=1)
        self.assertAlmostEqual(legacy.robot.theta, np.pi / 4)
        scene = legacy.get_scene()
        for key in ("initial_heading", "endpoint_sampling", "random_initial_heading"):
            scene.pop(key)
        restored = USVEnv(**scene)
        restored.reset(seed=1)
        self.assertAlmostEqual(restored.robot.theta, np.pi / 4)

    def test_invalid_random_leg_inputs_and_impossible_sampling(self):
        for options in (dict(count=1), dict(closed_loop=True),
                        dict(endpoint_sampling=sampling([.5, .5, .5])),
                        dict(initial_heading=float("nan"))):
            arguments = dict(endpoint_sampling=sampling([1., 0., 0.]))
            arguments.update(options)
            with self.assertRaises(ValueError):
                environment(**arguments)
        impossible = environment(map_size=(15., 15.), start=(5., 5.), goal=(10., 10.),
                                 endpoint_sampling=sampling([1., 0., 0.]))
        with self.assertRaisesRegex(RuntimeError, "too small"):
            impossible.reset(seed=4)


class ExperimentEncoderTests(unittest.TestCase):
    def test_local_goal_is_identical_across_counts_and_hides_route_context(self):
        zero, full = environment(), environment(3)
        zero_observation, _ = zero.reset(seed=3)
        full_observation, _ = full.reset(seed=3)
        encoder = create_encoder(zero, {"profile": "local_goal"})
        encoder.validate_env(full)
        for key in ("ego", "target", "current", "obstacles", "obstacle_mask"):
            full_observation[key] = zero_observation[key].copy()
        full_observation["goal"][:] = [-100., 50.]
        full_observation["visited"][:] = 1
        original = copy.deepcopy(full_observation)
        encoded = encoder(full_observation)
        self.assertEqual(encoded.shape, (45,))
        self.assertEqual(encoded.dtype, np.float32)
        np.testing.assert_array_equal(encoded, encoder(zero_observation))
        np.testing.assert_array_equal(encoded[9:11], encoded[11:13])
        for key in original:
            np.testing.assert_array_equal(full_observation[key], original[key])

    def test_route_capacity_padding_mask_and_real_visit_counts(self):
        encoder = create_encoder(environment(), {"profile": "route_padded", "waypoint_capacity": 3})
        for count in range(4):
            env = environment(count)
            observation, info = env.reset(seed=9)
            encoder.validate_env(env)
            encoded = encoder(observation)
            self.assertEqual(encoded.shape, (57,))
            np.testing.assert_array_equal(encoded[-3:], [float(i < count) for i in range(3)])
            positions = encoded[13:19].reshape(3, 2)
            np.testing.assert_allclose(positions[:count], observation["waypoints"] / np.hypot(200., 200.))
            np.testing.assert_array_equal(positions[count:], np.zeros((3 - count, 2)))
            np.testing.assert_array_equal(encoded[19:22], np.zeros(3))
            self.assertEqual(info["num_visited"], 0)
            self.assertEqual(len(observation["visited"]), count)
        with self.assertRaises(ValueError):
            encoder.validate_env(environment(4))

    def test_metadata_roundtrips_and_same_dimension_profiles_cannot_be_confused(self):
        for settings in (None, {"profile": "local_goal"},
                         {"profile": "route_padded", "waypoint_capacity": 3}):
            env = environment()
            observation, _ = env.reset(seed=6)
            encoder = create_encoder(env, settings)
            metadata = json.loads(json.dumps(encoder.to_dict()))
            for restored in (encoder_from_metadata(metadata), ObservationEncoder.from_dict(metadata)):
                restored.validate_env(env)
                np.testing.assert_array_equal(restored(observation), encoder(observation))
        padded = create_encoder(environment(), {"profile": "route_padded", "waypoint_capacity": 3})
        legacy = ObservationEncoder(environment(4))
        self.assertEqual(padded.state_dim, legacy.state_dim)
        self.assertNotEqual(padded.to_dict(), legacy.to_dict())
        for key, value in (("version", 1), ("goal_reference", "target"),
                           ("order", list(ObservationEncoder.ORDER)), ("waypoint_mask", "padding=1")):
            corrupted = padded.to_dict()
            corrupted[key] = value
            with self.assertRaises(ValueError):
                encoder_from_metadata(corrupted)

    def test_profile_layout_checks_and_legacy_fixed_count(self):
        source = environment()
        for settings in (None, {"profile": "local_goal"}, {"profile": "route_padded"}):
            encoder = create_encoder(source, settings)
            for other in (environment(max_objects=4), environment(sensor_range=21.),
                          environment(map_size=(210., 200.))):
                with self.assertRaises(ValueError):
                    encoder.validate_env(other)
        with self.assertRaises(ValueError):
            ObservationEncoder(source).validate_env(environment(1))
        with self.assertRaises(ValueError):
            create_encoder(source, {"profile": "unknown"})


if __name__ == "__main__":
    unittest.main()
