"""验证活动目标、进展奖励同步和固定尺度编码，不依赖策略训练。"""

import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from Env import ObservationEncoder, USVEnv


def make_env(**changes):
    """使用无流、无障碍固定场景隔离目标状态行为。"""
    kwargs = dict(map_size=(200., 200.), start=(10., 20.), goal=(150., 20.),
                  waypoints=[(30., 20.), (50., 20.), (70., 20.)],
                  obstacles=[], vortices=[], background_current=(0., 0.),
                  perception_noise=False, target_selection="nearest_on_reach")
    kwargs.update(changes)
    if kwargs.get("closed_loop") and "goal" not in changes:
        kwargs.pop("goal")
    env = USVEnv(**kwargs)
    env.reset(seed=173)
    return env


def place(env, point):
    """仅定位测试船体，不修改环境的活动目标或访问状态。"""
    env.robot.reset(point, 0., env.get_current_velocity(*point))


def scripted_step(env, positions):
    """用已知子步位移验证切换时机，水动力本身由独立对照测试覆盖。"""
    positions = iter(positions)

    def move(action, current_velocity, is_new_action=False, **_kwargs):
        env.robot.x, env.robot.y = next(positions)

    with patch.object(env.robot, "update_state", side_effect=move):
        return env.step([0., 0.])


class TargetSelectionTests(unittest.TestCase):
    def assert_target(self, env, observation, info, index):
        self.assertEqual(info["target_index"], index)
        target = env.goal if index < 0 else env.waypoints[index]
        np.testing.assert_allclose(observation["target"],
                                   (target - env.robot.position) @ env.robot.rotation(), atol=1e-6)
        self.assertTrue(env.observation_space.contains(observation))

    def test_initial_nearest_tie_and_mode_validation(self):
        env = make_env(waypoints=[(20., 30.), (20., 10.)])
        observation, info = env.reset(seed=173)
        self.assert_target(env, observation, info, 0)
        with self.assertRaises(ValueError):
            USVEnv(target_selection="unknown")

    def test_locked_target_survives_closer_alternative(self):
        for mode, expected in (("nearest_on_reach", 0), ("nearest_each_step", 1)):
            with self.subTest(mode=mode):
                env = make_env(target_selection=mode)
                place(env, (48., 30.))
                observation, _, terminated, truncated, info = env.step([0., 0.])
                self.assertFalse(terminated or truncated)
                self.assert_target(env, observation, info, expected)

    def test_incidental_visit_does_not_replace_locked_target(self):
        env = make_env()
        place(env, env.waypoints[1])
        observation, reward, _, _, info = env.step([0., 0.])
        self.assertEqual(info["new_waypoints"], [1])
        self.assert_target(env, observation, info, 0)
        self.assertAlmostEqual(reward, env.timestep_penalty + env.waypoint_reward)
        _, reward, _, _, info = env.step([0., 0.])
        self.assertEqual(info["new_waypoints"], [])
        self.assertAlmostEqual(reward, env.timestep_penalty)
        place(env, env.waypoints[0])
        observation, _, _, _, info = env.step([0., 0.])
        self.assert_target(env, observation, info, 2)
        self.assertEqual(info["visit_order"], [1, 0])

    def test_switch_uses_reach_substep_position_and_frozen_reward(self):
        env = make_env(waypoints=[(30., 20.), (34., 20.), (28., 30.)])
        observation, reward, terminated, truncated, info = scripted_step(
            env, [(30., 20.)] + [(28., 26.)] * 9)
        self.assertFalse(terminated or truncated)
        # 到达首点时第二点最近；控制步末第三点更近，也不能抢占锁定目标。
        self.assert_target(env, observation, info, 1)
        self.assertEqual(info["new_waypoints"], [0])
        expected = env.timestep_penalty + 20. - np.hypot(2., 6.) + env.waypoint_reward
        self.assertAlmostEqual(reward, expected)

    def test_rollout_fork_finishes_reach_step_without_changing_live_state(self):
        env = make_env(waypoints=[(30., 20.), (50., 20.)],
                       obstacles=[(32., 32., 4.)], perception_noise=True, max_steps=2)
        place(env, (28.5, 20.))
        branches = []

        def select_next(context):
            fork, obs, info = env.fork_for_rollout(lambda _: 1)
            branches.append((fork, obs, info))
            return 1

        env.target_selector = select_next
        observation, _, _, _, info = env.step([1., 0.5])
        self.assertEqual(len(branches), 1)
        fork, fork_obs, fork_info = branches[0]
        try:
            self.assertEqual(fork_info["step_count"], 1)
            self.assertEqual(fork_info["num_visited"], 1)
            self.assertEqual(fork.robot.left_thrust, 500.)
            self.assertAlmostEqual(fork_info["elapsed_time"], info["elapsed_time"])
            np.testing.assert_array_equal(fork.trajectory, env.trajectory[1:])
            for key in observation:
                np.testing.assert_array_equal(fork_obs[key], observation[key])

            action = [0., 0.]
            predicted, _, _, fork_truncated, _ = fork.step(action)
            self.assertTrue(fork_truncated)
            self.assertEqual(env.step_count, 1)
            real, _, _, truncated, _ = env.step(action)
            self.assertTrue(truncated)
            for key in real:
                np.testing.assert_array_equal(predicted[key], real[key])
        finally:
            fork.close()
            env.close()

    def test_multiple_and_simultaneous_visits(self):
        env = make_env(waypoints=[(30., 20.), (34., 20.), (70., 20.)])
        observation, reward, _, _, info = scripted_step(
            env, [(30., 20.), (34., 20.)] + [(34., 20.)] * 8)
        self.assertEqual(info["new_waypoints"], [0, 1])
        self.assert_target(env, observation, info, 2)
        self.assertAlmostEqual(reward, env.timestep_penalty + 20. - 4. + 2*env.waypoint_reward)
        env = make_env(waypoints=[(30., 20.), (31., 20.), (70., 20.)])
        observation, _, _, _, info = scripted_step(env, [(30., 20.)] * 10)
        self.assertEqual(info["new_waypoints"], [0, 1])
        self.assert_target(env, observation, info, 2)

    def test_closed_return_and_empty_waypoints(self):
        env = make_env(closed_loop=True, waypoints=[(30., 20.)])
        _, _, terminated, truncated, _ = env.step([0., 0.])
        self.assertFalse(terminated or truncated)
        place(env, env.waypoints[0])
        observation, _, terminated, truncated, info = env.step([0., 0.])
        self.assertFalse(terminated or truncated)
        self.assert_target(env, observation, info, -1)
        place(env, env.start)
        observation, _, terminated, truncated, info = env.step([0., 0.])
        self.assertTrue(terminated and not truncated and info["success"])
        self.assert_target(env, observation, info, -1)
        env = make_env(closed_loop=True, waypoints=[])
        observation, info = env.reset(seed=173)
        self.assert_target(env, observation, info, -1)
        self.assertFalse(info["success"])
        _, _, terminated, truncated, info = env.step([0., 0.])
        self.assertTrue(terminated and not truncated and info["success"])

    def test_timeout_has_switched_next_target(self):
        env = make_env(closed_loop=True, waypoints=[(30., 20.)], max_steps=1)
        observation, _, terminated, truncated, info = scripted_step(env, [(30., 20.)] * 10)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "time_limit")
        self.assert_target(env, observation, info, -1)
        np.testing.assert_array_equal(observation["visited"], [1])

    def test_collision_does_not_skip_waypoint_visit(self):
        env = make_env(waypoints=[(52., 20.)], obstacles=[(45., 20., 4.)])
        observation, _, terminated, truncated, info = scripted_step(env, [(50., 20.)] * 10)
        self.assertFalse(terminated or truncated)
        self.assertTrue(info["collision"])
        self.assertEqual(info["num_visited"], 1)
        self.assert_target(env, observation, info, -1)

    def test_snapshot_and_reset_restore_mode_and_initial_target(self):
        env = make_env()
        place(env, env.waypoints[0])
        env.step([0., 0.])
        scene = env.get_scene()
        self.assertEqual(scene["target_selection"], "nearest_on_reach")
        restored = USVEnv(**scene)
        observation, info = restored.reset(seed=173)
        self.assertEqual(info["num_visited"], 0)
        self.assert_target(restored, observation, info, 0)
        observation, info = env.reset(seed=173)
        self.assert_target(env, observation, info, 0)


class ObservationEncoderTests(unittest.TestCase):
    def test_physical_scales_layout_and_input_immutability(self):
        env = make_env(map_size=(100., 200.), goal=(90., 180.),
                       waypoints=[(30., 20.), (50., 20.)], max_objects=2)
        encoder = ObservationEncoder(env)
        diagonal = np.hypot(100., 200.)
        observation = {
            "ego": np.array([50., 100., 1., 0., 10., -5., 2., 1000., -500.]),
            "target": np.array([diagonal, -diagonal]),
            "goal": np.array([-diagonal, diagonal]),
            "waypoints": np.array([[diagonal/2, 0.], [0., -diagonal/2]]),
            "visited": np.array([1, 0], dtype=np.int8),
            "current": np.array([5., -10.]),
            "obstacles": np.array([[20., -40., 5., -10., 4.], [0., 0., 0., 0., 0.]]),
            "obstacle_mask": np.array([1, 0], dtype=np.int8),
        }
        saved = copy.deepcopy(observation)
        expected = np.array([
            .5, .5, 1., 0., 2., -1., 2., 1., -.5,
            1., -1., -1., 1., .5, 0., 0., -.5, 1., 0., 1., -2.,
            1., -2., 1., -2., .2, 0., 0., 0., 0., 0., 1., 0.,
        ], dtype=np.float32)
        actual = encoder(observation)
        self.assertEqual(actual.shape, (33,))
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        for name in observation:
            np.testing.assert_array_equal(observation[name], saved[name])
        metadata = json.loads(json.dumps(encoder.to_dict()))
        self.assertEqual((metadata["N"], metadata["K"], metadata["state_dim"]), (2, 2, 33))
        np.testing.assert_array_equal(actual, ObservationEncoder.from_dict(metadata)(observation))

    def test_encoder_checks_counts_and_metadata(self):
        env = make_env()
        observation, _ = env.reset(seed=173)
        encoder = ObservationEncoder(env)
        self.assertEqual(encoder.state_dim, 15 + 3*3 + 6*5)
        for name, shape in (("waypoints", (2, 2)), ("visited", (2,)),
                            ("obstacles", (4, 5)), ("obstacle_mask", (4,))):
            with self.subTest(field=name):
                invalid = copy.deepcopy(observation)
                invalid[name] = np.zeros(shape)
                with self.assertRaises(ValueError):
                    encoder(invalid)
        invalid = copy.deepcopy(observation)
        invalid["target"][0] = np.nan
        with self.assertRaises(ValueError):
            encoder(invalid)
        for name, value in (("version", 999), ("order", []),
                            ("scales", {}), ("state_dim", 999)):
            with self.subTest(metadata=name):
                invalid = encoder.to_dict()
                invalid[name] = value
                with self.assertRaises(ValueError):
                    ObservationEncoder.from_dict(invalid)

    def test_empty_categories_and_default_dimension(self):
        env = make_env(waypoints=[], max_objects=0)
        observation, _ = env.reset(seed=173)
        encoded = ObservationEncoder(env)(observation)
        self.assertEqual(encoded.shape, (15,))
        self.assertTrue(np.all(np.isfinite(encoded)))
        self.assertEqual(ObservationEncoder(USVEnv()).state_dim, 57)


if __name__ == "__main__":
    unittest.main()
