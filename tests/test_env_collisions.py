"""验证碰撞惩罚、边界约束及边缘目标，使用明确的几何和奖励基准。"""

import unittest
from unittest.mock import patch

import numpy as np

from Env.env import Robot, USVEnv


def environment(**changes):
    """关闭海流和感知噪声，默认屏蔽进展项以隔离各类惩罚。"""
    options = dict(map_size=(100., 100.), start=(10., 20.), goal=(90., 90.),
                   waypoints=[], obstacles=[], vortices=[],
                   background_current=(0., 0.), perception_noise=False,
                   progress_weight=0., target_selection="nearest_on_reach")
    options.update(changes)
    if options.get("closed_loop") and "goal" not in changes:
        options.pop("goal")
    env = USVEnv(**options)
    env.reset(seed=37)
    return env


def scripted_step(env, positions):
    """只指定原始子步位置，保留环境自己的裁剪、奖励和任务判定。"""
    positions = iter(positions)

    def move(action, current_velocity, is_new_action=False, **_kwargs):
        env.robot.x, env.robot.y = next(positions)

    with patch.object(env.robot, "update_state", side_effect=move):
        return env.step([0., 0.])


class CollisionAndBoundaryTests(unittest.TestCase):
    def test_repeated_contact_is_one_penalty_per_control_step_and_reset_clears(self):
        env = environment(obstacles=[(45., 20., 4.), (47., 20., 4.)])
        for count in (1, 2):
            _, reward, terminated, truncated, info = scripted_step(env, [(46., 20.)] * 10)
            self.assertFalse(terminated or truncated)
            self.assertTrue(info["collision"] and info["step_collision"])
            self.assertEqual(info["collision_steps"], count)
            self.assertIsNone(info["termination_reason"])
            self.assertAlmostEqual(reward, -50.1)
            self.assertAlmostEqual(info["elapsed_time"], count * .5)
        _, info = env.reset(seed=37)
        self.assertFalse(info["collision"] or info["step_collision"] or info["out_of_bounds"])
        self.assertEqual(info["collision_steps"], 0)

    def test_transient_contact_is_retained_after_leaving_in_same_step(self):
        env = environment(obstacles=[(45., 20., 4.)])
        _, reward, terminated, truncated, info = scripted_step(
            env, [(45., 20.)] + [(70., 20.)] * 9)
        self.assertFalse(terminated or truncated)
        self.assertTrue(info["collision"] and info["step_collision"])
        self.assertEqual(info["collision_steps"], 1)
        np.testing.assert_array_equal(env.robot.position, [70., 20.])
        self.assertAlmostEqual(reward, -50.1)

    def test_collision_history_survives_escape_and_later_success(self):
        env = environment(goal=(90., 20.), obstacles=[(45., 20., 4.)])
        scripted_step(env, [(45., 20.)] * 10)
        _, reward, _, _, info = scripted_step(env, [(70., 20.)] * 10)
        self.assertTrue(info["collision"])
        self.assertFalse(info["step_collision"])
        self.assertEqual(info["collision_steps"], 1)
        self.assertAlmostEqual(reward, -.1)
        _, reward, terminated, truncated, info = scripted_step(env, [(90., 20.)])
        self.assertTrue(terminated and not truncated and info["success"])
        self.assertTrue(info["collision"])
        self.assertFalse(info["step_collision"])
        self.assertEqual(info["termination_reason"], "success")
        self.assertAlmostEqual(reward, 49.9)

    def test_collision_can_end_only_by_timeout(self):
        env = environment(obstacles=[(45., 20., 4.)], max_steps=1)
        _, reward, terminated, truncated, info = scripted_step(env, [(45., 20.)] * 10)
        self.assertFalse(terminated)
        self.assertTrue(truncated and info["collision"])
        self.assertEqual(info["termination_reason"], "time_limit")
        self.assertAlmostEqual(info["elapsed_time"], .5)
        self.assertAlmostEqual(reward, -50.1)

    def test_success_and_collision_rewards_are_independent(self):
        # 终点自身与障碍留有船体净空，到达半径内的另一位置仍可能接触障碍。
        env = environment(goal=(86., 20.), obstacles=[(82., 20., 1.)])
        _, reward, terminated, truncated, info = scripted_step(env, [(84.5, 20.)])
        self.assertTrue(terminated and not truncated and info["success"])
        self.assertTrue(info["collision"] and info["step_collision"])
        self.assertAlmostEqual(reward, -.1)

    def test_all_edges_and_corners_are_clipped_without_terminating(self):
        for raw in ((-50., 40.), (150., 40.), (40., -50.), (40., 150.),
                    (-50., -50.), (150., 150.), (-50., 150.), (150., -50.)):
            with self.subTest(raw=raw):
                env = environment()
                r = env.robot.r
                _, reward, terminated, truncated, info = scripted_step(env, [raw] * 10)
                self.assertFalse(terminated or truncated or info["collision"])
                self.assertTrue(info["out_of_bounds"])
                self.assertIsNone(info["termination_reason"])
                expected = [min(max(value, r), 100. - r) for value in raw]
                np.testing.assert_allclose(env.robot.position, expected)
                self.assertTrue(np.all(np.asarray(env.trajectory)[:, :2] >= r))
                self.assertTrue(np.all(np.asarray(env.trajectory)[:, :2] <= 100. - r))
                self.assertAlmostEqual(reward, -1.1)

    def test_slide_along_edge_and_return_uses_actual_displacement(self):
        env = environment()
        r = env.robot.r
        env.robot.reset((r, 20.), 0., np.zeros(2))
        env.trajectory = [np.array([r, 20., 0.])]
        _, reward, _, _, info = scripted_step(env, [(-10., float(y)) for y in range(21, 31)])
        np.testing.assert_allclose(np.asarray(env.trajectory)[:, 0], r)
        self.assertAlmostEqual(info["path_length"], 10.)
        self.assertAlmostEqual(info["path_smoothness"], 0.)
        self.assertAlmostEqual(info["elapsed_time"], .5)
        self.assertAlmostEqual(reward, -1.1)
        _, reward, _, _, info = scripted_step(env, [(r + x, 30.) for x in range(1, 11)])
        self.assertFalse(info["out_of_bounds"])
        self.assertAlmostEqual(info["path_length"], 20.)
        self.assertAlmostEqual(info["path_smoothness"], (np.pi / 2)**2)
        self.assertAlmostEqual(reward, -.1)

    def test_progress_and_path_length_use_clipped_position(self):
        env = environment(goal=(90., 20.), progress_weight=1.)
        _, reward, _, _, info = scripted_step(env, [(-100., 20.)] * 10)
        r = env.robot.r
        self.assertAlmostEqual(info["path_length"], 10. - r)
        self.assertAlmostEqual(reward, -.1 + r - 10. - 1.)
        self.assertAlmostEqual(info["path_smoothness"], 0.)

    def test_contacts_preserve_dynamics_velocity_heading_and_thrust(self):
        scenarios = (("boundary", dict(start=(3., 40.)), [-1., .4, .2]),
                     ("collision", dict(start=(37., 20.), obstacles=[(45., 20., 4.)]),
                      [4., .4, .2]))
        for event, options, velocity in scenarios:
            with self.subTest(event=event):
                env = environment(rigid_body_collision=False, collision_damage_enabled=False, **options)
                env.robot.velocity_r = np.array(velocity)
                env.robot.left_thrust, env.robot.right_thrust = 123., 77.
                reference = Robot()
                reference.reset(env.robot.position, env.robot.theta, np.zeros(2))
                reference.velocity_r = env.robot.velocity_r.copy()
                reference.left_thrust, reference.right_thrust = 123., 77.
                for substep in range(10):
                    reference.update_state([0., 0.], np.zeros(2), is_new_action=substep == 0)
                _, _, terminated, truncated, info = env.step([0., 0.])
                self.assertFalse(terminated or truncated)
                if event == "boundary":
                    self.assertTrue(info["out_of_bounds"])
                    self.assertGreaterEqual(env.robot.x, env.robot.r)
                    self.assertLess(reference.x, env.robot.r)
                else:
                    self.assertTrue(info["collision"])
                    np.testing.assert_allclose(env.robot.position, reference.position, atol=1e-12)
                np.testing.assert_allclose(env.robot.velocity_r, reference.velocity_r, atol=1e-12)
                self.assertAlmostEqual(env.robot.theta, reference.theta)
                self.assertEqual((env.robot.left_thrust, env.robot.right_thrust), (123., 77.))
                self.assertAlmostEqual(info["energy_proxy"], 100.)

    def test_legal_edge_position_has_no_boundary_penalty(self):
        env = environment()
        _, reward, _, _, info = scripted_step(env, [(env.robot.r, 40.)] * 10)
        self.assertFalse(info["out_of_bounds"])
        self.assertAlmostEqual(reward, -.1)

    def test_boundary_collision_and_edge_waypoint_rewards_are_added(self):
        r = Robot().r
        env = environment(waypoints=[(r, 21.)], obstacles=[(4., 25., 1.)])
        _, reward, terminated, truncated, info = scripted_step(env, [(-5., 22.5)] * 10)
        self.assertFalse(terminated or truncated)
        self.assertTrue(info["out_of_bounds"] and info["collision"])
        self.assertEqual(info["new_waypoints"], [0])
        self.assertEqual(info["target_index"], -1)
        self.assertAlmostEqual(reward, -.1 + 10. - 50. - 1.)

    def test_corner_goal_and_default_closed_base_remain_reachable(self):
        r = Robot().r
        env = environment(goal=(r, r))
        _, reward, terminated, truncated, info = scripted_step(env, [(-20., -30.)])
        self.assertTrue(terminated and not truncated and info["success"])
        self.assertTrue(info["out_of_bounds"])
        self.assertAlmostEqual(reward, 48.9)
        self.assertAlmostEqual(info["elapsed_time"], .05)
        env = environment(start=(5., 5.), closed_loop=True, waypoints=[(20., 20.)])
        _, _, terminated, truncated, _ = scripted_step(env, [(5., 5.)] * 10)
        self.assertFalse(terminated or truncated)
        scripted_step(env, [(20., 20.)] * 10)
        _, reward, terminated, truncated, info = scripted_step(env, [(5., 5.)])
        self.assertTrue(terminated and not truncated and info["success"])
        self.assertAlmostEqual(reward, 49.9)


class WaypointBoundarySamplingTests(unittest.TestCase):
    def test_random_margin_mixed_fixed_objects_and_seed_reproduction(self):
        env = environment(map_size=(200., 200.), start=(5., 5.), goal=(195., 195.),
                          waypoints=None, num_waypoints=6,
                          obstacles=[(100., 100., 4.)], vortices=None, num_vortices=2)
        first_obs, _ = env.reset(seed=42)
        first_points, first_scene = env.waypoints.copy(), env.get_scene()
        margin = Robot().r + 2. + 5.
        self.assertTrue(np.all(first_points >= margin))
        self.assertTrue(np.all(first_points <= 200. - margin))
        second_obs, _ = env.reset(seed=42)
        self.assertEqual(first_scene, env.get_scene())
        for key in first_obs:
            np.testing.assert_array_equal(first_obs[key], second_obs[key])
        env.reset(seed=43)
        self.assertFalse(np.array_equal(first_points, env.waypoints))
        self.assertEqual(env.get_scene()["obstacles"], first_scene["obstacles"])
        self.assertTrue(np.all(env.waypoints >= margin))
        self.assertTrue(np.all(env.waypoints <= 200. - margin))

    def test_fixed_edge_point_ignores_random_margin_and_snapshot_preserves_it(self):
        r = Robot().r
        env = environment(waypoints=[(r, 40.)], waypoint_boundary_clearance=1000.)
        scene = env.get_scene()
        restored = USVEnv(**scene)
        for seed in (1, 2):
            env.reset(seed=seed)
            restored.reset(seed=seed)
            np.testing.assert_array_equal(env.waypoints, [[r, 40.]])
            np.testing.assert_array_equal(restored.waypoints, env.waypoints)
            np.testing.assert_array_equal(env.start, [10., 20.])
            np.testing.assert_array_equal(env.goal, [90., 90.])

    def test_insufficient_map_fails_but_zero_waypoints_do_not_sample(self):
        options = dict(map_size=(15., 15.), start=(5., 5.), goal=(10., 10.),
                       waypoints=None, obstacles=[], vortices=[])
        with self.assertRaisesRegex(RuntimeError, "[Mm]ap.*small"):
            environment(num_waypoints=1, **options)
        env = environment(num_waypoints=0, **options)
        self.assertEqual(env.waypoints.shape, (0, 2))

    def test_new_parameters_are_validated_and_clearance_is_configurable(self):
        for name, values in (("waypoint_boundary_clearance", (-1., np.nan, np.inf)),
                             ("boundary_penalty", (np.nan, np.inf))):
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    environment(**{name: value})
        env = environment(waypoints=None, num_waypoints=12,
                          waypoint_boundary_clearance=0., boundary_penalty=-2.5)
        margin = Robot().r + env.visit_radius
        self.assertTrue(np.all(env.waypoints >= margin))
        self.assertTrue(np.all(env.waypoints <= 100. - margin))
        _, reward, _, _, info = scripted_step(env, [(-10., 40.)] * 10)
        self.assertTrue(info["out_of_bounds"])
        self.assertAlmostEqual(reward, -2.6)


class RigidBodyCollisionAndDamageTests(unittest.TestCase):
    """验证默认全局开启的刚体弹性碰撞、损耗性能衰减、瘫痪终止与 WAM-V 几何绘制。"""

    def test_default_elastic_wall_and_obstacle_bounce_reverses_normal_velocity(self):
        # 1) 边界刚体弹性反弹：向西撞墙后 x 方向速度反转为正、位置不穿透边界，且默认不产生损耗（wall_damage_weight=0.0）
        env_w = environment(start=(3.0, 50.0))
        self.assertTrue(env_w.rigid_body_collision and env_w.collision_damage_enabled)
        self.assertEqual(env_w.wall_damage_weight, 0.0)
        env_w.robot.velocity_r = np.array([-2.5, 0.2, 0.0])
        _, _, term, trunc, info = env_w.step([0.0, 0.0])
        self.assertFalse(term or trunc)
        self.assertTrue(info["out_of_bounds"])
        self.assertGreaterEqual(env_w.robot.x, env_w.robot.r - 1e-9)
        self.assertGreater(env_w.robot.velocity_r[0], 0.0)
        self.assertAlmostEqual(info["damage"], 0.0, places=9)
        self.assertEqual(info["damage_events"], [])
        self.assertGreaterEqual(info["wall_collisions"], 1)

        # 2) 静态障碍刚体弹性反弹：向东撞障后位置严格分离、x 方向速度反转且产生正损耗
        env_o = environment(start=(37.0, 20.0), obstacles=[(45.0, 20.0, 4.0)])
        env_o.robot.velocity_r = np.array([3.0, 0.0, 0.0])
        _, _, term_o, _, info_o = env_o.step([0.0, 0.0])
        self.assertFalse(term_o)
        self.assertTrue(info_o["collision"])
        dist_after = float(np.linalg.norm(env_o.robot.position - np.array([45.0, 20.0])))
        self.assertGreaterEqual(dist_after, env_o.robot.r + 4.0)
        self.assertLess(env_o.robot.velocity_r[0], 0.0)
        self.assertGreater(info_o["damage"], 0.0)

    def test_damage_degrades_thruster_performance_and_paralyzes_at_threshold(self):
        # 1) 损耗越高，同动作下的纵向推进加速度越低
        env_fresh = environment(start=(40.0, 50.0))
        env_hurt = environment(start=(40.0, 50.0))
        env_hurt.damage = 0.6
        env_fresh.step([1.0, 1.0])
        env_hurt.step([1.0, 1.0])
        self.assertGreater(env_fresh.robot.velocity_r[0], env_hurt.robot.velocity_r[0] * 1.8)

        # 2) 损耗达 1.0 触发瘫痪：立即 terminated、推力归零、termination_reason="paralyzed" 且叠瘫痪惩罚
        env_p = environment(start=(38.0, 20.0), obstacles=[(45.0, 20.0, 4.0)],
                            damage_base=0.6, damage_velocity_coeff=0.1, paralysis_penalty=-100.0)
        env_p.damage = 0.55
        env_p.robot.velocity_r = np.array([2.5, 0.0, 0.0])
        env_p.robot.left_thrust = env_p.robot.right_thrust = 600.0
        _, reward, term, trunc, info = env_p.step([0.0, 0.0])
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertTrue(info["paralyzed"])
        self.assertEqual(info["termination_reason"], "paralyzed")
        self.assertAlmostEqual(info["damage"], 1.0, places=6)
        self.assertAlmostEqual(info["health"], 0.0, places=6)
        self.assertEqual((env_p.robot.left_thrust, env_p.robot.right_thrust), (0.0, 0.0))
        self.assertLess(reward, -120.0)  # 含 collision_penalty(-50) + paralysis_penalty(-100)

    def test_fork_isolates_damage_and_wamv_geometry_renders(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from Visualization.wamv_geometry import wamv_json_spec, wamv_parts_body_frame

        env = environment(start=(37.0, 20.0), obstacles=[(45.0, 20.0, 4.0)])
        env.damage = 0.35
        fork, _, _ = env.fork_for_rollout(None)
        fork.damage = 0.9
        self.assertAlmostEqual(env.damage, 0.35, places=6)

        parts = wamv_parts_body_frame(5.0, 2.5)
        self.assertEqual(len(parts), 9)
        self.assertEqual(len(wamv_json_spec(5.0, 2.5)), 9)
        fig, _ = env.plot_scene()
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
