"""雷达时空变换、测速、观测隔离和异步控制的回归测试。"""

from io import BytesIO
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from Env.observation import create_encoder
from experiments.vrx.garden import Sample, VrxRobot, make_task, simulation
from experiments.vrx.lidar import Scanner, Tracker, detect
from experiments.vrx.lidar_metrics import audit
from experiments.vrx.ros2 import Commands, connect


def arc(x, y, r=3.):
    theta = np.linspace(-1.1, 1.1, 100)
    return np.column_stack((x-r*np.cos(theta), y+r*np.sin(theta), np.ones_like(theta)))


class LidarTests(unittest.TestCase):
    def test_pose_interpolation_at_yaw_wrap_and_invalid_ranges(self):
        scanner = Scanner()
        scanner.poses.append(Sample(4., 10, 15, 0, 0, 0, math.pi-0.1, 0, 0, 0, 0))
        sample = Sample(4.05, 12, 15, 0, 0, 0, -math.pi+0.1, 0, 0, 0, 0)
        ranges = np.full((32, 1440), np.inf)
        ranges[0, :5] = [7., np.nan, 0, 1., 52.]
        scanner.read(sample, (4.025, 1440, 32, 0., 0.01, 0., 0.01), BytesIO(ranges.tobytes()))
        stamp, points = scanner.cloud
        self.assertEqual(stamp, 4.025)
        np.testing.assert_allclose(points, [[11-7.43, 15., 1.93]], atol=1e-5)

    def test_station_requires_returns_and_degenerate_cluster_is_rejected(self):
        stations = [[4., 4.], [50., 50.]]
        xy = np.vstack((arc(4., 4., 0.4), np.full((12, 3), np.nan), np.ones((10, 3))))
        np.testing.assert_allclose(detect(xy, stations), [[4., 4., 1.2]])
        self.assertEqual(detect(np.empty((0, 3)), stations).shape, (0, 3))

    def test_velocity_association_prediction_and_expiry(self):
        tracker = Tracker()
        for t in [0., 0.12, 0.3, 0.45, 0.7]:
            cloud = np.vstack([arc(20+t, 10-0.2*t), arc(40, 10, 4)])
            tracker.update(t, cloud[::-1] if t > 0.3 else cloud)
        tracker.update(0.6, arc(28, 12))
        self.assertEqual(len(tracker.tracks), 2)
        tracker.update(0.9, arc(40, 10, 4))
        moving, fixed = sorted(tracker.obstacles(1.), key=lambda o: o.x)
        np.testing.assert_allclose([moving.x, moving.y, moving.vx, moving.vy], [21, 9.8, 1, -0.2])
        self.assertTrue(moving.movable)
        self.assertFalse(fixed.movable)
        self.assertEqual(len(tracker.obstacles(1.25)), 1)
        with self.assertRaises(RuntimeError):
            tracker.obstacles(1.6)

    def test_local_goal_and_context_never_fall_back_to_truth(self):
        env = make_task(start=[100, 100], goal=[160, 120], waypoints=[], obstacles=[[90, 100, 3]],
                        initial_heading=math.pi/2)
        garden = Mock()
        garden.step.return_value = Sample(4, 100, 100, 0, 0, 0, math.pi/2, 0, 0, 0, 0)
        tracker = Tracker()
        garden.scanner.cloud = (4., np.empty((0, 3)))
        env.robot = VrxRobot(garden, env.map_size, tracker=tracker)
        obs, _ = env.reset(seed=0)
        self.assertFalse(obs["obstacle_mask"].any())
        self.assertEqual(env.decision_context()["obstacles"], [])
        self.assertAlmostEqual(env.min_obstacle_clearance, 10 - 3 - env.robot.r)
        for t in [4.1, 4.2, 4.5]:
            tracker.update(t, arc(110+t-4.5, 104))
        env.robot.samples.append(Sample(4.5, 100, 100, 0, 0, 0, math.pi/2, 0, 0, 0, 0))
        obs = env._get_observation()
        np.testing.assert_allclose(obs["obstacles"][0], [4, -10, 0, -1, 3], atol=1e-6)
        self.assertEqual(create_encoder(env, {"profile": "local_goal"})(obs).shape, (45,))
        self.assertAlmostEqual(env.decision_context()["obstacles"][0]["vx"], 1.)

    def test_audit_counts_occlusion_and_excludes_cold_start_velocity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = {"drifter_ids": [0], "sample_dt": 0.05, "scene": {"obstacles": [[22, 0, 3]]}}
            (path / "manifest.json").write_text(json.dumps(manifest))
            np.savez(path / "gazebo.npz", time=[4., 4.05, 4.1], x=np.zeros(3), y=np.zeros(3),
                     gazebo_drifter_xy_m=np.tile([22., 0.], (3, 1, 1)),
                     drifter_vxy_mps=np.zeros((3, 1, 2)))
            np.savez(path / "lidar.npz", frames=[[3.9, 0, 0], [4., 10, 1], [4.05, 0, 0], [4.1, 10, 1]],
                     tracks=[[4., 1, 22, 0, 3, 0, 0, 1], [4.1, 1, 22, 0, 3, 0.3, 0.4, 6]])
            result = audit(path)
            self.assertEqual(result["near_drifter_instances"], 3)
            self.assertEqual(result["matched_within_1m"], 2)
            self.assertEqual(result["velocity_instances_ge5"], 1)
            self.assertAlmostEqual(result["velocity_rmse_mps"], 0.5)

    def test_command_gate_rejects_future_duplicate_stale_and_nonfinite(self):
        commands = Commands()
        commands.receive(4., 300., -100.)
        commands.receive(4., 500., 500.)
        commands.receive(5., 100., 0.)
        commands.advance(4.1)
        commands.receive(4.1, math.nan, 0.)
        commands.receive(4.1, 1001., 0.)
        self.assertEqual(commands.read(4.), (300., -100., 4.))
        self.assertEqual(commands.read(3.), (0., 0., -1.))
        commands.advance(4.8)
        commands.receive(4.01, 400., 600.)
        self.assertEqual(commands.read(4.8), (0., 0., -1.))

    @unittest.skipUnless(os.getenv("RUN_VRX_ROS2") == "1", "需要 Garden、EGL 和 ROS 2")
    def test_live_cloud_and_async_deadman(self):
        env = make_task(start=[100, 100], goal=[160, 120], waypoints=[], obstacles=[[114, 100, 3]])
        tracker = Tracker()
        with TemporaryDirectory() as tmp, simulation(env, Path(tmp), lidar=True) as garden:
            with connect(garden, tracker, 25) as link:
                env.robot = VrxRobot(garden, env.map_size, tracker=tracker, link=link)
                obs, _ = env.reset(seed=0)
                np.testing.assert_allclose(obs["obstacles"][0, [0, 1, 4]], [14., 0., 3.], atol=0.1)
                link.command(4., 120., -20.)
                # 刻意不再推理。物理线程应独立完成 1.25 s，旧命令失效后自动归零。
                link.worker.join(timeout=10)
                self.assertFalse(link.worker.is_alive())
                applied = [link.next_sample()[1] for _ in range(25)]
                self.assertIn((120., -20., 4.), applied)
                self.assertEqual(applied[-1], (0., 0., -1.))
