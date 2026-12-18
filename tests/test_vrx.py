"""VRX 接口回归，默认无需安装 Gazebo。"""

import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import numpy as np

from Env.env import Robot
from Env.observation import create_encoder
from experiments.vrx.comm import (
    CommunicationSpec, CommunicationTracker, replay_telemetry, resolve_communication_override,
)
from experiments.vrx.garden import (
    Garden, Sample, SETTLE_STEPS, VrxRobot, make_task, simulation, write_world,
)
from experiments.vrx.sea import Sea, START_TIME


def sample(x=100, y=100, yaw=0, vx=0, vy=0):
    return Sample(4, x, y, -0.1, 0, 0, yaw, vx, vy, 0, 0)


class VrxInterfaceTests(unittest.TestCase):
    def test_thrust_order_increment_hold_and_clipping(self):
        garden = Mock()
        garden.step.return_value = sample()
        robot = VrxRobot(garden, [200, 200])
        reference = Robot()
        for action in ([1, -1], [1, 0], [1, 0], [0, 0], [-1, 1], [-1, 1]):
            for substep in range(10):
                for vessel in (reference, robot):
                    vessel.update_state(np.asarray(action), [0, 0], substep == 0)
                garden.step.assert_called_with(reference.right_thrust, reference.left_thrust)
                self.assertEqual(robot.left_thrust, reference.left_thrust)
                self.assertEqual(robot.right_thrust, reference.right_thrust)
        self.assertEqual(len(robot.thrusts), 6)
        self.assertEqual(garden.step.call_count, 60)
        self.assertEqual(robot.thrusts[0], (-500, 500))
        self.assertEqual(robot.thrusts[3], (-500, 1000))

    def test_truth_observation_waypoint_switch_and_return(self):
        env = make_task(start=[100, 100], waypoints=[[100, 112], [110, 113]],
                        obstacles=[[90, 100, 3]], initial_heading=math.pi / 2)
        garden = Mock()
        # 先经过非当前目标，再经过当前目标，同一动作内返航并提前终止。
        garden.step.side_effect = (
            [sample(yaw=math.pi / 2, vx=1, vy=2)] * SETTLE_STEPS
            + [sample(110, 113), sample(100, 112), sample(100, 103)]
        )
        env.robot = VrxRobot(garden, env.map_size)
        with patch.object(Robot, "compute_motion", side_effect=AssertionError("执行了本地运动积分")):
            obs, _ = env.reset(seed=0)
            self.assertEqual(create_encoder(env, {"profile": "local_goal"})(obs).shape, (45,))
            np.testing.assert_allclose(obs["ego"][4:6], [2, -1])
            np.testing.assert_allclose(obs["target"], [12, 0], atol=1e-6)
            np.testing.assert_allclose(obs["obstacles"][0], [0, 10, 0, 0, 3], atol=1e-6)
            _, _, terminated, truncated, info = env.step([1, -1])
        self.assertTrue(terminated and info["success"])
        self.assertFalse(truncated)
        self.assertEqual(info["visit_order"], [1, 0])
        self.assertEqual(info["target_index"], -1)
        self.assertAlmostEqual(info["elapsed_time"], 0.15)
        self.assertAlmostEqual(info["energy_proxy"], 150.0)
        self.assertEqual(garden.step.call_count, SETTLE_STEPS + 3)

    def test_world_matches_fixed_scene(self):
        env = make_task(start=[10, 11], goal=[60, 11], waypoints=[], obstacles=[[33, 32, 4.5]])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mission.sdf"
            write_world(env, path)
            root = ET.parse(path)
        self.assertEqual(root.findtext(".//include/pose"), "10.0 11.0 0 0 0 0.0")
        self.assertEqual(root.findtext(".//model/pose"), "33 32 0 0 0 0")
        self.assertEqual(root.findtext(".//collision/geometry/cylinder/radius"), "4.5")
        with self.assertRaises(ValueError):
            make_task(start=[10, 11], waypoints=[[60, 11]], obstacles=[[33, 32, 4.5, True]])

    def test_reject_bad_clock_and_invalid_measurements(self):
        process = Mock()
        with patch("experiments.vrx.garden.select.select", return_value=([1], [], [])):
            for data in (b"", b"VRX 0.1 10 10 0 0 0 0 0 0 0 0", b"VRX 0.05 1 1 nan 0 0 0 0 0 0 0"):
                process.stdout.readline.return_value = data
                with self.assertRaises(RuntimeError):
                    Garden(process, "test.log").step(0, 0)

    def test_current_uses_ground_truth_once(self):
        env = make_task(start=[100, 100], waypoints=[[130, 140]], obstacles=[],
                        initial_heading=math.pi / 2, sea=Sea(current_mps=[0.35, -0.2]))
        garden = Mock()
        garden.step.return_value = sample(yaw=math.pi / 2, vx=1, vy=2)
        env.robot = VrxRobot(garden, env.map_size)
        obs, _ = env.reset(seed=0)
        for _ in range(2):
            np.testing.assert_allclose(env.robot.velocity_r, [0.65, 2.2, 0.])
            np.testing.assert_allclose(obs["ego"][4:6], [2., -1.])
            np.testing.assert_allclose(obs["current"], [-0.2, -0.35])
            obs, *_ = env.step([0., 0.])

    def test_sea_validation(self):
        for config in [dict(current_mps=[1]), dict(current_mps=None), dict(wind_seed=0),
                       dict(wind_mps=-1), dict(gust_mps=1, gust_tau_s=0.005),
                       dict(wave_period_s=0), dict(wave_gain=True), dict(wave_deg=math.nan)]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                Sea(**config)

    def test_wave_parameters_match_water_and_both_hulls(self):
        sea = Sea(current_mps=[0.35, -0.2], wind_mps=6, wind_deg=120, wave_gain=0.4, wave_deg=35)
        env = make_task(start=[10, 11], waypoints=[[60, 11]], obstacles=[], sea=sea)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            template = folder / "template.urdf"
            template.write_text('<robot>' + '<plugin name="vrx::Surface"><wavefield/></plugin>' * 2
                                + '<plugin name="vrx::SimpleHydrodynamics"/></robot>')
            sea.write_ship(template, folder / "wamv.urdf")
            write_world(env, folder / "world.sdf", gui=True)
            ship = ET.parse(folder / "wamv.urdf")
            water = ET.parse(folder / "coast_waves/model.sdf")
            world = ET.parse(folder / "world.sdf")
            self.assertTrue((folder / "waypoint.obj").is_file())
            self.assertTrue((folder / "coast_waves" / water.findtext(".//mesh/uri")).is_file())
        self.assertEqual(ship.findtext(".//current_world"), "0.35 -0.2 0")
        self.assertEqual(world.findtext(".//wind_direction"), "120")
        self.assertIsNotNone(world.find(".//plugin[@name='gz::sim::systems::SceneBroadcaster']"))
        self.assertIsNone(world.find(".//collision"))
        waves = ship.findall(".//wave") + water.findall(".//wave")
        self.assertEqual(len(waves), 3)
        for wave in waves:
            self.assertEqual(float(wave.findtext("gain")), 0.4)
            self.assertAlmostEqual(float(wave.findtext("direction")), math.radians(35))
        for tree in (world, ship, water):
            startup = tree.findall(".//start_time")
            self.assertTrue(startup)
            self.assertTrue(all(float(t.text) == START_TIME for t in startup))

    def test_replay_retains_crossings_between_video_frames(self):
        from experiments.vrx.render import telemetry
        data = {k: np.zeros(6) for k in Sample.__annotations__}
        data.update(time=np.arange(6) * 0.05 + 4, x=np.arange(6) * 5)
        manifest = dict(scene={"waypoints": [[5, 0]]}, sample_dt=0.05)
        frames, visited, _ = telemetry(data, manifest, 3)
        np.testing.assert_array_equal(frames[:, 1], [0, 15, 25])
        np.testing.assert_array_equal(visited[:, 0], [False, True, True])

    def test_scenarios_isolate_disturbances_and_count_both_contact_types(self):
        from experiments.vrx.compare import scenarios, summarize
        base = Sea(current_mps=(0.35, -0.2), wind_mps=6, gust_mps=0.8, wave_gain=0.4)
        cases = scenarios(base)
        self.assertEqual(cases["combined"], base)
        self.assertEqual(cases["calm"], Sea())
        self.assertEqual(cases["current"], Sea(current_mps=base.current_mps))
        self.assertEqual(cases["wave"], Sea(wave_gain=0.4))
        self.assertEqual(cases["wind"], Sea(wind_mps=6, gust_mps=0.8))
        rows = [dict(success=True, collision_steps=c, gazebo_contact_windows=g, path_length=1,
                     elapsed_time=1, energy_proxy=0, min_obstacle_clearance=0, heave_std_m=0,
                     peak_abs_roll_deg=0, peak_abs_pitch_deg=0) for c, g in ((1, 0), (0, 1), (0, 0))]
        self.assertEqual(summarize(rows)["collision_free_successes"], 1)
        expired = dict(rows[2], visit_order=[0], success=False, termination_reason="time_limit")
        result = summarize([expired], waypoint_count=1)
        self.assertEqual((result["all_waypoints_visited"], result["successes"], result["time_limits"]), (1, 0, 1))

    def test_monitoring_stations_at_centers_of_communication_circles(self):
        from experiments.vrx.compare import dynamic_scenes
        config = dynamic_scenes()["continuous"]
        env = make_task(**config)
        env.reset(seed=0)
        self.assertEqual(env.drifter_ids, [4, 5, 6, 7])
        self.assertEqual(len(env.station_ids), 9)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "world.sdf"
            write_world(env, path)
            root = ET.parse(path)
            # 通信圈仅保留虚线，每个顶点都在约定半径的窄环内，中心没有五角星。
            mesh = (path.parent / "waypoint.obj").read_text()
            radii = [math.hypot(*map(float, line.split()[1:3])) for line in mesh.splitlines()
                     if line.startswith("v ")]
            self.assertGreater(len(radii), 0)
            np.testing.assert_allclose(np.abs(np.array(radii) - env.visit_radius), 0.095)
        for i, point in zip(env.station_ids, [*env.waypoints, env.goal]):
            station = root.find(f".//model[@name='station_{i}']")
            self.assertEqual(station.findtext("static"), "true")
            np.testing.assert_array_equal(np.fromstring(station.findtext("pose"), sep=" ")[:2], point)
            self.assertIsNotNone(station.find(".//visual[@name='aerial']"))
            self.assertEqual(float(station.findtext(".//collision/geometry/cylinder/radius")),
                             env.obstacles[i].radius)
            self.assertFalse(env._active_obstacles(150)[i].movable)
        for i in env.drifter_ids:
            self.assertEqual(root.findtext(f".//model[@name='drifter_{i}']/static"), "false")
        config["communication_radius_m"] = 3.
        with self.assertRaises(ValueError):
            make_task(**config)
        config["communication_radius_m"] = 12.
        config["goal"] = config["start"]
        with self.assertRaises(ValueError):
            make_task(**config)

    def test_first_radio_entry_and_base_return(self):
        env = make_task(start=[45, 55], goal=[39, 55], waypoints=[[90, 55]], obstacles=[],
                        communication_radius_m=12., stations=True)
        garden = Mock()
        garden.step.side_effect = ([sample(45, 55)] * SETTLE_STEPS +
                                   [sample(77.99, 55)] * 10 +
                                   [sample(78, 55), sample(78.5, 55), sample(51, 55)])
        env.robot = VrxRobot(garden, env.map_size)
        env.reset(seed=0)
        self.assertEqual(env.decision_context()["visit_radius"], 12.)
        _, _, done, _, info = env.step([0, 0])
        self.assertFalse(done)
        self.assertEqual(info["visit_order"], [])
        _, _, done, _, info = env.step([0, 0])
        self.assertTrue(done and info["success"])
        self.assertEqual(info["visit_order"], [0])
        self.assertFalse(info["collision"])
        self.assertAlmostEqual(info["elapsed_time"], 0.65)

    def test_drift_and_vortices_are_paired_across_seeds(self):
        from experiments.vrx.compare import dynamic_scenes
        for name, cfg in dynamic_scenes().items():
            if name == "fixed":
                continue
            env = make_task(**cfg, sea=Sea(current_mps=[0.35, -0.2]))
            observations = []
            for seed in (0, 2):
                env.reset(seed=seed)
                rows = []
                for t in (0., 0.05, 49., 120., 200.):
                    obstacles = env._active_obstacles(t)
                    rows.append([*env.get_current_velocity(55., 83., t),
                                 *(v for i in env.drifter_ids for v in vars(obstacles[i]).values())])
                observations.append(rows)
            np.testing.assert_array_equal(*observations)
            self.assertFalse(np.allclose(rows[0][:2], rows[-1][:2]))
            self.assertFalse(np.allclose(rows[0][2:4], rows[-1][2:4]))

    def test_replay_maps_measured_positions_to_correct_frames(self):
        from experiments.vrx.render import ocean_frames
        manifest = dict(drifter_ids=[2], flow_mode="local_enu")
        data = dict(time=np.arange(6), drifter_ids=np.array([2]), current_enu_mps=np.zeros((6, 2)),
                    vortices=np.zeros((6, 0, 5)), gazebo_drifter_xy_m=np.arange(12).reshape(6, 1, 2))
        frames = np.zeros((3, 12))
        frames[:, 0] = [0, 3, 5]
        measured, _ = ocean_frames(data, manifest, frames)
        np.testing.assert_array_equal(measured[:, 12:], [[0, 1], [6, 7], [10, 11]])
        data["drifter_ids"][0] = 1
        with self.assertRaises(ValueError):
            ocean_frames(data, manifest, frames)

    def test_drifter_velocity_matches_gazebo_at_segment_boundary(self):
        from experiments.vrx.compare import dynamic_scenes
        env = make_task(**dynamic_scenes()["continuous"], sea=Sea(current_mps=[0.35, -0.2]))
        env.reset(seed=1)
        for _ in range(2280):
            env.elapsed_time += env.robot.dt
        self.assertLess(env.elapsed_time, 114.)
        runtime = env._domain_runtime
        _, velocities, _ = runtime.evaluate_obstacles_arrays(114.)
        runtime.evaluate_obstacles_arrays(113.95)
        observed = env._active_obstacles()
        np.testing.assert_array_equal([[o.vx, o.vy] for o in observed], velocities)

    def test_communication_spec_validation_and_override(self):
        for bad in (dict(handshake_s=-0.1), dict(transfer_s=math.nan), dict(handshake_s=math.inf),
                    dict(handshake_s=True), dict(resumable=1), dict(unknown=0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CommunicationSpec.from_config(bad)
        self.assertIsNone(CommunicationSpec.from_config(None))
        self.assertFalse(CommunicationSpec().enabled)
        self.assertTrue(CommunicationSpec(handshake_s=0.5).enabled)
        self.assertTrue(CommunicationSpec(transfer_s=8.0).enabled)
        base = {"handshake_s": 0.5, "transfer_s": 8.0, "resumable": True}
        self.assertEqual(resolve_communication_override(base), CommunicationSpec(0.5, 8.0, True))
        self.assertEqual(
            resolve_communication_override(base, transfer_s=4.0, no_resume=True),
            CommunicationSpec(0.5, 4.0, False),
        )
        self.assertFalse(resolve_communication_override(base, handshake_s=0.0, transfer_s=0.0).enabled)
        with self.assertRaises(ValueError):
            resolve_communication_override(None, no_resume=True)
        with self.assertRaises(ValueError):
            make_task(start=[45, 55], goal=[39, 55], waypoints=[[90, 55]], obstacles=[],
                      communication={"handshake_s": 0.5, "transfer_s": 8.0})

    def test_communication_tracker_resumable_and_non_resumable(self):
        dt = 0.05
        # 1) 建链 0.5 s（10 窗）+ 传输 8.0 s（160 窗）= 170 窗（8.5 s）连续完成。
        spec = CommunicationSpec(handshake_s=0.5, transfer_s=8.0, resumable=True)
        tracker = CommunicationTracker(1, spec, dt)
        for k in range(1, 170):
            self.assertEqual(tracker.step([True], round(k * dt, 9), [10.0]), [])
        self.assertEqual(tracker.step([True], 8.5, [9.5]), [0])
        # 完成后继续停留或离圈不再计入计数或断链。
        self.assertEqual(tracker.step([True], 8.55, [9.0]), [])
        self.assertEqual(tracker.step([False], 8.60, [15.0]), [])
        row = tracker.station_records()[0]
        self.assertEqual((row["first_entry_s"], row["completed_s"]), (0.05, 8.5))
        self.assertEqual((row["first_entry_range_m"], row["completed_range_m"]), (10.0, 9.5))
        self.assertEqual((row["entries"], row["handshakes_completed"], row["disconnects"], row["resumes"]),
                         (1, 1, 0, 0))
        self.assertEqual((row["in_range_s"], row["handshake_s"], row["transferred_s"], row["progress"]),
                         (8.5, 0.5, 8.0, 1.0))

        # 2) 建链中断 + 建链刚完即离圈 + 传输中断后续传。
        t2 = CommunicationTracker(1, spec, dt)
        # 5 窗后建链中断，1 窗离圈；10 窗完成建链（未传输），1 窗离圈；10 窗建链 + 40 窗传输（2.0 s），2 窗离圈；
        # 10 窗重连续传 + 120 窗传输（6.0 s）完成。
        seq = ([True] * 5 + [False] * 1
               + [True] * 10 + [False] * 1
               + [True] * 50 + [False] * 2
               + [True] * 130)
        done_at = None
        for k, flag in enumerate(seq, 1):
            if t2.step([flag], round(k * dt, 9)):
                done_at = k
        self.assertEqual(done_at, len(seq))
        r2 = t2.station_records()[0]
        self.assertEqual((r2["entries"], r2["handshake_aborts"], r2["disconnects"],
                          r2["handshakes_completed"], r2["resumes"]), (4, 1, 2, 3, 1))
        self.assertEqual((r2["handshake_s"], r2["transferred_s"], r2["discarded_transfer_s"], r2["in_range_s"]),
                         (1.75, 8.0, 0.0, 9.75))

        # 3) 非断点续传：中途离圈丢弃 2.0 s 已传进度，需重新连续完成 8.5 s。
        nr = CommunicationTracker(1, CommunicationSpec(0.5, 8.0, resumable=False), dt)
        for k, flag in enumerate([True] * 50 + [False] + [True] * 169, 1):
            self.assertEqual(nr.step([flag], round(k * dt, 9)), [])
        self.assertEqual(nr.step([True], round(221 * dt, 9)), [0])
        r3 = nr.station_records()[0]
        self.assertEqual((r3["disconnects"], r3["resumes"], r3["discarded_transfer_s"], r3["transferred_s"]),
                         (1, 0, 2.0, 8.0))
        self.assertEqual(nr.in_range_steps[0],
                         nr.total_handshake_steps[0] + nr.transferred_steps[0] + nr.discarded_transfer_steps[0])

        # 4) 边界时长：零时长、仅传输、仅建链、非整倍步长向上取整、零站点。
        instant = CommunicationTracker(1, CommunicationSpec(0.0, 0.0), dt)
        self.assertEqual(instant.step([True], 0.05), [0])
        tx_only = CommunicationTracker(1, CommunicationSpec(0.0, 0.15), dt)
        self.assertEqual([tx_only.step([True], k * dt) for k in (1, 2, 3)], [[], [], [0]])
        hs_only = CommunicationTracker(1, CommunicationSpec(0.15, 0.0), dt)
        self.assertEqual([hs_only.step([True], k * dt) for k in (1, 2, 3)], [[], [], [0]])
        ceil_hs = CommunicationTracker(1, CommunicationSpec(0.03, 0.0), dt)
        self.assertEqual(ceil_hs.handshake_steps, 1)
        self.assertEqual(ceil_hs.step([True], 0.05), [0])
        empty = CommunicationTracker(0, spec, dt).summary()
        self.assertEqual((empty["data_completion_ratio"], empty["all_stations_completed_s"]), (1.0, None))

    def test_vrx_task_resumable_locking_timeout_and_parity(self):
        # 建链 0.10 s（2 窗）+ 传输 0.15 s（3 窗）；目标未完成前持续锁定且不重复触发高层选点。
        calls = []

        def selector(ctx):
            calls.append(ctx["visited"].tolist())
            return 0 if ctx["visited"][0] == 0 else (1 if ctx["visited"][1] == 0 else -1)

        env = make_task(
            start=[45, 55], goal=[39, 55], waypoints=[[90, 55], [140, 55]], obstacles=[],
            communication_radius_m=12., stations=True,
            communication={"handshake_s": 0.10, "transfer_s": 0.15, "resumable": True},
        )
        env.target_selector = selector
        # 站 0：进圈 3 窗（建链 2 + 传输 1）→ 离圈 2 窗 → 进圈 4 窗（重连 2 + 传输 2，第 9 窗完成）→ 离圈 1 窗。
        seq1 = [sample(80, 55)] * 3 + [sample(60, 55)] * 2 + [sample(80, 55)] * 4 + [sample(60, 55)]
        # 站 1：进圈 5 窗（第 5 窗完成）→ 立即返航到基站通信圈（第 6 窗成功）。
        seq2 = [sample(130, 55)] * 5 + [sample(50, 55)]
        garden = Mock()
        garden.step.side_effect = [sample(45, 55)] * SETTLE_STEPS + seq1 + seq2
        env.robot = VrxRobot(garden, env.map_size)
        env.reset(seed=0)
        self.assertEqual(calls, [[0, 0]])
        _, _, done, trunc, info = env.step([0, 0])
        self.assertFalse(done or trunc)
        self.assertEqual(info["visit_order"], [0])
        self.assertEqual(info["target_index"], 1)
        self.assertEqual(calls, [[0, 0], [1, 0]])
        _, _, done, trunc, info = env.step([0, 0])
        self.assertTrue(done and info["success"] and not trunc)
        self.assertEqual(info["visit_order"], [0, 1])
        self.assertAlmostEqual(info["elapsed_time"], 0.80)
        summary = env.communication_tracker.summary()
        self.assertEqual((summary["total_disconnects"], summary["total_resumes"]), (1, 1))
        self.assertEqual(summary["all_stations_completed_s"], 0.75)
        self.assertEqual(summary["stations"][0]["completed_s"], 0.45)

        # 超时保留部分进度，不标记 visited。
        short = make_task(
            start=[45, 55], goal=[39, 55], waypoints=[[90, 55]], obstacles=[], max_steps=1,
            communication_radius_m=12., stations=True,
            communication={"handshake_s": 0.25, "transfer_s": 0.50, "resumable": True},
        )
        g_short = Mock()
        g_short.step.side_effect = [sample(45, 55)] * SETTLE_STEPS + [sample(80, 55)] * 10
        short.robot = VrxRobot(g_short, short.map_size)
        short.reset(seed=0)
        _, _, done, trunc, info = short.step([0, 0])
        self.assertFalse(done)
        self.assertTrue(trunc and info["termination_reason"] == "time_limit")
        self.assertEqual(info["visit_order"], [])
        self.assertEqual(short.communication_tracker.station_records()[0]["transferred_s"], 0.25)

        # 零时长通信路径与 USVEnv 父类在指标与奖励上保持一致。
        base_env = make_task(start=[45, 55], goal=[39, 55], waypoints=[[90, 55]], obstacles=[[67, 61, 4]],
                             communication_radius_m=12., stations=True)
        comm_env = make_task(start=[45, 55], goal=[39, 55], waypoints=[[90, 55]], obstacles=[[67, 61, 4]],
                             communication_radius_m=12., stations=True)
        steps = [sample(60, 55)] * 5 + [sample(80, 55)] * 5 + [sample(60, 55)] * 10 + [sample(50, 55)]
        for e in (base_env, comm_env):
            g = Mock()
            g.step.side_effect = [sample(45, 55)] * SETTLE_STEPS + steps
            e.robot = VrxRobot(g, e.map_size)
            e.reset(seed=0)
        comm_env.communication_tracker = CommunicationTracker(1, CommunicationSpec(0.0, 0.0), 0.05)
        for act in ([0.5, 0.5], [-0.5, -0.5], [0.0, 0.0]):
            o1, r1, d1, t1, i1 = base_env.step(act)
            o2, r2, d2, t2, i2 = comm_env.step(act)
            self.assertAlmostEqual(r1, r2)
            self.assertEqual((d1, t1), (d2, t2))
            for k in ("elapsed_time", "path_length", "energy_proxy", "path_smoothness",
                      "min_obstacle_clearance", "collision_steps", "visit_order", "target_index"):
                self.assertEqual(i1[k], i2[k], msg=k)
            for k in o1:
                np.testing.assert_allclose(o1[k], o2[k])

    def test_replay_and_summary_support_resumable_communication(self):
        from experiments.vrx.compare import dynamic_scenes, summarize
        from experiments.vrx.render import telemetry
        dt = 0.05
        # 帧 0（静浮）虽在圈内也不计入；帧 1..3 入圈（建链 2 + 传输 1），帧 4 离圈，帧 5..8 续传完成。
        xs = [80, 80, 80, 80, 50, 80, 80, 80, 80, 50]
        data = {k: np.zeros(len(xs)) for k in Sample.__annotations__}
        data.update(time=START_TIME + np.arange(len(xs)) * dt, x=np.asarray(xs, dtype=float), y=np.full(len(xs), 55.))
        manifest = dict(
            scene={"waypoints": [[90, 55]]}, sample_dt=dt, visit_radius_m=12.,
            communication={"handshake_s": 0.10, "transfer_s": 0.15, "resumable": True},
        )
        _, visited, _ = telemetry(data, manifest, 1)
        np.testing.assert_array_equal(visited[:, 0], [False, False, False, False, False, False, False, False, True, True])
        # 非断点续传在帧 8 尚未完成。
        manifest["communication"] = {"handshake_s": 0.10, "transfer_s": 0.15, "resumable": False}
        _, visited_nr, _ = telemetry(data, manifest, 1)
        self.assertFalse(visited_nr[-1, 0])
        # manifest 显式 communication=None 时覆盖 scene 配置，回退为进圈即达。
        manifest["scene"]["communication"] = {"handshake_s": 1.0, "transfer_s": 8.0, "resumable": True}
        manifest["communication"] = None
        _, visited_inst, _ = telemetry(data, manifest, 1)
        self.assertTrue(visited_inst[1, 0])
        # 增大 max_steps 不改变 300 s 内漂移障碍轨迹，且 fork_for_rollout 隔离通信状态。
        cfg = dynamic_scenes()["continuous"]
        e_short = make_task(**cfg, sea=Sea(current_mps=[0.35, -0.2]))
        e_long = make_task(**dict(cfg, max_steps=1600), sea=Sea(current_mps=[0.35, -0.2]))
        e_short.reset(seed=0)
        e_long.reset(seed=0)
        for t in (0., 12.5, 114., 299.5, 300.):
            p1, v1, _ = e_short._domain_runtime.evaluate_obstacles_arrays(t)
            p2, v2, _ = e_long._domain_runtime.evaluate_obstacles_arrays(t)
            np.testing.assert_array_equal(p1, p2)
            np.testing.assert_array_equal(v1, v2)
        parent = make_task(start=[80, 55], goal=[39, 55], waypoints=[[90, 55]], obstacles=[],
                           communication_radius_m=12., communication={"handshake_s": 0.1, "transfer_s": 0.5})
        parent.reset(seed=0)
        parent.communication_tracker.step([True], 0.05)
        fork, _, _ = parent.fork_for_rollout(None)
        fork.communication_tracker.step([True], 0.10)
        self.assertEqual(parent.communication_tracker.handshake_progress[0], 1)
        self.assertEqual(fork.communication_tracker.handshake_progress[0], 2)
        # compare.summarize 汇总通信指标。
        _, _, tracker = replay_telemetry(np.array([[False], [True], [True], [True], [False], [True], [True], [True], [True]]),
                                         np.arange(9) * dt, CommunicationSpec(0.1, 0.15), dt)
        row = dict(success=True, collision_steps=0, gazebo_contact_windows=0, path_length=10,
                   elapsed_time=20., energy_proxy=100, min_obstacle_clearance=2., heave_std_m=0.1,
                   peak_abs_roll_deg=1., peak_abs_pitch_deg=1., visit_order=[0],
                   termination_reason="success", communication=tracker.summary())
        agg = summarize([row], waypoint_count=1)
        self.assertEqual((agg["time_min_s"], agg["time_max_s"]), (20., 20.))
        self.assertEqual(agg["communication"]["disconnects_total"], 1)
        self.assertEqual(agg["communication"]["resumes_total"], 1)


@unittest.skipUnless(os.environ.get("RUN_VRX") == "1", "设置 RUN_VRX=1 运行 Garden 验证")
class GardenTests(unittest.TestCase):
    def test_drifter_contact_and_local_current_in_physics(self):
        # 基础海流为零，只有局地话题能让零推力艇向西漂移。
        env = make_task(start=[60, 60], goal=[120, 60], waypoints=[], obstacles=[[75, 60, 3]],
                        domain_evolution=dict(bg_additive=[-0.6, 0], gust_amp=0,
                                              obstacle_movable=[True], obstacle_drift_alphas=[0.5]))
        with TemporaryDirectory() as tmp, simulation(env, Path(tmp)) as garden:
            env.robot = VrxRobot(garden, env.map_size)
            obs, _ = env.reset(seed=0)
            np.testing.assert_allclose(obs["current"], [-0.6, 0.], atol=1e-8)
            np.testing.assert_allclose(obs["obstacles"][0, 2:4], [-0.3, 0.], atol=0.001)
            for _ in range(8):
                env.step([0, 0])
            self.assertLess(env.robot.x, 59.)
            self.assertLess(garden.ocean.gazebo_positions[-1][0, 0], 74.)
            self.assertFalse(any(s.contact for s in env.robot.samples))
            for _ in range(14):
                env.step([1, 1])
            self.assertTrue(any(s.contact for s in env.robot.samples))
            self.assertTrue(env.collision)
            arrays = garden.ocean.arrays()
            np.testing.assert_allclose(arrays["drifter_xy_m"], arrays["gazebo_drifter_xy_m"], atol=0.002)

    def test_vortex_truth_velocity_and_timing(self):
        from experiments.vrx.compare import dynamic_scenes
        env = make_task(**dynamic_scenes()["continuous"], sea=Sea(current_mps=[0.35, -0.2]))
        with TemporaryDirectory() as tmp, simulation(env, Path(tmp)) as garden:
            env.robot = VrxRobot(garden, env.map_size)
            env.reset(seed=0)
            for _ in range(5):
                env.step([1., 0.])
                s = env.robot.samples[-1]
                local = env.get_current_velocity(s.x, s.y, t=s.time - START_TIME)
                np.testing.assert_allclose(env.robot.velocity[:2], [s.vx, s.vy], atol=1e-10)
                np.testing.assert_allclose(env.robot.velocity_r[:2], [s.vx, s.vy] - local, atol=1e-10)
            arrays = garden.ocean.arrays()
            self.assertEqual(arrays["vortices"].shape, (51, 2, 5))
            self.assertEqual(arrays["drifter_xy_m"].shape, (51, 4, 2))
            np.testing.assert_allclose(arrays["drifter_xy_m"], arrays["gazebo_drifter_xy_m"], atol=1e-8)

    def test_passive_wind_wave_and_current(self):
        initial = []
        for sea in (Sea(), Sea(wind_mps=6, wind_deg=90), Sea(wave_gain=0.4),
                    Sea(current_mps=(0.35, -0.2))):
            env = make_task(start=[45, 55], waypoints=[[100, 110]], obstacles=[], sea=sea)
            with TemporaryDirectory() as tmp, simulation(env, Path(tmp)) as garden:
                env.robot = VrxRobot(garden, env.map_size)
                env.reset(seed=0)
                initial.append(env.robot.samples[0])
                for _ in range(30):
                    env.step([0, 0])
                samples = env.robot.samples
                zstd = np.std([s.z for s in samples])
                if sea.wind_mps:
                    self.assertGreater(samples[-1].y - 55, 1)
                elif sea.wave_gain:
                    self.assertGreater(zstd, 0.01)
                elif any(sea.current_mps):
                    np.testing.assert_allclose(env.robot.velocity[:2], sea.current_mps, atol=0.005)
                else:
                    self.assertLess(zstd, 0.001)
                    self.assertLess(np.linalg.norm(env.robot.velocity[:2]), 0.001)
        self.assertEqual(len(set(initial)), 1)

    def test_synchronized_thrust_repeatability(self):
        runs = []
        for _ in range(2):
            sea = Sea(wind_mps=6, gust_mps=0.8, wave_gain=0.4, current_mps=(0.35, -0.2))
            env = make_task(start=[45, 55], waypoints=[[100, 110]], obstacles=[], sea=sea)
            with TemporaryDirectory() as tmp, simulation(env, Path(tmp)) as garden:
                env.robot = VrxRobot(garden, env.map_size)
                env.reset(seed=0)
                for action in [[1, -1], [1, 0], [-1, 1], [-1, 1]] * 3:
                    env.step(action)
                runs.append(env.robot.samples)
        self.assertEqual(runs[0], runs[1])

    def test_single_thruster_and_collision(self):
        for steer in (True, False):
            env = make_task(start=[100, 100], goal=[135, 100], waypoints=[], obstacles=[[112, 100, 3]])
            with TemporaryDirectory() as tmp, simulation(env, Path(tmp)) as garden:
                robot = VrxRobot(garden, env.map_size)
                env.robot = robot
                env.reset(seed=0)
                if steer:
                    env.step([1, 0])
                    env.step([0, 0])
                    self.assertGreater(robot.theta, 0.1)
                    self.assertLess(robot.theta, 0.5)
                    self.assertFalse(any(s.contact for s in robot.samples))
                else:
                    # 双桨直行驶向圆柱，验证 Gazebo 接触检测有真实阳性响应。
                    for _ in range(10):
                        env.step([1, 1])
                    self.assertTrue(any(s.contact for s in robot.samples))
                    self.assertTrue(env.collision)
                    self.assertLess(robot.x, 110)
