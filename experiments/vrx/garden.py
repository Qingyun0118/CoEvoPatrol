"""VRX 闭环验证。只在外部仿真进程积分船体运动，评估器仍负责巡航任务。"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import select
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET

import numpy as np

from Env.env import Robot, USVEnv
from .comm import CommunicationSpec, CommunicationTracker
from .ocean import FLOW_TOPIC, Ocean, add_stations, evolution
from .scene import decorate, gui_config
from .sea import PHYSICS_DT, Sea, SETTLE_STEPS, VRX


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "Results/vrx"
BUILD = BASE / "build"
PREFIX = BASE / "garden"


class VrxTask(USVEnv):
    """保持训练任务接口不变；对齐分段漂移时刻，并支持可选的断点续传到站判定。"""

    def __init__(self, *args, communication: CommunicationSpec | None = None, **kwargs):
        self.communication_spec = communication
        self.communication_tracker: CommunicationTracker | None = None
        super().__init__(*args, **kwargs)

    def _active_obstacles(self, t=None):
        # 观测和高层上下文共用感知结果。碰撞与净空仍由原始物理轨迹计算。
        if getattr(self.robot, "tracker", None) is not None:
            return self.robot.tracker.obstacles(self.robot.samples[-1].time)
        if t is None and self._domain_runtime is not None:
            # 累加 0.05 s 可能略小于 0.5 s 的分段边界。按采样号求值，避免提前取上一段速度。
            t = round(self.elapsed_time / self.robot.dt) * self.robot.dt
        return super()._active_obstacles(t)

    def reset(self, *, seed=None, options=None):
        if self.communication_spec is not None and self.communication_spec.enabled:
            self.communication_tracker = CommunicationTracker(
                self.num_waypoints, self.communication_spec, self.robot.dt
            )
        else:
            self.communication_tracker = None
        return super().reset(seed=seed, options=options)

    def fork_for_rollout(self, target_selector, *, freeze_domain_at_current_time=False):
        saved = self.communication_tracker
        if saved is None:
            return super().fork_for_rollout(
                target_selector, freeze_domain_at_current_time=freeze_domain_at_current_time
            )
        self.communication_tracker = saved.copy()
        try:
            return super().fork_for_rollout(
                target_selector, freeze_domain_at_current_time=freeze_domain_at_current_time
            )
        finally:
            self.communication_tracker = saved

    def _advance_control_step(self, action, first_substep=0):
        """未启用通信时长判定时直接复用父类；启用时按采样窗推进建链与断点续传。"""
        if self.communication_tracker is None:
            return super()._advance_control_step(action, first_substep=first_substep)
        if self.rigid_body_collision or self.collision_damage_enabled or self.allow_midleg_replan:
            raise ValueError("VRX 通信任务判定不启用训练端刚体反弹、损耗或中途重规划")
        target = self._target_position().copy()
        distance_before = np.linalg.norm(target - self.robot.position)
        newly_visited = []
        self.step_collision = self.out_of_bounds = False
        self.step_damage = 0.0
        self.step_midleg_replan = False

        for substep in range(first_substep, self.robot.N):
            previous = self.robot.position
            dom = self._current_domain_state()
            current = self.get_current_velocity(*previous)
            if dom is None:
                self.robot.update_state(action, current, is_new_action=substep == 0)
            else:
                self.robot.update_state(
                    action, current, is_new_action=substep == 0,
                    thruster_efficiency=(float(dom["thruster_efficiency"][0]),
                                         float(dom["thruster_efficiency"][1])),
                    damping_scale=float(dom["damping_scale"]),
                )
            substep_thrust_abs = abs(self.robot.left_thrust) + abs(self.robot.right_thrust)
            t_next = self.elapsed_time + self.robot.dt
            position = self.robot.position

            clipped = np.clip(position, self.robot.r, self.map_size - self.robot.r)
            if np.any(position != clipped):
                hits = int(position[0] != clipped[0]) + int(position[1] != clipped[1])
                self.out_of_bounds = True
                self.wall_collisions += hits
                position = clipped
                self.robot.x, self.robot.y = float(position[0]), float(position[1])

            if self._domain_runtime is not None and self._domain_runtime.has_moving_obstacles:
                eval_t = self._frozen_domain_time if self._frozen_domain_time is not None else t_next
                obs_pos, _, obs_rad = self._domain_runtime.evaluate_obstacles_arrays(eval_t)
                if len(obs_rad) > 0:
                    diff = position[None, :] - obs_pos
                    dist_sq = diff[:, 0] ** 2 + diff[:, 1] ** 2
                    clr = float(np.min(np.sqrt(dist_sq) - (self.robot.r + obs_rad)))
                    if clr < self.min_obstacle_clearance:
                        self.min_obstacle_clearance = clr
                    if np.any(dist_sq <= (self.robot.r + obs_rad) ** 2):
                        self.step_collision = True
                        self._collision_substeps += 1
            elif self.obstacles:
                hit = False
                for obstacle in self.obstacles:
                    dist_o = float(np.linalg.norm(position - self._center(obstacle)))
                    clr = dist_o - (self.robot.r + obstacle.radius)
                    if clr < self.min_obstacle_clearance:
                        self.min_obstacle_clearance = clr
                    if dist_o <= self.robot.r + obstacle.radius:
                        hit = True
                if hit:
                    self.step_collision = True
                    self._collision_substeps += 1

            displacement = position - previous
            distance = np.linalg.norm(displacement)
            self.path_length += distance
            self.elapsed_time = t_next
            self.energy_proxy += substep_thrust_abs * self.robot.dt
            if distance > 1e-9:
                direction = np.arctan2(displacement[1], displacement[0])
                if self._last_path_direction is not None:
                    turn = (direction - self._last_path_direction + np.pi) % (2 * np.pi) - np.pi
                    self.path_smoothness += turn**2
                self._last_path_direction = direction
            self.trajectory.append(np.array([*position, self.robot.theta]))
            self.velocity_r_trajectory.append(self.robot.velocity_r[:2].copy())

            # 仅在建链并完成规定累计传输时长后标记 visited，未完成前保持当前目标锁定。
            if self.num_waypoints:
                ranges = np.linalg.norm(self.waypoints - position, axis=1)
                t_grid = round(round(t_next / self.robot.dt) * self.robot.dt, 9)
                reached = self.communication_tracker.step(ranges <= self.visit_radius, t_grid, ranges)
            else:
                reached = ()
            for index in reached:
                self.visited[index] = 1
                self.visit_order.append(int(index))
                newly_visited.append(int(index))
            if self.target_selection == "nearest_on_reach":
                self._next_control_substep = substep + 1
                self._update_target()
            if np.all(self.visited) and np.linalg.norm(self.goal - position) <= self.visit_radius:
                self._reason, self._terminated = "success", True
                break

        final_current = self.get_current_velocity(*self.robot.position)
        self.robot.update_velocity(final_current)
        last_xy = self.flow_history[-1][:2]
        if float(np.hypot(self.robot.x - last_xy[0], self.robot.y - last_xy[1])) >= 5.0:
            self.flow_history.append(
                np.array([self.robot.x, self.robot.y, final_current[0], final_current[1]], dtype=np.float32)
            )
            self.flow_history_times.append(float(self.elapsed_time))
            if len(self.flow_history) > 256:
                self.flow_history = self.flow_history[-256:]
                self.flow_history_times = self.flow_history_times[-256:]
        self._next_control_substep = self.robot.N
        self._update_target()
        self._next_control_substep = None
        self.step_count += 1
        self.collision = self.collision or self.step_collision
        self.collision_steps += int(self.step_collision)
        if not self._terminated and self.step_count >= self.max_steps:
            self._reason, self._truncated = "time_limit", True
        reward = (self.timestep_penalty + self.progress_weight *
                  (distance_before - np.linalg.norm(target - self.robot.position)) +
                  self.waypoint_reward * len(newly_visited))
        if self._reason == "success":
            reward += self.goal_reward
        if self.step_collision:
            reward += self.collision_penalty
        if self.out_of_bounds:
            reward += self.boundary_penalty
        if ((self._terminated or self._truncated) and self.target_selector is not None
                and hasattr(self.target_selector, "finish")):
            self.target_selector.finish(self.decision_context())
        observation, info = self._get_observation(), self._get_info(newly_visited)
        if self.render_mode == "human":
            self.render()
        return observation, float(reward), bool(self._terminated), bool(self._truncated), info


def make_task(*, start, waypoints, obstacles, initial_heading=0.0, goal=None, max_steps=600,
              sea=Sea(), vortices=(), domain_evolution=None, communication_radius_m=None, stations=False,
              communication=None):
    """固定地图，缺省终点为基地。所有坐标均为世界系米，艏向为弧度。"""
    if start is None or waypoints is None or obstacles is None or initial_heading is None:
        raise ValueError("VRX 需要显式的固定航点、障碍和艏向")
    if stations and (goal is None or communication_radius_m is None):
        raise ValueError("站点任务须指定通信半径和独立的返航基站坐标")
    comm_spec = CommunicationSpec.from_config(communication)
    if comm_spec is not None and comm_spec.enabled and communication_radius_m is None:
        raise ValueError("启用通信传输任务判定须同时指定 communication_radius_m")
    n_stations = len(waypoints) + 1 if stations else 0
    spec, drifters = evolution(domain_evolution, len(obstacles), n_stations, len(vortices))
    env = VrxTask(
        start=start, goal=goal, closed_loop=goal is None, initial_heading=initial_heading,
        waypoints=waypoints, obstacles=obstacles, vortices=vortices, background_current=sea.current_mps,
        domain_evolution=spec, visit_radius=3.0 if communication_radius_m is None else communication_radius_m,
        target_selection="nearest_on_reach", perception_noise=False, max_steps=max_steps,
        rigid_body_collision=False, collision_damage_enabled=False, communication=comm_spec,
    )
    if any(o.movable or o.vx or o.vy for o in env._fixed_obstacles):
        raise ValueError("障碍漂移由 domain_evolution 统一设置，不能另外指定 movable 或初速")
    if env.closed_loop and not env.num_waypoints:
        raise ValueError("闭环任务至少需要一个航点")
    env.sea = sea
    env.drifter_ids = drifters
    env.station_ids = []
    if stations:
        add_stations(env)
    env.communication = communication_radius_m is not None
    return env


def write_world(env, path, gui=False, *, lidar=False):
    """为本次运行写入独立 SDF。Gazebo 与任务使用相同的坐标、圆柱位置及半径。"""
    root = ET.Element("sdf", version="1.9")
    world = ET.SubElement(root, "world", name="patrol")
    physics = ET.SubElement(world, "physics", name="water", type="dart")
    ET.SubElement(physics, "max_step_size").text = str(PHYSICS_DT)
    ET.SubElement(physics, "real_time_factor").text = "0"
    ET.SubElement(world, "plugin", filename="gz-sim-physics-system", name="gz::sim::systems::Physics")
    if lidar:
        sensors = ET.SubElement(world, "plugin", filename="gz-sim-sensors-system",
                                name="gz::sim::systems::Sensors")
        ET.SubElement(sensors, "render_engine").text = "ogre2"
    ship = ET.SubElement(world, "include")
    ET.SubElement(ship, "uri").text = (path.parent / "wamv.urdf").resolve().as_uri()
    ET.SubElement(ship, "name").text = "wamv"
    ET.SubElement(ship, "pose").text = f"{env.start[0]} {env.start[1]} 0 0 0 {env.initial_heading}"
    for i, o in enumerate(env._fixed_obstacles):
        moving = i in env.drifter_ids
        station = i in env.station_ids
        prefix = "station" if station else "drifter" if moving else "island"
        model = ET.SubElement(world, "model", name=f"{prefix}_{i}")
        ET.SubElement(model, "static").text = "false" if moving else "true"
        ET.SubElement(model, "pose").text = f"{o.x} {o.y} 0 0 0 0"
        link = ET.SubElement(model, "link", name="body")
        if moving:
            # 外生圆柱不受重力。按实心圆柱给定惯量，使 DART 解算与艇体的接触冲量。
            ET.SubElement(link, "gravity").text = "false"
            inertial = ET.SubElement(link, "inertial")
            mass = 1000 * math.pi * o.radius**2 * 3
            ET.SubElement(inertial, "mass").text = str(mass)
            inertia = ET.SubElement(inertial, "inertia")
            for key in ("ixx", "iyy", "izz"):
                value = mass*o.radius**2/2 if key == "izz" else mass*(3*o.radius**2 + 36)/12
                ET.SubElement(inertia, key).text = str(value)
        for tag in (("collision",) if station else ("collision", "visual")):
            shape = ET.SubElement(link, tag, name=tag)
            cylinder = ET.SubElement(ET.SubElement(shape, "geometry"), "cylinder")
            ET.SubElement(cylinder, "radius").text = str(o.radius)
            ET.SubElement(cylinder, "length").text = "6"
    env.sea.add_wind(world)
    decorate(world, env, path.parent, gui)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


@dataclass(frozen=True)
class Sample:
    """Gazebo 世界系真值，依次为秒、米、弧度、m/s、rad/s 和本采样窗接触标志。"""

    time: float
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    vx: float
    vy: float
    wz: float
    contact: float


class Garden:
    """一次下发两桨绝对推力，等待 50 ms 仿真时间，再向策略返回同步状态。"""

    def __init__(self, process, log, viewer=None, speed=1.0, ocean=None, scanner=None):
        self.process = process
        self.log = log
        self.steps = 0
        self.viewer = viewer
        self.speed = speed
        self.next_frame = 0.0
        self.ocean = ocean
        self.scanner = scanner
        self.async_pacing = False

    def step(self, left, right):
        if self.viewer:
            if self.viewer.poll() is not None:
                raise RuntimeError("Gazebo 窗口已关闭或启动失败，请检查 gui.log")
            if not self.async_pacing:
                time.sleep(max(0, self.next_frame - time.monotonic()))
                self.next_frame = time.monotonic() + 0.05 / self.speed
        extra = self.ocean.command(self.steps) if self.ocean else ()
        command = " ".join(map(str, (left, right, *extra)))
        self.process.stdin.write((command + "\n").encode())
        self.process.stdin.flush()
        if not select.select([self.process.stdout], [], [], 15)[0]:
            raise TimeoutError(f"等待 Gazebo 状态超时，详见 {self.log}")
        fields = self.process.stdout.readline().split()
        count = len(self.ocean.ids) if self.ocean else 0
        if len(fields) != 12 + 2*count + (7 if self.scanner else 0) or fields[0] != b"VRX":
            raise RuntimeError(f"Gazebo 状态帧缺失或格式错误，详见 {self.log}")
        values = list(map(float, fields[1:]))
        self.steps += 1
        sample = Sample(*values[:11])
        if not all(map(math.isfinite, values)) or abs(sample.time - self.steps * 0.05) > 1e-6:
            raise RuntimeError(f"Gazebo 状态无效或时钟失步：{sample}")
        if abs(sample.z) > 1 or max(abs(sample.roll), abs(sample.pitch)) > math.pi / 2:
            raise RuntimeError(f"船体沉浮或姿态异常，请检查水动力插件：{sample}")
        if self.scanner:
            self.scanner.read(sample, values[-7:], self.process.stdout)
            values = values[:-7]
        if self.ocean:
            self.ocean.record(self.steps, sample, values[11:])
        return sample


def garden_settings(output):
    """只在子进程中启用 Garden 的库、模型和独立传输分区。"""
    lib = PREFIX / "lib"
    return dict(os.environ, HOME=str(output.resolve()), GZ_PARTITION=f"patrol_{uuid.uuid4().hex}",
                GZ_IP="127.0.0.1", GZ_SIM_RESOURCE_PATH=f"{VRX}/vrx_urdf:{VRX}/vrx_gz/models",
                GZ_SIM_SYSTEM_PLUGIN_PATH=f"{BUILD}:{lib}/gz-sim-7/plugins",
                GZ_SIM_PHYSICS_ENGINE_PATH=f"{lib}/gz-physics-6/engine-plugins",
                GZ_RENDERING_ENGINE_PATH=f"{lib}/gz-rendering-7/engine-plugins",
                GZ_CONFIG_PATH=f"{PREFIX}/share/gz", PATH=f"{PREFIX}/bin:{os.environ['PATH']}")


@contextmanager
def simulation(env, output, *, gui=False, speed=1.0, lidar=False):
    """Gazebo 每回合独立进程和通信分区。仅回收本次启动的进程。"""
    for name in ("vrx_server", "wamv.urdf", "libSurface.so", "libSimpleHydrodynamics.so",
                 "libWaves.so", "libUSVWind.so", "libWaveVisual.so"):
        if not (BUILD / name).is_file():
            raise FileNotFoundError(f"缺少 {name}，请先运行 bash experiments/vrx/build.sh")
    world = output / "world.sdf"
    log = output / "gazebo.log"
    if gui and (not math.isfinite(speed) or speed <= 0):
        raise ValueError("GUI 播放速率须为正")
    ocean = Ocean(env) if env.domain_evolution_config or env.num_vortices else None
    args = [FLOW_TOPIC, *(f"drifter_{i}" for i in ocean.ids)] if ocean else []
    env.sea.write_ship(BUILD / "wamv.urdf", output / "wamv.urdf", FLOW_TOPIC if ocean else None)
    write_world(env, world, gui, lidar=lidar)
    settings = garden_settings(output)
    settings.pop("COEVO_LIDAR_TOPIC", None)
    scanner = None
    if lidar:
        from .lidar import Scanner, TOPIC, mount
        mount(output / "wamv.urdf")
        settings["COEVO_LIDAR_TOPIC"] = TOPIC
        scanner = Scanner()
    viewer = None
    with log.open("w") as stderr, subprocess.Popen(
        [BUILD / "vrx_server", world.resolve(), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=stderr, env=settings,
    ) as process:
        try:
            if gui:
                config = output / "gui.config"
                gui_config(PREFIX / "share/gz/gz-sim7/gui/gui.config", config)
                settings.setdefault("XAUTHORITY", str(Path.home() / ".Xauthority"))
                with (output / "gui.log").open("w") as gui_log:
                    viewer = subprocess.Popen(["gz", "sim", "-g", "--gui-config", config.resolve()],
                                              env=settings, stdout=gui_log, stderr=subprocess.STDOUT)
            yield Garden(process, log, viewer, speed, ocean, scanner)
        finally:
            if viewer and viewer.poll() is None:
                viewer.terminate()
                try:
                    viewer.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    viewer.kill()
                    viewer.wait()
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.returncode:
            raise RuntimeError(f"Gazebo 异常退出（{process.returncode}），详见 {log}")


class VrxRobot(Robot):
    """复用训练观测、任务与指标。位置和速度均取自 VRX，禁用本地运动积分。"""

    def __init__(self, garden, map_size, *, tracker=None, link=None):
        self.garden = None
        super().__init__()
        self.garden = garden
        self.ocean = garden.ocean if isinstance(garden, Garden) else None
        self.map_size = np.asarray(map_size)
        self.samples = []
        self.thrusts = []
        self.tracker = tracker
        self.link = link
        self.applied = []

    def reset(self, start, theta, current):
        super().reset(start, theta, current)
        if self.garden is None:  # Robot 构造时的初次清零
            return
        if self.samples:
            raise RuntimeError("每次 reset 需要独立的 Gazebo 世界")
        for _ in range(SETTLE_STEPS):
            sample = self.garden.step(0.0, 0.0)
            if self.tracker is not None:
                if self.link:
                    self.link.publish_scan()
                    self.link.receive_scans(sample.time)
                elif self.garden.scanner.cloud is not None:
                    self.tracker.update(*self.garden.scanner.cloud)
        heading_error = math.remainder(sample.yaw - theta, 2 * math.pi)
        if (np.linalg.norm(np.array([sample.x, sample.y]) - start) > 0.1
                or abs(heading_error) > 0.01 or sample.contact):
            raise RuntimeError("静浮后偏离初始位姿或发生接触")
        self._accept(sample, current)
        if self.tracker is not None:
            self.tracker.check_time(sample.time)
        if self.link:
            self.link.start()

    def _accept(self, sample, current):
        self.x, self.y, self.theta = sample.x, sample.y, sample.yaw % (2 * np.pi)
        # 取窗末位置处的流速，保证环境在同一时刻回算对地速度时与真值一致。
        if self.ocean:
            current = self.ocean.current[len(self.samples)]
        # Gazebo 返回对地速度。决策上下文另需对水速度，禁止重复叠加海流。
        self.velocity_r[:] = sample.vx - current[0], sample.vy - current[1], sample.wz
        self.update_velocity(current)
        self.samples.append(sample)
        if np.any(self.position < self.r) or np.any(self.position > self.map_size - self.r):
            raise RuntimeError(f"越出策略地图净空范围，VRX 无虚拟墙：{self.position}")

    def update_state(self, action, current_velocity, is_new_action=False, *,
                     thruster_efficiency=(1., 1.), damping_scale=1.):
        if tuple(thruster_efficiency) != (1., 1.) or damping_scale != 1.:
            raise ValueError("VRX 未启用执行器故障或阻尼调制")
        if is_new_action:
            # 训练侧顺序不变。输出交换两桨以匹配 ENU 下的正偏航力矩。
            old = np.array([self.left_thrust, self.right_thrust])
            thrusts = np.clip(old + 1000 * self.dt * self.N * action, self.min_thrust, self.max_thrust)
            self.left_thrust, self.right_thrust = map(float, thrusts)
            self.thrusts.append((self.right_thrust, self.left_thrust))
            if self.link:
                self.link.command(self.samples[-1].time, *self.thrusts[-1])
        if self.link:
            sample, applied = self.link.next_sample()
            self.right_thrust, self.left_thrust = applied[:2]
            self.applied.append(applied)
        else:
            sample = self.garden.step(self.right_thrust, self.left_thrust)
            if self.tracker is not None:
                if self.garden.scanner.cloud is not None:
                    self.tracker.update(*self.garden.scanner.cloud)
                self.tracker.check_time(sample.time)
        self._accept(sample, current_velocity)
