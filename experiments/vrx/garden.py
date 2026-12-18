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
from .ocean import FLOW_TOPIC, Ocean, add_stations, evolution
from .scene import decorate, gui_config
from .sea import PHYSICS_DT, Sea, SETTLE_STEPS, VRX


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "Results/vrx"
BUILD = BASE / "build"
PREFIX = BASE / "garden"


class VrxTask(USVEnv):
    """保持任务逻辑不变，使观测与 Gazebo 使用同一采样时刻的分段漂移速度。"""

    def _active_obstacles(self, t=None):
        if t is None and self._domain_runtime is not None:
            # 累加 0.05 s 可能略小于 0.5 s 的分段边界。按采样号求值，避免提前取上一段速度。
            t = round(self.elapsed_time / self.robot.dt) * self.robot.dt
        return super()._active_obstacles(t)


def make_task(*, start, waypoints, obstacles, initial_heading=0.0, goal=None, max_steps=600,
              sea=Sea(), vortices=(), domain_evolution=None, communication_radius_m=None, stations=False):
    """固定地图，缺省终点为基地。所有坐标均为世界系米，艏向为弧度。"""
    if start is None or waypoints is None or obstacles is None or initial_heading is None:
        raise ValueError("VRX 需要显式的固定航点、障碍和艏向")
    if stations and (goal is None or communication_radius_m is None):
        raise ValueError("站点任务须指定通信半径和独立的返航基站坐标")
    n_stations = len(waypoints) + 1 if stations else 0
    spec, drifters = evolution(domain_evolution, len(obstacles), n_stations, len(vortices))
    env = VrxTask(
        start=start, goal=goal, closed_loop=goal is None, initial_heading=initial_heading,
        waypoints=waypoints, obstacles=obstacles, vortices=vortices, background_current=sea.current_mps,
        domain_evolution=spec, visit_radius=3.0 if communication_radius_m is None else communication_radius_m,
        target_selection="nearest_on_reach", perception_noise=False, max_steps=max_steps,
        rigid_body_collision=False, collision_damage_enabled=False,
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


def write_world(env, path, gui=False):
    """为本次运行写入独立 SDF。Gazebo 与任务使用相同的坐标、圆柱位置及半径。"""
    root = ET.Element("sdf", version="1.9")
    world = ET.SubElement(root, "world", name="patrol")
    physics = ET.SubElement(world, "physics", name="water", type="dart")
    ET.SubElement(physics, "max_step_size").text = str(PHYSICS_DT)
    ET.SubElement(physics, "real_time_factor").text = "0"
    ET.SubElement(world, "plugin", filename="gz-sim-physics-system", name="gz::sim::systems::Physics")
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

    def __init__(self, process, log, viewer=None, speed=1.0, ocean=None):
        self.process = process
        self.log = log
        self.steps = 0
        self.viewer = viewer
        self.speed = speed
        self.next_frame = 0.0
        self.ocean = ocean

    def step(self, left, right):
        if self.viewer:
            if self.viewer.poll() is not None:
                raise RuntimeError("Gazebo 窗口已关闭或启动失败，请检查 gui.log")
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
        if len(fields) != 12 + 2*count or fields[0] != b"VRX":
            raise RuntimeError(f"Gazebo 状态帧缺失或格式错误，详见 {self.log}")
        values = list(map(float, fields[1:]))
        self.steps += 1
        sample = Sample(*values[:11])
        if not all(map(math.isfinite, values)) or abs(sample.time - self.steps * 0.05) > 1e-6:
            raise RuntimeError(f"Gazebo 状态无效或时钟失步：{sample}")
        if abs(sample.z) > 1 or max(abs(sample.roll), abs(sample.pitch)) > math.pi / 2:
            raise RuntimeError(f"船体沉浮或姿态异常，请检查水动力插件：{sample}")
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
def simulation(env, output, *, gui=False, speed=1.0):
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
    write_world(env, world, gui)
    settings = garden_settings(output)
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
            yield Garden(process, log, viewer, speed, ocean)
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

    def __init__(self, garden, map_size):
        self.garden = None
        super().__init__()
        self.garden = garden
        self.ocean = garden.ocean if isinstance(garden, Garden) else None
        self.map_size = np.asarray(map_size)
        self.samples = []
        self.thrusts = []

    def reset(self, start, theta, current):
        super().reset(start, theta, current)
        if self.garden is None:  # Robot 构造时的初次清零
            return
        if self.samples:
            raise RuntimeError("每次 reset 需要独立的 Gazebo 世界")
        for _ in range(SETTLE_STEPS):
            sample = self.garden.step(0.0, 0.0)
        heading_error = math.remainder(sample.yaw - theta, 2 * math.pi)
        if (np.linalg.norm(np.array([sample.x, sample.y]) - start) > 0.1
                or abs(heading_error) > 0.01 or sample.contact):
            raise RuntimeError("静浮后偏离初始位姿或发生接触")
        self._accept(sample, current)

    def _accept(self, sample, current):
        self.x, self.y, self.theta = sample.x, sample.y, sample.yaw % (2 * np.pi)
        # 取窗末位置处的流速，保证环境在同一时刻回算对地速度时与真值一致。
        if self.ocean:
            current = self.ocean.current[-1]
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
        self._accept(self.garden.step(self.right_thrust, self.left_thrust), current_velocity)
