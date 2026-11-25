"""单 USV 自由顺序多途径点巡航环境，物理量统一采用国际单位制（SI）。

使用示例
--------
    # 按指定数量随机生成场景，相同种子可复现布局与感知噪声。
    env = USVEnv(num_waypoints=6, num_obstacles=20, num_vortices=3)
    observation, info = env.reset(seed=42)
    observation, reward, terminated, truncated, info = env.step([1., 1.])

    # 各类对象可分别选择固定或随机；随机生成时仍需满足相互避让约束。
    env = USVEnv(waypoints=[(40, 40), (100, 80), (160, 170)],
                 num_obstacles=20, num_vortices=3)
    env.reset(seed=42)

    # 显式加载草图固定预设，并保存场景图。
    env = USVEnv(**sketch_scene())
    env.reset(seed=42)
    figure, axes = env.plot_scene()
    figure.savefig("scene.png", dpi=160, bbox_inches="tight")

    # 闭环巡航：访问全部途径点后返回出发点，同样支持随机、固定和混合布局。
    env = USVEnv(closed_loop=True, num_waypoints=6)
    env.reset(seed=42)
    env = USVEnv(**sketch_scene(closed_loop=True))
    env.reset(seed=42)

``reset(seed=s)`` 重现指定种子的场景及感知噪声；``reset()`` 继续生成下一回合。
同一环境实例的对象数量保持不变。列表为 ``None`` 时按数量随机生成，
空列表 ``[]`` 表示明确禁用该类对象；提供非空列表则固定使用其中的配置。
障碍物支持 ``(x, y, radius)``；涡流支持
``(x, y, core_radius, edge_speed, clockwise[, region_radius])``。
也可传入下方定义的数据类，或使用相同字段名的字典。

模型来源
--------
WAM-V 参数、推进器动作语义及显式积分顺序移植自：
Distributional_RL_Decision_and_Control/train_RL_agents/marinenav_env/
envs/utils/robot.py（https://arxiv.org/abs/2412.09466）。
Rankine 涡流参考 Multi_Robot_Distributional_RL_Navigation
（https://arxiv.org/abs/2402.11799，公式 5）。普通背景流、单艇多途径点任务
及草图布局为本环境新增内容。固定 Rankine 涡流用于近似强流区，并非真实湍流模型。

坐标约定
--------
保留原代码的世界系北—东—地（NED）、艇体系前—右—下约定，以及偏航和推力符号。
绘图将数值 X 轴向右、Y 轴向上，因此正偏航在图中呈逆时针，并非北向上的地理图。
涡流参数 ``clockwise`` 单独按该绘图平面的顺、逆时针解释。
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from numbers import Integral

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from Env.domain_evolution import DomainEvolutionRuntime, resolve_evolution_config


@dataclass(frozen=True)
class Obstacle:
    """静态圆形障碍物；中心坐标和半径的单位均为米。"""

    x: float
    y: float
    radius: float = 4.0


@dataclass(frozen=True)
class Vortex:
    """固定 Rankine 涡流；中心与半径单位为米，核边流速单位为米/秒。"""

    x: float
    y: float
    core_radius: float
    edge_speed: float
    clockwise: bool  # True 表示在 X 向右、Y 向上的绘图平面中顺时针旋转。
    region_radius: float | None = None  # 仅用于绘制强流区域外沿，不截断核外流场。


class Robot:
    """参考项目 WAM-V 三自由度模型的精简移植，保留纵荡、横荡和偏航运动。"""

    def __init__(self):
        # 物理积分间隔 0.05 秒，每个控制动作持续 10 个子步，即 0.5 秒。
        self.dt, self.N = 0.05, 10
        self.length, self.width = 5.0, 2.5
        self.r = float(np.hypot(self.length, self.width) / 2)  # 船体外接圆用于保守碰撞检测。
        self.min_thrust, self.max_thrust = -500.0, 1000.0
        self.m, self.Izz = 400.0, 450.0  # 质量（kg）及偏航转动惯量（kg·m²）。
        # 刚体质量、附加质量与线性阻尼矩阵，符号和数值均沿用参考模型。
        self.M_RB = np.diag([self.m, self.m, self.Izz])
        self.M_A = np.diag([-20.0, 0.0, 980.0])
        self.D = np.diag([100.0, 100.0, 980.0])
        self.M = self.M_RB + self.M_A
        self.reset((0.0, 0.0), 0.0, np.zeros(2))

    @property
    def position(self):
        """返回世界坐标系中的船体中心位置副本，单位为米。"""
        return np.array([self.x, self.y], dtype=np.float64)

    def reset(self, start, theta, current):
        """重置位姿、相对水流速度和推力，并叠加初始位置处的海流。"""
        self.x, self.y = map(float, start)
        self.theta = float(theta) % (2 * np.pi)
        # 前两项为世界系相对水流速度（m/s），第三项为偏航角速度（rad/s）。
        self.velocity_r = np.zeros(3, dtype=np.float64)
        self.left_thrust = self.right_thrust = 0.0
        self.update_velocity(current)

    def rotation(self):
        """返回艇体系平面向量转换到世界系的旋转矩阵。"""
        c, s = np.cos(self.theta), np.sin(self.theta)
        return np.array([[c, -s], [s, c]])

    def project_to_robot_frame(self, value, is_vector=True):
        """将世界系向量或位置转换到艇体系；位置需先减去船体中心坐标。"""
        value = np.asarray(value, dtype=np.float64)
        return self.rotation().T @ (value if is_vector else value - self.position)

    def update_velocity(self, current_velocity):
        """对地速度等于相对水流速度与当地流速之和；海流只影响平移分量。"""
        current = np.asarray(current_velocity, dtype=np.float64)
        self.velocity = self.velocity_r.copy()
        self.velocity[:2] += current[:2]

    def update_state(self, action, current_velocity, is_new_action=False, *,
                     thruster_efficiency=(1.0, 1.0), damping_scale=1.0):
        """执行一个物理子步；仅在新控制动作开始时更新左右推进器推力。"""
        # 保留参考实现的顺序：旧速度 → 位姿 → 推力 → 新速度。
        self.update_velocity(current_velocity)
        self.x += self.velocity[0] * self.dt
        self.y += self.velocity[1] * self.dt
        self.theta = (self.theta + self.velocity[2] * self.dt) % (2 * np.pi)
        if is_new_action:
            # 动作为归一化推力变化率，每控制步一次性累计 500*a N。
            # 其余子步保持该推力；动作零值表示维持推力，而非关闭推进器。
            increment = np.asarray(action) * (1000.0 * self.dt * self.N)
            self.left_thrust = float(np.clip(self.left_thrust + increment[0],
                                            self.min_thrust, self.max_thrust))
            self.right_thrust = float(np.clip(self.right_thrust + increment[1],
                                             self.min_thrust, self.max_thrust))
        self.compute_motion(thruster_efficiency=thruster_efficiency, damping_scale=damping_scale)

    def compute_motion(self, *, thruster_efficiency=(1.0, 1.0), damping_scale=1.0):
        """在艇体系中计算水动力和推进力，再将更新后的相对速度转回世界系。"""
        rotation = self.rotation()
        u_r, v_r = rotation.T @ self.velocity_r[:2]
        u, v = rotation.T @ self.velocity[:2]
        r = self.velocity[2]
        # 刚体与附加质量科氏项；交叉水动力导数取原模型中的零值。
        c_rb = np.array([[0.0, -self.m * r, 0.0],
                         [self.m * r, 0.0, 0.0], [0.0, 0.0, 0.0]])
        c_a = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -20.0 * u_r],
                        [0.0, 20.0 * u_r, 0.0]])
        d_n = np.diag([150.0 * abs(u_r), 150.0 * abs(v_r), 950.0 * abs(r)])  # 非线性阻尼。
        # 同向推力产生纵向力，左右推力差通过半船宽力臂产生偏航力矩；默认效能与阻尼倍率均为 1.0。
        eff_l, eff_r = float(thruster_efficiency[0]), float(thruster_efficiency[1])
        f_l = self.left_thrust * eff_l
        f_r = self.right_thrust * eff_r
        tau = np.array([f_l + f_r, 0.0, (f_l - f_r) * self.width / 2])
        relative = np.array([u_r, v_r, r])
        damping = (self.D + d_n) if damping_scale == 1.0 else float(damping_scale) * (self.D + d_n)
        # 求解 M·加速度 = 推进力 - 科氏力 - 阻尼力，并采用显式欧拉积分。
        rhs = -c_rb @ np.array([u, v, r]) - (c_a + damping) @ relative + tau
        relative += np.linalg.solve(self.M, rhs) * self.dt
        self.velocity_r = np.concatenate((rotation @ relative[:2], relative[2:]))


def _point(value, name):
    """校验二维有限数值输入，并返回独立数组以避免外部原地修改。"""
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (2,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be a finite (x, y) pair")
    return value.copy()


def _count(value, fixed, default, name):
    """解析数量：未指定时取固定列表长度或默认值，显式冲突则报错。"""
    if value is None:
        return default if fixed is None else len(fixed)
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    if fixed is not None and value != len(fixed):
        raise ValueError(f"{name}={value} conflicts with fixed list length {len(fixed)}")
    return int(value)


def _positive(value, name, allow_zero=False):
    """校验有限正数；允许时也接受零。"""
    value = float(value)
    if not np.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'non-negative' if allow_zero else 'positive'}")
    return value


class USVEnv(gym.Env):
    """单艇连续控制环境：自由访问全部途径点后抵达终点或返回出发点。

    配置说明：
      num_waypoints / num_obstacles / num_vortices：各类对象数量。
      waypoints / obstacles / vortices：固定配置；None 表示随机，[] 表示无该类对象。
      map_size / start / goal：地图尺寸、起点与终点；普通任务中未给终点时取右上角内侧 5 米。
      closed_loop：为 True 时终点取起点；显式传入不同终点会报错。
        直接指定 goal=start 也会识别为闭环。全部途径点完成前返回基地不会成功。
      target_selection：nearest_each_step 沿用每控制步重选最近点；
        nearest_on_reach 锁定当前点，到达后再选最近未访问点。经过其他点仍计访问。
      background_current：世界系恒定背景流；各涡流速度在其基础上叠加。
      obstacle_radius：随机障碍物半径；两个 vortex_*_range 控制随机涡核半径和核边流速。
      clearance：随机采样的额外净空；固定布局只进行边界及真实几何碰撞校验。
      waypoint_boundary_clearance：随机途径点在船体半径和访问半径之外的边界机动净空。
        不改变固定途径点、起点和终点的位置要求。
      endpoint_sampling：零途径点开环训练的 random_leg 起终点分布；默认保持固定端点。
      random_initial_heading / initial_heading：随机初始艏向或显式固定艏向；显式值优先。
      max_sampling_attempts：每个随机对象的最大放置尝试次数，失败时不会减少数量。
      visit_radius / max_steps：到达判定距离及每回合最大控制步数。
      sensor_range / max_objects / perception_noise：感知距离、障碍观测槽位数及噪声开关。
      timestep_penalty / progress_weight / waypoint_reward / goal_reward：
        每步惩罚、距离进展权重、首次访问奖励及完整任务奖励。
      collision_penalty / boundary_penalty：每个发生障碍碰撞或越界裁剪的控制步分别扣一次。
        碰撞和越界均不结束回合；越界仅裁剪位置，保留速度、艏向及推力。
      render_mode：human 弹出绘图窗口，rgb_array 返回 RGB 图像数组。

    观测字典（物理量为 float32，掩码为 int8；N 为途径点数，K 为障碍槽位数）：
      ego (9)：世界系 x、y、sin(艏向)、cos(艏向)、艇体系对地速度两分量、
               偏航角速度、左推进器推力、右推进器推力。
      target (2)：下一控制动作参考目标在艇体系中的相对位置。
      goal (2)、waypoints (N,2)：终点及全部途径点在艇体系中的相对位置。
      visited (N)：访问状态，已访问为 1，未访问为 0。
      current (2)：船体当前位置的海流在艇体系中的速度。
      obstacles (K,5)：障碍相对位置两分量、艇体系对地速度两分量及障碍半径。
      obstacle_mask (K)：对应障碍行是否有效；不足 K 行时用零填充。

    感知噪声沿用参考项目：位置与速度高斯噪声标准差分别为 0.05 m、0.05 m/s，
    半径估计为 0.8*r + 0.2*r*vonmises(0,1)/pi。碰撞始终使用无噪声的真实几何。
    energy_proxy 为绝对推力时间积分（N·s），并非焦耳意义的能耗；
    path_smoothness 为航迹几何转角平方和（rad²），不等同于艇艏角变化量。
    info.collision 为回合累计碰撞标志，step_collision 为当步标志，collision_steps
    为碰撞控制步数；out_of_bounds 表示当步是否发生越界裁剪。重置时全部清零。
    回合只因完整任务成功而终止，或因达到最大控制步数而超时截断。
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 2}

    def __init__(
        self, *, num_waypoints=None, num_obstacles=None, num_vortices=None,
        waypoints=None, obstacles=None, vortices=None, map_size=(200.0, 200.0),
        start=(5.0, 5.0), goal=None, closed_loop=False, background_current=(0.2, 0.1),
        target_selection="nearest_each_step", target_selector=None,
        obstacle_radius=4.0, vortex_core_radius_range=(5.0, 8.0),
        vortex_edge_speed_range=(1.0, 1.5), clearance=10.0,
        waypoint_boundary_clearance=5.0,
        endpoint_sampling=None, random_initial_heading=False, initial_heading=None,
        max_sampling_attempts=5000, visit_radius=2.0, max_steps=2000,
        sensor_range=20.0, max_objects=5, perception_noise=True,
        timestep_penalty=-0.1, progress_weight=1.0, waypoint_reward=10.0,
        goal_reward=50.0, collision_penalty=-50.0, boundary_penalty=-1.0,
        domain_evolution=None, allow_midleg_replan=False, render_mode=None,
    ):
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unknown render_mode: {render_mode}")
        self.render_mode = render_mode
        if target_selection not in ("nearest_each_step", "nearest_on_reach"):
            raise ValueError("target_selection must be nearest_each_step or nearest_on_reach")
        self.target_selection = target_selection
        if target_selector is not None:
            if not callable(target_selector):
                raise ValueError("target_selector must be callable")
            if target_selection != "nearest_on_reach":
                raise ValueError("target_selector requires nearest_on_reach switching")
        # 可选决策器由运行层装配，环境不依赖具体规划算法或模型。
        self.target_selector = target_selector
        self.robot = Robot()
        self.map_size = _point(map_size, "map_size")
        if np.any(self.map_size <= 2 * self.robot.r):
            raise ValueError("map_size must accommodate the vessel's collision circle")
        self.width, self.height = map(float, self.map_size)
        self.start = _point(start, "start")
        # 显式闭环时仅补全缺省终点，不覆盖用户传入的不同终点。
        if closed_loop and goal is None:
            goal = self.start.copy()
        self.goal = _point(self.map_size - 5 if goal is None else goal, "goal")
        if closed_loop and not np.array_equal(self.goal, self.start):
            raise ValueError("closed_loop=True requires goal to equal start")
        # 按实际坐标识别模式，兼容原有直接设置 goal=start 的调用方式。
        self.closed_loop = bool(np.array_equal(self.goal, self.start))
        self.background_current = _point(background_current, "background_current")
        self._fixed_waypoints = None if waypoints is None else np.array(
            [_point(p, "waypoint") for p in waypoints], dtype=np.float64).reshape(-1, 2)
        self._fixed_obstacles = None if obstacles is None else tuple(
            self._obstacle(o) for o in obstacles)
        self._fixed_vortices = None if vortices is None else tuple(
            self._vortex(v) for v in vortices)
        self.num_waypoints = _count(num_waypoints, self._fixed_waypoints, 4, "num_waypoints")
        self.num_obstacles = _count(num_obstacles, self._fixed_obstacles, 27, "num_obstacles")
        self.num_vortices = _count(num_vortices, self._fixed_vortices, 4, "num_vortices")
        self.obstacle_radius = _positive(obstacle_radius, "obstacle_radius")
        self.vortex_core_radius_range = self._range(vortex_core_radius_range, "vortex_core_radius_range")
        self.vortex_edge_speed_range = self._range(vortex_edge_speed_range, "vortex_edge_speed_range", True)
        self.clearance = _positive(clearance, "clearance", True)
        self.waypoint_boundary_clearance = _positive(
            waypoint_boundary_clearance, "waypoint_boundary_clearance", True)
        self.visit_radius = _positive(visit_radius, "visit_radius")
        self.sensor_range = _positive(sensor_range, "sensor_range")
        self.max_steps = _count(max_steps, None, 2000, "max_steps")
        self.max_sampling_attempts = _count(max_sampling_attempts, None, 5000, "max_sampling_attempts")
        if self.max_steps == 0 or self.max_sampling_attempts == 0:
            raise ValueError("max_steps and max_sampling_attempts must be positive")
        self.max_objects = _count(max_objects, None, 5, "max_objects")
        self.perception_noise = bool(perception_noise)
        self.random_initial_heading = bool(random_initial_heading)
        self.initial_heading = None if initial_heading is None else float(initial_heading)
        if self.initial_heading is not None and not np.isfinite(self.initial_heading):
            raise ValueError("initial_heading must be finite")
        self.endpoint_sampling = None
        if endpoint_sampling is not None:
            if not isinstance(endpoint_sampling, dict) or endpoint_sampling.get("mode") != "random_leg":
                raise ValueError("endpoint_sampling must use mode='random_leg'")
            if self.num_waypoints or self.closed_loop:
                raise ValueError("random_leg endpoint sampling requires zero waypoints and an open task")
            probabilities = np.asarray(endpoint_sampling.get("probabilities", [.5, .25, .25]), dtype=float)
            if (probabilities.shape != (3,) or not np.all(np.isfinite(probabilities))
                    or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0)):
                raise ValueError("endpoint_sampling probabilities must contain three values summing to one")
            base = _point(endpoint_sampling.get("base", [5., 5.]), "endpoint_sampling base")
            if not self._inside(base, self.robot.r):
                raise ValueError("endpoint_sampling base must leave vessel clearance to the boundary")
            self.endpoint_sampling = {"mode": "random_leg", "base": base.tolist(),
                                      "probabilities": (probabilities / probabilities.sum()).tolist()}
        for name, value in (("timestep_penalty", timestep_penalty), ("progress_weight", progress_weight),
                            ("waypoint_reward", waypoint_reward), ("goal_reward", goal_reward),
                            ("collision_penalty", collision_penalty), ("boundary_penalty", boundary_penalty)):
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            setattr(self, name, float(value))

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        box = lambda shape: spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float32)
        self.observation_space = spaces.Dict({
            "ego": box((9,)), "target": box((2,)), "goal": box((2,)),
            "waypoints": box((self.num_waypoints, 2)),
            "visited": spaces.Box(0, 1, shape=(self.num_waypoints,), dtype=np.int8),
            "current": box((2,)), "obstacles": box((self.max_objects, 5)),
            "obstacle_mask": spaces.Box(0, 1, shape=(self.max_objects,), dtype=np.int8),
        })
        # 数量在构造时确定，后续回合只改变布局，不改变观测空间维度。
        # 掩码使用 Box，以支持 MultiBinary 不接受的零长度情形。
        self.waypoints = np.empty((0, 2), dtype=np.float64)
        self.obstacles, self.vortices = [], []
        self.domain_evolution_config = resolve_evolution_config(domain_evolution)
        self.allow_midleg_replan = bool(allow_midleg_replan)
        self._domain_runtime = None
        self._frozen_domain_time = None
        self._ready = False
        self._figure = None
        self._validate_fixed()

    @staticmethod
    def _range(value, name, allow_zero=False):
        """校验随机采样区间，允许上下界相等以固定该参数。"""
        low, high = _point(value, name)
        _positive(low, name, allow_zero)
        if high < low:
            raise ValueError(f"{name} must have low <= high")
        return float(low), float(high)

    @staticmethod
    def _obstacle(value):
        """统一接收障碍物数据类、字段字典或位置半径元组。"""
        result = value if isinstance(value, Obstacle) else (
            Obstacle(**value) if isinstance(value, dict) else Obstacle(*value))
        _point((result.x, result.y), "obstacle center")
        _positive(result.radius, "obstacle radius")
        return result

    @staticmethod
    def _vortex(value):
        """统一接收涡流配置，并校验半径、核边流速和旋向。"""
        result = value if isinstance(value, Vortex) else (
            Vortex(**value) if isinstance(value, dict) else Vortex(*value))
        _point((result.x, result.y), "vortex center")
        _positive(result.core_radius, "vortex core_radius")
        _positive(result.edge_speed, "vortex edge_speed", True)
        if not isinstance(result.clockwise, (bool, np.bool_)):
            raise ValueError("vortex clockwise must be a boolean")
        if result.region_radius is not None:
            _positive(result.region_radius, "vortex region_radius")
        return result

    def _inside(self, point, radius):
        """判断以 point 为中心、给定半径的圆是否完全位于地图内。"""
        return bool(np.all(point >= radius) and np.all(point <= self.map_size - radius))

    @staticmethod
    def _center(obj):
        return np.array([obj.x, obj.y], dtype=np.float64)

    def _validate_fixed(self):
        """检查固定场景的边界和目标净空；固定位置发生冲突时直接报错。"""
        # 随机端点尚未产生，构造时的占位端点不参与固定障碍校验。
        points = [self.start, self.goal] if self.endpoint_sampling is None else []
        if self._fixed_waypoints is not None:
            points.extend(self._fixed_waypoints)
        for point in points:
            if not self._inside(point, self.robot.r):
                raise ValueError("start, goal and waypoints must leave vessel clearance to the boundary")
        for obstacle in self._fixed_obstacles or ():
            if not self._inside(self._center(obstacle), obstacle.radius):
                raise ValueError("fixed obstacle extends beyond the map")
            if any(np.linalg.norm(point - self._center(obstacle)) <= obstacle.radius + self.robot.r
                   for point in points):
                raise ValueError("fixed obstacle collides with start, goal or a fixed waypoint")
        for vortex in self._fixed_vortices or ():
            if not self._inside(self._center(vortex), vortex.core_radius):
                raise ValueError("fixed vortex core extends beyond the map")

    def _sample(self, label, index, total, candidate, valid):
        """使用拒绝采样放置单个对象，达到尝试上限后明确报告失败。"""
        for _ in range(self.max_sampling_attempts):
            value = candidate()
            if valid(value):
                return value
        raise RuntimeError(f"Cannot place {label} {index + 1}/{total} after "
                           f"{self.max_sampling_attempts} attempts; adjust counts, sizes or clearance")

    def _sample_position(self, margin):
        """在地图内均匀采样中心位置，四周保留指定边距。"""
        if np.any(self.map_size <= 2 * margin):
            raise RuntimeError(f"Map is too small for random placement with margin {margin:g} m")
        return self._layout_rng.uniform(margin, self.map_size - margin)

    def _generate_scene(self):
        """按途径点、涡流、障碍物的顺序生成场景，并同时避让所有固定对象。"""
        fixed_obstacles = self._fixed_obstacles or ()
        fixed_vortices = self._fixed_vortices or ()
        points = [self.start, self.goal]
        # 固定途径点直接复制；随机途径点还需避开固定障碍、固定涡核及其他目标点。
        if self._fixed_waypoints is not None:
            self.waypoints = self._fixed_waypoints.copy()
        else:
            sampled = []
            for i in range(self.num_waypoints):
                def valid(point):
                    return (all(np.linalg.norm(point - p) >= max(self.clearance, 2 * self.visit_radius)
                                for p in points + sampled)
                            and all(np.linalg.norm(point - self._center(o)) >
                                    o.radius + self.robot.r + self.clearance for o in fixed_obstacles)
                            and all(np.linalg.norm(point - self._center(v)) >
                                    v.core_radius + self.clearance for v in fixed_vortices))
                # 随机点为到达后转向预留机动空间；固定边缘任务仍使用原始坐标。
                boundary_margin = self.robot.r + self.visit_radius + self.waypoint_boundary_clearance
                sampled.append(self._sample("waypoint", i, self.num_waypoints,
                    lambda: self._sample_position(boundary_margin), valid))
            self.waypoints = np.array(sampled, dtype=np.float64).reshape(-1, 2)
        points.extend(self.waypoints)

        # 涡流需避开所有目标点、固定障碍物与其他涡核。
        self.vortices = list(fixed_vortices)
        if self._fixed_vortices is None:
            for i in range(self.num_vortices):
                def candidate_vortex():
                    radius = self._layout_rng.uniform(*self.vortex_core_radius_range)
                    x, y = self._sample_position(radius)
                    return Vortex(float(x), float(y), float(radius),
                                  float(self._layout_rng.uniform(*self.vortex_edge_speed_range)),
                                  bool(self._layout_rng.integers(2)))
                def valid_vortex(value):
                    center = self._center(value)
                    return (all(np.linalg.norm(center - p) > value.core_radius + self.clearance
                                for p in points)
                            and all(np.linalg.norm(center - self._center(o)) >
                                    value.core_radius + o.radius + self.clearance for o in fixed_obstacles)
                            and all(np.linalg.norm(center - self._center(v)) >
                                    value.core_radius + v.core_radius + self.clearance for v in self.vortices))
                self.vortices.append(self._sample("vortex", i, self.num_vortices,
                                                  candidate_vortex, valid_vortex))

        # 最后放置障碍物，保证其避开全部目标点和已确定的涡核。
        self.obstacles = list(fixed_obstacles)
        if self._fixed_obstacles is None:
            for i in range(self.num_obstacles):
                def candidate_obstacle():
                    x, y = self._sample_position(self.obstacle_radius)
                    return Obstacle(float(x), float(y), self.obstacle_radius)
                def valid_obstacle(value):
                    center = self._center(value)
                    return (all(np.linalg.norm(center - p) >
                                value.radius + self.robot.r + self.clearance for p in points)
                            and all(np.linalg.norm(center - self._center(o)) >
                                    value.radius + o.radius + self.clearance for o in self.obstacles)
                            and all(np.linalg.norm(center - self._center(v)) >
                                    value.radius + v.core_radius + self.clearance for v in self.vortices))
                self.obstacles.append(self._sample("obstacle", i, self.num_obstacles,
                                                   candidate_obstacle, valid_obstacle))

    def _sample_endpoints(self):
        """按内点对、基地出发或返回基地采样单航段，保留现有拒绝采样净空。"""
        if self.endpoint_sampling is None:
            return
        settings = self.endpoint_sampling
        kind = int(self._layout_rng.choice(3, p=settings["probabilities"]))
        base = np.asarray(settings["base"], dtype=float)
        margin = self.robot.r + self.visit_radius + self.waypoint_boundary_clearance

        def candidate():
            start = base.copy() if kind == 1 else self._sample_position(margin)
            goal = base.copy() if kind == 2 else self._sample_position(margin)
            return start, goal

        def valid(pair):
            start, goal = pair
            return (np.linalg.norm(goal - start) >= max(self.clearance, 2 * self.visit_radius)
                    and all(self._inside(p, self.robot.r) for p in pair)
                    and all(np.linalg.norm(p - self._center(o)) >
                            o.radius + self.robot.r + self.clearance
                            for p in pair for o in self._fixed_obstacles or ())
                    and all(np.linalg.norm(p - self._center(v)) > v.core_radius + self.clearance
                            for p in pair for v in self._fixed_vortices or ()))

        self.start, self.goal = self._sample("endpoints", 0, 1, candidate, valid)

    def get_scene(self):
        """返回可作为构造参数复用的场景快照，各容器均为独立副本。

        快照包含地图、位置、任务模式和海流配置，不包含回合进度、奖励及感知参数。
        可通过 USVEnv(**env.get_scene()) 将当前随机布局转为固定布局。
        """
        self._require_reset()
        scene = {"map_size": self.map_size.tolist(), "start": self.start.tolist(),
                 "goal": self.goal.tolist(), "closed_loop": self.closed_loop,
                 "target_selection": self.target_selection,
                 "initial_heading": self._initial_heading_actual,
                 "endpoint_sampling": None, "random_initial_heading": False,
                 "background_current": self.background_current.tolist(),
                 "waypoints": self.waypoints.tolist(),
                 "obstacles": [asdict(o) for o in self.obstacles],
                 "vortices": [asdict(v) for v in self.vortices]}
        if self._domain_runtime is not None:
            scene["domain_evolution"] = self._domain_runtime.export_spec()
        return scene

    def _current_domain_state(self, t=None):
        """返回当前（或指定）时刻的外生潜在域状态；静态场景返回 None。"""
        if self._domain_runtime is None:
            return None
        eval_t = self._frozen_domain_time if self._frozen_domain_time is not None else (
            self.elapsed_time if t is None else float(t)
        )
        return self._domain_runtime.evaluate(eval_t, self.background_current, self.vortices)

    def reset(self, *, seed=None, options=None):
        """开始新回合，返回初始观测和信息；显式种子重现布局及感知噪声。"""
        super().reset(seed=seed)
        if options:
            raise ValueError("Set scene parameters at construction; reset options are not supported")
        # 每回合只从持续维护的主生成器抽取这两个种子，再派生布局与感知生成器。
        # 因此步进、观测和绘图次数都不会影响下一回合的布局序列。
        layout_seed, sensor_seed = self.np_random.integers(0, 2**63, size=2)
        self._layout_rng = np.random.default_rng(int(layout_seed))
        self._sensor_rng = np.random.default_rng(int(sensor_seed))
        self._ready = False
        self._frozen_domain_time = None
        self.step_count = 0
        self.path_length = self.elapsed_time = self.energy_proxy = self.path_smoothness = 0.0
        self._sample_endpoints()
        self._generate_scene()
        # 仅在启用非平稳演化时创建外生演化运行时，保证静态场景随机数流逐比特不变。
        if self.domain_evolution_config is not None:
            evo_rng = np.random.default_rng(int(self._layout_rng.integers(0, 2**63)))
            self._domain_runtime = DomainEvolutionRuntime(
                self.domain_evolution_config, len(self.vortices), self.map_size, rng=evo_rng
            )
        else:
            self._domain_runtime = None
        # 普通任务初始艏向指向终点；闭环起终点重合时保持默认艏向 0 rad。
        theta = 0.0 if self.closed_loop else np.arctan2(*(self.goal - self.start)[::-1])
        if self.initial_heading is not None:
            theta = self.initial_heading
        elif self.random_initial_heading:
            theta = float(self._layout_rng.uniform(0., 2 * np.pi))
        init_current = self.get_current_velocity(*self.start)
        self.robot.reset(self.start, theta, init_current)
        self._initial_heading_actual = float(self.robot.theta)
        self.visited = np.zeros(self.num_waypoints, dtype=np.int8)
        self.visit_order = []
        self.trajectory = [np.array([self.robot.x, self.robot.y, self.robot.theta])]
        self.velocity_r_trajectory = [self.robot.velocity_r[:2].copy()]
        # 严格因果的艇载历史当地流速记忆（仅记录已驶过位置在 obs 中可测的当地流速，不暴露远处流场）
        self.flow_history = [np.array([self.robot.x, self.robot.y, init_current[0], init_current[1]], dtype=np.float32)]
        self.flow_history_times = [0.0]
        self._last_path_direction = None
        self._terminated = self._truncated = False
        self._reason = None
        # 碰撞保留回合累计标志；当步标志独立重置，以记录瞬时接触和脱离后的状态。
        self.collision = self.step_collision = self.out_of_bounds = False
        self.collision_steps = 0
        self._collision_substeps = 0
        self.step_midleg_replan = False
        self.midleg_replan_count = 0
        self._next_control_substep = None
        self._ready = True
        if self.target_selector is not None and hasattr(self.target_selector, "reset"):
            self.target_selector.reset()
        # 首次决策必须在动力学、访问进度和全部计数清零后执行。
        self._target_index = self._choose_target_index()
        observation = self._get_observation()
        info = self._get_info()
        info["scene"] = self.get_scene()
        if self.render_mode == "human":
            self.render()
        return observation, info

    def get_current_velocity(self, x, y, t=None):
        """计算世界系总海流，返回形状 (...,2)，支持单点或可广播的网格数组。"""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        dom = self._current_domain_state(t=t)
        if dom is None:
            velocity = np.broadcast_to(self.background_current, x.shape + (2,)).copy()
            for vortex in self.vortices:
                dx, dy = x - vortex.x, y - vortex.y
                # 核内切向流速为 edge_speed*r/core_radius，核外为 edge_speed*core_radius/r。
                # 使用向量形式避免涡心除零；涡心处本涡流贡献为零，其他流场仍会叠加。
                factor = vortex.edge_speed * vortex.core_radius / np.maximum(
                    dx * dx + dy * dy, vortex.core_radius**2)
                factor = -factor if vortex.clockwise else factor
                velocity[..., 0] -= factor * dy
                velocity[..., 1] += factor * dx
            return velocity
        velocity = np.broadcast_to(dom["background_current"], x.shape + (2,)).copy()
        for vx, vy, core_r, edge_sp, clockwise in dom["vortices"]:
            dx, dy = x - vx, y - vy
            factor = edge_sp * core_r / np.maximum(dx * dx + dy * dy, core_r**2)
            factor = -factor if clockwise else factor
            velocity[..., 0] -= factor * dy
            velocity[..., 1] += factor * dx
        return velocity

    def _require_reset(self):
        """在场景尚未成功初始化时阻止步进、获取快照或绘图。"""
        if not self._ready:
            raise gym.error.ResetNeeded("Call reset() before using the environment")

    def _nearest_target_index(self):
        """返回最近未访问点的原始索引；距离相同取原索引较小者，-1 表示终点。"""
        remaining = np.flatnonzero(self.visited == 0)
        if not len(remaining):
            return -1
        distances = np.linalg.norm(self.waypoints[remaining] - self.robot.position, axis=1)
        return int(remaining[np.argmin(distances)])

    def decision_context(self):
        """只提供已知地图及当前位置海流，不产生带噪观测或暴露远处流场。"""
        self._require_reset()
        robot = self.robot
        current = self.get_current_velocity(*robot.position)
        # 子步回调时 robot.velocity 尚可能滞后；组合新相对水速而不改真实动力学。
        velocity = robot.velocity_r.copy()
        velocity[:2] += current
        return {"position": robot.position.copy(), "velocity": velocity,
                "velocity_r": robot.velocity_r.copy(), "heading": float(robot.theta),
                "left_thrust": float(robot.left_thrust), "right_thrust": float(robot.right_thrust),
                "last_path_direction": self._last_path_direction, "current": current.copy(),
                "map_size": self.map_size.copy(), "boat_radius": robot.r,
                "boat_width": robot.width, "dt": robot.dt, "visit_radius": self.visit_radius,
                "flow_history": np.asarray(self.flow_history, dtype=np.float32),
                "flow_history_times": np.asarray(self.flow_history_times, dtype=np.float32),
                "elapsed_time": float(self.elapsed_time),
                "target_index": int(self._target_index) if hasattr(self, "_target_index") else -1,
                "waypoints": self.waypoints.copy(), "visited": self.visited.copy(),
                "goal": self.goal.copy(), "obstacles": [asdict(o) for o in self.obstacles],
                "metrics": {name: float(getattr(self, name)) for name in
                            ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")},
                "step_count": self.step_count, "max_steps": self.max_steps,
                "collision_steps": int(self.collision_steps),
                "collision_substeps": int(getattr(self, "_collision_substeps", 0)),
                "step_collision": bool(self.step_collision),
                "success": self._reason == "success", "termination_reason": self._reason}

    @property
    def decision_trace(self):
        """回合决策记录只在日志落盘时读取，不加入每步观测。"""
        return getattr(self.target_selector, "trace", [])

    @property
    def decision_summary(self):
        """默认最近邻不新增统计字段，保留旧日志结构。"""
        if self.target_selector is None or not hasattr(self.target_selector, "summary"):
            return None
        return self.target_selector.summary()

    def _choose_target_index(self):
        """将目标选择与切换时机分离，未配置回调时完全沿用最近邻。"""
        if self.target_selector is None:
            return self._nearest_target_index()
        selected = self.target_selector(self.decision_context())
        remaining = np.flatnonzero(self.visited == 0)
        if not len(remaining):
            return -1
        if (isinstance(selected, bool) or not isinstance(selected, Integral)
                or int(selected) not in remaining):
            raise ValueError("target_selector must select an unvisited waypoint index")
        return int(selected)

    def _update_target(self):
        """按模式重选目标；锁定模式仅在当前途径点已访问后切换。"""
        if (self.target_selection == "nearest_each_step"
                or self._target_index >= 0 and self.visited[self._target_index]):
            self._target_index = self._choose_target_index()

    def _target_position(self):
        """读取活动目标世界坐标；调用方需要冻结奖励参考时应自行复制。"""
        return self.goal if self._target_index < 0 else self.waypoints[self._target_index]

    def fork_for_rollout(self, target_selector, *, freeze_domain_at_current_time=False):
        """从选点回调处创建候选仿真，保留剩余预算和感知随机状态。

        freeze_domain_at_current_time=True 时将非平稳域冻结在当前时刻，
        用于开环规划器在决策时刻做因果公平仿真重排，避免泄露未来演化信息。
        """
        self._require_reset()
        fork = copy.copy(self)
        # 场景几何在 step 中只读，回合可变状态及感知随机数单独复制。
        fork.robot = copy.deepcopy(self.robot)
        fork.visited = self.visited.copy()
        fork.visit_order = self.visit_order.copy()
        fork.trajectory = [self.trajectory[-1].copy()]
        fork.velocity_r_trajectory = [self.velocity_r_trajectory[-1].copy()]
        fork.flow_history = [row.copy() for row in self.flow_history]
        fork.flow_history_times = list(self.flow_history_times)
        fork._sensor_rng = copy.deepcopy(self._sensor_rng)
        if freeze_domain_at_current_time and self._domain_runtime is not None:
            fork._frozen_domain_time = float(self.elapsed_time)
        fork.allow_midleg_replan = False
        fork.render_mode = fork._figure = None
        fork.target_selector = target_selector
        fork._target_index = fork._choose_target_index()
        # 候选只对决策点之后的碰撞负责，同一控制步此前的接触已发生。
        fork.collision = fork.step_collision = fork.out_of_bounds = False
        fork.collision_steps = 0
        fork._collision_substeps = 0
        if self._next_control_substep is None:
            return fork, fork._get_observation(), fork._get_info()
        # 当前推力已在首子步更新，剩余物理子步继续保持该推力。
        obs, _, _, _, info = fork._advance_control_step(None, self._next_control_substep)
        return fork, obs, info

    def _get_observation(self):
        """组装艇体系观测，仅障碍物感知含噪声，不影响真实任务状态。"""
        robot = self.robot
        rotation = robot.rotation()
        position = robot.position
        ground_body = robot.velocity[:2] @ rotation
        dom = self._current_domain_state()
        noise_scale = 1.0 if dom is None else float(dom["sensor_noise_scale"])
        spike_prob = 0.0 if dom is None else float(dom["sensor_spike_prob"])
        spike_std = 0.0 if dom is None else float(dom["sensor_spike_std"])
        objects = []
        if self.max_objects:
            for obstacle in self.obstacles:
                observed_position = self._center(obstacle)
                observed_velocity = np.zeros(2)  # 静态障碍对地速度为零，测量值仍可含噪声。
                radius = obstacle.radius
                if self.perception_noise:
                    observed_position += self._sensor_rng.normal(0.0, 0.05 * noise_scale, size=2)
                    observed_velocity += self._sensor_rng.normal(0.0, 0.05 * noise_scale, size=2)
                    radius = 0.8 * radius + 0.2 * radius * self._sensor_rng.vonmises(0.0, 1.0) / np.pi
                    if spike_prob > 0.0 and float(self._sensor_rng.random()) < spike_prob:
                        observed_position += self._sensor_rng.normal(0.0, spike_std, size=2)
                relative = (observed_position - position) @ rotation
                if np.linalg.norm(relative) <= self.sensor_range + radius:
                    objects.append([*relative, *(observed_velocity @ rotation), radius])
        # 按障碍表面与船体包围圆之间的距离排序，保留最近的 K 个可见物体。
        objects.sort(key=lambda item: np.hypot(item[0], item[1]) - item[4] - robot.r)
        obstacle_rows = np.zeros((self.max_objects, 5), dtype=np.float32)
        mask = np.zeros(self.max_objects, dtype=np.int8)
        count = min(len(objects), self.max_objects)
        if count:
            obstacle_rows[:count] = objects[:count]
            mask[:count] = 1
        return {
            "ego": np.array([robot.x, robot.y, np.sin(robot.theta), np.cos(robot.theta),
                             *ground_body, robot.velocity[2], robot.left_thrust, robot.right_thrust],
                            dtype=np.float32),
            "target": ((self._target_position() - position) @ rotation).astype(np.float32),
            "goal": ((self.goal - position) @ rotation).astype(np.float32),
            "waypoints": ((self.waypoints - position) @ rotation).astype(np.float32),
            "visited": self.visited.copy(),
            "current": (self.get_current_velocity(*position) @ rotation).astype(np.float32),
            "obstacles": obstacle_rows, "obstacle_mask": mask,
        }

    def _get_info(self, newly_visited=()):
        """返回访问记录、终止原因和碰撞指标；累计标志在脱离障碍后仍保留。"""
        dom = self._current_domain_state()
        return {"success": self._reason == "success", "collision": self.collision,
                "step_collision": self.step_collision, "collision_steps": self.collision_steps,
                "closed_loop": self.closed_loop,
                "target_index": self._target_index,
                "out_of_bounds": self.out_of_bounds, "termination_reason": self._reason,
                "visited": self.visited.copy(), "visit_order": list(self.visit_order),
                "new_waypoints": list(newly_visited), "num_visited": int(self.visited.sum()),
                "step_count": self.step_count, "path_length": float(self.path_length),
                "elapsed_time": float(self.elapsed_time), "energy_proxy": float(self.energy_proxy),
                "path_smoothness": float(self.path_smoothness),
                "domain_severity": 0.0 if dom is None else float(dom["severity"]),
                "midleg_replan": bool(getattr(self, "step_midleg_replan", False)),
                "midleg_replan_count": int(getattr(self, "midleg_replan_count", 0))}

    def step(self, action):
        """执行一个控制动作，返回观测、奖励、任务终止、时间截断和诊断信息。"""
        self._require_reset()
        if self._terminated or self._truncated:
            raise gym.error.ResetNeeded("Episode has ended; call reset() before another step")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.all(np.isfinite(action)):
            raise ValueError("action must contain two finite thrust-rate commands")
        action = np.clip(action, -1.0, 1.0)
        self._update_target()
        return self._advance_control_step(action)

    def _advance_control_step(self, action, first_substep=0):
        """执行动作持有期间的物理子步并更新回合指标。"""
        # 两种模式均冻结步初奖励参考；子步中切换目标不改变本步进展的计算基准。
        target = self._target_position().copy()
        distance_before = np.linalg.norm(target - self.robot.position)
        newly_visited = []
        self.step_collision = self.out_of_bounds = False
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
                    thruster_efficiency=dom["thruster_efficiency"],
                    damping_scale=dom["damping_scale"],
                )
            position = self.robot.position
            # 先约束实际位置，再统计航程、轨迹和到达；不反弹，也不清零速度或推力。
            constrained = np.clip(position, self.robot.r, self.map_size - self.robot.r)
            if np.any(position != constrained):
                self.out_of_bounds = True
                self.robot.x, self.robot.y = map(float, constrained)
                position = constrained
            displacement = position - previous
            distance = np.linalg.norm(displacement)
            # 指标按实际执行的物理子步累计，提前终止时不会计入剩余子步。
            self.path_length += distance
            self.elapsed_time += self.robot.dt
            self.energy_proxy += (abs(self.robot.left_thrust) + abs(self.robot.right_thrust)) * self.robot.dt
            # 使用相邻位移方向计算航迹转角，静止或极小位移时跳过方向判定。
            if distance > 1e-9:
                direction = np.arctan2(displacement[1], displacement[0])
                if self._last_path_direction is not None:
                    turn = (direction - self._last_path_direction + np.pi) % (2 * np.pi) - np.pi
                    self.path_smoothness += turn**2
                self._last_path_direction = direction
            self.trajectory.append(np.array([*position, self.robot.theta]))
            self.velocity_r_trajectory.append(self.robot.velocity_r[:2].copy())

            # 按真实船体几何检测每个子步，接触只计入惩罚，不打断后续积分和访问。
            if any(np.linalg.norm(position - self._center(o)) <= self.robot.r + o.radius
                   for o in self.obstacles):
                self.step_collision = True
                self._collision_substeps += 1
            # 途径点自由访问，首次进入到达半径时标记，重复经过不会再次奖励。
            reached = np.flatnonzero((self.visited == 0) &
                                     (np.linalg.norm(self.waypoints - position, axis=1) <= self.visit_radius))
            for index in reached:
                self.visited[index] = 1
                self.visit_order.append(int(index))
                newly_visited.append(int(index))
            # 先标记全部到达点，再从该子步位置选择下一目标；本步推进器动作保持不变。
            if self.target_selection == "nearest_on_reach":
                self._next_control_substep = substep + 1
                self._update_target()
            # 访问全部途径点后才可在终点成功，闭环任务也必须满足此条件再返回基地。
            # 零途径点沿用该判定：首次 step 在终点范围内即可成功，无须先离开基地。
            if np.all(self.visited) and np.linalg.norm(self.goal - position) <= self.visit_radius:
                self._reason, self._terminated = "success", True
                break

        # 同步最终位置处的对地速度，修正原观测滞后一个子步的问题。
        # 此处不修改积分次序，也不改变后续动力学轨迹。
        final_current = self.get_current_velocity(*self.robot.position)
        self.robot.update_velocity(final_current)
        # 按 5m 航距下采样追加本步实测当地流速（严格因果，供决策层时空流场记忆使用）
        last_xy = self.flow_history[-1][:2]
        if float(np.hypot(self.robot.x - last_xy[0], self.robot.y - last_xy[1])) >= 5.0:
            self.flow_history.append(
                np.array([self.robot.x, self.robot.y, final_current[0], final_current[1]], dtype=np.float32)
            )
            self.flow_history_times.append(float(self.elapsed_time))
            if len(self.flow_history) > 256:
                self.flow_history = self.flow_history[-256:]
                self.flow_history_times = self.flow_history_times[-256:]
        # 返回的新观测与下一动作目标同步，包括超时前最后一步发生的目标切换。
        self._next_control_substep = self.robot.N
        self._update_target()
        # 可选的漂移触发中途重规划开关（默认关闭；仅在未到达新点且未结束时检查）
        if (self.allow_midleg_replan and not self._terminated and not newly_visited
                and self.target_selector is not None
                and hasattr(self.target_selector, "should_replan")
                and int(np.sum(self.visited == 0)) >= 2):
            if bool(self.target_selector.should_replan(self.decision_context())):
                self._target_index = self._choose_target_index()
                self.step_midleg_replan = True
                self.midleg_replan_count += 1
        self._next_control_substep = None
        self.step_count += 1
        self.collision = self.collision or self.step_collision
        self.collision_steps += int(self.step_collision)
        # 只有尚未成功的回合才会超时截断，时间上限不覆盖成功结果。
        if not self._terminated and self.step_count >= self.max_steps:
            self._reason, self._truncated = "time_limit", True
        # 各类奖惩独立相加；持续接触跨控制步重复罚，同一步多个接触子步只罚一次。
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

    def _draw_scene(self, figure, axes):
        """直接使用当前场景配置绘图；颜色表示流速，箭头表示流向。"""
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle, Polygon

        x, y = np.meshgrid(np.linspace(0, self.width, 201), np.linspace(0, self.height, 201))
        velocity = self.get_current_velocity(x, y)
        speed = np.linalg.norm(velocity, axis=-1)
        field = axes.pcolormesh(x, y, speed, shading="auto", cmap="coolwarm", vmin=0,
                                vmax=max(float(speed.max()), 1e-9), rasterized=True)
        figure.colorbar(field, ax=axes, fraction=0.045, pad=0.03, label="Current speed (m/s)")
        sampling = (slice(None, None, 8), slice(None, None, 8))
        # 对非零流速归一化箭头方向并统一长度，流速大小由背景色图表达。
        sampled_velocity = velocity[sampling]
        directions = np.divide(sampled_velocity, speed[sampling][..., None],
                               out=np.zeros_like(sampled_velocity),
                               where=speed[sampling][..., None] > 1e-12)
        axes.quiver(x[sampling], y[sampling], directions[..., 0], directions[..., 1],
                    color="#182c39", alpha=0.8, width=0.002, angles="xy", scale_units="xy",
                    scale=1 / (0.018 * max(self.map_size)))
        for vortex in self.vortices:
            axes.add_patch(Circle((vortex.x, vortex.y),
                vortex.region_radius if vortex.region_radius is not None else 3 * vortex.core_radius,
                fill=False, edgecolor="#26333c", linestyle=(0, (5, 4)), linewidth=1.2))
        for obstacle in self.obstacles:
            axes.add_patch(Circle((obstacle.x, obstacle.y), obstacle.radius,
                                  facecolor="#ea0b0b", edgecolor="white", linewidth=0.5, zorder=4))
        axes.scatter(*self.start, marker="*", c="#40e900", edgecolors="black", s=220, zorder=7)
        if self.closed_loop:
            # 重合起终点只绘制一个基地标记，避免圆点和文字相互覆盖。
            axes.annotate("Start / Goal", self.start, xytext=(7, 7),
                          textcoords="offset points", fontsize=10)
        else:
            axes.scatter(*self.goal, c="#40e900", edgecolors="black", s=145, zorder=7)
            axes.annotate("Start", self.start, xytext=(7, 7), textcoords="offset points", fontsize=10)
            axes.annotate("Goal", self.goal, xytext=(-8, -17), textcoords="offset points", ha="right", fontsize=10)
        for index, point in enumerate(self.waypoints):
            axes.scatter(*point, c="#69c879" if self.visited[index] else "#ffd000",
                         edgecolors="black", s=95, zorder=7)
            axes.annotate(f"W{index + 1}", point, xytext=(5, 7), textcoords="offset points",
                          fontsize=10, zorder=8)
        trajectory = np.asarray(self.trajectory)
        axes.plot(trajectory[:, 0], trajectory[:, 1], color="#e32424", linewidth=2, zorder=6)
        # 船体和艏向标记使用与动力学一致的数值坐标变换。
        hull = np.array([[self.robot.length / 2, 0], [-self.robot.length / 2, self.robot.width / 2],
                         [-self.robot.length / 2, -self.robot.width / 2]])
        hull = hull @ self.robot.rotation().T + self.robot.position
        axes.add_patch(Polygon(hull, closed=True, facecolor="#123b6e", edgecolor="white", zorder=9))
        task_title = "Closed-loop USV patrol" if self.closed_loop else "Single-USV patrol"
        axes.set(xlim=(0, self.width), ylim=(0, self.height), xlabel="X (m)", ylabel="Y (m)",
                 title=f"{task_title} | visited {int(self.visited.sum())}/{self.num_waypoints}")
        axes.set_aspect("equal")
        handles = [Line2D([], [], marker="o", color="none", markerfacecolor="#ea0b0b", label="Obstacle"),
                   Line2D([], [], marker="o", color="none", markerfacecolor="#ffd000", label="Waypoint"),
                   Line2D([], [], color="#26333c", linestyle="--", label="Strong-current region"),
                   Line2D([], [], color="#e32424", label="Actual trajectory")]
        # 图例置于地图外侧，避免遮挡真实场景中的对象。
        axes.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09),
                    ncol=2, fontsize=8, framealpha=0.9)

    def plot_scene(self, ax=None):
        """返回当前场景的 Figure、Axes，便于保存或组合绘图，不消耗感知随机数。"""
        self._require_reset()
        import matplotlib.pyplot as plt
        if ax is None:
            figure, ax = plt.subplots(figsize=(10, 8), layout="constrained")
        else:
            figure = ax.figure
        self._draw_scene(figure, ax)
        return figure, ax

    def render(self):
        """按渲染模式返回 RGB 图像或刷新窗口；未设置模式时返回 None。"""
        self._require_reset()
        if self.render_mode == "rgb_array":
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            figure = Figure(figsize=(10, 8), dpi=100, layout="constrained")
            canvas = FigureCanvasAgg(figure)
            self._draw_scene(figure, figure.add_subplot(111))
            canvas.draw()
            return np.asarray(canvas.buffer_rgba())[..., :3].copy()
        if self.render_mode == "human":
            import matplotlib.pyplot as plt
            if self._figure is None or not plt.fignum_exists(self._figure.number):
                self._figure = plt.figure(figsize=(10, 8), layout="constrained")
            self._figure.clear()
            self._draw_scene(self._figure, self._figure.add_subplot(111))
            plt.show(block=False)
            plt.pause(0.001)
        return None

    def close(self):
        """关闭环境持有的交互式绘图窗口。"""
        if self._figure is not None:
            import matplotlib.pyplot as plt
            plt.close(self._figure)
            self._figure = None


def sketch_scene(closed_loop=False):
    """返回依据用户草图整理、缩放为米制坐标的可选固定场景预设。

    W1—W4 仅为编号，不规定访问顺序。可见障碍物中心采用读图近似值，
    图例遮挡部分不额外补设障碍。区域外沿与涡核半径分别配置，涡核尺寸和
    强度为本环境选择的参数，并非根据草图颜色反演得到的物理标定值。
    closed_loop=True 时保留原布局，将终点改为起点，形成返航闭环任务。
    """
    # 下列障碍中心采用草图的 0—40 坐标，返回时乘 5 映射到 200 米地图。
    centers = [
        (4.4, 37.3), (2.9, 34.6), (18.5, 34.8), (22.0, 36.5), (27.8, 33.9),
        (3.6, 27.1), (18.2, 29.8), (13.4, 25.3), (35.2, 27.7), (33.0, 25.0),
        (8.4, 21.9), (10.8, 22.5), (16.2, 22.1), (6.6, 19.5), (12.7, 17.7),
        (22.4, 18.5), (34.1, 19.3), (3.9, 15.9), (20.1, 15.3), (24.7, 14.7),
        (33.1, 15.4), (2.5, 10.2), (15.3, 8.5), (20.8, 10.2), (7.4, 3.8),
        (10.1, 5.0), (18.5, 4.8),
    ]
    return {
        "map_size": (200.0, 200.0), "start": (5.0, 5.0),
        "goal": (5.0, 5.0) if closed_loop else (195.0, 195.0),
        "closed_loop": bool(closed_loop),
        "waypoints": [(39.5, 38.5), (88.0, 87.5), (132.5, 138.5), (176.5, 171.5)],
        "obstacles": [(5 * x, 5 * y, 4.0) for x, y in centers],
        "vortices": [Vortex(46.0, 163.5, 7.5, 1.5, True, 20.0),
                     Vortex(45.0, 59.0, 6.5, 1.5, False, 17.0),
                     Vortex(132.0, 114.5, 7.5, 1.5, True, 19.0),
                     Vortex(142.0, 58.5, 5.0, 1.5, False, 12.5)],
    }
