"""用项目外生海洋运行时同步 VRX 水动力、漂移障碍和记录。"""

import numpy as np

from Env.domain_evolution import make_dynamic_ocean_spec, resolve_evolution_config
from .sea import SETTLE_STEPS


FLOW_TOPIC = "/wamv/hydrodynamics/current_enu"
STATION_RADIUS = 1.2


def add_stations(env):
    """普通障碍已通过标准校验。仅允许站体与其自身的通信圆心重合。"""
    stations = [env._obstacle((*point, STATION_RADIUS)) for point in [*env._fixed_waypoints, env.goal]]
    if env.visit_radius <= STATION_RADIUS + env.robot.r:
        raise ValueError("通信半径须大于站体半径与艇体外接圆半径之和")
    bodies = list(env._fixed_obstacles)
    for station in stations:
        center = env._center(station)
        if np.linalg.norm(center - env.start) <= station.radius + env.robot.r:
            raise ValueError("出生点与站体重叠，请指定独立的返航基站圆心")
        if any(np.linalg.norm(center - env._center(o)) <= station.radius + o.radius for o in bodies):
            raise ValueError("站体与其他站点或障碍重叠")
        bodies.append(station)
    env.station_ids = list(range(len(env._fixed_obstacles), len(bodies)))
    env._fixed_obstacles = tuple(bodies)
    env.num_obstacles = len(bodies)


def evolution(spec, n, n_stations, n_vortices):
    """漂移比例只针对场景原有障碍。追加的锚泊站始终静止。"""
    if spec is None:
        return None, []
    if not isinstance(spec, dict):
        raise ValueError("domain_evolution 必须为字典")
    cfg = resolve_evolution_config({**make_dynamic_ocean_spec(), **spec})
    if cfg is None:
        return None, []
    if any(cfg[k] for k in ("left_thruster_drop", "right_thruster_drop", "damping_gain",
                            "sensor_noise_gain", "sensor_spike_prob_gain")):
        raise ValueError("VRX 只接入海洋扰动，暂不支持执行器故障、阻尼调制和传感器噪声")
    for key, shape in (("vortex_drifts", (n_vortices, 2)), ("vortex_phases", (n_vortices,)),
                       ("obstacle_drift_alphas", (n,))):
        if cfg.get(key) is not None:
            values = np.asarray(cfg[key], dtype=float)
            if (values.shape != shape and not (shape[0] == 0 and values.size == 0)) or not np.isfinite(values).all():
                raise ValueError(f"{key} 须与场景个数匹配且数值有限")
    mask = cfg.get("obstacle_movable")
    if mask is None:
        count = round(n * cfg["moving_obstacle_fraction"])
        mask = [False] * (n - count) + [True] * count
    if len(mask) != n or not all(isinstance(m, bool) for m in mask):
        raise ValueError("obstacle_movable 为原始障碍的布尔列表，不能包含锚泊站")
    cfg["obstacle_movable"] = [*mask, *([False] * n_stations)]
    if cfg.get("obstacle_drift_alphas") is not None:
        cfg["obstacle_drift_alphas"] = [*cfg["obstacle_drift_alphas"], *([0.] * n_stations)]
    return cfg, [i for i, moving in enumerate(mask) if moving]


class Ocean:
    """在每个采样窗开始时发送当地流速和窗末障碍坐标，窗末回读 Gazebo 真值。"""

    def __init__(self, env):
        self.env = env
        self.ids = env.drifter_ids
        self.current = []
        self.background = []
        self.vortices = []
        self.positions = []
        self.velocities = []
        self.gazebo_positions = []

    def command(self, step):
        if step < SETTLE_STEPS:
            return (0., 0., *(v for i in self.ids for v in self.env._center(self.env.obstacles[i])))
        if not self.ids:
            return self.current[-1]
        t = (step + 1 - SETTLE_STEPS) * self.env.robot.dt
        pos, _, _ = self.env._domain_runtime.evaluate_obstacles_arrays(t)
        return (*self.current[-1], *pos[self.ids].ravel())

    def record(self, step, sample, measured):
        if step < SETTLE_STEPS:
            return
        t = (step - SETTLE_STEPS) * self.env.robot.dt
        dom = self.env._current_domain_state(t)
        self.background.append(self.env.background_current if dom is None else dom["background_current"])
        self.vortices.append(dom["vortices"] if dom else [
            (v.x, v.y, v.core_radius, v.edge_speed, v.clockwise) for v in self.env.vortices])
        self.current.append(self.env.get_current_velocity(sample.x, sample.y, t))
        if self.ids:
            pos, vel, _ = self.env._domain_runtime.evaluate_obstacles_arrays(t)
            self.positions.append(pos[self.ids])
            self.velocities.append(vel[self.ids])
            self.gazebo_positions.append(np.asarray(measured).reshape(-1, 2))
            # 允许接触冲量在当前 10 ms 物理步内引起微小偏移，下一步重新对齐。
            if np.max(np.linalg.norm(self.gazebo_positions[-1] - self.positions[-1], axis=1)) > 0.02:
                raise RuntimeError(f"Gazebo 漂移障碍与外生轨迹相差超过 2 cm，t={t:.3f} s")

    def arrays(self):
        n = len(self.current)
        return dict(current_enu_mps=np.asarray(self.current), background_enu_mps=np.asarray(self.background),
                    vortices=np.asarray(self.vortices).reshape(n, self.env.num_vortices, 5),
                    drifter_ids=np.asarray(self.ids, dtype=int),
                    drifter_xy_m=np.asarray(self.positions).reshape(n, len(self.ids), 2),
                    drifter_vxy_mps=np.asarray(self.velocities).reshape(n, len(self.ids), 2),
                    gazebo_drifter_xy_m=np.asarray(self.gazebo_positions).reshape(n, len(self.ids), 2))
