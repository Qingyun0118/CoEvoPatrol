"""将环境观测按固定顺序和物理尺度编码，供各算法与独立评估共用。"""

from numbers import Integral

import numpy as np


class ObservationEncoder:
    """固定 N/K 的无状态编码器；尺度元数据可随检查点保存并独立恢复。"""

    ORDER = ("ego", "target", "goal", "waypoints", "visited", "current",
             "obstacles", "obstacle_mask")
    SCALES = {"velocity": 5.0, "yaw_rate": 1.0, "thrust": 1000.0}
    VERSION = 1

    def __init__(self, env):
        self._configure(env.num_waypoints, env.max_objects, env.map_size, env.sensor_range)

    def _configure(self, num_waypoints, max_objects, map_size, sensor_range):
        for name, count in (("N", num_waypoints), ("K", max_objects)):
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        self.num_waypoints, self.max_objects = int(num_waypoints), int(max_objects)
        self.map_size = np.asarray(map_size, dtype=np.float64).copy()
        if (self.map_size.shape != (2,) or not np.all(np.isfinite(self.map_size))
                or np.any(self.map_size <= 0)):
            raise ValueError("map_size must contain two positive finite dimensions")
        self.sensor_range = float(sensor_range)
        if not np.isfinite(self.sensor_range) or self.sensor_range <= 0:
            raise ValueError("sensor_range must be positive and finite")
        self._diagonal = float(np.linalg.norm(self.map_size))
        self.state_dim = 15 + 3 * self.num_waypoints + 6 * self.max_objects
        self._shapes = {
            "ego": (9,), "target": (2,), "goal": (2,),
            "waypoints": (self.num_waypoints, 2), "visited": (self.num_waypoints,),
            "current": (2,), "obstacles": (self.max_objects, 5),
            "obstacle_mask": (self.max_objects,),
        }

    def __call__(self, observation):
        """返回独立 float32 向量；检查形状，保留掩码、零填充和超出单位区间的值。"""
        blocks = {}
        for name in self.ORDER:
            if name not in observation:
                raise ValueError(f"Missing observation field: {name}")
            value = np.asarray(observation[name], dtype=np.float32)
            if value.shape != self._shapes[name]:
                raise ValueError(f"Observation {name} has shape {value.shape}; "
                                 f"expected {self._shapes[name]} (N={self.num_waypoints}, "
                                 f"K={self.max_objects})")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"Observation {name} contains non-finite values")
            blocks[name] = value.copy()

        ego = blocks["ego"]
        ego[:2] /= self.map_size
        ego[4:6] /= self.SCALES["velocity"]
        ego[6] /= self.SCALES["yaw_rate"]
        ego[7:9] /= self.SCALES["thrust"]
        for name in ("target", "goal", "waypoints"):
            blocks[name] /= self._diagonal
        blocks["current"] /= self.SCALES["velocity"]
        obstacles = blocks["obstacles"]
        obstacles[:, :2] /= self.sensor_range
        obstacles[:, 2:4] /= self.SCALES["velocity"]
        obstacles[:, 4] /= self.sensor_range
        return np.concatenate([blocks[name].reshape(-1) for name in self.ORDER])

    def to_dict(self):
        """返回 JSON 可序列化的布局、尺度与维度元数据。"""
        return {"version": self.VERSION, "N": self.num_waypoints, "K": self.max_objects,
                "map_size": self.map_size.tolist(), "sensor_range": self.sensor_range,
                "state_dim": self.state_dim, "order": list(self.ORDER),
                "scales": dict(self.SCALES)}

    def validate_env(self, env):
        """核对观测物理尺度；旧编码仍要求途径点数量完全一致。"""
        _validate_physical_layout(self, env)
        if env.num_waypoints != self.num_waypoints:
            raise ValueError("Legacy observation encoding requires the original num_waypoints")

    @classmethod
    def from_dict(cls, metadata):
        """从检查点恢复编码器；拒绝不同的字段顺序、尺度或矛盾的维度。"""
        if "profile" in metadata:
            return encoder_from_metadata(metadata)
        if (metadata.get("version") != cls.VERSION
                or metadata.get("order") != list(cls.ORDER)
                or metadata.get("scales") != cls.SCALES):
            raise ValueError("Unsupported observation encoding metadata")
        encoder = cls.__new__(cls)
        encoder._configure(metadata["N"], metadata["K"], metadata["map_size"], metadata["sensor_range"])
        if metadata.get("state_dim") != encoder.state_dim:
            raise ValueError("Observation metadata state_dim does not match N/K")
        return encoder


def _validate_physical_layout(encoder, env):
    """相同维度不能替代障碍槽位、地图与感知尺度的一致性检查。"""
    if (env.max_objects != encoder.max_objects
            or not np.array_equal(np.asarray(env.map_size), encoder.map_size)
            or float(env.sensor_range) != encoder.sensor_range):
        raise ValueError("Environment K/map_size/sensor_range does not match observation metadata")


class _ExperimentEncoder(ObservationEncoder):
    """单航段局部目标视图或固定容量路线视图，二者均有明确的版本标识。"""

    VERSION = 2

    def __init__(self, env, profile, waypoint_capacity=3):
        self._configure_profile(profile, waypoint_capacity, env.max_objects,
                                env.map_size, env.sensor_range)
        self.validate_env(env)

    def _configure_profile(self, profile, waypoint_capacity, max_objects, map_size, sensor_range):
        if profile not in ("local_goal", "route_padded"):
            raise ValueError(f"Unknown observation profile: {profile}")
        if (isinstance(waypoint_capacity, bool) or not isinstance(waypoint_capacity, Integral)
                or waypoint_capacity < 0):
            raise ValueError("waypoint_capacity must be a non-negative integer")
        self.profile = profile
        self.waypoint_capacity = 0 if profile == "local_goal" else int(waypoint_capacity)
        self._configure(self.waypoint_capacity, max_objects, map_size, sensor_range)
        if profile == "route_padded":
            self.state_dim += self.waypoint_capacity

    def validate_env(self, env):
        """局部视图不依赖 N，路线视图只要求实际 N 不超过固定容量。"""
        _validate_physical_layout(self, env)
        if self.profile == "route_padded" and env.num_waypoints > self.waypoint_capacity:
            raise ValueError("Environment waypoint count exceeds route_padded capacity")

    def __call__(self, observation):
        """先投影再沿用物理尺度编码，不修改环境返回的原始观测。"""
        view = dict(observation)
        if self.profile == "local_goal":
            # 单航段训练、逐段复用和全程微调均只看到当前活动目标。
            view["goal"] = observation["target"]
            view["waypoints"] = np.empty((0, 2), dtype=np.float32)
            view["visited"] = np.empty(0, dtype=np.float32)
            return super().__call__(view)

        waypoints = np.asarray(observation["waypoints"], dtype=np.float32)
        visited = np.asarray(observation["visited"], dtype=np.float32)
        if (waypoints.ndim != 2 or waypoints.shape[1:] != (2,)
                or visited.shape != (len(waypoints),)
                or len(waypoints) > self.waypoint_capacity):
            raise ValueError("Invalid waypoint/visited shape for route_padded encoding")
        count = len(waypoints)
        view["waypoints"] = np.zeros((self.waypoint_capacity, 2), dtype=np.float32)
        view["visited"] = np.zeros(self.waypoint_capacity, dtype=np.float32)
        view["waypoints"][:count] = waypoints
        view["visited"][:count] = visited
        mask = np.zeros(self.waypoint_capacity, dtype=np.float32)
        mask[:count] = 1.
        return np.concatenate((super().__call__(view), mask))

    def to_dict(self):
        """编码 profile、掩码位置及目标语义均入检查点，避免同维度误载。"""
        metadata = super().to_dict()
        metadata.update(profile=self.profile, waypoint_capacity=self.waypoint_capacity,
                        goal_reference="target" if self.profile == "local_goal" else "final_goal",
                        waypoint_padding="zeros", visited_padding=0)
        if self.profile == "route_padded":
            metadata["order"] = list(self.ORDER) + ["waypoint_mask"]
            metadata["waypoint_mask"] = "real=1,padding=0"
        return metadata


def create_encoder(env, settings=None):
    """根据实验观测配置构建编码器；缺省仍使用原有固定 N 编码。"""
    settings = {} if settings is None else settings
    profile = settings.get("profile", "legacy")
    if profile == "legacy":
        return ObservationEncoder(env)
    return _ExperimentEncoder(env, profile, settings.get("waypoint_capacity", 3))


def encoder_from_metadata(metadata):
    """恢复新旧编码；新实验必须匹配完整 schema，而非仅匹配向量长度。"""
    if "profile" not in metadata:
        return ObservationEncoder.from_dict(metadata)
    try:
        encoder = _ExperimentEncoder.__new__(_ExperimentEncoder)
        encoder._configure_profile(metadata["profile"], metadata["waypoint_capacity"],
                                   metadata["K"], metadata["map_size"], metadata["sensor_range"])
        if metadata != encoder.to_dict():
            raise ValueError("Unsupported experiment observation metadata schema")
    except (KeyError, TypeError) as error:
        raise ValueError("Incomplete experiment observation metadata") from error
    return encoder
