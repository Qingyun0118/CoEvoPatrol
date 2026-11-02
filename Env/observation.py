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

    @classmethod
    def from_dict(cls, metadata):
        """从检查点恢复编码器；拒绝不同的字段顺序、尺度或矛盾的维度。"""
        if (metadata.get("version") != cls.VERSION
                or metadata.get("order") != list(cls.ORDER)
                or metadata.get("scales") != cls.SCALES):
            raise ValueError("Unsupported observation encoding metadata")
        encoder = cls.__new__(cls)
        encoder._configure(metadata["N"], metadata["K"], metadata["map_size"], metadata["sensor_range"])
        if metadata.get("state_dim") != encoder.state_dim:
            raise ValueError("Observation metadata state_dim does not match N/K")
        return encoder
