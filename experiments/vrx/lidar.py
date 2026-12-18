"""Garden 多线激光雷达、世界系圆柱拟合与因果目标跟踪。"""

from collections import deque
from functools import lru_cache
import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from Env.env import Obstacle
from .ocean import STATION_RADIUS


TOPIC = "/wamv/sensors/lidars/lidar_wamv_sensor"
OFFSET = (0.43, 0., 1.93)
MAX_RANGE = 40.
MAX_AGE = 0.5


def mount(ship):
    """沿用参考工程外参，直接挂在基座上，不改变双体艇质量与惯量。"""
    tree = ET.parse(ship)
    base = ET.SubElement(tree.getroot(), "gazebo", reference="wamv/base_link")
    sensor = ET.SubElement(base, "sensor", name="lidar_wamv_sensor", type="gpu_lidar")
    ET.SubElement(sensor, "pose").text = " ".join(map(str, OFFSET)) + " 0 0 0"
    ET.SubElement(sensor, "topic").text = TOPIC
    ET.SubElement(sensor, "update_rate").text = "10"
    ET.SubElement(sensor, "always_on").text = "true"
    ray = ET.SubElement(sensor, "lidar")
    scan = ET.SubElement(ray, "scan")
    for axis, n, angle in (("horizontal", 1440, math.pi), ("vertical", 32, math.pi / 12)):
        section = ET.SubElement(scan, axis)
        for key, value in dict(samples=n, resolution=1, min_angle=-angle, max_angle=angle).items():
            ET.SubElement(section, key).text = str(value)
    limits = ET.SubElement(ray, "range")
    for key, value in dict(min=0.3, max=MAX_RANGE, resolution=0.01).items():
        ET.SubElement(limits, key).text = str(value)
    tree.write(ship, encoding="utf-8", xml_declaration=True)


@lru_cache(maxsize=2)
def directions(width, height, azimuth, da, elevation, de):
    """按 Gazebo 量程数组的行列顺序生成单位方向。"""
    a, e = np.meshgrid(azimuth + da * np.arange(width), elevation + de * np.arange(height))
    return np.stack((np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)), axis=-1)


class Scanner:
    """把回波投影到采集时刻的世界系，禁止用当前艇位补偿旧帧。"""

    def __init__(self):
        self.poses = deque(maxlen=16)
        self.cloud = None

    def read(self, sample, fields, stream):
        self.poses.append(sample)
        self.cloud = None
        stamp, width, height, *angles = fields
        width, height = int(width), int(height)
        if not width:
            return
        if (width, height) != (1440, 32):
            raise ValueError("Gazebo 雷达线数或分辨率异常")
        ranges = np.frombuffer(stream.read(width * height * 8), dtype=np.float64).reshape(height, width)
        if stamp < self.poses[0].time or stamp > sample.time + 1e-6:
            return
        left = next(p for p in reversed(self.poses) if p.time <= stamp)
        right = next((p for p in self.poses if p.time >= stamp), sample)
        u = (stamp - left.time) / max(1e-9, right.time - left.time)
        xyz = np.array([(1-u)*getattr(left, k) + u*getattr(right, k) for k in ("x", "y", "z")])
        rpy = [getattr(left, k) + u*math.remainder(getattr(right, k)-getattr(left, k), 2*math.pi)
               for k in ("roll", "pitch", "yaw")]
        valid = np.isfinite(ranges) & (ranges > 0.3) & (ranges < MAX_RANGE)
        points = directions(width, height, *angles)[valid] * ranges[valid, None] + OFFSET
        # 去除自身、海面和航点标记，只取水面以上的侧面回波。
        points = points[(np.abs(points[:, 0]) > 2.8) | (np.abs(points[:, 1]) > 1.6)]
        world = Rotation.from_euler("xyz", rpy).apply(points) + xyz
        self.cloud = stamp, world[(world[:, 2] > 0.65) & (world[:, 2] < 2.95)].astype("<f4")


def detect(points, stations=()):
    """按水平面邻接关系聚类。已知通信站须有实测回波才采用其标称碰撞包络。"""
    xy = points[np.isfinite(points).all(axis=1), :2].astype(float)
    circles = []
    if len(stations) and len(xy):
        distance, index = cKDTree(stations).query(xy)
        hit = distance <= STATION_RADIUS + 0.15
        for i, n in zip(*np.unique(index[hit], return_counts=True)):
            if n >= 3:
                circles.append((*stations[i], STATION_RADIUS))
        xy = xy[~hit]
    if len(xy) >= 8:
        # 垂直多线落在同一圆弧上，先按 6 cm 网格合并，再连接间隙不超过 55 cm 的回波。
        cells, inverse = np.unique(np.floor(xy / 0.06), axis=0, return_inverse=True)
        a, b = cKDTree(cells).query_pairs(0.55 / 0.06, output_type="ndarray").T
        graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(cells),) * 2)
        count, labels = connected_components(graph, directed=False)
        groups = labels[inverse.ravel()]
        for i in range(count):
            arc = xy[groups == i]
            if len(arc) < 8:
                continue
            origin = arc.mean(axis=0)
            p = arc - origin
            # 短直线和孤立点无法可靠确定圆心。
            if np.linalg.eigvalsh(p.T @ p / len(p))[0] < 0.003:
                continue
            fit = np.linalg.lstsq(np.column_stack((2*p, np.ones(len(p)))),
                                  np.sum(p*p, axis=1), rcond=None)[0]
            radii = np.linalg.norm(p - fit[:2], axis=1)
            radius = np.median(radii)
            if 0.35 <= radius <= 15 and np.quantile(np.abs(radii - radius), 0.9) < 0.12:
                circles.append((*(origin + fit[:2]), radius))
    return np.asarray(circles, dtype=float).reshape(-1, 3)


class Track:
    """最近 1.2 s 的圆心按实际采集时刻回归，速度为 ENU 对地速度（m/s）。"""

    def __init__(self):
        self.history = deque()

    def update(self, stamp, circle):
        self.history.append((stamp, *circle))
        while self.history[0][0] < stamp - 1.2:
            self.history.popleft()
        values = np.asarray(self.history)
        self.stamp = stamp
        self.center = circle[:2]
        self.radius = np.median(values[:, 3])
        self.velocity = np.zeros(2)
        if len(values) >= 3 and stamp - values[0, 0] >= 0.29:
            t = values[:, 0] - values[:, 0].mean()
            self.velocity = t @ values[:, 1:3] / (t @ t)
            if np.linalg.norm(self.velocity) < 0.035:
                self.velocity[:] = 0

    def predict(self, now):
        return self.center + (now - self.stamp) * self.velocity


class Tracker:
    """一对一最小代价关联，允许短时遮挡，超龄剔除。无障碍场景也必须持续收到新帧。"""

    def __init__(self, stations=()):
        self.stations = stations
        self.tracks = {}
        self.next_id = 0
        self.stamp = -math.inf
        self.frames = []
        self.rows = []

    def update(self, stamp, points):
        if not math.isfinite(stamp) or stamp <= self.stamp:
            return
        self.stamp = stamp
        circles = detect(points, self.stations)
        self.tracks = {i: t for i, t in self.tracks.items() if stamp - t.stamp <= MAX_AGE}
        matched = set()
        if self.tracks and len(circles):
            ids = list(self.tracks)
            tracks = list(self.tracks.values())
            delta = np.array([t.predict(stamp) for t in tracks])[:, None] - circles[:, :2]
            distance = np.linalg.norm(delta, axis=2)
            dr = np.abs(np.array([t.radius for t in tracks])[:, None] - circles[:, 2])
            gate = np.array([0.35 + 2.5*(stamp - t.stamp) for t in tracks])[:, None]
            costs = np.where((distance <= gate) & (dr <= 0.5), distance + dr, 1e6)
            for i, j in zip(*linear_sum_assignment(costs)):
                if costs[i, j] < 1e6:
                    self.tracks[ids[i]].update(stamp, circles[j])
                    matched.add(j)
        for j, circle in enumerate(circles):
            if j not in matched:
                track = Track()
                track.update(stamp, circle)
                self.tracks[self.next_id] = track
                self.next_id += 1
        self.frames.append((stamp, len(points), len(circles)))
        for i, t in self.tracks.items():
            if stamp == t.stamp:
                self.rows.append((stamp, i, *t.center, t.radius, *t.velocity, len(t.history)))

    def check_time(self, now):
        if not -1e-8 <= now - self.stamp <= MAX_AGE + 1e-8:
            raise RuntimeError(f"激光雷达缺帧或时间异常，仿真 {now:.3f} s，最新帧 {self.stamp:.3f} s")

    def obstacles(self, now):
        self.check_time(now)
        return [Obstacle(*t.predict(now), t.radius, bool(t.velocity.any()), *t.velocity)
                for t in self.tracks.values() if now - t.stamp <= MAX_AGE]

    def save(self, path):
        np.savez_compressed(path, frames=np.asarray(self.frames).reshape(-1, 3),
                            tracks=np.asarray(self.rows).reshape(-1, 8))
