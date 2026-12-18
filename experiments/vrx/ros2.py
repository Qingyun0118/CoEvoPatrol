"""仿真线程持续步进，ROS 2 传输点云和双桨指令，评估线程按时间戳消费遥测。"""

from array import array
from collections import deque
from contextlib import contextmanager, ExitStack
from copy import copy
import math
import os
from queue import Queue, Empty
import sys
from threading import Event, Lock, Thread
import time
import uuid

import numpy as np

from .garden import BASE
from .lidar import MAX_AGE
from .sea import START_TIME


COMMAND_TTL = 0.75
DT = 0.05


@contextmanager
def configure_ros(output):
    """优先使用项目内与 rlenv 同版本的 Python 绑定，不覆盖训练环境的 NumPy。"""
    prefix = BASE / "ros2"
    packages = prefix / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    keys = ("AMENT_PREFIX_PATH", "RMW_IMPLEMENTATION", "ROS_AUTOMATIC_DISCOVERY_RANGE", "ROS_LOG_DIR")
    saved = {key: os.environ.get(key) for key in keys}
    local = packages.is_dir() and not os.environ.get("ROS_DISTRO")
    add_path = local and str(packages) not in sys.path
    try:
        if add_path:
            sys.path.append(str(packages))
        if local:
            os.environ.setdefault("AMENT_PREFIX_PATH", str(prefix))
            os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp")
        os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
        os.environ["ROS_LOG_DIR"] = str(output / "ros_logs")
        yield
    finally:
        if add_path:
            sys.path.remove(str(packages))
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def set_stamp(header, stamp, frame):
    header.stamp.sec, header.stamp.nanosec = divmod(round(stamp * 1e9), 10**9)
    header.frame_id = frame


def seconds(header):
    return (header.stamp.sec * 10**9 + header.stamp.nanosec) / 1e9


class Commands:
    """单槽命令，双桨原子更新。时间戳为生成动作所依据的仿真时刻。"""

    def __init__(self):
        self.lock = Lock()
        self.now = START_TIME
        self.latest = (0., 0., -1.)

    def receive(self, stamp, left, right):
        with self.lock:
            if (self.latest[2] < stamp <= self.now and self.now - stamp <= COMMAND_TTL
                    and -500 <= left <= 1000 and -500 <= right <= 1000):
                self.latest = (left, right, stamp)

    def advance(self, now):
        with self.lock:
            self.now = now

    def read(self, scan_stamp):
        with self.lock:
            now = self.now
            if now - self.latest[2] > COMMAND_TTL or not 0 <= now - scan_stamp <= MAX_AGE:
                return 0., 0., -1.
            return self.latest


class AsyncLink:
    def __init__(self, garden, tracker, limit, bridge, control):
        from sensor_msgs.msg import PointCloud2, PointField
        from geometry_msgs.msg import Vector3Stamped
        self.cloud_type = PointCloud2
        self.command_type = Vector3Stamped
        self.fields = [PointField(name=name, offset=i*4, datatype=PointField.FLOAT32, count=1)
                       for i, name in enumerate("xyz")]
        self.namespace = bridge.get_namespace()
        self.garden = garden
        self.tracker = tracker
        self.limit = limit
        self.stop = Event()
        self.samples = Queue(maxsize=40)
        self.commands = Commands()
        self.lock = Lock()
        self.scans = deque(maxlen=20)
        self.last_scan = -math.inf
        self.failure = None
        self.worker = Thread(target=self._physics, name="vrx_physics")
        self.points = bridge.create_publisher(PointCloud2, "points_enu", 3)
        control.create_subscription(PointCloud2, "points_enu", self._points, 3)
        self.thrust = control.create_publisher(Vector3Stamped, "thrust_N", 1)
        bridge.create_subscription(Vector3Stamped, "thrust_N", self._command, 1)

    def _points(self, msg):
        if (msg.header.frame_id != "map" or msg.height != 1 or msg.point_step != 12
                or msg.is_bigendian or len(msg.data) != msg.width * 12 or msg.fields != self.fields):
            return
        stamp = seconds(msg.header)
        with self.lock:
            if self.last_scan < stamp <= round(self.garden.steps * DT, 8):
                self.scans.append((stamp, np.frombuffer(msg.data, dtype="<f4").reshape(-1, 3)))
                self.last_scan = stamp

    def publish_scan(self):
        if self.garden.scanner.cloud is None:
            return
        stamp, xyz = self.garden.scanner.cloud
        msg = self.cloud_type()
        set_stamp(msg.header, stamp, "map")
        msg.height, msg.width = 1, len(xyz)
        msg.fields, msg.point_step, msg.row_step = self.fields, 12, len(xyz)*12
        msg.is_dense = True
        msg.data = array("B", xyz.tobytes())
        self.points.publish(msg)

    def receive_scans(self, now):
        with self.lock:
            ready = []
            while self.scans and self.scans[0][0] <= now + 1e-8:
                ready.append(self.scans.popleft())
        for scan in ready:
            self.tracker.update(*scan)

    def _command(self, msg):
        if msg.header.frame_id == "wamv/base_link":
            self.commands.receive(seconds(msg.header), msg.vector.x, msg.vector.y)

    def command(self, stamp, left, right):
        msg = self.command_type()
        set_stamp(msg.header, stamp, "wamv/base_link")
        msg.vector.x, msg.vector.y = left, right
        self.thrust.publish(msg)

    def start(self):
        # 海洋运行时按时刻缓存结果。仿真和任务线程共享只读轨迹表，分开缓存。
        if self.garden.ocean:
            env = copy(self.garden.ocean.env)
            env._domain_runtime = copy(env._domain_runtime)
            self.garden.ocean.env = env
        self.garden.async_pacing = True
        self.worker.start()

    def _physics(self):
        try:
            deadline = time.monotonic()
            for _ in range(self.limit):
                deadline = max(deadline + DT / self.garden.speed, time.monotonic())
                if self.stop.wait(max(0., deadline - time.monotonic())):
                    break
                with self.lock:
                    applied = self.commands.read(self.last_scan)
                sample = self.garden.step(*applied[:2])
                self.commands.advance(round(sample.time, 8))
                self.publish_scan()
                # 队列满代表评估落后超过 2 s，必须中止，不能漏掉通信窗或碰撞。
                self.samples.put_nowait((sample, applied))
        except Exception as exc:
            self.failure = exc
            self.stop.set()

    def next_sample(self):
        while not self.stop.is_set():
            try:
                sample, applied = self.samples.get(timeout=0.2)
            except Empty:
                continue
            self.receive_scans(sample.time)
            self.tracker.check_time(sample.time)
            return sample, applied
        raise RuntimeError("ROS 2 执行器或物理线程中止") from self.failure

    def summary(self, applied):
        stamps = np.asarray(applied)[:, 2]
        valid = stamps >= 0
        if not valid.any():
            raise RuntimeError("未收到任何有效的 ROS 2 双桨指令")
        _, first = np.unique(stamps[valid], return_index=True)
        delay = (START_TIME + DT*np.arange(len(stamps)) - stamps)[valid][first]
        return {"ros2_commands_applied": len(first), "ros2_zero_windows": int((~valid).sum()),
                "ros2_first_apply_p95_s": float(np.percentile(delay, 95))}


@contextmanager
def connect(garden, tracker, limit):
    """独立命名空间避免并行回合串话；注册完成后才允许静浮与首次规划。"""
    if not math.isfinite(garden.speed) or garden.speed <= 0:
        raise ValueError("异步目标倍速须为有限正数")
    with configure_ros(garden.log.parent), ExitStack() as stack:
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
        except ImportError as exc:
            raise RuntimeError("缺少 ROS 2 Python 绑定，请先运行 bash experiments/vrx/setup_ros2.sh") from exc
        context = rclpy.Context()
        rclpy.init(args=[], context=context)
        stack.callback(context.try_shutdown)
        namespace = "/patrol_" + uuid.uuid4().hex[:12]
        executor = SingleThreadedExecutor(context=context)
        nodes = []
        for name in ("garden", "control"):
            node = rclpy.create_node(name, namespace=namespace, context=context)
            stack.callback(node.destroy_node)
            executor.add_node(node)
            nodes.append(node)
        link = AsyncLink(garden, tracker, limit, *nodes)

        def spin():
            try:
                while not link.stop.is_set():
                    executor.spin_once(timeout_sec=0.05)
            except Exception as exc:
                link.failure = exc
                link.stop.set()

        thread = Thread(target=spin, name="vrx_ros2")
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not (link.points.get_subscription_count() and link.thrust.get_subscription_count()):
                if time.monotonic() > deadline:
                    raise TimeoutError("ROS 2 话题连接超时")
                time.sleep(0.01)
            yield link
        finally:
            link.stop.set()
            if link.worker.ident is not None:
                link.worker.join()
            thread.join()
            executor.shutdown()
