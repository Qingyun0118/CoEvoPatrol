"""带船体净空的确定性几何参考路径，仅供航段代价估计使用。"""

from __future__ import annotations

import heapq
import math

import numpy as np


def obstacles_signature(obstacles) -> tuple[tuple[float, float, float], ...]:
    """返回当前障碍物列表的确定性位置/半径签名，用于动态障碍下及时失效几何缓存。"""
    if not obstacles:
        return ()
    sig = []
    for o in obstacles:
        if isinstance(o, dict):
            sig.append((round(float(o["x"]), 3), round(float(o["y"]), 3), round(float(o["radius"]), 3)))
        else:
            sig.append((round(float(o.x), 3), round(float(o.y), 3), round(float(o.radius), 3)))
    return tuple(sig)


class ReferencePlanner:
    """八邻接A*与视线简化；所有连接均检查完整线段，不允许对角穿障。"""

    def __init__(self, context, resolution=2.0, safety_margin=1.0):
        self.resolution = float(resolution)
        self.map_size = np.asarray(context["map_size"], dtype=float)
        self.boat_radius = float(context["boat_radius"])
        self.margin = float(safety_margin)
        if self.resolution <= 0 or self.margin < 0:
            raise ValueError("参考栅格分辨率须为正数，额外净空不得为负")
        self.obstacles = np.array([[float(o["x"]), float(o["y"]),
                                    float(o["radius"]) + self.boat_radius + self.margin]
                                   for o in context["obstacles"]], dtype=float).reshape(-1, 3)
        self._shape = np.floor(self.map_size / self.resolution).astype(int) + 1
        self._paths, self._free, self._edges = {}, {}, {}

    def _inside(self, point):
        return bool(np.all(point >= self.boat_radius - 1e-10)
                    and np.all(point <= self.map_size - self.boat_radius + 1e-10))

    def segment_clear(self, start, goal):
        """地图边界为凸集；障碍以点到闭线段的精确最短距离检测。"""
        start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        if not self._inside(start) or not self._inside(goal):
            return False
        if not len(self.obstacles):
            return True
        displacement = goal - start
        squared = float(displacement @ displacement)
        if squared <= 1e-20:
            distances = np.linalg.norm(self.obstacles[:, :2] - start, axis=1)
        else:
            fractions = np.clip((self.obstacles[:, :2] - start) @ displacement / squared, 0., 1.)
            nearest = start + fractions[:, None] * displacement
            distances = np.linalg.norm(self.obstacles[:, :2] - nearest, axis=1)
        return bool(np.all(distances >= self.obstacles[:, 2] - 1e-10))

    def _point(self, node):
        return np.asarray(node, dtype=float) * self.resolution

    def _node_free(self, node):
        if node not in self._free:
            point = self._point(node)
            self._free[node] = self.segment_clear(point, point)
        return self._free[node]

    def _node_edge(self, a, b):
        key = (a, b) if a < b else (b, a)
        if key not in self._edges:
            self._edges[key] = self.segment_clear(self._point(a), self._point(b))
        return self._edges[key]

    def _anchors(self, point):
        """连续端点连接邻近可见栅格，避免把端点吸附进障碍。"""
        center = np.floor(point / self.resolution).astype(int)
        anchors = {}
        for dx in range(-2, 4):
            for dy in range(-2, 4):
                node = (int(center[0] + dx), int(center[1] + dy))
                if (min(node) < 0 or node[0] >= self._shape[0] or node[1] >= self._shape[1]
                        or not self._node_free(node)):
                    continue
                position = self._point(node)
                if self.segment_clear(point, position):
                    anchors[node] = float(np.linalg.norm(position - point))
        return anchors

    def _simplify(self, path):
        selected, index = [path[0]], 0
        while index < len(path) - 1:
            next_index = len(path) - 1
            while next_index > index + 1 and not self.segment_clear(path[index], path[next_index]):
                next_index -= 1
            selected.append(path[next_index])
            index = next_index
        return np.asarray(selected, dtype=float)

    def path(self, start, goal):
        """返回独立路径数组；无几何参考路径时返回None，不伪造直连路线。"""
        start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        if start.shape != (2,) or goal.shape != (2,) or not np.all(np.isfinite([start, goal])):
            raise ValueError("航段端点必须是有限二维坐标")
        a, b = tuple(start), tuple(goal)
        key, reverse = ((a, b), False) if a <= b else ((b, a), True)
        if key not in self._paths:
            result = self._search(np.asarray(key[0]), np.asarray(key[1]))
            self._paths[key] = result
        saved = self._paths[key]
        if saved is None:
            return None
        return saved[::-1].copy() if reverse else saved.copy()

    def _search(self, start, goal):
        if not self.segment_clear(start, start) or not self.segment_clear(goal, goal):
            return None
        if self.segment_clear(start, goal):
            return np.array([start] if np.linalg.norm(goal - start) < 1e-10 else [start, goal])
        starts, goals = self._anchors(start), self._anchors(goal)
        if not starts or not goals:
            return None
        distances, previous, queue = dict(starts), {}, []
        for node, distance in sorted(starts.items()):
            priority = distance + float(np.linalg.norm(self._point(node) - goal))
            heapq.heappush(queue, (priority, distance, node))
        best, end = math.inf, None
        directions = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        while queue:
            priority, distance, node = heapq.heappop(queue)
            if distance > distances[node] + 1e-12:
                continue
            if priority >= best - 1e-12:
                break
            if node in goals and distance + goals[node] < best:
                best, end = distance + goals[node], node
            for dx, dy in directions:
                neighbor = (node[0] + dx, node[1] + dy)
                if (min(neighbor) < 0 or neighbor[0] >= self._shape[0]
                        or neighbor[1] >= self._shape[1] or not self._node_free(neighbor)
                        or not self._node_edge(node, neighbor)):
                    continue
                candidate = distance + self.resolution * math.hypot(dx, dy)
                if candidate >= distances.get(neighbor, math.inf) - 1e-12:
                    continue
                distances[neighbor], previous[neighbor] = candidate, node
                heuristic = float(np.linalg.norm(self._point(neighbor) - goal))
                heapq.heappush(queue, (candidate + heuristic, candidate, neighbor))
        if end is None:
            return None
        nodes = [end]
        while nodes[-1] in previous:
            nodes.append(previous[nodes[-1]])
        path = [start] + [self._point(node) for node in reversed(nodes)] + [goal]
        return self._simplify(np.asarray(path))
