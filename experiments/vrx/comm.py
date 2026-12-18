"""VRX 站点通信建链与断点续传任务判定，供闭环环境与离屏回放共用。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np


def _is_finite_real(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _steps_for(duration_s: float, dt: float) -> int:
    if duration_s <= 0.0:
        return 0
    return int(math.ceil(round(duration_s / dt, 9)))


def _grid_seconds(steps: int, dt: float) -> float:
    return round(steps * dt, 9)


@dataclass(frozen=True)
class CommunicationSpec:
    """按固定采样窗累计建链与传输时长；离圈断链，默认保留已完成传输进度。"""

    handshake_s: float = 0.0
    transfer_s: float = 0.0
    resumable: bool = True

    def __post_init__(self):
        if not (_is_finite_real(self.handshake_s) and _is_finite_real(self.transfer_s)):
            raise ValueError("建链与传输时长须为有限实数")
        if self.handshake_s < 0.0 or self.transfer_s < 0.0:
            raise ValueError("建链与传输时长须非负")
        if type(self.resumable) is not bool:
            raise ValueError("resumable 须为布尔值")
        object.__setattr__(self, "handshake_s", float(self.handshake_s))
        object.__setattr__(self, "transfer_s", float(self.transfer_s))

    @property
    def enabled(self) -> bool:
        return self.handshake_s > 0.0 or self.transfer_s > 0.0

    @classmethod
    def from_config(cls, raw):
        if raw is None:
            return None
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            raise ValueError("communication 配置须为字典")
        unknown = set(raw) - {"handshake_s", "transfer_s", "resumable"}
        if unknown:
            raise ValueError(f"communication 包含未知字段：{sorted(unknown)}")
        return cls(**raw)

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_communication_override(base_config, *, handshake_s=None, transfer_s=None, no_resume=False):
    """将命令行通信参数合并到场景配置；均未指定时保留原配置。"""
    base = CommunicationSpec.from_config(base_config)
    if handshake_s is None and transfer_s is None and not no_resume:
        return base
    merged = base.to_dict() if base is not None else {}
    if handshake_s is not None:
        merged["handshake_s"] = handshake_s
    if transfer_s is not None:
        merged["transfer_s"] = transfer_s
    if no_resume:
        merged["resumable"] = False
    spec = CommunicationSpec.from_config(merged)
    if no_resume and spec.transfer_s <= 0.0:
        raise ValueError("--no-resume 仅在传输时长大于 0 时使用")
    return spec


class CommunicationTracker:
    """按采样窗独立追踪各监测站的建链、传输、断链与续传状态（不模拟射频信道与丢包）。"""

    _STATE_FIELDS = (
        "completed", "inside", "link_up", "handshake_progress", "transferred_steps",
        "discarded_transfer_steps", "total_handshake_steps", "in_range_steps",
        "entries", "handshakes_completed", "handshake_aborts", "disconnects",
        "resumes", "first_entry_s", "first_entry_range_m", "completed_s",
        "completed_range_m", "completion_order",
    )

    def __init__(self, num_stations: int, spec: CommunicationSpec, dt: float):
        if num_stations < 0:
            raise ValueError("num_stations 须非负")
        if not _is_finite_real(float(dt)) or dt <= 0.0:
            raise ValueError("采样步长 dt 须为正有限实数")
        self.num_stations = int(num_stations)
        self.spec = spec
        self.dt = float(dt)
        self.handshake_steps = _steps_for(spec.handshake_s, self.dt)
        self.transfer_steps = _steps_for(spec.transfer_s, self.dt)
        self.reset()

    def reset(self):
        n = self.num_stations
        self.completed = [False] * n
        self.inside = [False] * n
        self.link_up = [False] * n
        self.handshake_progress = [0] * n
        self.transferred_steps = [0] * n
        self.discarded_transfer_steps = [0] * n
        self.total_handshake_steps = [0] * n
        self.in_range_steps = [0] * n
        self.entries = [0] * n
        self.handshakes_completed = [0] * n
        self.handshake_aborts = [0] * n
        self.disconnects = [0] * n
        self.resumes = [0] * n
        self.first_entry_s = [None] * n
        self.first_entry_range_m = [None] * n
        self.completed_s = [None] * n
        self.completed_range_m = [None] * n
        self.completion_order = []

    def copy(self) -> CommunicationTracker:
        clone = CommunicationTracker(self.num_stations, self.spec, self.dt)
        for name in self._STATE_FIELDS:
            setattr(clone, name, list(getattr(self, name)))
        return clone

    def step(self, in_range, time_s: float, ranges_m=None) -> list[int]:
        """推进一个采样窗，返回本窗新完成传输的监测站索引列表。"""
        newly_completed = []
        now = float(time_s)
        for i in range(self.num_stations):
            if self.completed[i]:
                continue
            if bool(in_range[i]):
                self.in_range_steps[i] += 1
                if not self.inside[i]:
                    self.inside[i] = True
                    self.entries[i] += 1
                    if self.first_entry_s[i] is None:
                        self.first_entry_s[i] = now
                        if ranges_m is not None:
                            self.first_entry_range_m[i] = float(ranges_m[i])
                if not self.link_up[i]:
                    if self.handshake_steps == 0:
                        self.link_up[i] = True
                        self.handshakes_completed[i] += 1
                        if self.transferred_steps[i] > 0:
                            self.resumes[i] += 1
                        if self.transfer_steps > 0:
                            self.transferred_steps[i] += 1
                    else:
                        self.handshake_progress[i] += 1
                        self.total_handshake_steps[i] += 1
                        if self.handshake_progress[i] >= self.handshake_steps:
                            self.link_up[i] = True
                            self.handshakes_completed[i] += 1
                            if self.transferred_steps[i] > 0:
                                self.resumes[i] += 1
                elif self.transfer_steps > 0:
                    self.transferred_steps[i] += 1
                if self.link_up[i] and self.transferred_steps[i] >= self.transfer_steps:
                    self.completed[i] = True
                    self.completed_s[i] = now
                    if ranges_m is not None:
                        self.completed_range_m[i] = float(ranges_m[i])
                    self.completion_order.append(i)
                    newly_completed.append(i)
            elif self.inside[i]:
                self.inside[i] = False
                if self.link_up[i]:
                    self.disconnects[i] += 1
                    if not self.spec.resumable:
                        self.discarded_transfer_steps[i] += self.transferred_steps[i]
                        self.transferred_steps[i] = 0
                else:
                    self.handshake_aborts[i] += 1
                self.link_up[i] = False
                self.handshake_progress[i] = 0
        return newly_completed

    def progress(self) -> np.ndarray:
        if self.num_stations == 0:
            return np.zeros(0, dtype=np.float64)
        if self.transfer_steps == 0:
            return np.asarray([1.0 if done else 0.0 for done in self.completed], dtype=np.float64)
        return np.asarray(self.transferred_steps, dtype=np.float64) / self.transfer_steps

    def station_records(self) -> list[dict]:
        required_s = _grid_seconds(self.transfer_steps, self.dt)
        ratios = self.progress()
        return [
            {
                "index": i,
                "completed": bool(self.completed[i]),
                "first_entry_s": self.first_entry_s[i],
                "first_entry_range_m": self.first_entry_range_m[i],
                "completed_s": self.completed_s[i],
                "completed_range_m": self.completed_range_m[i],
                "entries": int(self.entries[i]),
                "handshakes_completed": int(self.handshakes_completed[i]),
                "handshake_aborts": int(self.handshake_aborts[i]),
                "disconnects": int(self.disconnects[i]),
                "resumes": int(self.resumes[i]),
                "in_range_s": _grid_seconds(self.in_range_steps[i], self.dt),
                "handshake_s": _grid_seconds(self.total_handshake_steps[i], self.dt),
                "transferred_s": _grid_seconds(self.transferred_steps[i], self.dt),
                "required_transfer_s": required_s,
                "discarded_transfer_s": _grid_seconds(self.discarded_transfer_steps[i], self.dt),
                "progress": float(ratios[i]),
            }
            for i in range(self.num_stations)
        ]

    def summary(self) -> dict:
        total_req_steps = self.num_stations * self.transfer_steps
        total_tx_steps = sum(self.transferred_steps)
        completed_count = sum(self.completed)
        all_done_s = (max(self.completed_s) if self.num_stations > 0 and completed_count == self.num_stations
                      else None)
        if total_req_steps > 0:
            ratio = total_tx_steps / total_req_steps
        elif self.num_stations > 0:
            ratio = completed_count / self.num_stations
        else:
            ratio = 1.0
        return {
            "spec": self.spec.to_dict(),
            "dt_s": self.dt,
            "handshake_steps": self.handshake_steps,
            "transfer_steps": self.transfer_steps,
            "stations_total": self.num_stations,
            "stations_completed": int(completed_count),
            "completion_order": list(self.completion_order),
            "total_entries": int(sum(self.entries)),
            "total_handshakes": int(sum(self.handshakes_completed)),
            "total_handshake_aborts": int(sum(self.handshake_aborts)),
            "total_disconnects": int(sum(self.disconnects)),
            "total_resumes": int(sum(self.resumes)),
            "total_in_range_s": _grid_seconds(sum(self.in_range_steps), self.dt),
            "total_handshake_s": _grid_seconds(sum(self.total_handshake_steps), self.dt),
            "total_transferred_s": _grid_seconds(total_tx_steps, self.dt),
            "total_required_transfer_s": _grid_seconds(total_req_steps, self.dt),
            "total_discarded_transfer_s": _grid_seconds(sum(self.discarded_transfer_steps), self.dt),
            "data_completion_ratio": float(ratio),
            "all_stations_completed_s": all_done_s,
            "stations": self.station_records(),
        }


def replay_telemetry(inside: np.ndarray, times_s: np.ndarray, spec: CommunicationSpec, dt: float):
    """按全频遥测重放通信状态；第 0 帧为静浮末帧，不结算建链或传输。"""
    mask = np.asarray(inside, dtype=bool)
    if mask.ndim != 2 or len(times_s) != len(mask):
        raise ValueError("inside 须为二维布尔数组且行数与 times_s 一致")
    n_frames, n_stations = mask.shape
    tracker = CommunicationTracker(n_stations, spec, dt)
    visited = np.zeros((n_frames, n_stations), dtype=bool)
    progress = np.zeros((n_frames, n_stations), dtype=np.float64)
    for k in range(1, n_frames):
        tracker.step(mask[k], round(round(float(times_s[k]) / dt) * dt, 9))
        visited[k] = tracker.completed
        progress[k] = tracker.progress()
    return visited, progress, tracker
