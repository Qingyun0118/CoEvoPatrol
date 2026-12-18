"""离线按雷达采集时刻核对近场漂移障碍的检出和测速误差。"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Env.env import USVEnv


def audit(directory):
    """以回波帧和真值障碍为计数单位，遮挡与冷启动保留在总数中。"""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    ids = manifest["drifter_ids"]
    if not ids:
        raise ValueError("该场景没有漂移障碍")
    radii = np.array([USVEnv._obstacle(manifest["scene"]["obstacles"][i]).radius for i in ids])
    with np.load(directory / "gazebo.npz") as data:
        times = data["time"]
        boat = np.column_stack((data["x"], data["y"]))
        truth = data["gazebo_drifter_xy_m"]
        velocity = data["drifter_vxy_mps"]
    with np.load(directory / "lidar.npz") as lidar:
        stamps = lidar["frames"][:, 0]
        rows = lidar["tracks"]
    total = matched = 0
    positions, speeds = [], []
    for stamp in stamps:
        # 10 Hz 雷达与 20 Hz 遥测共用仿真时间轴，静浮阶段不计分。
        if stamp < times[0] - 1e-6 or stamp > times[-1] + 1e-6:
            continue
        k = round((stamp - times[0]) / manifest["sample_dt"])
        if abs(times[k] - stamp) > 1e-6:
            raise ValueError("雷达采集时刻与遥测网格不一致")
        near = np.linalg.norm(truth[k] - boat[k], axis=1) <= 20. + radii
        total += int(near.sum())
        if not near.any():
            continue
        lo, hi = np.searchsorted(rows[:, 0], stamp), np.searchsorted(rows[:, 0], stamp, side="right")
        seen = rows[lo:hi]
        distances = np.linalg.norm(truth[k, near, None] - seen[:, 2:4], axis=2)
        for i, j in zip(*linear_sum_assignment(np.where(distances <= 1., distances, 1e6))):
            if distances[i, j] > 1.:
                continue
            matched += 1
            positions.append(distances[i, j])
            if seen[j, 7] >= 5:
                speeds.append(np.linalg.norm(velocity[k, near][i] - seen[j, 5:7]))
    return {
        "near_drifter_instances": total, "matched_within_1m": matched,
        "position_p95_m": float(np.percentile(positions, 95)) if positions else None,
        "velocity_instances_ge5": len(speeds),
        "velocity_rmse_mps": float(np.sqrt(np.mean(np.square(speeds)))) if speeds else None,
        "velocity_p95_mps": float(np.percentile(speeds, 95)) if speeds else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit(parser.parse_args().directory), indent=2))
