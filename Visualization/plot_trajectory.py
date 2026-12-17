"""从独立评估产物绘制真实航迹。

在项目根目录运行：
    python -m Visualization.plot_trajectory --episode-dir <回合目录>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from Env.env import USVEnv


def plot_episode(episode_dir, output=None):
    """读取场景、真实轨迹与最终访问状态，保存 PNG 并返回其路径。"""
    import matplotlib.pyplot as plt

    episode_dir = Path(episode_dir)
    scene = json.loads((episode_dir / "scene.json").read_text(encoding="utf-8"))
    record_path = episode_dir / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
    with np.load(episode_dir / "trajectory.npz", allow_pickle=False) as saved:
        trajectory = saved["trajectory"].copy()
    if trajectory.ndim != 2 or trajectory.shape[1] != 3 or len(trajectory) == 0:
        raise ValueError("轨迹必须为非空的 (物理子步数, 3) 数组，列为 x、y、艏向")
    env = USVEnv(**scene)
    env.reset(seed=int(record.get("seed", 0)))
    env.trajectory = trajectory
    env.robot.x, env.robot.y, env.robot.theta = map(float, trajectory[-1])
    # 同步恢复终止时刻物理时间，使流场、漂移涡旋、漂移障碍与终点艇姿处于同一时刻
    env.elapsed_time = float(record.get("elapsed_time", max(0, len(trajectory) - 1) * float(env.robot.dt)))
    if "visited" in record:
        env.visited = np.asarray(record["visited"], dtype=np.int8)
        env.visit_order = list(record.get("visit_order", []))
    if "damage" in record:
        env.damage = float(record["damage"])
    if "paralyzed" in record:
        env.paralyzed = bool(record["paralyzed"])
    if "damage_events" in record:
        env.damage_events = list(record["damage_events"])
    output = Path(output) if output is not None else episode_dir / "trajectory.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure = None
    try:
        figure, _ = env.plot_scene()
        figure.savefig(output, dpi=160, bbox_inches="tight")
    finally:
        if figure is not None:
            plt.close(figure)
        env.close()
    return output


def main(argv=None):
    """离线绘图入口，不启动训练或策略评估。"""
    parser = argparse.ArgumentParser(description="绘制 FlowPatrol-RL 实际评估轨迹")
    parser.add_argument("--episode-dir", required=True, type=Path, help="含 scene.json 和 trajectory.npz 的回合目录")
    parser.add_argument("--output", type=Path, help="输出 PNG 路径，默认保存到回合目录")
    args = parser.parse_args(argv)
    output = plot_episode(args.episode_dir, args.output)
    print(output)


if __name__ == "__main__":
    main()
