"""WAM-V 16 双体无人艇（Catamaran）标准化外形几何建模与跨渲染器绘制工具。

外形尺寸与组件比例严格复刻参考仓库：
  Distributional_RL_Decision_and_Control/train_RL_agents/marinenav_env/envs/utils/robot.py
  及 train_RL_agents/env_visualizer.py（不含 VRX 仿真耦合部分）。

组件构成（艇体系 +x 指向船艏，+y 指向左/右舷对称，单位 m，默认 L=5.0 m, W=2.5 m）：
  1. 左右双浮筒（hull_tip 尖艏 + hull_mid 主浮筒 + hull_rear 渐缩尾段）
  2. 左右横梁底座（beam_base）与前/后跨体横梁（front_beam / rear_beam）
  3. 中央载荷平台（platform）
  4. 左右尾部推进器喷口（thruster_left / thruster_right）
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def wamv_parts_body_frame(length: float = 5.0, width: float = 2.5) -> list[dict[str, Any]]:
    """返回 WAM-V 16 双体艇全部部件在艇体系下的多边形顶点列表 [(x_fwd, y_lat), ...]。"""
    L = float(length)
    W = float(width)
    hull_w = 0.2 * W
    hull_tip_l = 0.25 * L
    hull_tip_w = 0.5 * hull_w
    hull_rear_l = 0.2 * L
    hull_rear_w = 0.8 * hull_w
    thr_gap = 0.02 * L
    thr_l = 0.1 * L
    thr_tip_w = 0.6 * hull_rear_w
    thr_rear_w = 0.75 * hull_rear_w
    beam_l = W - hull_w
    beam_w = 0.2 * hull_w
    beam_dist = 0.3 * L
    beam_base_l = 0.5 * L
    beam_base_w = 0.5 * hull_w
    plat_l = 0.4 * L
    plat_w = 0.45 * W

    # 沿船体纵向（x 轴向船艏为正）坐标
    x_thr_tip = -0.5 * L
    x_thr_rear = x_thr_tip + thr_l
    x_hull_rear = x_thr_rear + thr_gap
    x_hull_mid = x_hull_rear + hull_rear_l
    x_hull_tip = 0.5 * L - hull_tip_l
    x_bow = 0.5 * L

    # 沿船体横向（y 轴，左右浮筒对称）基准坐标（先构造左舷 y < 0，再镜像到右舷）
    y_hull_out = -0.5 * W
    y_hull_in = y_hull_out + hull_w
    y_hull_rear_out = y_hull_out + 0.5 * (hull_w - hull_rear_w)
    y_hull_rear_in = y_hull_rear_out + hull_rear_w
    y_tip_out = y_hull_out + 0.5 * (hull_w - hull_tip_w)
    y_tip_in = y_tip_out + hull_tip_w
    y_thr_rear_out = y_hull_rear_out + 0.5 * (hull_rear_w - thr_rear_w)
    y_thr_rear_in = y_thr_rear_out + thr_rear_w
    y_thr_tip_out = y_hull_rear_out + 0.5 * (hull_rear_w - thr_tip_w)
    y_thr_tip_in = y_thr_tip_out + thr_tip_w
    y_bb_out = y_hull_out + 0.5 * (hull_w - beam_base_w)
    y_bb_in = y_bb_out + beam_base_w

    def _rect(x0: float, x1: float, y0: float, y1: float) -> list[list[float]]:
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    def _mirror_y(pts: list[list[float]]) -> list[list[float]]:
        return [[p[0], -p[1]] for p in pts]

    # 单侧浮筒整段外轮廓（尖艏 + 中段 + 尾段无缝拼接）
    hull_left = [
        [x_hull_rear, y_hull_rear_out],
        [x_hull_mid, y_hull_out],
        [x_hull_tip, y_hull_out],
        [x_bow, y_tip_out],
        [x_bow, y_tip_in],
        [x_hull_tip, y_hull_in],
        [x_hull_mid, y_hull_in],
        [x_hull_rear, y_hull_rear_in],
    ]
    thruster_left = [
        [x_thr_tip, y_thr_tip_out],
        [x_thr_rear, y_thr_rear_out],
        [x_thr_rear, y_thr_rear_in],
        [x_thr_tip, y_thr_tip_in],
    ]
    beam_base_left = _rect(-0.5 * beam_base_l, 0.5 * beam_base_l, y_bb_out, y_bb_in)

    x_rear_beam0 = -0.5 * beam_dist - 0.5 * beam_w
    x_rear_beam1 = x_rear_beam0 + beam_w
    x_front_beam0 = 0.5 * beam_dist - 0.5 * beam_w
    x_front_beam1 = x_front_beam0 + beam_w
    y_beam0 = -0.5 * beam_l
    y_beam1 = 0.5 * beam_l

    parts: list[dict[str, Any]] = [
        {"role": "hull", "points": hull_left, "z": 0},
        {"role": "hull", "points": _mirror_y(hull_left), "z": 0},
        {"role": "thruster", "points": thruster_left, "z": 0},
        {"role": "thruster", "points": _mirror_y(thruster_left), "z": 0},
        {"role": "beam", "points": beam_base_left, "z": 1},
        {"role": "beam", "points": _mirror_y(beam_base_left), "z": 1},
        {"role": "beam", "points": _rect(x_rear_beam0, x_rear_beam1, y_beam0, y_beam1), "z": 1},
        {"role": "beam", "points": _rect(x_front_beam0, x_front_beam1, y_beam0, y_beam1), "z": 1},
        {"role": "platform", "points": _rect(-0.5 * plat_l, 0.5 * plat_l, -0.5 * plat_w, 0.5 * plat_w), "z": 2},
    ]
    return parts


def health_tint_color(base_color: str, damage: float = 0.0, paralyzed: bool = False) -> tuple[str, str, str]:
    """按船体损耗与瘫痪状态返回 (浮筒色, 横梁/平台色, 推进器色)。"""
    if paralyzed or damage >= 1.0 - 1e-9:
        return ("#94a3b8", "#7f1d1d", "#475569")
    if damage >= 0.5:
        return (base_color, "#b45309", "#ef4444")
    return (base_color, "#1e293b", "#f97316")


def draw_wamv_matplotlib(
    ax,
    x: float,
    y: float,
    theta: float,
    *,
    length: float = 5.0,
    width: float = 2.5,
    scale: float = 1.0,
    hull_color: str = "#64748b",
    beam_color: str | None = None,
    thruster_color: str | None = None,
    edge_color: str = "#0f172a",
    damage: float = 0.0,
    paralyzed: bool = False,
    zorder: float = 9.0,
    alpha: float = 1.0,
) -> list:
    """在 Matplotlib Axes 上按真实位姿 (x, y, theta) 绘制 WAM-V 16 双体艇并返回 patch 列表。"""
    from matplotlib.patches import Polygon

    auto_hull, auto_beam, auto_thr = health_tint_color(hull_color, damage=damage, paralyzed=paralyzed)
    c_hull = auto_hull
    c_beam = auto_beam if beam_color is None else beam_color
    c_thr = auto_thr if thruster_color is None else thruster_color
    role_colors = {"hull": c_hull, "beam": c_beam, "platform": c_beam, "thruster": c_thr}

    c, s = math.cos(float(theta)), math.sin(float(theta))
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    center = np.array([float(x), float(y)], dtype=np.float64)
    patches = []
    for part in wamv_parts_body_frame(length * scale, width * scale):
        pts = np.asarray(part["points"], dtype=np.float64) @ rot.T + center
        poly = Polygon(
            pts,
            closed=True,
            facecolor=role_colors[part["role"]],
            edgecolor=edge_color,
            linewidth=0.55 if part["role"] == "hull" else 0.4,
            alpha=alpha,
            zorder=zorder + 0.1 * float(part["z"]),
        )
        ax.add_patch(poly)
        patches.append(poly)
    return patches


def wamv_json_spec(length: float = 5.0, width: float = 2.5) -> list[dict[str, Any]]:
    """导出供 HTML5 Canvas 直接渲染的精简 WAM-V 16 局部几何部件数组。"""
    out = []
    for part in wamv_parts_body_frame(length, width):
        out.append(
            {
                "role": part["role"],
                "pts": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in part["points"]],
            }
        )
    return out
