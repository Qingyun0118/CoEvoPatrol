"""从同场重放记录渲染论文补充视频。所有模型推理均在 replay.py 运行。"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cairocffi as cairo
import numpy as np
from PIL import Image

from Visualization.wamv_geometry import health_tint_color, wamv_parts_body_frame

W, H, FPS = 1920, 1080, 30
NAVY, MID, LINE, WHITE = "122940", "486079", "C6D4DF", "FFFFFF"
BLUE, GREEN, PURPLE, ORANGE = "1D60AA", "187049", "684392", "BC541D"
STAGES = ("Initial", "Policy updated", "Co-evolved")
INKS = ("536981", "A44B13", "106AAB")
CHAPTERS = (
    (0, ""),
    (5, "Framework"),
    (15, "Policy update"),
    (27, "Route update"),
    (40, "SafeStep"),
    (51, "Patrol"),
    (82, "Results"),
)
PARTS = wamv_parts_body_frame()
FONT = "Times New Roman"


def unit(x):
    return max(0.0, min(1.0, x))


def ease(x):
    x = unit(x)
    return x * x * (3 - 2 * x)


@lru_cache(maxsize=192)
def rgb(color):
    return tuple(b / 255 for b in bytes.fromhex(color.lstrip("#")))


def arc_path(pts, f):
    """沿折线按弧长逐渐显示，保留已走过的每一个原始顶点。"""
    pts = np.asarray(pts)
    if f >= 1 or len(pts) < 2:
        return pts
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = d[-1] * unit(f)
    k = np.searchsorted(d, s, side="right")
    return np.vstack([pts[:k], [np.interp(s, d, p) for p in pts.T]])


class Canvas:
    """使用屏幕像素绘制文字与矢量图层，文字坐标为垂直中心。"""

    def __init__(self):
        self.surface = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        self.c = cairo.Context(self.surface)
        self.c.set_line_join(cairo.LINE_JOIN_ROUND)
        self.c.set_line_cap(cairo.LINE_CAP_ROUND)
        self.color(WHITE)
        self.c.paint()
        self.c.set_font_options(self.font_options())

    @staticmethod
    def font_options():
        opt = cairo.FontOptions()
        opt.set_hint_style(cairo.HINT_STYLE_NONE)
        opt.set_hint_metrics(cairo.HINT_METRICS_OFF)
        return opt

    def color(self, col, alpha=1):
        self.c.set_source_rgba(*rgb(col), unit(alpha))

    def text(self, x, y, s, size, col=NAVY, *, bold=False, align=0.0, a=1.0, halo=0, italic=False):
        if a <= 0:
            return
        c = self.c
        c.select_font_face(FONT, int(italic), int(bold))
        c.set_font_size(size)
        bx, _, w, _, _, _ = c.text_extents(s)
        x -= w * align + bx
        y += size * 0.32
        c.move_to(x, y)
        if halo:
            c.text_path(s)
            self.color(WHITE, a)
            c.set_line_width(halo)
            c.stroke()
            c.move_to(x, y)
        self.color(col, a)
        c.show_text(s)
        c.new_path()

    def line(self, pts, col, width=2, a=1.0, dash=(), offset=0.0):
        if a <= 0 or len(pts) < 2:
            return
        c = self.c
        self.color(col, a)
        c.set_line_width(width)
        if dash:
            c.set_dash(dash, offset)
        c.move_to(*pts[0])
        for p in pts[1:]:
            c.line_to(*p)
        c.stroke()
        if dash:
            c.set_dash([])

    def poly(self, pts, col, a=1.0, border=None, width=1):
        c = self.c
        c.move_to(*pts[0])
        for pt in pts[1:]:
            c.line_to(*pt)
        c.close_path()
        self.color(col, a)
        if border:
            c.fill_preserve()
            self.color(border, a)
            c.set_line_width(width)
            c.stroke()
        else:
            c.fill()

    def rect(self, x, y, w, h, col, a=1):
        self.c.rectangle(x, y, w, h)
        self.color(col, a)
        self.c.fill()

    def dot(self, x, y, r, col, a=1.0, width=0, dash=()):
        c = self.c
        c.arc(x, y, r, 0, 2 * math.pi)
        self.color(col, a)
        if width:
            c.set_line_width(width)
            c.set_dash(dash)
            c.stroke()
            c.set_dash([])
        else:
            c.fill()

    def arrow(self, p, q, col, width=3, tip=12, a=1):
        x, y = q
        v = math.atan2(y - p[1], x - p[0])
        dx, dy = math.cos(v) * tip, math.sin(v) * tip
        self.line([p, (x - dx * 0.66, y - dy * 0.66)], col, width, a)
        self.poly(
            [
                q,
                (x - dx + 0.48 * dy, y - dy - 0.48 * dx),
                (x - 0.78 * dx, y - 0.78 * dy),
                (x - dx - 0.48 * dy, y - dy + 0.48 * dx),
            ],
            col,
            a,
        )

    def star(self, x, y, r, col, a=1):
        pts = [
            (
                x + (r if k % 2 == 0 else r * 0.44) * math.sin(k * math.pi / 5),
                y - (r if k % 2 == 0 else r * 0.44) * math.cos(k * math.pi / 5),
            )
            for k in range(10)
        ]
        self.poly(pts, col, a, WHITE, 1.4)

    def vessel(self, x, y, th, length, col, damage=0.0, a=1.0):
        """使用项目 WAM-V 16 的艇体坐标和健康度配色。"""
        scale = length / 5.0
        colors = health_tint_color(col, damage)
        fill = dict(hull=colors[0], beam=colors[1], thruster=colors[2], platform=colors[1])
        u, v = math.cos(th) * scale, math.sin(th) * scale
        for part in PARTS:
            pts = [(x + u * i - v * j, y - v * i - u * j) for i, j in part["points"]]
            self.poly(pts, fill[part["role"]], a, NAVY, min(2.0, length * 0.022))
        self.dot(x, y, length * 0.076, WHITE, a)
        self.dot(x, y, length * 0.043, "F6C75C", a)


def prepare(path):
    """将时序转为只读数组，便于逐帧按同一仿真时钟插值。"""
    global data, runs, wps, home, r0, r1, last_t
    data = json.loads(Path(path).read_text())
    runs = data["runs"]
    wps = np.array(data["waypoints"])
    home = np.array(data["start"])
    for run in runs:
        ss = run["steps"]
        run["ts"] = np.array([s["t"] for s in ss])
        run["xy"] = np.array([[s["x"], s["y"]] for s in ss])
        run["theta"] = np.unwrap([s["th"] for s in ss])
        for key in ("opos", "bg", "vtx", "pl", "ec", "dmg"):
            run[key] = np.array([s[key] for s in ss])
    r0, r1 = [runs[i]["decisions"][0] for i in (0, 2)]
    last_t = max(r["ts"][-1] for r in runs)


def sample(run, t):
    ts = run["ts"]
    i = max(0, np.searchsorted(ts, t, side="right") - 1)
    j = min(i + 1, len(ts) - 1)
    f = unit((t - ts[i]) / max(1e-7, ts[j] - ts[i]))
    s = dict(run["steps"][i], index=i)
    for k in ("xy", "theta", "opos", "vtx", "bg", "pl", "ec", "dmg"):
        s[k] = (1 - f) * run[k][i] + f * run[k][j]
    return s


def currents(pts, s):
    """叠加背景流与漂移 Rankine 涡旋，方向与环境的世界坐标相同。"""
    d = pts[:, None, :] - s["vtx"][None, :, :2]
    coef = s["vtx"][:, 2] / np.maximum(np.sum(d * d, axis=2), s["vtx"][:, 3] ** 2)
    return s["bg"] + (d[:, :, ::-1] * coef[:, :, None]).sum(axis=1) * [-1, 1]


class Chart:
    """等比例海图。裁切仅作用于画面，艇首方向与仿真时刻由重放数据确定。"""

    def __init__(self, b, left, top, width, height=None, *, world_x=0.0, world_y=0.0, span=200.0):
        self.b, self.x, self.y = b, left, top
        self.w, self.h = width, height or width
        self.z = width / span
        self.origin = np.array([left - world_x * self.z, self.y + self.h + world_y * self.z])
        self.scale = np.array([self.z, -self.z])
        self.box = left, top, width, self.h
        b.c.save()
        b.c.rectangle(*self.box)
        b.c.clip()
        b.rect(*self.box, "F0F8FC")

    def xy(self, points):
        return self.origin + points * self.scale

    def finish(self):
        self.b.c.restore()
        x, y, w, h = self.box
        self.b.line([(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)], "9BB4C8", 1.6)

    def ocean(self, s, n=14):
        b = self.b
        x, y, w, h = self.box
        for i in range(0, 201, 50):
            u, v = self.xy(np.array([i, i]))
            b.line([(x, v), (x + w, v)], "CFDFEB", 1.1)
            b.line([(u, y), (u, y + h)], "CFDFEB", 1.1)
        # 短流线只反映当前帧局部流向，水流越快箭头越长。
        pitch = w / n
        grid = np.mgrid[x + pitch * 0.5 : x + w : pitch, y + pitch * 0.5 : y + h : pitch].reshape(2, -1).T
        points = (grid - self.origin) / self.scale
        dv = currents(points, s)
        mag = np.linalg.norm(dv, axis=1)[:, None]
        v = (dv / (0.82 + mag)) * pitch * [1.05, -1.05]
        for p, dp in zip(grid.tolist(), v.tolist()):
            u, v0 = dp
            if u * u + v0 * v0 < 10:
                continue
            b.arrow(
                (p[0] - u * 0.5, p[1] - v0 * 0.5),
                (p[0] + u * 0.5, p[1] + v0 * 0.5),
                "6F9EC0",
                1.6,
                min(7, math.hypot(u, v0) * 0.48),
                0.64,
            )
        for (cx, cy), meta in zip(self.xy(s["opos"]), data["obs_meta"]):
            rad = self.z * meta["r"]
            if meta["drifting"]:
                b.dot(cx, cy, rad, "F0A58B", 0.9)
                b.dot(cx, cy, rad, "B8593F", 1, 1.5)
            else:
                b.dot(cx, cy, rad, "667989")
                b.dot(cx, cy, rad, "3F576D", 1, 1.5)
            b.dot(cx - rad * 0.19, cy - rad * 0.23, rad * 0.37, WHITE, 0.18)

    def marks(self, mask=0, tgt=-2, pulse=0, names=True, show_base=True):
        b = self.b
        for i, (x, y) in enumerate(self.xy(wps)):
            visited = bool(mask & (1 << i))
            r = self.z * data["visit_r"]
            if i == tgt:
                b.dot(x, y, r + 11 + pulse * 13, GREEN, 0.74 * (1 - pulse), 2.8)
                b.dot(x, y, r + 6, "FFF0B0", 0.84)
            if visited:
                b.dot(x, y, r + 3, "BCE9CC", 0.9)
            b.dot(x, y, r, "208451", 1, 1.8, (3, 3))
            b.star(x, y, min(r * 0.93, 12), GREEN if visited else "15A255")
            if names:
                dx = -r - 12 if x > self.x + self.w - 53 else r + 12
                b.text(
                    x + dx,
                    y - 8,
                    str(i + 1),
                    25 if self.w < 650 else 28,
                    GREEN,
                    bold=True,
                    align=0.5,
                    halo=5,
                )
        if show_base:
            x, y = self.xy(home)
            b.dot(x, y, self.z * data["visit_r"], GREEN, 1, 1.7, (3, 3))
            b.star(x, y, 11, GREEN)

    def track(self, run, s, col, a=1.0, dash=(), boat=True, width=4.5):
        b = self.b
        pts = self.xy(np.vstack([run["xy"][: s["index"] + 1], s["xy"]]))
        b.line(pts, WHITE, width + 3, 0.91 * a, dash)
        b.line(pts, col, width, a, dash)
        if boat:
            x, y = pts[-1]
            b.dot(x, y, 19, WHITE, 0.9 * a)
            b.dot(x, y, 19, col, a, 1.7)
            b.vessel(x, y, s["theta"], 32, col, s["dmg"], a)

    def plan(self, decision, col, t, f=1, a=1):
        pts = self.xy(np.vstack([home, wps[decision["planned_tour"]], home]))
        route = arc_path(pts, f)
        self.b.line(route, WHITE, 6, a)
        self.b.line(route, col, 3.8, a, (10, 9), -t * 15)
        for p, q in zip(route[:-1], route[1:]):
            if np.linalg.norm(q - p) > 38:
                self.b.arrow(p * 0.55 + q * 0.45, p * 0.46 + q * 0.54, col, 3, 14, a)


def labels(b, x, y):
    b.star(x, y, 14, GREEN)
    b.text(x + 23, y, "Waypoint", 26)
    b.dot(x + 174, y, 11, "667989")
    b.text(x + 198, y, "Reef", 26)
    b.dot(x + 299, y, 11, "F0A58B")
    b.text(x + 323, y, "Drifting obstacle", 26)
    b.arrow((x + 542, y + 6), (x + 579, y - 6), "5591BC", 3, 12)
    b.text(x + 593, y, "Current", 26)


def header(b, t, chapter):
    b.text(64, 49, "CoEvoPatrol", 40, NAVY, bold=True)
    b.line([(310, 30), (310, 67)], LINE, 2)
    b.text(335, 51, "Supplementary video", 29, MID, italic=True)
    b.line([(64, 88), (1856, 88)], LINE, 1.6)
    for j, (start, name) in enumerate(CHAPTERS[1:], 1):
        x = (0, 777, 988, 1198, 1395, 1570, 1740)[j]
        b.text(x, 51, name, 28, BLUE if j == chapter else MID, bold=j == chapter, align=0.5)
        if j == chapter:
            b.rect(x - 77, 85, 154, 5, BLUE)
    for k, (s, _) in enumerate(CHAPTERS[1:], 1):
        end = CHAPTERS[k + 1][0] if k < 6 else 90
        x = 64 + 21 * (s - 5)
        width = (end - s) * 21 - 6
        b.rect(x, 1053, width, 5, "DFE9F0")
        b.rect(x, 1053, width * unit((t - s) / (end - s)), 5, BLUE)


def subtitle(b, t, cues):
    for i, (s, line) in enumerate(cues):
        if t >= s and (i == len(cues) - 1 or t < cues[i + 1][0]):
            alpha = ease((t - s) / 0.28)
            if i < len(cues) - 1:
                alpha *= ease((cues[i + 1][0] - t) / 0.25)
            b.text(960, 998, line, 36, NAVY, align=0.5, italic=True, a=alpha)


def map_panel(b):
    return Chart(b, 76, 121, 782)


def map_key(b):
    labels(b, 117, 936)


def timeline(b, x, y, width, decision, col, p):
    """巡回序列按图中航点编号显示，首尾都是基地。"""
    nodes = ["B"] + [str(i + 1) for i in decision["planned_tour"]] + ["B"]
    step = width / (len(nodes) - 1)
    for j, num in enumerate(nodes):
        a = ease((p * 11 - j) / 1.3)
        if j:
            b.arrow((x + step * (j - 1) + 25, y), (x + step * j - 25, y), MID, 2.4, 10, a)
        xj = x + step * j
        ink = col if j == 1 else NAVY if num == "B" else "E9F1F8"
        b.dot(xj, y, 22, ink, a)
        b.text(xj, y, num, 27, WHITE if j == 1 or num == "B" else NAVY, bold=True, align=0.5, a=a)


def cover(b, t):
    # 片头沿真实完整航迹逐段描绘，作为案例预览。
    b.rect(78, 193, 98, 5, BLUE)
    b.text(78, 152, "SUPPLEMENTARY VIDEO", 28, BLUE, bold=True)
    b.text(72, 332, "CoEvoPatrol", 122, bold=True)
    b.text(79, 473, "Decision–control co-evolution", 55)
    b.text(79, 543, "for multi-waypoint USV patrol", 55)
    b.line([(79, 653), (901, 653)], LINE)
    b.text(80, 723, "One vessel. Eight waypoints.", 42, NAVY, bold=True)
    b.text(80, 783, "Three stages of a single training round.", 38, MID)
    b.text(80, 931, "WAM-V 16    /    Dynamic ocean    /    200 × 200 m", 31, BLUE, italic=True)
    run = runs[2]
    tau = run["ts"][-1] * ease(t / 4.6)
    s = sample(run, tau)
    ch = Chart(b, 985, 92, 861)
    ch.ocean(s, 16)
    ch.track(run, s, BLUE, width=6, boat=False)
    ch.marks(s["vmask"])
    x, y = ch.xy(s["xy"])
    b.dot(x, y, 24, WHITE, 0.92)
    b.vessel(x, y, s["theta"], 45, BLUE)
    ch.finish()
    b.text(1415, 998, "Co-evolved patrol   ·   Simulation preview", 28, MID, italic=True, align=0.5)


def loop_arrow(b, x, y1, y2, sign, col, t):
    inner = x + sign * 62
    mid = (y1 + y2) / 2
    arc = np.linspace(0, math.pi, 76)
    path = [(inner - sign * 62 * math.sin(a), mid + (y1 - mid) * math.cos(a)) for a in arc]
    b.line(path, col, 5, 0.78)
    b.arrow(path[-5], (inner + sign * 6, y2), col, 5, 17)
    p = (t / 3.2) % 1
    b.dot(*path[int(p * 74)], 8, col)
    b.dot(*path[int(p * 74)], 3, WHITE)


def framework(b, t):
    s = sample(runs[0], 0)
    ch = map_panel(b)
    ch.ocean(s)
    # 每个候选用八条预测轨迹在世界坐标系中的逐点均值表示。
    p = ease((t - 4) / 2.5)
    for j, cand in enumerate(r0["candidates"]):
        f = (t - 0.16 * j) / 2.3
        if f > 0:
            pts = np.mean(cand["samples"], axis=0)
            ch.b.line(arc_path(ch.xy(pts), f), BLUE, 3, (1 - p) * 0.76)
    ch.plan(r0, GREEN, t, ease((t - 4) / 3.3), ease((t - 4) / 0.5))
    ch.marks(0, 3 if p > 0.15 else -2, t % 1.5 / 1.5)
    b.vessel(*ch.xy(home), s["theta"], 36, BLUE)
    ch.finish()
    map_key(b)
    b.text(953, 155, "CoEvoLoop", 62, bold=True)
    b.text(955, 220, "Planning guides training. Execution updates the model.", 32, MID)
    for i, (name, desc, c, bg) in enumerate(
        [
            ("CapRoute", "Choose a patrol order", GREEN, "E7F3E8"),
            ("CapFlow", "Predict segment outcomes", BLUE, "E4F1FB"),
            ("TD3 + SafeStep", "Check and apply actions", PURPLE, "F0ECF7"),
        ]
    ):
        y = 326 + i * 153
        active = i == (1 if t < 4 else 0 if t < 7.5 else 2)
        b.rect(1038, y - 54, 724, 108, bg)
        b.rect(1038, y - 54, 8, 108, c, 1 if active else 0.43)
        b.text(1074, y, name, 47, c, bold=True)
        b.text(1724, y, desc, 32, NAVY, align=1)
        if active:
            b.rect(1046, y + 51, 716, 3, c)
    b.arrow((1400, 416), (1400, 389), BLUE, 3, 12)
    loop_arrow(b, 962, 632, 479, 1, BLUE, t)
    loop_arrow(b, 1838, 326, 632, -1, ORANGE, t + 1.5)
    b.text(955, 733, "Update CapFlow", 30, BLUE, bold=True)
    b.text(1842, 733, "Fine-tune TD3", 30, ORANGE, bold=True, align=1)
    b.line([(955, 784), (1844, 784)], LINE)
    if t < 4:
        b.text(955, 829, "CapFlow predictions", 33, BLUE, bold=True)
        b.text(955, 902, "Each blue line averages eight sampled trajectories.", 32, MID)
    else:
        b.text(955, 829, "Initial plan", 33, NAVY, bold=True)
        b.text(1844, 829, "Dashed lines show visit order.  B = base.", 26, MID, align=1)
    timeline(b, 979, 902, 840, r0, GREEN, ease((t - 4) / 3.3))
    subtitle(
        b,
        t,
        [
            (0, "CapFlow samples possible trajectories for each candidate waypoint."),
            (4, "CapRoute weighs execution costs and risks across the whole patrol."),
            (7.5, "The controller receives one waypoint at a time. SafeStep checks each action."),
        ],
    )


def policy(b, t):
    b.text(76, 157, "How does the updated controller sail the same leg?", 54, bold=True)
    b.text(1843, 158, "Decision to control", 34, ORANGE, italic=True, align=1)
    # 以原始世界坐标放大首段，途中进入 5 号点也计为已访问。
    hit = runs[1]["visit_times"]["4"]
    tau = float(np.interp(t, [0, 5.5, 7.8, 11, 12], [12, hit, hit, 32, 32]))
    a, d = [sample(run, tau) for run in runs[:2]]
    ch = Chart(b, 76, 237, 1130, 610, world_x=28, world_y=0, span=75)
    ch.ocean(a, 14)
    x, y = ch.xy(wps[4])
    b.dot(x, y, ch.z * 3, "B8E5CE", 0.48)
    ch.marks(names=False, show_base=False)
    b.text(x, y + 78, "Waypoint 5", 32, GREEN, bold=True, align=0.5, halo=6)
    b.text(x, y + 117, "3 m visit radius", 27, GREEN, align=0.5, halo=5)
    b.arrow((928, 299), (1142, 299), GREEN, 3.6, 16)
    b.text(1032, 269, "To waypoint 4", 29, GREEN, align=0.5, bold=True, halo=4)
    for j, s in enumerate([a, d]):
        ch.track(runs[j], s, INKS[j], dash=(11, 8) if j == 0 else (), boat=False, width=5.5)
    if 5.5 <= t < 8:
        b.dot(x, y, 46 + 26 * ((t - 5.5) % 1.25), GREEN, 1 - ((t - 5.5) % 1.25) / 1.25, 3)
    for j, s in enumerate([a, d]):
        b.vessel(*ch.xy(s["xy"]), s["theta"], 5 * ch.z, INKS[j])
    ch.finish()
    b.text(76, 902, "First leg   /   Same initial plan and sea state", 32, MID)
    b.text(1206, 902, f"{tau:05.2f} s", 33, align=1, bold=True)
    b.text(1294, 264, "CapFlow fixed", 44, BLUE, bold=True)
    b.text(1294, 326, "Both policies target waypoint 4.", 31, MID)
    for j, s in enumerate((a, d)):
        y0 = 435 + 203 * j
        b.line([(1295, y0), (1360, y0)], INKS[j], 6, 1, (10, 8) if j == 0 else ())
        b.text(1385, y0, "Initial TD3" if not j else "Fine-tuned TD3", 37, INKS[j], bold=True)
        b.text(1295, y0 + 61, "Distance to waypoint 5", 29, MID)
        b.text(1835, y0 + 61, f"{np.linalg.norm(wps[4] - s['xy']):.2f} m", 35, INKS[j], bold=True, align=1)
        b.line([(1295, y0 + 120), (1835, y0 + 120)], LINE)
    if t >= 5.5:
        b.text(1295, 853, "Waypoint 5 visited en route", 36, GREEN, bold=True, a=ease((t - 5.5) * 2.5))
        b.text(1295, 904, f"First entry at {hit:.2f} s", 30, MID, a=ease((t - 5.5) * 2.5))
    subtitle(
        b,
        t,
        [
            (0, "CapRoute sets the sequence of legs that TD3 encounters during fine-tuning."),
            (5.5, "The updated policy passes through waypoint 5 on its way to waypoint 4."),
        ],
    )


def matrix(b, decision, x, y):
    # 第 0 行为基地出发，最后一列为返航。对角与非法转移留白。
    step = 36
    b.text(x + 4, y - 71, "Segment costs", 32, NAVY, bold=True)
    for j in range(9):
        b.text(x + step * (j + 0.5), y - 21, "B" if j == 8 else str(j + 1), 22, MID, align=0.5)
        b.text(x - 21, y + step * (j + 0.5), "B" if j == 0 else str(j), 22, MID, align=0.5)
    for i, row in enumerate(decision["matrix"][:-1]):
        for j, cost in enumerate(row[1:]):
            if i == j + 1 or cost >= 1e8:
                continue
            b.rect(x + j * step, y + i * step, step - 2, step - 2, BLUE, 0.1 + 0.89 * unit(cost / 5))
            if i == 0 and j == decision["chosen"]:
                b.dot(x + (j + 0.5) * step - 1, y + step / 2 - 1, 10, WHITE)
                b.dot(x + (j + 0.5) * step - 1, y + step / 2 - 1, 7, GREEN)
    b.text(x, y + 357, "Low", 23, MID)
    for j in range(19):
        b.rect(x + 56 + 10 * j, y + 349, 10, 16, BLUE, 0.1 + j * 0.049)
    b.text(x + 265, y + 357, "High", 23, MID)


def planning(b, t):
    s = sample(runs[0], 0)
    ch = map_panel(b)
    ch.ocean(s)
    change = ease((t - 5.4) / 0.8)
    if change < 1:
        ch.plan(r0, INKS[0], t, a=1 - change)
    if change > 0:
        ch.plan(r1, BLUE, t, ease((t - 5.4) / 3.4), change)
    decision = r1 if t >= 5.8 else r0
    ch.marks(0, decision["chosen"], t % 1.4 / 1.4)
    b.vessel(*ch.xy(home), s["theta"], 36, BLUE)
    ch.finish()
    map_key(b)
    b.text(937, 150, "Which waypoint comes first?", 54, bold=True)
    b.text(938, 219, "Control to decision", 33, BLUE, italic=True)
    b.text(1839, 219, "Same TD3 policy and start state", 30, MID, align=1)
    b.line([(938, 268), (1845, 268)], LINE)
    matrix(b, decision, 968, 398)
    b.text(1362, 327, "Tour cost by first waypoint", 32, bold=True)
    b.text(1362, 379, "First", 27, MID)
    b.text(1657, 379, "Initial", 27, MID, align=1)
    b.text(1825, 379, "Updated", 27, BLUE, align=1)
    for j, wp in enumerate([3, 4, 6]):
        y = 452 + j * 83
        b.text(1362, y, f"WP {wp + 1}", 33, bold=True)
        for k, (dec, x) in enumerate([(r0, 1659), (r1, 1825)]):
            a = 1 if k == 0 else change
            if k == 1 and a < 1:
                b.text(x, y, "—", 35, MID, align=1, a=1 - a)
            cost = next(item["tour_cost"] for item in dec["candidates"] if item["wp"] == wp)
            chosen = wp == dec["chosen"]
            if chosen:
                b.rect(x - 121, y - 30, 145, 60, "E1F0E6", a)
            b.text(x, y, f"{cost:.2f}", 37, GREEN if chosen else NAVY, align=1, bold=chosen, a=a)
    b.text(1362, 716, "Lower is better. Three of eight options shown.", 25, MID)
    b.text(1362, 755, "B = base. Each tour includes the return leg.", 25, MID)
    b.line([(938, 800), (1845, 800)], LINE)
    b.text(938, 843, ("Updated" if change > 0.5 else "Initial") + " CapFlow", 36, BLUE, bold=True)
    b.text(1843, 843, f"First target    {decision['chosen'] + 1}", 36, GREEN, align=1, bold=True)
    timeline(b, 963, 915, 856, decision, GREEN, 1 if t < 5.8 else ease((t - 5.8) / 3.0))
    subtitle(
        b,
        t,
        [
            (0, "The initial model favors a tour starting at waypoint 4."),
            (
                3.5,
                "Training updates CapFlow using 10,000 new segments from the fine-tuned policy and earlier data.",
            ),
            (8.1, "With the same controller, the updated model leads CapRoute to choose waypoint 7."),
        ],
    )


def safety(b, t):
    run = runs[1]
    fan = run["rh_fans"]["432"]
    s = sample(run, 216)
    nominal, chosen = fan["cands"][0], fan["cands"][fan["selected_id"]]
    # 干预特写以局部传感器为准。描出预测终点处的障碍净空范围。
    b.text(74, 153, "SafeStep checks a proposed action", 54, bold=True)
    b.text(1845, 154, "Policy updated   /   Return leg   /   216.0 s", 31, PURPLE, align=1, italic=True)
    chart = Chart(b, 76, 218, 955, 700, world_x=14.5, world_y=53.6, span=19.8)
    for m in np.arange(15, 35, 2.5):
        xx = chart.xy(np.array([m, 0]))[0]
        b.line([(xx, 218), (xx, 918)], "DBE8F0", 1.4)
    for m in np.arange(55, 68, 2.5):
        yy = chart.xy(np.array([0, m]))[1]
        b.line([(76, yy), (1031, yy)], "DBE8F0", 1.4)
    ox, oy, rad, vx, vy = fan["sobs"][0]
    radius = min(rad * 1.25, max(rad, math.hypot(ox - s["x"], oy - s["y"]) - data["boat_r"] - 0.05))
    horizon = 2 * ease((t - 0.55) / 2.45)
    cx, cy = chart.xy(np.array([ox + horizon * vx, oy + horizon * vy]))
    br = data["boat_r"]
    b.dot(cx, cy, (radius + br + 1.2) * chart.z, "F6E9D4", 0.56)
    b.dot(cx, cy, (radius + br + 1.2) * chart.z, "BB8437", 0.94, 3, (9, 9))
    b.dot(cx, cy, (radius + br) * chart.z, "F9D2C4", 0.58)
    b.dot(cx, cy, (radius + br) * chart.z, "CB7860", 0.9, 2)
    b.dot(cx, cy, radius * chart.z, "E6977D", 0.92)
    b.dot(cx, cy, radius * chart.z, "9E4B35", 1, 2)
    b.text(cx, cy - 48, "Drifting obstacle", 34, "6B2D21", align=0.5, bold=True)
    b.text(cx, cy + 1, "Model estimate", 28, "6B2D21", align=0.5)
    b.rect(93, 234, 467, 220, "F0F8FC")
    b.text(110, 274, "Predicted vessel center", 34, NAVY, bold=True)
    b.text(110, 326, f"{horizon:.1f} s look-ahead", 29, MID)
    b.line([(110, 376), (167, 376)], "BB8437", 3, 1, (9, 7))
    b.text(183, 376, "1.20 m clearance boundary", 27, "855521")
    b.line([(110, 424), (167, 424)], "CB7860", 3)
    b.text(183, 424, "Contact boundary", 27, "883A28")
    show_fan = ease((t - 3.25) / 1.9)
    show_pick = ease((t - 5.95) / 1.12)
    for cand in fan["cands"][1:]:
        path = chart.xy(np.asarray(cand["pts"]))
        b.line(arc_path(path, show_fan), PURPLE, 3.4, show_fan * (0.64 - 0.32 * show_pick))
    for k, (cand, col) in enumerate([(nominal, "BA402C"), (chosen, GREEN)]):
        path = chart.xy(np.asarray(cand["pts"]))
        a = show_pick if k else unit(horizon * 3)
        part = (
            arc_path(path, show_pick)
            if k
            else np.array(
                [
                    [np.interp(tp, np.arange(len(path)) * 0.25, axis) for axis in path.T]
                    for tp in [*np.arange(0, horizon, 0.25), horizon]
                ]
            )
        )
        b.line(part, WHITE, 10, a)
        b.line(part, col, 6.4, a)
        b.dot(*part[-1], 8, col, a)
        x, y = path[-1]
        label_a = ease((a - 0.75) * 4) if k else ease((t - 2.73) * 4)
        b.line([(x + 9, y), (x + 36, y)], col, 2.5, label_a)
        b.text(x + 49, y, "Selected" if k else "Nominal", 30, col, bold=True, halo=5, a=label_a)
    x, y = chart.xy(s["xy"])
    b.vessel(x, y, s["theta"], 91, PURPLE)
    b.text(x + 59, y - 16, "Now", 27, MID)
    b.line([(854, 867), (854 + 2 * chart.z, 867)], MID, 4)
    b.text(903, 833, "2 m", 26, MID, align=0.5)
    chart.finish()
    b.text(1101, 261, "WAM-V model rollout", 45, PURPLE, bold=True)
    b.text(1101, 327, "Four steps ahead    /    0.50 s per control step", 30, MID)
    b.line([(1100, 380), (1841, 380)], LINE)
    b.text(1101, 435, "Predicted minimum clearance", 37, bold=True)
    for j, (name, cand, col) in enumerate(
        [("Nominal TD3", nominal, "BA402C"), ("Selected action", chosen, GREEN)]
    ):
        cy = 524 + j * 128
        a = show_pick if j else ease((t - 2.6) / 0.6)
        b.text(1102, cy, name, 32, col, bold=True, a=0.6 + 0.4 * a)
        b.text(1835, cy, f"{cand['min_clr']:.2f} m", 37, col, align=1, bold=True, a=a)
        b.rect(1102, cy + 39, 731, 15, "E7EEF4")
        b.rect(1102, cy + 39, 731 * cand["min_clr"] * 0.5 * a, 15, col)
    b.line([(1540, 548), (1540, 730)], NAVY, 2, 0.76, (6, 6))
    b.text(1540, 761, "1.20 m threshold", 27, MID, align=0.5)
    b.text(1101, 839, "13 candidate actions", 35, PURPLE, bold=True, a=show_fan)
    b.text(1101, 894, "Reduce thrust on both sides for one step.", 31, NAVY, a=show_pick)
    subtitle(
        b,
        t,
        [
            (0, "On the return leg, TD3 proposes an action that leaves little clearance."),
            (3.3, "SafeStep compares the nominal action with twelve alternatives."),
            (6.8, "The controller applies only the first action and checks again at the next step."),
        ],
    )


def race(b, t):
    """三个视窗用同一个仿真时钟；到达基地后仅冻结艇位和累计量。"""
    elapsed = min(last_t, max(0.0, (t - 0.6) * 10))
    scene = sample(runs[0], elapsed)
    results = t >= 31
    for j, (run, col) in enumerate(zip(runs, INKS)):
        cx = 340 + 620 * j
        s = sample(run, elapsed)
        ended = elapsed >= run["ts"][-1]
        b.text(cx, 144, STAGES[j], 46, col, align=0.5, bold=True)
        b.text(
            cx,
            197,
            (
                "Initial TD3   ·   Initial CapFlow",
                "Updated TD3   ·   Initial CapFlow",
                "Updated TD3   ·   Updated CapFlow",
            )[j],
            27,
            MID,
            align=0.5,
        )
        ch = Chart(b, cx - 268, 236, 536)
        ch.ocean(scene, n=11)
        if not ended:
            wp = home if s["tgt"] < 0 else wps[s["tgt"]]
            b.line(ch.xy(np.array([s["xy"], wp])), col, 2, 0.7, (4, 7), -t * 12)
        ch.track(run, s, col, width=4, boat=False)
        ch.marks(s["vmask"], -2 if ended else s["tgt"], (t % 1.4) / 1.4)
        x, y = ch.xy(s["xy"])
        b.dot(x, y, 16, WHITE, 0.91)
        b.vessel(x, y, s["theta"], 30, col, s["dmg"])
        if not ended and any(0 <= elapsed - step * 0.5 < 2.5 for step in run["intervention_steps"]):
            b.dot(x, y, 19, PURPLE, 0.85, 3.5)
        ch.finish()
        if not results:
            target = "Return to base" if s["tgt"] < 0 else f"Target   {s['tgt'] + 1}"
            b.text(cx - 264, 813, "Returned" if ended else target, 30, GREEN if ended else col, bold=True)
            b.text(cx + 264, 813, f"{s['vmask'].bit_count()} / 8 visited", 29, MID, align=1)
        else:
            summ = run["summary"]
            b.text(cx - 264, 812, f"Min. obstacle gap   {summ['min_clearance']:.2f} m", 26, MID)
            b.text(cx + 264, 812, f"Wall contacts   {summ['wall_collisions']}", 26, MID, align=1)
        b.line([(cx - 266, 846), (cx + 266, 846)], LINE)
        for k, (stat, v) in enumerate(
            [
                ("Time", f"{min(elapsed, run['ts'][-1]):.1f} s"),
                ("Length", f"{s['pl']:.1f} m"),
                ("Effort", f"{s['ec'] / 1000:.1f} kN·s"),
            ]
        ):
            tx = cx + 174 * (k - 1)
            b.text(tx, 876, stat, 25, MID, align=0.5)
            b.text(tx, 920, v, 31, col, align=0.5, bold=True)
    if results:
        dt = runs[0]["ts"][-1] - runs[2]["ts"][-1]
        subtitle(
            b,
            t,
            [
                (
                    31,
                    f"All three runs returned. In this scene the co-evolved pair finished {dt:.1f} s before the initial pair.",
                ),
                (
                    35,
                    "The policy-only update gave the shortest track. The co-evolved pair kept the most clearance.",
                ),
            ],
        )
    else:
        subtitle(
            b,
            t,
            [
                (
                    0,
                    "All three runs share the same ocean, initial state and SafeStep settings. Playback is 10×.",
                ),
                (6, "The two runs on the left share the initial planner. Only the controller changes."),
                (12, "The middle and right runs share the updated controller. Only CapFlow changes."),
                (18, "Each vessel replans on arrival. The dotted line points to its current target."),
                (24, "The co-evolved pair returns first. The other two vessels finish on the same clock."),
            ],
        )


def frame(time):
    b = Canvas()
    k = max(i for i, (start, _) in enumerate(CHAPTERS) if time >= start)
    if k:
        header(b, time, k)
    (cover, framework, policy, planning, safety, race, race)[k](b, time - CHAPTERS[min(k, 5)][0])
    # 分镜之间短暂淡出，保留顶部导航与时间进度。
    distance = min(abs(time - s) for s, _ in CHAPTERS[1:-1])
    if distance < 0.22:
        b.rect(0, 90 if k else 0, W, 958 if k else H, WHITE, ease(1 - distance / 0.22))
    return b.surface


def encode(job):
    """每个进程只编码一个小段，避免在进程间传递整套原始图像。"""
    start, stop, ffmpeg, out = job
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr0",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-vf",
        "scale=out_color_matrix=bt709",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-y",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for n in range(start, stop):
            surface = frame(n / FPS)
            p.stdin.write(surface.get_data())
        p.stdin.close()
        if p.wait():
            raise RuntimeError(f"视频编码失败，起始帧 {start}")
    return out


def render(args):
    import imageio_ffmpeg

    prepare(args.input)
    if (
        data["seed"] != 200031
        or [r["decisions"][0]["chosen"] for r in runs] != [3, 3, 6]
        or "432" not in runs[1]["rh_fans"]
        or not all(r["summary"]["success"] for r in runs)
    ):
        raise ValueError("本片讲解与场景 200031 配套，请核对重放数据和模型。")
    output = Path(args.output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    poster = frame(64.0)
    Image.frombytes("RGB", (W, H), poster.get_data(), "raw", "BGRX").save(
        output.with_suffix(".jpg"), quality=95, subsampling=0
    )
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(i * FPS, (i + 3) * FPS, ff, Path(tmp) / f"clip{i:02d}.mp4") for i in range(0, 90, 3)]
        with ProcessPoolExecutor(args.jobs, initializer=prepare, initargs=(args.input,)) as pool:
            segments = []
            for path in pool.map(encode, jobs):
                print(path.name, flush=True)
                segments.append(f"file '{path.name}'\n")
        cuts = Path(tmp) / "clips.txt"
        cuts.write_text("".join(segments))
        subprocess.run(
            [
                ff,
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                str(cuts),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                "-metadata",
                "title=CoEvoPatrol | Decision-control co-evolution",
                "-y",
                str(output),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="docs/media/CoEvoPatrol.mp4")
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    render(parser.parse_args())
