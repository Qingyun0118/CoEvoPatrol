"""同一全动态海洋场景中同步对比 方案 B、方案 A 与旧静态零样本基线的轨迹动画与高清终帧图。

特点：
  1. 严格在同一动态场景快照（全向动态背景流 + 漂移涡旋 + 50% 静态岛礁 / 50% 漂流障碍）上按真实仿真时间 t 同步推进三艘无人艇；
  2. 先到达终点的艇在终点停泊定格，其余艇继续航行直至全员完赛，直观展现航程、用时、绕障与轨迹平滑度差异；
  3. 右侧附实时 HUD 指标对比面板（时间 t、状态/访问进度、PL、PT、EC、Sm、动态障碍最小表面净空 MinClr）。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Polygon
import matplotlib.pyplot as plt
import numpy as np

from Decision.distance import DistanceTourSelector
from runtime import build_env, load_checkpoint, project_path, write_json

DEFAULT_MODELS: list[dict[str, Any]] = [
    {
        "key": "scheme_b",
        "label": "Scheme B (Sustained-Cap)",
        "short": "Scheme B",
        "ckpt": "Results/dynamic_v1_pretrain_ablation/scheme_b/pretrain/TD3/pi1_direct/dynamic_pretrain_scheme_b_full/open/seed_0/models/best.pt",
        "color": "#0369a1",
        "edge": "#0c4a6e",
        "ls": "-",
        "lw": 2.8,
        "zorder": 12,
    },
    {
        "key": "scheme_a",
        "label": "Scheme A (2-Stage Curr.)",
        "short": "Scheme A",
        "ckpt": "Results/dynamic_v1_pretrain_ablation/scheme_a/pretrain/TD3/pi1_direct/dynamic_pretrain_scheme_a_full/open/seed_0/models/best.pt",
        "color": "#d97706",
        "edge": "#78350f",
        "ls": "-",
        "lw": 2.2,
        "zorder": 11,
    },
    {
        "key": "old_static",
        "label": "Old Static (0-Shot)",
        "short": "Old Static",
        "ckpt": "Results/decision_pipeline/20261104_140850_184124/training/TD3/pi1_direct/20261104_140850_184124_pretrain/open/seed_0/models/best.pt",
        "color": "#a21caf",
        "edge": "#581c87",
        "ls": "--",
        "lw": 2.0,
        "zorder": 10,
    },
]


def _vessel_polygon(x: float, y: float, theta: float, scale: float = 1.65) -> np.ndarray:
    """构造带清晰船艏指向的五边形船体轮廓（世界坐标，单位 m）。"""
    hl = 2.5 * scale
    hw = 1.25 * scale
    local = np.array(
        [
            [hl * 1.25, 0.0],       # 尖艏
            [hl * 0.25, hw],        # 右舷前
            [-hl, hw * 0.82],       # 右艉
            [-hl, -hw * 0.82],      # 左艉
            [hl * 0.25, -hw],       # 左舷前
        ],
        dtype=np.float64,
    )
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([x, y], dtype=np.float64)


def _rollout_model_trace(
    suite: dict[str, Any],
    case: dict[str, Any],
    model_spec: dict[str, Any],
    *,
    use_distance_tour: bool = False,
) -> dict[str, Any]:
    """在固定动态场景上确定性推演单模型，记录逐控制步与逐子步的完整轨迹与动态净空曲线。"""
    agent, enc, meta = load_checkpoint(project_path(model_spec["ckpt"]), device="cpu")
    env_cfg = copy.deepcopy(suite["env"])
    if case.get("env_overrides"):
        env_cfg.update(case["env_overrides"])
    env = build_env({"task": suite["task"], "env": env_cfg}, suite["task"], scene=case["scene"])
    if use_distance_tour:
        env.target_selector = DistanceTourSelector({"strategy": "distance_tour", "max_exact_waypoints": 8})

    try:
        obs, _ = env.reset(seed=int(case["seed"]))
        dt_sub = float(env.robot.dt)
        boat_r = float(env.robot.r)
        step_times = [0.0]
        step_pl = [0.0]
        step_ec = [0.0]
        step_sm = [0.0]
        step_visited = [0]
        step_coll = [False]
        coll_events: list[tuple[float, float, float]] = []

        done = False
        info: dict[str, Any] = {}
        while not done:
            act = agent.act(enc(obs), deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            t_now = float(info["elapsed_time"])
            step_times.append(t_now)
            step_pl.append(float(info["path_length"]))
            step_ec.append(float(info["energy_proxy"]))
            step_sm.append(float(info["path_smoothness"]))
            step_visited.append(int(info["num_visited"]))
            is_c = bool(info.get("step_collision", False))
            step_coll.append(is_c)
            if is_c:
                coll_events.append((t_now, float(env.robot.x), float(env.robot.y)))
            done = bool(term or trunc)

        traj = np.asarray(env.trajectory, dtype=np.float64)  # (T_sub, 3)
        n_sub = len(traj)
        t_sub = np.arange(n_sub, dtype=np.float64) * dt_sub

        # 逐子步按动态障碍实时位置计算瞬时净空与累计最小净空
        inst_clear = np.full(n_sub, 100.0, dtype=np.float64)
        for k in range(n_sub):
            act_obs = env._active_obstacles(float(t_sub[k]))
            if act_obs:
                pos_k = traj[k, :2]
                clears = [
                    math.hypot(o.x - pos_k[0], o.y - pos_k[1]) - o.radius - boat_r
                    for o in act_obs
                ]
                inst_clear[k] = float(min(clears))
        cum_min_clear = np.minimum.accumulate(inst_clear)

        return {
            **model_spec,
            "best_step": meta.get("global_step"),
            "traj": traj,
            "t_sub": t_sub,
            "cum_min_clear": cum_min_clear,
            "step_times": np.asarray(step_times, dtype=np.float64),
            "step_pl": np.asarray(step_pl, dtype=np.float64),
            "step_ec": np.asarray(step_ec, dtype=np.float64),
            "step_sm": np.asarray(step_sm, dtype=np.float64),
            "step_visited": np.asarray(step_visited, dtype=np.int32),
            "coll_events": coll_events,
            "t_finish": float(info["elapsed_time"]),
            "success": bool(info["success"]),
            "collision": bool(info["collision"]),
            "collision_steps": int(info["collision_steps"]),
            "final_pl": float(info["path_length"]),
            "final_pt": float(info["elapsed_time"]),
            "final_ec": float(info["energy_proxy"]),
            "final_sm": float(info["path_smoothness"]),
            "final_min_clear": float(cum_min_clear[-1]),
            "num_waypoints": int(len(env.waypoints)),
        }
    finally:
        env.close()


def _sample_trace_at_time(run: dict[str, Any], t_val: float, goal_xy: np.ndarray) -> dict[str, Any]:
    """查询单模型在真实仿真时刻 t_val 时的状态与累计指标（已完赛则定格在终点）。"""
    arrived = t_val >= run["t_finish"] - 1e-9
    t_eff = min(float(t_val), run["t_finish"])

    sub_idx = int(np.searchsorted(run["t_sub"], t_eff, side="right")) - 1
    sub_idx = max(0, min(sub_idx, len(run["t_sub"]) - 1))

    st_idx = int(np.searchsorted(run["step_times"], t_eff, side="right")) - 1
    st_idx = max(0, min(st_idx, len(run["step_times"]) - 1))

    xy_now = run["traj"][sub_idx, :2]
    th_now = float(run["traj"][sub_idx, 2])
    dist_goal = float(np.linalg.norm(goal_xy - xy_now))
    recent_colls = [(x, y) for (tc, x, y) in run["coll_events"] if tc <= t_eff + 1e-9]

    return {
        "arrived": arrived and run["success"],
        "timed_out": arrived and (not run["success"]),
        "t_eff": t_eff,
        "sub_idx": sub_idx,
        "x": float(xy_now[0]),
        "y": float(xy_now[1]),
        "theta": th_now,
        "pl": float(run["step_pl"][st_idx]),
        "pt": t_eff,
        "ec": float(run["step_ec"][st_idx]),
        "sm": float(run["step_sm"][st_idx]),
        "visited": int(run["step_visited"][st_idx]),
        "min_clear": float(run["cum_min_clear"][sub_idx]),
        "dist_goal": dist_goal,
        "coll_points": recent_colls,
        "collided_so_far": len(recent_colls) > 0,
    }


def render_comparison_animation(
    suite: dict[str, Any],
    case: dict[str, Any],
    *,
    output_gif: Path,
    output_final_png: Path,
    title: str,
    use_distance_tour: bool = False,
    num_frames: int = 105,
    hold_frames: int = 16,
    fps: int = 12,
    dpi: int = 110,
) -> dict[str, Any]:
    """渲染同场景三轨迹同步动画 GIF 与高清终帧对比 PNG。"""
    runs = [
        _rollout_model_trace(suite, case, spec, use_distance_tour=use_distance_tour)
        for spec in DEFAULT_MODELS
    ]

    t_end = max(r["t_finish"] for r in runs)
    sim_times = np.linspace(0.0, t_end, int(num_frames), dtype=np.float64)
    all_times = np.concatenate([sim_times, np.full(int(hold_frames), t_end, dtype=np.float64)])

    # 预采样全动态海洋场（背景流 + 漂移涡旋 + 静态/漂流障碍）
    env_cfg = copy.deepcopy(suite["env"])
    if case.get("env_overrides"):
        env_cfg.update(case["env_overrides"])
    env = build_env({"task": suite["task"], "env": env_cfg}, suite["task"], scene=case["scene"])
    try:
        env.reset(seed=int(case["seed"]))
        w_map, h_map = float(env.width), float(env.height)
        start_xy = np.asarray(env.start, dtype=np.float64)
        goal_xy = np.asarray(env.goal, dtype=np.float64)
        waypoints = np.asarray(env.waypoints, dtype=np.float64).reshape(-1, 2)
        closed_loop = bool(env.closed_loop)
        n_wp = len(waypoints)

        xg, yg = np.meshgrid(np.linspace(0.0, w_map, 91), np.linspace(0.0, h_map, 91))
        samp = (slice(None, None, 6), slice(None, None, 6))
        xq, yq = xg[samp], yg[samp]

        n_sim = len(sim_times)
        n_obs = len(env.obstacles)
        n_vor = len(env.vortices)
        spd_frames = np.zeros((n_sim, *xg.shape), dtype=np.float32)
        u_frames = np.zeros((n_sim, *xq.shape), dtype=np.float32)
        v_frames = np.zeros((n_sim, *xq.shape), dtype=np.float32)
        bg_frames = np.zeros((n_sim, 2), dtype=np.float64)
        vor_xy = np.zeros((n_sim, n_vor, 2), dtype=np.float64)
        vor_rad = np.zeros(n_vor, dtype=np.float64)
        obs_xy = np.zeros((n_sim, n_obs, 2), dtype=np.float64)
        obs_vel = np.zeros((n_sim, n_obs, 2), dtype=np.float64)
        obs_rad = np.zeros(n_obs, dtype=np.float64)
        obs_mov = np.zeros(n_obs, dtype=bool)

        for fi, tf in enumerate(sim_times):
            t_f = float(tf)
            vel_g = env.get_current_velocity(xg, yg, t=t_f)
            spd_g = np.linalg.norm(vel_g, axis=-1)
            spd_frames[fi] = spd_g
            vs = vel_g[samp]
            ss = spd_g[samp]
            u_frames[fi] = np.divide(vs[..., 0], ss, out=np.zeros_like(ss), where=ss > 1e-9)
            v_frames[fi] = np.divide(vs[..., 1], ss, out=np.zeros_like(ss), where=ss > 1e-9)

            dom = env._current_domain_state(t_f)
            bg_frames[fi] = (
                np.asarray(dom["background_current"], dtype=np.float64)
                if dom is not None
                else env.background_current.copy()
            )
            v_list = dom["vortices"] if dom is not None else [
                (v.x, v.y, v.core_radius, v.edge_speed, v.clockwise) for v in env.vortices
            ]
            for j, (vx, vy, cr, _, _) in enumerate(v_list):
                vor_xy[fi, j] = [vx, vy]
                vor_rad[j] = float(cr)

            act_obs = env._active_obstacles(t_f)
            for j, o in enumerate(act_obs):
                obs_xy[fi, j] = [o.x, o.y]
                obs_vel[fi, j] = [o.vx, o.vy]
                if fi == 0:
                    obs_mov[j] = bool(o.movable)
                    obs_rad[j] = float(o.radius)

        vmax = max(float(np.max(spd_frames)), 1.5)
        mov_idx = np.flatnonzero(obs_mov)

        # 构建双列画幅：左动态海洋地图 + 右实时 HUD 指标对比卡片
        fig = plt.figure(figsize=(12.2, 6.8), dpi=dpi, facecolor="white")
        gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 0.72], left=0.055, right=0.985, top=0.90, bottom=0.08, wspace=0.14)
        ax = fig.add_subplot(gs[0, 0])
        ax_hud = fig.add_subplot(gs[0, 1])
        ax_hud.set_xlim(0.0, 1.0)
        ax_hud.set_ylim(0.0, 1.0)
        ax_hud.axis("off")

        mesh = ax.pcolormesh(xg, yg, spd_frames[0], shading="auto", cmap="YlGnBu", vmin=0.0, vmax=vmax, alpha=0.72)
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.042, pad=0.02)
        cbar.set_label("Current speed (m/s)", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
        quiv = ax.quiver(xq, yq, u_frames[0], v_frames[0], color="#0f2940", alpha=0.38, width=0.0025, scale=28.0, zorder=2)

        # 涡旋图元
        vor_circles, vor_trails = [], []
        for j in range(n_vor):
            c = Circle(
                (vor_xy[0, j, 0], vor_xy[0, j, 1]), 2.2 * vor_rad[j],
                fill=False, edgecolor="#0e7490", linestyle="--", linewidth=0.95, alpha=0.55, zorder=3,
            )
            ax.add_patch(c)
            vor_circles.append(c)
            (ln,) = ax.plot([], [], color="#0e7490", linestyle=":", linewidth=0.9, alpha=0.45, zorder=3)
            vor_trails.append(ln)
        vor_centers = ax.scatter(vor_xy[0, :, 0], vor_xy[0, :, 1], marker="x", s=22, color="#164e63", alpha=0.65, linewidths=1.1, zorder=4)

        # 静态与动态障碍图元
        obs_circles = []
        obs_trails: dict[int, Any] = {}
        for j in range(n_obs):
            if obs_mov[j]:
                c = Circle(
                    (obs_xy[0, j, 0], obs_xy[0, j, 1]), obs_rad[j],
                    facecolor="#f97316", edgecolor="#7c2d12", linewidth=0.95, alpha=0.88, zorder=5,
                )
                (ln,) = ax.plot([], [], color="#ea580c", linewidth=1.2, alpha=0.45, zorder=4)
                obs_trails[j] = ln
            else:
                c = Circle(
                    (obs_xy[0, j, 0], obs_xy[0, j, 1]), obs_rad[j],
                    facecolor="#475569", edgecolor="#f8fafc", linewidth=0.9, alpha=0.92, zorder=5,
                )
            ax.add_patch(c)
            obs_circles.append(c)

        obs_quiv = (
            ax.quiver(
                obs_xy[0, mov_idx, 0], obs_xy[0, mov_idx, 1],
                obs_vel[0, mov_idx, 0], obs_vel[0, mov_idx, 1],
                color="#7c2d12", angles="xy", scale_units="xy", scale=0.06, width=0.004, alpha=0.8, zorder=6,
            )
            if len(mov_idx) > 0
            else None
        )

        # 起点、终点与途径点
        ax.scatter(*start_xy, marker="*", s=260, c="#22c55e", edgecolors="#052e16", linewidths=0.9, zorder=8)
        if not closed_loop:
            ax.add_patch(Circle(
                (goal_xy[0], goal_xy[1]), float(env.visit_radius) + 1.5,
                fill=False, edgecolor="#10b981", linestyle="--", linewidth=1.3, zorder=7,
            ))
            ax.scatter(*goal_xy, marker="D", s=115, c="#10b981", edgecolors="#052e16", linewidths=0.9, zorder=8)
            ax.annotate("Goal", goal_xy, xytext=(6, 6), textcoords="offset points",
                        fontsize=8.5, fontweight="bold", color="#065f46", zorder=9)
            ax.annotate("Start", start_xy, xytext=(6, -12), textcoords="offset points",
                        fontsize=8.5, fontweight="bold", color="#166534", zorder=9)
        else:
            ax.annotate("Base", start_xy, xytext=(6, 5), textcoords="offset points",
                        fontsize=8.5, fontweight="bold", color="#166534", zorder=9)
            for w_idx, wp in enumerate(waypoints):
                ax.add_patch(
                    Circle(
                        (wp[0], wp[1]),
                        float(env.visit_radius),
                        facecolor=(0.086, 0.639, 0.290, 0.08),
                        edgecolor="#16a34a",
                        linestyle="--",
                        linewidth=1.25,
                        zorder=7.2,
                    )
                )
                ax.scatter(*wp, marker="*", s=110, c="#22c55e", edgecolors="#064e3b", linewidths=0.6, zorder=8)
                ax.annotate(f"W{w_idx + 1}", wp, xytext=(5, 5), textcoords="offset points",
                            fontsize=8.5, fontweight="bold", color="#065f46", zorder=9)

        # 三艘船的轨迹线、船体多边形、完赛光圈与碰撞标记
        traj_lines, boat_polys, finish_rings, coll_scatters = [], [], [], []
        for r in runs:
            (ln,) = ax.plot([], [], color=r["color"], linestyle=r["ls"], linewidth=r["lw"], alpha=0.92, zorder=r["zorder"])
            traj_lines.append(ln)
            poly = Polygon(
                _vessel_polygon(r["traj"][0, 0], r["traj"][0, 1], float(r["traj"][0, 2])),
                closed=True, facecolor=r["color"], edgecolor=r["edge"], linewidth=1.1, zorder=r["zorder"] + 3,
            )
            ax.add_patch(poly)
            boat_polys.append(poly)
            ring = Circle(
                (goal_xy[0], goal_xy[1]), 5.5,
                fill=False, edgecolor=r["color"], linewidth=2.0, alpha=0.0, zorder=r["zorder"] + 2,
            )
            ax.add_patch(ring)
            finish_rings.append(ring)
            sc = ax.scatter([], [], marker="X", s=95, c="#dc2626", edgecolors="white", linewidths=0.8, zorder=18)
            coll_scatters.append(sc)

        ax.set_xlim(0.0, w_map)
        ax.set_ylim(0.0, h_map)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)", fontsize=9.5)
        ax.set_ylabel("Y (m)", fontsize=9.5)
        ax.tick_params(labelsize=8.5)
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.965, color="#0f172a")

        # 右侧 HUD 固定背景卡片 + 动态文本对象（四周留白确保圆角边框完整不被裁切）
        ax_hud.add_patch(FancyBboxPatch(
            (0.025, 0.858), 0.945, 0.128, boxstyle="round,pad=0.012,rounding_size=0.024",
            facecolor="#f1f5f9", edgecolor="#cbd5e1", linewidth=1.0,
        ))
        hud_clock = ax_hud.text(0.06, 0.955, "", fontsize=11.5, fontweight="bold", color="#0f172a", va="top")
        hud_flow = ax_hud.text(0.06, 0.898, "", fontsize=8.8, color="#334155", va="top")

        card_tops = [0.625, 0.405, 0.185]
        card_h = 0.198
        hud_status_objs, hud_metric_objs = [], []
        for idx_m, r in enumerate(runs):
            y0 = card_tops[idx_m]
            ax_hud.add_patch(FancyBboxPatch(
                (0.025, y0), 0.945, card_h, boxstyle="round,pad=0.012,rounding_size=0.024",
                facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.0,
            ))
            # 左侧方法色条
            ax_hud.add_patch(FancyBboxPatch(
                (0.028, y0 + 0.008), 0.022, card_h - 0.016, boxstyle="round,pad=0.002,rounding_size=0.012",
                facecolor=r["color"], edgecolor="none",
            ))
            ax_hud.text(0.07, y0 + card_h - 0.022, r["label"], fontsize=10.0, fontweight="bold", color=r["color"], va="top")
            st_txt = ax_hud.text(0.955, y0 + card_h - 0.024, "", fontsize=8.6, fontweight="bold", ha="right", va="top")
            mt_txt = ax_hud.text(
                0.07, y0 + card_h - 0.066, "", fontsize=8.6, family="monospace",
                color="#1e293b", va="top", linespacing=1.42,
            )
            hud_status_objs.append(st_txt)
            hud_metric_objs.append(mt_txt)

        # 右下角紧凑图例卡片
        ax_hud.add_patch(FancyBboxPatch(
            (0.025, 0.012), 0.945, 0.148, boxstyle="round,pad=0.012,rounding_size=0.024",
            facecolor="#f8fafc", edgecolor="#e2e8f0", linewidth=0.9,
        ))
        leg_handles = [
            Patch(facecolor="#475569", edgecolor="#f8fafc", label="Static Island (50%)"),
            Patch(facecolor="#f97316", edgecolor="#7c2d12", label="Drifting Obstacle + Trail (50%)"),
            Line2D([0], [0], color="#0e7490", linestyle="--", lw=1.2, label="Drifting Vortex Core"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#22c55e", markeredgecolor="#052e16", ms=10, label="Start / Base"),
            Line2D([0], [0], marker="o" if closed_loop else "D", color="w",
                   markerfacecolor="#fde047" if closed_loop else "#10b981",
                   markeredgecolor="#1f2937", ms=7.5, label="Waypoints (W1–W8)" if closed_loop else "Goal"),
            Line2D([0], [0], marker="X", color="w", markerfacecolor="#dc2626", ms=8, label="Collision Contact"),
        ]
        ax_hud.legend(
            handles=leg_handles, loc="lower center", bbox_to_anchor=(0.50, 0.012),
            ncol=2, frameon=False, fontsize=7.8, handlelength=1.6, columnspacing=0.9,
        )

        def update(frame_idx: int):
            sim_idx = min(frame_idx, n_sim - 1)
            t_f = float(all_times[frame_idx])

            mesh.set_array(spd_frames[sim_idx].ravel())
            quiv.set_UVC(u_frames[sim_idx], v_frames[sim_idx])

            for j in range(n_vor):
                vor_circles[j].center = (vor_xy[sim_idx, j, 0], vor_xy[sim_idx, j, 1])
                vor_trails[j].set_data(vor_xy[: sim_idx + 1, j, 0], vor_xy[: sim_idx + 1, j, 1])
            vor_centers.set_offsets(vor_xy[sim_idx])

            for j in range(n_obs):
                obs_circles[j].center = (obs_xy[sim_idx, j, 0], obs_xy[sim_idx, j, 1])
                if j in obs_trails:
                    obs_trails[j].set_data(obs_xy[: sim_idx + 1, j, 0], obs_xy[: sim_idx + 1, j, 1])
            if obs_quiv is not None:
                obs_quiv.set_offsets(obs_xy[sim_idx, mov_idx])
                obs_quiv.set_UVC(obs_vel[sim_idx, mov_idx, 0], obs_vel[sim_idx, mov_idx, 1])

            bg = bg_frames[sim_idx]
            bg_sp = float(np.linalg.norm(bg))
            bg_deg = math.degrees(math.atan2(bg[1], bg[0]))
            hud_clock.set_text(f"Sim Time:  t = {t_f:5.1f} s  /  {t_end:5.1f} s")
            hud_flow.set_text(
                f"BG Flow: {bg_sp:.2f} m/s ({bg_deg:+.0f} deg)  |  50% Drifting Obs"
            )

            for m_i, r in enumerate(runs):
                st = _sample_trace_at_time(r, t_f, goal_xy)
                si = st["sub_idx"]
                traj_lines[m_i].set_data(r["traj"][: si + 1, 0], r["traj"][: si + 1, 1])
                boat_polys[m_i].set_xy(_vessel_polygon(st["x"], st["y"], st["theta"]))

                if st["arrived"]:
                    finish_rings[m_i].center = (st["x"], st["y"])
                    finish_rings[m_i].set_alpha(0.85)
                    hud_status_objs[m_i].set_text(f"ARRIVED @ {r['t_finish']:.1f}s")
                    hud_status_objs[m_i].set_color("#15803d")
                elif st["timed_out"]:
                    finish_rings[m_i].set_alpha(0.0)
                    hud_status_objs[m_i].set_text("TIMEOUT")
                    hud_status_objs[m_i].set_color("#b91c1c")
                else:
                    finish_rings[m_i].set_alpha(0.0)
                    hud_status_objs[m_i].set_text("SAILING")
                    hud_status_objs[m_i].set_color("#0369a1")

                if st["coll_points"]:
                    coll_scatters[m_i].set_offsets(np.asarray(st["coll_points"], dtype=np.float64))
                else:
                    coll_scatters[m_i].set_offsets(np.empty((0, 2), dtype=np.float64))

                prog_str = (
                    f"Visited: {st['visited']}/{n_wp}"
                    if closed_loop
                    else f"Dist: {st['dist_goal']:5.1f} m"
                )
                coll_tag = "COLL!" if st["collided_so_far"] else "Clean"
                hud_metric_objs[m_i].set_text(
                    f"PL: {st['pl']:6.1f} m   PT: {st['pt']:5.1f} s   {prog_str}\n"
                    f"EC: {st['ec']/1000.0:6.1f} kNs Sm: {st['sm']:5.2f} rad²\n"
                    f"MinClr: {st['min_clear']:5.2f} m   Safety: {coll_tag}"
                )
            return []

        output_gif.parent.mkdir(parents=True, exist_ok=True)
        anim = FuncAnimation(fig, update, frames=len(all_times), interval=int(1000 / fps), blit=False)
        anim.save(str(output_gif), writer=PillowWriter(fps=fps))

        # 输出终帧高清静态图（220 DPI）
        update(len(all_times) - 1)
        output_final_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_final_png), dpi=220, facecolor="white")
        plt.close(fig)

        return {
            "case_id": case["case_id"],
            "seed": int(case["seed"]),
            "task": suite["task"],
            "gif": str(output_gif),
            "final_png": str(output_final_png),
            "models": {
                r["key"]: {
                    "label": r["label"],
                    "success": r["success"],
                    "collision": r["collision"],
                    "pl": round(r["final_pl"], 2),
                    "pt": round(r["final_pt"], 2),
                    "ec": round(r["final_ec"], 1),
                    "sm": round(r["final_sm"], 3),
                    "min_clear": round(r["final_min_clear"], 3),
                }
                for r in runs
            },
        }
    finally:
        env.close()


def main(argv=None):
    from experiments.dynamic_benchmark.seed_registry import seed_list
    from experiments.dynamic_benchmark.suites import _build_standard_suite
    from experiments.dynamic_benchmark.tasks import make_dynamic_single_leg_task

    parser = argparse.ArgumentParser(description="生成方案 B vs 方案 A vs 旧静态 同场景三轨迹对比动画")
    parser.add_argument("--out-dir", type=Path, default=Path("Results/dynamic_v1_pretrain_ablation/animations"))
    parser.add_argument("--single-leg-idx", type=int, default=0)
    parser.add_argument("--patrol8-idx", type=int, default=0)
    parser.add_argument("--frames", type=int, default=105)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args(argv)

    out_dir = project_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_leg = _build_standard_suite(
        name="test_single_leg",
        task_cfg=make_dynamic_single_leg_task(),
        seeds=seed_list("test_single_leg", 30),
        prefix="test_leg",
        category="test_single_leg",
    )
    leg_case = test_leg["cases"][int(args.single_leg_idx)]
    res_leg = render_comparison_animation(
        test_leg,
        leg_case,
        output_gif=out_dir / "01_single_leg_comparison.gif",
        output_final_png=out_dir / "01_single_leg_comparison_final.png",
        title=f"Dynamic Single-Leg Blind Test ({leg_case['case_id']}): Scheme B vs Scheme A vs Old Static",
        use_distance_tour=False,
        num_frames=args.frames,
        fps=args.fps,
    )

    p8_suite = json.loads(project_path("Results/shared_scenes/dynamic_v1/full/core/random_dynamic_8.json").read_text(encoding="utf-8"))
    p8_case = p8_suite["cases"][int(args.patrol8_idx)]
    res_p8 = render_comparison_animation(
        p8_suite,
        p8_case,
        output_gif=out_dir / "02_full_patrol8_comparison.gif",
        output_final_png=out_dir / "02_full_patrol8_comparison_final.png",
        title=f"Dynamic Full Patrol-8 ({p8_case['case_id']}, distance_tour): Scheme B vs Scheme A vs Old Static",
        use_distance_tour=True,
        num_frames=args.frames,
        fps=args.fps,
    )

    summary = {"single_leg": res_leg, "patrol8": res_p8}
    write_json(out_dir / "comparison_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
