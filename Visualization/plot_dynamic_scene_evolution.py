"""绘制全动态海洋场景的多时刻演化图（背景流场 + 漂移涡旋 + 静态岛礁 + 随流漂移障碍轨迹）。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
import numpy as np

from runtime import build_env, project_path


def _collect_snapshots(env, times: list[float]) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """在离散时间网格上采样全部涡旋与动态障碍轨迹，便于绘制尾迹与各时刻快照。"""
    t_max = max(float(max(times)), 1.0)
    grid_t = np.arange(0.0, t_max + 0.5, 1.0, dtype=np.float64)
    n_t = len(grid_t)
    n_obs = len(env.obstacles)
    n_vor = len(env.vortices)
    obs_hist = np.zeros((n_t, n_obs, 2), dtype=np.float64)
    vor_hist = np.zeros((n_t, n_vor, 2), dtype=np.float64)
    for k, tk in enumerate(grid_t):
        act_obs = env._active_obstacles(float(tk))
        for i, o in enumerate(act_obs):
            obs_hist[k, i] = [o.x, o.y]
        dom = env._current_domain_state(float(tk))
        if dom is not None:
            for i, v in enumerate(dom["vortices"]):
                vor_hist[k, i] = [v[0], v[1]]
        else:
            for i, v in enumerate(env.vortices):
                vor_hist[k, i] = [v.x, v.y]

    snaps = []
    xg, yg = np.meshgrid(np.linspace(0.0, env.width, 161), np.linspace(0.0, env.height, 161))
    for t_val in times:
        t_f = float(t_val)
        dom = env._current_domain_state(t_f)
        vel_grid = env.get_current_velocity(xg, yg, t=t_f)
        spd_grid = np.linalg.norm(vel_grid, axis=-1)
        act_obs = env._active_obstacles(t_f)
        bg = np.asarray(dom["background_current"], dtype=np.float64) if dom is not None else env.background_current.copy()
        vortices = dom["vortices"] if dom is not None else [
            (v.x, v.y, v.core_radius, v.edge_speed, v.clockwise) for v in env.vortices
        ]
        snaps.append({
            "t": t_f,
            "severity": 0.0 if dom is None else float(dom["severity"]),
            "bg": bg,
            "vortices": vortices,
            "obstacles": act_obs,
            "xg": xg,
            "yg": yg,
            "vel_grid": vel_grid,
            "spd_grid": spd_grid,
            "k_idx": int(min(n_t - 1, round(t_f))),
        })
    return snaps, obs_hist, vor_hist


def plot_case_evolution(
    suite_path: str | Path,
    *,
    case_index: int = 0,
    case_id: str | None = None,
    times: tuple[float, ...] = (0.0, 60.0, 120.0, 200.0),
    output_path: str | Path,
    title_prefix: str = "",
) -> Path:
    suite = json.loads(project_path(suite_path).read_text(encoding="utf-8"))
    cases = suite["cases"]
    if case_id is not None:
        case = next(c for c in cases if c["case_id"] == case_id)
    else:
        case = cases[int(case_index)]

    env_cfg = dict(suite["env"])
    if case.get("env_overrides"):
        env_cfg.update(case["env_overrides"])
    env = build_env({"task": suite["task"], "env": env_cfg}, suite["task"], scene=case["scene"])
    try:
        env.reset(seed=int(case["seed"]))
        snaps, obs_hist, vor_hist = _collect_snapshots(env, list(times))
        vmax = max(float(np.max(s["spd_grid"])) for s in snaps)
        vmax = max(vmax, 1.5)

        fig, axes = plt.subplots(1, len(snaps), figsize=(5.2 * len(snaps), 5.6), constrained_layout=True)
        if len(snaps) == 1:
            axes = [axes]

        init_obs_xy = obs_hist[0]
        mappable = None
        for ax, snap in zip(axes, snaps):
            t_f = snap["t"]
            k_idx = snap["k_idx"]
            mappable = ax.pcolormesh(
                snap["xg"], snap["yg"], snap["spd_grid"],
                shading="auto", cmap="YlGnBu", vmin=0.0, vmax=vmax, rasterized=True,
            )
            samp = (slice(None, None, 10), slice(None, None, 10))
            v_s = snap["vel_grid"][samp]
            sp_s = snap["spd_grid"][samp]
            u_dir = np.divide(v_s[..., 0], sp_s, out=np.zeros_like(sp_s), where=sp_s > 1e-9)
            v_dir = np.divide(v_s[..., 1], sp_s, out=np.zeros_like(sp_s), where=sp_s > 1e-9)
            ax.quiver(
                snap["xg"][samp], snap["yg"][samp], u_dir, v_dir,
                color="#0f2940", alpha=0.55, width=0.0028, scale=28.0, zorder=2,
            )

            # 1. 涡旋漂移尾迹 + 当前核与强流圈
            for v_idx, (vx, vy, core_r, edge_sp, cw) in enumerate(snap["vortices"]):
                if k_idx > 0:
                    ax.plot(
                        vor_hist[: k_idx + 1, v_idx, 0],
                        vor_hist[: k_idx + 1, v_idx, 1],
                        color="#0e7490", linestyle=":", linewidth=1.2, alpha=0.85, zorder=3,
                    )
                ax.add_patch(Circle(
                    (vx, vy), 2.5 * core_r, fill=False,
                    edgecolor="#155e75", linestyle="--", linewidth=1.0, alpha=0.75, zorder=3,
                ))
                ax.scatter([vx], [vy], marker="x", s=26, color="#083344", linewidths=1.2, zorder=4)

            # 2. 静态岛礁 vs 随流漂移障碍（尾迹 + 当前位置 + 瞬时速度箭头）
            max_disp = 0.0
            for o_idx, obs in enumerate(snap["obstacles"]):
                if obs.movable:
                    disp = float(math.hypot(obs.x - init_obs_xy[o_idx, 0], obs.y - init_obs_xy[o_idx, 1]))
                    max_disp = max(max_disp, disp)
                    if k_idx > 0:
                        ax.plot(
                            obs_hist[: k_idx + 1, o_idx, 0],
                            obs_hist[: k_idx + 1, o_idx, 1],
                            color="#ea580c", linestyle="-", linewidth=1.5, alpha=0.85, zorder=4,
                        )
                    ax.add_patch(Circle(
                        (obs.x, obs.y), obs.radius,
                        facecolor="#fb923c", edgecolor="#7c2d12", linewidth=1.0, zorder=5,
                    ))
                    # 放大瞬时速度箭头便于肉眼看清漂移方向
                    if math.hypot(obs.vx, obs.vy) > 1e-3:
                        ax.arrow(
                            obs.x, obs.y, obs.vx * 18.0, obs.vy * 18.0,
                            head_width=2.6, head_length=3.2, fc="#7c2d12", ec="#7c2d12",
                            length_includes_head=True, zorder=6,
                        )
                else:
                    ax.add_patch(Circle(
                        (obs.x, obs.y), obs.radius,
                        facecolor="#b91c1c", edgecolor="white", linewidth=0.9, zorder=5,
                    ))

            # 3. 起点/基地与途径点（叠加保护安全圈轮廓）
            ax.scatter(*env.start, marker="*", s=210, c="#22c55e", edgecolors="black", linewidths=0.8, zorder=7)
            for w_idx, wp in enumerate(env.waypoints):
                ax.add_patch(Circle(
                    (wp[0], wp[1]), env.robot.r + env.visit_radius + 2.0,
                    fill=False, edgecolor="#facc15", linestyle=":", linewidth=0.8, alpha=0.75, zorder=6,
                ))
                ax.scatter(*wp, marker="o", s=70, c="#fde047", edgecolors="black", linewidths=0.8, zorder=7)
                ax.annotate(f"W{w_idx + 1}", wp, xytext=(4, 4), textcoords="offset points",
                            fontsize=7.5, fontweight="bold", color="#111827", zorder=8)

            # 标题显示背景流矢量、流向角度与动态障碍最大位移
            bg = snap["bg"]
            bg_spd = float(np.linalg.norm(bg))
            bg_deg = math.degrees(math.atan2(bg[1], bg[0]))
            ax.set_title(
                f"t = {t_f:.0f} s | bg = {bg_spd:.2f} m/s ({bg_deg:+.0f}°)\n"
                f"max obs drift = {max_disp:.1f} m",
                fontsize=10,
            )
            ax.set_xlim(0.0, env.width)
            ax.set_ylim(0.0, env.height)
            ax.set_aspect("equal")
            ax.set_xlabel("X (m)")
            if ax is axes[0]:
                ax.set_ylabel("Y (m)")

        cbar = fig.colorbar(mappable, ax=axes, fraction=0.018, pad=0.015)
        cbar.set_label("Current speed (m/s)", fontsize=10)

        handles = [
            Patch(facecolor="#b91c1c", edgecolor="white", label="Static island obstacle"),
            Patch(facecolor="#fb923c", edgecolor="#7c2d12", label="Drifting obstacle (current-advected)"),
            Line2D([], [], color="#ea580c", linewidth=1.6, label="Obstacle drift trail + velocity"),
            Line2D([], [], color="#155e75", linestyle="--", linewidth=1.1, label="Drifting vortex region & trail"),
            Line2D([], [], marker="*", color="none", markerfacecolor="#22c55e", markeredgecolor="black", markersize=11, label="Base (Start/Goal)"),
            Line2D([], [], marker="o", color="none", markerfacecolor="#fde047", markeredgecolor="black", markersize=7, label="Waypoint & keepout ring"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, -0.06), ncol=3, fontsize=9, framealpha=0.95)
        prefix = f"{title_prefix} — " if title_prefix else ""
        fig.suptitle(f"{prefix}{case['case_id']} (seed={case['seed']}, N={env.num_waypoints}, obs={len(env.obstacles)}, vortices={len(env.vortices)})", fontsize=12, fontweight="bold")

        out = project_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out
    finally:
        env.close()


def animate_case_evolution(
    suite_path: str | Path,
    *,
    case_index: int = 0,
    case_id: str | None = None,
    t_end: float = 240.0,
    dt_frame: float = 2.0,
    fps: int = 15,
    output_path: str | Path,
    title_prefix: str = "",
    shift_window: tuple[float, float] | None = None,
) -> Path:
    """生成高帧率动态海洋场景演变 GIF 动画（背景流场 + 漂移涡旋 + 静态岛礁 + 随流漂移障碍）。"""
    suite = json.loads(project_path(suite_path).read_text(encoding="utf-8"))
    cases = suite["cases"]
    case = next(c for c in cases if c["case_id"] == case_id) if case_id is not None else cases[int(case_index)]

    env_cfg = dict(suite["env"])
    if case.get("env_overrides"):
        env_cfg.update(case["env_overrides"])
    env = build_env({"task": suite["task"], "env": env_cfg}, suite["task"], scene=case["scene"])
    try:
        env.reset(seed=int(case["seed"]))
        frame_times = np.arange(0.0, float(t_end) + 1e-6, float(dt_frame), dtype=np.float64)
        n_frames = len(frame_times)
        n_obs = len(env.obstacles)
        n_vor = len(env.vortices)

        # 预采样全部帧的流场、涡旋与障碍位置/速度（保证统一色标并显著加速编码）
        xg, yg = np.meshgrid(np.linspace(0.0, env.width, 101), np.linspace(0.0, env.height, 101))
        samp = (slice(None, None, 6), slice(None, None, 6))
        xq, yq = xg[samp], yg[samp]

        spd_frames = np.zeros((n_frames, xg.shape[0], xg.shape[1]), dtype=np.float32)
        u_frames = np.zeros((n_frames, xq.shape[0], xq.shape[1]), dtype=np.float32)
        v_frames = np.zeros((n_frames, xq.shape[0], xq.shape[1]), dtype=np.float32)
        bg_frames = np.zeros((n_frames, 2), dtype=np.float64)
        obs_xy = np.zeros((n_frames, n_obs, 2), dtype=np.float64)
        obs_vel = np.zeros((n_frames, n_obs, 2), dtype=np.float64)
        obs_mov = np.zeros(n_obs, dtype=bool)
        obs_rad = np.zeros(n_obs, dtype=np.float64)
        vor_xy = np.zeros((n_frames, n_vor, 2), dtype=np.float64)
        vor_rad = np.zeros(n_vor, dtype=np.float64)

        for f_idx, tf in enumerate(frame_times):
            t_f = float(tf)
            vel_g = env.get_current_velocity(xg, yg, t=t_f)
            spd_g = np.linalg.norm(vel_g, axis=-1)
            spd_frames[f_idx] = spd_g
            v_s = vel_g[samp]
            sp_s = spd_g[samp]
            u_frames[f_idx] = np.divide(v_s[..., 0], sp_s, out=np.zeros_like(sp_s), where=sp_s > 1e-9)
            v_frames[f_idx] = np.divide(v_s[..., 1], sp_s, out=np.zeros_like(sp_s), where=sp_s > 1e-9)

            dom = env._current_domain_state(t_f)
            bg_frames[f_idx] = (
                np.asarray(dom["background_current"], dtype=np.float64)
                if dom is not None
                else env.background_current.copy()
            )
            v_list = dom["vortices"] if dom is not None else [
                (v.x, v.y, v.core_radius, v.edge_speed, v.clockwise) for v in env.vortices
            ]
            for j, (vx, vy, cr, _, _) in enumerate(v_list):
                vor_xy[f_idx, j] = [vx, vy]
                vor_rad[j] = float(cr)

            act_obs = env._active_obstacles(t_f)
            for j, o in enumerate(act_obs):
                obs_xy[f_idx, j] = [o.x, o.y]
                obs_vel[f_idx, j] = [o.vx, o.vy]
                if f_idx == 0:
                    obs_mov[j] = bool(o.movable)
                    obs_rad[j] = float(o.radius)

        vmax = max(float(np.max(spd_frames)), 1.5)
        mov_indices = np.flatnonzero(obs_mov)

        fig, ax = plt.subplots(figsize=(7.2, 6.8), dpi=110)
        fig.subplots_adjust(left=0.09, right=0.86, top=0.88, bottom=0.16)

        mesh = ax.pcolormesh(xg, yg, spd_frames[0], shading="auto", cmap="YlGnBu", vmin=0.0, vmax=vmax)
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.045, pad=0.02)
        cbar.set_label("Current speed (m/s)", fontsize=10)
        quiv = ax.quiver(xq, yq, u_frames[0], v_frames[0], color="#0f2940", alpha=0.55, width=0.0028, scale=26.0, zorder=2)

        # 涡旋图元
        vor_circles = []
        vor_trails = []
        for j in range(n_vor):
            c = Circle(
                (vor_xy[0, j, 0], vor_xy[0, j, 1]), 2.5 * vor_rad[j],
                fill=False, edgecolor="#155e75", linestyle="--", linewidth=1.1, alpha=0.75, zorder=3,
            )
            ax.add_patch(c)
            vor_circles.append(c)
            (ln,) = ax.plot([], [], color="#0e7490", linestyle=":", linewidth=1.2, alpha=0.75, zorder=3)
            vor_trails.append(ln)
        vor_centers = ax.scatter(vor_xy[0, :, 0], vor_xy[0, :, 1], marker="x", s=28, color="#083344", linewidths=1.3, zorder=4)

        # 静态与动态障碍图元
        obs_circles = []
        obs_trails = {}
        for j in range(n_obs):
            if obs_mov[j]:
                c = Circle(
                    (obs_xy[0, j, 0], obs_xy[0, j, 1]), obs_rad[j],
                    facecolor="#fb923c", edgecolor="#7c2d12", linewidth=1.0, zorder=5,
                )
                (ln,) = ax.plot([], [], color="#ea580c", linewidth=1.5, alpha=0.80, zorder=4)
                obs_trails[j] = ln
            else:
                c = Circle(
                    (obs_xy[0, j, 0], obs_xy[0, j, 1]), obs_rad[j],
                    facecolor="#b91c1c", edgecolor="white", linewidth=0.9, zorder=5,
                )
            ax.add_patch(c)
            obs_circles.append(c)

        obs_quiv = ax.quiver(
            obs_xy[0, mov_indices, 0], obs_xy[0, mov_indices, 1],
            obs_vel[0, mov_indices, 0], obs_vel[0, mov_indices, 1],
            color="#7c2d12", angles="xy", scale_units="xy", scale=0.055, width=0.0045, zorder=6,
        )

        # 基地与途径点（静态几何）
        ax.scatter(*env.start, marker="*", s=230, c="#22c55e", edgecolors="black", linewidths=0.8, zorder=7)
        for w_idx, wp in enumerate(env.waypoints):
            ax.add_patch(Circle(
                (wp[0], wp[1]), env.robot.r + env.visit_radius + 2.0,
                fill=False, edgecolor="#facc15", linestyle=":", linewidth=0.9, alpha=0.8, zorder=6,
            ))
            ax.scatter(*wp, marker="o", s=75, c="#fde047", edgecolors="black", linewidths=0.8, zorder=7)
            ax.annotate(f"W{w_idx + 1}", wp, xytext=(4, 4), textcoords="offset points",
                        fontsize=8, fontweight="bold", color="#111827", zorder=8)

        shift_badge = ax.text(
            0.98, 0.97, "", transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#dc2626", edgecolor="none", alpha=0.0),
            zorder=10,
        )

        prefix = f"{title_prefix} — " if title_prefix else ""
        title_obj = ax.set_title("", fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlim(0.0, env.width)
        ax.set_ylim(0.0, env.height)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")

        handles = [
            Patch(facecolor="#b91c1c", edgecolor="white", label="Static island"),
            Patch(facecolor="#fb923c", edgecolor="#7c2d12", label="Drifting obstacle"),
            Line2D([], [], color="#ea580c", linewidth=1.6, label="Obstacle trail & velocity"),
            Line2D([], [], color="#155e75", linestyle="--", linewidth=1.1, label="Drifting vortex & trail"),
            Line2D([], [], marker="*", color="none", markerfacecolor="#22c55e", markeredgecolor="black", markersize=11, label="Base (Start/Goal)"),
            Line2D([], [], marker="o", color="none", markerfacecolor="#fde047", markeredgecolor="black", markersize=7, label="Waypoint & keepout"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 0.01), ncol=3, fontsize=8.5, framealpha=0.95)

        trail_window = 35  # 保留最近 70s 漂移尾迹，画面更清爽

        def _update(f_idx: int):
            t_f = float(frame_times[f_idx])
            mesh.set_array(spd_frames[f_idx].ravel())
            quiv.set_UVC(u_frames[f_idx], v_frames[f_idx])

            k0 = max(0, f_idx - trail_window)
            for j in range(n_vor):
                vor_circles[j].center = (float(vor_xy[f_idx, j, 0]), float(vor_xy[f_idx, j, 1]))
                vor_trails[j].set_data(vor_xy[k0 : f_idx + 1, j, 0], vor_xy[k0 : f_idx + 1, j, 1])
            vor_centers.set_offsets(vor_xy[f_idx])

            max_disp = 0.0
            for j in mov_indices:
                x_j, y_j = float(obs_xy[f_idx, j, 0]), float(obs_xy[f_idx, j, 1])
                obs_circles[j].center = (x_j, y_j)
                obs_trails[j].set_data(obs_xy[k0 : f_idx + 1, j, 0], obs_xy[k0 : f_idx + 1, j, 1])
                d = math.hypot(x_j - float(obs_xy[0, j, 0]), y_j - float(obs_xy[0, j, 1]))
                if d > max_disp:
                    max_disp = d

            obs_quiv.set_offsets(obs_xy[f_idx, mov_indices])
            obs_quiv.set_UVC(obs_vel[f_idx, mov_indices, 0], obs_vel[f_idx, mov_indices, 1])

            bg = bg_frames[f_idx]
            bg_spd = float(np.linalg.norm(bg))
            bg_deg = math.degrees(math.atan2(bg[1], bg[0]))
            title_obj.set_text(
                f"{prefix}{case['case_id']}\n"
                f"t = {t_f:5.1f} s | bg = {bg_spd:.2f} m/s ({bg_deg:+.0f}°) | max obs drift = {max_disp:4.1f} m"
            )
            if shift_window is not None:
                t_a, t_b = shift_window
                if t_a <= t_f <= t_b:
                    shift_badge.set_text("CURRENT REVERSAL SHIFT!")
                    shift_badge.get_bbox_patch().set_facecolor("#dc2626")
                    shift_badge.get_bbox_patch().set_alpha(0.92)
                elif t_f > t_b:
                    shift_badge.set_text("POST-REVERSAL REGIME")
                    shift_badge.get_bbox_patch().set_facecolor("#7c3aed")
                    shift_badge.get_bbox_patch().set_alpha(0.85)
                else:
                    shift_badge.set_text("PRE-SHIFT NOMINAL")
                    shift_badge.get_bbox_patch().set_facecolor("#0f766e")
                    shift_badge.get_bbox_patch().set_alpha(0.78)
            return []

        anim = FuncAnimation(fig, _update, frames=n_frames, interval=int(1000 / fps), blit=False)
        out = project_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        anim.save(str(out), writer=PillowWriter(fps=fps))
        plt.close(fig)
        return out
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="绘制全动态海洋场景四时刻演变对比图与 GIF 动画")
    parser.add_argument("--out-dir", type=Path, default=Path("Results/dynamic_v2_nowall_baselines/preview"))
    parser.add_argument("--animate", action="store_true", help="同时生成连续演变 GIF 动画")
    parser.add_argument("--only-animate", action="store_true", help="仅生成 GIF 动画")
    args = parser.parse_args(argv)
    out_dir = project_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        (
            "Results/shared_scenes/dynamic_v2/full/core/random_dynamic_8.json",
            0,
            None,
            (0.0, 60.0, 120.0, 200.0),
            out_dir / "01_random_dynamic_8_evolution.png",
            out_dir / "01_random_dynamic_8.gif",
            "Regular Dynamic Ocean",
            None,
        ),
        (
            "Results/shared_scenes/dynamic_v2/full/structured/structured_dynamic_8.json",
            20,
            None,
            (0.0, 60.0, 120.0, 200.0),
            out_dir / "02_structured_detour_evolution.png",
            out_dir / "02_structured_detour.gif",
            "Structured Detour",
            None,
        ),
        (
            "Results/shared_scenes/dynamic_v2/full/ood/ood_dynamic_8.json",
            0,
            None,
            (0.0, 40.0, 65.0, 130.0),
            out_dir / "03_ood_abrupt_reversal_evolution.png",
            out_dir / "03_ood_abrupt_reversal.gif",
            "OOD Abrupt Reversal",
            (45.0, 51.0),
        ),
    ]
    for sp, idx, cid, ts, out_png, out_gif, prefix, shift_win in specs:
        if not args.only_animate:
            saved = plot_case_evolution(sp, case_index=idx, case_id=cid, times=ts, output_path=out_png, title_prefix=prefix)
            print(f"Saved PNG: {saved}", flush=True)
        if args.animate or args.only_animate:
            saved_gif = animate_case_evolution(
                sp,
                case_index=idx,
                case_id=cid,
                t_end=220.0,
                dt_frame=2.0,
                fps=14,
                output_path=out_gif,
                title_prefix=prefix,
                shift_window=shift_win,
            )
            print(f"Saved GIF: {saved_gif}", flush=True)


if __name__ == "__main__":
    main()
