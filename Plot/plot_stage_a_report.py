"""离线生成进展报告第 4.8 节（阶段 A 能力模型）使用的 3 张核心图表。

所有数据均直接读取已落盘的评估 JSON 与 trajectory.npz，不执行策略推理或环境交互。
输出目录默认为 DevelopmentReport/figures/。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from Decision.capability.features import SAFETY_MARGIN_D0, compute_leg_safety
from Env.env import USVEnv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "DevelopmentReport" / "figures"

V2_REPORT = PROJECT_ROOT / "Results/capability_stage_a/pi_a0/eval_v2_tuned/comparison_report.json"
ORACLE_SUM = PROJECT_ROOT / "Results/capability_stage_a/pi_a0/oracle_structured_beam4/summary.json"
FROZEN_BASE = PROJECT_ROOT / "Results/comparisons/frozen_pi_a_four_decisions_20261104_201551/evaluations"
V2_BASE = PROJECT_ROOT / "Results/capability_stage_a/pi_a0/eval_v2_tuned/evaluations"


def _setup_style():
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    chosen_name = None
    for path in font_candidates:
        if Path(path).is_file():
            fm.fontManager.addfont(path)
            chosen_name = fm.FontProperties(fname=path).get_name()
            break
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ([chosen_name] if chosen_name else []) + ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
        }
    )


def plot_overview(rep: dict, oracle: dict):
    """图 1：随机 100 与结构化 30 上的成功率、无碰撞成功率与碰撞率对比。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), sharey=True)

    c_succ = "#4C78A8"
    c_cf = "#2A9D8F"
    c_coll = "#E76F51"

    panels = [
        (
            axes[0],
            "随机 100 场景（冻结 $\\pi_a^0$）",
            rep["suites"]["random"]["methods"],
            [
                ("nearest", "NN"),
                ("distance_tour", "DT"),
                ("cost_greedy", "CG"),
                ("cost_tour", "CT"),
                ("cap_tour_eff_only", "Cap-Eff"),
                ("cap_tour_balanced3d", "Cap-Bal3D"),
                ("cap_tour_2d_bal", "Cap-2D"),
                ("cap_tour_safe_focus", "Cap-Safe"),
            ],
            3.5,
            None,
        ),
        (
            axes[1],
            "结构化 30 场景（含真实仿真器 Oracle 上界）",
            {
                **rep["suites"]["structured"]["methods"],
                "oracle_sim_beam4": {
                    "success_rate": oracle["success_rate"],
                    "collision_free_success_rate": oracle["collision_free_success_rate"],
                    "collision_rate": oracle["collision_rate"],
                    "seconds_per_decision": oracle["decision"]["seconds_per_decision"],
                },
            },
            [
                ("nearest", "NN"),
                ("distance_tour", "DT"),
                ("cost_greedy", "CG"),
                ("cost_tour", "CT"),
                ("cap_tour_balanced3d", "Cap-Bal3D"),
                ("cap_tour_eff_only", "Cap-Eff"),
                ("cap_tour_2d_bal", "Cap-2D"),
                ("cap_tour_safe_focus", "Cap-Safe"),
                ("oracle_sim_beam4", "Oracle\n(Beam-4)"),
            ],
            3.5,
            7.5,
        ),
    ]

    for ax, title, data, order, sep1, sep2 in panels:
        x = np.arange(len(order))
        w = 0.26
        succ = [100.0 * data[k]["success_rate"] for k, _ in order]
        cf = [100.0 * data[k]["collision_free_success_rate"] for k, _ in order]
        coll = [100.0 * data[k]["collision_rate"] for k, _ in order]

        b1 = ax.bar(x - w, succ, width=w, color=c_succ, label="总成功率", edgecolor="white", linewidth=0.5)
        b2 = ax.bar(x, cf, width=w, color=c_cf, label="无碰撞成功率", edgecolor="white", linewidth=0.5)
        b3 = ax.bar(x + w, coll, width=w, color=c_coll, label="碰撞率", edgecolor="white", linewidth=0.5)

        for bars in (b1, b2, b3):
            for rect in bars:
                h = rect.get_height()
                if h >= 3.0:
                    ax.text(
                        rect.get_x() + rect.get_width() / 2.0,
                        h + 1.1,
                        f"{h:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.0,
                        color="#222222",
                    )

        ax.axvline(sep1, color="#888888", linestyle="--", linewidth=0.9, alpha=0.8)
        if sep2 is not None:
            ax.axvline(sep2, color="#888888", linestyle=":", linewidth=0.9, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in order], rotation=18, ha="right")
        ax.set_title(title, pad=8, fontweight="bold")
        ax.set_ylim(0, 84)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("比例 (%)")
    axes[0].text(
        5.5,
        80.5,
        "阶段 A 单次决策 0.17 s\n（较 CT 0.46 s 快 2.7×）",
        ha="center",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F8FB", edgecolor="#4C78A8", alpha=0.92),
    )
    axes[1].text(
        5.5,
        80.5,
        "Cap-Bal3D: 0.19 s/决策\nOracle: 11.92 s/决策（慢 64×）",
        ha="center",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4FAF8", edgecolor="#2A9D8F", alpha=0.92),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path = OUT_DIR / "stage_a_overview.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _within_scene_corr_frozen():
    """直接从冻结 π_a^0 四决策器评估产物计算同场景去均值 Pearson 相关矩阵。"""
    keys = ["PL", "PT", "EC", "S_smooth", "S_hinge10", "S_neg_min"]
    boat_r = math.hypot(5.0, 2.5) / 2.0
    by_seed: dict[int, list[dict]] = {}
    for m in ("nearest", "distance_tour", "cost_greedy", "cost_tour"):
        mdir = FROZEN_BASE / "random" / m
        eps = json.loads((mdir / "episodes.json").read_text(encoding="utf-8"))
        for e in eps:
            if not e.get("success"):
                continue
            traj = np.load(mdir / e["trajectory_file"])["trajectory"]
            sh, mc, _ = compute_leg_safety(traj[:, :2], e["scene"]["obstacles"], boat_r, dt=0.05, d0=SAFETY_MARGIN_D0)
            by_seed.setdefault(int(e["seed"]), []).append(
                {
                    "PL": float(e["path_length"]),
                    "PT": float(e["elapsed_time"]),
                    "EC": float(e["energy_proxy"]),
                    "S_smooth": float(e["path_smoothness"]),
                    "S_hinge10": float(sh),
                    "S_neg_min": float(-mc),
                }
            )
    rows = []
    for items in by_seed.values():
        if len(items) < 2:
            continue
        means = {k: float(np.mean([x[k] for x in items])) for k in keys}
        for x in items:
            rows.append([x[k] - means[k] for k in keys])
    mat = np.corrcoef(np.asarray(rows, dtype=np.float64), rowvar=False)
    return mat


def plot_corr_and_pareto(rep: dict, oracle: dict):
    """图 2：左为同场景指标相关热图（证明 ω 降维依据）；右为多偏好效率–安全权衡。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # 左图：相关矩阵热图
    corr = _within_scene_corr_frozen()
    labels = ["PL", "PT", "EC", "$S_{\\mathrm{sm}}$", "$S_{\\mathrm{h10}}$", "$-d_{\\min}$"]
    im = ax1.imshow(corr, vmin=-0.1, vmax=1.0, cmap="YlGnBu")
    ax1.set_xticks(range(len(labels)))
    ax1.set_yticks(range(len(labels)))
    ax1.set_xticklabels(labels)
    ax1.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr[i, j]
            ax1.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=8.2,
                color="white" if val > 0.62 else "#111111",
                fontweight="bold" if (i < 3 and j < 3 and i != j) else "normal",
            )
    # 框出高度共线的 {PL, PT, EC} 块
    rect = plt.Rectangle((-0.48, -0.48), 2.96, 2.96, fill=False, edgecolor="#D62728", linewidth=2.0, linestyle="--")
    ax1.add_patch(rect)
    ax1.set_title("同场景去均值相关性（冻结 $\\pi_a^0$，61场景）\n红框 {PL,PT,EC}: PC1=95.1%, 有效维=1.10", pad=8, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson $r$")

    # 右图：效率 (EC) vs 安全裕度 (S_hinge10) 权衡（随机 100 自身成功 + 共同 47 例，以及结构化 30）
    rnd = rep["suites"]["random"]["methods"]
    strc = rep["suites"]["structured"]["methods"]

    # 绘制随机 100 基线
    base_pts = [
        ("nearest", "NN", (8, -4)),
        ("distance_tour", "DT", (-54, 6)),
        ("cost_greedy", "CG", (8, 5)),
        ("cost_tour", "CT", (-54, -8)),
    ]
    for k, name, (dx, dy) in base_pts:
        ax2.scatter(
            rnd[k]["success_energy_proxy_mean"] / 1000.0,
            rnd[k]["success_safety_hinge10_mean"],
            marker="s",
            s=65,
            color="#7F7F7F",
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )
        ax2.annotate(
            f"{name} ({100*rnd[k]['collision_free_success_rate']:.0f}%)",
            (rnd[k]["success_energy_proxy_mean"] / 1000.0, rnd[k]["success_safety_hinge10_mean"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            color="#444444",
        )

    # 绘制随机 100 阶段 A v2 偏好扫描
    cap_rnd = [
        ("cap_tour_eff_only", "Cap-Eff (随机)", "#1F77B4", (6, 14)),
        ("cap_tour_balanced3d", "Cap-Bal3D (随机)", "#2A9D8F", (6, 4)),
        ("cap_tour_2d_bal", "Cap-2D (随机)", "#F4A261", (6, -14)),
        ("cap_tour_safe_focus", "Cap-Safe (随机)", "#E76F51", (-76, -14)),
    ]
    xs_r, ys_r = [], []
    for k, lbl, col, offset in cap_rnd:
        xv = rnd[k]["success_energy_proxy_mean"] / 1000.0
        yv = rnd[k]["success_safety_hinge10_mean"]
        xs_r.append(xv)
        ys_r.append(yv)
        ax2.scatter(xv, yv, marker="o", s=95, color=col, edgecolor="black", linewidth=0.8, zorder=5)
        ax2.annotate(
            f"{lbl.split(' ')[0]} ({100*rnd[k]['collision_free_success_rate']:.0f}%)",
            (xv, yv),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.0,
            color=col,
            fontweight="bold",
        )
    ax2.plot(xs_r, ys_r, color="#2A9D8F", linestyle="--", linewidth=1.3, alpha=0.75, label="阶段 A 随机 100（不同 $\\omega$）")

    # 绘制结构化 30 的 CT、阶段 A 偏好点与 Oracle（用三角形区分）
    cap_str = [
        ("cap_tour_eff_only", "Cap-Eff", "#1F77B4", (6, 6)),
        ("cap_tour_2d_bal", "Cap-2D", "#F4A261", (6, -14)),
        ("cap_tour_safe_focus", "Cap-Safe", "#E76F51", (6, -12)),
    ]
    xs_s, ys_s = [], []
    for k, lbl, col, offset in cap_str:
        xv = strc[k]["success_energy_proxy_mean"] / 1000.0
        yv = strc[k]["success_safety_hinge10_mean"]
        xs_s.append(xv)
        ys_s.append(yv)
        ax2.scatter(xv, yv, marker="^", s=85, color=col, edgecolor="black", linewidth=0.7, zorder=5)
        ax2.annotate(
            f"{lbl}[结构]",
            (xv, yv),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5,
            color=col,
        )
    ax2.plot(xs_s, ys_s, color="#E76F51", linestyle=":", linewidth=1.4, alpha=0.8, label="阶段 A 结构化 30（不同 $\\omega$）")

    # 结构化 CT 与 Oracle
    ax2.scatter(
        strc["cost_tour"]["success_energy_proxy_mean"] / 1000.0,
        strc["cost_tour"]["success_safety_hinge10_mean"],
        marker="^",
        s=75,
        color="#7F7F7F",
        edgecolor="black",
        linewidth=0.6,
        zorder=4,
    )
    ax2.annotate(
        "CT[结构] (33%)",
        (strc["cost_tour"]["success_energy_proxy_mean"] / 1000.0, strc["cost_tour"]["success_safety_hinge10_mean"]),
        xytext=(-72, -2),
        textcoords="offset points",
        fontsize=7.6,
        color="#444444",
    )
    ax2.scatter(
        oracle["success_energy_proxy_mean"] / 1000.0,
        oracle["success_safety_hinge10_mean"],
        marker="*",
        s=155,
        color="#D62728",
        edgecolor="black",
        linewidth=0.6,
        zorder=6,
        label="Oracle Beam-4（结构化 30）",
    )
    ax2.annotate(
        "Oracle[结构] (43%)",
        (oracle["success_energy_proxy_mean"] / 1000.0, oracle["success_safety_hinge10_mean"]),
        xytext=(6, -12),
        textcoords="offset points",
        fontsize=7.8,
        color="#D62728",
        fontweight="bold",
    )

    ax2.set_xlabel("成功回合平均推力积分代理 EC ($10^3$ N$\\cdot$s，越小越省能)")
    ax2.set_ylabel("成功回合平均安全裕度代价 $S_{\\mathrm{hinge10}}$（越小越安全）")
    ax2.set_title("多偏好 $\\omega$ 效率–安全权衡（括号内为无碰撞成功率）", pad=8, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.set_xlim(510, 705)
    ax2.set_ylim(500, 1860)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88)

    fig.tight_layout()
    out_path = OUT_DIR / "stage_a_corr_pareto.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_single_episode(ax, ep_dir: Path, title_prefix: str):
    """在指定 Axes 上绘制单回合海流场、障碍、途径点访问顺序、真实轨迹与碰撞点。"""
    scene = json.loads((ep_dir / "scene.json").read_text(encoding="utf-8"))
    rec = json.loads((ep_dir / "record.json").read_text(encoding="utf-8"))
    traj = np.load(ep_dir / "trajectory.npz")["trajectory"]
    boat_r = math.hypot(5.0, 2.5) / 2.0

    # 构建临时环境仅用于计算海流向量场
    env = USVEnv(**scene)
    try:
        gx, gy = np.meshgrid(np.linspace(8, 192, 17), np.linspace(8, 192, 17))
        uv = env.get_current_velocity(gx, gy)
    finally:
        env.close()

    ax.quiver(gx, gy, uv[..., 0], uv[..., 1], color="#B8D0E6", alpha=0.75, scale=28, width=0.003)

    # 涡旋核心示意圈
    for v in scene.get("vortices", []):
        ax.add_patch(
            Circle(
                (v["x"], v["y"]),
                v["core_radius"],
                facecolor="#DCEEFB",
                edgecolor="#7BAFD4",
                linestyle="--",
                linewidth=0.8,
                alpha=0.45,
            )
        )

    # 障碍物（实心物理圆 + 虚线船体安全膨胀边界）
    obs_list = scene.get("obstacles", [])
    for o in obs_list:
        ax.add_patch(Circle((o["x"], o["y"]), o["radius"], facecolor="#4A5568", edgecolor="#1A202C", linewidth=0.8, zorder=3))
        ax.add_patch(
            Circle(
                (o["x"], o["y"]),
                o["radius"] + boat_r,
                facecolor="none",
                edgecolor="#A0AEC0",
                linestyle=":",
                linewidth=0.6,
                zorder=2,
            )
        )

    # 绘制轨迹并标出碰撞子步
    xy = traj[:, :2]
    ax.plot(xy[:, 0], xy[:, 1], color="#1D4ED8" if (rec["success"] and not rec["collision"]) else "#B91C1C", linewidth=1.6, alpha=0.92, zorder=4)

    # 精确检出碰撞子步
    if obs_list:
        obs_arr = np.array([[o["x"], o["y"], o["radius"] + boat_r] for o in obs_list], dtype=np.float64)
        diff = xy[:, None, :] - obs_arr[None, :, :2]
        clears = np.min(np.hypot(diff[..., 0], diff[..., 1]) - obs_arr[None, :, 2], axis=1)
        hit = clears <= 0.0
        if np.any(hit):
            ax.scatter(xy[hit, 0], xy[hit, 1], color="#EF4444", s=14, zorder=7, label="碰撞接触点")

    # 起点/基地
    st = scene["start"]
    ax.scatter([st[0]], [st[1]], marker="*", s=160, color="#F59E0B", edgecolor="black", linewidth=0.7, zorder=6)

    # 途径点与访问次序编号
    wps = np.asarray(scene["waypoints"], dtype=np.float64)
    visit_order = rec.get("visit_order", [])
    order_rank = {int(idx): rank + 1 for rank, idx in enumerate(visit_order)}
    for idx, (wx, wy) in enumerate(wps):
        visited_flag = bool(rec["visited"][idx])
        ax.scatter(
            [wx],
            [wy],
            s=58,
            color="#10B981" if visited_flag else "#9CA3AF",
            edgecolor="black",
            linewidth=0.7,
            zorder=5,
        )
        tag = f"#{order_rank[idx]}" if idx in order_rank else "未访"
        ax.text(wx + 2.8, wy + 2.5, tag, fontsize=7.5, fontweight="bold", color="#111827", zorder=8)

    sh, mc, _ = compute_leg_safety(xy, obs_list, boat_r, dt=0.05, d0=SAFETY_MARGIN_D0)
    status = "无碰撞成功" if (rec["success"] and not rec["collision"]) else ("带碰撞成功" if rec["success"] else ("碰撞+超时" if rec["collision"] else "受困超时"))
    ax.set_title(
        f"{title_prefix} | {status}\nPL={rec['path_length']:.0f}m, PT={rec['elapsed_time']:.0f}s, $S_{{\\mathrm{{h10}}}}$={sh:.0f}, $d_{{\\min}}$={mc:.2f}m",
        fontsize=8.6,
        pad=5,
    )
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 200)
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")


def plot_case_trajectories():
    """图 3：典型结构化场景轨迹对比（detour_07 与 turn_07，CT vs. 阶段 A v2 Cap-Bal3D）。"""
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 9.6))

    ct_eps = json.loads((FROZEN_BASE / "structured/cost_tour/episodes.json").read_text(encoding="utf-8"))
    v2_eps = json.loads((V2_BASE / "structured/cap_tour_balanced3d/episodes.json").read_text(encoding="utf-8"))
    ct_by_id = {e["case_id"]: (FROZEN_BASE / "structured/cost_tour" / Path(e["trajectory_file"]).parent) for e in ct_eps}
    v2_by_id = {e["case_id"]: (V2_BASE / "structured/cap_tour_balanced3d" / Path(e["trajectory_file"]).parent) for e in v2_eps}

    _plot_single_episode(axes[0, 0], ct_by_id["detour_07"], "绕行场景 detour_07：标定启发式 CT")
    _plot_single_episode(axes[0, 1], v2_by_id["detour_07"], "绕行场景 detour_07：阶段 A Cap-Bal3D")
    _plot_single_episode(axes[1, 0], ct_by_id["turn_07"], "转向场景 turn_07：标定启发式 CT")
    _plot_single_episode(axes[1, 1], v2_by_id["turn_07"], "转向场景 turn_07：阶段 A Cap-Bal3D")

    fig.tight_layout(h_pad=1.6, w_pad=1.2)
    out_path = OUT_DIR / "stage_a_case_trajectories.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    _setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep = json.loads(V2_REPORT.read_text(encoding="utf-8"))
    oracle = json.loads(ORACLE_SUM.read_text(encoding="utf-8"))

    p1 = plot_overview(rep, oracle)
    p2 = plot_corr_and_pareto(rep, oracle)
    p3 = plot_case_trajectories()
    print("Generated figures:")
    for p in (p1, p2, p3):
        print(" ", p)


if __name__ == "__main__":
    main()
