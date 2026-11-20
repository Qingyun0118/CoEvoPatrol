"""离线生成进展报告第 4.10 节（阶段 D 决策-控制协同演化）使用的核心综合图表。

所有数据均直接读取已落盘的评估 JSON，不执行策略推理或环境交互。
输出路径：DevelopmentReport/figures/stage_d_coevo_summary.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "DevelopmentReport" / "figures"

DRIFT_R1 = PROJECT_ROOT / "Results/capability_stage_d/capability_r1/drift_report.json"
DRIFT_R2 = PROJECT_ROOT / "Results/capability_stage_d/capability_r2/drift_report.json"
R1_RANDOM = (
    PROJECT_ROOT
    / "Results/capability_stage_d/round1/TD3/pi1_capability_tour/20261119_231745_276808/closed/seed_0/evaluations/test_random/summary.json"
)
STAGE_D_REP = PROJECT_ROOT / "Results/capability_stage_d/eval_coevo_r2/stage_d_report.json"
STAGE_A_REP = PROJECT_ROOT / "Results/capability_stage_a/pi_a0/eval_v2_tuned/comparison_report.json"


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
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.spines.top": False,
            "savefig.dpi": 300,
        }
    )


def main():
    _setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    d1 = json.loads(DRIFT_R1.read_text(encoding="utf-8"))
    d2 = json.loads(DRIFT_R2.read_text(encoding="utf-8"))
    r1_rand = json.loads(R1_RANDOM.read_text(encoding="utf-8"))
    sd = json.loads(STAGE_D_REP.read_text(encoding="utf-8"))
    sa = json.loads(STAGE_A_REP.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.35))
    val_bbox = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86)

    # ---- Panel (a): 能力漂移与交替刷新收敛 ----
    ax0 = axes[0]
    stages = [
        "$C^{(0)}$ 评 $\\pi_a^{(1)}$\n(R1 刷新前)",
        "$C^{(1)}$ 评 $\\pi_a^{(1)}$\n(R1 刷新后)",
        "$C^{(1)}$ 评 $\\pi_a^{(2)}$\n(R2 刷新前)",
        "$C^{(2)}$ 评 $\\pi_a^{(2)}$\n(R2 刷新后)",
    ]
    evals = [
        d1["prev_on_new_controller"],
        d1["new_on_new_controller"],
        d2["prev_on_new_controller"],
        d2["new_on_new_controller"],
    ]
    pl_mae = [e["costs"]["path_length"]["mae"] for e in evals]
    pt_mae = [e["costs"]["elapsed_time"]["mae"] for e in evals]
    coll_auc = [e["p_coll_auc"] for e in evals]

    x0 = np.arange(len(stages))
    w0 = 0.30
    b_pl = ax0.bar(x0 - w0 / 2, pl_mae, width=w0, color="#4C78A8", label="$PL$ MAE (m)")
    b_pt = ax0.bar(x0 + w0 / 2, pt_mae, width=w0, color="#F4A261", label="$PT$ MAE (s)")
    ax0.set_ylabel("航段预测平均绝对误差 (MAE)")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(stages)
    ax0.set_ylim(0, 45)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)

    for bar in list(b_pl) + list(b_pt):
        h = bar.get_height()
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.7,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )

    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    ax0_r.plot(
        x0,
        coll_auc,
        color="#1F7A6E",
        marker="o",
        linewidth=2.1,
        markersize=5.5,
        label="碰撞风险 ROC-AUC",
    )
    for xi, yi in zip(x0, coll_auc):
        ax0_r.text(
            xi,
            yi + 0.011,
            f"{yi:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.7,
            color="#1F7A6E",
            fontweight="bold",
            bbox=val_bbox,
        )
    ax0_r.set_ylabel("碰撞预测 ROC-AUC", color="#1F7A6E")
    ax0_r.set_ylim(0.70, 1.03)

    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.56, 0.99), frameon=True, facecolor="white", framealpha=0.92)
    ax0.set_title("(a) 跨轮次能力漂移与交替刷新收敛")

    # ---- Panel (b): 随机 100 场景演化过程与基线对比 ----
    ax1 = axes[1]
    rand_items = [
        ("冻结 $\\pi_a^0$\n(Bal3D)", sa["suites"]["random"]["methods"]["cap_tour_balanced3d"]["collision_free_success_rate"] * 100.0, None),
        ("微调 DT", 96.0, 5.642),
        ("微调 CT\n(原奖励)", 91.0, 6.007),
        ("微调 CT$^*$\n(对齐重标)", 98.0, 4.849),
        ("演化 R1\n(Bal3D)", r1_rand["collision_free_success_rate"] * 100.0, r1_rand["success_actual_cost_mean"]),
        ("演化 R2\n(Bal3D)", sd["suites"]["random"]["cap_bal3d"]["collision_free_success_rate"] * 100.0, sd["suites"]["random"]["cap_bal3d"]["success_actual_cost_mean"]),
        ("演化 R2\n(J-Align)", sd["suites"]["random"]["cap_j_aligned"]["collision_free_success_rate"] * 100.0, sd["suites"]["random"]["cap_j_aligned"]["success_actual_cost_mean"]),
    ]
    x1 = np.arange(len(rand_items))
    cf1 = [it[1] for it in rand_items]
    colors1 = ["#9AA5B1", "#7F9EB2", "#7F9EB2", "#4C78A8", "#E9C46A", "#2A9D8F", "#1F7A6E"]
    bars1 = ax1.bar(x1, cf1, width=0.52, color=colors1, label="无碰撞成功率 (%)")
    ax1.set_ylabel("无碰撞成功率 (%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([it[0] for it in rand_items], fontsize=7.9)
    ax1.set_ylim(45, 110)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    valid_x1 = [i for i, it in enumerate(rand_items) if it[2] is not None]
    valid_j1 = [rand_items[i][2] for i in valid_x1]
    ax1_r.plot(valid_x1, valid_j1, color="#D1493F", marker="s", linewidth=2.1, markersize=5.5, label="成功综合代价 $J$")
    for xi, ji in zip(valid_x1, valid_j1):
        ax1_r.text(
            xi,
            ji + 0.11,
            f"{ji:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#B8332A",
            fontweight="bold",
            bbox=val_bbox,
        )
    ax1_r.set_ylabel("成功回合真实综合代价 $J$ (越低越好)", color="#B8332A")
    ax1_r.set_ylim(4.2, 7.1)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.01, 0.96), frameon=True, facecolor="white", framealpha=0.92)
    ax1.set_title("(b) 随机 100 场景：跨轮次演化与微调对比")

    # ---- Panel (c): 结构化 30 场景多偏好与基线对比 ----
    ax2 = axes[2]
    struct_items = [
        ("冻结 $\\pi_a^0$\n(Bal3D)", sa["suites"]["structured"]["methods"]["cap_tour_balanced3d"]["collision_free_success_rate"] * 100.0, None),
        ("微调 NN", 70.0, 10.736),
        ("微调 DT", 90.0, 6.697),
        ("微调 CT$^*$\n(对齐重标)", 96.7, 5.038),
        ("演化 R2\n(J-Align)", sd["suites"]["structured"]["cap_j_aligned"]["collision_free_success_rate"] * 100.0, sd["suites"]["structured"]["cap_j_aligned"]["success_actual_cost_mean"]),
        ("演化 R2\n(Bal3D)", sd["suites"]["structured"]["cap_bal3d"]["collision_free_success_rate"] * 100.0, sd["suites"]["structured"]["cap_bal3d"]["success_actual_cost_mean"]),
        ("演化 R2\n(Safe)", sd["suites"]["structured"]["cap_safe_focus"]["collision_free_success_rate"] * 100.0, sd["suites"]["structured"]["cap_safe_focus"]["success_actual_cost_mean"]),
    ]
    x2 = np.arange(len(struct_items))
    cf2 = [it[1] for it in struct_items]
    colors2 = ["#9AA5B1", "#7F9EB2", "#7F9EB2", "#4C78A8", "#2A9D8F", "#2A9D8F", "#1F7A6E"]
    bars2 = ax2.bar(x2, cf2, width=0.52, color=colors2, label="无碰撞成功率 (%)")
    ax2.set_ylabel("无碰撞成功率 (%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([it[0] for it in struct_items], fontsize=7.9)
    ax2.set_ylim(40, 110)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    valid_x2 = [i for i, it in enumerate(struct_items) if it[2] is not None]
    valid_j2 = [struct_items[i][2] for i in valid_x2]
    ax2_r.plot(valid_x2, valid_j2, color="#D1493F", marker="s", linewidth=2.1, markersize=5.5, label="成功综合代价 $J$")
    for xi, ji in zip(valid_x2, valid_j2):
        ax2_r.text(
            xi,
            ji + 0.22,
            f"{ji:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#B8332A",
            fontweight="bold",
            bbox=val_bbox,
        )
    ax2_r.set_ylabel("成功回合真实综合代价 $J$ (越低越好)", color="#B8332A")
    ax2_r.set_ylim(4.2, 11.9)
    ax2.set_title("(c) 结构化 30 场景：协同演化与零样本偏好切换")

    fig.tight_layout()
    out_path = OUT_DIR / "stage_d_coevo_summary.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成图表：{out_path}")


if __name__ == "__main__":
    main()
