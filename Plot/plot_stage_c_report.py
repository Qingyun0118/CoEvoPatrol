"""离线生成进展报告阶段 C（大尺度注意力指针网络与混合二阶规划）核心图表。

所有数据均直接读取已落盘的评估 JSON，不执行策略推理或环境交互。
输出路径：DevelopmentReport/figures/stage_c_scaling_summary.png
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

TRAIN_REP = PROJECT_ROOT / "Results/capability_stage_c/model/training_report.json"
EVAL_REP = PROJECT_ROOT / "Results/capability_stage_c/eval/stage_c_report.json"
STAGE_D_REP = PROJECT_ROOT / "Results/capability_stage_d/eval_coevo_r2/stage_d_report.json"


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

    tr = json.loads(TRAIN_REP.read_text(encoding="utf-8"))
    ev = json.loads(EVAL_REP.read_text(encoding="utf-8"))
    sd = json.loads(STAGE_D_REP.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.35))
    val_bbox = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86)

    # ---- Panel (a): 梦境验证集上指针网络 vs 一阶能力贪心 vs 最近邻 ----
    ax0 = axes[0]
    ve = tr["val_evaluation"]
    m_names = ["最近邻\n(NN)", "一阶能力贪心\n(Cap-Greedy)", "指针网络 $\\pi_H$\n(阶段C Top-1)", "指针网络 $\\pi_H$\n(阶段C Top-4)"]
    accs = [
        ve["nearest_top1_acc"] * 100.0,
        ve["cap_greedy_top1_acc"] * 100.0,
        ve["pointer_top1_acc"] * 100.0,
        ve["pointer_top4_recall"] * 100.0,
    ]
    regrets = [
        ve["nearest_mean_q_regret"],
        ve["cap_greedy_mean_q_regret"],
        ve["pointer_mean_q_regret"],
    ]
    x0 = np.arange(len(m_names))
    colors0 = ["#9AA5B1", "#E9C46A", "#2A9D8F", "#1F7A6E"]
    bars0 = ax0.bar(x0, accs, width=0.48, color=colors0, label="二阶专家首动作命中率 (%)")
    ax0.set_ylabel("二阶专家首动作命中/召回率 (%)")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(m_names, fontsize=8.0)
    ax0.set_ylim(0, 114)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars0:
        h = bar.get_height()
        ax0.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6)

    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    ax0_r.plot([0, 1, 2], regrets, color="#D1493F", marker="s", linewidth=2.1, markersize=5.5, label="二阶巡回代价遗憾 $\\Delta Q$")
    for xi, ri in zip([0, 1, 2], regrets):
        ax0_r.text(
            xi,
            ri + 0.08 * max(regrets),
            f"{ri:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#B8332A",
            fontweight="bold",
            bbox=val_bbox,
        )
    ax0_r.set_ylabel("单步直选二阶巡回代价遗憾 $\\Delta Q$", color="#B8332A")
    ax0_r.set_ylim(0, max(regrets) * 1.38)

    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    ax0.set_title("(a) 梦境验证集：指针网络全局前瞻精度")

    # ---- Panel (b): 规模扩展 N=8, 10, 12, 15 下各方法的无碰撞成功率 ----
    ax1 = axes[1]
    scales_labels = ["$N=8$\n(结构化30)", "$N=10$\n(随机30)", "$N=12$\n(随机30)", "$N=15$\n(随机30)"]
    suite_keys = ["structured_8", "scale_10", "scale_12", "scale_15"]

    series = [
        ("最近邻 (NN)", "nearest", "#9AA5B1", "o--"),
        ("能力贪心 (Cap-Greedy)", "cap_greedy_bal3d", "#E9C46A", "^--"),
        ("纯指针直推 (Ptr-Greedy)", "ptr_greedy_bal3d", "#4C78A8", "s-"),
        ("指针二阶规划 (Ptr-Tour-Bal)", "ptr_tour_bal3d", "#2A9D8F", "D-"),
        ("指针安全规划 (Ptr-Tour-Safe)", "ptr_tour_safe", "#1F7A6E", "*-"),
    ]
    x1 = np.arange(len(suite_keys))
    for label, mkey, col, style in series:
        ys = []
        for sk in suite_keys:
            m_dict = ev["suites"][sk]["methods"]
            if mkey in m_dict:
                ys.append(m_dict[mkey]["collision_free_success_rate"] * 100.0)
            elif sk == "structured_8" and mkey == "ptr_tour_bal3d" and "ptr_tour_beam_only" in m_dict:
                ys.append(m_dict["ptr_tour_beam_only"]["collision_free_success_rate"] * 100.0)
            else:
                ys.append(np.nan)
        ax1.plot(x1, ys, style, color=col, linewidth=2.0, markersize=6.0, label=label)

    ax1.set_xticks(x1)
    ax1.set_xticklabels(scales_labels)
    ax1.set_ylabel("无碰撞成功率 (%)")
    ax1.set_ylim(35, 106)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)
    ax1.set_title("(b) $N\\in\\{8,10,12,15\\}$ 规模扩展：无碰撞成功率")

    # ---- Panel (c): 大尺度 N=10, 12, 15 综合代价 J 与单次规划耗时 ----
    ax2 = axes[2]
    large_keys = ["scale_10", "scale_12", "scale_15"]
    large_labels = ["$N=10$", "$N=12$", "$N=15$"]
    x2 = np.arange(len(large_keys))
    w2 = 0.20

    bar_specs = [
        ("nearest", "NN", "#9AA5B1", -1.5 * w2),
        ("cap_greedy_bal3d", "Cap-Greedy", "#E9C46A", -0.5 * w2),
        ("ptr_greedy_bal3d", "Ptr-Greedy", "#4C78A8", 0.5 * w2),
        ("ptr_tour_j_aligned", "Ptr-Tour", "#2A9D8F", 1.5 * w2),
    ]
    for mkey, lbl, col, offset in bar_specs:
        j_vals = [ev["suites"][sk]["methods"][mkey]["success_actual_cost_mean"] for sk in large_keys]
        bs = ax2.bar(x2 + offset, j_vals, width=w2, color=col, label=f"{lbl} 综合 $J$")
        for bar in bs:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(large_labels)
    ax2.set_ylabel("成功回合真实综合代价 $J$ (越低越好)")
    ax2.set_ylim(0, 14.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    t_tour = [ev["suites"][sk]["methods"]["ptr_tour_bal3d"]["seconds_per_decision"] for sk in large_keys]
    t_greedy = [ev["suites"][sk]["methods"]["ptr_greedy_bal3d"]["seconds_per_decision"] for sk in large_keys]
    ax2_r.plot(x2, t_tour, "o-", color="#D1493F", linewidth=2.0, markersize=5.5, label="Ptr-Tour 耗时 (s)")
    ax2_r.plot(x2, t_greedy, "s--", color="#B8332A", linewidth=1.8, markersize=5.0, label="Ptr-Greedy 耗时 (s)")
    for xi, ti in zip(x2, t_tour):
        ax2_r.text(xi, ti + 0.02, f"{ti:.2f}s", ha="center", va="bottom", fontsize=7.5, color="#B8332A", fontweight="bold", bbox=val_bbox)
    ax2_r.set_ylabel("单次决策平均耗时 (s)", color="#B8332A")
    ax2_r.set_ylim(0, max(t_tour) * 1.45)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)
    ax2.set_title("(c) $N\\in\\{10,12,15\\}$ 综合代价 $J$ 与亚秒级规划耗时")

    fig.tight_layout()
    out_path = OUT_DIR / "stage_c_scaling_summary.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成图表：{out_path}")


if __name__ == "__main__":
    main()
