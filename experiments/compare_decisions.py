"""复用统一评估循环比较五种任务中的目标决策器，并离线生成指标与轨迹图。"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np

from experiments.compare import METRICS, compare_checkpoints, parse_decisions
from runtime import project_path, timestamp, write_json


SCENARIOS = {
    "baseline": ("原任务基线", (3, 10, 4)),
    "waypoints": ("增加途径点", (6, 10, 4)),
    "obstacles": ("增加障碍物", (3, 20, 4)),
    "vortices": ("增加涡旋", (3, 10, 8)),
    "combined": ("联合增加", (6, 20, 8)),
}


def scenario_configs(task_config, output_dir):
    """每组只改变对象数量，独立缓存避免复用不同任务的快照。"""
    output_dir = project_path(output_dir)
    result = {}
    for name, (title, counts) in SCENARIOS.items():
        config = copy.deepcopy(task_config)
        for key, value in zip(("num_waypoints", "num_obstacles", "num_vortices"), counts):
            config["env"][key] = value
        for key in ("waypoints", "obstacles", "vortices"):
            config["env"][key] = None
        config["evaluation"]["suite_root"] = str(output_dir / "scene_suites" / name)
        result[name] = {"label": title, "counts": list(counts), "config": config}
    return result


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _setup_plots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "svg.fonttype": "none"})
    return plt


def _save(fig, output_dir, stem, plt):
    for suffix in ("png", "svg"):
        fig.savefig(output_dir / f"{stem}.{suffix}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_results(results, output_dir):
    """绘图仅消费已保存数据，不调用策略或生成新评估经验。"""
    plt = _setup_plots()
    from matplotlib.patches import Circle
    from Env.env import USVEnv

    output_dir = Path(output_dir)
    labels = list(next(iter(results.values()))["comparison"]["models"])
    sample_count = next(iter(next(iter(results.values()))["models"].values()))["summary"]["num_episodes"]
    colors = plt.get_cmap("tab10").colors
    x = np.arange(len(results))
    ticks = [s["label"] + "\n" + "/".join(map(str, s["counts"])) for s in results.values()]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), layout="constrained")
    for ax, metric, title in zip(axes, ("success_rate", "collision_free_success_rate", "visit_fraction_mean"),
                                 ("完整成功率(%)", "无碰撞成功率(%)", "平均访问比例(%)")):
        for i, label in enumerate(labels):
            values = [100 * (s["models"][label][metric] if metric == "visit_fraction_mean"
                            else s["models"][label]["summary"][metric]) for s in results.values()]
            width = .8 / len(labels)
            bars = ax.bar(x + (i - (len(labels) - 1) / 2) * width, values, width=width * .95,
                          color=colors[i % len(colors)], label=label)
            ax.bar_label(bars, labels=[f"{v:g}" for v in values], fontsize=8, padding=2)
        ax.set(xticks=x, xticklabels=ticks, ylim=(0, 113), ylabel=title, title=title)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncol=len(labels), frameon=False)
    fig.suptitle(f"固定任务场景中的控制策略与目标决策器对比 | 每任务每模型{sample_count}回合"
                 + ("（缩小样本的集成检查）" if sample_count < 100 else ""))
    _save(fig, output_dir, "decision_overview", plt)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    for ax, metric, title in zip(axes.flat, METRICS,
                                 ("航程(m)", "仿真时间(s)", "能耗代理(千N·s)", "平滑度(rad²)")):
        scale = 1000 if metric == "energy_proxy" else 1
        has_values = False
        for i, label in enumerate(labels):
            values = [s["comparison"]["common_success"]["metrics"][label][f"{metric}_mean"]
                      for s in results.values()]
            values = [np.nan if value is None else value / scale for value in values]
            has_values = has_values or any(np.isfinite(value) for value in values)
            width = .8 / len(labels)
            bars = ax.bar(x + (i - (len(labels) - 1) / 2) * width, values, width=width * .95,
                          color=colors[i % len(colors)], label=label)
            ax.bar_label(bars, labels=[f"{v:.1f}" if np.isfinite(v) else "" for v in values],
                         fontsize=8, padding=2)
        ax.set(xticks=x, xticklabels=ticks, ylabel=title, title=title + "；越低越好")
        ax.margins(y=.2)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
        if not has_values:
            ax.set(ylim=(0, 1), yticks=[])
            ax.text(.5, .5, "无共同成功样本，不计算效率", transform=ax.transAxes, ha="center", color="#6b7280")
    handles, legend = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncol=len(labels), frameon=False)
    sizes = " / ".join(str(s["comparison"]["common_success"]["num_cases"]) for s in results.values())
    fig.suptitle("同任务共同成功场景的配对效率\n样本数：" + sizes + "；空集不画成零，能耗代理不是焦耳")
    _save(fig, output_dir, "decision_common_efficiency", plt)

    figures = output_dir / "figures"
    figures.mkdir(exist_ok=True)
    for name, scenario in results.items():
        indexed = {label: {r["seed"]: r for r in _read(Path(model["output_dir"]) / "episodes.json")}
                   for label, model in scenario["comparison"]["models"].items()}
        seeds = sorted(next(iter(indexed.values())))
        seed = 20000 if 20000 in seeds else seeds[0]
        first = indexed[labels[0]][seed]
        scene = first["scene"]
        env = USVEnv(**scene)
        env.reset(seed=seed)
        fig = plt.figure(figsize=(6.3 * len(labels), 8.0))
        grid = fig.add_gridspec(2, len(labels), height_ratios=(5, 1.1), hspace=.20)
        for i, label in enumerate(labels):
            record = indexed[label][seed]
            assert record["scene"] == scene
            model_dir = Path(scenario["comparison"]["models"][label]["output_dir"])
            with np.load(model_dir / record["trajectory_file"], allow_pickle=False) as saved:
                xy = saved["trajectory"][:, :2]
            ax = fig.add_subplot(grid[0, i])
            xx, yy = np.meshgrid(np.linspace(0, env.width, 70), np.linspace(0, env.height, 70))
            speed = np.linalg.norm(env.get_current_velocity(xx, yy), axis=-1)
            ax.pcolormesh(xx, yy, speed, shading="auto", cmap="Blues", alpha=.30,
                          vmin=0, vmax=max(float(speed.max()), 1e-9), rasterized=True)
            for obstacle in scene["obstacles"]:
                ax.add_patch(Circle((obstacle["x"], obstacle["y"]), obstacle["radius"], color="#687078"))
            for vortex in scene["vortices"]:
                ax.add_patch(Circle((vortex["x"], vortex["y"]), vortex["core_radius"], fill=False,
                                    color="#7a8c96", linestyle="--", linewidth=.8))
            for j, waypoint in enumerate(scene["waypoints"]):
                ax.scatter(*waypoint, color="#f6d866", marker="D", edgecolors="#384148", zorder=5)
                ax.annotate(f"W{j + 1}", waypoint, xytext=(5, 5), textcoords="offset points", fontsize=9)
            ax.scatter(*scene["start"], marker="*", s=130, color="#f6d866", edgecolors="#384148", zorder=6)
            ax.plot(xy[:, 0], xy[:, 1], color=colors[i % len(colors)], linewidth=1.7)
            ax.scatter(*xy[-1], marker="o" if record["success"] else "x", color=colors[i % len(colors)], zorder=7)
            ax.set(xlim=(0, env.width), ylim=(0, env.height), xlabel="X / m", ylabel="Y / m", title=label)
            ax.set_aspect("equal")
            ax.grid(alpha=.12)
            text_ax = fig.add_subplot(grid[1, i])
            text_ax.axis("off")
            status = "成功" if record["success"] else "超时"
            order = "→".join(f"W{j + 1}" for j in record.get("visit_order", []))
            text_ax.text(0, 1, f"{status}；访问{record['num_visited']}/{scenario['counts'][0]}；碰撞{record['collision_steps']}步\n"
                         f"PL={record['path_length']:.1f}m；PT={record['elapsed_time']:.2f}s\n"
                         f"EC={record['energy_proxy']:,.0f}N·s；S={record['path_smoothness']:.2f}rad²\n{order}",
                         va="top", fontsize=10, linespacing=1.5)
        env.close()
        fig.suptitle(scenario["label"] + f" | seed {seed} | 途径点/障碍/涡旋=" +
                     "/".join(map(str, scenario["counts"])), fontsize=14)
        fig.subplots_adjust(top=.90, bottom=.05, left=.04, right=.98, wspace=.25)
        fig.text(.5, .01, "灰圆为障碍，虚线圈为涡核；背景真实流场仅供可视化，启发式决策只使用当前位置海流。",
                 ha="center", fontsize=9, color="#5f6971")
        _save(fig, figures, name + f"_seed_{seed}", plt)
        scenario["trajectory_figure"] = str(Path("figures") / f"{name}_seed_{seed}.png")


def write_report(results, output_dir):
    """将真实任务指标与决策器估计/耗时诊断放在不同字段与表格。"""
    headers = ["任务", "模型", "决策器", "成功率", "无碰撞成功率", "碰撞率", "平均碰撞步", "超时",
               "平均访问比例", "成功PL(m)", "成功PT(s)", "成功EC(N·s)", "成功S(rad²)"]
    rows, csv_rows = [], []
    for name, scenario in results.items():
        for label, model in scenario["models"].items():
            s = model["summary"]
            strategy = scenario["comparison"]["models"][label].get("decision", {}).get("strategy", "nearest")
            efficiencies = [s[f"success_{metric}_mean"] for metric in METRICS]
            rows.append([scenario["label"], label, strategy, f"{s['success_rate']:.0%}",
                         f"{s['collision_free_success_rate']:.0%}", f"{s['collision_rate']:.0%}",
                         f"{s['collision_steps_mean']:.2f}", str(s["timeout_count"]),
                         f"{model['visit_fraction_mean']:.1%}"] +
                        ["—" if value is None else f"{value:.3f}" for value in efficiencies])
            csv_rows.append({"scenario": name, "model": label, "strategy": strategy,
                             **s, "visit_fraction_mean": model["visit_fraction_mean"]})
    with (output_dir / "comparison_table.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in csv_rows for k in row)))
        writer.writeheader()
        for row in csv_rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value
                             for key, value in row.items()})
    sample_counts = sorted({model["summary"]["num_episodes"] for scenario in results.values()
                            for model in scenario["models"].values()})
    sample_note = "每任务每模型回合数：" + "/".join(map(str, sample_counts)) + "。"
    if min(sample_counts) < 100:
        sample_note += "这是缩小样本的集成检查，不代表完整100场景性能比较。"
    lines = ["# 启发式决策器五任务对比", "", sample_note, "",
             "同一任务内模型共用完整布局、初始状态及感知种子。控制策略固定为指定检查点，不重新选模或训练。不同任务的随机布局不要求相同。", "",
             "| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.extend(["", "成功效率仅统计各模型自身成功回合；跨模型配对效率使用各任务comparison.json中的共同成功集，覆盖率为空时不计算。能耗代理为N·s，并非焦耳。", "",
                  "规划代价是启发式估计，真实PL/PT/EC/S来自环境累计；各回合decision.trace分别保存估计与实际航段代价。", ""])
    if (output_dir / "decision_overview.png").exists():
        lines.extend(["![任务能力与安全性](decision_overview.png)", "",
                      "![共同成功集效率](decision_common_efficiency.png)", ""])
    lines.extend(["## 决策器诊断", "",
                  "| 任务 | 模型 | 决策次数 | 规划总耗时(s) | 不可行候选 | 最近邻退回 |",
                  "|---|---|---:|---:|---:|---:|"])
    for scenario in results.values():
        for label, model in scenario["models"].items():
            d = model["summary"].get("decision", {})
            values = [d.get(key) for key in ("decision_count", "planning_seconds", "infeasible_candidates", "fallback_count")]
            lines.append("| " + " | ".join([scenario["label"], label] +
                         ["—" if value is None else str(value) for value in values]) + " |")
    lines.extend(["", "最近邻旧实现不记录额外规划诊断，缺失值不代表零开销。", ""])
    lines.extend(["", "## 固定首例轨迹", "", "固定展示seed20000；若自定义种子不含该值，则展示最小种子。失败回合的航程和时间只用于行为解释，不混入成功效率。", ""])
    for scenario in results.values():
        if "trajectory_figure" in scenario:
            lines.extend(["### " + scenario["label"], "", "![同场景轨迹](" + scenario["trajectory_figure"] + ")", ""])
    lines.extend(["## 使用范围", "", "各模型决策配置、原检查点来源与训练成本见各任务comparison.json。相同决策规则不保证访问顺序相同。当前结果只描述指定固定策略，不代表跨训练种子的普遍优劣。", ""])
    (output_dir / "analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def compare_scenarios(checkpoints, task_config, *, device="auto", output_dir=None,
                      decisions=None, calibration=None, plots=True):
    """只调度现有compare_checkpoints，不复制环境执行循环。"""
    output_dir = project_path(output_dir or Path("Results/comparisons") / ("decisions_" + timestamp()))
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = scenario_configs(task_config, output_dir)
    for name, scenario in scenarios.items():
        config = scenario.pop("config")
        config_path = output_dir / "configs" / f"{name}.json"
        write_json(config_path, config)
        result = compare_checkpoints(checkpoints, config, device=device, output_dir=output_dir / name,
                                     decisions=decisions, calibration=calibration)
        scenario["task_config"] = str(config_path)
        scenario["comparison"] = result
        scenario["models"] = {label: {"summary": model["summary"],
                                       "visit_fraction_mean": model["summary"]["num_visited_mean"] / scenario["counts"][0]}
                              for label, model in result["models"].items()}
    if plots:
        plot_results(scenarios, output_dir)
    write_report(scenarios, output_dir)
    report = {"scenarios": scenarios, "checkpoints": dict((label, str(path)) for label, path in checkpoints),
              "decision_overrides": decisions or {}, "device": device}
    write_json(output_dir / "generalization.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="三类目标决策器的五任务统一评估，不训练")
    parser.add_argument("--checkpoint", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--decision", action="append", metavar="LABEL=STRATEGY")
    parser.add_argument("--decision-calibration", type=Path)
    parser.add_argument("--task-config", type=Path, default=Path("experiments/final_task.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--episodes", type=int, help="短程检查时仅取配置中前N个测试种子")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    checkpoints = []
    for entry in args.checkpoint:
        label, separator, path = entry.partition("=")
        if not separator or not label.strip() or not path:
            parser.error("--checkpoint 必须采用LABEL=PATH")
        checkpoints.append((label, path))
    decisions = parse_decisions(parser, args.decision, {label for label, _ in checkpoints})
    task = _read(project_path(args.task_config))
    if args.episodes is not None:
        if args.episodes <= 0 or args.episodes > len(task["evaluation"]["test_seeds"]):
            parser.error("--episodes须在1与配置测试种子数之间")
        task["evaluation"]["test_seeds"] = task["evaluation"]["test_seeds"][:args.episodes]
    return compare_scenarios(checkpoints, task, device=args.device, output_dir=args.output_dir,
                             decisions=decisions, calibration=args.decision_calibration,
                             plots=not args.no_plots)


if __name__ == "__main__":
    main()
