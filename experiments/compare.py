"""在同一缓存任务上比较检查点，保留原始回合和共同成功子集。"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluator import evaluate_suite
from experiments.scenes import load_or_create_suite
from runtime import load_checkpoint, project_path, timestamp, write_json


METRICS = ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")


def training_provenance(metadata, checkpoint=None):
    """只报告检查点已知的训练成本，未知来源不伪造为零。"""
    costs = dict(metadata)
    run_summary_path = None
    if checkpoint is not None:
        candidate = Path(checkpoint).parent.parent / "training_summary.json"
        if candidate.exists():
            completed = json.loads(candidate.read_text(encoding="utf-8"))
            # best 的保存步数不是整次运行成本；仅接受同一配置/种子/实验的完成记录。
            matching = all(completed.get(key) == metadata.get(key)
                           for key in ("experiment", "seed", "config", "final_task"))
            if (completed.get("training_completed") is True and matching
                    and completed.get("global_step", -1) >= metadata.get("global_step", 0)):
                for key in ("training_budget_steps", "new_training_steps", "source_training_steps",
                            "cumulative_training_steps", "source_checkpoint", "training_elapsed_seconds",
                            "current_stage", "stage_name", "pending_stage", "curriculum_completed",
                            "training_completed"):
                    if key in completed:
                        costs[key] = completed[key]
                run_summary_path = str(candidate)
    budget = costs.get("training_budget_steps", costs.get("config", {}).get("training", {}).get("total_timesteps"))
    new_steps = costs.get("new_training_steps", costs.get("global_step"))
    source_steps = costs.get("source_training_steps")
    cumulative = costs.get("cumulative_training_steps")
    if cumulative is None and source_steps is not None and new_steps is not None:
        cumulative = source_steps + new_steps
    return {"experiment": metadata.get("experiment"),
            "training_budget_steps": budget, "new_training_steps": new_steps,
            "source_training_steps": source_steps, "cumulative_training_steps": cumulative,
            "source_checkpoint": costs.get("source_checkpoint"),
            "training_elapsed_seconds": costs.get("training_elapsed_seconds"),
            "current_stage": costs.get("current_stage"), "stage_name": costs.get("stage_name"),
            "pending_stage": costs.get("pending_stage"),
            "curriculum_completed": costs.get("curriculum_completed"),
            "training_completed": costs.get("training_completed"),
            "checkpoint_step": metadata.get("global_step"),
            "checkpoint_stage": metadata.get("current_stage"),
            "checkpoint_stage_name": metadata.get("stage_name"),
            "run_summary_path": run_summary_path,
            "cost_basis": "completed_run" if run_summary_path is not None else "checkpoint_metadata"}


def common_success_metrics(records_by_label):
    """对所有模型共同成功的同一批 case 计算效率，避免成功集不同造成偏差。"""
    if not records_by_label:
        raise ValueError("至少需要一个模型")
    indexed = {label: {record["case_id"]: record for record in records}
               for label, records in records_by_label.items()}
    first_cases = set(next(iter(indexed.values())))
    if any(set(records) != first_cases for records in indexed.values()):
        raise ValueError("模型评估的 case 集合不一致，不能直接比较")
    common = set.intersection(*(set(case for case, record in records.items() if record["success"])
                                for records in indexed.values()))
    case_ids = sorted(common)
    metrics = {label: {f"{metric}_mean": float(np.mean([records[case][metric] for case in case_ids]))
                       if case_ids else None for metric in METRICS}
               for label, records in indexed.items()}
    return {"num_cases": len(case_ids), "num_total_cases": len(first_cases),
            "coverage": len(case_ids) / len(first_cases) if first_cases else None,
            "case_ids": case_ids, "metrics": metrics}


def _cell(value, *, percent=False):
    if value is None:
        return "—"
    if percent:
        return f"{100 * value:.1f}%"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def comparison_markdown(comparison):
    """同时展示全回合成功/碰撞及成功效率，不把 null 写成零。"""
    lines = ["所有模型使用同一完整任务、布局、初始艏向及评估种子。", "",
             "| 模型 | 成功率 | 无碰撞成功率 | 碰撞率 | 平均碰撞步数 | 超时数 | 访问数 | 预算步数 | 新训练步数 | 累计成本步数 | 最终stage |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for label, result in comparison["models"].items():
        s, t = result["summary"], result["training"]
        values = [_cell(label), _cell(s["success_rate"], percent=True),
                  _cell(s["collision_free_success_rate"], percent=True), _cell(s["collision_rate"], percent=True),
                  _cell(s["collision_steps_mean"]), _cell(s["timeout_count"]),
                  _cell(s["num_visited_mean"]), _cell(t["training_budget_steps"]),
                  _cell(t["new_training_steps"]), _cell(t["cumulative_training_steps"]),
                  _cell(t["stage_name"] if t["stage_name"] is not None else t["current_stage"])]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "各模型自身成功回合效率：", "",
                  "| 模型 | 航程(m) | 用时(s) | 能耗代理(N·s) | 平滑度(rad²) |",
                  "|---|---:|---:|---:|---:|"])
    for label, result in comparison["models"].items():
        lines.append("| " + " | ".join([_cell(label)] +
                     [_cell(result["summary"][f"success_{metric}_mean"]) for metric in METRICS]) + " |")
    common = comparison["common_success"]
    lines.extend(["", f"共同成功子集：{common['num_cases']}/{common['num_total_cases']}，覆盖率 {_cell(common['coverage'], percent=True)}。",
                  "", "| 模型 | 航程(m) | 用时(s) | 能耗代理(N·s) | 平滑度(rad²) |",
                  "|---|---:|---:|---:|---:|"])
    for label, metrics in common["metrics"].items():
        lines.append("| " + " | ".join([_cell(label)] + [_cell(metrics[f"{metric}_mean"]) for metric in METRICS]) + " |")
    if "cost_reference" in comparison:
        lines.extend(["", "共享固定尺度下的真实综合代价J（越低越好）：", "",
                      "| 模型 | 自身成功集J | 共同成功集J |", "|---|---:|---:|"])
        for label, model in comparison["models"].items():
            lines.append("| " + " | ".join([_cell(label),
                _cell(model["summary"].get("success_actual_cost_mean")),
                _cell(common["metrics"][label].get("actual_cost_mean"))]) + " |")
    lines.extend(["", "效率均值仅统计成功回合；共同成功子集为空时保持缺失。能耗代理不是焦耳。",
                  "训练来源、耗时、阶段和逐回合结果见 comparison.json 与各模型目录。", ""])
    if any("decision" in model for model in comparison["models"].values()):
        lines.extend(["决策器诊断（估计代价与真实任务指标分别保存）：", "",
                      "| 模型 | 决策器 | 决策次数 | 规划总耗时(s) | 不可行候选 | 最近邻退回次数 |",
                      "|---|---|---:|---:|---:|---:|"])
        for label, model in comparison["models"].items():
            d = model["summary"].get("decision", {})
            strategy = model.get("decision", {}).get("strategy", "nearest")
            lines.append("| " + " | ".join([_cell(label), strategy] +
                         [_cell(d.get(key)) for key in
                          ("decision_count", "planning_seconds", "infeasible_candidates", "fallback_count")]) + " |")
        lines.extend(["", "最近邻旧实现不记录额外规划诊断，缺失值不代表零开销。", ""])
    return "\n".join(lines)


def decision_for_checkpoint(metadata, override=None, calibration=None):
    """显式覆盖优先；没有覆盖时从检查点恢复，旧模型仍走原最近邻路径。"""
    from runtime import resolve_decision_config

    if override is None:
        settings = metadata.get("decision", metadata.get("config", {}).get("decision"))
        return None if settings is None else resolve_decision_config(settings)
    stored = metadata.get("decision", metadata.get("config", {}).get("decision", {}))
    settings = copy.deepcopy(stored) if isinstance(stored, dict) else {}
    settings.update({"strategy": override} if isinstance(override, str) else copy.deepcopy(override))
    calibration_path = None
    if settings.get("strategy") != "nearest" and calibration is not None:
        if isinstance(calibration, dict):
            settings["calibration"] = copy.deepcopy(calibration)
        else:
            calibration_path = calibration
    return resolve_decision_config(settings, calibration_path=calibration_path)


def compare_checkpoints(checkpoints, task_config, *, device="auto", output_dir=None,
                        decisions=None, calibration=None):
    """比较独立检查点；模型选择和训练均不会读取本次测试结果。"""
    labels = [label for label, _ in checkpoints]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("模型标签必须非空且不能重复")
    if any(not label.strip() for label in labels):
        raise ValueError("模型标签不能为空")
    decisions = {} if decisions is None else decisions
    if set(decisions) - set(labels):
        raise ValueError("决策器覆盖标签必须对应 --checkpoint 标签")
    evaluation = task_config["evaluation"]
    suite_path = project_path(Path(evaluation["suite_root"]) / "test.json")
    suite = load_or_create_suite(task_config, evaluation["test_seeds"], suite_path)
    output_dir = project_path(output_dir or Path("Results/comparisons") / timestamp())
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = {"task": suite["task"], "suite_path": str(suite_path), "models": {}}
    records_by_label = {}
    for index, (label, checkpoint) in enumerate(checkpoints):
        checkpoint = project_path(checkpoint).resolve()
        agent, encoder, metadata = load_checkpoint(checkpoint, device)
        decision_config = decision_for_checkpoint(metadata, decisions.get(label), calibration)
        model_dir = output_dir / f"model_{index:03d}"
        started = perf_counter()
        decision_kwargs = {} if decision_config is None else {"decision_config": decision_config}
        cost_reference = metadata.get("config", {}).get("evaluation", {}).get("cost_reference")
        if cost_reference is not None:
            decision_kwargs["cost_reference"] = copy.deepcopy(cost_reference)
        summary, records = evaluate_suite(agent, encoder, suite, output_dir=model_dir,
                                          save_trajectories=True, **decision_kwargs)
        comparison["models"][label] = {"checkpoint": str(checkpoint), "output_dir": str(model_dir),
                                        "summary": summary, "training": training_provenance(metadata, checkpoint),
                                        "evaluation_elapsed_seconds": perf_counter() - started}
        if cost_reference is not None:
            comparison["models"][label]["cost_reference"] = copy.deepcopy(cost_reference)
        if decision_config is not None:
            comparison["models"][label]["decision"] = decision_config
            comparison["models"][label]["decision_source"] = "override" if label in decisions else "checkpoint"
        records_by_label[label] = records
    comparison["common_success"] = common_success_metrics(records_by_label)
    references = [model.get("cost_reference") for model in comparison["models"].values()]
    if references[0] is not None and all(value == references[0] for value in references):
        comparison["cost_reference"] = references[0]
        case_ids = set(comparison["common_success"]["case_ids"])
        for label, records in records_by_label.items():
            values = [r["actual_cost"] for r in records if r["case_id"] in case_ids]
            comparison["common_success"]["metrics"][label]["actual_cost_mean"] = (
                float(np.mean(values)) if values else None)
    write_json(output_dir / "evaluation_scenes.json", suite)
    write_json(output_dir / "comparison.json", comparison)
    markdown = comparison_markdown(comparison)
    (output_dir / "comparison.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return comparison


def parse_decisions(parser, entries, labels):
    """两个比较入口共用标签覆盖的命令行校验。"""
    decisions = {}
    for entry in entries or []:
        label, separator, strategy = entry.partition("=")
        if (not separator or label not in labels or label in decisions
                or strategy not in ("nearest", "distance_tour", "cost_greedy", "cost_tour")):
            parser.error("--decision 必须为已有且唯一的 LABEL=nearest|distance_tour|cost_greedy|cost_tour")
        decisions[label] = strategy
    return decisions


def main(argv=None):
    parser = argparse.ArgumentParser(description="决策器与控制策略的共享场景统一评估")
    parser.add_argument("--task-config", default="experiments/final_task.json", type=Path)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--decision", action="append", metavar="LABEL=STRATEGY",
                        help="按模型标签覆盖决策器；不指定时恢复检查点内配置")
    parser.add_argument("--decision-calibration", type=Path, help="显式启发式覆盖共用的标定JSON")
    args = parser.parse_args(argv)
    checkpoints = []
    for entry in args.checkpoint:
        label, separator, path = entry.partition("=")
        if not separator or not label.strip() or not path:
            parser.error("--checkpoint 必须采用 label=path 格式")
        checkpoints.append((label, path))
    task_config = json.loads(project_path(args.task_config).read_text(encoding="utf-8"))
    decisions = parse_decisions(parser, args.decision, {label for label, _ in checkpoints})
    return compare_checkpoints(checkpoints, task_config, device=args.device, output_dir=args.output_dir,
                               decisions=decisions, calibration=args.decision_calibration)


if __name__ == "__main__":
    main()
