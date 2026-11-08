"""复用历史CT测试，只评估补充EC/S奖励的新CT；不训练、不重新标定。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluator import evaluate_suite, summarize_records
from experiments.compare import METRICS, common_success_metrics, decision_for_checkpoint, training_provenance
from experiments.scoring import actual_cost, resolve_cost_reference
from runtime import load_checkpoint, project_path, timestamp, write_json


DEFAULT_MANIFEST = "Results/comparisons/pi1_patrol8_completed4_20261104_222333/source_manifest.json"
HISTORICAL_SHA256 = "d0d79992650cb23b6cc0ee60346830bd3f402f69bcd7ec23c3a4098224653cac"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def saved_path(value):
    """项目迁移后优先读取当前项目中的同一Results文件，不修改历史绝对路径。"""
    path = Path(value).expanduser()
    if path.is_absolute() and "Results" in path.parts:
        candidate = project_path(Path(*path.parts[path.parts.index("Results"):]))
        if candidate.exists():
            return candidate.resolve()
    path = project_path(path)
    if not path.exists():
        raise FileNotFoundError(f"历史比较所需文件不存在：{value}")
    return path.resolve()


def _without_locations(value):
    """只忽略文件位置；决策参数和标定数值仍必须完全一致。"""
    if isinstance(value, dict):
        return {k: _without_locations(v) for k, v in value.items()
                if k not in ("path", "calibration_path", "calibration_file", "run_summary_path")}
    if isinstance(value, list):
        return [_without_locations(v) for v in value]
    return value


def validate_comparable(old, new):
    """新旧CT只允许学习奖励和输出位置不同，避免将其他改动混入奖励消融。"""
    a, b = old["config"], new["config"]
    for key in ("algorithm", "env", "observation", "training_stages"):
        if a.get(key) != b.get(key):
            raise ValueError(f"新旧CT的{key}不一致，不能作为奖励消融比较")
    old_training, new_training = copy.deepcopy(a["training"]), copy.deepcopy(b["training"])
    old_profile = old_training.pop("learning_reward", None)
    new_profile = new_training.pop("learning_reward", None)
    if old_profile and old_profile.get("profile", "legacy") != "legacy":
        raise ValueError("历史CT必须采用原学习奖励")
    if old_training != new_training:
        raise ValueError("新旧CT训练预算或更新设置不一致")
    if not isinstance(new_profile, dict) or new_profile.get("profile") != "legacy_plus_ecs":
        raise ValueError("新模型必须保存legacy_plus_ecs学习奖励配置")
    for key in ("energy_coefficient", "smoothness_coefficient"):
        value = new_profile.get(key)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value) or value < 0:
            raise ValueError("新模型奖励系数必须为有限非负数")
    if old.get("seed") != new.get("seed") or new.get("seed") != 0:
        raise ValueError("本奖励消融要求新旧模型均为seed 0")
    if old.get("task") != new.get("task") or old.get("encoder") != new.get("encoder"):
        raise ValueError("新旧CT任务或观测编码不一致")
    old_source, new_source = old.get("source_checkpoint", {}), new.get("source_checkpoint", {})
    if not old_source.get("sha256") or any(old_source.get(k) != new_source.get(k)
                                           for k in ("sha256", "global_step", "transfer_mode")):
        raise ValueError("新旧CT必须从同一单航段Actor采用相同方式迁移")
    if new_source.get("transfer_mode") != "actor_only":
        raise ValueError("本实验只接受actor_only迁移")
    old_decision, new_decision = decision_for_checkpoint(old), decision_for_checkpoint(new)
    if not old_decision or old_decision.get("strategy") != "cost_tour":
        raise ValueError("历史模型必须使用cost_tour")
    if _without_locations(old_decision) != _without_locations(new_decision):
        raise ValueError("新旧CT的决策器或冻结标定不一致")
    old_eval, new_eval = a["evaluation"], b["evaluation"]
    for key in ("selection_profile", "frequency", "validation_seeds", "test_seeds"):
        if old_eval.get(key) != new_eval.get(key):
            raise ValueError(f"新旧CT评估设置{key}不一致")
    old_reference = resolve_cost_reference(old_eval.get("cost_reference"))
    new_reference = resolve_cost_reference(new_eval.get("cost_reference"))
    if _without_locations(old_reference) != _without_locations(new_reference):
        raise ValueError("新旧CT真实J参考不一致")
    if new.get("learning_reward", new_profile) != new_profile:
        raise ValueError("检查点顶层学习奖励与完整训练配置不一致")
    return old_decision, old_reference


def _validate_records(records, suite, reference):
    if len(records) != len(suite["cases"]) or len({r["case_id"] for r in records}) != len(records):
        raise ValueError("回合数或case标识与固定场景不一致")
    for record, case in zip(records, suite["cases"]):
        if any(record.get(k) != case.get(k) for k in ("case_id", "seed", "scene")):
            raise ValueError("回合布局、初始状态、感知种子与固定场景不一致")
        if (record["terminated"] != record["success"]
                or record["truncated"] != (record["termination_reason"] == "time_limit")):
            raise ValueError("真实终止标志不一致")
        if record["num_visited"] != sum(record["visited"]):
            raise ValueError("途径点访问记录不一致")
        if not np.isclose(record["actual_cost"], actual_cost(record, reference)):
            raise ValueError("回合真实J与固定尺度不一致")


def paired_metrics(records):
    """成功、安全使用全体；效率仅比较共同成功的同一批病例。"""
    common = common_success_metrics(records)
    ids = set(common["case_ids"])
    for label, rows in records.items():
        values = [r["actual_cost"] for r in rows if r["case_id"] in ids]
        common["metrics"][label]["actual_cost_mean"] = float(np.mean(values)) if values else None
    indexed = {label: {r["case_id"]: r for r in rows} for label, rows in records.items()}
    delta = {}
    for metric in (*METRICS, "actual_cost"):
        before = common["metrics"]["old"][metric + "_mean"]
        after = common["metrics"]["new"][metric + "_mean"]
        delta[metric] = 100 * (after / before - 1) if before not in (None, 0) else None
    transitions = {"both_success": [], "new_only_success": [], "old_only_success": [], "both_fail": []}
    for case, old in indexed["old"].items():
        new = indexed["new"][case]
        key = ("both_success" if old["success"] and new["success"] else
               "new_only_success" if new["success"] else "old_only_success" if old["success"] else "both_fail")
        transitions[key].append(case)
    return {"common_success": common, "relative_change_percent": delta,
            "J_win_count": sum(indexed["new"][case]["actual_cost"] < indexed["old"][case]["actual_cost"] - 1e-9 for case in ids),
            "success_transitions": transitions}


def _agent_state(agent):
    networks = {name: {key: value.detach().cpu().clone() for key, value in getattr(agent, name).state_dict().items()}
                for name in ("actor", "critic", "actor_target", "critic_target") if hasattr(agent, name)}
    rngs = {}
    for name in ("_exploration_rng", "_target_noise_rng"):
        rng = getattr(agent, name, None)
        if rng is not None:
            rngs[name] = (copy.deepcopy(rng.bit_generator.state) if hasattr(rng, "bit_generator") else rng.get_state().clone())
    return networks, rngs, getattr(agent, "update_count", 0)


def _check_agent_state(agent, state):
    networks, rngs, updates = state
    if getattr(agent, "buffer", None) is not None or getattr(agent, "update_count", 0) != updates:
        raise RuntimeError("评估改变了经验池或更新计数")
    for name, values in networks.items():
        if any(not torch.equal(value, getattr(agent, name).state_dict()[key].detach().cpu()) for key, value in values.items()):
            raise RuntimeError("评估改变了网络参数")
    for name, before in rngs.items():
        rng = getattr(agent, name)
        equal = (before == rng.bit_generator.state if hasattr(rng, "bit_generator") else torch.equal(before, rng.get_state()))
        if not equal:
            raise RuntimeError("确定性评估消耗了训练噪声随机源")


def _report(result):
    def cell(value):
        return "—" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = ["# 原奖励CT与补充EC/S奖励CT", "",
             "旧组记录直接复用，仅评估新模型。成功允许碰撞；效率只统计成功回合。EC单位N·s，PT为仿真秒。",
             "原生训练回报与新增惩罚后的学习回报不作横向性能比较。", ""]
    for name, group in result["groups"].items():
        lines.extend([f"## {name}（{group['num_cases']}例）", "",
            "| 模型 | 成功率 | 无碰撞成功率 | 碰撞率 | 平均碰撞步 | 超时 | 访问比例 | 成功PL | 成功PT | 成功EC | 成功S | 成功J |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for label, summary in group["summaries"].items():
            values = [label, *[f"{summary[key]:.1%}" for key in ("success_rate", "collision_free_success_rate", "collision_rate")],
                      cell(summary["collision_steps_mean"]), summary["timeout_count"], cell(group["visit_fraction_mean"][label]),
                      *[cell(summary["success_" + metric + "_mean"]) for metric in (*METRICS, "actual_cost")]]
            lines.append("| " + " | ".join(map(str, values)) + " |")
        common = group["paired"]["common_success"]
        lines.extend(["", f"共同成功：{common['num_cases']}/{group['num_cases']}；覆盖率{common['coverage']:.1%}。", "",
                      "| 模型 | 配对PL | 配对PT | 配对EC | 配对S | 配对J |", "|---|---:|---:|---:|---:|---:|"])
        for label, metrics in common["metrics"].items():
            lines.append("| " + " | ".join([label] + [cell(metrics[key + "_mean"]) for key in (*METRICS, "actual_cost")]) + " |")
        lines.extend(["", "新相对旧变化（%，负数为降低）：" + json.dumps(group["paired"]["relative_change_percent"], ensure_ascii=False),
                      f"共同成功中J更低：{group['paired']['J_win_count']}例。", ""])
    lines.extend(["同一seed 0、同一来源Actor、同一冻结决策器下的奖励消融；结论仅针对当前固定模型。", ""])
    return "\n".join(lines)


def compare_reward_ecs(checkpoint, *, baseline_manifest=DEFAULT_MANIFEST, device="cpu", output_dir=None):
    """只评估新模型；字典manifest用于独立小样本fixture，不要求历史模型参与推理。"""
    manifest = copy.deepcopy(baseline_manifest) if isinstance(baseline_manifest, dict) else _read(saved_path(baseline_manifest))
    baseline = manifest["models"]["cost_tour"]
    old_path = saved_path(baseline["checkpoint"])
    if _sha(old_path) != baseline["checkpoint_sha256"]:
        raise ValueError("历史CT检查点SHA256不符")
    old_metadata = torch.load(old_path, map_location="cpu", weights_only=True)["metadata"]
    checkpoint = project_path(checkpoint).resolve()
    new_sha = _sha(checkpoint)
    agent, encoder, metadata = load_checkpoint(checkpoint, device)
    decision, reference = validate_comparable(old_metadata, metadata)
    if _without_locations(manifest["cost_reference"]) != _without_locations(reference):
        raise ValueError("历史比较manifest与检查点的J参考不一致")
    datasets, source_hashes = {}, {str(old_path): baseline["checkpoint_sha256"], str(checkpoint): new_sha}
    for name, info in manifest["suites"].items():
        suite_path = saved_path(info["path"])
        if _sha(suite_path) != info["sha256"]:
            raise ValueError("固定场景套件SHA256不符")
        folder = saved_path(baseline["evaluation_sources"][name])
        suite, records = _read(suite_path), _read(folder / "episodes.json")
        _validate_records(records, suite, reference)
        if summarize_records(records) != _read(folder / "summary.json"):
            raise ValueError("历史CT汇总与逐回合记录不符")
        source_hashes.update({str(path): _sha(path) for path in (suite_path, folder / "episodes.json", folder / "summary.json")})
        datasets[name] = {"suite": suite, "old": records, "old_root": str(folder), "suite_path": str(suite_path)}
    output = project_path(output_dir or Path("Results/comparisons") / ("ct_reward_ecs_" + timestamp()))
    if (output / "comparison.json").exists():
        raise FileExistsError("比较目录已有comparison.json，请使用独立目录")
    output.mkdir(parents=True, exist_ok=True)
    state = _agent_state(agent)
    result = {"checkpoint": str(checkpoint), "checkpoint_sha256": new_sha,
              "baseline_checkpoint": str(old_path), "baseline_sha256": baseline["checkpoint_sha256"],
              "learning_reward": metadata["config"]["training"]["learning_reward"],
              "cost_reference": reference, "decision": decision,
              "training": {"old": baseline.get("training", training_provenance(old_metadata, old_path)),
                           "new": training_provenance(metadata, checkpoint)}, "datasets": {}, "groups": {}}
    for name, data in datasets.items():
        folder = output / "evaluations" / name / "new"
        started = perf_counter()
        summary, records = evaluate_suite(agent, encoder, data["suite"], output_dir=folder,
            save_trajectories=True, decision_config=decision, cost_reference=reference)
        _validate_records(records, data["suite"], reference)
        if summary != summarize_records(records):
            raise RuntimeError("新模型汇总与回合记录不符")
        _check_agent_state(agent, state)
        data["new"] = records
        result["datasets"][name] = {"old_reused": True, "old_episodes": str(Path(data["old_root"]) / "episodes.json"),
            "old_trajectory_root": data["old_root"], "new_episodes": str(folder / "episodes.json"),
            "new_trajectory_root": str(folder), "suite_path": data["suite_path"],
            "new_evaluation_seconds": perf_counter() - started, "num_cases": len(records)}
        scopes = {"random" if name == "random" else "all": data["suite"]["cases"]}
        if name == "structured":
            for family in ("order", "turn", "detour"):
                cases = [c for c in data["suite"]["cases"] if c.get("design", {}).get("mechanism", c["case_id"].split("_")[0]) == family]
                if cases:
                    scopes[family] = cases
        for scope, cases in scopes.items():
            ids = {c["case_id"] for c in cases}
            indexed = {label: [r for r in data[label] if r["case_id"] in ids] for label in ("old", "new")}
            num_waypoints = {c["case_id"]: len(c["scene"]["waypoints"]) for c in cases}
            result["groups"][scope] = {"num_cases": len(cases), "summaries": {label: summarize_records(rs) for label, rs in indexed.items()},
                "visit_fraction_mean": {label: float(np.mean([r["num_visited"] / max(1, num_waypoints[r["case_id"]]) for r in rs])) for label, rs in indexed.items()},
                "paired": paired_metrics(indexed)}
    changed = [path for path, value in source_hashes.items() if _sha(path) != value]
    if changed:
        raise RuntimeError(f"评估期间来源文件变化：{changed}")
    result["checks"] = {"only_new_model_evaluated": True, "old_records_reused": True,
        "same_source_and_training_settings": True, "same_decision_and_J_reference": True,
        "networks_replay_updates_noise_unchanged": True, "source_files_unchanged": True}
    result["source_hashes"] = source_hashes
    write_json(output / "comparison.json", result)
    (output / "comparison.md").write_text(_report(result), encoding="utf-8")
    print(f"旧／新CT比较已保存：{output}", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--baseline-manifest", default=DEFAULT_MANIFEST, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    manifest = _read(saved_path(args.baseline_manifest))
    if manifest["models"]["cost_tour"]["checkpoint_sha256"] != HISTORICAL_SHA256:
        parser.error("正式比较入口要求指定历史940000步CT的manifest")
    return compare_reward_ecs(args.checkpoint, baseline_manifest=manifest,
                              device=args.device, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
