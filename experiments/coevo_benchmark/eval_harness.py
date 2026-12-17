"""全动态七套件统一评估脚手架：与 baseline_tables.md 口径 100% 对齐，支持闭环基线、路线 A/B 与 OOD 部署协议。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from Decision.coevo.sysid import CoEvoOnlineAgent
from Env.env import ENV_PHYSICS_VERSION
from evaluator import evaluate_suite, summarize_records
from experiments.dynamic_benchmark.run_baselines import (
    _summarize_ood_breakdown,
    _summarize_records,
)
from runtime import load_checkpoint, project_path, resolve_device, write_json

DEFAULT_SUITE_ROOT = "Results/shared_scenes/dynamic_v2/full"
DEFAULT_PRETRAIN_CKPT = (
    "Results/dynamic_v2_nowall_baselines/pretrain/TD3/pi1_direct/"
    "dynamic_pretrain_scheme_b_damage_full/open/seed_0/models/best.pt"
)
DEFAULT_COEVO_OUT_ROOT = "Results/coevo_experiments"

ALL_TEST_SUITES: tuple[str, ...] = (
    "random_dynamic_8",
    "structured_dynamic_8",
    "scale_dynamic_10",
    "scale_dynamic_12",
    "scale_dynamic_15",
    "ood_dynamic_8",
    "continual_dynamic",
)

CORE_FAST_SUITES: tuple[str, ...] = (
    "random_dynamic_8",
    "structured_dynamic_8",
    "ood_dynamic_8",
    "continual_dynamic",
)


def resolve_suite_paths(suite_root: str | Path = DEFAULT_SUITE_ROOT) -> dict[str, Any]:
    """返回七大测试套件及验证套件的磁盘路径。"""
    root = project_path(suite_root)
    continual_paths = sorted((root / "continual").glob("track_*.json"))
    return {
        "val_dynamic_8": root / "core" / "val_dynamic_8.json",
        "random_dynamic_8": root / "core" / "random_dynamic_8.json",
        "structured_dynamic_8": root / "structured" / "structured_dynamic_8.json",
        "scale_dynamic_10": root / "scale" / "scale_dynamic_10.json",
        "scale_dynamic_12": root / "scale" / "scale_dynamic_12.json",
        "scale_dynamic_15": root / "scale" / "scale_dynamic_15.json",
        "ood_dynamic_8": root / "ood" / "ood_dynamic_8.json",
        "continual_dynamic": continual_paths,
    }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _attach_suite_env_overrides(suite: dict[str, Any], *, allow_midleg_replan: bool) -> dict[str, Any]:
    suite_copy = copy.deepcopy(suite)
    if allow_midleg_replan:
        suite_copy["env"]["allow_midleg_replan"] = True
    return suite_copy


def _summarize_continual_phases(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_phase: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        phase = str(rec.get("category") or "unknown")
        by_phase.setdefault(phase, []).append(rec)
    out: dict[str, dict[str, Any]] = {}
    for phase, recs in by_phase.items():
        succ = [r for r in recs if r["success"]]
        out[phase] = {
            "n": len(recs),
            "success_rate": float(np.mean([r["success"] for r in recs])),
            "collision_rate": float(np.mean([r["collision"] for r in recs])),
            "collision_free_success_rate": float(np.mean([r["success"] and not r["collision"] for r in recs])),
            "damage_mean": float(np.mean([r.get("damage", 0.0) for r in recs])),
            "path_length": float(np.mean([r["path_length"] for r in succ])) if succ else None,
            "elapsed_time": float(np.mean([r["elapsed_time"] for r in succ])) if succ else None,
        }
    return out


def _sha256_file(path: Path | str | None) -> str | None:
    if path is None:
        return None
    p = project_path(path)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _extract_monitor_seconds_mean(records: list[dict[str, Any]]) -> float:
    vals = []
    for r in records:
        dec = r.get("decision") or {}
        sm = dec.get("summary") or {}
        vals.append(float(sm.get("monitor_seconds", 0.0)))
    return float(np.mean(vals)) if vals else 0.0


def evaluate_method_on_suites(
    agent: Any,
    encoder: Any,
    decision_config: dict[str, Any] | None,
    suite_names: tuple[str, ...] | list[str] = ALL_TEST_SUITES,
    *,
    output_dir: Path | None = None,
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    keep_online_state_continual: bool = False,
    allow_midleg_replan: bool = False,
    save_trajectories: bool = False,
    prepare_env=None,
    audit_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """在指定全动态套件列表上执行评估，保存逐回合 episodes.json 与完整性审计指纹，返回对齐指标字典。"""
    suite_paths = resolve_suite_paths(suite_root)
    results: dict[str, Any] = {}
    suite_hashes: dict[str, Any] = {}

    for sname in suite_names:
        t0 = time.perf_counter()
        if sname == "continual_dynamic":
            track_paths: list[Path] = suite_paths[sname]
            suite_hashes[sname] = [_sha256_file(tp) for tp in track_paths]
            all_records: list[dict[str, Any]] = []
            for t_idx, tpath in enumerate(track_paths):
                suite = _attach_suite_env_overrides(_load_json(tpath), allow_midleg_replan=allow_midleg_replan)
                sub_out = (output_dir / sname / f"track_{t_idx:02d}") if output_dir is not None else None
                _, recs = evaluate_suite(
                    agent,
                    encoder,
                    suite,
                    output_dir=sub_out,
                    save_trajectories=save_trajectories,
                    decision_config=decision_config,
                    prepare_env=prepare_env,
                    keep_online_state=bool(keep_online_state_continual),
                )
                for rec, case in zip(recs, suite["cases"]):
                    rec["category"] = case.get("category")
                    rec["stage_tag"] = case.get("stage_tag")
                all_records.extend(recs)
            raw_summary = summarize_records(all_records)
            eval_base = (output_dir / sname) if output_dir else Path(".")
            if output_dir is not None:
                eval_base.mkdir(parents=True, exist_ok=True)
                write_json(eval_base / "episodes.json", all_records)
                write_json(eval_base / "summary.json", raw_summary)
            metrics = _summarize_records(eval_base, all_records, raw_summary)
            metrics["phase_breakdown"] = _summarize_continual_phases(all_records)
            metrics["midleg_replan_mean"] = float(np.mean([r.get("midleg_replan_count", 0) for r in all_records]))
            metrics["monitor_seconds_per_episode"] = _extract_monitor_seconds_mean(all_records)
            metrics["wall_seconds"] = float(time.perf_counter() - t0)
            results[sname] = metrics
        else:
            spath: Path = suite_paths[sname]
            suite_hashes[sname] = _sha256_file(spath)
            suite = _attach_suite_env_overrides(_load_json(spath), allow_midleg_replan=allow_midleg_replan)
            sub_out = (output_dir / sname) if output_dir is not None else None
            raw_summary, recs = evaluate_suite(
                agent,
                encoder,
                suite,
                output_dir=sub_out,
                save_trajectories=save_trajectories,
                decision_config=decision_config,
                prepare_env=prepare_env,
                keep_online_state=False,
            )
            for rec, case in zip(recs, suite["cases"]):
                if "category" in case:
                    rec["category"] = case["category"]
            if sub_out is not None:
                write_json(sub_out / "episodes.json", recs)
            metrics = _summarize_records(sub_out or Path("."), recs, raw_summary)
            if sname == "ood_dynamic_8":
                metrics["ood_breakdown"] = _summarize_ood_breakdown(recs)
            metrics["midleg_replan_mean"] = float(np.mean([r.get("midleg_replan_count", 0) for r in recs]))
            metrics["monitor_seconds_per_episode"] = _extract_monitor_seconds_mean(recs)
            metrics["wall_seconds"] = float(time.perf_counter() - t0)
            results[sname] = metrics

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "suite_results.json", results)
        manifest = {
            "physics_version": str(ENV_PHYSICS_VERSION),
            "suite_names": list(suite_names),
            "suite_sha256": suite_hashes,
            "decision_config": copy.deepcopy(decision_config),
            "allow_midleg_replan": bool(allow_midleg_replan),
            "keep_online_state_continual": bool(keep_online_state_continual),
            **(audit_meta or {}),
        }
        write_json(output_dir / "eval_manifest.json", manifest)
    return results


def format_results_row(label: str, m: dict[str, Any]) -> str:
    """格式化单行 Markdown 指标表。"""
    sr = 100.0 * m["success_rate"]
    cfsr = 100.0 * m["collision_free_success_rate"]
    cr = 100.0 * m["collision_rate"]
    par = 100.0 * m.get("paralysis_rate", 0.0)
    dmg = m.get("damage_mean", 0.0)
    pl = m["success_path_length_mean"] or float("nan")
    pt = m["success_elapsed_time_mean"] or float("nan")
    ec = m["success_energy_proxy_mean"] or float("nan")
    sm = m["success_path_smoothness_mean"] or float("nan")
    mc = m.get("success_min_clear_mean")
    mc_str = f"{mc:.2f}" if mc is not None else "-"
    it_ms = (m["seconds_per_decision"] * 1000.0) if m.get("seconds_per_decision") is not None else 0.0
    mlr = m.get("midleg_replan_mean", 0.0)
    return (
        f"| {label} | {sr:.1f} | {cfsr:.1f} | {cr:.1f} | {par:.1f} | {dmg:.3f} | "
        f"{pl:.1f} | {pt:.1f} | {ec:.0f} | {sm:.2f} | {mc_str} | {it_ms:.2f} | {mlr:.2f} |"
    )


def print_comparison_markdown(method_results: dict[str, dict[str, Any]], suite_names: list[str] | tuple[str, ...]) -> str:
    lines: list[str] = []
    header = "| Method | SR (%) | CF-SR (%) | CR (%) | PAR (%) | Dmg | PL (m) | PT (s) | EC (N·s) | Sm | MinClear | IT/dec (ms) | MidReplan |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    for sname in suite_names:
        lines.append(f"\n### {sname}\n")
        lines.append(header)
        lines.append(sep)
        for label, res in method_results.items():
            if sname in res:
                lines.append(format_results_row(label, res[sname]))
    text = "\n".join(lines)
    print(text, flush=True)
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description="运行公平控制变量外部基线对照评估")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--mode",
        choices=("frozen_control", "finetuned_cl", "finetuned_cl_sysid"),
        default="frozen_control",
        help="frozen_control=同底座冻结预训练TD3纯到点闭环对比; finetuned_cl=微调基线闭环; finetuned_cl_sysid=微调闭环+同款3-DOF SysID",
    )
    parser.add_argument("--suites", nargs="+", default=list(ALL_TEST_SUITES))
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_COEVO_OUT_ROOT) / "fair_baselines")
    args = parser.parse_args(argv)

    device = str(resolve_device(args.device))
    all_res: dict[str, dict[str, Any]] = {}
    nar_meta_ckpt = "Results/dynamic_v2_nowall_baselines/finetune/TD3/pi1_external_baseline/ft_nar4tsp_full/closed/seed_0/models/best.pt"
    _, _, nar_meta = load_checkpoint(nar_meta_ckpt, "cpu")
    nar_dec_base = copy.deepcopy(nar_meta.get("decision", nar_meta["config"].get("decision")))
    nar_dec_base["replan_mode"] = "closed_loop"
    if "device" in nar_dec_base:
        nar_dec_base["device"] = device

    if args.mode == "frozen_control":
        jobs = [
            ("Frozen_Nearest", DEFAULT_PRETRAIN_CKPT, {"strategy": "nearest"}, False),
            ("Frozen_LKH3_CL", DEFAULT_PRETRAIN_CKPT, {"strategy": "ext_lkh3", "version": 1, "replan_mode": "closed_loop", "seed": 0}, False),
            ("Frozen_SFF_CL", DEFAULT_PRETRAIN_CKPT, {"strategy": "ext_sff", "version": 1, "replan_mode": "closed_loop", "seed": 0}, False),
            ("Frozen_NAR4TSP_CL", DEFAULT_PRETRAIN_CKPT, copy.deepcopy(nar_dec_base), False),
        ]
    elif args.mode == "finetuned_cl":
        jobs = [
            (
                "FT_SFF_CL",
                "Results/dynamic_v2_nowall_baselines/finetune/TD3/pi1_external_baseline/ft_sff_full/closed/seed_0/models/best.pt",
                {"strategy": "ext_sff", "version": 1, "replan_mode": "closed_loop", "seed": 0},
                False,
            ),
            ("FT_NAR4TSP_CL", nar_meta_ckpt, copy.deepcopy(nar_dec_base), False),
        ]
    else:
        jobs = [
            (
                "FT_SFF_CL_SysID",
                "Results/dynamic_v2_nowall_baselines/finetune/TD3/pi1_external_baseline/ft_sff_full/closed/seed_0/models/best.pt",
                {"strategy": "ext_sff", "version": 1, "replan_mode": "closed_loop", "seed": 0},
                True,
            ),
            ("FT_NAR4TSP_CL_SysID", nar_meta_ckpt, copy.deepcopy(nar_dec_base), True),
        ]

    for label, ckpt_path, dec_cfg, use_sysid in jobs:
        print(f"\n[Eval] Running {label} on {args.suites} ...", flush=True)
        base_agent, encoder, _ = load_checkpoint(ckpt_path, device)
        agent: Any = (
            CoEvoOnlineAgent(base_agent, encoder, enable_compensation=True, enable_spike_filter=False)
            if use_sysid
            else base_agent
        )
        res = evaluate_method_on_suites(
            agent,
            encoder,
            dec_cfg,
            args.suites,
            output_dir=project_path(args.out_dir) / args.mode / label,
            audit_meta={
                "label": label,
                "mode": args.mode,
                "td3_ckpt": str(project_path(ckpt_path).resolve()),
                "td3_sha256": _sha256_file(ckpt_path),
                "online_sysid": bool(use_sysid),
                "spike_filter": False,
            },
        )
        all_res[label] = res

    md = print_comparison_markdown(all_res, args.suites)
    out_root = project_path(args.out_dir) / args.mode
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.md").write_text(md, encoding="utf-8")
    write_json(out_root / "summary.json", all_res)


if __name__ == "__main__":
    main()
