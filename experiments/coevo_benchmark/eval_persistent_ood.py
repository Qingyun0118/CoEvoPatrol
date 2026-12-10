"""持久 OOD 多航次部署期双尺度在线适应压测（全量保存逐回合 episodes.json 与双尺度状态演化轨迹）。"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from Decision.coevo.selector import clear_model_cache
from Decision.coevo.sysid import CoEvoOnlineAgent
from Env.domain_evolution import make_dynamic_ood_spec
from evaluator import evaluate_suite, summarize_records
from experiments.coevo_benchmark.eval_coevo import (
    DeploymentDreamContinualAgent,
    bind_sysid_to_selector,
    make_coevo_decision_config,
)
from experiments.coevo_benchmark.eval_harness import DEFAULT_COEVO_OUT_ROOT, _sha256_file
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, json_value, load_checkpoint, project_path, resolve_device, write_json

PERSISTENT_OOD_SEED_BASE = 260000  # 独立持久 OOD 评估种子段（与全部训练/标准测试段零重叠）


def build_persistent_ood_tracks(
    conditions: tuple[str, ...] = ("asymmetric_thruster_fault", "thruster_degradation", "adversarial_mix"),
    num_tracks_per_cond: int = 3,
    voyages_per_track: int = 6,
) -> list[dict[str, Any]]:
    """生成持久 OOD 连续多航次部署轨迹：每条轨迹连续执行 6 个同故障/极端海况航次。"""
    tracks = []
    idx = 0
    for cond in conditions:
        for t_i in range(int(num_tracks_per_cond)):
            cases = []
            for v_i in range(int(voyages_per_track)):
                sd = PERSISTENT_OOD_SEED_BASE + idx * 100 + v_i
                rng = np.random.default_rng(sd + 9137)
                evo = make_dynamic_ood_spec(cond, rng=rng)
                # 让持久故障从航次 0 秒即全程持续生效（模拟实船损坏后的连续多航次执勤）
                evo["stages"] = [[0.0, 1.0]]
                cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2400, domain_evolution=evo)
                env = build_env(cfg, "closed")
                try:
                    env.reset(seed=sd)
                    scene = json.loads(json.dumps(json_value(env.get_scene()), allow_nan=False))
                    scene["initial_heading"] = float(env.robot.theta)
                finally:
                    env.close()
                cases.append({
                    "case_id": f"{cond}_t{t_i}_v{v_i}_seed_{sd}",
                    "seed": sd,
                    "scene": scene,
                    "category": cond,
                    "voyage_index": v_i,
                })
            base_task = make_dynamic_patrol_task(num_waypoints=8, max_steps=2400)
            tracks.append({
                "name": f"persistent_{cond}_track_{t_i}",
                "condition": cond,
                "task": "closed",
                "env": base_task["env"],
                "cases": cases,
            })
            idx += 1
    return tracks


def evaluate_persistent_tracks(
    tracks: list[dict[str, Any]],
    *,
    td3_ckpt: str | Path,
    cap_model_path: str | Path,
    strategy: str = "coevo_cfm",
    device: str = "cuda",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    dev = str(resolve_device(device))
    base_agent, encoder, _ = load_checkpoint(td3_ckpt, dev)

    variants = [
        ("Offline_Frozen_Dream", "offline"),
        ("IntraVoyage_SysID_Dream", "sysid"),
        ("Continual_DualScale_Dream", "dual_continual"),
    ]
    report: dict[str, Any] = {
        "audit": {
            "strategy": str(strategy),
            "td3_ckpt": str(project_path(td3_ckpt).resolve()),
            "td3_sha256": _sha256_file(td3_ckpt),
            "cap_model_path": str(project_path(cap_model_path).resolve()),
            "cap_model_sha256": _sha256_file(cap_model_path),
            "spike_filter": False,
        }
    }
    for label, mode in variants:
        per_voyage: dict[int, list[dict[str, Any]]] = {}
        all_recs: list[dict[str, Any]] = []
        state_trace: list[dict[str, Any]] = []
        for trk in tracks:
            clear_model_cache()
            if mode == "offline":
                agent: Any = base_agent
                keep = False
                dec_cfg = make_coevo_decision_config(
                    strategy, cap_model_path, device=dev, replan_mode="closed_loop",
                    enable_midleg_replan=False, enable_online_calibration=False, keep_online_state=False,
                )
                prep = None
            elif mode == "sysid":
                agent = CoEvoOnlineAgent(base_agent, encoder, enable_compensation=True, enable_spike_filter=False)
                keep = False
                dec_cfg = make_coevo_decision_config(
                    strategy, cap_model_path, device=dev, replan_mode="closed_loop",
                    enable_midleg_replan=True, enable_online_calibration=True, keep_online_state=False,
                )
                prep = lambda env, _a=agent: bind_sysid_to_selector(_a, env)
            else:
                agent = DeploymentDreamContinualAgent(
                    base_agent, encoder, device=dev, enable_compensation=True, enable_spike_filter=False
                )
                keep = True
                dec_cfg = make_coevo_decision_config(
                    strategy, cap_model_path, device=dev, replan_mode="closed_loop",
                    enable_midleg_replan=True, enable_online_calibration=True, keep_online_state=True,
                )
                prep = lambda env, _a=agent: bind_sysid_to_selector(_a, env)

            trk_suite = copy.deepcopy(trk)
            if mode != "offline":
                trk_suite["env"]["allow_midleg_replan"] = True
            _, recs = evaluate_suite(
                agent, encoder, trk_suite, decision_config=dec_cfg, prepare_env=prep, keep_online_state=keep
            )
            for rec, case in zip(recs, trk["cases"]):
                v_i = int(case["voyage_index"])
                rec["category"] = case["category"]
                rec["voyage_index"] = v_i
                per_voyage.setdefault(v_i, []).append(rec)
                all_recs.append(rec)
                dec_s = (rec.get("decision") or {}).get("summary") or {}
                state_trace.append({
                    "track": trk["name"],
                    "voyage": v_i + 1,
                    "online_risk_bias": float(dec_s.get("online_risk_bias", 0.0)),
                    "online_cost_scale": float(dec_s.get("online_cost_scale", 1.0)),
                    "online_calib_updates": int(dec_s.get("online_calib_updates", 0)),
                    "success": bool(rec["success"]),
                    "collision": bool(rec["collision"]),
                    "damage": float(rec.get("damage", 0.0)),
                })

        if out_dir is not None:
            v_dir = out_dir / label
            v_dir.mkdir(parents=True, exist_ok=True)
            write_json(v_dir / "episodes.json", all_recs)
            write_json(v_dir / "state_trace.json", state_trace)

        voyage_curve = {}
        for v_i in sorted(per_voyage.keys()):
            s = summarize_records(per_voyage[v_i])
            voyage_curve[f"v{v_i+1}"] = {
                "sr": float(s["success_rate"]),
                "cf_sr": float(s["collision_free_success_rate"]),
                "dmg": float(s.get("damage_mean", 0.0)),
                "pl": s["success_path_length_mean"],
                "pt": s["success_elapsed_time_mean"],
            }
        overall = summarize_records(all_recs)
        report[label] = {
            "overall": {
                "sr": float(overall["success_rate"]),
                "cf_sr": float(overall["collision_free_success_rate"]),
                "cr": float(overall["collision_rate"]),
                "par": float(overall.get("paralysis_rate", 0.0)),
                "dmg": float(overall.get("damage_mean", 0.0)),
                "pl": overall["success_path_length_mean"],
                "pt": overall["success_elapsed_time_mean"],
            },
            "voyage_curve": voyage_curve,
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="持久 OOD 多航次部署期双尺度在线适应评估")
    parser.add_argument("--td3-ckpt", required=True)
    parser.add_argument("--cap-model", required=True)
    parser.add_argument("--strategy", choices=("coevo_ensemble", "coevo_cfm"), default="coevo_cfm")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_COEVO_OUT_ROOT) / "fair_v2" / "persistent_ood" / "report.json")
    args = parser.parse_args(argv)

    out_path = project_path(args.out)
    tracks = build_persistent_ood_tracks()
    rep = evaluate_persistent_tracks(
        tracks,
        td3_ckpt=args.td3_ckpt,
        cap_model_path=args.cap_model,
        strategy=args.strategy,
        device=args.device,
        out_dir=out_path.parent,
    )
    write_json(out_path, rep)
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
