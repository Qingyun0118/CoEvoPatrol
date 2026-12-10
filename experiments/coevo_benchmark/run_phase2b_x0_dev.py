"""CoEvo v3 Phase 2B-X0：开发集 dynamic_v2 (400 例) 极简双臂单因素受控对照（ref vs X0）。

研究设计与严格单变量边界（Antigravity + Codex 共识）：
  1. 双臂同机、同构建、顺序无资源争抢评估，全部复用同一冻结 `ECS_best` + `RH-MPR (H=4/hold=1)` + `CFM_step0`：
     - `x0_ref_cfm0`：冻结参考基线（`risk_weight=3.5, blockage_detour_m=14.0, coll_threshold=0.25`），现场重跑以严格对齐 8ms 墙钟回退率；
     - `x0_half_coll_risk`：严格单变量替换（**仅** `risk_weight: 3.5 -> 1.75`，其余全部权重、硬门与执行栈 100% 锁定）。
  2. 预注册开发门槛（明确定位为开发诊断门槛而非非劣确证）：
     - 航程实际缩减：`both_success` 与 `both_cf_success` 均满足 `delta_pl_m <= -6.0 m`；
     - 安全底线：`cf_sr_diff >= -1.0 pp`、`delta_par_count <= 0`、`delta_timeout_count <= 0`；
     - 效率与平滑容忍：`both_success_delta_ec <= 0.0`、`both_success_delta_sm <= +0.50`；
     - 并列开发参考目标（非确证）：`CF-SR >= 98.25%`、`Sm <= 8.50`。
  3. 完整透明披露：
     - 全部 400 例 + core 320 例 + 分套件（含 `ood_dynamic_8`、`continual_dynamic` 10 轨聚类敏感性）；
     - 安全全量指标（`CF-SR / SR / CR / PAR / TO / Dmg`）、`both_success` 与 `both_cf_success` 效率（`PL / PT / EC / Sm`）、
       三轴耗时（`plan_ms + refine_ms = total_ms`）与 RH-MPR 触发/介入/8ms 墙钟回退率逐臂对照；
     - 只读并报 7 个原生外部基线（`sff / nar4tsp / lkh3 / ga / pomo / am / grl_ef`）参考表（绝不参与选模）。
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from Decision.coevo.selector import clear_model_cache
from Env.env import ENV_PHYSICS_VERSION
from evaluator import evaluate_suite, summarize_records
from experiments.coevo_benchmark.eval_coevo import ShieldedControlAgent, make_coevo_decision_config
from experiments.coevo_benchmark.eval_harness import ALL_TEST_SUITES, DEFAULT_SUITE_ROOT, resolve_suite_paths
from experiments.coevo_benchmark.run_phase2a_coevolution import (
    DEFAULT_ECS_BEST_CKPT,
    DEFAULT_NATIVE_SFF_EVAL_ROOT,
    PHASE2A_CORE_DEPENDENCY_FILES,
    _both_cf_success_efficiency_diff,
    _summarize_dev_arm,
)
from experiments.coevo_benchmark.run_step2b_holdout import sha256_file
from experiments.coevo_benchmark.run_step3a_orthogonal import (
    DEFAULT_CFM_STEP0_CKPT,
    LEAN_SHIELD_CONFIG,
    _summarize_arm_pair_step3a,
    collect_runtime_env_fingerprint,
)
from runtime import load_checkpoint, project_path, resolve_device, write_json

DEFAULT_X0DEV_OUT_ROOT = "Results/coevo_experiments/fair_v2/coevo_v3_phase2b_x0_dev"
NATIVE_BASELINE_NAMES: tuple[str, ...] = ("sff", "nar4tsp", "lkh3", "ga", "pomo", "am", "grl_ef")

X0DEV_ARMS: dict[str, dict[str, Any]] = {
    "x0_ref_cfm0": {
        "risk_weight": 3.5,
        "blockage_detour_m": 14.0,
        "coll_threshold": 0.25,
        "note": "冻结参考基线（与 x0 同机顺序重跑以严格对齐 8ms 墙钟回退率）",
    },
    "x0_half_coll_risk": {
        "risk_weight": 1.75,
        "blockage_detour_m": 14.0,
        "coll_threshold": 0.25,
        "note": "严格单变量闭环软风险重标定（仅 risk_weight: 3.5 -> 1.75，+25 硬门与其余参数 100% 不变）",
    },
}

X0DEV_CORE_DEPENDENCY_FILES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *PHASE2A_CORE_DEPENDENCY_FILES,
            "experiments/coevo_benchmark/run_phase2b_x0_dev.py",
        )
    )
)

X0DEV_PROTOCOL: dict[str, Any] = {
    "inference_role": "dev_diagnostic_single_variable_comparison_not_confirmation",
    "execution_order": ["x0_ref_cfm0", "x0_half_coll_risk"],
    "sequential_zero_contention": True,
    "single_variable_changed": "risk_weight: 3.5 -> 1.75",
    "frozen_invariants": {
        "controller": "Phase 1B ctrl_legacy_plus_ecs best.pt (960k)",
        "rh_mpr": "H=4 / hold=1 (LEAN_SHIELD_CONFIG)",
        "capability_model": "CFM_step0 frozen",
        "blockage_detour_m": 14.0,
        "coll_threshold": 0.25,
        "damage_weight": 4.0,
        "fail_weight": 2.4,
        "geom_soft_weight": 0.75,
        "infeasible_penalty": 25.0,
        "no_inference_caching_added": True,
        "external_baselines_native_readonly": True,
    },
    "primary_comparison": "x0_half_coll_risk_vs_ref_all400",
    "preregistered_dev_practical_thresholds": {
        "min_meaningful_pl_saving_m": 6.0,
        "require_both_succ_and_both_cf_pl_saving": True,
        "max_allowed_cf_sr_drop_pp": 1.0,
        "max_allowed_net_par_increase": 0,
        "max_allowed_net_timeout_increase": 0,
        "max_allowed_ec_increase": 0.0,
        "max_allowed_sm_increase": 0.50,
    },
    "descriptive_dev_targets_not_noninferiority_proof": {
        "target_cf_sr_min": 0.9825,
        "target_sm_max": 8.50,
    },
}


def generate_and_freeze_x0dev_manifest(
    out_dir: str | Path = DEFAULT_X0DEV_OUT_ROOT,
    *,
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    ecs_ckpt: str | Path = DEFAULT_ECS_BEST_CKPT,
    cfm_step0_ckpt: str | Path = DEFAULT_CFM_STEP0_CKPT,
    smoke: bool = False,
) -> tuple[Path, str]:
    """冻结 Phase 2B-X0 双臂单因素 dev 400 例受控对照清单及独立 SHA256。"""
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    suite_root_p = project_path(suite_root).resolve()
    suite_paths = resolve_suite_paths(suite_root_p)

    dev_suites_meta: dict[str, Any] = {}
    total_eps = 0
    for sname in ALL_TEST_SUITES:
        sp = suite_paths[sname]
        if sname == "continual_dynamic":
            tracks = []
            n_cases = 0
            for tp in sp:
                data = json.loads(tp.read_text(encoding="utf-8"))
                cs = data["cases"][:2] if smoke else data["cases"]
                n_cases += len(cs)
                tracks.append({"path": str(tp.resolve()), "num_cases": len(cs), "sha256": sha256_file(tp)})
            dev_suites_meta[sname] = {"tracks": tracks, "num_cases": n_cases}
            total_eps += n_cases
        else:
            data = json.loads(sp.read_text(encoding="utf-8"))
            cs = data["cases"][:2] if smoke else data["cases"]
            dev_suites_meta[sname] = {"path": str(sp.resolve()), "num_cases": len(cs), "sha256": sha256_file(sp)}
            total_eps += len(cs)

    ecs_p = project_path(ecs_ckpt).resolve()
    cfm_p = project_path(cfm_step0_ckpt).resolve()
    manifest = {
        "version": 1,
        "benchmark": "coevo_v3_phase2b_x0_dev_single_variable",
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "dev_suite_root": str(suite_root_p),
        "total_dev_episodes_per_arm": int(total_eps),
        "dev_suites": dev_suites_meta,
        "arms": copy.deepcopy(X0DEV_ARMS),
        "checkpoints": {
            "ecs_best": {"path": str(ecs_p), "sha256": sha256_file(ecs_p)},
            "cfm_step0": {"path": str(cfm_p), "sha256": sha256_file(cfm_p)},
        },
        "code_sha256": {rel: sha256_file(project_path(rel)) for rel in X0DEV_CORE_DEPENDENCY_FILES},
        "refine_config": copy.deepcopy(LEAN_SHIELD_CONFIG),
        "preregistered_protocol": copy.deepcopy(X0DEV_PROTOCOL),
    }
    mp = out_root / "phase2b_x0_dev_manifest.json"
    write_json(mp, manifest)
    msha = sha256_file(mp)
    (out_root / "phase2b_x0_dev_manifest.sha256").write_text(f"{msha}  {mp.name}\n", encoding="utf-8")
    return mp, msha


def verify_x0dev_manifest(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    """严格核验 Phase 2B-X0 冻结清单、dev 场景、检查点、代码依赖与预注册协议。"""
    mp = project_path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"Phase 2B-X0 清单不存在：{mp}")
    exp = str(expected_manifest_sha256 or "").strip().lower()
    if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
        raise RuntimeError(f"必须提供合法 64 位 expected_manifest_sha256：{expected_manifest_sha256!r}")
    actual = sha256_file(mp)
    if actual != exp:
        raise RuntimeError(f"Phase 2B-X0 清单 SHA256 失配：{actual} != {exp}")
    mf = json.loads(mp.read_text(encoding="utf-8"))
    if mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"物理版本失配：{mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if mf.get("refine_config") != LEAN_SHIELD_CONFIG:
        raise RuntimeError("清单 refine_config 与锁定 LEAN_SHIELD_CONFIG 不一致")
    if mf.get("arms") != X0DEV_ARMS:
        raise RuntimeError("清单 arms 与锁定 X0DEV_ARMS 不一致")
    if mf.get("preregistered_protocol") != X0DEV_PROTOCOL:
        raise RuntimeError("清单 preregistered_protocol 与锁定 X0DEV_PROTOCOL 不一致")
    for sname, smeta in mf["dev_suites"].items():
        if sname == "continual_dynamic":
            for tm in smeta["tracks"]:
                if sha256_file(tm["path"]) != tm["sha256"]:
                    raise RuntimeError(f"dev continual 场景 SHA256 失配：{tm['path']}")
        else:
            if sha256_file(smeta["path"]) != smeta["sha256"]:
                raise RuntimeError(f"dev 场景 SHA256 失配：{sname}")
    for k, cmeta in mf["checkpoints"].items():
        if sha256_file(cmeta["path"]) != cmeta["sha256"]:
            raise RuntimeError(f"检查点 SHA256 失配：{k}")
    cmap = mf.get("code_sha256", {})
    missing = [f for f in X0DEV_CORE_DEPENDENCY_FILES if f not in cmap]
    if missing:
        raise RuntimeError(f"清单缺少核心代码依赖：{missing}")
    for rel, h in cmap.items():
        if sha256_file(project_path(rel)) != h:
            raise RuntimeError(f"代码文件 SHA256 失配：{rel}")
    return mf, actual


def _summarize_rh_mpr_telemetry(eps_by_suite: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """汇总整臂与分套件的 RH-MPR 触发/介入/8ms 墙钟回退诊断，验证双臂墙钟条件对齐。"""
    def _agg(eps: list[dict[str, Any]]) -> dict[str, Any]:
        checks = sum(int((e.get("online_control") or {}).get("shield_checks", 0)) for e in eps)
        trigs = sum(int((e.get("online_control") or {}).get("shield_triggers", 0)) for e in eps)
        ints = sum(int((e.get("online_control") or {}).get("shield_interventions", 0)) for e in eps)
        dmiss = sum(int((e.get("online_control") or {}).get("shield_deadline_misses", 0)) for e in eps)
        tfb = sum(int((e.get("online_control") or {}).get("shield_timeout_fallbacks", 0)) for e in eps)
        eps_with_fb = sum(1 for e in eps if int((e.get("online_control") or {}).get("shield_timeout_fallbacks", 0)) > 0)
        return {
            "n_episodes": len(eps),
            "total_checks": checks,
            "total_triggers": trigs,
            "total_interventions": ints,
            "total_deadline_misses": dmiss,
            "total_timeout_fallbacks": tfb,
            "episodes_with_timeout_fallback": eps_with_fb,
            "trigger_rate_per_check": float(trigs / max(1, checks)),
            "intervention_rate_per_check": float(ints / max(1, checks)),
            "timeout_fallback_rate_per_trigger": float(tfb / max(1, trigs)),
        }

    all_eps = [e for s in ALL_TEST_SUITES for e in eps_by_suite[s]]
    return {
        "overall": _agg(all_eps),
        "per_suite": {s: _agg(eps_by_suite[s]) for s in ALL_TEST_SUITES},
    }


def _eval_x0dev_arm(
    arm_name: str,
    *,
    arm_overrides: dict[str, Any],
    manifest: dict[str, Any],
    arm_dir: Path,
    manifest_sha: str,
    base_agent: Any,
    encoder: Any,
    device: str,
    runtime_env_fp: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    smoke = bool(manifest.get("smoke", False))
    cfm_p = Path(manifest["checkpoints"]["cfm_step0"]["path"])
    rcfg = manifest["refine_config"]

    print(f"\n[Phase2B-X0] Evaluating dev arm {arm_name} (risk_weight={arm_overrides['risk_weight']}) ...", flush=True)
    clear_model_cache()
    t0 = time.perf_counter()
    arm_eps: dict[str, list[dict[str, Any]]] = {}
    for sname in ALL_TEST_SUITES:
        smeta = manifest["dev_suites"][sname]
        dec_cfg = make_coevo_decision_config(
            "coevo_cfm",
            cfm_p,
            device=device,
            replan_mode="closed_loop",
            enable_midleg_replan=False,
            enable_online_calibration=False,
            enable_nearfield_stress=False,
            seed=0,
        )
        dec_cfg["risk_weight"] = float(arm_overrides["risk_weight"])
        dec_cfg["blockage_detour_m"] = float(arm_overrides["blockage_detour_m"])
        dec_cfg["coll_threshold"] = float(arm_overrides["coll_threshold"])

        agent = ShieldedControlAgent(
            base_agent,
            base_agent,
            encoder,
            mode=str(rcfg.get("shield_mode", "rollout")),
            horizon_steps=int(rcfg.get("shield_horizon", 4)),
            escape_hold_steps=int(rcfg.get("shield_escape_hold", 1)),
            trigger_clear_m=float(rcfg.get("shield_trigger_clear", 7.5)),
            trigger_proj_s=float(rcfg.get("shield_trigger_proj_s", 2.0)),
            d_safe=float(rcfg.get("shield_d_safe", 1.2)),
            radius_inflate=float(rcfg.get("shield_radius_inflate", 1.25)),
            timeout_ms=float(rcfg.get("shield_timeout_ms", 8.0)),
        )
        if sname == "continual_dynamic":
            suite_eps: list[dict[str, Any]] = []
            for t_idx, tm in enumerate(smeta["tracks"]):
                tobj = json.loads(Path(tm["path"]).read_text(encoding="utf-8"))
                if smoke:
                    tobj = copy.deepcopy(tobj)
                    tobj["cases"] = tobj["cases"][: int(tm["num_cases"])]
                td = arm_dir / sname / f"track_{t_idx:02d}"
                td.mkdir(parents=True, exist_ok=True)
                _, recs = evaluate_suite(
                    agent,
                    encoder,
                    tobj,
                    decision_config=copy.deepcopy(dec_cfg),
                    output_dir=td,
                    save_trajectories=False,
                    keep_online_state=False,
                )
                for rec, case in zip(recs, tobj["cases"]):
                    rec["category"] = case.get("category")
                    rec["stage_tag"] = case.get("stage_tag")
                    rec["track_id"] = f"track_{t_idx:02d}"
                suite_eps.extend(recs)
            write_json(arm_dir / sname / "episodes.json", suite_eps)
            write_json(arm_dir / sname / "summary.json", summarize_records(suite_eps))
            arm_eps[sname] = suite_eps
        else:
            sobj = json.loads(Path(smeta["path"]).read_text(encoding="utf-8"))
            if smoke:
                sobj = copy.deepcopy(sobj)
                sobj["cases"] = sobj["cases"][: int(smeta["num_cases"])]
            sd = arm_dir / sname
            sd.mkdir(parents=True, exist_ok=True)
            s_sum, recs = evaluate_suite(
                agent,
                encoder,
                sobj,
                decision_config=copy.deepcopy(dec_cfg),
                output_dir=sd,
                save_trajectories=False,
                keep_online_state=False,
            )
            write_json(sd / "episodes.json", recs)
            write_json(sd / "summary.json", s_sum)
            arm_eps[sname] = recs

    ep_shas = {sname: sha256_file(arm_dir / sname / "episodes.json") for sname in ALL_TEST_SUITES}
    write_json(
        arm_dir / "arm_done.json",
        {
            "arm_name": arm_name,
            "manifest_sha256": manifest_sha,
            "arm_overrides": arm_overrides,
            "wall_seconds": float(time.perf_counter() - t0),
            "episode_file_sha256": ep_shas,
            "runtime_env_fingerprint": runtime_env_fp,
        },
    )
    return arm_eps


def _try_load_all_native_baselines(
    manifest: dict[str, Any],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """只读加载全部 7 个原生外部基线在 dev dynamic_v2 的历史回合日志作参考对照（绝不参与选模）。"""
    if manifest.get("smoke"):
        return {}
    root = project_path(DEFAULT_NATIVE_SFF_EVAL_ROOT)
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for bname in NATIVE_BASELINE_NAMES:
        loaded: dict[str, list[dict[str, Any]]] = {}
        ok = True
        for s in ALL_TEST_SUITES:
            p = root / s / bname / "episodes.json"
            if not p.exists():
                ok = False
                break
            eps = json.loads(p.read_text(encoding="utf-8"))
            if len(eps) != int(manifest["dev_suites"][s]["num_cases"]):
                ok = False
                break
            loaded[s] = eps
        if ok:
            out[bname] = loaded
    return out


def evaluate_x0dev_preregistered_verdict(
    pair_all400: dict[str, Any],
    arm_x0_summary: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """按预注册开发实践门槛对 x0_half_coll_risk vs x0_ref_cfm0 输出明确通过/未通过清单（非确证非劣）。"""
    th = protocol["preregistered_dev_practical_thresholds"]
    dt = protocol["descriptive_dev_targets_not_noninferiority_proof"]
    bs_pl = pair_all400.get("both_success_delta_pl_m")
    bc_pl = (pair_all400.get("both_cf_success_sensitivity") or {}).get("both_cf_delta_pl_m")
    bs_ec = pair_all400.get("both_success_delta_ec")
    bs_sm = pair_all400.get("both_success_delta_sm")
    cf_diff_pp = float(pair_all400["cf_sr_diff"]) * 100.0
    d_par = int(pair_all400["delta_par_count"])
    d_to = int(pair_all400["delta_timeout_count"])

    checks = {
        "both_success_pl_saving_ge_6m": (bs_pl is not None) and (float(bs_pl) <= -float(th["min_meaningful_pl_saving_m"])),
        "both_cf_pl_saving_ge_6m": (bc_pl is not None) and (float(bc_pl) <= -float(th["min_meaningful_pl_saving_m"])),
        "cf_sr_drop_le_1pp": cf_diff_pp >= -float(th["max_allowed_cf_sr_drop_pp"]),
        "net_par_not_increased": d_par <= int(th["max_allowed_net_par_increase"]),
        "net_timeout_not_increased": d_to <= int(th["max_allowed_net_timeout_increase"]),
        "both_success_ec_not_increased": (bs_ec is not None) and (float(bs_ec) <= float(th["max_allowed_ec_increase"])),
        "both_success_sm_increase_le_0_50": (bs_sm is not None) and (float(bs_sm) <= float(th["max_allowed_sm_increase"])),
    }
    desc_targets = {
        "x0_cf_sr_ge_98_25pct": float(arm_x0_summary["cf_sr"]) >= float(dt["target_cf_sr_min"]) - 1e-12,
        "x0_sm_le_8_50": (arm_x0_summary["succ_sm_mean"] is not None) and (float(arm_x0_summary["succ_sm_mean"]) <= float(dt["target_sm_max"])),
    }
    return {
        "all_preregistered_dev_checks_passed": bool(all(checks.values())),
        "preregistered_dev_checks": checks,
        "descriptive_dev_targets": desc_targets,
        "note": "仅用于开发集决策筛选，不构成确认集统计非劣性证明。",
    }


def run_phase2b_x0_dev(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    out_dir: str | Path = DEFAULT_X0DEV_OUT_ROOT,
    device: str = "cuda",
) -> dict[str, Any]:
    """核验冻结清单后顺序运行双臂单因素 dev 400 例对照并输出完整报告与 SHA256。"""
    manifest, verified_sha = verify_x0dev_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    dev = str(resolve_device(device))
    runtime_fp = collect_runtime_env_fingerprint(dev)
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    t_all0 = time.perf_counter()

    ecs_p = Path(manifest["checkpoints"]["ecs_best"]["path"])
    base_agent, encoder, _ = load_checkpoint(ecs_p, dev)

    eval_episodes: dict[str, dict[str, list[dict[str, Any]]]] = {}
    eval_summaries: dict[str, Any] = {}
    rh_telemetry: dict[str, Any] = {}
    for arm_name in manifest["preregistered_protocol"]["execution_order"]:
        eps_map = _eval_x0dev_arm(
            arm_name,
            arm_overrides=manifest["arms"][arm_name],
            manifest=manifest,
            arm_dir=out_root / "eval_dev" / arm_name,
            manifest_sha=verified_sha,
            base_agent=base_agent,
            encoder=encoder,
            device=dev,
            runtime_env_fp=runtime_fp,
        )
        eval_episodes[arm_name] = eps_map
        eval_summaries[arm_name] = _summarize_dev_arm(eps_map)
        rh_telemetry[arm_name] = _summarize_rh_mpr_telemetry(eps_map)

    suite_names = list(ALL_TEST_SUITES)
    core_suites = [s for s in suite_names if s != "continual_dynamic"]
    paired: dict[str, Any] = {}
    pair_defs = [
        ("x0_half_coll_risk_vs_ref_all400", "x0_half_coll_risk", "x0_ref_cfm0", suite_names),
        ("x0_half_coll_risk_vs_ref_core320", "x0_half_coll_risk", "x0_ref_cfm0", core_suites),
        ("x0_half_coll_risk_vs_ref_ood100", "x0_half_coll_risk", "x0_ref_cfm0", ["ood_dynamic_8"]),
        ("x0_half_coll_risk_vs_ref_continual80", "x0_half_coll_risk", "x0_ref_cfm0", ["continual_dynamic"]),
    ]
    for idx, (pname, a_k, b_k, s_list) in enumerate(pair_defs):
        res_p = _summarize_arm_pair_step3a(
            pname,
            "phase2b_x0_dev_single_variable",
            eval_episodes[a_k],
            eval_episodes[b_k],
            s_list,
            min_meaningful_gain=0.03,
            boot_seed=20261001 + idx * 17,
        )
        res_p["both_cf_success_sensitivity"] = _both_cf_success_efficiency_diff(
            eval_episodes[a_k], eval_episodes[b_k], s_list
        )
        paired[pname] = res_p

    verdict = evaluate_x0dev_preregistered_verdict(
        paired["x0_half_coll_risk_vs_ref_all400"],
        eval_summaries["x0_half_coll_risk"],
        manifest["preregistered_protocol"],
    )

    # 只读参考：全部 7 个原生外部基线汇总 + x0 vs 原生基线配对表（绝不参与选模）
    native_loaded = _try_load_all_native_baselines(manifest)
    readonly_native_table: dict[str, Any] = {}
    readonly_x0_vs_native: dict[str, Any] = {}
    for idx, (bname, beps) in enumerate(native_loaded.items()):
        readonly_native_table[bname] = _summarize_dev_arm(beps)
        rp = _summarize_arm_pair_step3a(
            f"x0_half_coll_risk_vs_native_{bname}_all400",
            "phase2b_x0_readonly_native_reference",
            eval_episodes["x0_half_coll_risk"],
            beps,
            suite_names,
            min_meaningful_gain=0.03,
            boot_seed=20261101 + idx * 13,
        )
        rp["both_cf_success_sensitivity"] = _both_cf_success_efficiency_diff(
            eval_episodes["x0_half_coll_risk"], beps, suite_names
        )
        readonly_x0_vs_native[bname] = rp

    report = {
        "benchmark": "coevo_v3_phase2b_x0_dev_single_variable",
        "inference_role": "dev_diagnostic_single_variable_comparison_not_confirmation",
        "manifest_sha256": verified_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "runtime_env_fingerprint": runtime_fp,
        "total_wall_seconds": float(time.perf_counter() - t_all0),
        "dev_eval_arms": eval_summaries,
        "rh_mpr_telemetry": rh_telemetry,
        "paired_comparisons": paired,
        "preregistered_dev_verdict": verdict,
        "readonly_native_external_baselines_summary": readonly_native_table,
        "readonly_x0_vs_native_external_baselines": readonly_x0_vs_native,
    }
    rep_p = out_root / "phase2b_x0_dev_report.json"
    write_json(rep_p, report)
    rep_sha = sha256_file(rep_p)
    (out_root / "phase2b_x0_dev_report.sha256").write_text(f"{rep_sha}  {rep_p.name}\n", encoding="utf-8")
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CoEvo v3 Phase 2B-X0 双臂单因素 dev 400 例受控对照")
    parser.add_argument("--freeze-manifest", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--expected-manifest-sha256", default="")
    parser.add_argument("--out-dir", default=DEFAULT_X0DEV_OUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    mp = project_path(args.out_dir) / "phase2b_x0_dev_manifest.json"
    if args.freeze_manifest:
        mpath, msha = generate_and_freeze_x0dev_manifest(args.out_dir, smoke=args.smoke)
        print(f"[Phase2B-X0] 冻结清单已生成：{mpath}", flush=True)
        print(f"[Phase2B-X0] 独立 SHA256：{msha}", flush=True)
        return
    if args.run_all:
        if not args.expected_manifest_sha256:
            parser.error("--run-all 必须显式传入 --expected-manifest-sha256")
        rep = run_phase2b_x0_dev(
            mp,
            expected_manifest_sha256=args.expected_manifest_sha256,
            out_dir=args.out_dir,
            device=args.device,
        )
        print(f"\n[Phase2B-X0 DONE] wall={rep['total_wall_seconds']:.1f}s", flush=True)
        for aname, s in rep["dev_eval_arms"].items():
            tm = s["timing_overall"]
            rt = rep["rh_mpr_telemetry"][aname]["overall"]
            pl_s = f"{s['succ_pl_mean']:.1f}m" if s["succ_pl_mean"] is not None else "N/A"
            pt_s = f"{s['succ_pt_mean']:.1f}s" if s["succ_pt_mean"] is not None else "N/A"
            ec_s = f"{s['succ_ec_mean']/1e3:.1f}k" if s["succ_ec_mean"] is not None else "N/A"
            sm_s = f"{s['succ_sm_mean']:.2f}" if s["succ_sm_mean"] is not None else "N/A"
            print(
                f"  {aname:20s} | CF-SR={s['cf_sr']*100:5.2f}% ({s['cf_sr_count']:3d}/{s['n_episodes']}) "
                f"PAR={s['par_count']:2d} TO={s['timeout_count']:2d} Dmg={s['damage_mean']:.4f} "
                f"PL={pl_s} PT={pt_s} EC={ec_s} Sm={sm_s} "
                f"| plan={tm['plan_ep_mean_ms']:.1f}ms refine={tm['shield_ep_mean_ms']:.1f}ms tot={tm['total_plan_plus_shield_ep_mean_ms']:.1f}ms "
                f"rh_int={rt['total_interventions']} rh_fb={rt['total_timeout_fallbacks']}",
                flush=True,
            )
        p400 = rep["paired_comparisons"]["x0_half_coll_risk_vs_ref_all400"]
        bc = p400["both_cf_success_sensitivity"]
        print(
            f"  [Paired 400] CF_diff={p400['cf_sr_diff']*100:+.2f}pp ({p400['b10_a_wins']}/{p400['b01_b_wins']}, p={p400['mcnemar_exact_p']:.4f}) "
            f"dPAR={p400['delta_par_count']:+d} dTO={p400['delta_timeout_count']:+d} dDmg={p400['delta_damage_mean']:+.4f} "
            f"| both_succ(n={p400['both_success_n']}): dPL={p400['both_success_delta_pl_m']} dPT={p400['both_success_delta_pt_s']} "
            f"dEC={p400['both_success_delta_ec']} dSm={p400['both_success_delta_sm']} "
            f"| both_cf(n={bc['both_cf_success_n']}): dPL={bc['both_cf_delta_pl_m']}",
            flush=True,
        )
        print(f"  [Verdict] all_passed={rep['preregistered_dev_verdict']['all_preregistered_dev_checks_passed']} checks={rep['preregistered_dev_verdict']['preregistered_dev_checks']}", flush=True)
        return
    parser.error("请显式指定 --freeze-manifest 或 --run-all")


if __name__ == "__main__":
    main()
