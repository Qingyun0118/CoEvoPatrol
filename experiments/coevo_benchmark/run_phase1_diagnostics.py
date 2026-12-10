"""CoEvo v3 Phase 1A：开发集零训练单因素诊断与中段残余碰撞取证（dynamic_v2 400 例）。

严格开发诊断口径（绝不触碰 holdout50k / confirm400k / step3b_probe）：
  1. 4 组零训练受控单因素臂（均在冻结 TD3_latest + 冻结 CFM_step0 + 精简 RH-MPR H=4/hold=1 上）：
     - p1a_ref_cfm_on：基线对照（直线+14m 阻塞几何、默认风险权重、SysID 关）；
     - p1a_static_astar：单因素仅将几何效率项替换为静态岛礁精确 A*（同外部基线静态地图权限，缓存构图严格计入 IT/ep）；
     - p1a_static_astar_lean_risk：静态 A* + 轻量化风险权重（分离“静态拓扑效应”与“旧版裸 TD3 过保守惩罚效应”）；
     - p1a_sysid_pred_only：单因素仅开启严格因果 OnlineWAMVSysID 更新 RH-MPR 内部预测动力学（关闭逆补偿，零 Actor 改写、零高层绑定、零 OOD 标签分支），在全 400 例上检验推进器/阻尼故障救援与正常/传感异常场景是否零退化。
  2. 中段残余碰撞取证（针对 p1a_ref_cfm_on 全部非无撞回合）：
     - 零动作改写、零 RNG 扰动精确重放（核验 collision/damage/path_length 逐回合一致）；
     - 逐例定量拆解：首次撞击距最近选点耗时、撞击障碍静/动态属性、进入 20m K=5 感知掩码的提前量与 2.0s 内是否被 K=5 截断挤出、2.0s 内超时回退次数、事后真实推进/阻尼失配幅度，以及撞前 1.5s/1.0s/0.5s 处 13 动作逃逸扇在标称 vs 真实动力学下的可行解余量。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from Decision.coevo.safety_shield import _build_escape_candidates, _decode_obs_world_state
from Decision.coevo.selector import clear_model_cache
from Decision.coevo.sysid import CoEvoOnlineAgent
from Env.env import ENV_PHYSICS_VERSION
from evaluator import evaluate_suite, summarize_records
from experiments.coevo_benchmark.eval_coevo import (
    ShieldedControlAgent,
    make_coevo_decision_config,
)
from experiments.coevo_benchmark.eval_harness import (
    ALL_TEST_SUITES,
    DEFAULT_SUITE_ROOT,
    resolve_suite_paths,
)
from experiments.coevo_benchmark.run_step2b_holdout import (
    _index_episodes_strict,
    clopper_pearson_ci,
    mcnemar_exact,
    paired_diff_exact_cp_ci,
    sha256_file,
)
from experiments.coevo_benchmark.run_step3a_orthogonal import (
    DEFAULT_CFM_STEP0_CKPT,
    DEFAULT_TD3_LATEST_CKPT,
    LEAN_SHIELD_CONFIG,
    STEP3A_CORE_DEPENDENCY_FILES,
    _summarize_arm_pair_step3a,
    collect_runtime_env_fingerprint,
    summarize_three_axis_timing,
)
from runtime import build_env, load_checkpoint, project_path, resolve_device, write_json

DEFAULT_PHASE1A_OUT_ROOT = "Results/coevo_experiments/fair_v2/coevo_v3_phase1a_diag"

PHASE1A_CORE_DEPENDENCY_FILES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *STEP3A_CORE_DEPENDENCY_FILES,
            "experiments/coevo_benchmark/run_phase1_diagnostics.py",
        )
    )
)

PHASE1A_ARMS: dict[str, dict[str, Any]] = {
    "p1a_ref_cfm_on": {
        "description": "开发对照基线：冻结 CFM_step0（直线+14m阻塞）+ 冻结 TD3_latest + 精简 RH-MPR（H=4/hold=1，无 SysID）",
        "geom_distance_mode": "straight_blockage",
        "decision_overrides": {},
        "enable_sysid_pred_only": False,
        "refine_config": copy.deepcopy(LEAN_SHIELD_CONFIG),
    },
    "p1a_static_astar": {
        "description": "单因素静态 A* 替换：仅将几何效率项替换为静态岛礁精确 A*（2m 栅格/1m 净空，缓存构图计入 IT/ep）",
        "geom_distance_mode": "static_astar",
        "decision_overrides": {
            "geom_distance_mode": "static_astar",
            "static_astar_resolution": 2.0,
            "static_astar_margin": 1.0,
        },
        "enable_sysid_pred_only": False,
        "refine_config": copy.deepcopy(LEAN_SHIELD_CONFIG),
    },
    "p1a_static_astar_lean_risk": {
        "description": "开发反事实风险代价组合干预（静态 A* + 同步下调 5 项风险权重/惩罚：risk/dmg/fail/geom_soft/infeasible；非单参消融，直接对照 static_astar）",
        "geom_distance_mode": "static_astar",
        "decision_overrides": {
            "geom_distance_mode": "static_astar",
            "static_astar_resolution": 2.0,
            "static_astar_margin": 1.0,
            "risk_weight": 0.5,
            "damage_weight": 0.8,
            "fail_weight": 0.5,
            "geom_soft_weight": 0.0,
            "infeasible_penalty": 0.0,
        },
        "enable_sysid_pred_only": False,
        "refine_config": copy.deepcopy(LEAN_SHIELD_CONFIG),
    },
    "p1a_sysid_pred_only": {
        "description": "单因素因果 SysID 仅更新 RH-MPR 内部预测动力学（关闭逆补偿、零 Actor 改写、零高层 SysID 绑定）",
        "geom_distance_mode": "straight_blockage",
        "decision_overrides": {},
        "enable_sysid_pred_only": True,
        "refine_config": copy.deepcopy(LEAN_SHIELD_CONFIG),
    },
}

PHASE1A_PROTOCOL: dict[str, Any] = {
    "inference_role": "dev_diagnostic_only_not_confirmation",
    "scope_statement": (
        "Phase 1A 仅运行于已知开发套件 dynamic_v2（7 套件 400 例），用于零训练单因素诊断与中段残余碰撞取证，"
        "严禁触碰 holdout50k、step3b_probe 或 confirm400k，不构成最终泛化确认结论。"
    ),
    "static_astar_permission": (
        "static_astar 模式仅从当前 decision_context['obstacles'] 筛选静态岛礁（not o['movable']，缺字段时按 "
        "hypot(vx, vy) <= 1e-6 回退）构建 ReferencePlanner(resolution=2.0, safety_margin=1.0)，权限不高于外部基线 "
        "LKH-3/SFF*，零动态未来信息，构图与路径查询缓存耗时全部计入 planning_seconds 并单列 static_astar_ep_mean_ms；"
        "当 A* 无法生成净空路径（返回 None）时，沿用原走廊阻塞几何估计兜底并计数，绝不降价为直线距离。"
    ),
    "risk_bundle_counterfactual_note": (
        "p1a_static_astar_lean_risk 为同步调整 5 项风险权重/惩罚（risk_weight/damage_weight/fail_weight/geom_soft_weight/"
        "infeasible_penalty）的开发反事实风险代价组合干预，而非单参数消融；报告中单独提供其相对 p1a_static_astar 的直接逐例对照。"
    ),
    "sysid_pred_only_boundary": (
        "p1a_sysid_pred_only 仅将严格因果 OnlineWAMVSysID 输出的 (eta_left, eta_right, damping_scale) 传入 "
        "RH-MPR 的 3-DOF 预测推演，关闭逆补偿（enable_compensation=False）、零 Actor 输出改写、零高层绑定、"
        "零 OOD 标签分支；在全 400 例（含 nominal 与 sensor_anomaly）上同步评估救援与潜在退化。"
    ),
    "forensics_boundary": (
        "中段残余碰撞取证仅在 p1a_ref_cfm_on 的非无撞回合上事后重放并记录可疑线索（不改写任何控制动作或 RNG），"
        "严格核验终止原因、步数、访问序列、选点序列、碰撞步数及损耗事件序列一致性；仅通过全项重放核验的案例计入原始失败总体统计，"
        "重放分叉单独列出；禁止将事后真实动力学特征注入在线策略。"
    ),
}


def generate_and_freeze_phase1a_manifest(
    out_dir: str | Path = DEFAULT_PHASE1A_OUT_ROOT,
    *,
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    td3_latest_ckpt: str | Path = DEFAULT_TD3_LATEST_CKPT,
    cfm_step0_ckpt: str | Path = DEFAULT_CFM_STEP0_CKPT,
    smoke: bool = False,
) -> tuple[Path, str]:
    """冻结 Phase 1A 开发诊断清单与独立 SHA256。"""
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    suite_paths = resolve_suite_paths(suite_root)

    suites_meta: dict[str, Any] = {}
    total_episodes = 0
    for sname in ALL_TEST_SUITES:
        sp = suite_paths[sname]
        if sname == "continual_dynamic":
            tracks = []
            n_cases = 0
            for tp in sp:
                data = json.loads(tp.read_text(encoding="utf-8"))
                cases = data["cases"][:2] if smoke else data["cases"]
                n_cases += len(cases)
                tracks.append({"path": str(tp.resolve()), "num_cases": len(cases), "sha256": sha256_file(tp)})
            suites_meta[sname] = {"tracks": tracks, "num_cases": n_cases}
            total_episodes += n_cases
        else:
            data = json.loads(sp.read_text(encoding="utf-8"))
            cases = data["cases"][:2] if smoke else data["cases"]
            suites_meta[sname] = {"path": str(sp.resolve()), "num_cases": len(cases), "sha256": sha256_file(sp)}
            total_episodes += len(cases)

    td3_p = project_path(td3_latest_ckpt).resolve()
    cfm_p = project_path(cfm_step0_ckpt).resolve()
    manifest = {
        "version": 1,
        "benchmark": "coevo_v3_phase1a_zero_training_diagnostics",
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "suite_root": str(project_path(suite_root).resolve()),
        "total_episodes_per_arm": int(total_episodes),
        "suites": suites_meta,
        "checkpoints": {
            "td3_latest": {"path": str(td3_p), "sha256": sha256_file(td3_p)},
            "cfm_step0": {"path": str(cfm_p), "sha256": sha256_file(cfm_p)},
        },
        "code_sha256": {rel: sha256_file(project_path(rel)) for rel in PHASE1A_CORE_DEPENDENCY_FILES},
        "arms": copy.deepcopy(PHASE1A_ARMS),
        "preregistered_protocol": copy.deepcopy(PHASE1A_PROTOCOL),
    }
    mp = out_root / "phase1a_diagnostics_manifest.json"
    write_json(mp, manifest)
    msha = sha256_file(mp)
    (out_root / "phase1a_diagnostics_manifest.sha256").write_text(f"{msha}  {mp.name}\n", encoding="utf-8")
    return mp, msha


def verify_phase1a_manifest(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    """核验 Phase 1A 冻结清单 SHA256、场景文件、检查点、代码依赖与协议。"""
    mp = project_path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"Phase 1A 清单不存在：{mp}")
    exp = str(expected_manifest_sha256 or "").strip().lower()
    if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
        raise RuntimeError(f"必须提供合法 64 位 expected_manifest_sha256：{expected_manifest_sha256!r}")
    actual = sha256_file(mp)
    if actual != exp:
        raise RuntimeError(f"Phase 1A 清单 SHA256 失配：{actual} != {exp}")

    mf = json.loads(mp.read_text(encoding="utf-8"))
    if mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"物理版本失配：{mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if mf.get("arms") != PHASE1A_ARMS:
        raise RuntimeError("清单 arms 与代码锁定 PHASE1A_ARMS 不一致")
    if mf.get("preregistered_protocol") != PHASE1A_PROTOCOL:
        raise RuntimeError("清单 preregistered_protocol 与代码锁定 PHASE1A_PROTOCOL 不一致")

    for sname, smeta in mf["suites"].items():
        if sname == "continual_dynamic":
            for tm in smeta["tracks"]:
                if sha256_file(tm["path"]) != tm["sha256"]:
                    raise RuntimeError(f"continual 场景 SHA256 失配：{tm['path']}")
        else:
            if sha256_file(smeta["path"]) != smeta["sha256"]:
                raise RuntimeError(f"场景 SHA256 失配：{sname}")
    for k, cmeta in mf["checkpoints"].items():
        if sha256_file(cmeta["path"]) != cmeta["sha256"]:
            raise RuntimeError(f"检查点 SHA256 失配：{k}")
    cmap = mf.get("code_sha256", {})
    missing = [f for f in PHASE1A_CORE_DEPENDENCY_FILES if f not in cmap]
    if missing:
        raise RuntimeError(f"清单缺少核心代码依赖：{missing}")
    for rel, h in cmap.items():
        if sha256_file(project_path(rel)) != h:
            raise RuntimeError(f"代码文件 SHA256 失配：{rel}")
    return mf, actual


def _build_phase1a_agent_and_dec(
    acfg: dict[str, Any],
    manifest: dict[str, Any],
    base_agent: Any,
    encoder: Any,
    *,
    device: str,
) -> tuple[ShieldedControlAgent, dict[str, Any]]:
    inner: Any = (
        CoEvoOnlineAgent(base_agent, encoder, enable_compensation=False, enable_spike_filter=False)
        if bool(acfg.get("enable_sysid_pred_only", False))
        else base_agent
    )
    rcfg = acfg["refine_config"]
    agent = ShieldedControlAgent(
        inner,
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
    dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        manifest["checkpoints"]["cfm_step0"]["path"],
        device=device,
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
    )
    dec_cfg.update(copy.deepcopy(acfg.get("decision_overrides", {})))
    return agent, dec_cfg


def _evaluate_phase1a_arm(
    arm_name: str,
    acfg: dict[str, Any],
    manifest: dict[str, Any],
    *,
    arm_dir: Path,
    manifest_sha: str,
    base_agent: Any,
    encoder: Any,
    device: str,
    runtime_env_fp: dict[str, Any],
    resume: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    suite_names = list(ALL_TEST_SUITES)
    smoke = bool(manifest.get("smoke", False))
    meta_path = arm_dir / "arm_meta.json"
    if resume and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("manifest_sha256") != manifest_sha:
            raise RuntimeError(f"拒绝 --resume 复用 {arm_name}：清单 SHA256 失配")
        if meta.get("runtime_env_fingerprint") != runtime_env_fp:
            raise RuntimeError(f"拒绝 --resume 复用 {arm_name}：硬件运行指纹失配")
        ep_hashes = meta.get("episode_file_sha256", {})
        loaded: dict[str, list[dict[str, Any]]] = {}
        for sname in suite_names:
            ep_p = arm_dir / sname / "episodes.json"
            if not ep_p.exists() or ep_hashes.get(sname) != sha256_file(ep_p):
                raise RuntimeError(f"拒绝 --resume 复用 {arm_name}：{ep_p} 校验失败")
            eps = json.loads(ep_p.read_text(encoding="utf-8"))
            if len(eps) != int(manifest["suites"][sname]["num_cases"]):
                raise RuntimeError(f"拒绝 --resume 复用 {arm_name}：{sname} 回合数不匹配")
            loaded[sname] = eps
        _index_episodes_strict(loaded, suite_names)
        print(f"[Phase1A] Resume verified arm: {arm_name} ({runtime_env_fp['resolved_device']})", flush=True)
        return loaded

    clear_model_cache()
    agent, dec_cfg = _build_phase1a_agent_and_dec(acfg, manifest, base_agent, encoder, device=device)
    arm_dir.mkdir(parents=True, exist_ok=True)
    arm_eps: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    print(f"\n[Phase1A] Running {arm_name} ({acfg['description']}) ...", flush=True)

    for sname in suite_names:
        s_out = arm_dir / sname
        s_out.mkdir(parents=True, exist_ok=True)
        if sname == "continual_dynamic":
            all_recs: list[dict[str, Any]] = []
            for t_idx, tmeta in enumerate(manifest["suites"][sname]["tracks"]):
                suite_obj = json.loads(Path(tmeta["path"]).read_text(encoding="utf-8"))
                if smoke:
                    suite_obj = copy.deepcopy(suite_obj)
                    suite_obj["cases"] = suite_obj["cases"][:2]
                _, recs = evaluate_suite(
                    agent,
                    encoder,
                    suite_obj,
                    decision_config=copy.deepcopy(dec_cfg),
                    output_dir=s_out / f"track_{t_idx:02d}",
                    save_trajectories=False,
                    keep_online_state=False,
                    prepare_env=None,
                )
                for rec, case in zip(recs, suite_obj["cases"]):
                    rec["category"] = case.get("category")
                    rec["stage_tag"] = case.get("stage_tag")
                    rec["track_id"] = f"track_{t_idx:02d}"
                all_recs.extend(recs)
            write_json(s_out / "episodes.json", all_recs)
            write_json(s_out / "summary.json", summarize_records(all_recs))
            arm_eps[sname] = all_recs
        else:
            suite_obj = json.loads(Path(manifest["suites"][sname]["path"]).read_text(encoding="utf-8"))
            if smoke:
                suite_obj = copy.deepcopy(suite_obj)
                suite_obj["cases"] = suite_obj["cases"][:2]
            s_sum, recs = evaluate_suite(
                agent,
                encoder,
                suite_obj,
                decision_config=copy.deepcopy(dec_cfg),
                output_dir=s_out,
                save_trajectories=False,
                keep_online_state=False,
                prepare_env=None,
            )
            for rec, case in zip(recs, suite_obj["cases"]):
                if "category" not in rec and case.get("category") is not None:
                    rec["category"] = case.get("category")
                if "stage_tag" not in rec and case.get("stage_tag") is not None:
                    rec["stage_tag"] = case.get("stage_tag")
            write_json(s_out / "episodes.json", recs)
            write_json(s_out / "summary.json", s_sum)
            arm_eps[sname] = recs

    _index_episodes_strict(arm_eps, suite_names)
    ep_shas = {sname: sha256_file(arm_dir / sname / "episodes.json") for sname in suite_names}
    write_json(
        meta_path,
        {
            "manifest_sha256": manifest_sha,
            "arm_name": arm_name,
            "suite_names": suite_names,
            "runtime_env_fingerprint": runtime_env_fp,
            "episode_file_sha256": ep_shas,
            "wall_seconds": float(time.perf_counter() - t0),
        },
    )
    return arm_eps


def _locate_case_spec(manifest: dict[str, Any], suite_name: str, case_id: str, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """根据 (suite_name, case_id, seed) 精确定位原始冻结场景字典与套件 env 配置。"""
    smeta = manifest["suites"][suite_name]
    if suite_name == "continual_dynamic":
        for tmeta in smeta["tracks"]:
            sobj = json.loads(Path(tmeta["path"]).read_text(encoding="utf-8"))
            for c in sobj["cases"]:
                if str(c["case_id"]) == str(case_id) and int(c["seed"]) == int(seed):
                    return sobj, c
    else:
        sobj = json.loads(Path(smeta["path"]).read_text(encoding="utf-8"))
        for c in sobj["cases"]:
            if str(c["case_id"]) == str(case_id) and int(c["seed"]) == int(seed):
                return sobj, c
    raise KeyError(f"未找到场景：suite={suite_name}, case_id={case_id}, seed={seed}")


def _match_obs_to_true_obstacles_1to1(
    obs: dict[str, Any],
    true_obs_list: list[Any],
    robot_pos: np.ndarray,
    robot_theta: float,
    *,
    max_match_dist: float = 6.0,
) -> dict[str, Any]:
    """将带噪 K=5 局部观测以最优一对一二分匹配映回真实障碍索引（仅用于事后取证），并标注匹配不确定性。"""
    px, py = float(robot_pos[0]), float(robot_pos[1])
    c_th, s_th = math.cos(float(robot_theta)), math.sin(float(robot_theta))
    if not true_obs_list:
        return {
            "matched_ids": set(),
            "slot_to_true": {},
            "true_within_20m": 0,
            "matching_ambiguous": False,
        }
    true_xy = np.array([[float(o.x), float(o.y)] for o in true_obs_list], dtype=np.float64)
    true_r = np.array([float(o.radius) for o in true_obs_list], dtype=np.float64)
    true_dists = np.linalg.norm(true_xy - np.array([px, py]), axis=1) - true_r
    within_20 = int(np.sum(true_dists <= 20.0))

    rows = np.asarray(obs["obstacles"], dtype=np.float64)
    mask = np.asarray(obs["obstacle_mask"], dtype=np.int8)
    valid_slots = [i for i in range(len(mask)) if int(mask[i])]
    if not valid_slots:
        return {
            "matched_ids": set(),
            "slot_to_true": {},
            "true_within_20m": within_20,
            "matching_ambiguous": False,
        }

    # 每个有效槽位取 <= max_match_dist 的最近至多 len(valid_slots) 个真实障碍作为候选，做精确最小代价一对一分配
    slot_cands: list[tuple[int, list[tuple[int, float]]]] = []
    slot_all_within: dict[int, list[tuple[int, float]]] = {}
    for i in valid_slots:
        rx, ry = float(rows[i, 0]), float(rows[i, 1])
        wx = px + c_th * rx - s_th * ry
        wy = py + s_th * rx + c_th * ry
        dists_to_true = np.hypot(true_xy[:, 0] - wx, true_xy[:, 1] - wy)
        order = np.argsort(dists_to_true)
        cands = [(int(j), float(dists_to_true[j])) for j in order if float(dists_to_true[j]) <= max_match_dist]
        slot_all_within[i] = cands
        slot_cands.append((i, cands[: max(len(valid_slots), 5)]))

    best_score = (1, float("inf"))  # (-matched_count, total_dist)
    best_assign: dict[int, int] = {}
    used: set[int] = set()
    cur_assign: dict[int, int] = {}

    def _dfs(pos: int, m_cnt: int, cost: float) -> None:
        nonlocal best_score, best_assign
        rem = len(slot_cands) - pos
        if -(m_cnt + rem) > best_score[0]:
            return
        if pos == len(slot_cands):
            sc = (-m_cnt, cost)
            if sc < best_score:
                best_score = sc
                best_assign = dict(cur_assign)
            return
        slot_i, cands = slot_cands[pos]
        for j, d in cands:
            if j not in used:
                used.add(j)
                cur_assign[slot_i] = j
                _dfs(pos + 1, m_cnt + 1, cost + d)
                del cur_assign[slot_i]
                used.remove(j)
        _dfs(pos + 1, m_cnt, cost)

    _dfs(0, 0, 0.0)

    ambiguous = False
    for slot_i in valid_slots:
        cands = slot_all_within[slot_i]
        if slot_i in best_assign:
            j_best = best_assign[slot_i]
            d_best = next(d for j, d in cands if j == j_best)
            if d_best > 2.5 or any((j != j_best and (d - d_best) <= 2.0) for j, d in cands):
                ambiguous = True
        elif cands:
            # 有效槽位 6m 内有候选却因一对一竞争未能配对
            ambiguous = True

    return {
        "matched_ids": set(best_assign.values()),
        "slot_to_true": best_assign,
        "true_within_20m": within_20,
        "matching_ambiguous": bool(ambiguous),
    }


def _extract_first_obs_impact_event(new_events: list[dict[str, Any]]) -> dict[str, Any]:
    """从首次碰撞控制步的新增损耗事件中提取时间最早的 obs_* 事件；无事件时明示时间与来源未知。"""
    obs_evs = [
        (idx, ev)
        for idx, ev in enumerate(new_events)
        if isinstance(ev, dict) and str(ev.get("source", "")).startswith("obs_")
    ]
    if not obs_evs:
        return {
            "impact_time_exact": False,
            "t_impact_s": None,
            "hit_source": "unknown_no_obs_damage_event",
            "hit_obs_idx": None,
        }
    _, first_ev = min(obs_evs, key=lambda pair: (float(pair[1].get("t", float("inf"))), pair[0]))
    src = str(first_ev.get("source", "unknown"))
    parts = src.split("_")
    hit_idx = int(parts[1]) if len(parts) == 2 and parts[0] == "obs" and parts[1].isdigit() else None
    return {
        "impact_time_exact": True,
        "t_impact_s": float(first_ev["t"]),
        "hit_source": src,
        "hit_obs_idx": hit_idx,
    }


def _select_last_decision_before_impact(
    trace: list[dict[str, Any]],
    t_cutoff: float,
    *,
    strict: bool = True,
) -> float | None:
    """筛选严格早于撞击时刻（strict=True，排除同子步撞后重选）或不晚于控制步起点（strict=False）的最近一次选点时间。"""
    times = []
    for it in trace or []:
        t_dec = float(it.get("elapsed_time", float(it.get("step_count", 0)) * 0.5))
        if strict:
            if t_dec < float(t_cutoff) - 1e-9:
                times.append(t_dec)
        else:
            if t_dec <= float(t_cutoff) + 1e-9:
                times.append(t_dec)
    return max(times) if times else None


def _select_causal_snapshot_not_after(
    step_logs: list[dict[str, Any]],
    imp_idx: int,
    target_t: float,
) -> dict[str, Any] | None:
    """严格只允许读取 t <= target_t 的因果快照；不存在时返回 None（绝不借用未来快照）。"""
    cands = [sl for sl in step_logs[: imp_idx + 1] if float(sl["t"]) <= float(target_t) + 1e-9]
    return cands[-1] if cands else None


def _summarize_fan_headroom(r_out: dict[str, np.ndarray], *, d_safe: float) -> dict[str, int]:
    """区分无障碍碰撞候选数与部署一致可行候选数（无障撞、无撞墙且 min_clear >= d_safe）。"""
    obs_cf = ~np.asarray(r_out["collided"], dtype=bool)
    wall_ok = ~np.asarray(r_out["wall_hit"], dtype=bool)
    clr_ok = np.asarray(r_out["min_clear"], dtype=np.float64) >= float(d_safe)
    deploy_ok = obs_cf & wall_ok & clr_ok
    return {
        "obs_collision_free_cands": int(np.sum(obs_cf)),
        "deploy_feasible_cands": int(np.sum(deploy_ok)),
    }


def _verify_forensic_replay_parity(
    orig_ep: dict[str, Any],
    replay_info: dict[str, Any],
    replay_trace: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    """逐项核验事后取证重放与原始回合的一致性（终止原因、步数、访问序、选点序、碰撞与损耗事件序列）。"""
    mismatches: list[str] = []
    if str(replay_info.get("termination_reason")) != str(orig_ep.get("termination_reason")):
        mismatches.append("termination_reason")
    if bool(replay_info.get("collision")) != bool(orig_ep.get("collision")):
        mismatches.append("collision")
    if "collision_steps" in orig_ep and int(replay_info.get("collision_steps", -1)) != int(orig_ep["collision_steps"]):
        mismatches.append("collision_steps")
    if "step_count" in orig_ep and int(replay_info.get("step_count", -1)) != int(orig_ep["step_count"]):
        mismatches.append("step_count")
    if "num_visited" in orig_ep and int(replay_info.get("num_visited", -1)) != int(orig_ep["num_visited"]):
        mismatches.append("num_visited")
    if "visit_order" in orig_ep and list(replay_info.get("visit_order", [])) != list(orig_ep["visit_order"]):
        mismatches.append("visit_order")
    if abs(float(replay_info.get("damage", 0.0)) - float(orig_ep.get("damage", 0.0))) > 1e-4:
        mismatches.append("damage")
    if "damage_events" in orig_ep:
        orig_evs = [(round(float(e["t"]), 4), str(e["source"])) for e in (orig_ep.get("damage_events") or [])]
        rep_evs = [(round(float(e["t"]), 4), str(e["source"])) for e in (replay_info.get("damage_events") or [])]
        if orig_evs != rep_evs:
            mismatches.append("damage_events_sequence")
    orig_dec = orig_ep.get("decision") or {}
    if "trace" in orig_dec:
        orig_tr = orig_dec.get("trace") or []
        rep_tr = replay_trace or []
        orig_chosen = [it.get("chosen", it.get("selected_index")) for it in orig_tr]
        rep_chosen = [it.get("chosen", it.get("selected_index")) for it in rep_tr]
        if orig_chosen != rep_chosen:
            mismatches.append("decision_trace_chosen_sequence")
        orig_times = [float(it.get("elapsed_time", float(it.get("step_count", 0)) * 0.5)) for it in orig_tr]
        rep_times = [float(it.get("elapsed_time", float(it.get("step_count", 0)) * 0.5)) for it in rep_tr]
        if len(orig_times) != len(rep_times) or any(abs(a - b) > 1e-4 for a, b in zip(orig_times, rep_times)):
            mismatches.append("decision_trace_elapsed_time_sequence")
    return (len(mismatches) == 0), mismatches


def run_midleg_failure_forensics(
    ref_episodes: dict[str, list[dict[str, Any]]],
    manifest: dict[str, Any],
    base_agent: Any,
    encoder: Any,
    *,
    device: str,
) -> dict[str, Any]:
    """对 p1a_ref_cfm_on 全部非无撞回合执行零扰动事后取证，仅将重放核验一致案例计入原始失败总体统计。"""
    ref_cfg = manifest["arms"]["p1a_ref_cfm_on"]
    d_safe = float(ref_cfg["refine_config"].get("shield_d_safe", 1.2))
    cases_to_audit: list[tuple[str, dict[str, Any]]] = []
    for sname in ALL_TEST_SUITES:
        for ep in ref_episodes[sname]:
            if not (ep.get("success") and not ep.get("collision")):
                cases_to_audit.append((sname, ep))

    forensic_rows: list[dict[str, Any]] = []
    verified_factor_counts: dict[str, int] = {}
    matched_collision_count = 0
    matched_non_collision_count = 0
    diverged_cases: list[str] = []

    for sname, orig_ep in cases_to_audit:
        cid = str(orig_ep["case_id"])
        sd = int(orig_ep["seed"])
        sobj, case_obj = _locate_case_spec(manifest, sname, cid, sd)
        clear_model_cache()
        agent, dec_cfg = _build_phase1a_agent_and_dec(ref_cfg, manifest, base_agent, encoder, device=device)

        env_cfg = copy.deepcopy(sobj["env"])
        if case_obj.get("env_overrides"):
            env_cfg.update(copy.deepcopy(case_obj["env_overrides"]))
        task_cfg = {"task": sobj["task"], "env": env_cfg, "decision": copy.deepcopy(dec_cfg)}
        env = build_env(task_cfg, sobj["task"], scene=case_obj["scene"])
        try:
            agent.prepare_episode(keep_state=False)
            obs, info = env.reset(seed=sd)
            agent.on_episode_start(obs, keep_state=False)

            step_logs: list[dict[str, Any]] = []
            first_impact: dict[str, Any] | None = None
            prev_dmg_ev_count = len(info.get("damage_events") or [])
            terminated = truncated = False
            while not (terminated or truncated):
                t_now = float(env.elapsed_time)
                active_obs = env._active_obstacles()
                match_res = _match_obs_to_true_obstacles_1to1(obs, active_obs, env.robot.position, env.robot.theta)
                dom = env._current_domain_state()
                true_eta = (1.0, 1.0) if dom is None else tuple(float(x) for x in dom.get("thruster_efficiency", (1.0, 1.0)))
                true_damp = 1.0 if dom is None else float(dom.get("damping_scale", 1.0))

                prev_obs = obs
                state = encoder(prev_obs)
                fb_before = int(agent.shield._timeout_fallbacks)
                tr_before = int(agent.shield._triggers)
                int_before = int(agent.shield._interventions)
                a_nom = np.asarray(base_agent.act(state, deterministic=True), dtype=np.float32)
                action = np.asarray(agent.act(state, deterministic=True, obs=prev_obs), dtype=np.float32)
                did_fb = int(agent.shield._timeout_fallbacks) > fb_before
                did_trig = int(agent.shield._triggers) > tr_before
                did_int = int(agent.shield._interventions) > int_before

                # 保存用于撞前 1.5s/1.0s/0.5s 动作扇余量事后诊断的只读快照（绝不影响真实执行）
                step_logs.append(
                    {
                        "t": t_now,
                        "seen_obs_ids": match_res["matched_ids"],
                        "true_within_20m": int(match_res["true_within_20m"]),
                        "matching_ambiguous": bool(match_res["matching_ambiguous"]),
                        "did_timeout_fb": did_fb,
                        "did_trigger": did_trig,
                        "did_intervene": did_int,
                        "true_eta": true_eta,
                        "true_damp": true_damp,
                        "obs_copy": copy.deepcopy(prev_obs),
                        "a_nom": a_nom.copy(),
                        "damage_before": float(agent._cur_damage),
                    }
                )

                obs, _, terminated, truncated, info = env.step(action)
                agent.on_step_end(prev_obs, action, obs, info)
                ev_all = info.get("damage_events") or []
                new_evs = ev_all[prev_dmg_ev_count:]
                prev_dmg_ev_count = len(ev_all)

                if first_impact is None and bool(info.get("step_collision")):
                    ev_info = _extract_first_obs_impact_event(new_evs)
                    hit_idx = ev_info["hit_obs_idx"]
                    is_moving = None
                    if hit_idx is not None:
                        de_spec = case_obj["scene"].get("domain_evolution") or {}
                        mov_flags = de_spec.get("obstacle_movable") or []
                        if hit_idx < len(mov_flags):
                            is_moving = bool(mov_flags[hit_idx])
                    sel = getattr(env, "target_selector", None)
                    trace_now = list(getattr(env, "decision_trace", getattr(sel, "trace", [])) or [])
                    if ev_info["impact_time_exact"]:
                        t_imp_exact = float(ev_info["t_impact_s"])
                        # 同一物理子步内先记撞击再检查到点并回调选点，故必须严格排除 t == t_impact_s 的同刻撞后选点
                        last_dec_t = _select_last_decision_before_impact(trace_now, t_imp_exact, strict=True)
                        dt_dec = None if last_dec_t is None else float(t_imp_exact - last_dec_t)
                    else:
                        t_imp_exact = None
                        last_dec_t = _select_last_decision_before_impact(trace_now, t_now, strict=False)
                        dt_dec = None
                    first_impact = {
                        "impact_time_exact": bool(ev_info["impact_time_exact"]),
                        "t_impact_s": t_imp_exact,
                        "t_impact_step_start_s": float(t_now),
                        "t_impact_step_end_s": float(env.elapsed_time),
                        "last_decision_before_impact_s": last_dec_t,
                        "dt_since_last_decision_s": dt_dec,
                        "hit_source": ev_info["hit_source"],
                        "hit_obs_idx": hit_idx,
                        "hit_obs_is_moving": is_moving,
                        "true_eta_at_impact": list(true_eta),
                        "true_damp_at_impact": float(true_damp),
                        "true_within_20m_at_impact": int(match_res["true_within_20m"]),
                        "impact_step_log_idx": len(step_logs) - 1,
                    }

            sel_end = getattr(env, "target_selector", None)
            replay_trace_end = list(getattr(env, "decision_trace", getattr(sel_end, "trace", [])) or [])
            replay_matched, mismatch_fields = _verify_forensic_replay_parity(orig_ep, info, replay_trace_end)
            orig_fb_total = int((orig_ep.get("online_control") or {}).get("shield_timeout_fallbacks", 0))
            replay_fb_total = int(agent.shield.summary().get("shield_timeout_fallbacks", 0))

            if not replay_matched:
                diverged_cases.append(f"{sname}:{cid}:seed={sd}")
                suspected_div_clues: list[str] = []
                if orig_fb_total > 0 or replay_fb_total > 0:
                    suspected_div_clues.append("suspected_wallclock_timeout_jitter_clue")
                forensic_rows.append(
                    {
                        "suite": sname,
                        "case_id": cid,
                        "seed": sd,
                        "replay_matched_orig": False,
                        "replay_mismatch_fields": mismatch_fields,
                        "category_status": "replay_diverged_excluded_from_verified_orig_counts",
                        "orig_termination_reason": str(orig_ep.get("termination_reason")),
                        "replay_termination_reason": str(info.get("termination_reason")),
                        "orig_collision": bool(orig_ep.get("collision")),
                        "replay_collision": bool(env.collision),
                        "orig_damage": float(orig_ep.get("damage", 0.0)),
                        "replay_damage": float(env.damage),
                        "orig_timeout_fallbacks": orig_fb_total,
                        "replay_timeout_fallbacks": replay_fb_total,
                        "suspected_divergence_clues": suspected_div_clues,
                    }
                )
                continue

            if first_impact is None:
                matched_non_collision_count += 1
                factor_tag = f"non_collision_failure_{info.get('termination_reason')}"
                verified_factor_counts[factor_tag] = verified_factor_counts.get(factor_tag, 0) + 1
                forensic_rows.append(
                    {
                        "suite": sname,
                        "case_id": cid,
                        "seed": sd,
                        "replay_matched_orig": True,
                        "replay_mismatch_fields": [],
                        "category_status": "matched_non_collision_failure",
                        "termination_reason": str(info.get("termination_reason")),
                        "end_damage": float(env.damage),
                        "suspected_factors": [factor_tag],
                    }
                )
                continue

            matched_collision_count += 1
            imp_idx = int(first_impact["impact_step_log_idx"])
            t_ref = (
                float(first_impact["t_impact_s"])
                if first_impact["impact_time_exact"]
                else float(first_impact["t_impact_step_start_s"])
            )
            hit_idx = first_impact["hit_obs_idx"]
            recent_2s = [sl for sl in step_logs[: imp_idx + 1] if (t_ref - float(sl["t"])) <= 2.05]

            first_seen_t = None
            if hit_idx is not None:
                for sl in step_logs[: imp_idx + 1]:
                    if hit_idx in sl["seen_obs_ids"]:
                        first_seen_t = float(sl["t"])
                        break
            lead_time_s = (
                None
                if (first_seen_t is None or not first_impact["impact_time_exact"])
                else float(t_ref - first_seen_t)
            )
            matching_amb_2s = any(bool(sl["matching_ambiguous"]) for sl in recent_2s)
            suspected_k5_sat_2s = False
            if hit_idx is not None and first_seen_t is not None:
                seen_after = [sl for sl in recent_2s if float(sl["t"]) >= first_seen_t]
                suspected_k5_sat_2s = any(
                    (hit_idx not in sl["seen_obs_ids"]) and (int(sl["true_within_20m"]) > 5) for sl in seen_after
                )
            fb_2s = sum(1 for sl in recent_2s if sl["did_timeout_fb"])
            max_within_20_2s = max((int(sl["true_within_20m"]) for sl in recent_2s), default=0)

            # 在撞前 1.5s / 1.0s / 0.5s 仅使用 t <= target_t 的因果快照，分别报标称与“参数替换下的预测”（非真实可达性）
            fan_headroom: dict[str, dict[str, Any] | None] = {}
            from Decision.coevo.nearfield_gpu import _extract_td3_actor_numpy

            np_layers = _extract_td3_actor_numpy(base_agent.actor)
            for offset_s, label in ((1.5, "t_minus_1_5s"), (1.0, "t_minus_1_0s"), (0.5, "t_minus_0_5s")):
                target_t = t_ref - offset_s
                cand_sl = _select_causal_snapshot_not_after(step_logs, imp_idx, target_t)
                if cand_sl is None:
                    fan_headroom[label] = None
                    continue
                st = _decode_obs_world_state(cand_sl["obs_copy"])
                cands = _build_escape_candidates(cand_sl["a_nom"])
                hold_arr = np.ones(len(cands), dtype=np.int32)
                r_nom = agent.shield._rollout_candidates(
                    st, cands, base_agent.actor, np_layers,
                    sysid_state=None, damage=cand_sl["damage_before"],
                    enable_compensation=False, asym_deadzone=0.08, hold_steps_per_cand=hold_arr,
                )
                true_sid = {
                    "eta_left": float(cand_sl["true_eta"][0]),
                    "eta_right": float(cand_sl["true_eta"][1]),
                    "damping_scale": float(cand_sl["true_damp"]),
                }
                r_param_sub = agent.shield._rollout_candidates(
                    st, cands, base_agent.actor, np_layers,
                    sysid_state=true_sid, damage=cand_sl["damage_before"],
                    enable_compensation=False, asym_deadzone=0.08, hold_steps_per_cand=hold_arr,
                )
                fan_headroom[label] = {
                    "snapshot_t_s": float(cand_sl["t"]),
                    "target_t_s": float(target_t),
                    "nominal_rollout_prediction": _summarize_fan_headroom(r_nom, d_safe=d_safe),
                    "param_substituted_rollout_prediction": _summarize_fan_headroom(r_param_sub, d_safe=d_safe),
                }

            eta_l, eta_r = first_impact["true_eta_at_impact"]
            damp_t = float(first_impact["true_damp_at_impact"])
            has_dyn_mismatch = (abs(eta_l - 1.0) > 0.10) or (abs(eta_r - 1.0) > 0.10) or (abs(damp_t - 1.0) > 0.20)

            # 独立列出所有同现可疑线索，严禁按优先级覆盖成单一“已识别根因”
            suspected_factors: list[str] = []
            if not first_impact["impact_time_exact"]:
                suspected_factors.append("impact_time_and_source_unknown_no_obs_damage_event")
            if fb_2s > 0:
                suspected_factors.append("timeout_fallback_observed_in_last_2s")
            if has_dyn_mismatch:
                suspected_factors.append("thruster_or_damping_mismatch_present")
            if suspected_k5_sat_2s:
                suspected_factors.append("suspected_k5_slot_saturation_in_last_2s")
            if matching_amb_2s:
                suspected_factors.append("obs_id_matching_ambiguous_in_last_2s")
            if hit_idx is not None and (first_seen_t is None or (lead_time_s is not None and lead_time_s < 1.5)):
                suspected_factors.append("short_or_missing_matched_sensor_lead_time")
            h10 = fan_headroom.get("t_minus_1_0s")
            if h10 is not None and h10["param_substituted_rollout_prediction"]["deploy_feasible_cands"] == 0:
                suspected_factors.append("zero_deploy_feasible_cands_at_t_minus_1_0s_param_sub_pred")
            if not suspected_factors:
                suspected_factors.append("residual_noise_or_motion_extrapolation_clue")

            for ftag in suspected_factors:
                verified_factor_counts[ftag] = verified_factor_counts.get(ftag, 0) + 1

            forensic_rows.append(
                {
                    "suite": sname,
                    "case_id": cid,
                    "seed": sd,
                    "replay_matched_orig": True,
                    "replay_mismatch_fields": [],
                    "category_status": "matched_collision_failure",
                    "orig_damage": float(orig_ep.get("damage", 0.0)),
                    "termination_reason": str(info.get("termination_reason")),
                    "end_damage": float(env.damage),
                    "impact_time_exact": bool(first_impact["impact_time_exact"]),
                    "t_impact_s": first_impact["t_impact_s"],
                    "t_impact_step_start_s": first_impact["t_impact_step_start_s"],
                    "t_impact_step_end_s": first_impact["t_impact_step_end_s"],
                    "last_decision_before_impact_s": first_impact["last_decision_before_impact_s"],
                    "dt_since_last_decision_s": first_impact["dt_since_last_decision_s"],
                    "hit_source": first_impact["hit_source"],
                    "hit_obs_is_moving": first_impact["hit_obs_is_moving"],
                    "matched_sensor_lead_time_s": lead_time_s,
                    "suspected_k5_slot_saturation_in_last_2s": bool(suspected_k5_sat_2s),
                    "obs_id_matching_ambiguous_in_last_2s": bool(matching_amb_2s),
                    "max_true_obs_within_20m_in_last_2s": int(max_within_20_2s),
                    "timeout_fallbacks_in_last_2s": int(fb_2s),
                    "true_eta_at_impact": [eta_l, eta_r],
                    "true_damp_at_impact": damp_t,
                    "fan_headroom_rollout_predictions": fan_headroom,
                    "suspected_factors": suspected_factors,
                }
            )
        finally:
            env.close()

    verified_coll_rows = [r for r in forensic_rows if r.get("category_status") == "matched_collision_failure"]
    verified_exact_coll = [r for r in verified_coll_rows if r.get("impact_time_exact")]
    verified_unknown_coll = [r for r in verified_coll_rows if not r.get("impact_time_exact")]
    return {
        "num_audited_non_cf_episodes": len(forensic_rows),
        "num_replay_matched_episodes": matched_collision_count + matched_non_collision_count,
        "num_replay_diverged_episodes": len(diverged_cases),
        "replay_diverged_case_ids": diverged_cases,
        "verified_orig_failure_breakdown": {
            "matched_collision_failures": matched_collision_count,
            "matched_non_collision_failures": matched_non_collision_count,
            "matched_collision_with_exact_obs_impact_time": len(verified_exact_coll),
            "matched_collision_with_unknown_impact_time": len(verified_unknown_coll),
        },
        "verified_suspected_factor_counts": verified_factor_counts,
        "all_verified_exact_first_impacts_gt_5s_after_decision": (
            all(
                r["dt_since_last_decision_s"] is not None and float(r["dt_since_last_decision_s"]) > 5.0
                for r in verified_exact_coll
            )
            if verified_exact_coll
            else None
        ),
        "cases": forensic_rows,
    }


def _summarize_phase1a_arm(eps_by_suite: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    suite_names = list(ALL_TEST_SUITES)
    all_eps = [e for s in suite_names for e in eps_by_suite[s]]
    n = len(all_eps)
    cf = sum(1 for e in all_eps if e.get("success") and not e.get("collision"))
    sr = sum(1 for e in all_eps if e.get("success"))
    cr = sum(1 for e in all_eps if e.get("collision"))
    par = sum(1 for e in all_eps if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed")
    to = sum(1 for e in all_eps if e.get("termination_reason") == "time_limit")
    succ = [e for e in all_eps if e.get("success")]
    timing = summarize_three_axis_timing(eps_by_suite, suite_names)
    astar_ms = [
        float((e.get("decision") or {}).get("summary", {}).get("static_astar_seconds", 0.0)) * 1000.0 for e in all_eps
    ]
    astar_fb = int(
        sum(int((e.get("decision") or {}).get("summary", {}).get("static_astar_fallbacks", 0)) for e in all_eps)
    )
    per_suite = {}
    for s in suite_names:
        se = eps_by_suite[s]
        ss = [e for e in se if e.get("success")]
        per_suite[s] = {
            "n": len(se),
            "cf_sr": float(sum(1 for e in se if e.get("success") and not e.get("collision")) / max(1, len(se))),
            "par_count": sum(1 for e in se if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed"),
            "damage_mean": float(np.mean([float(e.get("damage", 0.0)) for e in se])) if se else 0.0,
            "pl_mean": float(np.mean([float(e["path_length"]) for e in ss])) if ss else None,
            "pt_mean": float(np.mean([float(e["elapsed_time"]) for e in ss])) if ss else None,
            "ec_mean": float(np.mean([float(e["energy_proxy"]) for e in ss])) if ss else None,
            "sm_mean": float(np.mean([float(e["path_smoothness"]) for e in ss])) if ss else None,
        }
    ood_by_cond: dict[str, dict[str, Any]] = {}
    for e in eps_by_suite.get("ood_dynamic_8", []):
        cond = str(e.get("category") or str(e.get("case_id", "")).split("_0")[0])
        st = ood_by_cond.setdefault(cond, {"n": 0, "cf": 0, "par": 0, "dmg": []})
        st["n"] += 1
        if e.get("success") and not e.get("collision"):
            st["cf"] += 1
        if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed":
            st["par"] += 1
        st["dmg"].append(float(e.get("damage", 0.0)))
    ood_breakdown = {
        k: {"n": v["n"], "cf_sr": float(v["cf"] / max(1, v["n"])), "par": v["par"], "dmg_mean": float(np.mean(v["dmg"]))}
        for k, v in sorted(ood_by_cond.items())
    }
    lo_cp, hi_cp = clopper_pearson_ci(cf, n, alpha=0.05)
    return {
        "n_episodes": n,
        "cf_sr_count": cf,
        "cf_sr": float(cf / max(1, n)),
        "cf_sr_cp_ci95_desc": [lo_cp, hi_cp],
        "sr": float(sr / max(1, n)),
        "cr": float(cr / max(1, n)),
        "par_count": par,
        "timeout_count": to,
        "damage_mean": float(np.mean([float(e.get("damage", 0.0)) for e in all_eps])) if all_eps else 0.0,
        "succ_pl_mean": float(np.mean([float(e["path_length"]) for e in succ])) if succ else None,
        "succ_pt_mean": float(np.mean([float(e["elapsed_time"]) for e in succ])) if succ else None,
        "succ_ec_mean": float(np.mean([float(e["energy_proxy"]) for e in succ])) if succ else None,
        "succ_sm_mean": float(np.mean([float(e["path_smoothness"]) for e in succ])) if succ else None,
        "static_astar_ep_mean_ms": float(np.mean(astar_ms)) if astar_ms else 0.0,
        "static_astar_fallbacks": astar_fb,
        "timing_overall": timing["overall"],
        "per_suite": per_suite,
        "ood_breakdown": ood_breakdown,
    }


def run_phase1a_diagnostics(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    out_dir: str | Path = DEFAULT_PHASE1A_OUT_ROOT,
    device: str = "cuda",
    resume: bool = False,
) -> dict[str, Any]:
    """核验冻结清单后运行 Phase 1A 4 组零训练单因素诊断与中段残余碰撞取证。"""
    manifest, verified_sha = verify_phase1a_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    dev = str(resolve_device(device))
    runtime_fp = collect_runtime_env_fingerprint(dev)
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    t_all0 = time.perf_counter()

    base_agent, encoder, _ = load_checkpoint(manifest["checkpoints"]["td3_latest"]["path"], dev)
    arm_episodes: dict[str, dict[str, list[dict[str, Any]]]] = {}
    arm_summaries: dict[str, Any] = {}
    for arm_name, acfg in manifest["arms"].items():
        eps_by_s = _evaluate_phase1a_arm(
            arm_name,
            acfg,
            manifest,
            arm_dir=out_root / arm_name,
            manifest_sha=verified_sha,
            base_agent=base_agent,
            encoder=encoder,
            device=dev,
            runtime_env_fp=runtime_fp,
            resume=resume,
        )
        arm_episodes[arm_name] = eps_by_s
        arm_summaries[arm_name] = _summarize_phase1a_arm(eps_by_s)

    suite_names = list(ALL_TEST_SUITES)
    core_suites = [s for s in suite_names if s != "continual_dynamic"]
    comparisons: dict[str, Any] = {}
    for idx, cname in enumerate(("p1a_static_astar", "p1a_static_astar_lean_risk", "p1a_sysid_pred_only")):
        comparisons[f"{cname}_vs_ref_all400"] = _summarize_arm_pair_step3a(
            f"{cname}_vs_ref_all400",
            "phase1a_dev_diagnostic",
            arm_episodes[cname],
            arm_episodes["p1a_ref_cfm_on"],
            suite_names,
            min_meaningful_gain=0.03,
            boot_seed=20260701 + idx * 20,
        )
        comparisons[f"{cname}_vs_ref_core320"] = _summarize_arm_pair_step3a(
            f"{cname}_vs_ref_core320",
            "phase1a_dev_diagnostic_core",
            arm_episodes[cname],
            arm_episodes["p1a_ref_cfm_on"],
            core_suites,
            min_meaningful_gain=0.03,
            boot_seed=20260761 + idx * 20,
        )
    # 直接逐例对照：风险代价组合干预（lean_risk）vs 仅静态 A*（static_astar）
    comparisons["p1a_static_astar_lean_risk_vs_static_astar_all400"] = _summarize_arm_pair_step3a(
        "p1a_static_astar_lean_risk_vs_static_astar_all400",
        "phase1a_dev_risk_bundle_counterfactual",
        arm_episodes["p1a_static_astar_lean_risk"],
        arm_episodes["p1a_static_astar"],
        suite_names,
        min_meaningful_gain=0.03,
        boot_seed=20260791,
    )
    comparisons["p1a_static_astar_lean_risk_vs_static_astar_core320"] = _summarize_arm_pair_step3a(
        "p1a_static_astar_lean_risk_vs_static_astar_core320",
        "phase1a_dev_risk_bundle_counterfactual_core",
        arm_episodes["p1a_static_astar_lean_risk"],
        arm_episodes["p1a_static_astar"],
        core_suites,
        min_meaningful_gain=0.03,
        boot_seed=20260795,
    )

    forensics = run_midleg_failure_forensics(
        arm_episodes["p1a_ref_cfm_on"],
        manifest,
        base_agent,
        encoder,
        device=dev,
    )

    report = {
        "benchmark": "coevo_v3_phase1a_zero_training_diagnostics",
        "inference_role": "dev_diagnostic_only_not_confirmation",
        "manifest_sha256": verified_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "runtime_env_fingerprint": runtime_fp,
        "total_wall_seconds": float(time.perf_counter() - t_all0),
        "arms": arm_summaries,
        "paired_vs_ref": comparisons,
        "midleg_failure_forensics": forensics,
    }
    rep_path = out_root / "phase1a_diagnostics_report.json"
    write_json(rep_path, report)
    rep_sha = sha256_file(rep_path)
    (out_root / "phase1a_diagnostics_report.sha256").write_text(f"{rep_sha}  {rep_path.name}\n", encoding="utf-8")
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CoEvo v3 Phase 1A 开发集零训练单因素诊断与中段残余碰撞取证")
    parser.add_argument("--freeze-manifest", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--expected-manifest-sha256", default="")
    parser.add_argument("--out-dir", default=DEFAULT_PHASE1A_OUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    mp = project_path(args.out_dir) / "phase1a_diagnostics_manifest.json"
    if args.freeze_manifest:
        mpath, msha = generate_and_freeze_phase1a_manifest(args.out_dir, smoke=args.smoke)
        print(f"[Phase1A] 冻结清单已生成：{mpath}", flush=True)
        print(f"[Phase1A] 独立 SHA256：{msha}", flush=True)
        return
    if args.run_all:
        if not args.expected_manifest_sha256:
            parser.error("--run-all 必须显式传入 --expected-manifest-sha256")
        rep = run_phase1a_diagnostics(
            mp,
            expected_manifest_sha256=args.expected_manifest_sha256,
            out_dir=args.out_dir,
            device=args.device,
            resume=args.resume,
        )
        print(f"\n[Phase1A DONE] wall={rep['total_wall_seconds']:.1f}s", flush=True)
        for aname, s in rep["arms"].items():
            tm = s["timing_overall"]
            print(
                f"  {aname:28s} | CF-SR={s['cf_sr']*100:5.2f}% ({s['cf_sr_count']:3d}/{s['n_episodes']}) "
                f"PAR={s['par_count']:2d} Dmg={s['damage_mean']:.4f} PL={s['succ_pl_mean']:.1f}m PT={s['succ_pt_mean']:.1f}s "
                f"EC={s['succ_ec_mean']/1e3:.1f}k Sm={s['succ_sm_mean']:.1f} | IT/ep={tm['plan_ep_mean_ms']:.1f}ms "
                f"(astar={s['static_astar_ep_mean_ms']:.1f}ms, fb={s['static_astar_fallbacks']})",
                flush=True,
            )
        fr = rep["midleg_failure_forensics"]
        print(
            f"  [Forensics] audited={fr['num_audited_non_cf_episodes']} matched={fr['num_replay_matched_episodes']} "
            f"diverged={fr['num_replay_diverged_episodes']} all_exact_gt5s={fr['all_verified_exact_first_impacts_gt_5s_after_decision']} "
            f"factors={fr['verified_suspected_factor_counts']}",
            flush=True,
        )
        return
    parser.error("请显式指定 --freeze-manifest 或 --run-all")


if __name__ == "__main__":
    main()
