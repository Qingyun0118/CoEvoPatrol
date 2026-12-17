"""CoEvo v3 Phase 1B：严格单变量 ECS 奖励控制实验（scheme_b vs legacy_plus_ecs，开发集 dynamic_v2）。

严格单变量变量控制与账本纪律（Antigravity + Codex 共识）：
  1. 共享同一初始底座与训练入口：
     - 两臂均从同一 Stage 1 预训练检查点（dynamic_pretrain_scheme_b_damage_full/open/seed_0/models/best.pt）出发；
     - 共享完全相同的根目录 trainer.py 主循环、pi1_finetune（actor_only 迁移）、算法超参（actor_lr=critic_lr=3e-4,
       batch_size=512, num_envs=8, train_freq=8, gradient_steps=4, learning_starts=25k, eval_freq=20k）、
       训练预算（1,000,000 环境步，smoke=240）、常规 8 点闭环训练种子（seed=0，经 validate_worker_seeds 校验零泄露）、
       同一冻结高层 CFM_step0（关闭在线校准、零 SysID）与同一 val_dynamic_8 无碰撞成功率选模规则；
     - 严禁叠加任何变化的 dream 奖励或额外课程，仅切换唯一的单变量：training.learning_reward
       （scheme_b: energy=0, smoothness=0 vs legacy_plus_ecs: energy=5e-5, smoothness=1.499683，均保留持续撞 -5 与损耗 30·ΔD）。
  2. 独立 dev 对照与互补性诊断：
     - 训练完成后，在开发集 dynamic_v2（7 套件 400 例，绝不触碰 holdout50k / step3b_probe / confirm400k）上
       评估 6 组受控臂：{ref_td3_latest, ctrl_scheme_b, ctrl_legacy_plus_ecs} × {RH-MPR OFF, RH-MPR ON (H=4/hold=1)}；
     - 保留既有 TD3_latest 作独立参照，并清晰分项留账已有检查点步数与 Phase 1B 新增真实模拟步；
     - 直接输出 scheme_b 与 legacy_plus_ecs 之间的分场景配对互补性诊断（CF-SR b10/b01、ΔDmg、共同成功 ΔPL/ΔPT/ΔEC/ΔSm），
       为 Phase 2 两档模式 (m0, m1) 的定义提供直接实证依据。
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from Decision.coevo.selector import clear_model_cache
from Env.env import ENV_PHYSICS_VERSION
from evaluator import evaluate_suite, summarize_records
from experiments.coevo_benchmark.eval_coevo import (
    ShieldedControlAgent,
    make_coevo_decision_config,
)
from experiments.coevo_benchmark.eval_harness import (
    ALL_TEST_SUITES,
    DEFAULT_PRETRAIN_CKPT,
    DEFAULT_SUITE_ROOT,
    resolve_suite_paths,
)
from experiments.coevo_benchmark.run_step2b_holdout import (
    _index_episodes_strict,
    clopper_pearson_ci,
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
from experiments.dynamic_benchmark.run_baselines import _base_td3_algorithm
from experiments.dynamic_benchmark.seed_registry import seed_list, validate_worker_seeds
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import load_checkpoint, project_path, resolve_device, write_json
from trainer import train as run_trainer

DEFAULT_PHASE1B_OUT_ROOT = "Results/coevo_experiments/fair_v2/coevo_v3_phase1b_ecs"

PHASE1B_CORE_DEPENDENCY_FILES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *STEP3A_CORE_DEPENDENCY_FILES,
            "Env/rewards.py",
            "Env/vec_env.py",
            "runtime.py",
            "trainer.py",
            "experiments/configuration.py",
            "experiments/dynamic_benchmark/run_baselines.py",
            "experiments/dynamic_benchmark/seed_registry.py",
            "experiments/dynamic_benchmark/tasks.py",
            "experiments/coevo_benchmark/run_phase1_ecs_control.py",
        )
    )
)

REWARD_PROFILES_PHASE1B: dict[str, dict[str, Any]] = {
    "ctrl_scheme_b": {
        "profile": "legacy",
        "energy_coefficient": 0.0,
        "smoothness_coefficient": 0.0,
        "sustained_collision_penalty": -5.0,
        "damage_coefficient": 30.0,
    },
    "ctrl_legacy_plus_ecs": {
        "profile": "legacy_plus_ecs",
        "energy_coefficient": 0.00005,
        "smoothness_coefficient": 1.499683,
        "sustained_collision_penalty": -5.0,
        "damage_coefficient": 30.0,
    },
}

PHASE1B_TRAINING_SPEC: dict[str, Any] = {
    "transfer_mode": "actor_only",
    "experiment_name": "pi1_finetune",
    "seed": 0,
    "single_seed_dev_diagnostic_only": True,
    "num_envs": 8,
    "total_timesteps": 1_000_000,
    "learning_starts": 25_000,
    "eval_freq": 20_000,
    "batch_size": 512,
    "train_freq": 8,
    "gradient_steps": 4,
    "expected_critic_updates_full": 487_500,
    "actor_lr": 3e-4,
    "critic_lr": 3e-4,
    "exploration_noise": 0.1,
    "warmup_action_source": "policy",
    "selection_profile": "collision_free_success",
    "validation_suite": "val_dynamic_8",
    "planner_during_training": "coevo_cfm_step0_closed_loop_cpu",
    "dream_reward_enabled": False,
    "rh_mpr_during_training": False,
    "rh_mpr_during_validation_selection": False,
    "rh_mpr_during_dev_eval": ["off", "on"],
}

PHASE1B_PROTOCOL: dict[str, Any] = {
    "inference_role": "dev_diagnostic_only_not_confirmation",
    "scope_statement": (
        "Phase 1B 为单种子（seed=0）开发集单变量 ECS 奖励控制实验（仅在 dynamic_v2 400 例上评估，严禁触碰 "
        "holdout50k / step3b_probe / confirm400k）。两臂共享同一 Stage 1 预训练检查点、同一 actor_only 迁移模式、"
        "同一冻结 CFM_step0 规划器、同一常规 8 点训练种子与步数预算，仅切换 scheme_b 与 legacy_plus_ecs，零 dream 奖励。"
    ),
    "rh_mpr_scope": (
        "训练与周期选模口径为裸 TD3 执行（rh_mpr_during_training=False, rh_mpr_during_validation_selection=False），"
        "RH-MPR（H=4/hold=1）仅在独立开发集评估期按 OFF / ON 双口径挂接（eval=OFF/ON）。"
        "本实验检验“裸执行微调下 ECS 奖励的影响，以及部署期挂接 RH-MPR 的互补性”，不归因为训练期内嵌动作修正的闭环协同训练。"
    ),
    "budget_accounting": (
        "已有参照 ref_td3_latest 的 Phase 1B 新增训练步数与更新数均为 0（保留历史检查点元数据）；"
        "ctrl_scheme_b 与 ctrl_legacy_plus_ecs 在正式 1,000,000 步预算下自 25,008 步起每 8 步触发 4 次 Critic 更新，"
        "理论共计 487,500 次 Critic 更新/臂；报告直接从 training_summary.json、latest.pt 与 best.pt 读取实际新增步数、"
        "实际 update_count 及 best.pt 被选中的步数分项留账（单种子开发诊断边界）。"
    ),
    "complementarity_criterion": (
        "在 dynamic_v2 400 例上并列检验 ctrl_legacy_plus_ecs 与 ctrl_scheme_b（含与不含 RH-MPR 两口径）的"
        "分场景配对 CF-SR 胜负格 (b10, b01)、ΔDmg 与共同成功 ΔPL/ΔPT/ΔEC/ΔSm，据此判断两档模式在 Phase 2 的设计依据。"
    ),
}


def build_phase1b_train_config(
    arm_key: str,
    *,
    cfm_ckpt: str | Path,
    val_suite_path: Path,
    output_root: Path,
    device: str,
    seed: int = 0,
    num_envs: int = 8,
    total_timesteps: int = 1_000_000,
    smoke: bool = False,
) -> dict[str, Any]:
    """构造严格单变量对齐的 Phase 1B Stage 3 微调配置（直接驱动根目录 trainer.py）。"""
    if arm_key not in REWARD_PROFILES_PHASE1B:
        raise ValueError(f"未知 Phase 1B 训练臂：{arm_key}")
    n_envs = 1 if smoke else int(num_envs)
    validate_worker_seeds(int(seed), n_envs)

    val_suite_file = val_suite_path.resolve()
    val_suite_data = json.loads(val_suite_file.read_text(encoding="utf-8"))
    val_seeds = [int(s) for s in val_suite_data["seeds"]]
    if not smoke:
        expected_val = seed_list("val_dynamic_8", 30)
        if val_seeds != expected_val:
            raise ValueError(f"正式 Phase 1B 验证套件种子与 val_dynamic_8(30) 不一致：{val_suite_file}")

    val_max_steps = int(val_suite_data.get("env", {}).get("max_steps", 2000))
    task_cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=val_max_steps if smoke else 2000)
    steps = min(40, int(total_timesteps)) if smoke else int(total_timesteps)
    lstarts = 10 if smoke else int(PHASE1B_TRAINING_SPEC["learning_starts"])
    efreq = 20 if smoke else int(PHASE1B_TRAINING_SPEC["eval_freq"])
    scalar_interval = 20 if smoke else 100
    test_seeds = seed_list("random_dynamic_8", 6 if smoke else 100)

    env_cfg = copy.deepcopy(task_cfg["env"])
    train_env_cfg = copy.deepcopy(env_cfg)
    if smoke:
        train_env_cfg["max_steps"] = min(15, val_max_steps)

    # Worker 进程与验证期统一使用 CPU 跑冻结 CFM_step0（单次前向 <1ms），避免 8 进程 CUDA 上下文竞争并保持完全一致
    train_dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        cfm_ckpt,
        device="cpu",
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
        seed=int(seed),
    )

    algo_cfg = _base_td3_algorithm()
    if n_envs > 1:
        algo_cfg["batch_size"] = int(PHASE1B_TRAINING_SPEC["batch_size"])
        train_freq = n_envs
        gradient_steps = max(1, n_envs // 2)
    else:
        if smoke:
            algo_cfg["batch_size"] = 16
        train_freq = 1
        gradient_steps = 1

    final_task = {
        "task": "closed",
        "env": copy.deepcopy(env_cfg),
        "evaluation": {
            "validation_seeds": val_seeds,
            "test_seeds": test_seeds,
            "suite_root": str(val_suite_file.parent),
        },
    }
    return {
        "seeds": [int(seed)],
        "device": str(device),
        "smoke": bool(smoke),
        "algorithm": algo_cfg,
        "env": copy.deepcopy(env_cfg),
        "final_task": final_task,
        "training_stages": [{"name": "finetune", "task": "closed", "env": train_env_cfg}],
        "training": {
            "total_timesteps": int(steps),
            "learning_starts": int(lstarts),
            "train_freq": int(train_freq),
            "gradient_steps": int(gradient_steps),
            "num_envs": int(n_envs),
            "torch_num_threads": 1,
            "warmup_action_source": "policy",
            "learning_reward": copy.deepcopy(REWARD_PROFILES_PHASE1B[arm_key]),
        },
        "observation": {"profile": "local_goal"},
        "experiment": {
            "name": "pi1_finetune",
            "transfer_mode": "actor_only",
            "phase1b_arm": arm_key,
        },
        "decision": train_dec_cfg,
        "evaluation": {
            "frequency": int(efreq),
            "include_sketch": False,
            "selection_profile": "collision_free_success",
            "validation_seeds": val_seeds,
            "test_seeds": test_seeds,
            "suite_root": str(val_suite_file.parent),
            "validation_suite_path": str(val_suite_file),
            "skip_final_test": True,
        },
        "logging": {
            "scalar_interval": int(scalar_interval),
            "flush_secs": 30,
            "max_queue": 100,
        },
        "output": {
            "root": str(output_root.resolve()),
        },
    }


def generate_and_freeze_phase1b_manifest(
    out_dir: str | Path = DEFAULT_PHASE1B_OUT_ROOT,
    *,
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    pretrain_ckpt: str | Path = DEFAULT_PRETRAIN_CKPT,
    td3_latest_ckpt: str | Path = DEFAULT_TD3_LATEST_CKPT,
    cfm_step0_ckpt: str | Path = DEFAULT_CFM_STEP0_CKPT,
    total_timesteps: int = 1_000_000,
    num_envs: int = 8,
    smoke: bool = False,
) -> tuple[Path, str]:
    """冻结 Phase 1B 单变量 ECS 训练与评估清单及独立 SHA256。"""
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    suite_paths = resolve_suite_paths(suite_root)

    val_p = project_path(suite_root) / "full" / "core" / "val_dynamic_8.json"
    if not val_p.exists():
        val_p = suite_paths["val_dynamic_8"]

    suites_meta: dict[str, Any] = {}
    total_eval_eps = 0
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
            total_eval_eps += n_cases
        else:
            data = json.loads(sp.read_text(encoding="utf-8"))
            cases = data["cases"][:2] if smoke else data["cases"]
            suites_meta[sname] = {"path": str(sp.resolve()), "num_cases": len(cases), "sha256": sha256_file(sp)}
            total_eval_eps += len(cases)

    spec = copy.deepcopy(PHASE1B_TRAINING_SPEC)
    spec["total_timesteps"] = 40 if smoke else int(total_timesteps)
    spec["num_envs"] = 1 if smoke else int(num_envs)

    ckpt_map = {
        "pretrain_base": project_path(pretrain_ckpt).resolve(),
        "ref_td3_latest": project_path(td3_latest_ckpt).resolve(),
        "cfm_step0": project_path(cfm_step0_ckpt).resolve(),
    }
    ckpts_meta = {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in ckpt_map.items()}

    manifest = {
        "version": 1,
        "benchmark": "coevo_v3_phase1b_ecs_single_variable",
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "suite_root": str(project_path(suite_root).resolve()),
        "val_dynamic_8": {"path": str(val_p.resolve()), "sha256": sha256_file(val_p)},
        "total_eval_episodes_per_arm": int(total_eval_eps),
        "suites": suites_meta,
        "checkpoints": ckpts_meta,
        "code_sha256": {rel: sha256_file(project_path(rel)) for rel in PHASE1B_CORE_DEPENDENCY_FILES},
        "training_spec": spec,
        "reward_profiles": copy.deepcopy(REWARD_PROFILES_PHASE1B),
        "refine_config": copy.deepcopy(LEAN_SHIELD_CONFIG),
        "preregistered_protocol": copy.deepcopy(PHASE1B_PROTOCOL),
    }
    mp = out_root / "phase1b_ecs_manifest.json"
    write_json(mp, manifest)
    msha = sha256_file(mp)
    (out_root / "phase1b_ecs_manifest.sha256").write_text(f"{msha}  {mp.name}\n", encoding="utf-8")
    return mp, msha


def verify_phase1b_manifest(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    """严格核验 Phase 1B 清单 SHA256、场景文件、预训练与高层检查点、代码依赖与单变量奖励表。"""
    mp = project_path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"Phase 1B 清单不存在：{mp}")
    exp = str(expected_manifest_sha256 or "").strip().lower()
    if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
        raise RuntimeError(f"必须提供合法 64 位 expected_manifest_sha256：{expected_manifest_sha256!r}")
    actual = sha256_file(mp)
    if actual != exp:
        raise RuntimeError(f"Phase 1B 清单 SHA256 失配：{actual} != {exp}")

    mf = json.loads(mp.read_text(encoding="utf-8"))
    if mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"物理版本失配：{mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if mf.get("reward_profiles") != REWARD_PROFILES_PHASE1B:
        raise RuntimeError("清单 reward_profiles 与代码锁定 REWARD_PROFILES_PHASE1B 不一致")
    if mf.get("refine_config") != LEAN_SHIELD_CONFIG:
        raise RuntimeError("清单 refine_config 与代码锁定 LEAN_SHIELD_CONFIG 不一致")
    if mf.get("preregistered_protocol") != PHASE1B_PROTOCOL:
        raise RuntimeError("清单 preregistered_protocol 与代码锁定 PHASE1B_PROTOCOL 不一致")
    tspec = mf.get("training_spec", {})
    for k, v in PHASE1B_TRAINING_SPEC.items():
        if mf.get("smoke") and k in ("total_timesteps", "num_envs"):
            continue
        if tspec.get(k) != v:
            raise RuntimeError(f"清单 training_spec[{k!r}]={tspec.get(k)!r} 与代码锁定值 {v!r} 不一致")
    if sha256_file(mf["val_dynamic_8"]["path"]) != mf["val_dynamic_8"]["sha256"]:
        raise RuntimeError("val_dynamic_8 SHA256 失配")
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
    missing = [f for f in PHASE1B_CORE_DEPENDENCY_FILES if f not in cmap]
    if missing:
        raise RuntimeError(f"清单缺少核心代码依赖：{missing}")
    for rel, h in cmap.items():
        if sha256_file(project_path(rel)) != h:
            raise RuntimeError(f"代码文件 SHA256 失配：{rel}")
    return mf, actual


def _eval_controller_dev_suite(
    eval_arm_name: str,
    ckpt_path: Path,
    manifest: dict[str, Any],
    *,
    enable_refine: bool,
    arm_dir: Path,
    manifest_sha: str,
    device: str,
    runtime_env_fp: dict[str, Any],
    resume: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    suite_names = list(ALL_TEST_SUITES)
    smoke = bool(manifest.get("smoke", False))
    ckpt_sha = sha256_file(ckpt_path)
    meta_path = arm_dir / "arm_meta.json"
    if resume and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("manifest_sha256") == manifest_sha
            and meta.get("ckpt_sha256") == ckpt_sha
            and meta.get("runtime_env_fingerprint") == runtime_env_fp
        ):
            ep_hashes = meta.get("episode_file_sha256", {})
            loaded: dict[str, list[dict[str, Any]]] = {}
            ok = True
            for sname in suite_names:
                ep_p = arm_dir / sname / "episodes.json"
                if not ep_p.exists() or ep_hashes.get(sname) != sha256_file(ep_p):
                    ok = False
                    break
                eps = json.loads(ep_p.read_text(encoding="utf-8"))
                if len(eps) != int(manifest["suites"][sname]["num_cases"]):
                    ok = False
                    break
                loaded[sname] = eps
            if ok:
                _index_episodes_strict(loaded, suite_names)
                print(f"[Phase1B] Resume verified eval arm: {eval_arm_name}", flush=True)
                return loaded

    base_agent, encoder, _ = load_checkpoint(ckpt_path, device)
    clear_model_cache()
    if enable_refine:
        rcfg = manifest["refine_config"]
        agent: Any = ShieldedControlAgent(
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
    else:
        agent = base_agent

    dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        manifest["checkpoints"]["cfm_step0"]["path"],
        device=device,
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
    )
    arm_dir.mkdir(parents=True, exist_ok=True)
    arm_eps: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    print(f"\n[Phase1B] Evaluating {eval_arm_name} (refine={enable_refine}) ...", flush=True)

    for sname in suite_names:
        s_out = arm_dir / sname
        s_out.mkdir(parents=True, exist_ok=True)
        if sname == "continual_dynamic":
            all_recs: list[dict[str, Any]] = []
            for t_idx, tmeta in enumerate(manifest["suites"][sname]["tracks"]):
                sobj = json.loads(Path(tmeta["path"]).read_text(encoding="utf-8"))
                if smoke:
                    sobj = copy.deepcopy(sobj)
                    sobj["cases"] = sobj["cases"][:2]
                _, recs = evaluate_suite(
                    agent,
                    encoder,
                    sobj,
                    decision_config=copy.deepcopy(dec_cfg),
                    output_dir=s_out / f"track_{t_idx:02d}",
                    save_trajectories=False,
                    keep_online_state=False,
                )
                for rec, case in zip(recs, sobj["cases"]):
                    rec["category"] = case.get("category")
                    rec["stage_tag"] = case.get("stage_tag")
                    rec["track_id"] = f"track_{t_idx:02d}"
                all_recs.extend(recs)
            write_json(s_out / "episodes.json", all_recs)
            write_json(s_out / "summary.json", summarize_records(all_recs))
            arm_eps[sname] = all_recs
        else:
            sobj = json.loads(Path(manifest["suites"][sname]["path"]).read_text(encoding="utf-8"))
            if smoke:
                sobj = copy.deepcopy(sobj)
                sobj["cases"] = sobj["cases"][:2]
            s_sum, recs = evaluate_suite(
                agent,
                encoder,
                sobj,
                decision_config=copy.deepcopy(dec_cfg),
                output_dir=s_out,
                save_trajectories=False,
                keep_online_state=False,
            )
            write_json(s_out / "episodes.json", recs)
            write_json(s_out / "summary.json", s_sum)
            arm_eps[sname] = recs

    _index_episodes_strict(arm_eps, suite_names)
    ep_shas = {sname: sha256_file(arm_dir / sname / "episodes.json") for sname in suite_names}
    write_json(
        meta_path,
        {
            "manifest_sha256": manifest_sha,
            "eval_arm_name": eval_arm_name,
            "ckpt_path": str(ckpt_path.resolve()),
            "ckpt_sha256": ckpt_sha,
            "runtime_env_fingerprint": runtime_env_fp,
            "episode_file_sha256": ep_shas,
            "wall_seconds": float(time.perf_counter() - t0),
        },
    )
    return arm_eps


def _summarize_eval_arm(eps_by_suite: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    suite_names = list(ALL_TEST_SUITES)
    all_eps = [e for s in suite_names for e in eps_by_suite[s]]
    n = len(all_eps)
    cf = sum(1 for e in all_eps if e.get("success") and not e.get("collision"))
    sr = sum(1 for e in all_eps if e.get("success"))
    cr = sum(1 for e in all_eps if e.get("collision"))
    par = sum(1 for e in all_eps if bool(e.get("paralyzed")) or e.get("termination_reason") == "paralyzed")
    to = sum(1 for e in all_eps if e.get("termination_reason") == "time_limit")
    succ = [e for e in all_eps if e.get("success")]
    lo_cp, hi_cp = clopper_pearson_ci(cf, n, alpha=0.05)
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
        "timing_overall": summarize_three_axis_timing(eps_by_suite, suite_names)["overall"],
        "per_suite": per_suite,
    }


def _inspect_trained_run_accounting(run_dir_p: Path, best_ckpt_path: Path) -> dict[str, Any]:
    """从 training_summary.json、latest.pt 与 best.pt 读取真实训练步数、真实 Critic 更新数及 best.pt 选中步数。"""
    summary_p = run_dir_p / "training_summary.json"
    latest_p = run_dir_p / "models" / "latest.pt"
    tsum = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}
    latest_obj = torch.load(latest_p, map_location="cpu", weights_only=False) if latest_p.exists() else {}
    best_obj = torch.load(best_ckpt_path, map_location="cpu", weights_only=False) if best_ckpt_path.exists() else {}

    latest_meta = latest_obj.get("metadata") or {}
    best_meta = best_obj.get("metadata") or {}
    actual_new_steps = int(tsum.get("new_training_steps", latest_meta.get("global_step", 0)))
    source_steps = int(tsum.get("source_training_steps", latest_meta.get("source_training_steps", 0)))
    cumulative_steps = int(tsum.get("cumulative_training_steps", source_steps + actual_new_steps))
    actual_critic_updates = int(latest_obj.get("update_count", 0))
    best_selected_step = int(best_meta.get("global_step", 0))
    best_critic_updates = int(best_obj.get("update_count", 0))
    return {
        "actual_new_env_steps": actual_new_steps,
        "source_training_steps": source_steps,
        "cumulative_training_steps": cumulative_steps,
        "actual_critic_updates": actual_critic_updates,
        "best_selected_step": best_selected_step,
        "best_critic_updates": best_critic_updates,
        "latest_ckpt_sha256": sha256_file(latest_p) if latest_p.exists() else None,
        "training_completed": bool(tsum.get("training_completed", False)),
    }


def run_phase1b_ecs_control(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    out_dir: str | Path = DEFAULT_PHASE1B_OUT_ROOT,
    device: str = "cuda",
    resume: bool = False,
) -> dict[str, Any]:
    """核验清单后训练单变量对照（ctrl_scheme_b vs ctrl_legacy_plus_ecs），并在 dev dynamic_v2 完成 6 臂配对与互补性诊断。"""
    manifest, verified_sha = verify_phase1b_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    dev = str(resolve_device(device))
    runtime_fp = collect_runtime_env_fingerprint(dev)
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    smoke = bool(manifest.get("smoke", False))
    spec = manifest["training_spec"]
    pretrain_path = Path(manifest["checkpoints"]["pretrain_base"]["path"])
    cfm_path = Path(manifest["checkpoints"]["cfm_step0"]["path"])
    val_p = Path(manifest["val_dynamic_8"]["path"])
    t_all0 = time.perf_counter()

    trained_ckpts: dict[str, Path] = {}
    training_ledger: dict[str, Any] = {
        "ref_td3_latest": {
            "checkpoint": manifest["checkpoints"]["ref_td3_latest"]["path"],
            "checkpoint_sha256": manifest["checkpoints"]["ref_td3_latest"]["sha256"],
            "phase1b_new_env_steps": 0,
            "note": "既有 CoEvo round_1 检查点作独立参照（不计入 Phase 1B 新增训练步）",
        }
    }

    for arm_key in ("ctrl_scheme_b", "ctrl_legacy_plus_ecs"):
        train_out = out_root / "train" / arm_key
        run_id = f"{arm_key}_seed0"
        best_ckpt = train_out / "TD3" / "pi1_finetune" / run_id / "closed" / "seed_0" / "models" / "best.pt"
        train_meta_p = train_out / "phase1b_train_meta.json"
        if resume and best_ckpt.exists() and train_meta_p.exists():
            tmeta = json.loads(train_meta_p.read_text(encoding="utf-8"))
            if tmeta.get("manifest_sha256") == verified_sha and tmeta.get("best_ckpt_sha256") == sha256_file(best_ckpt):
                print(f"[Phase1B] Resume verified trained controller: {arm_key}", flush=True)
                trained_ckpts[arm_key] = best_ckpt
                training_ledger[arm_key] = tmeta
                continue

        cfg = build_phase1b_train_config(
            arm_key,
            cfm_ckpt=cfm_path,
            val_suite_path=val_p,
            output_root=train_out,
            device=dev,
            seed=int(spec["seed"]),
            num_envs=int(spec["num_envs"]),
            total_timesteps=int(spec["total_timesteps"]),
            smoke=smoke,
        )
        t_tr0 = time.perf_counter()
        print(f"\n[Phase1B] Training {arm_key} (steps={cfg['training']['total_timesteps']}, num_envs={cfg['training']['num_envs']}) ...", flush=True)
        run_dir = run_trainer(
            cfg,
            "closed",
            int(spec["seed"]),
            run_id=run_id,
            device=dev,
            pretrained=str(pretrain_path),
        )
        run_dir_p = Path(run_dir)
        actual_best = run_dir_p / "models" / "best.pt"
        if not actual_best.exists():
            actual_best = run_dir_p / "models" / "latest.pt"
        acct = _inspect_trained_run_accounting(run_dir_p, actual_best)
        tmeta = {
            "manifest_sha256": verified_sha,
            "arm_key": arm_key,
            "checkpoint": str(actual_best.resolve()),
            "best_ckpt_sha256": sha256_file(actual_best),
            "requested_env_steps": int(cfg["training"]["total_timesteps"]),
            "phase1b_new_env_steps": int(acct["actual_new_env_steps"]),
            "source_training_steps": int(acct["source_training_steps"]),
            "cumulative_training_steps": int(acct["cumulative_training_steps"]),
            "actual_critic_updates": int(acct["actual_critic_updates"]),
            "best_selected_step": int(acct["best_selected_step"]),
            "best_critic_updates": int(acct["best_critic_updates"]),
            "latest_ckpt_sha256": acct["latest_ckpt_sha256"],
            "training_completed": bool(acct["training_completed"]),
            "rh_mpr_during_training": False,
            "rh_mpr_during_validation_selection": False,
            "reward_profile": copy.deepcopy(REWARD_PROFILES_PHASE1B[arm_key]),
            "wall_seconds": float(time.perf_counter() - t_tr0),
        }
        write_json(train_meta_p, tmeta)
        trained_ckpts[arm_key] = actual_best
        training_ledger[arm_key] = tmeta

    # 6 组 dev dynamic_v2 受控评估：{ref_td3_latest, ctrl_scheme_b, ctrl_legacy_plus_ecs} × {OFF, ON}
    ckpt_by_ctrl = {
        "ref_td3_latest": Path(manifest["checkpoints"]["ref_td3_latest"]["path"]),
        "ctrl_scheme_b": trained_ckpts["ctrl_scheme_b"],
        "ctrl_legacy_plus_ecs": trained_ckpts["ctrl_legacy_plus_ecs"],
    }
    eval_episodes: dict[str, dict[str, list[dict[str, Any]]]] = {}
    eval_summaries: dict[str, Any] = {}
    for ctrl_name, ckpt_p in ckpt_by_ctrl.items():
        for suffix, enable_ref in (("off", False), ("on", True)):
            ename = f"{ctrl_name}_{suffix}"
            eps_map = _eval_controller_dev_suite(
                ename,
                ckpt_p,
                manifest,
                enable_refine=enable_ref,
                arm_dir=out_root / "eval_dev" / ename,
                manifest_sha=verified_sha,
                device=dev,
                runtime_env_fp=runtime_fp,
                resume=resume,
            )
            eval_episodes[ename] = eps_map
            eval_summaries[ename] = _summarize_eval_arm(eps_map)

    suite_names = list(ALL_TEST_SUITES)
    core_suites = [s for s in suite_names if s != "continual_dynamic"]
    paired: dict[str, Any] = {}
    pair_specs = (
        ("ecs_on_vs_schemeb_on_all400", "ctrl_legacy_plus_ecs_on", "ctrl_scheme_b_on", suite_names),
        ("ecs_on_vs_schemeb_on_core320", "ctrl_legacy_plus_ecs_on", "ctrl_scheme_b_on", core_suites),
        ("ecs_off_vs_schemeb_off_all400", "ctrl_legacy_plus_ecs_off", "ctrl_scheme_b_off", suite_names),
        ("ecs_on_vs_ref_on_all400", "ctrl_legacy_plus_ecs_on", "ref_td3_latest_on", suite_names),
        ("schemeb_on_vs_ref_on_all400", "ctrl_scheme_b_on", "ref_td3_latest_on", suite_names),
        ("ecs_on_vs_ecs_off_all400", "ctrl_legacy_plus_ecs_on", "ctrl_legacy_plus_ecs_off", suite_names),
        ("schemeb_on_vs_schemeb_off_all400", "ctrl_scheme_b_on", "ctrl_scheme_b_off", suite_names),
    )
    for idx, (pname, arm_a, arm_b, s_list) in enumerate(pair_specs):
        paired[pname] = _summarize_arm_pair_step3a(
            pname,
            "phase1b_ecs_single_variable",
            eval_episodes[arm_a],
            eval_episodes[arm_b],
            s_list,
            min_meaningful_gain=0.03,
            boot_seed=20260801 + idx * 15,
        )

    report = {
        "benchmark": "coevo_v3_phase1b_ecs_single_variable",
        "inference_role": "dev_diagnostic_only_not_confirmation",
        "single_seed_dev_diagnostic_only": True,
        "rh_mpr_scope": {
            "train": "OFF",
            "validation_selection": "OFF",
            "dev_eval": ["OFF", "ON"],
            "note": PHASE1B_PROTOCOL["rh_mpr_scope"],
        },
        "manifest_sha256": verified_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "runtime_env_fingerprint": runtime_fp,
        "total_wall_seconds": float(time.perf_counter() - t_all0),
        "training_budget_ledger": training_ledger,
        "eval_arms": eval_summaries,
        "paired_comparisons": paired,
    }
    rep_path = out_root / "phase1b_ecs_report.json"
    write_json(rep_path, report)
    rep_sha = sha256_file(rep_path)
    (out_root / "phase1b_ecs_report.sha256").write_text(f"{rep_sha}  {rep_path.name}\n", encoding="utf-8")
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CoEvo v3 Phase 1B 单变量 ECS 奖励控制实验（scheme_b vs legacy_plus_ecs）")
    parser.add_argument("--freeze-manifest", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--expected-manifest-sha256", default="")
    parser.add_argument("--out-dir", default=DEFAULT_PHASE1B_OUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    mp = project_path(args.out_dir) / "phase1b_ecs_manifest.json"
    if args.freeze_manifest:
        mpath, msha = generate_and_freeze_phase1b_manifest(
            args.out_dir,
            total_timesteps=args.total_timesteps,
            num_envs=args.num_envs,
            smoke=args.smoke,
        )
        print(f"[Phase1B] 冻结清单已生成：{mpath}", flush=True)
        print(f"[Phase1B] 独立 SHA256：{msha}", flush=True)
        return
    if args.run_all:
        if not args.expected_manifest_sha256:
            parser.error("--run-all 必须显式传入 --expected-manifest-sha256")
        rep = run_phase1b_ecs_control(
            mp,
            expected_manifest_sha256=args.expected_manifest_sha256,
            out_dir=args.out_dir,
            device=args.device,
            resume=args.resume,
        )
        print(f"\n[Phase1B DONE] wall={rep['total_wall_seconds']:.1f}s", flush=True)
        for ename, s in rep["eval_arms"].items():
            pl_s = f"{s['succ_pl_mean']:.1f}m" if s["succ_pl_mean"] is not None else "N/A"
            pt_s = f"{s['succ_pt_mean']:.1f}s" if s["succ_pt_mean"] is not None else "N/A"
            ec_s = f"{s['succ_ec_mean']/1e3:.1f}k" if s["succ_ec_mean"] is not None else "N/A"
            sm_s = f"{s['succ_sm_mean']:.1f}" if s["succ_sm_mean"] is not None else "N/A"
            print(
                f"  {ename:26s} | CF-SR={s['cf_sr']*100:5.2f}% ({s['cf_sr_count']:3d}/{s['n_episodes']}) "
                f"PAR={s['par_count']:2d} Dmg={s['damage_mean']:.4f} PL={pl_s} PT={pt_s} EC={ec_s} Sm={sm_s}",
                flush=True,
            )
        return
    parser.error("请显式指定 --freeze-manifest 或 --run-all")


if __name__ == "__main__":
    main()
