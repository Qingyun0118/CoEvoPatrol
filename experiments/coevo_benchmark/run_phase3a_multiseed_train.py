"""CoEvo v3 Phase 3A：多训练种子（seed=0,1,2）控制器微调与 Decision → Control 归因训练。

设计边界与公平约束（Antigravity + Codex 共识）：
  1. 严格统一 Stage 1 上游：`pretrain_base`（`pi1_direct/dynamic_pretrain_scheme_b_damage_full/open/seed_0/models/best.pt`，
     SHA256 `9abf9dae7de7dd3e4159f287cb72889c62a756ba04f115fe41638e302b775ad3`），全部 `transfer_mode="actor_only"`，
     刻画同一 Stage 1 actor 上的多微调种子稳健性；
  2. 严格统一训练与选模预算（与 Phase 1B 100% 对齐）：
     - `total_timesteps=1_000_000`、`learning_starts=25_000`、`num_envs=8`、`batch_size=512`、`train_freq=8`、`gradient_steps=4`
       （精确 `487,500` 次 Critic 更新），`RH-MPR` 在训练期与验证选模期均为 `OFF`；
     - 全部三组控制器（`coevo_ecs`、`ctrl_scheme_b`、`nn_ecs`）的周期验证与 `best.pt` 选模**统一使用完全相同的冻结
       `CFM_step0 (CPU)` + `val_dynamic_8 (30)` + `selection_profile="collision_free_success"` + 同频率/并列规则**，
       通过 `trainer.py` 的 `validation_decision` 显式分离训练路由与选模路由，杜绝混杂；
  3. 三组控制器 × 3 成对训练种子（`seed = 0, 1, 2`）：
     - `coevo_ecs`：`legacy_plus_ecs` + `coevo_cfm` 闭环训练（`seed=0` 严格核验并复用已审计 Phase 1B `388d9e0b...`，新训 `seed=1, 2`）；
     - `ctrl_scheme_b`：`scheme_b` + `coevo_cfm` 闭环训练（`seed=0` 严格核验并复用已审计 Phase 1B `ad122c53...`，新训 `seed=1, 2`）；
     - `nn_ecs`：`legacy_plus_ecs` + 原生 `nearest_on_reach`（训练 worker `decision=None`，周期验证 `validation_decision=CFM_step0`，
       新训 `seed=0, 1, 2`），专门用于严格隔离 Decision → Control 训练分布归因；
  4. 本阶段零触碰任何未见确证集（`confirm_v3_600k` 留待 Phase 3B 单独冻结盲测）；同时保存全部 `best.pt` 与 `latest.pt (1M)` 哈希供敏感性分析。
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

from Decision.coevo.selector import CoEvoDreamSelector, clear_model_cache
from Env.env import ENV_PHYSICS_VERSION, USVEnv
from Env.rewards import resolve_learning_reward
from Env.vec_env import compute_worker_seed
from experiments.coevo_benchmark.eval_coevo import make_coevo_decision_config
from experiments.coevo_benchmark.eval_harness import DEFAULT_SUITE_ROOT, resolve_suite_paths
from experiments.coevo_benchmark.run_phase1_ecs_control import (
    DEFAULT_PHASE1B_OUT_ROOT,
    DEFAULT_PRETRAIN_CKPT,
    PHASE1B_CORE_DEPENDENCY_FILES,
    PHASE1B_TRAINING_SPEC,
    REWARD_PROFILES_PHASE1B,
    _inspect_trained_run_accounting,
)
from experiments.coevo_benchmark.run_step2b_holdout import sha256_file
from experiments.coevo_benchmark.run_step3a_orthogonal import (
    DEFAULT_CFM_STEP0_CKPT,
    collect_runtime_env_fingerprint,
)
from experiments.dynamic_benchmark.run_baselines import _base_td3_algorithm
from experiments.dynamic_benchmark.seed_registry import seed_list, validate_worker_seeds
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import load_checkpoint, project_path, resolve_device, seed_everything, write_json
from evaluator import evaluate_suite
from trainer import train as run_trainer

DEFAULT_PHASE3A_OUT_ROOT = "Results/coevo_experiments/fair_v2/coevo_v3_phase3a_multiseed"
PHASE3A_SEEDS: tuple[int, ...] = (0, 1, 2)

EXPECTED_PRETRAIN_BASE_SHA256 = "9abf9dae7de7dd3e4159f287cb72889c62a756ba04f115fe41638e302b775ad3"
EXPECTED_PHASE1B_MANIFEST_SHA256 = "67c0dde300802e715ec24706a4b444d2327861c0bf8c52b8c719445807b034bb"
EXPECTED_PHASE1B_VAL0_EPISODES_SHA256 = "776cc8b615dc89f3197d9b0b24d5aa1bef88b5fe7f19b78c1cf46a560fa3b70c"

PHASE3A_ARM_SPECS: dict[str, dict[str, Any]] = {
    "coevo_ecs": {
        "reward_key": "ctrl_legacy_plus_ecs",
        "train_planner": "coevo_cfm_step0_closed_loop_cpu",
        "validation_planner": "coevo_cfm_step0_closed_loop_cpu",
        "reuse_phase1b_seed0_arm": "ctrl_legacy_plus_ecs",
        "note": "主方法控制器：legacy_plus_ecs 奖励 + 冻结 CFM_step0 闭环路由训练 + 冻结 CFM_step0 验证选模",
    },
    "ctrl_scheme_b": {
        "reward_key": "ctrl_scheme_b",
        "train_planner": "coevo_cfm_step0_closed_loop_cpu",
        "validation_planner": "coevo_cfm_step0_closed_loop_cpu",
        "reuse_phase1b_seed0_arm": "ctrl_scheme_b",
        "note": "ECS 消融控制器：scheme_b 奖励 + 冻结 CFM_step0 闭环路由训练 + 冻结 CFM_step0 验证选模",
    },
    "nn_ecs": {
        "reward_key": "ctrl_legacy_plus_ecs",
        "train_planner": "env_native_nearest_on_reach_none",
        "validation_planner": "coevo_cfm_step0_closed_loop_cpu",
        "reuse_phase1b_seed0_arm": None,
        "note": "Decision->Control 归因控制器：同 legacy_plus_ecs 奖励，仅训练 worker 改为原生最近邻（target_selector=None），周期验证仍用同一冻结 CFM_step0",
    },
}

PHASE3A_CORE_DEPENDENCY_FILES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *PHASE1B_CORE_DEPENDENCY_FILES,
            "Decision/coevo/closedloop_adapter.py",
            "experiments/coevo_benchmark/run_phase3a_multiseed_train.py",
        )
    )
)

PHASE3A_PROTOCOL: dict[str, Any] = {
    "inference_role": "multiseed_controller_training_only_zero_unseen_confirmation_touch",
    "upstream_characterization": "同一 Stage 1 pretrain_base actor 上的多微调种子（seed=0, 1, 2）",
    "seeds": list(PHASE3A_SEEDS),
    "arms": copy.deepcopy(PHASE3A_ARM_SPECS),
    "training_invariants": {
        "transfer_mode": "actor_only",
        "total_timesteps": 1_000_000,
        "learning_starts": 25_000,
        "eval_freq": 20_000,
        "num_envs": 8,
        "batch_size": 512,
        "train_freq": 8,
        "gradient_steps": 4,
        "expected_critic_updates_full": 487_500,
        "selection_profile": "collision_free_success",
        "validation_suite": "val_dynamic_8",
        "rh_mpr_during_training": False,
        "rh_mpr_during_validation_selection": False,
        "shared_validation_planner_all_arms": "coevo_cfm_step0_closed_loop_cpu",
    },
    "reuse_policy": {
        "coevo_ecs_seed0": "经完整哈希/配置/预算及 30 例历史行为回放一致核验后复用 Phase 1B 已审计 best.pt (388d9e0b...) 与 latest.pt",
        "ctrl_scheme_b_seed0": "经完整哈希/配置/预算及 30 例历史行为回放一致核验后复用 Phase 1B 已审计 best.pt (ad122c53...) 与 latest.pt",
        "all_other_7_runs": "按相同配置与预算在同机顺序新训（coevo_ecs 1/2, ctrl_scheme_b 1/2, nn_ecs 0/1/2）",
    },
}


def verify_selector_noop_equivalence(cfm_ckpt: str | Path) -> dict[str, Any]:
    """验证当前 Decision/coevo/selector.py 在未配置适配器时与原始冻结 CFM_step0 前向、分数、首跳及 RNG 轨迹严格逐位等价。"""
    clear_model_cache()
    cfg = make_coevo_decision_config(
        "coevo_cfm",
        cfm_ckpt,
        device="cpu",
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
        seed=2026,
    )
    sel = CoEvoDreamSelector(cfg)
    assert sel.adapter_bundle is None, "默认未配置 closedloop_adapter_path 时 adapter_bundle 必须为 None"

    env = USVEnv(
        num_waypoints=4,
        waypoints=[[35.0, 25.0], [75.0, 30.0], [80.0, 75.0], [30.0, 80.0]],
        obstacles=[{"x": 62.0, "y": 50.0, "radius": 4.0, "vx": 0.0, "vy": 0.0}],
        vortices=[],
        start=(50.0, 50.0),
        goal=(50.0, 50.0),
        closed_loop=True,
        background_current=(0.3, -0.2),
        perception_noise=False,
        initial_heading=0.2,
        max_steps=20,
    )
    try:
        env.reset(seed=17)
        ctx = env.decision_context()
        # 路径 A：通过 CoEvoDreamSelector._predict_legs（生产入口）
        g_state_init = sel._rng_gen.get_state().clone()
        chosen_prod = sel(ctx)
        g_state_after_prod = sel._rng_gen.get_state().clone()
        score_trace_prod = copy.deepcopy(sel.trace[-1])

        # 路径 B：重置同一 RNG 起点，直接调用 model.predict（完全绕开 closedloop_adapter 分支）对比首跳边输出与 RNG 状态
        sel._rng_gen.set_state(g_state_init.clone())
        from Decision.coevo.features import DEFAULT_SYSID_STATE, extract_context_leg_batch

        pos = np.asarray(ctx["position"], dtype=np.float64).reshape(2)
        wps = np.asarray(ctx["waypoints"], dtype=np.float64)
        imm_pairs = [(pos, wps[i], True) for i in range(4)]
        egos, obs_b, mask_b = extract_context_leg_batch(ctx, imm_pairs, sysid_state=DEFAULT_SYSID_STATE)
        with torch.no_grad():
            direct_pred = sel.model.predict(
                torch.as_tensor(egos, dtype=torch.float32),
                torch.as_tensor(obs_b, dtype=torch.float32),
                torch.as_tensor(mask_b, dtype=torch.float32),
                kappa=float(sel.config["kappa"]),
                num_samples=int(sel.config["cfm_samples_immediate"]),
                num_steps=int(sel.config["cfm_steps"]),
                cvar_alpha=float(sel.config["cvar_alpha"]),
                online_risk_bias=0.0,
                generator=sel._rng_gen,
            )
        g_state_after_imm_direct = sel._rng_gen.get_state().clone()
        sel._rng_gen.set_state(g_state_init.clone())
        prod_imm_pred = sel._predict_edges(ctx, imm_pairs, DEFAULT_SYSID_STATE, num_samples_override=int(sel.config["cfm_samples_immediate"]))
        g_state_after_imm_prod = sel._rng_gen.get_state().clone()

        max_diff = 0.0
        for k in ("cost_mean", "cost_ucb", "p_coll_mean", "p_coll_ucb", "p_fail_mean", "dmg_mean", "dmg_ucb"):
            d = float(np.max(np.abs(direct_pred[k].cpu().numpy() - prod_imm_pred[k])))
            max_diff = max(max_diff, d)
        rng_identical = bool(torch.equal(g_state_after_imm_direct, g_state_after_imm_prod))
        if max_diff > 1e-6 or not rng_identical:
            raise RuntimeError(f"selector.py 关闭适配器分支后与直接 model.predict 不等价：max_diff={max_diff}, rng_identical={rng_identical}")
        return {
            "verified": True,
            "max_abs_diff": max_diff,
            "rng_state_identical": rng_identical,
            "chosen_wp": int(chosen_prod),
            "planned_tour": list(score_trace_prod.get("planned_tour", [])),
            "post_call_rng_checksum": int(g_state_after_prod.to(torch.int64).sum().item()),
        }
    finally:
        env.close()


def verify_historical_phase1b_selector_replay_equivalence(
    *,
    phase1b_root: str | Path,
    pretrain_ckpt: str | Path,
    cfm_ckpt: str | Path,
    val_suite_path: str | Path,
    device: str = "cuda",
) -> dict[str, Any]:
    """用当前 selector.py 对历史 Phase 1B 实存的 validation_000000000（30 例）做 30 例历史行为回放一致核验。

    直接从经 SHA256 校验的 Phase 1B 历史清单读取旧 selector SHA256，校验归档 episodes.json 的批准 SHA256，
    回放前后均核对 30 个唯一 (case_id, seed) 精确对齐，再逐回合、逐决策核对 logged chosen、planned_tour、
    visit_order、p_coll_ucb、dmg_ucb 与 path_length（不声称未记录的全候选评分或 RNG 状态逐位等价）。
    """
    import tempfile

    p1b_root = project_path(phase1b_root).resolve()
    p1b_mp = p1b_root / "phase1b_ecs_manifest.json"
    if not p1b_mp.exists():
        raise FileNotFoundError(f"缺少 Phase 1B 历史清单：{p1b_mp}")
    p1b_msha = sha256_file(p1b_mp)
    if p1b_msha != EXPECTED_PHASE1B_MANIFEST_SHA256:
        raise RuntimeError(f"Phase 1B 历史清单 SHA256 失配：{p1b_msha} != {EXPECTED_PHASE1B_MANIFEST_SHA256}")
    p1b_mf = json.loads(p1b_mp.read_text(encoding="utf-8"))
    hist_sel_sha = str((p1b_mf.get("code_sha256") or {}).get("Decision/coevo/selector.py", "")).strip()
    if len(hist_sel_sha) != 64:
        raise RuntimeError(f"Phase 1B 历史清单缺少合法 Decision/coevo/selector.py SHA256：{hist_sel_sha!r}")

    p1b_v0 = (
        p1b_root
        / "train"
        / "ctrl_legacy_plus_ecs"
        / "TD3"
        / "pi1_finetune"
        / "ctrl_legacy_plus_ecs_seed0"
        / "closed"
        / "seed_0"
        / "evaluations"
        / "validation_000000000"
        / "episodes.json"
    )
    if not p1b_v0.exists():
        raise FileNotFoundError(f"缺少 Phase 1B 历史验证轨迹，无法执行 30 例历史行为回放核验：{p1b_v0}")
    ref_art_sha = sha256_file(p1b_v0)
    if ref_art_sha != EXPECTED_PHASE1B_VAL0_EPISODES_SHA256:
        raise RuntimeError(
            f"Phase 1B 历史验证日志 SHA256 失配：{ref_art_sha} != {EXPECTED_PHASE1B_VAL0_EPISODES_SHA256}"
        )

    old_eps = json.loads(p1b_v0.read_text(encoding="utf-8"))
    val_suite = json.loads(Path(val_suite_path).read_text(encoding="utf-8"))
    expected_keys = [(str(c["case_id"]), int(c["seed"])) for c in val_suite["cases"]]
    if len(expected_keys) != 30 or len(set(expected_keys)) != 30:
        raise RuntimeError(f"val_dynamic_8 预期 30 个唯一 (case_id, seed)，实得 {len(expected_keys)} / 唯一 {len(set(expected_keys))}")

    old_keys = [(str(e.get("case_id")), int(e.get("seed", -1))) for e in old_eps]
    if len(old_eps) != len(expected_keys) or len(set(old_keys)) != len(expected_keys) or old_keys != expected_keys:
        raise RuntimeError(f"Phase 1B 历史验证日志 (case_id, seed) 与 val_dynamic_8 不精确对齐：n={len(old_eps)}")

    dev = str(resolve_device(device))
    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        seed_everything(0)
        clear_model_cache()
        agent, enc, _ = load_checkpoint(pretrain_ckpt, dev)
        dec_cfg = make_coevo_decision_config(
            "coevo_cfm",
            cfm_ckpt,
            device="cpu",
            replan_mode="closed_loop",
            enable_midleg_replan=False,
            enable_online_calibration=False,
            enable_nearfield_stress=False,
            seed=0,
        )
        with tempfile.TemporaryDirectory() as td:
            _, new_eps = evaluate_suite(
                agent,
                enc,
                val_suite,
                decision_config=dec_cfg,
                output_dir=Path(td),
                save_trajectories=False,
                keep_online_state=False,
            )
    finally:
        torch.set_num_threads(prev_threads)

    new_keys = [(str(e.get("case_id")), int(e.get("seed", -1))) for e in new_eps]
    if len(new_eps) != len(expected_keys) or len(set(new_keys)) != len(expected_keys) or new_keys != expected_keys:
        raise RuntimeError(f"重放结果 (case_id, seed) 与 val_dynamic_8 不精确对齐：n={len(new_eps)}")

    old_by_key = {(str(e["case_id"]), int(e["seed"])): e for e in old_eps}
    new_by_key = {(str(e["case_id"]), int(e["seed"])): e for e in new_eps}

    n_ep = len(expected_keys)
    exact_ep = 0
    tot_dec = 0
    exact_dec = 0
    max_p_diff = 0.0
    max_pl_diff = 0.0
    for key in expected_keys:
        oe = old_by_key[key]
        ne = new_by_key[key]
        max_pl_diff = max(max_pl_diff, abs(float(oe["path_length"]) - float(ne["path_length"])))
        ot = oe["decision"]["trace"]
        nt = ne["decision"]["trace"]
        if len(ot) != len(nt):
            raise RuntimeError(f"历史回放决策条数失配 {key}: old={len(ot)} != new={len(nt)}")
        if oe["visit_order"] == ne["visit_order"]:
            exact_ep += 1
        for idx_d in range(len(ot)):
            o_d = ot[idx_d]
            n_d = nt[idx_d]
            tot_dec += 1
            if o_d["chosen"] == n_d["chosen"] and o_d["planned_tour"] == n_d["planned_tour"]:
                exact_dec += 1
            max_p_diff = max(
                max_p_diff,
                abs(float(o_d["p_coll_ucb"]) - float(n_d["p_coll_ucb"])),
                abs(float(o_d["dmg_ucb"]) - float(n_d["dmg_ucb"])),
            )
    passed = bool(exact_ep == n_ep and exact_dec == tot_dec and max_p_diff <= 1e-6 and max_pl_diff <= 1e-5)
    if not passed:
        raise RuntimeError(
            f"30 例历史行为回放不一致："
            f"ep={exact_ep}/{n_ep}, dec={exact_dec}/{tot_dec}, max_p_diff={max_p_diff}, max_pl_diff={max_pl_diff}"
        )
    return {
        "verified": True,
        "evidence_scope": "30 例历史行为回放一致（覆盖日志中的 chosen / planned_tour / visit_order / p_coll_ucb / dmg_ucb / path_length，不声称全候选评分或 RNG 状态逐位等价）",
        "phase1b_manifest_sha256": p1b_msha,
        "reference_artifact": str(p1b_v0),
        "reference_artifact_sha256": ref_art_sha,
        "historical_selector_sha256": hist_sel_sha,
        "current_selector_sha256": sha256_file(project_path("Decision/coevo/selector.py")),
        "replay_actor_device": dev,
        "torch_num_threads": 1,
        "expected_unique_cases": n_ep,
        "case_seed_keys_exact_match": True,
        "episodes_exact_match": f"{exact_ep}/{n_ep}",
        "decisions_exact_match": f"{exact_dec}/{tot_dec}",
        "max_prob_abs_diff": float(max_p_diff),
        "max_path_length_abs_diff": float(max_pl_diff),
    }


def _stable_training_runtime_fingerprint(device: str) -> dict[str, Any]:
    """生成固定训练线程设置（torch_num_threads=1）下的稳定运行栈指纹，避免因主进程线程数变动误判续跑。"""
    fp = collect_runtime_env_fingerprint(device)
    fp["torch_num_threads"] = 1
    return fp


def _expected_critic_updates_exact(
    total_steps: int,
    learning_starts: int,
    batch_size: int,
    train_freq: int,
    gradient_steps: int,
) -> int:
    """精确匹配 trainer.py + TD3.update()（仅在 step > learning_starts 且 buffer >= batch_size 时递增 total_it）。"""
    if total_steps <= learning_starts:
        return 0
    first_trig = learning_starts + train_freq
    if first_trig < batch_size:
        k_skip = (batch_size - first_trig + train_freq - 1) // train_freq
        first_trig = first_trig + k_skip * train_freq
    if first_trig > total_steps:
        return 0
    n_trigs = ((total_steps - first_trig) // train_freq) + 1
    return int(n_trigs * gradient_steps)


def _validate_completed_phase3a_run(
    rec: dict[str, Any],
    *,
    expected_manifest_sha256: str,
    expected_arm_key: str,
    expected_seed: int,
    expected_run_dir: Path,
    expected_cfg: dict[str, Any],
    expected_pretrain_path: Path,
    expected_total_timesteps: int,
    expected_critic_updates: int,
    expected_device: str,
    expected_runtime_fp: dict[str, Any],
) -> None:
    """初次落盘与 --resume 恢复严格共用同一完整校验，防止错臂/错种子/跨设备/symlink 重定向/伪造或错臂权重混入报告。"""
    if rec.get("manifest_sha256") != expected_manifest_sha256:
        raise RuntimeError(f"phase3a_done 清单 SHA256 失配：{rec.get('manifest_sha256')} != {expected_manifest_sha256}")
    if rec.get("arm_key") != expected_arm_key:
        raise RuntimeError(f"phase3a_done arm_key 失配：{rec.get('arm_key')!r} != {expected_arm_key!r}")
    if int(rec.get("seed", -999)) != int(expected_seed):
        raise RuntimeError(f"phase3a_done seed 失配：{rec.get('seed')} != {expected_seed}")
    if rec.get("runtime_device") != expected_device:
        raise RuntimeError(f"phase3a_done 设备失配：{rec.get('runtime_device')!r} != {expected_device!r}")
    if rec.get("runtime_env_fingerprint") != expected_runtime_fp:
        raise RuntimeError("phase3a_done 运行栈指纹失配（严禁跨环境复用或覆盖）")
    if not bool(rec.get("training_completed")):
        raise RuntimeError(f"phase3a_done 未标记 training_completed=True：{expected_run_dir}")

    # 1) 严格禁止 run_dir / models / best.pt / latest.pt 使用符号链接逃逸，要求真实落盘于本臂本目录
    raw_models_dir = expected_run_dir / "models"
    raw_best = raw_models_dir / "best.pt"
    raw_latest = raw_models_dir / "latest.pt"
    for p_chk in (expected_run_dir, raw_models_dir, raw_best, raw_latest):
        if p_chk.is_symlink():
            raise RuntimeError(f"严禁使用符号链接重定向训练目录或权重文件：{p_chk}")
    exp_dir_res = expected_run_dir.resolve()
    exp_models_res = exp_dir_res / "models"
    exp_best = exp_models_res / "best.pt"
    exp_latest = exp_models_res / "latest.pt"
    if not (raw_best.exists() and raw_latest.exists()):
        raise FileNotFoundError(f"缺少本目录模型权重：{raw_best} / {raw_latest}")
    if raw_models_dir.resolve() != exp_models_res:
        raise RuntimeError(f"models 目录解析越界：{raw_models_dir.resolve()} != {exp_models_res}")
    if raw_best.resolve() != exp_best:
        raise RuntimeError(f"best.pt 解析路径不在本臂本地目录内：{raw_best.resolve()} != {exp_best}")
    if raw_latest.resolve() != exp_latest:
        raise RuntimeError(f"latest.pt 解析路径不在本臂本地目录内：{raw_latest.resolve()} != {exp_latest}")

    rec_run_p = Path(str(rec.get("run_dir", "")))
    rec_best_p = Path(str(rec.get("best_ckpt", "")))
    rec_latest_p = Path(str(rec.get("latest_ckpt", "")))
    for p_rec in (rec_run_p, rec_best_p, rec_latest_p):
        if p_rec.is_symlink():
            raise RuntimeError(f"phase3a_done 记录路径不得为符号链接：{p_rec}")
    if rec_run_p.resolve() != exp_dir_res:
        raise RuntimeError(f"phase3a_done run_dir 越界：{rec.get('run_dir')} != {exp_dir_res}")
    if rec_best_p.resolve() != exp_best:
        raise RuntimeError(f"phase3a_done best_ckpt 必须指向本目录固定本地路径：{rec.get('best_ckpt')} != {exp_best}")
    if rec_latest_p.resolve() != exp_latest:
        raise RuntimeError(f"phase3a_done latest_ckpt 必须指向本目录固定本地路径：{rec.get('latest_ckpt')} != {exp_latest}")
    if sha256_file(exp_best) != rec.get("best_ckpt_sha256"):
        raise RuntimeError(f"best.pt SHA256 校验失败：{exp_best}")
    if sha256_file(exp_latest) != rec.get("latest_ckpt_sha256"):
        raise RuntimeError(f"latest.pt SHA256 校验失败：{exp_latest}")

    # 2) 直接检查磁盘上的两个真实 checkpoint 内嵌 metadata，严防目录旁 config/summary 与权重身份不一致
    exp_reward = resolve_learning_reward(expected_cfg["training"]["learning_reward"])
    exp_arm_root = Path(str(expected_cfg["output"]["root"])).resolve()
    exp_pretrain_res = expected_pretrain_path.resolve()
    for ckpt_tag, ckpt_path in (("best.pt", exp_best), ("latest.pt", exp_latest)):
        ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        meta = ckpt_obj.get("metadata")
        if not isinstance(meta, dict):
            raise RuntimeError(f"{ckpt_tag} 缺少 metadata：{ckpt_path}")
        if int(meta.get("seed", -999)) != int(expected_seed):
            raise RuntimeError(f"{ckpt_tag} metadata.seed 失配：{meta.get('seed')} != {expected_seed}")
        if str(meta.get("device", "")) != str(expected_device):
            raise RuntimeError(f"{ckpt_tag} metadata.device 失配：{meta.get('device')!r} != {expected_device!r}")
        src_ckpt_meta = meta.get("source_checkpoint")
        src_ckpt_str = str(src_ckpt_meta.get("path") or "") if isinstance(src_ckpt_meta, dict) else str(src_ckpt_meta or "")
        if not src_ckpt_str or Path(src_ckpt_str).resolve() != exp_pretrain_res:
            raise RuntimeError(f"{ckpt_tag} metadata.source_checkpoint 失配：{src_ckpt_meta!r} != {exp_pretrain_res}")
        if isinstance(src_ckpt_meta, dict) and src_ckpt_meta.get("transfer_mode") != "actor_only":
            raise RuntimeError(f"{ckpt_tag} metadata.source_checkpoint.transfer_mode 非 actor_only：{src_ckpt_meta!r}")
        if meta.get("learning_reward") != exp_reward:
            raise RuntimeError(
                f"{ckpt_tag} metadata.learning_reward 失配（疑似错臂权重）：{meta.get('learning_reward')!r} != {exp_reward!r}"
            )
        meta_cfg = meta.get("config")
        if not isinstance(meta_cfg, dict):
            raise RuntimeError(f"{ckpt_tag} metadata 缺少 config：{ckpt_path}")
        if (meta_cfg.get("training") or {}).get("learning_reward") != exp_reward:
            raise RuntimeError(
                f"{ckpt_tag} metadata.config.training.learning_reward 失配：{(meta_cfg.get('training') or {}).get('learning_reward')!r} != {exp_reward!r}"
            )
        if (meta_cfg.get("experiment") or {}).get("phase3a_arm") != expected_arm_key:
            raise RuntimeError(
                f"{ckpt_tag} metadata.config.experiment.phase3a_arm 失配：{(meta_cfg.get('experiment') or {}).get('phase3a_arm')!r} != {expected_arm_key!r}"
            )
        meta_out_root = str((meta_cfg.get("output") or {}).get("root") or "")
        if not meta_out_root or Path(meta_out_root).resolve() != exp_arm_root:
            raise RuntimeError(
                f"{ckpt_tag} metadata.config.output.root 失配（非本臂训练产物）：{meta_out_root!r} != {exp_arm_root}"
            )
        if (meta.get("validation_decision") or {}).get("strategy") != "coevo_cfm" or (
            meta_cfg.get("validation_decision") or {}
        ).get("strategy") != "coevo_cfm":
            raise RuntimeError(f"{ckpt_tag} metadata validation_decision 不是 coevo_cfm")
        if expected_arm_key == "nn_ecs":
            if meta.get("decision") is not None or meta_cfg.get("decision") is not None:
                raise RuntimeError(f"{ckpt_tag} metadata decision 对 nn_ecs 必须为 None")
        else:
            if (meta.get("decision") or {}).get("strategy") != "coevo_cfm" or (
                meta_cfg.get("decision") or {}
            ).get("strategy") != "coevo_cfm":
                raise RuntimeError(f"{ckpt_tag} metadata decision 对 {expected_arm_key} 必须为 coevo_cfm")
        if int(meta.get("training_budget_steps", -1)) != int(expected_total_timesteps):
            raise RuntimeError(
                f"{ckpt_tag} metadata.training_budget_steps 失配：{meta.get('training_budget_steps')} != {expected_total_timesteps}"
            )
        if ckpt_tag == "latest.pt":
            if int(meta.get("new_training_steps", -1)) != int(expected_total_timesteps):
                raise RuntimeError(
                    f"latest.pt metadata.new_training_steps 失配：{meta.get('new_training_steps')} != {expected_total_timesteps}"
                )
            if int(ckpt_obj.get("update_count", -1)) != int(expected_critic_updates):
                raise RuntimeError(
                    f"latest.pt update_count 失配：{ckpt_obj.get('update_count')} != {expected_critic_updates}"
                )
        else:
            b_step = int(meta.get("new_training_steps", -1))
            b_it = int(ckpt_obj.get("update_count", -1))
            if not (0 <= b_step <= int(expected_total_timesteps)):
                raise RuntimeError(f"best.pt metadata.new_training_steps 越界：{b_step}")
            if not (0 <= b_it <= int(expected_critic_updates)):
                raise RuntimeError(f"best.pt update_count 越界：{b_it}")

    # 3) 直接从磁盘上的 training_summary.json、config.json 与检查点重核真实训练完成状态、奖励配置与步数/更新数
    tsum_p = exp_dir_res / "training_summary.json"
    cfg_p = exp_dir_res / "config.json"
    if not (tsum_p.exists() and cfg_p.exists()):
        raise FileNotFoundError(f"缺少 training_summary.json 或 config.json：{exp_dir_res}")
    tsum = json.loads(tsum_p.read_text(encoding="utf-8"))
    saved_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    if not bool(tsum.get("training_completed")):
        raise RuntimeError(f"training_summary.json 未标记 training_completed=True：{tsum_p}")
    if (
        tsum.get("learning_reward") != exp_reward
        or (saved_cfg.get("training") or {}).get("learning_reward") != exp_reward
        or rec.get("reward_profile") != exp_reward
    ):
        raise RuntimeError("training_summary / config / marker learning_reward 与目标臂预期不一致")
    acct = _inspect_trained_run_accounting(exp_dir_res, exp_best)
    if int(acct["actual_new_env_steps"]) != int(expected_total_timesteps):
        raise RuntimeError(
            f"实际训练步数失配：{acct['actual_new_env_steps']} != {expected_total_timesteps}"
        )
    if int(acct["actual_critic_updates"]) != int(expected_critic_updates):
        raise RuntimeError(
            f"实际 Critic 更新数失配：{acct['actual_critic_updates']} != {expected_critic_updates}"
        )
    if int(rec.get("new_training_steps", -1)) != int(expected_total_timesteps) or int(
        rec.get("actual_critic_updates", -1)
    ) != int(expected_critic_updates):
        raise RuntimeError("phase3a_done 记录的步数/更新数与检查点实测不一致")

    # 4) 校验训练/验证决策器配置与实际验证日志
    val_dec = saved_cfg.get("validation_decision")
    if not isinstance(val_dec, dict) or val_dec.get("strategy") != "coevo_cfm":
        raise RuntimeError(f"config.json validation_decision 不是 coevo_cfm：{val_dec!r}")
    val0_eps_p = exp_dir_res / "evaluations" / "validation_000000000" / "episodes.json"
    if not val0_eps_p.exists():
        raise FileNotFoundError(f"缺少初始验证日志：{val0_eps_p}")
    v0 = json.loads(val0_eps_p.read_text(encoding="utf-8"))
    val0_strat = (v0[0].get("decision") or {}).get("strategy") if v0 else None
    if val0_strat != "coevo_cfm":
        raise RuntimeError(f"validation_000000000 实际策略不是 coevo_cfm：{val0_strat!r}")

    dec_dir = exp_dir_res / "decisions"
    train_dec_files = list(dec_dir.glob("train_*.json")) if dec_dir.exists() else []
    if expected_arm_key == "nn_ecs":
        if saved_cfg.get("decision") is not None:
            raise RuntimeError("nn_ecs config.json decision 必须为 None")
        if len(train_dec_files) > 0:
            raise RuntimeError(f"nn_ecs 不得存在 CFM 训练决策日志：{len(train_dec_files)}")
    else:
        if (saved_cfg.get("decision") or {}).get("strategy") != "coevo_cfm":
            raise RuntimeError(f"{expected_arm_key} config.json decision 必须为 coevo_cfm")


def verify_reused_phase1b_seed0(
    phase1b_root: str | Path,
    *,
    arm_key: str,
    expected_pretrain_sha256: str,
    expected_val_seeds: list[int],
) -> dict[str, Any]:
    """完整核验拟复用的 Phase 1B seed=0 训练产物：清单、两权重哈希、上游、配置、worker 种子、步数与 Critic 更新数。"""
    p1b_root = project_path(phase1b_root).resolve()
    p1b_mp = p1b_root / "phase1b_ecs_manifest.json"
    p1b_rp = p1b_root / "phase1b_ecs_report.json"
    if not (p1b_mp.exists() and p1b_rp.exists()):
        raise FileNotFoundError(f"缺少 Phase 1B 清单或报告：{p1b_root}")
    p1b_msha = sha256_file(p1b_mp)
    if p1b_msha != EXPECTED_PHASE1B_MANIFEST_SHA256:
        raise RuntimeError(f"Phase 1B 清单 SHA256 失配：{p1b_msha} != {EXPECTED_PHASE1B_MANIFEST_SHA256}")
    p1b_mf = json.loads(p1b_mp.read_text(encoding="utf-8"))
    p1b_rep = json.loads(p1b_rp.read_text(encoding="utf-8"))
    if p1b_mf["checkpoints"]["pretrain_base"]["sha256"] != expected_pretrain_sha256:
        raise RuntimeError("Phase 1B 上游 pretrain_base SHA256 与 Phase 3A 不一致")

    p1b_arm_name = PHASE3A_ARM_SPECS[arm_key]["reuse_phase1b_seed0_arm"]
    run_dir = p1b_root / "train" / p1b_arm_name / "TD3" / "pi1_finetune" / f"{p1b_arm_name}_seed0" / "closed" / "seed_0"
    best_p = run_dir / "models" / "best.pt"
    latest_p = run_dir / "models" / "latest.pt"
    summ_p = run_dir / "training_summary.json"
    cfg_p = run_dir / "config.json"
    for p in (best_p, latest_p, summ_p, cfg_p):
        if not p.exists():
            raise FileNotFoundError(f"Phase 1B seed=0 缺失关键产物：{p}")

    tsum = json.loads(summ_p.read_text(encoding="utf-8"))
    tcfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    ledger = p1b_rep["training_budget_ledger"][p1b_arm_name]

    best_sha = sha256_file(best_p)
    latest_sha = sha256_file(latest_p)
    if best_sha != ledger["best_ckpt_sha256"] or latest_sha != ledger["latest_ckpt_sha256"]:
        raise RuntimeError(f"Phase 1B {p1b_arm_name} seed=0 权重 SHA256 与报告账本不一致")
    if int(tsum.get("new_training_steps", 0)) != 1_000_000 or int(ledger.get("actual_critic_updates", 0)) != 487_500:
        raise RuntimeError(f"Phase 1B {p1b_arm_name} seed=0 训练步数/Critic 更新数不满足 1M/487500")
    if tsum.get("learning_reward") != REWARD_PROFILES_PHASE1B[PHASE3A_ARM_SPECS[arm_key]["reward_key"]]:
        raise RuntimeError(f"Phase 1B {p1b_arm_name} seed=0 奖励配置不匹配")
    if (tsum.get("decision") or {}).get("strategy") != "coevo_cfm":
        raise RuntimeError(f"Phase 1B {p1b_arm_name} seed=0 训练决策器不是 coevo_cfm")
    if [int(s) for s in tcfg["evaluation"]["validation_seeds"]] != [int(s) for s in expected_val_seeds]:
        raise RuntimeError(f"Phase 1B {p1b_arm_name} seed=0 验证种子与 val_dynamic_8(30) 不一致")
    if not bool(tsum.get("training_completed")):
        raise RuntimeError(f"Phase 1B {p1b_arm_name} seed=0 未标记 training_completed")

    best_meta = torch.load(best_p, map_location="cpu", weights_only=False).get("metadata", {})
    worker_seeds = [int(compute_worker_seed(0, i)) for i in range(8)]
    return {
        "reused_from_phase1b": True,
        "phase1b_manifest_sha256": p1b_msha,
        "phase1b_report_sha256": sha256_file(p1b_rp),
        "run_dir": str(run_dir.resolve()),
        "best_ckpt": str(best_p.resolve()),
        "best_ckpt_sha256": best_sha,
        "latest_ckpt": str(latest_p.resolve()),
        "latest_ckpt_sha256": latest_sha,
        "best_selected_step": int(best_meta.get("global_step", ledger["best_selected_step"])),
        "new_training_steps": int(tsum["new_training_steps"]),
        "actual_critic_updates": int(ledger["actual_critic_updates"]),
        "source_training_steps": int(tsum.get("source_training_steps", 0)),
        "cumulative_training_steps": int(tsum.get("cumulative_training_steps", 0)),
        "worker_seeds": worker_seeds,
        "effective_train_decision_strategy": (tsum.get("decision") or {}).get("strategy"),
        "effective_validation_decision_strategy": (tsum.get("decision") or {}).get("strategy"),
        "reward_profile": copy.deepcopy(tsum["learning_reward"]),
        "training_wall_seconds": float(ledger["wall_seconds"]),
        "phase1b_runtime_env_fingerprint": copy.deepcopy(p1b_rep.get("runtime_env_fingerprint")),
    }


def build_phase3a_training_config(
    arm_key: str,
    *,
    seed: int,
    cfm_ckpt: Path,
    val_suite_path: Path,
    output_root: Path,
    device: str = "cuda",
    num_envs: int = 8,
    total_timesteps: int = 1_000_000,
    smoke: bool = False,
) -> dict[str, Any]:
    """构造严格对齐 Phase 1B 预算与验证选模的 Phase 3A 训练配置（显式分离训练路由与验证路由）。"""
    if arm_key not in PHASE3A_ARM_SPECS:
        raise ValueError(f"未知 Phase 3A 训练臂：{arm_key}")
    spec = PHASE3A_ARM_SPECS[arm_key]
    reward_key = spec["reward_key"]
    n_envs = 2 if smoke else int(num_envs)
    validate_worker_seeds(int(seed), n_envs)

    val_suite_file = val_suite_path.resolve()
    val_suite_data = json.loads(val_suite_file.read_text(encoding="utf-8"))
    val_seeds = [int(s) for s in val_suite_data["seeds"]]
    if not smoke:
        expected_val = seed_list("val_dynamic_8", 30)
        if val_seeds != expected_val:
            raise ValueError(f"正式 Phase 3A 验证套件种子与 val_dynamic_8(30) 不一致：{val_suite_file}")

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

    # 全部三臂的周期验证与 best.pt 选模统一使用完全相同的冻结 CFM_step0 (CPU)
    val_dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        cfm_ckpt,
        device="cpu",
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
        seed=int(seed),
    )
    # 仅 nn_ecs 将训练 worker 设为原生 nearest_on_reach（decision=None -> target_selector=None）
    train_dec_cfg = None if arm_key == "nn_ecs" else copy.deepcopy(val_dec_cfg)

    algo_cfg = _base_td3_algorithm()
    if n_envs > 1:
        algo_cfg["batch_size"] = 16 if smoke else int(PHASE1B_TRAINING_SPEC["batch_size"])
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
            "learning_reward": copy.deepcopy(REWARD_PROFILES_PHASE1B[reward_key]),
        },
        "observation": {"profile": "local_goal"},
        "experiment": {
            "name": "pi1_finetune",
            "transfer_mode": "actor_only",
            "phase3a_arm": arm_key,
        },
        "decision": train_dec_cfg,
        "validation_decision": val_dec_cfg,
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


def generate_and_freeze_phase3a_manifest(
    out_dir: str | Path = DEFAULT_PHASE3A_OUT_ROOT,
    *,
    suite_root: str | Path = DEFAULT_SUITE_ROOT,
    pretrain_ckpt: str | Path = DEFAULT_PRETRAIN_CKPT,
    cfm_step0_ckpt: str | Path = DEFAULT_CFM_STEP0_CKPT,
    phase1b_root: str | Path = DEFAULT_PHASE1B_OUT_ROOT,
    seeds: tuple[int, ...] = PHASE3A_SEEDS,
    total_timesteps: int = 1_000_000,
    num_envs: int = 8,
    smoke: bool = False,
) -> tuple[Path, str]:
    """冻结 Phase 3A 多训练种子与归因训练清单及独立 SHA256。"""
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    suite_paths = resolve_suite_paths(suite_root)
    val_p = project_path(suite_root) / "full" / "core" / "val_dynamic_8.json"
    if not val_p.exists():
        val_p = suite_paths["val_dynamic_8"]
    val_seeds = [int(s) for s in json.loads(val_p.read_text(encoding="utf-8"))["seeds"]]

    pre_p = project_path(pretrain_ckpt).resolve()
    cfm_p = project_path(cfm_step0_ckpt).resolve()
    pre_sha = sha256_file(pre_p)
    if (not smoke) and pre_sha != EXPECTED_PRETRAIN_BASE_SHA256:
        raise RuntimeError(f"上游 Stage 1 pretrain_base SHA256 失配：{pre_sha} != {EXPECTED_PRETRAIN_BASE_SHA256}")

    # 1) 本地适配器关闭局部自检（严格区别于历史等价证据）
    sel_local_check = verify_selector_noop_equivalence(cfm_p)

    # 2) 正式模式下：实测历史 Phase 1B validation_000000000 (eb04cf9f...) 全量 30 回合重放等价 + 完整核验复用 seed=0
    hist_replay_equiv: dict[str, Any] = {"verified": False, "skipped_in_smoke": bool(smoke)}
    reused_seed0: dict[str, Any] = {}
    if not smoke and 0 in seeds:
        hist_replay_equiv = verify_historical_phase1b_selector_replay_equivalence(
            phase1b_root=phase1b_root,
            pretrain_ckpt=pre_p,
            cfm_ckpt=cfm_p,
            val_suite_path=val_p,
            device="cuda",
        )
        for arm_key in ("coevo_ecs", "ctrl_scheme_b"):
            reused_seed0[arm_key] = verify_reused_phase1b_seed0(
                phase1b_root,
                arm_key=arm_key,
                expected_pretrain_sha256=pre_sha,
                expected_val_seeds=val_seeds,
            )

    n_envs_eff = 2 if smoke else int(num_envs)
    worker_seed_audit = {
        str(int(sd)): [int(compute_worker_seed(int(sd), wi)) for wi in range(n_envs_eff)]
        for sd in seeds
    }
    for sd in seeds:
        validate_worker_seeds(int(sd), n_envs_eff)

    manifest = {
        "version": 1,
        "benchmark": "coevo_v3_phase3a_multiseed_training",
        "physics_version": ENV_PHYSICS_VERSION,
        "smoke": bool(smoke),
        "seeds": [int(s) for s in seeds],
        "num_envs": n_envs_eff,
        "total_timesteps": 40 if smoke else int(total_timesteps),
        "val_dynamic_8": {"path": str(val_p.resolve()), "sha256": sha256_file(val_p)},
        "checkpoints": {
            "pretrain_base": {"path": str(pre_p), "sha256": pre_sha},
            "cfm_step0": {"path": str(cfm_p), "sha256": sha256_file(cfm_p)},
        },
        "selector_adapter_off_local_check": sel_local_check,
        "historical_phase1b_selector_replay_equivalence": hist_replay_equiv,
        "reused_phase1b_seed0": reused_seed0,
        "worker_seed_audit": worker_seed_audit,
        "code_sha256": {rel: sha256_file(project_path(rel)) for rel in PHASE3A_CORE_DEPENDENCY_FILES},
        "reward_profiles": copy.deepcopy(REWARD_PROFILES_PHASE1B),
        "preregistered_protocol": copy.deepcopy(PHASE3A_PROTOCOL),
    }
    mp = out_root / "phase3a_multiseed_manifest.json"
    write_json(mp, manifest)
    msha = sha256_file(mp)
    (out_root / "phase3a_multiseed_manifest.sha256").write_text(f"{msha}  {mp.name}\n", encoding="utf-8")
    return mp, msha


def verify_phase3a_manifest(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    """严格核验 Phase 3A 冻结清单、上游权重、复用 seed=0 产物、验证集与代码依赖。"""
    mp = project_path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"Phase 3A 清单不存在：{mp}")
    exp = str(expected_manifest_sha256 or "").strip().lower()
    if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
        raise RuntimeError(f"必须提供合法 64 位 expected_manifest_sha256：{expected_manifest_sha256!r}")
    actual = sha256_file(mp)
    if actual != exp:
        raise RuntimeError(f"Phase 3A 清单 SHA256 失配：{actual} != {exp}")
    mf = json.loads(mp.read_text(encoding="utf-8"))
    if mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"物理版本失配：{mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    if mf.get("preregistered_protocol") != PHASE3A_PROTOCOL:
        raise RuntimeError("清单 preregistered_protocol 与锁定 PHASE3A_PROTOCOL 不一致")
    if sha256_file(mf["val_dynamic_8"]["path"]) != mf["val_dynamic_8"]["sha256"]:
        raise RuntimeError("val_dynamic_8 SHA256 失配")
    for k, cmeta in mf["checkpoints"].items():
        if sha256_file(cmeta["path"]) != cmeta["sha256"]:
            raise RuntimeError(f"检查点 SHA256 失配：{k}")
    if (not mf.get("smoke")) and mf["checkpoints"]["pretrain_base"]["sha256"] != EXPECTED_PRETRAIN_BASE_SHA256:
        raise RuntimeError("pretrain_base SHA256 与 Phase 1B Stage 1 上游不一致")
    if not mf.get("smoke") and mf.get("reused_phase1b_seed0"):
        heq = mf.get("historical_phase1b_selector_replay_equivalence") or {}
        if not bool(heq.get("verified")):
            raise RuntimeError("正式复用 Phase 1B seed=0 必须附带已通过的 30 例历史行为回放一致证据")
        if heq.get("phase1b_manifest_sha256") != EXPECTED_PHASE1B_MANIFEST_SHA256:
            raise RuntimeError("历史回放证据的 Phase 1B 清单 SHA256 失配")
        if heq.get("reference_artifact_sha256") != EXPECTED_PHASE1B_VAL0_EPISODES_SHA256:
            raise RuntimeError("历史回放证据的归档 episodes.json SHA256 失配")
        ref_art_p = Path(str(heq.get("reference_artifact") or ""))
        if (not ref_art_p.exists()) or sha256_file(ref_art_p) != EXPECTED_PHASE1B_VAL0_EPISODES_SHA256:
            raise RuntimeError(f"磁盘上的 Phase 1B 归档 episodes.json 校验失败：{ref_art_p}")
        p1b_mp = project_path(DEFAULT_PHASE1B_OUT_ROOT) / "phase1b_ecs_manifest.json"
        if sha256_file(p1b_mp) != EXPECTED_PHASE1B_MANIFEST_SHA256:
            raise RuntimeError("Phase 1B 历史清单 SHA256 校验失败")
        p1b_mf = json.loads(p1b_mp.read_text(encoding="utf-8"))
        exp_hist_sel_sha = (p1b_mf.get("code_sha256") or {}).get("Decision/coevo/selector.py")
        if heq.get("historical_selector_sha256") != exp_hist_sel_sha:
            raise RuntimeError(
                f"历史回放证据的 historical_selector_sha256 与 Phase 1B 锁定清单不一致："
                f"{heq.get('historical_selector_sha256')} != {exp_hist_sel_sha}"
            )
        if heq.get("current_selector_sha256") != mf["code_sha256"].get("Decision/coevo/selector.py"):
            raise RuntimeError("历史回放证据的 current_selector_sha256 与当前代码不一致")
        if not bool(heq.get("case_seed_keys_exact_match")) or heq.get("episodes_exact_match") != "30/30":
            raise RuntimeError("历史回放证据未满足 30/30 (case_id, seed) 精确对齐一致")
    for arm_key, rmeta in (mf.get("reused_phase1b_seed0") or {}).items():
        if sha256_file(rmeta["best_ckpt"]) != rmeta["best_ckpt_sha256"]:
            raise RuntimeError(f"复用 Phase 1B {arm_key} seed=0 best.pt SHA256 失配")
        if sha256_file(rmeta["latest_ckpt"]) != rmeta["latest_ckpt_sha256"]:
            raise RuntimeError(f"复用 Phase 1B {arm_key} seed=0 latest.pt SHA256 失配")
    cmap = mf.get("code_sha256", {})
    missing = [f for f in PHASE3A_CORE_DEPENDENCY_FILES if f not in cmap]
    if missing:
        raise RuntimeError(f"清单缺少核心代码依赖：{missing}")
    for rel, h in cmap.items():
        if sha256_file(project_path(rel)) != h:
            raise RuntimeError(f"代码文件 SHA256 失配：{rel}")
    return mf, actual


def _compute_actual_critic_updates(total_steps: int, learning_starts: int, train_freq: int, gradient_steps: int) -> int:
    if total_steps <= learning_starts:
        return 0
    return int(((total_steps - learning_starts) // train_freq) * gradient_steps)


def run_phase3a_multiseed_train(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    out_dir: str | Path = DEFAULT_PHASE3A_OUT_ROOT,
    device: str = "cuda",
    resume: bool = False,
) -> dict[str, Any]:
    """按冻结清单执行 Phase 3A 多训练种子与归因微调（支持断点续跑保护，零触碰未见确证集）。"""
    manifest, verified_sha = verify_phase3a_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    dev = str(resolve_device(device))
    runtime_fp = _stable_training_runtime_fingerprint(dev)
    out_root = project_path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    smoke = bool(manifest.get("smoke", False))
    pretrain_p = Path(manifest["checkpoints"]["pretrain_base"]["path"])
    cfm_p = Path(manifest["checkpoints"]["cfm_step0"]["path"])
    val_p = Path(manifest["val_dynamic_8"]["path"])
    seeds = [int(s) for s in manifest["seeds"]]
    num_envs = int(manifest["num_envs"])
    total_timesteps = int(manifest["total_timesteps"])
    t_all0 = time.perf_counter()

    arm_ledgers: dict[str, dict[str, Any]] = {ak: {} for ak in PHASE3A_ARM_SPECS}

    for arm_key in ("coevo_ecs", "ctrl_scheme_b", "nn_ecs"):
        for sd in seeds:
            sd_key = f"seed_{sd}"
            # 1) 若为正式模式且清单已核验复用 Phase 1B seed=0，则直接核验挂接不重复训练
            if (not smoke) and sd == 0 and arm_key in (manifest.get("reused_phase1b_seed0") or {}):
                rmeta = copy.deepcopy(manifest["reused_phase1b_seed0"][arm_key])
                if sha256_file(rmeta["best_ckpt"]) != rmeta["best_ckpt_sha256"]:
                    raise RuntimeError(f"复用 {arm_key} seed=0 best.pt SHA256 失效")
                if sha256_file(rmeta["latest_ckpt"]) != rmeta["latest_ckpt_sha256"]:
                    raise RuntimeError(f"复用 {arm_key} seed=0 latest.pt SHA256 失效")
                arm_ledgers[arm_key][sd_key] = rmeta
                print(
                    f"[Phase3A] Reused verified Phase 1B {arm_key} seed=0 "
                    f"(best@{rmeta['best_selected_step']}, sha={rmeta['best_ckpt_sha256'][:12]}...)",
                    flush=True,
                )
                continue

            arm_root = out_root / "train" / arm_key
            run_id = f"{arm_key}_seed{sd}"
            expected_run_dir = arm_root / "TD3" / "pi1_finetune" / run_id / "closed" / f"seed_{sd}"
            done_marker = expected_run_dir / "phase3a_done.json"

            cfg = build_phase3a_training_config(
                arm_key,
                seed=sd,
                cfm_ckpt=cfm_p,
                val_suite_path=val_p,
                output_root=arm_root,
                device=dev,
                num_envs=num_envs,
                total_timesteps=total_timesteps,
                smoke=smoke,
            )
            tr_cfg = cfg["training"]
            exp_updates = _expected_critic_updates_exact(
                int(tr_cfg["total_timesteps"]),
                int(tr_cfg["learning_starts"]),
                int(cfg["algorithm"]["batch_size"]),
                int(tr_cfg["train_freq"]),
                int(tr_cfg["gradient_steps"]),
            )

            if done_marker.exists():
                if not resume:
                    raise RuntimeError(
                        f"已完成训练目录已存在且未传 --resume，严禁覆盖：{expected_run_dir}"
                    )
                dobj = json.loads(done_marker.read_text(encoding="utf-8"))
                _validate_completed_phase3a_run(
                    dobj,
                    expected_manifest_sha256=verified_sha,
                    expected_arm_key=arm_key,
                    expected_seed=sd,
                    expected_run_dir=expected_run_dir,
                    expected_cfg=cfg,
                    expected_pretrain_path=pretrain_p,
                    expected_total_timesteps=int(tr_cfg["total_timesteps"]),
                    expected_critic_updates=exp_updates,
                    expected_device=dev,
                    expected_runtime_fp=runtime_fp,
                )
                arm_ledgers[arm_key][sd_key] = dobj
                print(
                    f"[Phase3A] Resumed verified {arm_key} seed={sd} "
                    f"(best@{dobj['best_selected_step']}, sha={dobj['best_ckpt_sha256'][:12]}...)",
                    flush=True,
                )
                continue

            if expected_run_dir.exists():
                raise RuntimeError(
                    f"发现未完成残留训练目录（无 phase3a_done.json），请人工核查后清理：{expected_run_dir}"
                )

            print(
                f"\n[Phase3A] Training {arm_key} seed={sd} "
                f"(train_planner={PHASE3A_ARM_SPECS[arm_key]['train_planner']}, "
                f"val_planner=coevo_cfm, steps={cfg['training']['total_timesteps']}, num_envs={cfg['training']['num_envs']}) ...",
                flush=True,
            )
            t0 = time.perf_counter()
            run_dir = run_trainer(
                cfg,
                "closed",
                sd,
                run_id=run_id,
                device=dev,
                pretrained=str(pretrain_p),
            )
            wall_s = float(time.perf_counter() - t0)
            run_dir_p = Path(run_dir)
            best_p = run_dir_p / "models" / "best.pt"
            latest_p = run_dir_p / "models" / "latest.pt"
            tsum = json.loads((run_dir_p / "training_summary.json").read_text(encoding="utf-8"))
            acct = _inspect_trained_run_accounting(run_dir_p, best_p)
            val0_eps_p = run_dir_p / "evaluations" / "validation_000000000" / "episodes.json"
            v0 = json.loads(val0_eps_p.read_text(encoding="utf-8")) if val0_eps_p.exists() else []
            val0_strat = (v0[0].get("decision") or {}).get("strategy") if v0 else None
            dec_dir = run_dir_p / "decisions"
            train_dec_files = list(dec_dir.glob("train_*.json")) if dec_dir.exists() else []

            rec = {
                "reused_from_phase1b": False,
                "manifest_sha256": verified_sha,
                "arm_key": arm_key,
                "seed": int(sd),
                "runtime_device": dev,
                "run_dir": str(run_dir_p.resolve()),
                "best_ckpt": str(best_p.resolve()),
                "best_ckpt_sha256": sha256_file(best_p),
                "latest_ckpt": str(latest_p.resolve()),
                "latest_ckpt_sha256": sha256_file(latest_p),
                "best_selected_step": int(acct["best_selected_step"]),
                "best_critic_updates": int(acct["best_critic_updates"]),
                "new_training_steps": int(acct["actual_new_env_steps"]),
                "actual_critic_updates": int(acct["actual_critic_updates"]),
                "source_training_steps": int(acct["source_training_steps"]),
                "cumulative_training_steps": int(acct["cumulative_training_steps"]),
                "worker_seeds": [int(compute_worker_seed(sd, wi)) for wi in range(int(tr_cfg["num_envs"]))],
                "effective_train_decision_strategy": None if cfg["decision"] is None else cfg["decision"].get("strategy"),
                "effective_validation_decision_strategy": val0_strat,
                "num_train_decision_logs": len(train_dec_files),
                "reward_profile": copy.deepcopy(tsum["learning_reward"]),
                "training_completed": bool(acct["training_completed"]),
                "training_wall_seconds": wall_s,
                "runtime_env_fingerprint": runtime_fp,
            }
            # 初次落盘与 --resume 走完全同一校验函数
            _validate_completed_phase3a_run(
                rec,
                expected_manifest_sha256=verified_sha,
                expected_arm_key=arm_key,
                expected_seed=sd,
                expected_run_dir=expected_run_dir,
                expected_cfg=cfg,
                expected_pretrain_path=pretrain_p,
                expected_total_timesteps=int(tr_cfg["total_timesteps"]),
                expected_critic_updates=exp_updates,
                expected_device=dev,
                expected_runtime_fp=runtime_fp,
            )
            write_json(done_marker, rec)
            arm_ledgers[arm_key][sd_key] = rec

    report = {
        "benchmark": "coevo_v3_phase3a_multiseed_training",
        "inference_role": "multiseed_controller_training_only_zero_unseen_confirmation_touch",
        "manifest_sha256": verified_sha,
        "physics_version": ENV_PHYSICS_VERSION,
        "runtime_env_fingerprint": runtime_fp,
        "total_wall_seconds": float(time.perf_counter() - t_all0),
        "selector_adapter_off_local_check": manifest["selector_adapter_off_local_check"],
        "historical_phase1b_selector_replay_equivalence": manifest["historical_phase1b_selector_replay_equivalence"],
        "arm_ledgers": arm_ledgers,
    }
    rep_p = out_root / "phase3a_multiseed_report.json"
    write_json(rep_p, report)
    rep_sha = sha256_file(rep_p)
    (out_root / "phase3a_multiseed_report.sha256").write_text(f"{rep_sha}  {rep_p.name}\n", encoding="utf-8")
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CoEvo v3 Phase 3A 多训练种子与 Decision->Control 归因训练")
    parser.add_argument("--freeze-manifest", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--expected-manifest-sha256", default="")
    parser.add_argument("--out-dir", default=DEFAULT_PHASE3A_OUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    mp = project_path(args.out_dir) / "phase3a_multiseed_manifest.json"
    if args.freeze_manifest:
        mpath, msha = generate_and_freeze_phase3a_manifest(args.out_dir, smoke=args.smoke)
        print(f"[Phase3A] 冻结清单已生成：{mpath}", flush=True)
        print(f"[Phase3A] 独立 SHA256：{msha}", flush=True)
        return
    if args.run_all:
        if not args.expected_manifest_sha256:
            parser.error("--run-all 必须显式传入 --expected-manifest-sha256")
        rep = run_phase3a_multiseed_train(
            mp,
            expected_manifest_sha256=args.expected_manifest_sha256,
            out_dir=args.out_dir,
            device=args.device,
            resume=args.resume,
        )
        print(f"\n[Phase3A DONE] wall={rep['total_wall_seconds']:.1f}s", flush=True)
        for ak, seeds_map in rep["arm_ledgers"].items():
            for sk, rec in seeds_map.items():
                tag = "REUSED" if rec.get("reused_from_phase1b") else f"{rec['training_wall_seconds']:.0f}s"
                print(
                    f"  {ak:14s} {sk:6s} | train={str(rec['effective_train_decision_strategy']):9s} "
                    f"val={str(rec['effective_validation_decision_strategy']):9s} "
                    f"steps={rec['new_training_steps']:7d} upd={rec['actual_critic_updates']:6d} "
                    f"best@{rec['best_selected_step']:7d} sha={rec['best_ckpt_sha256'][:12]}... ({tag})",
                    flush=True,
                )
        return
    parser.error("请显式指定 --freeze-manifest 或 --run-all")


if __name__ == "__main__":
    main()
