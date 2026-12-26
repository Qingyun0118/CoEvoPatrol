"""全程实验 3（`exp/03-replay-from-start`，Arm P0）完整回归测试。

严格覆盖 experiments/CoEvoLoopExperiments.md §9.1–§9.4 全部要求：
  1. 共享文件逐字节一致校验（online_coevolution_from_start_v1.json 与 from_start_common.py 锁定哈希）及 P0 导出配置；
  2. D0 旧版二划分重建与同种子 485 固定锚点（与 R0 同哈希 fe9c0f8b/d840f509/4238228b）；
  3. 独立输入包白名单隔离（硬拒绝 shared_500k / D1 / F1 / nn_ecs / CFM_step0）；
  4. Actor-only 初始化（Actor/Actor_target 逐位一致、Critic 新建、空回放池、cost_basis="run_summary"）与 v000==F0；
  5. 预热期（step <= learning_starts）零 TD3 更新、允许登记漏报且开训后仅抽取仍未过期/未覆写的有效条目、
     非对齐快照保留 pending_updates 且不改变异步调度、跨中点连续无环境重建；
  6. 19 窗普通预算硬上限（targeted=0, retest=0）与逐 worker 版本暂存/生效核验；
  7. 端到端冒烟 train/eval/Drive 同步、非破坏 --resume、跨机器严格只读 aggregate（主对照统一 R0 − P0 方向、
     out_root/snapshots/seed_{s} 双路径快照存储读取、篡改/缺项负例）；
  8. colab_launcher.py 外置心跳目录嵌套拒绝与分离通过测试。
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import torch

from Baseline.TD3.agent import Agent
from Decision.coevo.models import JointFlowMatchingCapability
from Decision.coevo.selector import clear_model_cache
from Env.vec_env import compute_worker_seed
import experiments.coevo_benchmark.eval_ablation_suite as eval_ablation_mod
from experiments.coevo_benchmark.exp03_error_replay import ErrorReplayHook
from experiments.coevo_benchmark.from_start_common import (
    DEFAULT_FROM_START_ONLINE_COEVO_CONFIG_PATH,
    EXPECTED_D0_ANCHOR_ROW_COUNTS,
    EXPECTED_D0_ANCHOR_SHA256,
    EXPECTED_D0_TRAIN_EPISODES,
    EXPECTED_D0_TRAIN_ROWS,
    EXPECTED_D0_UNIQUE_EPISODES,
    EXPECTED_D0_VAL_EPISODES,
    EXPECTED_D0_VAL_ROWS,
    EXPECTED_FROM_START_MAX_SEED_SIM_STEPS,
    EXPECTED_FROM_START_TRIGGERS,
    REL_D0_DATASET,
    REL_F0_CKPT,
    REL_PRETRAIN_BASE_CKPT,
    REL_PRETRAIN_BASE_SUMMARY,
    REL_VAL_SUITE,
    compute_d0_anchor_splits_for_seeds,
    load_from_start_online_config,
    reconstruct_and_verify_d0_splits,
    verify_from_start_input_manifest_isolation,
)
from experiments.coevo_benchmark.input_migration import (
    RestrictedPathMapper,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
)
from experiments.coevo_benchmark.run_ablation_group_a import (
    _create_smoke_scenes,
    build_ablation_td3_config,
)
from experiments.coevo_benchmark.run_exp03_replay_from_start import run_exp03_from_start
from experiments.coevo_benchmark.train_capability import _transform_cost_raw
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, create_encoder, project_path
from trainer import train as run_trainer

LOCKED_ONLINE_FROM_START_SHA256 = "e23fd200212b24c71fe1a0a6af2ca5f55ca198f0db1878b71ec80ae64cb03d2e"
LOCKED_FROM_START_COMMON_SHA256 = "480c956be2511e696b9fb5ed3fc3c731bfffb8085971e7fd15863c6d9ddb8067"


def _make_synthetic_d0_and_matching_f0(
    d0_path: Path,
    f0_path: Path,
    *,
    seed: int = 0,
    n_episodes: int = 40,
    legs_per_ep: int = 4,
) -> tuple[str, str]:
    rng = np.random.default_rng(2000 + int(seed))
    uniq_eps = np.arange(500_000, 500_000 + n_episodes, dtype=np.int64)
    ep_ids = np.repeat(uniq_eps, legs_per_ep)
    n = len(ep_ids)
    ego = rng.normal(0.0, 0.4, size=(n, 26)).astype(np.float32)
    obs = rng.normal(0.0, 0.4, size=(n, 12, 11)).astype(np.float32)
    obs_mask = (rng.random((n, 12)) > 0.3).astype(np.float32)
    obs_mask[:, 0] = 1.0
    cost_raw = np.stack(
        [
            rng.uniform(20.0, 180.0, size=n),
            rng.uniform(10.0, 80.0, size=n),
            rng.uniform(10000.0, 100000.0, size=n),
            rng.uniform(0.0, 2.0, size=n),
            rng.uniform(0.0, 5.0, size=n),
        ],
        axis=1,
    ).astype(np.float32)
    y_coll = (rng.random(n) < 0.25).astype(np.float32)
    y_fail = (rng.random(n) < 0.15).astype(np.float32)
    dmg_delta = np.where(y_coll > 0.5, rng.uniform(0.05, 0.3, size=n), 0.0).astype(np.float32)
    arrival = rng.normal(0.0, 0.2, size=(n, 7)).astype(np.float32)
    traj_local = rng.normal(0.0, 0.2, size=(n, 32)).astype(np.float32)
    regime_id = np.full(n, 2, dtype=np.int32)

    d0_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        d0_path,
        ego=ego,
        obs=obs,
        obs_mask=obs_mask,
        cost_raw=cost_raw,
        y_coll=y_coll,
        y_fail=y_fail,
        dmg_delta=dmg_delta,
        arrival=arrival,
        traj_local=traj_local,
        regime_id=regime_id,
        episode_id=ep_ids,
    )

    perm = np.random.default_rng(0).permutation(uniq_eps)
    n_val = max(1, int(round(0.1 * len(uniq_eps))))
    train_ids = perm[n_val:]
    train_mask = np.isin(ep_ids, train_ids)
    ct = _transform_cost_raw(cost_raw[train_mask])
    norm_stats = {
        "cost_mean": ct.mean(axis=0).astype(np.float32).tolist(),
        "cost_std": np.maximum(ct.std(axis=0), 1e-3).astype(np.float32).tolist(),
    }

    torch.manual_seed(seed)
    model = JointFlowMatchingCapability(hidden_dim=128, flow_dim=256, num_blocks=2)
    model.coll_temperature.fill_(0.65)
    f0_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "coevo_cfm",
            "arch": {"hidden_dim": 128, "flow_dim": 256, "num_blocks": 2},
            "norm_stats": norm_stats,
            "round": 0,
            "metrics": {},
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        },
        f0_path,
    )
    return sha256_file(d0_path), sha256_file(f0_path)


def _make_fake_from_start_workspace(base: Path) -> dict[str, Path]:
    in_root = base / "inputs"
    in_root.mkdir(parents=True, exist_ok=True)
    d0_path = in_root / REL_D0_DATASET
    f0_path = in_root / REL_F0_CKPT
    _make_synthetic_d0_and_matching_f0(d0_path, f0_path, seed=42)

    smoke_sc = _create_smoke_scenes(in_root / "_smoke_scenes")
    val_src = Path(smoke_sc["val_suite_path"])
    val_dst = in_root / REL_VAL_SUITE
    val_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(val_src, val_dst)
    atomic_write_json(in_root / "_smoke_scene_bindings.json", smoke_sc["scene_bindings"])

    pt_ckpt = in_root / REL_PRETRAIN_BASE_CKPT
    pt_summary = in_root / REL_PRETRAIN_BASE_SUMMARY
    probe_env = build_env(make_dynamic_patrol_task(num_waypoints=4, max_steps=15), "closed")
    try:
        probe_enc = create_encoder(probe_env, {"profile": "local_goal"})
        probe_agent = Agent(probe_enc.state_dim, 2, {"batch_size": 8, "buffer_size": 2048}, "cpu", seed=77)
        pretrain_cfg = {"training": {"total_timesteps": 1000}}
        probe_agent.save(
            pt_ckpt,
            {
                "experiment": "pi1_direct",
                "seed": 0,
                "global_step": 800,
                "new_training_steps": 800,
                "cumulative_training_steps": 800,
                "training_budget_steps": 1000,
                "config": pretrain_cfg,
                "encoder": probe_enc.to_dict(),
            },
        )
        atomic_write_json(
            pt_summary,
            {
                "training_completed": True,
                "experiment": "pi1_direct",
                "seed": 0,
                "global_step": 1000,
                "new_training_steps": 1000,
                "cumulative_training_steps": 1000,
                "config": pretrain_cfg,
            },
        )
    finally:
        probe_env.close()

    files = []
    for p in sorted(in_root.rglob("*")):
        if p.is_file() and p.name != "input_manifest.json" and not p.name.startswith("_smoke"):
            rel = p.relative_to(in_root).as_posix()
            files.append({"relpath": rel, "bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    mf_path = base / "input_manifest.json"
    atomic_write_json(
        mf_path,
        {
            "schema_version": 1,
            "input_id": "test_from_start_inputs",
            "original_repo_root": str(in_root.resolve()),
            "files": files,
        },
    )
    atomic_write_text(mf_path.with_suffix(".sha256"), f"{sha256_file(mf_path)}  {mf_path.name}\n")
    return {
        "input_root": in_root,
        "input_manifest": mf_path,
        "pretrain_path": pt_ckpt,
        "pretrain_summary": pt_summary,
        "f0_path": f0_path,
        "d0_path": d0_path,
        "val_path": val_dst,
    }


def _clone_p0_out_as_synthetic_r0(p0_root: Path, r0_root: Path, *, seed: int = 0) -> None:
    """基于已完成冒烟 P0 产物构造结构严格合法的合成 R0 目录，用于 P0 侧单元测试（另附双分支真实产物互验）。"""
    shutil.copytree(p0_root, r0_root)
    if (r0_root / "reports").exists():
        shutil.rmtree(r0_root / "reports")
    cfg = json.loads((r0_root / "exp03_from_start_config.json").read_text(encoding="utf-8"))
    cfg["experiment_id"] = "exp02_regret_from_start"
    cfg["deploy_arm"] = "R0"
    r0_cfg_p = r0_root / "exp02_from_start_config.json"
    atomic_write_json(r0_cfg_p, cfg)
    r0_cfg_sha = sha256_file(r0_cfg_p)
    atomic_write_text(r0_root / "exp02_from_start_config.sha256", f"{r0_cfg_sha}  {r0_cfg_p.name}\n")

    mf = json.loads((r0_root / "exp03_from_start_manifest.json").read_text(encoding="utf-8"))
    mf["experiment_id"] = "exp02_regret_from_start"
    mf["deploy_arm"] = "R0"
    mf["config_sha256"] = r0_cfg_sha
    r0_mf_p = r0_root / "exp02_from_start_manifest.json"
    atomic_write_json(r0_mf_p, mf)
    r0_mf_sha = sha256_file(r0_mf_p)
    atomic_write_text(r0_root / "exp02_from_start_manifest.sha256", f"{r0_mf_sha}  {r0_mf_p.name}\n")
    for old_f in (
        "exp03_from_start_config.json",
        "exp03_from_start_config.sha256",
        "exp03_from_start_manifest.json",
        "exp03_from_start_manifest.sha256",
    ):
        (r0_root / old_f).unlink(missing_ok=True)

    src_b = r0_root / "train" / "branch_p0_1m" / "TD3" / "pi1_finetune" / f"branch_p0_1m_s{seed}" / "closed" / f"seed_{seed}"
    dst_b = r0_root / "train" / "branch_r0_1m" / "TD3" / "pi1_finetune" / f"branch_r0_1m_s{seed}" / "closed" / f"seed_{seed}"
    dst_b.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src_b), str(dst_b))
    shutil.rmtree(r0_root / "train" / "branch_p0_1m")

    done_obj = json.loads((dst_b / "branch_p0_done.json").read_text(encoding="utf-8"))
    done_obj["experiment_id"] = "exp02_regret_from_start"
    done_obj["deploy_arm"] = "R0"
    done_obj["manifest_sha256"] = r0_mf_sha
    done_obj["config_sha256"] = r0_cfg_sha
    atomic_write_json(dst_b / "branch_r0_done.json", done_obj)
    (dst_b / "branch_p0_done.json").unlink()

    for sroot in (dst_b / "snapshots", r0_root / "snapshots" / f"seed_{seed}"):
        if sroot.is_dir():
            for sd in sroot.iterdir():
                pf = sd / "coevolution_state" / "priority_index_state.pt"
                if pf.is_file():
                    shutil.copy2(pf, sd / "coevolution_state" / "curriculum_state.pt")

    src_e = r0_root / "eval" / "arm_P0" / f"seed_{seed}"
    dst_e = r0_root / "eval" / "arm_R0" / f"seed_{seed}"
    dst_e.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src_e), str(dst_e))
    shutil.rmtree(r0_root / "eval" / "arm_P0")

    em = json.loads((dst_e / "eval_meta.json").read_text(encoding="utf-8"))
    em["arm"] = "R0"
    em["manifest_sha256"] = r0_mf_sha
    atomic_write_json(dst_e / "eval_meta.json", em)

    bind = json.loads((dst_e / "arm_p0_eval_binding.json").read_text(encoding="utf-8"))
    bind["arm"] = "R0"
    bind["manifest_sha256"] = r0_mf_sha
    bind["config_sha256"] = r0_cfg_sha
    atomic_write_json(dst_e / "arm_r0_eval_binding.json", bind)
    (dst_e / "arm_p0_eval_binding.json").unlink()


class TestExp03ReplayFromStart(unittest.TestCase):
    def setUp(self) -> None:
        clear_model_cache()
        torch.set_num_threads(1)

    def test_shared_files_locked_sha256_and_p0_export_config(self) -> None:
        self.assertEqual(
            sha256_file(project_path(DEFAULT_FROM_START_ONLINE_COEVO_CONFIG_PATH)),
            LOCKED_ONLINE_FROM_START_SHA256,
        )
        self.assertEqual(
            sha256_file(project_path("experiments/coevo_benchmark/from_start_common.py")),
            LOCKED_FROM_START_COMMON_SHA256,
        )
        cfg_fs, sha_fs, _ = load_from_start_online_config()
        self.assertEqual(sha_fs, LOCKED_ONLINE_FROM_START_SHA256)
        self.assertEqual(cfg_fs["shared_online_capability"]["trigger_steps"], EXPECTED_FROM_START_TRIGGERS)
        self.assertEqual(
            cfg_fs["shared_online_capability"]["max_seed_sim_steps"], EXPECTED_FROM_START_MAX_SEED_SIM_STEPS
        )

        exp_out = run_exp03_from_start(mode="export_config")
        self.assertEqual(exp_out["experiment_id"], "exp03_replay_from_start")
        self.assertEqual(exp_out["online_coevolution_config_sha256"], sha_fs)
        hp = exp_out["config"]["hyperparams"]
        self.assertEqual(hp["start_step"], 0)
        self.assertEqual(hp["total_steps"], 1_000_000)
        self.assertEqual(hp["learning_starts"], 25_000)
        self.assertEqual(hp["transfer_mode"], "actor_only")
        self.assertIsNone(hp["resume_from_checkpoint"])
        self.assertEqual(hp["env_base_seed_rule"], "seed")
        self.assertEqual(hp["expected_50k_critic_updates"], 12_500)
        self.assertEqual(hp["expected_500k_critic_updates"], 237_500)
        self.assertEqual(hp["expected_total_critic_updates"], 487_500)
        self.assertEqual(hp["max_seed_sim_steps"], 95_000)
        self.assertEqual(hp["targeted_budget_cap"], 0)
        self.assertEqual(hp["max_index_entries"], 10_000)
        self.assertEqual(hp["expiry_main_steps"], 50_000)
        self.assertEqual(hp["pre_event_context_steps"], 15)
        self.assertEqual(hp["max_priority_per_512_batch"], 51)
        self.assertFalse(hp["worker_record_regret"])
        self.assertFalse(hp["eval_record_regret"])
        self.assertEqual(exp_out["config_sha256"], run_exp03_from_start(mode="export_config")["config_sha256"])

    def test_d0_split_reconstruction_and_anchor_parity_on_real_assets(self) -> None:
        d0_real = project_path(REL_D0_DATASET)
        f0_real = project_path(REL_F0_CKPT)
        if not (d0_real.is_file() and f0_real.is_file()):
            self.skipTest("本地缺少真实 D0/F0 资产，跳过真实资产精确校验")
        online_cfg, _, _ = load_from_start_online_config()
        pack = reconstruct_and_verify_d0_splits(d0_real, f0_real, smoke=False)
        sp = pack["splits_payload"]
        self.assertEqual(pack["splits_sha256"], "507b39921a4f552d2b32acabd3050098f5ff3bcc1d74475258b99c837cec71ee")
        self.assertEqual(sp["unique_episode_count"], EXPECTED_D0_UNIQUE_EPISODES)
        self.assertEqual(sp["val_eval_episode_count"], EXPECTED_D0_VAL_EPISODES)
        self.assertEqual(sp["val_eval_row_count"], EXPECTED_D0_VAL_ROWS)
        self.assertEqual(sp["train_episode_count"], EXPECTED_D0_TRAIN_EPISODES)
        self.assertEqual(sp["train_row_count"], EXPECTED_D0_TRAIN_ROWS)
        self.assertTrue(sp["norm_stats_verified_against_f0"])
        self.assertLessEqual(pack["norm_stats_diagnostics"]["cost_mean_max_abs_diff"], 1e-6)
        self.assertLessEqual(pack["norm_stats_diagnostics"]["cost_std_max_abs_diff"], 1e-6)

        anchors = compute_d0_anchor_splits_for_seeds(d0_real, sp, [0, 1, 2], online_cfg=online_cfg, smoke=False)
        for s in (0, 1, 2):
            self.assertEqual(anchors[s]["anchor_row_count"], EXPECTED_D0_ANCHOR_ROW_COUNTS[s])
            self.assertEqual(anchors[s]["anchor_episode_ids_sha256"], EXPECTED_D0_ANCHOR_SHA256[s])

    def test_input_manifest_isolation_rejects_forbidden_assets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "in"
            root.mkdir()
            for bad_rel in (
                "Results/coevo_experiments/ablation_wosafestep/train/shared_500k/models/latest.pt",
                "Results/coevo_experiments/ablation_wosafestep/midpoint_f1/seed_0/d1_s0_24k.npz",
                "Results/coevo_experiments/ablation_wosafestep/midpoint_f1/seed_0/f1_s0.pt",
                "Results/coevo_experiments/fair_v2/train/nn_ecs/seed_0/latest.pt",
                "Results/coevo_experiments/fair_v2/models/CFM_step0.pt",
            ):
                p = root / bad_rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"dummy")
                mapper = RestrictedPathMapper(
                    original_root=str(root.resolve()),
                    mapped_root=root.resolve(),
                    file_hashes={bad_rel: sha256_file(p)},
                    file_bytes={bad_rel: 5},
                )
                with self.assertRaises(RuntimeError):
                    verify_from_start_input_manifest_isolation(mapper)

    def test_start_smoke_actor_only_init_empty_buffer_cost_basis_and_v000_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_from_start_workspace(base)
            out_dir = base / "out_start_smoke"
            rep = run_exp03_from_start(
                mode="start_smoke",
                input_root=ws["input_root"],
                input_manifest=ws["input_manifest"],
                output_root=out_dir,
                seeds=[0],
                device="cpu",
                smoke=True,
            )
            s0 = rep["per_seed"]["0"]
            self.assertEqual(s0["actor_init_max_abs_diff"], 0.0)
            self.assertEqual(s0["actor_target_init_max_abs_diff"], 0.0)
            self.assertGreater(s0["critic_fresh_vs_pretrain_max_abs_diff"], 0.0)
            self.assertEqual(s0["initial_buffer_size"], 0)
            self.assertEqual(s0["initial_update_count"], 0)
            self.assertEqual(s0["source_checkpoint"]["transfer_mode"], "actor_only")
            self.assertEqual(s0["source_checkpoint"]["transferred_components"], ["actor"])
            self.assertEqual(s0["source_checkpoint"]["cost_basis"], "run_summary")
            self.assertEqual(s0["source_checkpoint"]["training_steps"], 1000)
            self.assertTrue(s0["d0_splits_summary"]["norm_stats_verified_against_f0"])
            self.assertGreater(len(s0["v000_f0_parity_checks"]), 0)
            for chk in s0["v000_f0_parity_checks"]:
                self.assertLessEqual(chk["v0_f0_ucb_abs_diff"], 1e-6)

    def test_warmup_miss_registration_expiry_and_snapshot_pending_equivalence(self) -> None:
        """验证 §9.1：预热期可登记漏报、开训后仅抽取仍有效条目，且非对齐快照保留 pending_updates 不改异步调度。"""
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_from_start_workspace(base)
            online_cfg, _, _ = load_from_start_online_config()
            d0_sp = base / "d0_f0_splits.json"
            reconstruct_and_verify_d0_splits(ws["d0_path"], ws["f0_path"], output_splits_path=d0_sp, smoke=True)

            # Part A：验证预热期登记的两条漏报中，过期条目在开训后被清理绝不被采样，有效条目被正确采样
            probe_env = build_env(make_dynamic_patrol_task(num_waypoints=4, max_steps=15), "closed")
            try:
                enc = create_encoder(probe_env, {"profile": "local_goal"})
                agent = Agent(enc.state_dim, 2, {"batch_size": 10, "buffer_size": 128}, "cpu", seed=0)
            finally:
                probe_env.close()

            hook_u = ErrorReplayHook(
                seed=0,
                f0_path=ws["f0_path"],
                d1_npz_path=ws["d0_path"],
                splits_json_path=d0_sp,
                online_cfg=online_cfg,
                device="cpu",
                expiry_main_steps_override=20,
                pre_event_context_steps_override=2,
                max_index_entries_override=64,
            )
            dummy_s = np.zeros((enc.state_dim,), dtype=np.float32)
            dummy_a = np.zeros((2,), dtype=np.float32)

            # 预热期步 1..15：步 2 登记一条早期漏报（将在 step=25 时过期：25 - 2 >= 20），步 12 登记一条新鲜漏报（仍有效）
            for st in range(1, 16):
                slot, gen = agent.observe(
                    {"state": dummy_s, "action": dummy_a, "reward": 0.0, "next_state": dummy_s, "terminated": False, "truncated": False}
                )
                leg_ev = None
                step_coll = False
                if st in (2, 12):
                    step_coll = True
                    leg_ev = {
                        "worker_id": 0,
                        "episode_idx": st,
                        "target_index": 0,
                        "had_collision": True,
                        "damage_delta": 0.1,
                        "started_with_pred": {
                            "target_index": 0,
                            "p_coll_mean": 0.05,
                            "p_coll_ucb": 0.10,
                            "dmg_ucb": 0.10,
                            "feasible": True,
                            "predictor_version": 0,
                        },
                    }
                hook_u.on_transition(
                    global_step=st,
                    worker_id=0,
                    slot=slot,
                    generation=gen,
                    prev_state=dummy_s,
                    action=dummy_a,
                    reward=0.0,
                    next_state=dummy_s,
                    terminated=False,
                    truncated=False,
                    step_meta={
                        "episode_idx": st,
                        "prev_target_index": 0,
                        "step_collision": step_coll,
                        "step_damage": 0.1 if step_coll else 0.0,
                        "leg_completed_event": leg_ev,
                    },
                    is_exploration_action=True,
                )
            # 预热期间不做梯度更新，但两条漏报已入池
            self.assertEqual(agent.update_count, 0)
            self.assertEqual(hook_u.valid_pool_size, 2)

            # 开训步 step=25：早期步 2 的条目已过期（25-2=23>=20）必被淘汰，仅余步 12 的有效条目被采样
            hook_u.update_agent(agent, current_step=25)
            self.assertEqual(agent.update_count, 1)
            self.assertEqual(hook_u.valid_pool_size, 1)
            self.assertEqual(hook_u._total_invalidated_expired, 1)
            self.assertEqual(hook_u._td3_updates_with_priority, 1)
            self.assertEqual(hook_u._entries[0]["created_step"], 12)

            # Part B：完整 trainer 短训对比快照开 vs 关（非验证对齐步 24/48/72），验证跨中点连续与异步调度逐位等价
            run_dirs: dict[str, Path] = {}
            for label, snap_every in (("no_snap", None), ("with_snap", 24)):
                cfg = build_ablation_td3_config(
                    stage_label=f"p0_cont_{label}",
                    seed=0,
                    cfm_ckpt=ws["f0_path"],
                    val_suite_path=ws["val_path"],
                    output_root=base / f"run_{label}",
                    total_timesteps=96,
                    device="cpu",
                    num_envs=2,
                    env_seed_override=None,
                    smoke=True,
                )
                cfg["algorithm"]["batch_size"] = 8
                cfg["training"]["learning_starts"] = 16
                cfg["evaluation"]["frequency"] = 40
                cfg["decision"]["record_regret"] = False

                hook_tr = ErrorReplayHook(
                    seed=0,
                    f0_path=ws["f0_path"],
                    d1_npz_path=ws["d0_path"],
                    splits_json_path=d0_sp,
                    online_cfg=online_cfg,
                    device="cpu",
                    trigger_steps_override=[24, 48, 72],
                    window_sim_step_budget_override=50,
                    max_updates_per_window_override=4,
                    max_rollout_steps_per_leg_override=12,
                    max_index_entries_override=128,
                    expiry_main_steps_override=40,
                    pre_event_context_steps_override=5,
                    snapshot_sample_every_override=1,
                )
                rdir = run_trainer(
                    cfg,
                    "closed",
                    0,
                    run_id=f"p0_cont_{label}",
                    device="cpu",
                    pretrained=ws["pretrain_path"],
                    save_resume_state=False,
                    resume_from=None,
                    diagnostic_snapshot_every=snap_every,
                    coevolution_hook=hook_tr,
                )
                run_dirs[label] = rdir

                tsum = json.loads((rdir / "training_summary.json").read_text(encoding="utf-8"))
                self.assertIsNone(tsum.get("resume_source"))
                self.assertEqual(tsum["source_checkpoint"]["transfer_mode"], "actor_only")
                self.assertEqual(
                    [int(w["worker_seed"]) for w in tsum["worker_provenance"]],
                    [compute_worker_seed(0, 0), compute_worker_seed(0, 1)],
                )
                latest_obj = torch.load(rdir / "models" / "latest.pt", map_location="cpu", weights_only=True)
                self.assertEqual(int(latest_obj["update_count"]), 40)
                coev = json.loads((rdir / "coevolution_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(coev["windows_executed"], 3)
                self.assertEqual(int(coev["sim_steps"]["targeted_used"]), 0)
                self.assertEqual(int(coev["sim_steps"]["retest_used"]), 0)
                self.assertLessEqual(int(coev["sim_steps"]["total_used"]), 150)

            snap72_mf = json.loads(
                (run_dirs["with_snap"] / "snapshots" / "step_000000072" / "snapshot_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(int(snap72_mf["pending_updates"]), 1)
            self.assertEqual(int(snap72_mf["update_count"]) + int(snap72_mf["pending_updates"]), 28)
            self.assertIsNone(snap72_mf["fallback_restart_anchor"])

            a_no = torch.load(run_dirs["no_snap"] / "models" / "latest.pt", map_location="cpu", weights_only=True)["actor"]
            a_sn = torch.load(run_dirs["with_snap"] / "models" / "latest.pt", map_location="cpu", weights_only=True)["actor"]
            for k in a_no.keys():
                self.assertEqual(float((a_no[k] - a_sn[k]).abs().max().item()), 0.0)

    def test_19_window_ordinary_budget_cap_zero_targeted_and_worker_activation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_from_start_workspace(base)
            online_cfg, _, _ = load_from_start_online_config()
            d0_sp = base / "d0_f0_splits.json"
            reconstruct_and_verify_d0_splits(ws["d0_path"], ws["f0_path"], output_splits_path=d0_sp, smoke=True)

            triggers_19 = [4 * i for i in range(1, 20)]
            cfg = build_ablation_td3_config(
                stage_label="p0_19win_cap",
                seed=0,
                cfm_ckpt=ws["f0_path"],
                val_suite_path=ws["val_path"],
                output_root=base / "out_19w",
                total_timesteps=80,
                device="cpu",
                num_envs=2,
                env_seed_override=None,
                smoke=True,
            )
            cfg["algorithm"]["batch_size"] = 8
            cfg["training"]["learning_starts"] = 16
            cfg["evaluation"]["frequency"] = 40
            cfg["decision"]["record_regret"] = False

            hook = ErrorReplayHook(
                seed=0,
                f0_path=ws["f0_path"],
                d1_npz_path=ws["d0_path"],
                splits_json_path=d0_sp,
                online_cfg=online_cfg,
                device="cpu",
                trigger_steps_override=triggers_19,
                window_sim_step_budget_override=20,
                max_updates_per_window_override=2,
                max_rollout_steps_per_leg_override=8,
                max_index_entries_override=64,
                expiry_main_steps_override=40,
                pre_event_context_steps_override=5,
                snapshot_sample_every_override=1,
            )
            rdir = run_trainer(
                cfg,
                "closed",
                0,
                run_id="p0_19win_cap",
                device="cpu",
                pretrained=ws["pretrain_path"],
                save_resume_state=False,
                resume_from=None,
                coevolution_hook=hook,
            )
            coev = json.loads((rdir / "coevolution_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(coev["expected_windows"], 19)
            self.assertEqual(coev["windows_executed"], 19)
            self.assertEqual(int(coev["sim_steps"]["max_seed_budget"]), 380)
            self.assertEqual(int(coev["sim_steps"]["targeted_used"]), 0)
            self.assertEqual(int(coev["sim_steps"]["retest_used"]), 0)
            self.assertEqual(int(coev["sim_steps"]["total_used"]), int(coev["sim_steps"]["ordinary_used"]))
            self.assertLessEqual(int(coev["sim_steps"]["total_used"]), 380)
            act = coev["activation_diagnostics"]
            self.assertTrue(act["windows_complete"])
            self.assertTrue(act["all_workers_staged_all_published"])

    def test_end_to_end_p0_smoke_resume_drive_and_cross_root_readonly_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_from_start_workspace(base)
            out_root = base / "p0_out"
            drive_root = base / "drive_p0"

            rep_all = run_exp03_from_start(
                mode="all",
                input_root=ws["input_root"],
                input_manifest=ws["input_manifest"],
                output_root=out_root,
                run_id="p0_smoke_run1",
                seeds=[0],
                device="cpu",
                drive_sync_dir=drive_root,
                smoke=True,
            )
            self.assertEqual(rep_all["experiment_id"], "exp03_replay_from_start")
            self.assertEqual(rep_all["deploy_arm"], "P0")
            self.assertIn("P0", rep_all["arms_summary"])
            self.assertIn("P0", rep_all["unseen_miss_diagnostics"])

            for name in (
                "exp03_from_start_config.json",
                "exp03_from_start_config.sha256",
                "exp03_from_start_manifest.json",
                "exp03_from_start_manifest.sha256",
                "d0_f0_splits.json",
            ):
                self.assertTrue((drive_root / name).is_file(), f"Drive 顶层缺少 {name}")
            self.assertTrue((drive_root / "snapshots" / "seed_0" / "step_000000032").is_dir())
            drive_branch = (
                drive_root / "train" / "branch_p0_1m" / "TD3" / "pi1_finetune"
                / "branch_p0_1m_s0" / "closed" / "seed_0"
            )
            self.assertTrue((drive_branch / "branch_p0_done.json").is_file())
            self.assertFalse((drive_branch / "snapshots").exists())

            # 非破坏 --resume 保护
            with self.assertRaises(FileExistsError):
                run_exp03_from_start(
                    mode="train",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=out_root,
                    seeds=[0],
                    device="cpu",
                    resume=False,
                    smoke=True,
                )
            with mock.patch("experiments.coevo_benchmark.run_exp03_replay_from_start.run_trainer", side_effect=AssertionError("不应重训")):
                rep_res = run_exp03_from_start(
                    mode="train",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=out_root,
                    run_id="p0_smoke_resume_chk",
                    seeds=[0],
                    device="cpu",
                    resume=True,
                    smoke=True,
                )
                self.assertEqual(rep_res["seed_ledgers"]["0"]["branch_p0_1m"]["actual_critic_updates"], 40)

            with self.assertRaises(FileNotFoundError):
                run_exp03_from_start(
                    mode="train",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=base / "missing_manifest_dir",
                    seeds=[0],
                    device="cpu",
                    resume=True,
                    smoke=True,
                )

            # 异机换根复制（Drive 布局：snapshots 位于 out_root/snapshots/seed_0/）
            migrated_in = base / "machine_b_inputs"
            migrated_p0 = base / "machine_b_p0"
            shutil.copytree(ws["input_root"], migrated_in)
            shutil.copytree(drive_root, migrated_p0)
            sb_p = migrated_in / "_smoke_scene_bindings.json"
            sb_obj = json.loads(sb_p.read_text(encoding="utf-8"))
            old_pref = str(ws["input_root"].resolve())
            new_pref = str(migrated_in.resolve())
            sb_obj["iid_confirm_320"]["path"] = sb_obj["iid_confirm_320"]["path"].replace(old_pref, new_pref)
            for tr in sb_obj["continual_dynamic"]["tracks"]:
                tr["path"] = tr["path"].replace(old_pref, new_pref)
            atomic_write_json(sb_p, sb_obj)

            migrated_r0 = base / "machine_b_r0"
            _clone_p0_out_as_synthetic_r0(migrated_p0, migrated_r0, seed=0)

            with (
                mock.patch.object(eval_ablation_mod, "evaluate_arm_seed", side_effect=AssertionError("aggregate 不得评估")),
                mock.patch.object(eval_ablation_mod, "load_checkpoint", side_effect=AssertionError("aggregate 不得加载权重")),
            ):
                rep_agg = run_exp03_from_start(
                    mode="aggregate",
                    input_root=migrated_in,
                    input_manifest=ws["input_manifest"],
                    output_root=migrated_p0,
                    run_id="p0_agg_cross_machine",
                    seeds=[0],
                    device="cpu",
                    local_exp02_from_start_root=migrated_r0,
                    smoke=True,
                )
            # 确认主对照统一 R0 − P0 方向
            self.assertIn("R0_minus_P0", rep_agg["paired_comparisons"])
            self.assertEqual(rep_agg["paired_comparisons"]["R0_minus_P0"]["pair"], "R0 - P0")
            self.assertEqual(rep_agg["paired_comparisons"]["R0_minus_P0"]["first"], "R0")
            self.assertEqual(rep_agg["paired_comparisons"]["R0_minus_P0"]["second"], "P0")
            self.assertIn("R0_minus_P0", rep_agg["paired_unseen_miss_deltas"])
            self.assertIn("R0_minus_P0_deltas", rep_agg["overhead_comparison"])
            self.assertIn("R0_minus_P0", rep_agg["interpretation_boundaries"])

            p0_st = rep_agg["overhead_comparison"]["P0"]["seed_0"]["storage_overhead_bytes"]
            self.assertEqual(p0_st["latest_snapshot_state_source"], "out_root_snapshots")
            self.assertGreater(int(p0_st["latest_snapshot_state_file_bytes"]), 0)
            self.assertGreater(int(p0_st["priority_index_arrays_estimated_bytes"]), 0)

            # 负例：篡改 R0 锚点哈希或缺失 P0 eval_meta 必报错且不触发推理
            bad_r0_done = (
                migrated_r0 / "train" / "branch_r0_1m" / "TD3" / "pi1_finetune"
                / "branch_r0_1m_s0" / "closed" / "seed_0" / "branch_r0_done.json"
            )
            orig_txt = bad_r0_done.read_text(encoding="utf-8")
            try:
                bad_obj = json.loads(orig_txt)
                bad_obj["anchor_episode_ids_sha256"] = "0" * 64
                atomic_write_json(bad_r0_done, bad_obj)
                with self.assertRaises(RuntimeError):
                    run_exp03_from_start(
                        mode="aggregate",
                        input_root=migrated_in,
                        input_manifest=ws["input_manifest"],
                        output_root=migrated_p0,
                        run_id="p0_agg_bad_anchor",
                        seeds=[0],
                        device="cpu",
                        local_exp02_from_start_root=migrated_r0,
                        smoke=True,
                    )
            finally:
                bad_r0_done.write_text(orig_txt, encoding="utf-8")

            ev_meta_p = migrated_p0 / "eval" / "arm_P0" / "seed_0" / "eval_meta.json"
            ev_bak = migrated_p0 / "eval_meta.json.bak"
            shutil.move(str(ev_meta_p), str(ev_bak))
            try:
                with (
                    mock.patch.object(eval_ablation_mod, "evaluate_arm_seed", side_effect=AssertionError("不得补算")),
                    self.assertRaises(FileNotFoundError),
                ):
                    run_exp03_from_start(
                        mode="aggregate",
                        input_root=migrated_in,
                        input_manifest=ws["input_manifest"],
                        output_root=migrated_p0,
                        run_id="p0_agg_missing_eval",
                        seeds=[0],
                        device="cpu",
                        smoke=True,
                    )
            finally:
                shutil.move(str(ev_bak), str(ev_meta_p))

    def test_colab_launcher_nested_status_reject_and_separated_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_from_start_workspace(base)

            def _wait_launch(run_dir: Path, timeout_s: float = 60.0) -> dict:
                deadline = time.time() + timeout_s
                while time.time() < deadline:
                    st_res = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "experiments.coevo_benchmark.colab_launcher",
                            "status",
                            "--run-dir",
                            str(run_dir),
                        ],
                        cwd=str(project_path(".")),
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    st = json.loads(st_res.stdout)
                    if not st.get("alive") and st.get("exit_code") is not None:
                        return st
                    time.sleep(0.5)
                raise TimeoutError(f"colab_launcher 子进程超时未退出：{run_dir}")

            # 1) 嵌套心跳目录必被拒
            drive_bad = base / "drive_bad"
            nested_status = drive_bad / "status"
            nested_status.mkdir(parents=True, exist_ok=True)
            (nested_status / "heartbeat.json").write_text("{}\n", encoding="utf-8")
            launch_bad_dir = base / "launch_bad"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.coevo_benchmark.colab_launcher",
                    "launch",
                    "--run-dir",
                    str(launch_bad_dir),
                    "--run-id",
                    "p0_nested_bad",
                    "--drive-status-dir",
                    str(nested_status),
                    "--sync-interval-s",
                    "2",
                    "--",
                    sys.executable,
                    "-m",
                    "experiments.coevo_benchmark.run_exp03_replay_from_start",
                    "--mode",
                    "all",
                    "--smoke",
                    "--device",
                    "cpu",
                    "--seeds",
                    "0",
                    "--input-root",
                    str(ws["input_root"]),
                    "--input-manifest",
                    str(ws["input_manifest"]),
                    "--output-root",
                    str(base / "out_nested_bad"),
                    "--drive-sync-dir",
                    str(drive_bad),
                    "--run-id",
                    "p0_nested_bad",
                ],
                cwd=str(project_path(".")),
                capture_output=True,
                text=True,
                check=True,
            )
            st_bad = _wait_launch(launch_bad_dir)
            self.assertNotEqual(st_bad["exit_code"], 0)

            # 2) 外置分离心跳目录正常通过
            drive_ok = base / "drive_ok"
            sep_status = base / "live_status" / "p0_sep_ok"
            launch_ok_dir = base / "launch_ok"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.coevo_benchmark.colab_launcher",
                    "launch",
                    "--run-dir",
                    str(launch_ok_dir),
                    "--run-id",
                    "p0_sep_ok",
                    "--drive-status-dir",
                    str(sep_status),
                    "--sync-interval-s",
                    "2",
                    "--",
                    sys.executable,
                    "-m",
                    "experiments.coevo_benchmark.run_exp03_replay_from_start",
                    "--mode",
                    "all",
                    "--smoke",
                    "--device",
                    "cpu",
                    "--seeds",
                    "0",
                    "--input-root",
                    str(ws["input_root"]),
                    "--input-manifest",
                    str(ws["input_manifest"]),
                    "--output-root",
                    str(base / "out_sep_ok"),
                    "--drive-sync-dir",
                    str(drive_ok),
                    "--run-id",
                    "p0_sep_ok",
                ],
                cwd=str(project_path(".")),
                capture_output=True,
                text=True,
                check=True,
            )
            st_ok = _wait_launch(launch_ok_dir)
            self.assertEqual(st_ok["exit_code"], 0, f"st_ok={st_ok}")
            self.assertTrue((sep_status / "heartbeat.json").is_file())
            self.assertTrue((drive_ok / "exp03_from_start_manifest.json").is_file())
            self.assertTrue((drive_ok / "d0_f0_splits.json").is_file())


if __name__ == "__main__":
    unittest.main()
