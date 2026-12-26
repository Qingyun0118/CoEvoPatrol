"""全程实验 2（`exp/02-regret-from-start`，Arm R0）与共享 from-start 模块的完整回归测试。

严格覆盖 experiments/CoEvoLoopExperiments.md §9.1–§9.4 全部要求：
  1. online_coevolution_from_start_v1.json 19 窗日程、95k 预算上限及与原配置参数一致性；
  2. D0 旧版二划分重建（5,389 → 539 val_eval / 4,850 train）、F0 norm_stats 误差为 0 与同种子 485 锚点隔离；
  3. 独立输入包白名单隔离（硬拒绝 shared_500k / D1 / F1 / nn_ecs / CFM_step0）；
  4. Actor-only 初始化（Actor/Actor_target 逐位一致、Critic 新建、空回放池、cost_basis="run_summary"）与 v000==F0；
  5. 预热期零更新、非验证对齐快照保留 pending_updates 且不改变异步调度、跨中点连续无环境重建；
  6. 19 窗预算上限与逐 worker 版本暂存/生效核验；
  7. 端到端冒烟 train/eval/Drive 同步、非破坏 --resume、跨机器严格只读 aggregate（含 R0−P0/R0−R/R0−F、
     out_root/snapshots/seed_{s} 双路径存储采集、篡改/缺项负例）；
  8. colab_launcher.py 外置心跳目录嵌套拒绝与分离通过测试。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from Baseline.TD3.agent import Agent
from Decision.coevo.models import JointFlowMatchingCapability
from Decision.coevo.selector import clear_model_cache
from Env.vec_env import compute_worker_seed
import experiments.coevo_benchmark.eval_ablation_suite as eval_ablation_mod
from experiments.coevo_benchmark.exp02_regret_curriculum import RegretCurriculumHook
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
from experiments.coevo_benchmark.online_capability import load_online_coevolution_config
from experiments.coevo_benchmark.run_ablation_group_a import (
    _create_smoke_scenes,
    build_ablation_td3_config,
)
from experiments.coevo_benchmark.run_exp02_regret_from_start import run_exp02_from_start
from experiments.coevo_benchmark.train_capability import _transform_cost_raw
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, create_encoder, project_path
from trainer import train as run_trainer


def _make_synthetic_d0_and_matching_f0(
    d0_path: Path,
    f0_path: Path,
    *,
    seed: int = 0,
    n_episodes: int = 40,
    legs_per_ep: int = 4,
) -> tuple[str, str]:
    """构造带精确匹配 norm_stats 的合成 D0 与 F0，用于全链路与负例单测。"""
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

    # 按 §9.2 规则计算严格匹配的 norm_stats 写入合成 F0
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
    """构造无任何 shared_500k / D1 / F1 的纯净全程输入工作区与受限输入清单。"""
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

    # 构造合法的 Stage 1 pi1_direct pretrain_base/models/best.pt + 同目录 training_summary.json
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


def _clone_r0_out_as_synthetic_p0(r0_root: Path, p0_root: Path, *, seed: int = 0) -> None:
    """基于已完成冒烟 R0 产物构造结构严格合法的合成 P0 目录，用于跨臂只读 aggregate（R0 − P0）测试。"""
    shutil.copytree(r0_root, p0_root)
    # 清理 R0 专属报告/清单，改写为 P0 契约
    if (p0_root / "reports").exists():
        shutil.rmtree(p0_root / "reports")
    r0_cfg_p = p0_root / "exp02_from_start_config.json"
    r0_mf_p = p0_root / "exp02_from_start_manifest.json"
    cfg = json.loads(r0_cfg_p.read_text(encoding="utf-8"))
    cfg["experiment_id"] = "exp03_replay_from_start"
    cfg["deploy_arm"] = "P0"
    p0_cfg_p = p0_root / "exp03_from_start_config.json"
    atomic_write_json(p0_cfg_p, cfg)
    p0_cfg_sha = sha256_file(p0_cfg_p)
    atomic_write_text(p0_root / "exp03_from_start_config.sha256", f"{p0_cfg_sha}  {p0_cfg_p.name}\n")

    mf = json.loads(r0_mf_p.read_text(encoding="utf-8"))
    mf["experiment_id"] = "exp03_replay_from_start"
    mf["deploy_arm"] = "P0"
    mf["config_sha256"] = p0_cfg_sha
    p0_mf_p = p0_root / "exp03_from_start_manifest.json"
    atomic_write_json(p0_mf_p, mf)
    p0_mf_sha = sha256_file(p0_mf_p)
    atomic_write_text(p0_root / "exp03_from_start_manifest.sha256", f"{p0_mf_sha}  {p0_mf_p.name}\n")
    for old_f in (
        "exp02_from_start_config.json",
        "exp02_from_start_config.sha256",
        "exp02_from_start_manifest.json",
        "exp02_from_start_manifest.sha256",
    ):
        (p0_root / old_f).unlink(missing_ok=True)

    # 重命名训练目录为 branch_p0_1m 与 branch_p0_done.json
    src_b = p0_root / "train" / "branch_r0_1m" / "TD3" / "pi1_finetune" / f"branch_r0_1m_s{seed}" / "closed" / f"seed_{seed}"
    dst_b = p0_root / "train" / "branch_p0_1m" / "TD3" / "pi1_finetune" / f"branch_p0_1m_s{seed}" / "closed" / f"seed_{seed}"
    dst_b.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src_b), str(dst_b))
    shutil.rmtree(p0_root / "train" / "branch_r0_1m")

    done_obj = json.loads((dst_b / "branch_r0_done.json").read_text(encoding="utf-8"))
    done_obj["experiment_id"] = "exp03_replay_from_start"
    done_obj["deploy_arm"] = "P0"
    done_obj["manifest_sha256"] = p0_mf_sha
    done_obj["config_sha256"] = p0_cfg_sha
    done_obj["storage_overhead_bytes"]["priority_index_arrays_estimated_bytes"] = 4096
    atomic_write_json(dst_b / "branch_p0_done.json", done_obj)
    (dst_b / "branch_r0_done.json").unlink()

    # 将快照状态文件名改写为 priority_index_state.pt（验证双路径快照读取）
    for sroot in (dst_b / "snapshots", p0_root / "snapshots" / f"seed_{seed}"):
        if sroot.is_dir():
            for sd in sroot.iterdir():
                cf = sd / "coevolution_state" / "curriculum_state.pt"
                if cf.is_file():
                    shutil.copy2(cf, sd / "coevolution_state" / "priority_index_state.pt")

    # 重命名评估目录为 eval/arm_P0/seed_{s}
    src_e = p0_root / "eval" / "arm_R0" / f"seed_{seed}"
    dst_e = p0_root / "eval" / "arm_P0" / f"seed_{seed}"
    dst_e.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src_e), str(dst_e))
    shutil.rmtree(p0_root / "eval" / "arm_R0")

    em = json.loads((dst_e / "eval_meta.json").read_text(encoding="utf-8"))
    em["arm"] = "P0"
    em["manifest_sha256"] = p0_mf_sha
    atomic_write_json(dst_e / "eval_meta.json", em)

    bind = json.loads((dst_e / "arm_r0_eval_binding.json").read_text(encoding="utf-8"))
    bind["arm"] = "P0"
    bind["manifest_sha256"] = p0_mf_sha
    bind["config_sha256"] = p0_cfg_sha
    atomic_write_json(dst_e / "arm_p0_eval_binding.json", bind)
    (dst_e / "arm_r0_eval_binding.json").unlink()


class TestExp02RegretFromStart(unittest.TestCase):
    def setUp(self) -> None:
        clear_model_cache()
        torch.set_num_threads(1)

    def test_online_config_from_start_v1_schema_and_export_config(self) -> None:
        cfg_fs, sha_fs, _ = load_from_start_online_config(DEFAULT_FROM_START_ONLINE_COEVO_CONFIG_PATH)
        cfg_orig, _, _ = load_online_coevolution_config()
        self.assertEqual(cfg_fs["config_name"], "online_coevolution_from_start_v1")
        self.assertEqual(cfg_fs["shared_online_capability"]["trigger_steps"], EXPECTED_FROM_START_TRIGGERS)
        self.assertEqual(len(cfg_fs["shared_online_capability"]["trigger_steps"]), 19)
        self.assertEqual(
            cfg_fs["shared_online_capability"]["max_seed_sim_steps"], EXPECTED_FROM_START_MAX_SEED_SIM_STEPS
        )
        # 除 trigger_steps / max_seed_sim_steps 外，其余参数须与原配置逐键相等
        sc_fs = copy.deepcopy(cfg_fs["shared_online_capability"])
        sc_orig = copy.deepcopy(cfg_orig["shared_online_capability"])
        for k in ("trigger_steps", "max_seed_sim_steps"):
            sc_fs.pop(k)
            sc_orig.pop(k)
        self.assertEqual(sc_fs, sc_orig)
        self.assertEqual(cfg_fs["exp02_regret_curriculum"], cfg_orig["exp02_regret_curriculum"])
        self.assertEqual(cfg_fs["exp03_error_replay"], cfg_orig["exp03_error_replay"])

        exp_out = run_exp02_from_start(mode="export_config")
        self.assertEqual(exp_out["experiment_id"], "exp02_regret_from_start")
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
        self.assertEqual(hp["targeted_budget_cap"], 2_500)
        self.assertTrue(hp["worker_record_regret"])
        self.assertFalse(hp["eval_record_regret"])
        # 确定性导出两次 SHA256 一致
        self.assertEqual(exp_out["config_sha256"], run_exp02_from_start(mode="export_config")["config_sha256"])

    def test_d0_split_reconstruction_and_anchor_isolation_on_real_assets(self) -> None:
        d0_real = project_path(REL_D0_DATASET)
        f0_real = project_path(REL_F0_CKPT)
        if not (d0_real.is_file() and f0_real.is_file()):
            self.skipTest("本地缺少真实 D0/F0 资产，跳过真实资产精确校验")
        online_cfg, _, _ = load_from_start_online_config()
        pack = reconstruct_and_verify_d0_splits(d0_real, f0_real, smoke=False)
        sp = pack["splits_payload"]
        self.assertEqual(sp["unique_episode_count"], EXPECTED_D0_UNIQUE_EPISODES)
        self.assertEqual(sp["val_eval_episode_count"], EXPECTED_D0_VAL_EPISODES)
        self.assertEqual(sp["val_eval_row_count"], EXPECTED_D0_VAL_ROWS)
        self.assertEqual(sp["train_episode_count"], EXPECTED_D0_TRAIN_EPISODES)
        self.assertEqual(sp["train_row_count"], EXPECTED_D0_TRAIN_ROWS)
        self.assertTrue(sp["norm_stats_verified_against_f0"])
        self.assertLessEqual(pack["norm_stats_diagnostics"]["cost_mean_max_abs_diff"], 1e-6)
        self.assertLessEqual(pack["norm_stats_diagnostics"]["cost_std_max_abs_diff"], 1e-6)
        self.assertEqual(sp["val_select_episode_ids"], [])
        self.assertEqual(sp["val_calib_episode_ids"], [])
        self.assertFalse(set(sp["train_episode_ids"]) & set(sp["val_eval_episode_ids"]))

        anchors = compute_d0_anchor_splits_for_seeds(d0_real, sp, [0, 1, 2], online_cfg=online_cfg, smoke=False)
        for s in (0, 1, 2):
            self.assertEqual(anchors[s]["anchor_episode_count"], 485)
            self.assertEqual(anchors[s]["mix_train_episode_count"], 4365)
            self.assertEqual(anchors[s]["anchor_row_count"], EXPECTED_D0_ANCHOR_ROW_COUNTS[s])
            self.assertEqual(anchors[s]["anchor_episode_ids_sha256"], EXPECTED_D0_ANCHOR_SHA256[s])
            self.assertEqual(anchors[s]["excluded_val_episode_count"], 539)

    def test_d0_split_rejects_mismatched_f0_norm_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d0_p = Path(td) / "d0.npz"
            f0_p = Path(td) / "f0.pt"
            _make_synthetic_d0_and_matching_f0(d0_p, f0_p, seed=1)
            # 篡改 F0 norm_stats 后必须被正式阈值校验拒绝
            obj = torch.load(f0_p, map_location="cpu", weights_only=False)
            obj["norm_stats"]["cost_mean"][0] += 5.0
            torch.save(obj, f0_p)
            # 直接以 norm_stats_tol=1e-6 测试：在 smoke=False 下由于 D0 行数校验在前，
            # 这里验证 reconstruct_and_verify_d0_splits 显式标记 norm_stats_verified_against_f0=False
            pack = reconstruct_and_verify_d0_splits(d0_p, f0_p, smoke=True, norm_stats_tol=1e-6)
            self.assertFalse(pack["splits_payload"]["norm_stats_verified_against_f0"])
            self.assertGreater(pack["norm_stats_diagnostics"]["cost_mean_max_abs_diff"], 4.9)

            # 1-ULP 跨平台浮点误差（5.96e-8 <= 1e-6）必须通过且产生完全一致的跨机器 d0_f0_splits.json SHA256
            f0_ulp = Path(td) / "f0_ulp.pt"
            shutil.copy2(f0_p, f0_ulp)
            _make_synthetic_d0_and_matching_f0(d0_p, f0_p, seed=1)
            pack_exact = reconstruct_and_verify_d0_splits(d0_p, f0_p, smoke=True, norm_stats_tol=1e-6)
            obj2 = torch.load(f0_p, map_location="cpu", weights_only=False)
            obj2["norm_stats"]["cost_mean"][0] = float(obj2["norm_stats"]["cost_mean"][0] + 6e-8)
            torch.save(obj2, f0_ulp)
            pack_ulp = reconstruct_and_verify_d0_splits(d0_p, f0_ulp, smoke=True, norm_stats_tol=1e-6)
            self.assertTrue(pack_ulp["splits_payload"]["norm_stats_verified_against_f0"])
            self.assertEqual(pack_exact["splits_payload"]["train_episode_ids_sha256"], pack_ulp["splits_payload"]["train_episode_ids_sha256"])
            self.assertNotIn("norm_stats_cost_mean_max_abs_diff", pack_ulp["splits_payload"])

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
            rep = run_exp02_from_start(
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

    def test_warmup_pending_snapshot_equivalence_and_midpoint_continuity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_from_start_workspace(base)
            online_cfg, _, _ = load_from_start_online_config()
            online_cfg["shared_online_capability"]["decision_snapshot_sample_every"] = 1
            d0_sp = base / "d0_f0_splits.json"
            reconstruct_and_verify_d0_splits(ws["d0_path"], ws["f0_path"], output_splits_path=d0_sp, smoke=True)

            # 两次短训对比：开启非验证对齐快照（24 步，不整除 eval_freq=40）vs 关闭快照，验证异步调度逐位等价
            run_dirs: dict[str, Path] = {}
            for label, snap_every in (("no_snap", None), ("with_snap", 24)):
                out_root = base / f"run_{label}"
                cfg = build_ablation_td3_config(
                    stage_label=f"cont_{label}",
                    seed=0,
                    cfm_ckpt=ws["f0_path"],
                    val_suite_path=ws["val_path"],
                    output_root=out_root,
                    total_timesteps=96,
                    device="cpu",
                    num_envs=2,
                    env_seed_override=None,
                    smoke=True,
                )
                cfg["algorithm"]["batch_size"] = 8
                cfg["training"]["learning_starts"] = 16
                cfg["evaluation"]["frequency"] = 40
                cfg["decision"]["record_regret"] = True

                hook = RegretCurriculumHook(
                    seed=0,
                    f0_path=ws["f0_path"],
                    d1_npz_path=ws["d0_path"],
                    splits_json_path=d0_sp,
                    online_cfg=online_cfg,
                    device="cpu",
                    trigger_steps_override=[24, 48, 72],
                    window_sim_step_budget_override=50,
                    targeted_budget_cap_override=25,
                    max_updates_per_window_override=4,
                    max_rollout_steps_per_leg_override=12,
                )
                rdir = run_trainer(
                    cfg,
                    "closed",
                    0,
                    run_id=f"cont_{label}",
                    device="cpu",
                    pretrained=ws["pretrain_path"],
                    save_resume_state=False,
                    resume_from=None,
                    diagnostic_snapshot_every=snap_every,
                    coevolution_hook=hook,
                )
                run_dirs[label] = rdir

                tsum = json.loads((rdir / "training_summary.json").read_text(encoding="utf-8"))
                self.assertIsNone(tsum.get("resume_source"))
                self.assertEqual(tsum["source_checkpoint"]["transfer_mode"], "actor_only")
                # 验证环境种子连续基于 seed=0，绝未切换到 s+5000
                got_wseeds = [int(w["worker_seed"]) for w in tsum["worker_provenance"]]
                self.assertEqual(got_wseeds, [compute_worker_seed(0, 0), compute_worker_seed(0, 1)])
                # 精确末点 Critic 更新数：(96 - 16) // 2 * 1 = 40（前 16 步预热 0 更新）
                latest_obj = torch.load(rdir / "models" / "latest.pt", map_location="cpu", weights_only=True)
                self.assertEqual(int(latest_obj["update_count"]), 40)
                coev = json.loads((rdir / "coevolution_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(coev["windows_executed"], 3)
                self.assertLessEqual(int(coev["sim_steps"]["total_used"]), 150)

            # 核对快照保留 pending_updates 且总调度计数准确（step=72 非 40 倍数：update_count + pending_updates == (72-16)//2 == 28）
            snap72_mf = json.loads(
                (run_dirs["with_snap"] / "snapshots" / "step_000000072" / "snapshot_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(int(snap72_mf["pending_updates"]), 1)
            self.assertEqual(int(snap72_mf["update_count"]) + int(snap72_mf["pending_updates"]), 28)
            self.assertIsNone(snap72_mf["fallback_restart_anchor"])

            # 开关快照的末点 Actor 权重逐位一致
            a_no = torch.load(run_dirs["no_snap"] / "models" / "latest.pt", map_location="cpu", weights_only=True)["actor"]
            a_sn = torch.load(run_dirs["with_snap"] / "models" / "latest.pt", map_location="cpu", weights_only=True)["actor"]
            for k in a_no.keys():
                max_diff = float((a_no[k] - a_sn[k]).abs().max().item())
                self.assertEqual(max_diff, 0.0, f"诊断快照改变了异步更新调度：{k} diff={max_diff}")

    def test_end_to_end_r0_smoke_resume_drive_and_cross_root_readonly_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_from_start_workspace(base)
            out_root = base / "r0_out"
            drive_root = base / "drive_r0"

            # 1) 完整冒烟 all + Drive 原子同步
            rep_all = run_exp02_from_start(
                mode="all",
                input_root=ws["input_root"],
                input_manifest=ws["input_manifest"],
                output_root=out_root,
                run_id="r0_smoke_run1",
                seeds=[0],
                device="cpu",
                drive_sync_dir=drive_root,
                smoke=True,
            )
            self.assertEqual(rep_all["experiment_id"], "exp02_regret_from_start")
            self.assertEqual(rep_all["deploy_arm"], "R0")
            self.assertIn("R0", rep_all["arms_summary"])
            self.assertIn("R0", rep_all["unseen_miss_diagnostics"])

            # 核对 Drive 顶层 5 份不可变清单（含 d0_f0_splits.json）、快照目录与 branch 排除 snapshots/
            for name in (
                "exp02_from_start_config.json",
                "exp02_from_start_config.sha256",
                "exp02_from_start_manifest.json",
                "exp02_from_start_manifest.sha256",
                "d0_f0_splits.json",
            ):
                self.assertTrue((drive_root / name).is_file(), f"Drive 顶层缺少 {name}")
            self.assertTrue((drive_root / "snapshots" / "seed_0" / "step_000000032").is_dir())
            drive_branch = (
                drive_root / "train" / "branch_r0_1m" / "TD3" / "pi1_finetune"
                / "branch_r0_1m_s0" / "closed" / "seed_0"
            )
            self.assertTrue((drive_branch / "branch_r0_done.json").is_file())
            self.assertFalse((drive_branch / "snapshots").exists())

            # 2) 非破坏 --resume 保护：不传 --resume 拒绝覆盖；传 --resume 验证复用不重训
            with self.assertRaises(FileExistsError):
                run_exp02_from_start(
                    mode="train",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=out_root,
                    seeds=[0],
                    device="cpu",
                    resume=False,
                    smoke=True,
                )
            with mock.patch("experiments.coevo_benchmark.run_exp02_regret_from_start.run_trainer", side_effect=AssertionError("不应重训")):
                rep_res = run_exp02_from_start(
                    mode="train",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=out_root,
                    run_id="r0_smoke_resume_chk",
                    seeds=[0],
                    device="cpu",
                    resume=True,
                    smoke=True,
                )
                self.assertEqual(rep_res["seed_ledgers"]["0"]["branch_r0_1m"]["actual_critic_updates"], 40)

            # 缺失清单时 --resume 拒绝新建
            with self.assertRaises(FileNotFoundError):
                run_exp02_from_start(
                    mode="train",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=base / "missing_manifest_dir",
                    seeds=[0],
                    device="cpu",
                    resume=True,
                    smoke=True,
                )

            # 3) 跨机器异根复制（模拟 Drive 下载回本地：branch 下无 snapshots/，仅 out_root/snapshots/seed_0/ 有快照）
            migrated_in = base / "machine_b_inputs"
            migrated_r0 = base / "machine_b_r0"
            shutil.copytree(ws["input_root"], migrated_in)
            shutil.copytree(drive_root, migrated_r0)
            # 更新迁移目录内 _smoke_scene_bindings.json 中的场景绝对路径以模拟异机新根
            sb_p = migrated_in / "_smoke_scene_bindings.json"
            sb_obj = json.loads(sb_p.read_text(encoding="utf-8"))
            old_pref = str(ws["input_root"].resolve())
            new_pref = str(migrated_in.resolve())
            sb_obj["iid_confirm_320"]["path"] = sb_obj["iid_confirm_320"]["path"].replace(old_pref, new_pref)
            for tr in sb_obj["continual_dynamic"]["tracks"]:
                tr["path"] = tr["path"].replace(old_pref, new_pref)
            atomic_write_json(sb_p, sb_obj)

            # 构造同锚点合成 P0 目录用于 R0 − P0 主对照测试
            migrated_p0 = base / "machine_b_p0"
            _clone_r0_out_as_synthetic_p0(migrated_r0, migrated_p0, seed=0)

            with (
                mock.patch.object(eval_ablation_mod, "evaluate_arm_seed", side_effect=AssertionError("aggregate 不得评估")),
                mock.patch.object(eval_ablation_mod, "load_checkpoint", side_effect=AssertionError("aggregate 不得加载权重")),
            ):
                rep_agg = run_exp02_from_start(
                    mode="aggregate",
                    input_root=migrated_in,
                    input_manifest=ws["input_manifest"],
                    output_root=migrated_r0,
                    run_id="r0_agg_cross_machine",
                    seeds=[0],
                    device="cpu",
                    local_exp03_from_start_root=migrated_p0,
                    smoke=True,
                )
            self.assertIn("R0_minus_P0", rep_agg["paired_comparisons"])
            self.assertIn("R0_minus_P0", rep_agg["paired_unseen_miss_deltas"])
            self.assertIn("R0_minus_P0_deltas", rep_agg["overhead_comparison"])
            self.assertIn("R0_minus_P0", rep_agg["interpretation_boundaries"])
            # 验证 §9.3 双路径快照存储读取生效（Drive 目录布局无 branch/snapshots，回落 out_root/snapshots/seed_0）
            r0_st = rep_agg["overhead_comparison"]["R0"]["seed_0"]["storage_overhead_bytes"]
            self.assertEqual(r0_st["latest_snapshot_state_source"], "out_root_snapshots")
            self.assertGreater(int(r0_st["latest_snapshot_state_file_bytes"]), 0)
            self.assertIsNone(r0_st["priority_index_arrays_estimated_bytes"])

            # 4) 负例：篡改 P0 锚点哈希、缺失 eval_meta 或篡改 d0_f0_splits.json 必报错
            bad_p0_done = (
                migrated_p0 / "train" / "branch_p0_1m" / "TD3" / "pi1_finetune"
                / "branch_p0_1m_s0" / "closed" / "seed_0" / "branch_p0_done.json"
            )
            orig_p0_done_txt = bad_p0_done.read_text(encoding="utf-8")
            try:
                bad_obj = json.loads(orig_p0_done_txt)
                bad_obj["anchor_episode_ids_sha256"] = "0" * 64
                atomic_write_json(bad_p0_done, bad_obj)
                with self.assertRaises(RuntimeError):
                    run_exp02_from_start(
                        mode="aggregate",
                        input_root=migrated_in,
                        input_manifest=ws["input_manifest"],
                        output_root=migrated_r0,
                        run_id="r0_agg_bad_anchor",
                        seeds=[0],
                        device="cpu",
                        local_exp03_from_start_root=migrated_p0,
                        smoke=True,
                    )
            finally:
                bad_p0_done.write_text(orig_p0_done_txt, encoding="utf-8")

            # 移走 R0 eval_meta.json 必报错且不触发评估
            ev_meta_p = migrated_r0 / "eval" / "arm_R0" / "seed_0" / "eval_meta.json"
            ev_meta_bak = migrated_r0 / "eval_meta.json.bak"
            shutil.move(str(ev_meta_p), str(ev_meta_bak))
            try:
                with (
                    mock.patch.object(eval_ablation_mod, "evaluate_arm_seed", side_effect=AssertionError("不得补算")),
                    self.assertRaises(FileNotFoundError),
                ):
                    run_exp02_from_start(
                        mode="aggregate",
                        input_root=migrated_in,
                        input_manifest=ws["input_manifest"],
                        output_root=migrated_r0,
                        run_id="r0_agg_missing_eval",
                        seeds=[0],
                        device="cpu",
                        smoke=True,
                    )
            finally:
                shutil.move(str(ev_meta_bak), str(ev_meta_p))

    def test_19_window_budget_cap_and_worker_activation(self) -> None:
        """验证 19 窗日程配置下硬遵守每窗与单种子附加仿真上限、无遗漏窗口且记录逐 worker 激活诊断。"""
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_from_start_workspace(base)
            online_cfg, _, _ = load_from_start_online_config()
            online_cfg["shared_online_capability"]["decision_snapshot_sample_every"] = 1
            d0_sp = base / "d0_f0_splits.json"
            reconstruct_and_verify_d0_splits(ws["d0_path"], ws["f0_path"], output_splits_path=d0_sp, smoke=True)

            # 构造 19 窗微缩日程（步距 4，覆盖 19 次触发，第 10 窗位于中点 40 步），验证预算硬上限 <= 19 * 20 = 380
            triggers_19 = [4 * i for i in range(1, 20)]
            cfg = build_ablation_td3_config(
                stage_label="r0_19win_cap",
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
            cfg["decision"]["record_regret"] = True
            hook = RegretCurriculumHook(
                seed=0,
                f0_path=ws["f0_path"],
                d1_npz_path=ws["d0_path"],
                splits_json_path=d0_sp,
                online_cfg=online_cfg,
                device="cpu",
                trigger_steps_override=triggers_19,
                window_sim_step_budget_override=20,
                targeted_budget_cap_override=10,
                max_updates_per_window_override=2,
                max_rollout_steps_per_leg_override=8,
            )
            rdir = run_trainer(
                cfg,
                "closed",
                0,
                run_id="r0_19win_cap",
                device="cpu",
                pretrained=ws["pretrain_path"],
                save_resume_state=False,
                resume_from=None,
                coevolution_hook=hook,
            )
            coev = json.loads((rdir / "coevolution_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(coev["expected_windows"], 19)
            self.assertEqual(coev["windows_executed"], 19)
            self.assertEqual(coev["sim_steps"]["max_seed_budget"], 380)
            self.assertLessEqual(int(coev["sim_steps"]["total_used"]), 380)
            self.assertLessEqual(int(coev["sim_steps"]["targeted_used"]), 190)
            act = coev["activation_diagnostics"]
            self.assertTrue(act["windows_complete"])
            self.assertTrue(act["all_workers_staged_all_published"])
            self.assertEqual(act["expected_num_envs"], 2)

    def test_colab_launcher_nested_status_reject_and_separated_pass(self) -> None:
        """真实 colab_launcher.py 外层启动测试：嵌套在 --drive-sync-dir 下的心跳目录必被拒，外置分离目录成功跑通。"""
        import time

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

            # 1) 嵌套心跳目录（在 --drive-sync-dir 内）：首启非空目录拒绝，子进程非零退出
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
                    "r0_nested_bad",
                    "--drive-status-dir",
                    str(nested_status),
                    "--sync-interval-s",
                    "2",
                    "--",
                    sys.executable,
                    "-m",
                    "experiments.coevo_benchmark.run_exp02_regret_from_start",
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
                    "r0_nested_bad",
                ],
                cwd=str(project_path(".")),
                capture_output=True,
                text=True,
                check=True,
            )
            st_bad = _wait_launch(launch_bad_dir)
            self.assertNotEqual(st_bad["exit_code"], 0)

            # 2) 外置独立心跳目录（与 --drive-sync-dir 完全分离）：首启成功跑通并写出状态与 5 份顶层清单
            drive_ok = base / "drive_ok"
            sep_status = base / "live_status" / "r0_sep_ok"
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
                    "r0_sep_ok",
                    "--drive-status-dir",
                    str(sep_status),
                    "--sync-interval-s",
                    "2",
                    "--",
                    sys.executable,
                    "-m",
                    "experiments.coevo_benchmark.run_exp02_regret_from_start",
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
                    "r0_sep_ok",
                ],
                cwd=str(project_path(".")),
                capture_output=True,
                text=True,
                check=True,
            )
            st_ok = _wait_launch(launch_ok_dir)
            self.assertEqual(st_ok["exit_code"], 0, f"st_ok={st_ok}")
            self.assertTrue((sep_status / "heartbeat.json").is_file())
            self.assertTrue((drive_ok / "exp02_from_start_manifest.json").is_file())
            self.assertTrue((drive_ok / "d0_f0_splits.json").is_file())


if __name__ == "__main__":
    unittest.main()
