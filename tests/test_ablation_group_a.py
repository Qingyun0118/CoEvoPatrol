"""最小消融实验（w/o SafeStep）A 组分支续训、防泄露审计与端到端冒烟测试。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Baseline.TD3.agent import Agent
from Baseline.common import ReplayBuffer
from experiments.coevo_benchmark.run_ablation_group_a import (
    DEFAULT_PURE_D0_DATASET,
    DEFAULT_PURE_F0_CKPT,
    EXPECTED_PURE_F0_SHA256,
    MIDPOINT_D1_SEED_BASE,
    audit_d1_episode_ids,
    build_ablation_td3_config,
    load_and_verify_confirm_v3_scene_bindings,
    run_ablation_group_a,
)
from experiments.coevo_benchmark.run_phase1_ecs_control import DEFAULT_PRETRAIN_CKPT
from experiments.coevo_benchmark.run_phase3b_confirmation import (
    DEFAULT_CONFIRM_V3_SCENE_ROOT,
    DEFAULT_PHASE3B_OUT_ROOT,
)
from experiments.coevo_benchmark.run_step2b_holdout import sha256_file
from runtime import load_config, project_path, smoke_config
from trainer import _verify_worker_decision_provenance, train as run_trainer


def _make_transition(rng: np.random.Generator, state_dim: int = 6, action_dim: int = 2) -> dict:
    return {
        "state": rng.standard_normal(state_dim).astype(np.float32),
        "action": rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32),
        "reward": float(rng.standard_normal()),
        "next_state": rng.standard_normal(state_dim).astype(np.float32),
        "terminated": bool(rng.random() < 0.2),
        "truncated": bool(rng.random() < 0.1),
    }


class TestReplayBufferAndAgentResumeState(unittest.TestCase):
    """验证 ReplayBuffer 与 TD3 Agent 训练态保存/恢复的逐位一致性及边界负例防护。"""

    def test_replay_buffer_roundtrip_unfilled_exact_and_wrapped(self) -> None:
        rng = np.random.default_rng(123)
        for capacity, n_add in ((10, 4), (10, 10), (4, 6)):
            buf = ReplayBuffer(6, 2, capacity, seed=77)
            for _ in range(n_add):
                buf.add(_make_transition(rng))
            with tempfile.TemporaryDirectory() as td:
                npz_p = Path(td) / "buf.npz"
                meta = buf.save_arrays(npz_p)
                buf2 = ReplayBuffer(6, 2, capacity, seed=999)
                buf2.load_arrays(npz_p, meta)
                self.assertEqual(len(buf2), len(buf))
                self.assertEqual(buf2.position, buf.position)
                for _ in range(5):
                    s1 = buf.sample(3)
                    s2 = buf2.sample(3)
                    for k in s1:
                        np.testing.assert_array_equal(s1[k], s2[k])

    def test_replay_buffer_rejects_capacity_position_and_dtype_mismatch(self) -> None:
        rng = np.random.default_rng(7)
        buf = ReplayBuffer(6, 2, 4, seed=11)
        for _ in range(6):
            buf.add(_make_transition(rng))
        with tempfile.TemporaryDirectory() as td:
            npz_p = Path(td) / "buf.npz"
            meta = buf.save_arrays(npz_p)

            # 负例 1：容量不匹配（容量 4 写入 6 条后试图恢复至容量 8）
            big_buf = ReplayBuffer(6, 2, 8, seed=11)
            with self.assertRaises(ValueError):
                big_buf.load_arrays(npz_p, meta)

            # 负例 2：未满回放池但 position != size
            bad_meta = copy.deepcopy(meta)
            bad_meta["capacity"] = 8
            bad_meta["size"] = 4
            bad_meta["position"] = 2
            with self.assertRaises(ValueError):
                big_buf.load_arrays(npz_p, bad_meta)

            # 负例 3：字段 dtype 不匹配
            bad_npz = Path(td) / "bad_dtype.npz"
            with np.load(npz_p) as orig:
                d = {k: orig[k] for k in orig.files}
            d["state"] = d["state"].astype(np.float64)
            np.savez(bad_npz, **d)
            same_buf = ReplayBuffer(6, 2, 4, seed=11)
            with self.assertRaises(ValueError):
                same_buf.load_arrays(bad_npz, meta)

    def test_td3_agent_resume_bitwise_updates(self) -> None:
        rng = np.random.default_rng(42)
        cfg = {"name": "TD3", "hidden_sizes": [32, 32], "batch_size": 8, "buffer_size": 64}
        a1 = Agent(6, 2, cfg, device="cpu", seed=5)
        for _ in range(20):
            a1.observe(_make_transition(rng))
        for _ in range(4):
            a1.update()

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "latest.pt"
            st_dir = Path(td) / "resume_state"
            a1.save(ckpt, {"step": 20})
            tr_state = a1.save_training_state(st_dir)

            a2 = Agent(6, 2, cfg, device="cpu", seed=99)
            a2.load(ckpt)
            a2.load_training_state(st_dir, tr_state)

            probe_s = rng.standard_normal((4, 6)).astype(np.float32)
            np.testing.assert_array_equal(a1.act_batch(probe_s, deterministic=False), a2.act_batch(probe_s, deterministic=False))
            for _ in range(12):
                l1 = a1.update()
                l2 = a2.update()
                self.assertEqual(set(l1.keys()), set(l2.keys()))
                for k in l1:
                    self.assertAlmostEqual(float(l1[k]), float(l2[k]), places=6)
            for p1, p2 in zip(a1.actor.parameters(), a2.actor.parameters()):
                self.assertTrue(torch.equal(p1, p2))


class TestTrainerResumeAndProvenanceGuards(unittest.TestCase):
    """验证 trainer.py 续训边界防护、nearest 策略归一化与 A 组端到端 smoke 闭环。"""

    def test_verify_worker_provenance_normalizes_nearest(self) -> None:
        prov = [{"worker_seed": 0, "decision_strategy": None, "decision_model_path": None, "decision_model_sha256": None}]
        _verify_worker_decision_provenance(prov, None)
        _verify_worker_decision_provenance(prov, {"strategy": "nearest"})
        with self.assertRaises(RuntimeError):
            _verify_worker_decision_provenance(
                [{"worker_seed": 0, "decision_strategy": "coevo_cfm", "decision_model_path": None, "decision_model_sha256": None}],
                {"strategy": "nearest"},
            )

    def test_audit_d1_episode_ids_catches_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ok_p = Path(td) / "ok.npz"
            np.savez(ok_p, episode_id=np.array([MIDPOINT_D1_SEED_BASE, MIDPOINT_D1_SEED_BASE + 1], dtype=np.int64))
            res = audit_d1_episode_ids(
                ok_p,
                seed=0,
                expected_seed_start=MIDPOINT_D1_SEED_BASE,
                d0_dataset_path=None,
                phase3b_scene_manifest=None,
            )
            self.assertEqual(res["num_unique_episodes"], 2)

            # 负例：落入 confirm_v3_600k IID 种子段 610000
            bad_p = Path(td) / "bad.npz"
            np.savez(bad_p, episode_id=np.array([610000, 610001], dtype=np.int64))
            with self.assertRaises(RuntimeError):
                audit_d1_episode_ids(
                    bad_p,
                    seed=0,
                    expected_seed_start=600000,
                    d0_dataset_path=None,
                    phase3b_scene_manifest=None,
                )

            # 负例：与跨种子已有 D1 重叠
            with self.assertRaises(RuntimeError):
                audit_d1_episode_ids(
                    ok_p,
                    seed=1,
                    expected_seed_start=MIDPOINT_D1_SEED_BASE,
                    d0_dataset_path=None,
                    phase3b_scene_manifest=None,
                    prior_d1_episode_ids={MIDPOINT_D1_SEED_BASE},
                )

            # 负例：行数不符或越出本种子独占上界
            with self.assertRaises(RuntimeError):
                audit_d1_episode_ids(
                    ok_p,
                    seed=0,
                    expected_seed_start=MIDPOINT_D1_SEED_BASE,
                    expected_num_legs=5,
                    d0_dataset_path=None,
                    phase3b_scene_manifest=None,
                )
            hi_p = Path(td) / "hi.npz"
            np.savez(hi_p, episode_id=np.array([MIDPOINT_D1_SEED_BASE, MIDPOINT_D1_SEED_BASE + 20_000], dtype=np.int64))
            with self.assertRaises(RuntimeError):
                audit_d1_episode_ids(
                    hi_p,
                    seed=0,
                    expected_seed_start=MIDPOINT_D1_SEED_BASE,
                    expected_num_legs=2,
                    d0_dataset_path=None,
                    phase3b_scene_manifest=None,
                )

    def test_native_config_default_warmup_resume_compatibility(self) -> None:
        cfg = smoke_config(load_config("Baseline/TD3/config_0waypoints.json"))
        cfg["device"] = "cpu"
        cfg["training"].pop("warmup_action_source", None)
        cfg["training"].pop("num_envs", None)
        cfg["training"]["total_timesteps"] = 12
        cfg["training"]["learning_starts"] = 4
        cfg["evaluation"]["frequency"] = 12
        cfg["evaluation"]["skip_final_test"] = True
        with tempfile.TemporaryDirectory() as td:
            cfg["output"]["root"] = td
            d1 = run_trainer(cfg, "closed", 0, run_id="native_half1", device="cpu", save_resume_state=True)
            cfg2 = copy.deepcopy(cfg)
            cfg2["training"]["total_timesteps"] = 24
            d2 = run_trainer(cfg2, "closed", 0, run_id="native_half2", device="cpu", resume_from=d1)
            tsum = json.loads((Path(d2) / "training_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(int(tsum["global_step"]), 24)
            self.assertTrue(bool(tsum["training_completed"]))

    def test_smoke_rejects_formal_dir_and_overwrite_and_orphan_d1(self) -> None:
        pretrain = project_path(DEFAULT_PRETRAIN_CKPT).resolve()
        f0 = project_path(DEFAULT_PURE_F0_CKPT).resolve()
        if not (pretrain.is_file() and f0.is_file()):
            self.skipTest("缺少上游 pretrain_base 或 F0")
        # 负例：--smoke 禁止写入正式默认目录
        with self.assertRaises(ValueError):
            run_ablation_group_a(
                output_root="Results/coevo_experiments/ablation_wosafestep",
                pretrain_ckpt=pretrain,
                f0_ckpt=f0,
                seeds=[0],
                device="cpu",
                smoke=True,
            )
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td) / "guard_smoke"
            run_ablation_group_a(
                output_root=out_root,
                pretrain_ckpt=pretrain,
                f0_ckpt=f0,
                d0_dataset=DEFAULT_PURE_D0_DATASET,
                seeds=[0],
                device="cpu",
                smoke=True,
            )
            # 负例：已有清单时未传 --resume 必须直接拒绝且不覆写清单
            orig_sha = sha256_file(out_root / "group_a_manifest.json")
            with self.assertRaises(FileExistsError):
                run_ablation_group_a(
                    output_root=out_root,
                    pretrain_ckpt=pretrain,
                    f0_ckpt=f0,
                    d0_dataset=DEFAULT_PURE_D0_DATASET,
                    seeds=[0],
                    device="cpu",
                    resume=False,
                    smoke=True,
                )
            self.assertEqual(sha256_file(out_root / "group_a_manifest.json"), orig_sha)

            # 负例：删去 mid_marker 与 d1_collect_done 后残留孤立 d1.npz，--resume 必须拒绝静默信任
            mid_dir = out_root / "midpoint_f1" / "seed_0"
            (mid_dir / "midpoint_f1_done.json").unlink()
            (mid_dir / "d1_collect_done.json").unlink()
            with self.assertRaises(FileExistsError):
                run_ablation_group_a(
                    output_root=out_root,
                    pretrain_ckpt=pretrain,
                    f0_ckpt=f0,
                    d0_dataset=DEFAULT_PURE_D0_DATASET,
                    seeds=[0],
                    device="cpu",
                    resume=True,
                    smoke=True,
                )

    def test_confirm_v3_scene_bindings_and_pure_f0_exist(self) -> None:
        f0 = project_path(DEFAULT_PURE_F0_CKPT).resolve()
        if not f0.is_file():
            self.skipTest("缺少纯净 F0 文件")
        self.assertEqual(sha256_file(f0), EXPECTED_PURE_F0_SHA256)
        bindings = load_and_verify_confirm_v3_scene_bindings(
            project_path(DEFAULT_CONFIRM_V3_SCENE_ROOT).resolve(),
            project_path(DEFAULT_PHASE3B_OUT_ROOT).resolve(),
        )
        self.assertEqual(bindings["num_scene_files"], 11)
        self.assertEqual(bindings["iid_confirm_320"]["num_cases"], 320)
        self.assertEqual(bindings["continual_dynamic"]["total_cases"], 80)

    def test_group_a_smoke_end_to_end_and_resume_guards(self) -> None:
        pretrain = project_path(DEFAULT_PRETRAIN_CKPT).resolve()
        f0 = project_path(DEFAULT_PURE_F0_CKPT).resolve()
        if not (pretrain.is_file() and f0.is_file()):
            self.skipTest("缺少上游 pretrain_base 或 F0")

        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td) / "ablation_smoke"
            report = run_ablation_group_a(
                output_root=out_root,
                pretrain_ckpt=pretrain,
                f0_ckpt=f0,
                d0_dataset=DEFAULT_PURE_D0_DATASET,
                seeds=[0],
                device="cpu",
                smoke=True,
            )
            self.assertFalse(report["safestep_enabled"])
            s0 = report["seed_ledgers"]["seed_0"]
            self.assertEqual(s0["shared_500k"]["actual_new_env_steps"], 16)
            self.assertEqual(s0["shared_500k"]["actual_critic_updates"], 4)
            self.assertEqual(s0["branch_a_1m"]["actual_new_env_steps"], 32)
            self.assertEqual(s0["branch_a_1m"]["actual_critic_updates"], 12)
            # 确认后半程确实切换为本种子新拟合的 F1 而非 F0
            self.assertNotEqual(s0["branch_a_1m"]["decision_model_sha256"], sha256_file(f0))
            self.assertEqual(
                s0["branch_a_1m"]["decision_model_sha256"],
                s0["midpoint_f1"]["f1_ckpt_sha256"],
            )
            # 确认 --resume 可完整通过指纹校验并复用全部产物
            report2 = run_ablation_group_a(
                output_root=out_root,
                pretrain_ckpt=pretrain,
                f0_ckpt=f0,
                d0_dataset=DEFAULT_PURE_D0_DATASET,
                seeds=[0],
                device="cpu",
                resume=True,
                smoke=True,
            )
            self.assertEqual(
                report2["seed_ledgers"]["seed_0"]["eval_group_a"]["iid_episodes_sha256"],
                s0["eval_group_a"]["iid_episodes_sha256"],
            )

            # 负例：试图用 seed=1 从 seed=0 的共享 500k 状态续训必须被拒绝
            shared_dir = Path(s0["shared_500k"]["run_dir"])
            bad_cfg = build_ablation_td3_config(
                stage_label="bad_seed_branch",
                seed=1,
                cfm_ckpt=Path(s0["midpoint_f1"]["f1_ckpt_path"]),
                val_suite_path=Path(out_root / "_smoke_scenes" / "smoke_val.json"),
                output_root=out_root / "bad_branch",
                total_timesteps=32,
                device="cpu",
                env_seed_override=5001,
                smoke=True,
            )
            with self.assertRaises(ValueError):
                run_trainer(
                    bad_cfg,
                    "closed",
                    1,
                    run_id="bad_seed_s1",
                    device="cpu",
                    pretrained=None,
                    resume_from=shared_dir,
                )

            # 负例：篡改 learning_reward 后从 shared_500k 续训必须被拒绝
            bad_rew_cfg = build_ablation_td3_config(
                stage_label="bad_rew_branch",
                seed=0,
                cfm_ckpt=Path(s0["midpoint_f1"]["f1_ckpt_path"]),
                val_suite_path=Path(out_root / "_smoke_scenes" / "smoke_val.json"),
                output_root=out_root / "bad_rew_branch",
                total_timesteps=32,
                device="cpu",
                env_seed_override=5000,
                smoke=True,
            )
            bad_rew_cfg["training"]["learning_reward"]["energy_coefficient"] = 0.0
            with self.assertRaises(ValueError):
                run_trainer(
                    bad_rew_cfg,
                    "closed",
                    0,
                    run_id="bad_rew_s0",
                    device="cpu",
                    pretrained=None,
                    resume_from=shared_dir,
                )


if __name__ == "__main__":
    unittest.main()
