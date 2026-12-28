"""实验 4（exp/04-sac-p）SAC-P 专项单元测试、机制等价验证与端到端隔离冒烟测试。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from Baseline.TD3.agent import Agent as TD3Agent
from Baseline.common import ReplayBuffer
from Baseline.stochastic import Agent as SACAgent
from experiments.coevo_benchmark.eval_ablation_suite import (
    load_and_verify_confirm_v3_bindings_from_root,
)
from experiments.coevo_benchmark.exp03_error_replay import ErrorReplayHook
from experiments.coevo_benchmark.input_migration import atomic_write_json, atomic_write_text, sha256_file
from experiments.coevo_benchmark.online_capability import load_online_coevolution_config
from experiments.coevo_benchmark.run_ablation_group_a import (
    EXPECTED_PURE_F0_SHA256 as LEGACY_TD3_F0_SHA256,
    _create_smoke_scenes,
)
from experiments.coevo_benchmark.run_exp04_sac_p import (
    DEFAULT_LOCAL_EXP03_P_ROOT,
    EXPECTED_ONLINE_COEVO_CONFIG_SHA256,
    EXPECTED_SAC_PRETRAIN_SHA256,
    EXPECTED_SAC_PRETRAIN_SUMMARY_SHA256,
    REL_CONFIRM_SCENE_ROOT,
    REL_PHASE3B_MANIFEST,
    REL_SAC_PRETRAIN_CKPT,
    REL_SAC_PRETRAIN_SUMMARY,
    _extract_verified_confirm_case_seeds,
    _load_readonly_exp03_arm_p,
    _render_exp04_markdown,
    audit_d0_episode_ids,
    build_exp04_config_dict,
    build_sac_p_train_config,
    compute_same_order_cf_efficiency_deltas,
    run_exp04_sac_p,
)
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task, make_dynamic_single_leg_task
from runtime import (
    build_env,
    create_agent,
    create_encoder,
    initialize_pretrained,
    project_path,
)
from trainer import train as run_trainer


def _make_transition(rng: np.random.Generator, state_dim: int = 8, action_dim: int = 2) -> dict:
    return {
        "state": rng.standard_normal(state_dim).astype(np.float32),
        "action": rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32),
        "reward": float(rng.standard_normal()),
        "next_state": rng.standard_normal(state_dim).astype(np.float32),
        "terminated": bool(rng.random() < 0.2),
        "truncated": bool(rng.random() < 0.1),
    }


def _make_tiny_sac512_pretrain_ckpt(out_dir: Path) -> Path:
    """在临时目录构造合法的 pi1_direct SAC-512 单航段预训练检查点（batch_size=256，供快速隔离测试）。"""
    cfg = make_dynamic_single_leg_task()
    cfg["env"]["max_steps"] = 15
    env = build_env(cfg, "open")
    try:
        enc = create_encoder(env, {"profile": "local_goal"})
    finally:
        env.close()
    algo_cfg = {
        "name": "SAC",
        "hidden_sizes": [512, 512],
        "alpha": 0.2,
        "log_std_init": -1.6,
        "gamma": 0.99,
        "tau": 0.005,
        "actor_lr": 3e-4,
        "critic_lr": 3e-4,
        "batch_size": 256,
        "buffer_size": 4096,
    }
    agent = SACAgent(enc.state_dim, 2, algo_cfg, device="cpu", seed=0)
    run_dir = out_dir / "SAC" / "pi1_direct" / "fixed" / "open" / "seed_0"
    ckpt_p = run_dir / "models" / "step_1000000.pt"
    full_cfg = {
        "algorithm": algo_cfg,
        "env": cfg["env"],
        "training": {
            "total_timesteps": 1000000,
            "learning_starts": 25000,
            "train_freq": 8,
            "gradient_steps": 4,
            "num_envs": 8,
            "torch_num_threads": 1,
        },
        "observation": {"profile": "local_goal"},
        "experiment": {"name": "pi1_direct"},
    }
    meta = {
        "config": full_cfg,
        "task": "open",
        "seed": 0,
        "global_step": 1000000,
        "device": "cpu",
        "encoder": enc.to_dict(),
        "experiment": "pi1_direct",
        "training_budget_steps": 1000000,
        "new_training_steps": 1000000,
        "cumulative_training_steps": 1000000,
    }
    agent.save(ckpt_p, meta)
    atomic_write_json(
        run_dir / "training_summary.json",
        {**meta, "training_completed": True},
    )
    return ckpt_p


class TestSACCoreAndSlotGeneration(unittest.TestCase):
    """验证原生 SAC 迁移、槽代际严格校验、断点恢复逐位一致、探索隔离与空优先池等价性。"""

    def test_real_sac512_pretrain_actor_only_transfer_and_cross_algo_reject(self) -> None:
        pretrain_p = project_path(REL_SAC_PRETRAIN_CKPT)
        if not pretrain_p.is_file():
            self.skipTest(f"缺少真实 SAC-512 预训练检查点：{pretrain_p}")
        self.assertEqual(sha256_file(pretrain_p), EXPECTED_SAC_PRETRAIN_SHA256)
        sum_p = project_path(REL_SAC_PRETRAIN_SUMMARY)
        self.assertEqual(sha256_file(sum_p), EXPECTED_SAC_PRETRAIN_SUMMARY_SHA256)

        patrol_cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
        env = build_env(patrol_cfg, "closed")
        try:
            enc = create_encoder(env, {"profile": "local_goal"})
        finally:
            env.close()

        # 目标微调配置使用 batch_size=512，必须不被预训练的 batch_size=256 覆盖
        sac_cfg = {
            "algorithm": {
                "name": "SAC",
                "hidden_sizes": [512, 512],
                "alpha": 0.2,
                "log_std_init": -1.6,
                "gamma": 0.99,
                "tau": 0.005,
                "actor_lr": 3e-4,
                "critic_lr": 3e-4,
                "batch_size": 512,
                "buffer_size": 1_000_000,
            }
        }
        sac = create_agent(sac_cfg, enc.state_dim, "cpu", seed=1)
        critic_before = {k: v.clone() for k, v in sac.critic.state_dict().items()}
        src_info = initialize_pretrained(sac, pretrain_p, enc, transfer_mode="actor_only")

        self.assertEqual(src_info["transferred_components"], ["actor", "std_head"])
        self.assertEqual(src_info["sha256"], EXPECTED_SAC_PRETRAIN_SHA256)
        self.assertEqual(src_info["cost_basis"], "run_summary")
        self.assertEqual(int(sac.config["batch_size"]), 512)
        self.assertEqual(sac.update_count, 0)
        self.assertEqual(sac.critic_update_count, 0)
        self.assertEqual(sac.actor_update_count, 0)
        self.assertIsNone(sac.buffer)

        raw = torch.load(pretrain_p, map_location="cpu", weights_only=True)
        for k, v in raw["actor"].items():
            self.assertTrue(torch.equal(sac.actor.state_dict()[k], v), f"actor.{k} 未精确迁移")
        for k, v in raw["std_head"].items():
            self.assertTrue(torch.equal(sac.std_head.state_dict()[k], v), f"std_head.{k} 未精确迁移")
        # Critic 必须保持独立新建且与 critic_target 同步，绝不等于预训练 Critic
        for k, v in sac.critic.state_dict().items():
            self.assertTrue(torch.equal(v, critic_before[k]))
            self.assertTrue(torch.equal(v, sac.critic_target.state_dict()[k]))
            self.assertFalse(torch.equal(v, raw["critic"][k]))

        # 负例 1：禁止 SAC 检查点迁移到 TD3（双向拒绝）
        td3_512 = TD3Agent(enc.state_dim, 2, {"name": "TD3", "hidden_sizes": [512, 512]}, "cpu", seed=1)
        with self.assertRaises(ValueError):
            initialize_pretrained(td3_512, pretrain_p, enc, transfer_mode="actor_only")

        # 负例 2：禁止 TD3 检查点迁移到 SAC
        with tempfile.TemporaryDirectory() as td:
            td3_ckpt = Path(td) / "td3.pt"
            td3_512.save(
                td3_ckpt,
                {
                    "experiment": "pi1_direct",
                    "encoder": enc.to_dict(),
                    "global_step": 100,
                    "training_budget_steps": 100,
                },
            )
            sac2 = create_agent(sac_cfg, enc.state_dim, "cpu", seed=2)
            with self.assertRaises(ValueError):
                initialize_pretrained(sac2, td3_ckpt, enc, transfer_mode="actor_only")

            # 负例 3：宽度不匹配拒绝
            sac_256 = SACAgent(enc.state_dim, 2, {"name": "SAC", "hidden_sizes": [256, 256]}, "cpu", seed=2)
            with self.assertRaises(ValueError):
                initialize_pretrained(sac_256, pretrain_p, enc, transfer_mode="actor_only")

    def test_replay_buffer_slot_generation_roundtrip_and_strict_tamper_reject(self) -> None:
        rng = np.random.default_rng(7)
        for capacity, n_writes in ((800, 600), (800, 800), (800, 1010)):
            buf = ReplayBuffer(8, 2, capacity, seed=42)
            for _ in range(n_writes):
                buf.add(_make_transition(rng, 8, 2))
            with tempfile.TemporaryDirectory() as td:
                npz_p = Path(td) / "buf.npz"
                meta = buf.save_arrays(npz_p, save_slot_generation=True)
                self.assertTrue(meta.get("has_slot_generation"))

                buf2 = ReplayBuffer(8, 2, capacity, seed=99)
                buf2.load_arrays(npz_p, meta, require_slot_generation=True)
                self.assertEqual(buf2.size, buf.size)
                self.assertEqual(buf2.position, buf.position)
                self.assertEqual(buf2.total_writes, buf.total_writes)
                np.testing.assert_array_equal(buf2.slot_generation, buf.slot_generation)

                # 默认 save_arrays 保持旧 TD3 格式（不写 slot_generation），兼容旧加载
                legacy_p = Path(td) / "legacy.npz"
                legacy_meta = buf.save_arrays(legacy_p)
                self.assertNotIn("has_slot_generation", legacy_meta)
                with np.load(legacy_p) as ld:
                    self.assertNotIn("slot_generation", ld.files)
                buf_leg = ReplayBuffer(8, 2, capacity, seed=99)
                buf_leg.load_arrays(legacy_p, legacy_meta, require_slot_generation=False)
                self.assertEqual(int(buf_leg.slot_generation.max()), 0)
                with self.assertRaises(KeyError):
                    buf_leg.load_arrays(legacy_p, legacy_meta, require_slot_generation=True)

                # 负例：全零 slot_generation 拒绝
                zero_p = Path(td) / "zero_gen.npz"
                with np.load(npz_p) as orig:
                    d = {k: orig[k] for k in orig.files}
                d["slot_generation"] = np.zeros_like(d["slot_generation"])
                np.savez(zero_p, **d)
                with self.assertRaises(ValueError):
                    ReplayBuffer(8, 2, capacity, seed=1).load_arrays(zero_p, meta, require_slot_generation=True)

                # 负例：颠倒 slot_generation 拒绝
                rev_p = Path(td) / "rev_gen.npz"
                d["slot_generation"] = orig["slot_generation"][::-1].copy() if False else buf.slot_generation[: buf.size][::-1].copy()
                np.savez(rev_p, **d)
                with self.assertRaises(ValueError):
                    ReplayBuffer(8, 2, capacity, seed=1).load_arrays(rev_p, meta, require_slot_generation=True)

                # 负例：total_writes 与 size/position 不匹配拒绝
                bad_meta = copy.deepcopy(meta)
                bad_meta["total_writes"] = n_writes + 1
                with self.assertRaises(ValueError):
                    ReplayBuffer(8, 2, capacity, seed=1).load_arrays(npz_p, bad_meta, require_slot_generation=True)

    def test_sac_resume_exact_parity_and_deterministic_rng_isolation(self) -> None:
        rng = np.random.default_rng(101)
        cfg = {"name": "SAC", "hidden_sizes": [64, 64], "batch_size": 16, "buffer_size": 128}
        a1 = SACAgent(8, 2, cfg, device="cpu", seed=3)
        for idx in range(150):  # 触发环形覆盖
            slot, gen = a1.observe(_make_transition(rng, 8, 2))
            self.assertEqual(slot, idx % 128)
            self.assertEqual(gen, idx + 1)
        for _ in range(3):
            out = a1.update()
            self.assertIn("critic_loss", out)
            self.assertIn("actor_loss", out)
            self.assertIn("entropy_term", out)
            self.assertIn("action_sat_frac", out)
        self.assertEqual(a1.update_count, 3)
        self.assertEqual(a1.critic_update_count, 3)
        self.assertEqual(a1.actor_update_count, 3)

        # 确定性推理绝不推进 self.rng
        probe = rng.standard_normal((5, 8)).astype(np.float32)
        rng_before = a1.rng.get_state().clone()
        det1 = a1.act_batch(probe, deterministic=True)
        det2 = a1.act(probe[0], deterministic=True)
        self.assertTrue(torch.equal(rng_before, a1.rng.get_state()))
        np.testing.assert_allclose(det1[0], det2, atol=1e-6, rtol=1e-6)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "latest.pt"
            st_dir = Path(td) / "resume_state"
            a1.save(ckpt, {"step": 150})
            ts = a1.save_training_state(st_dir)

            a2 = SACAgent(8, 2, cfg, device="cpu", seed=999)
            a2.load(ckpt)
            a2.load_training_state(st_dir, ts)

            # 恢复后随机动作、首批采样、首次及二次更新与原实例逐位一致
            np.testing.assert_array_equal(a1.act_batch(probe, deterministic=False), a2.act_batch(probe, deterministic=False))
            for _ in range(2):
                l1 = a1.update()
                l2 = a2.update()
                self.assertEqual(float(l1["critic_loss"].item()), float(l2["critic_loss"].item()))
                self.assertEqual(float(l1["actor_loss"].item()), float(l2["actor_loss"].item()))
            for k in a1.actor.state_dict():
                self.assertTrue(torch.equal(a1.actor.state_dict()[k], a2.actor.state_dict()[k]))
            for k in a1.std_head.state_dict():
                self.assertTrue(torch.equal(a1.std_head.state_dict()[k], a2.std_head.state_dict()[k]))
            for k in a1.critic.state_dict():
                self.assertTrue(torch.equal(a1.critic.state_dict()[k], a2.critic.state_dict()[k]))
            for k in a1.critic_target.state_dict():
                self.assertTrue(torch.equal(a1.critic_target.state_dict()[k], a2.critic_target.state_dict()[k]))

            # 负例：损坏 rng_state 必须报错（禁止静默重置）
            bad_ts = copy.deepcopy(ts)
            bad_ts["rng_state"] = torch.zeros(4, dtype=torch.uint8)
            a3 = SACAgent(8, 2, cfg, device="cpu", seed=7)
            a3.load(ckpt)
            with self.assertRaises(RuntimeError):
                a3.load_training_state(st_dir, bad_ts)

    def test_empty_priority_pool_equivalence_with_native_sac(self) -> None:
        rng = np.random.default_rng(55)
        cfg = {"name": "SAC", "hidden_sizes": [64, 64], "batch_size": 16, "buffer_size": 128}
        online_cfg, _, _ = load_online_coevolution_config()
        a_native = SACAgent(8, 2, cfg, device="cpu", seed=12)
        a_hooked = SACAgent(8, 2, cfg, device="cpu", seed=12)
        for _ in range(40):
            tr = _make_transition(rng, 8, 2)
            a_native.observe(tr)
            a_hooked.observe(tr)

        hook = ErrorReplayHook(
            seed=0,
            f0_path="dummy_f0.pt",
            d1_npz_path="dummy_d1.npz",
            splits_json_path="dummy_sp.json",
            online_cfg=online_cfg,
            device="cpu",
        )
        for step in range(40, 45):
            l_nat = a_native.update()
            l_hk = hook.update_agent(a_hooked, current_step=step)
            self.assertEqual(float(l_nat["critic_loss"].item()), float(l_hk["critic_loss"].item()))
            self.assertEqual(float(l_nat["actor_loss"].item()), float(l_hk["actor_loss"].item()))
        self.assertEqual(hook._td3_updates_empty_priority, 5)
        self.assertEqual(hook._td3_updates_with_priority, 0)
        for k in a_native.actor.state_dict():
            self.assertTrue(torch.equal(a_native.actor.state_dict()[k], a_hooked.actor.state_dict()[k]))
        for k in a_native.std_head.state_dict():
            self.assertTrue(torch.equal(a_native.std_head.state_dict()[k], a_hooked.std_head.state_dict()[k]))
        for k in a_native.critic.state_dict():
            self.assertTrue(torch.equal(a_native.critic.state_dict()[k], a_hooked.critic.state_dict()[k]))

    def test_sac_error_replay_overwrite_expiry_and_exploration_marking(self) -> None:
        """验证 SAC 下的漏报入队、回放槽覆写失效、50k 步过期淘汰与探索动作标记。"""
        rng = np.random.default_rng(77)
        cfg = {"name": "SAC", "hidden_sizes": [32, 32], "batch_size": 10, "buffer_size": 16}
        online_cfg, _, _ = load_online_coevolution_config()
        sac = SACAgent(8, 2, cfg, device="cpu", seed=9)
        hook = ErrorReplayHook(
            seed=0,
            f0_path="dummy_f0.pt",
            d1_npz_path="dummy_d1.npz",
            splits_json_path="dummy_sp.json",
            online_cfg=online_cfg,
            device="cpu",
            max_index_entries_override=6,
            expiry_main_steps_override=50,
            pre_event_context_steps_override=4,
        )
        hook._buffer_ref = sac.buffer
        # 写入 10 条转移，最后一条触发可行却碰撞的漏报（提权至多 5 条：事件步+前 4 步）
        for step in range(1, 11):
            tr = _make_transition(rng, 8, 2)
            slot, gen = sac.observe(tr)
            hook._buffer_ref = sac.buffer
            is_evt = step == 10
            leg_ev = (
                {
                    "worker_id": 0,
                    "episode_idx": 0,
                    "target_index": 2,
                    "had_collision": True,
                    "damage_delta": 0.12,
                    "started_with_pred": {
                        "target_index": 2,
                        "p_coll_mean": 0.08,
                        "p_coll_ucb": 0.15,
                        "dmg_ucb": 0.05,
                        "feasible": True,
                        "predictor_version": 0,
                    },
                }
                if is_evt
                else None
            )
            hook.on_transition(
                global_step=step,
                worker_id=0,
                slot=slot,
                generation=gen,
                prev_state=tr["state"],
                action=tr["action"],
                reward=tr["reward"],
                next_state=tr["next_state"],
                terminated=False,
                truncated=False,
                step_meta={
                    "episode_idx": 0,
                    "prev_target_index": 2,
                    "step_collision": is_evt,
                    "step_damage": 0.12 if is_evt else 0.0,
                    "leg_completed_event": leg_ev,
                },
                is_exploration_action=True,
            )
        self.assertEqual(hook.valid_pool_size, 5)
        self.assertEqual(hook._total_enqueued_exploration_transitions, 5)

        # 用优先样本执行 1 次 SAC 更新
        losses = hook.update_agent(sac, current_step=12)
        self.assertIn("critic_loss", losses)
        self.assertIn("actor_loss", losses)
        self.assertEqual(hook._td3_updates_with_priority, 1)

        # 环形覆写槽位（buffer_size=16，再写 14 条覆写 slots 0..7，含已入队的 slots 5..7）
        for step in range(11, 25):
            tr = _make_transition(rng, 8, 2)
            slot, gen = sac.observe(tr)
            hook.on_transition(
                global_step=step,
                worker_id=1,
                slot=slot,
                generation=gen,
                prev_state=tr["state"],
                action=tr["action"],
                reward=tr["reward"],
                next_state=tr["next_state"],
                terminated=False,
                truncated=False,
                step_meta=None,
                is_exploration_action=True,
            )
        self.assertEqual(hook.valid_pool_size, 2)  # slots 8, 9 存活；5, 6, 7 已覆写失效
        self.assertEqual(hook._total_invalidated_overwritten, 3)

        # 推进到过期步数（expiry_main_steps=50，created_step=9/10 在 step=60 全部过期）
        self.assertEqual(hook.validate_and_prune(sac.buffer, current_step=60), 0)
        self.assertEqual(hook._total_invalidated_expired, 2)

    def test_sac_isolated_diag_eval_and_snapshot_do_not_perturb_training(self) -> None:
        """验证适应期隔离诊断与诊断快照不提前 flush pending_updates，不改变 SAC 训练随机流与末点权重。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            smoke_sc = _create_smoke_scenes(td_p / "scenes")
            val_p = Path(smoke_sc["val_suite_path"])
            pretrain_p = _make_tiny_sac512_pretrain_ckpt(td_p / "pretrain")
            online_cfg, online_sha, _ = load_online_coevolution_config()
            exp_cfg = build_exp04_config_dict(online_cfg=online_cfg, online_cfg_sha256=online_sha, smoke=True)
            hp = exp_cfg["hyperparams"]
            algo = exp_cfg["controller_algorithm"]

            # 临时用 dummy nearest decision 避免需先训练 F0，聚焦检验 trainer 隔离性
            def _make_cfg(out_sub: Path) -> dict:
                c = build_sac_p_train_config(
                    stage_label="iso_test",
                    seed=0,
                    f0_ckpt=val_p,  # 马上替换为 nearest
                    val_suite_path=val_p,
                    output_root=out_sub,
                    total_timesteps=32,
                    hp=hp,
                    algo_cfg=algo,
                    device="cpu",
                    env_seed_override=0,
                    smoke=True,
                )
                c["decision"] = {"strategy": "nearest"}
                c["validation_decision"] = {"strategy": "nearest"}
                return c

            r_plain = run_trainer(
                _make_cfg(td_p / "plain"),
                "closed",
                0,
                run_id="plain",
                device="cpu",
                pretrained=pretrain_p,
                save_resume_state=True,
                diagnostic_snapshot_every=None,
                diagnostic_eval_steps=None,
            )
            r_diag = run_trainer(
                _make_cfg(td_p / "diag"),
                "closed",
                0,
                run_id="diag",
                device="cpu",
                pretrained=pretrain_p,
                save_resume_state=True,
                diagnostic_snapshot_every=12,
                diagnostic_eval_steps=[0, 12, 16, 20, 32],
            )

            ck_plain = torch.load(r_plain / "models" / "latest.pt", map_location="cpu", weights_only=True)
            ck_diag = torch.load(r_diag / "models" / "latest.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ck_plain["update_count"], ck_diag["update_count"])
            self.assertEqual(ck_plain["critic_update_count"], ck_diag["critic_update_count"])
            self.assertEqual(ck_plain["actor_update_count"], ck_diag["actor_update_count"])
            for comp in ("actor", "std_head", "critic", "critic_target"):
                for k in ck_plain[comp]:
                    self.assertTrue(
                        torch.equal(ck_plain[comp][k], ck_diag[comp][k]),
                        f"隔离诊断/快照改变了 {comp}.{k}",
                    )
            tsum_diag = json.loads((r_diag / "training_summary.json").read_text(encoding="utf-8"))
            diag_steps = [d["step"] for d in tsum_diag["adaptation_diagnostics"]]
            self.assertEqual(diag_steps, [0, 12, 16, 20, 32])
            # 12/20 非 regular validation (frequency=16)，须标记 reused_regular_validation=False
            by_step = {d["step"]: d for d in tsum_diag["adaptation_diagnostics"]}
            self.assertTrue(by_step[0]["reused_regular_validation"])
            self.assertFalse(by_step[12]["reused_regular_validation"])
            self.assertTrue(by_step[16]["reused_regular_validation"])
            self.assertFalse(by_step[20]["reused_regular_validation"])
            self.assertTrue(by_step[32]["reused_regular_validation"])


class TestConfirmSeedsAndLocalExp03ReadOnly(unittest.TestCase):
    """验证真实 400 个 confirm_v3 实际 case seed 禁用集合及本地 TD3 P（exp03_5fb63d58）只读加载。"""

    def test_real_confirm_v3_has_400_seeds_and_rejects_d0_overlap(self) -> None:
        scene_root = project_path(REL_CONFIRM_SCENE_ROOT)
        p3b_mp = project_path(REL_PHASE3B_MANIFEST)
        if not scene_root.is_dir() or not p3b_mp.is_file():
            self.skipTest("缺少 confirm_v3_600k 场景文件")
        bindings = load_and_verify_confirm_v3_bindings_from_root(scene_root, p3b_mp)
        confirm_seeds = _extract_verified_confirm_case_seeds(bindings, smoke=False)
        self.assertEqual(len(confirm_seeds), 400)

        # 负例：含任一 confirm_v3 case seed 的合成 D0 必须被拒绝
        bad_seed = min(confirm_seeds)
        with tempfile.TemporaryDirectory() as td:
            bad_d0 = Path(td) / "bad_d0.npz"
            np.savez(
                bad_d0,
                episode_id=np.array([500000, bad_seed], dtype=np.int64),
                y_coll=np.array([0.0, 1.0], dtype=np.float32),
            )
            with self.assertRaises(RuntimeError):
                audit_d0_episode_ids(
                    bad_d0,
                    expected_seed_start=500000,
                    expected_num_legs=2,
                    scene_bindings=bindings,
                    smoke=False,
                )

    def test_local_exp03_5fb63d58_readonly_loader(self) -> None:
        e3_root = project_path(DEFAULT_LOCAL_EXP03_P_ROOT)
        scene_root = project_path(REL_CONFIRM_SCENE_ROOT)
        p3b_mp = project_path(REL_PHASE3B_MANIFEST)
        if not e3_root.is_dir() or not scene_root.is_dir():
            self.skipTest("缺少本地 exp03_5fb63d58 归档")
        bindings = load_and_verify_confirm_v3_bindings_from_root(scene_root, p3b_mp)
        scene_digest = {
            "phase3b_manifest_sha256": bindings.get("phase3b_manifest_sha256"),
            "num_scene_files": int(bindings["num_scene_files"]),
            "iid_sha256": bindings["iid_confirm_320"]["sha256"],
            "iid_num_cases": int(bindings["iid_confirm_320"]["num_cases"]),
            "continual_tracks": [
                {"track_id": t["track_id"], "sha256": t["sha256"], "num_cases": int(t["num_cases"])}
                for t in bindings["continual_dynamic"]["tracks"]
            ],
        }
        p_evals, p_bind = _load_readonly_exp03_arm_p(
            e3_root,
            [0, 1, 2],
            bindings,
            expected_online_cfg_sha=EXPECTED_ONLINE_COEVO_CONFIG_SHA256,
            expected_scene_digest=scene_digest,
        )
        self.assertEqual(len(p_evals), 3)
        for s in (0, 1, 2):
            self.assertEqual(len(p_evals[s]["iid_confirm_320"]), 320)
            self.assertEqual(len(p_evals[s]["continual_dynamic"]), 80)
        from experiments.coevo_benchmark.eval_ablation_suite import compute_arm_summary

        p_sum = compute_arm_summary(p_evals, [0, 1, 2], smoke=False)
        self.assertAlmostEqual(p_sum["by_scene"]["iid_confirm_320"]["metrics"]["cf_sr"]["mean"], 84.1667, places=3)
        self.assertAlmostEqual(p_sum["by_scene"]["iid_confirm_320"]["metrics"]["pl"]["mean"], 848.9948, places=3)


class TestSameOrderEfficiencyAndMarkdown(unittest.TestCase):
    """验证共同无碰撞成功且实际访问顺序相同指标（缺字段不推断）与 Markdown 百分比尺度修正。"""

    def test_same_order_cf_efficiency_and_missing_visit_order_not_inferred(self) -> None:
        def _rec(cid: str, sd: int, cf: bool, pl: float, ec: float, vo: list[int] | None, tid: str | None = None) -> dict:
            r: dict = {
                "case_id": cid,
                "seed": sd,
                "category": "random_dynamic_8",
                "success": cf,
                "collision": False,
                "path_length": pl,
                "energy_proxy": ec,
            }
            if vo is not None:
                r["visit_order"] = vo
            if tid is not None:
                r["track_id"] = tid
            return r

        e_first = {
            0: {
                "iid_confirm_320": [
                    _rec("c0", 1, True, 900.0, 500.0, [0, 1, 2]),
                    _rec("c1", 2, True, 850.0, 400.0, [2, 1, 0]),  # 顺序不同
                    _rec("c2", 3, True, 800.0, 300.0, None),       # 缺字段不推断
                ],
                "continual_dynamic": [
                    _rec("t0_0", 10, True, 910.0, 510.0, [0, 1], tid="track_00"),
                ],
            }
        }
        e_second = {
            0: {
                "iid_confirm_320": [
                    _rec("c0", 1, True, 920.0, 550.0, [0, 1, 2]),
                    _rec("c1", 2, True, 870.0, 420.0, [0, 1, 2]),
                    _rec("c2", 3, True, 810.0, 310.0, [0, 1, 2]),
                ],
                "continual_dynamic": [
                    _rec("t0_0", 10, True, 900.0, 500.0, [0, 1], tid="track_00"),
                ],
            }
        }
        res = compute_same_order_cf_efficiency_deltas(e_first, e_second, [0], pair_label="SAC_P - P")
        iid = res["by_scene"]["iid_confirm_320"]
        self.assertEqual(iid["common_cf_success_n_per_seed"], [3])
        self.assertEqual(iid["common_cf_same_order_n_per_seed"], [1])
        self.assertEqual(iid["missing_visit_order_in_common_cf_total"], 1)
        self.assertAlmostEqual(iid["same_order_cf_pl_delta"]["mean"], -20.0)
        self.assertAlmostEqual(iid["same_order_cf_ec_delta"]["mean"], -50.0)
        self.assertAlmostEqual(iid["coverage_of_common_cf"]["mean"], 1.0 / 3.0)


class TestExp04EndToEndSmokeAndCrossRootAggregate(unittest.TestCase):
    """端到端隔离短流程：export_config -> d0_f0 -> pre_500k -> collect_d1 -> migration_smoke -> post_1m -> eval -> 换根只读 aggregate + 负例。"""

    def _build_matching_fake_exp03_p_archive(
        self,
        exp03_dir: Path,
        exp04_dir: Path,
        seeds: list[int],
        scene_digest: dict,
        online_cfg_sha: str,
    ) -> None:
        """从冒烟 SAC-P 评估产物构造符合 exp03 原生契约的合成 TD3 P 归档，用于验证跨分支只读配对汇总。"""
        exp03_dir.mkdir(parents=True, exist_ok=True)
        fake_f0_sha = "a" * 64
        mf = {
            "experiment_id": "exp03_error_replay",
            "physics_version": "rigid_damage_v2",
            "online_coevolution_config_sha256": online_cfg_sha,
            "upstream": {"f0_sha256": fake_f0_sha},
            "scene_bindings": scene_digest,
        }
        mf_p = exp03_dir / "exp03_manifest.json"
        atomic_write_json(mf_p, mf)
        mf_sha = sha256_file(mf_p)
        atomic_write_text(exp03_dir / "exp03_manifest.sha256", f"{mf_sha}  exp03_manifest.json\n")

        for s in seeds:
            fake_ctrl_sha = f"{s}" * 64
            fake_ver_sha = f"b{s}" * 32
            bdir = exp03_dir / "train" / "branch_p_1m" / "TD3" / "pi1_finetune" / f"branch_p_1m_s{s}" / "closed" / f"seed_{s}"
            atomic_write_json(
                bdir / "branch_p_done.json",
                {
                    "seed": s,
                    "manifest_sha256": mf_sha,
                    "latest_ckpt_sha256": fake_ctrl_sha,
                    "last_active_version_id": 1,
                    "last_active_version_sha256": fake_ver_sha,
                },
            )
            src_ev = exp04_dir / "eval" / "arm_SAC_P" / f"seed_{s}"
            dst_ev = exp03_dir / "eval" / "arm_P" / f"seed_{s}"
            for split in ("iid_confirm_320", "continual_dynamic"):
                recs = json.loads((src_ev / split / "episodes.json").read_text(encoding="utf-8"))
                # 微调 path_length 以验证配对差值非零且方向为 SAC_P - P
                for r in recs:
                    r["path_length"] = float(r.get("path_length", 10.0)) + 5.0
                atomic_write_json(dst_ev / split / "episodes.json", recs)
            iid_sha = sha256_file(dst_ev / "iid_confirm_320" / "episodes.json")
            cont_sha = sha256_file(dst_ev / "continual_dynamic" / "episodes.json")
            atomic_write_json(
                dst_ev / "eval_meta.json",
                {
                    "arm": "P",
                    "seed": s,
                    "manifest_sha256": mf_sha,
                    "safestep_enabled": False,
                    "controller_ckpt_sha256": fake_ctrl_sha,
                    "capability_ckpt_sha256": fake_f0_sha,
                    "iid_episodes_sha256": iid_sha,
                    "continual_episodes_sha256": cont_sha,
                    "wall_seconds": 1.0,
                },
            )
            atomic_write_json(
                dst_ev / "arm_p_eval_binding.json",
                {
                    "arm": "P",
                    "seed": s,
                    "online_residual_version_id": 1,
                    "online_residual_version_sha256": fake_ver_sha,
                },
            )

    def test_full_smoke_pipeline_drive_sync_and_cross_root_readonly_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_root = root / "inputs"
            in_root.mkdir()
            smoke_sc = _create_smoke_scenes(in_root / "scenes")
            atomic_write_json(in_root / "_smoke_scene_bindings.json", smoke_sc)
            pretrain_p = _make_tiny_sac512_pretrain_ckpt(root / "pretrain")
            out_root = root / "run_exp04"
            drive_root = root / "drive_exp04"

            # 1) export_config（离线）
            exp_res = run_exp04_sac_p(mode="export_config", output_root=root / "cfg_export", smoke=False)
            self.assertEqual(exp_res["online_coevolution_config_sha256"], EXPECTED_ONLINE_COEVO_CONFIG_SHA256)
            self.assertEqual(exp_res["config"]["d0_f0"]["f0_epochs"], 35)
            self.assertEqual(exp_res["config"]["controller_algorithm"]["batch_size"], 512)
            self.assertEqual(exp_res["config"]["controller_algorithm"]["hidden_sizes"], [512, 512])
            self.assertEqual(exp_res["config"]["hyperparams"]["expected_midpoint_critic_updates"], 237_500)
            self.assertEqual(exp_res["config"]["hyperparams"]["expected_midpoint_actor_updates"], 237_500)
            self.assertEqual(exp_res["config"]["hyperparams"]["expected_total_critic_updates"], 487_500)
            self.assertEqual(exp_res["config"]["hyperparams"]["expected_total_actor_updates"], 487_500)

            common_kw = dict(
                input_root=in_root,
                output_root=out_root,
                drive_sync_dir=drive_root,
                device="cpu",
                smoke=True,
                collect_workers=4,
                d0_num_legs=48,
                d1_num_legs=48,
                sac_pretrain_override=pretrain_p,
            )

            # 2) d0_f0 -> pre_500k -> collect_d1 -> migration_smoke -> post_1m -> eval（双种子 0, 1）
            r_d0 = run_exp04_sac_p(mode="d0_f0", seeds=[0, 1], **common_kw)
            self.assertEqual(r_d0["d0_f0"]["f0_epochs"], 2)
            self.assertTrue((drive_root / "d0_f0" / "d0_f0_done.json").is_file())

            r_pre = run_exp04_sac_p(mode="pre_500k", seeds=[0, 1], **common_kw)
            for s in ("0", "1"):
                self.assertEqual(r_pre["pre_500k"][s]["actual_critic_updates"], 9)
                self.assertEqual(r_pre["pre_500k"][s]["actual_actor_updates"], 9)

            r_d1 = run_exp04_sac_p(mode="collect_d1", seeds=[0, 1], **common_kw)
            for s in ("0", "1"):
                self.assertFalse(r_d1["midpoint_d1"][s]["train_f1"])
                self.assertGreater(r_d1["midpoint_d1"][s]["partitions"]["anchor_from_train"]["row_count"], 0)

            r_mig = run_exp04_sac_p(mode="migration_smoke", seeds=[0, 1], **common_kw)
            for s in ("0", "1"):
                self.assertTrue(r_mig["per_seed"][s]["clone_parity_verified"])
                self.assertGreater(r_mig["per_seed"][s]["buffer_slot_generation_max"], 0)

            run_exp04_sac_p(mode="post_1m", seeds=[0, 1], **common_kw)
            r_eval = run_exp04_sac_p(mode="eval", seeds=[0, 1], **common_kw)
            self.assertIn("SAC_P", r_eval["arms_summary"])

            # 校验 500k 完整续训态、评估绑定与 Drive 快照布局（无 pre500k_ 前缀）
            for s in (0, 1):
                self.assertTrue(
                    (drive_root / f"train/sac_500k/SAC/pi1_finetune/sac_500k_s{s}/closed/seed_{s}/resume_state/replay_buffer.npz").is_file()
                )
                self.assertTrue((drive_root / f"eval/arm_SAC_P/seed_{s}/arm_sac_p_eval_binding.json").is_file())
                drive_snap_dir = drive_root / "snapshots" / f"seed_{s}"
                self.assertTrue(drive_snap_dir.is_dir())
                for child in drive_snap_dir.iterdir():
                    self.assertTrue(child.name.startswith("step_"), f"快照目录名不应含 pre500k_ 前缀：{child.name}")

            # 3) 模拟 Drive 下载回本地的异机换根布局（从 drive_root 复制，branch 内不含 snapshots/，仅根 snapshots/ 保留）
            reloc_out = root / "relocated_drive_exp04"
            shutil.copytree(drive_root, reloc_out)
            # 模拟下载排除规则：仅删 snapshots/seed_*/step_*/resume_state/replay_buffer.npz，保留 coevolution_state 与 500k 完整态
            for ex_p in reloc_out.glob("snapshots/seed_*/step_*/resume_state/replay_buffer.npz"):
                ex_p.unlink()
            fake_p_root = root / "fake_exp03_p"
            mf_obj = json.loads((reloc_out / "exp04_manifest.json").read_text(encoding="utf-8"))
            self._build_matching_fake_exp03_p_archive(
                fake_p_root,
                reloc_out,
                [0, 1],
                mf_obj["scene_bindings"],
                mf_obj["online_coevolution_config_sha256"],
            )

            with (
                mock.patch("experiments.coevo_benchmark.run_exp04_sac_p.run_trainer", side_effect=AssertionError("aggregate 不得训练")),
                mock.patch("experiments.coevo_benchmark.run_exp04_sac_p.evaluate_arm_seed", side_effect=AssertionError("aggregate 不得推理")),
            ):
                r_agg = run_exp04_sac_p(
                    mode="aggregate",
                    input_root=in_root,
                    output_root=reloc_out,
                    seeds=[0, 1],
                    device="cpu",
                    smoke=True,
                    collect_workers=4,
                    d0_num_legs=48,
                    d1_num_legs=48,
                    sac_pretrain_override=pretrain_p,
                    local_exp03_p_root=fake_p_root,
                )

            self.assertIn("SAC_P_minus_P", r_agg["paired_comparisons"])
            self.assertIn("SAC_P_minus_P", r_agg["same_order_cf_efficiency"])
            self.assertIn("SAC_P_minus_P", r_agg["paired_unseen_miss_deltas"])
            for s in (0, 1):
                st_ov = r_agg["overhead_ledger"]["per_seed"][f"seed_{s}"]["storage_overhead_bytes"]
                self.assertIsNotNone(st_ov["latest_snapshot_state_file_bytes"])
                self.assertGreater(int(st_ov["latest_snapshot_state_file_bytes"]), 0)
            md = _render_exp04_markdown(r_agg)
            # 确认 Markdown 百分比未重复乘 100（绝不出现 1000.00 之类异常值）
            self.assertNotIn("1000.00", md)
            self.assertIn("ΔCF-SR (pp)", md)

            # 4) 负例：移走 eval_meta.json 后 aggregate 必须报错拒绝
            (reloc_out / "eval" / "arm_SAC_P" / "seed_0" / "eval_meta.json").unlink()
            with self.assertRaises(FileNotFoundError):
                run_exp04_sac_p(
                    mode="aggregate",
                    input_root=in_root,
                    output_root=reloc_out,
                    seeds=[0, 1],
                    device="cpu",
                    smoke=True,
                    collect_workers=4,
                    d0_num_legs=48,
                    d1_num_legs=48,
                    sac_pretrain_override=pretrain_p,
                )


if __name__ == "__main__":
    unittest.main()
