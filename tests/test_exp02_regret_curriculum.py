"""实验 2（exp/02-regret-curriculum）与共享在线残差能力更新引擎的完整回归测试。"""

from __future__ import annotations

import copy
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
from Decision.coevo.models import JointFlowMatchingCapability, OnlineResidualCapabilityHead
from Decision.coevo.selector import CoEvoDreamSelector, clear_model_cache
from Env.env import USVEnv
from Env.vec_env import ParallelVecEnv
from experiments.coevo_benchmark.eval_ablation_suite import evaluate_arm_seed
import experiments.coevo_benchmark.eval_ablation_suite as eval_ablation_mod
from experiments.coevo_benchmark.exp02_regret_curriculum import RegretCurriculumHook
from experiments.coevo_benchmark.input_migration import atomic_write_json, atomic_write_text, sha256_file
from experiments.coevo_benchmark.online_capability import (
    OnlineCapabilityUpdater,
    _compute_ucb_from_logits,
    build_d1_anchor_split,
    load_online_coevolution_config,
    rollout_deterministic_leg,
)
from experiments.coevo_benchmark.run_ablation_group_a import (
    _create_smoke_scenes,
    build_ablation_td3_config,
)
from experiments.coevo_benchmark.run_exp02_regret_curriculum import (
    REL_F0_CKPT,
    REL_VAL_SUITE,
    _rel_midpoint_f1_dir,
    _rel_shared_500k_dir,
    run_exp02,
)
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, create_encoder
from trainer import train as run_trainer


def _make_synthetic_f0_ckpt(path: Path, *, seed: int = 0) -> str:
    torch.manual_seed(seed)
    model = JointFlowMatchingCapability(hidden_dim=128, flow_dim=256, num_blocks=2)
    model.coll_temperature.fill_(0.65)
    norm_stats = {
        "cost_mean": [110.0, 40.0, 68000.0, 0.58, 3.38],
        "cost_std": [66.0, 29.0, 49000.0, 0.68, 2.65],
    }
    payload = {
        "model_type": "coevo_cfm",
        "arch": {"hidden_dim": 128, "flow_dim": 256, "num_blocks": 2},
        "norm_stats": norm_stats,
        "round": 0,
        "metrics": {},
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return sha256_file(path)


def _make_synthetic_d1_and_splits(
    d1_path: Path,
    splits_path: Path,
    *,
    seed: int = 0,
    n_train_eps: int = 20,
    legs_per_ep: int = 4,
) -> tuple[str, str]:
    rng = np.random.default_rng(1000 + int(seed))
    train_eps = list(range(1_500_000 + seed * 20_000, 1_500_000 + seed * 20_000 + n_train_eps))
    val_sel = [train_eps[-1] + 1, train_eps[-1] + 2]
    val_cal = [train_eps[-1] + 3, train_eps[-1] + 4]
    val_ev = [train_eps[-1] + 5, train_eps[-1] + 6]
    all_eps = train_eps + val_sel + val_cal + val_ev
    ep_ids = np.repeat(np.asarray(all_eps, dtype=np.int64), legs_per_ep)
    n = len(ep_ids)
    ego = rng.normal(0.0, 0.5, size=(n, 26)).astype(np.float32)
    obs = rng.normal(0.0, 0.5, size=(n, 12, 11)).astype(np.float32)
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

    d1_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        d1_path,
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
    splits_payload = {
        "anchor_train_only": False,
        "train_episode_ids": train_eps,
        "val_select_episode_ids": val_sel,
        "val_calib_episode_ids": val_cal,
        "val_eval_episode_ids": val_ev,
    }
    atomic_write_json(splits_path, splits_payload)
    return sha256_file(d1_path), sha256_file(splits_path)


def _make_fake_exp02_workspace(base: Path, seeds: list[int] = (0,), *, gradient_steps: int | None = None) -> dict[str, Path]:
    in_root = base / "inputs"
    in_root.mkdir(parents=True, exist_ok=True)
    f0_path = in_root / REL_F0_CKPT
    f0_sha = _make_synthetic_f0_ckpt(f0_path, seed=42)

    smoke_sc = _create_smoke_scenes(in_root / "_smoke_scenes")
    val_src = Path(smoke_sc["val_suite_path"])
    val_dst = in_root / REL_VAL_SUITE
    val_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(val_src, val_dst)
    atomic_write_json(in_root / "_smoke_scene_bindings.json", smoke_sc["scene_bindings"])

    # 先造一个合法的 pi1_direct 预训练检查点供 mock shared_500k 启动使用
    pretrain_ckpt = base / "fake_pretrain_best.pt"
    probe_env = build_env(make_dynamic_patrol_task(num_waypoints=4, max_steps=15), "closed")
    try:
        probe_enc = create_encoder(probe_env, {"profile": "local_goal"})
        probe_agent = Agent(probe_enc.state_dim, 2, {"batch_size": 16, "buffer_size": 2048}, "cpu", seed=0)
        probe_agent.save(
            pretrain_ckpt,
            {
                "experiment": "pi1_direct",
                "seed": 0,
                "global_step": 100,
                "training_budget_steps": 100,
                "encoder": probe_enc.to_dict(),
            },
        )
    finally:
        probe_env.close()

    # 为每个种子生成真实 shared_500k 烟雾分叉点（batch_size=16, midpoint_steps=32）与对应 D1/splits
    for s in seeds:
        s500_rel = _rel_shared_500k_dir(s)
        s500_root = in_root / "Results/coevo_experiments/ablation_wosafestep/train/shared_500k"
        cfg = build_ablation_td3_config(
            stage_label=f"shared_500k_s{s}",
            seed=s,
            cfm_ckpt=f0_path,
            val_suite_path=val_dst,
            output_root=s500_root,
            total_timesteps=32,
            device="cpu",
            num_envs=2,
            env_seed_override=s,
            smoke=True,
        )
        cfg["algorithm"]["batch_size"] = 16
        if gradient_steps is not None:
            cfg["training"]["gradient_steps"] = int(gradient_steps)
        run_trainer(
            cfg,
            "closed",
            s,
            run_id=f"shared_500k_s{s}",
            device="cpu",
            pretrained=pretrain_ckpt,
            save_resume_state=True,
        )
        s500_dir = in_root / s500_rel
        latest_sha = sha256_file(s500_dir / "models" / "latest.pt")
        tstate_sha = sha256_file(s500_dir / "resume_state" / "trainer_state.pt")
        buf_sha = sha256_file(s500_dir / "resume_state" / "replay_buffer.npz")
        gs_eff = int(cfg["training"]["gradient_steps"])
        atomic_write_json(
            s500_dir / "shared_500k_done.json",
            {
                "seed": int(s),
                "manifest_sha256": None,
                "decision_model_sha256": f0_sha,
                "latest_ckpt_sha256": latest_sha,
                "resume_trainer_state_sha256": tstate_sha,
                "resume_buffer_sha256": buf_sha,
                "actual_new_env_steps": 32,
                "actual_critic_updates": 9 * gs_eff,
            },
        )

        mid_dir = in_root / _rel_midpoint_f1_dir(s)
        d1_p = mid_dir / f"d1_s{s}_24k.npz"
        sp_p = mid_dir / f"f1_s{s}.splits.json"
        d1_sha, sp_sha = _make_synthetic_d1_and_splits(d1_p, sp_p, seed=s)
        atomic_write_json(
            mid_dir / "midpoint_f1_done.json",
            {
                "seed": int(s),
                "manifest_sha256": None,
                "source_500k_ckpt_sha256": latest_sha,
                "d1_dataset_sha256": d1_sha,
                "f1_splits_sha256": sp_sha,
            },
        )

    # 构造受限输入清单
    files = []
    for p in sorted(in_root.rglob("*")):
        if p.is_file() and p.name != "input_manifest.json" and not p.name.startswith("_smoke"):
            rel = p.relative_to(in_root).as_posix()
            files.append({"relpath": rel, "bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    mf_path = base / "input_manifest.json"
    atomic_write_json(
        mf_path,
        {
            "input_id": "test_exp02_inputs",
            "original_repo_root": str(in_root.resolve()),
            "files": files,
        },
    )
    atomic_write_text(mf_path.with_suffix(".sha256"), f"{sha256_file(mf_path)}  {mf_path.name}\n")
    return {"input_root": in_root, "input_manifest": mf_path, "f0_path": f0_path, "val_path": val_dst}


class TestExp02RegretCurriculum(unittest.TestCase):
    def setUp(self) -> None:
        clear_model_cache()
        torch.set_num_threads(1)

    def test_snapshot_fork_exact_parity_and_no_parent_pollution(self) -> None:
        cfg = make_dynamic_patrol_task(num_waypoints=6, max_steps=200)
        env = build_env(cfg, "closed")
        try:
            env.reset(seed=777)
            rng = np.random.default_rng(123)
            for _ in range(10):
                env.step(rng.uniform(-1.0, 1.0, size=2).astype(np.float32))

            rng_state_before = copy.deepcopy(env._sensor_rng.bit_generator.state)
            pose_before = (env.robot.x, env.robot.y, env.robot.theta, env.damage, env.step_count)
            snap = env.export_decision_snapshot()
            self.assertEqual(env._sensor_rng.bit_generator.state, rng_state_before)
            self.assertEqual((env.robot.x, env.robot.y, env.robot.theta, env.damage, env.step_count), pose_before)

            fork = USVEnv.from_decision_snapshot(snap)
            try:
                for _ in range(25):
                    act = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                    o1, r1, t1, tr1, i1 = env.step(act)
                    o2, r2, t2, tr2, i2 = fork.step(act)
                    self.assertAlmostEqual(r1, r2, places=12)
                    self.assertEqual((t1, tr1), (t2, tr2))
                    np.testing.assert_allclose(o1["ego"], o2["ego"], atol=1e-7)
                    np.testing.assert_allclose(o1["obstacles"], o2["obstacles"], atol=1e-7)
                    np.testing.assert_allclose(env.robot.position, fork.robot.position, atol=1e-12)
                    self.assertAlmostEqual(env.damage, fork.damage, places=12)
                    obs1 = [(o.x, o.y, o.vx, o.vy) for o in env._active_obstacles()]
                    obs2 = [(o.x, o.y, o.vx, o.vy) for o in fork._active_obstacles()]
                    np.testing.assert_allclose(obs1, obs2, atol=1e-12)
                    if t1 or tr1:
                        break
            finally:
                fork.close()

            # 强制选未访问目标合法；若将某点标记已访问则必须拒绝
            snap_bad = copy.deepcopy(snap)
            snap_bad["visited"][0] = 1
            with self.assertRaises(ValueError):
                USVEnv.from_decision_snapshot(snap_bad, forced_target_index=0)
        finally:
            env.close()

    def test_zero_residual_v0_bit_exact_with_f0_and_pre_temp_gate_coupling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f0_path = Path(td) / "f0.pt"
            _make_synthetic_f0_ckpt(f0_path, seed=11)
            payload = torch.load(f0_path, map_location="cpu", weights_only=False)
            model = JointFlowMatchingCapability(**payload["arch"])
            model.load_state_dict(payload["state_dict"])
            model.eval()

            zero_head = OnlineResidualCapabilityHead(hidden_dim=128, bottleneck_dim=64, eff_bound=0.5, coll_bound=0.5)
            zero_head.eval()

            rng = np.random.default_rng(7)
            ego = torch.from_numpy(rng.normal(0.0, 0.3, size=(6, 26)).astype(np.float32))
            obs = torch.from_numpy(rng.normal(0.0, 0.3, size=(6, 12, 11)).astype(np.float32))
            mask = torch.ones((6, 12), dtype=torch.float32)

            g1 = torch.Generator().manual_seed(999)
            g2 = torch.Generator().manual_seed(999)
            out_f0 = model.predict(ego, obs, mask, kappa=0.75, num_samples=8, num_steps=4, generator=g1)
            out_v0 = model.predict(
                ego, obs, mask, kappa=0.75, num_samples=8, num_steps=4, generator=g2, residual_head=zero_head
            )
            self.assertNotIn("p_coll_ucb_raw", out_v0)
            for k in ("cost_mean", "cost_ucb", "p_coll_mean", "p_coll_ucb", "dmg_ucb"):
                np.testing.assert_allclose(out_f0[k].numpy(), out_v0[k].numpy(), atol=0.0, rtol=0.0)

            # 非零残差验证：温度前加入碰撞残差 + 效率残差不污染 cost_mean_raw + 统一驱动 0.25/+25 硬门
            pos_head = OnlineResidualCapabilityHead(hidden_dim=128, bottleneck_dim=64, eff_bound=0.5, coll_bound=0.5)
            with torch.no_grad():
                pos_head.coll_out.bias.fill_(10.0)  # delta_coll ≈ +0.5
                pos_head.eff_out.bias.fill_(10.0)   # delta_eff ≈ +0.5
            pos_head.eval()
            g3 = torch.Generator().manual_seed(999)
            out_pos = model.predict(
                ego, obs, mask, kappa=0.75, num_samples=8, num_steps=4, generator=g3, residual_head=pos_head
            )
            # cost_mean_raw 与 F0 保持一致，而 cost_mean[:, :4] 增加约 +0.5
            np.testing.assert_allclose(out_pos["cost_mean_raw"].numpy(), out_f0["cost_mean"].numpy(), atol=1e-6)
            np.testing.assert_allclose(
                out_pos["cost_mean"][:, :4].numpy() - out_f0["cost_mean"][:, :4].numpy(),
                np.full((6, 4), 0.5, dtype=np.float32),
                atol=1e-4,
            )
            # 验证 _compute_ucb_from_logits 与 predict 逐公式一致（<1e-6）
            with torch.no_grad():
                h_leg = model.encoder(ego, obs, mask)
                g4 = torch.Generator().manual_seed(999)
                samples = model.sample_joint(h_leg, num_samples=8, num_steps=4, generator=g4)
                traj_s = samples[:, :, :32]
                ver_in = torch.cat([h_leg.unsqueeze(1).expand(6, 8, -1), traj_s], dim=-1).reshape(48, -1)
                ver_l = model.real_verifier(ver_in).view(6, 8, 3)[:, :, 0]
                pri_l = model.prior_risk_head(h_leg)[:, 0:1]
                base_logits = 0.6 * ver_l + 0.4 * pri_l
                _, dc = pos_head(h_leg)
                pm_ref, pu_ref = _compute_ucb_from_logits(
                    base_logits, dc, temp=float(model.coll_temperature.item()), kappa=0.75, cvar_alpha=0.25
                )
            np.testing.assert_allclose(pm_ref.numpy(), out_pos["p_coll_mean"].numpy(), atol=1e-6)
            np.testing.assert_allclose(pu_ref.numpy(), out_pos["p_coll_ucb"].numpy(), atol=1e-6)

            # 验证 selector._score_edges 的 0.25/+25 硬门受残差后 p_coll_ucb 直接驱动（无 p_coll_ucb_raw 旁路）
            sel = CoEvoDreamSelector({"strategy": "coevo_cfm", "model_path": str(f0_path), "device": "cpu"})
            pred_lo = {
                "cost_ucb": np.zeros((1, 5), dtype=np.float64),
                "cost_mean": np.zeros((1, 5), dtype=np.float64),
                "p_coll_ucb": np.array([0.20], dtype=np.float64),
                "p_fail_mean": np.array([0.05], dtype=np.float64),
                "dmg_ucb": np.array([0.05], dtype=np.float64),
            }
            pred_hi = dict(pred_lo, p_coll_ucb=np.array([0.30], dtype=np.float64))
            c_lo, f_lo = sel._score_edges(pred_lo, cur_damage=0.0, include_risk=True)
            c_hi, f_hi = sel._score_edges(pred_hi, cur_damage=0.0, include_risk=True)
            self.assertTrue(bool(f_lo[0]))
            self.assertFalse(bool(f_hi[0]))
            self.assertGreater(float(c_hi[0] - c_lo[0]), 25.0)

    def test_d1_anchor_split_deterministic_disjoint_and_rejects_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d1_p = Path(td) / "d1.npz"
            sp_p = Path(td) / "splits.json"
            _make_synthetic_d1_and_splits(d1_p, sp_p, seed=0, n_train_eps=30, legs_per_ep=3)
            r1 = build_d1_anchor_split(d1_p, sp_p, seed=0, anchor_episode_fraction=0.10)
            r2 = build_d1_anchor_split(d1_p, sp_p, seed=0, anchor_episode_fraction=0.10)
            self.assertEqual(r1["meta"]["anchor_episode_ids"], r2["meta"]["anchor_episode_ids"])
            self.assertEqual(r1["meta"]["anchor_episode_ids_sha256"], r2["meta"]["anchor_episode_ids_sha256"])

            anc_eps = set(r1["anchor_data"]["episode_id"].tolist())
            mix_eps = set(r1["mix_train_data"]["episode_id"].tolist())
            self.assertFalse(anc_eps & mix_eps)
            self.assertFalse(anc_eps & r1["forbidden_val_episode_set"])
            self.assertFalse(mix_eps & r1["forbidden_val_episode_set"])

            # 负例：splits.json 中 train 与 val 重叠必须报错
            bad_sp = json.loads(sp_p.read_text(encoding="utf-8"))
            bad_sp["val_eval_episode_ids"].append(bad_sp["train_episode_ids"][0])
            bad_p = Path(td) / "bad_splits.json"
            atomic_write_json(bad_p, bad_sp)
            with self.assertRaises(RuntimeError):
                build_d1_anchor_split(d1_p, bad_p, seed=0)

    def test_online_updater_frozen_f0_p95_rejection_rollback_and_empty_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            f0_p = td_p / "f0.pt"
            f0_sha = _make_synthetic_f0_ckpt(f0_p, seed=3)
            d1_p = td_p / "d1.npz"
            sp_p = td_p / "splits.json"
            _make_synthetic_d1_and_splits(d1_p, sp_p, seed=0, n_train_eps=20, legs_per_ep=4)
            online_cfg, _, _ = load_online_coevolution_config()
            test_cfg = copy.deepcopy(online_cfg)
            test_cfg["shared_online_capability"]["max_updates_per_window"] = 6
            test_cfg["shared_online_capability"]["batch_size"] = 32

            upd = OnlineCapabilityUpdater(
                f0_path=f0_p,
                d1_npz_path=d1_p,
                splits_json_path=sp_p,
                online_cfg=test_cfg,
                seed=0,
                device="cpu",
                versions_dir=td_p / "versions",
                expected_f0_sha256=f0_sha,
            )
            self.assertEqual(upd.published_version_id, 0)
            self.assertTrue((td_p / "versions" / "v000.pt").is_file())

            # 1) 空样本必须拒发
            rep_empty = upd.update_window(window_idx=1, trigger_step=550000, new_records=[])
            self.assertFalse(rep_empty["accepted"])
            self.assertEqual(rep_empty["reject_reason"], "no_valid_training_samples")
            self.assertEqual(upd.published_version_id, 0)

            # 2) 正常样本更新应通过并发布 v001，同时 F0 哈希完全不变
            rng = np.random.default_rng(55)
            good_recs = [
                {
                    "ego": rng.normal(0.0, 0.3, size=(26,)).astype(np.float32),
                    "obs": rng.normal(0.0, 0.3, size=(12, 11)).astype(np.float32),
                    "obs_mask": np.ones((12,), dtype=np.float32),
                    "cost_raw": np.array([80.0, 30.0, 50000.0, 0.4, 2.0], dtype=np.float32),
                    "y_coll": np.float32(1.0 if i % 3 == 0 else 0.0),
                    "y_fail": np.float32(0.0),
                    "episode_id": np.int64(9_000_000_000 + i),
                }
                for i in range(16)
            ]
            rep_acc = upd.update_window(window_idx=2, trigger_step=600000, new_records=good_recs)
            self.assertTrue(rep_acc["accepted"])
            self.assertEqual(upd.published_version_id, 1)
            self.assertTrue((td_p / "versions" / "v001.pt").is_file())
            upd.assert_f0_frozen()

            # 3) 强触发 P95 越界拒绝：必须保留 v001 且回滚 working_head 与优化器状态
            pub_before = {k: v.detach().clone() for k, v in upd.published_head.state_dict().items()}
            opt_before = copy.deepcopy(upd.optimizer.state_dict())
            upd.shared_cfg["anchor_ucb_p95_max_delta"] = 1e-7
            upd.shared_cfg["ema_alpha"] = 1.0
            for pg in upd.optimizer.param_groups:
                pg["lr"] = 0.05
            all_pos_recs = [dict(r, y_coll=np.float32(1.0), episode_id=np.int64(9_000_010_000 + i)) for i, r in enumerate(good_recs)]
            rep_rej = upd.update_window(window_idx=3, trigger_step=650000, new_records=all_pos_recs)
            self.assertFalse(rep_rej["accepted"])
            self.assertEqual(rep_rej["reject_reason"], "anchor_ucb_p95_exceeded")
            self.assertEqual(upd.published_version_id, 1)
            self.assertFalse((td_p / "versions" / "v002.pt").exists())
            for k, v in upd.published_head.state_dict().items():
                torch.testing.assert_close(v, pub_before[k], atol=0.0, rtol=0.0)
            self.assertEqual(
                len(upd.optimizer.state_dict()["state"]),
                len(opt_before["state"]),
            )

            # 4) 负例：在线样本若夹带锚点 episode_id 必须立即报错
            bad_ep = next(iter(upd.anchor_episode_set))
            with self.assertRaises(RuntimeError):
                upd.update_window(
                    window_idx=4,
                    trigger_step=700000,
                    new_records=[dict(good_recs[0], episode_id=np.int64(bad_ep))],
                )

    def test_worker_version_switch_activates_only_at_next_decision_with_ack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            f0_p = td_p / "f0.pt"
            _make_synthetic_f0_ckpt(f0_p, seed=5)
            # 写一个合法的 v001 残差文件
            h1 = OnlineResidualCapabilityHead(hidden_dim=128, bottleneck_dim=64, eff_bound=0.5, coll_bound=0.5)
            with torch.no_grad():
                h1.coll_out.bias.fill_(0.2)
            v1_path = td_p / "v001.pt"
            torch.save(
                {
                    "version_id": 1,
                    "arch": {"hidden_dim": 128, "bottleneck_dim": 64, "eff_bound": 0.5, "coll_bound": 0.5},
                    "state_dict": h1.state_dict(),
                },
                v1_path,
            )
            v1_sha = sha256_file(v1_path)

            stage_cfg = make_dynamic_patrol_task(num_waypoints=4, max_steps=10)
            dec_cfg = {
                "strategy": "coevo_cfm",
                "model_path": str(f0_p),
                "device": "cpu",
                "enable_online_calibration": False,
                "record_regret": True,
                "seed": 0,
            }
            vec = ParallelVecEnv(
                2,
                stage_cfg,
                {"profile": "local_goal"},
                decision_cfg=dec_cfg,
                base_seed=5000,
                return_step_meta=True,
                capture_decision_snapshots=True,
                snapshot_sample_every=1,
            )
            try:
                acks = vec.stage_residual_version(v1_path, version_id=1, residual_sha256=v1_sha)
                self.assertEqual(len(acks), 2)
                for a in acks:
                    self.assertEqual(int(a["version_id"]), 1)
                    self.assertEqual(a["version_sha256"], v1_sha)

                # 第一步处于原航段中途，不应立即触发版本切换；跑满 10 步触发 reset 后必须看到 v001 生效
                applied_workers: set[int] = set()
                saw_v0_leg_complete = False
                saw_v1_decision = False
                for step_i in range(12):
                    vec.step_async(np.zeros((2, 2), dtype=np.float32))
                    _, _, _, _, _, _, metas = vec.step_wait_with_meta()
                    for m in metas:
                        if step_i == 0:
                            # 步 1 仍在旧航段中，未换点前不得生效
                            self.assertEqual(len(m["version_applied_events"]), 0)
                        lc = m.get("leg_completed_event")
                        if lc is not None and lc.get("started_with_pred"):
                            if int(lc["started_with_pred"]["predictor_version"]) == 0:
                                saw_v0_leg_complete = True
                        for ap in m["version_applied_events"]:
                            self.assertEqual(int(ap["version_id"]), 1)
                            self.assertEqual(ap["version_sha256"], v1_sha)
                            applied_workers.add(int(ap["worker_id"]))
                        de = m.get("decision_event")
                        if de is not None and int(de["trace_item"]["predictor_version"]) == 1:
                            saw_v1_decision = True
                self.assertEqual(applied_workers, {0, 1})
                self.assertTrue(saw_v0_leg_complete)
                self.assertTrue(saw_v1_decision)
            finally:
                vec.close()

    def test_rollout_budget_truncated_unknown_not_labeled_safe_and_targeted_batch_cap(self) -> None:
        cfg = make_dynamic_patrol_task(num_waypoints=4, max_steps=100)
        env = build_env(cfg, "closed")
        try:
            env.reset(seed=91)
            enc = create_encoder(env, {"profile": "local_goal"})
            agent = Agent(enc.state_dim, 2, {"batch_size": 512, "buffer_size": 2048}, "cpu", seed=0)
            snap = env.export_decision_snapshot()
            # 找一个较远未访问点并只给 1 步预算 -> 必为 budget_truncated_unknown，绝不标为安全
            dists = [float(np.linalg.norm(env.waypoints[i] - env.robot.position)) for i in range(4)]
            far_idx = int(np.argmax(dists))
            res = rollout_deterministic_leg(
                snap,
                forced_target_index=far_idx,
                agent=agent,
                encoder=enc,
                step_budget=1,
                max_rollout_steps_per_leg=10,
                collect_transitions=True,
                mother_episode_id=9_000_000_001,
            )
            self.assertEqual(res["sim_steps_used"], 1)
            self.assertTrue(res["budget_truncated"])
            self.assertEqual(res["outcome"], "budget_truncated_unknown")
            self.assertFalse(res["complete_for_capability"])
            self.assertIsNone(res["capability_record"])

            # 测试 512 批量下 <= 10% (<= 51) 定向替换、无放回抽取、空池退化与窗口过期
            rng = np.random.default_rng(77)
            for _ in range(600):
                st = rng.normal(0.0, 0.2, size=(enc.state_dim,)).astype(np.float32)
                agent.observe(
                    {
                        "state": st,
                        "action": np.zeros(2, dtype=np.float32),
                        "reward": 0.0,
                        "next_state": st,
                        "terminated": False,
                        "truncated": False,
                    }
                )
            online_cfg, _, _ = load_online_coevolution_config()
            hook = RegretCurriculumHook(
                seed=0,
                f0_path="dummy",
                d1_npz_path="dummy",
                splits_json_path="dummy",
                online_cfg=online_cfg,
                device="cpu",
            )
            # 空池退化
            u0 = agent.update_count
            hook.update_agent(agent, current_step=500008)
            self.assertEqual(agent.update_count, u0 + 1)
            self.assertEqual(hook._td3_updates_empty_curriculum, 1)
            self.assertEqual(hook._td3_targeted_samples_drawn, 0)

            # 200 条定向样本 -> 严格抽 51 条 (<= 10%)
            hook._active_targeted_transitions = [
                {
                    "state": np.ones((enc.state_dim,), dtype=np.float32) * float(i),
                    "action": np.zeros(2, dtype=np.float32),
                    "reward": -10.0,
                    "next_state": np.ones((enc.state_dim,), dtype=np.float32) * float(i),
                    "terminated": False,
                    "truncated": False,
                }
                for i in range(200)
            ]
            hook.update_agent(agent, current_step=550008)
            self.assertEqual(hook._td3_targeted_samples_drawn, 51)
            self.assertEqual(hook._td3_updates_with_curriculum, 1)

            # 12 条定向样本 -> 严格无放回只抽 12 条（绝不重复放大）
            hook._active_targeted_transitions = hook._active_targeted_transitions[:12]
            hook.update_agent(agent, current_step=550016)
            self.assertEqual(hook._td3_targeted_samples_drawn, 51 + 12)
        finally:
            env.close()

    def test_regret_candidate_dedup_and_stable_tie_break(self) -> None:
        online_cfg, _, _ = load_online_coevolution_config()
        hook = RegretCurriculumHook(
            seed=0,
            f0_path="dummy",
            d1_npz_path="dummy",
            splits_json_path="dummy",
            online_cfg=online_cfg,
            device="cpu",
        )
        hook._window_regret_candidates = [
            {"sample_id": 10, "mother_episode_id": 1, "opt_first_hop": 2, "regret": 3.0},
            {"sample_id": 5, "mother_episode_id": 1, "opt_first_hop": 2, "regret": 5.0},
            {"sample_id": 8, "mother_episode_id": 2, "opt_first_hop": 1, "regret": 5.0},
            {"sample_id": 3, "mother_episode_id": 3, "opt_first_hop": 0, "regret": 5.0},
        ]
        dedup = hook._select_dedup_regret_candidates()
        # 同遗憾 5.0 按 sample_id 升序：3 -> 5 -> 8，且 (1, 2) 仅保留遗憾更高的 sample_id=5
        self.assertEqual([c["sample_id"] for c in dedup], [3, 5, 8])

    def test_snapshot_no_flush_equivalence_and_num_envs_1_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_exp02_workspace(base, seeds=[0], gradient_steps=4)
            s500_dir = ws["input_root"] / _rel_shared_500k_dir(0)

            def _run_branch(tag: str, snap_every: int | None) -> tuple[Path, list[np.ndarray]]:
                out_r = base / tag
                cfg = build_ablation_td3_config(
                    stage_label=tag,
                    seed=0,
                    cfm_ckpt=ws["f0_path"],
                    val_suite_path=ws["val_path"],
                    output_root=out_r,
                    total_timesteps=64,
                    device="cpu",
                    num_envs=2,
                    env_seed_override=5000,
                    smoke=True,
                )
                cfg["algorithm"]["batch_size"] = 16
                cfg["training"]["train_freq"] = 2
                cfg["training"]["gradient_steps"] = 4
                cfg["evaluation"]["frequency"] = 16
                rec_acts: list[np.ndarray] = []
                orig_act_batch = Agent.act_batch

                def _spy(self_agent, states, deterministic=False):
                    out = orig_act_batch(self_agent, states, deterministic=deterministic)
                    if not deterministic:
                        rec_acts.append(out.copy())
                    return out

                with mock.patch.object(Agent, "act_batch", _spy):
                    rdir = run_trainer(
                        cfg,
                        "closed",
                        0,
                        run_id=tag,
                        device="cpu",
                        resume_from=s500_dir,
                        diagnostic_snapshot_every=snap_every,
                    )
                return rdir, rec_acts

            dir_off, acts_off = _run_branch("snap_off", None)
            dir_on, acts_on = _run_branch("snap_on", 8)
            self.assertEqual(len(acts_off), len(acts_on))
            for a1, a2 in zip(acts_off, acts_on):
                np.testing.assert_allclose(a1, a2, atol=0.0, rtol=0.0)
            c_off = torch.load(dir_off / "models/latest.pt", map_location="cpu", weights_only=True)
            c_on = torch.load(dir_on / "models/latest.pt", map_location="cpu", weights_only=True)
            self.assertEqual(c_off["update_count"], c_on["update_count"])
            for k in c_off["actor"]:
                torch.testing.assert_close(c_off["actor"][k], c_on["actor"][k], atol=0.0, rtol=0.0)

            # num_envs=1 传入 coevolution_hook 必须显式报错
            cfg1 = build_ablation_td3_config(
                stage_label="ne1",
                seed=0,
                cfm_ckpt=ws["f0_path"],
                val_suite_path=ws["val_path"],
                output_root=base / "ne1",
                total_timesteps=40,
                device="cpu",
                num_envs=1,
                env_seed_override=5000,
                smoke=True,
            )
            cfg1["training"]["num_envs"] = 1
            with self.assertRaises(ValueError):
                run_trainer(
                    cfg1,
                    "closed",
                    0,
                    run_id="ne1",
                    device="cpu",
                    resume_from=s500_dir,
                    coevolution_hook=object(),
                )

    def test_window_retest_and_targeted_pool_expiry_real_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            f0_p = base / "f0.pt"
            f0_sha = _make_synthetic_f0_ckpt(f0_p, seed=9)
            d1_p = base / "d1.npz"
            sp_p = base / "splits.json"
            _make_synthetic_d1_and_splits(d1_p, sp_p, seed=0, n_train_eps=20, legs_per_ep=4)
            online_cfg, _, _ = load_online_coevolution_config()
            hook = RegretCurriculumHook(
                seed=0,
                f0_path=f0_p,
                d1_npz_path=d1_p,
                splits_json_path=sp_p,
                online_cfg=online_cfg,
                device="cpu",
                expected_f0_sha256=f0_sha,
                trigger_steps_override=[100, 200],
                window_sim_step_budget_override=80,
                targeted_budget_cap_override=50,
                max_updates_per_window_override=4,
                max_rollout_steps_per_leg_override=12,
            )

            stage_cfg = make_dynamic_patrol_task(num_waypoints=4, max_steps=10)
            env = build_env(stage_cfg, "closed")
            try:
                env.reset(seed=33)
                enc = create_encoder(env, {"profile": "local_goal"})
                agent = Agent(enc.state_dim, 2, {"batch_size": 16, "buffer_size": 512}, "cpu", seed=0)
                snap = env.export_decision_snapshot()
                # 设 remaining steps 为 8 使候选首跳必超时失败（failed_timeout）
                snap["step_count"] = 2
                snap["env_params"]["max_steps"] = 10
            finally:
                env.close()

            class _FakeVec:
                num_envs = 2
                init_decision_events = []

                def stage_residual_version(self, residual_path, *, version_id, residual_sha256):
                    return [
                        {"worker_id": i, "version_id": int(version_id), "version_sha256": str(residual_sha256)}
                        for i in range(2)
                    ]

            fake_vec = _FakeVec()
            run_dir = base / "run_cycle"
            hook.on_training_start(
                start_step=50,
                run_dir=run_dir,
                agent=agent,
                encoder=enc,
                vec_env=fake_vec,
                learning_reward_cfg=None,
                augment_reward=False,
            )
            hook._window_regret_candidates.append(
                {
                    "sample_id": 1,
                    "global_step": 60,
                    "worker_id": 0,
                    "episode_idx": 1,
                    "mother_episode_id": 9_000_000_001,
                    "regret": 4.2,
                    "orig_first_hop": 0,
                    "opt_first_hop": 1,
                    "bottleneck_p_coll": 0.30,
                    "predictor_version": 0,
                    "env_snapshot": snap,
                }
            )
            w1 = hook.on_window(step=100, agent=agent, vec_env=fake_vec, encoder=enc, run_dir=run_dir)
            self.assertEqual(w1["pairs_attempted"], 1)
            self.assertEqual(w1["opt_failed_count"], 1)
            n_t1 = w1["curriculum_pool"]["new_targeted_transitions"]
            self.assertGreater(n_t1, 0)
            self.assertEqual(len(hook._active_targeted_transitions), n_t1)
            self.assertLessEqual(w1["sim_steps"]["window_total_used"], 80)

            # 第 2 窗无新遗憾候选 -> 优先复测上窗失败样本，且上窗 n_t1 条定向样本严格过期清零
            w2 = hook.on_window(step=200, agent=agent, vec_env=fake_vec, encoder=enc, run_dir=run_dir)
            self.assertEqual(w2["retest_failed_attempted"], 1)
            self.assertEqual(w2["curriculum_pool"]["expired_prev_transitions"], n_t1)
            self.assertEqual(w2["curriculum_pool"]["new_targeted_transitions"], 0)
            self.assertEqual(len(hook._active_targeted_transitions), 0)
            self.assertLessEqual(hook._total_sim_steps_used, 160)

    def test_exp02_end_to_end_smoke_relocated_readonly_aggregate_and_negative_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_exp02_workspace(base, seeds=[0, 1])

            # 1) 纯离线导出配置与确定性 SHA
            ec1 = run_exp02(mode="export_config")
            ec2 = run_exp02(mode="export_config")
            self.assertEqual(ec1["config_sha256"], ec2["config_sha256"])
            self.assertEqual(ec1["online_coevolution_config_sha256"], ec2["online_coevolution_config_sha256"])

            out_root = base / "out_exp02"
            mig_root = base / "mig_smoke"
            drive_root = base / "drive_exp02"

            # 2) migration_smoke（独立目录，验证 v000==F0 与锚点划分）
            ms = run_exp02(
                mode="migration_smoke",
                input_root=ws["input_root"],
                input_manifest=ws["input_manifest"],
                output_root=mig_root,
                seeds=[0],
                device="cpu",
                smoke=True,
            )
            self.assertEqual(len(ms["per_seed"]["0"]["v000_f0_parity_checks"]), 2)

            # 3) 种子 0 完整训练+评估+Drive 同步
            rep0 = run_exp02(
                mode="all",
                input_root=ws["input_root"],
                input_manifest=ws["input_manifest"],
                output_root=out_root,
                run_id="smoke_run_s0",
                seeds=[0],
                device="cpu",
                drive_sync_dir=drive_root,
                smoke=True,
            )
            self.assertIn("R", rep0["arms_summary"])
            # 顶层 4 份不可变清单必须立即存在于 drive_root 根目录
            for name in ("exp02_config.json", "exp02_config.sha256", "exp02_manifest.json", "exp02_manifest.sha256"):
                self.assertTrue((drive_root / name).is_file())
            # 确认诊断快照内包含 coevolution_state，且同步到 drive_root/train 的目录不含 snapshots/
            b0_dir = out_root / "train/branch_r_1m/TD3/pi1_finetune/branch_r_1m_s0/closed/seed_0"
            snap_dirs = list((b0_dir / "snapshots").glob("step_*"))
            self.assertTrue(len(snap_dirs) >= 1)
            self.assertTrue((snap_dirs[0] / "coevolution_state" / "updater_state.pt").is_file())
            self.assertTrue((snap_dirs[0] / "coevolution_state" / "curriculum_state.pt").is_file())
            drive_b0 = drive_root / "train/branch_r_1m/TD3/pi1_finetune/branch_r_1m_s0/closed/seed_0"
            self.assertFalse((drive_b0 / "snapshots").exists())
            self.assertTrue((drive_b0 / "branch_r_done.json").is_file())

            # 4) 依次 --resume 补跑种子 1，确认两份 per-run 报告均独立保留
            rep1 = run_exp02(
                mode="all",
                input_root=ws["input_root"],
                input_manifest=ws["input_manifest"],
                output_root=out_root,
                run_id="smoke_run_s1",
                seeds=[1],
                device="cpu",
                drive_sync_dir=drive_root,
                resume=True,
                smoke=True,
            )
            self.assertTrue((out_root / "reports" / "smoke_run_s0" / "exp02_report_all.json").is_file())
            self.assertTrue((out_root / "reports" / "smoke_run_s1" / "exp02_report_all.json").is_file())
            self.assertIn("R", rep1["arms_summary"])

            # 5) 换根只读 aggregate（复制到全新路径并删除旧路径 + 拦截 load_checkpoint 证明零推理）
            reloc_in = base / "relocated_inputs"
            reloc_out = base / "relocated_out"
            shutil.copytree(ws["input_root"], reloc_in)
            shutil.copytree(out_root, reloc_out)
            shutil.rmtree(ws["input_root"])
            shutil.rmtree(out_root)

            with mock.patch.object(
                eval_ablation_mod,
                "load_checkpoint",
                side_effect=AssertionError("aggregate 严禁加载模型或补算推理"),
            ):
                agg = run_exp02(
                    mode="aggregate",
                    input_root=reloc_in,
                    input_manifest=ws["input_manifest"],
                    output_root=reloc_out,
                    run_id="reloc_agg",
                    seeds=[0, 1],
                    device="cpu",
                    smoke=True,
                )
            self.assertIn("R", agg["arms_summary"])
            self.assertEqual(agg["seeds"], [0, 1])

            # 6) 负例校验：篡改 arm_r_eval_binding.json -> aggregate 必须报错
            bind_p = reloc_out / "eval/arm_R/seed_0/arm_r_eval_binding.json"
            bad_b = json.loads(bind_p.read_text(encoding="utf-8"))
            bad_b["online_residual_version_sha256"] = "0" * 64
            atomic_write_json(bind_p, bad_b)
            with self.assertRaises(RuntimeError):
                run_exp02(
                    mode="aggregate",
                    input_root=reloc_in,
                    input_manifest=ws["input_manifest"],
                    output_root=reloc_out,
                    run_id="reloc_agg_bad_bind",
                    seeds=[0],
                    device="cpu",
                    smoke=True,
                )

            # 7) 负例校验：删除 eval_meta.json -> aggregate 必须报错且绝不尝试推理
            (reloc_out / "eval/arm_R/seed_1/eval_meta.json").unlink()
            with mock.patch.object(
                eval_ablation_mod,
                "load_checkpoint",
                side_effect=AssertionError("缺失 eval_meta 时严禁补算"),
            ):
                with self.assertRaises(FileNotFoundError):
                    run_exp02(
                        mode="aggregate",
                        input_root=reloc_in,
                        input_manifest=ws["input_manifest"],
                        output_root=reloc_out,
                        run_id="reloc_agg_missing_meta",
                        seeds=[1],
                        device="cpu",
                        smoke=True,
                    )

            # 8) 负例校验：--resume 写前校验拒绝被篡改的 exp02_config.json
            cfg_p = reloc_out / "exp02_config.json"
            cfg_p.write_text(cfg_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_exp02(
                    mode="train",
                    input_root=reloc_in,
                    input_manifest=ws["input_manifest"],
                    output_root=reloc_out,
                    run_id="bad_resume",
                    seeds=[0],
                    device="cpu",
                    resume=True,
                    smoke=True,
                )

    def test_ordinary_pool_invariant_to_regret_label_and_deduplicates_orig_fork(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            f0_p = base / "f0.pt"
            f0_sha = _make_synthetic_f0_ckpt(f0_p, seed=13)
            d1_p = base / "d1.npz"
            sp_p = base / "splits.json"
            _make_synthetic_d1_and_splits(d1_p, sp_p, seed=0, n_train_eps=20, legs_per_ep=4)
            online_cfg, _, _ = load_online_coevolution_config()

            cfg = make_dynamic_patrol_task(num_waypoints=4, max_steps=10)
            env = build_env(cfg, "closed")
            try:
                env.reset(seed=105)
                enc = create_encoder(env, {"profile": "local_goal"})
                agent = Agent(enc.state_dim, 2, {"batch_size": 16, "buffer_size": 512}, "cpu", seed=0)
                snap = env.export_decision_snapshot()
                snap["step_count"] = 2
                snap["env_params"]["max_steps"] = 10
            finally:
                env.close()

            def _make_hook() -> RegretCurriculumHook:
                return RegretCurriculumHook(
                    seed=0,
                    f0_path=f0_p,
                    d1_npz_path=d1_p,
                    splits_json_path=sp_p,
                    online_cfg=online_cfg,
                    device="cpu",
                    expected_f0_sha256=f0_sha,
                    trigger_steps_override=[100],
                    window_sim_step_budget_override=200,
                    targeted_budget_cap_override=100,
                    max_updates_per_window_override=2,
                    max_rollout_steps_per_leg_override=10,
                )

            hook_plain = _make_hook()
            hook_regret = _make_hook()
            bottleneck_seqs = {2, 4, 5, 9}
            for seq in range(1, 13):
                ord_elig = (seq % 4 == 0)
                base_ev = {
                    "worker_id": 0,
                    "worker_seed": 5000,
                    "episode_idx": 1,
                    "decision_seq": seq,
                    "episode_step": 0,
                    "is_reset": seq == 1,
                    "ordinary_sample_eligible": ord_elig,
                    "target_index": 0,
                    "trace_item": {
                        "chosen": 0,
                        "opt_first_hop": 1,
                        "regret": 3.5,
                        "predictor_version": 0,
                        "bottlenecks": [{"from_wp": -2, "to_wp": 1, "p_coll": 0.30, "regret": 3.5}],
                    },
                }
                ev_plain = copy.deepcopy(base_ev)
                ev_plain["is_regret_bottleneck"] = False
                if ord_elig:
                    ev_plain["env_snapshot"] = copy.deepcopy(snap)

                ev_reg = copy.deepcopy(base_ev)
                is_bn = seq in bottleneck_seqs
                ev_reg["is_regret_bottleneck"] = is_bn
                if ord_elig or is_bn:
                    ev_reg["env_snapshot"] = copy.deepcopy(snap)

                hook_plain._ingest_decision_event(ev_plain, global_step=seq * 8)
                hook_regret._ingest_decision_event(ev_reg, global_step=seq * 8)

            # 切换瓶颈标签时，普通采样池条目必须严格完全一致（仅 seq=4, 8, 12）
            plain_keys = [(x["decision_seq"], x["mother_episode_id"], x["target_index"]) for x in hook_plain._window_ordinary_snapshots]
            reg_keys = [(x["decision_seq"], x["mother_episode_id"], x["target_index"]) for x in hook_regret._window_ordinary_snapshots]
            self.assertEqual(plain_keys, [(4, 9_000_000_001, 0), (8, 9_000_000_001, 0), (12, 9_000_000_001, 0)])
            self.assertEqual(plain_keys, reg_keys)

            # 同窗内 seq=4 的原首跳在 Step B 已作为配对分叉执行过 -> Step C 普通池必须去重跳过（ordinary_dedup_skipped == 1）
            # 将 seq=4 设为最高遗憾确保其在 Step B 被执行
            for c in hook_regret._window_regret_candidates:
                if c["decision_seq"] == 4:
                    c["regret"] = 99.0

            class _FakeVec:
                num_envs = 2
                init_decision_events = []

                def stage_residual_version(self, residual_path, *, version_id, residual_sha256):
                    return [
                        {"worker_id": i, "version_id": int(version_id), "version_sha256": str(residual_sha256)}
                        for i in range(2)
                    ]

            fake_vec = _FakeVec()
            rdir = base / "dedup_run"
            hook_regret.on_training_start(
                start_step=50,
                run_dir=rdir,
                agent=agent,
                encoder=enc,
                vec_env=fake_vec,
                learning_reward_cfg=None,
                augment_reward=False,
            )
            w1 = hook_regret.on_window(step=100, agent=agent, vec_env=fake_vec, encoder=enc, run_dir=rdir)
            self.assertEqual(w1["ordinary_dedup_skipped"], 1)
            self.assertEqual(w1["ordinary_attempted"], 2)  # 仅 seq=8 与 seq=12

    def test_fork_initial_obs_and_rollout_exact_parity_at_reset_and_midleg_switch(self) -> None:
        # 1) Codex 复现用例：reset(seed=5002), num_waypoints=8, max_steps=2000，含真实 rollout 首观测与后续步精确一致
        cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
        env = build_env(cfg, "closed")
        try:
            obs0_main, _ = env.reset(seed=5002)
            enc = create_encoder(env, {"profile": "local_goal"})
            agent = Agent(enc.state_dim, 2, {"batch_size": 16, "buffer_size": 512}, "cpu", seed=0)

            orig_tgt = int(env._target_index)
            other_tgt = next(i for i in range(8) if i != orig_tgt)
            rng_before = copy.deepcopy(env._sensor_rng.bit_generator.state)
            snap = env.export_decision_snapshot()

            # 同目标恢复：首观测（含障碍噪声）与传感 RNG 必须逐位等价（max_diff == 0.0）
            fork_same = USVEnv.from_decision_snapshot(snap, forced_target_index=orig_tgt)
            try:
                obs0_fork = fork_same.get_snapshot_initial_observation()
                np.testing.assert_allclose(obs0_fork["obstacles"], obs0_main["obstacles"], atol=0.0, rtol=0.0)
                np.testing.assert_allclose(obs0_fork["target"], obs0_main["target"], atol=0.0, rtol=0.0)
                self.assertEqual(fork_same._sensor_rng.bit_generator.state, rng_before)
            finally:
                fork_same.close()

            # 异目标重定向：仅 target 变化，obstacles 噪声与 _sensor_rng 仍与主环境/同目标逐位一致
            fork_alt = USVEnv.from_decision_snapshot(snap, forced_target_index=other_tgt)
            try:
                obs0_alt = fork_alt.get_snapshot_initial_observation()
                np.testing.assert_allclose(obs0_alt["obstacles"], obs0_main["obstacles"], atol=0.0, rtol=0.0)
                self.assertEqual(fork_alt._sensor_rng.bit_generator.state, rng_before)
                expected_alt_target = (
                    (env.waypoints[other_tgt] - env.robot.position) @ env.robot.rotation()
                ).astype(np.float32)
                np.testing.assert_allclose(obs0_alt["target"], expected_alt_target, atol=1e-6)
            finally:
                fork_alt.close()

            # 真实 rollout_deterministic_leg 跑 8 步，主环境完全不受污染，且随后直接步进主环境逐转移一致
            roll = rollout_deterministic_leg(
                snap,
                forced_target_index=orig_tgt,
                agent=agent,
                encoder=enc,
                step_budget=8,
                max_rollout_steps_per_leg=20,
                collect_transitions=True,
                mother_episode_id=9_000_000_002,
            )
            self.assertEqual(env._sensor_rng.bit_generator.state, rng_before)
            self.assertEqual(env.step_count, 0)
            self.assertEqual(len(roll["transitions"]), 8)

            cur_obs = obs0_main
            for step_i, tr in enumerate(roll["transitions"]):
                st_main = enc(cur_obs)
                np.testing.assert_allclose(tr["state"], st_main, atol=1e-7)
                act_main = agent.act(st_main, deterministic=True)
                np.testing.assert_allclose(tr["action"], act_main, atol=1e-7)
                next_obs_main, rew_main, term_main, trunc_main, _ = env.step(act_main)
                self.assertAlmostEqual(tr["reward"], float(rew_main), places=7)
                self.assertEqual((tr["terminated"], tr["truncated"]), (bool(term_main), bool(trunc_main)))
                np.testing.assert_allclose(tr["next_state"], enc(next_obs_main), atol=1e-7)
                cur_obs = next_obs_main
        finally:
            env.close()

        # 2) 航中到点切换目标边界测试：WP0 置于前方使 USV 在航中子步到达并切换到 WP1，随后核对分叉与主环境逐转移一致
        mid_env = USVEnv(
            map_size=(200.0, 200.0),
            start=(50.0, 50.0),
            goal=(50.0, 50.0),
            closed_loop=True,
            waypoints=[(55.0, 50.0), (120.0, 55.0), (80.0, 120.0)],
            obstacles=[(65.0, 56.0, 4.0), (90.0, 60.0, 4.0)],
            vortices=[],
            background_current=(0.15, 0.05),
            target_selection="nearest_on_reach",
            initial_heading=0.0,
            perception_noise=True,
            max_steps=100,
        )
        try:
            obs_m, _ = mid_env.reset(seed=321)
            enc_m = create_encoder(mid_env, {"profile": "local_goal"})
            agent_m = Agent(enc_m.state_dim, 2, {"batch_size": 16, "buffer_size": 512}, "cpu", seed=1)
            switched = False
            for _ in range(30):
                prev_t = int(mid_env._target_index)
                obs_m, _, term_m, trunc_m, _ = mid_env.step(np.array([1.0, 1.0], dtype=np.float32))
                if int(mid_env._target_index) != prev_t and int(mid_env.visited[0]) == 1:
                    switched = True
                    break
                if term_m or trunc_m:
                    break
            self.assertTrue(switched, "航中必须触发到达 WP0 并切换到新目标")

            rng_sw = copy.deepcopy(mid_env._sensor_rng.bit_generator.state)
            snap_sw = mid_env.export_decision_snapshot()
            roll_sw = rollout_deterministic_leg(
                snap_sw,
                forced_target_index=int(mid_env._target_index),
                agent=agent_m,
                encoder=enc_m,
                step_budget=6,
                max_rollout_steps_per_leg=20,
                collect_transitions=True,
                mother_episode_id=9_000_000_003,
            )
            self.assertEqual(mid_env._sensor_rng.bit_generator.state, rng_sw)
            cur_o = obs_m
            for tr in roll_sw["transitions"]:
                st_m = enc_m(cur_o)
                np.testing.assert_allclose(tr["state"], st_m, atol=1e-7)
                act_m = agent_m.act(st_m, deterministic=True)
                np.testing.assert_allclose(tr["action"], act_m, atol=1e-7)
                cur_o, rw_m, tm_m, tc_m, _ = mid_env.step(act_m)
                self.assertAlmostEqual(tr["reward"], float(rw_m), places=7)
                np.testing.assert_allclose(tr["next_state"], enc_m(cur_o), atol=1e-7)
        finally:
            mid_env.close()

    def test_incomplete_branch_and_missing_manifest_never_delete_or_overwrite_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_exp02_workspace(base, seeds=[0, 1])
            out_root = base / "out_guard"
            drive_root = base / "drive_guard"

            # 先正常完成 seed 0
            run_exp02(
                mode="all",
                input_root=ws["input_root"],
                input_manifest=ws["input_manifest"],
                output_root=out_root,
                run_id="guard_s0",
                seeds=[0],
                device="cpu",
                drive_sync_dir=drive_root,
                smoke=True,
            )

            # 1) 在 seed 1 放入未完成分支（有哨兵日志与快照，但缺 branch_r_done.json）-> --resume 必须拒绝且哨兵哈希不变
            b1_dir = out_root / "train/branch_r_1m/TD3/pi1_finetune/branch_r_1m_s1/closed/seed_1"
            sentinel_p = b1_dir / "snapshots" / "step_000000032" / "sentinel.txt"
            sentinel_p.parent.mkdir(parents=True, exist_ok=True)
            sentinel_p.write_text("DO_NOT_DELETE_IN_PROGRESS_STATE\n", encoding="utf-8")
            sentinel_sha = sha256_file(sentinel_p)

            with self.assertRaises(FileExistsError):
                run_exp02(
                    mode="train",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=out_root,
                    run_id="guard_s1_resume",
                    seeds=[1],
                    device="cpu",
                    drive_sync_dir=drive_root,
                    resume=True,
                    smoke=True,
                )
            self.assertTrue(sentinel_p.is_file())
            self.assertEqual(sha256_file(sentinel_p), sentinel_sha)

            # 2) 非空目录缺少 exp02_manifest.json -> resume=True 报 FileNotFoundError，resume=False 报 FileExistsError，哨兵不变
            orphan_root = base / "orphan_dir"
            orphan_sent = orphan_root / "existing_log.txt"
            orphan_sent.parent.mkdir(parents=True, exist_ok=True)
            orphan_sent.write_text("ORPHAN_RUN_DATA\n", encoding="utf-8")
            orphan_sha = sha256_file(orphan_sent)

            with self.assertRaises(FileNotFoundError):
                run_exp02(
                    mode="train",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=orphan_root,
                    run_id="orphan_resume",
                    seeds=[0],
                    device="cpu",
                    resume=True,
                    smoke=True,
                )
            self.assertEqual(sha256_file(orphan_sent), orphan_sha)

            with self.assertRaises(FileExistsError):
                run_exp02(
                    mode="train",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=orphan_root,
                    run_id="orphan_fresh",
                    seeds=[0],
                    device="cpu",
                    resume=False,
                    smoke=True,
                )
            self.assertEqual(sha256_file(orphan_sent), orphan_sha)
            self.assertFalse((orphan_root / "exp02_manifest.json").exists())

            # 3) Drive 目录已有文件且未传 --resume -> 必须拒绝覆盖 Drive
            fresh_local = base / "fresh_local"
            drive_sent = drive_root / "exp02_manifest.json"
            drive_sent_sha = sha256_file(drive_sent)
            with self.assertRaises(FileExistsError):
                run_exp02(
                    mode="train",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=fresh_local,
                    run_id="fresh_collide_drive",
                    seeds=[0],
                    device="cpu",
                    drive_sync_dir=drive_root,
                    resume=False,
                    smoke=True,
                )
            self.assertEqual(sha256_file(drive_sent), drive_sent_sha)

    def test_cross_exp01_readonly_r_minus_f_contract_and_mismatch_reject(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_exp02_workspace(base, seeds=[0])
            out_r = base / "out_exp02"
            run_exp02(
                mode="all",
                input_root=ws["input_root"],
                input_manifest=ws["input_manifest"],
                output_root=out_r,
                run_id="r_s0",
                seeds=[0],
                device="cpu",
                smoke=True,
            )

            # 按已批准实验 1（ccd52111）原生 manifest 结构构造只读夹具：
            # F0 位于 input_bundle.f0_sha256，scene_bindings 仅含 4 字段（无 iid_num_cases、无 upstream）
            exp02_mf = json.loads((out_r / "exp02_manifest.json").read_text(encoding="utf-8"))
            f0_sha = exp02_mf["upstream"]["f0_sha256"]
            exp01_scene_4 = {
                "phase3b_manifest_sha256": exp02_mf["scene_bindings"].get("phase3b_manifest_sha256"),
                "num_scene_files": exp02_mf["scene_bindings"]["num_scene_files"],
                "iid_sha256": exp02_mf["scene_bindings"]["iid_sha256"],
                "continual_tracks": exp02_mf["scene_bindings"]["continual_tracks"],
            }
            exp01_root = base / "exp01_ccd5211_fixture"
            exp01_root.mkdir(parents=True, exist_ok=True)
            e1_mf = {
                "experiment_id": "exp01_frozen_attribution",
                "physics_version": exp02_mf["physics_version"],
                "smoke": True,
                "safestep_enabled": False,
                "input_bundle": {
                    "input_id": "test_exp02_inputs",
                    "f0_sha256": f0_sha,
                },
                "scene_bindings": exp01_scene_4,
            }
            e1_mf_p = exp01_root / "exp01_manifest.json"
            atomic_write_json(e1_mf_p, e1_mf)
            e1_mf_sha = sha256_file(e1_mf_p)
            atomic_write_text(exp01_root / "exp01_manifest.sha256", f"{e1_mf_sha}  exp01_manifest.json\n")

            # 复用 Arm R 的合法 episodes 结构造 Arm F 夹具（仅改为 F 臂与不同控制权重 SHA）
            ctrl_f_sha = "a" * 64
            bd_dir = exp01_root / "train/branch_fixed_1m/TD3/pi1_finetune/branch_fixed_s0/closed/seed_0"
            bd_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                bd_dir / "branch_fixed_done.json",
                {
                    "manifest_sha256": e1_mf_sha,
                    "seed": 0,
                    "latest_ckpt_sha256": ctrl_f_sha,
                    "decision_model_sha256": f0_sha,
                    "actual_new_env_steps": int(exp02_mf["hyperparams"]["total_steps"]),
                    "actual_critic_updates": int(exp02_mf["hyperparams"]["expected_total_critic_updates"]),
                },
            )
            ev_f = exp01_root / "eval/group_f/seed_0"
            shutil.copytree(out_r / "eval/arm_R/seed_0/iid_confirm_320", ev_f / "iid_confirm_320")
            shutil.copytree(out_r / "eval/arm_R/seed_0/continual_dynamic", ev_f / "continual_dynamic")
            atomic_write_json(
                ev_f / "eval_meta.json",
                {
                    "arm": "F",
                    "seed": 0,
                    "manifest_sha256": e1_mf_sha,
                    "safestep_enabled": False,
                    "controller_ckpt_sha256": ctrl_f_sha,
                    "capability_ckpt_sha256": f0_sha,
                    "iid_episodes_sha256": sha256_file(ev_f / "iid_confirm_320/episodes.json"),
                    "continual_episodes_sha256": sha256_file(ev_f / "continual_dynamic/episodes.json"),
                },
            )

            # 1) 正常只读配对 R - F 必须成功且零模型加载
            with mock.patch.object(
                eval_ablation_mod,
                "load_checkpoint",
                side_effect=AssertionError("跨实验 aggregate 严禁加载模型"),
            ):
                agg = run_exp02(
                    mode="aggregate",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=out_r,
                    run_id="agg_r_minus_f",
                    seeds=[0],
                    device="cpu",
                    local_exp01_root=exp01_root,
                    smoke=True,
                )
            self.assertIn("F", agg["arms_summary"])
            self.assertIn("R_minus_F", agg["paired_comparisons"])
            self.assertEqual(agg["external_bindings"]["exp01_arm_F"]["exp01_manifest_sha256"], e1_mf_sha)

            # 2) 负例：篡改 branch_fixed_done.json 的 latest_ckpt_sha256 -> 必须报错
            orig_bd_text = (bd_dir / "branch_fixed_done.json").read_text(encoding="utf-8")
            bad_bd = json.loads(orig_bd_text)
            bad_bd["latest_ckpt_sha256"] = "b" * 64
            atomic_write_json(bd_dir / "branch_fixed_done.json", bad_bd)
            with self.assertRaises(RuntimeError):
                run_exp02(
                    mode="aggregate",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=out_r,
                    run_id="agg_r_minus_f_bad_sha",
                    seeds=[0],
                    device="cpu",
                    local_exp01_root=exp01_root,
                    smoke=True,
                )
            atomic_write_text(bd_dir / "branch_fixed_done.json", orig_bd_text)

            # 3) 负例：篡改 exp01_manifest.json 的 input_bundle.f0_sha256（含重签 .sha256）-> 必须报错
            bad_f0_mf = copy.deepcopy(e1_mf)
            bad_f0_mf["input_bundle"]["f0_sha256"] = "c" * 64
            atomic_write_json(e1_mf_p, bad_f0_mf)
            atomic_write_text(exp01_root / "exp01_manifest.sha256", f"{sha256_file(e1_mf_p)}  exp01_manifest.json\n")
            with self.assertRaises(RuntimeError):
                run_exp02(
                    mode="aggregate",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=out_r,
                    run_id="agg_r_minus_f_bad_f0",
                    seeds=[0],
                    device="cpu",
                    local_exp01_root=exp01_root,
                    smoke=True,
                )

            # 4) 负例：篡改 exp01_manifest.json 的 scene_bindings.iid_sha256（含重签 .sha256）-> 必须报错
            bad_sc_mf = copy.deepcopy(e1_mf)
            bad_sc_mf["scene_bindings"]["iid_sha256"] = "d" * 64
            atomic_write_json(e1_mf_p, bad_sc_mf)
            atomic_write_text(exp01_root / "exp01_manifest.sha256", f"{sha256_file(e1_mf_p)}  exp01_manifest.json\n")
            with self.assertRaises(RuntimeError):
                run_exp02(
                    mode="aggregate",
                    input_root=ws["input_root"],
                    input_manifest=ws["input_manifest"],
                    output_root=out_r,
                    run_id="agg_r_minus_f_bad_scene",
                    seeds=[0],
                    device="cpu",
                    local_exp01_root=exp01_root,
                    smoke=True,
                )

    def test_activation_diagnostics_per_worker_missing_ack_and_missing_apply(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            f0_p = base / "f0.pt"
            f0_sha = _make_synthetic_f0_ckpt(f0_p, seed=21)
            d1_p = base / "d1.npz"
            sp_p = base / "splits.json"
            _make_synthetic_d1_and_splits(d1_p, sp_p, seed=0, n_train_eps=20, legs_per_ep=4)
            online_cfg, _, _ = load_online_coevolution_config()
            hook = RegretCurriculumHook(
                seed=0,
                f0_path=f0_p,
                d1_npz_path=d1_p,
                splits_json_path=sp_p,
                online_cfg=online_cfg,
                device="cpu",
                expected_f0_sha256=f0_sha,
            )
            hook._num_envs = 2
            hook.updater = OnlineCapabilityUpdater(
                f0_path=f0_p,
                d1_npz_path=d1_p,
                splits_json_path=sp_p,
                online_cfg=online_cfg,
                seed=0,
                device="cpu",
                versions_dir=base / "vers",
                expected_f0_sha256=f0_sha,
            )
            v0_sha = str(hook.updater.published_version_sha256)
            _, v1_sha = hook.updater._publish_version_file(
                version_id=1, trigger_step=550000, window_idx=1, p95_delta_ucb=0.001, note="t1"
            )
            _, v2_sha = hook.updater._publish_version_file(
                version_id=2, trigger_step=600000, window_idx=2, p95_delta_ucb=0.001, note="t2"
            )
            # 模拟：worker 0 收到 v0/v1/v2 回执并应用了 v0/v1；worker 1 漏收 v2 回执且未应用 v1/v2
            hook._worker_stage_ack_log = [
                {"worker_id": 0, "version_id": 0, "version_sha256": v0_sha},
                {"worker_id": 1, "version_id": 0, "version_sha256": v0_sha},
                {"worker_id": 0, "version_id": 1, "version_sha256": v1_sha},
                {"worker_id": 1, "version_id": 1, "version_sha256": v1_sha},
                {"worker_id": 0, "version_id": 2, "version_sha256": v2_sha},
            ]
            hook._version_applied_log = [
                {"worker_id": 0, "version_id": 0, "version_sha256": v0_sha},
                {"worker_id": 1, "version_id": 0, "version_sha256": v0_sha},
                {"worker_id": 0, "version_id": 1, "version_sha256": v1_sha},
            ]
            s = hook.summary()
            ad = s["activation_diagnostics"]
            # 必须精准捕获单 worker 漏回执与漏生效，且区分 last_published(v2) 与 last_applied(v1)
            self.assertFalse(ad["all_workers_staged_all_published"])
            self.assertFalse(ad["all_workers_applied_all_published"])
            self.assertEqual(ad["missing_stage_ack_by_version"], {"2": [1]})
            self.assertEqual(ad["missing_applied_by_version"], {"1": [1], "2": [0, 1]})
            self.assertTrue(ad["has_activation_or_impl_warning"])
            self.assertIn("missing_worker_stage_ack", ad["activation_warnings"])
            self.assertIn("missing_worker_version_apply", ad["activation_warnings"])
            self.assertIn("last_published_version_not_applied", ad["activation_warnings"])
            self.assertIn("zero_curriculum_feedback_sampled", ad["activation_warnings"])
            self.assertEqual(s["last_published_version"]["version_id"], 2)
            self.assertEqual(s["last_applied_version"]["version_id"], 1)
            self.assertEqual(s["last_active_version"]["version_id"], 1)
            self.assertEqual(s["last_applied_version"]["applied_worker_count"], 1)
            self.assertEqual(s["last_applied_version"]["expected_worker_count"], 2)

    def test_colab_launcher_outer_command_smoke_with_export_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            run_dir = base / "_launchers" / "test_exp02_export"
            drive_st = base / "drive_status"
            cmd = [
                sys.executable,
                "-m",
                "experiments.coevo_benchmark.colab_launcher",
                "launch",
                "--run-dir",
                str(run_dir),
                "--run-id",
                "test_exp02_export",
                "--cwd",
                str(Path.cwd()),
                "--drive-status-dir",
                str(drive_st),
                "--sync-interval-s",
                "300",
                "--",
                sys.executable,
                "-u",
                "-m",
                "experiments.coevo_benchmark.run_exp02_regret_curriculum",
                "--mode",
                "export_config",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            meta = json.loads(res.stdout)
            self.assertEqual(meta["run_id"], "test_exp02_export")
            # 等待无害 export_config 子进程退出并校验输出有效 JSON
            deadline = time.time() + 15.0
            st_obj = None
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
                    capture_output=True,
                    text=True,
                    check=True,
                )
                st_obj = json.loads(st_res.stdout)
                if not st_obj.get("alive") and st_obj.get("exit_code") is not None:
                    break
                time.sleep(0.3)
            self.assertIsNotNone(st_obj)
            self.assertEqual(st_obj["exit_code"], 0)
            out_json = json.loads((run_dir / "runner.log").read_text(encoding="utf-8"))
            self.assertEqual(out_json["mode"], "export_config")
            self.assertEqual(
                out_json["config_sha256"],
                "61aeb558c97779320a4e8a6f1e788e2d9306c452e0ed6a4e715182a3a0f87f67",
            )
            self.assertTrue((drive_st / "live_status.json").is_file() or any(drive_st.glob("*.json")))

    def test_colab_launcher_outer_command_with_mode_all_smoke_and_drive_status_separation(self) -> None:
        """实测完整外层 colab_launcher + 内层 --mode all --smoke：验证嵌套 live_status 被拒、分离目录退出码 0 且 2+4 完成。"""
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _make_fake_exp02_workspace(base, seeds=[0])

            def _run_via_launcher(run_id: str, out_dir: Path, drive_out: Path, drive_status: Path) -> tuple[dict, Path]:
                l_dir = base / "_launchers" / run_id
                cmd = [
                    sys.executable,
                    "-m",
                    "experiments.coevo_benchmark.colab_launcher",
                    "launch",
                    "--run-dir",
                    str(l_dir),
                    "--run-id",
                    run_id,
                    "--cwd",
                    str(Path.cwd()),
                    "--drive-status-dir",
                    str(drive_status),
                    "--sync-interval-s",
                    "300",
                    "--",
                    sys.executable,
                    "-u",
                    "-m",
                    "experiments.coevo_benchmark.run_exp02_regret_curriculum",
                    "--mode",
                    "all",
                    "--input-root",
                    str(ws["input_root"]),
                    "--input-manifest",
                    str(ws["input_manifest"]),
                    "--output-root",
                    str(out_dir),
                    "--drive-sync-dir",
                    str(drive_out),
                    "--run-id",
                    run_id,
                    "--seeds",
                    "0",
                    "--device",
                    "cpu",
                    "--num-envs",
                    "2",
                    "--smoke",
                ]
                subprocess.run(cmd, capture_output=True, text=True, check=True)
                deadline = time.time() + 60.0
                st_obj = None
                while time.time() < deadline:
                    st_res = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "experiments.coevo_benchmark.colab_launcher",
                            "status",
                            "--run-dir",
                            str(l_dir),
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    st_obj = json.loads(st_res.stdout)
                    if not st_obj.get("alive") and st_obj.get("exit_code") is not None:
                        break
                    time.sleep(0.4)
                self.assertIsNotNone(st_obj)
                return st_obj, l_dir

            # 1) 负例：--drive-status-dir 嵌套在 --drive-sync-dir 内 -> 非空 Drive 防护生效，退出码非 0
            drive_nested = base / "drive_nested"
            st_bad, l_bad = _run_via_launcher(
                "exp02_nested_bad",
                base / "out_nested",
                drive_nested,
                drive_nested / "live_status" / "seed_0",
            )
            self.assertNotEqual(st_bad["exit_code"], 0)
            self.assertIn("FileExistsError", (l_bad / "runner.log").read_text(encoding="utf-8"))

            # 2) 正例：--drive-status-dir 与 --drive-sync-dir 完全分离，两端均为空目录 -> 退出码 0，Arm R 2+4 完成并同步 Drive
            out_ok = base / "out_sep_ok"
            drive_ok = base / "drive_sep_ok"
            drive_st_ok = base / "drive_live_status" / "exp02_regret_curriculum" / "exp02_sep_ok"
            st_ok, _ = _run_via_launcher("exp02_sep_ok", out_ok, drive_ok, drive_st_ok)
            self.assertEqual(st_ok["exit_code"], 0)
            iid_eps = json.loads((drive_ok / "eval/arm_R/seed_0/iid_confirm_320/episodes.json").read_text(encoding="utf-8"))
            cont_eps = json.loads((drive_ok / "eval/arm_R/seed_0/continual_dynamic/episodes.json").read_text(encoding="utf-8"))
            self.assertEqual((len(iid_eps), len(cont_eps)), (2, 4))
            self.assertTrue((drive_ok / "exp02_manifest.json").is_file())
            self.assertTrue(any(drive_st_ok.glob("*.json")))


if __name__ == "__main__":
    unittest.main()
