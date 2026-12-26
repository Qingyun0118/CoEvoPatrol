"""实验 2（exp/02-regret-curriculum）与共享在线残差能力更新引擎的完整回归测试。"""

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
            drive_root = base / "drive_exp02"

            # 2) migration_smoke（验证 v000==F0 与锚点划分）
            ms = run_exp02(
                mode="migration_smoke",
                input_root=ws["input_root"],
                input_manifest=ws["input_manifest"],
                output_root=out_root,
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


if __name__ == "__main__":
    unittest.main()
