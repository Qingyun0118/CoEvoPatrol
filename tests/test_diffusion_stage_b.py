"""阶段 B 轨迹自编码器、隐空间扩散采样、解析物理代价与决策器集成的单元测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Decision.capability.features import GRID_SHAPE, RESAMPLE_POINTS, TRAJ_CHANNELS, VEC_DIM
from Decision.capability.model import CapabilityEnsemble, CapabilityNet
from Decision.diffusion.autoencoder import (
    SCALAR_DIM,
    TrajectoryAutoencoder,
    evaluate_decoded_from_grid,
    evaluate_decoded_trajectories,
    pack_traj_scalars,
)
from Decision.diffusion.diffusion_model import CondEncoder, LatentDenoiser, LatentTrajectoryModel
from Decision.diffusion.hybrid import (
    HYBRID_VEC_DIM,
    TRAJ_DIST_FEAT_DIM,
    HybridCapabilityEnsemble,
    HybridTourSelector,
    extract_diffusion_dist_features,
)
from Decision.diffusion_selector import DiffusionTourSelector
from Decision.heuristic import make_selector
from Env.env import USVEnv
from runtime import resolve_decision_config


class TestDiffusionStageB(unittest.TestCase):
    def test_autoencoder_roundtrip_and_save_load(self):
        torch.manual_seed(0)
        ae = TrajectoryAutoencoder(latent_dim=16, base_channels=32)
        tr = torch.randn(4, RESAMPLE_POINTS, TRAJ_CHANNELS)
        sc = torch.randn(4, SCALAR_DIM)
        rec_tr, rec_sc, z = ae(tr, sc)
        self.assertEqual(rec_tr.shape, (4, RESAMPLE_POINTS, TRAJ_CHANNELS))
        self.assertEqual(rec_sc.shape, (4, SCALAR_DIM))
        self.assertEqual(z.shape, (4, 16))
        # 验证解码航向落在单位圆上且推力在物理范围内
        cs_norm = torch.hypot(rec_tr[:, :, 2], rec_tr[:, :, 3])
        torch.testing.assert_close(cs_norm, torch.ones_like(cs_norm), atol=1e-5, rtol=1e-5)
        self.assertTrue(bool(torch.all(rec_tr[:, :, 6:8] >= -0.5 - 1e-6)))
        self.assertTrue(bool(torch.all(rec_tr[:, :, 6:8] <= 1.0 + 1e-6)))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ae.pt"
            ae.save(p, metadata={"tag": "test"})
            loaded, meta = TrajectoryAutoencoder.load(p, device="cpu")
            self.assertEqual(meta["tag"], "test")
            ae.eval()
            with torch.no_grad():
                r1, s1, _ = ae(tr, sc)
                r2, s2, _ = loaded(tr, sc)
            torch.testing.assert_close(r1, r2, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(s1, s2, atol=1e-6, rtol=1e-6)

    def test_analytical_decoded_trajectory_clearance_and_grid_eval(self):
        # 直线轨迹从 (0,0) 到 (40,0)，障碍位于 (20, 8) 半径 4，船体半径 2 -> 最小净空 = 2.0 m
        tr = np.zeros((1, 2, RESAMPLE_POINTS, TRAJ_CHANNELS), dtype=np.float32)
        tr[0, 0, :, 0] = np.linspace(0.0, 40.0, RESAMPLE_POINTS) / 200.0
        tr[0, 0, :, 2] = 1.0
        tr[0, 0, :, 6:8] = 0.5  # 500 N + 500 N = 1000 N
        # 第 2 条轨迹偏到 y=6.5 -> 碰撞（净空 = -0.5 m）
        tr[0, 1] = tr[0, 0]
        tr[0, 1, :, 1] = 6.5 / 200.0

        sc = pack_traj_scalars(
            np.array([[40.0, 20.0], [40.0, 20.0]], dtype=np.float32),
            np.array([[40.0, 20.0, 20000.0, 0.5, 0.0]] * 2, dtype=np.float32),
            np.array([1, 1], dtype=np.uint8),
        )[None, :, :]
        # reach_logit 放大以确保高可达概率
        sc[:, :, 3] = 5.0

        obs = [{"x": 20.0, "y": 8.0, "radius": 4.0}]
        ev = evaluate_decoded_trajectories(
            tr, sc, np.array([[0.0, 0.0]]), np.array([[40.0, 0.0]]), obs, boat_radius=2.0
        )
        self.assertAlmostEqual(float(ev["min_clear_samples"][0, 0]), 2.0, places=4)
        self.assertEqual(float(ev["coll_samples"][0, 0]), 0.0)
        self.assertLess(float(ev["min_clear_samples"][0, 1]), 0.0)
        self.assertEqual(float(ev["coll_samples"][0, 1]), 1.0)
        # EC = (500 + 500) * 20 = 20000
        self.assertAlmostEqual(float(ev["costs_samples"][0, 0, 2]), 20000.0, delta=10.0)

        # 同时验证离线栅格解析接口形状和数值有限性
        grid_occ = np.zeros((1, 32, 16), dtype=np.float32)
        ev_g = evaluate_decoded_from_grid(tr, sc, np.array([40.0]), grid_occ)
        self.assertEqual(ev_g["costs_samples"].shape, (1, 2, 5))
        self.assertTrue(np.all(np.isfinite(ev_g["costs_samples"])))

    def test_diffusion_model_save_load_determinism_and_env_integration(self):
        torch.manual_seed(7)
        ae = TrajectoryAutoencoder(latent_dim=12, base_channels=32)
        cond = CondEncoder(cond_dim=64)
        den = LatentDenoiser(latent_dim=12, cond_dim=64, hidden_dim=64, num_blocks=2)
        model = LatentTrajectoryModel(
            ae,
            cond,
            den,
            vec_mean=np.zeros(VEC_DIM, dtype=np.float32),
            vec_std=np.ones(VEC_DIM, dtype=np.float32),
            z_mean=np.zeros(12, dtype=np.float32),
            z_std=np.ones(12, dtype=np.float32),
            timesteps=40,
            metadata={"cost_means": [148.31, 74.58, 81320.18, 9.08, 312.97]},
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "diff_cap.pt"
            model.save(ckpt)
            loaded = LatentTrajectoryModel.load(ckpt, device="cpu")
            v = np.zeros((3, VEC_DIM), dtype=np.float32)
            g = np.zeros((3, *GRID_SHAPE), dtype=np.float32)
            tr1, sc1, _ = loaded.sample_trajectories(v, g, num_samples=4, ddim_steps=5, seed=42)
            tr2, sc2, _ = loaded.sample_trajectories(v, g, num_samples=4, ddim_steps=5, seed=42)
            np.testing.assert_allclose(tr1, tr2, atol=1e-6)
            np.testing.assert_allclose(sc1, sc2, atol=1e-6)

            for strategy in ("diffusion_tour", "diffusion_greedy"):
                cfg = resolve_decision_config(
                    {
                        "strategy": strategy,
                        "model_path": str(ckpt),
                        "omega": [0.5, 0.0, 0.5],
                        "num_samples": 4,
                        "ddim_steps": 5,
                    }
                )
                selector = make_selector(cfg)
                self.assertIsInstance(selector, DiffusionTourSelector)
                env = USVEnv(
                    num_waypoints=3,
                    num_obstacles=5,
                    num_vortices=2,
                    closed_loop=True,
                    target_selection="nearest_on_reach",
                    target_selector=selector,
                    max_steps=20,
                )
                try:
                    _, info = env.reset(seed=777)
                    self.assertIn(info["target_index"], (0, 1, 2))
                    for _ in range(4):
                        _, _, term, trunc, _ = env.step(np.array([0.4, 0.4], dtype=np.float32))
                        if term or trunc:
                            break
                    selector.finish(env.decision_context())
                    summary = selector.summary()
                    self.assertEqual(summary["strategy"], strategy)
                    self.assertGreaterEqual(summary["decision_count"], 1)
                finally:
                    env.close()

    def test_hybrid_cphi_and_mc_selectors_roundtrip_and_env(self):
        torch.manual_seed(11)
        ae = TrajectoryAutoencoder(latent_dim=12, base_channels=32)
        cond = CondEncoder(cond_dim=64)
        den = LatentDenoiser(latent_dim=12, cond_dim=64, hidden_dim=64, num_blocks=2)
        diff_model = LatentTrajectoryModel(
            ae,
            cond,
            den,
            vec_mean=np.zeros(VEC_DIM, dtype=np.float32),
            vec_std=np.ones(VEC_DIM, dtype=np.float32),
            z_mean=np.zeros(12, dtype=np.float32),
            z_std=np.ones(12, dtype=np.float32),
            timesteps=40,
            metadata={"cost_means": [148.31, 74.58, 81320.18, 9.08, 312.97]},
        )

        # 验证 18 维轨迹分布摘要提取的形状、有限性与确定性
        v = np.zeros((3, VEC_DIM), dtype=np.float32)
        g = np.zeros((3, *GRID_SHAPE), dtype=np.float32)
        f1 = extract_diffusion_dist_features(diff_model, v, g, num_samples=4, ddim_steps=4, seed=99)
        f2 = extract_diffusion_dist_features(diff_model, v, g, num_samples=4, ddim_steps=4, seed=99)
        self.assertEqual(f1["traj_feat"].shape, (3, TRAJ_DIST_FEAT_DIM))
        self.assertTrue(np.all(np.isfinite(f1["traj_feat"])))
        np.testing.assert_allclose(f1["traj_feat"], f2["traj_feat"], atol=1e-6)

        hyb_ens = HybridCapabilityEnsemble(
            [CapabilityNet(vec_dim=HYBRID_VEC_DIM, hidden_dim=32) for _ in range(2)],
            vec_mean=np.zeros(HYBRID_VEC_DIM, dtype=np.float32),
            vec_std=np.ones(HYBRID_VEC_DIM, dtype=np.float32),
            cost_scales=np.array([148.31, 74.58, 81320.18, 9.08, 312.97], dtype=np.float32),
        )
        stage_a_ens = CapabilityEnsemble(
            [CapabilityNet(vec_dim=VEC_DIM, hidden_dim=32) for _ in range(2)],
            vec_mean=np.zeros(VEC_DIM, dtype=np.float32),
            vec_std=np.ones(VEC_DIM, dtype=np.float32),
            cost_scales=np.array([148.31, 74.58, 81320.18, 9.08, 312.97], dtype=np.float32),
        )

        with tempfile.TemporaryDirectory() as tmp:
            diff_ckpt = Path(tmp) / "diff.pt"
            hyb_ckpt = Path(tmp) / "hyb.pt"
            cap_ckpt = Path(tmp) / "cap.pt"
            diff_model.save(diff_ckpt)
            hyb_ens.save(hyb_ckpt)
            stage_a_ens.save(cap_ckpt)

            loaded_hyb = HybridCapabilityEnsemble.load(hyb_ckpt, device="cpu")
            aug = np.concatenate([v, f1["traj_feat"]], axis=1)
            pred = loaded_hyb.predict(aug, g)
            self.assertEqual(pred["cost_mean"].shape, (3, 5))
            self.assertTrue(np.all(np.isfinite(pred["cost_mean"])))

            for strategy, head_ckpt in (
                ("hybrid_cphi_tour", hyb_ckpt),
                ("hybrid_mc_tour", cap_ckpt),
            ):
                cfg = resolve_decision_config(
                    {
                        "strategy": strategy,
                        "diffusion_model_path": str(diff_ckpt),
                        "head_model_path": str(head_ckpt),
                        "omega": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                        "num_samples": 4,
                        "ddim_steps": 4,
                        "arrival_modes": 2,
                    }
                )
                selector = make_selector(cfg)
                self.assertIsInstance(selector, HybridTourSelector)
                env = USVEnv(
                    num_waypoints=3,
                    num_obstacles=5,
                    num_vortices=2,
                    closed_loop=True,
                    target_selection="nearest_on_reach",
                    target_selector=selector,
                    max_steps=20,
                )
                try:
                    _, info = env.reset(seed=888)
                    self.assertIn(info["target_index"], (0, 1, 2))
                    for _ in range(4):
                        _, _, term, trunc, _ = env.step(np.array([0.4, 0.4], dtype=np.float32))
                        if term or trunc:
                            break
                    selector.finish(env.decision_context())
                    summary = selector.summary()
                    self.assertEqual(summary["strategy"], strategy)
                    self.assertGreaterEqual(summary["decision_count"], 1)
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
