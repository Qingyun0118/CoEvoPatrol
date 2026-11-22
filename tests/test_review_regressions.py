"""审查问题回归：真实 EC/末态、轨迹格式、指针监督与中断后的评估复用。"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Decision.capability.features import GRID_SHAPE, VEC_DIM, resample_trajectory, decode_terminal_state
from Decision.diffusion.autoencoder import (
    TrajectoryAutoencoder, pack_traj_scalars,
    evaluate_decoded_trajectories, evaluate_decoded_from_grid,
)
from Decision.diffusion.diffusion_model import CondEncoder, LatentDenoiser, LatentTrajectoryModel
from Decision.diffusion.schema import trajectory_schema
from Decision.diffusion.train_ae import train_autoencoder
from Decision.diffusion.train_diffusion import train_latent_diffusion
from Decision.pointer import train as pointer_train
from Decision.pointer.graph import NODE_FEAT_DIM, EDGE_FEAT_DIM, GLOBAL_FEAT_DIM
from experiments.capability_stage_d import inloop_coevo_trainer as coevo
from experiments.eval_fingerprint import can_resume_eval, write_eval_fingerprint


CURRENT_SCHEMA = {
    "traj_format_version": 2, "use_astar": False,
    "traj_resampling": "uniform_time", "traj_velocity_frame": "water", "thrust_recording": "step_hold",
}


def _dataset(root: Path, schema: dict | None = None) -> Path:
    """生成含独立 train/val/cal 的小型航段夹具，不读取正式实验数据。"""
    root.mkdir(parents=True, exist_ok=True)
    n = 12
    traj = np.zeros((n, 32, 8), dtype=np.float32)
    traj[..., 0] = np.linspace(0.0, 50.0 / 200.0, 32)
    traj[..., 2] = 1.0
    traj[..., 4] = 0.2
    traj[..., 6:8] = 0.5
    costs = np.tile([50.0, 20.0, 20000.0, 0.3, 5.0], (n, 1)).astype(np.float32)
    vec = np.zeros((n, VEC_DIM), dtype=np.float32)
    vec[:, 0] = 0.25
    np.savez_compressed(
        root / "legs.npz", traj=traj, traj_scalars=costs[:, :2], costs=costs,
        vec=vec, grid=np.zeros((n, *GRID_SHAPE), dtype=np.float32),
        reached=np.ones(n, dtype=np.uint8), valid_reach=np.ones(n, dtype=np.uint8),
        collision=np.zeros(n, dtype=np.uint8), min_clear=np.full(n, 100.0, dtype=np.float32),
        term=np.tile([1, 0, 0.2, 0, 0, 0.5, 0.5], (n, 1)).astype(np.float32),
        heur_costs=costs[:, :4], split=np.repeat([0, 1, 2], n // 3).astype(np.uint8),
    )
    (root / "manifest.json").write_text(json.dumps({
        "dataset_file": "legs.npz", "source_checkpoint": {"path": "fixture.pt"},
        "config": dict(CURRENT_SCHEMA if schema is None else schema),
    }), encoding="utf-8")
    return root


def _diffusion(ae: TrajectoryAutoencoder, metadata: dict | None = None) -> LatentTrajectoryModel:
    return LatentTrajectoryModel(
        ae, CondEncoder(cond_dim=32),
        LatentDenoiser(latent_dim=ae.latent_dim, cond_dim=32, hidden_dim=32, num_blocks=1),
        vec_mean=np.zeros(VEC_DIM, dtype=np.float32), vec_std=np.ones(VEC_DIM, dtype=np.float32),
        z_mean=np.zeros(ae.latent_dim, dtype=np.float32), z_std=np.ones(ae.latent_dim, dtype=np.float32),
        timesteps=10, metadata=metadata,
    )


class TestReviewRegressions(unittest.TestCase):
    def test_reversing_thrust_preserves_real_ec_and_instantaneous_terminal(self):
        # 一个重采样区间内正负推力相抵，真实绝对推力积分仍非零。
        thrust = np.array([[0, 0], [500, 500], [-500, -500]], dtype=np.float64)
        traj = np.array([[20, 50, 0], [21, 50, 0], [22, 50, 0]], dtype=np.float64)
        sampled, pl, pt = resample_trajectory(traj, thrust, [20, 50], [22, 50], dt=0.5, num_points=2)
        actual_ec = float(np.abs(thrust[1:]).sum() * 0.5)
        sc = pack_traj_scalars(np.array([[pl, pt]]), np.array([[pl, pt, actual_ec, 0, 0]]), np.array([1]))[None]
        ev = evaluate_decoded_trajectories(sampled[None, None], sc, [[20, 50]], [[22, 50]], [], 2.8)
        ev_grid = evaluate_decoded_from_grid(sampled[None, None], sc, np.array([2.0]), np.zeros((1, 32, 16)))
        self.assertAlmostEqual(float(ev["costs_samples"][0, 0, 2]), actual_ec, places=3)
        self.assertAlmostEqual(float(ev_grid["costs_samples"][0, 0, 2]), actual_ec, places=3)
        terminal = decode_terminal_state([20, 50], [22, 50], ev["term_samples"][0, 0], [0, 0])
        self.assertEqual(terminal["left_thrust"], -500.0)
        self.assertEqual(terminal["right_thrust"], -500.0)

    def test_new_training_rejects_legacy_or_incomplete_dataset_before_fitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            for label, cfg in (("legacy", {}), ("partial", {"traj_format_version": 2})):
                ds = _dataset(td / label, cfg)
                with self.subTest(label=label), self.assertRaisesRegex(ValueError, "轨迹格式 v2"):
                    train_autoencoder(dataset_dir=ds, output_dir=td / "out", epochs=1, device="cpu")

    def test_cpu_ae_diffusion_training_roundtrip_and_schema_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ds = _dataset(td / "dataset")
            ae_report = train_autoencoder(
                dataset_dir=ds, output_dir=td / "ae", latent_dim=8, base_channels=16,
                epochs=1, batch_size=4, device="cpu",
            )
            _, meta = TrajectoryAutoencoder.load(ae_report["checkpoint"])
            for key, value in CURRENT_SCHEMA.items():
                self.assertEqual(meta[key], value)
            diff_report = train_latent_diffusion(
                dataset_dir=ds, autoencoder_path=ae_report["checkpoint"], output_dir=td / "diff",
                timesteps=10, cond_dim=32, hidden_dim=32, num_blocks=1, epochs=1, batch_size=4,
                num_eval_samples=2, ddim_steps=2, device="cpu",
            )
            loaded = LatentTrajectoryModel.load(diff_report["checkpoint"])
            self.assertEqual(loaded.autoencoder.scalar_dim, 5)
            self.assertEqual(trajectory_schema(loaded.metadata), CURRENT_SCHEMA)
            v = np.zeros((1, VEC_DIM), dtype=np.float32)
            g = np.zeros((1, *GRID_SHAPE), dtype=np.float32)
            pred = loaded.predict_and_evaluate(v, g, [[20, 50]], [[70, 50]], [], 2.8, num_samples=2, ddim_steps=2)
            self.assertEqual(pred["cost_mean"].shape, (1, 5))
            self.assertTrue(np.isfinite(pred["cost_mean"]).all())

            # A* 特征定义不同，即使网络维数相同也必须在编码数据前拒绝。
            manifest = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
            manifest["config"]["use_astar"] = True
            (ds / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch("Decision.diffusion.train_diffusion._encode_all_latents") as encode:
                with self.assertRaisesRegex(ValueError, "use_astar"):
                    train_latent_diffusion(
                        dataset_dir=ds, autoencoder_path=ae_report["checkpoint"], output_dir=td / "bad",
                        epochs=1, device="cpu",
                    )
                encode.assert_not_called()

    def test_legacy_weights_stay_readable_without_reinterpreting_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            old_ae = TrajectoryAutoencoder(scalar_dim=4, latent_dim=8, base_channels=16)
            path = old_ae.save(td / "old.pt")
            payload = torch.load(path, weights_only=True)
            payload["version"] = 1
            payload["metadata"] = {}
            torch.save(payload, path)
            ae, meta = TrajectoryAutoencoder.load(path)
            self.assertEqual(meta["traj_resampling"], "arc_length")
            self.assertEqual(meta["traj_velocity_frame"], "ground")
            old_model = _diffusion(ae, {"use_astar": False, "autoencoder_meta": {}})
            old_model.save(td / "old_diff.pt")
            old_payload = torch.load(td / "old_diff.pt", weights_only=True)
            old_payload["metadata"] = {"use_astar": False, "autoencoder_meta": {}}
            torch.save(old_payload, td / "old_diff.pt")
            old_model = LatentTrajectoryModel.load(td / "old_diff.pt")
            self.assertFalse(old_model.metadata["use_astar"])
            v = np.zeros((1, VEC_DIM), dtype=np.float32)
            g = np.zeros((1, *GRID_SHAPE), dtype=np.float32)
            _, sc, _ = old_model.sample_trajectories(v, g, num_samples=1, ddim_steps=2)
            self.assertEqual(sc.shape, (1, 1, 4))
            with self.assertRaisesRegex(ValueError, "缺少逐点时间"):
                old_model.predict_and_evaluate(v, g, [[20, 50]], [[70, 50]], [], 2.8, num_samples=1, ddim_steps=2)

    def test_offline_and_online_pointer_targets_match_lexicographic_teacher(self):
        # 仅总代价+25会错误选择第二条；专家以整条路线的约束违反数优先。
        graph = SimpleNamespace(
            m=2, remaining=[0, 1], node_feats=np.zeros((2, NODE_FEAT_DIM), dtype=np.float32),
            edge_feats=np.zeros((2, 2, EDGE_FEAT_DIM), dtype=np.float32),
            global_feats=np.zeros(GLOBAL_FEAT_DIM, dtype=np.float32),
            first_viol=np.array([0, 0]), first_score=np.array([40.0, 10.0]),
        )
        expert = (0, [0, 1, 2], (0, 40.0), {0: (0, 40.0), 1: (1, 10.0)})
        ensemble = SimpleNamespace(metadata={"use_astar": False, "cost_means": [100, 40, 50000, 1, 100]})
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cal = td / "cal.json"
            cal.write_text(json.dumps({"scales": [100, 40, 50000, 1]}), encoding="utf-8")
            with patch.object(pointer_train.CapabilityEnsemble, "load", return_value=ensemble), \
                 patch.object(pointer_train, "build_capability_graph", return_value=graph), \
                 patch.object(pointer_train, "solve_expert_on_graph", return_value=expert):
                ds = pointer_train.collect_dream_dataset(
                    "fixture.pt", cal, td / "dream", scales_n=(2,), scenes_per_scale=1, device="cpu",
                )
            with np.load(ds / "dream_graphs.npz") as saved:
                self.assertEqual(int(saved["target_idx"][0]), int(np.argmin(saved["q_delta"][0, :2])))
                offline_q = saved["q_delta"][0, :2].copy()
            mentor = coevo.OnlineHypergraphMentor(
                scales_n=[2], scenes_per_scale=1, start_seed=90000, max_online_contexts=2,
                j_base_scales=[100, 40, 50000, 1], use_astar=False,
            )
            with patch.object(coevo, "build_capability_graph", return_value=graph), \
                 patch.object(coevo, "solve_expert_on_graph", return_value=expert):
                online = mentor.build_generation_graph_dataset(ensemble, seed=0)
            self.assertEqual(int(online["target_idx"][0]), int(np.argmin(online["q_delta"][0, :2])))
            np.testing.assert_allclose(online["q_delta"][0, :2], offline_q)

    def test_interrupted_replacement_cannot_resume_old_result(self):
        # 通过真实 worker 调用链覆盖旧轨迹后中断；旧 A 及新 B 都不能被判为完成。
        for module_name, worker_name in (
            ("experiments.capability_stage_a.evaluate", "_run_preset_job"),
            ("experiments.capability_stage_b.evaluate", "_run_job"),
            ("experiments.capability_stage_b.eval_hybrid", "_run_job"),
        ):
            module = importlib.import_module(module_name)
            with self.subTest(module=module_name), tempfile.TemporaryDirectory() as tmp:
                td = Path(tmp)
                out = td / "eval"
                out.mkdir()
                fp_a, fp_b = {"id": "A"}, {"id": "B"}
                for name, value in (("summary.json", {}), ("episodes.json", [])):
                    (out / name).write_text(json.dumps(value), encoding="utf-8")
                write_eval_fingerprint(out, fp_a)
                suite = td / "suite.json"
                suite.write_text('{"cases": []}', encoding="utf-8")
                job = dict(pretrained="fixture.pt", device="cpu", suite_path=str(suite), max_cases=None,
                           run_dir=str(out), decision_cfg={}, fingerprint=fp_b, suite_name="test", label="B")

                def interrupted(*args, **kwargs):
                    self.assertFalse(can_resume_eval(out, fp_a))
                    (out / "trajectory.npz").write_bytes(b"partial-B")
                    raise RuntimeError("模拟中断")

                with patch.object(module, "load_checkpoint", return_value=(None, None, None)), \
                     patch.object(module, "evaluate_suite", side_effect=interrupted):
                    with self.assertRaisesRegex(RuntimeError, "模拟中断"):
                        getattr(module, worker_name)(job)
                self.assertFalse(can_resume_eval(out, fp_a))
                self.assertFalse(can_resume_eval(out, fp_b))
                with patch.object(module, "load_checkpoint", return_value=(None, None, None)), \
                     patch.object(module, "evaluate_suite", return_value=({}, [])):
                    getattr(module, worker_name)(job)
                self.assertTrue(can_resume_eval(out, fp_b))
                self.assertFalse(can_resume_eval(out, fp_a))


if __name__ == "__main__":
    unittest.main()
