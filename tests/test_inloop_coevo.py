"""阶段 D 细粒度在线周期三元协同进化（π_a ↔ C_ψ ↔ π_H）单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Decision.capability.features import GRID_CHANNELS, GRID_SHAPE, TERM_DIM, VEC_DIM
from Decision.capability.model import CapabilityEnsemble, CapabilityNet
from Decision.pointer.graph import EDGE_FEAT_DIM, GLOBAL_FEAT_DIM, NODE_FEAT_DIM
from Decision.pointer.model import CapabilityPointerNet
from experiments.capability_stage_d.inloop_coevo_trainer import (
    OnlineHypergraphMentor,
    OnlineLegBuffer,
    _incremental_update_capability,
    _incremental_update_pointer,
    main as inloop_coevo_main,
    resolve_coevo_settings,
)
from runtime import load_checkpoint


def _make_dummy_ensemble() -> CapabilityEnsemble:
    members = [
        CapabilityNet(vec_dim=VEC_DIM, grid_channels=GRID_CHANNELS, hidden_dim=32, dropout=0.0)
        for _ in range(2)
    ]
    return CapabilityEnsemble(
        members=members,
        vec_mean=np.zeros((VEC_DIM,), dtype=np.float32),
        vec_std=np.ones((VEC_DIM,), dtype=np.float32),
        cost_scales=np.array([100.0, 35.0, 60000.0, 1.5, 200.0], dtype=np.float32),
        safety_calibration={
            "kappa": 1.0,
            "collision_threshold": 0.20,
            "reach_threshold": 0.45,
            "min_clear_threshold": -0.5,
        },
        metadata={"cost_means": [100.0, 35.0, 60000.0, 1.5, 200.0]},
    )


class TestInLoopCoEvolution(unittest.TestCase):
    def test_online_buffers_and_incremental_updates(self):
        rng = np.random.default_rng(42)
        buf = OnlineLegBuffer(anchor_path=None, max_online=64)
        fake_legs = []
        for i in range(24):
            fake_legs.append(
                {
                    "vec": rng.normal(size=(VEC_DIM,)).astype(np.float32),
                    "grid": rng.uniform(0.0, 1.0, size=GRID_SHAPE).astype(np.float32),
                    "costs": rng.uniform(10.0, 200.0, size=(5,)).astype(np.float32),
                    "min_clear": float(rng.uniform(0.5, 8.0)),
                    "collision": int(i % 6 == 0),
                    "reached": int(i % 5 != 0),
                    "valid_reach": 1,
                    "term": rng.normal(size=(TERM_DIM,)).astype(np.float32),
                }
            )
        buf.push_many(fake_legs)
        self.assertEqual(len(buf.online_records), 24)

        ens = _make_dummy_ensemble()
        cfg = resolve_coevo_settings({"cap_update_epochs": 2, "ptr_update_epochs": 2}, is_smoke=True)
        cap_rep = _incremental_update_capability(
            ens, buf, cfg, generation=1, device=torch.device("cpu"), is_smoke=True
        )
        self.assertEqual(cap_rep["generation"], 1)
        self.assertEqual(len(cap_rep["new_cost_means"]), 5)
        self.assertIn("elapsed_time", cap_rep["pre_sync"]["costs"])
        self.assertIn("elapsed_time", cap_rep["post_sync"]["costs"])

        mentor = OnlineHypergraphMentor(
            scales_n=[6],
            scenes_per_scale=2,
            start_seed=94000,
            max_online_contexts=4,
            j_base_scales=[100.0, 50.0, 55000.0, 2.0],
        )
        ptr_net = CapabilityPointerNet(
            node_dim=NODE_FEAT_DIM,
            edge_dim=EDGE_FEAT_DIM,
            global_dim=GLOBAL_FEAT_DIM,
            d_model=32,
            n_heads=4,
            n_layers=2,
            dropout=0.0,
        )
        ptr_rep = _incremental_update_pointer(
            ptr_net, ens, mentor, cfg, generation=1, device=torch.device("cpu"), epochs=2
        )
        self.assertEqual(ptr_rep["generation"], 1)
        self.assertGreaterEqual(ptr_rep["num_graph_samples"], 2)
        self.assertIn("pointer_top1_acc", ptr_rep["post_val"])

    def test_end_to_end_inloop_coevo_smoke(self):
        pretrained = Path(
            "Results/capability_stage_d/round1/TD3/pi1_capability_tour/"
            "20261119_231745_276808/closed/seed_0/models/best.pt"
        )
        cap_model = Path("Results/capability_stage_d/capability_r1/model/capability_ensemble.pt")
        cal_path = Path("Results/decision_calibration/pi_a_20_8.json")
        task_cfg = Path("experiments/dynamic_benchmark/configs/dynamic_patrol8.json")
        if not (pretrained.is_file() and cap_model.is_file() and cal_path.is_file() and task_cfg.is_file()):
            self.skipTest("缺少阶段 D Round-1 检查点、标定或任务配置")

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dirs = inloop_coevo_main(
                [
                    "-C",
                    "experiments/capability_stage_d/config_inloop_coevo.json",
                    "--experiment",
                    "pi1_capability_tour_coevo",
                    "--pretrained",
                    str(pretrained),
                    "--calibration",
                    str(cal_path),
                    "--capability-model",
                    str(cap_model),
                    "--num-envs",
                    "2",
                    "--device",
                    "cpu",
                    "--output-root",
                    tmpdir,
                    "--smoke-test",
                ]
            )
            self.assertEqual(len(run_dirs), 1)
            run_dir = Path(run_dirs[0])
            self.assertTrue((run_dir / "models" / "best.pt").is_file())
            self.assertTrue((run_dir / "models" / "capability_best.pt").is_file())
            self.assertTrue((run_dir / "models" / "pointer_best.pt").is_file())
            self.assertTrue((run_dir / "coevolution_history.json").is_file())
            self.assertTrue((run_dir / "generations" / "gen_00" / "controller.pt").is_file())
            self.assertTrue((run_dir / "generations" / "gen_01" / "gen_report.json").is_file())

            history = json.loads((run_dir / "coevolution_history.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(history), 1)

            # 检验保存的 best.pt 与代际检查点可以被独立恢复且满足 R9 / R10 约束
            _, _, meta = load_checkpoint(run_dir / "models" / "best.pt", device="cpu")
            self.assertEqual(meta["decision"]["strategy"], "pointer_tour")
            self.assertIsNotNone(meta.get("best_val_step"))
            self.assertGreaterEqual(meta["global_step"], 0)

            _, _, meta_g0 = load_checkpoint(run_dir / "generations" / "gen_00" / "controller.pt", device="cpu")
            self.assertIn("gen_00", meta_g0["decision"]["model_path"])
            self.assertIn("gen_00", meta_g0["decision"]["pointer_model_path"])
            self.assertIsNotNone(meta_g0["decision"].get("model_sha256"))


if __name__ == "__main__":
    unittest.main()
