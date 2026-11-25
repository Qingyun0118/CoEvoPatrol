"""v2 高分辨率 6 通道流-障记忆能力模型与安全优先决策层单元测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Decision.capability.features import (
    GRID_V2_SHAPE,
    VEC_V2_DIM,
    attach_flow_memory_channels,
    build_static_corridor_grid_v2,
    extract_leg_features_v2,
)
from Decision.capability.model import CapabilityEnsemble, CapabilityNet
from Decision.capability.train import train_capability_ensemble
from Decision.capability_selector import CapabilityTourSelector
from Decision.pointer.model import CapabilityPointerNet
from Decision.pointer_selector import PointerTourSelector
from Env.env import USVEnv
from runtime import write_json


class TestCapabilityV2(unittest.TestCase):
    def test_env_causal_flow_history_and_v2_se2_invariance(self):
        env = USVEnv(
            num_waypoints=5,
            num_obstacles=12,
            num_vortices=4,
            closed_loop=True,
            target_selection="nearest_on_reach",
        )
        try:
            env.reset(seed=9101)
            ctx0 = env.decision_context()
            self.assertIn("flow_history", ctx0)
            self.assertEqual(ctx0["flow_history"].shape, (1, 4))

            # 推进一步后 flow_history 随航程增长且只含有限值
            for _ in range(25):
                env.step(np.array([1.0, 1.0], dtype=np.float32))
            ctx1 = env.decision_context()
            self.assertGreaterEqual(len(ctx1["flow_history"]), 2)
            self.assertTrue(np.all(np.isfinite(ctx1["flow_history"])))

            # 检验 v2 特征维度及 SE(2) 旋转平移不变性（仅用局部障碍和因果流场记忆）
            target = env.waypoints[0].copy()
            vec1, grid1 = extract_leg_features_v2(
                ctx1, target, ctx1["obstacles"], ctx1["map_size"], float(ctx1["boat_radius"]), ctx1["flow_history"]
            )
            self.assertEqual(vec1.shape, (VEC_V2_DIM,))
            self.assertEqual(grid1.shape, GRID_V2_SHAPE)
            self.assertTrue(np.all(np.isfinite(vec1)))
            self.assertTrue(np.all(np.isfinite(grid1)))

            # 施加任意刚体平移 + 旋转（障碍、起点、目标、速度、航向、历史流速整体旋转）
            ang = 0.73
            c, s = np.cos(ang), np.sin(ang)
            R = np.array([[c, -s], [s, c]], dtype=np.float64)
            shift = np.array([37.5, -19.2], dtype=np.float64)

            def rot_pt(p):
                return (R @ np.asarray(p, dtype=np.float64)) + shift

            def rot_vec(v):
                return R @ np.asarray(v, dtype=np.float64)

            ctx_r = dict(ctx1)
            ctx_r["position"] = rot_pt(ctx1["position"])
            ctx_r["heading"] = float(ctx1["heading"]) + ang
            vr = np.asarray(ctx1["velocity_r"], dtype=np.float64).copy()
            vr[:2] = rot_vec(vr[:2])
            ctx_r["velocity_r"] = vr
            ctx_r["current"] = rot_vec(ctx1["current"])
            ctx_r["obstacles"] = [
                {"x": float(rot_pt([o["x"], o["y"]])[0]), "y": float(rot_pt([o["x"], o["y"]])[1]), "radius": o["radius"]}
                for o in ctx1["obstacles"]
            ]
            # 足够大的地图避免边界墙距通道影响纯旋转不变性对比
            big_map = np.array([10000.0, 10000.0])
            ctx_a = dict(ctx1)
            ctx_a["map_size"] = big_map
            ctx_r["map_size"] = big_map
            fh = np.asarray(ctx1["flow_history"], dtype=np.float64)
            fh_r = np.zeros_like(fh)
            for i in range(len(fh)):
                fh_r[i, :2] = rot_pt(fh[i, :2])
                fh_r[i, 2:4] = rot_vec(fh[i, 2:4])

            va, ga = extract_leg_features_v2(ctx_a, target, ctx_a["obstacles"], big_map, float(ctx1["boat_radius"]), fh)
            vb, gb = extract_leg_features_v2(ctx_r, rot_pt(target), ctx_r["obstacles"], big_map, float(ctx1["boat_radius"]), fh_r)
            # 排除壁面距离通道(grid[1])与向量壁距(vec[10], vec[11])，其余应严格 SE(2) 不变
            keep_vec = [i for i in range(VEC_V2_DIM) if i not in (10, 11)]
            np.testing.assert_allclose(va[keep_vec], vb[keep_vec], atol=1e-4)
            for ch in (0, 2, 3, 4, 5):
                np.testing.assert_allclose(ga[ch], gb[ch], atol=1e-4)
        finally:
            env.close()

    def test_v2_train_save_load_and_selectors_end_to_end(self):
        rng = np.random.default_rng(1234)
        n = 48
        vecs = rng.normal(0.0, 0.5, size=(n, VEC_V2_DIM)).astype(np.float32)
        grids = rng.uniform(0.0, 1.0, size=(n, *GRID_V2_SHAPE)).astype(np.float32)
        costs = rng.uniform(1.0, 100.0, size=(n, 5)).astype(np.float32)
        min_clear = rng.uniform(-0.2, 10.0, size=(n,)).astype(np.float32)
        coll = (rng.random(n) < 0.25).astype(np.uint8)
        reached = np.ones(n, dtype=np.uint8)
        valid_reach = np.ones(n, dtype=np.uint8)
        term = np.zeros((n, 7), dtype=np.float32)
        term[:, 0] = 1.0
        heur = np.full((n, 4), np.nan, dtype=np.float32)
        split = np.array([0] * 30 + [1] * 9 + [2] * 9, dtype=np.int8)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ds_dir = tmp / "ds"
            ds_dir.mkdir()
            np.savez_compressed(
                ds_dir / "dataset.npz",
                vec=vecs,
                grid=grids,
                costs=costs,
                min_clear=min_clear,
                collision=coll,
                reached=reached,
                valid_reach=valid_reach,
                term=term,
                heur_costs=heur,
                split=split,
            )
            write_json(
                ds_dir / "manifest.json",
                {
                    "source_checkpoint": "dummy.pt",
                    "dataset_file": "dataset.npz",
                    "config": {"use_astar": False, "feature_version": 2},
                    "summary": {"num_legs": n},
                },
            )
            rep = train_capability_ensemble(
                dataset_dir=ds_dir,
                output_dir=tmp / "model",
                num_members=2,
                epochs=2,
                batch_size=16,
                hidden_dim=64,
                seed=0,
                device="cpu",
            )
            ckpt = Path(rep["checkpoint"])
            ens = CapabilityEnsemble.load(ckpt, device="cpu")
            self.assertEqual(ens.feature_version, 2)
            self.assertEqual(ens.vec_dim, VEC_V2_DIM)
            self.assertEqual(ens.grid_shape, GRID_V2_SHAPE)
            self.assertIn("coll_temperature", ens.safety_calibration)

            # 测试 CapabilityTourSelector 与 PointerTourSelector 直接加载 v2 模型
            cap_sel = CapabilityTourSelector(
                {
                    "strategy": "capability_tour",
                    "model_path": str(ckpt),
                    "device": "cpu",
                    "collision_threshold": 0.99,
                    "collision_penalty_weight": 20.0,
                },
                ensemble=ens,
            )
            ptr_net = CapabilityPointerNet(d_model=64, n_heads=4, n_layers=2)
            ptr_sel = PointerTourSelector(
                {
                    "strategy": "pointer_tour",
                    "model_path": str(ckpt),
                    "device": "cpu",
                    "collision_threshold": 0.99,
                    "collision_penalty_weight": 20.0,
                },
                ensemble=ens,
                pointer_net=ptr_net,
            )

            for sel in (cap_sel, ptr_sel):
                env = USVEnv(
                    num_waypoints=5,
                    num_obstacles=12,
                    num_vortices=4,
                    closed_loop=True,
                    target_selection="nearest_on_reach",
                    target_selector=sel,
                )
                try:
                    env.reset(seed=9102)
                    self.assertEqual(len(sel.trace), 1)
                    self.assertIn(sel.trace[0]["chosen_index"], range(5))
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
