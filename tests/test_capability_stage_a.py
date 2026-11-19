"""阶段 A 能力模型特征、安全指标、集成检查点、二阶 DP 与决策器集成的单元测试。"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Decision.capability.collect import validate_collection_seeds
from Decision.capability.features import (
    GRID_SHAPE,
    RESAMPLE_POINTS,
    TRAJ_CHANNELS,
    VEC_DIM,
    compute_leg_safety,
    decode_terminal_state,
    encode_terminal_state,
    extract_leg_features,
    resample_trajectory,
    resolve_omega,
)
from Decision.capability.model import CapabilityEnsemble, CapabilityNet
from Decision.capability_selector import CapabilityTourSelector, solve_second_order_tour_dp
from Decision.heuristic import make_selector
from Env.env import USVEnv
from runtime import resolve_decision_config


class TestCapabilityStageA(unittest.TestCase):
    def test_safety_metric_and_collision_flag(self):
        # 船体在 y=0 沿 x 从 0 走到 20，障碍在 (10, 8)，半径 4，船体半径 2 -> 最小净空 = 8 - 6 = 2m
        traj = np.column_stack([np.linspace(0.0, 20.0, 21), np.zeros(21)])
        obs = [{"x": 10.0, "y": 8.0, "radius": 4.0}]
        s_h, min_c, coll = compute_leg_safety(traj, obs, boat_radius=2.0, dt=0.05, d0=10.0)
        self.assertAlmostEqual(min_c, 2.0, places=6)
        self.assertFalse(coll)
        self.assertGreater(s_h, 0.0)

        # 障碍贴近到 y=5.5 -> 最小净空 = -0.5 <= 0 -> 碰撞为真
        obs_hit = [{"x": 10.0, "y": 5.5, "radius": 4.0}]
        _, min_c2, coll2 = compute_leg_safety(traj, obs_hit, boat_radius=2.0, dt=0.05, d0=10.0)
        self.assertAlmostEqual(min_c2, -0.5, places=6)
        self.assertTrue(coll2)

    def test_omega_validation_2d_and_3d(self):
        w3 = resolve_omega([2.0, 1.0, 1.0])
        np.testing.assert_allclose(w3, [0.5, 0.25, 0.25])
        w2 = resolve_omega([0.4, 0.0, 0.6])
        np.testing.assert_allclose(w2, [0.4, 0.0, 0.6])
        with self.assertRaises(ValueError):
            resolve_omega([0.5, 0.5])
        with self.assertRaises(ValueError):
            resolve_omega([0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            resolve_omega([-0.1, 0.6, 0.5])

    def test_leg_features_rotation_translation_invariance_and_info_boundary(self):
        # 在足够大地图内部（远离边界墙）旋转并平移起点、目标、速度、海流和障碍，验证局部特征与栅格不变。
        map_size = np.array([1000.0, 1000.0])
        boat_r = 2.8
        start = np.array([400.0, 400.0])
        target = np.array([480.0, 420.0])
        heading = 0.7
        vr = np.array([1.8, -0.6, 0.15])
        cur = np.array([0.4, -0.3])
        obstacles = [{"x": 440.0, "y": 418.0, "radius": 4.0}, {"x": 455.0, "y": 395.0, "radius": 4.0}]
        state = {
            "position": start,
            "velocity_r": vr,
            "heading": heading,
            "left_thrust": 700.0,
            "right_thrust": 500.0,
            "current": cur,
        }
        # 用直线参考路径消除栅格离散化朝向差异，精确检验坐标对齐不变性
        ref = np.array([start, target], dtype=np.float64)
        vec1, grid1, _ = extract_leg_features(state, target, obstacles, map_size, boat_r, ref_path=ref)
        self.assertEqual(vec1.shape, (VEC_DIM,))
        self.assertEqual(grid1.shape, GRID_SHAPE)

        phi = 1.23
        rot = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
        shift = np.array([500.0, 520.0])
        start2 = shift + rot @ (start - start)
        target2 = shift + rot @ (target - start)
        obs2 = [
            {"x": float((shift + rot @ (np.array([o["x"], o["y"]]) - start))[0]),
             "y": float((shift + rot @ (np.array([o["x"], o["y"]]) - start))[1]),
             "radius": o["radius"]}
            for o in obstacles
        ]
        vr2 = np.array([*(rot @ vr[:2]), vr[2]])
        cur2 = rot @ cur
        state2 = {
            "position": start2,
            "velocity_r": vr2,
            "heading": (heading + phi) % (2.0 * math.pi),
            "left_thrust": 700.0,
            "right_thrust": 500.0,
            "current": cur2,
        }
        ref2 = np.array([start2, target2], dtype=np.float64)
        vec2, grid2, _ = extract_leg_features(state2, target2, obs2, map_size, boat_r, ref_path=ref2)
        np.testing.assert_allclose(vec1, vec2, atol=1e-5)
        np.testing.assert_allclose(grid1, grid2, atol=1e-5)

    def test_terminal_state_roundtrip_and_trajectory_resample(self):
        start = np.array([10.0, 20.0])
        target = np.array([90.0, 80.0])
        term_in = {
            "heading": 1.85,
            "velocity_r": np.array([1.2, 2.1, -0.25]),
            "left_thrust": 650.0,
            "right_thrust": 420.0,
        }
        enc = encode_terminal_state(start, target, term_in)
        dec = decode_terminal_state(start, target, enc, current_estimate=np.array([0.2, 0.1]))
        self.assertAlmostEqual(dec["heading"], term_in["heading"], places=5)
        np.testing.assert_allclose(dec["velocity_r"], term_in["velocity_r"], atol=1e-5)
        self.assertAlmostEqual(dec["left_thrust"], 650.0, places=4)
        self.assertAlmostEqual(dec["right_thrust"], 420.0, places=4)

        traj = np.column_stack([np.linspace(10.0, 90.0, 51), np.linspace(20.0, 80.0, 51), np.full(51, 0.6435)])
        thrusts = np.tile([700.0, 700.0], (51, 1))
        res, total_len, total_time = resample_trajectory(traj, thrusts, start, target, dt=0.05)
        self.assertEqual(res.shape, (RESAMPLE_POINTS, TRAJ_CHANNELS))
        self.assertAlmostEqual(total_len, 100.0, places=5)
        self.assertAlmostEqual(total_time, 2.5, places=5)

    def test_seed_isolation(self):
        self.assertEqual(validate_collection_seeds([50000, 50001, 70000]), [50000, 50001, 70000])
        for bad in ([10000], [20050], [30010], [40015], [50000, 50000]):
            with self.assertRaises(ValueError):
                validate_collection_seeds(bad)

    def test_second_order_dp_matches_bruteforce_permutations(self):
        rng = np.random.default_rng(42)
        m = 5
        sentinel = m
        first_edges = [(int(rng.integers(0, 2)), float(rng.uniform(0.5, 5.0))) for _ in range(m)]
        trans_edges = {}
        for prev in range(m + 1):
            for curr in range(m):
                if prev == curr:
                    continue
                for nxt in range(m + 1):
                    if nxt == curr or nxt == prev:
                        continue
                    if prev == sentinel and nxt == sentinel and m > 1:
                        continue
                    trans_edges[(prev, curr, nxt)] = (
                        int(rng.integers(0, 2)),
                        float(rng.uniform(0.5, 5.0)),
                    )

        dp_first, dp_seq, dp_val, _ = solve_second_order_tour_dp(m, first_edges, trans_edges)

        # 穷举全部 5! = 120 条排列核验
        bf_best_val = None
        bf_best_first = None
        for perm in itertools.permutations(range(m)):
            v, s = first_edges[perm[0]]
            prev = sentinel
            curr = perm[0]
            for nxt in perm[1:]:
                ev, es = trans_edges[(prev, curr, nxt)]
                v += ev
                s += es
                prev, curr = curr, nxt
            ev, es = trans_edges[(prev, curr, sentinel)]
            v += ev
            s += es
            val = (v, s)
            if (
                bf_best_val is None
                or val[0] < bf_best_val[0]
                or (val[0] == bf_best_val[0] and (val[1] < bf_best_val[1] - 1e-12 or (abs(val[1] - bf_best_val[1]) <= 1e-12 and perm[0] < bf_best_first)))
            ):
                bf_best_val = val
                bf_best_first = perm[0]

        self.assertEqual(dp_val[0], bf_best_val[0])
        self.assertAlmostEqual(dp_val[1], bf_best_val[1], places=10)
        self.assertEqual(dp_first, bf_best_first)
        self.assertEqual(dp_seq[0], dp_first)
        self.assertEqual(dp_seq[-1], sentinel)
        self.assertEqual(sorted(dp_seq[:-1]), list(range(m)))

    def test_ensemble_save_load_and_selector_env_integration(self):
        torch.manual_seed(0)
        members = [CapabilityNet(hidden_dim=32) for _ in range(3)]
        ens = CapabilityEnsemble(
            members,
            vec_mean=np.zeros(VEC_DIM, dtype=np.float32),
            vec_std=np.ones(VEC_DIM, dtype=np.float32),
            cost_scales=np.array([100.0, 50.0, 50000.0, 2.0, 50.0], dtype=np.float32),
            safety_calibration={
                "kappa": 1.0,
                "collision_threshold": 0.30,
                "reach_threshold": 0.40,
                "min_clear_threshold": 0.0,
            },
            metadata={"source_checkpoint": {"sha256": "dummy"}},
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "cap.pt"
            ens.save(ckpt)
            loaded = CapabilityEnsemble.load(ckpt, device="cpu")
            v = np.zeros((4, VEC_DIM), dtype=np.float32)
            g = np.zeros((4, *GRID_SHAPE), dtype=np.float32)
            p1 = ens.predict(v, g)
            p2 = loaded.predict(v, g)
            np.testing.assert_allclose(p1["cost_mean"], p2["cost_mean"], atol=1e-6)
            self.assertTrue(np.all(p2["p_coll_upper"] >= p2["p_coll_mean"] - 1e-7))

            # 通过 runtime 与 make_selector 接入真实 USVEnv
            for strategy in ("capability_tour", "capability_greedy"):
                cfg = resolve_decision_config(
                    {
                        "strategy": strategy,
                        "model_path": str(ckpt),
                        "omega": [0.5, 0.0, 0.5],
                        "collision_threshold": 0.0,  # 强制触发最小风险兜底，检验不崩溃且返回合法点
                    }
                )
                selector = make_selector(cfg)
                self.assertIsInstance(selector, CapabilityTourSelector)
                env = USVEnv(
                    num_waypoints=3,
                    num_obstacles=5,
                    num_vortices=2,
                    closed_loop=True,
                    target_selection="nearest_on_reach",
                    target_selector=selector,
                    max_steps=30,
                )
                try:
                    _, info = env.reset(seed=1234)
                    self.assertIn(info["target_index"], (0, 1, 2))
                    for _ in range(5):
                        _, _, term, trunc, _ = env.step(np.array([0.5, 0.5], dtype=np.float32))
                        if term or trunc:
                            break
                    selector.finish(env.decision_context())
                    summary = selector.summary()
                    self.assertEqual(summary["strategy"], strategy)
                    self.assertGreaterEqual(summary["decision_count"], 1)
                    self.assertGreaterEqual(summary["fallback_count"], 1)
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
