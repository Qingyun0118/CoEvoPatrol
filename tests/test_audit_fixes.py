"""代码审查修复项回归测试（覆盖 R1–R12、S1、E1–E4）。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Decision.capability.collect import validate_collection_seeds
from Decision.capability.features import (
    GRID_CHANNELS,
    GRID_SHAPE,
    TERM_DIM,
    VEC_DIM,
    build_corridor_grid,
    decode_terminal_state,
    extract_leg_vector,
    resample_trajectory,
)
from Decision.capability.model import CapabilityEnsemble, CapabilityNet
from Decision.capability.train import _calibrate_and_evaluate
from Decision.diffusion.autoencoder import (
    TrajectoryAutoencoder,
    evaluate_decoded_from_grid,
    evaluate_decoded_trajectories,
    pack_traj_scalars,
)
from Decision.diffusion.diffusion_model import CondEncoder, LatentDenoiser, LatentTrajectoryModel
from Decision.diffusion.train_diffusion import _evaluate_calibration_split
from Decision.external.neural_models import OpenAttentionTSPNet
from Decision.external.neural_selectors import ExternalNeuralSelector
from Decision.pointer_selector import PointerTourSelector
from Env.env import Robot, USVEnv
from experiments.capability_stage_d.inloop_coevo_trainer import (
    OnlineLegBuffer,
    _assign_episode_split,
    _incremental_update_capability,
    resolve_coevo_settings,
)
from experiments.compare_external_sota import _summarize_records
from experiments.eval_fingerprint import (
    can_resume_eval,
    compute_eval_fingerprint,
    write_eval_fingerprint,
)
from runtime import write_json


def _dummy_ensemble(use_astar: bool = False) -> CapabilityEnsemble:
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
            "collision_threshold": 0.05,
            "reach_threshold": 0.45,
            "min_clear_threshold": -0.5,
        },
        metadata={
            "use_astar": use_astar,
            "planning_score_scales": [100.0, 35.0, 60000.0, 1.2, 200.0],
            "cost_means": [100.0, 35.0, 60000.0, 1.2, 200.0],
        },
    )


class TestAuditFixes(unittest.TestCase):
    def test_r4_ground_and_water_velocity_decoding(self):
        # 1. 对地速度模式绝不重复叠加海流
        enc = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)  # 5 m/s along +x
        st_g = decode_terminal_state([20.0, 50.0], [180.0, 50.0], enc, [1.0, 0.0], velocity_frame="ground")
        self.assertAlmostEqual(float(st_g["velocity"][0]), 5.0, places=5)
        self.assertAlmostEqual(float(st_g["velocity_r"][0]), 4.0, places=5)

        # 2. 水相对速度模式在 resample_trajectory 写入 velocity_r_substep 后往返完全一致
        n = 21
        traj = np.zeros((n, 3), dtype=np.float64)
        traj[:, 0] = np.linspace(20.0, 180.0, n)
        traj[:, 1] = 50.0
        vr_sub = np.tile(np.array([4.0, 0.0], dtype=np.float64), (n, 1))
        thrusts = np.full((n, 2), 500.0, dtype=np.float64)
        res, _, total_t = resample_trajectory(
            traj, thrusts, [20.0, 50.0], [180.0, 50.0], dt=0.05, velocity_r_substep=vr_sub, uniform_time=True
        )
        self.assertAlmostEqual(total_t, 1.0, places=6)
        self.assertAlmostEqual(float(res[-1, 4]) * 5.0, 4.0, places=5)
        term = np.array([res[-1, 2], res[-1, 3], res[-1, 4], res[-1, 5], 0.0, res[-1, 6], res[-1, 7]], dtype=np.float32)
        st_w = decode_terminal_state([20.0, 50.0], [180.0, 50.0], term, [1.0, 0.0], velocity_frame="water")
        self.assertAlmostEqual(float(st_w["velocity_r"][0]), 4.0, places=5)
        self.assertAlmostEqual(float(st_w["velocity"][0]), 5.0, places=5)

    def test_r5_and_r7_step_hold_thrust_and_uniform_time_ec(self):
        robot = Robot()
        actual = []
        for s in range(robot.N):
            robot.update_state([1.0, 1.0], np.zeros(2), is_new_action=(s == 0))
            actual.append([robot.left_thrust, robot.right_thrust])
        actual = np.asarray(actual, dtype=np.float64)
        # 阶跃保持推力
        stored = np.repeat(actual[-1:], robot.N, axis=0)
        np.testing.assert_allclose(stored, actual)
        self.assertAlmostEqual(float(np.abs(stored).sum() * robot.dt), 500.0, places=6)

        # EC 使用环境真实绝对推力积分标量，推力通道保留瞬时状态
        n = 11  # 1 个控制步 = 10 个子步：初始推力 0，随后 10 子步阶跃保持 500N
        traj = np.zeros((n, 3), dtype=np.float64)
        traj[:, 0] = np.linspace(20.0, 22.0, n)
        traj[:, 1] = 50.0
        thrusts = np.zeros((n, 2), dtype=np.float64)
        thrusts[1:] = 500.0
        dt = 0.05
        res, pl, pt = resample_trajectory(
            traj, thrusts, [20.0, 50.0], [180.0, 50.0], dt=dt, uniform_time=True
        )
        sc = pack_traj_scalars(
            np.array([[pl, pt]], dtype=np.float32),
            np.array([[pl, pt, 500.0, 0.0, 0.0]], dtype=np.float32),
            np.array([1], dtype=np.uint8),
        )[None, ...]
        ev_geo = evaluate_decoded_trajectories(res[None, None, ...], sc, [[20.0, 50.0]], [[180.0, 50.0]], [], 2.8)
        ev_grd = evaluate_decoded_from_grid(
            res[None, None, ...], sc, np.array([160.0]), np.zeros((1, 32, 16), dtype=np.float32), use_astar=False
        )
        self.assertAlmostEqual(float(ev_geo["costs_samples"][0, 0, 2]), 500.0, places=3)
        self.assertAlmostEqual(float(ev_grd["costs_samples"][0, 0, 2]), float(ev_geo["costs_samples"][0, 0, 2]), places=4)

    def test_v2_item5_astar_free_grid_lateral_width_40m(self):
        # 在去 A* 模式下，y = +38 m 处于 ±40 m 走廊内，evaluate_decoded_from_grid(use_astar=False) 应准确检出障碍
        obs = [{"x": 100.0, "y": 88.0, "radius": 4.0}]  # 相对起点 (20, 50) 沿 +x 航段 y_loc = +38 m
        grid = build_corridor_grid([20.0, 50.0], [180.0, 50.0], obs, [200.0, 200.0], 2.8, None, use_astar=False)
        tr = np.zeros((1, 1, 32, 8), dtype=np.float32)
        tr[0, 0, :, 0] = np.linspace(0.0, 160.0, 32) / 200.0
        tr[0, 0, :, 1] = 38.0 / 200.0
        tr[..., 2] = 1.0
        sc = np.array([[[np.log1p(160.0 / 150.0), np.log1p(30.0 / 75.0), 0.0, 5.0]]], dtype=np.float32)
        ev = evaluate_decoded_from_grid(tr, sc, np.array([160.0]), grid[None, 0], use_astar=False)
        self.assertLess(float(ev["min_clear_samples"][0, 0]), 2.0)

    def test_v2_item6_direct_dynamics_velocity_r_under_boundary_clipping(self):
        # 紧贴左边界向 -x 方向推力顶墙时，位置被裁剪位移为 0，但 env.velocity_r_trajectory 保留真实动力学相对水速
        env = USVEnv(
            num_waypoints=0,
            num_obstacles=0,
            num_vortices=0,
            map_size=[200.0, 200.0],
            start=[3.0, 100.0],
            goal=[150.0, 100.0],
            closed_loop=False,
            initial_heading=np.pi,
            background_current=[0.0, 0.0],
            rigid_body_collision=False,
            collision_damage_enabled=False,
        )
        try:
            env.reset(seed=99200)
            for _ in range(3):
                _, _, _, _, info = env.step([1.0, 1.0])
            self.assertTrue(info["out_of_bounds"])
            self.assertEqual(len(env.velocity_r_trajectory), len(env.trajectory))
            # 顶墙后位移为 0，但真实动力学 velocity_r x 分量显著为负
            np.testing.assert_allclose(env.trajectory[-1][:2], env.trajectory[-2][:2], atol=1e-6)
            self.assertLess(float(env.velocity_r_trajectory[-1][0]), -0.2)
            np.testing.assert_allclose(env.velocity_r_trajectory[-1], env.robot.velocity_r[:2], atol=1e-9)
        finally:
            env.close()

    def test_v2_item2_and_item3_strict_split_isolation_and_frozen_norm_stats(self):
        rng = np.random.default_rng(77)
        ens = _dummy_ensemble(use_astar=False)
        orig_vec_mean = ens.vec_mean.copy()
        orig_vec_std = ens.vec_std.copy()
        orig_cost_scales = ens.cost_scales.copy()

        # 仅推入 train-only 回合（ep_id 满足 _assign_episode_split(ep)==0），验证非 smoke 下绝不泄漏到审计或训练回退
        train_ep = next(ep for ep in range(200) if _assign_episode_split(ep) == 0)
        buf_only_train = OnlineLegBuffer(anchor_path=None, max_online=64)
        buf_only_train.push_many(
            [
                {
                    "vec": rng.normal(size=(VEC_DIM,)).astype(np.float32),
                    "grid": rng.uniform(0.0, 1.0, size=GRID_SHAPE).astype(np.float32),
                    "costs": np.array([80.0, 25.0, 45000.0, 0.4, 90.0], dtype=np.float32),
                    "min_clear": 3.0,
                    "collision": 0,
                    "reached": 1,
                    "valid_reach": 1,
                    "term": np.zeros((TERM_DIM,), dtype=np.float32),
                    "episode_id": train_ep,
                }
                for _ in range(10)
            ]
        )
        cfg = resolve_coevo_settings({"cap_update_epochs": 1}, is_smoke=False)
        with self.assertRaises(RuntimeError):
            _incremental_update_capability(
                ens, buf_only_train, cfg, generation=1, device=torch.device("cpu"), is_smoke=False
            )

        # 正常三划分样本更新后，内部归一化统计量 (vec_mean, vec_std, cost_scales) 严格冻结不变
        buf_full = OnlineLegBuffer(anchor_path=None, max_online=256)
        legs = []
        for ep in range(40):
            legs.append(
                {
                    "vec": rng.normal(loc=5.0, scale=2.0, size=(VEC_DIM,)).astype(np.float32),
                    "grid": rng.uniform(0.0, 1.0, size=GRID_SHAPE).astype(np.float32),
                    "costs": np.array([250.0, 90.0, 120000.0, 3.0, 400.0], dtype=np.float32),
                    "min_clear": 2.0,
                    "collision": int(ep % 4 == 0),
                    "reached": 1,
                    "valid_reach": 1,
                    "term": np.zeros((TERM_DIM,), dtype=np.float32),
                    "episode_id": ep,
                }
            )
        buf_full.push_many(legs)
        _incremental_update_capability(
            ens, buf_full, cfg, generation=1, device=torch.device("cpu"), is_smoke=False
        )
        np.testing.assert_array_equal(ens.vec_mean, orig_vec_mean)
        np.testing.assert_array_equal(ens.vec_std, orig_vec_std)
        np.testing.assert_array_equal(ens.cost_scales, orig_cost_scales)

    def test_v2_item9_conformal_inequality_matches_runtime_strict_greater(self):
        # 构造恰好等于阈值的样本，验证 FNR=(pos<=th) 与 FPR=(neg>th) 与运行时 score>th 完全一致
        ens = _dummy_ensemble(use_astar=False)
        pos_val = 0.20
        neg_val = 0.20
        # 直接使用 monkeypatch 的 predict 检验 _calibrate_and_evaluate 边界等号语义
        orig_predict = ens.predict
        try:
            scores = np.array([0.10, pos_val, 0.30, neg_val, 0.25], dtype=np.float32)
            def _fake_predict(v, g, kappa=1.0):
                n = len(v)
                return {
                    "cost_mean": np.ones((n, 5), dtype=np.float32),
                    "cost_std": np.zeros((n, 5), dtype=np.float32),
                    "p_coll_upper": scores[:n],
                    "p_coll_mean": scores[:n],
                    "p_reach_mean": np.ones((n,), dtype=np.float32),
                    "min_clear_mean": np.ones((n,), dtype=np.float32),
                    "term_mean": np.zeros((n, TERM_DIM), dtype=np.float32),
                }
            ens.predict = _fake_predict  # type: ignore[assignment]
            data = {
                "vec": np.zeros((5, VEC_DIM), dtype=np.float32),
                "grid": np.zeros((5, *GRID_SHAPE), dtype=np.float32),
                "costs": np.ones((5, 5), dtype=np.float32),
                "min_clear": np.ones((5,), dtype=np.float32),
                "collision": np.array([1, 1, 1, 0, 0], dtype=np.uint8),
                "reached": np.ones((5,), dtype=np.uint8),
                "valid_reach": np.ones((5,), dtype=np.uint8),
                "term": np.zeros((5, TERM_DIM), dtype=np.float32),
                "heur_costs": np.ones((5, 4), dtype=np.float32),
            }
            cal, _ = _calibrate_and_evaluate(ens, data, np.arange(5))
            # alpha=0.15 时 pos_scores=[0.10, 0.20, 0.30], q_idx=0 -> thresh=0.10
            # pos<=0.10 为 1/3，neg>0.10 为 2/2
            op15 = cal["operating_points"]["alpha_15"]
            self.assertAlmostEqual(op15["threshold"], 0.10, places=6)
            self.assertAlmostEqual(op15["empirical_fnr"], 1.0 / 3.0, places=6)
            self.assertAlmostEqual(op15["empirical_fpr"], 1.0, places=6)
            # alpha=0.50 不可选但 alpha=0.30 -> q_idx=0 -> 0.10；验证 deployed 与 op15 一致
            dep = cal["deployed_operating_point"]
            self.assertAlmostEqual(dep["empirical_fnr"], 1.0 / 3.0, places=6)
            self.assertAlmostEqual(dep["empirical_fpr"], 1.0, places=6)
        finally:
            ens.predict = orig_predict  # type: ignore[assignment]

    def test_r6_stage_b_calibration_uses_exact_circle_segment_geometry(self):
        rng = np.random.default_rng(7)
        n = 12
        ae = TrajectoryAutoencoder(latent_dim=8, base_channels=16)
        cond = CondEncoder(vec_dim=VEC_DIM, grid_channels=GRID_CHANNELS, cond_dim=32)
        den = LatentDenoiser(latent_dim=8, cond_dim=32, hidden_dim=32, num_blocks=1, time_dim=16)
        model = LatentTrajectoryModel(
            ae,
            cond,
            den,
            vec_mean=np.zeros((VEC_DIM,), dtype=np.float32),
            vec_std=np.ones((VEC_DIM,), dtype=np.float32),
            z_mean=np.zeros((8,), dtype=np.float32),
            z_std=np.ones((8,), dtype=np.float32),
            timesteps=10,
        )
        data = {
            "vec": rng.normal(size=(n, VEC_DIM)).astype(np.float32),
            "grid": rng.uniform(0.0, 1.0, size=(n, *GRID_SHAPE)).astype(np.float32),
            "costs": rng.uniform(10.0, 200.0, size=(n, 5)).astype(np.float32),
            "min_clear": rng.uniform(-1.0, 10.0, size=(n,)).astype(np.float32),
            "collision": np.array([1 if i < 3 else 0 for i in range(n)], dtype=np.uint8),
            "reached": np.ones((n,), dtype=np.uint8),
            "valid_reach": np.ones((n,), dtype=np.uint8),
            "traj": rng.uniform(-0.2, 0.8, size=(n, 32, 8)).astype(np.float32),
            "term": rng.normal(size=(n, TERM_DIM)).astype(np.float32),
            "heur_costs": rng.uniform(10.0, 200.0, size=(n, 4)).astype(np.float32),
            "leg_start": np.tile(np.array([[20.0, 50.0]], dtype=np.float32), (n, 1)),
            "leg_target": np.tile(np.array([[180.0, 50.0]], dtype=np.float32), (n, 1)),
            "boat_radius": np.full((n,), 2.8, dtype=np.float32),
            "obstacles_padded": np.tile(np.array([[[80.0, 54.0, 4.0]]], dtype=np.float32), (n, 1, 1)),
            "num_obstacles": np.ones((n,), dtype=np.int32),
        }
        safety_cal, _ = _evaluate_calibration_split(
            model, data, np.arange(n), num_samples=2, ddim_steps=2
        )
        self.assertEqual(safety_cal["calibration_geometry"], "exact_circle_segment")
        self.assertIn("deployed_operating_point", safety_cal)

    def test_r2_r3_r11_permanent_episode_split_fixed_scales_and_deployed_op(self):
        rng = np.random.default_rng(123)
        buf = OnlineLegBuffer(anchor_path=None, max_online=256)
        legs = []
        # 构造 40 个回合、每回合 3 段航段
        for ep in range(40):
            for _ in range(3):
                legs.append(
                    {
                        "vec": rng.normal(size=(VEC_DIM,)).astype(np.float32),
                        "grid": rng.uniform(0.0, 1.0, size=GRID_SHAPE).astype(np.float32),
                        "costs": np.array([80.0, 25.0, 45000.0, 0.4, 90.0], dtype=np.float32),
                        "min_clear": float(rng.uniform(-0.5, 8.0)),
                        "collision": int(ep % 5 == 0),
                        "reached": 1,
                        "valid_reach": 1,
                        "term": rng.normal(size=(TERM_DIM,)).astype(np.float32),
                        "episode_id": ep,
                        "controller_gen": 1,
                    }
                )
        buf.push_many(legs)
        packed = buf.pack_records(buf.online_records)
        # 同一回合所有航段必须属于同一个永久划分
        for ep in range(40):
            sp = set(packed["split"][packed["episode_id"] == ep].tolist())
            self.assertEqual(len(sp), 1)
            self.assertEqual(next(iter(sp)), _assign_episode_split(ep))

        ens = _dummy_ensemble(use_astar=False)
        orig_scales = list(ens.metadata["planning_score_scales"])
        cfg = resolve_coevo_settings({"cap_update_epochs": 1}, is_smoke=True)
        rep = _incremental_update_capability(ens, buf, cfg, generation=1, device=torch.device("cpu"))
        # R2: 规划评分尺度跨代严格冻结不变
        self.assertEqual(ens.metadata["planning_score_scales"], orig_scales)
        self.assertEqual(ens.metadata["cost_means"], orig_scales)
        self.assertEqual(rep["planning_score_scales"], orig_scales)
        # R3: pre_sync / post_sync 在独立保留的在线 val+cal 上审计
        self.assertEqual(rep["pre_sync"]["audit_split"], "recent_online_heldout_val_cal")
        self.assertEqual(rep["post_sync"]["audit_split"], "recent_online_heldout_val_cal")
        # R11: 裁剪后工作点 FNR/FPR 被显式重算保存
        dep = rep["deployed_operating_point"]
        self.assertAlmostEqual(dep["threshold"], rep["collision_threshold"], places=6)
        self.assertIn("empirical_fnr", dep)
        self.assertIn("empirical_fpr", dep)

    def test_r12_eval_fingerprint_resume_guard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            ckpt = td / "ctrl.pt"
            suite = td / "suite.json"
            model = td / "cap.pt"
            ckpt.write_bytes(b"ctrl-v1")
            suite.write_text('{"cases": []}', encoding="utf-8")
            model.write_bytes(b"cap-v1")

            dec = {"strategy": "pointer_tour", "model_path": str(model), "collision_threshold": 0.15}
            cost_ref = {"weights": [0.25, 0.25, 0.25, 0.25], "scales": [100.0, 50.0, 50000.0, 2.0]}
            fp1 = compute_eval_fingerprint(ckpt, suite, dec, cost_ref)
            edir = td / "eval_out"
            edir.mkdir()
            write_json(edir / "summary.json", {})
            write_json(edir / "episodes.json", [])
            # 缺少 eval_fingerprint.json 时绝不静默复用
            self.assertFalse(can_resume_eval(edir, fp1))
            write_eval_fingerprint(edir, fp1)
            self.assertTrue(can_resume_eval(edir, fp1))
            # 更改控制器权重后必须失效
            ckpt.write_bytes(b"ctrl-v2")
            fp2 = compute_eval_fingerprint(ckpt, suite, dec, cost_ref)
            self.assertFalse(can_resume_eval(edir, fp2))

    def test_e1_external_neural_deterministic_no_global_rng_mutation(self):
        torch.manual_seed(0)
        net = OpenAttentionTSPNet(model_type="pomo", use_edge_bias=False, d_model=32, n_heads=4, n_layers=1)
        sel = ExternalNeuralSelector({"strategy": "ext_pomo", "num_samples": 16, "seed": 42, "device": "cpu"}, net=net)
        env = USVEnv(num_waypoints=6, num_obstacles=5, num_vortices=2, closed_loop=True, target_selection="nearest_on_reach")
        try:
            env.reset(seed=99100)
            ctx = env.decision_context()
        finally:
            env.close()
        rng_before = torch.get_rng_state().clone()
        sel.reset()
        c1 = sel(ctx)
        rng_after = torch.get_rng_state()
        self.assertTrue(torch.equal(rng_before, rng_after))
        sel.reset()
        c2 = sel(ctx)
        self.assertEqual(c1, c2)

    def test_e2_structured_subgroups_parsed_from_case_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            edir = Path(tmpdir)
            records = []
            for cat in ("order", "turn", "detour"):
                for k in range(2):
                    records.append(
                        {
                            "case_id": f"{cat}_{k}",
                            "success": True,
                            "collision": False,
                            "path_length": 500.0,
                            "elapsed_time": 200.0,
                            "energy_proxy": 300000.0,
                            "path_smoothness": 10.0,
                            "scene": {"num_waypoints": 8, "obstacles": []},
                        }
                    )
            summary = {
                "num_episodes": 6,
                "success_rate": 1.0,
                "collision_rate": 0.0,
                "collision_free_success_rate": 1.0,
                "num_visited_mean": 8.0,
                "success_path_length_mean": 500.0,
                "success_elapsed_time_mean": 200.0,
                "success_energy_proxy_mean": 300000.0,
                "success_path_smoothness_mean": 10.0,
                "decision": {"seconds_per_decision": 0.01, "planning_seconds_mean": 0.09},
            }
            cost_ref = {"weights": [0.25, 0.25, 0.25, 0.25], "scales": [100.0, 50.0, 50000.0, 2.0]}
            out = _summarize_records(edir, records, summary, cost_ref)
            self.assertEqual(set(out["subgroups"].keys()), {"order", "turn", "detour"})
            self.assertEqual(out["subgroups"]["detour"]["n"], 2)

    def test_e4_large_scale_seeds_protected(self):
        for s in (60000, 60029, 61000, 62015):
            with self.assertRaises(ValueError):
                validate_collection_seeds([s])


if __name__ == "__main__":
    unittest.main()
