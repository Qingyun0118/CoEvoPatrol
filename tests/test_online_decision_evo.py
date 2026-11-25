"""决策层部署期在线协同演化单元测试（时空衰减、能力残差校准、控制→决策耦合与中途重规划）。"""

from __future__ import annotations

import unittest

import numpy as np

from Decision.capability.features import attach_flow_memory_channels, build_static_corridor_grid_v2
from OnlineEvo.decision_evolver import (
    OnlineCalibratedEnsemble,
    OnlineDecisionEvolver,
    apply_temporal_flow_decay,
)


class _DummyEnsemble:
    feature_version = 2
    vec_dim = 33
    grid_channels = 6
    grid_shape = (6, 64, 32)
    cost_scales = np.array([100.0, 35.0, 60000.0, 1.5, 1.0], dtype=np.float32)
    safety_calibration = {"kappa": 1.0, "collision_threshold": 0.15, "reach_threshold": 0.45, "min_clear_threshold": 0.0}
    metadata = {"use_astar": False}

    def predict(self, vec_batch, grid_batch, *, kappa=None, batch_size=1024):
        n = len(vec_batch)
        c_mean = np.tile(np.array([[80.0, 28.0, 48000.0, 0.9, 0.3]], dtype=np.float32), (n, 1))
        c_std = c_mean * 0.05
        p_coll = np.full((n,), 0.08, dtype=np.float32)
        p_std = np.full((n,), 0.02, dtype=np.float32)
        return {
            "cost_mean": c_mean,
            "cost_std": c_std,
            "cost_norm_mean": c_mean / self.cost_scales[None, :],
            "cost_norm_std": c_std / self.cost_scales[None, :],
            "p_coll_mean": p_coll,
            "p_coll_std": p_std,
            "p_coll_upper": p_coll + p_std,
            "p_reach_mean": np.full((n,), 0.95, dtype=np.float32),
            "p_reach_std": np.full((n,), 0.02, dtype=np.float32),
            "p_reach_lower": np.full((n,), 0.93, dtype=np.float32),
            "min_clear_mean": np.full((n,), 5.0, dtype=np.float32),
            "min_clear_std": np.full((n,), 0.5, dtype=np.float32),
            "min_clear_lower": np.full((n,), 4.5, dtype=np.float32),
            "term_mean": np.zeros((n, 7), dtype=np.float32),
        }


class _DummySelector:
    def __init__(self, ensemble, scores_by_target: dict[int, float]):
        self.ensemble = ensemble
        self.strategy = "dummy_tour"
        self.scores_by_target = dict(scores_by_target)
        self.trace = []

    def reset(self):
        self.trace = []

    def __call__(self, context: dict) -> int:
        rem = [int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0)]
        if not rem:
            return -1
        # 模拟 Pass 1 与 Pass 2 两次 predict，验证 Pass 2 不会覆盖 Pass 1 缓存
        vecs1 = np.zeros((len(rem), 33), dtype=np.float32)
        vecs1[:, 8] = -0.25  # 逆流
        vecs1[:, 13] = 0.4   # 障碍拥挤
        self.ensemble.predict(vecs1, np.zeros((len(rem), 6, 64, 32), dtype=np.float32))
        self.ensemble.predict(np.zeros((max(1, len(rem) * 2), 33), dtype=np.float32),
                              np.zeros((max(1, len(rem) * 2), 6, 64, 32), dtype=np.float32))
        best = min(rem, key=lambda idx: self.scores_by_target.get(idx, 10.0))
        cands = [
            {"index": idx, "feasible": True, "tour_score": self.scores_by_target.get(idx, 10.0),
             "score": self.scores_by_target.get(idx, 10.0)}
            for idx in rem
        ]
        self.trace.append({"chosen_index": best, "candidate_costs": cands})
        return best

    def summary(self):
        return {"decision_count": len(self.trace), "planning_seconds": 0.0}


class TestOnlineDecisionEvo(unittest.TestCase):
    def test_temporal_flow_decay_prioritizes_recent_measurement(self):
        """时空衰减流场记忆应压低陈旧观测权重，让近期同位置实测流速主导走廊特征。"""
        ctx = {
            "elapsed_time": 200.0,
            "flow_history": np.array(
                [
                    [50.0, 50.0, 1.5, 0.0],   # 200s 前陈旧正向强流
                    [50.0, 50.0, -1.5, 0.0],  # 当前时刻反转为负向强流
                ],
                dtype=np.float32,
            ),
            "flow_history_times": np.array([0.0, 200.0], dtype=np.float32),
        }
        dec = apply_temporal_flow_decay(ctx, tau=40.0, min_weight=0.0)
        fh5 = dec["flow_history"]
        self.assertEqual(fh5.shape, (2, 5))
        self.assertLess(float(fh5[0, 4]), 0.02)
        self.assertAlmostEqual(float(fh5[-1, 4]), 1.0, places=6)

        # 当 min_weight=0.01 时，过旧记录应被直接过滤剪枝
        dec_pruned = apply_temporal_flow_decay(ctx, tau=40.0, min_weight=0.01)
        self.assertEqual(dec_pruned["flow_history"].shape, (1, 5))

        static_grid = build_static_corridor_grid_v2([20.0, 50.0], [80.0, 50.0], [], [200.0, 200.0], 2.8)
        g_decayed = attach_flow_memory_channels(static_grid, [20.0, 50.0], [80.0, 50.0], [-1.5, 0.0],
                                                flow_history=fh5, is_ego_start=False)
        # 走廊中心（50, 50）处的沿程流通道应接近负向流而非被陈旧正向流抵消为零
        self.assertLess(float(np.mean(g_decayed[3, 28:36, 14:18])), -0.25)

    def test_control_to_decision_coupling_raises_risk_under_high_drift(self):
        """底层控制遥测高漂移/推进效能衰减时，先觉耦合应显著抬升逆流拥挤航段的预测风险与代价。"""
        tel = {"d_m": 0.0, "eff_deficit": 0.0, "phi_norm": 0.0, "flow_innov": 0.0, "obs_risk": 0.0}
        cal = OnlineCalibratedEnsemble(_DummyEnsemble(), telemetry_fn=lambda: tel)
        vec = np.zeros((1, 33), dtype=np.float32)
        vec[0, 8] = -0.35  # 强逆流 (-1.75 m/s)
        vec[0, 13] = 0.8   # 高拥挤
        grid = np.zeros((1, 6, 64, 32), dtype=np.float32)

        p_nom = cal.predict(vec, grid)
        tel.update({"d_m": 0.85, "eff_deficit": 0.25, "flow_innov": 0.70})
        p_drift = cal.predict(vec, grid)

        self.assertGreater(float(p_drift["p_coll_upper"][0]), float(p_nom["p_coll_upper"][0]) + 0.10)
        self.assertGreater(float(p_drift["cost_mean"][0, 1]), float(p_nom["cost_mean"][0, 1]) * 1.10)

    def test_leg_calibration_trust_region_and_anchor_retention(self):
        """航段级残差更新应受信任域约束，并在持续低漂移时巩固旧域锚点。"""
        r_psi = 0.12
        cal = OnlineCalibratedEnsemble(_DummyEnsemble(), config={"r_psi": r_psi, "psi_norm_cap": 0.8})
        z = np.array([1.0, 0.8, 0.4, 0.5, 0.6, 0.2], dtype=np.float64)
        base_c = np.array([80.0, 28.0, 48000.0, 0.9, 0.3], dtype=np.float64)
        before_c, before_r = cal.psi_cost.copy(), cal.psi_risk.copy()
        cal.update_from_completed_leg(z, base_c, 0.08, np.array([160.0, 60.0, 95000.0, 3.0]), True,
                                      telemetry={"d_m": 0.75})
        step_norm = float(np.sqrt(np.sum((cal.psi_cost - before_c) ** 2) + np.sum((cal.psi_risk - before_r) ** 2)))
        self.assertLessEqual(step_norm, r_psi + 1e-9)
        self.assertGreater(step_norm, 1e-4)

    def test_midleg_replan_cooldown_persistence_and_hysteresis(self):
        """验证中途重规划的冷却、连续超阈确认以及得分滞回防抖机制。"""
        tel = {"d_m": 0.60, "flow_innov": 0.70, "eff_deficit": 0.0, "phi_norm": 0.0, "obs_risk": 0.0}
        base_sel = _DummySelector(_DummyEnsemble(), scores_by_target={0: 10.0, 1: 9.5})
        evo = OnlineDecisionEvolver(
            base_sel,
            config={
                "midleg_replan": True,
                "midleg_cooldown_steps": 5,
                "midleg_persist_steps": 3,
                "midleg_hysteresis_margin": 0.15,
            },
            telemetry_fn=lambda: tel,
        )
        ctx = {
            "position": np.array([10.0, 10.0]),
            "waypoints": np.array([[80.0, 10.0], [10.0, 80.0]]),
            "visited": np.array([0, 0], dtype=np.int8),
            "target_index": 0,
            "step_count": 0,
            "elapsed_time": 0.0,
            "collision_steps": 0,
            "metrics": {"path_length": 0.0, "elapsed_time": 0.0, "energy_proxy": 0.0, "path_smoothness": 0.0},
        }
        # 初始选择
        evo(ctx)
        # 冷却期内不触发
        ctx["step_count"] = 3
        self.assertFalse(evo.should_replan(ctx))
        # 冷却期后需连续 3 步超阈才触发
        ctx["step_count"] = 10
        self.assertFalse(evo.should_replan(ctx))
        ctx["step_count"] = 11
        self.assertFalse(evo.should_replan(ctx))
        ctx["step_count"] = 12
        self.assertTrue(evo.should_replan(ctx))

        # 得分仅差 5%（10.0 vs 9.5）< 15% 滞回门槛 -> 应维持原目标 0 防抖
        chosen_hyst = evo(ctx)
        self.assertEqual(chosen_hyst, 0)

        # 若新目标明显更优（10.0 vs 7.0 -> 30% > 15%），则允许真正切换
        base_sel.scores_by_target[1] = 7.0
        for st in (20, 21, 22):
            ctx["step_count"] = st
            trig = evo.should_replan(ctx)
        self.assertTrue(trig)
        self.assertEqual(evo(ctx), 1)
        self.assertEqual(evo.summary()["midleg_switches"], 1)


if __name__ == "__main__":
    unittest.main()
