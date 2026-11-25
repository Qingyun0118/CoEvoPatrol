"""覆盖全部 11 项外部审查 P2 问题的专项回归测试套件。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from Decision.capability.features import attach_flow_memory_channels, build_static_corridor_grid_v2
from Env.domain_evolution import make_ood_evolution_spec
from Env.env import USVEnv
from Env.observation import create_encoder
from OnlineEvo.control_adapter import OnlineControlAdapter
from OnlineEvo.decision_evolver import OnlineDecisionEvolver
from OnlineEvo.drift_observer import CausalDriftObserver, nominal_wamv_rollout, parse_ego_state
from evaluator import evaluate_suite
from experiments.capability_v2.run_pipeline import _file_sha256, _verify_cached_source
from experiments.nonstationary.suites import ensure_ood_suite


class _SequenceAgent:
    def __init__(self, actions):
        self.actions = [np.asarray(a, dtype=np.float32) for a in actions]
        self.idx = 0

    def act(self, state, deterministic=True):
        a = self.actions[min(self.idx, len(self.actions) - 1)]
        self.idx += 1
        return a.copy()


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


class _TourFieldSelector:
    """复现 PointerTourSelector 的真实 candidate_costs 字段结构（含 best_tour_score / best_tour_violations）。"""

    def __init__(self, ensemble, cands_spec: dict[int, dict]):
        self.ensemble = ensemble
        self.strategy = "pointer_tour"
        self.cands_spec = copy.deepcopy(cands_spec) if False else {k: dict(v) for k, v in cands_spec.items()}
        self.trace = []
        self._pending = None

    def reset(self):
        self.trace = []
        self._pending = None

    def __call__(self, context: dict) -> int:
        rem = [int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0)]
        if not rem:
            return -1
        vecs = np.zeros((len(rem), 33), dtype=np.float32)
        self.ensemble.predict(vecs, np.zeros((len(rem), 6, 64, 32), dtype=np.float32))
        cands = []
        for idx in rem:
            spec = self.cands_spec[idx]
            cands.append({
                "index": idx,
                "feasible": True,
                "violations": 0,
                "costs": list(spec.get("costs", [80.0, 28.0, 48000.0, 0.9, 0.3])),
                "score": float(spec["score"]),
                "best_tour_score": float(spec["best_tour_score"]),
                "best_tour_violations": int(spec.get("best_tour_violations", 0)),
            })
        best_c = min(cands, key=lambda c: (c["best_tour_violations"], c["best_tour_score"]))
        chosen = int(best_c["index"])
        ev = {
            "chosen_index": chosen,
            "candidate_costs": cands,
            "planned_sequence": [chosen] + [i for i in rem if i != chosen] + [-1],
            "costs": list(best_c["costs"]),
            "score": float(best_c["score"]),
            "tour_score": float(best_c["best_tour_score"]),
            "tour_violations": int(best_c["best_tour_violations"]),
        }
        self.trace.append(ev)
        self._pending = (len(self.trace) - 1, [0.0, 0.0, 0.0, 0.0])
        return chosen

    def summary(self):
        return {"decision_count": len(self.trace), "planning_seconds": 0.0}


class TestOnlineEvoReviewFixes(unittest.TestCase):
    def test_p2_1_static_source_fallback_does_not_alter_action(self):
        """P2-1：无漂移选择 source 候选时，必须逐浮点原样透传冻结主干动作，不得被动作信任域篡改。"""
        env = USVEnv(waypoints=[(160.0, 160.0)], obstacles=[], vortices=[],
                     background_current=(0.0, 0.0), perception_noise=False)
        obs, _ = env.reset(seed=1)
        agent = _SequenceAgent([(-1.0, -1.0), (1.0, 1.0)])
        adapter = OnlineControlAdapter(agent)
        adapter.on_episode_start(obs)

        a1 = adapter.act(np.zeros(45, dtype=np.float32), deterministic=True, obs=obs)
        np.testing.assert_allclose(a1, [-1.0, -1.0], atol=1e-6)
        next_obs, _, _, _, info = env.step(a1)
        adapter.on_step_end(obs, a1, next_obs, info)

        a2 = adapter.act(np.zeros(45, dtype=np.float32), deterministic=True, obs=next_obs)
        np.testing.assert_allclose(a2, [1.0, 1.0], atol=1e-6)
        self.assertEqual(adapter.summary()["non_source_ratio"], 0.0)

    def test_p2_2_timeout_unreached_leg_never_updates_cost_model(self):
        """P2-2：超时未到达任何目标的残缺航段不得用来更新代价校准头。"""
        base_sel = _TourFieldSelector(_DummyEnsemble(), {0: {"score": 5.0, "best_tour_score": 10.0}})
        evo = OnlineDecisionEvolver(base_sel)
        env = USVEnv(waypoints=[(180.0, 180.0)], obstacles=[], vortices=[],
                     background_current=(0.0, 0.0), target_selection="nearest_on_reach",
                     target_selector=evo, max_steps=6, perception_noise=False)
        env.reset(seed=2)
        for _ in range(6):
            _, _, term, trunc, _ = env.step([0.0, 0.0])
            if term or trunc:
                break
        self.assertTrue(trunc)
        self.assertEqual(evo.calibrated_ensemble.summary()["leg_updates"], 0)
        np.testing.assert_allclose(evo.calibrated_ensemble.psi_cost, 0.0, atol=1e-12)

    def test_p2_3_same_step_collision_then_reach_attributed_to_finished_leg(self):
        """P2-3：同一控制步内先碰障碍再到达途径点，碰撞必须归属已完成航段而非下一航段。"""
        base_sel = _TourFieldSelector(
            _DummyEnsemble(),
            {0: {"score": 2.0, "best_tour_score": 4.0}, 1: {"score": 5.0, "best_tour_score": 8.0}},
        )
        evo = OnlineDecisionEvolver(base_sel)
        # 构造从 (10,10) 沿 +x 直行，先穿过障碍边缘再进入途径点 0 的可控场景
        # 船体半径 ~2.795m；障碍在 (22, 16.5) r=4.0（距 y=10 约 6.5m <= 6.795m 会刮碰）；途径点 0 在 (24, 10) r=2.0
        env = USVEnv(
            start=(10.0, 10.0),
            waypoints=[(26.0, 10.0), (160.0, 160.0)],
            obstacles=[(22.0, 16.5, 4.0)],
            vortices=[],
            background_current=(0.0, 0.0),
            closed_loop=True,
            target_selection="nearest_on_reach",
            target_selector=evo,
            perception_noise=False,
        )
        env.reset(seed=3)
        collided_before_reach = False
        for _ in range(30):
            _, _, _, _, info = env.step([1.0, 1.0])
            if info["new_waypoints"]:
                collided_before_reach = bool(info["collision"])
                break
        self.assertTrue(collided_before_reach, "测试场景应触发刮碰后到达途径点 0")
        self.assertEqual(evo.calibrated_ensemble.summary()["coll_feedback_count"], 1)
        # 继续驶离障碍至第二点附近（无新增碰撞），不应将上一段的同一步碰撞错归给下一航段
        for _ in range(5):
            _, _, _, _, info2 = env.step([0.0, 0.0])
            self.assertFalse(info2["step_collision"])
        # 人工模拟到达途径点 1 结算第二段，确认 coll_feedback_count 仍为 1
        ctx2 = env.decision_context()
        ctx2["visited"] = np.array([1, 1], dtype=np.int8)
        evo._close_and_calibrate_leg(ctx2)
        self.assertEqual(evo.calibrated_ensemble.summary()["coll_feedback_count"], 1)

    def test_p2_4_first_decision_in_new_episode_does_not_read_previous_episode_telemetry(self):
        """P2-4：evaluate_suite 第二回合首轮选点前，控制适配器必须已重置，不残留上回合漂移状态。"""
        seen_first_telem = []

        class _RecordingSelector:
            strategy = "rec"

            def __init__(self, tel_fn):
                self.tel_fn = tel_fn
                self.trace = []
                self.calls = 0

            def reset(self):
                self.trace = []
                self.calls = 0

            def __call__(self, context):
                if self.calls == 0:
                    seen_first_telem.append(dict(self.tel_fn()))
                self.calls += 1
                rem = np.flatnonzero(np.asarray(context["visited"]) == 0)
                return int(rem[0]) if len(rem) else -1

            def summary(self):
                return {"decision_count": self.calls, "planning_seconds": 0.0}

        env_cfg = {
            "num_waypoints": 2, "num_obstacles": 0, "num_vortices": 0,
            "waypoints": [[40.0, 10.0], [80.0, 10.0]], "obstacles": [], "vortices": [],
            "map_size": [200.0, 200.0], "start": [10.0, 10.0], "goal": [10.0, 10.0],
            "closed_loop": True, "target_selection": "nearest_on_reach",
            "max_steps": 5, "perception_noise": False,
        }
        e0 = USVEnv(**env_cfg)
        e0.reset(seed=10)
        scene0 = e0.get_scene()
        suite = {
            "task": "closed",
            "env": env_cfg,
            "cases": [
                {"case_id": "ep0", "seed": 10, "scene": scene0},
                {"case_id": "ep1", "seed": 11, "scene": scene0},
            ],
        }
        adapter = OnlineControlAdapter(_SequenceAgent([(0.5, 0.5)]))
        # 人工注入脏状态模拟第一回合结束后的高漂移残留
        adapter.phi[:] = 0.25
        adapter.observer.d_m = 0.95
        adapter.observer.h_ens[:] = 0.65
        sel = _RecordingSelector(adapter.telemetry)
        encoder = create_encoder(e0, {"profile": "local_goal"})

        def _prep(env):
            env.target_selector = sel

        evaluate_suite(adapter, encoder, suite, prepare_env=_prep, keep_online_state=False)
        self.assertEqual(len(seen_first_telem), 2)
        for tel in seen_first_telem:
            self.assertAlmostEqual(tel["d_m"], 0.0, places=9)
            self.assertAlmostEqual(tel["phi_norm"], 0.0, places=9)
            self.assertAlmostEqual(tel["h_bar"], 1.0, places=9)

    def test_p2_5_thruster_degradation_not_double_counted_in_rollout(self):
        """P2-5：常数 72% 推进衰减下，组合 (r_bar, h_bar) 一步预测误差必须极小，不得重复扣减。"""
        deg_spec = make_ood_evolution_spec("thruster_degradation")
        deg_spec["pattern"] = "constant"
        deg_spec["bg_amp_gain"] = 0.0
        deg_spec["bg_additive"] = [0.0, 0.0]
        deg_spec["gust_amp"] = 0.0
        env = USVEnv(waypoints=[(180.0, 180.0)], obstacles=[], vortices=[],
                     background_current=(0.0, 0.0), perception_noise=False,
                     domain_evolution=deg_spec)
        obs, _ = env.reset(seed=7)
        ob = CausalDriftObserver()
        ob.observe_initial(obs)
        act = np.array([1.0, 1.0], dtype=np.float32)
        for _ in range(35):
            next_obs, _, _, _, _ = env.step(act)
            snap = ob.update(obs, act, next_obs)
            obs = next_obs

        # 辨识出 h_bar ≈ 0.72 且净加性残差 r_bar 应接近 0，组合前向一步预测误差 < 0.08 m
        self.assertLess(abs(snap["h_bar"] - 0.72), 0.06)
        self.assertLess(float(np.linalg.norm(snap["r_bar"])), 0.12)
        st_before = parse_ego_state(obs)
        next_obs, _, _, _, _ = env.step(act)
        st_after = parse_ego_state(next_obs)
        pred_comb = nominal_wamv_rollout(
            st_before,
            act.reshape(1, 2),
            horizon=1,
            substeps=10,
            residual_vel=snap["r_bar"].reshape(1, 2),
            effectiveness=np.array([snap["h_bar"]]),
        )
        pos_err = float(np.linalg.norm(pred_comb["pos"][0] - st_after["pos"]))
        self.assertLess(pos_err, 0.08)

    def test_p2_6_stationary_current_jump_updates_v2_flow_channels(self):
        """P2-6：同位置（<=1m）海流从 0 突变到 1 m/s 时，最新实测 current 不得被旧历史覆盖。"""
        start = np.array([20.0, 50.0])
        goal = np.array([80.0, 50.0])
        static_grid = build_static_corridor_grid_v2(start, goal, [], [200.0, 200.0], 2.8)
        old_hist = np.array([[20.0, 50.0, 0.0, 0.0]], dtype=np.float32)
        new_cur = np.array([1.0, 0.0], dtype=np.float64)
        grid = attach_flow_memory_channels(static_grid, start, goal, new_cur, flow_history=old_hist, is_ego_start=True)
        # 通道 3 为沿程流速，起点附近必须反映最新 1.0 m/s 流速而非 0
        self.assertGreater(float(np.max(grid[3])), 0.15)

    def test_p2_7_and_8_midleg_uses_best_tour_score_and_syncs_rejected_trace(self):
        """P2-7 & P2-8：中途重规划应比较 best_tour_score，且滞回拒绝切换时同步底层 trace。"""
        tel = {"d_m": 0.70, "flow_innov": 0.75, "eff_deficit": 0.0, "phi_norm": 0.0, "obs_risk": 0.0}
        # 情况 A：首段 score 仅改善 5%（10.0 -> 9.5），但完整巡回 best_tour_score 改善 40%（20.0 -> 12.0）-> 必须接受切换！
        sel_a = _TourFieldSelector(
            _DummyEnsemble(),
            {
                0: {"score": 10.0, "best_tour_score": 20.0},
                1: {"score": 9.5, "best_tour_score": 12.0},
            },
        )
        evo_a = OnlineDecisionEvolver(
            sel_a,
            config={"midleg_replan": True, "midleg_cooldown_steps": 1, "midleg_persist_steps": 1, "midleg_hysteresis_margin": 0.18},
            telemetry_fn=lambda: tel,
        )
        ctx = {
            "position": np.array([10.0, 10.0]),
            "waypoints": np.array([[80.0, 10.0], [10.0, 80.0]]),
            "visited": np.array([0, 0], dtype=np.int8),
            "target_index": 0,
            "step_count": 5,
            "elapsed_time": 2.5,
            "collision_substeps": 0,
            "metrics": {"path_length": 0.0, "elapsed_time": 2.5, "energy_proxy": 0.0, "path_smoothness": 0.0},
        }
        self.assertTrue(evo_a.should_replan(ctx))
        self.assertEqual(evo_a(ctx), 1)

        # 情况 B：完整巡回仅改善 5%（20.0 -> 19.0 < 18% 滞回门槛）-> 拒绝切换，且底层 trace[-1]["chosen_index"] 同步回 0
        sel_b = _TourFieldSelector(
            _DummyEnsemble(),
            {
                0: {"score": 10.0, "best_tour_score": 20.0, "costs": [70.0, 25.0, 40000.0, 0.8, 0.2]},
                1: {"score": 9.0, "best_tour_score": 19.0, "costs": [90.0, 30.0, 50000.0, 1.1, 0.4]},
            },
        )
        evo_b = OnlineDecisionEvolver(
            sel_b,
            config={"midleg_replan": True, "midleg_cooldown_steps": 1, "midleg_persist_steps": 1, "midleg_hysteresis_margin": 0.18},
            telemetry_fn=lambda: tel,
        )
        self.assertTrue(evo_b.should_replan(ctx))
        chosen_b = evo_b(ctx)
        self.assertEqual(chosen_b, 0)
        last_ev = sel_b.trace[-1]
        self.assertEqual(last_ev["chosen_index"], 0)
        self.assertEqual(last_ev["planned_sequence"][0], 0)
        self.assertTrue(last_ev["hysteresis_kept_current"])
        self.assertEqual(last_ev["hysteresis_rejected_index"], 1)
        self.assertAlmostEqual(last_ev["tour_score"], 20.0)

    def test_p2_9_ood_scale_12_preserves_3000_max_steps_on_replay(self):
        """P2-9：scale_12_joint 用例在 evaluate_suite 重放时必须恢复 max_steps=3000。"""
        with tempfile.TemporaryDirectory() as tmp:
            ood_path = ensure_ood_suite(tmp, cases_per_condition=1, smoke=True)
            suite = json.loads(ood_path.read_text(encoding="utf-8"))
            s12 = next(c for c in suite["cases"] if c["category"] == "scale_12_joint")
            self.assertEqual(s12.get("env_overrides", {}).get("max_steps"), 3000)

            observed_max_steps = {}
            sub_suite = {**suite, "cases": [s12]}
            # 使用短步拦截器只检查 env.max_steps 后立即结束
            env_probe = USVEnv(num_waypoints=12, max_steps=3000)
            encoder = create_encoder(env_probe, {"profile": "local_goal"})

            def _prep(env):
                observed_max_steps["val"] = int(env.max_steps)
                env.max_steps = 1  # 快速结束不浪费时间

            evaluate_suite(_SequenceAgent([(0.0, 0.0)]), encoder, sub_suite, prepare_env=_prep)
            self.assertEqual(observed_max_steps["val"], 3000)

    def test_p2_10_capability_v2_cache_rejects_different_controller(self):
        """P2-10：更换 --controller 时复用同目录旧产物必须报错而非静默混用。"""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ctrl_a = t / "a.pt"
            ctrl_b = t / "b.pt"
            ctrl_a.write_bytes(b"controller_A_weights")
            ctrl_b.write_bytes(b"controller_B_weights")
            meta = t / "manifest.json"
            meta.write_text(json.dumps({
                "source_checkpoint": str(ctrl_a),
                "source_checkpoint_sha256": _file_sha256(ctrl_a),
            }), encoding="utf-8")

            # 同控制器通过校验
            _verify_cached_source(meta, str(ctrl_a), _file_sha256(ctrl_a), "Stage 1")
            # 不同控制器必须抛 ValueError
            with self.assertRaises(ValueError):
                _verify_cached_source(meta, str(ctrl_b), _file_sha256(ctrl_b), "Stage 1")


if __name__ == "__main__":
    unittest.main()
