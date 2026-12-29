"""实验 5（CapFlow 与 CapRoute 消融）Batch 1 核心模型与决策器单元测试。

覆盖 experiments/CapFlowCapRouteAblation.md v1.1 验收项 1–2：
  1. DetReg 精确参数量（1,525,746 vs F0 1,520,882）、单轨迹输出、零方差/零 epistemic、
     无标签泄露、与 K=1 CFM 数值一致、单轨迹动态净空校验、策略/检查点匹配与拒载残差/适配器；
  2. Greedy-Cap 零未来边前向、零全局求解器调用、单目标/同分升序/全越限/返航行为、
     多步回放随机流逐字节对齐（含动态读取 cfm_samples_future）、计时解耦与计数器对齐；
  3. 改动后 V-Route（只读诊断关/开）与改动前基线 p_reference.json 严格等价。
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from Decision import make_selector, resolve_config
from Decision.coevo.features import (
    ARRIVAL_DIM,
    CORRIDOR_MAX_OBSTACLES,
    COST_DIM,
    EGO_FEAT_DIM,
    JOINT_U_DIM,
    OBS_FEAT_DIM,
    TRAJ_NUM_POINTS,
)
from Decision.coevo.models import (
    DeterministicCapabilityRegressor,
    JointFlowMatchingCapability,
    OnlineResidualCapabilityHead,
)
from Decision.coevo.selector import CoEvoDreamSelector, clear_model_cache
from evaluator import evaluate_suite
from experiments.coevo_benchmark.eval_coevo import make_coevo_decision_config
from runtime import build_env, load_checkpoint, project_path


def _synthetic_batch(batch_size: int = 6, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ego = torch.randn((batch_size, EGO_FEAT_DIM), generator=g)
    obs = torch.randn((batch_size, CORRIDOR_MAX_OBSTACLES, OBS_FEAT_DIM), generator=g)
    obs_mask = torch.zeros((batch_size, CORRIDOR_MAX_OBSTACLES))
    obs_mask[:, :4] = 1.0
    traj_local = torch.randn((batch_size, TRAJ_NUM_POINTS * 2), generator=g) * 0.2
    arrival = torch.randn((batch_size, ARRIVAL_DIM), generator=g) * 0.2
    cost_norm = torch.randn((batch_size, COST_DIM), generator=g) * 0.5
    y_coll = torch.tensor([1.0 if i % 2 == 0 else 0.0 for i in range(batch_size)], dtype=torch.float32)
    y_fail = torch.tensor([1.0 if i % 3 == 0 else 0.0 for i in range(batch_size)], dtype=torch.float32)
    dmg_log = torch.where(y_coll > 0.5, torch.full((batch_size,), 0.4), torch.zeros(batch_size))
    return {
        "ego": ego,
        "obs": obs,
        "obs_mask": obs_mask,
        "traj_local": traj_local,
        "arrival": arrival,
        "cost_norm": cost_norm,
        "y_coll": y_coll,
        "y_fail": y_fail,
        "dmg_log": dmg_log,
    }


def _save_temp_model_ckpt(path: Path, model_type: str, model: torch.nn.Module, *, norm_stats: dict | None = None) -> Path:
    if norm_stats is None:
        norm_stats = {
            "cost_mean": [120.0, 35.0, 50000.0, 1.5, 0.5],
            "cost_std": [45.0, 15.0, 20000.0, 0.8, 0.4],
        }
    torch.save(
        {
            "model_type": model_type,
            "arch": {"hidden_dim": 128, "flow_dim": 256, "num_blocks": 4},
            "norm_stats": norm_stats,
            "round": 0,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        path,
    )
    return path


def _make_context(
    *,
    num_waypoints: int = 5,
    visited: list[int] | None = None,
    damage: float = 0.0,
    obstacles: list[dict] | None = None,
) -> dict:
    wps = np.array(
        [[40.0 + 25.0 * i, 40.0 + 18.0 * ((i % 3) - 1)] for i in range(num_waypoints)],
        dtype=np.float64,
    )
    vis = np.zeros(num_waypoints, dtype=np.int8) if visited is None else np.asarray(visited, dtype=np.int8)
    obs = (
        [
            {"x": 85.0, "y": 50.0, "radius": 5.0, "movable": True, "vx": 0.25, "vy": -0.1},
            {"x": 120.0, "y": 30.0, "radius": 4.5, "movable": False, "vx": 0.0, "vy": 0.0},
        ]
        if obstacles is None
        else obstacles
    )
    return {
        "position": np.array([20.0, 40.0], dtype=np.float64),
        "heading": 0.1,
        "velocity": np.array([1.8, 0.1, 0.0], dtype=np.float64),
        "velocity_r": np.array([1.6, 0.05, 0.0], dtype=np.float64),
        "left_thrust": 500.0,
        "right_thrust": 500.0,
        "damage": float(damage),
        "current": np.array([0.2, 0.05], dtype=np.float64),
        "flow_history": np.zeros((4, 4), dtype=np.float64),
        "flow_history_times": np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
        "map_size": np.array([200.0, 200.0], dtype=np.float64),
        "boat_radius": 2.1,
        "waypoints": wps,
        "visited": vis,
        "goal": np.array([15.0, 15.0], dtype=np.float64),
        "obstacles": obs,
        "elapsed_time": 0.0,
        "step_count": 0,
        "collision_steps": 0,
        "metrics": {"elapsed_time": 0.0, "path_length": 0.0},
    }


class TestDetRegModel(unittest.TestCase):
    """验证 DetReg 结构、精确参数量、损失、零标签泄露与 K=1 风险公式等价性。"""

    def test_exact_param_counts_and_outputs(self) -> None:
        torch.manual_seed(0)
        cfm = JointFlowMatchingCapability(hidden_dim=128, flow_dim=256, num_blocks=4)
        det = DeterministicCapabilityRegressor(hidden_dim=128, flow_dim=256, num_blocks=4)
        self.assertEqual(sum(p.numel() for p in cfm.parameters()), 1_520_882)
        self.assertEqual(sum(p.numel() for p in det.parameters()), 1_525_746)
        self.assertTrue(det.supports_dynamic_geom_risk)

        det.eval()
        batch = _synthetic_batch(5, seed=7)
        out1 = det.predict(batch["ego"], batch["obs"], batch["obs_mask"])
        out2 = det.predict(batch["ego"], batch["obs"], batch["obs_mask"])
        for k, v in out1.items():
            self.assertTrue(torch.isfinite(v).all(), f"非有限输出：{k}")
            self.assertTrue(torch.equal(v, out2[k]), f"DetReg 推理应严格确定：{k}")

        self.assertEqual(tuple(out1["traj_samples"].shape), (5, 1, 32))
        self.assertEqual(tuple(out1["arrival_mean"].shape), (5, 7))
        self.assertEqual(tuple(out1["cost_mean"].shape), (5, 5))
        self.assertTrue(torch.equal(out1["cost_ucb"], out1["cost_mean"]))
        self.assertTrue(torch.equal(out1["p_coll_ucb"], out1["p_coll_mean"]))
        self.assertTrue(torch.equal(out1["dmg_ucb"], out1["dmg_mean"]))
        self.assertTrue(torch.all(out1["cost_epi_std"] == 0.0))
        self.assertTrue(torch.all(out1["epistemic_score"] == 0.0))
        self.assertTrue(torch.all((out1["p_coll_mean"] >= 1e-4) & (out1["p_coll_mean"] <= 0.999)))
        self.assertTrue(torch.all((out1["p_fail_mean"] >= 1e-4) & (out1["p_fail_mean"] <= 0.999)))
        self.assertTrue(torch.all((out1["dmg_mean"] >= 0.0) & (out1["dmg_mean"] <= 1.5)))

    def test_loss_and_zero_label_leakage(self) -> None:
        torch.manual_seed(1)
        det = DeterministicCapabilityRegressor(hidden_dim=128, flow_dim=256, num_blocks=4)
        batch = _synthetic_batch(8, seed=11)
        loss, info = det.compute_loss(batch, coll_pos_weight=2.5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad_norm = sum(float(p.grad.abs().sum()) for p in det.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)
        for k in ("total", "reg", "coll", "fail", "dmg_ver"):
            self.assertIn(k, info)

        # 推理绝不依赖真实轨迹/标签：仅接受 (ego, obs, obs_mask)
        det.eval()
        fused = det.predict_fused_logits(batch["ego"], batch["obs"], batch["obs_mask"])
        self.assertEqual(tuple(fused["pred_u"].shape), (8, JOINT_U_DIM))
        self.assertEqual(tuple(fused["coll_logit"].shape), (8,))

        # 校验与 CFM K=1 风险/损耗公式逐元素一致
        det.coll_temperature.fill_(0.85)
        out = det.predict(batch["ego"], batch["obs"], batch["obs_mask"])
        pred_u = fused["pred_u"]
        ver_out = fused["ver_out"]
        p_coll_raw = torch.sigmoid(fused["coll_logit"] / 0.85)
        dmg_reg = torch.expm1(pred_u[:, 44].clamp(0.0, 2.8)) / 10.0
        dmg_ver = p_coll_raw * (torch.expm1(torch.nn.functional.softplus(ver_out[:, 2]).clamp(0.0, 2.8)) / 10.0)
        dmg_exp = (0.5 * dmg_reg + 0.5 * dmg_ver).clamp(0.0, 1.5)
        torch.testing.assert_close(out["p_coll_mean"], p_coll_raw.clamp(1e-4, 0.999), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(out["dmg_mean"], dmg_exp, atol=1e-6, rtol=0.0)


class TestDetRegAndGreedyCapSelector(unittest.TestCase):
    """验证 DetReg 接入动态净空/拒载保护，以及 Greedy-Cap 选路、RNG 对齐、计数与计时。"""

    def setUp(self) -> None:
        clear_model_cache()

    def tearDown(self) -> None:
        clear_model_cache()

    def test_detreg_dynamic_clearance_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            torch.manual_seed(3)
            det = DeterministicCapabilityRegressor()
            det_p = _save_temp_model_ckpt(td_p / "detreg.pt", "coevo_detreg", det)
            cfm = JointFlowMatchingCapability()
            cfm_p = _save_temp_model_ckpt(td_p / "cfm.pt", "coevo_cfm", cfm)
            res_p = td_p / "v009.pt"
            res_head = OnlineResidualCapabilityHead()
            torch.save({"version_id": 9, "arch": {}, "state_dict": res_head.state_dict()}, res_p)

            # 1) 策略与检查点类型失配必须拒绝
            with self.assertRaises(ValueError):
                CoEvoDreamSelector({"strategy": "coevo_detreg", "model_path": str(cfm_p), "device": "cpu"})
            with self.assertRaises(ValueError):
                CoEvoDreamSelector({"strategy": "coevo_cfm", "model_path": str(det_p), "device": "cpu"})

            # 2) DetReg 禁止加载在线残差或闭环适配器
            with self.assertRaises(ValueError):
                resolve_config(
                    {
                        "strategy": "coevo_detreg",
                        "model_path": str(det_p),
                        "device": "cpu",
                        "online_residual_path": str(res_p),
                    }
                )
            with self.assertRaises(ValueError):
                resolve_config(
                    {
                        "strategy": "coevo_detreg",
                        "model_path": str(det_p),
                        "device": "cpu",
                        "closedloop_adapter_path": str(res_p),
                    }
                )

            sel_on = make_selector(
                {
                    "strategy": "coevo_detreg",
                    "model_path": str(det_p),
                    "device": "cpu",
                    "geom_soft_weight": 0.75,
                    "enable_online_calibration": False,
                    "seed": 0,
                }
            )
            sel_off = make_selector(
                {
                    "strategy": "coevo_detreg",
                    "model_path": str(det_p),
                    "device": "cpu",
                    "geom_soft_weight": 0.0,
                    "enable_online_calibration": False,
                    "seed": 0,
                }
            )
            with self.assertRaises(ValueError):
                sel_on.load_online_residual_immediate(res_p)
            with self.assertRaises(ValueError):
                sel_on.stage_online_residual(res_p)

            # 3) 构造直撞动态障碍的单轨迹，验证 DetReg 确实触发动态净空惩罚
            ctx = _make_context(
                num_waypoints=2,
                obstacles=[{"x": 40.0, "y": 40.0, "radius": 6.0, "movable": True, "vx": 0.0, "vy": 0.0}],
            )
            pairs = [(np.array([20.0, 40.0]), np.array([60.0, 40.0]), True)]
            straight_loc = np.zeros((1, 1, 32), dtype=np.float32)
            straight_loc[0, 0, 0::2] = np.linspace(0.0, 1.0, 16, dtype=np.float32)
            pred = {
                "cost_mean": np.zeros((1, 5), dtype=np.float32),
                "cost_ucb": np.zeros((1, 5), dtype=np.float32),
                "p_coll_mean": np.array([0.05], dtype=np.float32),
                "p_coll_ucb": np.array([0.05], dtype=np.float32),
                "p_fail_mean": np.array([0.02], dtype=np.float32),
                "dmg_mean": np.array([0.01], dtype=np.float32),
                "dmg_ucb": np.array([0.01], dtype=np.float32),
                "traj_samples": straight_loc,
            }
            s_on, _ = sel_on._score_edges(pred, 0.0, context=ctx, pairs=pairs, include_risk=True)
            s_off, _ = sel_off._score_edges(pred, 0.0, context=ctx, pairs=pairs, include_risk=True)
            self.assertGreater(float(s_on[0]), float(s_off[0]) + 1e-4)

            # 4) DetReg 不消耗 CFM 随机数
            rng_before = sel_on._rng_gen.get_state().clone()
            chosen = sel_on(ctx)
            self.assertIn(chosen, (0, 1))
            self.assertTrue(torch.equal(rng_before, sel_on._rng_gen.get_state()))
            self.assertEqual(sel_on.summary()["rng_align_seconds"], 0.0)

    def test_greedy_cap_no_future_edges_tiebreak_all_infeasible_single_and_return(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            torch.manual_seed(5)
            det = DeterministicCapabilityRegressor()
            det_p = _save_temp_model_ckpt(td_p / "detreg.pt", "coevo_detreg", det)

            sel = CoEvoDreamSelector(
                {
                    "strategy": "coevo_detreg",
                    "planner_mode": "greedy_cap",
                    "model_path": str(det_p),
                    "device": "cpu",
                    "enable_online_calibration": False,
                    "record_candidate_diagnostics": True,
                    "seed": 0,
                }
            )
            ctx = _make_context(num_waypoints=4)

            # 1) 确认既不调用 solve_open_tsp，也不调用 is_future_batch=True 的 _predict_edges
            orig_predict = sel._predict_edges
            seen_future_flags: list[bool] = []

            def _spy_predict(*args, **kwargs):
                seen_future_flags.append(bool(kwargs.get("is_future_batch", False)))
                return orig_predict(*args, **kwargs)

            with mock.patch("Decision.coevo.selector.solve_open_tsp", side_effect=AssertionError("Greedy 禁止调用 TSP")):
                with mock.patch.object(sel, "_predict_edges", side_effect=_spy_predict):
                    ch = sel(ctx)
            self.assertIn(ch, (0, 1, 2, 3))
            self.assertTrue(len(seen_future_flags) == 1 and not any(seen_future_flags))
            self.assertEqual(sel.trace[-1]["planned_tour"], [ch])
            self.assertEqual(sel.trace[-1]["planner_mode"], "greedy_cap")
            self.assertTrue(sel.trace[-1]["is_multi_target"])
            self.assertEqual(len(sel.trace[-1]["candidates"]), 4)

            # 2) 同分按原始航点编号升序打破平局
            sel_tie = CoEvoDreamSelector(
                {
                    "strategy": "coevo_detreg",
                    "planner_mode": "greedy_cap",
                    "model_path": str(det_p),
                    "device": "cpu",
                    "enable_online_calibration": False,
                    "record_candidate_diagnostics": True,
                }
            )
            ctx_tie = _make_context(num_waypoints=4, visited=[1, 0, 0, 0])  # remaining = [1, 2, 3]
            with mock.patch.object(
                sel_tie,
                "_score_edges",
                return_value=(np.array([2.5, 2.5, 3.0], dtype=np.float64), np.array([True, True, True])),
            ):
                chosen_tie = sel_tie(ctx_tie)
            self.assertEqual(chosen_tie, 1)

            # 3) 全候选越限：记录原因、fallback_count + 1、仍按加罚后最小即时总代价选点
            sel_inf = CoEvoDreamSelector(
                {
                    "strategy": "coevo_detreg",
                    "planner_mode": "greedy_cap",
                    "model_path": str(det_p),
                    "device": "cpu",
                    "enable_online_calibration": False,
                    "record_candidate_diagnostics": True,
                }
            )
            fake_pred = {
                "cost_mean": np.zeros((3, 5), dtype=np.float32),
                "cost_ucb": np.zeros((3, 5), dtype=np.float32),
                "p_coll_mean": np.array([0.40, 0.10, 0.50], dtype=np.float32),
                "p_coll_ucb": np.array([0.40, 0.10, 0.50], dtype=np.float32),
                "p_fail_mean": np.array([0.05, 0.05, 0.05], dtype=np.float32),
                "dmg_mean": np.array([0.05, 0.60, 0.60], dtype=np.float32),
                "dmg_ucb": np.array([0.05, 0.60, 0.60], dtype=np.float32),
                "arrival_mean": np.zeros((3, 7), dtype=np.float32),
                "traj_samples": np.zeros((3, 1, 32), dtype=np.float32),
                "epistemic_score": np.zeros((3,), dtype=np.float32),
            }
            ctx_inf = _make_context(num_waypoints=3, damage=0.35)  # dmg limit 0.90 -> 0.35+0.60=0.95 >= 0.90
            with mock.patch.object(sel_inf, "_predict_edges", return_value=fake_pred):
                chosen_inf = sel_inf(ctx_inf)
            self.assertIn(chosen_inf, (0, 1, 2))
            sm_inf = sel_inf.summary()
            self.assertEqual(sm_inf["infeasible_candidates"], 3)
            self.assertEqual(sm_inf["fallback_count"], 1)
            self.assertEqual(sm_inf["multi_target_decision_count"], 1)
            tr_inf = sel_inf.trace[-1]
            self.assertTrue(tr_inf["all_candidates_infeasible"])
            reasons = [c["violation_reason"] for c in tr_inf["candidates"]]
            self.assertEqual(reasons, ["coll_only", "dmg_only", "both"])

            # 4) 单目标与返航（全已访问）：不计入多目标计数器与候选诊断
            ctx_single = _make_context(num_waypoints=3, visited=[1, 0, 1])
            ch_single = sel_inf(ctx_single)
            self.assertEqual(ch_single, 1)
            self.assertEqual(sel_inf.summary()["multi_target_decision_count"], 1)
            self.assertEqual(sel_inf.summary()["infeasible_candidates"], 3)
            self.assertEqual(sel_inf.summary()["fallback_count"], 1)
            self.assertNotIn("candidates", sel_inf.trace[-1])

            ctx_ret = _make_context(num_waypoints=3, visited=[1, 1, 1])
            self.assertEqual(sel_inf(ctx_ret), -1)

    def test_float32_damage_090_boundary_matches_score_edges_and_trace(self) -> None:
        """覆盖 float32 0.90 边界：诊断、评分与 trace 选中项可行性必须逐元素一致。"""
        with tempfile.TemporaryDirectory() as td:
            det_p = _save_temp_model_ckpt(Path(td) / "detreg.pt", "coevo_detreg", DeterministicCapabilityRegressor())
            for mode in ("caproute", "greedy_cap"):
                sel = CoEvoDreamSelector(
                    {
                        "strategy": "coevo_detreg",
                        "planner_mode": mode,
                        "model_path": str(det_p),
                        "device": "cpu",
                        "enable_online_calibration": False,
                        "record_candidate_diagnostics": True,
                    }
                )
                ctx = _make_context(num_waypoints=2, damage=0.0)
                fake_imm = {
                    "cost_mean": np.zeros((2, 5), dtype=np.float32),
                    "cost_ucb": np.zeros((2, 5), dtype=np.float32),
                    "p_coll_mean": np.array([0.25, 0.251], dtype=np.float32),
                    "p_coll_ucb": np.array([0.25, 0.251], dtype=np.float32),
                    "p_fail_mean": np.array([0.01, 0.01], dtype=np.float32),
                    "dmg_mean": np.array([0.9, 0.0], dtype=np.float32),
                    "dmg_ucb": np.array([0.9, 0.0], dtype=np.float32),
                    "arrival_mean": np.zeros((2, 7), dtype=np.float32),
                    "traj_samples": np.zeros((2, 1, 32), dtype=np.float32),
                    "epistemic_score": np.zeros((2,), dtype=np.float32),
                }
                fake_fut = {
                    "cost_mean": np.zeros((4, 5), dtype=np.float32),
                    "cost_ucb": np.zeros((4, 5), dtype=np.float32),
                    "p_coll_mean": np.full((4,), 0.05, dtype=np.float32),
                    "p_coll_ucb": np.full((4,), 0.05, dtype=np.float32),
                    "p_fail_mean": np.full((4,), 0.01, dtype=np.float32),
                    "dmg_mean": np.full((4,), 0.01, dtype=np.float32),
                    "dmg_ucb": np.full((4,), 0.01, dtype=np.float32),
                    "arrival_mean": np.zeros((4, 7), dtype=np.float32),
                    "traj_samples": np.zeros((4, 1, 32), dtype=np.float32),
                    "epistemic_score": np.zeros((4,), dtype=np.float32),
                }

                def _fake_pred(_ctx, _pairs, _sysid, **kw):
                    return fake_fut if kw.get("is_future_batch", False) else fake_imm

                _, raw_feas = sel._score_edges(fake_imm, 0.0, include_risk=True, is_future_batch=False)
                self.assertEqual(raw_feas.tolist(), [False, False])

                with mock.patch.object(sel, "_predict_edges", side_effect=_fake_pred):
                    chosen = sel(ctx)
                tr = sel.trace[-1]
                self.assertEqual([c["feasible"] for c in tr["candidates"]], [False, False])
                self.assertEqual([c["violation_reason"] for c in tr["candidates"]], ["dmg_only", "coll_only"])
                self.assertTrue(tr["all_candidates_infeasible"])
                self.assertEqual(sel.summary()["fallback_count"], 1)
                self.assertEqual(sel.summary()["infeasible_candidates"], 2)
                chosen_pos = tr["remaining"].index(chosen)
                self.assertEqual(tr["feasible"], tr["candidates"][chosen_pos]["feasible"])
                self.assertFalse(tr["feasible"])

    def test_greedy_cap_multistep_rng_alignment_and_timing_separation(self) -> None:
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            torch.manual_seed(9)
            cfm = JointFlowMatchingCapability()
            cfm_p = _save_temp_model_ckpt(td_p / "cfm.pt", "coevo_cfm", cfm)

            for dev in devices:
                for fut_ns in (6, 4):
                    base_cfg = {
                        "strategy": "coevo_cfm",
                        "model_path": str(cfm_p),
                        "device": dev,
                        "enable_online_calibration": False,
                        "record_candidate_diagnostics": True,
                        "gpu_sync_timing": (dev == "cuda"),
                        "cfm_samples_immediate": 8,
                        "cfm_samples_future": fut_ns,
                        "seed": 0,
                    }
                    sel_route = CoEvoDreamSelector({**base_cfg, "planner_mode": "caproute"})
                    sel_greedy = CoEvoDreamSelector({**base_cfg, "planner_mode": "greedy_cap", "greedy_rng_align": True})

                    # 连续多次多目标 + 单目标相同决策输入，核对每一步即时代价向量和 RNG 状态完全一致
                    visited_seq = [
                        [0, 0, 0, 0, 0],
                        [1, 0, 0, 0, 0],
                        [1, 1, 0, 0, 0],
                        [1, 1, 1, 0, 0],
                        [1, 1, 1, 1, 0],
                    ]
                    for step_idx, vis in enumerate(visited_seq):
                        ctx = _make_context(num_waypoints=5, visited=vis)
                        ctx["elapsed_time"] = float(step_idx * 20.0)
                        sel_route(ctx)
                        sel_greedy(ctx)

                        self.assertTrue(
                            torch.equal(sel_route._rng_gen.get_state().cpu(), sel_greedy._rng_gen.get_state().cpu()),
                            f"RNG 状态在第 {step_idx} 步失配 (dev={dev}, fut_ns={fut_ns})",
                        )
                        if sum(v == 0 for v in vis) >= 2:
                            r_scores = [c["imm_score"] for c in sel_route.trace[-1]["candidates"]]
                            g_scores = [c["imm_score"] for c in sel_greedy.trace[-1]["candidates"]]
                            np.testing.assert_allclose(r_scores, g_scores, rtol=0.0, atol=1e-6)
                            self.assertGreater(sel_greedy.trace[-1]["rng_align_seconds"], 0.0)
                            self.assertEqual(sel_route.trace[-1]["rng_align_seconds"], 0.0)
                        else:
                            self.assertEqual(sel_greedy.trace[-1]["rng_align_seconds"], 0.0)

                    sr = sel_route.summary()
                    sg = sel_greedy.summary()
                    self.assertEqual(sr["infeasible_candidates"], sg["infeasible_candidates"])
                    self.assertEqual(sr["fallback_count"], sg["fallback_count"])
                    self.assertEqual(sr["multi_target_decision_count"], sg["multi_target_decision_count"])
                    self.assertEqual(sr["multi_target_candidate_count"], sg["multi_target_candidate_count"])
                    self.assertEqual(sr["rng_align_seconds"], 0.0)
                    self.assertGreater(sg["rng_align_seconds"], 0.0)
                    self.assertGreaterEqual(
                        sg["total_decision_wall_seconds"] + 1e-6,
                        sg["planning_seconds"] + sg["rng_align_seconds"],
                    )


class TestNativePEquivalence(unittest.TestCase):
    """核对改动后 V-Route（只读诊断关、开）与改动前保存的 CPU 基线 p_reference.json 严格一致。"""

    def test_v_route_matches_pre_edit_p_reference_cpu(self) -> None:
        ref_path = Path(
            os.environ.get(
                "EXP05_P_REFERENCE_PATH",
                str(project_path("Results/coevo_experiments/exp05_t4_review/p_reference.json")),
            )
        )
        sim_root = Path(
            os.environ.get(
                "EXP05_SIM_INPUT_ROOT",
                str(
                    project_path(
                        "Results/coevo_experiments/exp05_t4_review/sim_inputs/coevo_exp05_capflow_caproute_inputs_v1"
                    )
                ),
            )
        )
        if not (ref_path.is_file() and sim_root.is_dir()):
            self.skipTest("缺少 p_reference.json 或模拟输入包目录（clean clone 跳过）")

        refs = json.loads(ref_path.read_text(encoding="utf-8"))
        val_suite_p = sim_root / "Results/shared_scenes/dynamic_v2/full/core/val_dynamic_8.json"
        f0_p = sim_root / "Results/coevo_experiments/fair_v2/models/r0/coevo_cfm.pt"
        if not (val_suite_p.is_file() and f0_p.is_file()):
            self.skipTest("模拟输入包缺少 val_dynamic_8.json 或 F0")

        val_suite = json.loads(val_suite_p.read_text(encoding="utf-8"))
        case0 = val_suite["cases"][0]
        mini_suite = {"task": val_suite["task"], "env": val_suite["env"], "cases": [case0]}

        torch.set_num_threads(1)
        for ref in refs:
            s = int(ref["training_seed"])
            ctrl_p = (
                sim_root
                / f"Results/coevo_experiments/colab/exp03_5fb63d58/train/branch_p_1m/TD3/pi1_finetune/branch_p_1m_s{s}/closed/seed_{s}/models/latest.pt"
            )
            v09_p = (
                sim_root
                / f"Results/coevo_experiments/colab/exp03_5fb63d58/train/branch_p_1m/TD3/pi1_finetune/branch_p_1m_s{s}/closed/seed_{s}/online_capability/versions/v009.pt"
            )
            eval_meta_p = sim_root / f"Results/coevo_experiments/colab/exp03_5fb63d58/eval/arm_P/seed_{s}/eval_meta.json"
            if not (ctrl_p.is_file() and v09_p.is_file()):
                self.skipTest(f"缺少 seed={s} 权重或残差")

            # 优先从同种子历史 eval_meta.json 提取原始决策配置并仅覆写本地路径与 CPU 设备
            if eval_meta_p.is_file():
                base_dec = copy.deepcopy(json.loads(eval_meta_p.read_text(encoding="utf-8"))["decision_config"])
                base_dec["model_path"] = str(f0_p)
                base_dec["online_residual_path"] = str(v09_p)
                base_dec["device"] = "cpu"
            else:
                base_dec = make_coevo_decision_config(
                    "coevo_cfm",
                    f0_p,
                    device="cpu",
                    replan_mode="closed_loop",
                    enable_midleg_replan=False,
                    enable_online_calibration=False,
                    enable_nearfield_stress=False,
                    seed=0,
                )
                base_dec["online_residual_path"] = str(v09_p)
                base_dec["record_regret"] = False

            clear_model_cache()
            agent, encoder, _ = load_checkpoint(ctrl_p, "cpu")
            rec_by_diag = {}
            for diag_flag in (False, True):
                dec = copy.deepcopy(base_dec)
                dec["record_candidate_diagnostics"] = diag_flag
                _, recs = evaluate_suite(
                    agent,
                    encoder,
                    mini_suite,
                    decision_config=dec,
                    output_dir=None,
                    save_trajectories=False,
                    keep_online_state=False,
                )
                rec = recs[0]
                rec_by_diag[diag_flag] = rec

                self.assertEqual(bool(rec["success"]), bool(ref["success"]))
                self.assertEqual(bool(rec["collision"]), bool(ref["collision"]))
                self.assertEqual(int(rec["step_count"]), int(ref["step_count"]))
                self.assertEqual(rec["termination_reason"], ref["termination_reason"])
                self.assertEqual([int(x) for x in rec["visited"]], [int(x) for x in ref["visited"]])
                self.assertAlmostEqual(float(rec["path_length"]), float(ref["path_length"]), places=5)
                self.assertAlmostEqual(float(rec["energy_proxy"]), float(ref["energy_proxy"]), places=3)
                self.assertAlmostEqual(float(rec["damage"]), float(ref["damage"]), places=6)

                tr = rec["decision"]["trace"]
                self.assertEqual(len(tr), len(ref["decisions"]))
                for idx, (t_item, ref_dec) in enumerate(zip(tr, ref["decisions"])):
                    self.assertEqual(int(t_item["chosen"]), int(ref_dec[0]))
                    self.assertAlmostEqual(float(t_item["p_coll_ucb"]), float(ref_dec[1]), places=6)
                    self.assertEqual([int(x) for x in t_item["planned_tour"]], [int(x) for x in ref_dec[2]])
                    if diag_flag and idx < len(ref["score"]):
                        got_scores = [float(c["imm_score"]) for c in t_item["candidates"]]
                        got_feas = [bool(c["feasible"]) for c in t_item["candidates"]]
                        np.testing.assert_allclose(got_scores, ref["score"][idx][0], rtol=0.0, atol=1e-6)
                        self.assertEqual(got_feas, ref["score"][idx][1])

            # 诊断开关前后物理指标与选点逐项完全一致
            r_off, r_on = rec_by_diag[False], rec_by_diag[True]
            self.assertEqual(float(r_off["path_length"]), float(r_on["path_length"]))
            self.assertEqual(float(r_off["energy_proxy"]), float(r_on["energy_proxy"]))
            self.assertEqual(float(r_off["damage"]), float(r_on["damage"]))

        # 若本机具备 CUDA，再单独核验 CUDA 同设备下诊断开/关严格一致
        if torch.cuda.is_available():
            s = 0
            ctrl_p = (
                sim_root
                / f"Results/coevo_experiments/colab/exp03_5fb63d58/train/branch_p_1m/TD3/pi1_finetune/branch_p_1m_s{s}/closed/seed_{s}/models/latest.pt"
            )
            v09_p = (
                sim_root
                / f"Results/coevo_experiments/colab/exp03_5fb63d58/train/branch_p_1m/TD3/pi1_finetune/branch_p_1m_s{s}/closed/seed_{s}/online_capability/versions/v009.pt"
            )
            clear_model_cache()
            agent_g, encoder_g, _ = load_checkpoint(ctrl_p, "cuda")
            cuda_dec = make_coevo_decision_config(
                "coevo_cfm",
                f0_p,
                device="cuda",
                replan_mode="closed_loop",
                enable_midleg_replan=False,
                enable_online_calibration=False,
                enable_nearfield_stress=False,
                seed=0,
            )
            cuda_dec["online_residual_path"] = str(v09_p)
            cuda_dec["record_regret"] = False
            _, r0 = evaluate_suite(
                agent_g,
                encoder_g,
                mini_suite,
                decision_config={**copy.deepcopy(cuda_dec), "record_candidate_diagnostics": False},
                output_dir=None,
                save_trajectories=False,
                keep_online_state=False,
            )
            _, r1 = evaluate_suite(
                agent_g,
                encoder_g,
                mini_suite,
                decision_config={**copy.deepcopy(cuda_dec), "record_candidate_diagnostics": True},
                output_dir=None,
                save_trajectories=False,
                keep_online_state=False,
            )
            self.assertEqual(int(r0[0]["step_count"]), int(r1[0]["step_count"]))
            self.assertEqual(float(r0[0]["path_length"]), float(r1[0]["path_length"]))
            self.assertEqual(float(r0[0]["energy_proxy"]), float(r1[0]["energy_proxy"]))
            self.assertEqual(float(r0[0]["damage"]), float(r1[0]["damage"]))
            self.assertEqual(
                [int(x["chosen"]) for x in r0[0]["decision"]["trace"]],
                [int(x["chosen"]) for x in r1[0]["decision"]["trace"]],
            )


if __name__ == "__main__":
    unittest.main()
