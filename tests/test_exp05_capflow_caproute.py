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


def _flock_barrier_worker(lock_dir: str, barrier, out_queue) -> None:
    """独立子进程并发抢锁探针（用于验证 RunDirectoryLock 内核 flock 无竞态）。"""
    import time as _time
    from experiments.coevo_benchmark.exp05_oom_guard import RunDirectoryLock

    barrier.wait()
    lock = RunDirectoryLock(lock_dir, run_id="race_test", stage="worker")
    try:
        lock.acquire()
        _time.sleep(0.20)
        out_queue.put(1)
    except RuntimeError:
        out_queue.put(0)
    finally:
        lock.release()


class TestT4GateOOMGuardAndLock(unittest.TestCase):
    """验证 T4 平台门禁、正式 CLI 兜底、cgroup/资源门禁与多进程 flock 互斥锁。"""

    def test_t4_gpu_name_matching_and_formal_gate(self) -> None:
        from experiments.coevo_benchmark.exp05_oom_guard import (
            assert_platform_compatible,
            enforce_formal_t4_gate,
            is_t4_gpu_name,
        )

        self.assertTrue(is_t4_gpu_name("Tesla T4"))
        self.assertTrue(is_t4_gpu_name("NVIDIA T4"))
        self.assertTrue(is_t4_gpu_name("Tesla T4-16GB"))
        self.assertFalse(is_t4_gpu_name("NVIDIA GeForce RTX 3060 Laptop GPU"))
        self.assertFalse(is_t4_gpu_name("NVIDIA GeForce RTX 4090"))
        self.assertFalse(is_t4_gpu_name("Tesla T40"))
        self.assertFalse(is_t4_gpu_name("NVIDIA A100-SXM4-40GB"))
        self.assertFalse(is_t4_gpu_name(None))
        self.assertFalse(is_t4_gpu_name(""))

        # CPU 必然在正式门禁下被拒绝
        with self.assertRaises(RuntimeError):
            enforce_formal_t4_gate("cpu", smoke=False, stage_name="test_formal")
        # 本机非 T4 CUDA 必然在正式门禁下被拒绝
        if torch.cuda.is_available() and not is_t4_gpu_name(torch.cuda.get_device_name(0)):
            with self.assertRaises(RuntimeError):
                enforce_formal_t4_gate("cuda", smoke=False, stage_name="test_formal_cuda")

        fp1 = {
            "gpu_name": "Tesla T4",
            "gpu_total_mib": 15360,
            "nvidia_driver_version": "550.0",
            "python_version": "3.12.0",
            "numpy_version": "2.0.0",
            "torch_version": "2.14.0",
            "cuda_version": "13.0",
            "torch_num_threads": 1,
            "dtype": "fp32",
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "dataloader_num_workers": 0,
            "concurrency_mode": "single_process_serial",
        }
        assert_platform_compatible(fp1, copy.deepcopy(fp1))
        fp2 = copy.deepcopy(fp1)
        fp2["torch_version"] = "2.12.1"
        with self.assertRaises(RuntimeError):
            assert_platform_compatible(fp1, fp2)

    def test_concurrent_flock_and_resource_guard(self) -> None:
        import multiprocessing as mp
        from experiments.coevo_benchmark.exp05_oom_guard import (
            InsufficientResourceError,
            ResourceGuard,
            RunDirectoryLock,
        )

        with tempfile.TemporaryDirectory() as td:
            ctx = mp.get_context("spawn")
            bar = ctx.Barrier(2)
            q = ctx.Queue()
            p1 = ctx.Process(target=_flock_barrier_worker, args=(td, bar, q))
            p2 = ctx.Process(target=_flock_barrier_worker, args=(td, bar, q))
            p1.start()
            p2.start()
            p1.join(timeout=15)
            p2.join(timeout=15)
            self.assertEqual(p1.exitcode, 0)
            self.assertEqual(p2.exitcode, 0)
            results = sorted([q.get(timeout=5), q.get(timeout=5)])
            self.assertEqual(results, [0, 1], f"双进程并发抢锁必须严格 1 胜 1 拒，实得 {results}")

            # 验证锁元数据不含敏感命令行且过期死锁可恢复
            meta_p = Path(td) / "exp05_active.lock.json"
            meta_p.write_text(json.dumps({"pid": 99999999, "hostname": "dead_host", "stage": "old"}), encoding="utf-8")
            with RunDirectoryLock(td, run_id="rec", stage="test") as lk:
                self.assertIsNotNone(lk.recovered_stale_lock)
                cur_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                self.assertNotIn("cmdline", cur_meta)

            # 验证资源门禁不足时触发安全暂停异常
            guard_fail = ResourceGuard(device="cpu", watch_paths=[td], min_ram_avail_mib=1e9)
            with self.assertRaises(InsufficientResourceError):
                guard_fail.record("impossible_ram", enforce=True)

    def test_parent_sigkill_keeps_kernel_flock_held_by_surviving_child_until_exit(self) -> None:
        import signal
        import subprocess
        import sys
        import time
        from experiments.coevo_benchmark.exp05_oom_guard import (
            PARENT_LOCK_DIR_ENV,
            PARENT_LOCK_FD_ENV,
            RunDirectoryLock,
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ready_p = td_p / "child_ready.txt"
            done_p = td_p / "child_done.txt"
            child_script = td_p / "child_worker.py"
            parent_script = td_p / "parent_orchestrator.py"

            child_script.write_text(
                "\n".join(
                    [
                        "import sys, time",
                        "from pathlib import Path",
                        "from experiments.coevo_benchmark.exp05_oom_guard import RunDirectoryLock",
                        "run_dir, ready_p, done_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])",
                        "with RunDirectoryLock(run_dir, run_id='sigkill_test', stage='child_eval'):",
                        "    ready_p.write_text('ready', encoding='utf-8')",
                        "    time.sleep(2.0)",
                        "done_p.write_text('done', encoding='utf-8')",
                    ]
                ),
                encoding="utf-8",
            )
            parent_script.write_text(
                "\n".join(
                    [
                        "import os, subprocess, sys, time",
                        "from pathlib import Path",
                        "from experiments.coevo_benchmark.exp05_oom_guard import RunDirectoryLock",
                        "run_dir, child_py, ready_p, done_p = sys.argv[1:5]",
                        "with RunDirectoryLock(run_dir, run_id='sigkill_test', stage='parent_all') as lk:",
                        "    env = os.environ.copy()",
                        "    env.update(lk.child_env_overrides())",
                        "    subprocess.Popen([sys.executable, child_py, run_dir, ready_p, done_p], env=env, pass_fds=lk.child_pass_fds())",
                        "    time.sleep(30.0)",
                    ]
                ),
                encoding="utf-8",
            )

            p_env = os.environ.copy()
            p_env["PYTHONPATH"] = str(project_path(".").resolve())
            parent_proc = subprocess.Popen(
                [sys.executable, str(parent_script), str(td_p), str(child_script), str(ready_p), str(done_p)],
                cwd=str(project_path(".").resolve()),
                env=p_env,
            )
            try:
                t_wait0 = time.monotonic()
                while not ready_p.is_file():
                    if time.monotonic() - t_wait0 > 10.0:
                        raise TimeoutError("子进程未在预期时间内接管继承锁")
                    time.sleep(0.05)

                # 硬杀父进程（模拟 Colab 父进程异常崩溃，无机会执行 finally）
                os.kill(parent_proc.pid, signal.SIGKILL)
                parent_proc.wait(timeout=5.0)
                self.assertIsNotNone(parent_proc.returncode)

                # 在途子进程仍存活期间，立即同目录 resume 必须被子进程继承的内核 flock 硬拒绝
                with self.assertRaises(RuntimeError):
                    RunDirectoryLock(td_p, run_id="immediate_resume", stage="resume").acquire()

                # 待在途子进程自然退出后，内核自动释放 flock，新 resume 恢复过期元数据并成功加锁
                t_wait1 = time.monotonic()
                while not done_p.is_file():
                    if time.monotonic() - t_wait1 > 10.0:
                        raise TimeoutError("子进程未按期退出")
                    time.sleep(0.05)
                time.sleep(0.15)
                with RunDirectoryLock(td_p, run_id="post_exit_resume", stage="resume") as lk_after:
                    self.assertIsNotNone(lk_after.recovered_stale_lock)
                    self.assertEqual(int(lk_after.recovered_stale_lock["pid"]), int(parent_proc.pid))

                # 伪造未持排他锁的 FD 环境变量不得跳过加锁
                spoof_fd = os.open(str(td_p / "exp05_active.flock"), os.O_RDONLY)
                try:
                    os.environ[PARENT_LOCK_FD_ENV] = str(spoof_fd)
                    os.environ[PARENT_LOCK_DIR_ENV] = str(td_p)
                    lk_spoof = RunDirectoryLock(td_p, run_id="spoof", stage="spoof")
                    self.assertIsNone(lk_spoof._adopt_inherited_lock_fd())
                finally:
                    os.environ.pop(PARENT_LOCK_FD_ENV, None)
                    os.environ.pop(PARENT_LOCK_DIR_ENV, None)
                    os.close(spoof_fd)
            finally:
                if parent_proc.poll() is None:
                    parent_proc.kill()
                    parent_proc.wait(timeout=5.0)

    def test_parallel_admission_deducts_unmaterialized_worker_reserves(self) -> None:
        from experiments.coevo_benchmark.run_exp05_capflow_caproute import (
            _compute_max_interval_overlap,
            check_parallel_admission_headroom,
        )

        # 扫描线区间重叠测试：串行相邻不重叠，真重叠准确计数
        self.assertEqual(_compute_max_interval_overlap([(1.0, 2.0), (2.0, 3.0), (3.5, 4.0)]), 1)
        self.assertEqual(_compute_max_interval_overlap([(1.0, 4.0), (2.0, 5.0), (3.0, 6.0), (4.0, 7.0)]), 3)
        self.assertEqual(_compute_max_interval_overlap([]), 0)

        # 刚启动的在途子进程仅占 100 MiB，必须扣除未兑现的 1948 MiB 预留以防短时超发
        snap = {"effective_mem_available_mib": 5500.0, "cuda_free_mib": 2000.0, "disks_free_mib": {"/tmp": 10000.0}}
        ok1, _, d1 = check_parallel_admission_headroom(
            snap,
            active_workers_info=[{"pid": 1, "cur_rss_mib": 100.0, "age_seconds": 0.5}],
            min_ram_mib=1024.0,
            min_vram_mib=512.0,
            min_disk_mib=2048.0,
            per_worker_ram_reserve_mib=2048.0,
            per_worker_vram_reserve_mib=384.0,
        )
        self.assertTrue(ok1)
        self.assertAlmostEqual(d1["pending_ram_reserve_mib"], 1948.0, places=2)

        ok2, reason2, d2 = check_parallel_admission_headroom(
            snap,
            active_workers_info=[
                {"pid": 1, "cur_rss_mib": 100.0, "age_seconds": 0.5},
                {"pid": 2, "cur_rss_mib": 100.0, "age_seconds": 0.5},
            ],
            min_ram_mib=1024.0,
            min_vram_mib=512.0,
            min_disk_mib=2048.0,
            per_worker_ram_reserve_mib=2048.0,
            per_worker_vram_reserve_mib=384.0,
        )
        self.assertFalse(ok2)
        self.assertIn("projected_ram", reason2)
        self.assertAlmostEqual(d2["projected_ram_available_mib"], 1604.0, places=2)

        # 显存预热期内同样扣减未兑现 VRAM 预留，避免显存短时超发
        snap_vram = {"effective_mem_available_mib": 30000.0, "cuda_free_mib": 1400.0, "disks_free_mib": {"/tmp": 10000.0}}
        ok_v, reason_v, _ = check_parallel_admission_headroom(
            snap_vram,
            active_workers_info=[
                {"pid": 1, "cur_rss_mib": 1500.0, "age_seconds": 1.0},
                {"pid": 2, "cur_rss_mib": 1500.0, "age_seconds": 1.0},
            ],
            min_ram_mib=1024.0,
            min_vram_mib=512.0,
            min_disk_mib=2048.0,
            per_worker_ram_reserve_mib=2048.0,
            per_worker_vram_reserve_mib=384.0,
        )
        self.assertFalse(ok_v)
        self.assertIn("projected_vram", reason_v)

    def test_formal_cli_contracts_reject_missing_and_fake_drive(self) -> None:
        from unittest import mock
        from experiments.coevo_benchmark import run_exp05_capflow_caproute as runner
        from experiments.coevo_benchmark.run_exp05_capflow_caproute import (
            EXP05_ARMS,
            EXP05_SEEDS,
            _enforce_formal_cli_contracts,
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mf_p = td_p / "input_manifest.json"
            mf_p.write_text("{}", encoding="utf-8")
            smoke_dir = td_p / "smoke_ok"

            # 0) 真实未挂载环境下，正式模式严禁传 /tmp 本地目录或未挂载 /content/drive/MyDrive
            with self.assertRaises(RuntimeError):
                _enforce_formal_cli_contracts(
                    mode="all", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                    detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                    expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                    drive_root=td_p / "local_tmp_drive", verified_smoke_dir=smoke_dir,
                )
            with self.assertRaises(RuntimeError):
                _enforce_formal_cli_contracts(
                    mode="all", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                    detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                    expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                    drive_root=Path("/content/drive/MyDrive/CoEvoPatrol/runs/unmounted_run"),
                    verified_smoke_dir=smoke_dir,
                )
            # 冒烟模式拒绝未挂载 /content/drive，但允许本地模拟目录
            with self.assertRaises(RuntimeError):
                runner._validate_drive_root_mount_and_overwrite(
                    Path("/content/drive/MyDrive/CoEvoPatrol/runs/unmounted_smoke"),
                    require_drive=False, allow_existing=False, label="smoke_unmounted",
                )
            runner._validate_drive_root_mount_and_overwrite(
                td_p / "sim_smoke_drive", require_drive=False, allow_existing=False, label="smoke_local_ok",
            )

            # 模拟已挂载的 /content/drive/MyDrive，核验越界、根目录、符号链接、缺失上级、非空覆写与参数篡改
            mock_mount = td_p / "mock_content_drive"
            mock_mydrive = mock_mount / "MyDrive"
            mock_runs = mock_mydrive / "CoEvoPatrol" / "runs"
            mock_runs.mkdir(parents=True)
            existing_drive = mock_runs / "existing_run"
            existing_drive.mkdir()
            (existing_drive / "manifests").mkdir()
            symlink_drive = mock_runs / "symlink_run"
            symlink_drive.symlink_to(td_p)

            with (
                mock.patch.object(runner, "COLAB_DRIVE_MOUNT_ROOT", mock_mount),
                mock.patch.object(runner, "COLAB_MYDRIVE_ROOT", mock_mydrive),
                mock.patch.object(runner.os.path, "ismount", side_effect=lambda p: Path(p) == mock_mount),
            ):
                # 1) 缺 --expected-git-sha
                with self.assertRaises(ValueError):
                    _enforce_formal_cli_contracts(
                        mode="all", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                        detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                        expected_input_manifest_sha="a" * 64, expected_git_sha=None,
                        drive_root=mock_runs / "new_run", verified_smoke_dir=smoke_dir,
                    )
                # 2) 已挂载 Drive 下传 /tmp 等 MyDrive 外路径必须硬拒绝（含 aggregate）
                with self.assertRaises(RuntimeError):
                    _enforce_formal_cli_contracts(
                        mode="all", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                        detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                        expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                        drive_root=td_p / "escaped_tmp_run", verified_smoke_dir=smoke_dir,
                    )
                with self.assertRaises(RuntimeError):
                    _enforce_formal_cli_contracts(
                        mode="aggregate", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                        detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                        expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                        drive_root=td_p / "escaped_tmp_run", verified_smoke_dir=None,
                    )
                # 3) 传 MyDrive 根目录或符号链接必须硬拒绝
                with self.assertRaises(RuntimeError):
                    _enforce_formal_cli_contracts(
                        mode="all", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                        detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                        expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                        drive_root=mock_mydrive, verified_smoke_dir=smoke_dir,
                    )
                with self.assertRaises(RuntimeError):
                    _enforce_formal_cli_contracts(
                        mode="all", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                        detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                        expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                        drive_root=symlink_drive, verified_smoke_dir=smoke_dir,
                    )
                # 4) MyDrive 内上级目录不存在（拒绝自动 mkdir 造假路径）
                with self.assertRaises(FileNotFoundError):
                    _enforce_formal_cli_contracts(
                        mode="all", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                        detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                        expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                        drive_root=mock_mydrive / "nonexistent_parent" / "run_01", verified_smoke_dir=smoke_dir,
                    )
                # 5) Drive 同名非空 run 无 --resume 拒绝覆盖
                with self.assertRaises(FileExistsError):
                    _enforce_formal_cli_contracts(
                        mode="all", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                        detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                        expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                        drive_root=existing_drive, verified_smoke_dir=smoke_dir,
                    )
                # 6) 正式阶段缺前置冒烟目录被拒
                with self.assertRaises(ValueError):
                    _enforce_formal_cli_contracts(
                        mode="all", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                        detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                        expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                        drive_root=mock_runs / "fresh_run", verified_smoke_dir=None,
                    )
                # 7) 正式阶段篡改 epochs/batch/arms/seeds 被拒
                with self.assertRaises(ValueError):
                    _enforce_formal_cli_contracts(
                        mode="all", smoke=False, resume=False, seeds=[0, 1], arms=list(EXP05_ARMS),
                        detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                        expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                        drive_root=mock_runs / "fresh_run", verified_smoke_dir=smoke_dir,
                    )
                with self.assertRaises(ValueError):
                    _enforce_formal_cli_contracts(
                        mode="all", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                        detreg_epochs=30, detreg_batch_size=256, input_manifest=mf_p,
                        expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                        drive_root=mock_runs / "fresh_run", verified_smoke_dir=smoke_dir,
                    )
                # 8) 合规参数（真实挂载 MyDrive 内独立 run 目录 + 完整参数）通过契约检查
                _enforce_formal_cli_contracts(
                    mode="all", smoke=False, resume=False, seeds=list(EXP05_SEEDS), arms=list(EXP05_ARMS),
                    detreg_epochs=60, detreg_batch_size=256, input_manifest=mf_p,
                    expected_input_manifest_sha="a" * 64, expected_git_sha="b" * 40,
                    drive_root=mock_runs / "fresh_run", verified_smoke_dir=smoke_dir,
                )


class TestStatsInteractionAdditiveAndUnits(unittest.TestCase):
    """验证验收项 3：共同成功为空、缺失/重复/连续乱序拒绝、交互正负号、加法恒等式与 0–100 百分数单位。"""

    @staticmethod
    def _mk_ep(cid: str, seed: int, *, cat: str = "random_dynamic_8", tid: str | None = None,
               succ: bool = True, coll: bool = False, pl: float = 800.0, ec: float = 500000.0, ch: int = 0) -> dict:
        return {
            "case_id": cid,
            "seed": seed,
            "category": cat,
            "track_id": tid,
            "success": succ,
            "collision": coll,
            "cf_success": succ and (not coll),
            "paralyzed": False,
            "termination_reason": "success" if succ else "time_limit",
            "damage": 0.1 if coll else 0.0,
            "path_length": pl,
            "elapsed_time": 200.0,
            "energy_proxy": ec,
            "path_smoothness": 5.0,
            "decision_count": 4,
            "multi_target_decision_count": 3,
            "multi_target_candidate_count": 9,
            "infeasible_candidates": 1,
            "fallback_count": 0,
            "planning_seconds": 0.04,
            "rng_align_seconds": 0.002,
            "total_decision_wall_seconds": 0.042,
            "first_chosen": ch,
            "first_all_infeasible": False,
            "first_candidates": None,
        }

    def test_empty_common_success_duplicates_order_interaction_additive_and_percent(self) -> None:
        from experiments.coevo_benchmark.eval_ablation_suite import _verify_extra_binding
        from experiments.coevo_benchmark.run_exp05_capflow_caproute import (
            compute_interaction_effect,
            compute_paired_compact,
            render_exp05_markdown,
            summarize_arm_compact,
            verify_exp05_additive_identity,
        )

        # 1) _verify_extra_binding 严格区分缺失键与显式 None
        with self.assertRaises(RuntimeError):
            _verify_extra_binding({"extra_binding": {}}, {"k": None}, label="none_vs_missing")
        _verify_extra_binding({"extra_binding": {"k": None}}, {"k": None}, label="explicit_none_ok")

        # 2) 共同成功为空 -> None，Markdown 显示“缺失”
        arm_a = {
            0: {
                "iid_confirm_320": [self._mk_ep("c0", 1, succ=True, coll=False), self._mk_ep("c1", 2, succ=False, coll=True)],
                "continual_dynamic": [self._mk_ep("t0_0", 10, cat="continual_dynamic", tid="track_00", succ=True, coll=False)],
            }
        }
        arm_b = {
            0: {
                "iid_confirm_320": [self._mk_ep("c0", 1, succ=False, coll=True), self._mk_ep("c1", 2, succ=True, coll=False)],
                "continual_dynamic": [self._mk_ep("t0_0", 10, cat="continual_dynamic", tid="track_00", succ=False, coll=True)],
            }
        }
        pair_empty = compute_paired_compact(arm_a, arm_b, [0], label_first="A", label_second="B")
        self.assertEqual(pair_empty["by_scene"]["iid_confirm_320"]["common_success_n_per_seed"], [0])
        self.assertIsNone(pair_empty["by_scene"]["iid_confirm_320"]["common_success_pl_delta"])
        self.assertIsNone(pair_empty["by_scene"]["iid_confirm_320"]["common_success_ec_delta"])

        # 3) 重复键、缺失航次、连续乱序均拒绝
        arm_dup = copy.deepcopy(arm_a)
        arm_dup[0]["iid_confirm_320"].append(copy.deepcopy(arm_dup[0]["iid_confirm_320"][0]))
        with self.assertRaises(RuntimeError):
            compute_paired_compact(arm_dup, arm_b, [0], label_first="Dup", label_second="B")

        arm_miss = copy.deepcopy(arm_a)
        arm_miss[0]["iid_confirm_320"].pop()
        with self.assertRaises(RuntimeError):
            compute_paired_compact(arm_miss, arm_b, [0], label_first="Miss", label_second="B")

        arm_c1 = {
            0: {
                "iid_confirm_320": [self._mk_ep("c0", 1)],
                "continual_dynamic": [
                    self._mk_ep("t0_0", 10, cat="continual_dynamic", tid="track_00"),
                    self._mk_ep("t0_1", 11, cat="continual_dynamic", tid="track_00"),
                ],
            }
        }
        arm_c2 = copy.deepcopy(arm_c1)
        arm_c2[0]["continual_dynamic"].reverse()
        with self.assertRaises(RuntimeError):
            compute_paired_compact(arm_c1, arm_c2, [0], label_first="Ord1", label_second="Ord2")

        # 4) 交互效应正负号 + CF-SR 加法恒等校验 + 0–100 百分数单位校验
        def _arm_with_cf(cf_flags: list[bool]) -> dict:
            eps = [self._mk_ep(f"c{i}", 100 + i, succ=f, coll=(not f)) for i, f in enumerate(cf_flags)]
            cont = [self._mk_ep("t0", 200, cat="continual_dynamic", tid="track_00", succ=cf_flags[0], coll=(not cf_flags[0]))]
            return {0: {"iid_confirm_320": eps, "continual_dynamic": cont}}

        # V-Route=100%, F0-Route=75%, Det-Route=25%, F0-Greedy=50%, Det-Greedy=50%
        # 交互 = (75 - 25) - (50 - 50) = +50.0 pp；加法 = (100 - 25) == (100 - 75) + (75 - 25)
        vr = _arm_with_cf([True, True, True, True])
        fr = _arm_with_cf([True, True, True, False])
        dr = _arm_with_cf([True, False, False, False])
        fg = _arm_with_cf([True, True, False, False])
        dg = _arm_with_cf([True, True, False, False])

        p_fr_dr = compute_paired_compact(fr, dr, [0], label_first="F0-Route", label_second="Det-Route")
        p_fg_dg = compute_paired_compact(fg, dg, [0], label_first="F0-Greedy", label_second="Det-Greedy")
        p_vr_dr = compute_paired_compact(vr, dr, [0], label_first="V-Route", label_second="Det-Route")
        p_vr_fr = compute_paired_compact(vr, fr, [0], label_first="V-Route", label_second="F0-Route")

        inter_pos = compute_interaction_effect(p_fr_dr, p_fg_dg, [0])
        self.assertAlmostEqual(inter_pos["by_scene"]["iid_confirm_320"]["mean"], 50.0, places=6)
        inter_neg = compute_interaction_effect(p_fg_dg, p_fr_dr, [0])
        self.assertAlmostEqual(inter_neg["by_scene"]["iid_confirm_320"]["mean"], -50.0, places=6)

        add_ok = verify_exp05_additive_identity(p_vr_dr, p_vr_fr, p_fr_dr)
        self.assertTrue(add_ok["iid_confirm_320"]["passed"])

        # Markdown 百分比严格 0–100（75.00，非 7500.00），注入 >100 必报错
        sum_fr = summarize_arm_compact(fr, [0])
        self.assertAlmostEqual(sum_fr["by_scene"]["iid_confirm_320"]["metrics"]["cf_sr"]["mean"], 75.0, places=6)
        fake_rep = {
            "run_id": "unit_test",
            "manifest_sha256": "0" * 64,
            "smoke": True,
            "seeds": [0],
            "arms": ["F0-Route"],
            "platform_signature": {"gpu_name": "CPU", "torch_version": "test", "torch_num_threads": 1, "dtype": "fp32"},
            "arm_summaries": {"F0-Route": sum_fr},
            "paired_comparisons": {"empty": pair_empty},
            "interaction_effect": inter_pos,
            "additive_identity_check": add_ok,
            "d0_holdout_diagnostics": None,
        }
        md = render_exp05_markdown(fake_rep)
        self.assertIn("75.00 ± 0.00", md)
        self.assertNotIn("7500.00", md)
        self.assertIn("缺失", md)

        bad_rep = copy.deepcopy(fake_rep)
        bad_rep["arm_summaries"]["F0-Route"]["by_scene"]["iid_confirm_320"]["metrics"]["cf_sr"]["mean"] = 7500.0
        with self.assertRaises(RuntimeError):
            render_exp05_markdown(bad_rep)


class TestExp05SimulatedSmokeMigrationAndRecovery(unittest.TestCase):
    """端到端模拟输入迁移、D0 真实二划分验证、15 点峰值冒烟、抗错缓存、Drive 断线恢复与血缘校验。"""

    def test_d0_split_temp_calib_tamper_and_drive_resync(self) -> None:
        from experiments.coevo_benchmark.train_detreg import (
            fit_detreg_temperature_from_logits,
            reconstruct_and_verify_d0_splits,
            run_detreg_temp_calibration,
        )

        # 温度平局取小校验
        tied = fit_detreg_temperature_from_logits(torch.zeros(10), torch.tensor([0.0, 1.0] * 5))
        self.assertAlmostEqual(tied["best_temperature"], 0.5, places=6)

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
        d0_p = sim_root / "Results/coevo_experiments/fair_v2/datasets/d0_nominal_24k.npz"
        sp_p = sim_root / "Results/coevo_experiments/colab/exp03_p0_9427dd49/d0_f0_splits.json"
        f0_p = sim_root / "Results/coevo_experiments/fair_v2/models/r0/coevo_cfm.pt"
        if not (d0_p.is_file() and sp_p.is_file() and f0_p.is_file()):
            self.skipTest("缺少模拟输入包中的 D0/splits/F0（clean clone 跳过）")

        # 1) 真实全量 D0 二划分与 485/4,365 计数及归一化误差 <= 1e-6 严格校验
        sb = reconstruct_and_verify_d0_splits(d0_p, sp_p, f0_p, smoke=False)
        self.assertLessEqual(sb["max_norm_abs_err"], 1e-6)
        self.assertEqual(sb["meta"]["counts"]["temp_calib_rows"], 2191)
        self.assertEqual(sb["meta"]["counts"]["temp_calib_collisions"], 64)
        self.assertEqual(sb["meta"]["counts"]["temp_train_rows"], 19500)
        self.assertEqual(sb["meta"]["counts"]["formal_train_rows"], 21691)
        self.assertEqual(sb["meta"]["counts"]["holdout_rows"], 2309)

        # 2) smoke 下验证 batch_size 变更拒绝、sidecar 篡改拒绝与 Drive 缺失自动补同步
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            st_dir = td_p / "temp_calib"
            dr_dir = td_p / "drive_temp_calib"
            code_sha = {"dummy": "abc"}
            res = run_detreg_temp_calibration(
                d0_npz_path=d0_p,
                splits_json_path=sp_p,
                f0_ckpt_path=f0_p,
                stage_dir=st_dir,
                manifest_sha="m" * 64,
                code_sha=code_sha,
                device="cpu",
                epochs=1,
                batch_size=256,
                smoke=True,
                resume=False,
                drive_stage_dir=None,  # 模拟首次 Drive 同步未完成
            )
            self.assertFalse((dr_dir / "_SYNC_DONE.json").exists())

            # resume 传入 drive_stage_dir 时，必须补齐缺失的 Drive 同步
            run_detreg_temp_calibration(
                d0_npz_path=d0_p,
                splits_json_path=sp_p,
                f0_ckpt_path=f0_p,
                stage_dir=st_dir,
                manifest_sha="m" * 64,
                code_sha=code_sha,
                device="cpu",
                epochs=1,
                batch_size=256,
                smoke=True,
                resume=True,
                drive_stage_dir=dr_dir,
            )
            self.assertTrue((dr_dir / "_SYNC_DONE.json").is_file())

            # resume 改 batch_size 256 -> 128 必须拒绝
            with self.assertRaises(RuntimeError):
                run_detreg_temp_calibration(
                    d0_npz_path=d0_p,
                    splits_json_path=sp_p,
                    f0_ckpt_path=f0_p,
                    stage_dir=st_dir,
                    manifest_sha="m" * 64,
                    code_sha=code_sha,
                    device="cpu",
                    epochs=1,
                    batch_size=128,
                    smoke=True,
                    resume=True,
                )

            # 篡改 temp_calib_done.json 温度而不改 .sha256 必须拒绝
            done_p = st_dir / "temp_calib_done.json"
            tampered = json.loads(done_p.read_text(encoding="utf-8"))
            tampered["calibration"]["best_temperature"] = 3.25
            done_p.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_detreg_temp_calibration(
                    d0_npz_path=d0_p,
                    splits_json_path=sp_p,
                    f0_ckpt_path=f0_p,
                    stage_dir=st_dir,
                    manifest_sha="m" * 64,
                    code_sha=code_sha,
                    device="cpu",
                    epochs=1,
                    batch_size=256,
                    smoke=True,
                    resume=True,
                )

    def test_end_to_end_smoke_anti_stale_cache_and_drive_disconnect_recovery(self) -> None:
        import shutil as _shutil
        from experiments.coevo_benchmark.eval_ablation_suite import (
            evaluate_arm_seed,
            load_verified_arm_eval_readonly,
        )
        from experiments.coevo_benchmark.run_exp05_capflow_caproute import (
            EXP05_ARMS,
            run_exp05,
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
        sim_manifest = Path(
            os.environ.get(
                "EXP05_SIM_INPUT_MANIFEST",
                str(
                    project_path(
                        "Results/coevo_experiments/exp05_t4_review/coevo_exp05_capflow_caproute_inputs_v1/input_manifest.json"
                    )
                ),
            )
        )
        if not (sim_root.is_dir() and sim_manifest.is_file()):
            self.skipTest("缺少模拟输入包与 input_manifest.json（clean clone 跳过）")

        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_root = td_p / "sim_local_run"
            drive_root = td_p / "sim_drive_run"

            # 1) 全流程 6 组 × seed 0 隔离冒烟（含 15 点最大规模场景 + 顺序独立子进程 + Drive 同步）
            rep = run_exp05(
                mode="smoke",
                input_root=sim_root,
                input_manifest=sim_manifest,
                output_root=out_root,
                drive_root=drive_root,
                run_id="smoke_e2e_test",
                seeds=[0],
                arms=list(EXP05_ARMS),
                device=dev_str,
                detreg_epochs=1,
                detreg_batch_size=256,
                smoke=True,
                resume=False,
            )
            self.assertEqual(rep["coverage"]["num_arm_seed_units"], 6)
            self.assertTrue(rep["smoke_verified"]["max_scale_15_verified"])
            self.assertTrue(rep["additive_identity_check"]["iid_confirm_320"]["passed"])
            self.assertTrue((out_root / "smoke_verified.json").is_file())
            self.assertTrue((drive_root / "reports" / "_SYNC_DONE.json").is_file())

            # 2) 抗错缓存验收（跨行 V->F0、跨列 Route->Greedy、篡改 batch_done、篡改 eval_meta.decision_config）
            f0_dir = out_root / "eval" / "F0-Route" / "seed_0"
            v_dir = out_root / "eval" / "V-Route" / "seed_0"
            vg_dir = out_root / "eval" / "V-Greedy" / "seed_0"
            backup_f0 = td_p / "backup_f0"
            _shutil.copytree(f0_dir, backup_f0)

            # 跨行：把 V-Route 缓存冒充 F0-Route，aggregate 必须硬拒绝
            _shutil.rmtree(f0_dir)
            _shutil.copytree(v_dir, f0_dir)
            with self.assertRaises(RuntimeError):
                run_exp05(
                    mode="aggregate",
                    input_root=sim_root,
                    input_manifest=sim_manifest,
                    output_root=out_root,
                    seeds=[0],
                    arms=list(EXP05_ARMS),
                    smoke=True,
                )
            _shutil.rmtree(f0_dir)
            _shutil.copytree(backup_f0, f0_dir)

            # 跨列：把 V-Route 缓存冒充 V-Greedy，aggregate 必须硬拒绝
            backup_vg = td_p / "backup_vg"
            _shutil.copytree(vg_dir, backup_vg)
            _shutil.rmtree(vg_dir)
            _shutil.copytree(v_dir, vg_dir)
            with self.assertRaises(RuntimeError):
                run_exp05(
                    mode="aggregate",
                    input_root=sim_root,
                    input_manifest=sim_manifest,
                    output_root=out_root,
                    seeds=[0],
                    arms=list(EXP05_ARMS),
                    smoke=True,
                )
            _shutil.rmtree(vg_dir)
            _shutil.copytree(backup_vg, vg_dir)

            # 篡改 iid batch_done.extra_binding.arm -> 整臂 resume 与 aggregate 都必须硬拒绝
            bd_p = v_dir / "iid_confirm_320" / "batch_done.json"
            orig_bd = bd_p.read_text(encoding="utf-8")
            bad_bd = json.loads(orig_bd)
            bad_bd["extra_binding"]["arm"] = "F0-Route"
            bd_p.write_text(json.dumps(bad_bd), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_exp05(
                    mode="eval_unit",
                    single_arm="V-Route",
                    single_seed=0,
                    input_root=sim_root,
                    input_manifest=sim_manifest,
                    output_root=out_root,
                    run_id="smoke_e2e_test",
                    seeds=[0],
                    arms=list(EXP05_ARMS),
                    device=dev_str,
                    smoke=True,
                    resume=True,
                )
            bd_p.write_text(orig_bd, encoding="utf-8")

            # 篡改 eval_meta.decision_config.planner_mode -> 必须硬拒绝
            em_p = v_dir / "eval_meta.json"
            orig_em = em_p.read_text(encoding="utf-8")
            bad_em = json.loads(orig_em)
            bad_em["decision_config"]["planner_mode"] = "greedy_cap"
            em_p.write_text(json.dumps(bad_em), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_exp05(
                    mode="aggregate",
                    input_root=sim_root,
                    input_manifest=sim_manifest,
                    output_root=out_root,
                    seeds=[0],
                    arms=list(EXP05_ARMS),
                    smoke=True,
                )
            em_p.write_text(orig_em, encoding="utf-8")

            # 跨种子：把 V-Route/seed_0 缓存冒充 V-Route/seed_1，load_verified_arm_eval_readonly 必须硬拒绝
            from experiments.coevo_benchmark.run_exp05_capflow_caproute import (
                _verify_prerequisite_smoke,
                collect_code_sha256,
                collect_git_info,
            )
            mf_obj = json.loads((out_root / "manifests" / "exp05_manifest.json").read_text(encoding="utf-8"))
            mf_sha = (out_root / "manifests" / "exp05_manifest.sha256").read_text(encoding="utf-8").strip().split()[0]
            em_v = json.loads((v_dir / "eval_meta.json").read_text(encoding="utf-8"))
            cross_seed_dir = out_root / "eval" / "V-Route" / "seed_1"
            _shutil.copytree(v_dir, cross_seed_dir)
            try:
                bad_eb = copy.deepcopy(em_v["extra_binding"])
                bad_eb["seed"] = 1
                with self.assertRaises(RuntimeError):
                    load_verified_arm_eval_readonly(
                        arm_name="V-Route",
                        seed=1,
                        eval_dir=cross_seed_dir,
                        expected_manifest_sha=mf_sha,
                        expected_controller_sha=em_v["controller_ckpt_sha256"],
                        expected_capability_sha=em_v["capability_ckpt_sha256"],
                        scene_bindings={
                            "iid_confirm_320": {
                                "path": str(out_root / "_smoke_scenes" / "smoke_iid.json"),
                                "sha256": mf_obj["data_sha256"]["iid_confirm_320"],
                                "num_cases": 3,
                                "expected_keys": [],
                            },
                            "continual_dynamic": {
                                "tracks": [],
                                "total_cases": 4,
                                "expected_keys": [],
                                "expected_track_by_key": {},
                            },
                        },
                        expected_extra_binding=bad_eb,
                    )
            finally:
                _shutil.rmtree(cross_seed_dir, ignore_errors=True)

            # 篡改 d0_holdout_diag_done.json 血缘字段 -> aggregate 必须硬拒绝
            hd_p = out_root / "detreg" / "d0_holdout_diag" / "d0_holdout_diag_done.json"
            orig_hd = hd_p.read_text(encoding="utf-8")
            bad_hd = json.loads(orig_hd)
            bad_hd["detreg_ckpt_sha256"] = "0" * 64
            hd_p.write_text(json.dumps(bad_hd), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_exp05(
                    mode="aggregate",
                    input_root=sim_root,
                    input_manifest=sim_manifest,
                    output_root=out_root,
                    seeds=[0],
                    arms=list(EXP05_ARMS),
                    smoke=True,
                )
            hd_p.write_text(orig_hd, encoding="utf-8")

            # 前置冒烟核验：合法通过，篡改 git_head / smoke_verified.json 均拒绝
            cur_code = collect_code_sha256()
            cur_git = collect_git_info(require_clean_formal=False)
            sv_ok = _verify_prerequisite_smoke(
                out_root,
                expected_code_sha=cur_code,
                expected_git_head=cur_git.get("head"),
                expected_input_manifest_sha=mf_obj["input_bundle"]["input_manifest_sha256"],
                platform_fp=mf_obj["platform_fingerprint"],
            )
            self.assertTrue(sv_ok["max_scale_15_verified"])
            with self.assertRaises(RuntimeError):
                _verify_prerequisite_smoke(
                    out_root,
                    expected_code_sha=cur_code,
                    expected_git_head="f" * 40,
                    expected_input_manifest_sha=mf_obj["input_bundle"]["input_manifest_sha256"],
                    platform_fp=mf_obj["platform_fingerprint"],
                )
            sv_p = out_root / "smoke_verified.json"
            orig_sv = sv_p.read_text(encoding="utf-8")
            sv_p.write_text(orig_sv + " ", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                _verify_prerequisite_smoke(
                    out_root,
                    expected_code_sha=cur_code,
                    expected_git_head=cur_git.get("head"),
                    expected_input_manifest_sha=mf_obj["input_bundle"]["input_manifest_sha256"],
                    platform_fp=mf_obj["platform_fingerprint"],
                )
            sv_p.write_text(orig_sv, encoding="utf-8")

            # 3) 模拟断线/实例清空后的 Drive 恢复（整目录删除本地 out_root 后凭 drive_root 完整恢复并续跑聚合）
            _shutil.rmtree(out_root)
            out_root.mkdir()
            rep2 = run_exp05(
                mode="smoke",
                input_root=sim_root,
                input_manifest=sim_manifest,
                output_root=out_root,
                drive_root=drive_root,
                run_id="smoke_e2e_test",
                seeds=[0],
                arms=list(EXP05_ARMS),
                device=dev_str,
                detreg_epochs=1,
                detreg_batch_size=256,
                smoke=True,
                resume=True,
            )
            self.assertEqual(
                rep["arm_summaries"]["V-Route"]["by_scene"]["iid_confirm_320"]["metrics"]["cf_sr"]["mean"],
                rep2["arm_summaries"]["V-Route"]["by_scene"]["iid_confirm_320"]["metrics"]["cf_sr"]["mean"],
            )

    def test_parallel_eval_workers_bit_identical_to_serial_and_smoke_concurrency_gate(self) -> None:
        from experiments.coevo_benchmark.run_exp05_capflow_caproute import (
            EXP05_ARMS,
            EXP05_SEEDS,
            _enforce_formal_cli_contracts,
            _verify_prerequisite_smoke,
            collect_code_sha256,
            collect_git_info,
            run_exp05,
        )

        # 1) 非法 --eval-workers 范围必须拒绝
        for bad_w in (0, -1, 9):
            with self.assertRaises(ValueError):
                _enforce_formal_cli_contracts(
                    mode="smoke", smoke=True, resume=False, seeds=[0], arms=list(EXP05_ARMS),
                    detreg_epochs=1, detreg_batch_size=256, input_manifest=None,
                    expected_input_manifest_sha=None, expected_git_sha=None,
                    drive_root=None, verified_smoke_dir=None, eval_workers=bad_w,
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
        sim_manifest = Path(
            os.environ.get(
                "EXP05_SIM_INPUT_MANIFEST",
                str(
                    project_path(
                        "Results/coevo_experiments/exp05_t4_review/coevo_exp05_capflow_caproute_inputs_v1/input_manifest.json"
                    )
                ),
            )
        )
        if not (sim_root.is_dir() and sim_manifest.is_file()):
            self.skipTest("缺少模拟输入包与 input_manifest.json（clean clone 跳过）")

        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_serial = td_p / "serial_run"
            out_parallel = td_p / "parallel_run"
            dr_parallel = td_p / "parallel_drive"

            rep_s = run_exp05(
                mode="smoke",
                input_root=sim_root,
                input_manifest=sim_manifest,
                output_root=out_serial,
                run_id="parity_serial",
                seeds=[0],
                arms=list(EXP05_ARMS),
                device=dev_str,
                detreg_epochs=1,
                detreg_batch_size=256,
                smoke=True,
                eval_workers=1,
            )

            # 1b) 负例：串行 smoke 完成后用 --resume --eval-workers 4 并发读缓存，
            #     严禁把 verified_eval_workers 升为 4，且严禁覆写原评估 resource_summary.json / smoke_verified.json
            from experiments.coevo_benchmark.input_migration import sha256_file as _sha256_file

            orig_sv_p = out_serial / "smoke_verified.json"
            orig_sv_sha = _sha256_file(orig_sv_p)
            orig_res_shas = {
                arm: _sha256_file(out_serial / "eval" / arm / "seed_0" / "resource_summary.json")
                for arm in EXP05_ARMS
            }
            self.assertEqual(int(rep_s["smoke_verified"]["verified_eval_workers"]), 1)

            rep_s_cache4 = run_exp05(
                mode="smoke",
                input_root=sim_root,
                input_manifest=sim_manifest,
                output_root=out_serial,
                run_id="parity_serial",
                seeds=[0],
                arms=list(EXP05_ARMS),
                device=dev_str,
                detreg_epochs=1,
                detreg_batch_size=256,
                smoke=True,
                resume=True,
                eval_workers=4,
            )
            self.assertEqual(int(rep_s_cache4["smoke_verified"]["verified_eval_workers"]), 1)
            self.assertEqual(_sha256_file(orig_sv_p), orig_sv_sha)
            for arm in EXP05_ARMS:
                self.assertEqual(
                    _sha256_file(out_serial / "eval" / arm / "seed_0" / "resource_summary.json"),
                    orig_res_shas[arm],
                    f"纯缓存恢复不得覆写原评估资源记录：{arm}",
                )

            # 即使删掉旧 smoke_verified.json 后再 4 路缓存恢复，基于原真实计算区间扫描线仍只能授予 verified_eval_workers=1
            orig_sv_p.unlink()
            (out_serial / "smoke_verified.sha256").unlink()
            rep_s_rebuild4 = run_exp05(
                mode="smoke",
                input_root=sim_root,
                input_manifest=sim_manifest,
                output_root=out_serial,
                run_id="parity_serial",
                seeds=[0],
                arms=list(EXP05_ARMS),
                device=dev_str,
                detreg_epochs=1,
                detreg_batch_size=256,
                smoke=True,
                resume=True,
                eval_workers=4,
            )
            self.assertEqual(int(rep_s_rebuild4["smoke_verified"]["verified_eval_workers"]), 1)
            mf_s = json.loads((out_serial / "manifests" / "exp05_manifest.json").read_text(encoding="utf-8"))
            with self.assertRaises(RuntimeError):
                _verify_prerequisite_smoke(
                    out_serial,
                    expected_code_sha=collect_code_sha256(),
                    expected_git_head=collect_git_info(require_clean_formal=False).get("head"),
                    expected_input_manifest_sha=mf_s["input_bundle"]["input_manifest_sha256"],
                    platform_fp=mf_s["platform_fingerprint"],
                    requested_eval_workers=4,
                )

            rep_p = run_exp05(
                mode="smoke",
                input_root=sim_root,
                input_manifest=sim_manifest,
                output_root=out_parallel,
                drive_root=dr_parallel,
                run_id="parity_parallel",
                seeds=[0],
                arms=list(EXP05_ARMS),
                device=dev_str,
                detreg_epochs=1,
                detreg_batch_size=256,
                smoke=True,
                eval_workers=3,
            )

            # 2) 所有物理、安全、能耗、首跳与逐决策候选在串行 vs 并行下必须逐航次比特等价（仅排除墙钟计时项）
            phys_keys = ("cf_sr", "sr", "cr", "par", "dmg", "pl", "pt", "ec", "sm", "all_infeasible_decision_rate_pct")
            for arm in EXP05_ARMS:
                for sc in ("iid_confirm_320", "continual_dynamic", "scale_dynamic_15"):
                    ms = rep_s["arm_summaries"][arm]["by_scene"][sc]["metrics"]
                    mp = rep_p["arm_summaries"][arm]["by_scene"][sc]["metrics"]
                    for k in phys_keys:
                        self.assertEqual(ms.get(k), mp.get(k), f"串并行汇总物理指标不一致：{arm}/{sc}/{k}")
                for sub_rel in ("iid_confirm_320/episodes.json", "continual_dynamic/episodes.json"):
                    eps_s = json.loads((out_serial / "eval" / arm / "seed_0" / sub_rel).read_text(encoding="utf-8"))
                    eps_p = json.loads((out_parallel / "eval" / arm / "seed_0" / sub_rel).read_text(encoding="utf-8"))
                    self.assertEqual(len(eps_s), len(eps_p))
                    for rs, rp in zip(eps_s, eps_p):
                        for ek in ("case_id", "seed", "success", "collision", "damage", "path_length", "elapsed_time", "energy_proxy", "path_smoothness", "termination_reason"):
                            self.assertEqual(rs.get(ek), rp.get(ek), f"串并行逐航次不一致：{arm}/{sub_rel}/{ek}")
                        ts = (rs.get("decision") or {}).get("trace") or []
                        tp = (rp.get("decision") or {}).get("trace") or []
                        self.assertEqual(len(ts), len(tp))
                        for ds, dp in zip(ts, tp):
                            for dk in ("chosen", "remaining", "planned_tour", "all_candidates_infeasible", "candidates"):
                                self.assertEqual(ds.get(dk), dp.get(dk), f"串并行逐决策不一致：{arm}/{sub_rel}/{dk}")
            for pid in rep_s["paired_comparisons"]:
                for sc in ("iid_confirm_320", "continual_dynamic"):
                    ps = rep_s["paired_comparisons"][pid]["by_scene"][sc]
                    pp = rep_p["paired_comparisons"][pid]["by_scene"][sc]
                    self.assertEqual(ps["fail_to_cf_success_total"], pp["fail_to_cf_success_total"])
                    self.assertEqual(ps["cf_success_to_fail_total"], pp["cf_success_to_fail_total"])
                    self.assertEqual(ps["first_hop_change_rate_pct"], pp["first_hop_change_rate_pct"])
                    self.assertEqual(ps["common_success_pl_delta"], pp["common_success_pl_delta"])
                    self.assertEqual(ps["common_success_ec_delta"], pp["common_success_ec_delta"])

            # 3) 核验并发记录与 formal_eval_workers <= verified_eval_workers 前置门禁
            sv_p = rep_p["smoke_verified"]
            self.assertGreaterEqual(int(sv_p["observed_max_concurrent_workers"]), 2)
            self.assertGreaterEqual(int(sv_p["verified_eval_workers"]), 2)
            self.assertGreater(float(sv_p["overall_resource_peaks"]["peak_concurrent_total_rss_mib"]), 0.0)
            mf_p = json.loads((out_parallel / "manifests" / "exp05_manifest.json").read_text(encoding="utf-8"))
            cur_code = collect_code_sha256()
            cur_git = collect_git_info(require_clean_formal=False)
            _verify_prerequisite_smoke(
                out_parallel,
                expected_code_sha=cur_code,
                expected_git_head=cur_git.get("head"),
                expected_input_manifest_sha=mf_p["input_bundle"]["input_manifest_sha256"],
                platform_fp=mf_p["platform_fingerprint"],
                requested_eval_workers=int(sv_p["verified_eval_workers"]),
            )
            with self.assertRaises(RuntimeError):
                _verify_prerequisite_smoke(
                    out_parallel,
                    expected_code_sha=cur_code,
                    expected_git_head=cur_git.get("head"),
                    expected_input_manifest_sha=mf_p["input_bundle"]["input_manifest_sha256"],
                    platform_fp=mf_p["platform_fingerprint"],
                    requested_eval_workers=int(sv_p["verified_eval_workers"]) + 1,
                )


if __name__ == "__main__":
    unittest.main()
