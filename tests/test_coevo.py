"""CoEvoPatrol 核心模块回归与物理辨识单元测试。"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Baseline.TD3.agent import Agent as TD3Agent
from Baseline.TD3.networks import Actor as TD3Actor
from Decision import make_selector, resolve_config
from Decision.coevo.features import (
    CORRIDOR_MAX_OBSTACLES,
    EGO_FEAT_DIM,
    OBS_FEAT_DIM,
    _flow_trend_from_history,
    decode_arrival_local_to_world,
    decode_local_trajectory_to_world,
    encode_leg_trajectory_local,
    extract_context_leg_batch,
)
from Decision.coevo.micro_dream import MicroDreamImaginer, _encode_micro_obs, _step_micro_physics
from Decision.coevo.models import JointFlowMatchingCapability, ProbabilisticCapabilityEnsemble
from Decision.coevo.nearfield_gpu import (
    apply_compensator_batch_np,
    build_sigma_point_stress_batch,
    compute_hold_substeps,
    rollout_nearfield_stress,
)
from Decision.coevo.safety_shield import CausalPredictiveSafetyShield
from Decision.coevo.sysid import CausalNearfieldTelemetry, CoEvoOnlineAgent, MicroDreamCompensator, OnlineWAMVSysID, simulate_wamv_step
from Decision.coevo.tour_solver import compute_planning_regret, solve_open_tsp, solve_open_tsp_all_first_hops
from Env.domain_evolution import make_dynamic_ood_spec
from Env.env import USVEnv
from Env.rewards import resolve_learning_reward
from evaluator import _run_episode, evaluate_suite
from experiments.coevo_benchmark.eval_coevo import (
    DeploymentDreamContinualAgent,
    ReadOnlyTelemetryAgent,
    ShieldedControlAgent,
    bind_runtime_to_selector,
    bind_sysid_to_selector,
    make_coevo_decision_config,
)
from experiments.coevo_benchmark.run_step2b_holdout import (
    FAMILY_ALPHA_CI,
    FAMILY_ALPHA_ZERO,
    _summarize_arm_pair,
    classify_paired_verdict,
    clopper_pearson_ci,
    generate_and_freeze_holdout_suites,
    holm_bonferroni_adjust,
    mcnemar_exact,
    paired_diff_exact_cp_ci,
    sha256_file,
    verify_holdout_manifest,
)
from experiments.coevo_benchmark.run_step3a_orthogonal import (
    _evaluate_one_arm,
    collect_runtime_env_fingerprint,
    compute_interaction_did,
    generate_and_freeze_step3a_manifest,
    paired_bootstrap_ci,
    stratified_paired_bootstrap_ci,
    summarize_three_axis_timing,
    verify_step3a_manifest,
)
from experiments.coevo_benchmark.run_step3b_capability_probe import (
    _analyze_probe_snapshots,
    _run_forked_single_leg,
    _solve_first_hop_with_prod_tie,
    decompose_immediate_edge_scores,
    generate_and_freeze_step3b_manifest,
    run_step3b_capability_probe,
    verify_step3b_manifest,
)
from experiments.coevo_benchmark.run_step4_confirmation import (
    _evaluate_one_confirm_arm,
    analyze_step4_confirmation_results,
    generate_and_freeze_step4_manifest,
    run_step4_confirmation_benchmark,
    verify_step4_manifest,
)
from experiments.coevo_benchmark.run_phase1_diagnostics import (
    _build_phase1a_agent_and_dec,
    _extract_first_obs_impact_event,
    _match_obs_to_true_obstacles_1to1,
    _select_causal_snapshot_not_after,
    _select_last_decision_before_impact,
    _summarize_fan_headroom,
    _verify_forensic_replay_parity,
    generate_and_freeze_phase1a_manifest,
    run_phase1a_diagnostics,
    verify_phase1a_manifest,
)
from experiments.coevo_benchmark.run_phase1_ecs_control import (
    build_phase1b_train_config,
    generate_and_freeze_phase1b_manifest,
    run_phase1b_ecs_control,
    verify_phase1b_manifest,
)
from Decision.coevo.closedloop_adapter import (
    ClosedLoopResidualHead,
    fit_closedloop_global_calibrator,
    predict_cfm_with_adapter,
    save_closedloop_adapter,
)
from experiments.coevo_benchmark.run_phase2a_coevolution import (
    compute_leg_substep_clearance_metrics,
    compute_leg_stress_target,
    generate_and_freeze_phase2a_manifest,
    run_phase2a_coevolution,
    verify_phase2a_manifest,
)
from experiments.coevo_benchmark.run_coevolution import (
    _td3_update_trust_region,
    build_exact_full_scene_replay_env,
    compute_obstacle_safety_weights,
)
from experiments.coevo_benchmark.train_capability import (
    _average_precision_tie_safe,
    _binary_auroc,
    _fit_temperature,
    _fnr_at_target_fpr,
    _load_and_prepare_dataset,
    _load_and_prepare_splits,
    evaluate_capability_offline,
)
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import build_env, create_encoder, json_value


class TestCoEvoCore(unittest.TestCase):
    def test_features_and_trajectory_roundtrip(self):
        cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=100)
        env = build_env(cfg, "closed")
        try:
            env.reset(seed=500001)
            ctx = env.decision_context()
            pos = ctx["position"]
            pairs = [(pos, ctx["waypoints"][i], True) for i in range(4)]
            egos, obs_b, mask_b = extract_context_leg_batch(ctx, pairs)
            self.assertEqual(egos.shape, (4, EGO_FEAT_DIM))
            self.assertEqual(obs_b.shape, (4, CORRIDOR_MAX_OBSTACLES, OBS_FEAT_DIM))
            self.assertEqual(mask_b.shape, (4, CORRIDOR_MAX_OBSTACLES))
            self.assertTrue(np.all(np.isfinite(egos)))
            self.assertTrue(np.all(np.isfinite(obs_b)))

            # 轨迹往返编解码精度检验
            p0 = np.array([10.0, 20.0])
            pt = np.array([70.0, 90.0])
            t = np.linspace(0.0, 1.0, 50)
            traj = np.stack([p0[0] + 60.0 * t, p0[1] + 70.0 * t + 8.0 * np.sin(math.pi * t)], axis=-1)
            loc = encode_leg_trajectory_local(traj, p0, pt)
            rec = decode_local_trajectory_to_world(loc, p0, pt)
            self.assertEqual(rec.shape, (16, 2))
            self.assertLess(float(np.linalg.norm(rec[0] - p0)), 1e-4)
            self.assertLess(float(np.linalg.norm(rec[-1] - pt)), 1e-4)
        finally:
            env.close()

    def test_tour_solver_exact_and_heuristic(self):
        rng = np.random.default_rng(7)
        pts = rng.uniform(0.0, 200.0, size=(8, 2))
        mat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        order_dp, cost_dp = solve_open_tsp(mat, exact_limit=10)
        order_h, cost_h = solve_open_tsp(mat, exact_limit=0)
        self.assertEqual(sorted(order_dp), [1, 2, 3, 4, 5, 6])
        self.assertEqual(sorted(order_h), [1, 2, 3, 4, 5, 6])
        self.assertLessEqual(cost_dp, cost_h + 1e-6)
        self.assertLess(abs(cost_h - cost_dp) / max(cost_dp, 1e-6), 0.05)

        # 遗憾计算检验
        mat_risk = mat.copy()
        mat_risk[0, order_dp[0]] += 50.0
        pcoll = np.zeros_like(mat)
        pcoll[0, order_dp[0]] = 0.45
        reg = compute_planning_regret(mat_risk, mat, pcoll)
        self.assertGreater(reg["regret"], 0.0)

    def test_sysid_identifies_asymmetric_thruster_fault(self):
        cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=200)
        evo = make_dynamic_ood_spec("asymmetric_thruster_fault", rng=np.random.default_rng(11))
        # 从 t=0 就激活不对称故障以快速验证收敛速度
        evo["stages"] = [[0.0, 1.0]]
        cfg["env"]["domain_evolution"] = evo
        env = build_env(cfg, "closed")
        sysid = OnlineWAMVSysID()
        comp = MicroDreamCompensator()
        try:
            obs, _ = env.reset(seed=500002)
            for step in range(30):
                prev_obs = obs
                # 给一点交替转向激励以便区分左右推力
                act = np.array([0.8, 0.6 if step % 4 < 2 else 0.9], dtype=np.float32)
                obs, _, term, trunc, info = env.step(act)
                sysid.update(prev_obs, act, obs, info)
                if term or trunc:
                    break
            st = sysid.get_state()
            # 真实 left_thruster_drop=0.38 -> eta_L=0.62, right_thruster_drop=0.06 -> eta_R=0.94
            self.assertLess(st["eta_left"], 0.78)
            self.assertGreater(st["eta_right"], 0.80)
            self.assertLess(st["eta_left"], st["eta_right"] - 0.12)

            # 补偿器应明显提高左侧目标推力或降低右侧推力以消除偏航失衡
            c_act = comp.compensate(np.array([0.5, 0.5], dtype=np.float32), obs, st)
            self.assertGreater(float(c_act[0]), float(c_act[1]) - 0.05)
        finally:
            env.close()

    def test_causal_obstacle_tracker_rejects_spikes_and_preserves_nominal(self):
        sysid = OnlineWAMVSysID()
        # 构造两帧正常运动障碍（标称位移 0.25 m，噪差 < 0.05 m）-> 应 100% 透传
        obs0 = {
            "ego": np.array([50.0, 50.0, 0.0, 1.0, 2.0, 0.0, 0.0, 500.0, 500.0], dtype=np.float32),
            "obstacles": np.array([[10.0, 0.0, 0.4, 0.0, 4.0], [0, 0, 0, 0, 0]], dtype=np.float32),
            "obstacle_mask": np.array([1, 0], dtype=np.int8),
        }
        obs1 = {
            "ego": np.array([51.0, 50.0, 0.0, 1.0, 2.0, 0.0, 0.0, 500.0, 500.0], dtype=np.float32),
            "obstacles": np.array([[9.22, 0.02, 0.42, -0.01, 4.0], [0, 0, 0, 0, 0]], dtype=np.float32),
            "obstacle_mask": np.array([1, 0], dtype=np.int8),
        }
        out0 = sysid.filter_obstacle_spikes(obs0)
        out1 = sysid.filter_obstacle_spikes(obs1)
        self.assertIs(out0, obs0)
        self.assertIs(out1, obs1)

        # 第 3 帧注入 3.5 m 传感器异常跳变 -> 应被纯因果运动学外推彻底拦截
        obs_spike = {
            "ego": np.array([52.0, 50.0, 0.0, 1.0, 2.0, 0.0, 0.0, 500.0, 500.0], dtype=np.float32),
            "obstacles": np.array([[4.90, 2.80, 1.40, -1.10, 4.0], [0, 0, 0, 0, 0]], dtype=np.float32),
            "obstacle_mask": np.array([1, 0], dtype=np.int8),
        }
        out_f = sysid.filter_obstacle_spikes(obs_spike)
        self.assertIsNot(out_f, obs_spike)
        # 预测世界位置约为 (60.22 + 0.41*0.5, 50.02) -> 相对艇体 (8.425, 0.02)
        self.assertLess(abs(float(out_f["obstacles"][0, 0]) - 8.425), 0.15)
        self.assertLess(abs(float(out_f["obstacles"][0, 1])), 0.15)

    def test_route_a_and_b_forward_and_selector_factory(self):
        B = 8
        ego = torch.randn(B, EGO_FEAT_DIM)
        obs = torch.randn(B, CORRIDOR_MAX_OBSTACLES, OBS_FEAT_DIM)
        mask = torch.ones(B, CORRIDOR_MAX_OBSTACLES)
        mask[0, :] = 0.0  # 测试全空掩码不产生 NaN

        for mtype, cls in (
            ("coevo_ensemble", ProbabilisticCapabilityEnsemble),
            ("coevo_cfm", JointFlowMatchingCapability),
        ):
            model = cls()
            out = model.predict(ego, obs, mask)
            for k in ("cost_mean", "cost_ucb", "p_coll_mean", "p_coll_ucb", "dmg_ucb"):
                self.assertTrue(torch.all(torch.isfinite(out[k])), f"{mtype}.{k} non-finite")

            # 保存临时模型并通过 Decision.make_selector 加载执行一次完整选点
            with tempfile.TemporaryDirectory() as td:
                mp = Path(td) / f"{mtype}.pt"
                torch.save(
                    {
                        "model_type": mtype,
                        "arch": {},
                        "norm_stats": {"cost_mean": [50, 25, 30000, 1, 1], "cost_std": [30, 15, 20000, 1, 1]},
                        "state_dict": model.state_dict(),
                    },
                    mp,
                )
                cfg = resolve_config({"strategy": mtype, "model_path": str(mp), "device": "cpu"})
                sel = make_selector(cfg)
                env_cfg = make_dynamic_patrol_task(num_waypoints=5, max_steps=60)
                env = build_env(env_cfg, "closed")
                try:
                    env.target_selector = sel
                    env.reset(seed=500003)
                    chosen = sel(env.decision_context())
                    self.assertIn(chosen, list(range(5)))
                    self.assertGreaterEqual(sel.summary()["decision_count"], 1)
                finally:
                    env.close()

    def test_flow_history_4col_constant_current(self):
        # 复现审查第 1 项：[x, y, u, v] 四列恒定海流历史必须返回零趋势与零波动，不能把船位当流速
        xs = np.linspace(5.0, 120.0, 20, dtype=np.float32)
        ys = np.linspace(5.0, 95.0, 20, dtype=np.float32)
        us = np.full(20, 0.42, dtype=np.float32)
        vs = np.full(20, -0.31, dtype=np.float32)
        fh = np.stack([xs, ys, us, vs], axis=-1)
        ft = np.linspace(0.0, 95.0, 20, dtype=np.float32)
        du, vol = _flow_trend_from_history(np.array([0.42, -0.31]), fh, ft)
        self.assertLess(float(np.linalg.norm(du)), 1e-6)
        self.assertLess(vol, 1e-6)

        # 线性增大流速：10s 内 u 变化 +0.20 m/s
        us_ramp = 0.2 + 0.02 * ft
        fh_ramp = np.stack([xs, ys, us_ramp, vs], axis=-1)
        du_r, vol_r = _flow_trend_from_history(np.array([float(us_ramp[-1]), -0.31]), fh_ramp, ft)
        self.assertAlmostEqual(float(du_r[0]), 0.20, places=3)
        self.assertLess(abs(float(du_r[1])), 1e-5)
        self.assertGreater(vol_r, 0.0)

    def test_full_scene_replay_preserves_exact_obstacle_trajectories(self):
        # 核验纯全任务场景回放保持完整 8 点闭环且在 t=60/120/240s 的全部障碍物位置逐毫米一致
        cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=600)
        orig_env = build_env(cfg, "closed")
        try:
            orig_env.reset(seed=710001)
            scene = copy.deepcopy(orig_env.get_scene())
            scene["initial_heading"] = float(orig_env.robot.theta)
            rep_env, _ = build_exact_full_scene_replay_env({"seed": 710001, "scene": scene})
            try:
                self.assertTrue(rep_env.closed_loop)
                self.assertEqual(len(rep_env.waypoints), 8)
                for t_check in (60.0, 120.0, 240.0):
                    orig_env.elapsed_time = t_check
                    rep_env.elapsed_time = t_check
                    o1 = np.array([[o.x, o.y] for o in orig_env._active_obstacles()])
                    o2 = np.array([[o.x, o.y] for o in rep_env._active_obstacles()])
                    max_dev = float(np.max(np.linalg.norm(o1 - o2, axis=-1)))
                    self.assertLess(max_dev, 1e-9, f"Obstacle drift at t={t_check}s: {max_dev}")
            finally:
                rep_env.close()
        finally:
            orig_env.close()

    def test_episode_group_split_zero_leak_and_arrival_decode(self):
        # 复现审查第 4/5 项：按 episode_id 分组划分必须零跨集泄露；到达态解码必须自洽
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "toy.npz"
            n_eps, legs_per_ep = 20, 6
            N = n_eps * legs_per_ep
            ep_ids = np.repeat(np.arange(100, 100 + n_eps, dtype=np.int64), legs_per_ep)
            np.savez(
                p,
                ego=np.zeros((N, EGO_FEAT_DIM), dtype=np.float32),
                obs=np.zeros((N, CORRIDOR_MAX_OBSTACLES, OBS_FEAT_DIM), dtype=np.float32),
                obs_mask=np.ones((N, CORRIDOR_MAX_OBSTACLES), dtype=np.float32),
                cost_raw=np.ones((N, 5), dtype=np.float32) * 20.0,
                y_coll=np.zeros(N, dtype=np.float32),
                y_fail=np.zeros(N, dtype=np.float32),
                dmg_delta=np.zeros(N, dtype=np.float32),
                arrival=np.zeros((N, 7), dtype=np.float32),
                traj_local=np.zeros((N, 32), dtype=np.float32),
                episode_id=ep_ids,
            )
            tr, va, _ = _load_and_prepare_dataset([p], val_ratio=0.2, seed=3)
            self.assertEqual(len(tr["ego"]) + len(va["ego"]), N)
            self.assertEqual(len(va["ego"]) % legs_per_ep, 0)

        # 到达态世界系解码往返核验
        w = decode_arrival_local_to_world(
            np.array([0.0, 0.0, 1.0, 0.0, 0.4, 0.0, 0.0]),
            np.array([10.0, 10.0]),
            np.array([50.0, 10.0]),
            np.array([0.2, 0.0]),
        )
        self.assertAlmostEqual(w["heading"], 0.0, places=5)
        self.assertAlmostEqual(float(w["velocity"][0]), 2.0, places=5)

    def test_deployment_continual_persists_macro_state_and_midleg_cache(self):
        # 复现审查第 2/5 项：跨航次持久化必须真实传递宏观校准状态；航中触发缓存目标与 __call__ 必须严格一致
        model = JointFlowMatchingCapability()
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "coevo_cfm.pt"
            torch.save(
                {
                    "model_type": "coevo_cfm",
                    "arch": {},
                    "norm_stats": {"cost_mean": [50, 25, 30000, 1, 1], "cost_std": [30, 15, 20000, 1, 1]},
                    "state_dict": model.state_dict(),
                },
                mp,
            )
            cfg = make_dynamic_patrol_task(num_waypoints=5, max_steps=30)
            cases = []
            for idx, sd in enumerate((710010, 710011)):
                e = build_env(cfg, "closed")
                try:
                    e.reset(seed=sd)
                    sc = json_value(e.get_scene())
                    sc["initial_heading"] = float(e.robot.theta)
                    cases.append({"case_id": f"v{idx}", "seed": sd, "scene": sc})
                finally:
                    e.close()
            suite = {"name": "toy_continual", "task": "closed", "env": cfg["env"], "cases": cases}

            class _DummyAgent:
                state_dim = 45
                def act(self, state, deterministic=True):
                    return np.array([0.4, 0.4], dtype=np.float32)

            e_tmp = build_env(cfg, "closed")
            enc = create_encoder(e_tmp, {"profile": "local_goal"})
            e_tmp.close()

            cont = DeploymentDreamContinualAgent(_DummyAgent(), enc, device="cpu", enable_compensation=True)
            dec_cfg = make_coevo_decision_config(
                "coevo_cfm", mp, device="cpu", replan_mode="closed_loop",
                enable_online_calibration=True, keep_online_state=True,
            )
            _, recs = evaluate_suite(
                cont, enc, suite, decision_config=dec_cfg,
                prepare_env=lambda env: bind_sysid_to_selector(cont, env),
                keep_online_state=True,
            )
            u0 = int(recs[0]["decision"]["summary"]["online_calib_updates"])
            u1 = int(recs[1]["decision"]["summary"]["online_calib_updates"])
            self.assertGreaterEqual(u0, 1)
            self.assertGreater(u1, u0, "第 2 航次未继承第 1 航次的宏观梦境在线校准状态")

            # 验证 should_replan 缓存目标与随后 __call__ 严格一致，且 monitor_seconds 独立记账
            sel = make_selector(resolve_config({
                "strategy": "coevo_cfm",
                "model_path": str(mp),
                "device": "cpu",
                "enable_midleg_replan": True,
                "replan_cooldown": 0.0,
                "min_dist_to_replan": 1.0,
                "abort_coll_threshold": 0.0,  # 强制触发风险突增以检验缓存一致性
            }))
            env = build_env(cfg, "closed")
            try:
                env.target_selector = sel
                env.reset(seed=710012)
                env.step_count = 4
                ctx = env.decision_context()
                triggered = sel.should_replan(ctx)
                if triggered:
                    cached_target = int(sel._pending_replan["chosen"])
                    actual_target = sel(ctx)
                    self.assertEqual(actual_target, cached_target)
                self.assertGreaterEqual(sel.summary()["monitor_checks"], 1)
                self.assertGreater(sel.summary()["monitor_seconds"], 0.0)
            finally:
                env.close()

    def test_micro_dream_encoding_parity_and_counterfactual_rollout(self):
        # 核验微梦境 45D local_goal 编码与 Env/observation.py 逐维一致（误差 < 1e-5），并验证反事实避险推演与刚体碰撞惩罚
        cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=120)
        cfg["env"]["perception_noise"] = False
        env = build_env(cfg, "closed")
        try:
            obs, _ = env.reset(seed=710021)
            enc = create_encoder(env, {"profile": "local_goal"})
            # 寻找出现可见障碍物的真实状态
            found_obs = None
            for _ in range(80):
                if np.any(obs["obstacle_mask"]):
                    found_obs = obs
                    break
                obs, _, term, trunc, _ = env.step(np.array([0.5, 0.5], dtype=np.float32))
                if term or trunc:
                    obs, _ = env.reset(seed=710022)
            self.assertIsNotNone(found_obs, "未能采到包含可见障碍的观测")
            env_vec = enc(found_obs)

            r = env.robot
            cur_w = env.get_current_velocity(*r.position)
            target_w = env._target_position().copy()
            obs_list = [[float(o.x), float(o.y), float(o.vx), float(o.vy), float(o.radius)] for o in env._active_obstacles()]
            micro_vec = _encode_micro_obs(
                r.x, r.y, r.theta, r.velocity_r[0], r.velocity_r[1], r.velocity_r[2],
                r.left_thrust, r.right_thrust, cur_w, target_w, obs_list,
                map_size=np.asarray(env.map_size, dtype=np.float64),
                sensor_range=float(env.sensor_range),
            )
            max_err = float(np.max(np.abs(env_vec - micro_vec)))
            self.assertLess(max_err, 1e-5, f"微梦境编码与环境 local_goal 编码偏差过大: {max_err}")

            # 构造一个明确包含近障（净空 ~2.5m）的观测，测试 MicroDreamImaginer 生成合法有限转移
            syn_obs = {
                "ego": np.array([100.0, 100.0, 0.0, 1.0, 2.0, 0.0, 0.0, 600.0, 600.0], dtype=np.float32),
                "target": np.array([50.0, 0.0], dtype=np.float32),
                "current": np.array([0.2, -0.1], dtype=np.float32),
                "obstacles": np.array([[9.5, 0.5, -0.3, 0.0, 4.0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.float32),
                "obstacle_mask": np.array([1, 0, 0, 0, 0], dtype=np.int8),
            }
            lr_cfg = resolve_learning_reward({
                "profile": "legacy",
                "sustained_collision_penalty": -5.0,
                "damage_coefficient": 30.0,
            })
            imaginer = MicroDreamImaginer(learning_reward_cfg=lr_cfg, horizon=6, seed=42)

            class _StraightAgent:
                def act_batch(self, states, deterministic=True):
                    return np.full((len(states), 2), 0.6, dtype=np.float32)

            trs = imaginer.imagine_batch(_StraightAgent(), [(syn_obs, 0.0)] * 4, noise_std=0.05)
            self.assertGreaterEqual(len(trs), 12)
            for tr in trs:
                self.assertEqual(tr["state"].shape, (45,))
                self.assertEqual(tr["next_state"].shape, (45,))
                self.assertTrue(np.all(np.isfinite(tr["state"])))
                self.assertTrue(np.all(np.isfinite(tr["next_state"])))
                self.assertTrue(math.isfinite(tr["reward"]))

            # 直接朝近障全速直冲一步，验证微梦境刚体碰撞检测与 scheme_b 惩罚生效
            hit_st = {
                "x": 100.0, "y": 100.0, "theta": 0.0, "vrx": 2.5, "vry": 0.0, "yaw_r": 0.0,
                "t_l": 800.0, "t_r": 800.0,
                "cur_w": np.array([0.0, 0.0]), "target_w": np.array([160.0, 100.0]),
                "obs_list": [[107.2, 100.0, 0.0, 0.0, 4.0]],
                "damage": 0.0, "sim_t": 0.0, "last_dmg_t": {}, "prev_step_coll": False,
            }
            _, r_hit, _, info_hit = _step_micro_physics(
                hit_st, np.array([1.0, 1.0]), learning_reward_cfg=lr_cfg, map_size=np.array([200.0, 200.0])
            )
            self.assertTrue(info_hit["step_collision"])
            self.assertGreater(info_hit["damage"], 0.05)
            self.assertLess(r_hit, -40.0)
        finally:
            env.close()

    def test_frontier_explore_and_dream_guidance_export(self):
        # 核验训练期前沿探索开关默认关闭、显式开启生效，且导出的梦境轨迹与下一跳方向有效
        model = JointFlowMatchingCapability()
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "coevo_cfm.pt"
            torch.save(
                {
                    "model_type": "coevo_cfm",
                    "arch": {},
                    "norm_stats": {"cost_mean": [50, 25, 30000, 1, 1], "cost_std": [30, 15, 20000, 1, 1]},
                    "state_dict": model.state_dict(),
                },
                mp,
            )
            env_cfg = make_dynamic_patrol_task(num_waypoints=6, max_steps=60)
            env = build_env(env_cfg, "closed")
            try:
                env.reset(seed=710030)
                ctx = env.decision_context()
                sel_eval = make_selector(resolve_config({"strategy": "coevo_cfm", "model_path": str(mp), "device": "cpu"}))
                self.assertFalse(bool(sel_eval.config.get("train_frontier_explore", False)))
                chosen = sel_eval(ctx)
                self.assertIn(chosen, list(range(6)))
                guid = sel_eval.get_active_dream_guidance()
                self.assertIsNotNone(guid)
                self.assertEqual(guid["dream_traj_world"].shape, (16, 2))
                self.assertTrue(np.all(np.isfinite(guid["dream_traj_world"])))
                self.assertAlmostEqual(float(np.linalg.norm(guid["next_leg_dir"])), 1.0, places=5)

                # 开启 train_frontier_explore 后应不报错且可正常选点
                sel_tr = make_selector(resolve_config({
                    "strategy": "coevo_cfm",
                    "model_path": str(mp),
                    "device": "cpu",
                    "train_frontier_explore": True,
                }))
                chosen_tr = sel_tr(ctx)
                self.assertIn(chosen_tr, list(range(6)))
            finally:
                env.close()

    def test_safety_weighted_trust_region_td3_update(self):
        # 核验近障安全权重计算与尺度归一化信赖域 TD3 更新有限且有界
        states = torch.zeros((4, 45), dtype=torch.float32)
        # 样本 0 无障碍 -> w_obs = 1.0；样本 1 距障碍表面净空约 1.0 m -> w_obs > 3.0
        states[1, 15:20] = torch.tensor([7.8 / 20.0, 0.0, 0.0, 0.0, 4.0 / 20.0], dtype=torch.float32)
        states[1, 40] = 1.0
        w = compute_obstacle_safety_weights(states)
        self.assertAlmostEqual(float(w[0]), 1.0, places=5)
        self.assertGreater(float(w[1]), 3.0)
        self.assertLessEqual(float(w[1]), 3.5001)

        cfg = {
            "batch_size": 16,
            "buffer_size": 500,
            "gamma": 0.99,
            "tau": 0.005,
            "policy_noise": 0.1,
            "noise_clip": 0.25,
            "policy_delay": 2,
            "actor_lr": 1e-4,
            "critic_lr": 1e-4,
            "exploration_noise": 0.05,
            "hidden_sizes": [64, 64],
        }
        agent = TD3Agent(45, 2, cfg, torch.device("cpu"), seed=0)
        anchor = copy.deepcopy(agent.actor).eval().requires_grad_(False)
        rng = np.random.default_rng(1)
        for _ in range(32):
            agent.observe({
                "state": rng.normal(0.0, 0.2, size=45).astype(np.float32),
                "action": rng.uniform(-1.0, 1.0, size=2).astype(np.float32),
                "reward": float(rng.uniform(-5.0, 10.0)),
                "next_state": rng.normal(0.0, 0.2, size=45).astype(np.float32),
                "terminated": False,
                "truncated": False,
            })
        ls1 = _td3_update_trust_region(agent, anchor, lambda_tr=1.2, lambda_clip=8.0, eps_tr=0.22, update_actor=True)
        ls2 = _td3_update_trust_region(agent, anchor, lambda_tr=1.2, lambda_clip=8.0, eps_tr=0.22, update_actor=True)
        self.assertIn("critic_loss", ls1)
        self.assertIn("actor_loss", ls2)
        self.assertIn("tr_max_diff", ls2)
        self.assertTrue(math.isfinite(ls2["actor_loss"]))
        self.assertLess(ls2["tr_max_diff"], 0.25)

    def test_4way_episode_split_and_inference_consistent_temperature_calib(self):
        # 核验 Step 0：anchor_train_only 隔离旧数据集、跨文件重复与缺失 episode_id 报错、严格 anchor_cap、并列安全指标与非平凡温度拟合
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "new.npz"
            p2 = Path(td) / "anchor.npz"
            p_dup = Path(td) / "dup.npz"
            p_noid = Path(td) / "noid.npz"
            for idx_p, (p, ep_base, n_eps, legs_per_ep) in enumerate((
                (p1, 1000, 20, 4),
                (p2, 2000, 30, 5),
                (p_dup, 1000, 5, 4),
            )):
                N = n_eps * legs_per_ep
                ep_ids = np.repeat(np.arange(ep_base, ep_base + n_eps, dtype=np.int64), legs_per_ep)
                y_coll = np.zeros(N, dtype=np.float32)
                y_coll[::10] = 1.0
                np.savez(
                    p,
                    ego=np.zeros((N, EGO_FEAT_DIM), dtype=np.float32),
                    obs=np.zeros((N, CORRIDOR_MAX_OBSTACLES, OBS_FEAT_DIM), dtype=np.float32),
                    obs_mask=np.ones((N, CORRIDOR_MAX_OBSTACLES), dtype=np.float32),
                    cost_raw=np.ones((N, 5), dtype=np.float32) * 20.0,
                    y_coll=y_coll,
                    y_fail=np.zeros(N, dtype=np.float32),
                    dmg_delta=np.zeros(N, dtype=np.float32),
                    arrival=np.zeros((N, 7), dtype=np.float32),
                    traj_local=np.zeros((N, 32), dtype=np.float32),
                    episode_id=ep_ids,
                )
            np.savez(
                p_noid,
                ego=np.zeros((20, EGO_FEAT_DIM), dtype=np.float32),
                obs=np.zeros((20, CORRIDOR_MAX_OBSTACLES, OBS_FEAT_DIM), dtype=np.float32),
                obs_mask=np.ones((20, CORRIDOR_MAX_OBSTACLES), dtype=np.float32),
                cost_raw=np.ones((20, 5), dtype=np.float32) * 20.0,
                y_coll=np.zeros(20, dtype=np.float32),
                y_fail=np.zeros(20, dtype=np.float32),
                dmg_delta=np.zeros(20, dtype=np.float32),
                arrival=np.zeros((20, 7), dtype=np.float32),
                traj_local=np.zeros((20, 32), dtype=np.float32),
            )

            # 1) 缺失 episode_id 或跨文件原始 episode_id 重复必须显式报错
            with self.assertRaises(ValueError):
                _load_and_prepare_splits([p_noid], seed=7)
            with self.assertRaises(ValueError):
                _load_and_prepare_splits([p1, p_dup], seed=7)
            # 单个回合长度 5 > anchor_cap=3 必须严格拒绝，绝不突破 cap
            with self.assertRaises(ValueError):
                _load_and_prepare_splits([p1, p2], anchor_cap=3, seed=7)

            # 2) anchor_train_only=True 时，旧锚定数据集 p2 100% 仅落入 train，绝不污染任何验证子集
            tr, va_sel, va_cal, va_ev, norm_stats = _load_and_prepare_splits(
                [p1, p2], anchor_cap=50, seed=7, anchor_train_only=True
            )
            sets = [set(s["episode_id"].tolist()) for s in (tr, va_sel, va_cal, va_ev)]
            for i in range(4):
                self.assertGreater(len(sets[i]), 0)
                for j in range(i + 1, 4):
                    self.assertEqual(len(sets[i] & sets[j]), 0, f"split {i} 与 {j} 存在回合泄露")
            for s_val in (va_sel, va_cal, va_ev):
                self.assertEqual(int(np.sum(s_val["dataset_source"] > 0)), 0)
            p2_rows = int(np.sum(tr["dataset_source"] > 0))
            self.assertEqual(p2_rows % 5, 0)
            self.assertLessEqual(p2_rows, 50)

            # 3) 校验并列分数（ties）安全：2 条同分不同标签无论顺序 AUROC 恒为 0.5；19 负例 @ 5% FPR 实际 FPR <= 0.05
            self.assertAlmostEqual(_binary_auroc(np.array([0, 1]), np.array([0.5, 0.5])), 0.5, places=6)
            self.assertAlmostEqual(_binary_auroc(np.array([1, 0]), np.array([0.5, 0.5])), 0.5, places=6)
            ap1 = _average_precision_tie_safe(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.2, 0.2]))
            ap2 = _average_precision_tie_safe(np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.2, 0.2]))
            self.assertAlmostEqual(ap1, ap2, places=6)
            y_19 = np.array([1] + [0] * 19, dtype=np.float64)
            s_19 = np.linspace(1.0, 0.05, 20)
            s_19[0] = 0.85  # 排在第 4 位，前面有 3 个负例 -> 在 FPR <= 5% (0 个负例) 下只能全判负
            op19 = _fnr_at_target_fpr(y_19, s_19, 0.05)
            self.assertLessEqual(op19["actual_fpr"], 0.05)
            self.assertEqual(op19["fp"], 0)
            # 无正例时返回 None 而非 0.0
            self.assertIsNone(_binary_auroc(np.zeros(5), np.linspace(0, 1, 5)))
            self.assertIsNone(_fnr_at_target_fpr(np.zeros(5), np.linspace(0, 1, 5), 0.05)["fnr"])

            # 4) 投毒真实 traj_local=NaN + 构造已知非平凡最优温度 T*≈2.5，验证 _fit_temperature 精确恢复并与 predict() 逐元素一致
            model = JointFlowMatchingCapability()
            # 将验证头与先验头权重归零，仅保留受控偏置使 logit 恒定分离，构造 T* ≈ 2.5 的过自信模型
            with torch.no_grad():
                for m in (model.real_verifier, model.prior_risk_head):
                    for p_param in m.parameters():
                        p_param.zero_()
                # 使 logit 仅由 ego[:, 0] 线性决定：通过给 prior_risk_head 首层挂一条精确权重并清零其余层不现实，
                # 改用直接固定偏置 + 真实前向：先测 exact predict() 逐元素一致性与 NaN 免疫
                model.prior_risk_head[-1].bias[0] = 5.0  # 0.4 * 5.0 = 2.0 恒定 logit
            # 对恒定 logit=2.0、真实正率 p=0.69 -> sigmoid(2.0 / T*) = 0.69 -> 2.0/T* = ln(0.69/0.31) ≈ 0.800 -> T* ≈ 2.50
            va_cal_syn = copy.deepcopy(va_cal)
            va_cal_syn["traj_local"] = np.full_like(va_cal["traj_local"], np.nan)
            n_syn = 200
            va_cal_syn = {
                "ego": np.zeros((n_syn, EGO_FEAT_DIM), dtype=np.float32),
                "obs": np.zeros((n_syn, CORRIDOR_MAX_OBSTACLES, OBS_FEAT_DIM), dtype=np.float32),
                "obs_mask": np.ones((n_syn, CORRIDOR_MAX_OBSTACLES), dtype=np.float32),
                "y_coll": np.array([1.0] * 138 + [0.0] * 62, dtype=np.float32),  # 138/200 = 0.69
                "traj_local": np.full((n_syn, 32), np.nan, dtype=np.float32),
            }
            temp_fit = _fit_temperature(model, "coevo_cfm", va_cal_syn, torch.device("cpu"), num_samples=8, num_steps=4, seed=99)
            self.assertLess(abs(temp_fit - 2.50), 0.15, f"非平凡最优温度恢复偏差过大: got {temp_fit}")
            self.assertAlmostEqual(float(model.coll_temperature.item()), temp_fit, places=5)

            # 相同随机生成器下验证 _fit_temperature 概率路径与 model.predict() 逐元素一致 (< 1e-6)
            model_rand = JointFlowMatchingCapability().eval()
            model_rand.coll_temperature.fill_(temp_fit)
            e_t = torch.from_numpy(va_ev["ego"][:8])
            o_t = torch.from_numpy(va_ev["obs"][:8])
            m_t = torch.from_numpy(va_ev["obs_mask"][:8])
            g1 = torch.Generator().manual_seed(777)
            p_pred = model_rand.predict(e_t, o_t, m_t, num_samples=8, num_steps=4, online_risk_bias=0.0, generator=g1)["p_coll_mean"]
            g2 = torch.Generator().manual_seed(777)
            with torch.no_grad():
                h2 = model_rand.encoder(e_t, o_t, m_t)
                smp2 = model_rand.sample_joint(h2, num_samples=8, num_steps=4, generator=g2)
                vin2 = torch.cat([h2.unsqueeze(1).expand(8, 8, -1), smp2[:, :, :32]], dim=-1).reshape(64, -1)
                vl2 = model_rand.real_verifier(vin2).view(8, 8, 3)[:, :, 0]
                pl2 = model_rand.prior_risk_head(h2)[:, 0:1]
                p_manual = torch.sigmoid((0.6 * vl2 + 0.4 * pl2) / max(0.2, temp_fit)).mean(dim=1).clamp(1e-4, 0.999)
            self.assertLess(float(torch.max(torch.abs(p_pred - p_manual))), 1e-6)

            m = evaluate_capability_offline(model_rand, "coevo_cfm", va_ev, norm_stats, torch.device("cpu"))
            for k in ("val_pos_count", "coll_nll", "fail_nll", "coll_at_fpr05", "coll_ucb_at_fpr05"):
                self.assertIn(k, m)

    def test_nearfield_stress_exact_physics_collision_and_seam_features(self):
        # 1) 10 步（100 子步）闭环物理与 45D 观测编码逐维对齐 USVEnv（障碍位于 t=0 局部感知半径 20m+r 内）
        obs_list = [
            {"x": 62.0, "y": 50.0, "radius": 4.5, "vx": 0.0, "vy": 0.0},
            {"x": 55.0, "y": 62.0, "radius": 4.0, "vx": 0.0, "vy": 0.0},
        ]
        env = USVEnv(
            num_waypoints=1,
            waypoints=[[120.0, 52.0]],
            obstacles=obs_list,
            vortices=[],
            start=(40.0, 50.0),
            goal=(120.0, 52.0),
            background_current=(0.3, -0.2),
            perception_noise=False,
            initial_heading=0.1,
            max_steps=100,
        )
        try:
            enc = create_encoder(env, {"profile": "local_goal"})
            torch.manual_seed(42)
            actor = TD3Actor(45, 2, (256, 256)).eval()
            obs_d, _ = env.reset(seed=7)
            ctx = env.decision_context()
            res = rollout_nearfield_stress(
                actor, ctx, np.array([[120.0, 52.0]], dtype=np.float32), horizon_steps=10
            )
            for _ in range(10):
                s = enc(obs_d)
                with torch.no_grad():
                    a = actor(torch.from_numpy(s).unsqueeze(0)).squeeze(0).numpy()
                obs_d, _, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            self.assertLess(float(np.linalg.norm(env.robot.position - res["end_pos"][0, 0])), 1e-4)
            self.assertLess(abs(float(env.robot.theta) - float(res["end_heading"][0, 0])), 1e-5)
            self.assertLess(float(np.linalg.norm(env.robot.velocity_r[:2] - res["end_vel_r"][0, 0])), 1e-4)
            self.assertLess(abs(float(info["min_obstacle_clearance"]) - float(res["min_signed_clear"][0, 0])), 1e-4)
            self.assertFalse(bool(res["collided"][0, 0]))
            self.assertTrue(bool(res["alive_unreached"][0, 0]))
        finally:
            env.close()

        # 2) 直撞障碍刚体分离、负有符号净空与冷却窗损耗精确对齐 USVEnv
        env2 = USVEnv(
            num_waypoints=1,
            waypoints=[[90.0, 50.0]],
            obstacles=[{"x": 52.0, "y": 50.0, "radius": 4.5, "vx": 0.0, "vy": 0.0}],
            vortices=[],
            start=(40.0, 50.0),
            goal=(90.0, 50.0),
            background_current=(0.0, 0.0),
            perception_noise=False,
            initial_heading=0.0,
            max_steps=100,
        )
        try:
            env2.reset(seed=7)
            env2.robot.left_thrust = 800.0
            env2.robot.right_thrust = 800.0
            env2.robot.velocity_r = np.array([2.5, 0.0, 0.0])
            ctx2 = env2.decision_context()

            class _PushForward(torch.nn.Module):
                def forward(self, x):
                    return torch.ones((x.shape[0], 2), dtype=x.dtype, device=x.device)

            res2 = rollout_nearfield_stress(
                _PushForward(), ctx2, np.array([[90.0, 50.0]], dtype=np.float32), horizon_steps=10
            )
            for _ in range(10):
                _, _, term, trunc, info2 = env2.step(np.array([1.0, 1.0]))
                if term or trunc:
                    break
            self.assertTrue(bool(res2["collided"][0, 0]))
            self.assertFalse(bool(res2["alive_unreached"][0, 0]))
            self.assertLess(float(res2["min_signed_clear"][0, 0]), 0.0)
            self.assertAlmostEqual(float(res2["min_signed_clear"][0, 0]), float(info2["min_obstacle_clearance"]), places=3)
            self.assertAlmostEqual(float(res2["end_damage"][0, 0]), float(info2["damage"]), places=3)
            self.assertLess(float(np.linalg.norm(env2.robot.position - res2["end_pos"][0, 0])), 1e-4)

            # 3) 校验 extract_context_leg_batch 对 is_immediate=True + pair_init_states 使用接缝末态而非 t=0 初态
            p_end = np.array([60.0, 55.0], dtype=np.float64)
            p_tgt = np.array([100.0, 55.0], dtype=np.float64)
            e_base, _, _ = extract_context_leg_batch(ctx2, [(p_end, p_tgt, True)])
            e_seam, _, _ = extract_context_leg_batch(
                ctx2,
                [(p_end, p_tgt, True)],
                pair_init_states=[{
                    "heading": 1.2,
                    "velocity": np.array([0.5, 1.8, 0.25]),
                    "velocity_r": np.array([0.5, 1.8, 0.25]),
                    "left_thrust": 100.0,
                    "right_thrust": -200.0,
                    "damage": 0.35,
                    "time_offset": 0.0,
                }],
            )
            self.assertGreater(float(np.max(np.abs(e_base - e_seam))), 0.1)
            self.assertAlmostEqual(float(e_seam[0, 10]), -0.2, places=5)
            self.assertAlmostEqual(float(e_seam[0, 11]), 0.35, places=5)
        finally:
            env2.close()

    def test_sysid_sliding_innovation_spike_immunity_and_ood_alpha_stress(self):
        # 校验去毛刺 W=10 滑窗创新：标称与单帧毛刺下 alpha_stress 严守 1.0，持续非对称故障下平滑膨胀 > 1.0
        sysid_nom = OnlineWAMVSysID()
        cur_w = np.array([0.2, -0.1], dtype=np.float64)
        u, v, r, th = 1.6, 0.05, 0.02, 0.3
        tl, tr = 650.0, 650.0
        for step in range(12):
            u_n, v_n, r_n, th_n = simulate_wamv_step(u, v, r, th, cur_w, tl, tr, eta_l=1.0, eta_r=1.0, damping_scale=1.0)
            c0, s0 = math.cos(th), math.sin(th)
            c1, s1 = math.cos(th_n), math.sin(th_n)
            cb0 = np.array([c0 * cur_w[0] + s0 * cur_w[1], -s0 * cur_w[0] + c0 * cur_w[1]])
            cb1 = np.array([c1 * cur_w[0] + s1 * cur_w[1], -s1 * cur_w[0] + c1 * cur_w[1]])
            # 在第 5 步注入单帧极端速度毛刺，滑窗中位数应完全免疫
            spike_u = 3.5 if step == 5 else 0.0
            prev_obs = {"ego": np.array([50, 50, s0, c0, u + cb0[0], v + cb0[1], r, tl, tr]), "current": cb0}
            next_obs = {"ego": np.array([51, 50, s1, c1, u_n + spike_u + cb1[0], v_n + cb1[1], r_n, tl, tr]), "current": cb1}
            st = sysid_nom.update(prev_obs, np.zeros(2), next_obs, {"step_collision": False, "damage": 0.0})
            u, v, r, th = u_n, v_n, r_n, th_n
        self.assertAlmostEqual(st["alpha_stress"], 1.0, places=5)

        # 持续非对称推进器衰减（左 0.55，右 1.0）+ 高阻尼（1.8x）-> alpha_stress 严格上升至 (1.0, 2.2]
        sysid_ood = OnlineWAMVSysID()
        u, v, r, th = 1.6, 0.0, 0.0, 0.2
        for _ in range(12):
            u_n, v_n, r_n, th_n = simulate_wamv_step(u, v, r, th, cur_w, tl, tr, eta_l=0.55, eta_r=1.0, damping_scale=1.8)
            c0, s0 = math.cos(th), math.sin(th)
            c1, s1 = math.cos(th_n), math.sin(th_n)
            cb0 = np.array([c0 * cur_w[0] + s0 * cur_w[1], -s0 * cur_w[0] + c0 * cur_w[1]])
            cb1 = np.array([c1 * cur_w[0] + s1 * cur_w[1], -s1 * cur_w[0] + c1 * cur_w[1]])
            prev_obs = {"ego": np.array([50, 50, s0, c0, u + cb0[0], v + cb0[1], r, tl, tr]), "current": cb0}
            next_obs = {"ego": np.array([51, 50, s1, c1, u_n + cb1[0], v_n + cb1[1], r_n, tl, tr]), "current": cb1}
            st_ood = sysid_ood.update(prev_obs, np.zeros(2), next_obs, {"step_collision": False, "damage": 0.0})
            u, v, r, th = u_n, v_n, r_n, th_n
        self.assertGreater(st_ood["alpha_stress"], 1.05)
        self.assertLessEqual(st_ood["alpha_stress"], 2.2)

    def test_selector_nearfield_stress_rerank_non_overlapping_seam_and_timeout(self):
        # 构造受控双候选场景：wp0 虽更近但正前方 8m 有障碍直撞；wp1 略远但畅通无阻
        # 验证：(1) 近场压力测试准确翻盘选 wp1；(2) 撞障分支不送入远场接缝；(3) 超预算平滑回退；(4) planning_seconds >= nearfield_seconds
        class _SteerToTargetActor(torch.nn.Module):
            def forward(self, x):
                # 按艇体系目标相对位置 (x[:, 9], x[:, 10]) 朝目标差速转向并前进
                tx_b = x[:, 9]
                ty_b = x[:, 10]
                turn = torch.clamp(ty_b * 8.0, -1.0, 1.0)
                fwd = torch.clamp(tx_b * 6.0 + 0.5, 0.2, 1.0)
                left = torch.clamp(fwd - turn, -1.0, 1.0)
                right = torch.clamp(fwd + turn, -1.0, 1.0)
                return torch.stack([left, right], dim=-1)

        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "cfm_nf.pt"
            model = JointFlowMatchingCapability()
            torch.save({
                "model_type": "coevo_cfm",
                "state_dict": model.state_dict(),
                "arch": {"hidden_dim": 128, "flow_dim": 256, "num_blocks": 4},
                "norm_stats": {"cost_mean": [50, 25, 40000, 1, 1], "cost_std": [25, 12, 20000, 1, 1]},
                "round": 0,
            }, mp)

            # wp0 在正前方 45m，但在 10m 处被大障碍堵死（高速前冲 5s 必撞）；wp1 在正下方安全空旷处 55m
            env = USVEnv(
                num_waypoints=2,
                waypoints=[[95.0, 50.0], [50.0, 105.0]],
                obstacles=[{"x": 60.0, "y": 50.0, "radius": 4.5, "vx": 0.0, "vy": 0.0}],
                vortices=[],
                start=(50.0, 50.0),
                goal=(50.0, 50.0),
                closed_loop=True,
                background_current=(0.0, 0.0),
                perception_noise=False,
                initial_heading=0.0,
                max_steps=100,
            )
            try:
                env.reset(seed=11)
                env.robot.left_thrust = 900.0
                env.robot.right_thrust = 900.0
                env.robot.velocity_r = np.array([2.8, 0.0, 0.0])
                ctx = env.decision_context()

                # (A) 正常预算：近场压力测试触发且将撞障分支排除出 alive_seam_edges
                sel_nf = make_selector(resolve_config({
                    "strategy": "coevo_cfm",
                    "model_path": str(mp),
                    "device": "cpu",
                    "enable_online_calibration": False,
                    "enable_nearfield_stress": True,
                    "nearfield_top_k": 2,
                    "nearfield_horizon": 10,
                    "nearfield_timeout_ms": 500.0,
                }))
                sel_nf.set_actor_provider(lambda: _SteerToTargetActor())
                chosen_nf = sel_nf(ctx)
                self.assertEqual(chosen_nf, 1)  # 躲开必撞的 wp0，选择畅通的 wp1
                summ = sel_nf.summary()
                self.assertEqual(summ["nearfield_calls"], 1)
                self.assertEqual(summ["nearfield_timeout_fallbacks"], 0)
                self.assertGreaterEqual(summ["planning_seconds"], summ["nearfield_seconds"])
                # 总 2*5=10 条分支中，wp0 全部 5 条必撞不入接缝 -> alive_seam_edges <= 5
                nf_tr = sel_nf.trace[-1]["nearfield"]
                self.assertTrue(nf_tr["used"])
                self.assertLessEqual(nf_tr["alive_seam_edges"], 5)

                # (B) 极严预算（0.001 ms）：触发平滑超时回退，不崩溃且计数准确
                sel_to = make_selector(resolve_config({
                    "strategy": "coevo_cfm",
                    "model_path": str(mp),
                    "device": "cpu",
                    "enable_online_calibration": False,
                    "enable_nearfield_stress": True,
                    "nearfield_timeout_ms": 0.001,
                }))
                sel_to.set_actor_provider(lambda: _SteerToTargetActor())
                chosen_to = sel_to(ctx)
                self.assertIn(chosen_to, (0, 1))
                summ_to = sel_to.summary()
                self.assertEqual(summ_to["nearfield_timeout_fallbacks"], 1)
                self.assertTrue(sel_to.trace[-1]["nearfield"]["timeout"])

                # (C) 验证单趟反向 DP solve_open_tsp_all_first_hops 与正向 Held-Karp DP 逐首跳精确等价
                rng_t = np.random.default_rng(123)
                for n_test in (4, 7):
                    m_asym = rng_t.uniform(1.0, 20.0, size=(n_test + 2, n_test + 2))
                    np.fill_diagonal(m_asym, 0.0)
                    t_fwd, c_fwd = solve_open_tsp(m_asym)
                    t_all, c_all, ct_map, cc_map = solve_open_tsp_all_first_hops(m_asym)
                    self.assertAlmostEqual(c_fwd, c_all, places=7)
                    self.assertIsNotNone(ct_map)
                    self.assertIsNotNone(cc_map)
                    for j in range(1, n_test + 1):
                        ct_ref, cc_ref = sel_nf._solve_continuation_from_node(m_asym, j)
                        self.assertAlmostEqual(cc_map[j], cc_ref, places=7)
                        self.assertEqual(sorted([j] + ct_map[j]), list(range(1, n_test + 1)))
            finally:
                env.close()

    def test_step1_codex_blockers_local_sensing_comp_phase_cooldown_multihit_safety_rng(self):
        # 回归测试全部 5 项 Codex Step 1 阻塞项反例：
        # 1) 严格局部感知边界：30 m 单障碍真实 actor mask=0，近场快照亦为 0 个障碍（且不消耗环境 RNG）
        env_30 = USVEnv(
            num_waypoints=2,
            waypoints=[[110.0, 50.0], [50.0, 110.0]],
            obstacles=[{"x": 80.0, "y": 50.0, "radius": 4.0, "vx": 0.0, "vy": 0.0}],
            vortices=[],
            start=(50.0, 50.0),
            goal=(50.0, 50.0),
            closed_loop=True,
            background_current=(0.0, 0.0),
            perception_noise=True,
            sensor_range=20.0,
            initial_heading=0.0,
            max_steps=50,
        )
        try:
            obs_30, _ = env_30.reset(seed=5)
            self.assertEqual(int(np.sum(obs_30["obstacle_mask"])), 0)
            ctx_30 = env_30.decision_context()
            rng_before = copy.deepcopy(env_30._sensor_rng.bit_generator.state)
            telem = CausalNearfieldTelemetry()
            telem.record_observation(obs_30, elapsed_time=0.0)
            snap_30 = telem.get_nearfield_snapshot(0.0, ctx_30["map_size"])
            actor_z = TD3Actor(45, 2, (64, 64)).eval()
            r_standalone = rollout_nearfield_stress(
                actor_z, ctx_30, np.array([[110.0, 50.0]], dtype=np.float32), horizon_steps=4, sensor_range=20.0
            )
            r_telem = rollout_nearfield_stress(
                actor_z,
                ctx_30,
                np.array([[110.0, 50.0]], dtype=np.float32),
                horizon_steps=4,
                sensor_range=20.0,
                observed_obstacles=snap_30["observed_obstacles"],
            )
            self.assertEqual(r_standalone["num_local_obstacles"], 0)
            self.assertEqual(r_telem["num_local_obstacles"], 0)
            self.assertEqual(env_30._sensor_rng.bit_generator.state, rng_before)
        finally:
            env_30.close()

        # 2a) +SysID 冻结逆补偿器精确对齐：eta_L=0.62, eta_R=1.0, T_L=T_R=500, act=[0,0] -> [0.3064516, -0.19]
        comp = MicroDreamCompensator()
        obs_c = {"ego": np.array([50, 50, 0, 1, 1.5, 0, 0, 500.0, 500.0], dtype=np.float32)}
        a_ref = comp.compensate(np.zeros(2, dtype=np.float32), obs_c, {"eta_left": 0.62, "eta_right": 1.0})
        a_vec = apply_compensator_batch_np(
            np.zeros((3, 2), dtype=np.float32),
            np.full(3, 500.0, dtype=np.float32),
            np.full(3, 500.0, dtype=np.float32),
            0.62,
            1.0,
        )[0]
        self.assertLess(float(np.max(np.abs(a_ref - a_vec))), 1e-6)
        self.assertAlmostEqual(float(a_vec[0]), 0.3064516, places=5)
        self.assertAlmostEqual(float(a_vec[1]), -0.19, places=5)

        # 2b) 真实控制子步内到点相位 (hold_substeps > 0) + +SysID 补偿闭环一致性
        captured: dict[str, object] = {}

        class _ZeroActor(torch.nn.Module):
            def forward(self, x):
                return torch.zeros((x.shape[0], 2), dtype=x.dtype, device=x.device)

        def _cap_selector(ctx_in):
            if int(ctx_in["step_count"]) > 0 or float(ctx_in["elapsed_time"]) > 0.0:
                captured["ctx"] = copy.deepcopy(ctx_in)
            rem = np.flatnonzero(np.asarray(ctx_in["visited"]) == 0)
            return int(rem[0])

        ood_spec = make_dynamic_ood_spec("asymmetric_thruster_fault")
        ood_spec["stages"] = [[0.0, 1.0]]
        ood_spec["ramp_seconds"] = 0.0
        ood_spec["left_thruster_drop"] = 0.38
        ood_spec["right_thruster_drop"] = 0.0
        ood_spec["bg_amp_gain"] = 0.0
        ood_spec["bg_amp_osc_amp"] = 0.0
        ood_spec["gust_amp"] = 0.0
        ood_spec["moving_obstacle_fraction"] = 0.0
        env_ph = USVEnv(
            num_waypoints=2,
            waypoints=[[54.0, 50.0], [110.0, 50.0]],
            obstacles=[],
            vortices=[],
            start=(50.0, 50.0),
            goal=(110.0, 50.0),
            target_selection="nearest_on_reach",
            target_selector=_cap_selector,
            background_current=(0.0, 0.0),
            perception_noise=False,
            initial_heading=0.0,
            max_steps=50,
            domain_evolution=ood_spec,
        )
        try:
            env_ph.reset(seed=9)
            dom0 = env_ph._current_domain_state()
            self.assertIsNotNone(dom0)
            el_true, er_true = float(dom0["thruster_efficiency"][0]), float(dom0["thruster_efficiency"][1])
            ds_true = float(dom0["damping_scale"])
            self.assertGreater(abs(el_true - er_true), 0.2)
            env_ph.robot.left_thrust = 500.0
            env_ph.robot.right_thrust = 500.0
            env_ph.robot.velocity_r = np.array([2.5, 0.0, 0.0])
            # 第 1 控制步推进到 wp0=(54,50) 的到达半径 3m 内（发生在子步中段 -> hold_substeps > 0）
            obs_ph, _, _, _, info_ph = env_ph.step(np.array([0.0, 0.0]))
            self.assertIn("ctx", captured)
            ctx_mid = captured["ctx"]
            hold_sub = compute_hold_substeps(ctx_mid)
            self.assertGreater(hold_sub, 0)
            self.assertLess(hold_sub, 10)
            # 在该入站决策点上用近场推演（开启逆补偿 + 自动对齐 hold_substeps），对比真实后续 3 步补偿执行
            sid_fixed = {"eta_left": el_true, "eta_right": er_true, "damping_scale": ds_true}
            nf_ph = rollout_nearfield_stress(
                _ZeroActor(),
                ctx_mid,
                np.array([[110.0, 50.0]], dtype=np.float32),
                sysid_state=sid_fixed,
                horizon_steps=3,
                enable_compensation=True,
            )
            self.assertEqual(nf_ph["hold_substeps"], hold_sub)
            for _ in range(3):
                a_real = comp.compensate(np.zeros(2, dtype=np.float32), obs_ph, sid_fixed)
                obs_ph, _, term_p, trunc_p, _ = env_ph.step(a_real)
                if term_p or trunc_p:
                    break
            self.assertLess(float(np.linalg.norm(env_ph.robot.position - nf_ph["end_pos"][0, 0])), 1e-3)
        finally:
            env_ph.close()

        # 3a) 冷却窗内重复撞障不重复计损（damage=0.45 保持 0.45）
        env_cd = USVEnv(
            num_waypoints=1,
            waypoints=[[90.0, 50.0]],
            obstacles=[{"x": 48.0, "y": 50.0, "radius": 4.5, "vx": 0.0, "vy": 0.0}],
            vortices=[],
            start=(40.0, 50.0),
            goal=(90.0, 50.0),
            background_current=(0.0, 0.0),
            perception_noise=False,
            initial_heading=0.0,
            max_steps=50,
        )
        try:
            env_cd.reset(seed=3)
            env_cd.robot.left_thrust = 900.0
            env_cd.robot.right_thrust = 900.0
            env_cd.robot.velocity_r = np.array([2.5, 0.0, 0.0])
            env_cd.damage = 0.45
            env_cd.elapsed_time = 10.0
            env_cd.step_count = 20
            env_cd._last_damage_time["obs_0"] = 9.7  # 距今仅 0.3s < 1.0s 冷却窗
            ctx_cd = env_cd.decision_context()
            ev_cd = [{"t": 9.7, "source": "obs_0", "x": 42.0, "y": 50.0}]

            class _Push1(torch.nn.Module):
                def forward(self, x):
                    return torch.ones((x.shape[0], 2), dtype=x.dtype, device=x.device)

            nf_cd = rollout_nearfield_stress(
                _Push1(),
                ctx_cd,
                np.array([[90.0, 50.0]], dtype=np.float32),
                horizon_steps=1,
                recent_damage_events=ev_cd,
            )
            _, _, _, _, info_cd = env_cd.step(np.array([1.0, 1.0]))
            self.assertTrue(bool(info_cd["collision"]))
            self.assertTrue(bool(nf_cd["collided"][0, 0]))
            self.assertAlmostEqual(float(info_cd["damage"]), 0.45, places=5)
            self.assertAlmostEqual(float(nf_cd["end_damage"][0, 0]), 0.45, places=5)
        finally:
            env_cd.close()

        # 3b) 同子步双障碍同时接触（动态基准刚体分支 Env/env.py:1139-1174）：近场逐一处理全部命中障碍，损耗与位置误差 < 1e-4 m
        mh_spec = make_dynamic_ood_spec("asymmetric_thruster_fault")
        mh_spec.update({
            "stages": [[0.0, 0.0]],
            "bg_amp_gain": 0.0,
            "bg_amp_osc_amp": 0.0,
            "gust_amp": 0.0,
            "obstacle_movable": [True, False],
            "obstacle_drift_alphas": [0.0, 0.0],
            "obstacle_keepout_margin": 0.0,
        })
        env_mh = USVEnv(
            num_waypoints=1,
            waypoints=[[90.0, 50.0]],
            obstacles=[
                {"x": 52.0, "y": 54.5, "radius": 4.0, "vx": 0.0, "vy": 0.0},
                {"x": 52.0, "y": 45.5, "radius": 4.0, "vx": 0.0, "vy": 0.0},
            ],
            vortices=[],
            start=(42.0, 50.0),
            goal=(90.0, 50.0),
            background_current=(0.0, 0.0),
            perception_noise=False,
            initial_heading=0.0,
            max_steps=50,
            domain_evolution=mh_spec,
        )
        try:
            env_mh.reset(seed=4)
            env_mh.robot.x = 46.5
            env_mh.robot.y = 50.0
            env_mh.robot.left_thrust = 800.0
            env_mh.robot.right_thrust = 800.0
            env_mh.robot.velocity_r = np.array([2.5, 0.0, 0.0])
            ctx_mh = env_mh.decision_context()
            nf_mh = rollout_nearfield_stress(
                _Push1(), ctx_mh, np.array([[90.0, 50.0]], dtype=np.float32), horizon_steps=2
            )
            for _ in range(2):
                _, _, t_m, tr_m, info_mh = env_mh.step(np.array([1.0, 1.0]))
                if t_m or tr_m:
                    break
            self.assertEqual(len(info_mh["damage_events"]), 2)
            self.assertAlmostEqual(float(info_mh["damage_events"][0]["t"]), float(info_mh["damage_events"][1]["t"]), places=5)
            self.assertAlmostEqual(float(nf_mh["end_damage"][0, 0]), float(info_mh["damage"]), places=4)
            self.assertLess(float(np.linalg.norm(env_mh.robot.position - nf_mh["end_pos"][0, 0])), 1e-4)
        finally:
            env_mh.close()

        # 4a/4b & 5a/5b) 严格安全分层（全撞绝不胜全安全）、接缝后总耗时超时复核、等权并列一致与独立随机流隔离
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "cfm_blk.pt"
            model = JointFlowMatchingCapability()
            torch.save({
                "model_type": "coevo_cfm",
                "state_dict": model.state_dict(),
                "arch": {"hidden_dim": 128, "flow_dim": 256, "num_blocks": 4},
                "norm_stats": {"cost_mean": [50, 25, 40000, 1, 1], "cost_std": [25, 12, 20000, 1, 1]},
                "round": 0,
            }, mp)
            ctx_mock = {
                "position": np.array([50.0, 50.0]),
                "velocity": np.array([1.5, 0.0, 0.0]),
                "velocity_r": np.array([1.5, 0.0, 0.0]),
                "heading": 0.0,
                "left_thrust": 400.0,
                "right_thrust": 400.0,
                "current": np.array([0.0, 0.0]),
                "map_size": np.array([200.0, 200.0]),
                "boat_radius": 2.795,
                "visit_radius": 3.0,
                "dt": 0.05,
                "step_count": 0,
                "elapsed_time": 0.0,
                "damage": 0.0,
                "waypoints": np.array([[100.0, 50.0], [50.0, 100.0]]),
                "visited": np.array([0, 0], dtype=np.int8),
                "goal": np.array([50.0, 50.0]),
                "obstacles": [],
            }
            sel = make_selector(resolve_config({
                "strategy": "coevo_cfm",
                "model_path": str(mp),
                "device": "cpu",
                "enable_online_calibration": False,
                "enable_nearfield_stress": True,
                "nearfield_timeout_ms": 2000.0,
                "seed": 77,
            }))
            sel.set_actor_provider(lambda: _ZeroActor())

            # 4a) 构造反例：coarse [2,1] 全 5 点安全且接缝成本=60；候选 [1,2] 全 5 点碰撞且压力成本=12、固定惩罚=25
            import Decision.coevo.selector as sel_mod

            orig_rollout = sel_mod.rollout_nearfield_stress
            orig_score = sel._score_edges
            try:
                def _fake_rollout_safe_vs_coll(*args, **kwargs):
                    # shortlist_nodes = [2, 1] -> idx 0 是安全粗排 node 2，idx 1 是全碰撞 node 1
                    return {
                        "min_signed_clear": np.array([[5.0] * 5, [-0.5] * 5], dtype=np.float32),
                        "collided": np.array([[False] * 5, [True] * 5], dtype=bool),
                        "wall_hit": np.zeros((2, 5), dtype=bool),
                        "paralyzed": np.zeros((2, 5), dtype=bool),
                        "reached": np.zeros((2, 5), dtype=bool),
                        "alive_unreached": np.array([[True] * 5, [False] * 5], dtype=bool),
                        "dmg_delta": np.array([[0.0] * 5, [0.1] * 5], dtype=np.float32),
                        "elapsed_s": np.full((2, 5), 5.0, dtype=np.float32),
                        "path_len_m": np.full((2, 5), 10.0, dtype=np.float32),
                        "end_pos": np.full((2, 5, 2), 60.0, dtype=np.float32),
                        "end_heading": np.zeros((2, 5), dtype=np.float32),
                        "end_vel": np.ones((2, 5, 2), dtype=np.float32),
                        "end_vel_r": np.ones((2, 5, 2), dtype=np.float32),
                        "end_yaw_r": np.zeros((2, 5), dtype=np.float32),
                        "end_thrust": np.full((2, 5, 2), 400.0, dtype=np.float32),
                        "end_damage": np.zeros((2, 5), dtype=np.float32),
                        "stress_cost": np.array([[0.0] * 5, [12.0] * 5], dtype=np.float32),
                        "num_local_obstacles": 1,
                        "hold_substeps": 0,
                    }

                sel_mod.rollout_nearfield_stress = _fake_rollout_safe_vs_coll
                sel._score_edges = lambda pred, *a, **kw: (
                    np.full(pred["cost_ucb"].shape[0], 60.0, dtype=np.float64),
                    np.ones(pred["cost_ucb"].shape[0], dtype=bool),
                )
                mat_eq = np.array([
                    [0.0, 5.0, 5.0, 1e9],
                    [1e9, 0.0, 5.0, 5.0],
                    [1e9, 5.0, 0.0, 5.0],
                    [1e9, 1e9, 1e9, 0.0],
                ], dtype=np.float64)
                tour_4a, info_4a = sel._refine_with_nearfield_stress(
                    ctx_mock, np.array([0, 1]), sel._current_sysid(), mat_eq, [2, 1]
                )
                self.assertEqual(tour_4a, [2, 1])  # 绝不翻盘至全碰撞候选 [1, 2]
                self.assertFalse(info_4a["flipped"])
                self.assertEqual(info_4a["chosen_tier"], 0)

                # 4b) 接缝后超时复核：rollout 仅 ~0.1 ms，但 seam 耗时 30 ms > 20 ms 阈值 -> 拒绝重排且全额计入耗时
                import time as _time

                sel_post = make_selector(resolve_config({
                    "strategy": "coevo_cfm",
                    "model_path": str(mp),
                    "device": "cpu",
                    "enable_online_calibration": False,
                    "enable_nearfield_stress": True,
                    "nearfield_timeout_ms": 20.0,
                    "seed": 77,
                }))
                sel_post.set_actor_provider(lambda: _ZeroActor())
                orig_pred = sel_post._predict_edges

                def _slow_seam_pred(*args, **kwargs):
                    _time.sleep(0.03)
                    return orig_pred(*args, **kwargs)

                sel_post._predict_edges = _slow_seam_pred
                tour_4b, info_4b = sel_post._refine_with_nearfield_stress(
                    ctx_mock, np.array([0, 1]), sel_post._current_sysid(), mat_eq, [2, 1]
                )
                self.assertEqual(tour_4b, [2, 1])
                self.assertFalse(info_4b["used"])
                self.assertTrue(info_4b["timeout"])
                self.assertEqual(info_4b["timeout_stage"], "post_seam")
                self.assertEqual(sel_post.summary()["nearfield_timeout_fallbacks"], 1)
                self.assertGreaterEqual(sel_post.summary()["nearfield_seconds"], 0.025)
            finally:
                sel_mod.rollout_nearfield_stress = orig_rollout
                sel._score_edges = orig_score

            # 5a & 5b) ON/OFF 共享粗排并列打破（等权矩阵同选 [2,1]）且接缝独立随机流绝不污染后续粗排
            sel_off = make_selector(resolve_config({
                "strategy": "coevo_cfm",
                "model_path": str(mp),
                "device": "cpu",
                "enable_online_calibration": False,
                "enable_nearfield_stress": False,
                "seed": 31,
            }))
            sel_on = make_selector(resolve_config({
                "strategy": "coevo_cfm",
                "model_path": str(mp),
                "device": "cpu",
                "enable_online_calibration": False,
                "enable_nearfield_stress": True,
                "nearfield_timeout_ms": 2000.0,
                "seed": 31,
            }))
            sel_on.set_actor_provider(lambda: _ZeroActor())
            # 决策 1：sel_on 完整执行近场 + 接缝 CFM 前向（消费 _seam_rng_gen）；sel_off 仅执行粗排
            sel_off(ctx_mock)
            sel_on(ctx_mock)
            self.assertTrue(sel_on.trace[-1]["nearfield"]["used"])
            self.assertGreater(sel_on.trace[-1]["nearfield"]["seam_eval_batch"], 0)
            # 决策 2：两臂状态相同，验证 _build_matrices 粗排结果逐元素 0.0 差异！
            m_off, _, _, p_off, _ = sel_off._build_matrices(ctx_mock, np.array([0, 1]), sel_off._current_sysid())
            m_on, _, _, p_on, _ = sel_on._build_matrices(ctx_mock, np.array([0, 1]), sel_on._current_sysid())
            self.assertEqual(float(np.max(np.abs(m_off - m_on))), 0.0)
            self.assertEqual(float(np.max(np.abs(p_off["p_coll_ucb"] - p_on["p_coll_ucb"]))), 0.0)
            # 等权矩阵：超时回退时 ON 与 OFF 严格同选正向 DP 打破结果 [2, 1]
            t_off_eq, _ = solve_open_tsp(mat_eq)
            sel_on_eq = make_selector(resolve_config({
                "strategy": "coevo_cfm",
                "model_path": str(mp),
                "device": "cpu",
                "enable_online_calibration": False,
                "enable_nearfield_stress": True,
                "nearfield_timeout_ms": 0.0001,
                "seed": 31,
            }))
            sel_on_eq.set_actor_provider(lambda: _ZeroActor())
            sel_on_eq._build_matrices = lambda *a, **kw: (mat_eq, mat_eq, np.zeros((4, 4)), p_off, [])
            ch_eq = sel_on_eq(ctx_mock)
            self.assertEqual(ch_eq, t_off_eq[0] - 1)

    def test_step1_v2_prod_reset_no_sensor_snapshot_and_adjacent_cooldown_isolation(self):
        # 回归测试 Codex v2 审查的两项生产入口阻塞项：
        # 1) 真实 _run_episode / env.reset 首决策（seed=5，23.7m 处 r=4m 边界障碍）：
        #    真实第一帧带噪 mask=0；绑定真实 ReadOnlyTelemetryAgent 后首决策严格回退粗排并记 no_sensor_snapshot，
        #    遥测异常亦走 telemetry_error 回退，绝不偷偷读取未加噪环境真值！
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "cfm_v2.pt"
            model = JointFlowMatchingCapability()
            torch.save({
                "model_type": "coevo_cfm",
                "state_dict": model.state_dict(),
                "arch": {"hidden_dim": 128, "flow_dim": 256, "num_blocks": 4},
                "norm_stats": {"cost_mean": [50, 25, 40000, 1, 1], "cost_std": [25, 12, 20000, 1, 1]},
                "round": 0,
            }, mp)
            cfg_td3 = {
                "batch_size": 16, "buffer_size": 100, "gamma": 0.99, "tau": 0.005,
                "policy_noise": 0.1, "noise_clip": 0.25, "policy_delay": 2,
                "actor_lr": 1e-4, "critic_lr": 1e-4, "exploration_noise": 0.05,
                "hidden_sizes": [64, 64],
            }
            base_agent = TD3Agent(45, 2, cfg_td3, torch.device("cpu"), seed=0)
            ro_agent = ReadOnlyTelemetryAgent(base_agent)
            sel = make_selector(resolve_config({
                "strategy": "coevo_cfm",
                "model_path": str(mp),
                "device": "cpu",
                "enable_online_calibration": False,
                "enable_nearfield_stress": True,
                "nearfield_timeout_ms": 2000.0,
                "seed": 17,
            }))
            env_bnd = USVEnv(
                num_waypoints=2,
                waypoints=[[110.0, 50.0], [50.0, 110.0]],
                obstacles=[{"x": 73.7, "y": 50.0, "radius": 4.0, "vx": 0.0, "vy": 0.0}],
                vortices=[],
                start=(50.0, 50.0),
                goal=(50.0, 50.0),
                closed_loop=True,
                target_selection="nearest_on_reach",
                target_selector=sel,
                background_current=(0.0, 0.0),
                perception_noise=True,
                sensor_range=20.0,
                initial_heading=0.0,
                max_steps=2,
            )
            try:
                enc = create_encoder(env_bnd, {"profile": "local_goal"})
                bind_runtime_to_selector(ro_agent, base_agent, env_bnd)
                rec = _run_episode(ro_agent, env_bnd, enc, seed=5, episode=0, output_dir=None, save_trajectories=False)
                tr0 = rec["decision"]["trace"][0]["nearfield"]
                self.assertFalse(tr0["used"])
                self.assertEqual(tr0["reason"], "no_sensor_snapshot")
                self.assertEqual(rec["decision"]["summary"]["nearfield_calls"], 0)

                # 遥测异常路径亦严格回退粗排并记 telemetry_error
                sel_err = make_selector(resolve_config({
                    "strategy": "coevo_cfm",
                    "model_path": str(mp),
                    "device": "cpu",
                    "enable_online_calibration": False,
                    "enable_nearfield_stress": True,
                    "seed": 17,
                }))
                sel_err.set_actor_provider(lambda: base_agent.actor)
                sel_err.set_telemetry_provider(lambda t, ms: (_ for _ in ()).throw(RuntimeError("boom")))
                ctx_err = env_bnd.decision_context()
                ctx_err["visited"] = np.array([0, 0], dtype=np.int8)
                sel_err(ctx_err)
                self.assertFalse(sel_err.trace[-1]["nearfield"]["used"])
                self.assertEqual(sel_err.trace[-1]["nearfield"]["reason"], "telemetry_error")
            finally:
                env_bnd.close()

        # 2) Codex seed=19 真实带噪双障碍反例（perception_noise=True + CausalNearfieldTelemetry 无可信 ID）：
        #    仅 obs_0 在 9.7s 撞击（damage=0.45），带噪半径使 obs_1 几何表面更近；
        #    无 ID 遥测路径绝不做几何冷却豁免，未撞过的 obs_1 不获得冷却，前推一步真实与近场均严格增损 (>0.45)！
        env_noisy = USVEnv(
            num_waypoints=1,
            waypoints=[[40.8, 95.0]],
            obstacles=[
                {"x": 33.203915, "y": 50.0, "radius": 4.0, "vx": 0.0, "vy": 0.0},  # obs_0（9.7s 已撞）
                {"x": 40.8, "y": 56.875085, "radius": 4.0, "vx": 0.0, "vy": 0.0},  # obs_1（正前方未撞）
            ],
            vortices=[],
            start=(40.8, 50.0),
            goal=(40.8, 95.0),
            background_current=(0.0, 0.0),
            perception_noise=True,
            sensor_range=20.0,
            initial_heading=math.pi / 2.0,
            max_steps=50,
        )
        try:
            env_noisy.reset(seed=19)
            env_noisy.robot.x = 40.8
            env_noisy.robot.y = 50.0
            env_noisy.robot.theta = math.pi / 2.0
            env_noisy.robot.left_thrust = 900.0
            env_noisy.robot.right_thrust = 900.0
            env_noisy.robot.velocity_r = np.array([0.0, 2.5, 0.0])
            env_noisy.damage = 0.45
            env_noisy.elapsed_time = 10.0
            env_noisy.step_count = 20
            env_noisy._last_damage_time["obs_0"] = 9.7
            obs_t10 = env_noisy._get_observation()
            telem_noisy = CausalNearfieldTelemetry()
            ev_obs0 = {"t": 9.7, "source": "obs_0", "x": 40.0, "y": 50.0}
            telem_noisy.record_step_end(
                obs_t10,
                {"elapsed_time": 10.0, "damage": 0.45, "damage_events": [ev_obs0]},
            )
            ctx_noisy = env_noisy.decision_context()
            snap_noisy = telem_noisy.get_nearfield_snapshot(10.0, ctx_noisy["map_size"])
            self.assertEqual(len(snap_noisy["observed_obstacles"]), 2)

            class _PushFwd(torch.nn.Module):
                def forward(self, x):
                    return torch.ones((x.shape[0], 2), dtype=x.dtype, device=x.device)

            batch_noisy = build_sigma_point_stress_batch(
                ctx_noisy,
                np.array([[40.8, 95.0]], dtype=np.float32),
                observed_obstacles=snap_noisy["observed_obstacles"],
                recent_damage_events=snap_noisy["recent_damage_events"],
                last_known_damage=snap_noisy["last_known_damage"],
            )
            # 无可信 ID 时绝不凭几何猜测免计任何障碍损耗
            self.assertEqual(int(np.sum(batch_noisy["init_dmg_t"] > -10.0)), 0)

            nf_noisy = rollout_nearfield_stress(
                _PushFwd(),
                ctx_noisy,
                np.array([[40.8, 95.0]], dtype=np.float32),
                horizon_steps=1,
                observed_obstacles=snap_noisy["observed_obstacles"],
                recent_damage_events=snap_noisy["recent_damage_events"],
                last_known_damage=snap_noisy["last_known_damage"],
            )
            _, _, _, _, info_noisy = env_noisy.step(np.array([1.0, 1.0]))
            self.assertTrue(bool(info_noisy["collision"]))
            self.assertTrue(bool(nf_noisy["collided"][0, 0]))
            self.assertGreater(float(info_noisy["damage"]), 0.45)
            self.assertGreater(float(nf_noisy["end_damage"][0, 0]), 0.45)

            # 2b) 控制步中段新增损耗（dmg0=0.60 > last_known_damage=0.45）且无 ID 遥测：同样不做几何免计
            ctx_mid_noid = copy.deepcopy(ctx_noisy)
            ctx_mid_noid["damage"] = 0.60
            batch_mid = build_sigma_point_stress_batch(
                ctx_mid_noid,
                np.array([[40.8, 95.0]], dtype=np.float32),
                observed_obstacles=snap_noisy["observed_obstacles"],
                recent_damage_events=[],
                last_known_damage=0.45,
            )
            self.assertEqual(int(np.sum(batch_mid["init_dmg_t"] > -10.0)), 0)

            # 2c) 已知可信 ID 时严格仅对同源 obs_0 恢复 -0.3s 冷却，未撞 obs_1 绝不免计
            batch_id = build_sigma_point_stress_batch(
                ctx_noisy,
                np.array([[40.8, 95.0]], dtype=np.float32),
                recent_damage_events=[ev_obs0],
            )
            self.assertEqual(int(np.sum(batch_id["init_dmg_t"] > -10.0)), 1)
        finally:
            env_noisy.close()

    def test_step2a_causal_predictive_safety_shield_rescue_and_invariants(self):
        # 1) 开阔水域零触发、零扰动、零 RNG 消耗
        shield = CausalPredictiveSafetyShield(map_size=(200.0, 200.0), sensor_range=20.0, timeout_ms=500.0)
        actor_z = TD3Actor(45, 2, (64, 64)).eval()
        obs_open = {
            "ego": np.array([100.0, 100.0, 0.0, 1.0, 1.5, 0.0, 0.0, 400.0, 400.0], dtype=np.float32),
            "target": np.array([40.0, 0.0], dtype=np.float32),
            "current": np.array([0.0, 0.0], dtype=np.float32),
            "obstacles": np.zeros((5, 5), dtype=np.float32),
            "obstacle_mask": np.zeros((5,), dtype=np.int8),
        }
        a_nom = np.array([0.25, -0.15], dtype=np.float32)
        a_out = shield.filter_action(a_nom, obs_open, actor_z)
        self.assertTrue(np.array_equal(a_out, a_nom))
        self.assertEqual(shield.summary()["shield_triggers"], 0)
        self.assertEqual(shield.summary()["shield_interventions"], 0)

        # 2) 真实 USVEnv 闭环直撞障碍场景：裸前冲策略 100% 撞障，接入仅读 obs 的 ShieldedControlAgent 零碰撞避障！
        class _PushAgent:
            def __init__(self):
                class _Act(torch.nn.Module):
                    def forward(self, x):
                        return torch.ones((x.shape[0], 2), dtype=x.dtype, device=x.device)
                self.actor = _Act()

            def act(self, state, deterministic=True):
                return np.array([1.0, 1.0], dtype=np.float32)

        def _make_headon_env():
            return USVEnv(
                num_waypoints=1,
                waypoints=[[110.0, 50.0]],
                obstacles=[{"x": 62.0, "y": 50.0, "radius": 4.0, "vx": 0.0, "vy": 0.0}],
                vortices=[],
                start=(42.0, 50.0),
                goal=(110.0, 50.0),
                background_current=(0.0, 0.0),
                perception_noise=True,
                sensor_range=20.0,
                initial_heading=0.0,
                max_steps=30,
            )

        # 对照组（无护盾）：必撞障碍
        env_raw = _make_headon_env()
        try:
            enc = create_encoder(env_raw, {"profile": "local_goal"})
            obs_r, _ = env_raw.reset(seed=21)
            env_raw.robot.left_thrust = 600.0
            env_raw.robot.right_thrust = 600.0
            env_raw.robot.velocity_r = np.array([2.2, 0.0, 0.0])
            for _ in range(20):
                obs_r, _, term, trunc, info_r = env_raw.step(np.array([1.0, 1.0], dtype=np.float32))
                if term or trunc:
                    break
            self.assertTrue(bool(info_r["collision"]))
        finally:
            env_raw.close()

        # 实验组（仅读带噪 obs 的预测安全护盾）：零碰撞绕避！
        env_sh = _make_headon_env()
        try:
            enc = create_encoder(env_sh, {"profile": "local_goal"})
            base_ag = _PushAgent()
            sh_ag = ShieldedControlAgent(base_ag, base_ag, enc, timeout_ms=500.0)
            sh_ag.prepare_episode(keep_state=False)
            obs_s, _ = env_sh.reset(seed=21)
            env_sh.robot.left_thrust = 600.0
            env_sh.robot.right_thrust = 600.0
            env_sh.robot.velocity_r = np.array([2.2, 0.0, 0.0])
            obs_s = env_sh._get_observation()
            sh_ag.on_episode_start(obs_s, keep_state=False)
            for _ in range(20):
                a_s = sh_ag.act(enc(obs_s), deterministic=True, obs=obs_s)
                nxt_s, _, term, trunc, info_s = env_sh.step(a_s)
                sh_ag.on_step_end(obs_s, a_s, nxt_s, info_s)
                obs_s = nxt_s
                if term or trunc:
                    break
            self.assertFalse(bool(info_s["collision"]))
            self.assertEqual(float(info_s["damage"]), 0.0)
            self.assertGreater(sh_ag.summary()["shield_interventions"], 0)
        finally:
            env_sh.close()

        # 3) 近贴防子步 0 虚假弹跳守卫 + 超时阈值安全回退 + 包装 CoEvoOnlineAgent 传递真实护盾动作
        shield_close = CausalPredictiveSafetyShield(map_size=(200.0, 200.0), sensor_range=20.0, timeout_ms=500.0)
        # 障碍观测半径 4.0（1.25x 膨胀为 5.0），但船距障碍中心 7.1m（表面净空 7.1 - 4.0 - 2.795 = 0.305m > 0，尚未真实碰撞）
        obs_close = {
            "ego": np.array([50.0, 50.0, 0.0, 1.0, 1.0, 0.0, 0.0, 200.0, 200.0], dtype=np.float32),
            "target": np.array([40.0, 0.0], dtype=np.float32),
            "current": np.array([0.0, 0.0], dtype=np.float32),
            "obstacles": np.array([[7.1, 0.0, 0.0, 0.0, 4.0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.float32),
            "obstacle_mask": np.array([1, 0, 0, 0, 0], dtype=np.int8),
        }
        a_esc = shield_close.filter_action(np.array([1.0, 1.0], dtype=np.float32), obs_close, _PushAgent().actor)
        # 应成功选择倒车或急转逃逸，而非因虚假子步 0 碰撞误判放弃
        self.assertGreater(float(np.max(np.abs(a_esc - np.array([1.0, 1.0], dtype=np.float32)))), 0.1)

        shield_to = CausalPredictiveSafetyShield(map_size=(200.0, 200.0), sensor_range=20.0, timeout_ms=0.0001)
        a_to = shield_to.filter_action(np.array([1.0, 1.0], dtype=np.float32), obs_close, _PushAgent().actor)
        self.assertTrue(np.allclose(a_to, np.array([1.0, 1.0], dtype=np.float32)))
        self.assertEqual(shield_to.summary()["shield_timeout_fallbacks"], 1)
        self.assertGreater(shield_to.summary()["shield_seconds"], 0.0)

        # 验证 ShieldedControlAgent 包装 CoEvoOnlineAgent 时 bind_runtime_to_selector 正确解包注入 sysid_provider
        env_bind = _make_headon_env()
        try:
            enc_b = create_encoder(env_bind, {"profile": "local_goal"})
            base_b = _PushAgent()
            online_b = CoEvoOnlineAgent(base_b, enc_b, enable_compensation=True, enable_spike_filter=False)
            wrapped_b = ShieldedControlAgent(online_b, base_b, enc_b)
            seen = {"sysid": False, "actor": False, "telem": False}

            class _DummySel:
                def set_sysid_provider(self, fn): seen["sysid"] = callable(fn)
                def set_actor_provider(self, fn): seen["actor"] = callable(fn)
                def set_telemetry_provider(self, fn): seen["telem"] = callable(fn)

            env_bind.target_selector = _DummySel()
            bind_runtime_to_selector(wrapped_b, base_b, env_bind)
            self.assertTrue(all(seen.values()))
        finally:
            env_bind.close()

        # 4) Codex 反例回归 #1：跨中间途径点绝不截断本控制步积分（seed=7，同一步过 wp0 后在 t=0.5s 撞障 D=1.0）
        def _make_midwp_crash_env():
            return USVEnv(
                num_waypoints=2,
                waypoints=[[40.4, 52.99], [100.0, 50.0]],
                obstacles=[{"x": 49.65, "y": 50.0, "radius": 4.0, "vx": 0.0, "vy": 0.0}],
                vortices=[],
                start=(35.0, 50.0),
                goal=(100.0, 50.0),
                target_selection="nearest_on_reach",
                background_current=(2.0, 0.0),
                perception_noise=False,
                sensor_range=20.0,
                initial_heading=0.0,
                max_steps=30,
            )

        env_mw_raw = _make_midwp_crash_env()
        try:
            env_mw_raw.reset(seed=7)
            env_mw_raw.robot.x = 40.0
            env_mw_raw.robot.y = 50.0
            env_mw_raw.robot.theta = 0.0
            env_mw_raw.robot.velocity_r = np.array([4.5, 0.0, 0.0])
            env_mw_raw.robot.left_thrust = 800.0
            env_mw_raw.robot.right_thrust = 800.0
            env_mw_raw.robot.update_velocity(np.array([2.0, 0.0]))
            obs_mw = env_mw_raw._get_observation()
            # 无护盾执行 [1,1]：同一步标记 wp0 已访并在 t=0.5s 撞障瘫痪
            _, _, _, _, info_mw_raw = env_mw_raw.step(np.array([1.0, 1.0], dtype=np.float32))
            self.assertEqual(info_mw_raw["visited"].tolist(), [1, 0])
            self.assertTrue(bool(info_mw_raw["collision"]))
            self.assertAlmostEqual(float(info_mw_raw["damage"]), 1.0, places=5)

            # 护盾必须完成跨界后的完整控制步积分，识破 [1,1] 同一步撞障并介入改写动作
            sh_mw = CausalPredictiveSafetyShield(map_size=(200.0, 200.0), sensor_range=20.0, timeout_ms=500.0)
            a_mw = sh_mw.filter_action(np.array([1.0, 1.0], dtype=np.float32), obs_mw, _PushAgent().actor)
            self.assertEqual(sh_mw.summary()["shield_interventions"], 1)
            self.assertGreater(float(np.max(np.abs(a_mw - np.array([1.0, 1.0], dtype=np.float32)))), 0.1)
        finally:
            env_mw_raw.close()

        # 5) Codex 反例回归 #2：全步入口计时（开阔水域 > 0，独立分子）+ Stage 1 安全 12ms 准确记录 deadline_miss
        import time as _time

        self.assertGreater(shield.summary()["shield_total_seconds"], 0.0)
        self.assertEqual(shield.summary()["shield_trig_seconds"], 0.0)

        sh_s1 = CausalPredictiveSafetyShield(map_size=(200.0, 200.0), sensor_range=20.0, timeout_ms=8.0)
        orig_roll = sh_s1._rollout_candidates

        def _slow_safe_roll(*args, **kwargs):
            _time.sleep(0.012)
            return {
                "min_clear": np.array([5.0], dtype=np.float32),
                "collided": np.array([False], dtype=bool),
                "wall_hit": np.array([False], dtype=bool),
                "paralyzed": np.array([False], dtype=bool),
                "dmg_delta": np.array([0.0], dtype=np.float32),
                "dist_end": np.array([30.0], dtype=np.float32),
                "reached_cur": np.array([False], dtype=bool),
            }

        sh_s1._rollout_candidates = _slow_safe_roll
        try:
            a_s1 = sh_s1.filter_action(np.array([0.2, 0.2], dtype=np.float32), obs_close, _PushAgent().actor)
            self.assertTrue(np.allclose(a_s1, np.array([0.2, 0.2], dtype=np.float32)))
            st_s1 = sh_s1.summary()
            self.assertEqual(st_s1["shield_deadline_misses"], 1)
            self.assertEqual(st_s1["shield_timeout_fallbacks"], 0)
            self.assertGreaterEqual(st_s1["shield_total_seconds"], 0.011)
            self.assertGreaterEqual(st_s1["shield_trig_seconds"], 0.011)
        finally:
            sh_s1._rollout_candidates = orig_roll

    def test_step2b_trigger_decoupling_ttc_yaw_direction_and_holdout_manifest(self):
        # 1) 验证 trigger_proj_s 与 horizon_steps 严格解耦：障碍距船 15.5m (r=3.2->r_eval=4.0, clr_now=8.7m > 7.5m)，
        #    以 3.5 m/s 逼近 -> 2.0s 线性预测净空 1.7m < 2.2m，H=1 与 H=4 与 ttc_brake 均严格一致触发！
        obs_fast = {
            "ego": np.array([50.0, 50.0, 0.0, 1.0, 3.5, 0.0, 0.0, 600.0, 600.0], dtype=np.float32),
            "target": np.array([60.0, 0.0], dtype=np.float32),
            "current": np.array([0.0, 0.0], dtype=np.float32),
            "obstacles": np.array([[15.5, 0.0, 0.0, 0.0, 3.2], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.float32),
            "obstacle_mask": np.array([1, 0, 0, 0, 0], dtype=np.int8),
        }
        sh_h1 = CausalPredictiveSafetyShield(horizon_steps=1, escape_hold_steps=1, trigger_proj_s=2.0, timeout_ms=500.0)
        sh_h4 = CausalPredictiveSafetyShield(horizon_steps=4, escape_hold_steps=1, trigger_proj_s=2.0, timeout_ms=500.0)
        sh_ttc = CausalPredictiveSafetyShield(mode="ttc_brake", trigger_proj_s=2.0, timeout_ms=500.0)
        actor_z = TD3Actor(45, 2, (64, 64)).eval()
        for sh in (sh_h1, sh_h4, sh_ttc):
            sh.filter_action(np.array([0.5, 0.5], dtype=np.float32), obs_fast, actor_z)
            self.assertEqual(sh.summary()["shield_triggers"], 1)

        # 2) 验证 ttc_brake 转向物理符号与 USVEnv 一致：
        #    障碍在艇体左侧 (+y) -> [-1.0, 0.2] 应使真实 USVEnv yaw_r < 0（向右背离）
        #    障碍在艇体右侧 (-y) -> [0.2, -1.0] 应使真实 USVEnv yaw_r > 0（向左背离）
        obs_left = copy.deepcopy(obs_fast)
        obs_left["obstacles"][0] = np.array([10.5, 2.0, 0.0, 0.0, 3.2], dtype=np.float32)
        obs_right = copy.deepcopy(obs_fast)
        obs_right["obstacles"][0] = np.array([10.5, -2.0, 0.0, 0.0, 3.2], dtype=np.float32)
        a_left = sh_ttc.filter_action(np.array([0.5, 0.5], dtype=np.float32), obs_left, actor_z)
        a_right = sh_ttc.filter_action(np.array([0.5, 0.5], dtype=np.float32), obs_right, actor_z)
        self.assertTrue(np.allclose(a_left, np.array([-1.0, 0.2], dtype=np.float32)))
        self.assertTrue(np.allclose(a_right, np.array([0.2, -1.0], dtype=np.float32)))

        env_yaw = USVEnv(
            num_waypoints=1, waypoints=[[120.0, 50.0]], obstacles=[], vortices=[],
            start=(50.0, 50.0), goal=(120.0, 50.0), background_current=(0.0, 0.0),
            perception_noise=False, initial_heading=0.0, max_steps=10,
        )
        try:
            env_yaw.reset(seed=1)
            env_yaw.step(a_left)
            self.assertLess(float(env_yaw.robot.velocity_r[2]), 0.0)  # 右转背离左侧障碍
            env_yaw.reset(seed=1)
            env_yaw.step(a_right)
            self.assertGreater(float(env_yaw.robot.velocity_r[2]), 0.0)  # 左转背离右侧障碍
        finally:
            env_yaw.close()

        # 贴近且逼近（clr_eval < d_safe & v_close > 0.2）-> 满制动 [-1, -1]
        obs_imm = copy.deepcopy(obs_fast)
        obs_imm["obstacles"][0] = np.array([7.5, 0.0, 0.0, 0.0, 3.2], dtype=np.float32)
        a_imm = sh_ttc.filter_action(np.array([0.5, 0.5], dtype=np.float32), obs_imm, actor_z)
        self.assertTrue(np.allclose(a_imm, np.array([-1.0, -1.0], dtype=np.float32)))

        # 2b) Codex 反例回归：预存不对称推力 (900, 0) N 下左前障碍 (60.5, 52), r=4，
        #     ttc_brake 必须按饱和后下一步推力差选 [-1.0, 1.0]，使真实 USVEnv yaw_r < 0（向右背离而非朝障碍转）！
        env_asym = USVEnv(
            num_waypoints=1, waypoints=[[120.0, 50.0]],
            obstacles=[{"x": 60.5, "y": 52.0, "radius": 4.0, "vx": 0.0, "vy": 0.0}],
            vortices=[], start=(50.0, 50.0), goal=(120.0, 50.0),
            background_current=(0.0, 0.0), perception_noise=False, initial_heading=0.0, max_steps=10,
        )
        try:
            env_asym.reset(seed=2)
            env_asym.robot.left_thrust = 900.0
            env_asym.robot.right_thrust = 0.0
            env_asym.robot.velocity_r = np.array([1.8, 0.0, 0.0])
            env_asym.robot.update_velocity(np.array([0.0, 0.0]))
            obs_asym = env_asym._get_observation()
            a_asym = sh_ttc.filter_action(np.array([0.0, 0.0], dtype=np.float32), obs_asym, actor_z)
            self.assertTrue(np.allclose(a_asym, np.array([-1.0, 1.0], dtype=np.float32)))
            env_asym.step(a_asym)
            self.assertLess(float(env_asym.robot.velocity_r[2]), 0.0)  # 真实向右背离左侧障碍！

            # 极端不对称推力 (1000, -500) N 单步不可实现右转 -> 显式退化为最大负推力增量 [-1, -1]
            obs_ext = copy.deepcopy(obs_asym)
            obs_ext["ego"][7] = 1000.0
            obs_ext["ego"][8] = -500.0
            a_ext = sh_ttc.filter_action(np.array([0.0, 0.0], dtype=np.float32), obs_ext, actor_z)
            self.assertTrue(np.allclose(a_ext, np.array([-1.0, -1.0], dtype=np.float32)))
        finally:
            env_asym.close()

        # 3) 验证独立未见种子清单生成、全依赖指纹、独立 SHA256 锁定（篡改 arms/protocol 必拒）与防篡改校验
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dummy_td3 = td_p / "td3.pt"
            dummy_cfm = td_p / "cfm.pt"
            dummy_td3.write_bytes(b"td3-dummy")
            dummy_cfm.write_bytes(b"cfm-dummy")
            mp, msha = generate_and_freeze_holdout_suites(
                td_p / "scenes",
                td3_ckpt=dummy_td3,
                cfm_ckpt=dummy_cfm,
                smoke=True,
            )
            mf, verified_sha = verify_holdout_manifest(mp, expected_manifest_sha256=msha)
            self.assertEqual(verified_sha, msha)
            self.assertTrue(mf["seed_disjointness_verified"])
            self.assertEqual(mf["total_episodes"], 2 + 3 + 2 + 2 + 10)
            for req_dep in ("Env/env.py", "Env/domain_evolution.py", "Env/observation.py", "evaluator.py", "Baseline/TD3/agent.py", "Decision/coevo/models.py"):
                self.assertIn(req_dep, mf["code_sha256"])

            # 3a) 仅篡改清单中的 arm2 horizon 或 protocol 阈值（所有引用文件未动）必须被拒绝（不论是否重算 SHA）
            raw_mf = json.loads(mp.read_text(encoding="utf-8"))
            raw_mf["arms"]["arm2_h1_hold1"]["shield_horizon"] = 4
            mp_bad_arm = td_p / "scenes" / "bad_arm_manifest.json"
            mp_bad_arm.write_text(json.dumps(raw_mf, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_holdout_manifest(mp_bad_arm, expected_manifest_sha256=msha)
            with self.assertRaises(RuntimeError):
                verify_holdout_manifest(mp_bad_arm, expected_manifest_sha256=sha256_file(mp_bad_arm))

            raw_mf2 = json.loads(mp.read_text(encoding="utf-8"))
            raw_mf2["preregistered_protocol"]["primary_comparisons"][0]["min_meaningful_cf_sr_gain"] = 0.0
            mp_bad_proto = td_p / "scenes" / "bad_proto_manifest.json"
            mp_bad_proto.write_text(json.dumps(raw_mf2, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_holdout_manifest(mp_bad_proto, expected_manifest_sha256=sha256_file(mp_bad_proto))

            # 3b) 篡改任一场景文件必须被 verify_holdout_manifest 拒绝
            sp0 = Path(mf["suites"]["holdout_random_dynamic_8"]["path"])
            sp0.write_text(sp0.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_holdout_manifest(mp, expected_manifest_sha256=msha)

        # 4) 验证有限样本家族 FWER<=0.05 精确 Clopper-Pearson 联合区间、Holm 校正、8 态对称判定与两类整数反例
        # 4a) 零分歧严格非退化，且家族联合区间严格宽于单比较 95% 区间；n=0 返回 [-1, 1] 绝不误判等效
        lo_per0, hi_per0 = paired_diff_exact_cp_ci(0, 0, 290, alpha=0.05)
        lo_fam0, hi_fam0 = paired_diff_exact_cp_ci(0, 0, 290, alpha=FAMILY_ALPHA_CI / 2)
        self.assertLess(lo_fam0, lo_per0)
        self.assertGreater(hi_fam0, hi_per0)
        self.assertLess(lo_fam0, -0.015)
        self.assertGreater(hi_fam0, 0.015)
        self.assertEqual(classify_paired_verdict(0, 0, 1.0, lo_fam0, hi_fam0, 0.015), "inconclusive")
        self.assertEqual(classify_paired_verdict(0, 0, 1.0, lo_fam0, hi_fam0, 0.030), "equivalent_within_margin")
        self.assertEqual(paired_diff_exact_cp_ci(0, 0, 0, alpha=0.05), (-1.0, 1.0))
        self.assertEqual(clopper_pearson_ci(0, 0, alpha=0.05), (0.0, 1.0))
        lo30, hi30 = paired_diff_exact_cp_ci(0, 0, 30, alpha=FAMILY_ALPHA_CI / 2)
        self.assertLess(lo30, -0.10)
        self.assertGreater(hi30, 0.10)
        self.assertEqual(holm_bonferroni_adjust([0.01, 0.04]), [0.02, 0.04])

        # 4b) Codex 整数反例 1：n=290, A赢12/输0, 实用阈值 1.5pp -> 优势成立但区间跨阈值，必判 superior_practical_uncertain
        hp_ex1 = min(1.0, mcnemar_exact(12, 0) * 2)
        lo_ex1, hi_ex1 = paired_diff_exact_cp_ci(12, 0, 290, alpha=FAMILY_ALPHA_CI / 2)
        self.assertLess(hp_ex1, FAMILY_ALPHA_ZERO)
        self.assertGreater(hi_ex1, 0.015)
        self.assertLess(lo_ex1, 0.015)
        self.assertEqual(classify_paired_verdict(12, 0, hp_ex1, lo_ex1, hi_ex1, 0.015), "superior_practical_uncertain")

        # 4c) Codex 整数反例 2：n=290, A赢0/输30, 实用阈值 1.5pp -> 明确实用级劣化，必判 inferior_practical（绝非 inconclusive）
        hp_ex2 = min(1.0, mcnemar_exact(0, 30) * 2)
        lo_ex2, hi_ex2 = paired_diff_exact_cp_ci(0, 30, 290, alpha=FAMILY_ALPHA_CI / 2)
        self.assertLess(hp_ex2, FAMILY_ALPHA_ZERO)
        self.assertLessEqual(hi_ex2, -0.015)
        self.assertEqual(classify_paired_verdict(0, 30, hp_ex2, lo_ex2, hi_ex2, 0.015), "inferior_practical")

        # 4d) 覆盖其余全部对称判定态：superior_practical / superior_practically_small / inferior_practical_uncertain / inferior_practically_small
        lo_sp, hi_sp = paired_diff_exact_cp_ci(30, 0, 290, alpha=FAMILY_ALPHA_CI / 2)
        self.assertEqual(classify_paired_verdict(30, 0, min(1.0, mcnemar_exact(30, 0) * 2), lo_sp, hi_sp, 0.030), "superior_practical")
        lo_ss, hi_ss = paired_diff_exact_cp_ci(40, 0, 5000, alpha=FAMILY_ALPHA_CI / 2)
        self.assertEqual(classify_paired_verdict(40, 0, min(1.0, mcnemar_exact(40, 0) * 2), lo_ss, hi_ss, 0.015), "superior_practically_small")
        lo_iu, hi_iu = paired_diff_exact_cp_ci(0, 12, 290, alpha=FAMILY_ALPHA_CI / 2)
        self.assertEqual(classify_paired_verdict(0, 12, min(1.0, mcnemar_exact(0, 12) * 2), lo_iu, hi_iu, 0.015), "inferior_practical_uncertain")
        lo_is, hi_is = paired_diff_exact_cp_ci(0, 40, 5000, alpha=FAMILY_ALPHA_CI / 2)
        self.assertEqual(classify_paired_verdict(0, 40, min(1.0, mcnemar_exact(0, 40) * 2), lo_is, hi_is, 0.015), "inferior_practically_small")

        # 4e) (suite, case_id, seed) 错位或重复键必须显式报错
        ep_ok = {"case_id": "c1", "seed": 1, "success": True, "collision": False, "path_length": 100.0, "elapsed_time": 40.0, "energy_proxy": 1000.0, "path_smoothness": 1.0}
        ep_mismatch = dict(ep_ok, seed=2)
        with self.assertRaises(ValueError):
            _summarize_arm_pair("bad_key", "primary", {"s": [ep_ok]}, {"s": [ep_mismatch]}, ["s"], 0.03)
        with self.assertRaises(ValueError):
            _summarize_arm_pair("dup_key", "primary", {"s": [ep_ok, ep_ok]}, {"s": [ep_ok, ep_ok]}, ["s"], 0.03)

    def test_step3a_orthogonal_manifest_timing_did_and_external_shield_compat(self):
        # 1) 验证三轴耗时统计：严格排除 open_loop_cached 缓存取点于 IT/dec 与 decisions_per_episode 之外，
        #    同时 IT/ep 继续保留全部缓存查询真实开销，并另列 selector_callbacks_per_episode；缺 trace 时分位数置 None。
        ep_open_cached = {
            "case_id": "c1",
            "seed": 1,
            "decision": {
                "trace": [
                    {"planning_seconds": 0.194, "forced_goal": False},
                    {"planning_seconds": 0.00002, "forced_goal": False, "open_loop_cached": True},
                    {"planning_seconds": 0.00002, "forced_goal": False, "open_loop_cached": True},
                    {"planning_seconds": 0.00002, "forced_goal": True, "open_loop_cached": True},
                ],
                "summary": {"planning_seconds": 0.19414, "decision_count": 1},
            },
            "online_control": {
                "shield_checks": 500,
                "shield_triggers": 60,
                "shield_interventions": 8,
                "shield_deadline_misses": 1,
                "shield_timeout_fallbacks": 0,
                "shield_total_seconds": 0.180,
                "shield_trig_seconds": 0.150,
            },
        }
        ep_closed = {
            "case_id": "c1",
            "seed": 1,
            "decision": {
                "trace": [{"planning_seconds": 0.017}] * 8,
                "summary": {"planning_seconds": 0.136, "decision_count": 8},
            },
            "online_control": {
                "shield_checks": 500,
                "shield_triggers": 60,
                "shield_interventions": 8,
                "shield_deadline_misses": 0,
                "shield_timeout_fallbacks": 0,
                "shield_total_seconds": 0.200,
                "shield_trig_seconds": 0.170,
            },
        }
        ep_no_trace = {
            "case_id": "c2",
            "seed": 2,
            "decision": {"trace": [], "summary": {"planning_seconds": 0.200, "decision_count": 2}},
            "online_control": {},
        }
        t_open = summarize_three_axis_timing({"s": [ep_open_cached]}, ["s"])["overall"]
        t_closed = summarize_three_axis_timing({"s": [ep_closed]}, ["s"])["overall"]
        t_notr = summarize_three_axis_timing({"s": [ep_no_trace]}, ["s"])["overall"]
        self.assertAlmostEqual(t_open["decisions_per_episode"], 1.0, places=6)
        self.assertAlmostEqual(t_open["selector_callbacks_per_episode"], 4.0, places=6)
        self.assertAlmostEqual(t_open["dec_mean_ms"], 194.0, places=3)
        self.assertAlmostEqual(t_open["dec_p50_ms"], 194.0, places=3)
        self.assertAlmostEqual(t_open["plan_ep_mean_ms"], 194.14, places=3)
        self.assertAlmostEqual(t_open["shield_ep_mean_ms"], 180.0, places=3)
        self.assertAlmostEqual(t_open["total_plan_plus_shield_ep_mean_ms"], 374.14, places=3)
        self.assertAlmostEqual(t_closed["decisions_per_episode"], 8.0, places=6)
        self.assertAlmostEqual(t_closed["selector_callbacks_per_episode"], 8.0, places=6)
        self.assertAlmostEqual(t_closed["dec_mean_ms"], 17.0, places=3)
        self.assertAlmostEqual(t_closed["plan_ep_mean_ms"], 136.0, places=3)
        self.assertAlmostEqual(t_closed["total_plan_plus_shield_ep_mean_ms"], 336.0, places=3)
        self.assertAlmostEqual(t_notr["decisions_per_episode"], 2.0, places=6)
        self.assertAlmostEqual(t_notr["dec_mean_ms"], 100.0, places=3)
        self.assertIsNone(t_notr["dec_p50_ms"])
        self.assertIsNone(t_notr["dec_p95_ms"])

        # 1b) 用既有真实 random_dynamic_8 SFF* 日志回归验证真实求解次数=1.00、IT/dec≈194.01ms、IT/ep≈194.14ms
        real_sff_log = Path("Results/dynamic_v2_nowall_baselines/evaluations/full/seed_0/random_dynamic_8/sff/episodes.json")
        if real_sff_log.exists():
            real_eps = json.loads(real_sff_log.read_text(encoding="utf-8"))
            t_sff = summarize_three_axis_timing({"random_dynamic_8": real_eps}, ["random_dynamic_8"])["overall"]
            self.assertAlmostEqual(t_sff["decisions_per_episode"], 1.0, places=6)
            self.assertGreater(t_sff["selector_callbacks_per_episode"], 8.0)
            self.assertGreater(t_sff["dec_mean_ms"], 150.0)
            self.assertGreaterEqual(t_sff["plan_ep_mean_ms"], t_sff["dec_mean_ms"])

        # 2) 验证开发诊断 DiD（无符号翻转确证 p）、按固定配额分层描述性区间与 continual_dynamic 按 track 聚类敏感性
        def _mk_ep(i: int, cf: bool, dmg: float = 0.0, track_id: str | None = None) -> dict:
            d = {"case_id": f"t{i // 2:02d}_v{i % 2}_c{i}", "seed": i, "success": cf, "collision": not cf, "damage": dmg}
            if track_id is not None:
                d["track_id"] = track_id
            return d

        a_on = {"s1": [_mk_ep(i, i < 9) for i in range(10)], "continual_dynamic": [_mk_ep(i, True, track_id=f"track_{i//2:02d}") for i in range(6)]}
        a_off = {"s1": [_mk_ep(i, i < 1) for i in range(10)], "continual_dynamic": [_mk_ep(i, i % 2 == 0, track_id=f"track_{i//2:02d}") for i in range(6)]}
        b_on = {"s1": [_mk_ep(i, i < 5) for i in range(10)], "continual_dynamic": [_mk_ep(i, True, track_id=f"track_{i//2:02d}") for i in range(6)]}
        b_off = {"s1": [_mk_ep(i, i < 5) for i in range(10)], "continual_dynamic": [_mk_ep(i, True, track_id=f"track_{i//2:02d}") for i in range(6)]}
        did = compute_interaction_did("did_test", "t1_interaction_did", a_on, a_off, b_on, b_off, ["s1", "continual_dynamic"], n_boot=500)
        self.assertEqual(did["inference_role"], "exploratory_dev_diagnostic_only")
        self.assertNotIn("did_cf_sr_sign_flip_p", did)
        self.assertAlmostEqual(did["per_suite_did"]["s1"]["did_cf_sr"], 0.8, places=6)
        self.assertAlmostEqual(did["per_suite_did"]["continual_dynamic"]["did_cf_sr"], 0.5, places=6)
        self.assertGreater(did["did_cf_sr_stratified_boot95_descriptive"][0], 0.3)
        self.assertIsNotNone(did["continual_track_sensitivity"])
        self.assertEqual(did["continual_track_sensitivity"]["num_tracks"], 3)
        self.assertAlmostEqual(did["continual_track_sensitivity"]["track_mean_cf_sr_diff"], 0.5, places=6)
        s_ci1 = stratified_paired_bootstrap_ci({"a": [1.0, 2.0], "b": [10.0, 20.0]}, n_boot=300, seed=9)
        s_ci2 = stratified_paired_bootstrap_ci({"a": [1.0, 2.0], "b": [10.0, 20.0]}, n_boot=300, seed=9)
        self.assertEqual(s_ci1, s_ci2)
        ci_b1 = paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_boot=300, seed=7)
        ci_b2 = paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_boot=300, seed=7)
        self.assertEqual(ci_b1, ci_b2)

        # 3) 验证 Step 3A 冻结清单、防篡改校验与 --resume CPU→CUDA 硬件计时环境指纹错配拒绝
        with tempfile.TemporaryDirectory() as td:
            mp, msha = generate_and_freeze_step3a_manifest(td, smoke=True)
            mf, verified = verify_step3a_manifest(mp, expected_manifest_sha256=msha)
            self.assertEqual(verified, msha)
            self.assertEqual(len(mf["arms"]), 14)
            self.assertEqual(len(mf["checkpoints"]), 6)
            self.assertNotIn("holdout50k", json.dumps(mf["suites"]))
            self.assertNotIn("holdout50k", str(mf["suite_root"]))
            self.assertIn("Decision/external/traditional.py", mf["code_sha256"])
            self.assertIn("Decision/external/neural_selectors.py", mf["code_sha256"])
            raw = json.loads(mp.read_text(encoding="utf-8"))
            raw["arms"]["t1_sff_on"]["shield_horizon"] = 1
            mp_bad = Path(td) / "bad_step3a.json"
            mp_bad.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_step3a_manifest(mp_bad, expected_manifest_sha256=sha256_file(mp_bad))

            # 3b) 构造完整、SHA 一致但标注 CPU 运行环境的缓存，用 CUDA 计时环境指纹调用 --resume 必须显式拒绝！
            arm_dir = Path(td) / "t1_sff_off"
            ep_shas = {}
            for sname, smeta in mf["suites"].items():
                sdir = arm_dir / sname
                sdir.mkdir(parents=True, exist_ok=True)
                fake_eps = [{"case_id": f"{sname}_{i}", "seed": i, "success": True, "collision": False} for i in range(int(smeta["num_cases"]))]
                ep_p = sdir / "episodes.json"
                ep_p.write_text(json.dumps(fake_eps), encoding="utf-8")
                ep_shas[sname] = sha256_file(ep_p)
            cpu_fp = collect_runtime_env_fingerprint("cpu")
            cuda_fp = dict(cpu_fp, resolved_device="cuda:0", gpu_name="Mock RTX GPU")
            (arm_dir / "arm_meta.json").write_text(
                json.dumps(
                    {
                        "manifest_sha256": msha,
                        "arm_name": "t1_sff_off",
                        "suite_names": list(mf["suites"].keys()),
                        "runtime_env_fingerprint": cpu_fp,
                        "episode_file_sha256": ep_shas,
                        "per_suite_reports": {},
                    }
                ),
                encoding="utf-8",
            )
            # 同指纹 CPU 复用应通过
            res_eps, _ = _evaluate_one_arm(
                "t1_sff_off",
                mf["arms"]["t1_sff_off"],
                mf,
                arm_dir=arm_dir,
                manifest_sha=msha,
                device="cpu",
                controller_cache={},
                runtime_env_fp=cpu_fp,
                resume=True,
            )
            self.assertEqual(len(res_eps["random_dynamic_8"]), 2)
            # CPU 缓存喂给 CUDA 运行环境指纹必须抛 RuntimeError 拒绝复用
            with self.assertRaises(RuntimeError):
                _evaluate_one_arm(
                    "t1_sff_off",
                    mf["arms"]["t1_sff_off"],
                    mf,
                    arm_dir=arm_dir,
                    manifest_sha=msha,
                    device="cuda",
                    controller_cache={},
                    runtime_env_fp=cuda_fp,
                    resume=True,
                )

        # 4) 验证 ShieldedControlAgent (H=4, hold=1) 与真实外部规划器 SFF* / LKH-3 / NAR4TSP 闭环执行兼容且保持开环原生决策节奏
        from Env.observation import create_encoder
        from experiments.dynamic_benchmark.run_baselines import build_baseline_decision_config
        from runtime import build_env
        suite_path = Path("Results/shared_scenes/dynamic_v2/full/core/random_dynamic_8.json")
        if suite_path.exists():
            suite_data = json.loads(suite_path.read_text(encoding="utf-8"))
            mini_suite = copy.deepcopy(suite_data)
            mini_suite["cases"] = mini_suite["cases"][:1]
            mini_suite["env"]["max_steps"] = 30
            tmp_env = build_env(mini_suite, mini_suite["task"])
            try:
                enc = create_encoder(tmp_env, {"profile": "local_goal"})
            finally:
                tmp_env.close()
            td3_dummy = TD3Agent(enc.state_dim, 2, {"hidden_sizes": [64, 64]}, device="cpu", seed=0)
            shielded = ShieldedControlAgent(td3_dummy, td3_dummy, enc, horizon_steps=4, escape_hold_steps=1, timeout_ms=50.0)
            ext_dir = Path("Results/dynamic_v2_nowall_baselines/external_models/full/seed_0_steps_800")
            for pname in ("SFF*", "LKH-3", "NAR4TSP"):
                if pname == "NAR4TSP" and not (ext_dir / "nar4tsp.pt").exists():
                    continue
                dec_ext = build_baseline_decision_config(pname, external_models_dir=ext_dir, device="cpu", for_evaluation=True, replan_mode="open_loop")
                _, recs = evaluate_suite(shielded, enc, mini_suite, decision_config=dec_ext, save_trajectories=False, keep_online_state=False)
                self.assertEqual(len(recs), 1)
                self.assertEqual(int(recs[0]["decision"]["summary"]["decision_count"]), 1)
                self.assertGreater(int(recs[0]["online_control"]["shield_checks"]), 0)
                self.assertIn("planning_seconds", recs[0]["decision"]["trace"][0])

    def test_step3b_capability_probe_manifest_decomp_crn_fork_and_midstep_parity(self):
        # 1) 验证 Step 3B 探针清单生成、与全局注册表及 holdout50k 零重叠、以及篡改拒绝
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dummy_td3 = td_p / "td3.pt"
            dummy_cfm = td_p / "cfm.pt"
            dummy_td3.write_bytes(b"td3-probe-dummy")
            dummy_cfm.write_bytes(b"cfm-probe-dummy")
            mp, msha = generate_and_freeze_step3b_manifest(td_p / "probe", td3_ckpt=dummy_td3, cfm_ckpt=dummy_cfm, smoke=True)
            mf, verified = verify_step3b_manifest(mp, expected_manifest_sha256=msha)
            self.assertEqual(verified, msha)
            self.assertTrue(mf["seed_disjointness_verified"])
            self.assertEqual(mf["total_episodes"], 2 + 3 + 2)
            raw = json.loads(mp.read_text(encoding="utf-8"))
            raw["probe_config"]["max_leg_steps"] = 999
            mp_bad = td_p / "bad_probe.json"
            mp_bad.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_step3b_manifest(mp_bad, expected_manifest_sha256=sha256_file(mp_bad))

        # 2) 验证 _solve_first_hop_with_prod_tie 在全等矩阵上与生产 solve_open_tsp 并列打破完全一致
        eq_mat = np.array(
            [
                [0.0, 5.0, 5.0, 1e9],
                [1e9, 0.0, 5.0, 5.0],
                [1e9, 5.0, 0.0, 5.0],
                [1e9, 1e9, 1e9, 0.0],
            ],
            dtype=np.float64,
        )
        prod_ord, _ = solve_open_tsp(eq_mat)
        self.assertEqual(_solve_first_hop_with_prod_tie(eq_mat, eq_mat[0, 1:3]), int(prod_ord[0]) - 1)

        # 3) 验证 decompose_immediate_edge_scores 与生产 CoEvoDreamSelector._score_edges 在 rtol=0.0, atol=1e-6 严格一致；
        #    并验证真实候选到达（仍有未访点）零 ValueError、真实 mid-step 回调（_next_control_substep 非 None + obs_0 冷却键）、
        #    以及早期瘫痪残余子步精确计为 1（绝不高估为 10 - init_substep = 8）。
        from Decision.coevo.selector import CoEvoDreamSelector
        from Env.domain_evolution import make_dynamic_ocean_spec
        from Env.observation import create_encoder
        from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
        from runtime import build_env

        cfm_ckpt = Path("Results/coevo_experiments/fair_v2/dpw_step0/coevo_cfm_step0.pt")
        td3_ckpt = Path("Results/coevo_experiments/fair_v2/coevolution_fulltask_dream/round_1/td3/latest.pt")
        if cfm_ckpt.exists():
            sel = CoEvoDreamSelector(
                make_coevo_decision_config("coevo_cfm", cfm_ckpt, device="cpu", enable_online_calibration=False, enable_nearfield_stress=False)
            )
            task_cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=400)
            task_cfg["env"]["domain_evolution"] = make_dynamic_ocean_spec(rng=np.random.default_rng(300999), moving_obstacle_fraction=0.5)
            env = build_env(task_cfg, "closed")
            try:
                env.reset(seed=300999)
                ctx = env.decision_context()
                rem = np.flatnonzero(env.visited == 0)
                mat_risk, _, _, imm_pred, imm_pairs = sel._build_matrices(ctx, rem, {"eta_l": 1.0, "eta_r": 1.0, "drag_scale": 1.0, "stress_scale": 1.0})
                decomp = decompose_immediate_edge_scores(sel, imm_pred, float(ctx["damage"]), ctx, imm_pairs)
                self.assertTrue(np.allclose(decomp["total_cost"], mat_risk[0, 1 : len(rem) + 1], rtol=0.0, atol=1e-6))

                # 3.0) Codex FP32 高风险首跳反例：原位 float32 累加 soft 净空项，与生产 _score_edges 严格零漂移
                traj_pts = np.zeros((16, 2), dtype=np.float32)
                traj_pts[:, 0] = np.linspace(0.0, 1.0, 16, dtype=np.float32)
                traj_line = traj_pts.reshape(1, 1, 32)
                pred_fp32 = {
                    "cost_ucb": np.zeros((1, 5), dtype=np.float32),
                    "cost_mean": np.zeros((1, 5), dtype=np.float32),
                    "p_coll_ucb": np.array([0.999], dtype=np.float32),
                    "p_fail_mean": np.array([0.999], dtype=np.float32),
                    "dmg_ucb": np.array([1.5], dtype=np.float32),
                    "traj_samples": traj_line,
                }
                ctx_fp32 = {
                    "boat_radius": 3.2,
                    "current": np.array([0.0, 0.0], dtype=np.float64),
                    "obstacles": [{"x": 30.0, "y": 22.0, "radius": 6.5, "vx": 0.0, "vy": 0.0}],
                }
                pairs_fp32 = [(np.array([20.0, 20.0], dtype=np.float64), np.array([80.0, 20.0], dtype=np.float64), True)]
                prod_score_fp32, prod_feas_fp32 = sel._score_edges(
                    pred_fp32,
                    0.0,
                    include_risk=True,
                    is_future_batch=False,
                    context=ctx_fp32,
                    pairs=pairs_fp32,
                )
                decomp_fp32 = decompose_immediate_edge_scores(sel, pred_fp32, 0.0, ctx_fp32, pairs_fp32)
                self.assertTrue(bool(np.array_equal(decomp_fp32["feasible"], prod_feas_fp32)))
                self.assertTrue(np.allclose(decomp_fp32["total_cost"], prod_score_fp32, rtol=0.0, atol=1e-6))
                rebuilt_fp32 = (
                    decomp_fp32["eff_cost"]
                    + decomp_fp32["cfm_risk_term"]
                    + decomp_fp32["geom_soft_term"]
                    + decomp_fp32["infeasible_term"]
                )
                self.assertTrue(np.allclose(rebuilt_fp32, prod_score_fp32, rtol=0.0, atol=1e-6))

                # 3a) 真实候选到达（仍有其他未访点）+ 真实 mid-step 回调（_next_control_substep 非 None）+ 实际 obs_0 冷却键
                enc = create_encoder(env, {"profile": "local_goal"})
                td3_dummy = TD3Agent(enc.state_dim, 2, {"hidden_sizes": [64, 64]}, device="cpu", seed=0)
                env_arr = USVEnv(
                    map_size=(100.0, 100.0),
                    num_waypoints=2,
                    waypoints=[[53.7, 50.0], [80.0, 50.0]],
                    obstacles=[],
                    vortices=[],
                    start=(50.5, 50.0),
                    goal=(50.5, 50.0),
                    background_current=(0.0, 0.0),
                    initial_heading=0.0,
                    visit_radius=3.0,
                    target_selection="nearest_on_reach",
                    max_objects=5,
                    max_steps=50,
                    perception_noise=True,
                )
                try:
                    midstep_seen = {"substep": None, "fork_res": None}

                    def _mid_hook(c):
                        # 在真实 mid-step 到达 wp0 后，从 _next_control_substep != None 分叉候选 wp1（测试真实锁相）
                        if env_arr._next_control_substep is not None and midstep_seen["substep"] is None:
                            midstep_seen["substep"] = env_arr._next_control_substep
                            env_arr.damage = 0.35
                            env_arr._last_damage_time = {"obs_0": float(env_arr.elapsed_time) - 0.2}
                            f1 = _run_forked_single_leg(env_arr, 1, td3_dummy, enc, enable_shield=False, shield_cfg={}, max_leg_steps=5)
                            f2 = _run_forked_single_leg(env_arr, 1, td3_dummy, enc, enable_shield=False, shield_cfg={}, max_leg_steps=5)
                            self.assertAlmostEqual(f1["leg_pl_m"], f2["leg_pl_m"], places=10)
                            self.assertEqual(f1["actual_substeps"], f2["actual_substeps"])
                            midstep_seen["fork_res"] = f1
                        rem_i = [int(i) for i in np.flatnonzero(np.asarray(c["visited"]) == 0)]
                        return rem_i[0] if rem_i else -1

                    env_arr.target_selector = _mid_hook
                    env_arr.reset(seed=77)
                    env_arr.robot.velocity_r = np.array([2.5, 0.0, 0.0], dtype=np.float64)
                    env_arr.robot.update_velocity(np.array([0.0, 0.0]))
                    env_arr._target_index = 0
                    # 先测候选 0 确实到达且 wp1 仍未访：绝不能在控制步中间抛 ValueError
                    res_reach = _run_forked_single_leg(env_arr, 0, td3_dummy, enc, enable_shield=False, shield_cfg={}, max_leg_steps=10)
                    self.assertTrue(res_reach["reached"])
                    self.assertFalse(res_reach["collision"])
                    # 再推进 1 步触发真实 mid-step 到达 wp0 -> 验证 _next_control_substep 非 None 分叉成功
                    env_arr.step(np.array([0.5, 0.5], dtype=np.float32))
                    self.assertIsNotNone(midstep_seen["substep"])
                    self.assertIsNotNone(midstep_seen["fork_res"])
                    self.assertGreater(midstep_seen["fork_res"]["init_partial_substeps"], 0)
                    self.assertLess(midstep_seen["fork_res"]["init_partial_substeps"], 10)
                finally:
                    env_arr.close()

                # 3b) Codex 早期瘫痪残余子步反例：init_substep=2, D=0.95 在第 1 个残余子步撞障瘫痪 -> 实际残余子步 == 1（绝非 8）
                env_par = USVEnv(
                    map_size=(100.0, 100.0),
                    num_waypoints=2,
                    waypoints=[[80.0, 50.0], [80.0, 70.0]],
                    obstacles=[(56.8, 50.0, 4.0)],
                    vortices=[],
                    start=(50.0, 50.0),
                    goal=(50.0, 50.0),
                    background_current=(0.0, 0.0),
                    initial_heading=0.0,
                    max_objects=5,
                    max_steps=50,
                    perception_noise=False,
                )
                try:
                    env_par.reset(seed=88)
                    env_par.robot.velocity_r = np.array([3.0, 0.0, 0.0], dtype=np.float64)
                    env_par.robot.update_velocity(np.array([0.0, 0.0]))
                    env_par.damage = 0.95
                    env_par._next_control_substep = 2
                    r_par = _run_forked_single_leg(env_par, 0, td3_dummy, enc, enable_shield=False, shield_cfg={}, max_leg_steps=10)
                    self.assertTrue(r_par["paralyzed"])
                    self.assertEqual(r_par["init_partial_substeps"], 1)
                    self.assertEqual(r_par["actual_substeps"], 1)
                    self.assertEqual(r_par["env_steps"], 0)
                finally:
                    env_par.close()
            finally:
                env.close()

        # 3c) 完整生产入口 smoke 回归（验证 _ProbeHookSelector.__call__、inner_sel(context)、budget_ledger 子步与端到端落盘）
        if cfm_ckpt.exists() and td3_ckpt.exists():
            with tempfile.TemporaryDirectory() as td_e2e:
                mp_e, sha_e = generate_and_freeze_step3b_manifest(td_e2e, td3_ckpt=td3_ckpt, cfm_ckpt=cfm_ckpt, smoke=True)
                # 缩小每个 smoke 套件为 1 例且 max_steps=60 以在单测内 2 秒跑完完整入口
                mf_e = json.loads(mp_e.read_text(encoding="utf-8"))
                for sname, smeta in mf_e["suites"].items():
                    sp = Path(smeta["path"])
                    sobj = json.loads(sp.read_text(encoding="utf-8"))
                    sobj["cases"] = sobj["cases"][:1]
                    sobj["env"]["max_steps"] = 60
                    sp.write_text(json.dumps(sobj), encoding="utf-8")
                    smeta["num_cases"] = 1
                    smeta["sha256"] = sha256_file(sp)
                mf_e["total_episodes"] = 3
                mp_e.write_text(json.dumps(mf_e, indent=2), encoding="utf-8")
                sha_e2 = sha256_file(mp_e)
                rep_e = run_step3b_capability_probe(mp_e, expected_manifest_sha256=sha_e2, out_dir=td_e2e, device="cpu")
                self.assertGreaterEqual(rep_e["budget_ledger"]["num_snapshots"], 3)
                self.assertGreater(rep_e["budget_ledger"]["total_physics_substeps"], 0)
                self.assertTrue(all(s["selector_actual_chosen_wp"] == s["chosen_orig_wp"] for s in rep_e["snapshots"]))

        # 4) 验证成对 Go/No-Go 门控防混淆：无盾本就安全的 infeasible 候选取 No-Go；真实盾后救援+净安全更短取 Go
        def _mk_snap(ep_key: str, c0_safe_off: bool, c0_safe_on: bool, c0_coll_off: bool) -> dict:
            return {
                "episode_key": ep_key,
                "suite": "probe_random_8",
                "selector_actual_chosen_wp": 1,
                "chosen_orig_wp": 1,
                "chosen_no_infeas_wp": 0,
                "chosen_no_cfm_risk_wp": 0,
                "chosen_no_geom_soft_wp": 1,
                "chosen_eff_only_wp": 0,
                "chosen_no_blockage_eff_wp": 0,
                "candidates": [
                    {
                        "waypoint_idx": 0,
                        "pred_p_coll_mean": 0.40,
                        "pred_p_coll_ucb": 0.50,
                        "pred_pl_m": 60.0,
                        "score_decomp": {"feasible": False, "v_rem_eff": 4.0, "v_rem_geom": 4.0, "v_rem_risk": 4.0},
                        "truth_off": {"reached": c0_safe_off, "collision": c0_coll_off, "safe_reached": c0_safe_off, "leg_pl_m": 55.0, "leg_pt_s": 22.0, "incidental_visits": []},
                        "truth_on": {"reached": c0_safe_on, "collision": not c0_safe_on, "safe_reached": c0_safe_on, "leg_pl_m": 55.0, "leg_pt_s": 22.0, "incidental_visits": []},
                    },
                    {
                        "waypoint_idx": 1,
                        "pred_p_coll_mean": 0.05,
                        "pred_p_coll_ucb": 0.08,
                        "pred_pl_m": 90.0,
                        "score_decomp": {"feasible": True, "v_rem_eff": 4.5, "v_rem_geom": 4.5, "v_rem_risk": 4.5},
                        "truth_off": {"reached": True, "collision": False, "safe_reached": True, "leg_pl_m": 90.0, "leg_pt_s": 36.0, "incidental_visits": []},
                        "truth_on": {"reached": True, "collision": False, "safe_reached": True, "leg_pl_m": 90.0, "leg_pt_s": 36.0, "incidental_visits": []},
                    },
                ],
            }

        # 4a) 原本 OFF 就安全 -> 不算盾后迁移，Go/No-Go 必判 no_go_defer_retraining
        sm_confound = _analyze_probe_snapshots([_mk_snap("ep1", True, True, False)], {"shorter_flip_pl_margin_m": 5.0, "shorter_flip_tour_margin": 0.08})
        self.assertEqual(sm_confound["calibration"]["infeasible_breakdown"]["already_safe_off_and_on"], 1)
        self.assertEqual(sm_confound["calibration"]["infeasible_breakdown"]["shield_rescued_infeasible"], 0)
        self.assertFalse(sm_confound["go_no_go_assessment"]["has_paired_shield_shift"])
        self.assertEqual(sm_confound["go_no_go_assessment"]["decision"], "no_go_defer_retraining")

        # 4b) 真实 OFF 撞、ON 救援且更短安全 -> 判 go_lightweight_recalib_or_weight_ablation
        sm_true = _analyze_probe_snapshots([_mk_snap("ep1", False, True, True)], {"shorter_flip_pl_margin_m": 5.0, "shorter_flip_tour_margin": 0.08})
        self.assertEqual(sm_true["calibration"]["infeasible_breakdown"]["shield_rescued_infeasible"], 1)
        self.assertTrue(sm_true["go_no_go_assessment"]["has_paired_shield_shift"])
        self.assertEqual(sm_true["go_no_go_assessment"]["decision"], "go_lightweight_recalib_or_weight_ablation")
        self.assertEqual(sm_true["counterfactual_policies"]["no_infeas"]["shield_induced_shorter_safe_on_snapshots"], 1)
        self.assertEqual(sm_true["counterfactual_policies"]["no_infeas"]["harmed_on_vs_orig"], 0)

        # 4c/4d) Codex 30 回合宿主聚类反例：
        #   - 1/30 盾后新增缩短（即使一般缩短 3/30=10%、未被选中候选拉动总体碰撞下降 >25pp 且零退化）必须判 No-Go；
        #   - 3/30 盾后新增缩短（>=10%）则通过 Go。
        def _mk_30ep_snap(ep_idx: int, *, rule_changes_to_shorter: bool, chosen_off_safe: bool, unselected_rescued: bool) -> dict:
            ch_wp = 0 if rule_changes_to_shorter else 1
            return {
                "episode_key": f"ep_{ep_idx:02d}",
                "suite": "probe_random_8",
                "selector_actual_chosen_wp": 1,
                "chosen_orig_wp": 1,
                "chosen_no_infeas_wp": ch_wp,
                "chosen_no_cfm_risk_wp": ch_wp,
                "chosen_no_geom_soft_wp": 1,
                "chosen_eff_only_wp": ch_wp,
                "chosen_no_blockage_eff_wp": ch_wp,
                "candidates": [
                    {
                        "waypoint_idx": 0,
                        "pred_p_coll_mean": 0.40,
                        "pred_p_coll_ucb": 0.50,
                        "pred_pl_m": 60.0,
                        "score_decomp": {"feasible": False, "v_rem_eff": 4.0, "v_rem_geom": 4.0, "v_rem_risk": 4.0},
                        "truth_off": {
                            "reached": chosen_off_safe,
                            "collision": not chosen_off_safe,
                            "safe_reached": chosen_off_safe,
                            "leg_pl_m": 55.0,
                            "leg_pt_s": 22.0,
                            "incidental_visits": [],
                        },
                        "truth_on": {
                            "reached": True,
                            "collision": False,
                            "safe_reached": True,
                            "leg_pl_m": 55.0,
                            "leg_pt_s": 22.0,
                            "incidental_visits": [],
                        },
                    },
                    {
                        "waypoint_idx": 1,
                        "pred_p_coll_mean": 0.05,
                        "pred_p_coll_ucb": 0.08,
                        "pred_pl_m": 90.0,
                        "score_decomp": {"feasible": True, "v_rem_eff": 4.5, "v_rem_geom": 4.5, "v_rem_risk": 4.5},
                        "truth_off": {"reached": True, "collision": False, "safe_reached": True, "leg_pl_m": 90.0, "leg_pt_s": 36.0, "incidental_visits": []},
                        "truth_on": {"reached": True, "collision": False, "safe_reached": True, "leg_pl_m": 90.0, "leg_pt_s": 36.0, "incidental_visits": []},
                    },
                    {
                        "waypoint_idx": 2,
                        "pred_p_coll_mean": 0.35,
                        "pred_p_coll_ucb": 0.45,
                        "pred_pl_m": 110.0,
                        "score_decomp": {"feasible": False, "v_rem_eff": 5.0, "v_rem_geom": 5.0, "v_rem_risk": 5.0},
                        "truth_off": {
                            "reached": not unselected_rescued,
                            "collision": unselected_rescued,
                            "safe_reached": not unselected_rescued,
                            "leg_pl_m": 110.0,
                            "leg_pt_s": 44.0,
                            "incidental_visits": [],
                        },
                        "truth_on": {"reached": True, "collision": False, "safe_reached": True, "leg_pl_m": 110.0, "leg_pt_s": 44.0, "incidental_visits": []},
                    },
                ],
            }

        # 4c) 3/30 一般缩短，但仅 1/30 为盾后新增缩短；未被选中候选 wp2 在全部 30 回合均被救援（总体碰撞下降 >33pp）
        snaps_1of30 = [
            _mk_30ep_snap(
                i,
                rule_changes_to_shorter=(i < 3),
                chosen_off_safe=(i != 0),
                unselected_rescued=True,
            )
            for i in range(30)
        ]
        sm_1of30 = _analyze_probe_snapshots(snaps_1of30, {"shorter_flip_pl_margin_m": 5.0, "shorter_flip_tour_margin": 0.08})
        self.assertTrue(sm_1of30["go_no_go_assessment"]["has_paired_shield_shift"])
        self.assertGreater(sm_1of30["calibration"]["paired_coll_drop_off_to_on"], 0.25)
        self.assertEqual(sm_1of30["counterfactual_policies"]["no_infeas"]["episodes_improved_safe_on"], 3)
        self.assertAlmostEqual(sm_1of30["counterfactual_policies"]["no_infeas"]["episodes_improved_safe_on_rate"], 0.10, places=9)
        self.assertEqual(sm_1of30["counterfactual_policies"]["no_infeas"]["episodes_shield_induced_improved"], 1)
        self.assertLess(sm_1of30["counterfactual_policies"]["no_infeas"]["episodes_shield_induced_improved_rate"], 0.10)
        self.assertEqual(sm_1of30["go_no_go_assessment"]["qualifying_risk_rules"], [])
        self.assertEqual(sm_1of30["go_no_go_assessment"]["decision"], "no_go_defer_retraining")

        # 4d) 3/30 盾后新增缩短（==10%）-> 必须通过 Go
        snaps_3of30 = [
            _mk_30ep_snap(
                i,
                rule_changes_to_shorter=(i < 3),
                chosen_off_safe=(i >= 3),
                unselected_rescued=True,
            )
            for i in range(30)
        ]
        sm_3of30 = _analyze_probe_snapshots(snaps_3of30, {"shorter_flip_pl_margin_m": 5.0, "shorter_flip_tour_margin": 0.08})
        self.assertTrue(sm_3of30["go_no_go_assessment"]["has_paired_shield_shift"])
        self.assertEqual(sm_3of30["counterfactual_policies"]["no_infeas"]["episodes_shield_induced_improved"], 3)
        self.assertAlmostEqual(sm_3of30["counterfactual_policies"]["no_infeas"]["episodes_shield_induced_improved_rate"], 0.10, places=9)
        self.assertIn("no_infeas", sm_3of30["go_no_go_assessment"]["qualifying_risk_rules"])
        self.assertEqual(sm_3of30["go_no_go_assessment"]["decision"], "go_lightweight_recalib_or_weight_ablation")

    def test_step4_confirmation_iid_manifest_single_shot_unblinding_and_track_separation(self):
        # 1) 验证 Step 4 IID 盲测清单生成、用途隔离 8 类 RNG 流审计、ext_models_dir 统一与防篡改检验
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mp, msha = generate_and_freeze_step4_manifest(
                td_p / "out",
                scene_root=td_p / "scenes",
                smoke=True,
            )
            mf, verified = verify_step4_manifest(mp, expected_manifest_sha256=msha)
            self.assertEqual(verified, msha)
            self.assertEqual(mf["total_arms"], 14)
            self.assertIn("ext_models_dir", mf)
            self.assertEqual(mf["iid_confirm_320"]["num_cases"], 12)
            self.assertEqual(mf["continual_dynamic"]["num_tracks"], 2)
            self.assertEqual(mf["continual_dynamic"]["num_cases"], 4)
            self.assertTrue(mf["rng_stream_audit"]["all_purpose_streams_pairwise_disjoint"])
            self.assertEqual(sum(mf["iid_confirm_320"]["realized_family_counts"].values()), 12)

            # 篡改协议拒绝
            raw = json.loads(mp.read_text(encoding="utf-8"))
            raw["preregistered_protocol"]["primary_confirmatory_family"]["practical_margin_cf_sr"] = 0.01
            mp_bad = td_p / "bad_step4.json"
            mp_bad.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_step4_manifest(mp_bad, expected_manifest_sha256=sha256_file(mp_bad))

            # 2) 真实生产入口回归（不含确认场景）：用临时极小 smoke 场景实际执行 CFM + 外部臂 NAR4TSP/SFF*/LKH-3，
            #    验证零 KeyError、NAR4TSP 读取锁定权重、封闭盲态暂存绝不公开分数/summary.json，且跨设备 --resume 拒绝
            mini_out = td_p / "mini_e2e"
            mini_scenes = td_p / "mini_scenes"
            mp_e, sha_e = generate_and_freeze_step4_manifest(mini_out, scene_root=mini_scenes, smoke=True)
            mf_e = json.loads(mp_e.read_text(encoding="utf-8"))
            iid_p = Path(mf_e["iid_confirm_320"]["path"])
            iid_obj = json.loads(iid_p.read_text(encoding="utf-8"))
            iid_obj["cases"] = iid_obj["cases"][:2]
            iid_obj["seeds"] = [c["seed"] for c in iid_obj["cases"]]
            iid_obj["env"]["max_steps"] = 12
            for c in iid_obj["cases"]:
                c.setdefault("env_overrides", {})["max_steps"] = 12
            iid_p.write_text(json.dumps(iid_obj), encoding="utf-8")
            mf_e["iid_confirm_320"]["num_cases"] = 2
            mf_e["iid_confirm_320"]["sha256"] = sha256_file(iid_p)
            cont_total = 0
            for tm in mf_e["continual_dynamic"]["tracks"]:
                tp = Path(tm["path"])
                tobj = json.loads(tp.read_text(encoding="utf-8"))
                tobj["cases"] = tobj["cases"][:1]
                tobj["seeds"] = [c["seed"] for c in tobj["cases"]]
                tobj["env"]["max_steps"] = 12
                for c in tobj["cases"]:
                    c.setdefault("env_overrides", {})["max_steps"] = 12
                tp.write_text(json.dumps(tobj), encoding="utf-8")
                tm["num_cases"] = 1
                tm["sha256"] = sha256_file(tp)
                cont_total += 1
            mf_e["continual_dynamic"]["num_cases"] = cont_total
            mp_e.write_text(json.dumps(mf_e, indent=2), encoding="utf-8")
            sha_e2 = sha256_file(mp_e)

            partial_ret = run_step4_confirmation_benchmark(
                mp_e,
                expected_manifest_sha256=sha_e2,
                out_dir=mini_out,
                arms=["t1_cfm_off", "t1_nar4tsp_off", "t1_sff_on", "t1_lkh3_off"],
                device="cpu",
            )
            self.assertEqual(partial_ret["status"], "partial_arms_staged_blind")
            self.assertEqual(partial_ret["total_failures_or_exceptions"], 0)
            self.assertFalse((mini_out / "step4_confirmation_report.json").exists())
            self.assertFalse((mini_out / "published_arms").exists())
            self.assertEqual(list(mini_out.rglob("summary.json")), [])
            prog = json.loads((mini_out / "blind_progress.json").read_text(encoding="utf-8"))
            self.assertFalse(prog["unblinded"])
            self.assertNotIn("cf_sr", json.dumps(prog))
            for aname in ("t1_cfm_off", "t1_nar4tsp_off", "t1_sff_on", "t1_lkh3_off"):
                smeta = json.loads((mini_out / ".blind_staging" / aname / "staging_meta.json").read_text(encoding="utf-8"))
                self.assertNotIn("per_suite_reports", smeta)
                self.assertNotIn("cf_sr", json.dumps(smeta))

            # 跨设备 --resume 必须显式拒绝
            cpu_fp = collect_runtime_env_fingerprint("cpu")
            cuda_fp = dict(cpu_fp, resolved_device="cuda:0", gpu_name="Mock GPU")
            with self.assertRaises(RuntimeError):
                _evaluate_one_confirm_arm(
                    "t1_nar4tsp_off",
                    mf_e["arms"]["t1_nar4tsp_off"],
                    mf_e,
                    staging_arm_dir=mini_out / ".blind_staging" / "t1_nar4tsp_off",
                    manifest_sha=sha_e2,
                    device="cuda",
                    controller_cache={},
                    runtime_env_fp=cuda_fp,
                    resume=True,
                )

            # 3) 验证主确证家族（仅 Table 1 m=4）、支持性 Table 2（m=3 表内口径）、continual 仅点估计（无逐回合 CI）与已解盲闭环拒绝覆盖
            iid_suite = json.loads(Path(mf["iid_confirm_320"]["path"]).read_text(encoding="utf-8"))
            cont_cases = []
            for tm in mf["continual_dynamic"]["tracks"]:
                ts = json.loads(Path(tm["path"]).read_text(encoding="utf-8"))
                for c in ts["cases"]:
                    cont_cases.append((tm["track_id"], c))

            def _mk_arm_eps(cf_iid_fn, cf_cont_fn, pl_offset: float = 0.0) -> dict[str, list[dict]]:
                iid_recs = []
                for idx, c in enumerate(iid_suite["cases"]):
                    ok = bool(cf_iid_fn(idx))
                    iid_recs.append(
                        {
                            "case_id": c["case_id"],
                            "seed": c["seed"],
                            "category": c["category"],
                            "stage_tag": c["stage_tag"],
                            "success": ok,
                            "collision": not ok,
                            "paralyzed": False,
                            "termination_reason": "success" if ok else "time_limit",
                            "damage": 0.0 if ok else 0.25,
                            "min_obstacle_clearance": 3.5 if ok else -0.2,
                            "path_length": 700.0 + pl_offset,
                            "elapsed_time": 260.0,
                            "energy_proxy": 200000.0,
                            "path_smoothness": 10.0,
                            "decision": {"summary": {"decision_count": 1, "planning_seconds": 0.01}, "trace": [{"planning_seconds": 0.01}]},
                            "online_control": {},
                        }
                    )
                cont_recs = []
                for idx, (tid, c) in enumerate(cont_cases):
                    ok = bool(cf_cont_fn(tid, idx))
                    cont_recs.append(
                        {
                            "case_id": c["case_id"],
                            "seed": c["seed"],
                            "category": c["category"],
                            "stage_tag": c["stage_tag"],
                            "track_id": tid,
                            "success": ok,
                            "collision": not ok,
                            "paralyzed": False,
                            "termination_reason": "success" if ok else "time_limit",
                            "damage": 0.0 if ok else 0.25,
                            "min_obstacle_clearance": 3.5 if ok else -0.2,
                            "path_length": 700.0 + pl_offset,
                            "elapsed_time": 260.0,
                            "energy_proxy": 200000.0,
                            "path_smoothness": 10.0,
                            "decision": {"summary": {"decision_count": 1, "planning_seconds": 0.01}, "trace": [{"planning_seconds": 0.01}]},
                            "online_control": {},
                        }
                    )
                return {"iid_confirm_320": iid_recs, "continual_dynamic": cont_recs}

            all_arm_eps = {}
            for aname, acfg in mf["arms"].items():
                if acfg["enable_safety_shield"]:
                    all_arm_eps[aname] = _mk_arm_eps(lambda i: True, lambda t, i: True, pl_offset=0.0)
                else:
                    all_arm_eps[aname] = _mk_arm_eps(lambda i: False, lambda t, i: (i % 2 == 0), pl_offset=5.0)
            rep_all = analyze_step4_confirmation_results(all_arm_eps, mf, manifest_sha=msha, runtime_env_fp=cpu_fp)
            p1 = rep_all["primary_confirmatory_table1"]
            self.assertEqual(p1["n_iid"], 12)
            self.assertTrue(p1["all_four_positive_confirmed"])
            self.assertEqual(p1["portability_verdict"], "confirmed_portable_across_all_4_planners_shared_td3")
            for row in p1["contrasts"]:
                self.assertEqual(row["n"], 12)
                self.assertEqual(row["family_size_m"], 4)
                self.assertAlmostEqual(row["family_alpha_ci_each"], 0.025 / 4.0, places=9)
            t2 = rep_all["supportive_table2_native"]
            self.assertEqual(t2["inference_role"], "pre_registered_supportive_table2_family_within_table_only")
            for row in t2["contrasts"]:
                self.assertEqual(row["n"], 12)
                self.assertEqual(row["family_size_m"], 3)
                self.assertAlmostEqual(row["family_alpha_ci_each"], 0.025 / 3.0, places=9)
            ct = rep_all["continual_track_level_supportive"]
            self.assertTrue(ct["never_pooled_into_iid_mcnemar_cp"])
            self.assertTrue(ct["episode_level_ci_suppressed"])
            self.assertEqual(ct["num_tracks"], 2)
            self.assertEqual(ct["contrasts"]["t1_cfm_on_vs_off"]["tracks_a_better"], 2)
            # 确认 continual 单轨与合并描述不输出逐回合 CP/Wilson 区间
            cont_sum = rep_all["arm_summaries"]["t1_cfm_on"]["continual_dynamic_track_level"]
            self.assertNotIn("cf_sr_exact_cp_ci95", cont_sum["episode_pooled_point_estimates_only"])
            self.assertNotIn("cf_sr_wilson_ci95_desc", cont_sum["episode_pooled_point_estimates_only"])
            for tm_s in cont_sum["per_track"].values():
                self.assertNotIn("cf_sr_exact_cp_ci95", tm_s)
                self.assertNotIn("cf_sr_wilson_ci95_desc", tm_s)

            # 已有最终报告时默认拒绝覆盖重跑；缺 .sha256 时只读也拒绝；完整签名时 read_only_if_finalized=True 只读返回
            rep_f = td_p / "out" / "step4_confirmation_report.json"
            rep_sha_f = td_p / "out" / "step4_confirmation_report.sha256"
            rep_f.write_text(json.dumps(rep_all), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_step4_confirmation_benchmark(
                    mp, expected_manifest_sha256=msha, out_dir=td_p / "out", device="cpu", read_only_if_finalized=True
                )
            rep_sha_f.write_text(f"{sha256_file(rep_f)}  {rep_f.name}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_step4_confirmation_benchmark(mp, expected_manifest_sha256=msha, out_dir=td_p / "out", device="cpu")
            ro_ret = run_step4_confirmation_benchmark(
                mp, expected_manifest_sha256=msha, out_dir=td_p / "out", device="cpu", read_only_if_finalized=True
            )
            self.assertEqual(ro_ret["manifest_sha256"], msha)

            # 3b) Codex 14 臂单键失配回归：14 臂已暂存且计数/指纹一致，仅篡改 t1_cfm_on 一个 case_id ->
            #     正式入口必须抛异常且绝不写出 published_arms 或任何最终报告/SHA！
            mismatch_out = td_p / "mismatch_14arms"
            staging_m = mismatch_out / ".blind_staging"
            for aname in mf["arms"].keys():
                eps_m = copy.deepcopy(all_arm_eps[aname])
                if aname == "t1_cfm_on":
                    eps_m["iid_confirm_320"][0]["case_id"] = "tampered_case_id"
                ep_shas_m = {}
                for sk in ("iid_confirm_320", "continual_dynamic"):
                    sd_p = staging_m / aname / sk
                    sd_p.mkdir(parents=True, exist_ok=True)
                    rec_p = sd_p / "staged_records.json"
                    rec_p.write_text(json.dumps(eps_m[sk]), encoding="utf-8")
                    ep_shas_m[sk] = sha256_file(rec_p)
                (staging_m / aname / "staging_meta.json").write_text(
                    json.dumps(
                        {
                            "manifest_sha256": msha,
                            "arm_name": aname,
                            "suite_keys": ["iid_confirm_320", "continual_dynamic"],
                            "runtime_env_fingerprint": cpu_fp,
                            "staged_file_sha256": ep_shas_m,
                            "episode_counts": {"iid_confirm_320": 12, "continual_dynamic": 4},
                            "episode_failures_or_exceptions": 0,
                            "wall_seconds": 0.1,
                        }
                    ),
                    encoding="utf-8",
                )
            with self.assertRaises(ValueError):
                run_step4_confirmation_benchmark(
                    mp, expected_manifest_sha256=msha, out_dir=mismatch_out, device="cpu", resume=True
                )
            self.assertFalse((mismatch_out / "published_arms").exists())
            self.assertFalse((mismatch_out / "step4_confirmation_report.json").exists())
            self.assertFalse((mismatch_out / "step4_confirmation_report.sha256").exists())

            # 3c) 发布中断保护：若目录已存在 published_arms（即使尚无最终报告/SHA），禁止再次评估覆盖
            interrupted_out = td_p / "interrupted_pub"
            (interrupted_out / "published_arms").mkdir(parents=True, exist_ok=True)
            with self.assertRaises(RuntimeError):
                run_step4_confirmation_benchmark(
                    mp, expected_manifest_sha256=msha, out_dir=interrupted_out, device="cpu"
                )
            with self.assertRaises(RuntimeError):
                run_step4_confirmation_benchmark(
                    mp, expected_manifest_sha256=msha, out_dir=interrupted_out, device="cpu", read_only_if_finalized=True
                )

            # 四项主确证家族中任意 1 项未确立正向 -> 总可移植判定翻转为未全部确立
            all_arm_eps_fail1 = dict(all_arm_eps)
            all_arm_eps_fail1["t1_lkh3_off"] = _mk_arm_eps(lambda i: True, lambda t, i: True)
            rep_fail1 = analyze_step4_confirmation_results(all_arm_eps_fail1, mf, manifest_sha=msha, runtime_env_fp=cpu_fp)
            self.assertFalse(rep_fail1["primary_confirmatory_table1"]["all_four_positive_confirmed"])
            self.assertEqual(
                rep_fail1["primary_confirmatory_table1"]["portability_verdict"],
                "not_all_4_planners_confirmed_positive",
            )
            self.assertFalse(rep_fail1["supportive_table2_native"]["directional_gate_from_table1_open"])

    def test_phase1a_static_astar_sysid_pred_only_and_forensics(self):
        # 1) 验证 CoEvoDreamSelector static_astar 仅筛选静障、绕行静态障碍墙、缓存复用并计入规划耗时
        cfm_ckpt = Path("Results/coevo_experiments/fair_v2/dpw_step0/coevo_cfm_step0.pt")
        td3_ckpt = Path("Results/coevo_experiments/fair_v2/coevolution_fulltask_dream/round_1/td3/latest.pt")
        if cfm_ckpt.exists():
            from Decision.coevo.selector import CoEvoDreamSelector

            cfg_sa = make_coevo_decision_config(
                "coevo_cfm", cfm_ckpt, device="cpu", enable_online_calibration=False, enable_nearfield_stress=False
            )
            cfg_sa["geom_distance_mode"] = "static_astar"
            sel_sa = CoEvoDreamSelector(cfg_sa)
            ctx_wall = {
                "map_size": np.array([200.0, 200.0], dtype=np.float64),
                "boat_radius": 2.795,
                "current": np.array([0.0, 0.0], dtype=np.float64),
                "obstacles": [
                    {"x": 100.0, "y": 100.0, "radius": 8.0, "movable": False, "vx": 0.0, "vy": 0.0},
                    {"x": 100.0, "y": 130.0, "radius": 8.0, "movable": True, "vx": 0.2, "vy": -0.1},
                ],
            }
            pl = sel_sa._get_static_astar_planner(ctx_wall)
            self.assertEqual(len(pl.obstacles), 1)  # 仅静态障碍进入静态 A* 地图，动态障碍不入静图
            a_len = sel_sa._query_static_astar_length(pl, np.array([60.0, 100.0]), np.array([140.0, 100.0]))
            self.assertIsNotNone(a_len)
            self.assertGreater(float(a_len), 80.5)  # 必须绕开中心静态障，严格长于 80m 直线
            self.assertGreater(sel_sa._static_astar_seconds, 0.0)
            cache_size = len(sel_sa._static_path_len_cache)
            a_len_rev = sel_sa._query_static_astar_length(pl, np.array([140.0, 100.0]), np.array([60.0, 100.0]))
            self.assertAlmostEqual(float(a_len), float(a_len_rev), places=9)
            self.assertEqual(len(sel_sa._static_path_len_cache), cache_size)  # 无向缓存命中
            sel_sa._reset_episode_state(keep_online=False)
            self.assertIsNone(sel_sa._static_planner)
            self.assertEqual(len(sel_sa._static_path_len_cache), 0)

            # 1b) Codex 反例：静态 A* 返回 None 时严禁降价为直线距，必须沿用原 straight_blockage 估计并计数
            cfg_sb = make_coevo_decision_config(
                "coevo_cfm", cfm_ckpt, device="cpu", enable_online_calibration=False, enable_nearfield_stress=False
            )
            sel_sb = CoEvoDreamSelector(cfg_sb)
            pred_zero = {
                "cost_ucb": np.zeros((1, len(sel_sa.cost_weights)), dtype=np.float64),
                "cost_mean": np.zeros((1, len(sel_sa.cost_weights)), dtype=np.float64),
                "p_coll_ucb": np.full((1,), 0.01, dtype=np.float64),
                "p_coll_mean": np.full((1,), 0.01, dtype=np.float64),
                "p_fail_mean": np.full((1,), 0.01, dtype=np.float64),
                "dmg_ucb": np.zeros((1,), dtype=np.float64),
                "dmg_mean": np.zeros((1,), dtype=np.float64),
            }
            pairs_blk = [(np.array([60.0, 100.0]), np.array([140.0, 100.0]), True)]
            orig_query = sel_sa._query_static_astar_length
            sel_sa._query_static_astar_length = lambda planner, p0, pt: None
            try:
                c_sa_fb, _ = sel_sa._score_edges(pred_zero, 0.0, context=ctx_wall, pairs=pairs_blk, include_risk=False)
                c_sb, _ = sel_sb._score_edges(pred_zero, 0.0, context=ctx_wall, pairs=pairs_blk, include_risk=False)
            finally:
                sel_sa._query_static_astar_length = orig_query
            self.assertEqual(sel_sa._static_astar_fallbacks, 1)
            self.assertAlmostEqual(float(c_sa_fb[0]), float(c_sb[0]), places=9)
            # 确认严格大于无阻塞纯直线距离的几何代价
            ctx_empty = dict(ctx_wall, obstacles=[])
            c_straight, _ = sel_sb._score_edges(pred_zero, 0.0, context=ctx_empty, pairs=pairs_blk, include_risk=False)
            self.assertGreater(float(c_sa_fb[0]), float(c_straight[0]))

        # 1c) Codex Phase 1A 取证反例回归：
        #     (a) 0.15s 撞 obs_0、0.35s 撞 obs_1、0.40s 选点、0.50s 结束 -> 首撞必须为 0.15s/obs_0；
        #         且同子步 0.05s 先撞后重选必排除 0.05s 返回 0.00s，同时保留同控制步更早子步 0.10s 的有效前序决策；
        ev_multi = _extract_first_obs_impact_event([
            {"t": 0.35, "source": "obs_1"},
            {"t": 0.15, "source": "obs_0"},
        ])
        self.assertTrue(ev_multi["impact_time_exact"])
        self.assertAlmostEqual(ev_multi["t_impact_s"], 0.15, places=9)
        self.assertEqual(ev_multi["hit_source"], "obs_0")
        self.assertEqual(ev_multi["hit_obs_idx"], 0)
        self.assertAlmostEqual(
            _select_last_decision_before_impact([{"elapsed_time": 0.0}, {"elapsed_time": 0.05}], 0.05, strict=True),
            0.0,
            places=9,
        )
        self.assertAlmostEqual(
            _select_last_decision_before_impact(
                [{"elapsed_time": 0.0}, {"elapsed_time": 0.10}, {"elapsed_time": 0.15}, {"elapsed_time": 0.40}],
                0.15,
                strict=True,
            ),
            0.10,
            places=9,
        )
        #     (b) 无 obs 损耗事件明示时间/来源未知；因果快照严格 t<=target_t，不存在时留空
        ev_none = _extract_first_obs_impact_event([{"t": 0.25, "source": "wall_west"}])
        self.assertFalse(ev_none["impact_time_exact"])
        self.assertIsNone(ev_none["t_impact_s"])
        self.assertEqual(ev_none["hit_source"], "unknown_no_obs_damage_event")
        self.assertIsNone(_select_causal_snapshot_not_after([{"t": 0.0}, {"t": 0.5}], 1, -0.5))
        self.assertEqual(_select_causal_snapshot_not_after([{"t": 0.0}, {"t": 0.5}], 1, 0.4)["t"], 0.0)
        #     (c) 重放一致核验：生产 CFM trace 使用 `chosen` 与 `elapsed_time`；等长 trace 仅改 chosen(3->4) 必须拒绝！
        orig_ep_fake = {
            "termination_reason": "success", "collision": True, "collision_steps": 1, "step_count": 100,
            "num_visited": 8, "visit_order": [3, 1], "damage": 0.2,
            "damage_events": [{"t": 10.0, "source": "obs_0"}],
            "decision": {"trace": [{"elapsed_time": 0.0, "chosen": 3}, {"elapsed_time": 12.5, "chosen": 1}]},
        }
        rep_info_same = {
            "termination_reason": "success", "collision": True, "collision_steps": 1, "step_count": 100,
            "num_visited": 8, "visit_order": [3, 1], "damage": 0.2,
            "damage_events": [{"t": 10.0, "source": "obs_0"}],
        }
        ok_exact, mis_exact = _verify_forensic_replay_parity(
            orig_ep_fake, rep_info_same, [{"elapsed_time": 0.0, "chosen": 3}, {"elapsed_time": 12.5, "chosen": 1}]
        )
        self.assertTrue(ok_exact)
        self.assertEqual(mis_exact, [])
        ok_ch, mis_ch = _verify_forensic_replay_parity(
            orig_ep_fake, rep_info_same, [{"elapsed_time": 0.0, "chosen": 4}, {"elapsed_time": 12.5, "chosen": 1}]
        )
        self.assertFalse(ok_ch)
        self.assertEqual(mis_ch, ["decision_trace_chosen_sequence"])
        ok_tm, mis_tm = _verify_forensic_replay_parity(
            orig_ep_fake, rep_info_same, [{"elapsed_time": 0.0, "chosen": 3}, {"elapsed_time": 13.0, "chosen": 1}]
        )
        self.assertFalse(ok_tm)
        self.assertEqual(mis_tm, ["decision_trace_elapsed_time_sequence"])
        rep_info_div = {
            "termination_reason": "time_limit", "collision": True, "collision_steps": 1, "step_count": 200,
            "num_visited": 6, "visit_order": [3], "damage": 0.2,
            "damage_events": [{"t": 20.0, "source": "obs_1"}],
        }
        matched_div, mis = _verify_forensic_replay_parity(orig_ep_fake, rep_info_div, [{"elapsed_time": 0.0, "chosen": 3}])
        self.assertFalse(matched_div)
        self.assertIn("termination_reason", mis)
        self.assertIn("damage_events_sequence", mis)
        self.assertIn("decision_trace_chosen_sequence", mis)
        #     (d) 观测槽一对一二分匹配：两槽近邻不得映到同一 ID，且标出不确定性
        class _ObsPt:
            def __init__(self, x, y, r=3.0):
                self.x, self.y, self.radius = x, y, r

        obs_2slots = {
            "obstacles": np.array([[10.0, 0.0, 0, 0, 3.0], [10.4, 0.2, 0, 0, 3.0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.float32),
            "obstacle_mask": np.array([1, 1, 0, 0, 0], dtype=np.int8),
        }
        m_1to1 = _match_obs_to_true_obstacles_1to1(obs_2slots, [_ObsPt(10.0, 0.0), _ObsPt(11.5, 0.3)], np.array([0.0, 0.0]), 0.0)
        self.assertEqual(len(m_1to1["slot_to_true"].values()), len(set(m_1to1["slot_to_true"].values())))
        self.assertTrue(m_1to1["matching_ambiguous"])
        #     (e) 13 个候选均无障撞但全撞墙 -> obs_collision_free=13 且 deploy_feasible=0
        r_wall_all = {
            "collided": np.zeros(13, dtype=bool),
            "wall_hit": np.ones(13, dtype=bool),
            "min_clear": np.full(13, 5.0, dtype=np.float32),
        }
        fh_wall = _summarize_fan_headroom(r_wall_all, d_safe=1.2)
        self.assertEqual(fh_wall["obs_collision_free_cands"], 13)
        self.assertEqual(fh_wall["deploy_feasible_cands"], 0)

        # 2) 验证 Phase 1A 清单冻结、防篡改、p1a_sysid_pred_only 禁用逆补偿及完整端到端极小 smoke 回归
        if cfm_ckpt.exists() and td3_ckpt.exists():
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                mp, msha = generate_and_freeze_phase1a_manifest(td_p / "p1a", smoke=True)
                mf, verified = verify_phase1a_manifest(mp, expected_manifest_sha256=msha)
                self.assertEqual(verified, msha)
                self.assertEqual(len(mf["arms"]), 4)
                self.assertEqual(mf["preregistered_protocol"]["inference_role"], "dev_diagnostic_only_not_confirmation")

                # 篡改拒绝
                raw = json.loads(mp.read_text(encoding="utf-8"))
                raw["arms"]["p1a_static_astar"]["enable_sysid_pred_only"] = True
                mp_bad = td_p / "bad_p1a.json"
                mp_bad.write_text(json.dumps(raw, indent=2), encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    verify_phase1a_manifest(mp_bad, expected_manifest_sha256=sha256_file(mp_bad))

                # 构造临时极小 1 例/套件（max_steps=15）验证全部 4 臂与取证端到端流程
                mini_suites_dir = td_p / "mini_suites"
                mini_suites_dir.mkdir(parents=True, exist_ok=True)
                mf_mini = copy.deepcopy(mf)
                tot_mini = 0
                for sname, smeta in mf_mini["suites"].items():
                    if sname == "continual_dynamic":
                        new_tracks = []
                        for t_idx, tm in enumerate(smeta["tracks"][:1]):
                            tobj = json.loads(Path(tm["path"]).read_text(encoding="utf-8"))
                            tobj["cases"] = tobj["cases"][:1]
                            tobj["seeds"] = [c["seed"] for c in tobj["cases"]]
                            tobj["env"]["max_steps"] = 15
                            for c in tobj["cases"]:
                                c.setdefault("env_overrides", {})["max_steps"] = 15
                            tp = mini_suites_dir / f"cont_t{t_idx}.json"
                            tp.write_text(json.dumps(tobj), encoding="utf-8")
                            new_tracks.append({"path": str(tp), "num_cases": 1, "sha256": sha256_file(tp)})
                            tot_mini += 1
                        smeta["tracks"] = new_tracks
                        smeta["num_cases"] = len(new_tracks)
                    else:
                        sobj = json.loads(Path(smeta["path"]).read_text(encoding="utf-8"))
                        sobj["cases"] = sobj["cases"][:1]
                        sobj["seeds"] = [c["seed"] for c in sobj["cases"]]
                        sobj["env"]["max_steps"] = 15
                        for c in sobj["cases"]:
                            c.setdefault("env_overrides", {})["max_steps"] = 15
                        sp = mini_suites_dir / f"{sname}.json"
                        sp.write_text(json.dumps(sobj), encoding="utf-8")
                        smeta["path"] = str(sp)
                        smeta["num_cases"] = 1
                        smeta["sha256"] = sha256_file(sp)
                        tot_mini += 1
                mf_mini["total_episodes_per_arm"] = tot_mini
                mp_mini = td_p / "p1a_mini" / "phase1a_diagnostics_manifest.json"
                mp_mini.parent.mkdir(parents=True, exist_ok=True)
                mp_mini.write_text(json.dumps(mf_mini, indent=2), encoding="utf-8")
                sha_mini = sha256_file(mp_mini)

                # 确认 p1a_sysid_pred_only 严格禁用逆补偿
                from runtime import load_checkpoint

                ba, enc, _ = load_checkpoint(td3_ckpt, "cpu")
                ag_sys, _ = _build_phase1a_agent_and_dec(mf_mini["arms"]["p1a_sysid_pred_only"], mf_mini, ba, enc, device="cpu")
                self.assertFalse(bool(getattr(ag_sys.inner_agent, "enable_compensation", True)))

                rep = run_phase1a_diagnostics(
                    mp_mini,
                    expected_manifest_sha256=sha_mini,
                    out_dir=td_p / "p1a_mini",
                    device="cpu",
                )
                self.assertEqual(len(rep["arms"]), 4)
                self.assertGreater(rep["arms"]["p1a_static_astar"]["static_astar_ep_mean_ms"], 0.0)
                self.assertIn("p1a_static_astar_lean_risk_vs_static_astar_all400", rep["paired_vs_ref"])
                self.assertIn("p1a_static_astar_lean_risk_vs_static_astar_core320", rep["paired_vs_ref"])
                self.assertIn("midleg_failure_forensics", rep)
                fr = rep["midleg_failure_forensics"]
                self.assertIn("verified_orig_failure_breakdown", fr)
                self.assertIn("verified_suspected_factor_counts", fr)
                self.assertTrue((td_p / "p1a_mini" / "phase1a_diagnostics_report.sha256").exists())

    def test_phase1b_ecs_single_variable_manifest_config_and_smoke_e2e(self):
        cfm_ckpt = Path("Results/coevo_experiments/fair_v2/dpw_step0/coevo_cfm_step0.pt")
        td3_ckpt = Path("Results/coevo_experiments/fair_v2/coevolution_fulltask_dream/round_1/td3/latest.pt")
        pre_ckpt = Path("Results/dynamic_v2_nowall_baselines/pretrain/TD3/pi1_direct/dynamic_pretrain_scheme_b_damage_full/open/seed_0/models/best.pt")
        val_p = Path("Results/shared_scenes/dynamic_v2/full/core/val_dynamic_8.json")
        if not (cfm_ckpt.exists() and td3_ckpt.exists() and pre_ckpt.exists() and val_p.exists()):
            self.skipTest("缺少正式预训练/高层检查点或 val_dynamic_8 套件")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1) 正式非 smoke 单变量配置严格对齐检验：两臂仅允许 training.learning_reward 与 experiment.phase1b_arm 不同
            cfg_b = build_phase1b_train_config(
                "ctrl_scheme_b",
                cfm_ckpt=cfm_ckpt,
                val_suite_path=val_p,
                output_root=td_p / "out_same",
                device="cuda",
                seed=0,
                num_envs=8,
                total_timesteps=1_000_000,
                smoke=False,
            )
            cfg_ecs = build_phase1b_train_config(
                "ctrl_legacy_plus_ecs",
                cfm_ckpt=cfm_ckpt,
                val_suite_path=val_p,
                output_root=td_p / "out_same",
                device="cuda",
                seed=0,
                num_envs=8,
                total_timesteps=1_000_000,
                smoke=False,
            )
            self.assertEqual(resolve_learning_reward(cfg_b["training"]["learning_reward"])["energy_coefficient"], 0.0)
            self.assertGreater(resolve_learning_reward(cfg_ecs["training"]["learning_reward"])["energy_coefficient"], 0.0)
            self.assertEqual(cfg_b["training"]["learning_reward"]["damage_coefficient"], 30.0)
            self.assertEqual(cfg_ecs["training"]["learning_reward"]["damage_coefficient"], 30.0)
            self.assertEqual(cfg_b["training"]["learning_reward"]["sustained_collision_penalty"], -5.0)
            self.assertEqual(cfg_ecs["training"]["learning_reward"]["sustained_collision_penalty"], -5.0)

            cfg_b_strip = copy.deepcopy(cfg_b)
            cfg_ecs_strip = copy.deepcopy(cfg_ecs)
            cfg_b_strip["training"].pop("learning_reward")
            cfg_ecs_strip["training"].pop("learning_reward")
            cfg_b_strip["experiment"].pop("phase1b_arm")
            cfg_ecs_strip["experiment"].pop("phase1b_arm")
            self.assertEqual(cfg_b_strip, cfg_ecs_strip)
            self.assertEqual(cfg_b["experiment"]["name"], "pi1_finetune")
            self.assertEqual(cfg_b["experiment"]["transfer_mode"], "actor_only")
            self.assertEqual(cfg_b["decision"]["device"], "cpu")
            self.assertTrue(cfg_b["evaluation"]["skip_final_test"])

            # 2) 清单冻结、校验与防篡改检验
            mp, msha = generate_and_freeze_phase1b_manifest(td_p / "p1b", smoke=True)
            mf, verified = verify_phase1b_manifest(mp, expected_manifest_sha256=msha)
            self.assertEqual(verified, msha)
            self.assertIn("Env/rewards.py", mf["code_sha256"])
            self.assertIn("trainer.py", mf["code_sha256"])

            raw_bad_rew = json.loads(mp.read_text(encoding="utf-8"))
            raw_bad_rew["reward_profiles"]["ctrl_scheme_b"]["damage_coefficient"] = 0.0
            mp_bad1 = td_p / "bad_p1b_rew.json"
            mp_bad1.write_text(json.dumps(raw_bad_rew, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_phase1b_manifest(mp_bad1, expected_manifest_sha256=sha256_file(mp_bad1))

            raw_bad_spec = json.loads(mp.read_text(encoding="utf-8"))
            raw_bad_spec["training_spec"]["transfer_mode"] = "actor_critic"
            mp_bad2 = td_p / "bad_p1b_spec.json"
            mp_bad2.write_text(json.dumps(raw_bad_spec, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_phase1b_manifest(mp_bad2, expected_manifest_sha256=sha256_file(mp_bad2))

            # 验证 RH-MPR train=OFF / select=OFF / eval=ON/OFF 与 487,500 Critic 更新口径锁死且篡改必拒
            self.assertFalse(mf["training_spec"]["rh_mpr_during_training"])
            self.assertFalse(mf["training_spec"]["rh_mpr_during_validation_selection"])
            self.assertEqual(mf["training_spec"]["rh_mpr_during_dev_eval"], ["off", "on"])
            self.assertEqual(mf["training_spec"]["expected_critic_updates_full"], 487_500)
            raw_bad_rh = json.loads(mp.read_text(encoding="utf-8"))
            raw_bad_rh["training_spec"]["rh_mpr_during_training"] = True
            mp_bad3 = td_p / "bad_p1b_rh.json"
            mp_bad3.write_text(json.dumps(raw_bad_rh, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_phase1b_manifest(mp_bad3, expected_manifest_sha256=sha256_file(mp_bad3))

            # 3) 构造极小临时验证套件 + 7 评估套件（各 1 例、max_steps=15）验证 trainer.py + 6 臂评估端到端无误
            mini_dir = td_p / "mini_p1b"
            mini_dir.mkdir(parents=True, exist_ok=True)
            val_obj = json.loads(val_p.read_text(encoding="utf-8"))
            val_obj["cases"] = val_obj["cases"][:1]
            val_obj["seeds"] = [c["seed"] for c in val_obj["cases"]]
            val_obj["env"]["max_steps"] = 15
            for c in val_obj["cases"]:
                c.setdefault("env_overrides", {})["max_steps"] = 15
            val_mini_p = mini_dir / "val_dynamic_8_mini.json"
            val_mini_p.write_text(json.dumps(val_obj), encoding="utf-8")

            mf_mini = copy.deepcopy(mf)
            mf_mini["val_dynamic_8"] = {"path": str(val_mini_p), "sha256": sha256_file(val_mini_p)}
            mf_mini["training_spec"]["total_timesteps"] = 30
            tot_mini = 0
            for sname, smeta in mf_mini["suites"].items():
                if sname == "continual_dynamic":
                    new_tracks = []
                    for t_idx, tm in enumerate(smeta["tracks"][:1]):
                        tobj = json.loads(Path(tm["path"]).read_text(encoding="utf-8"))
                        tobj["cases"] = tobj["cases"][:1]
                        tobj["seeds"] = [c["seed"] for c in tobj["cases"]]
                        tobj["env"]["max_steps"] = 15
                        for c in tobj["cases"]:
                            c.setdefault("env_overrides", {})["max_steps"] = 15
                        tp = mini_dir / f"cont_t{t_idx}.json"
                        tp.write_text(json.dumps(tobj), encoding="utf-8")
                        new_tracks.append({"path": str(tp), "num_cases": 1, "sha256": sha256_file(tp)})
                        tot_mini += 1
                    smeta["tracks"] = new_tracks
                    smeta["num_cases"] = len(new_tracks)
                else:
                    sobj = json.loads(Path(smeta["path"]).read_text(encoding="utf-8"))
                    sobj["cases"] = sobj["cases"][:1]
                    sobj["seeds"] = [c["seed"] for c in sobj["cases"]]
                    sobj["env"]["max_steps"] = 15
                    for c in sobj["cases"]:
                        c.setdefault("env_overrides", {})["max_steps"] = 15
                    sp = mini_dir / f"{sname}.json"
                    sp.write_text(json.dumps(sobj), encoding="utf-8")
                    smeta["path"] = str(sp)
                    smeta["num_cases"] = 1
                    smeta["sha256"] = sha256_file(sp)
                    tot_mini += 1
            mf_mini["total_eval_episodes_per_arm"] = tot_mini
            mp_mini = td_p / "p1b_run" / "phase1b_ecs_manifest.json"
            mp_mini.parent.mkdir(parents=True, exist_ok=True)
            mp_mini.write_text(json.dumps(mf_mini, indent=2), encoding="utf-8")
            sha_mini = sha256_file(mp_mini)

            rep = run_phase1b_ecs_control(
                mp_mini,
                expected_manifest_sha256=sha_mini,
                out_dir=td_p / "p1b_run",
                device="cpu",
            )
            self.assertEqual(rep["training_budget_ledger"]["ref_td3_latest"]["phase1b_new_env_steps"], 0)
            self.assertEqual(rep["training_budget_ledger"]["ctrl_scheme_b"]["phase1b_new_env_steps"], 30)
            self.assertEqual(rep["training_budget_ledger"]["ctrl_legacy_plus_ecs"]["phase1b_new_env_steps"], 30)
            # 30 步、batch_size=16、learning_starts=10、train_freq=1 -> 缓冲区满 16 后第 16..30 步共 15 次真实 Critic 更新
            self.assertEqual(rep["training_budget_ledger"]["ctrl_scheme_b"]["actual_critic_updates"], 15)
            self.assertEqual(rep["training_budget_ledger"]["ctrl_legacy_plus_ecs"]["actual_critic_updates"], 15)
            self.assertIn(rep["training_budget_ledger"]["ctrl_scheme_b"]["best_selected_step"], (0, 20, 30))
            self.assertIn(rep["training_budget_ledger"]["ctrl_legacy_plus_ecs"]["best_selected_step"], (0, 20, 30))
            self.assertEqual(rep["rh_mpr_scope"]["train"], "OFF")
            self.assertEqual(rep["rh_mpr_scope"]["validation_selection"], "OFF")
            self.assertEqual(rep["rh_mpr_scope"]["dev_eval"], ["OFF", "ON"])
            self.assertEqual(len(rep["eval_arms"]), 6)
            self.assertEqual(len(rep["paired_comparisons"]), 7)
            self.assertTrue((td_p / "p1b_run" / "phase1b_ecs_report.sha256").exists())

    def test_phase2a_closedloop_adapter_collection_and_smoke_e2e(self):
        cfm_ckpt = Path("Results/coevo_experiments/fair_v2/dpw_step0/coevo_cfm_step0.pt")
        ecs_ckpt = Path(
            "Results/coevo_experiments/fair_v2/coevo_v3_phase1b_ecs/train/ctrl_legacy_plus_ecs/"
            "TD3/pi1_finetune/ctrl_legacy_plus_ecs_seed0/closed/seed_0/models/best.pt"
        )
        if not (cfm_ckpt.exists() and ecs_ckpt.exists()):
            self.skipTest("缺少冻结 CFM_step0 或 Phase 1B ECS best.pt 检查点")

        from Decision.coevo.selector import CoEvoDreamSelector

        # 1) 恒等校准器前向与原始 JointFlowMatchingCapability.predict 严格数值等价
        dec_cfg = make_coevo_decision_config(
            "coevo_cfm", cfm_ckpt, device="cpu", enable_online_calibration=False, enable_nearfield_stress=False, seed=7
        )
        sel_ref = CoEvoDreamSelector(dec_cfg)
        ego_t = torch.randn((3, EGO_FEAT_DIM), dtype=torch.float32)
        obs_t = torch.zeros((3, CORRIDOR_MAX_OBSTACLES, OBS_FEAT_DIM), dtype=torch.float32)
        mask_t = torch.zeros((3, CORRIDOR_MAX_OBSTACLES), dtype=torch.float32)
        g1 = torch.Generator(device="cpu").manual_seed(12345)
        g2 = torch.Generator(device="cpu").manual_seed(12345)
        out_orig = sel_ref.model.predict(ego_t, obs_t, mask_t, kappa=0.75, num_samples=4, num_steps=4, cvar_alpha=0.25, generator=g1)
        ident_bundle = {
            "mode": "calib_only",
            "stress_weight": 0.0,
            "residual_head": None,
            "calibrator": {
                "eff_slope": [1.0, 1.0, 1.0, 1.0],
                "eff_intercept": [0.0, 0.0, 0.0, 0.0],
                "coll_logit_offset": 0.0,
                "fail_logit_offset": 0.0,
                "dmg_scale": 1.0,
                "apply_soft_risk_to_future": True,
            },
        }
        out_adap = predict_cfm_with_adapter(
            sel_ref.model, ego_t, obs_t, mask_t,
            adapter_bundle=ident_bundle, is_future_batch=False,
            kappa=0.75, num_samples=4, num_steps=4, cvar_alpha=0.25, generator=g2,
        )
        for key in ("cost_mean", "cost_ucb", "p_coll_mean", "p_coll_ucb", "p_fail_mean", "dmg_mean", "dmg_ucb"):
            self.assertTrue(torch.allclose(out_orig[key], out_adap[key], atol=1e-5), f"mismatch on {key}")

        # 2) +25 不可行硬门必须保持原始 p_coll_ucb_raw / dmg_ucb_raw，绝不因软校准偏移私自解封边；压力惩罚严格非负有界
        sel_ref.adapter_bundle = {"mode": "closedloop_full", "stress_weight": 0.6, "residual_head": None, "calibrator": ident_bundle["calibrator"]}
        pred_gate = {
            "cost_mean": np.zeros((1, 5), dtype=np.float64),
            "cost_ucb": np.zeros((1, 5), dtype=np.float64),
            "cost_mean_raw": np.zeros((1, 5), dtype=np.float64),
            "p_coll_mean": np.array([0.05], dtype=np.float64),
            "p_coll_ucb": np.array([0.08], dtype=np.float64),       # 软校准后 < 0.25
            "p_coll_ucb_raw": np.array([0.30], dtype=np.float64),   # 原始 > 0.25，必须仍触发 +25 硬门！
            "p_fail_mean": np.array([0.02], dtype=np.float64),
            "dmg_mean": np.array([0.01], dtype=np.float64),
            "dmg_ucb": np.array([0.02], dtype=np.float64),
            "dmg_ucb_raw": np.array([0.05], dtype=np.float64),
            "stress_pred": np.array([1.0], dtype=np.float64),
        }
        tot_s, feas_s = sel_ref._score_edges(pred_gate, 0.0, include_risk=True, is_future_batch=False)
        self.assertFalse(bool(feas_s[0]))
        self.assertGreater(float(tot_s[0]), 25.0)
        pred_gate_zero_stress = dict(pred_gate, stress_pred=np.array([0.0], dtype=np.float64))
        tot_s0, _ = sel_ref._score_edges(pred_gate_zero_stress, 0.0, include_risk=True, is_future_batch=False)
        self.assertAlmostEqual(float(tot_s[0] - tot_s0[0]), 0.6, places=6)

        # 3) 宿主等权 CP95 保守上界（不除以 L）+ 逐边裁剪部署一致二分 + 损耗独立阳性宿主覆盖门槛
        from Decision.coevo.closedloop_adapter import (
            _clopper_pearson_upper,
            apply_global_calibrator_to_samples,
            deployed_edge_mean_probs_np,
            host_equal_weight_mean_np,
        )

        # (3a) 独立宿主不足门槛 -> 严格回退 offset=0 / dmg_scale=1
        cal_small = fit_closedloop_global_calibrator(
            cost_pred_mean_norm=np.zeros((20, 4), dtype=np.float64),
            cost_true_norm=np.zeros((20, 4), dtype=np.float64),
            succ_mask=np.ones(20, dtype=bool),
            p_coll_pred_mean=np.full(20, 0.15, dtype=np.float64),
            y_coll=np.zeros(20, dtype=np.float64),
            p_fail_pred_mean=np.full(20, 0.05, dtype=np.float64),
            y_fail=np.zeros(20, dtype=np.float64),
            dmg_pred_mean=np.full(20, 0.05, dtype=np.float64),
            y_dmg=np.zeros(20, dtype=np.float64),
            host_ids=np.arange(20, dtype=np.int64) // 2,  # 仅 10 个独立宿主 < min_hosts_for_risk_shift=20
            min_hosts_for_risk_shift=20,
        )
        self.assertEqual(cal_small["coll_logit_offset"], 0.0)
        self.assertEqual(cal_small["dmg_scale"], 1.0)
        self.assertTrue(cal_small["fit_diagnostics"]["coll"]["fallback_triggered"])
        self.assertTrue(cal_small["fit_diagnostics"]["dmg"]["fallback_triggered"])

        # (3b) Codex 110 宿主全阴反例（每宿主 9 段）：目标必须为宿主 CP95 上界本身 (~3.2979%，绝不除以 L 降到 1%)，
        #      且损耗因阳性宿主=0 < 5 严格回退 dmg_scale=1.0！
        n_hosts_110 = 110
        legs_per_h = 9
        n_legs_110 = n_hosts_110 * legs_per_h
        h_ids_110 = np.repeat(np.arange(n_hosts_110, dtype=np.int64), legs_per_h)
        logit_5pct = math.log(0.05 / 0.95)
        coll_logits_110 = np.full((n_legs_110, 8), logit_5pct, dtype=np.float64)
        cal_110 = fit_closedloop_global_calibrator(
            cost_pred_mean_norm=np.zeros((n_legs_110, 4), dtype=np.float64),
            cost_true_norm=np.zeros((n_legs_110, 4), dtype=np.float64),
            succ_mask=np.ones(n_legs_110, dtype=bool),
            p_coll_pred_mean=np.full(n_legs_110, 0.05, dtype=np.float64),
            y_coll=np.zeros(n_legs_110, dtype=np.float64),
            p_fail_pred_mean=np.full(n_legs_110, 0.05, dtype=np.float64),
            y_fail=np.zeros(n_legs_110, dtype=np.float64),
            dmg_pred_mean=np.full(n_legs_110, 0.05, dtype=np.float64),
            y_dmg=np.zeros(n_legs_110, dtype=np.float64),
            host_ids=h_ids_110,
            coll_logit_s=coll_logits_110,
            fail_logit_s=coll_logits_110,
            temp=1.0,
            min_hosts_for_risk_shift=20,
            min_pos_hosts_for_dmg_scale=5,
        )
        expected_cp95_110 = _clopper_pearson_upper(0, 110, alpha=0.05)
        self.assertAlmostEqual(
            cal_110["fit_diagnostics"]["coll"]["p_target_host_equal_conservative"],
            expected_cp95_110,
            places=6,
        )
        # 下调温和收缩后部署均值必须仍 >= CP95 保守上界（约 3.2979%）
        self.assertGreaterEqual(
            cal_110["fit_diagnostics"]["coll"]["deployed_host_equal_mean_after"],
            expected_cp95_110 - 1e-6,
        )
        # 损耗阳性宿主 0 < 5 -> 严格回退 dmg_scale=1.0
        self.assertEqual(cal_110["dmg_scale"], 1.0)
        self.assertTrue(cal_110["fit_diagnostics"]["dmg"]["fallback_triggered"])

        # (3c) Codex ±20 裁剪一致反例：deployed_edge_mean_probs_np 必须与 apply_global_calibrator_to_samples 逐位一致 (0.49955)
        z_pm20 = np.array([[-20.0] * 8, [20.0] * 8], dtype=np.float64)
        ep_pm20 = deployed_edge_mean_probs_np(z_pm20, 0.0)
        self.assertAlmostEqual(float(np.mean(ep_pm20)), 0.49955, places=6)
        agg_pm20 = apply_global_calibrator_to_samples(
            cost_s=torch.zeros((2, 8, 5), dtype=torch.float32),
            coll_logit_s=torch.as_tensor(z_pm20, dtype=torch.float32),
            fail_logit_s=torch.as_tensor(z_pm20, dtype=torch.float32),
            dmg_s=torch.zeros((2, 8), dtype=torch.float32),
            ver_dmg_raw_s=torch.zeros((2, 8), dtype=torch.float32),
            temp=1.0,
            online_risk_bias=0.0,
            kappa=0.75,
            cvar_alpha=0.25,
            calibrator=ident_bundle["calibrator"],
            is_future_batch=False,
        )
        self.assertAlmostEqual(
            float(agg_pm20["p_coll_mean"].mean().item()),
            host_equal_weight_mean_np(ep_pm20, np.array([0, 1], dtype=np.int64)),
            places=6,
        )

        # (3d) Codex 右端限幅饱和反例（110×9 全阴、冻结预测 p=0.001, K=8）：offset 饱和 +1.0 但部署均值 0.271362% < 3.297919%，
        #      必须显式标记 target_met=False, upper_offset_saturated=True, fit_status="upper_bound_saturated_below_target" 与精确 shortfall！
        logit_001 = math.log(0.001 / 0.999)
        fail_logits_low = np.full((n_legs_110, 8), logit_001, dtype=np.float64)
        cal_sat = fit_closedloop_global_calibrator(
            cost_pred_mean_norm=np.zeros((n_legs_110, 4), dtype=np.float64),
            cost_true_norm=np.zeros((n_legs_110, 4), dtype=np.float64),
            succ_mask=np.ones(n_legs_110, dtype=bool),
            p_coll_pred_mean=np.full(n_legs_110, 0.05, dtype=np.float64),
            y_coll=np.zeros(n_legs_110, dtype=np.float64),
            p_fail_pred_mean=np.full(n_legs_110, 0.001, dtype=np.float64),
            y_fail=np.zeros(n_legs_110, dtype=np.float64),
            dmg_pred_mean=np.full(n_legs_110, 0.05, dtype=np.float64),
            y_dmg=np.zeros(n_legs_110, dtype=np.float64),
            host_ids=h_ids_110,
            coll_logit_s=coll_logits_110,
            fail_logit_s=fail_logits_low,
            temp=1.0,
            min_hosts_for_risk_shift=20,
            min_pos_hosts_for_dmg_scale=5,
        )
        fdiag = cal_sat["fit_diagnostics"]["fail"]
        self.assertAlmostEqual(cal_sat["fail_logit_offset"], 1.0, places=6)
        self.assertFalse(fdiag["target_met"])
        self.assertTrue(fdiag["upper_offset_saturated"])
        self.assertEqual(fdiag["fit_status"], "upper_bound_saturated_below_target")
        self.assertAlmostEqual(fdiag["deployed_host_equal_mean_after"], 1.0 / (1.0 + math.exp(-(logit_001 + 1.0))), places=6)
        self.assertAlmostEqual(fdiag["target_shortfall"], expected_cp95_110 - fdiag["deployed_host_equal_mean_after"], places=6)
        self.assertTrue(cal_sat["fit_diagnostics"]["coll"]["target_met"])
        self.assertEqual(cal_sat["fit_diagnostics"]["coll"]["fit_status"], "target_met")

        rh = ClosedLoopResidualHead()
        de_out, sp_out = rh(torch.randn(5, 128), torch.randn(5, 10))
        self.assertTrue(bool(torch.all(de_out.abs() <= 1.5 + 1e-6)))
        self.assertTrue(bool(torch.all((sp_out >= 0.0) & (sp_out <= 2.0))))

        # 4) 分航段分离后局部净空代理指标 + Codex 反例 A（同控制步冷却窗中段撞障后切点，碰撞严格归第 1 段而不漏归第 2 段）
        #    + Codex 反例 B（Sm 先 log1p 再标准化，严格对齐 train_capability.py:_transform_cost_raw）
        class _ObsO:
            def __init__(self, x, y, r):
                self.x, self.y, self.radius = x, y, r

        clr_m = compute_leg_substep_clearance_metrics(
            np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]], dtype=np.float64),
            None,
            [_ObsO(5.0, 7.0, 2.0)],
            boat_radius=2.795,
            t_start=0.05,
            dt=0.05,
            stress_clear_thresh=4.0,
        )
        self.assertAlmostEqual(clr_m["post_sep_min_clear_m"], 7.0 - 4.795, places=4)
        self.assertGreater(clr_m["post_sep_low_clear_frac_4m"], 0.0)
        self.assertGreater(clr_m["post_sep_low_clear_area_4m"], 0.0)
        self.assertTrue(0.0 <= compute_leg_stress_target(rh_interventions=3, ctrl_steps=20, low_clear_area_4m=0.4, leg_coll=False, dmg_delta=0.0) <= 2.0)

        from experiments.coevo_benchmark.run_phase2a_coevolution import (
            _Phase2ACollectionSelector,
            _collect_forbidden_seeds,
        )

        # Codex 反例 A：冷却窗内中段碰撞后到达 WP0 切入回基地航段，验证第 1 段 leg_coll=True(1 substep) 而第 2 段 leg_coll=False(0 substep)
        env_mid = USVEnv(
            num_waypoints=1,
            waypoints=[[40.79392, 52.998]],
            obstacles=[{"x": 47.5, "y": 50.0, "radius": 4.0, "vx": 0.0, "vy": 0.0}],
            vortices=[],
            start=(40.0, 50.0),
            goal=(10.0, 50.0),
            closed_loop=False,
            target_selection="nearest_on_reach",
            background_current=(0.0, 0.0),
            perception_noise=False,
            initial_heading=0.0,
            max_steps=1,
        )
        try:
            base_mid = CoEvoDreamSelector(dec_cfg)
            col_mid = _Phase2ACollectionSelector(base_mid, env_mid, host_idx=0, host_seed=7, split="train", explore_prob=0.0)
            env_mid.target_selector = col_mid
            env_mid.reset(seed=7)
            env_mid.robot.velocity_r = np.array([4.5, 0.0, 0.0])
            env_mid.damage = 0.35
            env_mid._last_damage_time["obs_0"] = -0.3  # 处于 1.0s 冷却窗内，碰撞不加损但必须归属第 1 航段！
            # 手动同步第 1 段起点 damage 以隔离冷却窗验证
            col_mid._active_leg["start_dmg"] = 0.35
            env_mid.step(np.array([0.0, 0.0], dtype=np.float32))
            self.assertEqual(len(col_mid.leg_records), 2)
            leg1, leg2 = col_mid.leg_records[0], col_mid.leg_records[1]
            self.assertTrue(leg1["reached_intended"])
            self.assertTrue(leg1["leg_coll"])
            self.assertGreaterEqual(leg1["leg_coll_substeps"], 1)
            self.assertAlmostEqual(leg1["dmg_delta"], 0.0, places=6)
            self.assertEqual(leg2["chosen_wp"], -1)
            self.assertFalse(leg2["leg_coll"])
            self.assertEqual(leg2["leg_coll_substeps"], 0)
            self.assertGreater(leg2["t_end"], leg2["t_start"])

            # Codex 反例 B：核验 cost_norm_4[3] 使用 log1p(d_sm) 再按 norm_stats 标准化
            col_sm = _Phase2ACollectionSelector(base_mid, env_mid, host_idx=1, host_seed=8, split="train", explore_prob=0.0)
            ns = base_mid.model_meta["norm_stats"]
            c_mean3 = float(ns["cost_mean"][3])
            c_std3 = float(ns["cost_std"][3])
            col_sm._active_leg = {
                "decision_idx": 0,
                "chosen_wp": 0,
                "g_cfm_wp": 0,
                "g_lowcost_wp": 0,
                "behavior": "default",
                "choose_prob": 1.0,
                "start_pl": 0.0,
                "start_pt": 0.0,
                "start_ec": 0.0,
                "start_sm": 0.0,
                "start_dmg": 0.0,
                "start_coll_substeps": 0,
                "start_traj_idx": 0,
                "start_visited": np.zeros(1, dtype=np.int8),
                "h_leg": np.zeros(128, dtype=np.float32),
                "cost_mean_raw": np.zeros(5, dtype=np.float32),
                "cost_ucb_raw": np.zeros(5, dtype=np.float32),
                "p_coll_mean_raw": 0.05,
                "p_coll_ucb_raw": 0.08,
                "p_fail_mean_raw": 0.02,
                "dmg_mean_raw": 0.01,
                "dmg_ucb_raw": 0.02,
                "cost_s_raw": np.zeros((4, 5), dtype=np.float32),
                "coll_logit_s": np.zeros(4, dtype=np.float32),
                "fail_logit_s": np.zeros(4, dtype=np.float32),
                "dmg_s": np.zeros(4, dtype=np.float32),
                "ver_dmg_raw_s": np.zeros(4, dtype=np.float32),
            }
            ctx_sm = env_mid.decision_context()
            ctx_sm["metrics"] = {
                "path_length": 50.0,
                "elapsed_time": 20.0,
                "energy_proxy": 30000.0,
                "path_smoothness": 10.0,
            }
            col_sm._settle_active_leg(ctx_sm, is_episode_end=False)
            self.assertEqual(len(col_sm.leg_records), 1)
            rec_sm = col_sm.leg_records[0]
            self.assertAlmostEqual(float(rec_sm["cost_raw_4"][3]), 10.0, places=5)
            expected_norm_sm = (math.log1p(10.0) - c_mean3) / max(c_std3, 1e-6)
            self.assertAlmostEqual(float(rec_sm["cost_norm_4"][3]), expected_norm_sm, places=5)
        finally:
            env_mid.close()

        # Codex 反例 C：三份历史冻结清单（holdout50k / step3b_probe / confirm400k）全部命中且审计非零种子，
        # 且 Step 4 真实海况运行种子（如 420002）必须纳入 forbidden 集合！
        forbidden_all, hist_audit = _collect_forbidden_seeds(require_historical=True)
        for hkey in ("holdout50k", "step3b_probe", "confirm400k"):
            self.assertIn(hkey, hist_audit)
            self.assertTrue(hist_audit[hkey]["found"], f"{hkey} manifest not found")
            self.assertGreater(hist_audit[hkey]["num_seeds_audited"], 0, f"{hkey} audited 0 seeds")
        self.assertIn(420002, forbidden_all)
        self.assertGreaterEqual(hist_audit["confirm400k"]["num_seeds_audited"], 843)

        # 5) Phase 2A 清单冻结、零重叠核验、防篡改与真实极小端到端 smoke 回归（含持久化数据集与默认 4 臂同 head 消融）
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mp, msha = generate_and_freeze_phase2a_manifest(td_p / "p2a", smoke=True)
            mf, verified = verify_phase2a_manifest(mp, expected_manifest_sha256=msha)
            self.assertEqual(verified, msha)
            self.assertTrue(mf["seed_and_scene_disjointness_verified"])
            self.assertIn("Decision/coevo/closedloop_adapter.py", mf["code_sha256"])

            raw_bad = json.loads(mp.read_text(encoding="utf-8"))
            raw_bad["preregistered_protocol"]["adapter_invariants"]["ot_cfm_frozen"] = False
            mp_bad = td_p / "bad_p2a.json"
            mp_bad.write_text(json.dumps(raw_bad, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_phase2a_manifest(mp_bad, expected_manifest_sha256=sha256_file(mp_bad))

            # 构造极小 1 例/dev-suite（max_steps=15）端到端验证采集→落盘→拟合→训练→val_select 诊断→默认 4 臂 dev 评估
            mini_dir = td_p / "mini_p2a_dev"
            mini_dir.mkdir(parents=True, exist_ok=True)
            mf_mini = copy.deepcopy(mf)
            tot_dev = 0
            for sname, smeta in mf_mini["dev_suites"].items():
                if sname == "continual_dynamic":
                    new_tracks = []
                    for t_idx, tm in enumerate(smeta["tracks"][:1]):
                        tobj = json.loads(Path(tm["path"]).read_text(encoding="utf-8"))
                        tobj["cases"] = tobj["cases"][:1]
                        tobj["seeds"] = [c["seed"] for c in tobj["cases"]]
                        tobj["env"]["max_steps"] = 15
                        for c in tobj["cases"]:
                            c.setdefault("env_overrides", {})["max_steps"] = 15
                        tp = mini_dir / f"cont_t{t_idx}.json"
                        tp.write_text(json.dumps(tobj), encoding="utf-8")
                        new_tracks.append({"path": str(tp), "num_cases": 1, "sha256": sha256_file(tp)})
                        tot_dev += 1
                    smeta["tracks"] = new_tracks
                    smeta["num_cases"] = len(new_tracks)
                else:
                    sobj = json.loads(Path(smeta["path"]).read_text(encoding="utf-8"))
                    sobj["cases"] = sobj["cases"][:1]
                    sobj["seeds"] = [c["seed"] for c in sobj["cases"]]
                    sobj["env"]["max_steps"] = 15
                    for c in sobj["cases"]:
                        c.setdefault("env_overrides", {})["max_steps"] = 15
                    sp = mini_dir / f"{sname}.json"
                    sp.write_text(json.dumps(sobj), encoding="utf-8")
                    smeta["path"] = str(sp)
                    smeta["num_cases"] = 1
                    smeta["sha256"] = sha256_file(sp)
                    tot_dev += 1
            mf_mini["total_dev_episodes_per_arm"] = tot_dev
            mp_mini = td_p / "p2a_run" / "phase2a_coevolution_manifest.json"
            mp_mini.parent.mkdir(parents=True, exist_ok=True)
            mp_mini.write_text(json.dumps(mf_mini, indent=2), encoding="utf-8")
            sha_mini = sha256_file(mp_mini)

            rep = run_phase2a_coevolution(
                mp_mini,
                expected_manifest_sha256=sha_mini,
                out_dir=td_p / "p2a_run",
                device="cpu",
            )
            self.assertEqual(rep["collection_ledger"]["total_hosts"], 10)
            self.assertGreater(rep["collection_ledger"]["total_legs"], 0)
            self.assertTrue((td_p / "p2a_run" / "phase2a_collected_legs.npz").exists())
            self.assertTrue((td_p / "p2a_run" / "phase2a_collected_legs.sha256").exists())
            self.assertEqual(len(rep["dev_eval_arms"]), 4)
            self.assertIn("p2a_closedloop_eff_only", rep["dev_eval_arms"])
            self.assertIn("p2a_closedloop_cfm_vs_calib_only_all400", rep["paired_comparisons"])
            self.assertIn("both_cf_success_sensitivity", rep["paired_comparisons"]["p2a_closedloop_cfm_vs_calib_only_all400"])
            for aname, rstat in rep["val_select_same_sample_routing_diagnostics"].get("arms", {}).items():
                self.assertEqual(rstat["hard_gate_flips_vs_ref"], 0, f"hard gate flipped on {aname}")
            self.assertTrue((td_p / "p2a_run" / "phase2a_coevolution_report.sha256").exists())

    def test_xdiag_routing_leverage_manifest_fork_latch_and_smoke_e2e(self):
        from experiments.coevo_benchmark.run_phase2a_coevolution import DEFAULT_ECS_BEST_CKPT
        from experiments.coevo_benchmark.run_step3a_orthogonal import DEFAULT_CFM_STEP0_CKPT
        from experiments.coevo_benchmark.run_step3b_capability_probe import DEFAULT_TD3_CKPT

        cfm_ckpt = Path(DEFAULT_CFM_STEP0_CKPT)
        ecs_ckpt = Path(DEFAULT_ECS_BEST_CKPT)
        td3_ckpt = Path(DEFAULT_TD3_CKPT)
        if not (cfm_ckpt.exists() and ecs_ckpt.exists() and td3_ckpt.exists()):
            self.skipTest("缺少冻结 CFM_step0 / ECS_best / TD3 检查点")

        from experiments.coevo_benchmark.run_xdiag_routing_leverage import (
            _XDiagHostCollector,
            _collect_xdiag_forbidden_seeds,
            _score_rule_on_snapshot,
            _summarize_2x2_contrast,
            generate_and_freeze_xdiag_manifest,
            run_single_leg_exact_fork,
            run_xdiag_routing_leverage,
            verify_xdiag_manifest,
        )

        # 0a) Codex 反例 1：first_hop_totals 必须包含首跳 mat[0, j] + cont_costs_map[j]（首跳 [0,10]、续程 [5,2] -> 总分 [5,12], margin=7）
        class _FakeRuleSel:
            def _score_edges(self, pred, cur_damage, *, context=None, pairs=None, include_risk=True, is_future_batch=False):
                if not is_future_batch:
                    return np.array([0.0, 10.0], dtype=np.float64), np.array([True, True], dtype=bool)
                # fut_coords = [(1,2),(1,3),(2,1),(2,3)]:
                # 从 1 出发走 1->2->3 代价 = (1,2)+(2,3) = 2+3 = 5；从 2 出发走 2->1->3 代价 = (2,1)+(1,3) = 1+1 = 2
                return np.array([2.0, 1.0, 1.0, 3.0], dtype=np.float64), np.array([True, True, True, True], dtype=bool)

        rr_ce = _score_rule_on_snapshot(
            _FakeRuleSel(),
            context={"damage": 0.0},
            remaining=np.array([0, 1], dtype=np.int32),
            imm_pairs=[(np.zeros(2), np.ones(2), True), (np.zeros(2), np.ones(2), True)],
            fut_pairs=[(np.zeros(2), np.ones(2), False)] * 4,
            fut_coords=[(1, 2), (1, 3), (2, 1), (2, 3)],
            imm_pred={},
            fut_pred={},
        )
        self.assertAlmostEqual(float(rr_ce["first_hop_totals"][0]), 5.0, places=6)
        self.assertAlmostEqual(float(rr_ce["first_hop_totals"][1]), 12.0, places=6)
        self.assertAlmostEqual(float(rr_ce["margin_1_2"]), 7.0, places=6)
        self.assertEqual(rr_ce["winner_local"], 0)

        # 0b) Codex 反例 3：旧栈双分支仅预算截断/超时（无碰撞/无瘫痪）、新栈双安全且 alt 更短 -> 绝不可计作 true_safety_rank_flip 或 rescue！
        synth_leg_trunc = {
            "arrival_exact": {"reached": False, "collision": False, "safe_reached": False, "damage_delta": 0.0, "leg_pl_m": 10.0, "incidental_visits": []},
            "paralyzed": False, "hit_leg_budget": True, "truncated": False, "rh_interventions": 0, "rh_timeout_fallbacks": 0,
        }
        synth_leg_safe = {
            "arrival_exact": {"reached": True, "collision": False, "safe_reached": True, "damage_delta": 0.0, "leg_pl_m": 10.0, "incidental_visits": []},
            "paralyzed": False, "hit_leg_budget": False, "truncated": False, "rh_interventions": 0, "rh_timeout_fallbacks": 0,
        }
        synth_cont_trunc = {
            "success": False, "collision_after_fork": False, "cf_success_after_fork": False, "paralyzed": False,
            "truncated": True, "hit_cont_budget": False, "damage_delta": 0.0, "rem_pl_m": 500.0, "rem_pt_s": 200.0, "rem_ec": 1e5, "rem_sm": 5.0,
            "rh_interventions": 0, "rh_timeout_fallbacks": 0,
        }
        synth_cont_safe_b = dict(synth_cont_trunc, success=True, cf_success_after_fork=True, truncated=False, rem_pl_m=420.0)
        synth_cont_safe_a = dict(synth_cont_trunc, success=True, cf_success_after_fork=True, truncated=False, rem_pl_m=380.0)
        synth_rec = {
            "flip_both_within_025": True, "flip_alt_above_025_only": False, "flip_base_above_025_only": False,
            "flip_both_above_025": False, "alt_genuinely_unblocked_by_alt_rule": False,
            "leg_forks": {"ecs_off": {"base": synth_leg_trunc, "alt": synth_leg_trunc}, "ecs_on": {"base": synth_leg_safe, "alt": synth_leg_safe}},
            "cont_forks": {"ecs_off": {"base": synth_cont_trunc, "alt": synth_cont_trunc}, "ecs_on": {"base": synth_cont_safe_b, "alt": synth_cont_safe_a}},
        }
        s2x2 = _summarize_2x2_contrast([synth_rec], stack_a="ecs_off", stack_b="ecs_on", contrast_label="synth")
        self.assertEqual(s2x2["leg_true_safety_rescue_on_alt"], 0)
        self.assertEqual(s2x2["leg_old_stack_budget_or_trunc_only_on_alt"], 1)
        self.assertEqual(s2x2["cont_true_safety_rank_flip_hosts"], 0)
        self.assertEqual(s2x2["cont_old_stack_budget_or_trunc_hosts"], 1)

        # 1) 排重验证：73000..73029 与所有历史段（含 Step4 海况种子 420002 与 Phase 2A 72000..72179）零重叠
        forb, audit = _collect_xdiag_forbidden_seeds(require_historical=True)
        self.assertIn(420002, forb)
        self.assertIn(72000, forb)
        self.assertIn(72179, forb)
        self.assertEqual(set(range(73000, 73030)) & forb, set())
        self.assertTrue(audit["phase2a_nominal_hosts"]["found"])
        self.assertEqual(audit["phase2a_nominal_hosts"]["num_seeds_audited"], 180)

        # 2) 精确到达子步锁存测试：构造“先在第 1 控制步中段无撞到达 WP0，再于该控制步剩余子步撞障”的反例，
        #    验证 arrival_exact 锁存 safe_reached=True(coll=False) 而 step_end 诚实记录 coll=True！
        env_latch = USVEnv(
            num_waypoints=2,
            waypoints=[[40.4, 52.98], [10.0, 50.0]],
            obstacles=[{"x": 47.5, "y": 50.0, "radius": 4.0, "vx": 0.0, "vy": 0.0}],
            vortices=[],
            start=(40.0, 50.0),
            goal=(10.0, 50.0),
            closed_loop=False,
            target_selection="nearest_on_reach",
            background_current=(0.0, 0.0),
            perception_noise=False,
            initial_heading=0.0,
            max_steps=5,
        )

        class _ZeroActAgent:
            def act(self, state, deterministic=True):
                return np.zeros(2, dtype=np.float32)

        try:
            env_latch.reset(seed=7)
            env_latch.robot.velocity_r = np.array([4.5, 0.0, 0.0])
            # 距 WP0=(43.1,50.0) 仅 3.1m，到达半径 3.0m -> 第 1 子步(t=0.05s, x=40.225) 无撞到达 WP0，
            # 随后残余子步继续前冲至 x=41.205 撞上 obs(48,50,r=4)!
            fres = run_single_leg_exact_fork(
                env_latch,
                cand_wp=0,
                base_agent=_ZeroActAgent(),
                encoder=lambda obs: np.zeros(45, dtype=np.float32),
                enable_rh_mpr=False,
                refine_config={},
                max_leg_steps=5,
                max_leg_substeps=50,
            )
            self.assertTrue(fres["arrival_exact"]["latched_at_exact_substep"])
            self.assertTrue(fres["arrival_exact"]["reached"])
            self.assertFalse(fres["arrival_exact"]["collision"])
            self.assertTrue(fres["arrival_exact"]["safe_reached"])
            self.assertTrue(fres["step_end"]["collision"])
            self.assertLess(fres["arrival_exact"]["leg_pt_s"], fres["step_end"]["leg_pt_s"])

            # 2b) Codex 反例 2：从 _next_control_substep=1（残余 9 子步）分叉、max_leg_steps=2/max_leg_substeps=20，
            #     下一整控制步若会超 20 必须提前截断，实际子步严格 == 19 <= 20（绝不跑到 29）！
            env_latch.reset(seed=7)
            env_latch._next_control_substep = 1
            fres_cap = run_single_leg_exact_fork(
                env_latch,
                cand_wp=1,
                base_agent=_ZeroActAgent(),
                encoder=lambda obs: np.zeros(45, dtype=np.float32),
                enable_rh_mpr=False,
                refine_config={},
                max_leg_steps=2,
                max_leg_substeps=20,
            )
            self.assertEqual(fres_cap["init_partial_substeps"], 9)
            self.assertEqual(fres_cap["actual_substeps"], 19)
            self.assertLessEqual(fres_cap["actual_substeps"], 20)
            self.assertTrue(fres_cap["hit_leg_budget"])

            # 2c) Codex D=0.95 反例：t=0.05 精确无撞到达 WP0，t=0.20 残余子步才碰撞瘫痪 D=1.0；
            #     arrival_exact.paralyzed 必须为 False、step_end.paralyzed 为 True，且旧新栈填入同一分叉时 rescue=0、exact par=0！
            env_latch.reset(seed=7)
            env_latch.robot.velocity_r = np.array([4.5, 0.0, 0.0])
            env_latch.damage = 0.95
            fres_par = run_single_leg_exact_fork(
                env_latch,
                cand_wp=0,
                base_agent=_ZeroActAgent(),
                encoder=lambda obs: np.zeros(45, dtype=np.float32),
                enable_rh_mpr=False,
                refine_config={},
                max_leg_steps=5,
                max_leg_substeps=50,
            )
            self.assertTrue(fres_par["arrival_exact"]["safe_reached"])
            self.assertFalse(fres_par["arrival_exact"]["paralyzed"])
            self.assertTrue(fres_par["step_end"]["paralyzed"])
            same_par_rec = {
                "flip_both_within_025": True, "flip_alt_above_025_only": False, "flip_base_above_025_only": False,
                "flip_both_above_025": False, "alt_genuinely_unblocked_by_alt_rule": False,
                "leg_forks": {
                    "ecs_off": {"base": fres_par, "alt": fres_par},
                    "ecs_on": {"base": fres_par, "alt": fres_par},
                },
                "cont_forks": None,
            }
            s_par = _summarize_2x2_contrast([same_par_rec], stack_a="ecs_off", stack_b="ecs_on", contrast_label="d95")
            self.assertEqual(s_par["leg_true_safety_rescue_on_alt"], 0)
            self.assertEqual(s_par["single_leg_exact"]["ecs_off"]["alt_par"], 0)
            self.assertEqual(s_par["single_leg_exact"]["ecs_on"]["alt_par"], 0)
            self.assertEqual(s_par["single_leg_exact"]["ecs_off"]["alt_step_end_par"], 1)
        finally:
            env_latch.close()

        # 3) 清单冻结、防篡改与 4 宿主 smoke 端到端回归（含快照 .npz 落盘、2x2 分叉账本、历史 Phase2A 归因）
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mp, msha = generate_and_freeze_xdiag_manifest(td_p / "xd", smoke=True)
            mf, verified = verify_xdiag_manifest(mp, expected_manifest_sha256=msha)
            self.assertEqual(verified, msha)
            self.assertTrue(mf["seed_and_scene_disjointness_verified"])
            self.assertEqual(mf["nominal_hosts_suite"]["num_hosts"], 4)

            raw_bad = json.loads(mp.read_text(encoding="utf-8"))
            raw_bad["preregistered_protocol"]["fork_selection_rule"]["freeze_domain_at_current_time"] = True
            mp_bad = td_p / "bad_xd.json"
            mp_bad.write_text(json.dumps(raw_bad, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_xdiag_manifest(mp_bad, expected_manifest_sha256=sha256_file(mp_bad))

            rep = run_xdiag_routing_leverage(mp, expected_manifest_sha256=msha, out_dir=td_p / "xd", device="cpu")
            self.assertEqual(rep["routing_leverage_summary"]["total_hosts"], 4)
            self.assertGreater(rep["routing_leverage_summary"]["total_multi_candidate_snapshots"], 0)
            self.assertTrue((td_p / "xd" / "xdiag_snapshots.npz").exists())
            self.assertTrue((td_p / "xd" / "xdiag_snapshots.sha256").exists())
            self.assertTrue((td_p / "xd" / "xdiag_report.sha256").exists())
            # 核验 NPZ 内逐样本 logits 与候选矩阵完整落盘
            npz = np.load(td_p / "xd" / "xdiag_snapshots.npz")
            self.assertIn("s0000_imm_coll_logit_s", npz.files)
            self.assertIn("s0000_mat_ref", npz.files)
            self.assertEqual(npz["s0000_mat_ref"].dtype, np.float64)
            self.assertIn("s0000_mat_X0_half_coll_risk", npz.files)
            self.assertIn("s0000_mat_X3_gate_045", npz.files)
            # 核验所有 4 个对照（含严格单因素 X3_vs_X2）与方向四分互斥完备、以及真实子步总账
            ledger = rep["fork_budget_ledger"]["actual_substeps_ledger"]
            self.assertEqual(
                ledger["host_rollout_substeps"]
                + ledger["single_leg_fork_substeps"]
                + ledger["continuation_fork_substeps"]
                + ledger["historical_phase2a_substeps"],
                ledger["total_simulation_substeps"],
            )
            for cname in ("X0_vs_ref", "X1_vs_ref", "X2_vs_ref", "X3_vs_X2"):
                cs = rep["routing_leverage_summary"]["contrasts"][cname]
                self.assertEqual(
                    cs["flip_both_within_025_snapshots"]
                    + cs["flip_alt_above_025_only_snapshots"]
                    + cs["flip_base_above_025_only_snapshots"]
                    + cs["flip_both_above_025_snapshots"],
                    cs["flip_snapshots"],
                )
                self.assertLessEqual(cs["primary_first_flip_hosts_selected"], 4)
                self.assertEqual(
                    cs["continuation_covered_hosts"] + cs["continuation_skipped_over_budget_hosts"],
                    cs["primary_first_flip_hosts_selected"],
                )
            if rep["historical_phase2a_attribution"].get("ran"):
                self.assertIn("p2a_only_eff_affine", rep["historical_phase2a_attribution"]["variants"])
                self.assertIn("p2a_only_pos_risk_offset", rep["historical_phase2a_attribution"]["variants"])

            # 4) 分叉零宿主污染核验：同一宿主开关 enable_forks=True/False 的主轨迹与感知 RNG 逐位等价
            from Decision.coevo.selector import CoEvoDreamSelector, clear_model_cache
            from experiments.coevo_benchmark.run_xdiag_routing_leverage import XDIAG_RULE_OVERRIDES
            from runtime import build_env, load_checkpoint as _load_ckpt

            hosts_obj = json.loads(Path(mf["nominal_hosts_suite"]["path"]).read_text(encoding="utf-8"))
            c0 = hosts_obj["cases"][0]
            ecs_a, ecs_e, _ = _load_ckpt(ecs_ckpt, "cpu")
            res_pair = []
            for en_f in (False, True):
                clear_model_cache()
                rsels = {}
                for rn, ov in XDIAG_RULE_OVERRIDES.items():
                    cfg = make_coevo_decision_config("coevo_cfm", cfm_ckpt, device="cpu", enable_online_calibration=False, enable_nearfield_stress=False, seed=0)
                    cfg.update(ov)
                    rsels[rn] = CoEvoDreamSelector(cfg)
                env_iso = build_env({"task": "closed", "env": copy.deepcopy(hosts_obj["env"])}, "closed", scene=c0["scene"])
                col_iso = _XDiagHostCollector(
                    host_env=env_iso, host_idx=0, host_seed=int(c0["seed"]), cfm_ckpt=cfm_ckpt,
                    rule_selectors=rsels, stacks={"ecs_off": (ecs_a, ecs_e, False), "ecs_on": (ecs_a, ecs_e, True)},
                    refine_config=mf["refine_config"], device="cpu", enable_forks=en_f,
                    max_leg_steps=8, max_leg_substeps=80, max_cont_steps=20,
                )
                env_iso.target_selector = col_iso
                try:
                    obs_i, _ = env_iso.reset(seed=int(c0["seed"]))
                    for _ in range(12):
                        act_i = np.asarray(ecs_a.act(ecs_e(obs_i), deterministic=True), dtype=np.float32)
                        obs_i, _, t_i, tr_i, _ = env_iso.step(act_i)
                        if t_i or tr_i:
                            break
                    res_pair.append((float(env_iso.path_length), float(env_iso.elapsed_time), copy.deepcopy(env_iso._sensor_rng.bit_generator.state)))
                finally:
                    env_iso.close()
            self.assertAlmostEqual(res_pair[0][0], res_pair[1][0], places=7)
            self.assertAlmostEqual(res_pair[0][1], res_pair[1][1], places=7)
            self.assertEqual(res_pair[0][2], res_pair[1][2])

    def test_phase2b_x0_dev_single_variable_manifest_verdict_and_smoke_e2e(self):
        from experiments.coevo_benchmark.run_phase2a_coevolution import DEFAULT_ECS_BEST_CKPT
        from experiments.coevo_benchmark.run_phase2b_x0_dev import (
            X0DEV_PROTOCOL,
            evaluate_x0dev_preregistered_verdict,
            generate_and_freeze_x0dev_manifest,
            run_phase2b_x0_dev,
            verify_x0dev_manifest,
        )
        from experiments.coevo_benchmark.run_step3a_orthogonal import DEFAULT_CFM_STEP0_CKPT

        cfm_ckpt = Path(DEFAULT_CFM_STEP0_CKPT)
        ecs_ckpt = Path(DEFAULT_ECS_BEST_CKPT)
        if not (cfm_ckpt.exists() and ecs_ckpt.exists()):
            self.skipTest("缺少冻结 CFM_step0 / ECS_best 检查点")

        # 1) 预注册开发门槛判定逻辑边界测试（通过 vs 任一超容忍失败）
        v_ok = evaluate_x0dev_preregistered_verdict(
            {
                "cf_sr_diff": 0.0,
                "delta_par_count": 0,
                "delta_timeout_count": 0,
                "both_success_delta_pl_m": -12.0,
                "both_success_delta_ec": -5000.0,
                "both_success_delta_sm": 0.2,
                "both_cf_success_sensitivity": {"both_cf_delta_pl_m": -10.5},
            },
            {"cf_sr": 0.985, "succ_sm_mean": 8.2},
            X0DEV_PROTOCOL,
        )
        self.assertTrue(v_ok["all_preregistered_dev_checks_passed"])
        self.assertTrue(all(v_ok["descriptive_dev_targets"].values()))

        v_bad = evaluate_x0dev_preregistered_verdict(
            {
                "cf_sr_diff": 0.0,
                "delta_par_count": 1,
                "delta_timeout_count": 0,
                "both_success_delta_pl_m": -12.0,
                "both_success_delta_ec": -5000.0,
                "both_success_delta_sm": 0.2,
                "both_cf_success_sensitivity": {"both_cf_delta_pl_m": -10.5},
            },
            {"cf_sr": 0.980, "succ_sm_mean": 8.6},
            X0DEV_PROTOCOL,
        )
        self.assertFalse(v_bad["all_preregistered_dev_checks_passed"])
        self.assertFalse(v_bad["preregistered_dev_checks"]["net_par_not_increased"])

        # 2) 清单冻结、防篡改与 1 例/套件极小端到端双臂烟测
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mp, msha = generate_and_freeze_x0dev_manifest(td_p / "x0d", smoke=True)
            mf, verified = verify_x0dev_manifest(mp, expected_manifest_sha256=msha)
            self.assertEqual(verified, msha)
            self.assertEqual(mf["arms"]["x0_ref_cfm0"]["risk_weight"], 3.5)
            self.assertEqual(mf["arms"]["x0_half_coll_risk"]["risk_weight"], 1.75)

            raw_bad = json.loads(mp.read_text(encoding="utf-8"))
            raw_bad["arms"]["x0_half_coll_risk"]["coll_threshold"] = 0.45
            mp_bad = td_p / "bad_x0d.json"
            mp_bad.write_text(json.dumps(raw_bad, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_x0dev_manifest(mp_bad, expected_manifest_sha256=sha256_file(mp_bad))

            mini_dir = td_p / "mini_x0d"
            mini_dir.mkdir(parents=True, exist_ok=True)
            mf_mini = copy.deepcopy(mf)
            tot_dev = 0
            for sname, smeta in mf_mini["dev_suites"].items():
                if sname == "continual_dynamic":
                    new_tracks = []
                    for t_idx, tm in enumerate(smeta["tracks"][:1]):
                        tobj = json.loads(Path(tm["path"]).read_text(encoding="utf-8"))
                        tobj["cases"] = tobj["cases"][:1]
                        tobj["seeds"] = [c["seed"] for c in tobj["cases"]]
                        tobj["env"]["max_steps"] = 15
                        for c in tobj["cases"]:
                            c.setdefault("env_overrides", {})["max_steps"] = 15
                        tp = mini_dir / f"cont_t{t_idx}.json"
                        tp.write_text(json.dumps(tobj), encoding="utf-8")
                        new_tracks.append({"path": str(tp), "num_cases": 1, "sha256": sha256_file(tp)})
                        tot_dev += 1
                    smeta["tracks"] = new_tracks
                    smeta["num_cases"] = len(new_tracks)
                else:
                    sobj = json.loads(Path(smeta["path"]).read_text(encoding="utf-8"))
                    sobj["cases"] = sobj["cases"][:1]
                    sobj["seeds"] = [c["seed"] for c in sobj["cases"]]
                    sobj["env"]["max_steps"] = 15
                    for c in sobj["cases"]:
                        c.setdefault("env_overrides", {})["max_steps"] = 15
                    sp = mini_dir / f"{sname}.json"
                    sp.write_text(json.dumps(sobj), encoding="utf-8")
                    smeta["path"] = str(sp)
                    smeta["num_cases"] = 1
                    smeta["sha256"] = sha256_file(sp)
                    tot_dev += 1
            mf_mini["total_dev_episodes_per_arm"] = tot_dev
            mp_mini = td_p / "x0d_run" / "phase2b_x0_dev_manifest.json"
            mp_mini.parent.mkdir(parents=True, exist_ok=True)
            mp_mini.write_text(json.dumps(mf_mini, indent=2), encoding="utf-8")
            sha_mini = sha256_file(mp_mini)

            rep = run_phase2b_x0_dev(mp_mini, expected_manifest_sha256=sha_mini, out_dir=td_p / "x0d_run", device="cpu")
            self.assertEqual(len(rep["dev_eval_arms"]), 2)
            self.assertIn("x0_ref_cfm0", rep["rh_mpr_telemetry"])
            self.assertIn("x0_half_coll_risk", rep["rh_mpr_telemetry"])
            self.assertIn("x0_half_coll_risk_vs_ref_all400", rep["paired_comparisons"])
            self.assertIn("x0_half_coll_risk_vs_ref_ood100", rep["paired_comparisons"])
            self.assertIn("x0_half_coll_risk_vs_ref_continual80", rep["paired_comparisons"])
            self.assertTrue((td_p / "x0d_run" / "phase2b_x0_dev_report.sha256").exists())

    def test_phase3a_multiseed_validation_decision_split_and_smoke_e2e(self):
        from experiments.coevo_benchmark.run_phase1_ecs_control import DEFAULT_PHASE1B_OUT_ROOT, DEFAULT_PRETRAIN_CKPT
        from experiments.coevo_benchmark.run_phase3a_multiseed_train import (
            EXPECTED_PRETRAIN_BASE_SHA256,
            generate_and_freeze_phase3a_manifest,
            run_phase3a_multiseed_train,
            verify_phase3a_manifest,
            verify_reused_phase1b_seed0,
            verify_selector_noop_equivalence,
        )
        from experiments.coevo_benchmark.run_step3a_orthogonal import DEFAULT_CFM_STEP0_CKPT

        pre_p = Path(DEFAULT_PRETRAIN_CKPT)
        cfm_p = Path(DEFAULT_CFM_STEP0_CKPT)
        val_p = Path("Results/shared_scenes/dynamic_v2/full/core/val_dynamic_8.json")
        if not (pre_p.exists() and cfm_p.exists() and val_p.exists()):
            self.skipTest("缺少 Stage 1 pretrain_base / CFM_step0 / val_dynamic_8")

        # 1) 验证当前 selector.py 关闭新适配器分支后与直接 model.predict 逐位与 RNG 轨迹等价
        eq = verify_selector_noop_equivalence(cfm_p)
        self.assertTrue(eq["verified"])
        self.assertTrue(eq["rng_state_identical"])
        self.assertLessEqual(eq["max_abs_diff"], 1e-6)

        # 2) 验证 Phase 1B seed=0 完整溯源（清单/两权重/上游 pretrain_base/487500 更新）
        if (Path(DEFAULT_PHASE1B_OUT_ROOT) / "phase1b_ecs_report.json").exists():
            val_seeds = [int(s) for s in json.loads(val_p.read_text(encoding="utf-8"))["seeds"]]
            for ak in ("coevo_ecs", "ctrl_scheme_b"):
                r0 = verify_reused_phase1b_seed0(
                    DEFAULT_PHASE1B_OUT_ROOT,
                    arm_key=ak,
                    expected_pretrain_sha256=EXPECTED_PRETRAIN_BASE_SHA256,
                    expected_val_seeds=val_seeds,
                )
                self.assertEqual(r0["new_training_steps"], 1_000_000)
                self.assertEqual(r0["actual_critic_updates"], 487_500)

        # 3) 多进程 num_envs=2 烟测：确认 nn_ecs 训练 worker 走原生最近邻（decision=None / 0 条训练 CFM 日志），
        #    而周期验证严格调用冻结 CFM_step0（validation_000000000 strategy == 'coevo_cfm'），并校验续跑保护！
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mini_val = json.loads(val_p.read_text(encoding="utf-8"))
            mini_val["cases"] = mini_val["cases"][:1]
            mini_val["seeds"] = [c["seed"] for c in mini_val["cases"]]
            mini_val["env"]["max_steps"] = 12
            for c in mini_val["cases"]:
                c.setdefault("env_overrides", {})["max_steps"] = 12
            mini_val_p = td_p / "val_mini.json"
            mini_val_p.write_text(json.dumps(mini_val), encoding="utf-8")

            mp, msha = generate_and_freeze_phase3a_manifest(td_p / "p3a", seeds=(1,), smoke=True)
            mf, verified = verify_phase3a_manifest(mp, expected_manifest_sha256=msha)
            self.assertEqual(verified, msha)
            self.assertEqual(mf["num_envs"], 2)

            # 替换为极小 1 例验证套件并重算清单 SHA
            mf["val_dynamic_8"] = {"path": str(mini_val_p), "sha256": sha256_file(mini_val_p)}
            mf["total_timesteps"] = 24
            mp_mini = td_p / "p3a_run" / "phase3a_multiseed_manifest.json"
            mp_mini.parent.mkdir(parents=True, exist_ok=True)
            mp_mini.write_text(json.dumps(mf, indent=2), encoding="utf-8")
            sha_mini = sha256_file(mp_mini)

            rep = run_phase3a_multiseed_train(
                mp_mini, expected_manifest_sha256=sha_mini, out_dir=td_p / "p3a_run", device="cpu", resume=False
            )
            for ak in ("coevo_ecs", "ctrl_scheme_b", "nn_ecs"):
                rec = rep["arm_ledgers"][ak]["seed_1"]
                self.assertEqual(rec["new_training_steps"], 24)
                self.assertEqual(rec["effective_validation_decision_strategy"], "coevo_cfm")
                self.assertTrue(Path(rec["best_ckpt"]).exists())
                self.assertTrue(Path(rec["latest_ckpt"]).exists())
                # 验证训练期内保存的 config.json 正确记录分离的 decision vs validation_decision
                saved_cfg = json.loads((Path(rec["run_dir"]) / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(saved_cfg["validation_decision"]["strategy"], "coevo_cfm")
                if ak == "nn_ecs":
                    self.assertIsNone(rec["effective_train_decision_strategy"])
                    self.assertIsNone(saved_cfg["decision"])
                    self.assertEqual(rec["num_train_decision_logs"], 0)
                else:
                    self.assertEqual(rec["effective_train_decision_strategy"], "coevo_cfm")
                    self.assertEqual(saved_cfg["decision"]["strategy"], "coevo_cfm")

            # 校验 --resume 可安全复用已完成目录，而不传 --resume 时拒绝覆盖
            with self.assertRaises(RuntimeError):
                run_phase3a_multiseed_train(
                    mp_mini, expected_manifest_sha256=sha_mini, out_dir=td_p / "p3a_run", device="cpu", resume=False
                )
            rep_res = run_phase3a_multiseed_train(
                mp_mini, expected_manifest_sha256=sha_mini, out_dir=td_p / "p3a_run", device="cpu", resume=True
            )
            self.assertEqual(
                rep_res["arm_ledgers"]["nn_ecs"]["seed_1"]["best_ckpt_sha256"],
                rep["arm_ledgers"]["nn_ecs"]["seed_1"]["best_ckpt_sha256"],
            )
            self.assertTrue((td_p / "p3a_run" / "phase3a_multiseed_report.sha256").exists())

            # 4) Codex 恶意伪造 --resume marker 反例：错臂/错种子/跨设备/0 步/外链 Stage 1 权重必须被严格拒绝！
            forged_dir = td_p / "p3a_forged"
            for ak in ("coevo_ecs", "ctrl_scheme_b", "nn_ecs"):
                rdir = forged_dir / "train" / ak / "TD3" / "pi1_finetune" / f"{ak}_seed1" / "closed" / "seed_1"
                rdir.mkdir(parents=True, exist_ok=True)
                pre_sha = sha256_file(pre_p)
                (rdir / "phase3a_done.json").write_text(
                    json.dumps(
                        {
                            "manifest_sha256": sha_mini,
                            "arm_key": "not_this_arm",
                            "seed": 99,
                            "runtime_device": "cuda:0",
                            "run_dir": str(rdir.resolve()),
                            "best_ckpt": str(pre_p.resolve()),
                            "best_ckpt_sha256": pre_sha,
                            "latest_ckpt": str(pre_p.resolve()),
                            "latest_ckpt_sha256": pre_sha,
                            "new_training_steps": 0,
                            "actual_critic_updates": 0,
                            "training_completed": False,
                        }
                    ),
                    encoding="utf-8",
                )
            with self.assertRaises(RuntimeError):
                run_phase3a_multiseed_train(
                    mp_mini, expected_manifest_sha256=sha_mini, out_dir=forged_dir, device="cpu", resume=True
                )

            # 5) Codex v2 实证反例：原位使用合法 coevo_ecs config/summary/val0 + 目标臂/种子/设备均正确的 marker，
            #    (a) 固定名 symlink 指向 ctrl_scheme_b 权重 -> 必须因符号链接逃逸被拒绝；
            #    (b) 直接硬拷贝 ctrl_scheme_b 权重（无 symlink）且改写对应 SHA256 -> 必须因 checkpoint metadata.learning_reward 失配被拒绝！
            import shutil as _shutil

            ecs_dir = Path(rep["arm_ledgers"]["coevo_ecs"]["seed_1"]["run_dir"])
            sch_best = Path(rep["arm_ledgers"]["ctrl_scheme_b"]["seed_1"]["best_ckpt"])
            sch_latest = Path(rep["arm_ledgers"]["ctrl_scheme_b"]["seed_1"]["latest_ckpt"])
            ecs_best = ecs_dir / "models" / "best.pt"
            ecs_latest = ecs_dir / "models" / "latest.pt"
            dm_p = ecs_dir / "phase3a_done.json"
            for mode_tag, expected_substr in (("symlink_swap", "符号链接"), ("hardcopy_swap", "learning_reward")):
                ecs_best.unlink()
                ecs_latest.unlink()
                if mode_tag == "symlink_swap":
                    ecs_best.symlink_to(sch_best)
                    ecs_latest.symlink_to(sch_latest)
                else:
                    _shutil.copy2(sch_best, ecs_best)
                    _shutil.copy2(sch_latest, ecs_latest)
                dm = json.loads(dm_p.read_text(encoding="utf-8"))
                dm["best_ckpt_sha256"] = sha256_file(sch_best)
                dm["latest_ckpt_sha256"] = sha256_file(sch_latest)
                dm_p.write_text(json.dumps(dm, indent=2), encoding="utf-8")
                with self.assertRaises(RuntimeError) as cm:
                    run_phase3a_multiseed_train(
                        mp_mini, expected_manifest_sha256=sha_mini, out_dir=td_p / "p3a_run", device="cpu", resume=True
                    )
                self.assertIn(expected_substr, str(cm.exception))

    def test_phase3b_confirmation_manifest_blind_staging_and_unblind_smoke_e2e(self):
        from unittest import mock
        from experiments.coevo_benchmark.run_phase3b_confirmation import (
            EXTERNAL_BASELINE_SPECS,
            _build_arm_runtime_decision_and_prepare,
            _evaluate_one_phase3b_arm,
            _expected_continual_track_by_key,
            _expected_suite_case_keys,
            _validate_staged_arm_files,
            build_phase3b_arm_registry,
            generate_and_freeze_phase3b_manifest,
            run_phase3b_confirmation,
            verify_phase3b_manifest,
        )
        from experiments.coevo_benchmark.run_step2b_holdout import sha256_file
        from experiments.coevo_benchmark.run_step3a_orthogonal import collect_runtime_env_fingerprint

        # 1) 全量 34 臂注册表不变量检查（7 外部原生严禁开启 RH-MPR + 21 内部 best + 6 对称 latest@1M）
        full_arms = build_phase3b_arm_registry((0, 1, 2))
        self.assertEqual(len(full_arms), 34)
        for ext in EXTERNAL_BASELINE_SPECS:
            self.assertFalse(full_arms[ext["arm_name"]]["enable_rh_mpr"])
            self.assertEqual(full_arms[ext["arm_name"]]["arm_role"], "native_external_baseline")
        self.assertEqual(
            sum(1 for v in full_arms.values() if v["arm_role"] == "internal_latest1m_sensitivity"),
            6,
        )

        # 2) 烟测清单冻结、8 命名空间 RNG 零重叠审计、盲态暂存防篡改（含 track_id）与先分析后一次性解盲闭环
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_dir = td_p / "p3b_out"
            scene_dir = td_p / "p3b_scenes"
            mp, msha = generate_and_freeze_phase3b_manifest(
                out_dir=out_dir,
                scene_root=scene_dir,
                seeds=(0,),
                smoke=True,
            )
            mf, verified = verify_phase3b_manifest(mp, expected_manifest_sha256=msha)
            self.assertEqual(verified, msha)
            self.assertEqual(len(mf["arm_order"]), 16)
            self.assertTrue(mf["rng_stream_audit"]["all_purpose_streams_pairwise_disjoint"])
            self.assertGreater(mf["rng_stream_audit"]["confirm400k_excluded_count"], 0)

            # 校验内部 CFM 部署设备跟随传入 device（正式 cuda 时与 Phase 1B/2B-X0 一致，绝不硬编码 cpu）
            dec_cuda, _ = _build_arm_runtime_decision_and_prepare(
                mf["arms"]["coevo_ecs_cfm_on_s0"], mf, base_agent=None, encoder=None, device="cuda"
            )
            self.assertEqual(dec_cuda["device"], "cuda")

            # 单臂先走盲态暂存，校验盲态元信息不含分数，并构造 symlink、错序键与 track_id 篡改三类反例
            torch.set_num_threads(1)
            fp_cpu = collect_runtime_env_fingerprint("cpu")
            exp_keys = _expected_suite_case_keys(mf)
            exp_tracks = _expected_continual_track_by_key(mf)
            st_arm_dir = out_dir / ".blind_staging" / "ext_sff"
            cache = {}
            _evaluate_one_phase3b_arm(
                "ext_sff",
                mf["arms"]["ext_sff"],
                mf,
                staging_arm_dir=st_arm_dir,
                manifest_sha=msha,
                device="cpu",
                controller_cache=cache,
                runtime_env_fp=fp_cpu,
                expected_keys_by_suite=exp_keys,
                expected_track_by_key=exp_tracks,
                resume=False,
            )
            smeta = json.loads((st_arm_dir / "staging_meta.json").read_text(encoding="utf-8"))
            self.assertTrue(smeta["blind_staged"])
            self.assertNotIn("cf_sr", smeta)
            self.assertFalse((out_dir / "published_arms").exists())

            # 反例 A：盲态记录文件被替换为符号链接 -> 严格拒绝
            orig_rec_p = st_arm_dir / "iid_confirm_320" / "staged_records.json"
            bak_rec_p = td_p / "bak_staged.json"
            bak_rec_p.write_text(orig_rec_p.read_text(encoding="utf-8"), encoding="utf-8")
            orig_rec_p.unlink()
            orig_rec_p.symlink_to(bak_rec_p)
            with self.assertRaises(RuntimeError) as cm_sym:
                _validate_staged_arm_files(
                    arm_name="ext_sff",
                    staging_arm_dir=st_arm_dir,
                    manifest_sha=msha,
                    runtime_env_fp=fp_cpu,
                    expected_keys_by_suite=exp_keys,
                    expected_track_by_key=exp_tracks,
                )
            self.assertIn("符号链接", str(cm_sym.exception))
            orig_rec_p.unlink()

            # 反例 B：实体文件记录被颠倒顺序且改写对应 SHA256 -> 因 (case_id, seed) 键序列不对齐被拒绝
            recs_rev = list(reversed(json.loads(bak_rec_p.read_text(encoding="utf-8"))))
            orig_rec_p.write_text(json.dumps(recs_rev), encoding="utf-8")
            smeta_bad = dict(smeta)
            smeta_bad["staged_file_sha256"] = dict(smeta["staged_file_sha256"])
            smeta_bad["staged_file_sha256"]["iid_confirm_320"] = sha256_file(orig_rec_p)
            (st_arm_dir / "staging_meta.json").write_text(json.dumps(smeta_bad), encoding="utf-8")
            with self.assertRaises(RuntimeError) as cm_ord:
                _validate_staged_arm_files(
                    arm_name="ext_sff",
                    staging_arm_dir=st_arm_dir,
                    manifest_sha=msha,
                    runtime_env_fp=fp_cpu,
                    expected_keys_by_suite=exp_keys,
                    expected_track_by_key=exp_tracks,
                )
            self.assertIn("键序列", str(cm_ord.exception))
            orig_rec_p.write_text(bak_rec_p.read_text(encoding="utf-8"), encoding="utf-8")
            (st_arm_dir / "staging_meta.json").write_text(json.dumps(smeta), encoding="utf-8")

            # 反例 C（Codex Blocker #2）：合法 continual 键但把 track_01 篡改为 track_00 且同步改写 SHA256 -> 严格拒绝
            cont_rec_p = st_arm_dir / "continual_dynamic" / "staged_records.json"
            bak_cont_p = td_p / "bak_cont_staged.json"
            bak_cont_p.write_text(cont_rec_p.read_text(encoding="utf-8"), encoding="utf-8")
            cont_bad = json.loads(bak_cont_p.read_text(encoding="utf-8"))
            for r in cont_bad:
                r["track_id"] = "track_00"
            cont_rec_p.write_text(json.dumps(cont_bad), encoding="utf-8")
            smeta_tbad = dict(smeta)
            smeta_tbad["staged_file_sha256"] = dict(smeta["staged_file_sha256"])
            smeta_tbad["staged_file_sha256"]["continual_dynamic"] = sha256_file(cont_rec_p)
            (st_arm_dir / "staging_meta.json").write_text(json.dumps(smeta_tbad), encoding="utf-8")
            with self.assertRaises(RuntimeError) as cm_tid:
                _validate_staged_arm_files(
                    arm_name="ext_sff",
                    staging_arm_dir=st_arm_dir,
                    manifest_sha=msha,
                    runtime_env_fp=fp_cpu,
                    expected_keys_by_suite=exp_keys,
                    expected_track_by_key=exp_tracks,
                )
            self.assertIn("track_id", str(cm_tid.exception))
            cont_rec_p.write_text(bak_cont_p.read_text(encoding="utf-8"), encoding="utf-8")
            (st_arm_dir / "staging_meta.json").write_text(json.dumps(smeta), encoding="utf-8")

            # 反例 D（Codex Blocker #1a）：注入内存统计分析异常 -> 严禁留下任何公开产物（零 published_arms / report / .sha256）
            with mock.patch(
                "experiments.coevo_benchmark.run_phase3b_confirmation._build_phase3b_unblinded_report",
                side_effect=RuntimeError("injected_analysis_boom"),
            ):
                with self.assertRaises(RuntimeError) as cm_boom:
                    run_phase3b_confirmation(
                        mp, expected_manifest_sha256=msha, out_dir=out_dir, device="cpu", resume=True
                    )
                self.assertIn("injected_analysis_boom", str(cm_boom.exception))
            self.assertFalse((out_dir / "published_arms").exists())
            self.assertFalse((out_dir / "phase3b_confirmation_report.json").exists())
            self.assertFalse((out_dir / "phase3b_confirmation_report.sha256").exists())

            # 反例 E（Codex Blocker #1b）：仅存在 published_arms 残留痕迹时必须拒绝重跑与不完整只读
            (out_dir / "published_arms").mkdir()
            with self.assertRaises(RuntimeError):
                run_phase3b_confirmation(mp, expected_manifest_sha256=msha, out_dir=out_dir, device="cpu", resume=True)
            with self.assertRaises(RuntimeError):
                run_phase3b_confirmation(
                    mp, expected_manifest_sha256=msha, out_dir=out_dir, device="cpu", allow_read_published=True
                )
            (out_dir / "published_arms").rmdir()

            # 正常从全部已暂存 16 臂快速 --resume 并一次性解盲发布
            rep = run_phase3b_confirmation(
                mp, expected_manifest_sha256=msha, out_dir=out_dir, device="cpu", resume=True
            )
            self.assertTrue(rep["unblinded_once_all_arms_complete"])
            self.assertEqual(rep["num_arms"], 16)
            self.assertEqual(len(rep["primary_confirmatory_verdict"]["contrasts"]), 3)
            self.assertEqual(len(rep["secondary_external_remaining4"]["contrasts"]), 4)
            self.assertEqual(len(rep["secondary_internal_ablations_seed0"]["contrasts"]), 6)
            self.assertEqual(len(rep["cross_seed_robustness_n3"]["internal_ablations_per_seed_and_seed_level"]), 6)
            self.assertIn("seed_0", rep["two_by_two_train_deploy_interaction"]["per_seed"])
            self.assertIn("coevo_ecs_cfm_on_latest", rep["latest1m_sensitivity_n3"]["groups"])
            self.assertIn("nn_ecs_cfm_on_latest", rep["latest1m_sensitivity_n3"]["groups"])
            self.assertEqual(rep["continual_track_supportive_n10"]["contrasts"][0]["num_tracks"], 2)
            grl_t = rep["arm_summaries"]["ext_grl_ef"]["iid_confirm_320"]["timing_overall"]
            self.assertGreater(grl_t["rollout_rerank_ep_mean_ms"], 0.0)
            self.assertTrue((out_dir / "phase3b_confirmation_report.sha256").exists())

            # 解盲落盘后再次运行默认必须拒绝覆盖，显式 allow_read_published=True 经摘要与 manifest_sha 核验后只读返回
            with self.assertRaises(RuntimeError):
                run_phase3b_confirmation(mp, expected_manifest_sha256=msha, out_dir=out_dir, device="cpu", resume=True)
            rep_ro = run_phase3b_confirmation(
                mp, expected_manifest_sha256=msha, out_dir=out_dir, device="cpu", allow_read_published=True
            )
            self.assertEqual(rep_ro["manifest_sha256"], msha)


if __name__ == "__main__":
    unittest.main()
