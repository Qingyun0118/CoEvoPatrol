"""全动态海洋场景、随流漂移障碍与 Liu 七基线流水线的单元测试。"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from Decision.external import LIU_ROLLOUT_STRATEGY
from Env.domain_evolution import (
    DYNAMIC_OOD_CONDITIONS,
    make_dynamic_ocean_spec,
    make_dynamic_ood_spec,
)
from Env.env import USVEnv
from experiments.compare_external_sota import _compute_episode_safety, _summarize_records
from experiments.configuration import load_experiment_config
from experiments.dynamic_benchmark.run_baselines import (
    BASELINE_ORDER,
    _can_reuse_external_model,
    build_baseline_decision_config,
    build_pretrain_config,
)
from experiments.dynamic_benchmark.seed_registry import (
    get_protected_seeds,
    seed_list,
    validate_seed_disjointness,
    validate_training_seed,
)
from experiments.eval_fingerprint import compute_eval_fingerprint
from experiments.scenes import load_verified_suite
from experiments.dynamic_benchmark.suites import (
    ensure_all_dynamic_suites,
    validate_dynamic_suite,
)
from experiments.dynamic_benchmark.tasks import (
    make_dynamic_patrol_task,
    make_dynamic_single_leg_task,
)
from runtime import build_env


class TestDynamicOceanAndDriftingObstacles(unittest.TestCase):
    def _make_env(self, *, perception_noise: bool = False, **env_extra):
        task = make_dynamic_patrol_task(num_waypoints=8, max_steps=200)
        task["env"]["perception_noise"] = perception_noise
        task["env"].update(env_extra)
        return build_env(task, "closed")

    def test_omnidirectional_current_heading_range_and_snapshot_replay(self):
        env = self._make_env(perception_noise=False)
        try:
            obs1, _ = env.reset(seed=12345)
            # 初始艏向必须在 [0, pi/2] 范围内，背景流幅值在 [0.25, 0.65] 内
            self.assertGreaterEqual(env.robot.theta, 0.0)
            self.assertLessEqual(env.robot.theta, 0.5 * math.pi + 1e-9)
            bg_spd = float(np.linalg.norm(env.background_current))
            self.assertGreaterEqual(bg_spd, 0.25 - 1e-9)
            self.assertLessEqual(bg_spd, 0.65 + 1e-9)
            snap = env.get_scene()
            self.assertIsNone(snap["random_background_current"])
            self.assertIsNone(snap["initial_heading_range"])
            for _ in range(25):
                obs1, _, term, trunc, _ = env.step([0.4, 0.2])
                if term or trunc:
                    break
            t_end = env.elapsed_time
            obs_end = env._active_obstacles()
        finally:
            env.close()

        # 用快照重建环境必须逐比特复现背景流、艏向及同一时刻的动态障碍位姿/速度
        task = make_dynamic_patrol_task(num_waypoints=8, max_steps=200)
        task["env"]["perception_noise"] = False
        env2 = build_env(task, "closed", scene=snap)
        try:
            env2.reset(seed=12345)
            np.testing.assert_allclose(env2.background_current, snap["background_current"], atol=1e-12)
            self.assertAlmostEqual(env2.robot.theta, snap["initial_heading"], places=12)
            for _ in range(25):
                obs2, _, term, trunc, _ = env2.step([0.4, 0.2])
                if term or trunc:
                    break
            self.assertAlmostEqual(env2.elapsed_time, t_end, places=12)
            obs_end2 = env2._active_obstacles()
            for a, b in zip(obs_end, obs_end2):
                self.assertEqual(a.movable, b.movable)
                self.assertAlmostEqual(a.x, b.x, places=10)
                self.assertAlmostEqual(a.y, b.y, places=10)
                self.assertAlmostEqual(a.vx, b.vx, places=10)
                self.assertAlmostEqual(a.vy, b.vy, places=10)
            np.testing.assert_allclose(obs1["ego"], obs2["ego"], atol=1e-6)
        finally:
            env2.close()

    def test_mixed_obstacles_drift_safety_keepout_and_crn(self):
        env_a = self._make_env(perception_noise=False, collision_damage_enabled=False)
        env_b = self._make_env(perception_noise=False, collision_damage_enabled=False)
        try:
            env_a.reset(seed=777)
            snap = env_a.get_scene()
            env_b.close()
            task = make_dynamic_patrol_task(num_waypoints=8, max_steps=200)
            task["env"]["perception_noise"] = False
            task["env"]["collision_damage_enabled"] = False
            env_b = build_env(task, "closed", scene=snap)
            env_b.reset(seed=777)

            init_obs = env_a._active_obstacles(0.0)
            static_idx = [i for i, o in enumerate(init_obs) if not o.movable]
            moving_idx = [i for i, o in enumerate(init_obs) if o.movable]
            self.assertEqual(len(static_idx), 10)
            self.assertEqual(len(moving_idx), 10)

            protected = np.vstack([env_a.start.reshape(1, 2), env_a.goal.reshape(1, 2), env_a.waypoints])
            for _ in range(60):
                env_a.step([0.8, 0.2])
                env_b.step([-0.3, 0.9])

            later_a = env_a._active_obstacles()
            later_b = env_b._active_obstacles()
            # 1. CRN：完全不同的控制动作，同一物理时刻 t 的障碍位置与速度严格一致
            for oa, ob in zip(later_a, later_b):
                self.assertAlmostEqual(oa.x, ob.x, places=12)
                self.assertAlmostEqual(oa.y, ob.y, places=12)
                self.assertAlmostEqual(oa.vx, ob.vx, places=12)
                self.assertAlmostEqual(oa.vy, ob.vy, places=12)

            # 2. 静态障碍完全静止，动态障碍发生真实位移且不压死任何受保护目标点
            for i in static_idx:
                self.assertAlmostEqual(later_a[i].x, init_obs[i].x, places=12)
                self.assertAlmostEqual(later_a[i].y, init_obs[i].y, places=12)
                self.assertAlmostEqual(later_a[i].vx, 0.0, places=12)
                self.assertAlmostEqual(later_a[i].vy, 0.0, places=12)
            displacements = [
                math.hypot(later_a[i].x - init_obs[i].x, later_a[i].y - init_obs[i].y)
                for i in moving_idx
            ]
            self.assertGreater(max(displacements), 1.0)
            for i in moving_idx:
                o = later_a[i]
                self.assertGreaterEqual(o.x, o.radius - 1e-6)
                self.assertLessEqual(o.x, 200.0 - o.radius + 1e-6)
                self.assertGreaterEqual(o.y, o.radius - 1e-6)
                self.assertLessEqual(o.y, 200.0 - o.radius + 1e-6)
                dists = np.linalg.norm(protected - np.array([o.x, o.y]), axis=1)
                min_safe = o.radius + env_a.robot.r + env_a.visit_radius + 1.99
                self.assertGreaterEqual(float(np.min(dists)), min_safe)
        finally:
            env_a.close()
            env_b.close()

    def test_observation_velocity_and_causal_freeze_rollout(self):
        # 放置一个在 20m 感知圈内的动态障碍，核验无噪声观测填入真实艇体系速度，且 fork 冻结不泄露未来
        evo = make_dynamic_ocean_spec(moving_obstacle_fraction=1.0)
        evo["obstacle_movable"] = [True]
        evo["obstacle_drift_alphas"] = [0.5]
        env = USVEnv(
            num_waypoints=1,
            waypoints=[(150.0, 150.0)],
            obstacles=[(22.0, 10.0, 4.0)],
            vortices=[],
            start=(5.0, 5.0),
            closed_loop=True,
            background_current=(0.6, 0.2),
            initial_heading=0.0,
            perception_noise=False,
            domain_evolution=evo,
            max_steps=100,
        )
        try:
            obs0, _ = env.reset(seed=9)
            act0 = env._active_obstacles()[0]
            self.assertTrue(act0.movable)
            self.assertGreater(math.hypot(act0.vx, act0.vy), 0.1)
            self.assertEqual(int(obs0["obstacle_mask"][0]), 1)
            # theta=0 时艇体系与世界系重合，观测速度应与障碍真实对地速度一致
            np.testing.assert_allclose(obs0["obstacles"][0, 2:4], [act0.vx, act0.vy], atol=1e-5)

            # decision_context 包含实时位置与瞬时速度，不含未来轨迹表
            ctx = env.decision_context()
            self.assertIn("movable", ctx["obstacles"][0])
            self.assertAlmostEqual(ctx["obstacles"][0]["vx"], act0.vx, places=8)

            # 因果冻结 fork 在时间推进后障碍位置锁死在 t=0
            fork, _, _ = env.fork_for_rollout(lambda c: 0, freeze_domain_at_current_time=True)
            try:
                for _ in range(10):
                    fork.step([0.0, 0.0])
                frozen_obs = fork._active_obstacles()[0]
                self.assertAlmostEqual(frozen_obs.x, act0.x, places=10)
                self.assertAlmostEqual(frozen_obs.y, act0.y, places=10)
            finally:
                fork.close()
        finally:
            env.close()

    def test_ood_timeline_triggers_within_30_to_160_seconds(self):
        for cond in DYNAMIC_OOD_CONDITIONS:
            spec = make_dynamic_ood_spec(cond)
            stages = spec.get("stages")
            self.assertIsNotNone(stages, f"{cond} 必须有显式 stages 时间表")
            self.assertGreaterEqual(stages[1][0], 25.0)
            self.assertLessEqual(stages[-1][0], 160.0)


class TestDynamicSuitesAndBaselineConfig(unittest.TestCase):
    def test_seed_registry_disjoint_and_protected(self):
        validate_seed_disjointness()
        protected = get_protected_seeds()
        for key in ("calibrate_dynamic", "val_single_leg", "val_dynamic_8", "random_dynamic_8", "structured_dynamic_8"):
            for s in seed_list(key):
                self.assertIn(s, protected)
        # 外部神经训练种子不得与受保护评估种子重叠
        self.assertFalse(set(range(800000, 801000)) & protected)

    def test_all_five_dynamic_suites_smoke_generation_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            suites = ensure_all_dynamic_suites(tmp, smoke=True)
            for key, val in suites.items():
                if isinstance(val, list):
                    for p in val:
                        st = validate_dynamic_suite(p)
                        self.assertGreater(st["min_vortex_drift"], 0.05)
                        self.assertGreaterEqual(st["min_moving_obstacles"], 10)
                else:
                    st = validate_dynamic_suite(val)
                    self.assertGreater(st["min_vortex_drift"], 0.05)
                    self.assertGreaterEqual(st["min_moving_obstacles"], 10)

            # 核验 structured_dynamic_8 的 detour 静态复合岛 + 动态漂移障碍配置
            import json
            st_data = json.loads(Path(suites["structured_dynamic_8"]).read_text(encoding="utf-8"))
            detour_case = next(c for c in st_data["cases"] if c["category"] == "detour")
            mov = detour_case["scene"]["domain_evolution"]["obstacle_movable"]
            self.assertEqual(mov[:10], [False] * 10)
            self.assertEqual(mov[10:], [True] * 10)

            # 核验 ood_dynamic_8 的 scale_12_joint 保留 max_steps=3000
            ood_data = json.loads(Path(suites["ood_dynamic_8"]).read_text(encoding="utf-8"))
            s12 = next(c for c in ood_data["cases"] if c["category"] == "scale_12_joint")
            self.assertEqual(s12.get("env_overrides", {}).get("max_steps"), 3000)

    def test_liu_tvt_seven_baselines_decision_configs(self):
        self.assertEqual(BASELINE_ORDER, ("GA", "LKH-3", "SFF*", "POMO", "AM", "NAR4TSP", "GRL-EF†"))
        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp)
            for m in BASELINE_ORDER:
                tr_cfg = build_baseline_decision_config(m, external_models_dir=ext_dir, device="cpu", for_evaluation=False)
                ev_cfg = build_baseline_decision_config(m, external_models_dir=ext_dir, device="cpu", for_evaluation=True)
                self.assertEqual(tr_cfg["replan_mode"], "open_loop")
                self.assertEqual(ev_cfg["replan_mode"], "open_loop")
                if m == "GRL-EF†":
                    self.assertEqual(tr_cfg["strategy"], "ext_liu_gat_pomo_oracle")
                    self.assertEqual(ev_cfg["strategy"], LIU_ROLLOUT_STRATEGY)


class TestReviewRegressionFixes(unittest.TestCase):
    """覆盖外部审查全部 4 项 P1 与 5 项 P2 问题的回归验证。"""

    def test_p1_1_legacy_configs_resolve_without_missing_task_files(self):
        from Decision.capability.collect import DEFAULT_PATROL_TASK, DEFAULT_SINGLE_LEG_TASK

        self.assertTrue(Path(DEFAULT_PATROL_TASK).is_file())
        self.assertTrue(Path(DEFAULT_SINGLE_LEG_TASK).is_file())
        cfg_r1 = load_experiment_config("experiments/capability_stage_d/config_round1.json")
        cfg_ecs = load_experiment_config("experiments/pi1_heuristic_tour/config_reward_ecs.json")
        self.assertEqual(cfg_r1["final_task"]["env"]["num_waypoints"], 8)
        self.assertEqual(cfg_ecs["final_task"]["env"]["num_waypoints"], 8)

    def test_p1_2_external_model_reuse_rejects_smoke_or_mismatched_steps(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "pomo.pt"
            rep = Path(tmp) / "pomo_report.json"
            ckpt.write_bytes(b"stub")
            rep.write_text(json.dumps({
                "model_name": "pomo", "steps": 1, "batch_size": 8, "pomo_rollouts": 8,
                "scales_n": [6, 8], "seed": 0, "dynamic_ocean": True,
                "train_seed_start": 800000, "val_seed_start": 950000, "val_num_scenes": 8,
            }), encoding="utf-8")
            full_expected = {
                "model_name": "pomo", "steps": 800, "batch_size": 64, "pomo_rollouts": 16,
                "scales_n": [5, 6, 8, 10, 12, 15], "seed": 0, "dynamic_ocean": True,
                "train_seed_start": 800000, "val_seed_start": 950000, "val_num_scenes": 64,
            }
            self.assertFalse(_can_reuse_external_model(ckpt, rep, full_expected))
            smoke_expected = {**full_expected, "steps": 1, "batch_size": 8, "pomo_rollouts": 8,
                              "scales_n": [6, 8], "val_num_scenes": 8}
            self.assertTrue(_can_reuse_external_model(ckpt, rep, smoke_expected))

    def test_p1_3_load_verified_suite_rejects_mismatched_seeds_or_task(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test_like.json"
            p.write_text(json.dumps({
                "task": "open",
                "cases": [{"case_id": "c0", "seed": 116000, "scene": {"initial_heading": 0.0}}],
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_verified_suite(p, "open", [115000])
            with self.assertRaises(ValueError):
                load_verified_suite(p, "closed", [116000])
            loaded = load_verified_suite(p, "open", [116000])
            self.assertEqual(loaded["cases"][0]["seed"], 116000)

    def test_p1_4_mixed_scale_ood_tsr_never_exceeds_one(self):
        cost_ref = {"weights": [0.25] * 4, "scales": [100.0, 50.0, 50000.0, 2.0]}
        records = []
        for i in range(90):
            records.append({
                "success": True, "collision": False, "num_visited": 8,
                "path_length": 700.0, "elapsed_time": 240.0, "energy_proxy": 400000.0, "path_smoothness": 4.0,
                "scene": {"waypoints": [[0.0, 0.0]] * 8, "obstacles": []},
            })
        for i in range(10):
            records.append({
                "success": True, "collision": False, "num_visited": 12,
                "path_length": 800.0, "elapsed_time": 280.0, "energy_proxy": 450000.0, "path_smoothness": 5.0,
                "scene": {"waypoints": [[0.0, 0.0]] * 12, "obstacles": []},
            })
        summary = {
            "num_episodes": 100, "success_rate": 1.0, "collision_rate": 0.0,
            "collision_free_success_rate": 1.0, "num_visited_mean": 8.4,
            "success_path_length_mean": 710.0, "success_elapsed_time_mean": 244.0,
            "success_energy_proxy_mean": 405000.0, "success_path_smoothness_mean": 4.1,
        }
        out = _summarize_records(Path("."), records, summary, cost_ref)
        self.assertAlmostEqual(out["tsr"], 1.0, places=6)

    def test_p2_1_dynamic_obstacle_safety_clearance_tracks_moving_position(self):
        evo = make_dynamic_ocean_spec(moving_obstacle_fraction=1.0)
        evo["obstacle_movable"] = [True]
        evo["obstacle_drift_alphas"] = [0.5]
        evo["bg_rot_rate"] = 0.0
        evo["gust_amp"] = 0.0
        evo["bg_amp_osc_amp"] = 0.0
        env = USVEnv(
            num_waypoints=1,
            waypoints=[(180.0, 180.0)],
            obstacles=[(40.0, 50.0, 4.0)],
            vortices=[],
            start=(5.0, 5.0),
            closed_loop=True,
            background_current=(1.0, 0.0),
            initial_heading=0.0,
            perception_noise=False,
            domain_evolution=evo,
            max_steps=400,
        )
        try:
            env.reset(seed=7)
            scene = env.get_scene()
            # 查 t=40s 时障碍的真实漂移位置（相对 t=0 已右移约 20m）
            obs_at_40 = env._active_obstacles(40.0)[0]
            self.assertGreater(obs_at_40.x - 40.0, 15.0)
            # 构造一条在 t=40s（第 800 个 0.05s 子步）恰好位于该漂流障碍中心的轨迹
            traj = np.tile(np.array([[10.0, 10.0]], dtype=np.float64), (801, 1))
            traj[800] = [obs_at_40.x, obs_at_40.y]
            _, min_clear, collided = _compute_episode_safety(traj, scene, env.robot.r, dt=0.05)
            self.assertTrue(collided)
            self.assertAlmostEqual(min_clear, -(env.robot.r + obs_at_40.radius), places=2)
        finally:
            env.close()

    def test_p2_2_continual_fingerprint_detects_track_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best.pt"
            ckpt.write_bytes(b"ckpt")
            t0 = Path(tmp) / "track_00.json"
            t1 = Path(tmp) / "track_01.json"
            t0.write_text('{"cases": [1]}', encoding="utf-8")
            t1.write_text('{"cases": [2]}', encoding="utf-8")
            fp1 = compute_eval_fingerprint(ckpt, [t0, t1], {"strategy": "ext_lkh3"})
            self.assertIsNotNone(fp1["suite_sha256"])
            t1.write_text('{"cases": [3]}', encoding="utf-8")
            fp2 = compute_eval_fingerprint(ckpt, [t0, t1], {"strategy": "ext_lkh3"})
            self.assertNotEqual(fp1["suite_sha256"], fp2["suite_sha256"])

    def test_p2_3_training_seed_rejects_protected_test_seed(self):
        with self.assertRaises(ValueError):
            validate_training_seed(200000)
        with self.assertRaises(ValueError):
            validate_training_seed(120000)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                build_pretrain_config(
                    output_root=Path(tmp),
                    val_suite_path=Path(tmp) / "val.json",
                    device="cpu",
                    seed=200000,
                    smoke=True,
                )

    def test_p2_4_detour_suite_enforces_30m_inflated_outer_clearance(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            suites = ensure_all_dynamic_suites(tmp, smoke=True)
            data = json.loads(Path(suites["structured_dynamic_8"]).read_text(encoding="utf-8"))
            boat_r = float(np.hypot(5.0, 2.5) / 2.0)
            inflated_r = 4.0 + boat_r + 1.0
            for case in data["cases"]:
                if case["category"] != "detour":
                    continue
                obs = case["scene"]["obstacles"]
                island, extra_static = obs[:5], obs[5:10]
                for o1 in island:
                    for o2 in extra_static:
                        d = math.hypot(o1["x"] - o2["x"], o1["y"] - o2["y"]) - 2.0 * inflated_r
                        self.assertGreaterEqual(d, 30.0 - 1e-6)
                    for edge_d in (
                        o1["x"] - boat_r - inflated_r,
                        200.0 - boat_r - o1["x"] - inflated_r,
                        o1["y"] - boat_r - inflated_r,
                        200.0 - boat_r - o1["y"] - inflated_r,
                    ):
                        self.assertGreaterEqual(edge_d, 30.0 - 1e-6)

    def test_p2_5_drifting_obstacle_never_exceeds_configured_max_speed(self):
        # 故意放一个初始已侵入安全圈内部（但通过固定场景 obs_r + boat_r 校验）的动态障碍
        evo = make_dynamic_ocean_spec(moving_obstacle_fraction=1.0)
        evo["obstacle_movable"] = [True]
        evo["obstacle_drift_alphas"] = [0.5]
        evo["obstacle_drift_max_speed"] = 0.85
        env = USVEnv(
            num_waypoints=1,
            waypoints=[(50.0, 50.0)],
            obstacles=[(57.0, 50.0, 4.0)],  # 距 W1 仅 7.0m（> 6.795m 通过固定校验，但 < 10.795m 安全圈）
            vortices=[],
            start=(5.0, 5.0),
            closed_loop=True,
            background_current=(0.5, 0.0),
            initial_heading=0.0,
            perception_noise=False,
            domain_evolution=evo,
            max_steps=100,
        )
        try:
            env.reset(seed=3)
            for t in (0.0, 0.5, 1.0, 2.0, 5.0):
                o = env._active_obstacles(t)[0]
                sp = math.hypot(o.vx, o.vy)
                self.assertLessEqual(sp, 0.85 + 1e-6)
        finally:
            env.close()


class TestAuditRound2Regressions(unittest.TestCase):
    """覆盖第二轮外部审查全部 5 项 P1 与 4 项 P2 缺陷的定向回归测试。"""

    def test_r2_p1_1_dynamic_safety_stage_a_and_collect(self):
        import json
        from Decision.capability.collect import _build_leg_record
        from experiments.capability_stage_a.evaluate import _augment_safety_metrics

        evo = make_dynamic_ocean_spec(moving_obstacle_fraction=1.0)
        evo["background_mode"] = "constant"
        evo["obstacle_movable"] = [True]
        evo["obstacle_drift_alphas"] = [1.0]
        evo["obstacle_drift_max_speed"] = 2.0
        env = USVEnv(
            num_waypoints=1,
            waypoints=[(150.0, 150.0)],
            obstacles=[(40.0, 100.0, 4.0)],
            vortices=[],
            start=(10.0, 10.0),
            closed_loop=True,
            background_current=(0.5, 0.0),
            initial_heading=0.0,
            perception_noise=False,
            domain_evolution=evo,
            max_steps=500,
        )
        try:
            env.reset(seed=7)
            scene = env.get_scene()
            start_ctx = env.decision_context()
            obs_at_40 = env._active_obstacles(40.0)[0]
            self.assertGreater(obs_at_40.x - 40.0, 15.0)
            traj = np.tile(np.array([[10.0, 10.0, 0.0]], dtype=np.float64), (801, 1))
            traj[800, :2] = [obs_at_40.x, obs_at_40.y]

            # 1) 阶段 A _augment_safety_metrics 必须按实时动态障碍位置报碰撞负净空
            with tempfile.TemporaryDirectory() as tmp:
                eval_dir = Path(tmp)
                np.savez(eval_dir / "traj.npz", trajectory=traj)
                records = [{"trajectory_file": "traj.npz", "scene": scene, "success": True}]
                extra = _augment_safety_metrics(eval_dir, records)
                self.assertLess(records[0]["min_clear"], 0.0)
                self.assertAlmostEqual(records[0]["min_clear"], -(env.robot.r + obs_at_40.radius), places=2)
                self.assertAlmostEqual(extra["success_min_clear_mean"], records[0]["min_clear"], places=4)

            # 2) 能力采集 _build_leg_record 传入 domain_runtime 后必须标出 collision=1 与负净空
            rec = _build_leg_record(
                start_ctx=start_ctx,
                end_ctx=start_ctx,
                target_pos=np.array([150.0, 150.0]),
                chosen_index=0,
                traj_slice=traj,
                thrust_slice=np.zeros((len(traj), 2), dtype=np.float64),
                velocity_r_slice=np.zeros((len(traj), 2), dtype=np.float64),
                planner=None,
                heuristic_cfg=None,
                scene_seed=7,
                source_kind=0,
                leg_index=0,
                reached=False,
                valid_reach=True,
                leg_steps=80,
                use_astar=False,
                domain_runtime=env._domain_runtime,
            )
            self.assertEqual(int(rec["collision"]), 1)
            self.assertLess(float(rec["min_clear"]), 0.0)
        finally:
            env.close()

    def test_r2_p1_2_replan_selectors_refresh_when_obstacles_move(self):
        from Decision.heuristic import HeuristicSelector
        from Decision.external.traditional import ExternalTraditionalSelector

        def make_ctx(obs_y: float):
            return {
                "position": np.array([10.0, 50.0]),
                "velocity": np.zeros(3),
                "velocity_r": np.zeros(3),
                "heading": 0.0,
                "left_thrust": 0.0,
                "right_thrust": 0.0,
                "current": np.zeros(2),
                "waypoints": np.array([[90.0, 50.0]]),
                "visited": np.array([0]),
                "goal": np.array([10.0, 10.0]),
                "obstacles": [{"x": 50.0, "y": obs_y, "radius": 5.0}],
                "map_size": np.array([200.0, 200.0]),
                "boat_radius": float(np.hypot(5.0, 2.5) / 2.0),
                "boat_width": 2.5,
                "dt": 0.05,
                "step_count": 0,
                "metrics": {"path_length": 0.0, "elapsed_time": 0.0, "energy_proxy": 0.0, "path_smoothness": 0.0},
            }

        # 启发式选择器：先无障直线可通，再把障碍漂移到 (50, 50) 后必须刷新 _planner 并判定直线阻断
        cal = {
            "version": 1,
            "nominal_speed": 2.5,
            "nominal_yaw_rate": 0.25,
            "nominal_thrust": 1200.0,
            "multipliers": [1.0, 1.0, 1.0, 1.0],
            "scales": [100.0, 50.0, 55000.0, 2.0],
        }
        hs = HeuristicSelector({"strategy": "cost_greedy", "calibration": cal})
        hs(make_ctx(150.0))
        self.assertTrue(hs._planner.segment_clear([10.0, 50.0], [90.0, 50.0]))
        hs(make_ctx(50.0))
        self.assertFalse(hs._planner.segment_clear([10.0, 50.0], [90.0, 50.0]))

        # 传统外部选择器（SFF* 闭环）：同样必须在障碍移动后刷新 _planner 与 _path_cache
        ts = ExternalTraditionalSelector({"strategy": "ext_sff", "replan_mode": "closed_loop"})
        ts(make_ctx(150.0))
        self.assertTrue(ts._planner.segment_clear([10.0, 50.0], [90.0, 50.0]))
        ts(make_ctx(50.0))
        self.assertFalse(ts._planner.segment_clear([10.0, 50.0], [90.0, 50.0]))

    def test_r2_p1_3_inprocess_net_cache_and_finetune_fingerprint_guard(self):
        import json
        import torch
        from Decision.external.neural_models import OpenAttentionTSPNet
        from Decision.external.neural_selectors import _load_cached_external_net
        from experiments.dynamic_benchmark.run_baselines import (
            _find_completed_run_best,
            _training_run_fingerprint,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) 同进程覆盖同名权重文件后，_load_cached_external_net 必须加载新权重而非内存旧版本
            pt_path = root / "am.pt"
            net1 = OpenAttentionTSPNet(model_type="am", use_edge_bias=False, d_model=32, n_heads=4, n_layers=1)
            with torch.no_grad():
                for p in net1.parameters():
                    p.fill_(0.11)
            net1.save(pt_path)
            loaded1 = _load_cached_external_net("ext_am", str(pt_path), "cpu")
            v1 = float(next(loaded1.parameters()).flatten()[0].item())

            net2 = OpenAttentionTSPNet(model_type="am", use_edge_bias=False, d_model=32, n_heads=4, n_layers=1)
            with torch.no_grad():
                for p in net2.parameters():
                    p.fill_(0.77)
            net2.save(pt_path)
            loaded2 = _load_cached_external_net("ext_am", str(pt_path), "cpu")
            v2 = float(next(loaded2.parameters()).flatten()[0].item())
            self.assertAlmostEqual(v1, 0.11, places=4)
            self.assertAlmostEqual(v2, 0.77, places=4)

            # 2) 微调续跑指纹：更换外部模型权重后不得复用旧控制器
            val_suite = root / "val.json"
            val_suite.write_text("{}", encoding="utf-8")
            pre_pt = root / "pre_best.pt"
            pre_pt.write_bytes(b"pretrain_v1")
            cal_json = root / "cal.json"
            cal_json.write_text("{}", encoding="utf-8")
            dec_cfg = {"strategy": "ext_am", "model_path": str(pt_path), "device": "cpu"}
            fp1 = _training_run_fingerprint(
                stage="finetune",
                run_tag="full",
                seed=0,
                total_steps=1000,
                val_suite_path=val_suite,
                pretrain_path=pre_pt,
                calibration_path=cal_json,
                decision_cfg=dec_cfg,
                method_name="AM",
            )
            run_parent = root / "runs"
            seed_dir = run_parent / "seed_0"
            (seed_dir / "models").mkdir(parents=True, exist_ok=True)
            (seed_dir / "models" / "best.pt").write_bytes(b"ctrl")
            (seed_dir / "training_summary.json").write_text('{"training_completed": true}', encoding="utf-8")
            (seed_dir / "run_fingerprint.json").write_text(json.dumps(fp1), encoding="utf-8")
            self.assertIsNotNone(_find_completed_run_best(run_parent, 0, expected_fingerprint=fp1))

            # 覆盖外部决策权重后重新算指纹，旧控制器必须被拒绝复用
            pt_path.write_bytes(b"new_am_weights_bytes")
            fp2 = _training_run_fingerprint(
                stage="finetune",
                run_tag="full",
                seed=0,
                total_steps=1000,
                val_suite_path=val_suite,
                pretrain_path=pre_pt,
                calibration_path=cal_json,
                decision_cfg=dec_cfg,
                method_name="AM",
            )
            self.assertNotEqual(fp1["decision_model_sha256"], fp2["decision_model_sha256"])
            self.assertIsNone(_find_completed_run_best(run_parent, 0, expected_fingerprint=fp2))

    def test_r2_p1_4_compare_external_sota_rollout_is_causal_frozen(self):
        from Env.observation import create_encoder
        from experiments.compare_external_sota import _rank_td3_rollouts
        from experiments.nonstationary.evaluate_nonstationary import _rank_td3_rollouts_causal
        from experiments.scoring import resolve_cost_reference

        class _ConstAgent:
            def act(self, state, deterministic=True):
                return np.array([0.8, 0.8], dtype=np.float32)

        evo = make_dynamic_ocean_spec(moving_obstacle_fraction=1.0)
        evo["background_mode"] = "abrupt_reversal"
        evo["reversal_time"] = 1.0
        env = USVEnv(
            num_waypoints=2,
            waypoints=[(40.0, 40.0), (80.0, 40.0)],
            obstacles=[(60.0, 80.0, 4.0)],
            vortices=[],
            start=(10.0, 10.0),
            closed_loop=True,
            background_current=(0.6, 0.0),
            initial_heading=0.0,
            perception_noise=False,
            domain_evolution=evo,
            max_steps=40,
        )
        try:
            env.reset(seed=11)
            enc = create_encoder(env, {"profile": "local_goal"})
            cost_ref = resolve_cost_reference({"weights": [0.25, 0.25, 0.25, 0.25], "scales": [100.0, 50.0, 50000.0, 2.0]})
            r_sota = _rank_td3_rollouts(env, _ConstAgent(), enc, cost_ref, [(0, 1), (1, 0)])
            r_causal = _rank_td3_rollouts_causal(env, _ConstAgent(), enc, cost_ref, [(0, 1), (1, 0)])
            self.assertEqual(r_sota["winner_index"], r_causal["winner_index"])
            for c1, c2 in zip(r_sota["candidates"], r_causal["candidates"]):
                self.assertAlmostEqual(c1["path_length"], c2["path_length"], places=6)
                self.assertAlmostEqual(c1["actual_cost"], c2["actual_cost"], places=6)
        finally:
            env.close()

    def test_r2_p1_5_stage_a_rejects_static_mix_and_stage_c_uses_dynamic_scales(self):
        import json
        from experiments.capability_stage_a.evaluate import (
            DEFAULT_BASELINE_EVAL_ROOT,
            _verify_baseline_records_match_suite,
        )
        from experiments.capability_stage_c.evaluate_stage_c import _ensure_large_scale_suites

        self.assertIsNone(DEFAULT_BASELINE_EVAL_ROOT)
        dyn_suite = {
            "cases": [
                {
                    "seed": 200000,
                    "scene": {
                        "waypoints": [[50.0, 50.0]] * 8,
                        "domain_evolution": {"enabled": True},
                    },
                }
            ]
        }
        static_recs = [
            {
                "seed": 200000,
                "scene": {
                    "waypoints": [[50.0, 50.0]] * 8,
                    "domain_evolution": None,
                },
            }
        ]
        with self.assertRaises(ValueError):
            _verify_baseline_records_match_suite(static_recs, dyn_suite, "nearest", "random")

        scale_paths = _ensure_large_scale_suites()
        for key, exp_n in (("scale_10", 10), ("scale_12", 12), ("scale_15", 15)):
            data = json.loads(Path(scale_paths[key]).read_text(encoding="utf-8"))
            self.assertIsInstance(data["env"]["domain_evolution"], dict)
            self.assertGreater(float(data["env"]["domain_evolution"].get("moving_obstacle_fraction", 0.0)), 0.0)
            self.assertTrue(any(data["cases"][0]["scene"]["domain_evolution"]["obstacle_movable"]))
            self.assertEqual(len(data["cases"][0]["scene"]["waypoints"]), exp_n)

    def test_r2_p2_1_load_verified_suite_rejects_wrong_task_env_and_overrides(self):
        import json
        from experiments.scenes import load_verified_suite

        patrol8 = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
        patrol12 = make_dynamic_patrol_task(num_waypoints=12, max_steps=2800)
        with tempfile.TemporaryDirectory() as tmp:
            # 1) 种子正确但任务是 12 点 / 2800 步，8 点验证入口必须拒绝
            bad_suite_12 = {
                "version": 1,
                "task": "closed",
                "env": patrol12["env"],
                "seeds": [120000],
                "cases": [
                    {
                        "case_id": "c0",
                        "seed": 120000,
                        "scene": {
                            "initial_heading": 0.0,
                            "waypoints": [[50.0, 50.0]] * 12,
                            "closed_loop": True,
                            "map_size": [200.0, 200.0],
                            "domain_evolution": {"enabled": True},
                        },
                    }
                ],
            }
            p12 = Path(tmp) / "bad12.json"
            p12.write_text(json.dumps(bad_suite_12), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_verified_suite(p12, "closed", [120000], expected_env=patrol8["env"])

            # 2) 顶层 env 相同但单例 env_overrides 偷改 max_steps=2800，也必须拒绝
            bad_override = {
                "version": 1,
                "task": "closed",
                "env": patrol8["env"],
                "seeds": [120000],
                "cases": [
                    {
                        "case_id": "c0",
                        "seed": 120000,
                        "env_overrides": {"max_steps": 2800},
                        "scene": {
                            "initial_heading": 0.0,
                            "waypoints": [[50.0, 50.0]] * 8,
                            "closed_loop": True,
                            "map_size": [200.0, 200.0],
                            "domain_evolution": {"enabled": True},
                        },
                    }
                ],
            }
            p_ov = Path(tmp) / "bad_ov.json"
            p_ov.write_text(json.dumps(bad_override), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_verified_suite(p_ov, "closed", [120000], expected_env=patrol8["env"])

    def test_r2_p2_2_external_neural_train_val_seeds_strictly_disjoint(self):
        from Decision.external.train_neural import train_single_external_model

        # seed=1, steps=2000, bs_eff=32 -> [2_000_000, 2_064_000)，与 val [800_000, 800_064) 完全隔离
        train_start = 1_000_000 + 1 * 1_000_000
        val_start = 800_000
        self.assertGreaterEqual(train_start, val_start + 64)

        # 显式传入重叠区间时 train_single_external_model 必须直接报错拦截
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                train_single_external_model(
                    "liu_gat_pomo_simpson",
                    tmp,
                    steps=2000,
                    batch_size=64,
                    seed=1,
                    device="cpu",
                    val_num_scenes=64,
                    dynamic_ocean=True,
                    train_seed_start=900000,
                    val_seed_start=950000,
                )

    def test_r2_p2_3_random_seed5_drifting_obstacles_respect_max_speed(self):
        task = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
        for sd in (5, 0, 1, 2, 7, 13):
            env = build_env(task, "closed")
            try:
                env.reset(seed=sd)
                max_sp = float(env.domain_evolution_config["obstacle_drift_max_speed"])
                for t in (0.0, 0.05, 0.25, 1.0, 5.0):
                    for o in env._active_obstacles(t):
                        sp = math.hypot(o.vx, o.vy)
                        self.assertLessEqual(sp, max_sp + 1e-6, f"seed={sd} t={t} sp={sp} > {max_sp}")
            finally:
                env.close()

    def test_r2_p2_4_concurrent_run_lock_blocks_deletion(self):
        from experiments.dynamic_benchmark.run_baselines import _acquire_run_lock

        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / ".seed_0.lock"
            with _acquire_run_lock(lock_path):
                with self.assertRaises(RuntimeError):
                    with _acquire_run_lock(lock_path):
                        pass

    def test_collision_free_selection_profile_without_j(self):
        from trainer import validation_score
        from experiments.dynamic_benchmark.run_baselines import (
            _render_markdown_tables,
            build_finetune_config,
        )

        # 选模必须优先比较 collision_free_success_rate，高于“高 SR 但低 CF-SR”的模型，且不依赖 J
        high_cf = {
            "success_rate": 0.80,
            "collision_free_success_rate": 0.75,
            "num_visited_mean": 7.5,
            "success_path_length_mean": 650.0,
        }
        high_sr_low_cf = {
            "success_rate": 0.95,
            "collision_free_success_rate": 0.60,
            "num_visited_mean": 7.9,
            "success_path_length_mean": 550.0,
        }
        self.assertGreater(
            validation_score(high_cf, num_waypoints=8, selection_profile="collision_free_success"),
            validation_score(high_sr_low_cf, num_waypoints=8, selection_profile="collision_free_success"),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pre = build_pretrain_config(output_root=root, val_suite_path=root / "v.json", device="cpu", seed=0, smoke=True)
            ft = build_finetune_config(
                "GA",
                output_root=root,
                val_suite_path=root / "v8.json",
                external_models_dir=root / "ext",
                device="cpu",
                seed=0,
                smoke=True,
            )
            self.assertEqual(pre["evaluation"]["selection_profile"], "collision_free_success")
            self.assertEqual(ft["evaluation"]["selection_profile"], "collision_free_success")
            self.assertEqual(pre["training"]["learning_reward"]["profile"], "legacy")
            self.assertEqual(ft["training"]["learning_reward"]["profile"], "legacy_plus_ecs")
            self.assertEqual(ft["training"]["learning_reward"]["sustained_collision_penalty"], -5.0)
            self.assertNotIn("cost_reference", ft["evaluation"])

        md = _render_markdown_tables(
            {
                "random_dynamic_8": {
                    "GA": {
                        "success_rate": 0.8,
                        "collision_free_success_rate": 0.7,
                        "collision_rate": 0.1,
                        "tsr": 0.9,
                        "success_path_length_mean": 600.0,
                        "success_elapsed_time_mean": 250.0,
                        "success_energy_proxy_mean": 200000.0,
                        "success_path_smoothness_mean": 12.3,
                        "success_min_clear_mean": 4.25,
                        "planning_seconds_per_episode": 0.01,
                        "seconds_per_decision": 0.01,
                    }
                }
            }
        )
        self.assertIn("MinClear (m)", md)
        self.assertNotIn("| J |", md)

    def test_scheme_a_step_curriculum_and_scheme_b_sustained_collision_reward(self):
        from Env.rewards import compute_learning_reward
        from trainer import TrainingSchedule

        # 1) 方案 B 学习奖励：首次碰撞保留 -50，连续粘连步按 -5 计算，离开后再撞重新按 -50
        cfg_b = {"profile": "legacy", "sustained_collision_penalty": -5.0}
        r1, t1 = compute_learning_reward(-50.1, {}, {"step_collision": True}, cfg_b, prev_step_collision=False)
        r2, t2 = compute_learning_reward(-50.1, {}, {"step_collision": True}, cfg_b, prev_step_collision=True)
        r3, t3 = compute_learning_reward(-0.1, {}, {"step_collision": False}, cfg_b, prev_step_collision=True)
        self.assertAlmostEqual(r1, -50.1, places=6)
        self.assertAlmostEqual(t1["collision_relief"], 0.0, places=6)
        self.assertAlmostEqual(r2, -5.1, places=6)
        self.assertAlmostEqual(t2["collision_relief"], 45.0, places=6)
        self.assertAlmostEqual(r3, -0.1, places=6)
        self.assertAlmostEqual(t3["collision_relief"], 0.0, places=6)

        # 2) 方案 A 两段式步数课程配置与 TrainingSchedule.consider_step 切换逻辑
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_a = build_pretrain_config(
                output_root=root, val_suite_path=root / "v.json", device="cpu", seed=0, smoke=False, pretrain_strategy="scheme_a"
            )
            self.assertEqual(len(cfg_a["training_stages"]), 2)
            self.assertEqual(cfg_a["training_stages"][0]["env"]["domain_evolution"]["moving_obstacle_fraction"], 0.0)
            self.assertEqual(cfg_a["training_stages"][0]["advance_at_step"], 250_000)
            self.assertEqual(cfg_a["training_stages"][1]["env"]["domain_evolution"]["moving_obstacle_fraction"], 0.5)

            sched = TrainingSchedule(cfg_a["training_stages"])
            self.assertFalse(sched.consider_step(249_999, 1_000_000))
            self.assertTrue(sched.consider_step(250_000, 1_000_000))
            self.assertTrue(sched.advance(250_100, 1_000_000))
            self.assertEqual(sched.current_stage, 1)

            cfg_b_full = build_pretrain_config(
                output_root=root, val_suite_path=root / "v.json", device="cpu", seed=0, smoke=False, pretrain_strategy="scheme_b"
            )
            self.assertEqual(cfg_b_full["training_stages"][0]["env"]["max_steps"], 600)
            self.assertEqual(cfg_b_full["final_task"]["env"]["max_steps"], 2000)
            self.assertEqual(cfg_b_full["training"]["learning_reward"]["sustained_collision_penalty"], -5.0)

    def test_grlef_planning_seconds_excludes_rollout_ranker(self):
        """验证 GRL-EF† 的 planning_seconds 仅计入高层规划耗时，不含底层 rollout_ranker 仿真时间。"""
        import time
        import torch
        from Decision.external.neural_models import OpenAttentionTSPNet
        from Decision.external.neural_selectors import ExternalNeuralSelector

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "liu_gat_pomo_simpson.pt"
            net = OpenAttentionTSPNet(model_type="liu_gat_pomo", use_edge_bias=True, d_model=32, n_heads=4, n_layers=1)
            net.save(ckpt)
            sel = ExternalNeuralSelector(
                {
                    "strategy": LIU_ROLLOUT_STRATEGY,
                    "model_path": str(ckpt),
                    "device": "cpu",
                    "num_samples": 4,
                    "replan_mode": "open_loop",
                    "seed": 0,
                }
            )

            def slow_rollout_ranker(routes):
                time.sleep(0.08)
                return {
                    "num_generated": len(routes),
                    "winner_index": 0,
                    "candidates": [{"planned_sequence": list(routes[0]) + [-1], "actual_cost": 1.0}],
                }

            sel.rollout_ranker = slow_rollout_ranker
            ctx = {
                "visited": [0, 0, 0],
                "position": [10.0, 10.0],
                "goal": [10.0, 10.0],
                "current": [0.3, 0.1],
                "waypoints": [[50.0, 20.0], [100.0, 80.0], [40.0, 110.0]],
                "map_size": [150.0, 150.0],
                "obstacles": [],
                "boat_radius": 2.8,
                "step_count": 0,
                "metrics": {"path_length": 0.0, "elapsed_time": 0.0, "energy_proxy": 0.0, "path_smoothness": 0.0},
            }
            sel(ctx)
            summ = sel.summary()
            self.assertGreaterEqual(summ["rollout_seconds"], 0.07)
            self.assertLess(summ["planning_seconds"], 0.05)
            self.assertIn("rollout_seconds", sel.trace[0])


class TestReviewRound3Fixes(unittest.TestCase):
    """覆盖第三轮外部代码审查全部 P1/P2 修复点的回归测试。"""

    def test_r3_p1_1_suite_cache_rejects_mismatched_env_or_seeds(self):
        from experiments.dynamic_benchmark.suites import (
            DYNAMIC_SUITE_SCHEMA_VERSION,
            _clean_suite_env,
            _is_valid_cached_suite,
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.json"
            task_cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
            old_env = _clean_suite_env(task_cfg["env"])
            old_env["visit_radius"] = 2.0
            p.write_text(
                json.dumps(
                    {
                        "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
                        "task": "closed",
                        "env": old_env,
                        "cases": [{"seed": 100}, {"seed": 101}],
                    }
                ),
                encoding="utf-8",
            )
            self.assertFalse(
                _is_valid_cached_suite(
                    p, 2, expected_task="closed", expected_env=task_cfg["env"], expected_seeds=[100, 101]
                )
            )
            old_env["visit_radius"] = float(task_cfg["env"]["visit_radius"])
            p.write_text(
                json.dumps(
                    {
                        "schema_version": DYNAMIC_SUITE_SCHEMA_VERSION,
                        "task": "closed",
                        "env": old_env,
                        "cases": [{"seed": 100}, {"seed": 101}],
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(
                _is_valid_cached_suite(
                    p, 2, expected_task="closed", expected_env=task_cfg["env"], expected_seeds=[100, 101]
                )
            )
            self.assertFalse(
                _is_valid_cached_suite(
                    p, 2, expected_task="closed", expected_env=task_cfg["env"], expected_seeds=[100, 102]
                )
            )

    def test_r3_p1_2_eval_fingerprint_binds_physics_version(self):
        from Env.env import ENV_PHYSICS_VERSION
        from experiments.eval_fingerprint import can_resume_eval, compute_eval_fingerprint, write_eval_fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "best.pt"
            suite = root / "suite.json"
            eval_dir = root / "eval"
            eval_dir.mkdir()
            ckpt.write_bytes(b"ckpt")
            suite.write_text("{}", encoding="utf-8")
            (eval_dir / "summary.json").write_text("{}", encoding="utf-8")
            (eval_dir / "episodes.json").write_text("[]", encoding="utf-8")

            fp = compute_eval_fingerprint(ckpt, suite, {"strategy": "ext_ga"})
            self.assertEqual(fp["version"], 2)
            self.assertEqual(fp["physics_version"], ENV_PHYSICS_VERSION)
            write_eval_fingerprint(eval_dir, {**fp, "version": 1, "physics_version": "legacy_non_bounce"})
            self.assertFalse(can_resume_eval(eval_dir, fp))

    def test_r3_p1_3_separated_trajectory_still_marks_collision_via_substeps(self):
        from Decision.capability.collect import _build_leg_record

        obs = [{"x": 50.0, "y": 50.0, "radius": 4.0, "movable": False, "vx": 0.0, "vy": 0.0}]
        # 轨迹被刚体分离到障碍表面外 +0.001 m，但环境真实记录了 1 个碰撞子步
        boat_r = 2.7950849718747373
        traj = np.array([[40.0, 50.0, 0.0], [50.0 - (4.0 + boat_r + 0.001), 50.0, 0.0]], dtype=np.float64)
        thrust = np.zeros((2, 2), dtype=np.float64)
        start_ctx = {
            "position": np.array([40.0, 50.0]),
            "velocity": np.array([1.0, 0.0, 0.0]),
            "velocity_r": np.array([1.0, 0.0, 0.0]),
            "heading": 0.0,
            "left_thrust": 0.0,
            "right_thrust": 0.0,
            "current": np.array([0.0, 0.0]),
            "map_size": np.array([200.0, 200.0]),
            "boat_radius": boat_r,
            "dt": 0.05,
            "obstacles": obs,
            "metrics": {"path_length": 0.0, "elapsed_time": 0.0, "energy_proxy": 0.0, "path_smoothness": 0.0},
            "collision_substeps": 0,
        }
        end_ctx = dict(start_ctx)
        end_ctx["position"] = traj[-1, :2].copy()
        end_ctx["metrics"] = {"path_length": 3.0, "elapsed_time": 0.5, "energy_proxy": 10.0, "path_smoothness": 0.0}
        end_ctx["collision_substeps"] = 1
        sample = _build_leg_record(
            start_ctx=start_ctx,
            end_ctx=end_ctx,
            target_pos=np.array([70.0, 50.0]),
            chosen_index=0,
            traj_slice=traj,
            thrust_slice=thrust,
            velocity_r_slice=None,
            planner=None,
            heuristic_cfg=None,
            scene_seed=1,
            source_kind=0,
            leg_index=0,
            reached=True,
            valid_reach=True,
            leg_steps=1,
            use_astar=False,
        )
        self.assertEqual(sample["collision"], 1)
        self.assertLessEqual(sample["min_clear"], 0.0)
        self.assertGreater(float(sample["costs"][4]), 0.0)

    def test_r3_p1_4_oracle_snapshot_restores_damage_and_paralysis(self):
        from Env.env import USVEnv
        from experiments.capability_stage_a.oracle import _restore_env, _snapshot_env

        env = USVEnv(
            num_waypoints=1,
            waypoints=[(80.0, 20.0)],
            obstacles=[(45.0, 20.0, 4.0)],
            vortices=[],
            map_size=(100.0, 100.0),
            start=(38.0, 20.0),
            goal=(90.0, 20.0),
            background_current=(0.0, 0.0),
            damage_base=1.0,
            damage_velocity_coeff=0.0,
        )
        try:
            env.reset(seed=1)
            snap0 = _snapshot_env(env)
            env.robot.velocity_r = np.array([3.0, 0.0, 0.0])
            _, _, term, _, info = env.step([0.0, 0.0])
            self.assertTrue(term and info["paralyzed"] and env.damage == 1.0)
            _restore_env(env, snap0)
            self.assertFalse(env.paralyzed)
            self.assertAlmostEqual(env.damage, 0.0)
            self.assertEqual(env._last_damage_time, {})
            self.assertEqual(env.damage_events, [])
            self.assertEqual(env._collision_substeps, 0)
        finally:
            env.close()

    def test_r3_p1_5_clear_run_dir_refuses_to_delete_completed_run(self):
        from experiments.dynamic_benchmark.run_baselines import _clear_incomplete_run_dir

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "closed"
            sd = parent / "seed_0"
            (sd / "models").mkdir(parents=True)
            (sd / "models" / "best.pt").write_bytes(b"precious")
            (sd / "training_summary.json").write_text(json.dumps({"training_completed": True}), encoding="utf-8")

            with self.assertRaises(RuntimeError):
                _clear_incomplete_run_dir(parent, 0)
            self.assertTrue((sd / "models" / "best.pt").is_file())

            # 显式允许覆盖时可删除
            _clear_incomplete_run_dir(parent, 0, allow_overwrite_completed=True)
            self.assertFalse(sd.exists())

    def test_r3_p2_7_8_9_10_11_12_regressions(self):
        from Decision.external.traditional import ExternalTraditionalSelector
        from Decision.external.train_neural import train_single_external_model
        from Env.env import USVEnv
        from experiments.scenes import load_verified_suite

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # P2-7: 欧氏神经基线 AM 不应谎报 dynamic_ocean=True
            rep = train_single_external_model(
                "am", root / "ext", steps=1, batch_size=4, pomo_rollouts=2,
                scales_n=(5,), seed=0, device="cpu", val_num_scenes=2, dynamic_ocean=True,
            )
            self.assertEqual(rep["training_data_source"], "synthetic_euclidean")
            self.assertFalse(rep["dynamic_ocean"])
            self.assertIsNone(rep["train_seed_start"])

            # P2-8: 单例 scene 篡改 visit_radius 或 rigid_body_collision 必须被 load_verified_suite 拦截
            task = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
            env = build_env(task, "closed")
            env.reset(seed=200001)
            sc = env.get_scene()
            env.close()
            sc["visit_radius"] = 0.2
            sc["rigid_body_collision"] = False
            bad_suite = root / "bad_suite.json"
            bad_suite.write_text(
                json.dumps(
                    {
                        "task": "closed",
                        "env": task["env"],
                        "cases": [{"case_id": "c0", "seed": 200001, "scene": sc}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_verified_suite(bad_suite, "closed", [200001], expected_env=task["env"])

            # P2-9 & P2-11: 冻结域障碍按零速度碰撞，且瘫痪子步不漏计 energy_proxy
            env_e = USVEnv(
                num_waypoints=0,
                waypoints=[],
                obstacles=[(45.0, 20.0, 4.0)],
                vortices=[],
                map_size=(100.0, 100.0),
                start=(38.0, 20.0),
                goal=(90.0, 20.0),
                background_current=(0.0, 0.0),
                damage_base=1.0,
                damage_velocity_coeff=0.0,
            )
            try:
                env_e.reset(seed=3)
                env_e.robot.velocity_r = np.array([3.0, 0.0, 0.0])
                env_e.robot.left_thrust = 500.0
                env_e.robot.right_thrust = 500.0
                _, _, term_e, _, info_e = env_e.step([0.0, 0.0])
                self.assertTrue(term_e and info_e["paralyzed"])
                n_exec = len(env_e.trajectory) - 1
                self.assertAlmostEqual(info_e["energy_proxy"], n_exec * 1000.0 * env_e.robot.dt, places=5)
            finally:
                env_e.close()

            # P2-10: 开环传统基线在已定计划后障碍移动时不再重建 ReferencePlanner
            sel = ExternalTraditionalSelector({"strategy": "ext_sff", "replan_mode": "open_loop", "seed": 0})
            base_ctx = {
                "visited": [0, 0, 0],
                "position": [10.0, 10.0],
                "goal": [10.0, 10.0],
                "current": [0.2, 0.0],
                "waypoints": [[50.0, 20.0], [90.0, 60.0], [30.0, 90.0]],
                "map_size": [150.0, 150.0],
                "obstacles": [{"x": 70.0, "y": 40.0, "radius": 4.0}],
                "boat_radius": 2.8,
                "step_count": 0,
                "metrics": {"path_length": 0.0, "elapsed_time": 0.0, "energy_proxy": 0.0, "path_smoothness": 0.0},
            }
            first_t = sel(base_ctx)
            planner_id_0 = id(sel._planner)
            next_ctx = copy.deepcopy(base_ctx)
            next_ctx["visited"][first_t] = 1
            next_ctx["obstacles"] = [{"x": 75.0, "y": 44.0, "radius": 4.0}]
            sel(next_ctx)
            self.assertEqual(id(sel._planner), planner_id_0)


class TestSpeedupAndParallelVecEnv(unittest.TestCase):
    """验证热路径标量化数值等价性、TD3 批量推理以及 ParallelVecEnv 端到端训练闭环。"""

    def test_scalarized_motion_and_current_match_reference(self):
        from Env.env import Robot, USVEnv

        # 1) Robot.compute_motion 标量化快速路径与原矩阵求解严格等价（1e-12 内）
        for eff, damp in (((1.0, 1.0), 1.0), ((0.65, 0.8), 1.25), ((0.0, 0.0), 1.5)):
            r = Robot()
            r.theta = 0.73
            r.velocity_r = np.array([1.7, -0.45, 0.31], dtype=float)
            r.update_velocity(np.array([0.4, -0.25]))
            r.left_thrust = 620.0
            r.right_thrust = -280.0

            # 原矩阵参考实现
            R = r.rotation()
            v_r_b = np.array([*(R.T @ r.velocity_r[:2]), r.velocity_r[2]])
            v_b = np.array([*(R.T @ r.velocity[:2]), r.velocity[2]])
            u_r, v_r, yaw_r = v_r_b
            u, v, yaw = v_b
            C_RB = np.array([[0.0, 0.0, -r.m * v], [0.0, 0.0, r.m * u], [r.m * v, -r.m * u, 0.0]])
            C_A = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -20.0 * u_r], [0.0, 20.0 * u_r, 0.0]])
            D_n = np.diag([150.0 * abs(u_r), 150.0 * abs(v_r), 950.0 * abs(yaw_r)])
            f_l = r.left_thrust * eff[0]
            f_r = r.right_thrust * eff[1]
            tau = np.array([f_l + f_r, 0.0, (f_l - f_r) * r.width / 2.0])
            rhs = tau - C_RB @ v_b - C_A @ v_r_b - damp * (r.D + D_n) @ v_r_b
            v_r_new_b = v_r_b + np.linalg.solve(r.M, rhs) * r.dt
            vel_ref = np.array([*(R @ v_r_new_b[:2]), v_r_new_b[2]])

            r.compute_motion(thruster_efficiency=eff, damping_scale=damp)
            np.testing.assert_allclose(r.velocity_r, vel_ref, rtol=1e-12, atol=1e-12)

        # 2) get_current_velocity 标量快速路径与数组路径一致（静态与动态域均验证）
        for de_cfg in (None, make_dynamic_single_leg_task()["env"]["domain_evolution"]):
            env = USVEnv(
                num_waypoints=0,
                num_obstacles=2,
                num_vortices=4,
                map_size=(150.0, 150.0),
                domain_evolution=de_cfg,
            )
            try:
                env.reset(seed=17)
                xs = np.array([25.5, 80.2, 120.7])
                ys = np.array([40.1, 75.8, 110.3])
                vel_arr = env.get_current_velocity(xs, ys, t=12.5)
                for i in range(len(xs)):
                    vel_s = env.get_current_velocity(float(xs[i]), float(ys[i]), t=12.5)
                    np.testing.assert_allclose(vel_s, vel_arr[i], rtol=1e-12, atol=1e-12)
            finally:
                env.close()

    def test_td3_act_batch_matches_single_act(self):
        from Baseline.TD3.agent import Agent

        agent = Agent(45, 2, {"name": "TD3", "hidden_sizes": [64, 64]}, "cpu", seed=7)
        rng = np.random.default_rng(123)
        states = rng.normal(size=(8, 45)).astype(np.float32)
        batch_act = agent.act_batch(states, deterministic=True)
        single_acts = np.stack([agent.act(s, deterministic=True) for s in states], axis=0)
        np.testing.assert_allclose(batch_act, single_acts, rtol=1e-6, atol=1e-6)

    def test_parallel_vec_env_trainer_smoke_e2e(self):
        from experiments.dynamic_benchmark.run_baselines import build_pretrain_config
        from experiments.dynamic_benchmark.suites import ensure_all_dynamic_suites
        from runtime import load_checkpoint
        from trainer import train as run_td3_train

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suites = ensure_all_dynamic_suites(root / "suites", smoke=True)
            cfg = build_pretrain_config(
                output_root=root / "out",
                val_suite_path=suites["val_single_leg"],
                device="cpu",
                seed=0,
                smoke=True,
                pretrain_strategy="scheme_b_damage",
                num_envs=2,
            )
            cfg["algorithm"]["batch_size"] = 32
            cfg["training"]["total_timesteps"] = 120
            cfg["training"]["learning_starts"] = 32
            cfg["evaluation"]["frequency"] = 60
            run_dir = run_td3_train(cfg, "open", 0, run_id="vec_smoke", device="cpu")
            summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["training_completed"])
            self.assertEqual(summary["new_training_steps"], 120)
            self.assertTrue((run_dir / "models" / "best.pt").is_file())
            self.assertTrue((run_dir / "models" / "latest.pt").is_file())
            _, best_encoder, _ = load_checkpoint(run_dir / "models" / "best.pt", "cpu")
            self.assertEqual(best_encoder.state_dim, 45)
            agent, encoder, meta = load_checkpoint(run_dir / "models" / "latest.pt", "cpu")
            self.assertEqual(encoder.state_dim, 45)
            self.assertGreater(agent.update_count, 0)
            self.assertEqual(meta["config"]["training"]["num_envs"], 2)


if __name__ == "__main__":
    unittest.main()
