"""非平稳时空海洋演化与 USVEnv 向后兼容性单元测试。"""

from __future__ import annotations

import unittest

import numpy as np

from Env.domain_evolution import (
    OOD_CONDITIONS,
    make_marine_evolution_spec,
    make_ood_evolution_spec,
    severity_at,
)
from Env.env import USVEnv


class _CountingMidlegSelector:
    """最小化测试决策器：验证 allow_midleg_replan 开关及事件计数。"""

    def __init__(self, trigger_step: int = 4):
        self.trigger_step = int(trigger_step)
        self.calls = 0
        self.replan_checks = 0
        self.strategy = "test_midleg"

    def reset(self):
        self.calls = 0
        self.replan_checks = 0

    def should_replan(self, context: dict) -> bool:
        self.replan_checks += 1
        return int(context["step_count"]) == self.trigger_step

    def __call__(self, context: dict) -> int:
        self.calls += 1
        remaining = np.flatnonzero(np.asarray(context["visited"]) == 0)
        if not len(remaining):
            return -1
        # 每次调用在剩余未访问点中轮换选择，便于验证确实触发了中途切换
        return int(remaining[(self.calls - 1) % len(remaining)])

    def summary(self) -> dict:
        return {"decision_count": self.calls, "planning_seconds": 0.0}


class TestDomainEvolution(unittest.TestCase):
    def test_static_backward_compatibility(self):
        """domain_evolution=None 时，静态环境行为、快照键集合与轨迹完全保持一致。"""
        env_a = USVEnv(num_waypoints=4, num_obstacles=10, num_vortices=4, closed_loop=True,
                       target_selection="nearest_on_reach")
        env_b = USVEnv(num_waypoints=4, num_obstacles=10, num_vortices=4, closed_loop=True,
                       target_selection="nearest_on_reach", domain_evolution=None)
        obs_a, info_a = env_a.reset(seed=12345)
        obs_b, info_b = env_b.reset(seed=12345)
        self.assertNotIn("domain_evolution", info_a["scene"])
        self.assertEqual(info_a["scene"], info_b["scene"])
        np.testing.assert_allclose(obs_a["ego"], obs_b["ego"])
        np.testing.assert_allclose(obs_a["current"], obs_b["current"])

        for step in range(15):
            act = np.array([0.4, 0.25 if step % 2 == 0 else 0.5], dtype=np.float32)
            oa, ra, ta, tra, ia = env_a.step(act)
            ob, rb, tb, trb, ib = env_b.step(act)
            self.assertAlmostEqual(ra, rb, places=10)
            self.assertEqual(ta, tb)
            self.assertEqual(tra, trb)
            self.assertEqual(ia["domain_severity"], 0.0)
            np.testing.assert_allclose(oa["ego"], ob["ego"])
            np.testing.assert_allclose(oa["current"], ob["current"])

    def test_exogenous_marine_patterns_and_snapshot_reproducibility(self):
        """四种纯海洋演化模式严格外生、与策略轨迹无关，且 get_scene() 快照 100% 可复现。"""
        for pattern in ("gradual", "sudden", "joint", "recurrent"):
            spec = make_marine_evolution_spec(pattern)
            env1 = USVEnv(num_waypoints=6, num_obstacles=12, num_vortices=6, closed_loop=True,
                          target_selection="nearest_on_reach", domain_evolution=spec)
            _, info1 = env1.reset(seed=600001)
            scene = env1.get_scene()
            self.assertIn("domain_evolution", scene)
            self.assertEqual(len(scene["domain_evolution"]["vortex_drifts"]), 6)

            # 从同一快照构造两个独立环境，施加完全不同动作轨迹，验证相同物理时刻同坐标海流逐浮点一致
            env_ctrl_a = USVEnv(**scene, collision_damage_enabled=False)
            env_ctrl_b = USVEnv(**scene, collision_damage_enabled=False)
            env_ctrl_a.reset(seed=99)
            env_ctrl_b.reset(seed=99)

            for k in range(30):
                env_ctrl_a.step([0.8, 0.8])
                env_ctrl_b.step([-0.4, 0.9] if k % 3 == 0 else [0.2, -0.5])

            self.assertAlmostEqual(env_ctrl_a.elapsed_time, env_ctrl_b.elapsed_time, places=9)
            grid_x = np.array([40.0, 100.0, 150.0])
            grid_y = np.array([50.0, 110.0, 160.0])
            vel_a = env_ctrl_a.get_current_velocity(grid_x, grid_y)
            vel_b = env_ctrl_b.get_current_velocity(grid_x, grid_y)
            np.testing.assert_allclose(vel_a, vel_b, atol=1e-12)

            # 验证海流确实随时间发生明显演化（t=0 vs t=220s）
            vel_t0 = env_ctrl_a.get_current_velocity(grid_x, grid_y, t=0.0)
            vel_t220 = env_ctrl_a.get_current_velocity(grid_x, grid_y, t=220.0)
            self.assertGreater(float(np.linalg.norm(vel_t220 - vel_t0)), 0.15)

            # 严守信息边界：decision_context 不泄露 domain_evolution 或 severity
            ctx = env_ctrl_a.decision_context()
            self.assertIn("flow_history_times", ctx)
            self.assertEqual(len(ctx["flow_history"]), len(ctx["flow_history_times"]))
            for forbidden in ("domain_evolution", "domain_severity", "thruster_efficiency", "damping_scale"):
                self.assertNotIn(forbidden, ctx)

    def test_severity_profiles(self):
        """验证 gradual / sudden / joint / recurrent 四种演化曲线的定性形状。"""
        self.assertEqual(severity_at("gradual", 20.0), 0.0)
        self.assertGreater(severity_at("gradual", 150.0), 0.4)
        self.assertAlmostEqual(severity_at("gradual", 260.0), 1.0)

        self.assertEqual(severity_at("sudden", 80.0), 0.0)
        self.assertAlmostEqual(severity_at("sudden", 100.0), 1.0)

        self.assertLess(severity_at("joint", 80.0), severity_at("joint", 160.0))
        self.assertLess(severity_at("joint", 160.0), severity_at("joint", 230.0))

        # recurrent 应出现高 -> 低 -> 更高的往复特征
        s_hi1 = severity_at("recurrent", 80.0)
        s_lo = severity_at("recurrent", 140.0)
        s_hi2 = severity_at("recurrent", 200.0)
        self.assertGreater(s_hi1, 0.8)
        self.assertLess(s_lo, 0.3)
        self.assertGreater(s_hi2, s_hi1)

    def test_ood_conditions_and_thruster_degradation_effect(self):
        """10 种 OOD 配置均可正常构建运行，且推进器衰减确实降低相对航速。"""
        for cond in OOD_CONDITIONS:
            spec = make_ood_evolution_spec(cond)
            env = USVEnv(num_waypoints=4, num_obstacles=8, num_vortices=4, closed_loop=True,
                         target_selection="nearest_on_reach", domain_evolution=spec)
            obs, _ = env.reset(seed=610001)
            self.assertIn("ego", obs)
            env.step([0.6, 0.6])

        # 专项检验推进器衰减对同场景相对水速的物理影响
        base_env = USVEnv(waypoints=[(180.0, 180.0)], obstacles=[], vortices=[],
                          background_current=(0.0, 0.0), perception_noise=False)
        deg_spec = make_ood_evolution_spec("thruster_degradation")
        deg_spec["pattern"] = "constant"
        deg_spec["bg_amp_gain"] = 0.0
        deg_spec["bg_additive"] = [0.0, 0.0]
        deg_spec["gust_amp"] = 0.0
        deg_env = USVEnv(waypoints=[(180.0, 180.0)], obstacles=[], vortices=[],
                         background_current=(0.0, 0.0), perception_noise=False,
                         domain_evolution=deg_spec)
        base_env.reset(seed=7)
        deg_env.reset(seed=7)
        for _ in range(15):
            base_env.step([1.0, 1.0])
            deg_env.step([1.0, 1.0])
        sp_base = float(np.linalg.norm(base_env.robot.velocity_r[:2]))
        sp_deg = float(np.linalg.norm(deg_env.robot.velocity_r[:2]))
        self.assertGreater(sp_base, sp_deg + 0.25)

    def test_fork_freeze_domain_at_current_time(self):
        """开环仿真重排冻结域时间后，未来步进不泄露 t > t0 的流场演化。"""
        spec = make_marine_evolution_spec("sudden")
        env = USVEnv(num_waypoints=4, num_obstacles=8, num_vortices=4, closed_loop=True,
                     target_selection="nearest_on_reach", domain_evolution=spec)
        env.reset(seed=600002)
        v_t0 = env.get_current_velocity(100.0, 100.0, t=0.0)
        v_t120 = env.get_current_velocity(100.0, 100.0, t=120.0)
        self.assertGreater(float(np.linalg.norm(v_t120 - v_t0)), 0.15)

        fork, _, _ = env.fork_for_rollout(None, freeze_domain_at_current_time=True)
        fork.elapsed_time = 120.0
        v_fork = fork.get_current_velocity(100.0, 100.0)
        np.testing.assert_allclose(v_fork, v_t0, atol=1e-12)

    def test_midleg_replan_switch(self):
        """allow_midleg_replan 默认关闭；开启时在 should_replan 返回 True 的步触发中途重规划。"""
        sel_off = _CountingMidlegSelector(trigger_step=4)
        env_off = USVEnv(num_waypoints=4, num_obstacles=6, num_vortices=2, closed_loop=True,
                         target_selection="nearest_on_reach", target_selector=sel_off,
                         allow_midleg_replan=False)
        env_off.reset(seed=42)
        for _ in range(8):
            env_off.step([0.0, 0.0])
        self.assertEqual(sel_off.replan_checks, 0)
        self.assertEqual(env_off.midleg_replan_count, 0)

        sel_on = _CountingMidlegSelector(trigger_step=4)
        env_on = USVEnv(num_waypoints=4, num_obstacles=6, num_vortices=2, closed_loop=True,
                        target_selection="nearest_on_reach", target_selector=sel_on,
                        allow_midleg_replan=True)
        env_on.reset(seed=42)
        triggered_steps = []
        for s in range(8):
            _, _, _, _, info = env_on.step([0.0, 0.0])
            if info["midleg_replan"]:
                triggered_steps.append(s)
        self.assertEqual(env_on.midleg_replan_count, 1)
        self.assertEqual(len(triggered_steps), 1)
        self.assertGreaterEqual(sel_on.calls, 2)


if __name__ == "__main__":
    unittest.main()
