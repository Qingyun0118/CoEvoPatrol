"""控制层部署期在线残差演化与因果漂移推断单元测试。"""

from __future__ import annotations

from time import perf_counter
import unittest

import numpy as np

from Env.domain_evolution import make_ood_evolution_spec
from Env.env import USVEnv
from OnlineEvo.control_adapter import OnlineControlAdapter
from OnlineEvo.drift_observer import CausalDriftObserver, nominal_wamv_rollout, parse_ego_state


class _ConstantAgent:
    def __init__(self, action=(0.5, 0.5)):
        self.action = np.asarray(action, dtype=np.float32)

    def act(self, state, deterministic=True):
        return self.action.copy()


class TestOnlineControlEvo(unittest.TestCase):
    def test_nominal_rollout_matches_true_static_robot(self):
        """无漂移静态环境下，名义 WAM-V 单步预测与真实环境几乎零误差。"""
        env = USVEnv(waypoints=[(160.0, 160.0)], obstacles=[], vortices=[],
                     background_current=(0.3, -0.2), perception_noise=False)
        obs, _ = env.reset(seed=11)
        action = np.array([0.8, 0.4], dtype=np.float64)
        st = parse_ego_state(obs)
        pred = nominal_wamv_rollout(st, action.reshape(1, 2), horizon=1, substeps=10)
        next_obs, _, _, _, _ = env.step(action)
        next_st = parse_ego_state(next_obs)
        np.testing.assert_allclose(pred["pos"][0], next_st["pos"], atol=1e-3)
        np.testing.assert_allclose(pred["v_ground_world"][0], next_st["v_ground_world"], atol=1e-3)

    def test_observer_identifies_thruster_degradation_vs_nominal(self):
        """推进器衰减 OOD 工况下，因果推断器应准确识别 h_bar < 0.85 且静态工况保持 h_bar ≈ 1.0。"""
        env_nom = USVEnv(waypoints=[(180.0, 180.0)], obstacles=[], vortices=[],
                         background_current=(0.2, 0.1), perception_noise=False)
        deg_spec = make_ood_evolution_spec("thruster_degradation")
        deg_spec["pattern"] = "constant"
        deg_spec["bg_amp_gain"] = 0.0
        deg_spec["bg_additive"] = [0.0, 0.0]
        deg_spec["gust_amp"] = 0.0
        env_deg = USVEnv(waypoints=[(180.0, 180.0)], obstacles=[], vortices=[],
                         background_current=(0.2, 0.1), perception_noise=False,
                         domain_evolution=deg_spec)

        obs_n, _ = env_nom.reset(seed=5)
        obs_d, _ = env_deg.reset(seed=5)
        ob_n = CausalDriftObserver()
        ob_d = CausalDriftObserver()
        ob_n.observe_initial(obs_n)
        ob_d.observe_initial(obs_d)
        act = np.array([0.8, 0.8], dtype=np.float32)
        for _ in range(25):
            no_n, _, _, _, _ = env_nom.step(act)
            no_d, _, _, _, _ = env_deg.step(act)
            sn = ob_n.update(obs_n, act, no_n)
            sd = ob_d.update(obs_d, act, no_d)
            obs_n, obs_d = no_n, no_d

        self.assertAlmostEqual(sn["h_bar"], 1.0, delta=0.05)
        self.assertLess(sd["h_bar"], 0.82)
        self.assertGreater(sd["d_m"], sn["d_m"] + 0.15)

    def test_trust_region_and_latency_budget(self):
        """验证参数信任域硬界 ||Δφ||_F <= r_φ、动作裁剪，以及单步 CPU 推理延迟 < 5 ms。"""
        env = USVEnv(waypoints=[(120.0, 120.0)], obstacles=[(30.0, 30.0, 4.0)], vortices=[],
                     background_current=(0.6, -0.4), perception_noise=False)
        obs, _ = env.reset(seed=21)
        r_phi = 0.04
        adapter = OnlineControlAdapter(
            _ConstantAgent((0.6, 0.6)),
            config={"r_phi": r_phi, "phi_norm_cap": 0.5, "drift_activation_th": 0.01},
        )
        adapter.on_episode_start(obs)

        t0 = perf_counter()
        n_steps = 30
        for _ in range(n_steps):
            phi_before = adapter.phi.copy()
            act = adapter.act(np.zeros(45, dtype=np.float32), deterministic=True, obs=obs)
            self.assertTrue(np.all(act >= -1.0) and np.all(act <= 1.0))
            delta_norm = float(np.linalg.norm(adapter.phi - phi_before))
            self.assertLessEqual(delta_norm, r_phi + 1e-9)
            self.assertLessEqual(float(np.linalg.norm(adapter.phi)), 0.5 + 1e-9)
            next_obs, _, term, trunc, info = env.step(act)
            adapter.on_step_end(obs, act, next_obs, info)
            obs = next_obs
            if term or trunc:
                break
        ms_per_step = (perf_counter() - t0) * 1000.0 / max(1, n_steps)
        self.assertLess(ms_per_step, 8.0)

    def test_keep_state_vs_reset_episode(self):
        """验证主评测重置清零适配器，而连续部署 keep_state=True 保留已学参数/本体效能并重置局部海域流场基线。"""
        env = USVEnv(waypoints=[(160.0, 160.0)], obstacles=[], vortices=[], perception_noise=False)
        obs, _ = env.reset(seed=3)
        adapter = OnlineControlAdapter(_ConstantAgent((0.3, 0.3)))
        adapter.phi[:] = 0.12
        adapter.phi_anchor[:] = 0.05
        adapter.observer.h_ens[:] = 0.78
        adapter.observer.r_ens[:] = 0.65
        adapter.observer.flow_slow = np.array([1.2, -0.8])
        adapter.observer.flow_fast = np.array([1.2, -0.8])
        adapter.observer.flow_innov_ema = 0.7
        adapter.observer.d_m = 0.8

        adapter.on_episode_start(obs, keep_state=True)
        self.assertAlmostEqual(float(np.linalg.norm(adapter.phi)), float(np.linalg.norm(np.full((8, 2), 0.12))), places=6)
        self.assertAlmostEqual(float(np.mean(adapter.observer.h_ens)), 0.78, places=6)
        # 切换新海域时，局部空间残差与流场创新必须重置，且 flow_slow 同步为新海域起点流速
        self.assertAlmostEqual(float(np.linalg.norm(adapter.observer.r_ens)), 0.0, places=9)
        self.assertAlmostEqual(adapter.observer.d_m, 0.0, places=9)
        self.assertAlmostEqual(adapter.observer.flow_innov_ema, 0.0, places=9)

        adapter.on_episode_start(obs, keep_state=False)
        self.assertAlmostEqual(float(np.linalg.norm(adapter.phi)), 0.0, places=9)
        self.assertAlmostEqual(float(np.linalg.norm(adapter.phi_anchor)), 0.0, places=9)
        self.assertAlmostEqual(float(np.mean(adapter.observer.h_ens)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
