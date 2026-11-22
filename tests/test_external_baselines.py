"""外部 SOTA 对比方法（GA / LKH-3 / ACO+A* / SFF* / AM / POMO / NAR4TSP / Yue Liu）单元测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from Decision.external.cost_models import build_liu_sr_matrix, segment_hits_any_obstacle
from Decision.external.neural_selectors import ExternalNeuralSelector
from Decision.external.train_neural import train_single_external_model
from Decision.heuristic import make_selector
from Env.env import USVEnv
from runtime import resolve_decision_config


class TestExternalBaselines(unittest.TestCase):
    def test_liu_eq4_to_7_obstacle_and_current_cost(self):
        nodes = np.array([[0.0, 0.0], [100.0, 0.0], [50.0, 50.0]], dtype=np.float64)
        obs = [[50.0, 0.0, 6.0]]  # 阻挡 0 -> 1 直连线
        self.assertTrue(segment_hits_any_obstacle(nodes[0], nodes[1], obs, boat_radius=2.0))
        self.assertFalse(segment_hits_any_obstacle(nodes[0], nodes[2], obs, boat_radius=2.0))

        # 顺流向右 1.0 m/s
        cost_mat, coll_mat = build_liu_sr_matrix(
            nodes,
            current_local=np.array([1.0, 0.0]),
            obstacles=obs,
            boat_radius=2.0,
            nominal_speed=2.5,
        )
        self.assertEqual(int(coll_mat[0, 1]), 1)
        self.assertEqual(int(coll_mat[0, 2]), 0)
        # 顺流 (0->2) 应显著小于逆流 (2->0)
        self.assertLess(cost_mat[0, 2], cost_mat[2, 0])

        # 测试 Oracle 三点 Simpson 采样接口
        def fake_flow(x, y):
            return np.array([-1.0, 0.0]) if x > 40.0 else np.array([1.0, 0.0])

        c_oracle, _ = build_liu_sr_matrix(
            nodes,
            current_local=np.array([0.0, 0.0]),
            obstacles=[],
            boat_radius=0.0,
            nominal_speed=2.5,
            oracle_flow_fn=fake_flow,
        )
        self.assertGreater(c_oracle[0, 1], 0.0)

    def test_traditional_selectors_in_closed_loop_env(self):
        for strategy in ("ext_ga", "ext_lkh3", "ext_aco_astar", "ext_sff"):
            cfg = resolve_decision_config(
                {
                    "strategy": strategy,
                    "ga_pop_size": 12,
                    "ga_generations": 8,
                    "lkh_restarts": 3,
                    "aco_num_ants": 8,
                    "aco_iterations": 6,
                    "sff_max_iters": 80,
                }
            )
            selector = make_selector(cfg)
            env = USVEnv(
                num_waypoints=5,
                num_obstacles=10,
                num_vortices=4,
                closed_loop=True,
                target_selection="nearest_on_reach",
                target_selector=selector,
            )
            try:
                obs, _ = env.reset(seed=777)
                self.assertIn("target", obs)
                self.assertEqual(len(selector.trace), 1)
                ev = selector.trace[0]
                self.assertIn(ev["chosen_index"], range(5))
                self.assertEqual(len(ev["planned_sequence"]), 6)  # 5 waypoints + goal(-1)
                self.assertEqual(ev["planned_sequence"][-1], -1)
            finally:
                env.close()

    def test_neural_baselines_train_save_load_and_select(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            for model_name, strat in (
                ("am", "ext_am"),
                ("pomo", "ext_pomo"),
                ("nar4tsp", "ext_nar4tsp"),
                ("liu_gat_pomo", "ext_liu_gat_pomo"),
            ):
                rep = train_single_external_model(
                    model_name,
                    out_dir,
                    steps=2,
                    batch_size=8,
                    scales_n=(5, 6),
                    pomo_rollouts=6,
                    seed=0,
                    device="cpu",
                )
                ckpt = Path(rep["checkpoint"])
                self.assertTrue(ckpt.is_file())

                cfg = resolve_decision_config(
                    {
                        "strategy": strat,
                        "model_path": str(ckpt),
                        "device": "cpu",
                        "num_samples": 8,
                    }
                )
                selector = make_selector(cfg)
                self.assertIsInstance(selector, ExternalNeuralSelector)
                env = USVEnv(
                    num_waypoints=6,
                    num_obstacles=10,
                    num_vortices=4,
                    closed_loop=True,
                    target_selection="nearest_on_reach",
                    target_selector=selector,
                )
                try:
                    env.reset(seed=888)
                    self.assertEqual(len(selector.trace), 1)
                    ev = selector.trace[0]
                    self.assertIn(ev["chosen_index"], range(6))
                    self.assertEqual(len(ev["planned_sequence"]), 7)
                    self.assertEqual(ev["planned_sequence"][-1], -1)
                finally:
                    env.close()

            # 检验 Oracle-Current 消融模式可正常挂载流场回调
            oracle_cfg = resolve_decision_config(
                {
                    "strategy": "ext_liu_gat_pomo_oracle",
                    "model_path": str(out_dir / "liu_gat_pomo.pt"),
                    "device": "cpu",
                    "num_samples": 8,
                }
            )
            oracle_sel = make_selector(oracle_cfg)
            env = USVEnv(
                num_waypoints=5,
                num_obstacles=10,
                num_vortices=4,
                closed_loop=True,
                target_selection="nearest_on_reach",
                target_selector=oracle_sel,
            )
            try:
                oracle_sel.set_oracle_flow_fn(lambda x, y: env.get_current_velocity(x, y))
                env.reset(seed=889)
                self.assertEqual(len(oracle_sel.trace), 1)
            finally:
                env.close()

    def test_grl_ef_simpson_retrain_and_open_loop_rollout(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            rep = train_single_external_model(
                "liu_gat_pomo_simpson",
                out_dir,
                steps=2,
                batch_size=4,
                scales_n=(5,),
                pomo_rollouts=8,
                seed=0,
                device="cpu",
                val_num_scenes=4,
            )
            ckpt = Path(rep["checkpoint"])
            self.assertTrue(ckpt.is_file())
            self.assertEqual(ckpt.name, "liu_gat_pomo_simpson.pt")

            cfg = resolve_decision_config(
                {
                    "strategy": "ext_liu_gat_pomo_rollout",
                    "model_path": str(ckpt),
                    "device": "cpu",
                    "num_samples": 8,
                    "oracle_current": True,
                    "replan_mode": "open_loop",
                    "stochastic_sampling": True,
                }
            )
            selector = make_selector(cfg)
            self.assertIsInstance(selector, ExternalNeuralSelector)

            flow_calls = [0]
            rollout_calls = []

            def fake_rollout_ranker(routes):
                rollout_calls.append(list(routes))
                chosen_route = list(routes[0])
                return {
                    "num_generated": len(routes),
                    "candidates": [
                        {
                            "planned_sequence": chosen_route + [-1],
                            "success": True,
                            "collision": False,
                            "actual_cost": 1.23,
                        }
                    ],
                    "winner_index": 0,
                }

            env = USVEnv(
                num_waypoints=5,
                num_obstacles=10,
                num_vortices=4,
                closed_loop=True,
                target_selection="nearest_on_reach",
                target_selector=selector,
            )
            try:
                def counting_flow(x, y):
                    flow_calls[0] += 1
                    return env.get_current_velocity(x, y)

                selector.set_oracle_flow_fn(counting_flow)
                selector.rollout_ranker = fake_rollout_ranker
                env.reset(seed=890)
                self.assertGreater(flow_calls[0], 0)
                self.assertEqual(len(rollout_calls), 1)
                self.assertEqual(selector.summary()["decision_count"], 1)
                locked_plan = list(selector.trace[0]["planned_sequence"])
                self.assertEqual(len(locked_plan), 6)
                self.assertEqual(locked_plan[-1], -1)

                # 模拟已访问首目标和第三个目标，检验开环复用不重复触发 rollout 并跳过顺带访问点
                visited = np.zeros(5, dtype=bool)
                visited[locked_plan[0]] = True
                visited[locked_plan[1]] = True
                ctx = {
                    "position": env.robot.position.copy(),
                    "goal": env.goal.copy(),
                    "current": env.get_current_velocity(*env.robot.position),
                    "waypoints": env.waypoints.copy(),
                    "visited": visited,
                    "obstacles": [
                        {"x": float(o.x), "y": float(o.y), "radius": float(o.radius)}
                        for o in env.obstacles
                    ],
                    "map_size": env.map_size.copy(),
                    "boat_radius": env.robot.r,
                    "step_count": 10,
                    "metrics": {
                        "path_length": 10.0,
                        "elapsed_time": 5.0,
                        "energy_proxy": 100.0,
                        "path_smoothness": 0.1,
                    },
                }
                nxt = selector(ctx)
                self.assertEqual(nxt, locked_plan[2])
                self.assertEqual(len(rollout_calls), 1)
                self.assertEqual(selector.summary()["decision_count"], 1)
                self.assertTrue(selector.trace[-1].get("open_loop_cached"))

                # 全部访问完应返回 -1 且不触发 rollout
                ctx["visited"] = np.ones(5, dtype=bool)
                self.assertEqual(selector(ctx), -1)
                self.assertEqual(len(rollout_calls), 1)

                # reset 后应清空缓存计划并重新触发一次 rollout
                env.reset(seed=891)
                self.assertEqual(len(rollout_calls), 2)
                self.assertEqual(selector.summary()["decision_count"], 1)
            finally:
                env.close()

    def test_traditional_selectors_open_loop_replan_mode(self):
        cfg = resolve_decision_config(
            {
                "strategy": "ext_lkh3",
                "lkh_restarts": 2,
                "replan_mode": "open_loop",
            }
        )
        selector = make_selector(cfg)
        env = USVEnv(
            num_waypoints=5,
            num_obstacles=10,
            num_vortices=4,
            closed_loop=True,
            target_selection="nearest_on_reach",
            target_selector=selector,
        )
        try:
            env.reset(seed=892)
            self.assertEqual(selector.summary()["decision_count"], 1)
            locked = list(selector.trace[0]["planned_sequence"])
            self.assertEqual(len(locked), 6)
            self.assertEqual(locked[-1], -1)

            visited = np.zeros(5, dtype=bool)
            visited[locked[0]] = True
            ctx = {
                "position": env.robot.position.copy(),
                "goal": env.goal.copy(),
                "current": env.get_current_velocity(*env.robot.position),
                "waypoints": env.waypoints.copy(),
                "visited": visited,
                "obstacles": [
                    {"x": float(o.x), "y": float(o.y), "radius": float(o.radius)}
                    for o in env.obstacles
                ],
                "map_size": env.map_size.copy(),
                "boat_radius": env.robot.r,
                "step_count": 5,
                "metrics": {
                    "path_length": 5.0,
                    "elapsed_time": 2.0,
                    "energy_proxy": 50.0,
                    "path_smoothness": 0.05,
                },
            }
            self.assertEqual(selector(ctx), locked[1])
            self.assertEqual(selector.summary()["decision_count"], 1)
            self.assertTrue(selector.trace[-1].get("open_loop_cached"))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
