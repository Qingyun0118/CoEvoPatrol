"""验证几何净空、四项代价、状态衔接和局部/全程选择的差别。"""

import copy
import json
import math
import unittest

import numpy as np

from Decision.geometry import ReferencePlanner
from Decision.heuristic import METRICS, estimate_leg, make_selector, resolve_config


def context(count=1):
    return {"position": np.array([20., 20.]), "velocity": np.array([2.5, 0., 0.]),
            "velocity_r": np.array([2.5, 0., 0.]), "heading": 0., "left_thrust": 500.,
            "right_thrust": 500., "last_path_direction": 0., "current": np.zeros(2),
            "map_size": np.array([200., 200.]), "boat_radius": 2.8, "boat_width": 2.5,
            "dt": .05, "waypoints": np.array([[40. + i * 10., 20.] for i in range(count)]).reshape(-1, 2),
            "visited": np.zeros(count, dtype=int), "goal": np.array([20., 20.]),
            "obstacles": [], "metrics": dict.fromkeys(METRICS, 0.), "step_count": 0,
            "max_steps": 2000, "success": False}


def settings(strategy="cost_greedy"):
    return {"strategy": strategy,
            "calibration": {"version": 1, "nominal_speed": 2.5, "nominal_yaw_rate": .3,
                            "nominal_thrust": 1000., "multipliers": [1.] * 4,
                            "scales": [100., 50., 50000., 10.],
                            "source_checkpoint": {"path": "fixture.pt", "sha256": "fixture"}}}


class GeometryTests(unittest.TestCase):
    def test_direct_and_obstacle_detour_have_exact_segment_clearance(self):
        state = context()
        planner = ReferencePlanner(state)
        target = np.array([100., 20.])
        np.testing.assert_array_equal(planner.path(state["position"], target), [[20., 20.], [100., 20.]])
        state["obstacles"] = [{"x": 60., "y": 20., "radius": 4.}]
        planner = ReferencePlanner(state)
        path = planner.path(state["position"], target)
        self.assertGreater(len(path), 2)
        self.assertGreater(np.linalg.norm(np.diff(path, axis=0), axis=1).sum(), 80.)
        self.assertTrue(all(planner.segment_clear(a, b) for a, b in zip(path[:-1], path[1:])))
        np.testing.assert_array_equal(planner.path(target, state["position"]), path[::-1])

    def test_free_endpoints_do_not_allow_diagonal_crossing_circle(self):
        state = context()
        state["boat_radius"] = .1
        state["obstacles"] = [{"x": 21., "y": 21., "radius": .3}]
        planner = ReferencePlanner(state, resolution=2, safety_margin=0)
        self.assertTrue(planner.segment_clear([20., 20.], [20., 20.]))
        self.assertTrue(planner.segment_clear([22., 22.], [22., 22.]))
        self.assertFalse(planner.segment_clear([20., 20.], [22., 22.]))
        path = planner.path([20., 20.], [22., 22.])
        self.assertGreater(len(path), 2)
        self.assertTrue(all(planner.segment_clear(a, b) for a, b in zip(path[:-1], path[1:])))


class CostTests(unittest.TestCase):
    def test_four_metrics_units_and_local_flow_asymmetry(self):
        state = context()
        nominal = estimate_leg(state, [100., 20.], settings())
        self.assertEqual(nominal["raw_costs"], [80., 32., 32000., 0.])
        state["current"] = np.array([.5, 0.])
        following = estimate_leg(state, [100., 20.], settings())
        reverse = {**state, "position": np.array([100., 20.]), "heading": math.pi,
                   "last_path_direction": math.pi, "velocity_r": np.array([-2.5, 0., 0.])}
        adverse = estimate_leg(reverse, [20., 20.], settings())
        self.assertAlmostEqual(following["raw_costs"][1], 80 / 3)
        self.assertAlmostEqual(adverse["raw_costs"][1], 80 / 2)
        self.assertLess(following["score"], adverse["score"])

    def test_s_uses_last_ground_track_and_yaw_time_uses_heading(self):
        state = context()
        state["last_path_direction"] = math.pi / 2
        estimate = estimate_leg(state, [100., 20.], settings())
        self.assertAlmostEqual(estimate["raw_costs"][3], (math.pi / 2) ** 2)
        self.assertEqual(estimate["raw_costs"][1], 32.)
        self.assertEqual(estimate["terminal_state"]["last_path_direction"], 0.)
        state["heading"] = math.pi / 2
        turning = estimate_leg(state, [100., 20.], settings())
        self.assertAlmostEqual(turning["raw_costs"][1] - estimate["raw_costs"][1], math.pi / 2 / .3)

    def test_virtual_arrival_and_no_real_context_mutation(self):
        state = context()
        before = copy.deepcopy(state)
        first = estimate_leg(state, [40., 20.], settings())
        future = {**state, **first["terminal_state"]}
        second = estimate_leg(future, [40., 40.], settings())
        self.assertAlmostEqual(second["raw_costs"][3], (math.pi / 2) ** 2)
        self.assertAlmostEqual(second["raw_costs"][1], 8. + math.pi / 2 / .3)
        for key in ("position", "velocity", "velocity_r", "current", "waypoints", "visited"):
            np.testing.assert_array_equal(state[key], before[key])
        self.assertEqual(state["metrics"], before["metrics"])

    def test_nominal_infeasibility_is_json_safe_and_normalization_is_applied(self):
        state = context()
        state["current"] = np.array([0., 3.])
        blocked = estimate_leg(state, [100., 20.], settings())
        self.assertFalse(blocked["feasible"])
        self.assertIsNone(blocked["score"])
        json.dumps(blocked, allow_nan=False)
        state["current"] = np.zeros(2)
        configured = settings()
        configured["calibration"]["multipliers"] = [2., 3., 4., 5.]
        estimate = estimate_leg(state, [100., 20.], configured)
        np.testing.assert_allclose(estimate["costs"], np.array(estimate["raw_costs"]) * [2, 3, 4, 5])
        self.assertAlmostEqual(estimate["score"], np.mean(np.array(estimate["costs"]) / [100, 50, 50000, 10]))


class SelectorTests(unittest.TestCase):
    @staticmethod
    def fake_legs(selector, table):
        def estimate(state, target):
            a = tuple(np.asarray(state["position"]))
            b = tuple(np.asarray(target))
            score = float(table[a, b])
            terminal = {key: copy.deepcopy(state[key]) for key in
                        ("velocity", "velocity_r", "heading", "left_thrust", "right_thrust", "last_path_direction")}
            terminal["position"] = list(target)
            return {"feasible": True, "raw_costs": [score] * 4, "costs": [score] * 4,
                    "score": score, "terminal_state": terminal, "reason": None,
                    "path": [list(a), list(b)]}
        selector._estimate = estimate

    def test_full_tour_differs_from_greedy_and_closes_once(self):
        state = context(2)
        a, b, c = tuple(state["position"]), tuple(state["waypoints"][0]), tuple(state["waypoints"][1])
        table = {(a, b): 1, (a, c): 2, (b, c): 100, (c, b): 1, (b, a): 1, (c, a): 1}
        greedy, tour = make_selector(settings()), make_selector(settings("cost_tour"))
        self.fake_legs(greedy, table)
        self.fake_legs(tour, table)
        self.assertEqual(greedy(state), 0)
        self.assertEqual(tour(state), 1)
        self.assertEqual(tour.trace[0]["planned_sequence"], [1, 0, -1])
        self.assertEqual(tour.trace[0]["tour_score"], 4.)
        self.assertEqual(tour.trace[0]["tour_costs"], [4.] * 4)

    def test_counts_zero_one_three_six_eight_and_capacity(self):
        for count in (0, 1, 3, 6, 8):
            state = context(count)
            selector = make_selector(settings("cost_tour"))
            unique = [tuple(state["position"]), *(tuple(p) for p in state["waypoints"])]
            table = {(a, b): 1 for a in unique for b in unique if a != b}
            table[unique[0], unique[0]] = 0
            self.fake_legs(selector, table)
            self.assertEqual(selector(state), 0 if count else -1)
            self.assertEqual(selector.trace[0]["planned_sequence"], [*range(count), -1])
            if count:
                self.assertEqual(selector.trace[0]["tour_score"], count + 1)
        with self.assertRaises(ValueError):
            make_selector(settings("cost_tour"))(context(9))

    def test_tour_accumulates_turns_from_virtual_arrival_direction(self):
        state = context(2)
        state["waypoints"] = np.array([[40., 20.], [20., 40.]])
        state["heading"] = state["last_path_direction"] = math.pi
        state["velocity"] = state["velocity_r"] = np.array([-2.5, 0., 0.])
        configured = settings("cost_tour")
        configured["weights"] = [0., 0., 0., 1.]
        selector = make_selector(configured)
        self.assertEqual(selector(state), 1)
        self.assertEqual(selector.trace[0]["planned_sequence"], [1, 0, -1])
        expected = (math.pi / 2) ** 2 + 2 * (3 * math.pi / 4) ** 2
        self.assertAlmostEqual(selector.trace[0]["tour_costs"][3], expected)
        self.assertAlmostEqual(selector.trace[0]["tour_score"], expected / 10)

    def test_fallback_keeps_nearest_tie_and_records_actual_increment_once(self):
        state = context(2)
        state["waypoints"] = np.array([[40., 30.], [40., 10.]])
        state["current"] = np.array([0., 10.])
        selector = make_selector(settings())
        self.assertEqual(selector(state), 0)
        self.assertEqual(selector.summary()["fallback_count"], 1)
        self.assertEqual(selector.summary()["infeasible_candidates"], 2)
        state["metrics"] = dict(zip(METRICS, [20., 10., 10000., .2]))
        state["visited"][0] = 1
        selector.finish(state)
        selector.finish(state)
        self.assertEqual(selector.trace[0]["actual_costs"], [20., 10., 10000., .2])
        self.assertTrue(selector.trace[0]["actual_target_reached"])
        json.dumps(selector.trace, allow_nan=False)
        selector.reset()
        self.assertEqual(selector.trace, [])
        self.assertEqual(selector.summary()["decision_count"], 0)

    def test_bad_calibration_rejected_and_nearest_uses_original_environment(self):
        self.assertIsNone(make_selector(None))
        self.assertIsNone(make_selector({"strategy": "nearest"}))
        for key, value in (("nominal_speed", 0), ("scales", [1., 1., 0., 1.])):
            config = settings()
            config["calibration"][key] = value
            with self.assertRaises(ValueError):
                resolve_config(config)


if __name__ == "__main__":
    unittest.main()
