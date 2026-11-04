"""目标决策器的独立恢复、显式覆盖、共享场景和诊断产物验证。"""

import argparse
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluator import evaluate_suite, main as evaluate_main, summarize_records
from experiments.compare import compare_checkpoints, decision_for_checkpoint, parse_decisions
from experiments.compare_decisions import compare_scenarios, scenario_configs
from experiments.scenes import load_or_create_suite


def calibration():
    return {"version": 1, "nominal_speed": 2.5, "nominal_yaw_rate": .3,
            "nominal_thrust": 1187.5, "multipliers": [1., 1., 1., 1.],
            "scales": [100., 50., 50000., 2.],
            "source_checkpoint": {"path": "pi_a.pt", "sha256": "a" * 64}}


def decision(strategy="cost_greedy"):
    return {"strategy": strategy, "calibration": calibration()}


def task():
    return {"task": "closed", "env": {"num_waypoints": 0, "num_obstacles": 0,
            "num_vortices": 0, "map_size": [200., 200.], "start": [5., 5.],
            "goal": None, "max_steps": 2, "background_current": [0., 0.],
            "target_selection": "nearest_on_reach", "perception_noise": False},
            "evaluation": {"test_seeds": [20000], "suite_root": "unused"}}


class ZeroAgent:
    def act(self, state, deterministic=False):
        if not deterministic:
            raise AssertionError("比较必须使用确定性策略")
        return np.zeros(2, dtype=np.float32)


class FlexibleEncoder:
    def validate_env(self, env):
        pass

    def __call__(self, observation):
        return np.zeros(45, dtype=np.float32)


def raw_record():
    return {"success": True, "collision": False, "collision_steps": 0, "num_visited": 0,
            "termination_reason": "success", "episode_return": 5., "path_length": 0.,
            "elapsed_time": .05, "energy_proxy": 0., "path_smoothness": 0.}


class DecisionEvaluationTests(unittest.TestCase):
    def test_legacy_summary_stays_unchanged_and_new_diagnostics_are_separate(self):
        original = raw_record()
        self.assertNotIn("decision", summarize_records([original]))
        first, second = copy.deepcopy(original), copy.deepcopy(original)
        first["decision"] = {"strategy": "cost_greedy", "summary": {"decision_count": 2,
            "planning_seconds": .2, "infeasible_candidates": 3, "fallback_count": 1}, "trace": []}
        second["decision"] = {"strategy": "cost_tour", "summary": {"decision_count": 1,
            "planning_seconds": .4, "infeasible_candidates": 0, "fallback_count": 0}, "trace": []}
        summary = summarize_records([first, second])
        self.assertEqual(summary["success_count"], 2)
        self.assertEqual(summary["decision"]["decision_count"], 3)
        self.assertAlmostEqual(summary["decision"]["planning_seconds"], .6)
        self.assertEqual(summary["decision"]["infeasible_candidates"], 3)
        self.assertEqual(summary["decision"]["fallback_count"], 1)
        self.assertAlmostEqual(summary["decision"]["seconds_per_decision"], .2)

    def test_checkpoint_decision_restores_embedded_calibration_and_override_reuses_it(self):
        self.assertIsNone(decision_for_checkpoint({}))
        metadata = {"decision": decision()}
        before = copy.deepcopy(metadata)
        restored = decision_for_checkpoint(metadata)
        overridden = decision_for_checkpoint(metadata, "cost_tour")
        self.assertEqual(restored["strategy"], "cost_greedy")
        self.assertEqual(overridden["strategy"], "cost_tour")
        self.assertEqual(overridden["calibration"], restored["calibration"])
        self.assertEqual(metadata, before)
        self.assertEqual(decision_for_checkpoint(metadata, "nearest")["strategy"], "nearest")

    def test_suite_decision_records_do_not_change_physical_scenes(self):
        suite = load_or_create_suite(task(), [20000, 20001], None)
        with tempfile.TemporaryDirectory() as directory:
            base_summary, base = evaluate_suite(ZeroAgent(), FlexibleEncoder(), suite)
            summary, records = evaluate_suite(ZeroAgent(), FlexibleEncoder(), suite,
                decision_config=decision(), output_dir=directory, save_trajectories=True)
            self.assertEqual(summary["success_count"], base_summary["success_count"])
            self.assertEqual([r["scene"] for r in records], [r["scene"] for r in base])
            self.assertEqual([r["case_id"] for r in records], [r["case_id"] for r in base])
            self.assertNotIn("decision", base[0])
            self.assertEqual(records[0]["decision"]["strategy"], "cost_greedy")
            self.assertIsInstance(records[0]["decision"]["trace"], list)
            self.assertEqual(json.loads((Path(directory) / "episodes.json").read_text()), records)
            json.dumps(records, allow_nan=False)

    def test_same_checkpoint_can_be_compared_with_three_strategies(self):
        with tempfile.TemporaryDirectory() as directory:
            config = task()
            config["evaluation"]["suite_root"] = str(Path(directory) / "scenes")
            checkpoint = Path(directory) / "unchanged.pt"
            checkpoint.write_bytes(b"source checkpoint fixture")
            original = checkpoint.read_bytes()
            labels = ["nearest", "greedy", "tour"]
            with patch("experiments.compare.load_checkpoint", return_value=(ZeroAgent(), FlexibleEncoder(), {})):
                with redirect_stdout(io.StringIO()):
                    result = compare_checkpoints([(label, checkpoint) for label in labels], config,
                        device="cpu", output_dir=Path(directory) / "comparison",
                        decisions={"nearest": "nearest", "greedy": "cost_greedy", "tour": "cost_tour"},
                        calibration=calibration())
            self.assertEqual(checkpoint.read_bytes(), original)
            self.assertEqual(result["common_success"]["num_cases"], 1)
            self.assertEqual([result["models"][label]["decision"]["strategy"] for label in labels],
                             ["nearest", "cost_greedy", "cost_tour"])
            scenes = [json.loads((Path(result["models"][label]["output_dir"]) / "episodes.json").read_text())[0]["scene"]
                      for label in labels]
            self.assertTrue(all(scene == scenes[0] for scene in scenes))
            self.assertTrue(all(result["models"][label]["decision_source"] == "override" for label in labels))

    def test_standalone_new_checkpoint_needs_no_external_calibration_file(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata = {"config": {"evaluation": {}, "logging": {}}, "task": "open", "global_step": 12,
                "final_task": task(), "decision": decision("cost_tour"),
                "evaluation": {"test_seeds": [20000], "suite_root": str(Path(directory) / "suite")}}
            with patch("runtime.load_checkpoint", return_value=(ZeroAgent(), FlexibleEncoder(), metadata)):
                with redirect_stdout(io.StringIO()):
                    evaluate_main(["--checkpoint", "unused.pt", "--device", "cpu", "--output-dir", directory,
                                   "--no-trajectories"])
            saved = json.loads((Path(directory) / "random/episodes.json").read_text())[0]
            self.assertEqual(saved["decision"]["strategy"], "cost_tour")
            self.assertTrue(saved["success"])

    def test_named_overrides_reject_typos_and_unknown_labels(self):
        parser = argparse.ArgumentParser()
        self.assertEqual(parse_decisions(parser, ["a=cost_tour"], {"a"}), {"a": "cost_tour"})
        for entries in (["b=cost_tour"], ["a=typo"], ["a=nearest", "a=cost_greedy"]):
            with redirect_stdout(io.StringIO()), patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_decisions(parser, entries, {"a"})

    def test_five_scenario_configs_and_batch_report_share_existing_loop(self):
        config = task()
        original = copy.deepcopy(config)
        with tempfile.TemporaryDirectory() as directory:
            scenarios = scenario_configs(config, directory)
            self.assertEqual([s["counts"] for s in scenarios.values()],
                             [[3, 10, 4], [6, 10, 4], [3, 20, 4], [3, 10, 8], [6, 20, 8]])
            roots = [s["config"]["evaluation"]["suite_root"] for s in scenarios.values()]
            self.assertEqual(len(set(roots)), 5)
            self.assertEqual(config, original)
            s = summarize_records([raw_record()])
            fake = {"models": {"a": {"summary": s, "decision": {"strategy": "nearest"}}},
                    "common_success": {"num_cases": 0, "coverage": 0., "metrics": {"a": {m + "_mean": None for m in
                     ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")}}}}
            with patch("experiments.compare_decisions.compare_checkpoints", return_value=fake) as compare:
                report = compare_scenarios([("a", "a.pt")], config, output_dir=directory, plots=False)
            self.assertEqual(compare.call_count, 5)
            self.assertEqual(len(report["scenarios"]), 5)
            self.assertTrue((Path(directory) / "generalization.json").exists())
            self.assertTrue((Path(directory) / "analysis_report.md").exists())


if __name__ == "__main__":
    unittest.main()
