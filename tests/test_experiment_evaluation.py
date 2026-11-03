"""验证跨策略共享快照、统一指标、来源成本与共同成功子集。"""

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
from experiments.compare import compare_checkpoints, common_success_metrics, training_provenance
from experiments.scenes import load_or_create_suite
from runtime import build_env


class ZeroAgent:
    def act(self, state, deterministic=False):
        if not deterministic:
            raise AssertionError("共享评估必须禁用探索")
        return np.zeros(2, dtype=np.float32)

    def observe(self, transition):
        raise AssertionError("共享评估不得写经验池")

    def update(self):
        raise AssertionError("共享评估不得训练模型")


class FlexibleEncoder:
    """不声明固定 N，验证新评估入口优先调用 validate_env。"""
    def validate_env(self, env):
        if env.num_waypoints > 3:
            raise ValueError("超出测试容量")

    def __call__(self, observation):
        return np.zeros(45, dtype=np.float32)


def task_config(num_waypoints=3):
    return {"task": "closed", "env": {
        "num_waypoints": num_waypoints, "num_obstacles": 0, "num_vortices": 0,
        "map_size": [200., 200.], "start": [5., 5.], "goal": None,
        "background_current": [0., 0.], "max_steps": 2,
        "perception_noise": False, "random_initial_heading": True,
    }}


def record(case_id, success, length, collision=False):
    return {"case_id": case_id, "success": success, "collision": collision,
            "collision_steps": 3 if collision else 0, "num_visited": 3 if success else 1,
            "termination_reason": "success" if success else "time_limit", "episode_return": 5.,
            "path_length": length, "elapsed_time": 2 * length,
            "energy_proxy": 3 * length, "path_smoothness": 4 * length}


class ExperimentEvaluationTests(unittest.TestCase):
    def test_cached_suite_retains_actual_heading_and_rejects_config_change(self):
        config = task_config()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            suite = load_or_create_suite(config, [12, 13], path)
            self.assertEqual(suite, load_or_create_suite(config, [12, 13], path))
            for case in suite["cases"]:
                self.assertIsInstance(case["scene"]["initial_heading"], float)
                env = build_env(config, "closed", case["scene"])
                try:
                    env.reset(seed=case["seed"])
                    self.assertEqual(env.robot.theta, case["scene"]["initial_heading"])
                    np.testing.assert_allclose(env.waypoints, case["scene"]["waypoints"])
                finally:
                    env.close()
            changed = copy.deepcopy(config)
            changed["env"]["max_steps"] = 3
            with self.assertRaisesRegex(ValueError, "不一致"):
                load_or_create_suite(changed, [12, 13], path)
            with self.assertRaisesRegex(ValueError, "不一致"):
                load_or_create_suite(config, [13, 12], path)
            invalid = copy.deepcopy(config)
            invalid["env"]["background_current"][0] = float("nan")
            with self.assertRaises(ValueError):
                load_or_create_suite(invalid, [12], Path(directory) / "invalid.json")
            self.assertFalse((Path(directory) / "invalid.json").exists())

    def test_suite_replays_identical_cases_and_saves_raw_trajectories(self):
        suite = load_or_create_suite(task_config(), [17, 18], None)
        with tempfile.TemporaryDirectory() as directory:
            first = evaluate_suite(ZeroAgent(), FlexibleEncoder(), suite,
                                   output_dir=directory, save_trajectories=True)
            second = evaluate_suite(ZeroAgent(), FlexibleEncoder(), suite,
                                    output_dir=directory, save_trajectories=True)
            self.assertEqual(first, second)
            summary, records = first
            self.assertEqual(summary["timeout_count"], 2)
            self.assertEqual(summary["collision_free_success_rate"], 0.)
            self.assertIsNone(summary["success_path_length_mean"])
            self.assertEqual([r["case_id"] for r in records], [c["case_id"] for c in suite["cases"]])
            self.assertEqual(json.loads((Path(directory) / "evaluation_scenes.json").read_text()), suite)
            for result in records:
                with np.load(Path(directory) / result["trajectory_file"]) as saved:
                    self.assertEqual(saved["actions"].shape, (2, 2))
                    self.assertEqual(saved["rewards"].shape, (2,))
                    self.assertEqual(saved["trajectory"][0, 2], result["scene"]["initial_heading"])

    def test_summary_distinguishes_task_success_and_collision_free_success(self):
        summary = summarize_records([record("a", True, 10, True),
                                     record("b", True, 20), record("c", False, 1)])
        self.assertAlmostEqual(summary["success_rate"], 2 / 3)
        self.assertAlmostEqual(summary["collision_rate"], 1 / 3)
        self.assertAlmostEqual(summary["collision_free_success_rate"], 1 / 3)
        self.assertEqual(summary["collision_steps_mean"], 1.)
        self.assertEqual(summary["timeout_count"], 1)
        self.assertEqual(summary["success_path_length_mean"], 15.)

    def test_common_success_uses_matched_case_ids_and_preserves_empty_null(self):
        a = [record("a", True, 10), record("b", True, 20), record("c", False, 1)]
        b = [record("a", False, 1), record("b", True, 30), record("c", True, 40)]
        result = common_success_metrics({"a": a, "b": b})
        self.assertEqual(result["case_ids"], ["b"])
        self.assertAlmostEqual(result["coverage"], 1 / 3)
        self.assertEqual(result["metrics"]["a"]["path_length_mean"], 20.)
        self.assertEqual(result["metrics"]["b"]["path_length_mean"], 30.)
        empty = common_success_metrics({"a": [record("a", True, 0)],
                                        "b": [record("a", False, 1)]})
        self.assertEqual(empty["coverage"], 0.)
        self.assertIsNone(empty["metrics"]["a"]["path_length_mean"])

    def test_comparison_saves_shared_suite_reports_and_source_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            config = task_config(0)
            config["evaluation"] = {"test_seeds": [2, 3], "suite_root": str(Path(directory) / "suite")}
            metadata = {"experiment": "pi1_finetune", "global_step": 100,
                        "training_budget_steps": 150, "new_training_steps": 100,
                        "source_training_steps": 50, "cumulative_training_steps": 150,
                        "source_checkpoint": {"path": "pretrain.pt", "training_budget_steps": 50},
                        "training_elapsed_seconds": 2.5, "current_stage": 1}
            checkpoint = Path(directory) / "run_a/models/best.pt"
            checkpoint.parent.mkdir(parents=True)
            completed = dict(metadata, global_step=150, new_training_steps=150,
                             cumulative_training_steps=200, current_stage=3,
                             training_elapsed_seconds=4., training_completed=True)
            summary_path = checkpoint.parent.parent / "training_summary.json"
            summary_path.write_text(json.dumps(completed), encoding="utf-8")
            destination = Path(directory) / "comparison"
            with patch("experiments.compare.load_checkpoint", return_value=(ZeroAgent(), FlexibleEncoder(), metadata)):
                with redirect_stdout(io.StringIO()):
                    result = compare_checkpoints([("model_a", checkpoint), ("model_b", "b.pt")], config,
                                                 device="cpu", output_dir=destination)
            self.assertEqual(result["common_success"]["coverage"], 1.)
            self.assertEqual(result["models"]["model_a"]["training"]["source_checkpoint"], metadata["source_checkpoint"])
            provenance = result["models"]["model_a"]["training"]
            self.assertEqual(provenance["cumulative_training_steps"], 200)
            self.assertEqual(provenance["new_training_steps"], 150)
            self.assertEqual(provenance["checkpoint_step"], 100)
            self.assertEqual(provenance["checkpoint_stage"], 1)
            self.assertEqual(provenance["current_stage"], 3)
            self.assertEqual(provenance["training_elapsed_seconds"], 4.)
            self.assertEqual(provenance["cost_basis"], "completed_run")
            self.assertTrue((destination / "comparison.json").is_file())
            self.assertTrue((destination / "comparison.md").is_file())
            self.assertTrue((destination / "model_000/episodes.json").is_file())
            self.assertTrue(list((destination / "model_001").rglob("trajectory.npz")))
            self.assertIsNone(training_provenance({"global_step": 8})["cumulative_training_steps"])
            completed["experiment"] = "a_different_run"
            summary_path.write_text(json.dumps(completed), encoding="utf-8")
            self.assertEqual(training_provenance(metadata, checkpoint)["cost_basis"], "checkpoint_metadata")

    def test_standalone_new_metadata_uses_final_task_instead_of_training_task(self):
        with tempfile.TemporaryDirectory() as directory:
            final_task = task_config(0)
            metadata = {"config": {"evaluation": {}, "logging": {}}, "task": "open",
                        "global_step": 8, "final_task": final_task,
                        "evaluation": {"test_seeds": [3], "suite_root": str(Path(directory) / "suite")}}
            output = Path(directory) / "evaluation"
            with patch("runtime.load_checkpoint", return_value=(ZeroAgent(), FlexibleEncoder(), metadata)):
                with redirect_stdout(io.StringIO()):
                    evaluate_main(["--checkpoint", "unused.pt", "--device", "cpu",
                                   "--output-dir", str(output), "--no-trajectories"])
            result = json.loads((output / "summary.json").read_text())
            self.assertEqual(result["random"]["success_rate"], 1.)
            saved = json.loads((output / "evaluation_scenes.json").read_text())
            self.assertEqual(saved["task"], "closed")


if __name__ == "__main__":
    unittest.main()
