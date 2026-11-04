"""新四组共享真实评分、单航段来源选模及独立评估的回归检查。"""

import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluator import evaluate_suite, summarize_records
from experiments.configuration import resolve_selection_reference
from experiments.compare import compare_checkpoints
from experiments.scenes import load_or_create_suite
from experiments.scoring import actual_cost, resolve_cost_reference
from tests.test_decision_evaluation import FlexibleEncoder, ZeroAgent, task
from tests.test_experiment_training import evaluation_summary
from trainer import validation_score


class SharedSelectionTests(unittest.TestCase):
    def reference(self):
        return {"weights": [.25] * 4, "scales": [100., 50., 50000., 2.]}

    def test_single_leg_selection_uses_safety_before_length(self):
        better = evaluation_summary(1.)
        worse = copy.deepcopy(better)
        worse.update(collision_free_success_rate=.9, success_path_length_mean=1.)
        self.assertGreater(validation_score(better, selection_profile="single_leg"),
                           validation_score(worse, selection_profile="single_leg"))
        # 预训练选模不因额外传入完整任务决策器而偏向该决策器。
        decision = {"strategy": "cost_tour", "calibration": {"scales": [1.] * 4}, "weights": [.25] * 4}
        self.assertEqual(validation_score(better, selection_profile="single_leg"),
                         validation_score(better, decision, 8, selection_profile="single_leg"))

    def test_all_four_selectors_use_identical_actual_cost_reference(self):
        summary = evaluation_summary(1.)
        scores = [validation_score(summary, {"strategy": strategy}, 8,
                  selection_profile="task_cost", cost_reference=self.reference())
                  for strategy in ("nearest", "distance_tour", "cost_greedy", "cost_tour")]
        self.assertTrue(all(score == scores[0] for score in scores))
        more_energy = copy.deepcopy(summary)
        more_energy["success_energy_proxy_mean"] += 10000.
        self.assertGreater(scores[0], validation_score(more_energy, num_waypoints=8,
            selection_profile="task_cost", cost_reference=self.reference()))
        failed = evaluation_summary(0.)
        score = validation_score(failed, num_waypoints=8,
            selection_profile="task_cost", cost_reference=self.reference())
        self.assertEqual(score[-1], -float("inf"))

    def test_selection_reference_requires_real_source_and_embeds_values(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "pi_a.pt"
            source.write_bytes(b"untrained checkpoint fixture")
            sha = hashlib.sha256(source.read_bytes()).hexdigest()
            calibration = directory / "calibration.json"
            calibration.write_text(json.dumps({"version": 1, "scales": [100., 50., 50000., 2.],
                "source_checkpoint": {"path": str(source), "sha256": sha}}))
            settings = resolve_selection_reference({"selection_profile": "task_cost"}, calibration, source)
            reference = settings["cost_reference"]
            self.assertEqual(reference["source_checkpoint"]["sha256"], sha)
            self.assertEqual(reference["calibration_sha256"], hashlib.sha256(calibration.read_bytes()).hexdigest())
            calibration.unlink()
            self.assertEqual(resolve_selection_reference(settings, pretrained=source), settings)
            source.write_bytes(b"different checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                resolve_selection_reference(settings, pretrained=source)
        for ref in ({}, {"weights": [.25] * 4, "scales": [1., 0., 2., 3.]},
                    {"weights": [.5] * 4, "scales": [1.] * 4}):
            with self.assertRaises(ValueError):
                resolve_cost_reference(ref)

    def test_evaluation_saves_actual_cost_for_each_record_without_external_file(self):
        suite = load_or_create_suite(task(), [20000], None)
        with tempfile.TemporaryDirectory() as directory:
            summary, records = evaluate_suite(ZeroAgent(), FlexibleEncoder(), suite,
                cost_reference=self.reference(), output_dir=directory, save_trajectories=True)
            record = records[0]
            self.assertAlmostEqual(record["actual_cost"], actual_cost(record, self.reference()))
            self.assertEqual(summary["success_actual_cost_mean"], record["actual_cost"])
            self.assertEqual(summary, summarize_records(records))
            saved = Path(directory) / Path(record["trajectory_file"]).parent / "record.json"
            self.assertEqual(json.loads(saved.read_text())["actual_cost"], record["actual_cost"])
        legacy, _ = evaluate_suite(ZeroAgent(), FlexibleEncoder(), suite)
        self.assertNotIn("success_actual_cost_mean", legacy)

    def test_independent_comparison_reports_paired_J_only_with_common_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            config = task()
            config["evaluation"]["suite_root"] = str(folder / "scenes")
            checkpoint = folder / "fixture.pt"
            checkpoint.write_bytes(b"not a trained model")
            metadata = {"config": {"evaluation": {"cost_reference": self.reference()}}}
            with patch("experiments.compare.load_checkpoint",
                       return_value=(ZeroAgent(), FlexibleEncoder(), metadata)), redirect_stdout(io.StringIO()):
                comparison = compare_checkpoints([("nearest", checkpoint), ("distance", checkpoint)], config,
                    device="cpu", output_dir=folder / "comparison")
            self.assertEqual(comparison["cost_reference"], self.reference())
            self.assertEqual(comparison["common_success"]["num_cases"], 1)
            for label, model in comparison["models"].items():
                self.assertEqual(model["summary"]["success_actual_cost_mean"],
                    comparison["common_success"]["metrics"][label]["actual_cost_mean"])
            self.assertIn("共享固定尺度", (folder / "comparison/comparison.md").read_text())


if __name__ == "__main__":
    unittest.main()
