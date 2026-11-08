"""验证奖励消融比较只评估新CT，旧回合复用且新旧配置可比。"""

import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from Baseline.TD3.agent import Agent
from evaluator import evaluate_suite, summarize_records
from experiments.compare_reward_ecs import compare_reward_ecs, saved_path, validate_comparable
from experiments.scoring import actual_cost
from runtime import build_env, create_encoder, load_checkpoint, resolve_decision_config, write_json


def fixture_metadata():
    env = {"num_waypoints": 1, "num_obstacles": 0, "num_vortices": 0,
           "waypoints": [[30., 30.]], "obstacles": [], "vortices": [],
           "map_size": [200., 200.], "start": [5., 5.], "goal": [5., 5.],
           "closed_loop": True, "target_selection": "nearest_on_reach",
           "max_steps": 2, "max_objects": 5, "perception_noise": False}
    reference = {"weights": [.25] * 4, "scales": [100., 50., 50000., 1.],
                 "calibration_sha256": "c" * 64, "source_checkpoint": {"sha256": "a" * 64}}
    decision = resolve_decision_config({"strategy": "cost_tour", "calibration": {
        "version": 1, "nominal_speed": 2., "nominal_yaw_rate": .3, "nominal_thrust": 1000.,
        "multipliers": [1.] * 4, "scales": reference["scales"], "source_checkpoint": {"sha256": "a" * 64}}})
    config = {"algorithm": {"name": "TD3", "hidden_sizes": [8, 8], "batch_size": 4,
                             "buffer_size": 32, "gamma": .99},
              "env": env, "observation": {"profile": "local_goal"},
              "training": {"total_timesteps": 10, "learning_starts": 2, "torch_num_threads": 1,
                           "train_freq": 1, "gradient_steps": 1, "warmup_action_source": "policy"},
              "training_stages": [{"name": "finetune", "task": "closed", "env": copy.deepcopy(env)}],
              "evaluation": {"selection_profile": "task_cost", "frequency": 2,
                             "validation_seeds": [10000], "test_seeds": [20000], "cost_reference": reference},
              "experiment": {"name": "pi1_heuristic_tour", "transfer_mode": "actor_only"},
              "decision": decision, "output": {"root": "Results/fixture"}}
    environment = build_env(config, "closed")
    encoder = create_encoder(environment, config["observation"])
    environment.close()
    metadata = {"config": config, "task": "closed", "seed": 0, "global_step": 10,
                "experiment": "pi1_heuristic_tour", "encoder": encoder.to_dict(), "decision": decision,
                "training_budget_steps": 10, "new_training_steps": 10, "source_training_steps": 10,
                "cumulative_training_steps": 20,
                "source_checkpoint": {"sha256": "a" * 64, "global_step": 8, "transfer_mode": "actor_only"}}
    return metadata


def make_fixture(folder, *, real_old=False):
    folder = Path(folder)
    old = fixture_metadata()
    agent = Agent(45, 2, old["config"]["algorithm"], "cpu", 0)
    old_path, new_path = folder / "old.pt", folder / "new.pt"
    agent.save(old_path, old)
    new = copy.deepcopy(old)
    profile = {"profile": "legacy_plus_ecs", "energy_coefficient": .00005,
               "smoothness_coefficient": 1.499683}
    new["config"]["training"]["learning_reward"] = profile
    new["learning_reward"] = copy.deepcopy(profile)
    agent.save(new_path, new)
    baseline = {"checkpoint": str(old_path), "checkpoint_sha256": hashlib.sha256(old_path.read_bytes()).hexdigest(),
                "evaluation_sources": {}, "training": {"new_training_steps": 10}}
    manifest = {"models": {"cost_tour": baseline}, "suites": {},
                "cost_reference": old["config"]["evaluation"]["cost_reference"]}
    environment = build_env(old["config"], "closed")
    encoder = create_encoder(environment, old["config"]["observation"])
    try:
        for dataset, seed, case_id in (("random", 20000, "case_000_seed_20000"),
                                       ("structured", 40000, "order_01")):
            environment.reset(seed=seed)
            scene = environment.get_scene()
            scene["initial_heading"] = float(environment.robot.theta)
            case = {"case_id": case_id, "seed": seed, "scene": scene}
            if dataset == "structured":
                case["design"] = {"mechanism": "order"}
            suite = {"version": 1, "task": "closed", "env": old["config"]["env"], "cases": [case]}
            suite_path = folder / (dataset + ".json")
            write_json(suite_path, suite)
            records_dir = folder / "reused" / dataset
            if real_old:
                evaluate_suite(agent, encoder, suite, output_dir=records_dir, save_trajectories=True,
                               decision_config=old["decision"], cost_reference=manifest["cost_reference"])
            else:
                record = {"case_id": case_id, "seed": seed, "scene": scene, "success": True,
                    "collision": False, "collision_steps": 0, "terminated": True, "truncated": False,
                    "termination_reason": "success", "num_visited": 1, "visited": [1], "visit_order": [0],
                    "step_count": 1, "episode_return": 10., "path_length": 20., "elapsed_time": .5,
                    "energy_proxy": 100., "path_smoothness": .1}
                record["actual_cost"] = actual_cost(record, manifest["cost_reference"])
                write_json(records_dir / "episodes.json", [record])
                write_json(records_dir / "summary.json", summarize_records([record]))
            baseline["evaluation_sources"][dataset] = str(records_dir)
            manifest["suites"][dataset] = {"path": str(suite_path),
                "sha256": hashlib.sha256(suite_path.read_bytes()).hexdigest(), "num_cases": 1}
    finally:
        environment.close()
    return manifest, old_path, new_path, old, new


class RewardECSComparisonTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_only_new_model_is_loaded_and_evaluated_old_records_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, old_path, checkpoint, old, _ = make_fixture(directory)
            before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in Path(directory).rglob("*") if path.is_file()}

            def evaluate(agent, encoder, suite, **kwargs):
                folder = Path(manifest["models"]["cost_tour"]["evaluation_sources"]["random" if suite["cases"][0]["seed"] == 20000 else "structured"])
                records = json.loads((folder / "episodes.json").read_text())
                records[0]["path_length"] = 10.
                records[0]["collision"] = True
                records[0]["collision_steps"] = 1
                records[0]["actual_cost"] = actual_cost(records[0], manifest["cost_reference"])
                write_json(Path(kwargs["output_dir"]) / "episodes.json", records)
                return summarize_records(records), records

            with patch("experiments.compare_reward_ecs.load_checkpoint", wraps=load_checkpoint) as load, \
                    patch("experiments.compare_reward_ecs.evaluate_suite", side_effect=evaluate) as evaluate_mock, \
                    redirect_stdout(io.StringIO()):
                result = compare_reward_ecs(checkpoint, baseline_manifest=manifest,
                                            output_dir=Path(directory) / "comparison")
            load.assert_called_once_with(checkpoint.resolve(), "cpu")
            self.assertEqual(evaluate_mock.call_count, 2)
            self.assertEqual(evaluate_mock.call_args.kwargs["decision_config"], old["decision"])
            self.assertTrue(result["checks"]["old_records_reused"])
            self.assertEqual(result["groups"]["random"]["summaries"]["old"]["collision_rate"], 0.)
            self.assertEqual(result["groups"]["random"]["summaries"]["new"]["collision_steps_mean"], 1.)
            self.assertEqual(result["groups"]["random"]["paired"]["relative_change_percent"]["path_length"], -50.)
            self.assertIn("order", result["groups"])
            for path, digest in before.items():
                self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), digest)

    def test_empty_common_success_keeps_null(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, _, checkpoint, _, _ = make_fixture(directory)

            def failed(agent, encoder, suite, **kwargs):
                dataset = "random" if suite["cases"][0]["seed"] == 20000 else "structured"
                records = json.loads((Path(manifest["models"]["cost_tour"]["evaluation_sources"][dataset]) / "episodes.json").read_text())
                records[0].update(success=False, terminated=False, truncated=True, termination_reason="time_limit",
                                  num_visited=0, visited=[0], visit_order=[])
                return summarize_records(records), records

            with patch("experiments.compare_reward_ecs.evaluate_suite", side_effect=failed), redirect_stdout(io.StringIO()):
                result = compare_reward_ecs(checkpoint, baseline_manifest=manifest,
                                            output_dir=Path(directory) / "comparison")
            group = result["groups"]["random"]
            self.assertIsNone(group["summaries"]["new"]["success_actual_cost_mean"])
            self.assertIsNone(group["paired"]["common_success"]["metrics"]["new"]["actual_cost_mean"])
            self.assertIsNone(group["paired"]["relative_change_percent"]["actual_cost"])
            self.assertEqual(group["paired"]["success_transitions"]["old_only_success"], ["case_000_seed_20000"])

    def test_rejects_changed_learning_or_task_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, old, new = make_fixture(directory)
            mutations = [lambda m: m["config"]["algorithm"].update(gamma=1.),
                         lambda m: m["config"]["training"].update(total_timesteps=11),
                         lambda m: m["config"]["env"].update(num_waypoints=2),
                         lambda m: m["config"]["training"].pop("learning_reward"),
                         lambda m: m["source_checkpoint"].update(sha256="b" * 64),
                         lambda m: m["config"]["evaluation"]["cost_reference"]["scales"].__setitem__(0, 200.),
                         lambda m: m["decision"]["calibration"].update(nominal_speed=3.),
                         lambda m: m.update(seed=1)]
            for mutate in mutations:
                changed = copy.deepcopy(new)
                mutate(changed)
                with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                    validate_comparable(old, changed)

    def test_checkpoint_and_suite_sha_checked_before_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, _, checkpoint, _, _ = make_fixture(directory)
            bad = copy.deepcopy(manifest)
            bad["suites"]["random"]["sha256"] = "f" * 64
            with patch("experiments.compare_reward_ecs.evaluate_suite") as evaluate, self.assertRaisesRegex(ValueError, "套件SHA"):
                compare_reward_ecs(checkpoint, baseline_manifest=bad, output_dir=Path(directory) / "bad")
            evaluate.assert_not_called()
            bad = copy.deepcopy(manifest)
            bad["models"]["cost_tour"]["checkpoint_sha256"] = "f" * 64
            with patch("experiments.compare_reward_ecs.load_checkpoint") as load, self.assertRaisesRegex(ValueError, "检查点SHA"):
                compare_reward_ecs(checkpoint, baseline_manifest=bad, output_dir=Path(directory) / "bad")
            load.assert_not_called()

    def test_historical_results_location_maps_to_current_project(self):
        with tempfile.TemporaryDirectory() as directory:
            current = Path(directory) / "Results" / "old" / "episodes.json"
            current.parent.mkdir(parents=True)
            current.write_text("[]")
            with patch("experiments.compare_reward_ecs.project_path", side_effect=lambda p: Path(directory) / p):
                self.assertEqual(saved_path("/obsolete/project/Results/old/episodes.json"), current.resolve())

    def test_cpu_fixture_roundtrip_uses_two_real_new_episodes(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, _, checkpoint, _, _ = make_fixture(directory, real_old=True)
            with patch("experiments.compare_reward_ecs.evaluate_suite", wraps=evaluate_suite) as evaluate, redirect_stdout(io.StringIO()):
                result = compare_reward_ecs(checkpoint, baseline_manifest=manifest,
                                            output_dir=Path(directory) / "comparison")
            self.assertEqual(evaluate.call_count, 2)
            self.assertEqual(sum(v["num_cases"] for v in result["datasets"].values()), 2)
            self.assertTrue(all(result["checks"].values()))
            for dataset in ("random", "structured"):
                self.assertTrue(list((Path(directory) / "comparison" / "evaluations" / dataset / "new").rglob("trajectory.npz")))


if __name__ == "__main__":
    unittest.main()
