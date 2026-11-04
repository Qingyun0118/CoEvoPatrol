"""独立训练配置、显式来源传递及四决策器迁移初始化的回归检查。"""

import copy
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Baseline.TD3.agent import Agent
from experiments.configuration import load_experiment_config
from runtime import build_env, create_encoder, initialize_pretrained
from tests.test_decision_training import calibration


CONFIG_ROOT = Path("experiments/decision_pipeline")
BRANCHES = {
    "nearest": "pi1_finetune",
    "distance_tour": "pi1_distance_tour",
    "cost_greedy": "pi1_heuristic_greedy",
    "cost_tour": "pi1_heuristic_tour",
}


class IndependentDecisionConfigTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def source_config(self):
        return load_experiment_config(CONFIG_ROOT / "pretrain.json", "pi1_direct")

    def branches(self):
        return {strategy: load_experiment_config(CONFIG_ROOT / f"finetune_{strategy}.json", name)
                for strategy, name in BRANCHES.items()}

    def test_single_leg_config_keeps_its_own_task_and_validation(self):
        source = self.source_config()
        self.assertEqual(source["seeds"], [0])
        self.assertEqual(source["training"]["total_timesteps"], 1_000_000)
        self.assertEqual(source["final_task"]["task"], "open")
        self.assertEqual(source["evaluation"]["selection_profile"], "single_leg")
        self.assertEqual(len(source["training_stages"]), 1)
        stage = source["training_stages"][0]
        self.assertEqual(stage["task"], "open")
        self.assertEqual(stage["env"], source["final_task"]["env"])
        self.assertEqual([stage["env"][key] for key in
                          ("num_waypoints", "num_obstacles", "num_vortices")], [0, 20, 8])
        self.assertEqual(stage["env"]["endpoint_sampling"]["probabilities"], [.5, .25, .25])
        self.assertTrue(stage["env"]["random_initial_heading"])

    def test_four_finetune_configs_keep_equal_conditions_and_isolated_test_seeds(self):
        source, branches = self.source_config(), self.branches()
        first = branches["nearest"]
        for strategy, branch in branches.items():
            with self.subTest(strategy=strategy):
                self.assertEqual(branch["seeds"], [0, 1, 2])
                self.assertEqual(branch["training"]["total_timesteps"], 1_000_000)
                self.assertEqual(branch["training"]["learning_starts"], 25_000)
                self.assertEqual(branch["training"]["warmup_action_source"], "policy")
                self.assertEqual(branch["experiment"]["transfer_mode"], "actor_only")
                self.assertEqual(branch["decision"]["strategy"], strategy)
                self.assertEqual(branch["final_task"]["task"], "closed")
                self.assertEqual([branch["env"][key] for key in
                                  ("num_waypoints", "num_obstacles", "num_vortices")], [8, 20, 8])
                self.assertEqual(branch["training_stages"], [{"name": "finetune", "task": "closed",
                                                             "env": branch["env"]}])
                self.assertEqual(branch["evaluation"]["selection_profile"], "task_cost")
                for key in ("algorithm", "training", "observation", "final_task", "evaluation"):
                    self.assertEqual(branch[key], first[key])
                for key in ("algorithm", "observation"):
                    self.assertEqual(branch[key], source[key])
        diagnostic_seeds = set(range(40000, 40030))
        for config in (source, *branches.values()):
            for key in ("validation_seeds", "test_seeds"):
                self.assertFalse(diagnostic_seeds & set(config["evaluation"][key]))
        self.assertNotEqual(source["evaluation"]["suite_root"], first["evaluation"]["suite_root"])

    def test_independent_branches_copy_same_actor_and_keep_fresh_training_state(self):
        source_config = self.source_config()
        source_config["algorithm"].update(hidden_sizes=[8, 8], batch_size=4, buffer_size=32)
        env = build_env({"env": source_config["env"]}, "open")
        try:
            encoder = create_encoder(env, source_config["observation"])
        finally:
            env.close()
        source = Agent(45, 2, source_config["algorithm"], "cpu", 9)
        with torch.no_grad():
            for parameter in source.actor.parameters():
                parameter.fill_(.01)
            for parameter in source.actor_target.parameters():
                parameter.fill_(.7)
            for parameter in source.critic.parameters():
                parameter.fill_(.8)
        source.update_count = 27
        critics, actions = [], []
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "source.pt"
            source.save(checkpoint, {"config": source_config, "experiment": "pi1_direct",
                                    "task": "open", "seed": 9, "encoder": encoder.to_dict(),
                                    "global_step": 10, "training_budget_steps": 1_000_000})
            for strategy, config in self.branches().items():
                with self.subTest(strategy=strategy):
                    env = build_env({"env": config["env"]}, "closed")
                    try:
                        target_encoder = create_encoder(env, config["observation"])
                    finally:
                        env.close()
                    target = Agent(45, 2, source_config["algorithm"], "cpu", 1)
                    fresh_critic = copy.deepcopy(target.critic.state_dict())
                    provenance = initialize_pretrained(target, checkpoint, target_encoder,
                                                       config["experiment"]["transfer_mode"])
                    self.assertEqual(provenance["transferred_components"], ["actor"])
                    for key, value in source.actor.state_dict().items():
                        torch.testing.assert_close(target.actor.state_dict()[key], value)
                        torch.testing.assert_close(target.actor_target.state_dict()[key], value)
                    for key, value in fresh_critic.items():
                        torch.testing.assert_close(target.critic.state_dict()[key], value)
                        torch.testing.assert_close(target.critic_target.state_dict()[key], value)
                        self.assertFalse(torch.equal(value, source.critic.state_dict()[key]))
                    self.assertIsNone(target.buffer)
                    self.assertEqual(target.update_count, 0)
                    self.assertFalse(target.actor_optimizer.state)
                    self.assertFalse(target.critic_optimizer.state)
                    critics.append(fresh_critic)
                    # 探索随机源也在独立运行中按相同种子重建。
                    actions.append(target.act(np.zeros(45, dtype=np.float32)))
        for critic in critics[1:]:
            for key, value in critics[0].items():
                torch.testing.assert_close(critic[key], value)
        for action in actions[1:]:
            np.testing.assert_array_equal(action, actions[0])

    def test_pretraining_entry_only_dispatches_its_single_leg_training(self):
        entry = importlib.import_module("experiments.pi1_direct.train")
        with patch("trainer.train", return_value=Path("fixture_run")) as training, \
                patch("Decision.calibrate.calibrate_checkpoint") as calibrate:
            result = entry.main(["-C", str(CONFIG_ROOT / "pretrain.json"), "--device", "cpu"])
        self.assertEqual(result, [Path("fixture_run")])
        training.assert_called_once()
        config, task, seed = training.call_args.args
        self.assertEqual((task, seed), ("open", 0))
        self.assertEqual(config["experiment"]["name"], "pi1_direct")
        self.assertIsNone(training.call_args.kwargs["pretrained"])
        calibrate.assert_not_called()

    def test_finetune_entries_only_dispatch_selected_experiment_and_explicit_source(self):
        # 仅用数值fixture检查参数传递；这里不加载策略，也不执行训练或标定。
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.pt"
            source.write_bytes(b"checkpoint fixture for dispatch")
            calibration_path = Path(directory) / "calibration.json"
            calibration_path.write_text(json.dumps(calibration(source)), encoding="utf-8")
            calibration_sha = hashlib.sha256(calibration_path.read_bytes()).hexdigest()
            for strategy, name in BRANCHES.items():
                with self.subTest(strategy=strategy):
                    entry = importlib.import_module(f"experiments.{name}.train")
                    with patch("trainer.train", return_value=Path("fixture_run")) as training, \
                            patch("Decision.calibrate.calibrate_checkpoint") as calibrate:
                        entry.main(["-C", str(CONFIG_ROOT / f"finetune_{strategy}.json"),
                                    "--pretrained", str(source), "--calibration", str(calibration_path),
                                    "--device", "cpu"])
                    self.assertEqual(training.call_count, 3)
                    self.assertEqual([call.args[2] for call in training.call_args_list], [0, 1, 2])
                    for call in training.call_args_list:
                        config, task, _ = call.args
                        self.assertEqual((config["experiment"]["name"], task), (name, "closed"))
                        self.assertEqual(config["decision"]["strategy"], strategy)
                        self.assertEqual(call.kwargs["pretrained"], source)
                        reference = config["evaluation"]["cost_reference"]
                        self.assertEqual(reference["calibration_sha256"], calibration_sha)
                        if strategy in ("cost_greedy", "cost_tour"):
                            self.assertEqual(config["decision"]["calibration"]["source_checkpoint"],
                                             reference["source_checkpoint"])
                        else:
                            self.assertNotIn("calibration", config["decision"])
                    calibrate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
