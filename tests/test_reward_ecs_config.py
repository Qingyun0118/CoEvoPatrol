"""核对CT补充EC/S奖励配置只改变约定的实验因素。"""

import copy
import json
import unittest

from experiments.configuration import load_experiment_config
from runtime import project_path


BASELINE_CONFIG = "experiments/decision_pipeline/finetune_cost_tour.json"
REWARD_CONFIG = "experiments/pi1_heuristic_tour/config_reward_ecs.json"


class RewardECSConfigTests(unittest.TestCase):
    def test_only_reward_seed_and_output_differ_from_original_ct(self):
        baseline = json.loads(project_path(BASELINE_CONFIG).read_text(encoding="utf-8"))
        new = json.loads(project_path(REWARD_CONFIG).read_text(encoding="utf-8"))
        self.assertEqual(new["seeds"], [0])
        self.assertEqual(new["output"], {"root": "Results/reward_ecs"})
        self.assertEqual(new["training"]["learning_reward"], {
            "profile": "legacy_plus_ecs",
            "energy_coefficient": 0.00005,
            "smoothness_coefficient": 1.499683,
        })
        normalized = copy.deepcopy(new)
        normalized["seeds"] = baseline["seeds"]
        normalized["output"] = baseline["output"]
        normalized["training"].pop("learning_reward")
        self.assertEqual(normalized, baseline)
        self.assertNotIn("learning_reward", baseline["training"])

    def test_shared_entry_resolves_one_full_task_stage_and_original_learning_schedule(self):
        config = load_experiment_config(REWARD_CONFIG, expected_name="pi1_heuristic_tour")
        self.assertEqual(config["experiment"], {
            "name": "pi1_heuristic_tour", "transfer_mode": "actor_only"})
        self.assertEqual(config["seeds"], [0])
        self.assertEqual(len(config["training_stages"]), 1)
        stage = config["training_stages"][0]
        self.assertEqual((stage["name"], stage["task"]), ("finetune", "closed"))
        self.assertEqual(stage["env"], config["final_task"]["env"])
        self.assertEqual([stage["env"][key] for key in
                          ("num_waypoints", "num_obstacles", "num_vortices")], [8, 20, 8])
        self.assertEqual(stage["env"]["max_steps"], 2000)
        self.assertEqual(config["observation"], {"profile": "local_goal"})
        self.assertEqual(config["training"]["total_timesteps"], 1_000_000)
        self.assertEqual(config["training"]["learning_starts"], 25_000)
        self.assertEqual(config["training"]["warmup_action_source"], "policy")
        self.assertEqual(config["algorithm"]["gamma"], .99)
        self.assertEqual(config["evaluation"]["frequency"], 20_000)
        self.assertEqual(config["evaluation"]["selection_profile"], "task_cost")
        self.assertEqual(config["decision"]["strategy"], "cost_tour")


if __name__ == "__main__":
    unittest.main()
