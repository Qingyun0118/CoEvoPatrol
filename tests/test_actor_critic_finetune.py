"""验证双 Critic 迁移对照，仅运行小网络与短训练预算。"""

import copy
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Baseline.TD3.agent import Agent
from experiments.compare import training_provenance
from experiments.configuration import load_experiment_config
from runtime import build_env, create_encoder, initialize_pretrained, load_checkpoint
from tests.test_experiment_training import evaluation_summary, tiny_experiment
from trainer import train


ACTOR_ONLY = "pi1_finetune"
ACTOR_CRITIC = "pi1_finetune_actor_critic"


class TestActorCriticFinetune(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = load_experiment_config("experiments/pi1_direct/config.json")
        self.config["algorithm"].update(hidden_sizes=[8, 8], batch_size=4, buffer_size=32)
        env = build_env(self.config, "closed")
        self.encoder = create_encoder(env, self.config["observation"])
        env.close()

    def make_agent(self, seed=8):
        return Agent(self.encoder.state_dim, 2, self.config["algorithm"], "cpu", seed)

    def make_source(self, path):
        """来源带优化状态，在线网络和两个 target 刻意不同。"""
        source = self.make_agent(seed=7)
        for i in range(4):
            source.observe({"state": np.full(source.state_dim, i / 100, np.float32),
                            "action": np.zeros(2, np.float32), "reward": float(i),
                            "next_state": np.full(source.state_dim, (i + 1) / 100, np.float32),
                            "terminated": False, "truncated": False})
        source.update()
        source.update()
        with torch.no_grad():
            for network, base in ((source.actor, .02), (source.critic.q1, .03),
                                  (source.critic.q2, -.04)):
                for index, parameter in enumerate(network.parameters()):
                    parameter.fill_(base + index / 1000)
            for parameter in source.actor_target.parameters():
                parameter.fill_(-.5)
            for parameter in source.critic_target.parameters():
                parameter.fill_(.5)
        source.save(path, {"config": self.config, "task": "open", "seed": 7,
                           "experiment": "pi1_direct", "encoder": self.encoder.to_dict(),
                           "global_step": 12, "new_training_steps": 12,
                           "training_budget_steps": 1000})
        return source

    def assert_network_equal(self, actual, expected):
        self.assertEqual(set(actual.state_dict()), set(expected.state_dict()))
        for key, value in expected.state_dict().items():
            torch.testing.assert_close(actual.state_dict()[key], value)

    def test_configs_differ_only_in_experiment_name_and_transfer_mode(self):
        actor = load_experiment_config(f"experiments/{ACTOR_ONLY}/config.json")
        full = load_experiment_config(f"experiments/{ACTOR_CRITIC}/config.json")
        self.assertEqual(actor["experiment"], {"name": ACTOR_ONLY, "transfer_mode": "actor_only"})
        self.assertEqual(full["experiment"], {"name": ACTOR_CRITIC, "transfer_mode": "actor_critic"})
        actor.pop("experiment")
        full.pop("experiment")
        self.assertEqual(actor, full)
        self.assertEqual(full["training"]["total_timesteps"], 1_000_000)
        self.assertEqual(full["training"]["learning_starts"], 25_000)
        self.assertEqual(full["training"]["warmup_action_source"], "policy")
        self.assertEqual(full["observation"], {"profile": "local_goal"})
        self.assertEqual(self.encoder.state_dim, 45)

    def test_both_online_critics_transfer_and_targets_sync_without_optimizer_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.make_source(Path(directory) / "source.pt")
            self.assertTrue(source.actor_optimizer.state)
            self.assertTrue(source.critic_optimizer.state)
            target = self.make_agent()
            origin = initialize_pretrained(target, Path(directory) / "source.pt", self.encoder,
                                          transfer_mode="actor_critic")
        self.assert_network_equal(target.actor, source.actor)
        self.assert_network_equal(target.actor_target, source.actor)
        self.assert_network_equal(target.critic.q1, source.critic.q1)
        self.assert_network_equal(target.critic.q2, source.critic.q2)
        self.assert_network_equal(target.critic_target, source.critic)
        self.assertFalse(target.actor_optimizer.state)
        self.assertFalse(target.critic_optimizer.state)
        self.assertIsNone(target.buffer)
        self.assertEqual(target.update_count, 0)
        self.assertEqual(origin["transfer_mode"], "actor_critic")
        self.assertEqual(origin["transferred_components"], ["actor", "critic"])
        self.assertEqual(origin["training_steps"], 12)

    def test_invalid_transfer_mode_and_incompatible_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            self.make_source(path)
            target = self.make_agent()
            before = copy.deepcopy(target.actor.state_dict())
            with self.assertRaises(ValueError):
                initialize_pretrained(target, path, self.encoder, transfer_mode="all_state")
            for key, value in before.items():
                torch.testing.assert_close(target.actor.state_dict()[key], value)
            original = torch.load(path, map_location="cpu", weights_only=True)
            changes = {
                "wrong_experiment": lambda p: p["metadata"].update(experiment=ACTOR_ONLY),
                "wrong_scale": lambda p: p["metadata"]["encoder"]["scales"].update(velocity=10.),
                "wrong_network": lambda p: p["config"].update(hidden_sizes=[16, 16]),
            }
            for label, change in changes.items():
                with self.subTest(case=label):
                    payload = copy.deepcopy(original)
                    change(payload)
                    torch.save(payload, path)
                    with self.assertRaises(ValueError):
                        initialize_pretrained(self.make_agent(), path, self.encoder,
                                              transfer_mode="actor_critic")

    def test_same_source_and_seed_produce_identical_policy_collection_transitions(self):
        collections = {}
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.pt"
            self.make_source(source_path)
            for name in (ACTOR_ONLY, ACTOR_CRITIC):
                agents, actions, trajectories = [], [], []

                def capture_agent(config, state_dim, device, seed):
                    agent = Agent(state_dim, 2, config["algorithm"], device, seed)
                    agents.append(agent)
                    return agent

                def capture_env(config, task, scene=None):
                    self.assertEqual(task, "closed")
                    env = build_env(config, task, scene)
                    real_step = env.step

                    def step(action):
                        result = real_step(action)
                        actions.append(np.asarray(action).copy())
                        trajectories.append(np.asarray(env.trajectory).copy())
                        return result

                    env.step = step
                    return env

                config = tiny_experiment(name, directory, total_steps=6,
                                         episode_steps=3, learning_starts=10)
                # 两组使用相同探索种子且保留真实高斯探索，而非只比较确定性策略。
                config["algorithm"]["exploration_noise"] = .1
                with patch("trainer.create_agent", side_effect=capture_agent), \
                        patch("trainer.build_env", side_effect=capture_env), \
                        patch("trainer.evaluate_suite", return_value=(evaluation_summary(), [])), \
                        redirect_stdout(io.StringIO()):
                    train(config, "closed", 0, run_id="collection", pretrained=source_path)
                self.assertEqual(len(agents), 1)
                self.assertEqual(agents[0].update_count, 0)
                self.assertEqual(len(actions), 6)
                collections[name] = {"actions": np.asarray(actions), "trajectory": trajectories,
                                     "replay": {key: value[:6].copy()
                                                for key, value in agents[0].buffer.data.items()}}
        np.testing.assert_array_equal(collections[ACTOR_ONLY]["actions"], collections[ACTOR_CRITIC]["actions"])
        for left, right in zip(collections[ACTOR_ONLY]["trajectory"], collections[ACTOR_CRITIC]["trajectory"]):
            np.testing.assert_array_equal(left, right)
        for key in collections[ACTOR_ONLY]["replay"]:
            np.testing.assert_array_equal(collections[ACTOR_ONLY]["replay"][key],
                                          collections[ACTOR_CRITIC]["replay"][key])

    def test_short_closed_finetune_updates_and_roundtrips_transfer_provenance(self):
        agents, tasks = [], []

        def capture_agent(config, state_dim, device, seed):
            agent = Agent(state_dim, 2, config["algorithm"], device, seed)
            agents.append(agent)
            return agent

        def capture_env(config, task, scene=None):
            tasks.append(task)
            return build_env(config, task, scene)

        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.pt"
            source = self.make_source(source_path)
            config = tiny_experiment(ACTOR_CRITIC, directory, total_steps=6,
                                     episode_steps=3, learning_starts=2)
            with patch("trainer.create_agent", side_effect=capture_agent), \
                    patch("trainer.build_env", side_effect=capture_env), \
                    patch("trainer.evaluate_suite", return_value=(evaluation_summary(), [])), \
                    redirect_stdout(io.StringIO()):
                run_dir = train(config, "closed", 0, run_id="short_update", pretrained=source_path)
            self.assertEqual(set(tasks), {"closed"})
            self.assertEqual(len(agents), 1)
            self.assertEqual(len(agents[0].buffer), 6)
            self.assertEqual(agents[0].update_count, 3)
            self.assertTrue(agents[0].actor_optimizer.state)
            self.assertTrue(agents[0].critic_optimizer.state)
            self.assertTrue(any(not torch.equal(value, agents[0].critic.state_dict()[key])
                                for key, value in source.critic.state_dict().items()))
            loaded, encoder, metadata = load_checkpoint(run_dir / "models" / "latest.pt", "cpu")
            self.assertEqual(loaded.update_count, 3)
            self.assertEqual(encoder.to_dict(), self.encoder.to_dict())
            self.assert_network_equal(loaded.actor, agents[0].actor)
            self.assert_network_equal(loaded.critic, agents[0].critic)
            self.assert_network_equal(loaded.actor_target, agents[0].actor_target)
            self.assert_network_equal(loaded.critic_target, agents[0].critic_target)
            self.assertEqual(metadata["experiment"], ACTOR_CRITIC)
            self.assertEqual(metadata["training_budget_steps"], 6)
            self.assertEqual(metadata["new_training_steps"], 6)
            self.assertEqual(metadata["source_training_steps"], 12)
            self.assertEqual(metadata["cumulative_training_steps"], 18)
            provenance = training_provenance(metadata, run_dir / "models" / "latest.pt")
            self.assertEqual(provenance["source_checkpoint"]["transfer_mode"], "actor_critic")
            self.assertEqual(provenance["source_checkpoint"]["transferred_components"], ["actor", "critic"])
            self.assertEqual(provenance["source_checkpoint"]["path"], str(source_path.resolve()))


if __name__ == "__main__":
    unittest.main()
