"""TD3 更新时序、终止掩码、噪声和模型重建的快速验证。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from Baseline.common import ReplayBuffer
from Baseline.TD3.agent import Agent


def small_config(**overrides):
    result = {"hidden_sizes": [16, 16], "batch_size": 4, "buffer_size": 32}
    result.update(overrides)
    return result


def transition(index=0, terminated=False, truncated=False):
    return {"state": np.full(3, index, dtype=np.float32),
            "action": np.array([0.2, -0.1], dtype=np.float32),
            "reward": 1.0, "next_state": np.full(3, index + 1, dtype=np.float32),
            "terminated": terminated, "truncated": truncated}


def copy_parameters(network):
    return [parameter.detach().clone() for parameter in network.parameters()]


class ReplayBufferTests(unittest.TestCase):
    def test_copies_arrays_and_keeps_both_end_flags(self):
        buffer = ReplayBuffer(3, 2, capacity=2, seed=8)
        item = transition(2, truncated=True)
        buffer.add(item)
        item["state"][:] = -100
        sample = buffer.sample(4)
        np.testing.assert_array_equal(sample["state"], np.full((4, 3), 2))
        self.assertFalse(sample["terminated"].any())
        self.assertTrue(sample["truncated"].all())
        self.assertEqual(sample["reward"].shape, (4, 1))
        buffer.add(transition(3))
        buffer.add(transition(4))
        self.assertEqual(len(buffer), 2)
        self.assertEqual(set(buffer.data["state"][:, 0]), {3.0, 4.0})


class TD3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_lazy_buffer_and_insufficient_samples_do_not_update(self):
        agent = Agent(3, 2, small_config(), "cpu", seed=1)
        self.assertIsNone(agent.buffer)
        self.assertEqual(agent.update(), {})
        agent.observe(transition())
        self.assertEqual(len(agent.buffer), 1)
        self.assertEqual(agent.update(), {})
        self.assertEqual(agent.update_count, 0)

    def test_deterministic_act_does_not_consume_exploration_rng(self):
        first = Agent(3, 2, small_config(), "cpu", seed=2)
        second = Agent(3, 2, small_config(), "cpu", seed=2)
        state = np.ones(3, dtype=np.float32)
        for _ in range(4):
            first.act(state, deterministic=True)
        np.testing.assert_array_equal(first.act(state), second.act(state))
        action = first.act(state)
        self.assertEqual(action.shape, (2,))
        self.assertEqual(action.dtype, np.float32)
        self.assertTrue(np.all(np.abs(action) <= 1))

    def test_delayed_actor_and_polyak_target_updates(self):
        agent = Agent(3, 2, small_config(tau=0.2), "cpu", seed=3)
        for index in range(8):
            agent.observe(transition(index))
        actor_before = copy_parameters(agent.actor)
        actor_target_before = copy_parameters(agent.actor_target)
        critic_before = copy_parameters(agent.critic)
        critic_target_before = copy_parameters(agent.critic_target)
        first_losses = agent.update()
        self.assertEqual(set(first_losses), {"critic_loss"})
        self.assertTrue(any(not torch.equal(a, b) for a, b in
                            zip(critic_before, agent.critic.parameters())))
        for before, after in zip(actor_before, agent.actor.parameters()):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        for before, after in zip(critic_target_before, agent.critic_target.parameters()):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        second_losses = agent.update()
        self.assertEqual(set(second_losses), {"critic_loss", "actor_loss"})
        self.assertEqual(agent.update_count, 2)
        self.assertTrue(any(not torch.equal(a, b) for a, b in
                            zip(actor_before, agent.actor.parameters())))
        for loss in second_losses.values():
            self.assertEqual(loss.ndim, 0)
            self.assertFalse(loss.requires_grad)
            self.assertTrue(torch.isfinite(loss))
        for old, source, target in zip(actor_target_before, agent.actor.parameters(), agent.actor_target.parameters()):
            torch.testing.assert_close(target, 0.8 * old + 0.2 * source)
        for old, source, target in zip(critic_target_before, agent.critic.parameters(), agent.critic_target.parameters()):
            torch.testing.assert_close(target, 0.8 * old + 0.2 * source)

    def test_terminated_masks_bootstrap_but_truncated_does_not(self):
        # 当前两个 Q 均为 0；目标 Q1=2、Q2=5，检验取 min 而非均值。
        for terminated, truncated, expected_loss in [(True, False, 2.0), (False, True, 8.0)]:
            with self.subTest(terminated=terminated, truncated=truncated):
                agent = Agent(3, 2, small_config(gamma=0.5), "cpu", seed=4)
                with torch.no_grad():
                    for network in (agent.critic, agent.critic_target):
                        for parameter in network.parameters():
                            parameter.zero_()
                    agent.critic_target.q1[-1].bias.fill_(2.0)
                    agent.critic_target.q2[-1].bias.fill_(5.0)
                for _ in range(4):
                    agent.observe(transition(terminated=terminated, truncated=truncated))
                loss = agent.update()["critic_loss"]
                self.assertAlmostEqual(loss.item(), expected_loss, places=6)

    def test_target_noise_and_actions_are_clipped(self):
        agent = Agent(3, 2, small_config(policy_noise=100.0, noise_clip=0.2), "cpu", seed=7)
        with torch.no_grad():
            for parameter in agent.actor_target.parameters():
                parameter.zero_()
            agent.actor_target.model[-1].bias.fill_(float(np.arctanh(0.95)))
        captured = []
        handle = agent.critic_target.register_forward_pre_hook(
            lambda _module, args: captured.append(args[1].detach().clone()))
        try:
            for _ in range(4):
                agent.observe(transition())
            agent.update()
        finally:
            handle.remove()
        actions = captured[0]
        self.assertGreaterEqual(actions.min().item(), 0.75 - 1e-6)
        self.assertLessEqual(actions.max().item(), 1.0)
        self.assertAlmostEqual(actions.min().item(), 0.75, places=5)
        self.assertAlmostEqual(actions.max().item(), 1.0, places=5)

    def test_checkpoint_roundtrip_and_json_metadata(self):
        first = Agent(3, 2, small_config(), "cpu", seed=10)
        for index in range(8):
            first.observe(transition(index))
        first.update()
        first.update()
        metadata = {"config": {"seeds": [10]}, "encoder": {"state_dim": 3}}
        state = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models" / "latest.pt"
            first.save(path, metadata)
            saved = torch.load(path, weights_only=True, map_location="cpu")
            self.assertEqual(saved["state_dim"], 3)
            self.assertEqual(saved["action_dim"], 2)
            self.assertEqual(saved["metadata"], metadata)
            second = Agent(3, 2, small_config(), "cpu", seed=99)
            self.assertEqual(second.load(path), metadata)
            self.assertEqual(second.update_count, first.update_count)
            self.assertIsNone(second.buffer)
            np.testing.assert_array_equal(first.act(state, deterministic=True),
                                          second.act(state, deterministic=True))
            for first_network, second_network in ((first.actor_target, second.actor_target),
                                                   (first.critic, second.critic),
                                                   (first.critic_target, second.critic_target)):
                for first_parameter, second_parameter in zip(first_network.parameters(), second_network.parameters()):
                    torch.testing.assert_close(first_parameter, second_parameter, rtol=0, atol=0)
            self.assertEqual(len(second.actor_optimizer.state), len(first.actor_optimizer.state))
            with self.assertRaises(TypeError):
                first.save(path, {"invalid": np.zeros(2)})


if __name__ == "__main__":
    unittest.main()
