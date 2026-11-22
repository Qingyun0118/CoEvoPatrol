"""串行重跑的资源选择不改变实验训练条件。"""
import unittest
from experiments.rerun_repaired import choose_workers, resource_args


class RerunResourceTests(unittest.TestCase):
    def test_only_increases_with_memory_and_cpu_headroom(self):
        self.assertEqual(choose_workers(2.3, 0.1), 1)
        self.assertEqual(choose_workers(6.9, 0.1), 1)
        self.assertEqual(choose_workers(8.0, 0.9), 1)
        self.assertEqual(choose_workers(7.0, 0.3), 2)

    def test_keeps_training_conditions_and_input_unchanged(self):
        args = ['--workers', '1', '--num-envs', '1', '--epochs', '45']
        adjusted = resource_args(args, 2)
        self.assertEqual(adjusted, ['--workers', '2', '--num-envs', '1', '--epochs', '45'])
        self.assertEqual(args[1], '1')
        self.assertEqual(resource_args(['--num-envs', '1'], 2), ['--num-envs', '1'])
