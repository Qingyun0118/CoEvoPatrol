"""阶段 C 二阶能力超图、边偏置图注意力指针网络与大尺度混合规划器的单元测试。"""

from __future__ import annotations

import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Decision.capability.features import COST_METRICS, VEC_DIM, resolve_omega
from Decision.capability.model import CapabilityEnsemble, CapabilityNet
from Decision.heuristic import make_selector
from Decision.pointer.graph import (
    EDGE_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    NODE_FEAT_DIM,
    CapabilityGraph,
    build_capability_graph,
    eval_tour_on_graph,
    pointer_guided_search_on_graph,
    second_order_local_search,
    solve_exact_dp_on_graph,
)
from Decision.pointer.model import CapabilityPointerNet
from Decision.pointer_selector import PointerTourSelector, resolve_pointer_config
from Env.env import USVEnv
from runtime import resolve_decision_config


def _make_dummy_ensemble() -> CapabilityEnsemble:
    torch.manual_seed(0)
    members = [CapabilityNet() for _ in range(2)]
    return CapabilityEnsemble(
        members,
        vec_mean=np.zeros(VEC_DIM, dtype=np.float32),
        vec_std=np.ones(VEC_DIM, dtype=np.float32),
        cost_scales=np.array([100.0, 50.0, 60000.0, 2.0, 200.0], dtype=np.float32),
        metadata={"cost_means": [100.0, 50.0, 60000.0, 2.0, 200.0]},
        device="cpu",
    )


class TestPointerStageC(unittest.TestCase):
    def test_pointer_net_mask_invariance_and_save_load(self):
        torch.manual_seed(42)
        net = CapabilityPointerNet(d_model=64, n_heads=4, n_layers=2).eval()
        nf = torch.randn(1, 5, NODE_FEAT_DIM)
        ef = torch.randn(1, 5, 5, EDGE_FEAT_DIM)
        gf = torch.randn(1, GLOBAL_FEAT_DIM)

        out5 = net(nf, ef, gf)
        self.assertEqual(out5["logits"].shape, (1, 5))
        self.assertEqual(out5["probs"].shape, (1, 5))
        self.assertEqual(out5["q_delta"].shape, (1, 5))
        self.assertAlmostEqual(float(out5["probs"].sum().item()), 1.0, places=5)

        # 填充 3 个无效槽位（随机垃圾值）并用 mask 屏蔽，验证前 5 个有效节点的输出完全不变
        nf_pad = torch.cat([nf, torch.randn(1, 3, NODE_FEAT_DIM) * 50.0], dim=1)
        ef_pad = torch.randn(1, 8, 8, EDGE_FEAT_DIM) * 50.0
        ef_pad[:, :5, :5, :] = ef
        mask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
        out8 = net(nf_pad, ef_pad, gf, mask)

        np.testing.assert_allclose(
            out5["probs"][0].detach().numpy(),
            out8["probs"][0, :5].detach().numpy(),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            out5["q_delta"][0].detach().numpy(),
            out8["q_delta"][0, :5].detach().numpy(),
            atol=1e-5,
        )
        self.assertAlmostEqual(float(out8["probs"][0, 5:].sum().item()), 0.0, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "pointer_policy.pt"
            net.save(ckpt)
            loaded = CapabilityPointerNet.load(ckpt, device="cpu")
            out_loaded = loaded(nf, ef, gf)
            np.testing.assert_allclose(
                out5["logits"].detach().numpy(),
                out_loaded["logits"].detach().numpy(),
                atol=1e-6,
            )

    def test_exact_dp_and_local_search_on_graph(self):
        rng = np.random.default_rng(7)
        m = 5
        sentinel = m
        first_viol = rng.integers(0, 2, size=m, dtype=np.int32)
        first_score = rng.uniform(1.0, 5.0, size=m)
        trans_viol = rng.integers(0, 2, size=(m + 1, m, m + 1), dtype=np.int32)
        trans_score = rng.uniform(1.0, 5.0, size=(m + 1, m, m + 1))

        graph = CapabilityGraph(
            m=m,
            remaining=list(range(m)),
            node_feats=np.zeros((m, NODE_FEAT_DIM), dtype=np.float32),
            edge_feats=np.zeros((m, m, EDGE_FEAT_DIM), dtype=np.float32),
            global_feats=np.zeros((GLOBAL_FEAT_DIM,), dtype=np.float32),
            first_viol=first_viol,
            first_score=first_score,
            first_costs=np.zeros((m, 5), dtype=np.float64),
            first_p_coll=np.zeros((m,), dtype=np.float64),
            first_p_reach=np.ones((m,), dtype=np.float64),
            first_min_clear=np.ones((m,), dtype=np.float64),
            pair_viol=np.zeros((m, m), dtype=np.int32),
            pair_score=np.ones((m, m), dtype=np.float64),
            goal_viol=np.zeros((m,), dtype=np.int32),
            goal_score=np.ones((m,), dtype=np.float64),
            trans_viol=trans_viol,
            trans_score=trans_score,
        )

        best_first, seq, best_val, best_by_first = solve_exact_dp_on_graph(graph)
        self.assertEqual(seq[-1], sentinel)
        self.assertEqual(seq[0], best_first)
        self.assertEqual(set(best_by_first.keys()), set(range(m)))

        # 暴力枚举全部 5! = 120 条排列核对全局最优性及每个首动作的精确最优代价
        brute_best = None
        brute_by_first: dict[int, tuple[int, float]] = {}
        for perm in itertools.permutations(range(m)):
            v, s = eval_tour_on_graph(graph, perm)
            f0 = perm[0]
            if f0 not in brute_by_first or (v, s) < brute_by_first[f0]:
                brute_by_first[f0] = (v, s)
            val = (v, s, perm[0])
            if brute_best is None or val[0] < brute_best[0] or (val[0] == brute_best[0] and val[1] < brute_best[1] - 1e-12):
                brute_best = val
        self.assertEqual(best_val[0], brute_best[0])
        self.assertAlmostEqual(best_val[1], brute_best[1], places=9)
        for j in range(m):
            self.assertEqual(best_by_first[j][0], brute_by_first[j][0])
            self.assertAlmostEqual(best_by_first[j][1], brute_by_first[j][1], places=9)

        # 验证二阶局部搜索单调不劣于初始序列
        init_order = [4, 2, 0, 3, 1]
        v0, s0 = eval_tour_on_graph(graph, init_order)
        ls_seq, lv, ls = second_order_local_search(graph, init_order)
        self.assertTrue((lv < v0) or (lv == v0 and ls <= s0 + 1e-12))
        self.assertEqual(sorted(ls_seq), list(range(m)))

    def test_large_scale_n12_pointer_selector_integration(self):
        ens = _make_dummy_ensemble()
        ptr = CapabilityPointerNet(d_model=32, n_heads=4, n_layers=1).eval()

        with tempfile.TemporaryDirectory() as tmp:
            ens_path = Path(tmp) / "cap.pt"
            ptr_path = Path(tmp) / "ptr.pt"
            ens.save(ens_path)
            ptr.save(ptr_path)

            cfg = resolve_decision_config(
                {
                    "strategy": "pointer_tour",
                    "model_path": str(ens_path),
                    "pointer_model_path": str(ptr_path),
                    "device": "cpu",
                    "exact_dp_threshold": 5,
                    "beam_width": 6,
                    "top_first_k": 3,
                    "branch_k": 3,
                    "suffix_dp_threshold": 4,
                }
            )
            selector = make_selector(cfg)
            self.assertIsInstance(selector, PointerTourSelector)

            env = USVEnv(
                num_waypoints=12,
                num_obstacles=10,
                num_vortices=4,
                closed_loop=True,
                target_selection="nearest_on_reach",
                target_selector=selector,
            )
            try:
                env.reset(seed=61000)
                self.assertEqual(len(selector.trace), 1)
                ev0 = selector.trace[0]
                self.assertIn(ev0["chosen_index"], range(12))
                self.assertEqual(len(ev0["planned_sequence"]), 13)
                self.assertEqual(ev0["planned_sequence"][-1], -1)
                env.step([0.5, 0.5])
                selector.finish(env.decision_context())
                self.assertIn("actual_costs", selector.trace[0])
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
