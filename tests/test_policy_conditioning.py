"""P-PC 绑定、训练、发布和配对测试。"""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from Baseline.common import ReplayBuffer
from Decision.coevo.models import OnlineResidualCapabilityHead
from experiments.coevo_benchmark import run_exp03_error_replay as runner
from experiments.coevo_benchmark.policy_conditioning import PolicyProbes, ConditionedResidualHead
from runtime import load_checkpoint
from test_exp03_error_replay import (
    _build_smoke_input_workspace, _write_synthetic_d1_and_splits, _write_tiny_f0_ckpt,
)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_config(self):
        base = runner.run_exp03(mode="export_config")
        self.assertEqual(base["config_sha256"], "efa2a55809eb1acf177b250e16d254d4de220965f6c797c4b144ace28e38666f")
        pc = runner.run_exp03(mode="export_config", policy_conditioned=True)
        self.assertEqual(base["config"]["hyperparams"], pc["config"]["hyperparams"])
        self.assertNotEqual(base["config_sha256"], pc["config_sha256"])
        self.assertEqual(pc["config"]["deploy_arm"], "P-PC")
        with self.assertRaises(ValueError):
            runner.run_exp03(mode="train", policy_conditioned=True)

    def test_report_rate_unit(self):
        rendered = runner._render_exp03_markdown({
            "run_id": "example", "deploy_arm": "P-PC", "manifest_sha256": "a", "config_sha256": "b",
            "online_coevolution_config_sha256": "c", "seeds": [0], "smoke": True,
            "arms_summary": {"P-PC": {"by_scene": {
                "iid_confirm_320": {"metrics": {"cf_sr": {"mean": 81.25}}}}}},
        })
        self.assertIn("| iid_confirm_320 | 81.25 |", rendered)

    def test_zero_fold_and_swap(self):
        h = torch.randn(100, 128)
        head = ConditionedResidualHead().eval()
        z = torch.rand(16)
        self.assertTrue(all(not x.any() for x in head(h)))
        with torch.no_grad():
            head.active_z.copy_(z)
            for layer in (head.eff_out, head.coll_out):
                layer.weight.normal_(0, .03)
            head.projection.normal_(0, .1)
        old = OnlineResidualCapabilityHead().eval()
        old.load_state_dict(head.folded_state())
        for direct, published, wrong in zip(head(h,z.repeat(100,1)), old(h), head(h,z.flip(0).repeat(100,1))):
            torch.testing.assert_close(direct, published, atol=1e-6, rtol=1e-6)
            self.assertGreater(float((direct-wrong).abs().max().detach()), 1e-5)

    def test_mixed_windows_and_reject(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_tiny_f0_ckpt(root/'base.pt')
            _write_synthetic_d1_and_splits(root/'data.npz',root/'split.json')
            cfg = runner.load_online_coevolution_config()[0]
            probes = PolicyProbes(np.arange(256),np.zeros((256,45)),np.zeros(16),'abc',500000)
            upd = runner.OnlineCapabilityUpdater(
                f0_path=root/'base.pt', d1_npz_path=root/'data.npz', splits_json_path=root/'split.json',
                online_cfg=cfg, seed=0, device='cpu', versions_dir=root/'versions', probes=probes)
            with np.load(root/'data.npz') as arrays:
                rows = [{k: arrays[k][j] for k in arrays.files} for j in range(12)]
            def update(i,z):
                for j,r in enumerate(rows):
                    r.update(episode_id=300+j, meta=dict(seed=0,controller_step=i*50000+500000))
                return upd.update_window(window_idx=i, trigger_step=i*50000+500000, new_records=rows,
                                         policy_z=z, max_updates_override=10)
            z = np.arange(16,dtype=np.float32)/32
            self.assertTrue(update(1,z)['accepted'])
            self.assertTrue(update(2,-z)['accepted'])
            self.assertGreater(upd.published_head.projection.abs().max().item(),0)
            for w,t in zip(upd.recent_windows,[z,-z],strict=True):
                np.testing.assert_array_equal(w['policy_z'], np.tile(t,(12,1)))
            self.assertNotEqual(upd.window_reports[-1]['pre_fit_policy_comparison']['current'],
                                upd.window_reports[-1]['pre_fit_policy_comparison']['previous_published'])
            state = copy.deepcopy(upd.working_head.state_dict())
            opt = copy.deepcopy(upd.optimizer.state_dict())
            old = upd.published_version_sha256
            upd.shared_cfg['anchor_ucb_p95_max_delta']=0
            self.assertFalse(update(3,z)['accepted'])
            torch.testing.assert_close(state,upd.working_head.state_dict())
            torch.testing.assert_close(opt,upd.optimizer.state_dict())
            torch.testing.assert_close(upd.published_head.active_z,torch.from_numpy(-z))
            self.assertEqual(old,upd.published_version_sha256)
            with self.assertRaises(ValueError):
                update(4,np.full(16,np.nan))
            with self.assertRaises(ValueError):
                upd.update_window(window_idx=5,trigger_step=750000,new_records=rows,policy_z=z)

    def test_isolated_pair_and_readonly(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            ws=_build_smoke_input_workspace(root)
            kw=dict(input_root=ws['in_root'],seeds=[0],device='cpu',smoke=True)
            original=root/'control'
            runner.run_exp03(mode='all',output_root=original,**kw)
            pc=root/'ppc'
            result=runner.run_exp03(mode='all',policy_conditioned=True,output_root=pc,drive_sync_dir=root/'drive',**kw)
            self.assertEqual(list(result['arms_summary']),['P-PC'])
            previous={p:p.stat().st_mtime_ns for p in original.rglob('*') if p.is_file()}
            report=runner.run_exp03(mode='aggregate',policy_conditioned=True,output_root=root/'drive',
                                    local_p_root=original,**kw)
            self.assertIn('P-PC_minus_P',report['paired_comparisons'])
            self.assertEqual(previous,{p:p.stat().st_mtime_ns for p in original.rglob('*') if p.is_file()})
            with self.assertRaises(RuntimeError):
                runner.run_exp03(mode='aggregate',policy_conditioned=True,output_root=original,**kw)
            self.assertEqual(len(list(pc.rglob('policy_probes.pt'))),1)
            probe_path = next((root / 'drive' / 'train').rglob('policy_probes.pt'))
            payload = torch.load(probe_path, map_location='cpu', weights_only=True)
            payload['states'][0, 0] += 1
            torch.save(payload, probe_path)
            with self.assertRaisesRegex(RuntimeError, '策略探针来源失配'):
                runner.run_exp03(mode='aggregate', policy_conditioned=True, output_root=root/'drive', **kw)

    def test_real_fingerprint(self):
        root=Path(runner._rel_shared_500k_dir(0))
        archive=Path('Results/coevo_experiments/colab/exp03_5fb63d58/snapshots/seed_0')
        if not (root/'models/latest.pt').exists() or not archive.exists():
            self.skipTest('需本地 P 归档与共享断点')
        agent=load_checkpoint(root/'models/latest.pt','cpu')[0]
        state=torch.load(root/'resume_state/trainer_state.pt',map_location='cpu',weights_only=True)
        # CPU 只读探针不恢复 CUDA 目标噪声产生器。
        agent.buffer=ReplayBuffer(45,2,agent.config['buffer_size'],seed=0)
        agent.buffer.load_arrays(root/'resume_state/replay_buffer.npz',state['agent_state']['buffer_meta'])
        rng=copy.deepcopy(agent.buffer.rng.bit_generator.state)
        probes=PolicyProbes.from_agent(agent,0,500000)
        self.assertEqual(probes.digest,PolicyProbes.from_agent(agent,0,500000).digest)
        self.assertEqual(len(set(probes.indices)),256)
        self.assertEqual(rng,agent.buffer.rng.bit_generator.state)
        self.assertTrue(np.all(probes.delta(agent)==0))
        codes=[np.zeros(16)]
        for step in range(550000,1000000,50000):
            agent=load_checkpoint(archive/f'step_{step:09d}/models/latest.pt','cpu')[0]
            delta=probes.delta(agent)
            np.testing.assert_array_equal(delta,probes.delta(agent))
            codes.append(delta)
        latest=next((archive.parents[1]/'train').glob('**/seed_0/models/latest.pt'))
        codes.append(probes.delta(load_checkpoint(latest,'cpu')[0]))
        distances=[np.linalg.norm(a-b) for i,a in enumerate(codes) for b in codes[:i]]
        print('指纹',probes.digest,'不同快照最小、最大距离',min(distances),max(distances))
        self.assertGreater(min(distances),1e-5)
