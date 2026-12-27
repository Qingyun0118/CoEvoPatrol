"""本机单种子限额测试。使用真实续训态，提前触发一次完整在线更新，不做确认集评估。"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import threading
import time


def mem_available():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:'))) // 1024


def train_window(root, conditioned):
    import torch
    from . import run_exp03_error_replay as p

    cfg, _, _ = p.load_online_coevolution_config()
    manifest = Path('Results/coevo_experiments/colab/inputs/coevo_exp_inputs_v1/input_manifest.json')
    mapper = p._build_input_mapper(Path.cwd(), manifest, smoke=False)
    f0 = mapper.resolve_relpath(p.REL_F0_CKPT, expect_file=True, verify_hash=True)
    val = mapper.resolve_relpath(p.REL_VAL_SUITE, expect_file=True, verify_hash=True)
    shared = p._verify_shared_500k_seed_inputs(
        mapper, 0, expected_group_a_manifest_sha=p.EXPECTED_GROUP_A_MANIFEST_SHA256,
        expected_midpoint_steps=500000, expected_midpoint_updates=237500,
        expected_f0_sha=p.EXPECTED_PURE_F0_SHA256)
    d1 = p._verify_seed_d1_inputs(mapper, 0, expected_group_a_manifest_sha=p.EXPECTED_GROUP_A_MANIFEST_SHA256,
                                  expected_s500_ckpt_sha=shared['latest_ckpt_sha256'])
    trigger = 508000
    config = p.build_ablation_td3_config(
        stage_label='profile', seed=0, cfm_ckpt=f0, val_suite_path=val, output_root=root,
        total_timesteps=510000, device='cuda', num_envs=8,
        env_seed_override=p.POST_BRANCH_ENV_SEED_OFFSET, smoke=False)
    for key in ('decision', 'validation_decision'):
        config[key].update(record_regret=False, enable_online_calibration=False)
    hook = p.ErrorReplayHook(
        seed=0, f0_path=f0, d1_npz_path=d1['d1_npz_path'], splits_json_path=d1['splits_json_path'],
        online_cfg=cfg, device='cuda', expected_f0_sha256=p.EXPECTED_PURE_F0_SHA256,
        trigger_steps_override=[trigger], **({'policy_conditioned': True} if conditioned else {}))
    def snapshot(meta):
        print('snapshot', meta['step'], flush=True)
    run = p.run_trainer(config, 'closed', 0, run_id='profile', device='cuda',
                        resume_from=shared['dir_path'], resume_path_mapper=mapper.to_dict(
                            subset_relpaths=[shared['dir_relpath']+'/'+s for s in (
                                'models/latest.pt','resume_state/trainer_state.pt','resume_state/replay_buffer.npz',
                                'config.json','training_summary.json','shared_500k_done.json')]),
                        diagnostic_snapshot_every=trigger, snapshot_callback=snapshot, coevolution_hook=hook)
    final = json.loads((run/'coevolution_summary.json').read_text())
    if (final['windows_executed'] != 1 or final['last_active_version']['version_id'] != 1
            or final['last_active_version']['applied_worker_count'] != 8
            or not list(run.glob('snapshots/*/snapshot_manifest.json'))):
        raise RuntimeError('更新、发布或快照未实际完成')
    if conditioned:
        p.verify_policy_binding(run / 'online_capability/policy_probes.pt',
                                final['last_active_version']['version_path'], 0, 500000,
                                final['updater']['window_reports'])
    return {'torch_peak_bytes': torch.cuda.max_memory_allocated(), 'version': final['last_active_version']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-conditioned', action='store_true')
    args = parser.parse_args()
    cg = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    limit = (cg/'memory.max').read_text().strip()
    if limit == 'max' or int(limit) > (mem_available()-2048)*2**20 or int((cg/'memory.swap.max').read_text()):
        raise RuntimeError('请使用限额独立 cgroup，禁用该组 swap 并至少预留 2 GiB')
    arm = 'P-PC' if args.policy_conditioned else 'P'
    root = Path('Results/coevo_experiments/colab/ppc_dev').resolve() / (arm+time.strftime('_%Y%m%d_%H%M%S'))
    root.mkdir(parents=True)
    start = time.monotonic()
    stop = threading.Event()
    def sample():
        with (root/'resources.csv').open('x') as f:
            print('seconds,available_MiB,cgroup_bytes,cgroup_peak_bytes,gpu_used_MiB,anon_bytes',file=f)
            while not stop.is_set():
                available = mem_available()
                if available < 2048:
                    print('系统可用内存低于 2 GiB，终止本次独立测试',flush=True)
                    os._exit(78)
                gpu = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'], text=True, timeout=5)
                print(round(time.monotonic()-start,2),available,int((cg/'memory.current').read_text()),
                      int((cg/'memory.peak').read_text()),int(gpu.strip()),int((cg/'memory.stat').read_text().splitlines()[0].split()[1]),sep=',',file=f,flush=True)
                stop.wait(1)
    def abort(args):
        print('内存监控异常',args.exc_value,flush=True)
        os._exit(79)
    threading.excepthook = abort
    th = threading.Thread(target=sample,daemon=True)
    th.start()
    print(root,limit,flush=True)
    try:
        report = train_window(root,args.policy_conditioned)
        report.update(arm=arm,peak_bytes=int((cg/'memory.peak').read_text()),
                      elapsed_s=time.monotonic()-start,events=(cg/'memory.events').read_text())
        (root/'profile.json').write_text(json.dumps(report,indent=2))
        print(report)
    finally:
        stop.set()
        th.join()


if __name__ == '__main__':
    main()
