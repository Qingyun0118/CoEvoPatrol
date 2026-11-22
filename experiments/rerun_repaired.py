"""修复后正式实验串行重跑；每半小时落盘进度，资源不足时等待，不修改历史产物。"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

def memory_gib():
    rows = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(rows['MemAvailable'].split()[0]) / 1048576

def choose_workers(available_gib, load_per_cpu):
    """仅在内存与 CPU 均有余量时增加采样/评估并发，最多两个 worker。"""
    return 2 if available_gib >= 7.0 and load_per_cpu < 0.6 else 1

def resource_args(args, workers):
    """只调整采样/评估 worker，不改变训练环境数、预算及更新节拍。"""
    args = list(args)
    if '--workers' in args:
        args[args.index('--workers') + 1] = str(workers)
    return args

def build(out):
    source = json.loads((ROOT/'Results/capability_stage_a/pi_a0/dataset/manifest.json').read_text())['source_checkpoint']['path']
    cal = 'Results/decision_calibration/pi_a_20_8.json'
    if not Path(source).is_file() or not (ROOT/cal).is_file():
        raise FileNotFoundError('来源控制器或共同标定文件不存在')
    jobs = []
    def job(name, module, args, gpu=False):
        jobs.append(dict(name=name, module=module, args=list(map(str,args)), gpu=gpu))
    cap0 = out/'A/model/capability_ensemble.pt'
    job('A_collect', 'Decision.capability.collect', ['--pretrained',source,'--output-dir',out/'A/dataset','--workers',1,'--calibration',cal])
    job('A_train', 'Decision.capability.train', ['--dataset-dir',out/'A/dataset','--output-dir',out/'A/model','--device','cuda'], True)
    job('A_eval', 'experiments.capability_stage_a.evaluate', ['--pretrained',source,'--capability-model',cap0,'--output-dir',out/'A/eval','--baseline-root',out/'no_historical_baselines','--workers',1])
    job('B_ae', 'Decision.diffusion.train_ae', ['--dataset-dir',out/'A/dataset','--output-dir',out/'B/ae','--device','cuda'], True)
    diff = out/'B/diffusion/diffusion_capability.pt'
    job('B_diffusion', 'Decision.diffusion.train_diffusion', ['--dataset-dir',out/'A/dataset','--autoencoder',out/'B/ae/autoencoder.pt','--output-dir',out/'B/diffusion','--device','cuda'], True)
    job('B_hybrid', 'Decision.diffusion.train_hybrid', ['--dataset-dir',out/'A/dataset','--diffusion-model',diff,'--output-dir',out/'B/hybrid','--device','cuda'], True)
    job('B_eval', 'experiments.capability_stage_b.evaluate', ['--pretrained',source,'--diffusion-model',diff,'--output-dir',out/'B/eval','--stage-a-root',out/'A/eval/evaluations','--baseline-root',out/'no_historical_baselines','--workers',1])
    job('B_hybrid_eval', 'experiments.capability_stage_b.eval_hybrid', ['--pretrained',source,'--diffusion-model',diff,'--hybrid-head',out/'B/hybrid/hybrid_ensemble.pt','--stage-a-model',cap0,'--output-dir',out/'B/eval_hybrid','--workers',1,'--device','cpu'])
    def cfg(name, original, model, anchor=None):
        c = json.loads((ROOT/original).read_text())
        c['output']['root'] = str(out/name)
        c['decision']['model_path'] = str(model)
        c['training']['torch_num_threads'] = 1
        if anchor: c['coevolution']['anchor_dataset_path'] = str(anchor)
        p = out/'configs'/f'{name}.json'
        write(p,c)
        return p
    r1cfg = cfg('round1','experiments/capability_stage_d/config_round1.json',cap0)
    job('D_round1','experiments.capability_stage_d.train_round1',['-C',r1cfg,'--pretrained',source,'--calibration',cal,'--device','cuda'],True)
    cap1 = out/'D/capability_r1/model/capability_ensemble.pt'
    job('D_refresh1','experiments.capability_stage_d.refresh_capability',['--controller','@round1','--prev-capability',cap0,'--output-dir',out/'D/capability_r1','--workers',1,'--device','cuda'],True)
    r2cfg = cfg('round2','experiments/capability_stage_d/config_round2.json',cap1)
    job('D_round2','experiments.capability_stage_d.train_round2',['-C',r2cfg,'--pretrained','@round1','--calibration',cal,'--device','cuda'],True)
    cap2 = out/'D/capability_r2/model/capability_ensemble.pt'
    job('D_refresh2','experiments.capability_stage_d.refresh_capability',['--controller','@round2','--prev-capability',cap1,'--output-dir',out/'D/capability_r2','--patrol-start-seed',54000,'--single-start-seed',80000,'--workers',1,'--device','cuda'],True)
    job('D_eval','experiments.capability_stage_d.evaluate_stage_d',['--controller','@round2','--capability-model',cap2,'--output-dir',out/'D/eval','--workers',1,'--device','cpu'])
    ptr = out/'C/model/pointer_policy.pt'
    job('C_train','Decision.pointer.train',['--capability-model',cap2,'--calibration',cal,'--output-dir',out/'C','--device','cuda'],True)
    job('C_eval','experiments.capability_stage_c.evaluate_stage_c',['--controller','@round2','--capability-model',cap2,'--pointer-model',ptr,'--output-dir',out/'C/eval','--workers',1,'--device','cpu'])
    for name, template in [('online','config_inloop_coevo.json'),('frozen','config_inloop_frozen_control.json')]:
        p = cfg(name,'experiments/capability_stage_d/'+template,cap1,out/'D/capability_r1/dataset/legs_dataset.npz')
        job(name,'experiments.capability_stage_d.train_inloop_coevo',['-C',p,'--pretrained','@round1','--calibration',cal,'--capability-model',cap1,'--num-envs',1,'--device','cuda'],True)
        job(name+'_eval','experiments.capability_stage_d.evaluate_coevo_generations',['--run-dir','@dir:'+name,'--output-dir',out/name/'evaluation','--workers',1,'--device','cpu'])
    freecap = out/'astar_free/capability_model/capability_ensemble.pt'
    job('free_collect','Decision.capability.collect',['--pretrained','@round2','--output-dir',out/'astar_free/dataset','--workers',1,'--no-astar','--calibration',cal])
    job('free_train','Decision.capability.train',['--dataset-dir',out/'astar_free/dataset','--output-dir',out/'astar_free/capability_model','--device','cuda'],True)
    job('free_pointer','Decision.pointer.train',['--capability-model',freecap,'--calibration',cal,'--output-dir',out/'astar_free/pointer','--device','cuda'],True)
    job('free_eval','experiments.evaluate_astar_free',['--controller','@round2','--capability-model',freecap,'--pointer-model',out/'astar_free/pointer/model/pointer_policy.pt','--output-dir',out/'astar_free/eval','--workers',1,'--device','cpu'])
    job('external_train','Decision.external.train_neural',['--output-dir',out/'external/models','--device','cuda'],True)
    job('external_eval','experiments.compare_external_sota',['--controller','@round2','--capability-model',cap2,'--pointer-model',ptr,'--external-models-dir',out/'external/models','--output-dir',out/'external/eval','--workers',1,'--device','cpu'])
    return jobs

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    jobs = build(out)
    write(out/'plan.json',jobs)
    state = dict(status='starting',pid=os.getpid(),completed=[],total=len(jobs),started=dt.datetime.now().isoformat())
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    next_check = 0.0
    def check():
        nonlocal next_check
        state['checked_at'] = dt.datetime.now().isoformat()
        state['available_memory_gib'] = round(memory_gib(),2)
        state['cpu_load_per_core'] = round(os.getloadavg()[0] / max(os.cpu_count() or 1, 1), 3)
        write(out/'progress.json',state)
        if time.monotonic() >= next_check:
            with (out/'progress_30min.jsonl').open('a') as f: f.write(json.dumps(state,ensure_ascii=False)+'\n')
            next_check = time.monotonic()+1800
    def resolve(arg):
        if not arg.startswith('@'): return arg
        name = arg.removeprefix('@dir:') if arg.startswith('@dir:') else arg[1:]
        matches = list((out/name).glob('TD3/*/*/closed/seed_0/models/best.pt'))
        if len(matches)!=1: raise RuntimeError(f'{name} 来源必须唯一，实际 {len(matches)} 个')
        return str(matches[0].parent.parent if arg.startswith('@dir:') else matches[0])
    try:
        for j in jobs:
            state.update(current=j['name'],status='waiting_resources')
            while True:
                ready = memory_gib() >= 4.0
                if ready and j['gpu']:
                    q = subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
                    ready = q.returncode==0 and int(q.stdout.strip().splitlines()[0])>=3500
                check()
                if ready: break
                time.sleep(30)
            workers = choose_workers(memory_gib(), os.getloadavg()[0] / max(os.cpu_count() or 1, 1))
            selected_args = resource_args(j['args'], workers)
            state['workers'] = workers if '--workers' in selected_args else None
            state['training_envs'] = 1
            args = [sys.executable,'-m',j['module'],*[resolve(a) for a in selected_args]]
            write(out/'commands'/f"{j['name']}.json",args)
            state.update(status='running',log=str(out/'logs'/f"{j['name']}.log"))
            Path(state['log']).parent.mkdir(parents=True,exist_ok=True)
            with open(state['log'],'w') as log:
                p = subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                state['child_pid']=p.pid
                while p.poll() is None:
                    check()
                    time.sleep(15)
                if p.returncode: raise RuntimeError(f"{j['name']} 退出码 {p.returncode}，详见 {state['log']}")
            state['completed'].append(j['name'])
            check()
        state['status']='completed'
    except Exception as e:
        state.update(status='failed',error=str(e))
    finally:
        check()
        reports = {}
        for path in out.rglob('*.json'):
            if path.name in ('summary.json','comparison_report.json','training_report.json','training_summary.json','diffusion_report.json','hybrid_report.json','ae_report.json'):
                reports[str(path.relative_to(out))] = json.loads(path.read_text())
        write(out/'all_results.json',reports)
        text = '# 修复后实验汇总\n\n'+f"状态：{state['status']}；完成 {len(state['completed'])}/{len(jobs)} 阶段。\n\n"
        if state.get('error'): text += state['error']+'\n\n'
        text += '|结果文件|成功率|无碰撞成功率|PL/m|PT/s|EC/N·s|S/rad²|\n|---|---:|---:|---:|---:|---:|---:|\n'
        for name,r in reports.items():
            if 'success_rate' in r:
                keys=['success_rate','collision_free_success_rate','success_path_length_mean','success_elapsed_time_mean','success_energy_proxy_mean','success_path_smoothness_mean']
                text += '|'+name+'|'+'|'.join(str(r.get(k,'')) for k in keys)+'|\n'
        (out/'REPORT.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',required=True,type=Path)
    args=parser.parse_args()
    run(args.output_dir.resolve())
