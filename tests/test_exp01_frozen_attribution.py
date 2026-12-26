"""实验 1（exp/01-frozen-attribution）核心回归、受限路径迁移、快照、配对归因与端到端冒烟测试。"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from experiments.coevo_benchmark.colab_launcher import get_run_status, launch_detached
from experiments.coevo_benchmark.eval_ablation_suite import (
    compute_arm_summary,
    compute_paired_comparison,
    evaluate_arm_seed,
    verify_additive_decomposition,
)
from experiments.coevo_benchmark.input_migration import (
    RestrictedPathMapper,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    sync_batch_to_drive_atomic,
)
from experiments.coevo_benchmark.run_ablation_group_a import (
    DEFAULT_PURE_F0_CKPT,
    POST_BRANCH_ENV_SEED_OFFSET,
    _create_smoke_scenes,
    build_ablation_td3_config,
)
from experiments.coevo_benchmark.run_exp01_frozen_attribution import (
    DEFAULT_EXP01_OUT_ROOT,
    REL_F0_CKPT,
    REL_VAL_SUITE,
    _rel_g_nn_ecs_latest,
    _rel_midpoint_f1_dir,
    _rel_shared_500k_dir,
    run_exp01,
)
from experiments.coevo_benchmark.run_phase1_ecs_control import DEFAULT_PRETRAIN_CKPT
from runtime import project_path
from trainer import train as run_trainer


def _locate_local_asset(rel: str) -> Path:
    p = project_path(rel).resolve()
    if p.is_file():
        return p
    # 在 git worktree (.worktrees/expXX) 下回退定位主仓库的只读 Results 资产
    wt_root = project_path(".").resolve()
    if wt_root.parent.name == ".worktrees":
        cand = (wt_root.parent.parent / rel).resolve()
        if cand.is_file():
            return cand
    return p


def _write_manifest_for_dir(root: Path, original_root: str, relpaths: list[str]) -> Path:
    entries = []
    for rel in sorted(relpaths):
        p = root / rel
        entries.append({"relpath": rel, "bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    mf = {
        "schema_version": 1,
        "input_id": "test_inputs_v1",
        "original_repo_root": original_root,
        "file_count": len(entries),
        "total_raw_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
    }
    mp = root / "input_manifest.json"
    atomic_write_json(mp, mf)
    atomic_write_text(mp.with_suffix(".sha256"), f"{sha256_file(mp)}  {mp.name}\n")
    return mp


class TestRestrictedPathMapper(unittest.TestCase):
    def test_valid_mapping_and_negative_protections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mapped_root = tdp / "mapped_inputs"
            rel_s0 = "Results/train/seed_0/latest.pt"
            rel_s1 = "Results/train/seed_1/latest.pt"
            for rel, payload in ((rel_s0, b"seed0-weights"), (rel_s1, b"seed1-weights")):
                p = mapped_root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload)
            orig_root = "/home/orig_user/CoEvoPatrol"
            mp = _write_manifest_for_dir(mapped_root, orig_root, [rel_s0, rel_s1])
            mapper = RestrictedPathMapper.from_manifest(mapped_root, mp)

            # 1) 合法映射通过并核验 SHA256
            got = mapper.map_path(f"{orig_root}/{rel_s0}", expected_relpath=rel_s0)
            self.assertEqual(got, (mapped_root / rel_s0).resolve())
            self.assertEqual(mapper.verify_bundle()["verified_file_count"], 2)

            # 2) 拒绝跨种子替换
            with self.assertRaises(PermissionError):
                mapper.map_path(f"{orig_root}/{rel_s1}", expected_relpath=rel_s0)

            # 3) 拒绝未授权外部目录与路径穿越
            with self.assertRaises(PermissionError):
                mapper.map_path("/etc/passwd")
            with self.assertRaises(ValueError):
                mapper.map_path(f"{orig_root}/Results/../etc/passwd")
            with self.assertRaises(ValueError):
                mapper.map_path("Results/train/seed_0/latest.pt")

            # 4) 拒绝不在白名单内的文件
            extra = mapped_root / "Results/train/extra.pt"
            extra.write_bytes(b"extra")
            with self.assertRaises(PermissionError):
                mapper.map_path(f"{orig_root}/Results/train/extra.pt")

            # 5) 拒绝文件被篡改（字节数或同长度 SHA256 变更）
            (mapped_root / rel_s0).write_bytes(b"seed0-TAMPER!")
            with self.assertRaises(RuntimeError):
                mapper.map_path(f"{orig_root}/{rel_s0}", expected_relpath=rel_s0)
            (mapped_root / rel_s0).write_bytes(b"seed0-weights")

            # 6) 拒绝符号链接（目标文件与中间目录）
            real_ext = tdp / "outside.pt"
            real_ext.write_bytes(b"seed0-weights")
            (mapped_root / rel_s0).unlink()
            (mapped_root / rel_s0).symlink_to(real_ext)
            with self.assertRaises(RuntimeError):
                mapper.map_path(f"{orig_root}/{rel_s0}", expected_relpath=rel_s0)

            # 7) 原子 Drive 批量同步保留验证标记
            src_batch = tdp / "src_batch"
            src_batch.mkdir()
            (src_batch / "a.txt").write_text("hello", encoding="utf-8")
            drive_dst = tdp / "drive" / "batch_0"
            info = sync_batch_to_drive_atomic(src_batch, drive_dst, batch_meta={"tag": "b0"})
            self.assertEqual(info["status"], "verified")
            self.assertTrue((drive_dst / "_SYNC_DONE.json").is_file())
            self.assertTrue((drive_dst / "drive_batch_manifest.sha256").is_file())

    def test_colab_detached_launcher_lock_and_heartbeat(self) -> None:
        import sys
        import time

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            run_dir = tdp / "run_detached"
            drive_live = tdp / "drive_live"
            meta = launch_detached(
                run_dir=run_dir,
                run_id="test_detached_01",
                command=[sys.executable, "-c", "import time; print('started', flush=True); time.sleep(1.5); print('done', flush=True)"],
                cwd=project_path("."),
                drive_status_dir=drive_live,
                sync_interval_s=10,
            )
            self.assertGreater(meta["wrapper_pid"], 0)
            # 运行中再次拉起必须被防重入锁拒绝
            with self.assertRaises(RuntimeError):
                launch_detached(
                    run_dir=run_dir,
                    run_id="test_detached_01",
                    command=[sys.executable, "-c", "print('dup')"],
                    cwd=project_path("."),
                )
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                st = get_run_status(run_dir)
                if st["exit_code"] is not None and not st["alive"]:
                    break
                time.sleep(0.2)
            st = get_run_status(run_dir)
            self.assertEqual(st["exit_code"], 0)
            self.assertFalse(st["alive"])
            self.assertIn("done", st["log_tail"])
            self.assertTrue((drive_live / "heartbeat.json").is_file())
            hb = json.loads((drive_live / "heartbeat.json").read_text(encoding="utf-8"))
            self.assertEqual(hb["status"], "finished")
            self.assertEqual(hb["returncode"], 0)


class TestTrainerMigratedResumeAndSnapshots(unittest.TestCase):
    def test_migrated_resume_matches_local_and_rejects_tamper(self) -> None:
        pretrain_p = _locate_local_asset(DEFAULT_PRETRAIN_CKPT)
        f0_p = _locate_local_asset(DEFAULT_PURE_F0_CKPT)
        if not (pretrain_p.is_file() and f0_p.is_file()):
            self.skipTest("缺少本地 pretrain_base 或 F0 权重")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            smoke_assets = _create_smoke_scenes(tdp / "scenes")
            val_p = Path(smoke_assets["val_suite_path"])

            # 1) 在模拟原根目录 orig_repo 跑一个 16 步 shared 存档
            orig_repo = tdp / "orig_repo"
            shared_root = orig_repo / "train_shared"
            cfg1 = build_ablation_td3_config(
                stage_label="shared_smoke",
                seed=0,
                cfm_ckpt=f0_p,
                val_suite_path=val_p,
                output_root=shared_root,
                total_timesteps=16,
                device="cpu",
                num_envs=2,
                smoke=True,
            )
            orig_shared_dir = Path(
                run_trainer(
                    cfg1,
                    "closed",
                    0,
                    run_id="shared_s0",
                    device="cpu",
                    pretrained=str(pretrain_p),
                    save_resume_state=True,
                )
            ).resolve()

            # 2) 复制到模拟 Colab 只读目录 colab_inputs（trainer_state.pt 仍记录 orig_repo 绝对路径）
            colab_inputs = tdp / "colab_inputs"
            rel_dir = orig_shared_dir.relative_to(orig_repo).as_posix()
            mig_shared_dir = colab_inputs / rel_dir
            shutil.copytree(orig_shared_dir, mig_shared_dir)
            req_rels = [
                f"{rel_dir}/models/latest.pt",
                f"{rel_dir}/resume_state/trainer_state.pt",
                f"{rel_dir}/resume_state/replay_buffer.npz",
            ]
            mp = _write_manifest_for_dir(colab_inputs, str(orig_repo.resolve()), req_rels)
            mapper = RestrictedPathMapper.from_manifest(colab_inputs, mp)

            # 3) 不提供 mapper 时，跨目录迁移必须被原强校验拒绝
            cfg_no_map = build_ablation_td3_config(
                stage_label="no_map",
                seed=0,
                cfm_ckpt=f0_p,
                val_suite_path=val_p,
                output_root=tdp / "out_nomap",
                total_timesteps=32,
                device="cpu",
                num_envs=2,
                env_seed_override=POST_BRANCH_ENV_SEED_OFFSET,
                smoke=True,
            )
            with self.assertRaises(RuntimeError):
                run_trainer(cfg_no_map, "closed", 0, run_id="nomap", device="cpu", resume_from=mig_shared_dir)

            # 4) 原地续训 vs 受限映射续训（含 8 步周期诊断快照），核对末点权重逐元素一致
            # 专门按 gradient_steps=4、eval_freq=16、snap_every=8（step=24 不与验证重合）检验快照开关 100% 等价
            cfg_s4 = build_ablation_td3_config(
                stage_label="shared_smoke_g4",
                seed=0,
                cfm_ckpt=f0_p,
                val_suite_path=val_p,
                output_root=orig_repo / "train_shared_g4",
                total_timesteps=16,
                device="cpu",
                num_envs=2,
                smoke=True,
            )
            cfg_s4["training"]["gradient_steps"] = 4
            cfg_s4["evaluation"]["frequency"] = 16
            orig_g4_dir = Path(
                run_trainer(
                    cfg_s4,
                    "closed",
                    0,
                    run_id="shared_g4_s0",
                    device="cpu",
                    pretrained=str(pretrain_p),
                    save_resume_state=True,
                )
            ).resolve()
            rel_g4 = orig_g4_dir.relative_to(orig_repo).as_posix()
            mig_g4_dir = colab_inputs / rel_g4
            shutil.copytree(orig_g4_dir, mig_g4_dir)
            req_g4_rels = [
                f"{rel_g4}/models/latest.pt",
                f"{rel_g4}/resume_state/trainer_state.pt",
                f"{rel_g4}/resume_state/replay_buffer.npz",
            ]
            mp_g4 = _write_manifest_for_dir(colab_inputs, str(orig_repo.resolve()), req_rels + req_g4_rels)
            mapper_g4 = RestrictedPathMapper.from_manifest(colab_inputs, mp_g4)

            cfg_orig = build_ablation_td3_config(
                stage_label="branch_orig",
                seed=0,
                cfm_ckpt=f0_p,
                val_suite_path=val_p,
                output_root=tdp / "out_orig",
                total_timesteps=32,
                device="cpu",
                num_envs=2,
                env_seed_override=POST_BRANCH_ENV_SEED_OFFSET,
                smoke=True,
            )
            cfg_orig["training"]["gradient_steps"] = 4
            cfg_orig["evaluation"]["frequency"] = 16
            out_orig = Path(
                run_trainer(
                    cfg_orig,
                    "closed",
                    0,
                    run_id="b_orig",
                    device="cpu",
                    resume_from=orig_g4_dir,
                    diagnostic_snapshot_every=None,
                )
            )

            snaps_seen: list[dict] = []
            mapper_spec = mapper_g4.to_dict(subset_relpaths=req_g4_rels)
            mapper_spec["expected_checkpoint_relpath"] = f"{rel_g4}/models/latest.pt"
            cfg_mig = build_ablation_td3_config(
                stage_label="branch_mig",
                seed=0,
                cfm_ckpt=f0_p,
                val_suite_path=val_p,
                output_root=tdp / "out_mig",
                total_timesteps=32,
                device="cpu",
                num_envs=2,
                env_seed_override=POST_BRANCH_ENV_SEED_OFFSET,
                smoke=True,
            )
            cfg_mig["training"]["gradient_steps"] = 4
            cfg_mig["evaluation"]["frequency"] = 16
            out_mig = Path(
                run_trainer(
                    cfg_mig,
                    "closed",
                    0,
                    run_id="b_mig",
                    device="cpu",
                    resume_from=mig_g4_dir,
                    resume_path_mapper=mapper_spec,
                    diagnostic_snapshot_every=8,
                    snapshot_callback=lambda sm: snaps_seen.append(sm),
                )
            )

            self.assertEqual([s["step"] for s in snaps_seen], [24])
            self.assertEqual(snaps_seen[0]["pending_updates"], 4)
            self.assertFalse(snaps_seen[0]["exact_midrun_resume_supported"])
            self.assertEqual(snaps_seen[0]["fallback_restart_anchor"], "shared_500k")

            w_orig = torch.load(out_orig / "models/latest.pt", map_location="cpu", weights_only=True)
            w_mig = torch.load(out_mig / "models/latest.pt", map_location="cpu", weights_only=True)
            self.assertEqual(int(w_orig["update_count"]), int(w_mig["update_count"]))
            for k in w_orig["actor"]:
                self.assertTrue(torch.equal(w_orig["actor"][k], w_mig["actor"][k]), f"actor mismatch on {k}")
            for k in w_orig["critic"]:
                self.assertTrue(torch.equal(w_orig["critic"][k], w_mig["critic"][k]), f"critic mismatch on {k}")
            # 同样校验 24 步非验证点快照不改变确定性动作输出与评估行为
            obs_probe = torch.linspace(-0.3, 0.3, 45).view(1, 45)
            from Baseline.TD3.networks import Actor
            a1, a2 = Actor(45, 2, [256, 256]), Actor(45, 2, [256, 256])
            a1.load_state_dict(w_orig["actor"])
            a2.load_state_dict(w_mig["actor"])
            self.assertTrue(torch.equal(a1(obs_probe), a2(obs_probe)))
            # 将 mapper_spec 切回原 mig_shared_dir 供下方 CUDA 负例测试使用
            mapper_spec = mapper.to_dict(subset_relpaths=req_rels)
            mapper_spec["expected_checkpoint_relpath"] = f"{rel_dir}/models/latest.pt"

            # 5) 真实核验 CUDA 续训缺少或损坏 torch_cuda_rng_state 时必须严格报错，严禁静默重置
            if torch.cuda.is_available():
                # 5a) CPU 存档跨设备载入 CUDA 也会被 _target_noise_rng 严格拒绝
                cfg_cpu2cuda = build_ablation_td3_config(
                    stage_label="branch_cpu2cuda_reject",
                    seed=0,
                    cfm_ckpt=f0_p,
                    val_suite_path=val_p,
                    output_root=tdp / "out_cpu2cuda",
                    total_timesteps=32,
                    device="cuda",
                    num_envs=2,
                    env_seed_override=POST_BRANCH_ENV_SEED_OFFSET,
                    smoke=True,
                )
                with self.assertRaises(RuntimeError):
                    run_trainer(
                        cfg_cpu2cuda,
                        "closed",
                        0,
                        run_id="b_cpu2cuda",
                        device="cuda",
                        resume_from=mig_shared_dir,
                        resume_path_mapper=mapper_spec,
                    )

                # 5b) 真实 CUDA 存档在缺失或损坏 torch_cuda_rng_state 时必须严格报错
                cfg_c1 = build_ablation_td3_config(
                    stage_label="shared_cuda_smoke",
                    seed=0,
                    cfm_ckpt=f0_p,
                    val_suite_path=val_p,
                    output_root=tdp / "cuda_shared",
                    total_timesteps=16,
                    device="cuda",
                    num_envs=2,
                    smoke=True,
                )
                cuda_shared_dir = Path(
                    run_trainer(
                        cfg_c1,
                        "closed",
                        0,
                        run_id="shared_cuda_s0",
                        device="cuda",
                        pretrained=str(pretrain_p),
                        save_resume_state=True,
                    )
                ).resolve()
                for tag, bad_val, pat in (
                    ("missing", None, "torch_cuda_rng_state"),
                    ("corrupt", torch.zeros(4, dtype=torch.uint8), "CUDA RNG 状态恢复失败"),
                ):
                    bad_dir = tdp / f"bad_cuda_{tag}"
                    shutil.copytree(cuda_shared_dir, bad_dir)
                    bad_ts_p = bad_dir / "resume_state/trainer_state.pt"
                    bad_ts = torch.load(bad_ts_p, map_location="cpu", weights_only=True)
                    bad_ts["checkpoint_path"] = str((bad_dir / "models/latest.pt").resolve())
                    bad_ts["torch_cuda_rng_state"] = bad_val
                    torch.save(bad_ts, bad_ts_p)
                    cfg_c2 = build_ablation_td3_config(
                        stage_label=f"branch_cuda_{tag}",
                        seed=0,
                        cfm_ckpt=f0_p,
                        val_suite_path=val_p,
                        output_root=tdp / f"out_cuda_{tag}",
                        total_timesteps=32,
                        device="cuda",
                        num_envs=2,
                        env_seed_override=POST_BRANCH_ENV_SEED_OFFSET,
                        smoke=True,
                    )
                    with self.assertRaisesRegex(RuntimeError, pat):
                        run_trainer(
                            cfg_c2,
                            "closed",
                            0,
                            run_id=f"b_cuda_{tag}",
                            device="cuda",
                            resume_from=bad_dir,
                        )


class TestEvalAblationSuiteAndPairing(unittest.TestCase):
    @staticmethod
    def _fake_ep(cid: str, sd: int, cat: str, *, succ: bool, coll: bool, pl: float, ec: float, chosen: int, tid: str | None = None) -> dict:
        rec = {
            "case_id": cid,
            "seed": sd,
            "category": cat,
            "success": succ,
            "collision": coll,
            "paralyzed": False,
            "termination_reason": "success" if succ else "time_limit",
            "damage": 0.2 if coll else 0.0,
            "path_length": pl,
            "elapsed_time": pl / 3.0,
            "energy_proxy": ec,
            "path_smoothness": 1.0,
            "decision": {
                "summary": {
                    "decision_count": 4,
                    "planning_seconds": 0.04,
                    "infeasible_candidates": 2,
                    "fallback_count": 0,
                },
                "trace": [{"chosen": chosen, "p_coll_ucb": 0.1}],
            },
        }
        if tid is not None:
            rec["track_id"] = tid
        return rec

    def test_paired_metrics_additive_identity_and_empty_common_success(self) -> None:
        # 构造 2 种子、3 组（A/E/F），检验 A-F == (A-E) + (E-F)、翻转计数、首跳改变率、空共同成功集返回 None
        evals_a, evals_e, evals_f = {}, {}, {}
        for s in (0, 1):
            evals_a[s] = {
                "iid_confirm_320": [
                    self._fake_ep("c0", 10, "random_dynamic_8", succ=True, coll=False, pl=100.0, ec=500.0, chosen=1),
                    self._fake_ep("c1", 11, "ood_dynamic_8", succ=False, coll=True, pl=120.0, ec=600.0, chosen=2),
                ],
                "continual_dynamic": [
                    self._fake_ep("t0_v0", 20, "continual_dynamic", succ=True, coll=False, pl=90.0, ec=400.0, chosen=0, tid="track_00"),
                ],
            }
            evals_e[s] = {
                "iid_confirm_320": [
                    self._fake_ep("c0", 10, "random_dynamic_8", succ=True, coll=False, pl=110.0, ec=550.0, chosen=1),
                    self._fake_ep("c1", 11, "ood_dynamic_8", succ=True, coll=False, pl=130.0, ec=650.0, chosen=3),
                ],
                "continual_dynamic": [
                    self._fake_ep("t0_v0", 20, "continual_dynamic", succ=False, coll=True, pl=95.0, ec=420.0, chosen=1, tid="track_00"),
                ],
            }
            evals_f[s] = {
                "iid_confirm_320": [
                    self._fake_ep("c0", 10, "random_dynamic_8", succ=False, coll=True, pl=115.0, ec=560.0, chosen=4),
                    self._fake_ep("c1", 11, "ood_dynamic_8", succ=True, coll=False, pl=125.0, ec=620.0, chosen=3),
                ],
                "continual_dynamic": [
                    self._fake_ep("t0_v0", 20, "continual_dynamic", succ=False, coll=True, pl=95.0, ec=420.0, chosen=2, tid="track_00"),
                ],
            }

        af = compute_paired_comparison(evals_a, evals_f, [0, 1], label_first="A", label_second="F")
        ae = compute_paired_comparison(evals_a, evals_e, [0, 1], label_first="A", label_second="E")
        ef = compute_paired_comparison(evals_e, evals_f, [0, 1], label_first="E", label_second="F")

        decomp = verify_additive_decomposition(af, ae, ef)
        self.assertTrue(decomp["iid_confirm_320"]["passed"])
        self.assertTrue(decomp["continual_dynamic"]["passed"])

        # A vs F 在 iid c0(0->1) 与 c1(1->0) 各翻转 1 次/种子 => 2 种子共 +2 / -2，共同成功为 0 => PL/EC 差值为 None
        iid_af = af["by_scene"]["iid_confirm_320"]
        self.assertEqual(iid_af["fail_to_cf_success_total"], 2)
        self.assertEqual(iid_af["cf_success_to_fail_total"], 2)
        self.assertEqual(iid_af["common_success_n_per_seed"], [0, 0])
        self.assertIsNone(iid_af["common_success_pl_delta"])
        self.assertIsNone(iid_af["common_success_ec_delta"])
        self.assertAlmostEqual(iid_af["first_hop_change_rate"]["mean"], 1.0)

        # 键顺序错乱或缺失必须报错
        bad_f = copy.deepcopy(evals_f)
        bad_f[0]["iid_confirm_320"] = list(reversed(bad_f[0]["iid_confirm_320"]))
        with self.assertRaises(RuntimeError):
            compute_paired_comparison(evals_a, bad_f, [0, 1], label_first="A", label_second="F")


class TestExp01EndToEndSmoke(unittest.TestCase):
    def test_smoke_refuses_formal_dir(self) -> None:
        with self.assertRaises(ValueError):
            run_exp01(output_root=DEFAULT_EXP01_OUT_ROOT, smoke=True, device="cpu", seeds=[0])

    def test_end_to_end_migrated_smoke_and_track_resume(self) -> None:
        pretrain_p = _locate_local_asset(DEFAULT_PRETRAIN_CKPT)
        f0_p = _locate_local_asset(DEFAULT_PURE_F0_CKPT)
        if not (pretrain_p.is_file() and f0_p.is_file()):
            self.skipTest("缺少本地 pretrain_base 或 F0 权重")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            orig_repo = tdp / "orig_repo"
            smoke_assets = _create_smoke_scenes(tdp / "smoke_scenes")
            val_src = Path(smoke_assets["val_suite_path"])

            # 在模拟原目录构建最小 16 步 shared_500k + F0 + F1 + G + 本地 A 评估
            f0_orig = orig_repo / REL_F0_CKPT
            f0_orig.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f0_p, f0_orig)
            val_orig = orig_repo / REL_VAL_SUITE
            val_orig.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(val_src, val_orig)

            shared_rel = _rel_shared_500k_dir(0)
            shared_out_root = orig_repo / "Results/coevo_experiments/ablation_wosafestep/train/shared_500k"
            cfg_s0 = build_ablation_td3_config(
                stage_label="shared_500k_f0",
                seed=0,
                cfm_ckpt=f0_orig,
                val_suite_path=val_orig,
                output_root=shared_out_root,
                total_timesteps=16,
                device="cpu",
                num_envs=2,
                smoke=True,
            )
            shared_dir = Path(
                run_trainer(
                    cfg_s0,
                    "closed",
                    0,
                    run_id="shared_500k_s0",
                    device="cpu",
                    pretrained=str(pretrain_p),
                    save_resume_state=True,
                )
            ).resolve()
            self.assertEqual(shared_dir, (orig_repo / shared_rel).resolve())
            latest_sha = sha256_file(shared_dir / "models/latest.pt")
            f0_sha = sha256_file(f0_orig)
            atomic_write_json(
                shared_dir / "shared_500k_done.json",
                {
                    "manifest_sha256": "smoke-ga-manifest",
                    "seed": 0,
                    "run_dir": str(shared_dir),
                    "latest_ckpt": str((shared_dir / "models/latest.pt").resolve()),
                    "latest_ckpt_sha256": latest_sha,
                    "best_ckpt": str((shared_dir / "models/best.pt").resolve()),
                    "best_ckpt_sha256": sha256_file(shared_dir / "models/best.pt"),
                    "actual_new_env_steps": 16,
                    "actual_critic_updates": 4,
                    "decision_model_path": str(f0_orig.resolve()),
                    "decision_model_sha256": f0_sha,
                    "resume_trainer_state_sha256": sha256_file(shared_dir / "resume_state/trainer_state.pt"),
                    "resume_buffer_sha256": sha256_file(shared_dir / "resume_state/replay_buffer.npz"),
                },
            )

            # 准备模拟 F1（复用 F0 权重文件，仅验证流程）与 midpoint_f1_done.json
            f1_dir = orig_repo / _rel_midpoint_f1_dir(0)
            f1_dir.mkdir(parents=True, exist_ok=True)
            f1_orig = f1_dir / "f1_s0.pt"
            shutil.copy2(f0_orig, f1_orig)
            splits_orig = f1_dir / "f1_s0.splits.json"
            atomic_write_json(splits_orig, {"train": [1], "val_select": [2], "val_calib": [3], "val_eval": [4]})
            atomic_write_json(
                f1_dir / "midpoint_f1_done.json",
                {
                    "manifest_sha256": "smoke-ga-manifest",
                    "seed": 0,
                    "source_500k_ckpt_sha256": latest_sha,
                    "f1_ckpt_path": str(f1_orig.resolve()),
                    "f1_ckpt_sha256": sha256_file(f1_orig),
                    "f1_splits_path": str(splits_orig.resolve()),
                    "f1_splits_sha256": sha256_file(splits_orig),
                },
            )

            # 准备模拟 G（32 步 latest.pt，先跑一条 mini 32 步作为 G 与 A 的控制权重）
            cfg_g = build_ablation_td3_config(
                stage_label="g_smoke",
                seed=0,
                cfm_ckpt=f1_orig,
                val_suite_path=val_orig,
                output_root=tdp / "tmp_g",
                total_timesteps=32,
                device="cpu",
                num_envs=2,
                env_seed_override=POST_BRANCH_ENV_SEED_OFFSET,
                smoke=True,
            )
            g_run_dir = Path(run_trainer(cfg_g, "closed", 0, run_id="g_s0", device="cpu", resume_from=shared_dir))
            g_dst = orig_repo / _rel_g_nn_ecs_latest(0)
            g_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(g_run_dir / "models/latest.pt", g_dst)

            # 迁移到 colab_inputs 只读副本 + input_manifest.json
            colab_inputs = tdp / "colab_inputs"
            rels_to_pack = [
                REL_F0_CKPT,
                REL_VAL_SUITE,
                f"{shared_rel}/models/latest.pt",
                f"{shared_rel}/resume_state/trainer_state.pt",
                f"{shared_rel}/resume_state/replay_buffer.npz",
                f"{shared_rel}/config.json",
                f"{shared_rel}/training_summary.json",
                f"{shared_rel}/shared_500k_done.json",
                f"{_rel_midpoint_f1_dir(0)}/f1_s0.pt",
                f"{_rel_midpoint_f1_dir(0)}/f1_s0.splits.json",
                f"{_rel_midpoint_f1_dir(0)}/midpoint_f1_done.json",
                _rel_g_nn_ecs_latest(0),
            ]
            for rel in rels_to_pack:
                dst = colab_inputs / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(orig_repo / rel, dst)
            mp = _write_manifest_for_dir(colab_inputs, str(orig_repo.resolve()), rels_to_pack)
            atomic_write_json(colab_inputs / "_smoke_scene_bindings.json", smoke_assets["scene_bindings"])

            # 本地 Group A 模拟产物（用于最终配对汇总）
            local_ga = tdp / "local_group_a"
            ga_mf = local_ga / "group_a_manifest.json"
            atomic_write_json(ga_mf, {"benchmark": "smoke_a"})
            ga_mf_sha = sha256_file(ga_mf)
            _, a_meta = evaluate_arm_seed(
                arm_name="A",
                seed=0,
                controller_ckpt=g_run_dir / "models/latest.pt",
                capability_ckpt=colab_inputs / f"{_rel_midpoint_f1_dir(0)}/f1_s0.pt",
                scene_bindings=smoke_assets["scene_bindings"],
                eval_dir=local_ga / "eval/group_a/seed_0",
                manifest_sha=ga_mf_sha,
                device="cpu",
            )
            # 补齐旧 Group A eval_meta 的 f1_ckpt_sha256 字段名兼容性
            a_meta["f1_ckpt_sha256"] = a_meta["capability_ckpt_sha256"]
            atomic_write_json(local_ga / "eval/group_a/seed_0/eval_meta.json", a_meta)

            # 1) 跑 migration_smoke
            out_dir = tdp / "exp01_out"
            drive_dir = tdp / "drive_sync"
            mig_res = run_exp01(
                mode="migration_smoke",
                input_root=colab_inputs,
                input_manifest=mp,
                output_root=out_dir,
                seeds=[0],
                device="cpu",
                midpoint_steps=16,
                total_steps=32,
                smoke=True,
            )
            self.assertEqual(mig_res["results"]["seed_0"]["verified_update_count_before"], 4)
            self.assertEqual(mig_res["results"]["seed_0"]["verified_update_count_after"], 5)

            # 2) 跑完整 train + eval (E/F/G) + Drive 原子同步 + 本地 A 配对
            rep = run_exp01(
                mode="all",
                input_root=colab_inputs,
                input_manifest=mp,
                output_root=out_dir,
                seeds=[0],
                arms=["E", "F", "G"],
                device="cpu",
                midpoint_steps=16,
                total_steps=32,
                snapshot_every=8,
                drive_sync_dir=drive_dir,
                local_group_a_root=local_ga,
                smoke=True,
            )
            em_e = rep["seed_ledgers"]["seed_0"]["eval_metas"]["E"]
            em_f = rep["seed_ledgers"]["seed_0"]["eval_metas"]["F"]
            self.assertEqual(em_e["controller_ckpt_sha256"], em_f["controller_ckpt_sha256"])
            self.assertTrue(rep["additive_decomposition_check"]["iid_confirm_320"]["passed"])
            self.assertTrue(rep["additive_decomposition_check"]["continual_dynamic"]["passed"])
            self.assertTrue((drive_dir / "train/branch_fixed_1m/TD3/pi1_finetune/branch_fixed_s0/closed/seed_0/_SYNC_DONE.json").is_file())
            self.assertTrue((drive_dir / "eval/group_e/seed_0/_SYNC_DONE.json").is_file())

            # 3) 验证连续评估从单条轨迹边界恢复：删掉 track_01 与 eval_meta，resume 仅补跑 track_01
            e_eval_dir = out_dir / "eval/group_e/seed_0"
            t0_file = e_eval_dir / "continual_dynamic/tracks/track_00.json"
            t0_mtime_before = t0_file.stat().st_mtime_ns
            (e_eval_dir / "continual_dynamic/tracks/track_01.json").unlink()
            (e_eval_dir / "continual_dynamic/tracks/track_01.done.json").unlink()
            (e_eval_dir / "eval_meta.json").unlink()
            rep2 = run_exp01(
                mode="eval",
                input_root=colab_inputs,
                input_manifest=mp,
                output_root=out_dir,
                seeds=[0],
                arms=["E"],
                device="cpu",
                midpoint_steps=16,
                total_steps=32,
                resume=True,
                smoke=True,
            )
            self.assertEqual(t0_file.stat().st_mtime_ns, t0_mtime_before)
            self.assertIn("E", rep2["arms_summary"])

            # 4) 验证 G 输入缺失时单列缺失原因，不阻塞 E/F
            g_file = colab_inputs / _rel_g_nn_ecs_latest(0)
            g_backup = tdp / "g_backup.pt"
            shutil.copy2(g_file, g_backup)
            g_file.unlink()
            out_nog = tdp / "exp01_nog"
            shutil.copytree(out_dir / "train", out_nog / "train")
            shutil.copy2(out_dir / "exp01_manifest.json", out_nog / "exp01_manifest.json")
            shutil.copy2(out_dir / "exp01_manifest.sha256", out_nog / "exp01_manifest.sha256")
            shutil.copy2(out_dir / "exp01_config.json", out_nog / "exp01_config.json")
            shutil.copy2(out_dir / "exp01_config.sha256", out_nog / "exp01_config.sha256")
            rep_nog = run_exp01(
                mode="eval",
                input_root=colab_inputs,
                input_manifest=mp,
                output_root=out_nog,
                seeds=[0],
                arms=["E", "F", "G"],
                device="cpu",
                midpoint_steps=16,
                total_steps=32,
                resume=True,
                smoke=True,
            )
            self.assertIn("E", rep_nog["arms_summary"])
            self.assertIn("F", rep_nog["arms_summary"])
            self.assertNotIn("G", rep_nog["arms_summary"])
            self.assertIn("seed_0", rep_nog["g_missing_reasons"])
            shutil.copy2(g_backup, g_file)

            # 5) 跨机器换根只读 aggregate 检验：把 out_dir 与 colab_inputs 全量迁至全新根目录并删除源目录后汇总
            reloc_out = tdp / "local_downloaded_archive"
            reloc_in = tdp / "local_inputs_relocated"
            shutil.copytree(out_dir, reloc_out)
            shutil.copytree(colab_inputs, reloc_in)
            shutil.rmtree(out_dir)
            shutil.rmtree(colab_inputs)
            reloc_mp = reloc_in / "input_manifest.json"
            cfg_sha_before = sha256_file(reloc_out / "exp01_config.json")
            mf_sha_before = sha256_file(reloc_out / "exp01_manifest.json")
            with mock.patch(
                "experiments.coevo_benchmark.eval_ablation_suite.load_checkpoint",
                side_effect=AssertionError("aggregate 严禁触发模型加载或推理"),
            ):
                agg_rep = run_exp01(
                    mode="aggregate",
                    input_root=reloc_in,
                    input_manifest=reloc_mp,
                    output_root=reloc_out,
                    seeds=[0],
                    device="cpu",
                    midpoint_steps=16,
                    total_steps=32,
                    local_group_a_root=local_ga,
                    smoke=True,
                )
            self.assertTrue(agg_rep["additive_decomposition_check"]["iid_confirm_320"]["passed"])
            self.assertEqual(sha256_file(reloc_out / "exp01_config.json"), cfg_sha_before)
            self.assertEqual(sha256_file(reloc_out / "exp01_manifest.json"), mf_sha_before)

            # 6) aggregate 严格只读负例：移走 E eval_meta 必报错且绝不调用推理；缺 A 目录必报错；篡改 branch_fixed_done 必报错
            e_meta_p = reloc_out / "eval/group_e/seed_0/eval_meta.json"
            e_meta_bak = e_meta_p.read_text(encoding="utf-8")
            e_meta_p.unlink()
            with mock.patch(
                "experiments.coevo_benchmark.eval_ablation_suite.load_checkpoint",
                side_effect=AssertionError("aggregate 严禁触发补算"),
            ):
                with self.assertRaises(FileNotFoundError):
                    run_exp01(
                        mode="aggregate",
                        input_root=reloc_in,
                        input_manifest=reloc_mp,
                        output_root=reloc_out,
                        seeds=[0],
                        device="cpu",
                        midpoint_steps=16,
                        total_steps=32,
                        local_group_a_root=local_ga,
                        smoke=True,
                    )
            e_meta_p.write_text(e_meta_bak, encoding="utf-8")

            with self.assertRaises(FileNotFoundError):
                run_exp01(
                    mode="aggregate",
                    input_root=reloc_in,
                    input_manifest=reloc_mp,
                    output_root=reloc_out,
                    seeds=[0],
                    device="cpu",
                    midpoint_steps=16,
                    total_steps=32,
                    local_group_a_root=tdp / "nonexistent_group_a",
                    smoke=True,
                )

            bd_p = reloc_out / "train/branch_fixed_1m/TD3/pi1_finetune/branch_fixed_s0/closed/seed_0/branch_fixed_done.json"
            bd_bak = bd_p.read_text(encoding="utf-8")
            bd_tampered = json.loads(bd_bak)
            bd_tampered["latest_ckpt_sha256"] = "0" * 64
            atomic_write_json(bd_p, bd_tampered)
            with self.assertRaises(RuntimeError):
                run_exp01(
                    mode="aggregate",
                    input_root=reloc_in,
                    input_manifest=reloc_mp,
                    output_root=reloc_out,
                    seeds=[0],
                    device="cpu",
                    midpoint_steps=16,
                    total_steps=32,
                    local_group_a_root=local_ga,
                    smoke=True,
                )
            with self.assertRaises(RuntimeError):
                run_exp01(
                    mode="eval",
                    input_root=reloc_in,
                    input_manifest=reloc_mp,
                    output_root=reloc_out,
                    seeds=[0],
                    arms=["E"],
                    device="cpu",
                    midpoint_steps=16,
                    total_steps=32,
                    resume=True,
                    smoke=True,
                )
            bd_p.write_text(bd_bak, encoding="utf-8")

            # 7) resume 在输入清单哈希变化时必须先拒绝，不改写已有 exp01_config.json / exp01_manifest.json
            alt_mf = json.loads(reloc_mp.read_text(encoding="utf-8"))
            alt_mf["input_id"] = "tampered_input_id"
            alt_mp = tdp / "alt_manifest.json"
            atomic_write_json(alt_mp, alt_mf)
            atomic_write_text(alt_mp.with_suffix(".sha256"), f"{sha256_file(alt_mp)}  {alt_mp.name}\n")
            with self.assertRaises(RuntimeError):
                run_exp01(
                    mode="train",
                    input_root=reloc_in,
                    input_manifest=alt_mp,
                    output_root=reloc_out,
                    seeds=[0],
                    device="cpu",
                    midpoint_steps=16,
                    total_steps=32,
                    resume=True,
                    smoke=True,
                )
            self.assertEqual(sha256_file(reloc_out / "exp01_config.json"), cfg_sha_before)
            self.assertEqual(sha256_file(reloc_out / "exp01_manifest.json"), mf_sha_before)

            # 8) Drive 同步严禁拷贝 snapshots/ 或活动 launcher 文件，并独立保留多 run 报告；且下载目录可直接只读 aggregate
            self.assertFalse((drive_dir / "train/branch_fixed_1m/TD3/pi1_finetune/branch_fixed_s0/closed/seed_0/snapshots").exists())
            self.assertTrue((drive_dir / "snapshots/seed_0/step_000000024/_SYNC_DONE.json").is_file())
            self.assertTrue((drive_dir / "manifests/_SYNC_DONE.json").is_file())
            self.assertTrue((drive_dir / "exp01_manifest.json").is_file())
            self.assertEqual(len(list((drive_dir / "reports").glob("*/_SYNC_DONE.json"))), 1)
            dl_from_drive = tdp / "dl_from_drive"
            shutil.copytree(drive_dir, dl_from_drive)
            with mock.patch(
                "experiments.coevo_benchmark.eval_ablation_suite.load_checkpoint",
                side_effect=AssertionError("从 Drive 下载目录 aggregate 严禁触发推理"),
            ):
                drive_agg = run_exp01(
                    mode="aggregate",
                    input_root=reloc_in,
                    input_manifest=reloc_mp,
                    output_root=dl_from_drive,
                    seeds=[0],
                    device="cpu",
                    midpoint_steps=16,
                    total_steps=32,
                    local_group_a_root=local_ga,
                    smoke=True,
                )
            self.assertTrue(drive_agg["additive_decomposition_check"]["iid_confirm_320"]["passed"])

    def test_sequential_multiseed_resume_drive_isolation_and_export_config(self) -> None:
        # 1) 验证离线正式配置导出稳定且确定
        exp_cfg = run_exp01(mode="export_config", smoke=False)
        self.assertEqual(len(exp_cfg["config_sha256"]), 64)
        self.assertEqual(exp_cfg["config"]["hyperparams"]["expected_full_critic_updates"], 487500)

        pretrain_p = _locate_local_asset(DEFAULT_PRETRAIN_CKPT)
        f0_p = _locate_local_asset(DEFAULT_PURE_F0_CKPT)
        if not (pretrain_p.is_file() and f0_p.is_file()):
            self.skipTest("缺少本地 pretrain_base 或 F0 权重")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            orig_repo = tdp / "orig_repo"
            smoke_assets = _create_smoke_scenes(tdp / "smoke_scenes")
            val_src = Path(smoke_assets["val_suite_path"])
            f0_orig = orig_repo / REL_F0_CKPT
            f0_orig.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f0_p, f0_orig)
            val_orig = orig_repo / REL_VAL_SUITE
            val_orig.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(val_src, val_orig)

            rels_to_pack = [REL_F0_CKPT, REL_VAL_SUITE]
            for s in (0, 1):
                shared_rel = _rel_shared_500k_dir(s)
                cfg_s = build_ablation_td3_config(
                    stage_label="shared_500k_f0",
                    seed=s,
                    cfm_ckpt=f0_orig,
                    val_suite_path=val_orig,
                    output_root=orig_repo / "Results/coevo_experiments/ablation_wosafestep/train/shared_500k",
                    total_timesteps=16,
                    device="cpu",
                    num_envs=2,
                    smoke=True,
                )
                s_dir = Path(
                    run_trainer(
                        cfg_s,
                        "closed",
                        s,
                        run_id=f"shared_500k_s{s}",
                        device="cpu",
                        pretrained=str(pretrain_p),
                        save_resume_state=True,
                    )
                ).resolve()
                l_sha = sha256_file(s_dir / "models/latest.pt")
                atomic_write_json(
                    s_dir / "shared_500k_done.json",
                    {
                        "manifest_sha256": "smoke-ga-manifest",
                        "seed": s,
                        "run_dir": str(s_dir),
                        "latest_ckpt": str((s_dir / "models/latest.pt").resolve()),
                        "latest_ckpt_sha256": l_sha,
                        "best_ckpt": str((s_dir / "models/best.pt").resolve()),
                        "best_ckpt_sha256": sha256_file(s_dir / "models/best.pt"),
                        "actual_new_env_steps": 16,
                        "actual_critic_updates": 4,
                        "decision_model_path": str(f0_orig.resolve()),
                        "decision_model_sha256": sha256_file(f0_orig),
                        "resume_trainer_state_sha256": sha256_file(s_dir / "resume_state/trainer_state.pt"),
                        "resume_buffer_sha256": sha256_file(s_dir / "resume_state/replay_buffer.npz"),
                    },
                )
                f1_dir = orig_repo / _rel_midpoint_f1_dir(s)
                f1_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f0_orig, f1_dir / f"f1_s{s}.pt")
                atomic_write_json(f1_dir / f"f1_s{s}.splits.json", {"train": [1]})
                atomic_write_json(
                    f1_dir / "midpoint_f1_done.json",
                    {
                        "manifest_sha256": "smoke-ga-manifest",
                        "seed": s,
                        "source_500k_ckpt_sha256": l_sha,
                        "f1_ckpt_path": str((f1_dir / f"f1_s{s}.pt").resolve()),
                        "f1_ckpt_sha256": sha256_file(f1_dir / f"f1_s{s}.pt"),
                        "f1_splits_path": str((f1_dir / f"f1_s{s}.splits.json").resolve()),
                        "f1_splits_sha256": sha256_file(f1_dir / f"f1_s{s}.splits.json"),
                    },
                )
                rels_to_pack.extend(
                    [
                        f"{shared_rel}/models/latest.pt",
                        f"{shared_rel}/resume_state/trainer_state.pt",
                        f"{shared_rel}/resume_state/replay_buffer.npz",
                        f"{shared_rel}/config.json",
                        f"{shared_rel}/training_summary.json",
                        f"{shared_rel}/shared_500k_done.json",
                        f"{_rel_midpoint_f1_dir(s)}/f1_s{s}.pt",
                        f"{_rel_midpoint_f1_dir(s)}/f1_s{s}.splits.json",
                        f"{_rel_midpoint_f1_dir(s)}/midpoint_f1_done.json",
                    ]
                )

            colab_in = tdp / "colab_in"
            for rel in rels_to_pack:
                dst = colab_in / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(orig_repo / rel, dst)
            mp = _write_manifest_for_dir(colab_in, str(orig_repo.resolve()), rels_to_pack)
            atomic_write_json(colab_in / "_smoke_scene_bindings.json", smoke_assets["scene_bindings"])

            out_dir = tdp / "colab_run"
            drive_dir = tdp / "drive_run"
            # 模拟活动 launcher 目录位于 out_dir 下，验证 Drive 同步完全隔离它
            (out_dir / "_launcher_s0").mkdir(parents=True, exist_ok=True)
            (out_dir / "_launcher_s0/runner.log").write_text("live streaming log\n", encoding="utf-8")

            run_exp01(
                mode="all",
                input_root=colab_in,
                input_manifest=mp,
                output_root=out_dir,
                run_id="seq_s0",
                seeds=[0],
                arms=["E", "F"],
                device="cpu",
                midpoint_steps=16,
                total_steps=32,
                snapshot_every=8,
                drive_sync_dir=drive_dir,
                smoke=True,
            )
            run_exp01(
                mode="all",
                input_root=colab_in,
                input_manifest=mp,
                output_root=out_dir,
                run_id="seq_s1",
                seeds=[1],
                arms=["E", "F"],
                device="cpu",
                midpoint_steps=16,
                total_steps=32,
                snapshot_every=8,
                drive_sync_dir=drive_dir,
                resume=True,
                smoke=True,
            )
            # 两个种子的独立报告均保留，且 Drive 不含活动 launcher 与重复 snapshots
            self.assertTrue((drive_dir / "reports/seq_s0/_SYNC_DONE.json").is_file())
            self.assertTrue((drive_dir / "reports/seq_s1/_SYNC_DONE.json").is_file())
            drive_all_paths = [p.relative_to(drive_dir).as_posix() for p in drive_dir.rglob("*")]
            self.assertFalse(any("_launcher" in p for p in drive_all_paths))
            for s in (0, 1):
                self.assertFalse(
                    (drive_dir / f"train/branch_fixed_1m/TD3/pi1_finetune/branch_fixed_s{s}/closed/seed_{s}/snapshots").exists()
                )


if __name__ == "__main__":
    unittest.main()
