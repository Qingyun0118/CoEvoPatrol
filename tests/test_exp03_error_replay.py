"""实验 3（exp/03-error-replay）单元测试与端到端冒烟回归。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from Baseline.common import ReplayBuffer
from Decision.coevo.features import CORRIDOR_MAX_OBSTACLES, EGO_FEAT_DIM, OBS_FEAT_DIM
from Decision.coevo.models import JointFlowMatchingCapability
from Env.env import ENV_PHYSICS_VERSION
from experiments.coevo_benchmark import eval_ablation_suite
from experiments.coevo_benchmark.colab_launcher import get_run_status
from experiments.coevo_benchmark.exp03_error_replay import ErrorReplayHook
from experiments.coevo_benchmark.input_migration import atomic_write_json, atomic_write_text, sha256_file
from experiments.coevo_benchmark.online_capability import (
    DEFAULT_ONLINE_COEVO_CONFIG_PATH,
    build_d1_anchor_split,
    load_online_coevolution_config,
)
from experiments.coevo_benchmark.run_ablation_group_a import (
    POST_BRANCH_ENV_SEED_OFFSET,
    _create_smoke_scenes,
    build_ablation_td3_config,
)
from experiments.coevo_benchmark.run_exp03_error_replay import (
    REL_F0_CKPT,
    REL_VAL_SUITE,
    _calc_unseen_miss_subset,
    _rel_midpoint_f1_dir,
    _rel_shared_500k_dir,
    build_exp03_config_dict,
    compute_paired_unseen_miss_deltas,
    compute_unseen_miss_diagnostics,
    run_exp03,
)
from runtime import build_env, create_agent, create_encoder, project_path
from trainer import train as run_trainer


def _write_tiny_f0_ckpt(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(123)
    model = JointFlowMatchingCapability(hidden_dim=32, flow_dim=64, num_blocks=2)
    payload = {
        "model_type": "coevo_cfm",
        "round": 0,
        "arch": {"hidden_dim": 32, "flow_dim": 64, "num_blocks": 2},
        "norm_stats": {
            "cost_mean": [60.0, 25.0, 4000.0, 0.2, 0.0],
            "cost_std": [25.0, 10.0, 2000.0, 0.2, 1.0],
        },
        "state_dict": model.state_dict(),
    }
    torch.save(payload, path)
    return sha256_file(path)


def _write_synthetic_d1_and_splits(d1_path: Path, splits_path: Path, *, seed: int = 0) -> tuple[str, str]:
    rng = np.random.default_rng(7000 + seed)
    d1_path.parent.mkdir(parents=True, exist_ok=True)
    n_eps = 20
    rows_per_ep = 4
    total = n_eps * rows_per_ep
    ep_ids = np.repeat(np.arange(100, 100 + n_eps, dtype=np.int64), rows_per_ep)
    ego = rng.normal(0.0, 0.3, size=(total, EGO_FEAT_DIM)).astype(np.float32)
    obs = rng.normal(0.0, 0.3, size=(total, CORRIDOR_MAX_OBSTACLES, OBS_FEAT_DIM)).astype(np.float32)
    obs_mask = (rng.random((total, CORRIDOR_MAX_OBSTACLES)) > 0.3).astype(np.float32)
    cost_raw = np.stack(
        [
            rng.uniform(20.0, 100.0, size=total),
            rng.uniform(10.0, 40.0, size=total),
            rng.uniform(1000.0, 6000.0, size=total),
            rng.uniform(0.0, 0.5, size=total),
            np.zeros(total),
        ],
        axis=1,
    ).astype(np.float32)
    y_coll = (rng.random(total) < 0.25).astype(np.float32)
    y_fail = (y_coll > 0.5).astype(np.float32)
    dmg_delta = (y_coll * rng.uniform(0.05, 0.3, size=total)).astype(np.float32)

    np.savez(
        d1_path,
        ego=ego,
        obs=obs,
        obs_mask=obs_mask,
        cost_raw=cost_raw,
        y_coll=y_coll,
        y_fail=y_fail,
        dmg_delta=dmg_delta,
        episode_id=ep_ids,
    )
    splits = {
        "train_episode_ids": list(range(100, 114)),
        "val_select_episode_ids": [114, 115],
        "val_calib_episode_ids": [116, 117],
        "val_eval_episode_ids": [118, 119],
    }
    atomic_write_json(splits_path, splits)
    return sha256_file(d1_path), sha256_file(splits_path)


def _build_smoke_input_workspace(base_dir: Path, *, seed: int = 0) -> dict[str, Any]:
    """构建隔离的 smoke 输入包（含 tiny F0、val_dynamic_8、shared_500k 32 步全状态、D1/splits 与 smoke 场景）。"""
    in_root = base_dir / "inputs"
    f0_p = in_root / REL_F0_CKPT
    f0_sha = _write_tiny_f0_ckpt(f0_p)

    smoke_scenes = _create_smoke_scenes(in_root / "_smoke_scenes")
    atomic_write_json(in_root / "_smoke_scene_bindings.json", smoke_scenes["scene_bindings"])

    val_p = in_root / REL_VAL_SUITE
    val_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(smoke_scenes["val_suite_path"], val_p)

    # 生成 32 步 shared_500k 真实全状态断点（先造一份 tiny pretrained.pt 供 pi1_finetune 入口校验）
    s500_rel = _rel_shared_500k_dir(seed)
    s500_root = in_root / "Results" / "coevo_experiments" / "ablation_wosafestep" / "train" / "shared_500k"
    cfg = build_ablation_td3_config(
        stage_label=f"shared_500k_s{seed}",
        seed=seed,
        cfm_ckpt=f0_p,
        val_suite_path=val_p,
        output_root=s500_root,
        total_timesteps=32,
        device="cpu",
        num_envs=2,
        smoke=True,
    )
    cfg["algorithm"]["batch_size"] = 16
    cfg["decision"]["enable_online_calibration"] = False
    cfg["validation_decision"]["enable_online_calibration"] = False
    pre_p = base_dir / f"tiny_pretrained_s{seed}.pt"
    probe_env = build_env(cfg["training_stages"][0], "closed")
    try:
        probe_enc = create_encoder(probe_env, cfg.get("observation"))
        probe_agent = create_agent(cfg, probe_enc.state_dim, "cpu", seed)
        pre_cfg = copy.deepcopy(cfg)
        pre_cfg["experiment"] = {"name": "pi1_direct"}
        probe_agent.save(
            pre_p,
            {
                "config": pre_cfg,
                "experiment": "pi1_direct",
                "task": "open",
                "seed": seed,
                "global_step": 100,
                "device": "cpu",
                "encoder": probe_enc.to_dict(),
                "physics_version": ENV_PHYSICS_VERSION,
            },
        )
    finally:
        probe_env.close()
    run_trainer(
        cfg,
        "closed",
        seed,
        run_id=f"shared_500k_s{seed}",
        pretrained=pre_p,
        device="cpu",
        save_resume_state=True,
    )
    s500_dir = in_root / s500_rel
    latest_sha = sha256_file(s500_dir / "models" / "latest.pt")
    tstate_sha = sha256_file(s500_dir / "resume_state" / "trainer_state.pt")
    buf_sha = sha256_file(s500_dir / "resume_state" / "replay_buffer.npz")
    tsum = json.loads((s500_dir / "training_summary.json").read_text(encoding="utf-8"))
    latest_obj = torch.load(s500_dir / "models" / "latest.pt", map_location="cpu", weights_only=True)
    atomic_write_json(
        s500_dir / "shared_500k_done.json",
        {
            "seed": seed,
            "manifest_sha256": "smoke_ga_manifest",
            "decision_model_sha256": f0_sha,
            "latest_ckpt_sha256": latest_sha,
            "resume_trainer_state_sha256": tstate_sha,
            "resume_buffer_sha256": buf_sha,
            "actual_new_env_steps": 32,
            "actual_critic_updates": int(latest_obj["update_count"]),
            "training_completed": bool(tsum.get("training_completed")),
        },
    )

    mid_dir = in_root / _rel_midpoint_f1_dir(seed)
    d1_p = mid_dir / f"d1_s{seed}_24k.npz"
    sp_p = mid_dir / f"f1_s{seed}.splits.json"
    d1_sha, sp_sha = _write_synthetic_d1_and_splits(d1_p, sp_p, seed=seed)
    atomic_write_json(
        mid_dir / "midpoint_f1_done.json",
        {
            "seed": seed,
            "manifest_sha256": "smoke_ga_manifest",
            "source_500k_ckpt_sha256": latest_sha,
            "d1_dataset_sha256": d1_sha,
            "f1_splits_sha256": sp_sha,
        },
    )
    return {
        "in_root": in_root,
        "f0_path": f0_p,
        "f0_sha": f0_sha,
        "d1_path": d1_p,
        "splits_path": sp_p,
        "s500_dir": s500_dir,
        "scene_bindings": smoke_scenes["scene_bindings"],
    }


class _DummyAgent:
    """用于纯单元测试验证优先索引采样/无重补齐/空池退化与未改奖励/损失契约的桩控制器。"""

    def __init__(self, state_dim: int = 4, action_dim: int = 2, capacity: int = 64, batch_size: int = 20) -> None:
        self.config = {"batch_size": int(batch_size)}
        self.buffer = ReplayBuffer(state_dim, action_dim, capacity=capacity, seed=42)
        self.update_calls = 0
        self.update_from_batch_calls = 0
        self.seen_batches: list[dict[str, np.ndarray]] = []

    def add_tagged_transition(self, tag_val: float, reward: float = 1.0, terminated: bool = False) -> tuple[int, int]:
        st = np.full((self.buffer.state_dim,), float(tag_val), dtype=np.float32)
        act = np.zeros((self.buffer.action_dim,), dtype=np.float32)
        return self.buffer.add(
            {
                "state": st,
                "action": act,
                "reward": float(reward),
                "next_state": st + 0.5,
                "terminated": bool(terminated),
                "truncated": False,
            }
        )

    def update(self) -> dict[str, float]:
        self.update_calls += 1
        return {"critic_loss": 0.1}

    def update_from_batch(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        self.update_from_batch_calls += 1
        self.seen_batches.append({k: v.copy() for k, v in batch.items()})
        return {"critic_loss": 0.1}


class TestExp03ErrorReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.online_cfg, self.online_cfg_sha, _ = load_online_coevolution_config(DEFAULT_ONLINE_COEVO_CONFIG_PATH)

    def _make_unit_hook(self, tmp: Path, **overrides: Any) -> ErrorReplayHook:
        f0_p = tmp / "f0.pt"
        d1_p = tmp / "d1.npz"
        sp_p = tmp / "splits.json"
        if not f0_p.exists():
            _write_tiny_f0_ckpt(f0_p)
        if not d1_p.exists():
            _write_synthetic_d1_and_splits(d1_p, sp_p, seed=0)
        return ErrorReplayHook(
            seed=0,
            f0_path=f0_p,
            d1_npz_path=d1_p,
            splits_json_path=sp_p,
            online_cfg=self.online_cfg,
            device="cpu",
            **overrides,
        )

    def test_export_config_deterministic_and_zero_targeted_budget(self) -> None:
        r1 = run_exp03(mode="export_config")
        r2 = run_exp03(mode="export_config")
        self.assertEqual(r1["config_sha256"], r2["config_sha256"])
        self.assertEqual(r1["online_coevolution_config_sha256"], self.online_cfg_sha)
        cfg = r1["config"]
        self.assertEqual(cfg["experiment_id"], "exp03_error_replay")
        self.assertEqual(cfg["deploy_arm"], "P")
        self.assertFalse(cfg["safestep_enabled"])
        hp = cfg["hyperparams"]
        self.assertEqual(hp["expected_midpoint_critic_updates"], 237500)
        self.assertEqual(hp["expected_total_critic_updates"], 487500)
        self.assertEqual(hp["targeted_budget_cap"], 0)
        self.assertFalse(hp["worker_record_regret"])
        self.assertFalse(hp["eval_record_regret"])
        self.assertEqual(hp["max_index_entries"], 10000)
        self.assertEqual(hp["expiry_main_steps"], 50000)
        self.assertEqual(hp["pre_event_context_steps"], 15)
        self.assertEqual(hp["max_priority_per_512_batch"], 51)
        self.assertAlmostEqual(hp["priority_batch_fraction"], 0.10)

    def test_miss_trigger_event_window_16_and_overestimated_safe_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hook = self._make_unit_hook(Path(td), max_index_entries_override=100, expiry_main_steps_override=50000)
            agent = _DummyAgent(capacity=128, batch_size=20)
            hook._buffer_ref = agent.buffer

            # 1) 25 步航段，首次碰撞在 seq=20，第二次碰撞在 seq=23 -> 仅保留 seq=5..20（共 16 步），绝不含 0..4 和 21..24
            pred_miss = {
                "target_index": 3,
                "p_coll_mean": 0.08,
                "p_coll_ucb": 0.21,
                "dmg_ucb": 0.10,
                "cur_damage": 0.0,
                "feasible": True,
                "predictor_version": 1,
            }
            for seq in range(25):
                slot, gen = agent.add_tagged_transition(tag_val=float(seq))
                is_last = seq == 24
                step_coll = seq in (20, 23)
                step_dmg = 0.15 if seq == 20 else (0.10 if seq == 23 else 0.0)
                leg_ev = (
                    {
                        "worker_id": 0,
                        "episode_idx": 1,
                        "target_index": 3,
                        "arrived_target": False,
                        "had_collision": True,
                        "damage_delta": 0.25,
                        "leg_steps": 25,
                        "started_with_pred": pred_miss,
                        "termination_reason": "time_limit",
                        "episode_done": True,
                    }
                    if is_last
                    else None
                )
                hook.on_transition(
                    global_step=100 + seq,
                    worker_id=0,
                    slot=slot,
                    generation=gen,
                    prev_state=np.zeros(4, dtype=np.float32),
                    action=np.zeros(2, dtype=np.float32),
                    reward=-1.0,
                    next_state=np.zeros(4, dtype=np.float32),
                    terminated=False,
                    truncated=is_last,
                    step_meta={
                        "worker_id": 0,
                        "episode_idx": 1,
                        "prev_target_index": 3,
                        "step_collision": step_coll,
                        "step_damage": step_dmg,
                        "leg_completed_event": leg_ev,
                    },
                    is_exploration_action=True,
                )

            self.assertEqual(hook.valid_pool_size, 16)
            seqs_in_pool = [e["seq_in_leg"] for e in hook._entries]
            self.assertEqual(seqs_in_pool, list(range(5, 21)))
            # 确认误差使用 p_coll_mean (1 - 0.08 = 0.92)，而非 p_coll_ucb (1 - 0.21 = 0.79)
            self.assertAlmostEqual(hook._entries[0]["pos_residual"], 0.92, places=6)
            self.assertGreater(hook._entries[0]["weight"], 0.92)  # damage_delta 打破并列项 > 0
            self.assertTrue(hook._entries[-1]["is_event_step"])
            self.assertFalse(hook._entries[0]["is_event_step"])

            # 2) 高估风险但无事故（feasible=False, had_collision=False, damage_delta=0）绝不入队
            pred_overest = {
                "target_index": 4,
                "p_coll_mean": 0.30,
                "p_coll_ucb": 0.55,
                "dmg_ucb": 0.15,
                "cur_damage": 0.0,
                "feasible": False,
                "predictor_version": 1,
            }
            for seq in range(4):
                slot, gen = agent.add_tagged_transition(tag_val=100.0 + seq)
                hook.on_transition(
                    global_step=200 + seq,
                    worker_id=0,
                    slot=slot,
                    generation=gen,
                    prev_state=np.zeros(4, dtype=np.float32),
                    action=np.zeros(2, dtype=np.float32),
                    reward=1.0,
                    next_state=np.zeros(4, dtype=np.float32),
                    terminated=False,
                    truncated=False,
                    step_meta={
                        "worker_id": 0,
                        "episode_idx": 2,
                        "prev_target_index": 4,
                        "step_collision": False,
                        "step_damage": 0.0,
                        "leg_completed_event": (
                            {
                                "worker_id": 0,
                                "episode_idx": 2,
                                "target_index": 4,
                                "arrived_target": True,
                                "had_collision": False,
                                "damage_delta": 0.0,
                                "leg_steps": 4,
                                "started_with_pred": pred_overest,
                                "termination_reason": None,
                                "episode_done": False,
                            }
                            if seq == 3
                            else None
                        ),
                    },
                    is_exploration_action=True,
                )
            self.assertEqual(hook.valid_pool_size, 16)
            self.assertEqual(hook._train_leg_confusion_total["overestimated_risky_safe"], 1)

            # 3) 发令已判不可行且确实碰撞（feasible=False, had_collision=True）也不入队
            slot, gen = agent.add_tagged_transition(tag_val=200.0)
            hook.on_transition(
                global_step=250,
                worker_id=0,
                slot=slot,
                generation=gen,
                prev_state=np.zeros(4, dtype=np.float32),
                action=np.zeros(2, dtype=np.float32),
                reward=-50.0,
                next_state=np.zeros(4, dtype=np.float32),
                terminated=False,
                truncated=False,
                step_meta={
                    "worker_id": 0,
                    "episode_idx": 2,
                    "prev_target_index": 5,
                    "step_collision": True,
                    "step_damage": 0.2,
                    "leg_completed_event": {
                        "worker_id": 0,
                        "episode_idx": 2,
                        "target_index": 5,
                        "arrived_target": False,
                        "had_collision": True,
                        "damage_delta": 0.2,
                        "leg_steps": 1,
                        "started_with_pred": {**pred_overest, "target_index": 5},
                        "termination_reason": None,
                        "episode_done": False,
                    },
                },
                is_exploration_action=True,
            )
            self.assertEqual(hook.valid_pool_size, 16)
            self.assertEqual(hook._train_leg_confusion_total["predicted_risky_accident"], 1)

            # 4) 目标不匹配（如返航 -1 携带旧航点预测）绝不入队
            slot, gen = agent.add_tagged_transition(tag_val=300.0)
            hook.on_transition(
                global_step=260,
                worker_id=0,
                slot=slot,
                generation=gen,
                prev_state=np.zeros(4, dtype=np.float32),
                action=np.zeros(2, dtype=np.float32),
                reward=-50.0,
                next_state=np.zeros(4, dtype=np.float32),
                terminated=True,
                truncated=False,
                step_meta={
                    "worker_id": 0,
                    "episode_idx": 2,
                    "prev_target_index": -1,
                    "step_collision": True,
                    "step_damage": 0.2,
                    "leg_completed_event": {
                        "worker_id": 0,
                        "episode_idx": 2,
                        "target_index": -1,
                        "arrived_target": False,
                        "had_collision": True,
                        "damage_delta": 0.2,
                        "leg_steps": 1,
                        "started_with_pred": pred_miss,
                        "termination_reason": "paralyzed",
                        "episode_done": True,
                    },
                },
                is_exploration_action=True,
            )
            self.assertEqual(hook.valid_pool_size, 16)
            self.assertEqual(hook._legs_unmatched_pred_total, 1)

    def test_cross_leg_cross_reset_and_duplicate_promote_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hook = self._make_unit_hook(Path(td), max_index_entries_override=100, expiry_main_steps_override=50000)
            agent = _DummyAgent(capacity=128, batch_size=20)
            hook._buffer_ref = agent.buffer

            pred_t2 = {"target_index": 2, "p_coll_mean": 0.05, "p_coll_ucb": 0.15, "dmg_ucb": 0.05, "feasible": True}
            pred_t3 = {"target_index": 3, "p_coll_mean": 0.05, "p_coll_ucb": 0.15, "dmg_ucb": 0.05, "feasible": True}

            # 先跑 5 步 target=2（未触发 leg_completed，模拟直接切换 target=3），再跑 3 步 target=3 在第 3 步碰撞
            for i in range(5):
                slot, gen = agent.add_tagged_transition(tag_val=10.0 + i)
                hook.on_transition(
                    global_step=10 + i,
                    worker_id=1,
                    slot=slot,
                    generation=gen,
                    prev_state=np.zeros(4, dtype=np.float32),
                    action=np.zeros(2, dtype=np.float32),
                    reward=0.0,
                    next_state=np.zeros(4, dtype=np.float32),
                    terminated=False,
                    truncated=False,
                    step_meta={"worker_id": 1, "episode_idx": 1, "prev_target_index": 2, "step_collision": False, "step_damage": 0.0},
                    is_exploration_action=True,
                )
            for i in range(3):
                slot, gen = agent.add_tagged_transition(tag_val=20.0 + i)
                is_last = i == 2
                hook.on_transition(
                    global_step=20 + i,
                    worker_id=1,
                    slot=slot,
                    generation=gen,
                    prev_state=np.zeros(4, dtype=np.float32),
                    action=np.zeros(2, dtype=np.float32),
                    reward=-1.0,
                    next_state=np.zeros(4, dtype=np.float32),
                    terminated=False,
                    truncated=False,
                    step_meta={
                        "worker_id": 1,
                        "episode_idx": 1,
                        "prev_target_index": 3,
                        "step_collision": is_last,
                        "step_damage": 0.1 if is_last else 0.0,
                        "leg_completed_event": (
                            {
                                "worker_id": 1,
                                "episode_idx": 1,
                                "target_index": 3,
                                "arrived_target": True,
                                "had_collision": True,
                                "damage_delta": 0.1,
                                "leg_steps": 3,
                                "started_with_pred": pred_t3,
                                "termination_reason": None,
                                "episode_done": False,
                            }
                            if is_last
                            else None
                        ),
                    },
                    is_exploration_action=True,
                )
            self.assertEqual(hook.valid_pool_size, 3)
            self.assertTrue(all(e["target_index"] == 3 and e["episode_idx"] == 1 for e in hook._entries))

            # 跨 reset 隔离：episode 1 target=2 结束（terminated=True），随后 episode 2 target=2 第 2 步碰撞
            for i in range(4):
                slot, gen = agent.add_tagged_transition(tag_val=30.0 + i)
                hook.on_transition(
                    global_step=30 + i,
                    worker_id=1,
                    slot=slot,
                    generation=gen,
                    prev_state=np.zeros(4, dtype=np.float32),
                    action=np.zeros(2, dtype=np.float32),
                    reward=0.0,
                    next_state=np.zeros(4, dtype=np.float32),
                    terminated=(i == 3),
                    truncated=False,
                    step_meta={"worker_id": 1, "episode_idx": 1, "prev_target_index": 2, "step_collision": False, "step_damage": 0.0},
                    is_exploration_action=True,
                )
            ep2_trs = []
            for i in range(2):
                slot, gen = agent.add_tagged_transition(tag_val=40.0 + i)
                ep2_trs.append(
                    {
                        "global_step": 40 + i,
                        "worker_id": 1,
                        "episode_idx": 2,
                        "target_index": 2,
                        "seq_in_leg": i,
                        "slot": slot,
                        "slot_generation": gen,
                        "step_collision": (i == 1),
                        "step_damage": 0.1 if i == 1 else 0.0,
                        "is_exploration_action": True,
                    }
                )
                hook.on_transition(
                    global_step=40 + i,
                    worker_id=1,
                    slot=slot,
                    generation=gen,
                    prev_state=np.zeros(4, dtype=np.float32),
                    action=np.zeros(2, dtype=np.float32),
                    reward=-1.0,
                    next_state=np.zeros(4, dtype=np.float32),
                    terminated=False,
                    truncated=False,
                    step_meta={
                        "worker_id": 1,
                        "episode_idx": 2,
                        "prev_target_index": 2,
                        "step_collision": (i == 1),
                        "step_damage": 0.1 if i == 1 else 0.0,
                        "leg_completed_event": (
                            {
                                "worker_id": 1,
                                "episode_idx": 2,
                                "target_index": 2,
                                "arrived_target": True,
                                "had_collision": True,
                                "damage_delta": 0.1,
                                "leg_steps": 2,
                                "started_with_pred": pred_t2,
                                "termination_reason": None,
                                "episode_done": False,
                            }
                            if i == 1
                            else None
                        ),
                    },
                    is_exploration_action=True,
                )
            self.assertEqual(hook.valid_pool_size, 5)
            ep2_entries = [e for e in hook._entries if e["episode_idx"] == 2]
            self.assertEqual(len(ep2_entries), 2)

            # 禁止重复提权：对同一批 (slot, slot_generation) 再次尝试入队应全部跳过
            dup_added = hook._enqueue_miss_leg(
                leg_ev={
                    "worker_id": 1,
                    "episode_idx": 2,
                    "target_index": 2,
                    "had_collision": True,
                    "damage_delta": 0.1,
                    "started_with_pred": pred_t2,
                },
                leg_transitions=ep2_trs,
                enqueued_step=45,
            )
            self.assertEqual(dup_added, 0)
            self.assertEqual(hook.valid_pool_size, 5)
            self.assertEqual(hook._total_duplicate_promote_skipped, 2)

    def test_capacity_fifo_cap_expiry_50k_and_slot_generation_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hook = self._make_unit_hook(
                Path(td),
                max_index_entries_override=8,
                expiry_main_steps_override=50,
                pre_event_context_steps_override=15,
            )
            agent = _DummyAgent(capacity=16, batch_size=10)
            hook._buffer_ref = agent.buffer

            pred = {"target_index": 1, "p_coll_mean": 0.10, "p_coll_ucb": 0.20, "dmg_ucb": 0.05, "feasible": True}
            # 1) 连续写入 12 条漏报转移（槽位 0..11）-> 超出容量 8 按 FIFO 淘汰最早 4 条（保留槽位 4..11）
            trs = []
            for i in range(12):
                slot, gen = agent.add_tagged_transition(tag_val=float(i))
                trs.append(
                    {
                        "global_step": 100 + i,
                        "worker_id": 0,
                        "episode_idx": 1,
                        "target_index": 1,
                        "seq_in_leg": i,
                        "slot": slot,
                        "slot_generation": gen,
                        "step_collision": (i == 11),
                        "step_damage": 0.1 if i == 11 else 0.0,
                        "is_exploration_action": True,
                    }
                )
            hook._enqueue_miss_leg(
                leg_ev={"worker_id": 0, "episode_idx": 1, "target_index": 1, "had_collision": True, "damage_delta": 0.1, "started_with_pred": pred},
                leg_transitions=trs,
                enqueued_step=112,
            )
            self.assertEqual(hook.valid_pool_size, 8)
            self.assertEqual(hook._total_evicted_capacity_fifo, 4)
            self.assertEqual([e["slot"] for e in hook._entries], list(range(4, 12)))

            # 2) 回放池环形覆写槽位 0..7（其中槽位 4..7 在优先池内）-> slot_generation 失效，立即剔除 4 条
            for k in range(12):
                agent.add_tagged_transition(tag_val=1000.0 + k)
            # 此时总写入 24 次，容量 16 -> 槽位 0..7 已被新代数覆盖，槽位 8..11 仍为旧代数
            n_left = hook.validate_and_prune(agent.buffer, current_step=120)
            self.assertEqual(n_left, 4)
            self.assertEqual(hook._total_invalidated_overwritten, 4)
            self.assertEqual([e["slot"] for e in hook._entries], [8, 9, 10, 11])

            # 3) 过期失效：槽位 8..11 的 created_step 为 108..111，expiry=50 -> current_step=160 时 108..110 过期（仅留 111）
            n_left2 = hook.validate_and_prune(agent.buffer, current_step=160)
            self.assertEqual(n_left2, 1)
            self.assertEqual(hook._total_invalidated_expired, 3)
            self.assertEqual([e["slot"] for e in hook._entries], [11])

            # 4) current_step=161 时全部过期 -> update_agent 自动回退原 agent.update()
            hook.update_agent(agent, current_step=161)
            self.assertEqual(hook.valid_pool_size, 0)
            self.assertEqual(agent.update_calls, 1)
            self.assertEqual(agent.update_from_batch_calls, 0)

    def test_weighted_sampling_no_replacement_no_batch_duplicates_and_empty_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hook = self._make_unit_hook(Path(td), max_index_entries_override=100, expiry_main_steps_override=50000)
            # batch_size=40 -> floor(40 * 0.10) = 4 条优先样本 + 36 条均匀补齐（严格排除已选优先槽位）
            agent = _DummyAgent(capacity=200, batch_size=40)
            hook._buffer_ref = agent.buffer

            # 先写 50 条普通样本（tag = 1000..1049）
            for i in range(50):
                agent.add_tagged_transition(tag_val=1000.0 + i, reward=0.5)

            # 空池时必须走原 agent.update()
            hook.update_agent(agent, current_step=100)
            self.assertEqual(agent.update_calls, 1)
            self.assertEqual(agent.update_from_batch_calls, 0)

            # 写入两组漏报条目：高残差组（p_coll_mean=0.02 -> res=0.98）和低残差组（p_coll_mean=0.24 -> res=0.76）
            # 以及同残差不同 damage_delta 的并列检查
            def _add_single_miss(tag: float, p_mean: float, dmg: float, ep: int) -> None:
                sl, gn = agent.add_tagged_transition(tag_val=tag, reward=-50.0, terminated=True)
                hook._enqueue_miss_leg(
                    leg_ev={
                        "worker_id": 0,
                        "episode_idx": ep,
                        "target_index": 0,
                        "had_collision": True,
                        "damage_delta": dmg,
                        "started_with_pred": {
                            "target_index": 0,
                            "p_coll_mean": p_mean,
                            "p_coll_ucb": 0.24,
                            "dmg_ucb": 0.05,
                            "feasible": True,
                        },
                    },
                    leg_transitions=[
                        {
                            "global_step": 100 + ep,
                            "worker_id": 0,
                            "episode_idx": ep,
                            "target_index": 0,
                            "seq_in_leg": 0,
                            "slot": sl,
                            "slot_generation": gn,
                            "step_collision": True,
                            "step_damage": dmg,
                            "is_exploration_action": True,
                        }
                    ],
                    enqueued_step=100 + ep,
                )

            for idx in range(5):
                _add_single_miss(tag=10.0 + idx, p_mean=0.02, dmg=0.30, ep=idx + 1)
            for idx in range(5):
                _add_single_miss(tag=20.0 + idx, p_mean=0.24, dmg=0.05, ep=idx + 10)
            # 并列损耗打破检查：同 p_mean=0.10，高损耗权重严格大于低损耗权重
            _add_single_miss(tag=30.0, p_mean=0.10, dmg=0.40, ep=30)
            _add_single_miss(tag=31.0, p_mean=0.10, dmg=0.05, ep=31)
            w_hi = [e["weight"] for e in hook._entries if e["episode_idx"] == 30][0]
            w_lo = [e["weight"] for e in hook._entries if e["episode_idx"] == 31][0]
            self.assertGreater(w_hi, w_lo)

            hi_picks = 0
            lo_picks = 0
            for step_i in range(150):
                hook.update_agent(agent, current_step=200 + step_i)
                batch = agent.seen_batches[-1]
                self.assertEqual(batch["state"].shape, (40, 4))
                # 后 4 条为优先样本，前 36 条为 sample_excluding 均匀补齐
                base_tags = batch["state"][:36, 0]
                prio_tags = batch["state"][36:, 0]
                # 1) 优先样本内部无放回（4 个互异）
                self.assertEqual(len(set(prio_tags.tolist())), 4)
                # 2) 普通补齐样本严格排除本批已选优先槽位
                self.assertTrue(set(prio_tags.tolist()).isdisjoint(set(base_tags.tolist())))
                # 3) 物理奖励与 terminated 掩码原封不动
                self.assertTrue(np.allclose(batch["reward"][36:, 0], -50.0))
                self.assertTrue(np.all(batch["terminated"][36:, 0]))
                for t in prio_tags.tolist():
                    if 10.0 <= t < 15.0:
                        hi_picks += 1
                    elif 20.0 <= t < 25.0:
                        lo_picks += 1

            self.assertGreater(hi_picks, lo_picks)
            self.assertEqual(hook._td3_updates_with_priority, 150)
            self.assertEqual(hook._td3_priority_samples_drawn, 600)
            self.assertEqual(hook._total_entry_reuses, 600)
            self.assertGreaterEqual(hook._max_entry_reuse_overall, 1)

    def test_ordinary_stream_decoupled_and_anchor_parity_with_exp02_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            hook = self._make_unit_hook(td_p)
            # 非 ordinary_sample_eligible 事件绝不进入普通快照池
            fake_snap = {"visited": np.zeros(4, dtype=np.int8)}
            hook._ingest_decision_event(
                {
                    "worker_id": 0,
                    "episode_idx": 1,
                    "decision_seq": 1,
                    "target_index": 0,
                    "ordinary_sample_eligible": False,
                    "is_regret_bottleneck": True,
                    "trace_item": {"predictor_version": 0},
                    "env_snapshot": fake_snap,
                },
                global_step=10,
            )
            self.assertEqual(len(hook._window_ordinary_snapshots), 0)
            hook._ingest_decision_event(
                {
                    "worker_id": 0,
                    "episode_idx": 1,
                    "decision_seq": 4,
                    "target_index": 0,
                    "ordinary_sample_eligible": True,
                    "is_regret_bottleneck": False,
                    "trace_item": {"predictor_version": 0},
                    "env_snapshot": fake_snap,
                },
                global_step=12,
            )
            self.assertEqual(len(hook._window_ordinary_snapshots), 1)

            # 锚点划分与 build_d1_anchor_split（实验 2 同函数同种子）严格一致
            sc = self.online_cfg["shared_online_capability"]
            anc = build_d1_anchor_split(
                td_p / "d1.npz",
                td_p / "splits.json",
                seed=0,
                anchor_episode_fraction=float(sc["anchor_episode_fraction"]),
                anchor_split_seed_base=int(sc["anchor_split_seed_base"]),
            )
            self.assertTrue(anc["meta"]["zero_overlap_with_mix_and_val_verified"])
            self.assertEqual(len(anc["anchor_episode_set"] & anc["forbidden_val_episode_set"]), 0)

    def test_real_local_shared500k_migration_smoke_and_v000_f0_parity(self) -> None:
        s500_done = project_path(f"{_rel_shared_500k_dir(0)}/shared_500k_done.json")
        if not s500_done.is_file():
            self.skipTest("本地缺少真实 shared_500k_s0 输入资产，跳过真实迁移冒烟")
        if not torch.cuda.is_available():
            self.skipTest("真实 shared_500k 为 CUDA RNG 断点，无 CUDA 设备时按协议拒绝静默降级")
        with tempfile.TemporaryDirectory() as td:
            res = run_exp03(
                mode="migration_smoke",
                input_root=".",
                output_root=Path(td) / "mig_out",
                seeds=[0],
                device="cuda",
                smoke=False,
            )
            s0 = res["per_seed"]["0"]
            self.assertTrue(s0["cuda_rng_restored"])
            self.assertEqual(s0["resumed_step"], 500000)
            self.assertEqual(s0["update_count_before"], 237500)
            self.assertEqual(s0["update_count_after"], 237501)
            self.assertEqual(s0["buffer_size"], 500000)
            self.assertEqual(len(s0["v000_f0_parity_checks"]), 4)
            for chk in s0["v000_f0_parity_checks"]:
                self.assertLessEqual(chk["v0_f0_ucb_abs_diff"], 1e-6)

    def test_large_priority_pool_10k_sampling_speed_and_no_duplicates(self) -> None:
        import time as _time

        with tempfile.TemporaryDirectory() as td:
            hook = self._make_unit_hook(Path(td), max_index_entries_override=10000, expiry_main_steps_override=50000)
            agent = _DummyAgent(capacity=12000, batch_size=512)
            hook._buffer_ref = agent.buffer
            # 预填充 10500 条普通转移，其中 10000 条标记入优先索引（单次 10k 满池压力）
            for i in range(10500):
                sl, gn = agent.add_tagged_transition(tag_val=float(i), reward=0.0)
                if i < 10000:
                    pos = hook._n_active
                    key = (0, i // 10, 0, i % 10, sl, gn)
                    hook._arr_slots[pos] = sl
                    hook._arr_gens[pos] = gn
                    hook._arr_created_step[pos] = 500000
                    hook._arr_weights[pos] = 0.8 + 0.15 * ((i % 7) / 6.0)
                    hook._arr_reuse_counts[pos] = 0
                    hook._entries.append({"key": key, "slot": sl, "slot_generation": gn})
                    hook._key_to_pos[key] = pos
                    hook._slot_to_pos[sl] = pos
                    hook._n_active += 1
            hook._invalidate_sampling_cache()
            self.assertEqual(hook.valid_pool_size, 10000)

            t0 = _time.perf_counter()
            for k in range(200):
                hook.update_agent(agent, current_step=500100 + k)
            elapsed = _time.perf_counter() - t0
            self.assertLess(elapsed, 2.0, msg=f"10k 满池 200 次采样过慢：{elapsed:.3f}s")
            # 抽检最后一个批次：51 条优先无重 + 461 条均匀无重叠
            last_b = agent.seen_batches[-1]
            self.assertEqual(last_b["state"].shape, (512, 4))
            base_tags = set(last_b["state"][:461, 0].tolist())
            prio_tags = last_b["state"][461:, 0].tolist()
            self.assertEqual(len(set(prio_tags)), 51)
            self.assertTrue(base_tags.isdisjoint(set(prio_tags)))

    def test_end_to_end_smoke_all_resume_drive_sync_and_nondestructive_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _build_smoke_input_workspace(base, seed=0)
            out_root = base / "exp03_out"
            drive_dir = base / "drive_exp03"

            rep = run_exp03(
                mode="all",
                input_root=ws["in_root"],
                output_root=out_root,
                drive_sync_dir=drive_dir,
                run_id="smoke_p_s0",
                seeds=[0],
                device="cpu",
                smoke=True,
            )
            self.assertEqual(rep["experiment_id"], "exp03_error_replay")
            self.assertIn("P", rep["arms_summary"])
            self.assertIn("P", rep["unseen_miss_diagnostics"])
            self.assertIn("P", rep["overhead_comparison"])
            coev = rep["seed_ledgers"]["0"]["coevolution_summary"]
            self.assertEqual(coev["windows_executed"], 2)
            self.assertEqual(coev["sim_steps"]["targeted_used"], 0)
            self.assertEqual(coev["sim_steps"]["retest_used"], 0)
            self.assertGreater(coev["sim_steps"]["ordinary_used"], 0)
            self.assertLessEqual(coev["sim_steps"]["total_used"], coev["sim_steps"]["max_seed_budget"])
            self.assertGreater(coev["error_replay_diagnostics"]["transitions_exploration_total"], 0)

            # 逐 worker 激活诊断字段齐全，且冒烟已真实完成 v0 -> v1+ 在线残差更新与 worker 生效切换
            act = coev["activation_diagnostics"]
            self.assertEqual(act["expected_num_envs"], 2)
            self.assertTrue(act["all_workers_staged_all_published"])
            self.assertEqual(sorted(act["per_worker"].keys()), ["0", "1"])
            self.assertGreaterEqual(coev["last_published_version"]["version_id"], 1)
            self.assertGreaterEqual(coev["last_applied_version"]["version_id"], 1)
            self.assertEqual(
                coev["last_active_version"]["version_id"],
                coev["last_applied_version"]["version_id"],
            )
            self.assertEqual(
                rep["seed_ledgers"]["0"]["arm_P_eval"]["binding"]["online_residual_version_id"],
                coev["last_applied_version"]["version_id"],
            )

            # 核验 50k 诊断快照（smoke 为 step 64）保存了 priority_index_state.pt 与 updater_state.pt，
            # 且同步到 Drive 的 branch_p_1m 不重复拷贝 snapshots/
            branch_dir = out_root / "train" / "branch_p_1m" / "TD3" / "pi1_finetune" / "branch_p_1m_s0" / "closed" / "seed_0"
            snap64 = branch_dir / "snapshots" / "step_000000064" / "coevolution_state"
            self.assertTrue((snap64 / "priority_index_state.pt").is_file())
            self.assertTrue((snap64 / "updater_state.pt").is_file())
            self.assertTrue((snap64 / "coevolution_snapshot_meta.json").is_file())

            drive_branch = drive_dir / "train" / "branch_p_1m" / "TD3" / "pi1_finetune" / "branch_p_1m_s0" / "closed" / "seed_0"
            self.assertTrue((drive_branch / "branch_p_done.json").is_file())
            self.assertFalse((drive_branch / "snapshots").exists())
            for top_f in ("exp03_config.json", "exp03_config.sha256", "exp03_manifest.json", "exp03_manifest.sha256"):
                self.assertTrue((drive_dir / top_f).is_file())

            # --resume 复用已完成 seed 0 应成功且不触发重训
            rep_res = run_exp03(
                mode="all",
                input_root=ws["in_root"],
                output_root=out_root,
                drive_sync_dir=drive_dir,
                run_id="smoke_p_s0_resume",
                seeds=[0],
                device="cpu",
                resume=True,
                smoke=True,
            )
            self.assertEqual(rep_res["manifest_sha256"], rep["manifest_sha256"])

            # 负例 1：--resume 在缺失 exp03_manifest.json 的目录上必须报错，禁止新建覆盖
            no_mf_dir = base / "no_manifest_dir"
            no_mf_dir.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                run_exp03(
                    mode="train",
                    input_root=ws["in_root"],
                    output_root=no_mf_dir,
                    seeds=[0],
                    device="cpu",
                    resume=True,
                    smoke=True,
                )

            # 负例 2：未完成 branch_p_1m（缺少 branch_p_done.json）在 --resume 下必须拒绝且保留哨兵文件不删
            sentinel = branch_dir / "keep_me_sentinel.txt"
            sentinel.write_text("do_not_delete", encoding="utf-8")
            (branch_dir / "branch_p_done.json").unlink()
            with self.assertRaises(FileExistsError):
                run_exp03(
                    mode="train",
                    input_root=ws["in_root"],
                    output_root=out_root,
                    seeds=[0],
                    device="cpu",
                    resume=True,
                    smoke=True,
                )
            self.assertTrue(sentinel.is_file())

            # 负例 3：非空 Drive 目标目录在不带 --resume 启动时必须拒绝
            with self.assertRaises(FileExistsError):
                run_exp03(
                    mode="train",
                    input_root=ws["in_root"],
                    output_root=base / "fresh_out_conflict",
                    drive_sync_dir=drive_dir,
                    seeds=[0],
                    device="cpu",
                    resume=False,
                    smoke=True,
                )

    def test_portable_cross_root_readonly_aggregate_p_minus_f_and_r_minus_p_and_rejects_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _build_smoke_input_workspace(base, seed=0)
            out_orig = base / "orig_machine" / "exp03_out"
            rep = run_exp03(
                mode="all",
                input_root=ws["in_root"],
                output_root=out_orig,
                run_id="orig_s0",
                seeds=[0],
                device="cpu",
                smoke=True,
            )

            # 完整换根拷贝输入与实验 3 输出，模拟 Colab -> 本地只读归档汇总
            reloc_in = base / "local_machine" / "inputs"
            reloc_e3 = base / "local_machine" / "exp03_archive"
            shutil.copytree(ws["in_root"], reloc_in)
            shutil.copytree(out_orig, reloc_e3)
            # 更新 relocate 后的 _smoke_scene_bindings 路径指向新根（文件哈希不变）
            sb_reloc = json.loads((reloc_in / "_smoke_scene_bindings.json").read_text(encoding="utf-8"))
            sb_reloc["iid_confirm_320"]["path"] = str((reloc_in / "_smoke_scenes" / "iid_confirm_320.json").resolve())
            for tr in sb_reloc["continual_dynamic"]["tracks"]:
                tr["path"] = str((reloc_in / "_smoke_scenes" / "continual" / f"{tr['track_id']}.json").resolve())
            atomic_write_json(reloc_in / "_smoke_scene_bindings.json", sb_reloc)

            # 读取 Arm P 真实评估结果作为合法合成 Arm F（ccd52111 原生格式）与 Arm R（84d00e5e 原生格式）基础
            e3_mf = json.loads((reloc_e3 / "exp03_manifest.json").read_text(encoding="utf-8"))
            e3_bd_p = (
                reloc_e3 / "train" / "branch_p_1m" / "TD3" / "pi1_finetune"
                / "branch_p_1m_s0" / "closed" / "seed_0" / "branch_p_done.json"
            )
            e3_bd = json.loads(e3_bd_p.read_text(encoding="utf-8"))
            arm_p_ev = reloc_e3 / "eval" / "arm_P" / "seed_0"
            arm_p_meta = json.loads((arm_p_ev / "eval_meta.json").read_text(encoding="utf-8"))

            # 构造严格对齐已放行实验 1（ccd52111）原生契约的 Exp 1 只读目录（input_bundle.f0_sha256 + 4 字段 scene_bindings）
            e1_root = base / "local_machine" / "exp01_ccd5211"
            e1_mf_obj = {
                "experiment_id": "exp01_frozen_attribution",
                "physics_version": ENV_PHYSICS_VERSION,
                "input_bundle": {"f0_sha256": ws["f0_sha"]},
                "scene_bindings": {
                    "phase3b_manifest_sha256": e3_mf["scene_bindings"]["phase3b_manifest_sha256"],
                    "num_scene_files": e3_mf["scene_bindings"]["num_scene_files"],
                    "iid_sha256": e3_mf["scene_bindings"]["iid_sha256"],
                    "continual_tracks": e3_mf["scene_bindings"]["continual_tracks"],
                },
            }
            atomic_write_json(e1_root / "exp01_manifest.json", e1_mf_obj)
            e1_mf_sha = sha256_file(e1_root / "exp01_manifest.json")
            atomic_write_text(e1_root / "exp01_manifest.sha256", f"{e1_mf_sha}  exp01_manifest.json\n")
            e1_bd_dir = e1_root / "train" / "branch_fixed_1m" / "TD3" / "pi1_finetune" / "branch_fixed_s0" / "closed" / "seed_0"
            atomic_write_json(
                e1_bd_dir / "branch_fixed_done.json",
                {
                    "seed": 0,
                    "manifest_sha256": e1_mf_sha,
                    "decision_model_sha256": ws["f0_sha"],
                    "latest_ckpt_sha256": e3_bd["latest_ckpt_sha256"],
                    "actual_new_env_steps": e3_bd["actual_new_env_steps"],
                    "actual_critic_updates": e3_bd["actual_critic_updates"],
                },
            )
            e1_ev_f = e1_root / "eval" / "group_f" / "seed_0"
            shutil.copytree(arm_p_ev / "iid_confirm_320", e1_ev_f / "iid_confirm_320")
            shutil.copytree(arm_p_ev / "continual_dynamic", e1_ev_f / "continual_dynamic")
            f_meta = copy.deepcopy(arm_p_meta)
            f_meta["arm"] = "F"
            f_meta["manifest_sha256"] = e1_mf_sha
            atomic_write_json(e1_ev_f / "eval_meta.json", f_meta)

            # 构造严格对齐已放行实验 2（84d00e5e）原生契约的 Exp 2 只读目录
            e2_root = base / "local_machine" / "exp02_84d00e5e"
            e2_mf_obj = {
                "experiment_id": "exp02_regret_curriculum",
                "physics_version": ENV_PHYSICS_VERSION,
                "online_coevolution_config_sha256": self.online_cfg_sha,
                "upstream": {"f0_sha256": ws["f0_sha"]},
                "scene_bindings": copy.deepcopy(e3_mf["scene_bindings"]),
            }
            atomic_write_json(e2_root / "exp02_manifest.json", e2_mf_obj)
            e2_mf_sha = sha256_file(e2_root / "exp02_manifest.json")
            atomic_write_text(e2_root / "exp02_manifest.sha256", f"{e2_mf_sha}  exp02_manifest.json\n")
            e2_bd_dir = e2_root / "train" / "branch_r_1m" / "TD3" / "pi1_finetune" / "branch_r_1m_s0" / "closed" / "seed_0"
            # 故意让 P 与 R 的外层 branch_*_done.wall_seconds 与内层 training_summary.training_elapsed_seconds 明显不同
            e3_bd_p_obj = json.loads(e3_bd_p.read_text(encoding="utf-8"))
            e3_bd_p_obj["wall_seconds"] = 123.45
            atomic_write_json(e3_bd_p, e3_bd_p_obj)
            e3_tsum_p = e3_bd_p.parent / "training_summary.json"
            e3_tsum_obj = json.loads(e3_tsum_p.read_text(encoding="utf-8"))
            e3_tsum_obj["training_elapsed_seconds"] = 101.25
            atomic_write_json(e3_tsum_p, e3_tsum_obj)

            atomic_write_json(
                e2_bd_dir / "branch_r_done.json",
                {
                    "seed": 0,
                    "manifest_sha256": e2_mf_sha,
                    "decision_model_sha256": ws["f0_sha"],
                    "latest_ckpt_sha256": e3_bd["latest_ckpt_sha256"],
                    "last_active_version_id": e3_bd["last_active_version_id"],
                    "last_active_version_sha256": e3_bd["last_active_version_sha256"],
                    "anchor_episode_ids_sha256": e3_bd["anchor_episode_ids_sha256"],
                    "actual_new_env_steps": e3_bd["actual_new_env_steps"],
                    "actual_critic_updates": e3_bd["actual_critic_updates"],
                    "sim_steps": {"total_used": 60, "targeted_used": 30, "retest_used": 0, "ordinary_used": 30},
                    "wall_seconds": 200.0,
                },
            )
            atomic_write_json(e2_bd_dir / "training_summary.json", {"training_elapsed_seconds": 180.0})
            e2_ver_dir = e2_bd_dir / "online_capability" / "versions"
            e2_ver_dir.mkdir(parents=True, exist_ok=True)
            (e2_ver_dir / "v000.pt").write_bytes(b"r_version_payload_bytes")
            e2_ev_r = e2_root / "eval" / "arm_R" / "seed_0"
            shutil.copytree(arm_p_ev / "iid_confirm_320", e2_ev_r / "iid_confirm_320")
            shutil.copytree(arm_p_ev / "continual_dynamic", e2_ev_r / "continual_dynamic")
            r_meta = copy.deepcopy(arm_p_meta)
            r_meta["arm"] = "R"
            r_meta["manifest_sha256"] = e2_mf_sha
            atomic_write_json(e2_ev_r / "eval_meta.json", r_meta)
            atomic_write_json(
                e2_ev_r / "arm_r_eval_binding.json",
                {
                    "arm": "R",
                    "seed": 0,
                    "online_residual_version_sha256": e3_bd["last_active_version_sha256"],
                    "anchor_episode_ids_sha256": e3_bd["anchor_episode_ids_sha256"],
                },
            )

            # 拦截 load_checkpoint 证明 aggregate 100% 只读、零模型加载、跨根可汇总 P−F 与 R−P
            with mock.patch.object(
                eval_ablation_suite,
                "load_checkpoint",
                side_effect=AssertionError("aggregate 严禁加载模型或补算"),
            ):
                agg = run_exp03(
                    mode="aggregate",
                    input_root=reloc_in,
                    output_root=reloc_e3,
                    run_id="agg_cross_root",
                    seeds=[0],
                    device="cpu",
                    local_exp01_root=e1_root,
                    local_exp02_root=e2_root,
                    smoke=True,
                )
            self.assertIn("P_minus_F", agg["paired_comparisons"])
            self.assertIn("R_minus_P", agg["paired_comparisons"])
            self.assertIn("P_minus_F", agg["paired_unseen_miss_deltas"])
            self.assertIn("R_minus_P", agg["paired_unseen_miss_deltas"])
            self.assertIn("P", agg["overhead_comparison"])
            self.assertIn("R", agg["overhead_comparison"])
            self.assertIn("R_minus_P_deltas", agg["overhead_comparison"])

            # 验证 R/P 计时口径严格对齐（外层 branch_*_done.wall_seconds 与内层 training_elapsed_seconds 分列，差值精确）
            ov_p = agg["overhead_comparison"]["P"]["seed_0"]
            ov_r = agg["overhead_comparison"]["R"]["seed_0"]
            ov_d = agg["overhead_comparison"]["R_minus_P_deltas"]
            self.assertAlmostEqual(ov_p["train_wall_seconds"], 123.45, places=6)
            self.assertAlmostEqual(ov_p["training_loop_elapsed_seconds"], 101.25, places=6)
            self.assertAlmostEqual(ov_r["train_wall_seconds"], 200.0, places=6)
            self.assertAlmostEqual(ov_r["training_loop_elapsed_seconds"], 180.0, places=6)
            self.assertAlmostEqual(ov_d["train_wall_seconds"]["mean"], 200.0 - 123.45, places=6)
            self.assertAlmostEqual(ov_d["training_loop_elapsed_seconds"]["mean"], 180.0 - 101.25, places=6)
            # 存储三列显式区分：版本目录实际字节、快照状态文件字节、P 优先索引数组估值（R 无同口径标 None）
            self.assertGreater(ov_p["storage_overhead_bytes"]["versions_dir_disk_bytes"], 0)
            self.assertGreater(ov_p["storage_overhead_bytes"]["latest_snapshot_state_file_bytes"], 0)
            self.assertEqual(ov_p["storage_overhead_bytes"]["priority_index_arrays_estimated_bytes"], 256 * 40)
            self.assertEqual(ov_r["storage_overhead_bytes"]["versions_dir_disk_bytes"], len(b"r_version_payload_bytes"))
            self.assertIsNone(ov_r["storage_overhead_bytes"]["latest_snapshot_state_file_bytes"])
            self.assertIsNone(ov_r["storage_overhead_bytes"]["priority_index_arrays_estimated_bytes"])
            self.assertIsNone(ov_d["latest_snapshot_state_file_bytes"])

            # R 缺失 wall_seconds / training_summary 时必须记 None 绝不记 0.0
            e2_missing_time = base / "local_machine" / "e2_missing_time"
            shutil.copytree(e2_root, e2_missing_time)
            mt_bd_dir = e2_missing_time / "train" / "branch_r_1m" / "TD3" / "pi1_finetune" / "branch_r_1m_s0" / "closed" / "seed_0"
            mt_bd = json.loads((mt_bd_dir / "branch_r_done.json").read_text(encoding="utf-8"))
            mt_bd.pop("wall_seconds", None)
            atomic_write_json(mt_bd_dir / "branch_r_done.json", mt_bd)
            (mt_bd_dir / "training_summary.json").unlink()
            shutil.rmtree(mt_bd_dir / "online_capability")
            with mock.patch.object(
                eval_ablation_suite,
                "load_checkpoint",
                side_effect=AssertionError("aggregate 严禁加载模型或补算"),
            ):
                agg_mt = run_exp03(
                    mode="aggregate",
                    input_root=reloc_in,
                    output_root=reloc_e3,
                    run_id="agg_missing_time",
                    seeds=[0],
                    device="cpu",
                    local_exp02_root=e2_missing_time,
                    smoke=True,
                )
            ov_r_mt = agg_mt["overhead_comparison"]["R"]["seed_0"]
            ov_d_mt = agg_mt["overhead_comparison"]["R_minus_P_deltas"]
            self.assertIsNone(ov_r_mt["train_wall_seconds"])
            self.assertIsNone(ov_r_mt["training_loop_elapsed_seconds"])
            self.assertIsNone(ov_r_mt["storage_overhead_bytes"]["versions_dir_disk_bytes"])
            self.assertIsNone(ov_d_mt["train_wall_seconds"])
            self.assertIsNone(ov_d_mt["training_loop_elapsed_seconds"])
            self.assertIsNone(ov_d_mt["versions_dir_disk_bytes"])

            # 负例 1：篡改 Exp 1 input_bundle.f0_sha256 必拒
            bad_e1 = base / "local_machine" / "bad_e1_f0"
            shutil.copytree(e1_root, bad_e1)
            bad_mf = json.loads((bad_e1 / "exp01_manifest.json").read_text(encoding="utf-8"))
            bad_mf["input_bundle"]["f0_sha256"] = "0" * 64
            atomic_write_json(bad_e1 / "exp01_manifest.json", bad_mf)
            atomic_write_text(
                bad_e1 / "exp01_manifest.sha256",
                f"{sha256_file(bad_e1 / 'exp01_manifest.json')}  exp01_manifest.json\n",
            )
            with self.assertRaises(RuntimeError):
                run_exp03(
                    mode="aggregate",
                    input_root=reloc_in,
                    output_root=reloc_e3,
                    seeds=[0],
                    device="cpu",
                    local_exp01_root=bad_e1,
                    smoke=True,
                )

            # 负例 2：篡改 Exp 2 anchor_episode_ids_sha256 必拒
            bad_e2 = base / "local_machine" / "bad_e2_anchor"
            shutil.copytree(e2_root, bad_e2)
            bad_bd_p = bad_e2 / "train" / "branch_r_1m" / "TD3" / "pi1_finetune" / "branch_r_1m_s0" / "closed" / "seed_0" / "branch_r_done.json"
            bad_bd = json.loads(bad_bd_p.read_text(encoding="utf-8"))
            bad_bd["anchor_episode_ids_sha256"] = "f" * 64
            atomic_write_json(bad_bd_p, bad_bd)
            with self.assertRaises(RuntimeError):
                run_exp03(
                    mode="aggregate",
                    input_root=reloc_in,
                    output_root=reloc_e3,
                    seeds=[0],
                    device="cpu",
                    local_exp02_root=bad_e2,
                    smoke=True,
                )

            # 负例 3：缺失 Arm P eval_meta.json 时 aggregate 必报 FileNotFoundError 且绝不补算
            (reloc_e3 / "eval" / "arm_P" / "seed_0" / "eval_meta.json").unlink()
            with mock.patch.object(
                eval_ablation_suite,
                "load_checkpoint",
                side_effect=AssertionError("缺失产物不得补算"),
            ):
                with self.assertRaises(FileNotFoundError):
                    run_exp03(
                        mode="aggregate",
                        input_root=reloc_in,
                        output_root=reloc_e3,
                        seeds=[0],
                        device="cpu",
                        smoke=True,
                    )

    def test_colab_launcher_outer_command_with_mode_all_smoke_and_drive_status_separation(self) -> None:
        """实测完整外层 colab_launcher + 内层 --mode all --smoke：验证嵌套 live_status 被拒、分离目录退出码 0 且 2+4 完成。"""
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _build_smoke_input_workspace(base, seed=0)
            repo_root = project_path(".").resolve()

            # 1) 嵌套 --drive-status-dir 在 --drive-sync-dir 内部 -> 必然触发非空 Drive 保护失败
            out_bad = base / "out_bad"
            drive_bad = base / "drive_bad"
            l_bad = base / "launcher_bad"
            cmd_bad = [
                sys.executable, "-m", "experiments.coevo_benchmark.colab_launcher", "launch",
                "--run-dir", str(l_bad),
                "--run-id", "exp03_nested_fail",
                "--cwd", str(repo_root),
                "--drive-status-dir", str(drive_bad / "live_status" / "seed_0"),
                "--sync-interval-s", "60",
                "--",
                sys.executable, "-u", "-m", "experiments.coevo_benchmark.run_exp03_error_replay",
                "--mode", "all",
                "--input-root", str(ws["in_root"]),
                "--output-root", str(out_bad),
                "--drive-sync-dir", str(drive_bad),
                "--run-id", "exp03_nested_fail",
                "--seeds", "0",
                "--device", "cpu",
                "--smoke",
            ]
            subprocess.run(cmd_bad, cwd=repo_root, check=True, capture_output=True, text=True)
            # 轮询等待 launcher 子进程退出
            import time as _time

            status_bad = None
            for _ in range(120):
                st = get_run_status(l_bad)
                if st["exit_code"] is not None:
                    status_bad = st
                    break
                _time.sleep(0.25)
            self.assertIsNotNone(status_bad)
            assert status_bad is not None
            self.assertNotEqual(int(status_bad["exit_code"]), 0)
            log_bad = (l_bad / "runner.log").read_text(encoding="utf-8")
            self.assertIn("FileExistsError", log_bad)

            # 2) 分离 --drive-status-dir 在 --drive-sync-dir 外部 -> 退出码 0，完整同步 Arm P（2+4）与 4 份顶层清单
            out_ok = base / "out_ok"
            drive_ok = base / "drive_ok"
            live_ok = base / "drive_live_status" / "exp03_sep_ok"
            l_ok = base / "launcher_ok"
            cmd_ok = [
                sys.executable, "-m", "experiments.coevo_benchmark.colab_launcher", "launch",
                "--run-dir", str(l_ok),
                "--run-id", "exp03_sep_ok",
                "--cwd", str(repo_root),
                "--drive-status-dir", str(live_ok),
                "--sync-interval-s", "60",
                "--",
                sys.executable, "-u", "-m", "experiments.coevo_benchmark.run_exp03_error_replay",
                "--mode", "all",
                "--input-root", str(ws["in_root"]),
                "--output-root", str(out_ok),
                "--drive-sync-dir", str(drive_ok),
                "--run-id", "exp03_sep_ok",
                "--seeds", "0",
                "--device", "cpu",
                "--smoke",
            ]
            subprocess.run(cmd_ok, cwd=repo_root, check=True, capture_output=True, text=True)
            status_ok = None
            for _ in range(240):
                st = get_run_status(l_ok)
                if st["exit_code"] is not None:
                    status_ok = st
                    break
                _time.sleep(0.25)
            self.assertIsNotNone(status_ok)
            assert status_ok is not None
            self.assertEqual(
                int(status_ok["exit_code"]),
                0,
                msg=(l_ok / "runner.log").read_text(encoding="utf-8")[-2000:],
            )
            self.assertTrue((live_ok / "heartbeat.json").is_file())
            for top_f in ("exp03_config.json", "exp03_config.sha256", "exp03_manifest.json", "exp03_manifest.sha256"):
                self.assertTrue((drive_ok / top_f).is_file())
            iid_ep = json.loads((drive_ok / "eval" / "arm_P" / "seed_0" / "iid_confirm_320" / "episodes.json").read_text(encoding="utf-8"))
            cont_ep = json.loads((drive_ok / "eval" / "arm_P" / "seed_0" / "continual_dynamic" / "episodes.json").read_text(encoding="utf-8"))
            self.assertEqual(len(iid_ep), 2)
            self.assertEqual(len(cont_ep), 4)
            self.assertTrue((drive_ok / "eval" / "arm_P" / "seed_0" / "arm_p_eval_binding.json").is_file())

    def test_live_parallel_vec_env_miss_to_priority_replay_and_deterministic_supervision(self) -> None:
        """端到端跨子进程验证：真实 ParallelVecEnv 碰撞漏报 -> 优先索引入队 -> TD3 加权无重采样，且能力监督纯确定性。"""
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = _build_smoke_input_workspace(base, seed=0)
            out_dir = base / "live_miss_run"
            cfg = build_ablation_td3_config(
                stage_label="live_miss_s0",
                seed=0,
                cfm_ckpt=ws["f0_path"],
                val_suite_path=ws["in_root"] / REL_VAL_SUITE,
                output_root=out_dir,
                total_timesteps=96,
                device="cpu",
                num_envs=2,
                env_seed_override=POST_BRANCH_ENV_SEED_OFFSET,
                smoke=True,
            )
            cfg["algorithm"]["batch_size"] = 16
            # 在测试夹具内放置环绕起点的固定障碍并放宽测试门限，确保真实 ParallelVecEnv 必然发生碰撞漏报以验证完整跨进程闭环
            stage_env = cfg["training_stages"][0]["env"]
            stage_env["start"] = [100.0, 100.0]
            stage_env["goal"] = [100.0, 100.0]
            stage_env["waypoints"] = [[140.0, 100.0], [100.0, 140.0], [60.0, 100.0], [100.0, 60.0]]
            stage_env["num_waypoints"] = 4
            stage_env["obstacles"] = [
                {"x": 109.0, "y": 100.0, "radius": 4.5, "movable": False},
                {"x": 91.0, "y": 100.0, "radius": 4.5, "movable": False},
                {"x": 100.0, "y": 109.0, "radius": 4.5, "movable": False},
                {"x": 100.0, "y": 91.0, "radius": 4.5, "movable": False},
                {"x": 107.0, "y": 107.0, "radius": 4.0, "movable": False},
                {"x": 93.0, "y": 93.0, "radius": 4.0, "movable": False},
                {"x": 107.0, "y": 93.0, "radius": 4.0, "movable": False},
                {"x": 93.0, "y": 107.0, "radius": 4.0, "movable": False},
            ]
            stage_env["num_obstacles"] = 8
            stage_env["max_steps"] = 20
            cfg["decision"]["record_regret"] = False
            cfg["decision"]["enable_online_calibration"] = False
            cfg["decision"]["coll_threshold"] = 1.0
            cfg["decision"]["damage_margin"] = -1.0
            cfg["validation_decision"]["record_regret"] = False
            cfg["validation_decision"]["enable_online_calibration"] = False

            hook = ErrorReplayHook(
                seed=0,
                f0_path=ws["f0_path"],
                d1_npz_path=ws["d1_path"],
                splits_json_path=ws["splits_path"],
                online_cfg=self.online_cfg,
                device="cpu",
                expected_f0_sha256=ws["f0_sha"],
                trigger_steps_override=[88, 128],
                window_sim_step_budget_override=60,
                max_updates_per_window_override=4,
                max_rollout_steps_per_leg_override=15,
                max_index_entries_override=256,
                expiry_main_steps_override=500,
                pre_event_context_steps_override=5,
                snapshot_sample_every_override=1,
            )
            cfg["training"]["total_timesteps"] = 160
            cfg["training"]["evaluation_frequency"] = 80

            seen_sup_tags: list[str] = []
            orig_rollout = __import__(
                "experiments.coevo_benchmark.exp03_error_replay", fromlist=["rollout_deterministic_leg"]
            ).rollout_deterministic_leg

            def _wrapped_rollout(*args: Any, **kwargs: Any) -> dict[str, Any]:
                seen_sup_tags.append(str(kwargs.get("source_tag", "")))
                self.assertFalse(bool(kwargs.get("collect_transitions", False)))
                return orig_rollout(*args, **kwargs)

            with mock.patch("experiments.coevo_benchmark.exp03_error_replay.rollout_deterministic_leg", side_effect=_wrapped_rollout):
                run_trainer(
                    cfg,
                    "closed",
                    0,
                    run_id="live_miss_s0",
                    device="cpu",
                    save_resume_state=False,
                    resume_from=ws["s500_dir"],
                    diagnostic_snapshot_every=64,
                    coevolution_hook=hook,
                )

            summary = hook.summary()
            self.assertGreater(len(seen_sup_tags), 0)
            self.assertTrue(all(t == "ordinary_leg" for t in seen_sup_tags))
            self.assertEqual(summary["sim_steps"]["targeted_used"], 0)
            self.assertEqual(summary["sim_steps"]["retest_used"], 0)
            self.assertGreater(summary["sim_steps"]["ordinary_used"], 0)
            diag = summary["error_replay_diagnostics"]
            # 真实子进程航段完成事件均被匹配，且探索动作与确定性能力监督彻底分离
            self.assertGreater(diag["legs_matched_pred_total"], 0)
            self.assertGreater(diag["transitions_exploration_total"], 0)
            # 无条件断言真实子进程漏报确实触发入队、TD3 优先加权无重采样与复用计数
            self.assertGreater(diag["train_exploratory_leg_confusion"]["miss_feasible_accident"], 0)
            self.assertGreater(diag["total_enqueued_transitions"], 0)
            self.assertGreater(summary["td3_priority_sampling"]["td3_updates_with_priority"], 0)
            self.assertGreater(summary["td3_priority_sampling"]["td3_priority_samples_drawn"], 0)
            self.assertGreater(diag["total_entry_reuses"], 0)
            self.assertTrue(summary["activation_diagnostics"]["priority_feedback_sampled"])

    def test_unseen_miss_diagnostics_attribution_boundaries_missing_fields_and_gate_consistency(self) -> None:
        """合成数据定向验证：后续才事故、首段确有事件、返航歧义、零损碰撞、缺字段不默认安全、双门与纯UCB门/recorded feasible 一致性。"""
        # 1) 后续才事故反例：t=0 首跳可行，t=20 第二跳判危险，t=40 唯一撞损，未访全点无返航歧义
        ep_later_accident = {
            "case_id": "syn_later",
            "category": "normal",
            "seed": 1,
            "collision": True,
            "damage": 0.15,
            "visited": [1, 0],
            "damage_events": [{"t": 40.0, "delta_damage": 0.15, "damage": 0.15}],
            "decision": {
                "trace": [
                    {"elapsed_time": 0.0, "chosen": 0, "p_coll_ucb": 0.05, "dmg_ucb": 0.05},
                    {"elapsed_time": 20.0, "chosen": 1, "p_coll_ucb": 0.60, "dmg_ucb": 0.20},
                ]
            },
        }
        st1 = _calc_unseen_miss_subset([ep_later_accident])
        self.assertEqual(st1["coverage"]["attributable_legs_total"], 2)
        self.assertEqual(st1["first_hop_damage_miss_num_dual"], 0)
        self.assertEqual(st1["first_hop_damage_miss_den_dual"], 1)
        self.assertAlmostEqual(st1["first_hop_damage_miss_rate_dual"], 0.0)
        self.assertEqual(st1["leg_damage_miss_num_dual"], 0)
        self.assertEqual(st1["leg_damaged_den_dual"], 1)
        self.assertAlmostEqual(st1["leg_damage_miss_rate_dual"], 0.0)
        # 诚实改名的回合参考指标记录初始选点可行且整回合事故，不作为首跳漏报
        self.assertAlmostEqual(st1["init_decision_feasible_and_episode_accident_rate_dual"], 1.0)
        self.assertAlmostEqual(st1["all_recorded_decisions_feasible_and_episode_accident_rate_dual"], 0.0)

        # 2) 首段确有事件：t=0 首跳可行，t=12.5 撞损，t=20 第二跳安全且未访全点
        ep_first_hop_hit = {
            "case_id": "syn_fh_hit",
            "category": "normal",
            "seed": 2,
            "collision": True,
            "damage": 0.12,
            "visited": [1, 0],
            "damage_events": [{"t": 12.5, "delta_damage": 0.12, "damage": 0.12}],
            "decision": {
                "trace": [
                    {"elapsed_time": 0.0, "chosen": 0, "p_coll_ucb": 0.10, "dmg_ucb": 0.05},
                    {"elapsed_time": 20.0, "chosen": 1, "p_coll_ucb": 0.08, "dmg_ucb": 0.04},
                ]
            },
        }
        st2 = _calc_unseen_miss_subset([ep_first_hop_hit])
        self.assertEqual(st2["first_hop_damage_miss_num_dual"], 1)
        self.assertEqual(st2["first_hop_damage_miss_den_dual"], 1)
        self.assertAlmostEqual(st2["first_hop_damage_miss_rate_dual"], 1.0)
        self.assertEqual(st2["leg_damage_miss_num_dual"], 1)
        self.assertEqual(st2["leg_damage_miss_den_dual"], 2)
        self.assertAlmostEqual(st2["leg_damage_miss_rate_dual"], 0.5)

        # 3) 返航歧义：visited=[1, 1] 全部航点已访，t=35 > t_1=20 的撞损不能强判到末航点（也不能污染首段）
        ep_return_ambig = {
            "case_id": "syn_ret_ambig",
            "category": "normal",
            "seed": 3,
            "collision": True,
            "damage": 0.20,
            "visited": [1, 1],
            "damage_events": [{"t": 35.0, "delta_damage": 0.20, "damage": 0.20}],
            "decision": {
                "trace": [
                    {"elapsed_time": 0.0, "chosen": 0, "p_coll_ucb": 0.05, "dmg_ucb": 0.05},
                    {"elapsed_time": 20.0, "chosen": 1, "p_coll_ucb": 0.05, "dmg_ucb": 0.05},
                ]
            },
        }
        st3 = _calc_unseen_miss_subset([ep_return_ambig])
        self.assertEqual(st3["coverage"]["attributable_legs_total"], 1)
        self.assertEqual(st3["coverage"]["ambiguous_final_return_legs"], 1)
        self.assertEqual(st3["coverage"]["ambiguous_final_return_damage_events"], 1)
        self.assertEqual(st3["first_hop_damage_miss_num_dual"], 0)
        self.assertEqual(st3["leg_damage_miss_num_dual"], 0)

        # 4) 无时间戳零损碰撞（如纯撞墙）单列 unattributable_zero_damage_collision_episodes，不强判航段漏报
        ep_wall_only = {
            "case_id": "syn_wall",
            "category": "normal",
            "seed": 4,
            "collision": True,
            "damage": 0.0,
            "visited": [1, 0],
            "damage_events": [],
            "decision": {
                "trace": [
                    {"elapsed_time": 0.0, "chosen": 0, "p_coll_ucb": 0.05, "dmg_ucb": 0.05},
                    {"elapsed_time": 10.0, "chosen": 1, "p_coll_ucb": 0.05, "dmg_ucb": 0.05},
                ]
            },
        }
        st4 = _calc_unseen_miss_subset([ep_wall_only])
        self.assertEqual(st4["unattributable_zero_damage_collision_episodes"], 1)
        self.assertEqual(st4["leg_damage_miss_num_dual"], 0)
        self.assertEqual(st4["init_decision_feasible_and_episode_accident_num_dual"], 1)

        # 5) 缺字段绝不默认安全：缺 p_coll_ucb 记缺失；仅有 p_coll_ucb 缺 dmg_ucb 时双门记 None 且配对不混用
        ep_missing_ucb = {
            "case_id": "syn_no_ucb",
            "category": "normal",
            "seed": 5,
            "collision": True,
            "damage": 0.10,
            "visited": [0],
            "damage_events": [{"t": 5.0, "delta_damage": 0.10, "damage": 0.10}],
            "decision": {"trace": [{"elapsed_time": 0.0, "chosen": 0}]},
        }
        st5a = _calc_unseen_miss_subset([ep_missing_ucb])
        self.assertEqual(st5a["coverage"]["missing_ucb_gate_legs"], 1)
        self.assertEqual(st5a["coverage"]["missing_dual_gate_legs"], 1)
        self.assertIsNone(st5a["leg_damage_miss_rate_ucb"])
        self.assertIsNone(st5a["leg_damage_miss_rate_dual"])

        ep_missing_dmg_ucb = {
            "case_id": "syn_no_dmg_ucb",
            "category": "normal",
            "seed": 6,
            "collision": True,
            "damage": 0.10,
            "visited": [0],
            "damage_events": [{"t": 5.0, "delta_damage": 0.10, "damage": 0.10}],
            "decision": {"trace": [{"elapsed_time": 0.0, "chosen": 0, "p_coll_ucb": 0.10}]},
        }
        st5b = _calc_unseen_miss_subset([ep_missing_dmg_ucb])
        self.assertEqual(st5b["coverage"]["missing_ucb_gate_legs"], 0)
        self.assertEqual(st5b["coverage"]["missing_dual_gate_legs"], 1)
        self.assertAlmostEqual(st5b["leg_damage_miss_rate_ucb"], 1.0)
        self.assertIsNone(st5b["leg_damage_miss_rate_dual"])

        # 跨臂配对：一臂缺双门（ep_missing_dmg_ucb）、另一臂有双门（ep_first_hop_hit）-> 双门差值必须为 None，纯 UCB 门可同口径比较
        d_arm1 = compute_unseen_miss_diagnostics(
            {0: {"iid_confirm_320": [ep_missing_dmg_ucb], "continual_dynamic": [ep_missing_dmg_ucb]}}, [0]
        )
        d_arm2 = compute_unseen_miss_diagnostics(
            {0: {"iid_confirm_320": [ep_first_hop_hit], "continual_dynamic": [ep_first_hop_hit]}}, [0]
        )
        p_diff = compute_paired_unseen_miss_deltas(d_arm1, d_arm2, [0], pair_label="A1 - A2")
        self.assertIsNone(p_diff["by_scene"]["iid_confirm_320"]["deltas"]["leg_damage_miss_rate_dual"])
        self.assertIsNotNone(p_diff["by_scene"]["iid_confirm_320"]["deltas"]["leg_damage_miss_rate_ucb"])

        # 6) 门控不一致：t=10 累计损耗 0.75 后，t=20 选点 p_coll_ucb=0.10<=0.25 但 cur_dmg(0.75)+dmg_ucb(0.20)=0.95>=0.90
        #    -> 重建双门判不可行（不算双门漏报），纯 UCB 门判可行（算 UCB 漏报）；若记录 feasible=True 矛盾，必报 mismatch=1
        ep_gate_diverge = {
            "case_id": "syn_gate_div",
            "category": "normal",
            "seed": 7,
            "collision": True,
            "damage": 0.90,
            "visited": [1, 0],
            "damage_events": [
                {"t": 10.0, "delta_damage": 0.75, "damage": 0.75},
                {"t": 30.0, "delta_damage": 0.15, "damage": 0.90},
            ],
            "decision": {
                "trace": [
                    {"elapsed_time": 0.0, "chosen": 0, "p_coll_ucb": 0.40, "dmg_ucb": 0.10, "feasible": False},
                    {"elapsed_time": 20.0, "chosen": 1, "p_coll_ucb": 0.10, "dmg_ucb": 0.20, "feasible": True},
                ]
            },
        }
        st6 = _calc_unseen_miss_subset([ep_gate_diverge])
        self.assertEqual(st6["leg_damage_miss_num_dual"], 0)
        self.assertEqual(st6["leg_damage_miss_num_ucb"], 1)
        self.assertEqual(st6["coverage"]["recorded_feasible_checked_legs"], 2)
        self.assertEqual(st6["coverage"]["dual_gate_vs_recorded_feasible_mismatch_legs"], 1)


if __name__ == "__main__":
    unittest.main()
