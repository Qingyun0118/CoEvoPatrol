"""实验 2（exp/02-regret-curriculum）：规划遗憾驱动的定向课程 + 共享在线残差能力更新 Hook。

严格对齐 experiments/CoEvoLoopExperiments.md §3–§4：
  1. 沿用 compute_planning_regret 比较风险路线与乐观路线，仅保留当前艇位直接出发（from_wp == -2）、
     两条路线首跳不同（chosen != opt_first_hop）且乐观首跳被标为瓶颈（to_wp == opt_first_hop）的决策点；
     按整条路线的估计代价差降序去重采样，平局按稳定样本编号（sample_id）升序打破；
  2. 在训练环境的同一决策快照上分叉（USVEnv.from_decision_snapshot），保持艇体、损耗、海洋演化、
     感知随机状态与剩余时间，分别用当前无探索噪声 TD3 跑 orig_first_hop 与 opt_first_hop 至目标/终止/预算上限；
     分叉绝不改变主环境及其随机流；
  3. 候选安全到达时将实测完整航段反馈给共享在线残差能力模型（绝不私自降低 0.25 阈值）；
     若实测碰撞、损伤增加或任务失败，保留该候选真实物理仿真转移（沿用原 learning_reward，严禁把遗憾加进奖励）
     作为定向练习样本，且样本仅保留到下一更新窗结束；
  4. 下一窗优先复测上窗失败样本（另小规模复测上窗安全样本以如实统计转好与转坏数）；
     实测、复测与配对分叉共享单窗 5,000 步 / 单种子 45,000 步硬上限，其中定向预算上限 2,500 步，余额走普通确定性航段；
  5. TD3 每次更新定向经验至多占 10%（512 中至多 51 条，无放回抽取），替换普通样本，
     严格保持 512 批量、487,500 次 Critic 更新与原物理奖励；无候选时回退原均匀采样并记录；
  6. 记录每窗候选数、有效配对数、候选失败率、复测转好/转坏数、实际课程采样比例、锚点 UCB 变化、
     首跳变化与 worker 版本确认回执及生效日志。
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from experiments.coevo_benchmark.input_migration import atomic_write_json, sha256_file
from experiments.coevo_benchmark.online_capability import (
    OnlineCapabilityUpdater,
    _atomic_torch_save,
    make_mother_episode_id,
    rollout_deterministic_leg,
)


def _concat_transitions(base_batch: dict[str, np.ndarray], extra_transitions: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """将定向真实物理转移拼接到普通回放批次中，保持与 ReplayBuffer.sample 完全一致的字段、形状与 dtype。"""
    if not extra_transitions:
        return base_batch
    extra = {
        "state": np.stack([np.asarray(t["state"], dtype=np.float32) for t in extra_transitions], axis=0),
        "action": np.stack([np.asarray(t["action"], dtype=np.float32) for t in extra_transitions], axis=0),
        "reward": np.asarray([[float(t["reward"])] for t in extra_transitions], dtype=np.float32),
        "next_state": np.stack([np.asarray(t["next_state"], dtype=np.float32) for t in extra_transitions], axis=0),
        "terminated": np.asarray([[bool(t["terminated"])] for t in extra_transitions], dtype=np.bool_),
        "truncated": np.asarray([[bool(t["truncated"])] for t in extra_transitions], dtype=np.bool_),
    }
    if base_batch is None:
        return extra
    return {k: np.concatenate([base_batch[k], extra[k]], axis=0) for k in extra.keys()}


class RegretCurriculumHook:
    """挂接在 trainer.train(..., coevolution_hook=...) 的实验 2 协同进化控制器。"""

    def __init__(
        self,
        *,
        seed: int,
        f0_path: str | Path,
        d1_npz_path: str | Path,
        splits_json_path: str | Path,
        online_cfg: dict[str, Any],
        device: str | torch.device,
        expected_f0_sha256: str | None = None,
        trigger_steps_override: list[int] | None = None,
        window_sim_step_budget_override: int | None = None,
        targeted_budget_cap_override: int | None = None,
        max_updates_per_window_override: int | None = None,
        max_rollout_steps_per_leg_override: int | None = None,
    ) -> None:
        self.seed = int(seed)
        self.f0_path = Path(f0_path)
        self.d1_npz_path = Path(d1_npz_path)
        self.splits_json_path = Path(splits_json_path)
        self.online_cfg = copy.deepcopy(online_cfg)
        self.shared_cfg = dict(self.online_cfg["shared_online_capability"])
        self.exp2_cfg = dict(self.online_cfg["exp02_regret_curriculum"])
        self.device = device
        self.expected_f0_sha256 = expected_f0_sha256

        self.trigger_steps = [
            int(x)
            for x in (
                trigger_steps_override
                if trigger_steps_override is not None
                else self.shared_cfg["trigger_steps"]
            )
        ]
        self.window_sim_step_budget = int(
            window_sim_step_budget_override
            if window_sim_step_budget_override is not None
            else self.shared_cfg["window_sim_step_budget"]
        )
        self.max_seed_sim_steps = int(
            self.window_sim_step_budget * len(self.trigger_steps)
            if window_sim_step_budget_override is not None or trigger_steps_override is not None
            else self.shared_cfg["max_seed_sim_steps"]
        )
        self.targeted_budget_cap = int(
            targeted_budget_cap_override
            if targeted_budget_cap_override is not None
            else self.exp2_cfg["targeted_budget_cap"]
        )
        self.max_updates_per_window = (
            int(max_updates_per_window_override)
            if max_updates_per_window_override is not None
            else int(self.shared_cfg["max_updates_per_window"])
        )
        self.max_rollout_steps_per_leg = int(
            max_rollout_steps_per_leg_override
            if max_rollout_steps_per_leg_override is not None
            else self.shared_cfg["max_rollout_steps_per_leg"]
        )

        # ParallelVecEnv 决策快照采集参数（瓶颈点始终抓取，普通决策按步距抽样）
        self.capture_decision_snapshots = True
        self.snapshot_sample_every = int(self.shared_cfg.get("decision_snapshot_sample_every", 4))
        self.ordinary_snapshot_buffer_max = int(self.shared_cfg.get("ordinary_snapshot_buffer_max", 256))

        # 独立 RNG（严禁触碰主环境或 TD3 回放/探索 RNG）
        self._ordinary_rng = np.random.default_rng(int(self.shared_cfg["ordinary_sample_seed_base"]) + self.seed)
        self._curriculum_rng = np.random.default_rng(int(self.exp2_cfg["curriculum_rng_seed_base"]) + self.seed)

        # 运行期状态
        self.updater: OnlineCapabilityUpdater | None = None
        self._learning_reward_cfg: dict[str, Any] | None = None
        self._augment_reward: bool = False
        self._next_trigger_idx: int = 0
        self._next_decision_sample_id: int = 0
        self._ordinary_seen_in_window: int = 0

        self._window_regret_candidates: list[dict[str, Any]] = []
        self._window_ordinary_snapshots: list[dict[str, Any]] = []
        self._prev_window_failed_candidates: list[dict[str, Any]] = []
        self._prev_window_safe_candidates: list[dict[str, Any]] = []

        # 当前生效的定向课程样本池（严格仅保留到下一更新窗结束）
        self._active_targeted_transitions: list[dict[str, Any]] = []
        self._active_targeted_source_window: int = 0

        # 全局与窗口级统计
        self._total_sim_steps_used: int = 0
        self._total_targeted_sim_steps: int = 0
        self._total_retest_sim_steps: int = 0
        self._total_ordinary_sim_steps: int = 0
        self._total_window_wall_seconds: float = 0.0
        self._total_rollout_wall_seconds: float = 0.0
        self._total_cap_update_wall_seconds: float = 0.0

        self._td3_updates_total: int = 0
        self._td3_updates_with_curriculum: int = 0
        self._td3_updates_empty_curriculum: int = 0
        self._td3_targeted_samples_drawn: int = 0
        self._td3_total_batch_samples: int = 0

        # 当前窗口内的 TD3 采样增量统计（用于按窗报告实际课程采样比例）
        self._win_td3_updates: int = 0
        self._win_td3_targeted_samples: int = 0
        self._win_td3_total_samples: int = 0
        self._win_decision_events: int = 0
        self._win_regret_events: int = 0

        self._window_logs: list[dict[str, Any]] = []
        self._worker_stage_ack_log: list[dict[str, Any]] = []
        self._version_applied_log: list[dict[str, Any]] = []
        self._version_decision_counts: dict[int, int] = {}
        self._per_worker_version_decisions: dict[int, dict[int, int]] = {}
        self._num_envs: int = 0

    def on_training_start(
        self,
        *,
        start_step: int,
        run_dir: Path,
        agent: Any,
        encoder: Any,
        vec_env: Any,
        learning_reward_cfg: dict[str, Any] | None,
        augment_reward: bool,
    ) -> None:
        self._learning_reward_cfg = copy.deepcopy(learning_reward_cfg)
        self._augment_reward = bool(augment_reward)
        self._num_envs = int(vec_env.num_envs)
        for wid in range(self._num_envs):
            self._per_worker_version_decisions.setdefault(wid, {})
        cap_dir = Path(run_dir) / "online_capability"
        versions_dir = cap_dir / "versions"
        versions_dir.mkdir(parents=True, exist_ok=True)

        self.updater = OnlineCapabilityUpdater(
            f0_path=self.f0_path,
            d1_npz_path=self.d1_npz_path,
            splits_json_path=self.splits_json_path,
            online_cfg=self.online_cfg,
            seed=self.seed,
            device=self.device,
            versions_dir=versions_dir,
            expected_f0_sha256=self.expected_f0_sha256,
        )
        # 持久化本种子锚点划分清单（供跨实验 R/P 同种子锚点一致审计）
        atomic_write_json(cap_dir / "anchor_split_meta.json", self.updater.anchor_meta)

        # 将零初始化基线版本 v000 暂存给全部 worker，确保链路从 500k 起点即激活可核验
        assert self.updater.published_version_path is not None and self.updater.published_version_sha256 is not None
        acks = vec_env.stage_residual_version(
            self.updater.published_version_path,
            version_id=0,
            residual_sha256=self.updater.published_version_sha256,
        )
        if len(acks) != vec_env.num_envs:
            raise RuntimeError(f"v000 worker 确认回执数量异常：{len(acks)} != {vec_env.num_envs}")
        for ack in acks:
            ack_rec = dict(ack)
            ack_rec["staged_at_global_step"] = int(start_step)
            ack_rec["window_idx"] = 0
            self._worker_stage_ack_log.append(ack_rec)

        # 收集 reset 阶段的首批决策事件
        for ev in getattr(vec_env, "init_decision_events", ()) or ():
            if ev is not None:
                self._ingest_decision_event(ev, global_step=int(start_step))

    def _ingest_decision_event(self, ev: dict[str, Any], *, global_step: int) -> None:
        self._next_decision_sample_id += 1
        sample_id = int(self._next_decision_sample_id)
        self._win_decision_events += 1

        tr = ev.get("trace_item") or {}
        p_ver = int(tr.get("predictor_version", 0))
        wid = int(ev.get("worker_id", 0))
        dec_seq = int(ev.get("decision_seq", sample_id))
        self._version_decision_counts[p_ver] = self._version_decision_counts.get(p_ver, 0) + 1
        w_map = self._per_worker_version_decisions.setdefault(wid, {})
        w_map[p_ver] = w_map.get(p_ver, 0) + 1

        snap = ev.get("env_snapshot")
        if snap is None:
            return
        mother_ep_id = make_mother_episode_id(self.seed, wid, int(ev["episode_idx"]))
        visited = np.asarray(snap["visited"], dtype=np.int8)

        # 1) 规划遗憾瓶颈首跳筛选（严格对齐 §4.1）
        if bool(ev.get("is_regret_bottleneck", False)) and ("opt_first_hop" in tr) and ("chosen" in tr):
            orig_fh = int(tr["chosen"])
            opt_fh = int(tr["opt_first_hop"])
            regret = float(tr.get("regret", 0.0))
            min_reg = float(self.exp2_cfg.get("regret_min_threshold", 1e-6))
            bn_pcoll = None
            for bn in tr.get("bottlenecks") or ():
                if int(bn.get("from_wp", -999)) == -2 and int(bn.get("to_wp", -999)) == opt_fh:
                    bn_pcoll = float(bn.get("p_coll", 0.0))
                    break
            valid_targets = (
                orig_fh != opt_fh
                and 0 <= orig_fh < len(visited)
                and 0 <= opt_fh < len(visited)
                and int(visited[orig_fh]) == 0
                and int(visited[opt_fh]) == 0
            )
            if bn_pcoll is not None and valid_targets and math.isfinite(regret) and regret > min_reg:
                self._win_regret_events += 1
                cand = {
                    "sample_id": sample_id,
                    "decision_seq": dec_seq,
                    "global_step": int(global_step),
                    "worker_id": wid,
                    "episode_idx": int(ev["episode_idx"]),
                    "mother_episode_id": int(mother_ep_id),
                    "regret": float(regret),
                    "orig_first_hop": orig_fh,
                    "opt_first_hop": opt_fh,
                    "bottleneck_p_coll": float(bn_pcoll),
                    "predictor_version": p_ver,
                    "env_snapshot": snap,
                }
                self._window_regret_candidates.append(cand)
                max_keep = max(16, int(self.exp2_cfg.get("max_regret_candidates_per_window", 128)) * 2)
                if len(self._window_regret_candidates) > max_keep:
                    self._window_regret_candidates.sort(key=lambda c: (-float(c["regret"]), int(c["sample_id"])))
                    del self._window_regret_candidates[max_keep:]

        # 2) 普通决策快照水塘抽样：严格仅接收具备独立预设普通采样资格（ordinary_sample_eligible=True）的事件，
        #    因遗憾瓶颈额外抓取的快照绝不混入普通池，保证 R 与 P 共享完全一致的普通采样流。
        tgt_idx = int(ev.get("target_index", -1))
        valid_ord = (
            bool(ev.get("ordinary_sample_eligible", False))
            and ((tgt_idx == -1) or (0 <= tgt_idx < len(visited) and int(visited[tgt_idx]) == 0))
        )
        if valid_ord:
            self._ordinary_seen_in_window += 1
            ord_item = {
                "sample_id": sample_id,
                "decision_seq": dec_seq,
                "global_step": int(global_step),
                "worker_id": wid,
                "episode_idx": int(ev["episode_idx"]),
                "mother_episode_id": int(mother_ep_id),
                "target_index": tgt_idx,
                "predictor_version": p_ver,
                "env_snapshot": snap,
            }
            if len(self._window_ordinary_snapshots) < self.ordinary_snapshot_buffer_max:
                self._window_ordinary_snapshots.append(ord_item)
            else:
                j = int(self._ordinary_rng.integers(0, self._ordinary_seen_in_window))
                if j < self.ordinary_snapshot_buffer_max:
                    self._window_ordinary_snapshots[j] = ord_item

    def on_transition(
        self,
        *,
        global_step: int,
        worker_id: int,
        slot: int,
        generation: int,
        prev_state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
        truncated: bool,
        step_meta: dict[str, Any] | None,
        is_exploration_action: bool,
    ) -> None:
        if step_meta is None:
            return
        for ap in step_meta.get("version_applied_events") or ():
            ap_rec = dict(ap)
            ap_rec["applied_at_global_step"] = int(global_step)
            self._version_applied_log.append(ap_rec)
        dec_ev = step_meta.get("decision_event")
        if dec_ev is not None:
            self._ingest_decision_event(dec_ev, global_step=int(global_step))

    def should_run_window(self, step: int) -> bool:
        return (
            self._next_trigger_idx < len(self.trigger_steps)
            and int(step) >= int(self.trigger_steps[self._next_trigger_idx])
        )

    def _select_dedup_regret_candidates(self) -> list[dict[str, Any]]:
        """按整条路线遗憾降序去重（同母回合+同候选首跳保留最高遗憾，平局按 sample_id 升序）。"""
        ordered = sorted(
            self._window_regret_candidates,
            key=lambda c: (-float(c["regret"]), int(c["sample_id"])),
        )
        seen: set[tuple[int, int]] = set()
        deduped: list[dict[str, Any]] = []
        cap = int(self.exp2_cfg.get("max_regret_candidates_per_window", 128))
        for c in ordered:
            key = (int(c["mother_episode_id"]), int(c["opt_first_hop"]))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(c)
            if len(deduped) >= cap:
                break
        return deduped

    def on_window(
        self,
        *,
        step: int,
        agent: Any,
        vec_env: Any,
        encoder: Any,
        run_dir: Path,
    ) -> dict[str, Any]:
        assert self.updater is not None
        t_win0 = time.perf_counter()
        self._next_trigger_idx += 1
        win_idx = int(self._next_trigger_idx)

        rem_seed_budget = max(0, self.max_seed_sim_steps - self._total_sim_steps_used)
        win_budget = min(self.window_sim_step_budget, rem_seed_budget)
        targeted_budget = min(self.targeted_budget_cap, win_budget)

        # 记录上一窗（窗口 win_idx-1 结束后至本窗触发前）的实际课程采样比例
        prev_win_actual_ratio = (
            float(self._win_td3_targeted_samples / self._win_td3_total_samples)
            if self._win_td3_total_samples > 0
            else 0.0
        )
        prev_win_td3_stats = {
            "td3_updates_in_interval": int(self._win_td3_updates),
            "targeted_samples_drawn": int(self._win_td3_targeted_samples),
            "total_batch_samples": int(self._win_td3_total_samples),
            "actual_curriculum_sample_ratio": prev_win_actual_ratio,
        }
        self._win_td3_updates = 0
        self._win_td3_targeted_samples = 0
        self._win_td3_total_samples = 0

        t_roll0 = time.perf_counter()
        window_cap_records: list[dict[str, Any]] = []
        targeted_used = 0
        retest_used = 0
        ordinary_used = 0
        cur_pub_ver = int(self.updater.published_version_id)

        # --- Step A: 优先复测上窗失败样本 + 小规模诊断复测上窗安全样本（如实统计转好与转坏数） ---
        retest_failed_attempted = 0
        retest_turned_safe = 0
        retest_remained_failed = 0
        retest_failed_truncated = 0

        retest_safe_attempted = 0
        retest_turned_worse = 0
        retest_remained_safe = 0
        retest_safe_truncated = 0

        if bool(self.exp2_cfg.get("priority_retest_prev_failed", True)) and self._prev_window_failed_candidates:
            failed_cap = min(
                int(self.exp2_cfg.get("retest_failed_budget_cap", max(1, targeted_budget // 2))),
                targeted_budget,
            )
            for prev_c in self._prev_window_failed_candidates:
                if retest_used >= failed_cap or targeted_used >= targeted_budget:
                    break
                step_lim = min(failed_cap - retest_used, targeted_budget - targeted_used)
                res = rollout_deterministic_leg(
                    prev_c["env_snapshot"],
                    forced_target_index=int(prev_c["opt_first_hop"]),
                    agent=agent,
                    encoder=encoder,
                    step_budget=step_lim,
                    max_rollout_steps_per_leg=self.max_rollout_steps_per_leg,
                    learning_reward_cfg=self._learning_reward_cfg,
                    augment_reward=self._augment_reward,
                    collect_transitions=False,
                    mother_episode_id=int(prev_c["mother_episode_id"]),
                    seed=self.seed,
                    controller_step=int(step),
                    predictor_version=cur_pub_ver,
                    source_tag="retest_prev_failed",
                )
                used = int(res["sim_steps_used"])
                retest_used += used
                targeted_used += used
                retest_failed_attempted += 1
                if res["complete_for_capability"] and res["capability_record"] is not None:
                    window_cap_records.append(res["capability_record"])
                if res["outcome"] == "safe_reached":
                    retest_turned_safe += 1
                elif res["outcome"] in ("collided_or_damaged", "failed_timeout"):
                    retest_remained_failed += 1
                else:
                    retest_failed_truncated += 1

        # 小规模复测上窗安全候选以诚实统计转坏数（绝不挤占主定向预算）
        max_safe_retest = int(self.exp2_cfg.get("retest_safe_max_count", 2))
        safe_retest_budget_cap = int(self.exp2_cfg.get("retest_safe_budget_cap", 300))
        safe_retest_used = 0
        if max_safe_retest > 0 and self._prev_window_safe_candidates and targeted_used < targeted_budget:
            for prev_s in self._prev_window_safe_candidates[:max_safe_retest]:
                if safe_retest_used >= safe_retest_budget_cap or targeted_used >= targeted_budget:
                    break
                step_lim = min(safe_retest_budget_cap - safe_retest_used, targeted_budget - targeted_used)
                res = rollout_deterministic_leg(
                    prev_s["env_snapshot"],
                    forced_target_index=int(prev_s["opt_first_hop"]),
                    agent=agent,
                    encoder=encoder,
                    step_budget=step_lim,
                    max_rollout_steps_per_leg=self.max_rollout_steps_per_leg,
                    learning_reward_cfg=self._learning_reward_cfg,
                    augment_reward=self._augment_reward,
                    collect_transitions=False,
                    mother_episode_id=int(prev_s["mother_episode_id"]),
                    seed=self.seed,
                    controller_step=int(step),
                    predictor_version=cur_pub_ver,
                    source_tag="retest_prev_safe",
                )
                used = int(res["sim_steps_used"])
                safe_retest_used += used
                retest_used += used
                targeted_used += used
                retest_safe_attempted += 1
                if res["complete_for_capability"] and res["capability_record"] is not None:
                    window_cap_records.append(res["capability_record"])
                if res["outcome"] == "safe_reached":
                    retest_remained_safe += 1
                elif res["outcome"] in ("collided_or_damaged", "failed_timeout"):
                    retest_turned_worse += 1
                else:
                    retest_safe_truncated += 1

        # --- Step B: 本窗规划遗憾瓶颈首跳配对分叉（opt_first_hop vs orig_first_hop） ---
        dedup_cands = self._select_dedup_regret_candidates()
        # 同窗去重键：(mother_episode_id, decision_seq, target_index, controller_step)，避免普通段与原首跳重复实测/重复入集
        executed_leg_keys: set[tuple[int, int, int, int]] = set()
        pairs_attempted = 0
        valid_pairs = 0
        opt_safe_count = 0
        opt_failed_count = 0
        opt_truncated_count = 0
        orig_safe_count = 0
        orig_failed_count = 0
        new_targeted_transitions: list[dict[str, Any]] = []
        new_failed_candidates: list[dict[str, Any]] = []
        new_safe_candidates: list[dict[str, Any]] = []

        for cand in dedup_cands:
            rem_t = targeted_budget - targeted_used
            if rem_t < 2:
                break
            pairs_attempted += 1
            c_mep = int(cand["mother_episode_id"])
            c_dseq = int(cand.get("decision_seq", cand["sample_id"]))
            # 分叉 1：乐观瓶颈首跳（若失败则保留真实物理转移）
            executed_leg_keys.add((c_mep, c_dseq, int(cand["opt_first_hop"]), int(step)))
            res_opt = rollout_deterministic_leg(
                cand["env_snapshot"],
                forced_target_index=int(cand["opt_first_hop"]),
                agent=agent,
                encoder=encoder,
                step_budget=rem_t,
                max_rollout_steps_per_leg=self.max_rollout_steps_per_leg,
                learning_reward_cfg=self._learning_reward_cfg,
                augment_reward=self._augment_reward,
                collect_transitions=True,
                mother_episode_id=c_mep,
                seed=self.seed,
                controller_step=int(step),
                predictor_version=cur_pub_ver,
                source_tag="regret_opt_fork",
            )
            targeted_used += int(res_opt["sim_steps_used"])
            if res_opt["complete_for_capability"] and res_opt["capability_record"] is not None:
                window_cap_records.append(res_opt["capability_record"])

            # 分叉 2：同一决策快照上的原首跳（成对对照）
            rem_t2 = targeted_budget - targeted_used
            res_orig = None
            if rem_t2 >= 1:
                executed_leg_keys.add((c_mep, c_dseq, int(cand["orig_first_hop"]), int(step)))
                res_orig = rollout_deterministic_leg(
                    cand["env_snapshot"],
                    forced_target_index=int(cand["orig_first_hop"]),
                    agent=agent,
                    encoder=encoder,
                    step_budget=rem_t2,
                    max_rollout_steps_per_leg=self.max_rollout_steps_per_leg,
                    learning_reward_cfg=self._learning_reward_cfg,
                    augment_reward=self._augment_reward,
                    collect_transitions=False,
                    mother_episode_id=c_mep,
                    seed=self.seed,
                    controller_step=int(step),
                    predictor_version=cur_pub_ver,
                    source_tag="regret_orig_fork",
                )
                targeted_used += int(res_orig["sim_steps_used"])
                if res_orig["complete_for_capability"] and res_orig["capability_record"] is not None:
                    window_cap_records.append(res_orig["capability_record"])
                if res_orig["outcome"] == "safe_reached":
                    orig_safe_count += 1
                elif res_orig["outcome"] in ("collided_or_damaged", "failed_timeout"):
                    orig_failed_count += 1

            if (
                res_opt["complete_for_capability"]
                and res_orig is not None
                and res_orig["complete_for_capability"]
            ):
                valid_pairs += 1

            if res_opt["outcome"] == "safe_reached":
                opt_safe_count += 1
                new_safe_candidates.append(cand)
            elif res_opt["outcome"] in ("collided_or_damaged", "failed_timeout"):
                opt_failed_count += 1
                new_targeted_transitions.extend(res_opt["transitions"])
                new_failed_candidates.append(cand)
            else:
                opt_truncated_count += 1

        # --- Step C: 窗口余额走普通确定性航段（严守单窗 5,000 / 单种子 45,000 上限，且排除本窗已跑的同决策同目标原首跳） ---
        ordinary_budget = max(0, win_budget - targeted_used)
        ordinary_attempted = 0
        ordinary_complete = 0
        ordinary_truncated = 0
        ordinary_dedup_skipped = 0
        ord_pool = list(self._window_ordinary_snapshots)
        if ordinary_budget > 0 and ord_pool:
            ord_order = self._ordinary_rng.permutation(len(ord_pool)).tolist()
            for idx_o in ord_order:
                if ordinary_used >= ordinary_budget:
                    break
                item = ord_pool[idx_o]
                o_key = (
                    int(item["mother_episode_id"]),
                    int(item.get("decision_seq", item["sample_id"])),
                    int(item["target_index"]),
                    int(step),
                )
                if o_key in executed_leg_keys:
                    ordinary_dedup_skipped += 1
                    continue
                executed_leg_keys.add(o_key)
                res_o = rollout_deterministic_leg(
                    item["env_snapshot"],
                    forced_target_index=int(item["target_index"]),
                    agent=agent,
                    encoder=encoder,
                    step_budget=ordinary_budget - ordinary_used,
                    max_rollout_steps_per_leg=self.max_rollout_steps_per_leg,
                    learning_reward_cfg=self._learning_reward_cfg,
                    augment_reward=self._augment_reward,
                    collect_transitions=False,
                    mother_episode_id=int(item["mother_episode_id"]),
                    seed=self.seed,
                    controller_step=int(step),
                    predictor_version=cur_pub_ver,
                    source_tag="ordinary_leg",
                )
                ordinary_used += int(res_o["sim_steps_used"])
                ordinary_attempted += 1
                if res_o["complete_for_capability"] and res_o["capability_record"] is not None:
                    window_cap_records.append(res_o["capability_record"])
                    ordinary_complete += 1
                elif res_o["budget_truncated"]:
                    ordinary_truncated += 1

        win_sim_total = targeted_used + ordinary_used
        if win_sim_total > win_budget:
            raise RuntimeError(f"窗口仿真步超预算：{win_sim_total} > {win_budget}")
        self._total_sim_steps_used += win_sim_total
        self._total_targeted_sim_steps += targeted_used
        self._total_retest_sim_steps += retest_used
        self._total_ordinary_sim_steps += ordinary_used
        if self._total_sim_steps_used > self.max_seed_sim_steps:
            raise RuntimeError(
                f"种子总附加仿真步超上限：{self._total_sim_steps_used} > {self.max_seed_sim_steps}"
            )
        rollout_wall_s = float(time.perf_counter() - t_roll0)
        self._total_rollout_wall_seconds += rollout_wall_s

        # --- Step D: 窗口期满替换定向课程池（上窗样本严格过期） ---
        expired_targeted_count = len(self._active_targeted_transitions)
        self._active_targeted_transitions = new_targeted_transitions
        self._active_targeted_source_window = win_idx
        self._prev_window_failed_candidates = new_failed_candidates
        self._prev_window_safe_candidates = new_safe_candidates

        # 收集用于首跳变化诊断的决策快照（先取瓶颈，再补普通）
        flip_snaps = [c["env_snapshot"] for c in dedup_cands[:16]] + [
            o["env_snapshot"] for o in ord_pool[:16]
        ]

        # 清空当前窗口采样缓存
        raw_regret_count = len(self._window_regret_candidates)
        win_dec_events = int(self._win_decision_events)
        win_reg_events = int(self._win_regret_events)
        self._window_regret_candidates.clear()
        self._window_ordinary_snapshots.clear()
        self._ordinary_seen_in_window = 0
        self._win_decision_events = 0
        self._win_regret_events = 0

        # --- Step E: 共享在线残差更新 + worker 下一次选点原子切换与回执核验 ---
        t_upd0 = time.perf_counter()
        upd_report = self.updater.update_window(
            window_idx=win_idx,
            trigger_step=int(step),
            new_records=window_cap_records,
            decision_snapshots_for_flip=flip_snaps,
            max_updates_override=self.max_updates_per_window,
        )
        cap_update_wall_s = float(time.perf_counter() - t_upd0)
        self._total_cap_update_wall_seconds += cap_update_wall_s

        stage_acks: list[dict[str, Any]] = []
        if upd_report["accepted"]:
            acks = vec_env.stage_residual_version(
                upd_report["version_path"],
                version_id=int(upd_report["published_version_id"]),
                residual_sha256=str(upd_report["version_sha256"]),
            )
            if len(acks) != vec_env.num_envs:
                raise RuntimeError(f"worker 版本确认回执数量不匹配：{len(acks)} != {vec_env.num_envs}")
            for ack in acks:
                if int(ack["version_id"]) != int(upd_report["published_version_id"]) or ack[
                    "version_sha256"
                ] != str(upd_report["version_sha256"]):
                    raise RuntimeError(f"worker 版本确认回执校验失配：{ack}")
                ack_rec = dict(ack)
                ack_rec["staged_at_global_step"] = int(step)
                ack_rec["window_idx"] = int(win_idx)
                stage_acks.append(ack_rec)
                self._worker_stage_ack_log.append(ack_rec)

        win_wall_s = float(time.perf_counter() - t_win0)
        self._total_window_wall_seconds += win_wall_s

        opt_eval_completed = opt_safe_count + opt_failed_count
        cand_fail_rate = (float(opt_failed_count / opt_eval_completed) if opt_eval_completed > 0 else None)

        win_log = {
            "window_idx": int(win_idx),
            "trigger_step": int(step),
            "decision_events_in_window": win_dec_events,
            "regret_bottleneck_events_in_window": win_reg_events,
            "raw_regret_candidates": int(raw_regret_count),
            "dedup_regret_candidates": len(dedup_cands),
            "pairs_attempted": int(pairs_attempted),
            "valid_pairs": int(valid_pairs),
            "opt_safe_count": int(opt_safe_count),
            "opt_failed_count": int(opt_failed_count),
            "opt_budget_truncated_count": int(opt_truncated_count),
            "opt_first_hop_fail_rate": cand_fail_rate,
            "orig_safe_count": int(orig_safe_count),
            "orig_failed_count": int(orig_failed_count),
            "retest_failed_attempted": int(retest_failed_attempted),
            "retest_turned_safe": int(retest_turned_safe),
            "retest_remained_failed": int(retest_remained_failed),
            "retest_failed_truncated": int(retest_failed_truncated),
            "retest_safe_attempted": int(retest_safe_attempted),
            "retest_turned_worse": int(retest_turned_worse),
            "retest_remained_safe": int(retest_remained_safe),
            "retest_safe_truncated": int(retest_safe_truncated),
            "ordinary_attempted": int(ordinary_attempted),
            "ordinary_complete": int(ordinary_complete),
            "ordinary_truncated": int(ordinary_truncated),
            "ordinary_dedup_skipped": int(ordinary_dedup_skipped),
            "sim_steps": {
                "window_budget": int(win_budget),
                "targeted_budget_cap": int(targeted_budget),
                "targeted_used": int(targeted_used),
                "retest_used": int(retest_used),
                "ordinary_used": int(ordinary_used),
                "window_total_used": int(win_sim_total),
                "cumulative_seed_used": int(self._total_sim_steps_used),
            },
            "curriculum_pool": {
                "expired_prev_transitions": int(expired_targeted_count),
                "new_targeted_transitions": len(self._active_targeted_transitions),
                "prev_interval_td3_sampling": prev_win_td3_stats,
            },
            "capability_update": upd_report,
            "worker_stage_acks": stage_acks,
            "wall_seconds": {
                "rollout": rollout_wall_s,
                "capability_update": cap_update_wall_s,
                "window_total": win_wall_s,
            },
        }
        self._window_logs.append(win_log)
        atomic_write_json(
            Path(run_dir) / "online_capability" / f"window_{win_idx:02d}_step_{int(step):09d}.json",
            win_log,
        )
        print(
            f"[Exp02 s={self.seed} win={win_idx} step={step}] "
            f"cands={len(dedup_cands)} pairs={valid_pairs}/{pairs_attempted} "
            f"opt_fail={opt_failed_count} retest(+/-)={retest_turned_safe}/{retest_turned_worse} "
            f"sim={win_sim_total}/{win_budget} targ_trans={len(self._active_targeted_transitions)} "
            f"cap={'ACC' if upd_report['accepted'] else 'REJ:' + str(upd_report['reject_reason'])} "
            f"v={upd_report['published_version_id']} p95={upd_report['p95_delta_ucb']}",
            flush=True,
        )
        return win_log

    def update_agent(self, agent: Any, *, current_step: int) -> dict[str, Any]:
        """执行一次 TD3 更新：保持总批量 512 与物理奖励，定向样本至多替换 10%（<=51 条），空池退化为均匀采样。"""
        batch_size = int(agent.config["batch_size"])
        if agent.buffer is None or len(agent.buffer) < batch_size:
            return {}
        self._td3_updates_total += 1
        self._win_td3_updates += 1
        self._td3_total_batch_samples += batch_size
        self._win_td3_total_samples += batch_size

        if not self._active_targeted_transitions:
            self._td3_updates_empty_curriculum += 1
            return agent.update()

        frac_cap = int(math.floor(batch_size * float(self.exp2_cfg["targeted_batch_fraction"])))
        hard_cap = int(self.exp2_cfg.get("max_targeted_per_512_batch", frac_cap))
        max_targ = min(frac_cap, hard_cap)
        n_pool = len(self._active_targeted_transitions)
        k_targ = min(max_targ, n_pool)
        if k_targ <= 0:
            self._td3_updates_empty_curriculum += 1
            return agent.update()

        k_base = batch_size - k_targ
        base_batch = agent.buffer.sample(k_base) if k_base > 0 else None
        pick_idx = self._curriculum_rng.choice(n_pool, size=k_targ, replace=False)
        picked = [self._active_targeted_transitions[int(i)] for i in pick_idx.tolist()]
        mixed_batch = _concat_transitions(base_batch, picked)

        self._td3_updates_with_curriculum += 1
        self._td3_targeted_samples_drawn += k_targ
        self._win_td3_targeted_samples += k_targ
        return agent.update_from_batch(mixed_batch)

    def validation_decision_config(self, base_val_dec: dict[str, Any] | None) -> dict[str, Any] | None:
        if base_val_dec is None or self.updater is None or self.updater.published_version_path is None:
            return None
        cfg = copy.deepcopy(base_val_dec)
        cfg["online_residual_path"] = str(self.updater.published_version_path)
        cfg["record_regret"] = False
        return cfg

    def save_snapshot_extras(self, out_dir: Path, *, step: int) -> dict[str, Any]:
        """在 50k 诊断快照中原子落盘残差头、优化器、版本、窗口样本与定向池状态。"""
        out_dir.mkdir(parents=True, exist_ok=True)
        upd_info = self.updater.save_state(out_dir / "updater_state.pt") if self.updater is not None else None
        curr_payload = {
            "schema_version": 1,
            "step": int(step),
            "seed": int(self.seed),
            "next_trigger_idx": int(self._next_trigger_idx),
            "active_targeted_source_window": int(self._active_targeted_source_window),
            "active_targeted_transitions": self._active_targeted_transitions,
            "ordinary_rng_state": copy.deepcopy(self._ordinary_rng.bit_generator.state),
            "curriculum_rng_state": copy.deepcopy(self._curriculum_rng.bit_generator.state),
            "counters": {
                "total_sim_steps_used": int(self._total_sim_steps_used),
                "total_targeted_sim_steps": int(self._total_targeted_sim_steps),
                "total_retest_sim_steps": int(self._total_retest_sim_steps),
                "total_ordinary_sim_steps": int(self._total_ordinary_sim_steps),
                "td3_updates_total": int(self._td3_updates_total),
                "td3_updates_with_curriculum": int(self._td3_updates_with_curriculum),
                "td3_updates_empty_curriculum": int(self._td3_updates_empty_curriculum),
                "td3_targeted_samples_drawn": int(self._td3_targeted_samples_drawn),
            },
            "window_logs": copy.deepcopy(self._window_logs),
            "worker_stage_ack_log": copy.deepcopy(self._worker_stage_ack_log),
            "version_applied_log": copy.deepcopy(self._version_applied_log),
        }
        curr_path = out_dir / "curriculum_state.pt"
        _atomic_torch_save(curr_payload, curr_path)
        meta = {
            "step": int(step),
            "updater": upd_info,
            "curriculum_state_file": curr_path.name,
            "curriculum_state_sha256": sha256_file(curr_path),
            "active_targeted_transitions_count": len(self._active_targeted_transitions),
            "total_sim_steps_used": int(self._total_sim_steps_used),
        }
        atomic_write_json(out_dir / "coevolution_snapshot_meta.json", meta)
        return meta

    def on_training_end(self, *, step: int, run_dir: Path) -> None:
        cap_dir = Path(run_dir) / "online_capability"
        cap_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(cap_dir / "worker_version_acks.json", self._worker_stage_ack_log)
        atomic_write_json(cap_dir / "worker_version_applied.json", self._version_applied_log)
        atomic_write_json(cap_dir / "exp02_window_logs.json", self._window_logs)
        atomic_write_json(cap_dir / "coevolution_final_summary.json", self.summary())

    def summary(self) -> dict[str, Any]:
        upd_sum = self.updater.summary() if self.updater is not None else {}
        final_interval_ratio = (
            float(self._win_td3_targeted_samples / self._win_td3_total_samples)
            if self._win_td3_total_samples > 0
            else 0.0
        )
        overall_ratio = (
            float(self._td3_targeted_samples_drawn / self._td3_total_batch_samples)
            if self._td3_total_batch_samples > 0
            else 0.0
        )

        # 按 §3.6 逐 worker 核对版本暂存回执、真实生效事件（匹配 SHA256）与决策计数，明确区分“已发布”与“已生效”
        ver_history = list(upd_sum.get("version_history") or [])
        pub_by_id: dict[int, dict[str, Any]] = {int(v["version_id"]): v for v in ver_history}
        published_versions = sorted(pub_by_id.keys())
        expected_wids = list(range(int(self._num_envs))) if int(self._num_envs) > 0 else sorted(
            {int(e.get("worker_id", 0)) for e in self._worker_stage_ack_log}
            | {int(e.get("worker_id", 0)) for e in self._version_applied_log}
            | set(self._per_worker_version_decisions.keys())
        )

        staged_by_worker: dict[int, dict[int, str]] = {w: {} for w in expected_wids}
        for ack in self._worker_stage_ack_log:
            wid = int(ack.get("worker_id", -1))
            vid = int(ack.get("version_id", -1))
            sha = str(ack.get("version_sha256") or "")
            staged_by_worker.setdefault(wid, {})[vid] = sha

        applied_by_worker: dict[int, dict[int, str]] = {w: {} for w in expected_wids}
        for ap in self._version_applied_log:
            wid = int(ap.get("worker_id", -1))
            vid = int(ap.get("version_id", -1))
            sha = str(ap.get("version_sha256") or "")
            if vid in pub_by_id and sha == str(pub_by_id[vid]["version_sha256"]):
                applied_by_worker.setdefault(wid, {})[vid] = sha

        missing_stage_ack_by_ver: dict[str, list[int]] = {}
        missing_applied_by_ver: dict[str, list[int]] = {}
        applied_worker_count_by_ver: dict[str, int] = {}
        for vid in published_versions:
            exp_sha = str(pub_by_id[vid]["version_sha256"])
            miss_stage = [w for w in expected_wids if staged_by_worker.get(w, {}).get(vid) != exp_sha]
            miss_apply = [w for w in expected_wids if applied_by_worker.get(w, {}).get(vid) != exp_sha]
            applied_worker_count_by_ver[str(vid)] = len(expected_wids) - len(miss_apply)
            if miss_stage:
                missing_stage_ack_by_ver[str(vid)] = miss_stage
            if miss_apply:
                missing_applied_by_ver[str(vid)] = miss_apply

        applied_versions = sorted(
            {vid for w_dict in applied_by_worker.values() for vid in w_dict.keys()}
        )
        per_worker_report = {
            str(w): {
                "staged_versions": {str(k): v for k, v in sorted(staged_by_worker.get(w, {}).items())},
                "applied_versions": {str(k): v for k, v in sorted(applied_by_worker.get(w, {}).items())},
                "decision_counts_by_version": {
                    str(k): int(v) for k, v in sorted(self._per_worker_version_decisions.get(w, {}).items())
                },
            }
            for w in expected_wids
        }

        last_pub_id = int(self.updater.published_version_id) if self.updater is not None else 0
        last_pub_info = pub_by_id.get(last_pub_id)
        last_published_version = {
            "version_id": last_pub_id,
            "version_path": str(last_pub_info["version_path"]) if last_pub_info else None,
            "version_relpath": (
                f"online_capability/versions/{Path(last_pub_info['version_path']).name}"
                if last_pub_info
                else None
            ),
            "version_sha256": str(last_pub_info["version_sha256"]) if last_pub_info else None,
        }

        # 最后真实生效版本：取在至少一个 worker 上校验 SHA256 后实际生效的最高版本（否则回退至 v000）
        applied_nonzero = [v for v in applied_versions if v > 0 and v in pub_by_id]
        if applied_nonzero:
            last_app_id = max(applied_nonzero)
        elif 0 in pub_by_id:
            last_app_id = 0
        else:
            last_app_id = last_pub_id
        last_app_info = pub_by_id.get(last_app_id)
        last_applied_version = {
            "version_id": int(last_app_id),
            "version_path": str(last_app_info["version_path"]) if last_app_info else None,
            "version_relpath": (
                f"online_capability/versions/{Path(last_app_info['version_path']).name}"
                if last_app_info
                else None
            ),
            "version_sha256": str(last_app_info["version_sha256"]) if last_app_info else None,
            "applied_worker_count": int(applied_worker_count_by_ver.get(str(last_app_id), 0)),
            "expected_worker_count": len(expected_wids),
        }

        expected_windows = len(self.trigger_steps)
        windows_executed = len(self._window_logs)
        activation_warnings: list[str] = []
        if windows_executed != expected_windows:
            activation_warnings.append(f"windows_executed_mismatch:{windows_executed}!={expected_windows}")
        if missing_stage_ack_by_ver:
            activation_warnings.append("missing_worker_stage_ack")
        if missing_applied_by_ver:
            activation_warnings.append("missing_worker_version_apply")
        if last_applied_version["version_id"] != last_published_version["version_id"]:
            activation_warnings.append("last_published_version_not_applied")
        if last_published_version["version_id"] == 0:
            activation_warnings.append("model_never_changed_from_v0")
        if self._td3_targeted_samples_drawn == 0:
            activation_warnings.append("zero_curriculum_feedback_sampled")

        return {
            "experiment": "exp02_regret_curriculum",
            "seed": int(self.seed),
            "trigger_steps": list(self.trigger_steps),
            "expected_windows": int(expected_windows),
            "windows_executed": int(windows_executed),
            "sim_steps": {
                "max_seed_budget": int(self.max_seed_sim_steps),
                "total_used": int(self._total_sim_steps_used),
                "targeted_used": int(self._total_targeted_sim_steps),
                "retest_used": int(self._total_retest_sim_steps),
                "ordinary_used": int(self._total_ordinary_sim_steps),
            },
            "td3_curriculum_sampling": {
                "td3_updates_total": int(self._td3_updates_total),
                "td3_updates_with_curriculum": int(self._td3_updates_with_curriculum),
                "td3_updates_empty_curriculum": int(self._td3_updates_empty_curriculum),
                "td3_targeted_samples_drawn": int(self._td3_targeted_samples_drawn),
                "td3_total_batch_samples": int(self._td3_total_batch_samples),
                "overall_curriculum_sample_ratio": overall_ratio,
                "final_interval_curriculum_sample_ratio": final_interval_ratio,
            },
            "activation_diagnostics": {
                "expected_num_envs": len(expected_wids),
                "expected_windows": int(expected_windows),
                "windows_executed": int(windows_executed),
                "windows_complete": bool(windows_executed == expected_windows),
                "published_versions": published_versions,
                "applied_versions": applied_versions,
                "applied_worker_count_by_version": applied_worker_count_by_ver,
                "missing_stage_ack_by_version": missing_stage_ack_by_ver,
                "missing_applied_by_version": missing_applied_by_ver,
                "per_worker": per_worker_report,
                "version_decision_counts": {str(k): int(v) for k, v in sorted(self._version_decision_counts.items())},
                "worker_stage_ack_count": len(self._worker_stage_ack_log),
                "worker_version_applied_count": len(self._version_applied_log),
                "model_changed_from_v0": bool(last_pub_id > 0),
                "curriculum_feedback_sampled": bool(self._td3_targeted_samples_drawn > 0),
                "all_workers_staged_all_published": not bool(missing_stage_ack_by_ver),
                "all_workers_applied_all_published": not bool(missing_applied_by_ver),
                "last_published_matches_last_applied": bool(
                    last_applied_version["version_id"] == last_published_version["version_id"]
                ),
                "has_activation_or_impl_warning": bool(activation_warnings),
                "activation_warnings": activation_warnings,
            },
            "wall_seconds": {
                "rollout_total": float(self._total_rollout_wall_seconds),
                "capability_update_total": float(self._total_cap_update_wall_seconds),
                "windows_total": float(self._total_window_wall_seconds),
            },
            "updater": upd_sum,
            "last_published_version": last_published_version,
            "last_applied_version": last_applied_version,
            # 部署臂 Arm R 使用训练中最后真实生效的能力版本（保留键名 last_active_version 兼容消费方）
            "last_active_version": copy.deepcopy(last_applied_version),
            "window_logs_summary": [
                {
                    "window_idx": w["window_idx"],
                    "trigger_step": w["trigger_step"],
                    "dedup_regret_candidates": w["dedup_regret_candidates"],
                    "pairs_attempted": w["pairs_attempted"],
                    "valid_pairs": w["valid_pairs"],
                    "opt_failed_count": w["opt_failed_count"],
                    "opt_first_hop_fail_rate": w["opt_first_hop_fail_rate"],
                    "retest_turned_safe": w["retest_turned_safe"],
                    "retest_turned_worse": w["retest_turned_worse"],
                    "ordinary_dedup_skipped": w.get("ordinary_dedup_skipped", 0),
                    "sim_steps_used": w["sim_steps"]["window_total_used"],
                    "new_targeted_transitions": w["curriculum_pool"]["new_targeted_transitions"],
                    "accepted": w["capability_update"]["accepted"],
                    "reject_reason": w["capability_update"]["reject_reason"],
                    "published_version_id": w["capability_update"]["published_version_id"],
                    "p95_delta_ucb": w["capability_update"]["p95_delta_ucb"],
                    "first_hop_flip_rate": w["capability_update"]["first_hop_flip"]["flip_rate"],
                }
                for w in self._window_logs
            ],
        }
