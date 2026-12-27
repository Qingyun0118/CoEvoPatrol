"""实验 3（exp/03-error-replay）：预测漏报驱动的有界优先经验回放 + 共享在线残差能力更新 Hook。

严格对齐 experiments/CoEvoLoopExperiments.md §3、§5：
  1. 与实验 2 共享完全一致的冻结 F0 有界在线残差更新引擎、固定锚点开发子集（同种子同编号同哈希）
     与预设普通决策采样流（ordinary_sample_eligible=True、同 ordinary_sample_seed_base）；
  2. 不执行任何规划遗憾筛选、不运行配对分叉、不运行额外困难场景仿真（record_regret=False）；
     单窗全部 5,000 附加仿真步（每种子至多 45,000 步）均用于普通确定性航段实测；
  3. 仅在首跳下发时满足风险与损耗可行门控（feasible=True，由 p_coll_ucb <= 0.25 与损耗余量判定）、
     且同一目标航段实测发生碰撞或新增损耗时触发入队；高估风险但无事故的航段绝不入队；
     主训练中的探索动作单独标记，仅可进入 TD3 经验回放优先索引，绝不混入确定性能力监督，也不作为部署误报率估计；
  4. 以首次事件步为中心保留事件步及同一航段之前最多 15 步（至多 16 条转移，绝不跨航段、跨 reset 或重复提权），
     按碰撞/事故指示量与预测碰撞均值（p_coll_mean）的正残差加权，损耗增量用于打破并列；
  5. 有界优先索引绑定 (worker_id, episode_idx, target_index, seq_in_leg, slot, slot_generation)：
     每种子至多 10,000 条唯一转移（超出按 FIFO 淘汰最早条目），50,000 主训练步后过期，
     回放槽被覆盖（slot_generation 不符）即失效；每批按残差加权无放回抽至多 51 条（<= floor(batch*0.10)），
     余量通过 ReplayBuffer.sample_excluding 均匀补齐并严格排除本批已选槽位；空池恢复原 agent.update()；
     严格保持 512 批量、487,500 次 Critic 更新，物理奖励、终止掩码与 TD3 损失公式均不改动；
  6. 按窗与末点完整记录漏报数、有效池大小、过期/覆盖/容量淘汰数、实际采样占比、重复使用次数、
     每 worker 版本暂存与生效日志以及额外时间/存储/仿真开销。
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from experiments.coevo_benchmark.input_migration import atomic_write_json, sha256_file
from experiments.coevo_benchmark.policy_conditioning import PolicyProbes
from experiments.coevo_benchmark.online_capability import (
    OnlineCapabilityUpdater,
    _atomic_torch_save,
    make_mother_episode_id,
    rollout_deterministic_leg,
)


def _concat_batches(
    base_batch: dict[str, np.ndarray] | None,
    prio_batch: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    if base_batch is None:
        return prio_batch
    return {k: np.concatenate([base_batch[k], prio_batch[k]], axis=0) for k in prio_batch.keys()}


class ErrorReplayHook:
    """挂接在 trainer.train(..., coevolution_hook=...) 的实验 3 协同进化控制器。"""

    def __init__(
        self,
        *,
        seed: int,
        f0_path: str | Path,
        d1_npz_path: str | Path,
        splits_json_path: str | Path,
        online_cfg: dict[str, Any],
        device: str | Any,
        expected_f0_sha256: str | None = None,
        trigger_steps_override: list[int] | None = None,
        window_sim_step_budget_override: int | None = None,
        max_updates_per_window_override: int | None = None,
        max_rollout_steps_per_leg_override: int | None = None,
        max_index_entries_override: int | None = None,
        expiry_main_steps_override: int | None = None,
        pre_event_context_steps_override: int | None = None,
        snapshot_sample_every_override: int | None = None,
        policy_conditioned: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.policy_conditioned = policy_conditioned
        self.f0_path = Path(f0_path)
        self.d1_npz_path = Path(d1_npz_path)
        self.splits_json_path = Path(splits_json_path)
        self.online_cfg = copy.deepcopy(online_cfg)
        self.shared_cfg = dict(self.online_cfg["shared_online_capability"])
        self.exp3_cfg = dict(self.online_cfg["exp03_error_replay"])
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

        # 实验 3 有界优先索引参数
        self.max_index_entries = int(
            max_index_entries_override
            if max_index_entries_override is not None
            else self.exp3_cfg["max_index_entries"]
        )
        self.expiry_main_steps = int(
            expiry_main_steps_override
            if expiry_main_steps_override is not None
            else self.exp3_cfg["expiry_main_steps"]
        )
        self.pre_event_context_steps = int(
            pre_event_context_steps_override
            if pre_event_context_steps_override is not None
            else self.exp3_cfg["pre_event_context_steps"]
        )
        self.priority_batch_fraction = float(self.exp3_cfg["priority_batch_fraction"])
        self.max_priority_per_512_batch = int(self.exp3_cfg["max_priority_per_512_batch"])
        if self.max_index_entries <= 0:
            raise ValueError("max_index_entries 必须为正整数")
        if self.pre_event_context_steps < 0:
            raise ValueError("pre_event_context_steps 必须为非负整数")

        # 与实验 2 共享完全一致的普通决策快照预设采样步距与水塘容量
        self.capture_decision_snapshots = True
        self.snapshot_sample_every = int(
            snapshot_sample_every_override
            if snapshot_sample_every_override is not None
            else self.shared_cfg.get("decision_snapshot_sample_every", 4)
        )
        self.ordinary_snapshot_buffer_max = int(self.shared_cfg.get("ordinary_snapshot_buffer_max", 256))

        # 独立 RNG（普通流与实验 2 同种子；优先回放流完全独立，不触碰主环境/TD3 RNG）
        self._ordinary_rng = np.random.default_rng(int(self.shared_cfg["ordinary_sample_seed_base"]) + self.seed)
        self._priority_rng = np.random.default_rng(int(self.exp3_cfg["priority_rng_seed_base"]) + self.seed)

        # 紧凑数组化有界优先索引（保持精确 FIFO 插入顺序，支持 250k 次快速向量校验与采样）
        cap = self.max_index_entries
        self._arr_slots = np.empty((cap,), dtype=np.int64)
        self._arr_gens = np.empty((cap,), dtype=np.int64)
        self._arr_created_step = np.empty((cap,), dtype=np.int64)
        self._arr_weights = np.empty((cap,), dtype=np.float64)
        self._arr_reuse_counts = np.zeros((cap,), dtype=np.int64)
        self._entries: list[dict[str, Any]] = []
        self._n_active: int = 0
        self._key_to_pos: dict[tuple[int, int, int, int, int, int], int] = {}
        self._slot_to_pos: dict[int, int] = {}
        self._probs_cache: np.ndarray | None = None
        self._cdf_cache: np.ndarray | None = None
        self._max_prob_cache: float = 1.0

        # 每 worker 当前活跃航段的转移元数据（仅限本航段，结束/reset 立即清空，严禁跨航段/跨 reset）
        self._worker_active_legs: dict[int, list[dict[str, Any]]] = {}
        self._worker_active_leg_id: dict[int, tuple[int, int]] = {}

        # 运行期状态
        self.updater: OnlineCapabilityUpdater | None = None
        self._buffer_ref: Any = None
        self._learning_reward_cfg: dict[str, Any] | None = None
        self._augment_reward: bool = False
        self._next_trigger_idx: int = 0
        self._next_decision_sample_id: int = 0
        self._ordinary_seen_in_window: int = 0
        self._window_ordinary_snapshots: list[dict[str, Any]] = []

        # 全局与窗口开销/机制统计
        self._total_sim_steps_used: int = 0
        self._total_ordinary_sim_steps: int = 0
        self._total_window_wall_seconds: float = 0.0
        self._total_rollout_wall_seconds: float = 0.0
        self._total_cap_update_wall_seconds: float = 0.0
        self._priority_index_wall_seconds: float = 0.0

        # 探索动作与航段漏报统计（训练期含探索噪声，单列且绝不冒充部署误报率）
        self._transitions_observed_total: int = 0
        self._transitions_exploration_total: int = 0
        self._transitions_deterministic_total: int = 0

        self._legs_completed_total: int = 0
        self._legs_matched_pred_total: int = 0
        self._legs_unmatched_pred_total: int = 0
        self._train_leg_confusion_total = {
            "miss_feasible_accident": 0,       # 发令可行却碰撞/增损 -> 唯一触发入队
            "safe_feasible_no_accident": 0,    # 发令可行且安全
            "predicted_risky_accident": 0,     # 发令不可行且碰撞/增损
            "overestimated_risky_safe": 0,     # 高估风险但无事故 -> 绝不入队
        }
        self._miss_without_step_event_anomaly: int = 0

        self._total_enqueued_transitions: int = 0
        self._total_enqueued_exploration_transitions: int = 0
        self._total_duplicate_promote_skipped: int = 0
        self._total_invalidated_expired: int = 0
        self._total_invalidated_overwritten: int = 0
        self._total_evicted_capacity_fifo: int = 0
        self._max_pool_size_overall: int = 0
        self._total_entry_reuses: int = 0
        self._max_entry_reuse_overall: int = 0

        # TD3 批量采样统计
        self._td3_updates_total: int = 0
        self._td3_updates_with_priority: int = 0
        self._td3_updates_empty_priority: int = 0
        self._td3_priority_samples_drawn: int = 0
        self._td3_total_batch_samples: int = 0

        # 窗口内增量计数
        self._reset_window_counters()

        # 日志与 worker 版本追踪
        self._window_logs: list[dict[str, Any]] = []
        self._worker_stage_ack_log: list[dict[str, Any]] = []
        self._version_applied_log: list[dict[str, Any]] = []
        self._version_decision_counts: dict[int, int] = {}
        self._per_worker_version_decisions: dict[int, dict[int, int]] = {}
        self._num_envs: int = 0

    def _reset_window_counters(self) -> None:
        self._win_td3_updates: int = 0
        self._win_td3_updates_with_priority: int = 0
        self._win_td3_updates_empty_priority: int = 0
        self._win_td3_priority_samples: int = 0
        self._win_td3_total_samples: int = 0
        self._win_decision_events: int = 0
        self._win_legs_matched: int = 0
        self._win_legs_unmatched: int = 0
        self._win_misses: int = 0
        self._win_overestimated_safe: int = 0
        self._win_enqueued_transitions: int = 0
        self._win_duplicate_promote_skipped: int = 0
        self._win_invalidated_expired: int = 0
        self._win_invalidated_overwritten: int = 0
        self._win_evicted_capacity_fifo: int = 0
        self._win_max_pool_size: int = int(self._n_active)
        self._win_entry_reuses: int = 0

    def _invalidate_sampling_cache(self) -> None:
        self._probs_cache = None
        self._cdf_cache = None
        self._max_prob_cache = 1.0

    def _rebuild_lookup_maps(self) -> None:
        self._key_to_pos.clear()
        self._slot_to_pos.clear()
        for pos in range(self._n_active):
            ent = self._entries[pos]
            self._key_to_pos[ent["key"]] = pos
            self._slot_to_pos[int(ent["slot"])] = pos

    def _remove_single_pos(self, pos: int, reason: str) -> None:
        """从紧凑有界索引删除单条条目，保持 FIFO 插入顺序不变。"""
        n = self._n_active
        if pos < 0 or pos >= n:
            return
        last = n - 1
        if pos < last:
            self._arr_slots[pos:last] = self._arr_slots[pos + 1 : n]
            self._arr_gens[pos:last] = self._arr_gens[pos + 1 : n]
            self._arr_created_step[pos:last] = self._arr_created_step[pos + 1 : n]
            self._arr_weights[pos:last] = self._arr_weights[pos + 1 : n]
            self._arr_reuse_counts[pos:last] = self._arr_reuse_counts[pos + 1 : n]
        del self._entries[pos]
        self._n_active = last
        self._rebuild_lookup_maps()
        self._invalidate_sampling_cache()

        if reason == "overwritten":
            self._total_invalidated_overwritten += 1
            self._win_invalidated_overwritten += 1
        elif reason == "expired":
            self._total_invalidated_expired += 1
            self._win_invalidated_expired += 1
        elif reason == "fifo":
            self._total_evicted_capacity_fifo += 1
            self._win_evicted_capacity_fifo += 1

    def validate_and_prune(self, buffer: Any, current_step: int) -> int:
        """向量化校验全部优先索引条目的槽位代数（覆盖失效）与 50k 主步有效期（过期失效）。"""
        n = self._n_active
        if n == 0:
            return 0
        if buffer is None:
            return n
        slots = self._arr_slots[:n]
        gens = self._arr_gens[:n]
        csteps = self._arr_created_step[:n]
        buf_size = int(buffer.size)

        in_bounds = (slots >= 0) & (slots < buf_size)
        safe_slots = np.where(in_bounds, slots, 0)
        gen_match = in_bounds & (buffer.slot_generation[safe_slots] == gens)
        overwritten_mask = ~gen_match
        if self.expiry_main_steps > 0:
            expired_mask = gen_match & ((int(current_step) - csteps) >= self.expiry_main_steps)
        else:
            expired_mask = np.zeros((n,), dtype=np.bool_)
        alive_mask = ~(overwritten_mask | expired_mask)
        if bool(np.all(alive_mask)):
            return n

        n_over = int(np.sum(overwritten_mask))
        n_exp = int(np.sum(expired_mask))
        self._total_invalidated_overwritten += n_over
        self._win_invalidated_overwritten += n_over
        self._total_invalidated_expired += n_exp
        self._win_invalidated_expired += n_exp

        keep_idx = np.flatnonzero(alive_mask)
        new_n = int(len(keep_idx))
        if new_n > 0:
            self._arr_slots[:new_n] = slots[keep_idx]
            self._arr_gens[:new_n] = gens[keep_idx]
            self._arr_created_step[:new_n] = csteps[keep_idx]
            self._arr_weights[:new_n] = self._arr_weights[:n][keep_idx]
            self._arr_reuse_counts[:new_n] = self._arr_reuse_counts[:n][keep_idx]
            self._entries = [self._entries[int(i)] for i in keep_idx.tolist()]
        else:
            self._entries = []
        self._n_active = new_n
        self._rebuild_lookup_maps()
        self._invalidate_sampling_cache()
        return new_n

    @property
    def valid_pool_size(self) -> int:
        return int(self._n_active)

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
        self._buffer_ref = agent.buffer
        self._learning_reward_cfg = copy.deepcopy(learning_reward_cfg)
        self._augment_reward = bool(augment_reward)
        self._num_envs = int(vec_env.num_envs)
        for wid in range(self._num_envs):
            self._per_worker_version_decisions.setdefault(wid, {})
            self._worker_active_legs.setdefault(wid, [])

        cap_dir = Path(run_dir) / "online_capability"
        versions_dir = cap_dir / "versions"
        versions_dir.mkdir(parents=True, exist_ok=True)

        probes = None
        if self.policy_conditioned:
            probes = PolicyProbes.from_agent(agent, self.seed, start_step)
            _atomic_torch_save(probes.payload(), cap_dir / "policy_probes.pt")
        self.updater = OnlineCapabilityUpdater(
            probes=probes,
            f0_path=self.f0_path,
            d1_npz_path=self.d1_npz_path,
            splits_json_path=self.splits_json_path,
            online_cfg=self.online_cfg,
            seed=self.seed,
            device=self.device,
            versions_dir=versions_dir,
            expected_f0_sha256=self.expected_f0_sha256,
        )
        atomic_write_json(cap_dir / "anchor_split_meta.json", self.updater.anchor_meta)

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

        # 严格仅接收预设普通采样流（ordinary_sample_eligible=True），绝不执行遗憾筛选或分叉
        snap = ev.get("env_snapshot")
        if snap is None or not bool(ev.get("ordinary_sample_eligible", False)):
            return
        visited = np.asarray(snap["visited"], dtype=np.int8)
        tgt_idx = int(ev.get("target_index", -1))
        valid_ord = (tgt_idx == -1) or (0 <= tgt_idx < len(visited) and int(visited[tgt_idx]) == 0)
        if not valid_ord:
            return

        mother_ep_id = make_mother_episode_id(self.seed, wid, int(ev["episode_idx"]))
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

    def _enqueue_miss_leg(
        self,
        *,
        leg_ev: dict[str, Any],
        leg_transitions: list[dict[str, Any]],
        enqueued_step: int,
    ) -> int:
        """按 §5.2–5.3 校验漏报条件并将首次事件及同航段之前至多 15 步写入有界优先索引。"""
        self._legs_completed_total += 1
        pred = leg_ev.get("started_with_pred")
        leg_wid = int(leg_ev["worker_id"])
        leg_ep = int(leg_ev["episode_idx"])
        leg_tgt = int(leg_ev["target_index"])

        # §5.1：仅在同一目标航段结束后匹配发令前预测快照
        if (
            not isinstance(pred, dict)
            or leg_tgt < 0
            or int(pred.get("target_index", -999)) != leg_tgt
            or ("p_coll_mean" not in pred)
            or ("p_coll_ucb" not in pred)
            or ("feasible" not in pred)
        ):
            self._legs_unmatched_pred_total += 1
            self._win_legs_unmatched += 1
            return 0

        p_coll_mean = float(pred["p_coll_mean"])
        p_coll_ucb = float(pred["p_coll_ucb"])
        dmg_ucb = float(pred.get("dmg_ucb", 0.0))
        if not (math.isfinite(p_coll_mean) and math.isfinite(p_coll_ucb) and math.isfinite(dmg_ucb)):
            self._legs_unmatched_pred_total += 1
            self._win_legs_unmatched += 1
            return 0

        self._legs_matched_pred_total += 1
        self._win_legs_matched += 1

        feasible = bool(pred["feasible"])
        had_collision = bool(leg_ev.get("had_collision", False))
        damage_delta = max(0.0, float(leg_ev.get("damage_delta", 0.0)))
        had_accident = bool(had_collision or (damage_delta > 1e-9))

        if feasible and had_accident:
            self._train_leg_confusion_total["miss_feasible_accident"] += 1
            self._win_misses += 1
        elif feasible and not had_accident:
            self._train_leg_confusion_total["safe_feasible_no_accident"] += 1
            return 0
        elif (not feasible) and had_accident:
            self._train_leg_confusion_total["predicted_risky_accident"] += 1
            return 0
        else:
            # 高估风险但无事故的航段绝不进入优先队列
            self._train_leg_confusion_total["overestimated_risky_safe"] += 1
            self._win_overestimated_safe += 1
            return 0

        # 仅保留严格属于同一 (worker_id, episode_idx, target_index) 的转移（禁止跨航段/跨 reset）
        same_leg = [
            tr
            for tr in leg_transitions
            if int(tr["worker_id"]) == leg_wid
            and int(tr["episode_idx"]) == leg_ep
            and int(tr["target_index"]) == leg_tgt
        ]
        if not same_leg:
            self._miss_without_step_event_anomaly += 1
            return 0

        # 定位首次事件步（首次碰撞或首次损伤增量）
        first_evt_idx: int | None = None
        for idx_t, tr in enumerate(same_leg):
            if bool(tr["step_collision"]) or float(tr["step_damage"]) > 1e-9:
                first_evt_idx = idx_t
                break
        if first_evt_idx is None:
            self._miss_without_step_event_anomaly += 1
            return 0

        # 保留首次事件步及同一航段之前至多 15 步（最多 16 条转移）
        st_idx = max(0, first_evt_idx - self.pre_event_context_steps)
        chosen_trs = same_leg[st_idx : first_evt_idx + 1]

        # 预测均值用于误差，上界用于决策条件；损耗增量打破并列
        p_mean_clip = float(np.clip(p_coll_mean, 0.0, 1.0))
        coll_ind = 1.0 if (had_collision or damage_delta > 1e-9) else 0.0
        pos_residual = max(0.0, coll_ind - p_mean_clip)
        tie_bonus = 1e-6 * min(damage_delta, 1.0)
        entry_weight = float(pos_residual + tie_bonus)
        if not math.isfinite(entry_weight) or entry_weight <= 0.0:
            return 0

        # 插入前先清理已过期/已覆盖条目，避免误挤占仍有效条目
        if self._buffer_ref is not None:
            self.validate_and_prune(self._buffer_ref, current_step=enqueued_step)

        added = 0
        for rel_i, tr in enumerate(chosen_trs):
            slot = int(tr["slot"])
            slot_gen = int(tr["slot_generation"])
            seq_in_leg = int(tr["seq_in_leg"])
            if slot < 0 or slot_gen <= 0:
                continue
            if self._buffer_ref is not None:
                if slot >= int(self._buffer_ref.size) or int(self._buffer_ref.slot_generation[slot]) != slot_gen:
                    self._total_invalidated_overwritten += 1
                    self._win_invalidated_overwritten += 1
                    continue
            if self.expiry_main_steps > 0 and (int(enqueued_step) - int(tr["global_step"])) >= self.expiry_main_steps:
                self._total_invalidated_expired += 1
                self._win_invalidated_expired += 1
                continue

            entry_key = (leg_wid, leg_ep, leg_tgt, seq_in_leg, slot, slot_gen)
            if entry_key in self._key_to_pos:
                self._total_duplicate_promote_skipped += 1
                self._win_duplicate_promote_skipped += 1
                continue
            if slot in self._slot_to_pos:
                old_pos = self._slot_to_pos[slot]
                if int(self._arr_gens[old_pos]) == slot_gen:
                    self._total_duplicate_promote_skipped += 1
                    self._win_duplicate_promote_skipped += 1
                    continue
                self._remove_single_pos(old_pos, reason="overwritten")

            while self._n_active >= self.max_index_entries:
                self._remove_single_pos(0, reason="fifo")

            pos = self._n_active
            self._arr_slots[pos] = slot
            self._arr_gens[pos] = slot_gen
            self._arr_created_step[pos] = int(tr["global_step"])
            self._arr_weights[pos] = entry_weight
            self._arr_reuse_counts[pos] = 0
            ent = {
                "key": entry_key,
                "worker_id": leg_wid,
                "episode_idx": leg_ep,
                "target_index": leg_tgt,
                "seq_in_leg": seq_in_leg,
                "slot": slot,
                "slot_generation": slot_gen,
                "created_step": int(tr["global_step"]),
                "enqueued_step": int(enqueued_step),
                "pos_residual": float(pos_residual),
                "damage_delta": float(damage_delta),
                "weight": float(entry_weight),
                "p_coll_mean": p_mean_clip,
                "p_coll_ucb": float(p_coll_ucb),
                "dmg_ucb": float(dmg_ucb),
                "predictor_version": int(pred.get("predictor_version", 0)),
                "is_exploration_action": bool(tr["is_exploration_action"]),
                "is_event_step": bool(st_idx + rel_i == first_evt_idx),
            }
            self._entries.append(ent)
            self._key_to_pos[entry_key] = pos
            self._slot_to_pos[slot] = pos
            self._n_active += 1
            self._invalidate_sampling_cache()

            added += 1
            self._total_enqueued_transitions += 1
            self._win_enqueued_transitions += 1
            if bool(tr["is_exploration_action"]):
                self._total_enqueued_exploration_transitions += 1
            if self._n_active > self._max_pool_size_overall:
                self._max_pool_size_overall = self._n_active
            if self._n_active > self._win_max_pool_size:
                self._win_max_pool_size = self._n_active

        return added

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
        t0 = time.perf_counter()
        self._transitions_observed_total += 1
        if is_exploration_action:
            self._transitions_exploration_total += 1
        else:
            self._transitions_deterministic_total += 1

        # 实时检测回放槽覆写：一旦该槽位被新代数覆盖，立即令旧优先索引条目失效
        slot_i = int(slot)
        gen_i = int(generation)
        if slot_i in self._slot_to_pos:
            old_pos = self._slot_to_pos[slot_i]
            if int(self._arr_gens[old_pos]) != gen_i:
                self._remove_single_pos(old_pos, reason="overwritten")

        if step_meta is None:
            self._priority_index_wall_seconds += float(time.perf_counter() - t0)
            return

        wid = int(worker_id)
        ep_idx = int(step_meta.get("episode_idx", -1))
        prev_tgt = int(step_meta.get("prev_target_index", -1))
        leg_id = (ep_idx, prev_tgt)

        # 防跨航段/跨 reset 串扰：一旦 (episode_idx, target_index) 变化，先清空旧活跃航段缓冲
        if self._worker_active_leg_id.get(wid) != leg_id:
            self._worker_active_legs[wid] = []
            self._worker_active_leg_id[wid] = leg_id

        buf = self._worker_active_legs.setdefault(wid, [])
        buf.append(
            {
                "global_step": int(global_step),
                "worker_id": wid,
                "episode_idx": ep_idx,
                "target_index": prev_tgt,
                "seq_in_leg": len(buf),
                "slot": slot_i,
                "slot_generation": gen_i,
                "step_collision": bool(step_meta.get("step_collision", False)),
                "step_damage": float(step_meta.get("step_damage", 0.0)),
                "is_exploration_action": bool(is_exploration_action),
            }
        )

        # 若本步结束当前航段或结束整回合，先在清空前做漏报判定与入队，再彻底清空活跃航段缓存
        leg_ev = step_meta.get("leg_completed_event")
        if leg_ev is not None:
            self._enqueue_miss_leg(
                leg_ev=leg_ev,
                leg_transitions=buf,
                enqueued_step=int(global_step),
            )
            self._worker_active_legs[wid] = []
            self._worker_active_leg_id.pop(wid, None)
        elif terminated or truncated:
            # 兜底：无论是否有 leg_completed_event，回合结束必清活跃航段缓存，严禁跨 reset
            self._worker_active_legs[wid] = []
            self._worker_active_leg_id.pop(wid, None)

        self._priority_index_wall_seconds += float(time.perf_counter() - t0)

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

    def _sample_priority_positions(self, k_prio: int) -> np.ndarray:
        """按正残差（损耗增量打破并列）加权无放回采样 k_prio 个有效条目位置。"""
        n = self._n_active
        if k_prio >= n:
            return np.arange(n, dtype=np.int64)
        if self._probs_cache is None or self._cdf_cache is None:
            w = self._arr_weights[:n]
            w_sum = float(np.sum(w))
            if not math.isfinite(w_sum) or w_sum <= 0.0:
                probs = np.full((n,), 1.0 / n, dtype=np.float64)
            else:
                probs = w / w_sum
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            self._probs_cache = probs
            self._cdf_cache = cdf
            self._max_prob_cache = float(np.max(probs))

        # 当池规模显著大于 k_prio 且最大单点概率适中时，使用缓存 CDF 顺序拒绝采样（分布与无放回加权采样严格同分布）
        if n >= 4 * k_prio and self._max_prob_cache < 0.25:
            chosen: list[int] = []
            seen: set[int] = set()
            for _ in range(8):
                need = k_prio - len(chosen)
                u = self._priority_rng.random(max(need * 2, 16))
                cands = np.searchsorted(self._cdf_cache, u, side="right")
                cands = np.minimum(cands, n - 1)
                for idx in cands.tolist():
                    if idx not in seen:
                        seen.add(idx)
                        chosen.append(idx)
                        if len(chosen) == k_prio:
                            return np.asarray(chosen, dtype=np.int64)
        return np.asarray(
            self._priority_rng.choice(n, size=k_prio, replace=False, p=self._probs_cache),
            dtype=np.int64,
        )

    def update_agent(self, agent: Any, *, current_step: int) -> dict[str, Any]:
        """执行一次 TD3 更新：有效漏报条目至多采 51 条（<=10%），余量无重均匀补齐，空池恢复原路径。"""
        batch_size = int(agent.config["batch_size"])
        if agent.buffer is None or len(agent.buffer) < batch_size:
            return {}
        self._buffer_ref = agent.buffer
        self._td3_updates_total += 1
        self._win_td3_updates += 1
        self._td3_total_batch_samples += batch_size
        self._win_td3_total_samples += batch_size

        t0 = time.perf_counter()
        n_valid = self.validate_and_prune(agent.buffer, current_step=int(current_step))
        if n_valid <= 0:
            self._td3_updates_empty_priority += 1
            self._win_td3_updates_empty_priority += 1
            self._priority_index_wall_seconds += float(time.perf_counter() - t0)
            return agent.update()

        frac_cap = int(math.floor(batch_size * self.priority_batch_fraction))
        max_prio = min(frac_cap, self.max_priority_per_512_batch)
        k_prio = min(max_prio, n_valid)
        if k_prio <= 0:
            self._td3_updates_empty_priority += 1
            self._win_td3_updates_empty_priority += 1
            self._priority_index_wall_seconds += float(time.perf_counter() - t0)
            return agent.update()

        picked_pos = self._sample_priority_positions(k_prio)
        prio_slots = self._arr_slots[picked_pos]
        self._arr_reuse_counts[picked_pos] += 1
        self._total_entry_reuses += k_prio
        self._win_entry_reuses += k_prio
        cur_max_reuse = int(np.max(self._arr_reuse_counts[picked_pos]))
        if cur_max_reuse > self._max_entry_reuse_overall:
            self._max_entry_reuse_overall = cur_max_reuse

        prio_batch = agent.buffer.get_by_indices(prio_slots)
        k_base = batch_size - k_prio
        base_batch = (
            agent.buffer.sample_excluding(k_base, exclude_slots=prio_slots.tolist())
            if k_base > 0
            else None
        )
        mixed_batch = _concat_batches(base_batch, prio_batch)

        self._td3_updates_with_priority += 1
        self._win_td3_updates_with_priority += 1
        self._td3_priority_samples_drawn += k_prio
        self._win_td3_priority_samples += k_prio
        self._priority_index_wall_seconds += float(time.perf_counter() - t0)
        return agent.update_from_batch(mixed_batch)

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
        self._buffer_ref = agent.buffer

        # 窗口触发时做一次优先池失效清理，获得准确期末有效池大小
        self.validate_and_prune(agent.buffer, current_step=int(step))

        rem_seed_budget = max(0, self.max_seed_sim_steps - self._total_sim_steps_used)
        win_budget = min(self.window_sim_step_budget, rem_seed_budget)

        prev_win_actual_ratio = (
            float(self._win_td3_priority_samples / self._win_td3_total_samples)
            if self._win_td3_total_samples > 0
            else 0.0
        )
        active_reuses = self._arr_reuse_counts[: self._n_active]
        pool_reuse_mean = float(np.mean(active_reuses)) if self._n_active > 0 else 0.0
        pool_reuse_max = int(np.max(active_reuses)) if self._n_active > 0 else 0

        prev_interval_diag = {
            "decision_events_in_window": int(self._win_decision_events),
            "matched_legs": int(self._win_legs_matched),
            "unmatched_legs": int(self._win_legs_unmatched),
            "misses_in_window": int(self._win_misses),
            "overestimated_safe_legs_in_window": int(self._win_overestimated_safe),
            "enqueued_transitions_in_window": int(self._win_enqueued_transitions),
            "duplicate_promote_skipped_in_window": int(self._win_duplicate_promote_skipped),
            "valid_pool_size_end": int(self._n_active),
            "max_pool_size_in_window": int(self._win_max_pool_size),
            "invalidated_expired_in_window": int(self._win_invalidated_expired),
            "invalidated_overwritten_in_window": int(self._win_invalidated_overwritten),
            "evicted_capacity_fifo_in_window": int(self._win_evicted_capacity_fifo),
            "td3_updates_in_interval": int(self._win_td3_updates),
            "td3_updates_with_priority": int(self._win_td3_updates_with_priority),
            "td3_updates_empty_priority": int(self._win_td3_updates_empty_priority),
            "priority_samples_drawn": int(self._win_td3_priority_samples),
            "total_batch_samples": int(self._win_td3_total_samples),
            "actual_priority_sample_ratio": prev_win_actual_ratio,
            "entry_reuses_in_window": int(self._win_entry_reuses),
            "active_pool_mean_reuse": pool_reuse_mean,
            "active_pool_max_reuse": pool_reuse_max,
        }
        self._reset_window_counters()

        # 实验 3：全部单窗附加预算走普通确定性航段（无规划遗憾筛选、无分叉、无困难场景复测）
        t_roll0 = time.perf_counter()
        window_cap_records: list[dict[str, Any]] = []
        ordinary_used = 0
        ordinary_attempted = 0
        ordinary_complete = 0
        ordinary_truncated = 0
        ordinary_dedup_skipped = 0
        executed_leg_keys: set[tuple[int, int, int, int]] = set()
        cur_pub_ver = int(self.updater.published_version_id)

        ord_pool = list(self._window_ordinary_snapshots)
        if win_budget > 0 and ord_pool:
            ord_order = self._ordinary_rng.permutation(len(ord_pool)).tolist()
            for idx_o in ord_order:
                if ordinary_used >= win_budget:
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
                    step_budget=win_budget - ordinary_used,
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

        if ordinary_used > win_budget:
            raise RuntimeError(f"实验 3 窗口仿真步超预算：{ordinary_used} > {win_budget}")
        self._total_sim_steps_used += ordinary_used
        self._total_ordinary_sim_steps += ordinary_used
        if self._total_sim_steps_used > self.max_seed_sim_steps:
            raise RuntimeError(
                f"实验 3 种子总附加仿真步超上限：{self._total_sim_steps_used} > {self.max_seed_sim_steps}"
            )
        rollout_wall_s = float(time.perf_counter() - t_roll0)
        self._total_rollout_wall_seconds += rollout_wall_s

        flip_snaps = [o["env_snapshot"] for o in ord_pool[:32]]
        self._window_ordinary_snapshots.clear()
        self._ordinary_seen_in_window = 0

        # 共享在线残差能力更新 + worker 下一次选点原子切换
        t_upd0 = time.perf_counter()
        probes = self.updater.probes
        policy_z = probes.delta(agent) if probes is not None else None
        upd_report = self.updater.update_window(
            policy_z=policy_z,
            window_idx=win_idx,
            trigger_step=int(step),
            new_records=window_cap_records,
            decision_snapshots_for_flip=flip_snaps,
            max_updates_override=self.max_updates_per_window,
        )
        if probes is not None:
            upd_report.update(probe_sha256=probes.digest, policy_z=policy_z.tolist(),
                              active_z=self.updater.published_head.active_z.cpu().tolist())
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

        win_log = {
            "window_idx": int(win_idx),
            "trigger_step": int(step),
            "error_replay_interval": prev_interval_diag,
            "ordinary_attempted": int(ordinary_attempted),
            "ordinary_complete": int(ordinary_complete),
            "ordinary_truncated": int(ordinary_truncated),
            "ordinary_dedup_skipped": int(ordinary_dedup_skipped),
            "sim_steps": {
                "window_budget": int(win_budget),
                "targeted_used": 0,
                "retest_used": 0,
                "ordinary_used": int(ordinary_used),
                "window_total_used": int(ordinary_used),
                "cumulative_seed_used": int(self._total_sim_steps_used),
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
            f"[Exp03 s={self.seed} win={win_idx} step={step}] "
            f"misses={prev_interval_diag['misses_in_window']} pool={prev_interval_diag['valid_pool_size_end']} "
            f"inval(exp/ovr)={prev_interval_diag['invalidated_expired_in_window']}/{prev_interval_diag['invalidated_overwritten_in_window']} "
            f"ratio={prev_interval_diag['actual_priority_sample_ratio']:.4f} "
            f"sim={ordinary_used}/{win_budget} "
            f"cap={'ACC' if upd_report['accepted'] else 'REJ:' + str(upd_report['reject_reason'])} "
            f"v={upd_report['published_version_id']} p95={upd_report['p95_delta_ucb']}",
            flush=True,
        )
        return win_log

    def validation_decision_config(self, base_val_dec: dict[str, Any] | None) -> dict[str, Any] | None:
        if base_val_dec is None or self.updater is None or self.updater.published_version_path is None:
            return None
        cfg = copy.deepcopy(base_val_dec)
        cfg["online_residual_path"] = str(self.updater.published_version_path)
        cfg["record_regret"] = False
        return cfg

    def save_snapshot_extras(self, out_dir: Path, *, step: int) -> dict[str, Any]:
        """在 50k 诊断快照中原子落盘残差头、优化器、版本与优先索引完整状态。"""
        out_dir.mkdir(parents=True, exist_ok=True)
        upd_info = self.updater.save_state(out_dir / "updater_state.pt") if self.updater is not None else None
        n = self._n_active
        prio_payload = {
            "schema_version": 1,
            "step": int(step),
            "seed": int(self.seed),
            "next_trigger_idx": int(self._next_trigger_idx),
            "n_active": int(n),
            "slots": self._arr_slots[:n].copy(),
            "gens": self._arr_gens[:n].copy(),
            "created_steps": self._arr_created_step[:n].copy(),
            "weights": self._arr_weights[:n].copy(),
            "reuse_counts": self._arr_reuse_counts[:n].copy(),
            "entries": copy.deepcopy(self._entries),
            "ordinary_rng_state": copy.deepcopy(self._ordinary_rng.bit_generator.state),
            "priority_rng_state": copy.deepcopy(self._priority_rng.bit_generator.state),
            "counters": {
                "total_sim_steps_used": int(self._total_sim_steps_used),
                "total_ordinary_sim_steps": int(self._total_ordinary_sim_steps),
                "total_enqueued_transitions": int(self._total_enqueued_transitions),
                "total_invalidated_expired": int(self._total_invalidated_expired),
                "total_invalidated_overwritten": int(self._total_invalidated_overwritten),
                "total_evicted_capacity_fifo": int(self._total_evicted_capacity_fifo),
                "total_duplicate_promote_skipped": int(self._total_duplicate_promote_skipped),
                "total_entry_reuses": int(self._total_entry_reuses),
                "td3_updates_total": int(self._td3_updates_total),
                "td3_updates_with_priority": int(self._td3_updates_with_priority),
                "td3_updates_empty_priority": int(self._td3_updates_empty_priority),
                "td3_priority_samples_drawn": int(self._td3_priority_samples_drawn),
                "train_leg_confusion_total": copy.deepcopy(self._train_leg_confusion_total),
            },
            "window_logs": copy.deepcopy(self._window_logs),
            "worker_stage_ack_log": copy.deepcopy(self._worker_stage_ack_log),
            "version_applied_log": copy.deepcopy(self._version_applied_log),
        }
        prio_path = out_dir / "priority_index_state.pt"
        _atomic_torch_save(prio_payload, prio_path)
        meta = {
            "step": int(step),
            "updater": upd_info,
            "priority_index_state_file": prio_path.name,
            "priority_index_state_sha256": sha256_file(prio_path),
            "priority_index_state_bytes": int(prio_path.stat().st_size),
            "valid_pool_size": int(n),
            "total_sim_steps_used": int(self._total_sim_steps_used),
        }
        atomic_write_json(out_dir / "coevolution_snapshot_meta.json", meta)
        return meta

    def on_training_end(self, *, step: int, run_dir: Path) -> None:
        if self._buffer_ref is not None:
            self.validate_and_prune(self._buffer_ref, current_step=int(step))
        cap_dir = Path(run_dir) / "online_capability"
        cap_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(cap_dir / "worker_version_acks.json", self._worker_stage_ack_log)
        atomic_write_json(cap_dir / "worker_version_applied.json", self._version_applied_log)
        atomic_write_json(cap_dir / "exp03_window_logs.json", self._window_logs)
        atomic_write_json(cap_dir / "coevolution_final_summary.json", self.summary())

    def summary(self) -> dict[str, Any]:
        upd_sum = self.updater.summary() if self.updater is not None else {}
        final_interval_ratio = (
            float(self._win_td3_priority_samples / self._win_td3_total_samples)
            if self._win_td3_total_samples > 0
            else 0.0
        )
        overall_ratio = (
            float(self._td3_priority_samples_drawn / self._td3_total_batch_samples)
            if self._td3_total_batch_samples > 0
            else 0.0
        )
        active_reuses = self._arr_reuse_counts[: self._n_active]
        active_reuse_mean = float(np.mean(active_reuses)) if self._n_active > 0 else 0.0
        mean_reuse_per_enqueued = (
            float(self._total_entry_reuses / self._total_enqueued_transitions)
            if self._total_enqueued_transitions > 0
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

        # 计算版本文件存储开销（字节）
        versions_storage_bytes = 0
        if self.updater is not None and self.updater.versions_dir.is_dir():
            for fp in self.updater.versions_dir.iterdir():
                if fp.is_file():
                    versions_storage_bytes += int(fp.stat().st_size)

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
        if self._total_enqueued_transitions == 0:
            activation_warnings.append("priority_queue_always_empty")
        if self._td3_priority_samples_drawn == 0:
            activation_warnings.append("zero_priority_feedback_sampled")

        return {
            "experiment": "exp03_error_replay",
            "seed": int(self.seed),
            "trigger_steps": list(self.trigger_steps),
            "expected_windows": int(expected_windows),
            "windows_executed": int(windows_executed),
            "sim_steps": {
                "max_seed_budget": int(self.max_seed_sim_steps),
                "total_used": int(self._total_sim_steps_used),
                "targeted_used": 0,
                "retest_used": 0,
                "ordinary_used": int(self._total_ordinary_sim_steps),
            },
            "error_replay_diagnostics": {
                "max_index_entries": int(self.max_index_entries),
                "expiry_main_steps": int(self.expiry_main_steps),
                "pre_event_context_steps": int(self.pre_event_context_steps),
                "transitions_observed_total": int(self._transitions_observed_total),
                "transitions_exploration_total": int(self._transitions_exploration_total),
                "transitions_deterministic_total": int(self._transitions_deterministic_total),
                "legs_completed_total": int(self._legs_completed_total),
                "legs_matched_pred_total": int(self._legs_matched_pred_total),
                "legs_unmatched_pred_total": int(self._legs_unmatched_pred_total),
                "train_exploratory_leg_confusion": copy.deepcopy(self._train_leg_confusion_total),
                "miss_without_step_event_anomaly": int(self._miss_without_step_event_anomaly),
                "total_enqueued_transitions": int(self._total_enqueued_transitions),
                "total_enqueued_exploration_transitions": int(self._total_enqueued_exploration_transitions),
                "total_duplicate_promote_skipped": int(self._total_duplicate_promote_skipped),
                "valid_pool_size_final": int(self._n_active),
                "max_pool_size_overall": int(self._max_pool_size_overall),
                "total_invalidated_expired": int(self._total_invalidated_expired),
                "total_invalidated_overwritten": int(self._total_invalidated_overwritten),
                "total_evicted_capacity_fifo": int(self._total_evicted_capacity_fifo),
                "total_entry_reuses": int(self._total_entry_reuses),
                "mean_reuse_per_enqueued_entry": mean_reuse_per_enqueued,
                "active_pool_mean_reuse": active_reuse_mean,
                "max_entry_reuse_overall": int(self._max_entry_reuse_overall),
                "estimated_index_memory_bytes": int(self.max_index_entries * 40),
            },
            "td3_priority_sampling": {
                "td3_updates_total": int(self._td3_updates_total),
                "td3_updates_with_priority": int(self._td3_updates_with_priority),
                "td3_updates_empty_priority": int(self._td3_updates_empty_priority),
                "td3_priority_samples_drawn": int(self._td3_priority_samples_drawn),
                "td3_total_batch_samples": int(self._td3_total_batch_samples),
                "overall_priority_sample_ratio": overall_ratio,
                "final_interval_priority_sample_ratio": final_interval_ratio,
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
                "priority_feedback_sampled": bool(self._td3_priority_samples_drawn > 0),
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
                "priority_index_total": float(self._priority_index_wall_seconds),
            },
            "storage_overhead_bytes": {
                "versions_dir_bytes": int(versions_storage_bytes),
                "priority_index_arrays_bytes": int(self.max_index_entries * 40),
            },
            "updater": upd_sum,
            "last_published_version": last_published_version,
            "last_applied_version": last_applied_version,
            # 部署臂 Arm P 使用训练中最后真实生效的能力版本（保留键名 last_active_version 对齐跨实验契约）
            "last_active_version": copy.deepcopy(last_applied_version),
            "window_logs_summary": [
                {
                    "window_idx": w["window_idx"],
                    "trigger_step": w["trigger_step"],
                    "misses_in_window": w["error_replay_interval"]["misses_in_window"],
                    "enqueued_transitions": w["error_replay_interval"]["enqueued_transitions_in_window"],
                    "valid_pool_size_end": w["error_replay_interval"]["valid_pool_size_end"],
                    "invalidated_expired": w["error_replay_interval"]["invalidated_expired_in_window"],
                    "invalidated_overwritten": w["error_replay_interval"]["invalidated_overwritten_in_window"],
                    "evicted_capacity_fifo": w["error_replay_interval"]["evicted_capacity_fifo_in_window"],
                    "actual_priority_sample_ratio": w["error_replay_interval"]["actual_priority_sample_ratio"],
                    "entry_reuses_in_window": w["error_replay_interval"]["entry_reuses_in_window"],
                    "ordinary_complete": w["ordinary_complete"],
                    "ordinary_dedup_skipped": w.get("ordinary_dedup_skipped", 0),
                    "sim_steps_used": w["sim_steps"]["window_total_used"],
                    "accepted": w["capability_update"]["accepted"],
                    "reject_reason": w["capability_update"]["reject_reason"],
                    "published_version_id": w["capability_update"]["published_version_id"],
                    "p95_delta_ucb": w["capability_update"]["p95_delta_ucb"],
                    "first_hop_flip_rate": w["capability_update"]["first_hop_flip"]["flip_rate"],
                }
                for w in self._window_logs
            ],
        }
