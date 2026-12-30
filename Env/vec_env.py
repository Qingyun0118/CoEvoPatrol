"""CUDA 安全的多进程并行环境采样器（支持 CPU 物理步进与 GPU 梯度更新异步重叠）。

每个子进程独立持有 USVEnv、固定尺度 ObservationEncoder（及可选高层决策器），
主进程通过 Pipe 下发批量动作并在子进程并行推进物理子步的同时执行 GPU TD3 更新。
回合结束时先编码并返回真实末观测 terminal_state，再自动 reset 返回下一回合初观测，
严格保证 terminated / truncated 掩码与跨回合学习奖励统计零串扰。
"""

from __future__ import annotations

import copy
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

import numpy as np


WORKER_SEED_STRIDE = 10007
TRAIN_SEED_MODULUS = 100000


def _file_sha256_or_none(path_val: Any) -> tuple[str | None, str | None]:
    if not path_val:
        return None, None
    from runtime import project_path

    p = project_path(path_val).resolve()
    if not p.is_file():
        return str(p), None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return str(p), h.hexdigest()


def _extract_selector_provenance(env: Any, worker_seed: int) -> dict[str, Any]:
    sel = getattr(env, "target_selector", None)
    if sel is None:
        return {
            "worker_seed": int(worker_seed),
            "decision_strategy": None,
            "decision_model_path": None,
            "decision_model_sha256": None,
            "online_residual_version": None,
            "online_residual_sha256": None,
        }
    cfg = getattr(sel, "config", {}) or {}
    model_path, model_sha = _file_sha256_or_none(cfg.get("model_path"))
    return {
        "worker_seed": int(worker_seed),
        "decision_strategy": getattr(sel, "strategy", cfg.get("strategy")),
        "decision_model_path": model_path,
        "decision_model_sha256": model_sha,
        "online_residual_version": getattr(sel, "_online_residual_version", None),
        "online_residual_sha256": getattr(sel, "_online_residual_sha256", None),
    }


def compute_worker_seed(base_seed: int, worker_index: int) -> int:
    """为并行 worker 生成确定性且互异的种子；主种子位于训练段 [0, 100000) 时严格回绕在训练段内。"""
    base = int(base_seed)
    idx = int(worker_index)
    if 0 <= base < TRAIN_SEED_MODULUS:
        # 10007 与 100000 互质，确保最多 100000 个 worker 种子严格落在训练段且不触碰受保护验证/测试段
        return (base + idx * WORKER_SEED_STRIDE) % TRAIN_SEED_MODULUS
    return base + idx * WORKER_SEED_STRIDE


def _is_direct_regret_bottleneck(trace_item: dict[str, Any]) -> bool:
    """判断决策点是否满足实验 2 §4.1：当前艇位直接出发、风险/乐观首跳不同且乐观首跳被标为瓶颈。"""
    if "opt_first_hop" not in trace_item or "chosen" not in trace_item:
        return False
    chosen = int(trace_item["chosen"])
    opt_fh = int(trace_item["opt_first_hop"])
    if chosen == opt_fh:
        return False
    for bn in trace_item.get("bottlenecks") or ():
        if int(bn.get("from_wp", -999)) == -2 and int(bn.get("to_wp", -999)) == opt_fh:
            return True
    return False


def _worker_loop(
    conn,
    stage_cfg: dict[str, Any],
    obs_cfg: dict[str, Any],
    decision_cfg: dict[str, Any] | None,
    learning_reward_cfg: dict[str, Any] | None,
    augment_reward: bool,
    worker_seed: int,
    worker_id: int = 0,
    return_step_meta: bool = False,
    capture_decision_snapshots: bool = False,
    snapshot_sample_every: int = 1,
) -> None:
    """独立子进程主循环：执行 env.step、观测编码、学习奖励计算、在线残差版本切换与自动 reset。"""
    # 防止每个子进程内部再拉起过多 BLAS/OpenMP 线程引发核竞争
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    import torch
    torch.set_num_threads(1)

    from Env.rewards import compute_learning_reward
    from runtime import build_env, create_encoder

    env = None
    encoder = None
    episode_return = 0.0
    prev_step_collision = False
    reward_totals = {"native_return": 0.0, "energy_penalty": 0.0, "smoothness_penalty": 0.0}
    episode_idx = 0
    decision_seq = 0
    worker_step_total = 0
    leg_tracker: dict[str, Any] = {}

    def _reset_leg_tracker() -> None:
        nonlocal leg_tracker
        assert env is not None
        sel = getattr(env, "target_selector", None)
        active_pred = copy.deepcopy(getattr(sel, "_active_leg_pred", None)) if sel is not None else None
        leg_tracker = {
            "target_index": int(getattr(env, "_target_index", -1)),
            "start_damage": float(getattr(env, "damage", 0.0)),
            "had_collision": False,
            "leg_steps": 0,
            "started_with_pred": active_pred,
        }

    def _make_decision_event(is_reset: bool) -> dict[str, Any] | None:
        nonlocal decision_seq
        assert env is not None
        if not return_step_meta:
            return None
        trace = env.decision_trace
        if not trace:
            return None
        tr = copy.deepcopy(trace[-1])
        decision_seq += 1
        is_regret_bn = _is_direct_regret_bottleneck(tr)
        # 普通采样资格严格仅由固定预设步距 decision_seq % snapshot_sample_every == 0 决定，
        # 与是否命中遗憾瓶颈完全解耦，保证 R（实验 2）与 P（实验 3）共享同一普通采样流。
        ordinary_eligible = bool(
            capture_decision_snapshots
            and snapshot_sample_every > 0
            and (decision_seq % int(snapshot_sample_every) == 0)
        )
        want_snap = bool(capture_decision_snapshots and (is_regret_bn or ordinary_eligible))
        ev: dict[str, Any] = {
            "worker_id": int(worker_id),
            "worker_seed": int(worker_seed),
            "episode_idx": int(episode_idx),
            "decision_seq": int(decision_seq),
            "episode_step": int(env.step_count),
            "is_reset": bool(is_reset),
            "is_regret_bottleneck": bool(is_regret_bn),
            "ordinary_sample_eligible": bool(ordinary_eligible),
            "trace_item": tr,
            "target_index": int(env._target_index),
        }
        if want_snap:
            ev["env_snapshot"] = env.export_decision_snapshot()
        return ev

    def _pop_applied_events() -> list[dict[str, Any]]:
        assert env is not None
        sel = getattr(env, "target_selector", None)
        if sel is None or not hasattr(sel, "pop_version_applied_events"):
            return []
        evs = sel.pop_version_applied_events()
        for e in evs:
            e["worker_id"] = int(worker_id)
            e["worker_seed"] = int(worker_seed)
            e["episode_idx"] = int(episode_idx)
            e["worker_step"] = int(worker_step_total)
        return evs

    def _init_stage(cfg: dict[str, Any], reset_seed: int) -> tuple[np.ndarray, dict[str, Any] | None]:
        nonlocal env, encoder, episode_return, prev_step_collision, reward_totals, episode_idx
        if env is not None:
            env.close()
        worker_cfg: dict[str, Any] = {"env": cfg["env"]}
        if decision_cfg is not None:
            dec_copy = copy.deepcopy(decision_cfg)
            # 子进程决策器固定运行在 CPU，避免多进程重复建立 CUDA 上下文挤占显存
            if isinstance(dec_copy, dict) and dec_copy.get("device") not in (None, "cpu"):
                dec_copy["device"] = "cpu"
            worker_cfg["decision"] = dec_copy
        env = build_env(worker_cfg, cfg["task"])
        if encoder is None:
            encoder = create_encoder(env, obs_cfg)
        else:
            encoder.validate_env(env)
        obs, _ = env.reset(seed=int(reset_seed))
        episode_idx += 1
        episode_return = 0.0
        prev_step_collision = False
        reward_totals = {"native_return": 0.0, "energy_penalty": 0.0, "smoothness_penalty": 0.0}
        _reset_leg_tracker()
        init_dec = _make_decision_event(is_reset=True)
        return encoder(obs), init_dec

    try:
        init_state, init_dec = _init_stage(stage_cfg, worker_seed)
        conn.send(("ready", (init_state, _extract_selector_provenance(env, worker_seed), init_dec)))

        while True:
            cmd, payload = conn.recv()
            if cmd == "step":
                assert env is not None and encoder is not None
                worker_step_total += 1
                prev_target = int(getattr(env, "_target_index", -1))
                prev_trace_len = len(env.decision_trace)
                prev_ep_idx = int(episode_idx)
                before_metrics = (
                    {
                        "energy_proxy": float(env.energy_proxy),
                        "path_smoothness": float(env.path_smoothness),
                        "damage": float(getattr(env, "damage", 0.0)),
                    }
                    if augment_reward
                    else None
                )
                next_obs, reward, terminated, truncated, info = env.step(payload)
                if augment_reward:
                    reward, terms = compute_learning_reward(
                        reward,
                        before_metrics,
                        info,
                        learning_reward_cfg,
                        prev_step_collision=prev_step_collision,
                        native_collision_penalty=float(env.collision_penalty),
                    )
                    reward_totals["native_return"] += terms["native_reward"]
                    reward_totals["energy_penalty"] += terms["energy_penalty"]
                    reward_totals["smoothness_penalty"] += terms["smoothness_penalty"]
                step_coll = bool(info.get("step_collision", False))
                step_dmg = float(info.get("step_damage", 0.0))
                prev_step_collision = step_coll
                terminal_state = encoder(next_obs)
                episode_return += float(reward)
                done = bool(terminated or truncated)

                # 更新当前航段状态并检测航段结束/新决策点
                leg_tracker["leg_steps"] = int(leg_tracker.get("leg_steps", 0)) + 1
                if step_coll:
                    leg_tracker["had_collision"] = True
                new_target = int(getattr(env, "_target_index", -1))
                leg_switched = (new_target != prev_target) or (len(env.decision_trace) > prev_trace_len)
                leg_completed_event = None
                decision_event = None
                applied_events = _pop_applied_events() if return_step_meta else []

                if return_step_meta and (leg_switched or done):
                    arrived_target = bool(
                        prev_target >= 0 and prev_target < len(env.visited) and int(env.visited[prev_target]) == 1
                    )
                    leg_completed_event = {
                        "worker_id": int(worker_id),
                        "episode_idx": prev_ep_idx,
                        "target_index": prev_target,
                        "arrived_target": arrived_target,
                        "had_collision": bool(leg_tracker.get("had_collision", False)),
                        "damage_delta": float(env.damage - float(leg_tracker.get("start_damage", 0.0))),
                        "leg_steps": int(leg_tracker.get("leg_steps", 0)),
                        "started_with_pred": copy.deepcopy(leg_tracker.get("started_with_pred")),
                        "termination_reason": info.get("termination_reason"),
                        "episode_done": done,
                    }
                    if not done:
                        if len(env.decision_trace) > prev_trace_len:
                            decision_event = _make_decision_event(is_reset=False)
                        _reset_leg_tracker()

                ep_summary = None
                if done:
                    ep_summary = {
                        "episode_return": float(episode_return),
                        "success": bool(info["success"]),
                        "episode_length": int(info["step_count"]),
                        "num_visited": int(info["num_visited"]),
                        "collision": bool(info["collision"]),
                        "collision_steps": int(info["collision_steps"]),
                        "paralyzed": bool(info.get("paralyzed", False)),
                        "damage": float(info.get("damage", 0.0)),
                        "path_length": float(info["path_length"]),
                        "elapsed_time": float(info["elapsed_time"]),
                        "energy_proxy": float(info["energy_proxy"]),
                        "path_smoothness": float(info["path_smoothness"]),
                    }
                    if augment_reward:
                        ep_summary["reward"] = {**reward_totals, "learning_return": float(episode_return)}
                    if decision_cfg and env.decision_summary is not None:
                        ep_summary["decision"] = env.decision_summary
                        ep_summary["decision_trace"] = env.decision_trace
                        ep_summary["terminated"] = bool(terminated)
                        ep_summary["truncated"] = bool(truncated)
                    reset_obs, _ = env.reset()
                    episode_idx += 1
                    next_state_for_rollout = encoder(reset_obs)
                    episode_return = 0.0
                    prev_step_collision = False
                    reward_totals = {"native_return": 0.0, "energy_penalty": 0.0, "smoothness_penalty": 0.0}
                    _reset_leg_tracker()
                    if return_step_meta:
                        decision_event = _make_decision_event(is_reset=True)
                        applied_events.extend(_pop_applied_events())
                else:
                    next_state_for_rollout = terminal_state

                step_meta = None
                if return_step_meta:
                    step_meta = {
                        "worker_id": int(worker_id),
                        "worker_seed": int(worker_seed),
                        "episode_idx": prev_ep_idx,
                        "episode_step": int(info.get("step_count", 0)),
                        "prev_target_index": prev_target,
                        "new_target_index": new_target,
                        "step_collision": step_coll,
                        "step_damage": step_dmg,
                        "damage": float(info.get("damage", 0.0)),
                        "paralyzed": bool(info.get("paralyzed", False)),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "leg_completed_event": leg_completed_event,
                        "decision_event": decision_event,
                        "version_applied_events": applied_events,
                    }

                conn.send(
                    (
                        "step_ok",
                        (
                            terminal_state,
                            next_state_for_rollout,
                            float(reward),
                            bool(terminated),
                            bool(truncated),
                            ep_summary,
                            step_meta,
                        ),
                    )
                )
            elif cmd == "stage_residual_version":
                assert env is not None
                sel = getattr(env, "target_selector", None)
                if sel is None or not hasattr(sel, "stage_online_residual"):
                    raise RuntimeError("当前 worker 决策器不支持在线残差版本热切换")
                ack = sel.stage_online_residual(
                    payload["residual_path"],
                    expected_version_id=payload.get("version_id"),
                    expected_sha256=payload.get("residual_sha256"),
                )
                ack["worker_id"] = int(worker_id)
                ack["worker_seed"] = int(worker_seed)
                ack["staged_at_worker_step"] = int(worker_step_total)
                conn.send(("residual_staged", ack))
            elif cmd == "rebuild":
                new_stage_cfg, new_seed = payload
                st, r_dec = _init_stage(new_stage_cfg, int(new_seed))
                conn.send(("rebuild_ok", (st, _extract_selector_provenance(env, int(new_seed)), r_dec)))
            elif cmd == "close":
                break
            else:
                raise ValueError(f"未知 worker 指令：{cmd}")
    finally:
        if env is not None:
            env.close()
        conn.close()


class ParallelVecEnv:
    """管理 N 个独立子进程环境，支持 step_async / step_wait 异步重叠。"""

    def __init__(
        self,
        num_envs: int,
        stage_cfg: dict[str, Any],
        obs_cfg: dict[str, Any],
        *,
        decision_cfg: dict[str, Any] | None = None,
        learning_reward_cfg: dict[str, Any] | None = None,
        augment_reward: bool = False,
        base_seed: int = 0,
        return_step_meta: bool = False,
        capture_decision_snapshots: bool = False,
        snapshot_sample_every: int = 1,
    ) -> None:
        self.num_envs = int(num_envs)
        if self.num_envs < 1:
            raise ValueError("num_envs 必须为正整数")
        self.return_step_meta = bool(return_step_meta)
        ctx = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        self._closed = False
        self._pending = False

        for idx in range(self.num_envs):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_loop,
                args=(
                    child_conn,
                    stage_cfg,
                    obs_cfg,
                    decision_cfg,
                    learning_reward_cfg,
                    bool(augment_reward),
                    compute_worker_seed(base_seed, idx),
                    idx,
                    bool(return_step_meta),
                    bool(capture_decision_snapshots),
                    int(snapshot_sample_every),
                ),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(proc)

        init_states = []
        self.worker_provenance: list[dict[str, Any]] = []
        self.init_decision_events: list[dict[str, Any] | None] = []
        for conn in self._conns:
            tag, payload = conn.recv()
            if tag != "ready":
                raise RuntimeError(f"worker 初始化失败：{tag}")
            st, prov, init_dec = payload
            init_states.append(st)
            self.worker_provenance.append(prov)
            self.init_decision_events.append(init_dec)
        self.states = np.stack(init_states, axis=0).astype(np.float32)

    def step_async(self, actions: np.ndarray) -> None:
        """非阻塞下发全部 worker 的控制动作，立即返回以供主进程并行执行 GPU 更新。"""
        if self._pending:
            raise RuntimeError("上一次 step_async 尚未 step_wait")
        acts = np.asarray(actions, dtype=np.float32)
        for conn, act in zip(self._conns, acts):
            conn.send(("step", act))
        self._pending = True

    def step_wait_with_meta(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict | None], list[dict | None]]:
        """等待全部 worker 完成本控制步并返回批量转移、回合摘要与步级决策/航段元信息。"""
        if not self._pending:
            raise RuntimeError("未调用 step_async")
        self._pending = False
        term_states = []
        next_rollout_states = []
        rewards = np.empty(self.num_envs, dtype=np.float32)
        terminateds = np.empty(self.num_envs, dtype=bool)
        truncateds = np.empty(self.num_envs, dtype=bool)
        summaries: list[dict | None] = []
        step_metas: list[dict | None] = []
        for idx, conn in enumerate(self._conns):
            tag, data = conn.recv()
            if tag != "step_ok":
                raise RuntimeError(f"worker 步进失败：{tag}")
            t_st, r_st, rew, term, trunc, ep_sum, s_meta = data
            term_states.append(t_st)
            next_rollout_states.append(r_st)
            rewards[idx] = rew
            terminateds[idx] = term
            truncateds[idx] = trunc
            summaries.append(ep_sum)
            step_metas.append(s_meta)
        self.states = np.stack(next_rollout_states, axis=0).astype(np.float32)
        return (
            np.stack(term_states, axis=0).astype(np.float32),
            self.states,
            rewards,
            terminateds,
            truncateds,
            summaries,
            step_metas,
        )

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict | None]]:
        """兼容既有 6 元组返回签名。"""
        t_st, r_st, rew, term, trunc, summaries, _ = self.step_wait_with_meta()
        return t_st, r_st, rew, term, trunc, summaries

    def stage_residual_version(
        self,
        residual_path: str | Path,
        *,
        version_id: int,
        residual_sha256: str,
    ) -> list[dict[str, Any]]:
        """向全部 worker 广播不可变在线残差版本，各 worker 在下一次选点时原子生效并返回确认回执。"""
        if self._pending:
            raise RuntimeError("存在未完成的 step_async，禁止并发切换版本")
        payload = {
            "residual_path": str(Path(residual_path).resolve()),
            "version_id": int(version_id),
            "residual_sha256": str(residual_sha256),
        }
        for conn in self._conns:
            conn.send(("stage_residual_version", payload))
        acks: list[dict[str, Any]] = []
        for conn in self._conns:
            tag, ack = conn.recv()
            if tag != "residual_staged":
                raise RuntimeError(f"worker 版本暂存失败：{tag}")
            acks.append(ack)
        return acks

    def rebuild_stage(self, stage_cfg: dict[str, Any], base_seed: int) -> np.ndarray:
        """课程切换时同步重建全部 worker 环境。"""
        for idx, conn in enumerate(self._conns):
            conn.send(("rebuild", (stage_cfg, compute_worker_seed(base_seed, idx))))
        states = []
        new_prov: list[dict[str, Any]] = []
        new_inits: list[dict[str, Any] | None] = []
        for conn in self._conns:
            tag, payload = conn.recv()
            if tag != "rebuild_ok":
                raise RuntimeError(f"worker 课程重建失败：{tag}")
            st, prov, r_dec = payload
            states.append(st)
            new_prov.append(prov)
            new_inits.append(r_dec)
        self.worker_provenance = new_prov
        self.init_decision_events = new_inits
        self.states = np.stack(states, axis=0).astype(np.float32)
        return self.states

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in self._conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
