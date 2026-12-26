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
        }
    cfg = getattr(sel, "config", {}) or {}
    model_path, model_sha = _file_sha256_or_none(cfg.get("model_path"))
    return {
        "worker_seed": int(worker_seed),
        "decision_strategy": getattr(sel, "strategy", cfg.get("strategy")),
        "decision_model_path": model_path,
        "decision_model_sha256": model_sha,
    }


def compute_worker_seed(base_seed: int, worker_index: int) -> int:
    """为并行 worker 生成确定性且互异的种子；主种子位于训练段 [0, 100000) 时严格回绕在训练段内。"""
    base = int(base_seed)
    idx = int(worker_index)
    if 0 <= base < TRAIN_SEED_MODULUS:
        # 10007 与 100000 互质，确保最多 100000 个 worker 种子严格落在训练段且不触碰受保护验证/测试段
        return (base + idx * WORKER_SEED_STRIDE) % TRAIN_SEED_MODULUS
    return base + idx * WORKER_SEED_STRIDE


def _worker_loop(
    conn,
    stage_cfg: dict[str, Any],
    obs_cfg: dict[str, Any],
    decision_cfg: dict[str, Any] | None,
    learning_reward_cfg: dict[str, Any] | None,
    augment_reward: bool,
    worker_seed: int,
) -> None:
    """独立子进程主循环：执行 env.step、观测编码、学习奖励计算与自动 reset。"""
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

    def _init_stage(cfg: dict[str, Any], reset_seed: int) -> np.ndarray:
        nonlocal env, encoder, episode_return, prev_step_collision, reward_totals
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
        episode_return = 0.0
        prev_step_collision = False
        reward_totals = {"native_return": 0.0, "energy_penalty": 0.0, "smoothness_penalty": 0.0}
        return encoder(obs)

    try:
        init_state = _init_stage(stage_cfg, worker_seed)
        conn.send(("ready", (init_state, _extract_selector_provenance(env, worker_seed))))

        while True:
            cmd, payload = conn.recv()
            if cmd == "step":
                assert env is not None and encoder is not None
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
                prev_step_collision = bool(info.get("step_collision", False))
                terminal_state = encoder(next_obs)
                episode_return += float(reward)
                done = bool(terminated or truncated)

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
                    next_state_for_rollout = encoder(reset_obs)
                    episode_return = 0.0
                    prev_step_collision = False
                    reward_totals = {"native_return": 0.0, "energy_penalty": 0.0, "smoothness_penalty": 0.0}
                else:
                    next_state_for_rollout = terminal_state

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
                        ),
                    )
                )
            elif cmd == "rebuild":
                new_stage_cfg, new_seed = payload
                st = _init_stage(new_stage_cfg, int(new_seed))
                conn.send(("rebuild_ok", (st, _extract_selector_provenance(env, int(new_seed)))))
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
    ) -> None:
        self.num_envs = int(num_envs)
        if self.num_envs < 1:
            raise ValueError("num_envs 必须为正整数")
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
                ),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(proc)

        init_states = []
        self.worker_provenance: list[dict[str, Any]] = []
        for conn in self._conns:
            tag, payload = conn.recv()
            if tag != "ready":
                raise RuntimeError(f"worker 初始化失败：{tag}")
            st, prov = payload
            init_states.append(st)
            self.worker_provenance.append(prov)
        self.states = np.stack(init_states, axis=0).astype(np.float32)

    def step_async(self, actions: np.ndarray) -> None:
        """非阻塞下发全部 worker 的控制动作，立即返回以供主进程并行执行 GPU 更新。"""
        if self._pending:
            raise RuntimeError("上一次 step_async 尚未 step_wait")
        acts = np.asarray(actions, dtype=np.float32)
        for conn, act in zip(self._conns, acts):
            conn.send(("step", act))
        self._pending = True

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict | None]]:
        """等待全部 worker 完成本控制步并返回批量转移与已结束回合摘要。"""
        if not self._pending:
            raise RuntimeError("未调用 step_async")
        self._pending = False
        term_states = []
        next_rollout_states = []
        rewards = np.empty(self.num_envs, dtype=np.float32)
        terminateds = np.empty(self.num_envs, dtype=bool)
        truncateds = np.empty(self.num_envs, dtype=bool)
        summaries: list[dict | None] = []
        for idx, conn in enumerate(self._conns):
            tag, data = conn.recv()
            if tag != "step_ok":
                raise RuntimeError(f"worker 步进失败：{tag}")
            t_st, r_st, rew, term, trunc, ep_sum = data
            term_states.append(t_st)
            next_rollout_states.append(r_st)
            rewards[idx] = rew
            terminateds[idx] = term
            truncateds[idx] = trunc
            summaries.append(ep_sum)
        self.states = np.stack(next_rollout_states, axis=0).astype(np.float32)
        return (
            np.stack(term_states, axis=0).astype(np.float32),
            self.states,
            rewards,
            terminateds,
            truncateds,
            summaries,
        )

    def rebuild_stage(self, stage_cfg: dict[str, Any], base_seed: int) -> np.ndarray:
        """课程切换时同步重建全部 worker 环境。"""
        for idx, conn in enumerate(self._conns):
            conn.send(("rebuild", (stage_cfg, compute_worker_seed(base_seed, idx))))
        states = []
        new_prov: list[dict[str, Any]] = []
        for conn in self._conns:
            tag, payload = conn.recv()
            if tag != "rebuild_ok":
                raise RuntimeError(f"worker 课程重建失败：{tag}")
            st, prov = payload
            states.append(st)
            new_prov.append(prov)
        self.worker_provenance = new_prov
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
