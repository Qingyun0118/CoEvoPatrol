"""CoEvoPatrol 路线 B 100% 全任务闭环公平协同进化主循环（零单航段混入、零 OOD 泄露、仅 val_dynamic_8 选模）。

严格对齐外部 7 基线微调环境口径（100% 完整 8 途径点闭环巡航 patrol8），支持三种对照模式：
  1. fulltask_dream（主方法：双尺度梦境桥接 + 尺度归一化近障信赖域）：
     - 尺度归一化 PPO/TD3+BC 式近障信赖域更新（除掉 |Q| 尺度，贴障态权重放大至 3.5x + l_inf 硬截断 eps_tr=0.22），
       彻底杜绝全任务长视界 Q 值淹没锚定导致的大规模遗忘；
     - 宏观梦境能力边界探索（40% 训练回合启用 train_frontier_explore，主动引导全任务巡航覆盖可控高不确定边界走廊）
       + 梦境安全轨迹势能引导（Ng 1999 严格势能差）与下一跳朝向平滑衔接；
     - 微观 3-DOF 物理梦境反事实避险推演（MBPO 范式，从真实 patrol8 近障因果观测分叉 H=6 步反事实推演，按 20% 混采）；
  2. fulltask_regret：100% 全任务高遗憾场景重跑 + 优先回放池；
  3. fulltask_uniform：100% 全任务均匀随机基线。
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from Baseline.common import ReplayBuffer
from Decision.coevo.micro_dream import MicroDreamImaginer
from Decision.coevo.selector import clear_model_cache
from Env.rewards import compute_learning_reward, resolve_learning_reward
from evaluator import evaluate_suite
from experiments.coevo_benchmark.collect_legs import (
    COEVO_CALIB_SEED_START,
    collect_leg_dataset,
)
from experiments.coevo_benchmark.eval_coevo import make_coevo_decision_config
from experiments.coevo_benchmark.eval_harness import (
    DEFAULT_COEVO_OUT_ROOT,
    DEFAULT_PRETRAIN_CKPT,
    resolve_suite_paths,
)
from experiments.coevo_benchmark.train_capability import train_capability_model
from experiments.dynamic_benchmark.seed_registry import get_protected_seeds
from experiments.dynamic_benchmark.tasks import make_dynamic_patrol_task
from runtime import (
    build_env,
    create_agent,
    create_encoder,
    load_checkpoint,
    project_path,
    resolve_device,
    seed_everything,
    write_json,
)

# 协同进化专属常规全任务训练与遗憾挖掘种子段（与全部测试/验证段严格零重叠）
COEVO_REGRET_SEED_START = 720000
COEVO_TRAIN_SEED_START = 780000
_BOAT_RADIUS = float(math.hypot(5.0, 2.5) / 2.0)


def _coevo_reward_config(profile: str = "scheme_b") -> dict[str, Any]:
    """协同微调奖励：默认对齐 Stage 1 scheme_b_damage；可选与外部基线 Stage 3 一致的 legacy_ecs。"""
    if profile == "scheme_b":
        return {
            "profile": "legacy",
            "energy_coefficient": 0.0,
            "smoothness_coefficient": 0.0,
            "sustained_collision_penalty": -5.0,
            "damage_coefficient": 30.0,
        }
    return {
        "profile": "legacy_plus_ecs",
        "energy_coefficient": 0.00005,
        "smoothness_coefficient": 1.499683,
        "sustained_collision_penalty": -5.0,
        "damage_coefficient": 30.0,
    }


def build_exact_full_scene_replay_env(scene_item: dict[str, Any], decision_cfg: dict[str, Any] | None = None):
    """基于原始未改动常规 8 点闭环场景构建完整巡航环境（t=0 起航，障碍轨迹逐毫秒零偏差）。"""
    scene = copy.deepcopy(scene_item["scene"])
    cfg = make_dynamic_patrol_task(num_waypoints=len(scene.get("waypoints", [])), max_steps=2000)
    if decision_cfg is not None:
        cfg["decision"] = copy.deepcopy(decision_cfg)
    env = build_env(cfg, "closed", scene=scene)
    obs, _ = env.reset(seed=int(scene_item["seed"]))
    return env, obs


def _mine_regret_scenes_worker(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    """在纯常规 20 障碍 8 途径点闭环巡航中挖掘高规划遗憾/实撞的完整闭环场景（零 OOD 泄露、零截断）。"""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    torch.set_num_threads(1)

    wid, td3_ckpt, cap_model_path, strategy, num_eps, seed_start, seed_stride = args
    agent, encoder, _ = load_checkpoint(td3_ckpt, device="cpu")
    dec_cfg = make_coevo_decision_config(
        strategy, cap_model_path, device="cpu", replan_mode="closed_loop", enable_online_calibration=False
    )
    dec_cfg["record_regret"] = True
    protected = get_protected_seeds()

    hard_scenes: list[dict[str, Any]] = []
    for e_idx in range(int(num_eps)):
        sd = int(seed_start) + int(wid) + e_idx * int(seed_stride)
        if sd in protected:
            continue
        cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
        cfg["decision"] = copy.deepcopy(dec_cfg)
        env = build_env(cfg, "closed")
        try:
            obs, _ = env.reset(seed=sd)
            base_scene = env.get_scene()
            base_scene["initial_heading"] = float(env.robot.theta)

            done = False
            while not done:
                act = agent.act(encoder(obs), deterministic=True)
                obs, _, term, trunc, _ = env.step(act)
                done = bool(term or trunc)

            trace = getattr(env.target_selector, "trace", [])
            regrets = [float(tr.get("regret", 0.0)) for tr in trace]
            max_regret = max(regrets) if regrets else 0.0
            sum_regret = float(sum(regrets))
            had_coll = bool(env.collision)
            dmg = float(env.damage)
            failed = not bool(env._reason == "success")

            if had_coll or failed or max_regret > 0.15 or sum_regret > 0.35:
                weight = (
                    1.0
                    + 2.5 * float(had_coll)
                    + 3.0 * float(failed)
                    + 4.0 * dmg
                    + 1.2 * min(sum_regret, 4.0)
                )
                hard_scenes.append({
                    "seed": int(sd),
                    "scene": copy.deepcopy(base_scene),
                    "weight": float(weight),
                    "had_coll": had_coll,
                    "failed": failed,
                    "damage": dmg,
                    "max_regret": max_regret,
                    "sum_regret": sum_regret,
                })
        finally:
            env.close()

    return hard_scenes


def mine_regret_full_scenes(
    td3_ckpt: str | Path,
    cap_model_path: str | Path,
    strategy: str,
    *,
    num_episodes: int = 160,
    num_workers: int = 8,
    seed_start: int = COEVO_REGRET_SEED_START,
) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    n_w = max(1, int(num_workers))
    per_w = [int(num_episodes) // n_w + (1 if i < int(num_episodes) % n_w else 0) for i in range(n_w)]
    tasks = [
        (wid, str(project_path(td3_ckpt).resolve()), str(project_path(cap_model_path).resolve()),
         strategy, per_w[wid], int(seed_start), n_w)
        for wid in range(n_w) if per_w[wid] > 0
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_w) as pool:
        chunks = pool.map(_mine_regret_scenes_worker, tasks)
    all_sc = [s for ch in chunks for s in ch]
    n_col = sum(1 for s in all_sc if s["had_coll"])
    n_reg = sum(1 for s in all_sc if (not s["had_coll"]) and s["max_regret"] > 0.15)
    print(
        f"[RegretMine-FullTask] Mined {len(all_sc)} hard full-patrol scenes "
        f"({n_col} coll/fail, {n_reg} high-regret-only) from {num_episodes} nominal patrol8 eps "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return all_sc


def _dream_tube_potential(pos: np.ndarray, dream_traj_w: np.ndarray | None, scale: float = 0.60) -> float:
    """严格有界势能函数 Phi(p) = -scale * min(dist(p, dream_traj), 12m) / 12m。"""
    if dream_traj_w is None or len(dream_traj_w) == 0:
        return 0.0
    dists = np.linalg.norm(dream_traj_w - pos[None, :], axis=-1)
    min_d = float(np.min(dists))
    return -float(scale) * min(min_d, 12.0) / 12.0


def _compact_causal_snapshot(obs: dict[str, Any], damage: float) -> tuple[dict[str, Any], float]:
    """仅抽取微梦境反事实推演所需的最小因果观测字段，最小化进程间通信载荷。"""
    return (
        {
            "ego": np.asarray(obs["ego"], dtype=np.float32).copy(),
            "target": np.asarray(obs["target"], dtype=np.float32).copy(),
            "current": np.asarray(obs["current"], dtype=np.float32).copy(),
            "obstacles": np.asarray(obs["obstacles"], dtype=np.float32).copy(),
            "obstacle_mask": np.asarray(obs["obstacle_mask"], dtype=np.int8).copy(),
        },
        float(damage),
    )


def _fulltask_train_worker(
    conn,
    worker_id: int,
    hard_scene_pool: list[dict[str, Any]],
    regret_mode: str,
    decision_cfg: dict[str, Any],
    obs_cfg: dict[str, Any],
    learning_reward_cfg: dict[str, Any],
    seed_start: int,
    seed_stride: int,
) -> None:
    """100% 完整 8 途径点闭环巡航多进程采样器（零单航段混入、零截断奖励）。"""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    torch.set_num_threads(1)

    protected = get_protected_seeds()
    rng = np.random.default_rng(int(seed_start) + int(worker_id) * 10007)
    dec_cpu_base = copy.deepcopy(decision_cfg)
    dec_cpu_base["device"] = "cpu"
    dec_cpu_base["record_regret"] = (regret_mode == "fulltask_regret")

    sc_weights = np.array([max(0.1, float(s.get("weight", 1.0))) for s in hard_scene_pool], dtype=np.float64)
    sc_probs = (sc_weights / np.sum(sc_weights)) if len(sc_weights) > 0 else None

    env = None
    encoder = None
    ep_counter = 0
    prev_step_collision = False
    step_in_ep = 0

    def _current_leg_is_high_regret() -> bool:
        if regret_mode != "fulltask_regret" or env is None:
            return False
        trace = getattr(env.target_selector, "trace", None)
        if not trace:
            return False
        tr = trace[-1]
        return bool(float(tr.get("regret", 0.0)) > 0.15 or float(tr.get("p_coll_ucb", 0.0)) > 0.18)

    def _reset_full_patrol() -> np.ndarray:
        nonlocal env, encoder, ep_counter, prev_step_collision, step_in_ep
        if env is not None:
            env.close()

        while True:
            ep_seed = int(seed_start) + int(worker_id) + ep_counter * int(seed_stride)
            ep_counter += 1
            if ep_seed not in protected:
                break

        dec_ep = copy.deepcopy(dec_cpu_base)
        if regret_mode == "fulltask_dream":
            # 宏观梦境能力边界探索：40% 常规全任务回合启用前沿探索，打破选择偏差遗忘
            dec_ep["train_frontier_explore"] = bool(float(rng.random()) < 0.40)
            cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
            cfg["decision"] = dec_ep
            env = build_env(cfg, "closed")
            obs, _ = env.reset(seed=ep_seed)
        elif regret_mode == "fulltask_regret" and len(hard_scene_pool) > 0 and float(rng.random()) < 0.30:
            sc_item = hard_scene_pool[int(rng.choice(len(hard_scene_pool), p=sc_probs))]
            env, obs = build_exact_full_scene_replay_env(sc_item, decision_cfg=dec_ep)
        else:
            cfg = make_dynamic_patrol_task(num_waypoints=8, max_steps=2000)
            cfg["decision"] = dec_ep
            env = build_env(cfg, "closed")
            obs, _ = env.reset(seed=ep_seed)

        if encoder is None:
            encoder = create_encoder(env, obs_cfg)
        prev_step_collision = False
        step_in_ep = 0
        return encoder(obs)

    try:
        st0 = _reset_full_patrol()
        conn.send(("ready", st0))
        while True:
            cmd, payload = conn.recv()
            if cmd == "step":
                before_m = {
                    "energy_proxy": float(env.energy_proxy),
                    "path_smoothness": float(env.path_smoothness),
                    "damage": float(getattr(env, "damage", 0.0)),
                }
                pos_before = env.robot.position.copy()
                target_before = int(env._target_index)
                guidance_before = (
                    env.target_selector.get_active_dream_guidance()
                    if (regret_mode == "fulltask_dream" and hasattr(env.target_selector, "get_active_dream_guidance"))
                    else None
                )
                phi_before = (
                    _dream_tube_potential(pos_before, guidance_before["dream_traj_world"])
                    if (guidance_before is not None and guidance_before.get("dream_traj_world") is not None)
                    else 0.0
                )

                next_obs, raw_r, term, trunc, info = env.step(payload)
                step_in_ep += 1
                r, _ = compute_learning_reward(
                    raw_r,
                    before_m,
                    info,
                    learning_reward_cfg,
                    prev_step_collision=prev_step_collision,
                    native_collision_penalty=float(env.collision_penalty),
                )

                # fulltask_dream：宏观梦境轨迹势能引导（同航段严格势能差）+ 到点下一跳朝向平滑衔接奖励
                if regret_mode == "fulltask_dream" and guidance_before is not None:
                    if int(env._target_index) == target_before and not term and guidance_before.get("dream_traj_world") is not None:
                        phi_after = _dream_tube_potential(env.robot.position, guidance_before["dream_traj_world"])
                        r += 0.99 * phi_after - phi_before
                    if len(info.get("new_waypoints", ())) > 0 and guidance_before.get("next_leg_dir") is not None:
                        nd = guidance_before["next_leg_dir"]
                        hdg_vec = np.array([math.cos(float(env.robot.theta)), math.sin(float(env.robot.theta))])
                        r += 1.2 * float(np.dot(hdg_vec, nd))

                step_coll = bool(info.get("step_collision", False))
                step_dmg = float(info.get("step_damage", 0.0))
                is_priority = bool(step_coll or step_dmg > 1e-5 or _current_leg_is_high_regret())
                prev_step_collision = step_coll

                # 仅在 fulltask_dream 模式下周期采集近障因果观测快照，交由主进程微梦境推演反事实避险样本
                micro_snap = None
                if (
                    regret_mode == "fulltask_dream"
                    and (not term)
                    and (step_in_ep % 4 == 0)
                    and bool(np.any(next_obs["obstacle_mask"]))
                ):
                    micro_snap = _compact_causal_snapshot(next_obs, float(info.get("damage", 0.0)))

                term_state = encoder(next_obs)
                done = bool(term or trunc)
                next_state = _reset_full_patrol() if done else term_state
                conn.send((
                    "step_result",
                    (next_state, term_state, float(r), bool(term), bool(trunc), is_priority, micro_snap),
                ))
            elif cmd == "close":
                break
    finally:
        if env is not None:
            env.close()
        conn.close()


def _sample_mixed_batch(
    main_buf: ReplayBuffer,
    aux_buf: ReplayBuffer | None,
    batch_size: int,
    aux_frac: float = 0.20,
) -> dict[str, np.ndarray]:
    """从主全任务回放池与辅助回放池（微梦境反事实池或高遗憾池）按比例混合采样。"""
    if aux_buf is None or aux_frac <= 0.0 or len(aux_buf) < max(256, int(batch_size * aux_frac)):
        return main_buf.sample(batch_size)
    n_a = int(round(batch_size * float(aux_frac)))
    n_m = int(batch_size) - n_a
    bm = main_buf.sample(n_m)
    ba = aux_buf.sample(n_a)
    return {k: np.concatenate([bm[k], ba[k]], axis=0) for k in bm.keys()}


def compute_obstacle_safety_weights(state_batch: torch.Tensor) -> torch.Tensor:
    """直接从 45D local_goal 观测解析最近障碍表面净空，返回近障加权信赖域系数 w_obs ∈ [1.0, 3.5]。"""
    obs_block = state_batch[:, 15:40].view(-1, 5, 5)
    obs_mask = state_batch[:, 40:45]
    # rel_pos 归一化分母为 sensor_range=20m，radius 归一化分母亦为 20m
    obs_dist_m = torch.linalg.norm(obs_block[:, :, :2] * 20.0, dim=-1) - obs_block[:, :, 4] * 20.0 - _BOAT_RADIUS
    obs_dist_m = torch.where(obs_mask > 0.5, obs_dist_m, torch.full_like(obs_dist_m, 100.0))
    min_clear_m = obs_dist_m.min(dim=-1).values
    return 1.0 + 2.5 * torch.clamp((10.0 - min_clear_m) / 10.0, 0.0, 1.0)


def _td3_update_trust_region(
    agent,
    anchor_actor,
    *,
    aux_buf: ReplayBuffer | None = None,
    aux_frac: float = 0.20,
    lambda_tr: float = 1.2,
    lambda_clip: float = 8.0,
    eps_tr: float = 0.22,
    update_actor: bool = True,
) -> dict[str, float]:
    """尺度归一化 + 近障加权 PPO/TD3+BC 式信赖域更新（杜绝长视界 |Q| 淹没锚定导致的大规模遗忘）。"""
    bs = int(agent.config["batch_size"])
    if agent.buffer is None or len(agent.buffer) < bs:
        return {}
    raw_batch = _sample_mixed_batch(agent.buffer, aux_buf, bs, aux_frac=aux_frac)
    batch = {k: torch.as_tensor(v, dtype=torch.float32, device=agent.device) for k, v in raw_batch.items()}
    agent.update_count += 1
    state, action = batch["state"], batch["action"]
    with torch.no_grad():
        noise = torch.randn(action.shape, generator=agent._target_noise_rng, device=agent.device, dtype=action.dtype)
        noise = (noise * agent.config["policy_noise"]).clamp(-agent.config["noise_clip"], agent.config["noise_clip"])
        next_action = (agent.actor_target(batch["next_state"]) + noise).clamp(-1.0, 1.0)
        nq1, nq2 = agent.critic_target(batch["next_state"], next_action)
        target_q = batch["reward"] + (1.0 - batch["terminated"]) * agent.config["gamma"] * torch.minimum(nq1, nq2)

    q1, q2 = agent.critic(state, action)
    critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
    agent.critic_optimizer.zero_grad(set_to_none=True)
    critic_loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), 10.0)
    agent.critic_optimizer.step()

    losses = {"critic_loss": float(critic_loss.detach())}
    tau = float(agent.config["tau"])
    if not update_actor:
        with torch.no_grad():
            torch._foreach_lerp_(agent._critic_target_params, agent._critic_params, tau)
        return losses

    if agent.update_count % agent.config["policy_delay"] == 0:
        cur_pi = agent.actor(state)
        q_pi = agent.critic.q1_value(state, cur_pi)
        q_scale = q_pi.detach().abs().mean().clamp_min(1.0)
        norm_q_loss = -q_pi.mean() / q_scale

        w_obs = compute_obstacle_safety_weights(state)
        with torch.no_grad():
            ref_pi = anchor_actor(state)
        diff = cur_pi - ref_pi
        tr_l2 = (w_obs * diff.pow(2).mean(dim=-1)).mean()
        excess = F.relu(diff.abs() - float(eps_tr))
        tr_clip = (w_obs * excess.pow(2).mean(dim=-1)).mean()

        actor_loss = norm_q_loss + float(lambda_tr) * tr_l2 + float(lambda_clip) * tr_clip
        agent.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 5.0)
        agent.actor_optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(agent._actor_target_params, agent._actor_params, tau)
            torch._foreach_lerp_(agent._critic_target_params, agent._critic_params, tau)
        losses["actor_loss"] = float(actor_loss.detach())
        losses["tr_l2"] = float(tr_l2.detach())
        losses["tr_max_diff"] = float(diff.detach().abs().max())
    return losses


def _td3_update_with_anchor(
    agent,
    anchor_actor,
    *,
    prio_buf: ReplayBuffer | None = None,
    prio_frac: float = 0.25,
    lambda_bc: float = 18.0,
    update_actor: bool = True,
) -> dict[str, float]:
    """兼容旧版 fulltask_uniform / fulltask_regret 的固定权重锚定更新。"""
    bs = int(agent.config["batch_size"])
    if agent.buffer is None or len(agent.buffer) < bs:
        return {}
    raw_batch = _sample_mixed_batch(agent.buffer, prio_buf, bs, aux_frac=prio_frac)
    batch = {k: torch.as_tensor(v, dtype=torch.float32, device=agent.device) for k, v in raw_batch.items()}
    agent.update_count += 1
    state, action = batch["state"], batch["action"]
    with torch.no_grad():
        noise = torch.randn(action.shape, generator=agent._target_noise_rng, device=agent.device, dtype=action.dtype)
        noise = (noise * agent.config["policy_noise"]).clamp(-agent.config["noise_clip"], agent.config["noise_clip"])
        next_action = (agent.actor_target(batch["next_state"]) + noise).clamp(-1.0, 1.0)
        nq1, nq2 = agent.critic_target(batch["next_state"], next_action)
        target_q = batch["reward"] + (1.0 - batch["terminated"]) * agent.config["gamma"] * torch.minimum(nq1, nq2)

    q1, q2 = agent.critic(state, action)
    critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
    agent.critic_optimizer.zero_grad(set_to_none=True)
    critic_loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), 10.0)
    agent.critic_optimizer.step()

    losses = {"critic_loss": float(critic_loss.detach())}
    tau = float(agent.config["tau"])
    if not update_actor:
        with torch.no_grad():
            torch._foreach_lerp_(agent._critic_target_params, agent._critic_params, tau)
        return losses

    if agent.update_count % agent.config["policy_delay"] == 0:
        cur_pi = agent.actor(state)
        q_val = agent.critic.q1_value(state, cur_pi).mean()
        with torch.no_grad():
            ref_pi = anchor_actor(state)
        bc_loss = F.mse_loss(cur_pi, ref_pi)
        actor_loss = -q_val + float(lambda_bc) * bc_loss
        agent.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 5.0)
        agent.actor_optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(agent._actor_target_params, agent._actor_params, tau)
            torch._foreach_lerp_(agent._critic_target_params, agent._critic_params, tau)
        losses["actor_loss"] = float(actor_loss.detach())
        losses["bc_loss"] = float(bc_loss.detach())
    return losses


def _val_selection_key(s_nom: dict[str, Any]) -> tuple[float, float, float, float]:
    """与外部 7 基线完全一致的 val_dynamic_8 选模排序：CF-SR 优先，其次 SR、低损耗、短路径。"""
    pl = s_nom["success_path_length_mean"]
    return (
        float(s_nom["collision_free_success_rate"]),
        float(s_nom["success_rate"]),
        -float(s_nom.get("damage_mean", 0.0)),
        -float(pl) if pl is not None else -1e9,
    )


def finetune_controller_round(
    init_ckpt: str | Path,
    cap_model_path: str | Path,
    strategy: str,
    hard_scene_pool: list[dict[str, Any]],
    out_dir: Path,
    *,
    round_idx: int,
    regret_mode: str = "fulltask_dream",
    total_steps: int = 400000,
    num_envs: int = 8,
    device: str = "cuda",
    lambda_bc: float = 18.0,
    lambda_tr: float = 1.2,
    lambda_clip: float = 8.0,
    eps_tr: float = 0.22,
    micro_dream_frac: float = 0.20,
    eval_freq: int = 40000,
    seed: int = 0,
    transfer_mode: str = "actor_critic",
    reward_profile: str = "scheme_b",
) -> tuple[Path, dict[str, Any]]:
    """执行一轮 100% 纯全任务 8 进程异步协同 TD3 微调，严格仅在 val_dynamic_8 上按 CF-SR 选模。"""
    t0 = time.perf_counter()
    dev = resolve_device(device)
    seed_everything(int(seed) + round_idx * 101)

    base_agent, encoder, base_meta = load_checkpoint(init_ckpt, dev)
    cfg = copy.deepcopy(base_meta["config"])
    cfg["algorithm"]["batch_size"] = 512
    cfg["algorithm"]["actor_lr"] = 2e-5
    cfg["algorithm"]["critic_lr"] = 1e-4 if transfer_mode == "actor_critic" else 3e-4
    cfg["algorithm"]["exploration_noise"] = 0.05

    agent = create_agent(cfg, encoder.state_dim, dev, int(seed) + round_idx * 101)
    agent.actor.load_state_dict(base_agent.actor.state_dict())
    agent.actor_target.load_state_dict(base_agent.actor.state_dict())
    reuse_critic = (transfer_mode == "actor_critic") or (int(round_idx) >= 2 and int(base_meta.get("coevo_round", 0)) >= 1)
    if reuse_critic:
        agent.critic.load_state_dict(base_agent.critic.state_dict())
        agent.critic_target.load_state_dict(base_agent.critic.state_dict())
    anchor_actor = copy.deepcopy(base_agent.actor).eval().requires_grad_(False)

    aux_buf: ReplayBuffer | None = (
        ReplayBuffer(encoder.state_dim, 2, 160000, seed=int(seed) + 991)
        if regret_mode in ("fulltask_dream", "fulltask_regret")
        else None
    )

    obs_cfg = encoder.to_dict()
    lr_cfg = resolve_learning_reward(_coevo_reward_config(reward_profile))
    micro_imaginer: MicroDreamImaginer | None = (
        MicroDreamImaginer(learning_reward_cfg=lr_cfg, horizon=6, seed=int(seed) + 777 + round_idx)
        if regret_mode == "fulltask_dream"
        else None
    )

    dec_cfg_eval = make_coevo_decision_config(
        strategy,
        cap_model_path,
        device=str(dev),
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=True,
    )
    val_nom_suite = json.loads(resolve_suite_paths()["val_dynamic_8"].read_text(encoding="utf-8"))

    def _eval_val() -> dict[str, Any]:
        s_nom, _ = evaluate_suite(agent, encoder, val_nom_suite, decision_config=dec_cfg_eval)
        return s_nom

    base_nom = _eval_val()
    step0_score = _val_selection_key(base_nom)
    best_score: tuple[float, float, float, float] | None = None
    best_step = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best.pt"
    save_meta = copy.deepcopy(base_meta)
    save_meta["config"] = cfg
    save_meta["decision"] = dec_cfg_eval
    save_meta["coevo_round"] = int(round_idx)
    save_meta["regret_mode"] = str(regret_mode)
    agent.save(out_dir / "step0.pt", metadata=save_meta)
    print(
        f"[CoEvo-{regret_mode}-R{round_idx}] Step 0 | val_dynamic_8: SR={base_nom['success_rate']*100:.1f}% "
        f"CF-SR={base_nom['collision_free_success_rate']*100:.1f}% Dmg={base_nom.get('damage_mean', 0):.3f} "
        f"PL={base_nom['success_path_length_mean'] or 0:.1f}m",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    train_seed_base = COEVO_TRAIN_SEED_START + round_idx * 30000
    for wid in range(int(num_envs)):
        p_conn, c_conn = ctx.Pipe()
        proc = ctx.Process(
            target=_fulltask_train_worker,
            args=(c_conn, wid, hard_scene_pool, regret_mode, dec_cfg_eval, obs_cfg, lr_cfg, train_seed_base, int(num_envs)),
            daemon=True,
        )
        proc.start()
        c_conn.close()
        pipes.append(p_conn)
        procs.append(proc)

    try:
        states = np.stack([p.recv()[1] for p in pipes], axis=0)
        steps = 0
        next_eval = int(eval_freq)
        learning_starts = 12000
        actor_unfreeze_step = 24000 if reuse_critic else 48000
        aux_count = 0
        pending_snaps: deque[tuple[dict[str, Any], float]] = deque(maxlen=64)
        last_tr_max = 0.0
        history = [{"step": 0, "val_nom": base_nom}]

        while steps < int(total_steps):
            actions = agent.act_batch(states, deterministic=False)
            for idx, p in enumerate(pipes):
                p.send(("step", actions[idx]))

            if steps >= learning_starts:
                # 微梦境反事实避险推演：每 64 个真实环境步从真实近障快照分叉最多 12 条 H=6 步梦境轨迹
                if micro_imaginer is not None and aux_buf is not None and steps % 64 == 0 and len(pending_snaps) > 0:
                    snaps_batch = [pending_snaps.popleft() for _ in range(min(12, len(pending_snaps)))]
                    dream_trs = micro_imaginer.imagine_batch(agent, snaps_batch, noise_std=0.06)
                    for dtr in dream_trs:
                        aux_buf.add(dtr)
                    aux_count += len(dream_trs)

                allow_actor = steps >= actor_unfreeze_step
                for _ in range(4):
                    if regret_mode == "fulltask_dream":
                        ls = _td3_update_trust_region(
                            agent,
                            anchor_actor,
                            aux_buf=aux_buf,
                            aux_frac=float(micro_dream_frac),
                            lambda_tr=float(lambda_tr),
                            lambda_clip=float(lambda_clip),
                            eps_tr=float(eps_tr),
                            update_actor=allow_actor,
                        )
                        if "tr_max_diff" in ls:
                            last_tr_max = float(ls["tr_max_diff"])
                    else:
                        _td3_update_with_anchor(
                            agent,
                            anchor_actor,
                            prio_buf=aux_buf if regret_mode == "fulltask_regret" else None,
                            prio_frac=0.25 if regret_mode == "fulltask_regret" else 0.0,
                            lambda_bc=lambda_bc,
                            update_actor=allow_actor,
                        )

            next_states = np.empty_like(states)
            for idx, p in enumerate(pipes):
                _, (ns, ts, r, term, trunc, is_prio, micro_snap) = p.recv()
                tr = {
                    "state": states[idx],
                    "action": actions[idx],
                    "reward": r,
                    "next_state": ts,
                    "terminated": term,
                    "truncated": trunc,
                }
                agent.observe(tr)
                if regret_mode == "fulltask_regret" and aux_buf is not None and is_prio:
                    aux_buf.add(tr)
                    aux_count += 1
                if micro_snap is not None:
                    pending_snaps.append(micro_snap)
                next_states[idx] = ns
            states = next_states
            steps += int(num_envs)

            if steps >= next_eval or steps >= int(total_steps):
                s_nom = _eval_val()
                sc = _val_selection_key(s_nom)
                # 仅在 step > 0 的真实微调检查点间选优，严禁把未训练的 Step 0 冒充为本轮 best.pt
                improved = bool(best_score is None or sc > best_score)
                if improved:
                    best_score = sc
                    best_step = int(steps)
                    agent.save(best_ckpt, metadata=save_meta)
                history.append({
                    "step": steps,
                    "val_nom": s_nom,
                    "improved": improved,
                    "beat_step0": bool(sc > step0_score),
                    "aux_transitions": aux_count,
                    "tr_max_diff": last_tr_max,
                })
                print(
                    f"[CoEvo-{regret_mode}-R{round_idx}] Step {steps:6d}/{total_steps} | val_dynamic_8: "
                    f"SR={s_nom['success_rate']*100:.1f}% CF-SR={s_nom['collision_free_success_rate']*100:.1f}% "
                    f"Dmg={s_nom.get('damage_mean', 0):.3f} PL={s_nom['success_path_length_mean'] or 0:.1f}m "
                    f"aux={aux_count} trMax={last_tr_max:.3f} {'*BEST*' if improved else ''}",
                    flush=True,
                )
                next_eval += int(eval_freq)
    finally:
        for p in pipes:
            try:
                p.send(("close", None))
                p.close()
            except Exception:
                pass
        for proc in procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()

    agent.save(out_dir / "latest.pt", metadata=save_meta)
    if best_score is None:
        agent.save(best_ckpt, metadata=save_meta)
        best_score = step0_score
    summary = {
        "round": int(round_idx),
        "regret_mode": str(regret_mode),
        "transfer_mode": transfer_mode,
        "reward_profile": reward_profile,
        "lambda_tr": float(lambda_tr),
        "lambda_clip": float(lambda_clip),
        "eps_tr": float(eps_tr),
        "micro_dream_frac": float(micro_dream_frac),
        "elapsed_seconds": float(time.perf_counter() - t0),
        "aux_transitions": int(aux_count),
        "best_ckpt": str(best_ckpt),
        "best_step": int(best_step),
        "step0_score": list(step0_score),
        "best_score": list(best_score),
        "beat_step0": bool(best_score > step0_score),
        "history": history,
    }
    write_json(out_dir / "round_summary.json", summary)
    return best_ckpt, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="运行 CoEvoPatrol 路线 B 100% 纯全任务闭环公平协同进化")
    parser.add_argument("--td3-init", default=DEFAULT_PRETRAIN_CKPT)
    parser.add_argument("--d0-dataset", default="Results/coevo_experiments/fair_v2/datasets/d0_nominal_24k.npz")
    parser.add_argument("--cap-b-init", default="Results/coevo_experiments/fair_v2/models/r0/coevo_cfm.pt")
    parser.add_argument(
        "--regret-mode",
        choices=("fulltask_dream", "fulltask_regret", "fulltask_uniform"),
        default="fulltask_dream",
    )
    parser.add_argument("--start-round", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--steps-per-round", type=int, default=400000)
    parser.add_argument("--mine-episodes", type=int, default=160)
    parser.add_argument("--calib-legs", type=int, default=10000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--lambda-bc", type=float, default=18.0)
    parser.add_argument("--lambda-tr", type=float, default=1.2)
    parser.add_argument("--lambda-clip", type=float, default=8.0)
    parser.add_argument("--eps-tr", type=float, default=0.22)
    parser.add_argument("--micro-dream-frac", type=float, default=0.20)
    parser.add_argument("--transfer-mode", choices=("actor_critic", "actor_only"), default="actor_critic")
    parser.add_argument("--reward-profile", choices=("scheme_b", "legacy_ecs"), default="scheme_b")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-root", type=Path, default=Path(DEFAULT_COEVO_OUT_ROOT) / "fair_v2" / "coevolution_fulltask_dream")
    args = parser.parse_args(argv)

    out_root = project_path(args.out_root)
    cur_td3 = project_path(args.td3_init)
    cur_cap_b = project_path(args.cap_b_init)
    d0_path = project_path(args.d0_dataset)
    val_nom_suite = json.loads(resolve_suite_paths()["val_dynamic_8"].read_text(encoding="utf-8"))

    round_logs = []
    for r in range(int(args.start_round), int(args.rounds) + 1):
        r_dir = out_root / f"round_{r}"
        print(f"\n================ CoEvo-RouteB 100% Full-Task ({args.regret_mode}) Round {r}/{args.rounds} ================", flush=True)
        if args.regret_mode == "fulltask_regret":
            hard_scenes = mine_regret_full_scenes(
                cur_td3,
                cur_cap_b,
                "coevo_cfm",
                num_episodes=args.mine_episodes,
                num_workers=args.num_envs,
                seed_start=COEVO_REGRET_SEED_START + (r - 1) * 10000,
            )
        else:
            hard_scenes = []

        next_td3, ft_sum = finetune_controller_round(
            cur_td3,
            cur_cap_b,
            "coevo_cfm",
            hard_scenes,
            r_dir / "td3",
            round_idx=r,
            regret_mode=args.regret_mode,
            total_steps=args.steps_per_round,
            num_envs=args.num_envs,
            device=args.device,
            lambda_bc=args.lambda_bc,
            lambda_tr=args.lambda_tr,
            lambda_clip=args.lambda_clip,
            eps_tr=args.eps_tr,
            micro_dream_frac=args.micro_dream_frac,
            transfer_mode=args.transfer_mode,
            reward_profile=args.reward_profile,
        )

        # 校准航段亦采集纯常规分布数据，并与原 D0 锚定合并重校准 OT-CFM
        calib_npz = collect_leg_dataset(
            next_td3,
            r_dir / f"calib_nominal_r{r}.npz",
            num_legs=args.calib_legs,
            num_workers=10,
            seed_start=COEVO_CALIB_SEED_START + 200000 + (r - 1) * 20000,
            include_perturbed=False,
        )
        next_cap_b = r_dir / "models" / "coevo_cfm.pt"
        m_b = train_capability_model(
            "coevo_cfm",
            [calib_npz, d0_path],
            next_cap_b,
            device=args.device,
            epochs=40,
            lr=4e-4,
            seed=r + 30,
            init_from=cur_cap_b,
            round_idx=r,
            anchor_cap=10000,
        )

        # 用新校准后的 OT-CFM 配对新控制器在 val_dynamic_8 上复验
        clear_model_cache()
        ag_new, enc_new, _ = load_checkpoint(next_td3, resolve_device(args.device))
        dec_new = make_coevo_decision_config(
            "coevo_cfm", next_cap_b, device=str(resolve_device(args.device)),
            replan_mode="closed_loop", enable_midleg_replan=False, enable_online_calibration=True,
        )
        val_paired, _ = evaluate_suite(ag_new, enc_new, val_nom_suite, decision_config=dec_new)
        print(
            f"[CoEvo-{args.regret_mode}-R{r}] Paired (TD3_R{r} + CFM_R{r}) val_dynamic_8: "
            f"SR={val_paired['success_rate']*100:.1f}% CF-SR={val_paired['collision_free_success_rate']*100:.1f}% "
            f"Dmg={val_paired.get('damage_mean', 0):.3f} PL={val_paired['success_path_length_mean'] or 0:.1f}m",
            flush=True,
        )

        cur_td3, cur_cap_b = next_td3, next_cap_b
        clear_model_cache()
        round_logs.append({
            "round": r,
            "regret_mode": args.regret_mode,
            "hard_scenes_mined": len(hard_scenes),
            "td3_best": str(cur_td3),
            "cap_b": str(cur_cap_b),
            "ft_summary": ft_sum,
            "cap_b_metrics": m_b,
            "val_paired": val_paired,
        })
        write_json(out_root / "coevolution_manifest.json", {"rounds": round_logs})


if __name__ == "__main__":
    main()
