"""实验 2（exp/02-regret-curriculum）与实验 3（exp/03-error-replay）共用在线能力残差更新引擎。

严格对齐 experiments/CoEvoLoopExperiments.md §3 及审阅口径：
  1. 以冻结 F0（JointFlowMatchingCapability）为底座，严禁修改 F0 任何参数或 buffer（每窗前后校验 SHA256）；
  2. 仅训练冻结编码器表征 h_leg 上的有界 OnlineResidualCapabilityHead（零初始化，v000 与 F0 逐位等价）；
     - 效率残差作用于归一化效率前 4 维 [PL, PT, EC, log1p(Sm)]，有界 [-0.5, +0.5]，仅在成功完整航段上监督；
     - 碰撞 logit 残差有界 [-0.5, +0.5]，在温度缩放前加入样本级 logit：
       sigmoid((coll_logit_s + delta_coll + online_risk_bias) / max(0.2, temp))，
       在全部完整航段上监督，重算均值与 UCB 并统一驱动首跳评分与 0.25/+25 硬门；
  3. 锚点开发子集从本种子 D1 的 train 划分按母回合 episode_id 固定划出，严格排除出拟合与等量混采，
     绝不触碰 D1 的 val_select / val_calib / val_eval、val_dynamic_8 或任何 confirm_v3_600k 场景，
     R（实验 2）与 P（实验 3）同种子共享完全一致的锚点编号、哈希与固定生成采样随机流；
  4. 每次更新保留优化器与最近 3 窗完整记录，按近期数据与非锚点 D1 train 等量混采，
     每窗最多 100 次 Adam(lr=3e-4, batch=128) 更新，20% EMA 混合后在同一批固定输入与生成样本上校验
     锚点碰撞 UCB 绝对变化的 P95 <= 0.03；非有限、无有效训练样本或越界时回滚优化器并保留上版；
  5. 提供共享的确定性隔离航段实测函数 rollout_deterministic_leg：基于 USVEnv.from_decision_snapshot，
     零探索噪声、零主环境污染、严格预算计数，预算截断且结果未知的航段绝不标为安全也不进入能力监督。
"""

from __future__ import annotations

from collections import deque
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from Decision.coevo.features import DEFAULT_SYSID_STATE
from Decision.coevo.models import JointFlowMatchingCapability, OnlineResidualCapabilityHead
from Decision.coevo.selector import CoEvoDreamSelector, load_coevo_model
from Env.env import ENV_PHYSICS_VERSION, USVEnv
from Env.rewards import compute_learning_reward
from experiments.coevo_benchmark.collect_legs import _finalize_leg_record, _snapshot_leg_start
from experiments.coevo_benchmark.input_migration import atomic_write_json, atomic_write_text, sha256_file
from experiments.coevo_benchmark.train_capability import (
    _fixed_threshold_stats,
    _transform_cost_raw,
)
from experiments.coevo_benchmark.policy_conditioning import (
    ConditionedResidualHead, PolicyProbes, fingerprint_diagnostic,
)
from runtime import project_path, resolve_device

DEFAULT_ONLINE_COEVO_CONFIG_PATH = "experiments/coevo_benchmark/configs/online_coevolution_v1.json"


def load_online_coevolution_config(
    config_path: str | Path | None = None,
) -> tuple[dict[str, Any], str, Path]:
    """加载并校验实验 2/3 共用在线协同进化配置文件及其 SHA256。"""
    p = project_path(config_path or DEFAULT_ONLINE_COEVO_CONFIG_PATH).resolve()
    if p.is_symlink() or not p.is_file():
        raise FileNotFoundError(f"在线协同进化配置文件不存在或为符号链接：{p}")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if int(cfg.get("schema_version", -1)) != 1:
        raise ValueError(f"不支持的 online_coevolution schema_version：{cfg.get('schema_version')!r}")
    if cfg.get("physics_version") != ENV_PHYSICS_VERSION:
        raise ValueError(
            f"online_coevolution physics_version 失配：{cfg.get('physics_version')!r} != {ENV_PHYSICS_VERSION!r}"
        )
    return cfg, sha256_file(p), p


def make_mother_episode_id(seed: int, worker_id: int, episode_idx: int) -> int:
    """为在线训练生成的母回合构造全局唯一整数 ID（与 D0/D1/confirm 种子段严格零重叠）。"""
    return 9_000_000_000 + int(seed) * 100_000_000 + int(worker_id) * 1_000_000 + int(episode_idx)


def _canonical_int_list_sha256(values: list[int]) -> str:
    raw = json.dumps([int(x) for x in values], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _module_state_sha256(module: torch.nn.Module) -> str:
    """对模型全部参数与 buffer 按键名升序计算确定性 SHA256，用于强断言 F0 冻结不变。"""
    h = hashlib.sha256()
    sd = module.state_dict()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        arr = sd[k].detach().cpu().contiguous().numpy()
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _atomic_torch_save(payload: Any, dst_path: Path) -> Path:
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        torch.save(payload, tmp_p)
        os.replace(tmp_p, dst)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
        raise
    return dst


def normalize_cost_raw_with_stats(cost_raw: np.ndarray, norm_stats: dict[str, list[float]]) -> np.ndarray:
    """按冻结 F0 的 norm_stats 对 cost_raw=[PL, PT, EC, Sm, S_hinge] 做与 train_capability.py 严格一致的归一化。"""
    c_mean = np.asarray(norm_stats["cost_mean"], dtype=np.float32)
    c_std = np.asarray(norm_stats["cost_std"], dtype=np.float32)
    c_trans = _transform_cost_raw(np.asarray(cost_raw, dtype=np.float32))
    return np.clip((c_trans - c_mean[None, :]) / c_std[None, :], -5.0, 8.0).astype(np.float32)


def build_d1_anchor_split(
    d1_npz_path: str | Path,
    splits_json_path: str | Path,
    *,
    seed: int,
    anchor_episode_fraction: float = 0.10,
    anchor_split_seed_base: int = 20261226,
) -> dict[str, Any]:
    """从本种子 D1 的 train 划分按母回合固定划出独立锚点开发子集（R/P 同种子完全共享且排除出拟合混采）。"""
    d1_p = Path(d1_npz_path)
    sp_p = Path(splits_json_path)
    for p in (d1_p, sp_p):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"D1 数据集或划分文件缺失/为符号链接：{p}")

    sp = json.loads(sp_p.read_text(encoding="utf-8"))
    for req in ("train_episode_ids", "val_select_episode_ids", "val_calib_episode_ids", "val_eval_episode_ids"):
        if req not in sp:
            raise KeyError(f"splits.json 缺少字段 {req}：{sp_p}")

    train_eps = sorted({int(x) for x in sp["train_episode_ids"]})
    val_sel_set = {int(x) for x in sp["val_select_episode_ids"]}
    val_cal_set = {int(x) for x in sp["val_calib_episode_ids"]}
    val_ev_set = {int(x) for x in sp["val_eval_episode_ids"]}
    forbidden_val = val_sel_set | val_cal_set | val_ev_set

    train_set = set(train_eps)
    if train_set & forbidden_val:
        raise RuntimeError(f"splits.json 自身存在 train 与 val 回合重叠：{sp_p}")
    if len(train_eps) < 2:
        raise ValueError(f"D1 train 回合数过少（{len(train_eps)} < 2），无法划出独立锚点子集")

    rng = np.random.default_rng(int(anchor_split_seed_base) + int(seed))
    perm = rng.permutation(np.asarray(train_eps, dtype=np.int64))
    n_anchor = max(1, min(len(train_eps) - 1, int(round(len(train_eps) * float(anchor_episode_fraction)))))
    anchor_eps = sorted(int(x) for x in perm[:n_anchor].tolist())
    mix_train_eps = sorted(int(x) for x in perm[n_anchor:].tolist())
    anchor_set = set(anchor_eps)
    mix_set = set(mix_train_eps)

    if anchor_set & mix_set:
        raise RuntimeError("内部错误：锚点回合与混采训练回合存在重叠")
    if (anchor_set | mix_set) & forbidden_val:
        raise RuntimeError("内部错误：锚点或混采集合触碰了 D1 val_select/val_calib/val_eval")

    need_keys = ("ego", "obs", "obs_mask", "cost_raw", "y_coll", "y_fail", "dmg_delta", "episode_id")
    with np.load(d1_p) as loaded:
        for k in need_keys:
            if k not in loaded:
                raise KeyError(f"D1 npz 缺少字段 {k}：{d1_p}")
        ep_arr = loaded["episode_id"].astype(np.int64)
        anc_mask = np.isin(ep_arr, np.asarray(anchor_eps, dtype=np.int64))
        mix_mask = np.isin(ep_arr, np.asarray(mix_train_eps, dtype=np.int64))
        if bool(np.any(anc_mask & mix_mask)):
            raise RuntimeError("锚点与混采训练行掩码发生重叠")
        val_mask = np.isin(ep_arr, np.asarray(sorted(forbidden_val), dtype=np.int64))
        if bool(np.any(anc_mask & val_mask)) or bool(np.any(mix_mask & val_mask)):
            raise RuntimeError("锚点或混采行掩码触碰了 D1 留出验证集")

        anchor_data: dict[str, np.ndarray] = {}
        mix_train_data: dict[str, np.ndarray] = {}
        for k in need_keys:
            arr = loaded[k]
            dt = np.int64 if k == "episode_id" else np.float32
            anchor_data[k] = np.asarray(arr[anc_mask], dtype=dt)
            mix_train_data[k] = np.asarray(arr[mix_mask], dtype=dt)

    if len(anchor_data["ego"]) == 0 or len(mix_train_data["ego"]) == 0:
        raise RuntimeError(
            f"D1 锚点或混采子集为空：anchor_rows={len(anchor_data['ego'])}, mix_rows={len(mix_train_data['ego'])}"
        )

    meta = {
        "seed": int(seed),
        "d1_npz_sha256": sha256_file(d1_p),
        "splits_json_sha256": sha256_file(sp_p),
        "anchor_episode_fraction": float(anchor_episode_fraction),
        "anchor_split_seed": int(anchor_split_seed_base) + int(seed),
        "d1_train_episode_count": len(train_eps),
        "anchor_episode_count": len(anchor_eps),
        "mix_train_episode_count": len(mix_train_eps),
        "anchor_row_count": int(len(anchor_data["ego"])),
        "mix_train_row_count": int(len(mix_train_data["ego"])),
        "anchor_pos_count": int(np.sum(anchor_data["y_coll"] > 0.5)),
        "mix_train_pos_count": int(np.sum(mix_train_data["y_coll"] > 0.5)),
        "anchor_episode_ids_sha256": _canonical_int_list_sha256(anchor_eps),
        "mix_train_episode_ids_sha256": _canonical_int_list_sha256(mix_train_eps),
        "anchor_episode_ids": anchor_eps,
        "excluded_val_episode_count": len(forbidden_val),
        "zero_overlap_with_mix_and_val_verified": True,
    }
    return {
        "anchor_data": anchor_data,
        "mix_train_data": mix_train_data,
        "anchor_episode_set": anchor_set,
        "forbidden_val_episode_set": forbidden_val,
        "meta": meta,
    }


def rollout_deterministic_leg(
    env_snapshot: dict[str, Any],
    *,
    forced_target_index: int,
    agent: Any,
    encoder: Any,
    step_budget: int,
    max_rollout_steps_per_leg: int = 320,
    learning_reward_cfg: dict[str, Any] | None = None,
    augment_reward: bool = False,
    collect_transitions: bool = False,
    mother_episode_id: int = 0,
    seed: int = 0,
    controller_step: int = 0,
    predictor_version: int = 0,
    source_tag: str = "ordinary",
) -> dict[str, Any]:
    """在完全隔离的决策快照上用当前无探索噪声 TD3 执行确定性单航段实测。

    严格纪律：
      - 绝不修改 env_snapshot 或主环境状态/RNG；
      - 绝不向奖励加入路线遗憾，物理转移严格使用与主训练一致的 compute_learning_reward；
      - 预算截断且结果未知的航段标记 complete_for_capability=False、outcome='budget_truncated_unknown'，
        绝不标为安全、绝不进入能力监督数据集。
    """
    effective_budget = min(int(step_budget), int(max_rollout_steps_per_leg))
    if effective_budget <= 0:
        return {
            "sim_steps_used": 0,
            "reached_cmd": False,
            "had_collision": False,
            "damage_delta": 0.0,
            "paralyzed": False,
            "terminated": False,
            "truncated": False,
            "budget_truncated": True,
            "complete_for_capability": False,
            "outcome": "budget_truncated_unknown",
            "termination_reason": "zero_budget",
            "capability_record": None,
            "transitions": [],
            "target_index": int(forced_target_index),
            "mother_episode_id": int(mother_episode_id),
        }

    fork_env = USVEnv.from_decision_snapshot(
        env_snapshot,
        target_selector=None,
        forced_target_index=int(forced_target_index),
    )
    transitions: list[dict[str, Any]] = []
    steps_used = 0
    reached_cmd = False
    leg_had_collision = False
    terminated = False
    truncated = False
    term_reason: str | None = None
    try:
        start_damage = float(fork_env.damage)
        prev_step_collision = bool(fork_env.step_collision)
        target_pos = fork_env._target_position().copy()
        # 严格在首步执行前提取零泄露决策前特征快照，并复用快照边界已采样的初始观测（仅重定向目标，不二次推进感知 RNG）
        leg_snap = _snapshot_leg_start(fork_env, target_pos, DEFAULT_SYSID_STATE, is_immediate=True)
        obs = fork_env.get_snapshot_initial_observation()
        state = encoder(obs)

        for _ in range(effective_budget):
            action = np.asarray(agent.act(state, deterministic=True), dtype=np.float32)
            before_metrics = (
                {
                    "energy_proxy": float(fork_env.energy_proxy),
                    "path_smoothness": float(fork_env.path_smoothness),
                    "damage": float(fork_env.damage),
                }
                if augment_reward
                else None
            )
            next_obs, reward, terminated, truncated, info = fork_env.step(action)
            steps_used += 1
            if augment_reward:
                learn_reward, _ = compute_learning_reward(
                    reward,
                    before_metrics,
                    info,
                    learning_reward_cfg,
                    prev_step_collision=prev_step_collision,
                    native_collision_penalty=float(fork_env.collision_penalty),
                )
            else:
                learn_reward = float(reward)
            step_coll = bool(info.get("step_collision", False))
            prev_step_collision = step_coll
            if step_coll:
                leg_had_collision = True
            next_state = encoder(next_obs)

            if collect_transitions:
                transitions.append(
                    {
                        "state": state.copy(),
                        "action": action.copy(),
                        "reward": float(learn_reward),
                        "next_state": next_state.copy(),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                    }
                )
            state = next_state
            term_reason = info.get("termination_reason")

            reached_cmd = bool(
                (int(forced_target_index) >= 0 and int(fork_env.visited[int(forced_target_index)]) == 1)
                or (int(forced_target_index) == -1 and bool(info.get("success", False)))
            )
            if reached_cmd or terminated or truncated:
                break

        damage_delta = max(0.0, float(fork_env.damage) - start_damage)
        paralyzed = bool(fork_env.paralyzed)
        ended_naturally = bool(reached_cmd or terminated or truncated)
        budget_truncated = bool(not ended_naturally)
        collided_or_damaged = bool(leg_had_collision or (damage_delta > 1e-6) or paralyzed)

        if collided_or_damaged:
            outcome = "collided_or_damaged"
        elif reached_cmd:
            outcome = "safe_reached"
        elif ended_naturally:
            outcome = "failed_timeout"
        else:
            outcome = "budget_truncated_unknown"

        # 仅自然结束的完整航段允许进入能力监督；预算截断航段绝不标为安全也不入库
        complete_for_capability = bool(ended_naturally and steps_used >= 1)
        cap_rec: dict[str, Any] | None = None
        if complete_for_capability:
            leg_success = bool(reached_cmd and not paralyzed)
            cap_rec = _finalize_leg_record(
                fork_env,
                leg_snap,
                leg_success=leg_success,
                regime_id=2,
                episode_id=int(mother_episode_id),
            )
            # 覆盖 y_coll 确保包含本段真实碰撞/损伤/轨迹碰撞全部信号
            if collided_or_damaged:
                cap_rec["y_coll"] = np.float32(1.0)
            cap_rec["meta"] = {
                "seed": int(seed),
                "mother_episode_id": int(mother_episode_id),
                "controller_step": int(controller_step),
                "predictor_version": int(predictor_version),
                "target_index": int(forced_target_index),
                "source_tag": str(source_tag),
                "outcome": outcome,
                "termination_reason": term_reason,
                "steps_used": int(steps_used),
            }

        return {
            "sim_steps_used": int(steps_used),
            "reached_cmd": bool(reached_cmd),
            "had_collision": bool(leg_had_collision),
            "damage_delta": float(damage_delta),
            "paralyzed": bool(paralyzed),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "budget_truncated": bool(budget_truncated),
            "complete_for_capability": bool(complete_for_capability),
            "outcome": outcome,
            "termination_reason": term_reason,
            "capability_record": cap_rec,
            "transitions": transitions if collect_transitions else [],
            "target_index": int(forced_target_index),
            "mother_episode_id": int(mother_episode_id),
            "path_length_delta": max(0.0, float(fork_env.path_length) - float(leg_snap["pl"])),
            "elapsed_time_delta": max(0.0, float(fork_env.elapsed_time) - float(leg_snap["pt"])),
        }
    finally:
        fork_env.close()


def _compute_ucb_from_logits(
    base_coll_logit_s: torch.Tensor,
    delta_coll: torch.Tensor,
    *,
    temp: float,
    kappa: float,
    cvar_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """与 JointFlowMatchingCapability.predict 严格逐公式一致的温度前残差碰撞均值与 UCB 计算。"""
    coll_logit_s = base_coll_logit_s + delta_coll  # (B, K)
    p_coll_s = torch.sigmoid(coll_logit_s / max(0.2, float(temp)))
    K = int(p_coll_s.shape[1])
    k_tail = max(1, int(math.ceil(K * float(cvar_alpha))))
    p_coll_mean = p_coll_s.mean(dim=1).clamp(1e-4, 0.999)
    p_coll_cvar = torch.topk(p_coll_s, k_tail, dim=1).values.mean(dim=1)
    p_coll_std = p_coll_s.std(dim=1, unbiased=False)
    p_coll_ucb = (0.5 * p_coll_cvar + 0.5 * (p_coll_mean + float(kappa) * p_coll_std)).clamp(1e-4, 0.999)
    return p_coll_mean, p_coll_ucb


class OnlineCapabilityUpdater:
    """实验 2/3 共用的冻结 F0 有界在线残差更新器（带固定锚点 P95 信任域门控与不可变版本发布）。"""

    def __init__(
        self,
        *,
        f0_path: str | Path,
        d1_npz_path: str | Path,
        splits_json_path: str | Path,
        online_cfg: dict[str, Any],
        seed: int,
        device: str | torch.device,
        versions_dir: str | Path,
        expected_f0_sha256: str | None = None,
        probes: PolicyProbes | None = None,
    ) -> None:
        self.seed = int(seed)
        self.device = resolve_device(device)
        self.online_cfg = copy.deepcopy(online_cfg)
        self.shared_cfg = dict(self.online_cfg["shared_online_capability"])
        self.versions_dir = Path(versions_dir)
        self.versions_dir.mkdir(parents=True, exist_ok=True)

        self.f0_path = project_path(f0_path).resolve()
        if self.f0_path.is_symlink() or not self.f0_path.is_file():
            raise FileNotFoundError(f"冻结 F0 检查点缺失或为符号链接：{self.f0_path}")
        self.f0_sha256 = sha256_file(self.f0_path)
        if expected_f0_sha256 is not None and self.f0_sha256 != str(expected_f0_sha256):
            raise RuntimeError(f"F0 SHA256 失配：{self.f0_sha256} != {expected_f0_sha256}")

        # 独立加载冻结 F0 副本，确保不污染外部缓存且所有参数严格 requires_grad=False
        payload = torch.load(self.f0_path, map_location="cpu", weights_only=False)
        if str(payload.get("model_type")) != "coevo_cfm":
            raise ValueError(f"在线残差更新仅支持 coevo_cfm 底座，收到：{payload.get('model_type')!r}")
        arch = dict(payload.get("arch") or {})
        self.norm_stats = dict(payload["norm_stats"])
        self.base_model = JointFlowMatchingCapability(
            hidden_dim=int(arch.get("hidden_dim", 128)),
            flow_dim=int(arch.get("flow_dim", 256)),
            num_blocks=int(arch.get("num_blocks", 4)),
        )
        self.base_model.load_state_dict(payload["state_dict"])
        self.base_model.to(self.device)
        self.base_model.eval()
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        self.frozen_f0_state_sha256 = _module_state_sha256(self.base_model)
        self.coll_temperature = float(self.base_model.coll_temperature.item())
        self.hidden_dim = int(self.base_model.hidden_dim)

        # 构建固定母回合锚点与非锚点 D1 train 混采池（R 与 P 同种子完全一致）
        split_pack = build_d1_anchor_split(
            d1_npz_path,
            splits_json_path,
            seed=self.seed,
            anchor_episode_fraction=float(self.shared_cfg["anchor_episode_fraction"]),
            anchor_split_seed_base=int(self.shared_cfg["anchor_split_seed_base"]),
        )
        self.anchor_meta = split_pack["meta"]
        self.anchor_episode_set: set[int] = split_pack["anchor_episode_set"]
        self.forbidden_val_episode_set: set[int] = split_pack["forbidden_val_episode_set"]
        self.anchor_sample_seed = int(self.shared_cfg["anchor_sample_seed_base"]) + self.seed
        self.anchor_meta["anchor_sample_seed"] = int(self.anchor_sample_seed)
        self.fit_rng = np.random.default_rng(int(self.shared_cfg["fit_seed_base"]) + self.seed)

        # 一次性预计算冻结 F0 在固定锚点集（K=8）与非锚点 D1 混采池（K=fit_num_samples）上的特征与生成样本
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            self._anchor_cache = self._precompute_base_cache(
                split_pack["anchor_data"],
                num_samples=int(self.shared_cfg["anchor_eval_num_samples"]),
                num_steps=int(self.shared_cfg["anchor_eval_num_steps"]),
                sample_seed=self.anchor_sample_seed,
            )
            self._d1_mix_cache = self._precompute_base_cache(
                split_pack["mix_train_data"],
                num_samples=int(self.shared_cfg["fit_num_samples"]),
                num_steps=int(self.shared_cfg["fit_num_steps"]),
                sample_seed=int(self.shared_cfg["fit_seed_base"]) + self.seed,
            )

        # 零初始化有界在线残差头与持久 Adam 优化器
        head_kwargs = {
            "hidden_dim": self.hidden_dim,
            "bottleneck_dim": int(self.shared_cfg["residual_bottleneck_dim"]),
            "eff_bound": float(self.shared_cfg["eff_residual_bound"]),
            "coll_bound": float(self.shared_cfg["coll_logit_residual_bound"]),
        }
        self.probes = probes
        self.head_class = ConditionedResidualHead if probes is not None else OnlineResidualCapabilityHead
        self.head_arch = dict(head_kwargs)
        self.published_head = self.head_class(**head_kwargs).to(self.device)
        self.published_head.eval()
        self.working_head = self.head_class(**head_kwargs).to(self.device)
        self.working_head.load_state_dict(self.published_head.state_dict())
        self.optimizer = torch.optim.Adam(
            self.working_head.parameters(),
            lr=float(self.shared_cfg["learning_rate"]),
        )

        # 最近 3 窗的完整确定性航段缓存（已预计算 F0 冻结输出）
        self.recent_windows: deque[dict[str, Any]] = deque(
            maxlen=max(1, int(self.shared_cfg["recent_windows_keep"]))
        )
        self.published_version_id: int = 0
        self.published_version_path: Path | None = None
        self.published_version_sha256: str | None = None
        self.version_history: list[dict[str, Any]] = []
        self.window_reports: list[dict[str, Any]] = []

        # 立即落盘不可变零残差基线 v000.pt（500k 初始版本与冻结 F0 严格等价）
        self._publish_version_file(
            version_id=0,
            trigger_step=0,
            window_idx=0,
            p95_delta_ucb=0.0,
            note="zero_init_initial_version",
        )

    def assert_f0_frozen(self) -> None:
        got = _module_state_sha256(self.base_model)
        if got != self.frozen_f0_state_sha256:
            raise RuntimeError(f"冻结 F0 底座参数被意外修改：{got} != {self.frozen_f0_state_sha256}")

    @torch.no_grad()
    def _precompute_base_cache(
        self,
        data: dict[str, np.ndarray],
        *,
        num_samples: int,
        num_steps: int,
        sample_seed: int,
    ) -> dict[str, np.ndarray]:
        """用冻结 F0 预计算 (h_leg, base_cost_mean, base_coll_logit_s) 及归一化监督目标（存在 CPU 省显存）。"""
        self.base_model.eval()
        ego_all = np.asarray(data["ego"], dtype=np.float32)
        obs_all = np.asarray(data["obs"], dtype=np.float32)
        mask_all = np.asarray(data["obs_mask"], dtype=np.float32)
        cost_norm = normalize_cost_raw_with_stats(data["cost_raw"], self.norm_stats)
        y_coll = np.asarray(data["y_coll"], dtype=np.float32)
        y_fail = np.asarray(data["y_fail"], dtype=np.float32)
        ep_ids = np.asarray(data["episode_id"], dtype=np.int64)

        N = len(ego_all)
        bsz = int(self.shared_cfg.get("anchor_eval_batch_size", 256))
        gen = torch.Generator(device=self.device).manual_seed(int(sample_seed))

        h_list, cmean_list, logit_list = [], [], []
        for st in range(0, N, bsz):
            ed = min(N, st + bsz)
            t_e = torch.from_numpy(ego_all[st:ed]).to(self.device)
            t_o = torch.from_numpy(obs_all[st:ed]).to(self.device)
            t_m = torch.from_numpy(mask_all[st:ed]).to(self.device)
            h = self.base_model.encoder(t_e, t_o, t_m)
            B = h.shape[0]
            K = int(num_samples)
            samples = self.base_model.sample_joint(h, num_samples=K, num_steps=int(num_steps), generator=gen)
            traj_s = samples[:, :, :32]
            cost_mean = samples[:, :, 39:44].mean(dim=1)
            h_rep = h.unsqueeze(1).expand(B, K, -1)
            ver_in = torch.cat([h_rep, traj_s], dim=-1).reshape(B * K, -1)
            ver_l = self.base_model.real_verifier(ver_in).view(B, K, 3)[:, :, 0]
            pri_l = self.base_model.prior_risk_head(h)[:, 0:1]
            coll_logit_s = 0.6 * ver_l + 0.4 * pri_l

            h_list.append(h.cpu().numpy().astype(np.float32))
            cmean_list.append(cost_mean.cpu().numpy().astype(np.float32))
            logit_list.append(coll_logit_s.cpu().numpy().astype(np.float32))

        return {
            "h_leg": np.concatenate(h_list, axis=0),
            "base_cost_mean": np.concatenate(cmean_list, axis=0),
            "base_coll_logit_s": np.concatenate(logit_list, axis=0),
            "cost_norm": cost_norm,
            "y_coll": y_coll,
            "y_fail": y_fail,
            "episode_id": ep_ids,
        }

    @torch.no_grad()
    def evaluate_head_on_anchor(self, head: OnlineResidualCapabilityHead) -> dict[str, Any]:
        """在固定锚点输入与固定生成样本上评估残差头碰撞均值、UCB 及 0.25 阈值误报/漏报/越限率。"""
        head.eval()
        h_all = self._anchor_cache["h_leg"]
        logit_all = self._anchor_cache["base_coll_logit_s"]
        y_coll = self._anchor_cache["y_coll"]
        N = len(h_all)
        bsz = int(self.shared_cfg.get("anchor_eval_batch_size", 256))
        kappa = float(self.shared_cfg["anchor_eval_kappa"])
        cvar_alpha = float(self.shared_cfg["anchor_eval_cvar_alpha"])

        pm_list, pu_list, de_list, dc_list = [], [], [], []
        for st in range(0, N, bsz):
            ed = min(N, st + bsz)
            t_h = torch.from_numpy(h_all[st:ed]).to(self.device)
            t_l = torch.from_numpy(logit_all[st:ed]).to(self.device)
            de, dc = head(t_h)
            pm, pu = _compute_ucb_from_logits(
                t_l, dc, temp=self.coll_temperature, kappa=kappa, cvar_alpha=cvar_alpha
            )
            pm_list.append(pm.cpu().numpy())
            pu_list.append(pu.cpu().numpy())
            de_list.append(de.cpu().numpy())
            dc_list.append(dc.cpu().numpy())

        p_mean = np.concatenate(pm_list, axis=0).astype(np.float64)
        p_ucb = np.concatenate(pu_list, axis=0).astype(np.float64)
        d_eff = np.concatenate(de_list, axis=0).astype(np.float64)
        d_coll = np.concatenate(dc_list, axis=0).astype(np.float64)

        all_finite = bool(
            np.all(np.isfinite(p_mean))
            and np.all(np.isfinite(p_ucb))
            and np.all(np.isfinite(d_eff))
            and np.all(np.isfinite(d_coll))
        )
        if not all_finite:
            return {"finite": False, "p_coll_mean": p_mean, "p_coll_ucb": p_ucb}

        st25 = _fixed_threshold_stats(y_coll, p_ucb, 0.25)
        pm_clip = np.clip(p_mean, 1e-4, 0.999)
        nll = float(-np.mean(y_coll * np.log(pm_clip) + (1.0 - y_coll) * np.log(1.0 - pm_clip)))
        brier = float(np.mean((pm_clip - y_coll) ** 2))
        return {
            "finite": True,
            "p_coll_mean": p_mean,
            "p_coll_ucb": p_ucb,
            "infeasible_rate_025": float(np.mean(p_ucb > 0.25)),
            "fpr_at_025": st25["actual_fpr"],
            "fnr_at_025": st25["fnr"],
            "coll_nll": nll,
            "coll_brier": brier,
            "mean_p_coll_ucb": float(np.mean(p_ucb)),
            "max_abs_delta_eff": float(np.max(np.abs(d_eff))),
            "max_abs_delta_coll": float(np.max(np.abs(d_coll))),
        }

    def compute_first_hop_change_rate(
        self,
        decision_snapshots: list[dict[str, Any]],
        old_head: OnlineResidualCapabilityHead,
        new_head: OnlineResidualCapabilityHead,
        *,
        limit: int | None = None,
        rng_seed: int = 0,
    ) -> dict[str, Any]:
        """在同一组窗口决策上下文与配对随机流下比较新旧残差头首跳选点变化率（零额外仿真步）。"""
        max_n = int(limit if limit is not None else self.shared_cfg.get("first_hop_flip_eval_limit", 32))
        if not decision_snapshots or max_n <= 0:
            return {"evaluated": 0, "flipped": 0, "flip_rate": None}

        sample_snaps = decision_snapshots[:max_n]
        sel_cfg = {
            "strategy": "coevo_cfm",
            "model_path": str(self.f0_path),
            "device": str(self.device),
            "replan_mode": "closed_loop",
            "enable_midleg_replan": False,
            "enable_online_calibration": False,
            "enable_nearfield_stress": False,
            "record_regret": False,
            "seed": int(rng_seed),
        }
        sel = CoEvoDreamSelector(sel_cfg)
        evaluated = 0
        flipped = 0
        old_infeas = 0
        new_infeas = 0
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            for idx, snap in enumerate(sample_snaps):
                rem_count = int(np.sum(np.asarray(snap["visited"]) == 0))
                if rem_count < 2:
                    continue
                tmp_env = USVEnv.from_decision_snapshot(snap, target_selector=None)
                try:
                    ctx = tmp_env.decision_context()
                finally:
                    tmp_env.close()
                sel._reset_episode_state(keep_online=False)
                sel._online_residual_head = old_head
                sel._rng_gen = torch.Generator(device=sel.device).manual_seed(int(rng_seed) + idx)
                c_old = int(sel(ctx))
                infeas_old = bool(sel._active_leg_pred and not sel._active_leg_pred.get("feasible", True))

                sel._reset_episode_state(keep_online=False)
                sel._online_residual_head = new_head
                sel._rng_gen = torch.Generator(device=sel.device).manual_seed(int(rng_seed) + idx)
                c_new = int(sel(ctx))
                infeas_new = bool(sel._active_leg_pred and not sel._active_leg_pred.get("feasible", True))

                evaluated += 1
                if c_old != c_new:
                    flipped += 1
                old_infeas += int(infeas_old)
                new_infeas += int(infeas_new)
        return {
            "evaluated": int(evaluated),
            "flipped": int(flipped),
            "flip_rate": (float(flipped / evaluated) if evaluated > 0 else None),
            "old_chosen_infeasible_count": int(old_infeas),
            "new_chosen_infeasible_count": int(new_infeas),
        }

    def _publish_version_file(
        self,
        *,
        version_id: int,
        trigger_step: int,
        window_idx: int,
        p95_delta_ucb: float,
        note: str = "",
    ) -> tuple[Path, str]:
        v_path = (self.versions_dir / f"v{int(version_id):03d}.pt").resolve()
        if v_path.exists():
            raise FileExistsError(f"拒绝覆盖已发布的不可变在线残差版本：{v_path}")
        payload = {
            "schema_version": 1,
            "version_id": int(version_id),
            "seed": int(self.seed),
            "trigger_step": int(trigger_step),
            "window_idx": int(window_idx),
            "f0_sha256": self.f0_sha256,
            "anchor_episode_ids_sha256": self.anchor_meta["anchor_episode_ids_sha256"],
            "p95_delta_ucb": float(p95_delta_ucb),
            "ema_alpha": float(self.shared_cfg["ema_alpha"]),
            "note": str(note),
            "arch": copy.deepcopy(self.head_arch),
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.published_head.state_dict().items()},
        }
        if self.probes is not None:
            # worker 读取普通头，训练侧仍保留完整条件参数供复核。
            payload["policy"] = {
                "probe_sha256": self.probes.digest,
                "reference_step": self.probes.reference_step,
                "controller_step": trigger_step or self.probes.reference_step,
                "fingerprint": self.published_head.active_z.cpu().clone(),
                "full_state_dict": payload["state_dict"],
            }
            payload["state_dict"] = self.published_head.folded_state()
        _atomic_torch_save(payload, v_path)
        v_sha = sha256_file(v_path)
        atomic_write_text(v_path.with_suffix(".sha256"), f"{v_sha}  {v_path.name}\n")
        self.published_version_id = int(version_id)
        self.published_version_path = v_path
        self.published_version_sha256 = v_sha
        rec = {
            "version_id": int(version_id),
            "trigger_step": int(trigger_step),
            "window_idx": int(window_idx),
            "version_path": str(v_path),
            "version_relpath_from_versions_dir": v_path.name,
            "version_sha256": v_sha,
            "p95_delta_ucb": float(p95_delta_ucb),
            "note": str(note),
        }
        self.version_history.append(rec)
        return v_path, v_sha

    @staticmethod
    def _records_to_arrays(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        return {
            "ego": np.stack([np.asarray(r["ego"], dtype=np.float32) for r in records], axis=0),
            "obs": np.stack([np.asarray(r["obs"], dtype=np.float32) for r in records], axis=0),
            "obs_mask": np.stack([np.asarray(r["obs_mask"], dtype=np.float32) for r in records], axis=0),
            "cost_raw": np.stack([np.asarray(r["cost_raw"], dtype=np.float32) for r in records], axis=0),
            "y_coll": np.asarray([float(r["y_coll"]) for r in records], dtype=np.float32),
            "y_fail": np.asarray([float(r["y_fail"]) for r in records], dtype=np.float32),
            "episode_id": np.asarray([int(r["episode_id"]) for r in records], dtype=np.int64),
        }

    def update_window(
        self,
        *,
        window_idx: int,
        trigger_step: int,
        new_records: list[dict[str, Any]],
        decision_snapshots_for_flip: list[dict[str, Any]] | None = None,
        max_updates_override: int | None = None,
        policy_z: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """执行一次窗口在线残差更新（等量混采 + 20% EMA + 固定锚点 P95<=0.03 门控 + 不可变发布）。"""
        t0 = time.perf_counter()
        self.assert_f0_frozen()

        if (policy_z is None) != (self.probes is None):
            raise ValueError("条件化设置与本窗策略指纹不匹配")
        if policy_z is not None:
            if policy_z.shape != (16,) or not np.isfinite(policy_z).all():
                raise ValueError("本窗策略指纹无效")
            if any(r.get("meta", {}).get("controller_step") != trigger_step
                   or r["meta"].get("seed") != self.seed for r in new_records):
                raise ValueError("在线样本与控制器版本或种子失配")
        old_eval = self.evaluate_head_on_anchor(self.published_head)
        if not old_eval["finite"]:
            raise RuntimeError("当前已发布残差头在锚点上出现非有限数值")

        # 过滤非法/非有限样本；无有效样本则明确拒绝并保留上版
        valid_recs: list[dict[str, Any]] = []
        non_finite_dropped = 0
        for r in new_records:
            ok = True
            for k in ("ego", "obs", "obs_mask", "cost_raw"):
                if not bool(np.all(np.isfinite(r[k]))):
                    ok = False
                    break
            if ok and not (math.isfinite(float(r["y_coll"])) and math.isfinite(float(r["y_fail"]))):
                ok = False
            if ok:
                eid = int(r["episode_id"])
                if eid in self.anchor_episode_set or eid in self.forbidden_val_episode_set:
                    raise RuntimeError(f"在线新增样本 mother_episode_id={eid} 与锚点或留出验证集重叠")
                valid_recs.append(r)
            else:
                non_finite_dropped += 1

        if not valid_recs:
            rep = {
                "window_idx": int(window_idx),
                "trigger_step": int(trigger_step),
                "accepted": False,
                "reject_reason": "no_valid_training_samples",
                "new_records_count": 0,
                "non_finite_dropped": int(non_finite_dropped),
                "recent_pool_size": int(sum(len(w["h_leg"]) for w in self.recent_windows)),
                "updates_run": 0,
                "published_version_id": int(self.published_version_id),
                "version_path": str(self.published_version_path),
                "version_sha256": self.published_version_sha256,
                "p95_delta_ucb": 0.0,
                "p50_delta_ucb": 0.0,
                "max_delta_ucb": 0.0,
                "anchor_old": {k: v for k, v in old_eval.items() if k not in ("p_coll_mean", "p_coll_ucb")},
                "anchor_new": {k: v for k, v in old_eval.items() if k not in ("p_coll_mean", "p_coll_ucb")},
                "first_hop_flip": {"evaluated": 0, "flipped": 0, "flip_rate": None},
                "wall_seconds": float(time.perf_counter() - t0),
            }
            self.window_reports.append(rep)
            return rep

        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            rec_arrays = self._records_to_arrays(valid_recs)
            rec_cache = self._precompute_base_cache(
                rec_arrays,
                num_samples=int(self.shared_cfg["fit_num_samples"]),
                num_steps=int(self.shared_cfg["fit_num_steps"]),
                sample_seed=int(self.shared_cfg["fit_seed_base"]) + self.seed * 100 + int(window_idx),
            )
            if policy_z is not None:
                rec_cache["policy_z"] = np.repeat(policy_z[None, :], len(valid_recs), axis=0)
                rec_cache["controller_step"] = np.array([trigger_step], dtype=np.int64)
                z_t = torch.as_tensor(policy_z, dtype=torch.float32, device=self.device)
                diagnostic = fingerprint_diagnostic(self.published_head, rec_cache, z_t, self.coll_temperature)
            self.recent_windows.append(rec_cache)
            if policy_z is not None:
                recent_z = np.concatenate([w["policy_z"] for w in self.recent_windows])

            # 合并最近 3 窗的在线完整航段
            recent_h = np.concatenate([w["h_leg"] for w in self.recent_windows], axis=0)
            recent_cmean = np.concatenate([w["base_cost_mean"] for w in self.recent_windows], axis=0)
            recent_logits = np.concatenate([w["base_coll_logit_s"] for w in self.recent_windows], axis=0)
            recent_cnorm = np.concatenate([w["cost_norm"] for w in self.recent_windows], axis=0)
            recent_ycoll = np.concatenate([w["y_coll"] for w in self.recent_windows], axis=0)
            recent_yfail = np.concatenate([w["y_fail"] for w in self.recent_windows], axis=0)

            d1_h = self._d1_mix_cache["h_leg"]
            d1_cmean = self._d1_mix_cache["base_cost_mean"]
            d1_logits = self._d1_mix_cache["base_coll_logit_s"]
            d1_cnorm = self._d1_mix_cache["cost_norm"]
            d1_ycoll = self._d1_mix_cache["y_coll"]
            d1_yfail = self._d1_mix_cache["y_fail"]

            n_rec = len(recent_h)
            n_d1 = len(d1_h)

            # 保存更新前的 working_head 与优化器快照，若本窗被拒可无损回滚
            prev_pub_sd = {k: v.detach().clone() for k, v in self.published_head.state_dict().items()}
            prev_work_sd = {k: v.detach().clone() for k, v in self.working_head.state_dict().items()}
            prev_opt_sd = copy.deepcopy(self.optimizer.state_dict())
            self.working_head.load_state_dict(prev_pub_sd)
            self.working_head.train()

            max_upd = int(
                max_updates_override
                if max_updates_override is not None
                else self.shared_cfg["max_updates_per_window"]
            )
            bsz = int(self.shared_cfg["batch_size"])
            half_rec = bsz // 2
            half_d1 = bsz - half_rec
            eff_w = float(self.shared_cfg["eff_loss_weight"])
            coll_w = float(self.shared_cfg["coll_loss_weight"])
            pos_w = float(self.shared_cfg.get("coll_pos_weight", 1.0))
            grad_clip = float(self.shared_cfg.get("grad_clip_norm", 2.0))
            t_eff = max(0.2, float(self.coll_temperature))

            losses_total: list[float] = []
            losses_coll: list[float] = []
            losses_eff: list[float] = []
            non_finite_hit = False

            for _ in range(max_upd):
                idx_r = self.fit_rng.integers(0, n_rec, size=half_rec)
                idx_d = self.fit_rng.integers(0, n_d1, size=half_d1)

                h_b = torch.from_numpy(np.concatenate([recent_h[idx_r], d1_h[idx_d]], axis=0)).to(self.device)
                cm_b = torch.from_numpy(
                    np.concatenate([recent_cmean[idx_r], d1_cmean[idx_d]], axis=0)
                ).to(self.device)
                lg_b = torch.from_numpy(
                    np.concatenate([recent_logits[idx_r], d1_logits[idx_d]], axis=0)
                ).to(self.device)
                cn_b = torch.from_numpy(
                    np.concatenate([recent_cnorm[idx_r], d1_cnorm[idx_d]], axis=0)
                ).to(self.device)
                yc_b = torch.from_numpy(
                    np.concatenate([recent_ycoll[idx_r], d1_ycoll[idx_d]], axis=0)
                ).to(self.device)
                yf_b = torch.from_numpy(
                    np.concatenate([recent_yfail[idx_r], d1_yfail[idx_d]], axis=0)
                ).to(self.device)

                if policy_z is None:
                    delta_eff, delta_coll = self.working_head(h_b)
                else:
                    # D1 全部来自 500k Actor，其相对指纹严格为零。
                    z_b = np.concatenate([recent_z[idx_r], np.zeros((len(idx_d), 16), dtype=np.float32)])
                    delta_eff, delta_coll = self.working_head(h_b, torch.as_tensor(z_b, device=self.device))
                # 1) 碰撞监督（全部完整航段，温度缩放前加残差并与 predict 概率路径严格一致）
                p_coll_mean = torch.sigmoid((lg_b + delta_coll) / t_eff).mean(dim=1).clamp(1e-5, 1.0 - 1e-5)
                bce_raw = F.binary_cross_entropy(p_coll_mean, yc_b, reduction="none")
                if abs(pos_w - 1.0) > 1e-6:
                    w_pos = 1.0 + (pos_w - 1.0) * yc_b
                    loss_coll = (bce_raw * w_pos).mean()
                else:
                    loss_coll = bce_raw.mean()

                # 2) 效率监督（仅在成功完整航段 y_fail < 0.5 上监督前 4 维归一化效率）
                succ_mask = (1.0 - yf_b).clamp(0.0, 1.0)
                if float(succ_mask.sum().item()) > 0.5:
                    pred_eff = cm_b[:, :4] + delta_eff
                    err_eff = F.smooth_l1_loss(pred_eff, cn_b[:, :4], reduction="none").mean(dim=-1)
                    loss_eff = (err_eff * succ_mask).sum() / succ_mask.sum().clamp_min(1.0)
                else:
                    loss_eff = torch.zeros((), device=self.device)

                loss = coll_w * loss_coll + eff_w * loss_eff
                if not bool(torch.isfinite(loss).all().item()):
                    non_finite_hit = True
                    break

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.working_head.parameters(), grad_clip)
                self.optimizer.step()

                if not all(bool(torch.isfinite(p).all().item()) for p in self.working_head.parameters()):
                    non_finite_hit = True
                    break

                losses_total.append(float(loss.detach().item()))
                losses_coll.append(float(loss_coll.detach().item()))
                losses_eff.append(float(loss_eff.detach().item()))

            self.assert_f0_frozen()
            if non_finite_hit:
                self.working_head.load_state_dict(prev_work_sd)
                self.optimizer.load_state_dict(prev_opt_sd)
                rep = {
                    "window_idx": int(window_idx),
                    "trigger_step": int(trigger_step),
                    "accepted": False,
                    "reject_reason": "non_finite_training_state",
                    "new_records_count": int(len(valid_recs)),
                    "non_finite_dropped": int(non_finite_dropped),
                    "recent_pool_size": int(n_rec),
                    "updates_run": len(losses_total),
                    "published_version_id": int(self.published_version_id),
                    "version_path": str(self.published_version_path),
                    "version_sha256": self.published_version_sha256,
                    "p95_delta_ucb": None,
                    "p50_delta_ucb": None,
                    "max_delta_ucb": None,
                    "anchor_old": {k: v for k, v in old_eval.items() if k not in ("p_coll_mean", "p_coll_ucb")},
                    "anchor_new": None,
                    "first_hop_flip": {"evaluated": 0, "flipped": 0, "flip_rate": None},
                    "wall_seconds": float(time.perf_counter() - t0),
                }
                self.window_reports.append(rep)
                return rep

            # 20% EMA 混合候选参数并在固定锚点上检验 P95 <= 0.03 信任域
            alpha = float(self.shared_cfg["ema_alpha"])
            cand_sd = self.working_head.state_dict()
            ema_sd: dict[str, torch.Tensor] = {}
            for k, v_old in prev_pub_sd.items():
                v_cand = cand_sd[k]
                if torch.is_floating_point(v_old):
                    ema_sd[k] = ((1.0 - alpha) * v_old + alpha * v_cand).detach().clone()
                else:
                    ema_sd[k] = v_cand.detach().clone()

            ema_head = self.head_class(**self.head_arch).to(self.device)
            ema_head.load_state_dict(ema_sd)
            if policy_z is not None:
                ema_head.active_z.copy_(z_t)
            ema_head.eval()
            new_eval = self.evaluate_head_on_anchor(ema_head)

            if not new_eval["finite"]:
                self.working_head.load_state_dict(prev_work_sd)
                self.optimizer.load_state_dict(prev_opt_sd)
                accepted = False
                reject_reason = "non_finite_anchor_eval"
                p95_d = None
                p50_d = None
                max_d = None
                flip_info = {"evaluated": 0, "flipped": 0, "flip_rate": None}
            else:
                abs_diff = np.abs(new_eval["p_coll_ucb"] - old_eval["p_coll_ucb"])
                p95_d = float(np.percentile(abs_diff, 95))
                p50_d = float(np.percentile(abs_diff, 50))
                max_d = float(np.max(abs_diff))
                max_allowed = float(self.shared_cfg["anchor_ucb_p95_max_delta"])
                if not math.isfinite(p95_d) or p95_d > max_allowed:
                    self.working_head.load_state_dict(prev_work_sd)
                    self.optimizer.load_state_dict(prev_opt_sd)
                    accepted = False
                    reject_reason = "anchor_ucb_p95_exceeded"
                    flip_info = {"evaluated": 0, "flipped": 0, "flip_rate": None}
                else:
                    # 在正式替换 published_head 前，先对比新旧残差头在窗口决策快照上的首跳变化率
                    flip_info = self.compute_first_hop_change_rate(
                        list(decision_snapshots_for_flip or ()),
                        self.published_head,
                        ema_head,
                        rng_seed=int(self.shared_cfg["anchor_sample_seed_base"]) + self.seed * 100 + int(window_idx),
                    )
                    self.published_head.load_state_dict(ema_sd)
                    if policy_z is not None:
                        self.published_head.active_z.copy_(z_t)
                    self.published_head.eval()
                    self.working_head.load_state_dict(ema_sd)
                    self._publish_version_file(
                        version_id=self.published_version_id + 1,
                        trigger_step=trigger_step,
                        window_idx=window_idx,
                        p95_delta_ucb=p95_d,
                        note="accepted_ema_p95_pass",
                    )
                    accepted = True
                    reject_reason = None

            self.assert_f0_frozen()
            rep = {
                "window_idx": int(window_idx),
                "trigger_step": int(trigger_step),
                "accepted": bool(accepted),
                "reject_reason": reject_reason,
                "new_records_count": int(len(valid_recs)),
                "new_records_coll_rate": float(np.mean(rec_arrays["y_coll"])),
                "new_records_fail_rate": float(np.mean(rec_arrays["y_fail"])),
                "non_finite_dropped": int(non_finite_dropped),
                "recent_pool_size": int(n_rec),
                "d1_mix_pool_size": int(n_d1),
                "updates_run": len(losses_total),
                "loss_total_mean": float(np.mean(losses_total)) if losses_total else None,
                "loss_coll_mean": float(np.mean(losses_coll)) if losses_coll else None,
                "loss_eff_mean": float(np.mean(losses_eff)) if losses_eff else None,
                "published_version_id": int(self.published_version_id),
                "version_path": str(self.published_version_path),
                "version_sha256": self.published_version_sha256,
                "p95_delta_ucb": p95_d,
                "p50_delta_ucb": p50_d,
                "max_delta_ucb": max_d,
                "anchor_old": {k: v for k, v in old_eval.items() if k not in ("p_coll_mean", "p_coll_ucb")},
                "anchor_new": (
                    {k: v for k, v in new_eval.items() if k not in ("p_coll_mean", "p_coll_ucb")}
                    if new_eval["finite"]
                    else None
                ),
                "first_hop_flip": flip_info,
                **({"pre_fit_policy_comparison": diagnostic} if policy_z is not None else {}),
                "wall_seconds": float(time.perf_counter() - t0),
            }
            self.window_reports.append(rep)
            return rep

    def save_state(self, state_path: Path) -> dict[str, Any]:
        """原子保存残差头、优化器、版本历史与最近 3 窗样本状态（供 50k 诊断快照持久化）。"""
        payload = {
            "schema_version": 1,
            "seed": int(self.seed),
            "f0_sha256": self.f0_sha256,
            "frozen_f0_state_sha256": self.frozen_f0_state_sha256,
            "head_arch": copy.deepcopy(self.head_arch),
            "published_version_id": int(self.published_version_id),
            "published_version_path": str(self.published_version_path),
            "published_version_sha256": self.published_version_sha256,
            "published_head_state_dict": {
                k: v.detach().cpu().clone() for k, v in self.published_head.state_dict().items()
            },
            "working_head_state_dict": {
                k: v.detach().cpu().clone() for k, v in self.working_head.state_dict().items()
            },
            "optimizer_state_dict": copy.deepcopy(self.optimizer.state_dict()),
            "fit_rng_state": copy.deepcopy(self.fit_rng.bit_generator.state),
            "recent_windows": [
                {k: v.copy() for k, v in w.items()} for w in self.recent_windows
            ],
            "anchor_meta": copy.deepcopy(self.anchor_meta),
            "version_history": copy.deepcopy(self.version_history),
            "window_reports": copy.deepcopy(self.window_reports),
        }
        if self.probes is not None:
            payload["probes"] = self.probes.payload()
            payload["published_z"] = self.published_head.active_z.cpu().clone()
        _atomic_torch_save(payload, state_path)
        return {
            "updater_state_file": state_path.name,
            "updater_state_sha256": sha256_file(state_path),
            "published_version_id": int(self.published_version_id),
            "published_version_sha256": self.published_version_sha256,
            "recent_window_count": len(self.recent_windows),
        }

    def summary(self) -> dict[str, Any]:
        n_acc = sum(1 for r in self.window_reports if r.get("accepted"))
        n_rej = sum(1 for r in self.window_reports if not r.get("accepted"))
        return {
            "f0_sha256": self.f0_sha256,
            "frozen_f0_state_sha256": self.frozen_f0_state_sha256,
            "head_arch": copy.deepcopy(self.head_arch),
            "anchor_meta": {k: v for k, v in self.anchor_meta.items() if k != "anchor_episode_ids"},
            "published_version_id": int(self.published_version_id),
            "published_version_path": str(self.published_version_path),
            "published_version_sha256": self.published_version_sha256,
            "windows_attempted": len(self.window_reports),
            "windows_accepted": int(n_acc),
            "windows_rejected": int(n_rej),
            "version_history": copy.deepcopy(self.version_history),
            "window_reports": copy.deepcopy(self.window_reports),
        }
