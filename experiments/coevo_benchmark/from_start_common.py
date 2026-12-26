"""全程协同进化对照实验（R0 / P0，0 → 1M 连续微调）共享工具模块。

严格对齐 experiments/CoEvoLoopExperiments.md §9 及已审实验 2/3 口径，在
`exp/02-regret-from-start`（R0）与 `exp/03-replay-from-start`（P0）两条分支间逐字节复用：
  1. D0 二划分重建与 F0 归一化统计核验（5,389 唯一母回合 → 前 539 留出隔离、后 4,850 核对 F0 norm_stats
     误差为 0 → 按 20261226+s 划出 485 个固定开发锚点与 4,365 个混采母回合，R0/P0 同种子共享同一哈希）；
  2. 独立只读输入包 `coevo_exp_from_start_inputs_v1` 白名单隔离校验（严禁任何 shared_500k / D1 / F1 / nn_ecs /
     CFM_step0 资产进入，附带 pretrain_base/training_summary.json 以与本地 runtime.initialize_pretrained 的
     cost_basis="run_summary" 口径完全一致）；
  3. 沿用已审实验 3（5fb63d58）的跨臂统一门控与可时间归属撞损代理诊断（区分首段、航段与诚实命名的回合参考，
     单列返航歧义与缺失覆盖，不默认安全）；
  4. 跨机器统一口径开销采集与配对差值（支持从 <branch_dir>/snapshots 与 <out_root>/snapshots/seed_{s} 两处
     只读读取诊断快照状态文件大小，缺项显式标 None 绝不写 0）；
  5. 严格只读的跨分支外部臂加载器（A / F / R / P / R0 / P0）与 §9.3 结论解释边界声明。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from typing import Any

import numpy as np
import torch

from Env.env import ENV_PHYSICS_VERSION
from experiments.coevo_benchmark.eval_ablation_suite import (
    IID_CATEGORIES_ORDER,
    _mean_sd,
    _verify_episode_keys,
    load_verified_arm_eval_readonly,
)
from experiments.coevo_benchmark.input_migration import (
    RestrictedPathMapper,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    sync_batch_to_drive_atomic,
)
from experiments.coevo_benchmark.online_capability import (
    build_d1_anchor_split,
    load_online_coevolution_config,
)
from experiments.coevo_benchmark.train_capability import _transform_cost_raw
from runtime import project_path

DEFAULT_FROM_START_ONLINE_COEVO_CONFIG_PATH = (
    "experiments/coevo_benchmark/configs/online_coevolution_from_start_v1.json"
)
DEFAULT_FROM_START_INPUT_ID = "coevo_exp_from_start_inputs_v1"

EXPECTED_PRETRAIN_BASE_SHA256 = "9abf9dae7de7dd3e4159f287cb72889c62a756ba04f115fe41638e302b775ad3"
EXPECTED_PRETRAIN_SUMMARY_SHA256 = "23dedf63c9daa4f51660fc01ecf3c4b2c41e520db5052c7ee4e50c75024794f4"
EXPECTED_PURE_F0_SHA256 = "fe3dd4f51e9b767108b731aa13f7403bf0fac13b4a89c542562b10305df936a4"
EXPECTED_PURE_D0_SHA256 = "2ce4b59737a2fa11b191a355badf679d24ea3ab3f2ec94c21d5c5d89e3bd1874"
EXPECTED_GROUP_A_MANIFEST_SHA256 = "18be6d5160c7cff2147bd91f034012a4eee4bb423d4be7e9f7291d3cd07f212e"

EXPECTED_D0_TOTAL_ROWS = 24_000
EXPECTED_D0_UNIQUE_EPISODES = 5_389
EXPECTED_D0_VAL_EPISODES = 539
EXPECTED_D0_VAL_ROWS = 2_309
EXPECTED_D0_TRAIN_EPISODES = 4_850
EXPECTED_D0_TRAIN_ROWS = 21_691

EXPECTED_D0_ANCHOR_ROW_COUNTS: dict[int, int] = {
    0: 2_173,
    1: 2_148,
    2: 2_205,
}
EXPECTED_D0_ANCHOR_SHA256: dict[int, str] = {
    0: "fe9c0f8ba09c35c92bd8b2b2f6eac43bda38896f56e8f4f80c5679ad5f0d6db7",
    1: "d840f509f289fa513a6ac321d6fe7babf7659add956050704d499e6f1cf73050",
    2: "4238228b5753048ad79aee1ce4a907670aae52f44cbaebff3cea62dae27b8aba",
}

EXPECTED_FROM_START_TRIGGERS: list[int] = [50_000 * i for i in range(1, 20)]
EXPECTED_FROM_START_MAX_SEED_SIM_STEPS = 95_000

REL_PRETRAIN_BASE_CKPT = (
    "Results/dynamic_v2_nowall_baselines/pretrain/TD3/pi1_direct/"
    "dynamic_pretrain_scheme_b_damage_full/open/seed_0/models/best.pt"
)
REL_PRETRAIN_BASE_SUMMARY = (
    "Results/dynamic_v2_nowall_baselines/pretrain/TD3/pi1_direct/"
    "dynamic_pretrain_scheme_b_damage_full/open/seed_0/training_summary.json"
)
REL_F0_CKPT = "Results/coevo_experiments/fair_v2/models/r0/coevo_cfm.pt"
REL_D0_DATASET = "Results/coevo_experiments/fair_v2/datasets/d0_nominal_24k.npz"
REL_VAL_SUITE = "Results/shared_scenes/dynamic_v2/full/core/val_dynamic_8.json"
REL_CONFIRM_SCENE_ROOT = "Results/shared_scenes/dynamic_v2_confirm_v3_600k"
REL_PHASE3B_MANIFEST = (
    "Results/coevo_experiments/fair_v2/coevo_v3_phase3b_confirmation/"
    "phase3b_confirmation_manifest.json"
)
REL_GROUP_A_MANIFEST = "Results/coevo_experiments/ablation_wosafestep/group_a_manifest.json"

CONFIRM_V3_SCENE_RELPATHS: tuple[str, ...] = (
    f"{REL_CONFIRM_SCENE_ROOT}/iid_confirm_320.json",
    *(f"{REL_CONFIRM_SCENE_ROOT}/continual/track_{i:02d}.json" for i in range(10)),
)

# 18 个源文件：§9.2 所列 17 项 + pretrain_base/training_summary.json（21 KB，确保 Colab 与本地
# runtime.initialize_pretrained 均采用 cost_basis="run_summary" 及 cumulative_training_steps=2,000,000）
FROM_START_INPUT_BUNDLE_RELPATHS: tuple[str, ...] = (
    REL_PRETRAIN_BASE_CKPT,
    REL_PRETRAIN_BASE_SUMMARY,
    REL_F0_CKPT,
    REL_D0_DATASET,
    REL_VAL_SUITE,
    REL_GROUP_A_MANIFEST,
    REL_PHASE3B_MANIFEST,
    *CONFIRM_V3_SCENE_RELPATHS,
)

# 严禁进入 R0 / P0 输入包的 500k 断点、D1、F1、独立基线与旧模型关键字
FORBIDDEN_FROM_START_INPUT_TOKENS: tuple[str, ...] = (
    "shared_500k",
    "midpoint_f1",
    "d1_s0",
    "d1_s1",
    "d1_s2",
    "f1_s0",
    "f1_s1",
    "f1_s2",
    "nn_ecs",
    "CFM_step0",
    "branch_a_1m",
    "branch_r_1m",
    "branch_p_1m",
)

UNSEEN_COLL_THRESHOLD = 0.25
UNSEEN_DAMAGE_MARGIN = 0.10

PAIR_INTERPRETATION_NOTES: dict[str, dict[str, Any]] = {
    "R0_minus_P0": {
        "role": "primary_from_start_comparison",
        "question": "从同一预训练起点全程协同时，主动定向练习（R0）与漏报优先回放（P0）哪套方案更有效、更经济？",
        "boundary": "主要对照。两者共享同一 pretrain_base、纯 F0、D0 划分与同种子锚点、19 窗日程及 95k 附加仿真上限；须同步报告实际仿真步数、墙钟与存储开销。",
    },
    "R0_minus_R": {
        "role": "from_start_vs_midpoint_regret",
        "question": "全程定向课程（R0）相对后半程 500k 分叉定向课程（R）表现如何？",
        "boundary": "启动时刻、19 窗 vs 9 窗、D0 vs D1 锚点、全程连续 vs 500k 重建环境（s+5000）同时变化，无法单独归因于启动时刻。",
    },
    "P0_minus_P": {
        "role": "from_start_vs_midpoint_replay",
        "question": "全程漏报优先回放（P0）相对后半程 500k 分叉漏报回放（P）表现如何？",
        "boundary": "启动时刻、19 窗 vs 9 窗、D0 vs D1 锚点、全程连续 vs 500k 重建环境（s+5000）同时变化，无法单独归因于启动时刻。",
    },
    "R0_minus_F": {
        "role": "from_start_vs_frozen_baseline",
        "question": "等 1M 主步和等 Critic 更新次数（487,500）下，完整全程方案 R0 相对冻结基线 F 带来多少收益？",
        "boundary": "F 在 500k 重建环境（s+5000）且未承担在线附加仿真与 D0 残差拟合成本；须分列额外仿真、历史 D0/预训练复用与墙钟成本。",
    },
    "P0_minus_F": {
        "role": "from_start_vs_frozen_baseline",
        "question": "等 1M 主步和等 Critic 更新次数（487,500）下，完整全程方案 P0 相对冻结基线 F 带来多少收益？",
        "boundary": "F 在 500k 重建环境（s+5000）且未承担在线附加仿真与 D0 残差拟合成本；须分列额外仿真、历史 D0/预训练复用与墙钟成本。",
    },
    "R0_minus_A": {
        "role": "from_start_vs_alternating_update",
        "question": "全程方案 R0 相对历史中点交替更新基线 A 表现如何？",
        "boundary": "A 经过 500k 环境重建、离线采集 24k D1 并重训 F1，且曾暴露于确认集分析；历史暴露与离线采集成本单独披露。",
    },
    "P0_minus_A": {
        "role": "from_start_vs_alternating_update",
        "question": "全程方案 P0 相对历史中点交替更新基线 A 表现如何？",
        "boundary": "A 经过 500k 环境重建、离线采集 24k D1 并重训 F1，且曾暴露于确认集分析；历史暴露与离线采集成本单独披露。",
    },
}


def canonical_json_sha256(obj: Any) -> str:
    raw = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def canonical_int_list_sha256(values: list[int]) -> str:
    raw = json.dumps([int(x) for x in values], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def load_from_start_online_config(
    config_path: str | Path | None = None,
) -> tuple[dict[str, Any], str, Path]:
    """加载并强校验全程训练共享配置 online_coevolution_from_start_v1.json。"""
    cfg, cfg_sha, cfg_p = load_online_coevolution_config(
        config_path or DEFAULT_FROM_START_ONLINE_COEVO_CONFIG_PATH
    )
    if cfg.get("config_name") != "online_coevolution_from_start_v1":
        raise ValueError(
            f"全程训练必须使用 online_coevolution_from_start_v1 配置，收到：{cfg.get('config_name')!r}"
        )
    sc = cfg.get("shared_online_capability") or {}
    triggers = [int(x) for x in (sc.get("trigger_steps") or [])]
    if triggers != EXPECTED_FROM_START_TRIGGERS:
        raise ValueError(
            f"online_coevolution_from_start_v1 trigger_steps 失配：got={triggers} != expected={EXPECTED_FROM_START_TRIGGERS}"
        )
    if int(sc.get("max_seed_sim_steps", -1)) != EXPECTED_FROM_START_MAX_SEED_SIM_STEPS:
        raise ValueError(
            f"online_coevolution_from_start_v1 max_seed_sim_steps 失配："
            f"{sc.get('max_seed_sim_steps')} != {EXPECTED_FROM_START_MAX_SEED_SIM_STEPS}"
        )
    if int(sc.get("window_sim_step_budget", -1)) != 5_000:
        raise ValueError(f"window_sim_step_budget 必须为 5000，收到：{sc.get('window_sim_step_budget')}")
    return cfg, cfg_sha, cfg_p


def verify_from_start_input_manifest_isolation(mapper: RestrictedPathMapper) -> None:
    """硬白名单隔离校验：确保全程训练输入包不包含任何 shared_500k / D1 / F1 / nn_ecs / CFM_step0 资产。"""
    if not mapper.file_hashes:
        return
    for rel in sorted(mapper.file_hashes.keys()):
        low = rel.lower()
        for tok in FORBIDDEN_FROM_START_INPUT_TOKENS:
            if tok.lower() in low:
                raise RuntimeError(
                    f"全程训练输入包违反 §9.1 隔离约束：检测到禁用历史/断点/D1/F1 文件 {rel!r}（命中 {tok!r}）"
                )


def reconstruct_and_verify_d0_splits(
    d0_npz_path: str | Path,
    f0_ckpt_path: str | Path,
    *,
    output_splits_path: str | Path | None = None,
    smoke: bool = False,
    read_only: bool = False,
    norm_stats_tol: float = 1e-6,
) -> dict[str, Any]:
    """严格按 §9.2 重建 D0 旧版二划分并核对训练集归一化均值/标准差与冻结 F0 检查点一致。

    规则：
      1. 对 D0 全部唯一 episode_id 升序排列后，用 np.random.default_rng(0).permutation 打乱；
      2. 取前 round(0.1 * n_unique) 个母回合作为隔离留出 val_eval_episode_ids（永不进入混采或锚点）；
      3. 其余作为 train_episode_ids，计算 _transform_cost_raw(cost_raw[train_mask]) 的均值与
         maximum(std, 1e-3)，严格比对冻结 F0 检查点中的 norm_stats.cost_mean / cost_std；
      4. 正式模式下强校验 5,389 唯一母回合、539 val_eval（2,309 行）、4,850 train（21,691 行）。
    """
    d0_p = Path(d0_npz_path).resolve()
    f0_p = Path(f0_ckpt_path).resolve()
    for p in (d0_p, f0_p):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"D0 数据集或冻结 F0 缺失/为符号链接：{p}")

    d0_sha = sha256_file(d0_p)
    f0_sha = sha256_file(f0_p)
    if not smoke:
        if d0_sha != EXPECTED_PURE_D0_SHA256:
            raise RuntimeError(f"纯净 D0 SHA256 失配：{d0_sha} != {EXPECTED_PURE_D0_SHA256}")
        if f0_sha != EXPECTED_PURE_F0_SHA256:
            raise RuntimeError(f"纯净 F0 SHA256 失配：{f0_sha} != {EXPECTED_PURE_F0_SHA256}")

    with np.load(d0_p) as d0:
        for req in ("ego", "obs", "obs_mask", "cost_raw", "y_coll", "y_fail", "dmg_delta", "episode_id"):
            if req not in d0:
                raise KeyError(f"D0 npz 缺少字段 {req}：{d0_p}")
        ep_arr = np.asarray(d0["episode_id"], dtype=np.int64)
        cost_raw = np.asarray(d0["cost_raw"], dtype=np.float32)

    total_rows = int(len(ep_arr))
    uniq_eps = np.unique(ep_arr)
    if len(uniq_eps) < 4:
        raise ValueError(f"D0 唯一母回合数过少：{len(uniq_eps)}")
    perm = np.random.default_rng(0).permutation(uniq_eps)
    n_val = max(1, int(round(0.1 * len(uniq_eps))))
    val_eval_ids = sorted(int(x) for x in perm[:n_val].tolist())
    train_ids = sorted(int(x) for x in perm[n_val:].tolist())
    if set(val_eval_ids) & set(train_ids):
        raise RuntimeError("内部错误：D0 val_eval 与 train 母回合存在重叠")

    train_mask = np.isin(ep_arr, np.asarray(train_ids, dtype=np.int64))
    val_mask = np.isin(ep_arr, np.asarray(val_eval_ids, dtype=np.int64))
    train_rows = int(np.sum(train_mask))
    val_rows = int(np.sum(val_mask))
    if train_rows + val_rows != total_rows:
        raise RuntimeError(f"D0 划分行数之和不等于总行数：{train_rows} + {val_rows} != {total_rows}")

    if not smoke:
        if total_rows != EXPECTED_D0_TOTAL_ROWS:
            raise RuntimeError(f"D0 总行数失配：{total_rows} != {EXPECTED_D0_TOTAL_ROWS}")
        if len(uniq_eps) != EXPECTED_D0_UNIQUE_EPISODES:
            raise RuntimeError(f"D0 唯一母回合数失配：{len(uniq_eps)} != {EXPECTED_D0_UNIQUE_EPISODES}")
        if len(val_eval_ids) != EXPECTED_D0_VAL_EPISODES or val_rows != EXPECTED_D0_VAL_ROWS:
            raise RuntimeError(
                f"D0 留出 val_eval 规模失配：eps={len(val_eval_ids)} rows={val_rows} "
                f"!= ({EXPECTED_D0_VAL_EPISODES}, {EXPECTED_D0_VAL_ROWS})"
            )
        if len(train_ids) != EXPECTED_D0_TRAIN_EPISODES or train_rows != EXPECTED_D0_TRAIN_ROWS:
            raise RuntimeError(
                f"D0 train 规模失配：eps={len(train_ids)} rows={train_rows} "
                f"!= ({EXPECTED_D0_TRAIN_EPISODES}, {EXPECTED_D0_TRAIN_ROWS})"
            )

    cost_t = _transform_cost_raw(cost_raw[train_mask])
    got_mean = cost_t.mean(axis=0).astype(np.float32)
    got_std = np.maximum(cost_t.std(axis=0), 1e-3).astype(np.float32)

    f0_ckpt = torch.load(f0_p, map_location="cpu", weights_only=False)
    ns = f0_ckpt.get("norm_stats") or {}
    exp_mean = np.asarray(ns["cost_mean"], dtype=np.float32)
    exp_std = np.asarray(ns["cost_std"], dtype=np.float32)
    mean_diff = float(np.max(np.abs(got_mean - exp_mean)))
    std_diff = float(np.max(np.abs(got_std - exp_std)))
    if not smoke and (mean_diff > float(norm_stats_tol) or std_diff > float(norm_stats_tol)):
        raise RuntimeError(
            f"重建 D0 train 归一化统计与冻结 F0 不一致："
            f"cost_mean_diff={mean_diff:.3e}, cost_std_diff={std_diff:.3e} (tol={norm_stats_tol:.3e})"
        )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "split_rule": "train_capability_legacy_two_way_rng0_val0.1",
        "d0_npz_sha256": d0_sha,
        "f0_ckpt_sha256": f0_sha,
        "total_rows": total_rows,
        "unique_episode_count": int(len(uniq_eps)),
        "train_episode_count": len(train_ids),
        "train_row_count": train_rows,
        "val_eval_episode_count": len(val_eval_ids),
        "val_eval_row_count": val_rows,
        "train_episode_ids_sha256": canonical_int_list_sha256(train_ids),
        "val_eval_episode_ids_sha256": canonical_int_list_sha256(val_eval_ids),
        "norm_stats_verified_against_f0": bool(
            mean_diff <= float(norm_stats_tol) and std_diff <= float(norm_stats_tol)
        ),
        "norm_stats_tol": float(norm_stats_tol),
        "train_episode_ids": train_ids,
        "val_select_episode_ids": [],
        "val_calib_episode_ids": [],
        "val_eval_episode_ids": val_eval_ids,
    }
    splits_sha = canonical_json_sha256(payload)

    written_path: Path | None = None
    if output_splits_path is not None:
        sp_p = Path(output_splits_path)
        if read_only:
            if sp_p.is_symlink() or not sp_p.is_file():
                raise FileNotFoundError(f"只读模式缺少 D0 划分文件：{sp_p}")
            disk_sha = sha256_file(sp_p)
            if disk_sha != splits_sha:
                raise RuntimeError(
                    f"磁盘 d0_f0_splits.json SHA256 与确定性重建不一致：{disk_sha} != {splits_sha}"
                )
            written_path = sp_p.resolve()
        else:
            if sp_p.exists():
                if sp_p.is_symlink() or not sp_p.is_file():
                    raise RuntimeError(f"非法已存在 D0 划分路径：{sp_p}")
                if sha256_file(sp_p) != splits_sha:
                    raise RuntimeError(f"既有 d0_f0_splits.json 内容与确定性重建不一致：{sp_p}")
            else:
                atomic_write_json(sp_p, payload)
                if sha256_file(sp_p) != splits_sha:
                    raise RuntimeError("内部错误：d0_f0_splits.json 落盘 SHA256 与规范哈希不一致")
            written_path = sp_p.resolve()

    return {
        "splits_payload": payload,
        "splits_sha256": splits_sha,
        "splits_path": written_path,
        "d0_npz_sha256": d0_sha,
        "f0_ckpt_sha256": f0_sha,
        "norm_stats_diagnostics": {
            "cost_mean_max_abs_diff": mean_diff,
            "cost_std_max_abs_diff": std_diff,
            "tol": float(norm_stats_tol),
        },
        "summary": {k: v for k, v in payload.items() if not k.endswith("_episode_ids")},
    }


def compute_d0_anchor_splits_for_seeds(
    d0_npz_path: str | Path,
    splits_payload_or_path: dict[str, Any] | str | Path,
    seeds: list[int],
    *,
    online_cfg: dict[str, Any],
    smoke: bool = False,
) -> dict[int, dict[str, Any]]:
    """计算并核验每个种子在 D0 4,850 训练母回合上的 485 个固定开发锚点划分（R0/P0 完全一致）。"""
    sc = online_cfg["shared_online_capability"]
    frac = float(sc["anchor_episode_fraction"])
    seed_base = int(sc["anchor_split_seed_base"])

    def _run_with_path(sp_path: Path) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        for s in seeds:
            info = build_d1_anchor_split(
                d0_npz_path,
                sp_path,
                seed=int(s),
                anchor_episode_fraction=frac,
                anchor_split_seed_base=seed_base,
            )
            m = info["meta"]
            if not smoke and int(s) in EXPECTED_D0_ANCHOR_ROW_COUNTS:
                exp_rows = EXPECTED_D0_ANCHOR_ROW_COUNTS[int(s)]
                exp_sha = EXPECTED_D0_ANCHOR_SHA256[int(s)]
                if int(m["anchor_row_count"]) != exp_rows:
                    raise RuntimeError(
                        f"seed={s} D0 锚点行数失配：{m['anchor_row_count']} != {exp_rows}"
                    )
                if str(m["anchor_episode_ids_sha256"]) != exp_sha:
                    raise RuntimeError(
                        f"seed={s} D0 锚点哈希失配：{m['anchor_episode_ids_sha256']} != {exp_sha}"
                    )
            out[int(s)] = {k: v for k, v in m.items() if k != "anchor_episode_ids"}
        return out

    if isinstance(splits_payload_or_path, (str, Path)):
        return _run_with_path(Path(splits_payload_or_path))
    with tempfile.TemporaryDirectory(prefix="d0_splits_ro_") as td:
        tmp_sp = Path(td) / "d0_f0_splits.json"
        atomic_write_json(tmp_sp, splits_payload_or_path)
        return _run_with_path(tmp_sp)


def build_from_start_input_bundle(
    repo_root: str | Path,
    bundle_dir: str | Path,
    *,
    input_id: str = DEFAULT_FROM_START_INPUT_ID,
    build_tar_zst: bool = True,
) -> dict[str, Any]:
    """按 §9.2 打包独立只读输入包 coevo_exp_from_start_inputs_v1（18 文件，严格隔离 500k/D1/F1）。"""
    repo = Path(repo_root).resolve()
    out_dir = Path(bundle_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    relpaths = sorted(FROM_START_INPUT_BUNDLE_RELPATHS)
    files_meta: list[dict[str, Any]] = []
    total_raw_bytes = 0
    for rel in relpaths:
        low = rel.lower()
        for tok in FORBIDDEN_FROM_START_INPUT_TOKENS:
            if tok.lower() in low:
                raise RuntimeError(f"打包拦截：禁止将 {rel} 放入全程训练输入包")
        src = repo / rel
        if src.is_symlink() or not src.is_file():
            raise FileNotFoundError(f"全程训练输入源文件缺失或为符号链接：{src}")
        f_sha = sha256_file(src)
        f_bytes = int(src.stat().st_size)
        if rel == REL_PRETRAIN_BASE_CKPT and f_sha != EXPECTED_PRETRAIN_BASE_SHA256:
            raise RuntimeError(f"pretrain_base SHA256 失配：{f_sha} != {EXPECTED_PRETRAIN_BASE_SHA256}")
        if rel == REL_PRETRAIN_BASE_SUMMARY and f_sha != EXPECTED_PRETRAIN_SUMMARY_SHA256:
            raise RuntimeError(f"pretrain_base summary SHA256 失配：{f_sha} != {EXPECTED_PRETRAIN_SUMMARY_SHA256}")
        if rel == REL_F0_CKPT and f_sha != EXPECTED_PURE_F0_SHA256:
            raise RuntimeError(f"纯净 F0 SHA256 失配：{f_sha} != {EXPECTED_PURE_F0_SHA256}")
        if rel == REL_D0_DATASET and f_sha != EXPECTED_PURE_D0_SHA256:
            raise RuntimeError(f"纯净 D0 SHA256 失配：{f_sha} != {EXPECTED_PURE_D0_SHA256}")
        if rel == REL_GROUP_A_MANIFEST and f_sha != EXPECTED_GROUP_A_MANIFEST_SHA256:
            raise RuntimeError(f"group_a_manifest SHA256 失配：{f_sha} != {EXPECTED_GROUP_A_MANIFEST_SHA256}")
        files_meta.append({"relpath": rel, "bytes": f_bytes, "sha256": f_sha})
        total_raw_bytes += f_bytes

    archive_name = f"{input_id}.tar.zst"
    archive_path = out_dir / archive_name
    archive_bytes: int | None = None
    archive_sha256: str | None = None
    if build_tar_zst:
        with tempfile.TemporaryDirectory(prefix="from_start_tar_") as td:
            tar_p = Path(td) / f"{input_id}.tar"
            with tarfile.open(tar_p, "w") as tf:
                for item in files_meta:
                    tf.add(repo / item["relpath"], arcname=item["relpath"], recursive=False)
            tmp_zst = out_dir / f".{archive_name}.tmp"
            if tmp_zst.exists():
                tmp_zst.unlink()
            res = subprocess.run(
                ["zstd", "-3", "--long=28", "-f", str(tar_p), "-o", str(tmp_zst)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"zstd 压缩失败：{res.stderr}")
            tmp_zst.replace(archive_path)
        archive_bytes = int(archive_path.stat().st_size)
        archive_sha256 = sha256_file(archive_path)

    manifest = {
        "schema_version": 1,
        "input_id": str(input_id),
        "original_repo_root": repo.as_posix(),
        "group_a_manifest_sha256": EXPECTED_GROUP_A_MANIFEST_SHA256,
        "pretrain_base_sha256": EXPECTED_PRETRAIN_BASE_SHA256,
        "pretrain_summary_sha256": EXPECTED_PRETRAIN_SUMMARY_SHA256,
        "f0_sha256": EXPECTED_PURE_F0_SHA256,
        "d0_sha256": EXPECTED_PURE_D0_SHA256,
        "compression": "tar + zstd -3 --long=28" if build_tar_zst else None,
        "archive_name": archive_name if build_tar_zst else None,
        "archive_bytes": archive_bytes,
        "archive_sha256": archive_sha256,
        "file_count": len(files_meta),
        "total_raw_bytes": total_raw_bytes,
        "notes": (
            "按 experiments/CoEvoLoopExperiments.md §9.2 打包独立只读包：含预训练权重及其同目录 "
            "training_summary.json（21 KB，确保 runtime.initialize_pretrained 在 Colab 与本地均使用 "
            "cost_basis='run_summary'）、纯 F0、D0、val_dynamic_8、A/Phase 3B 清单与 11 份 confirm_v3_600k；"
            "零 shared_500k / D1 / F1 / nn_ecs / CFM_step0 资产。"
        ),
        "files": files_meta,
    }
    mf_path = out_dir / "input_manifest.json"
    atomic_write_json(mf_path, manifest)
    mf_sha = sha256_file(mf_path)
    atomic_write_text(out_dir / "input_manifest.sha256", f"{mf_sha}  {mf_path.name}\n")
    return {
        "bundle_dir": str(out_dir),
        "manifest_path": str(mf_path),
        "manifest_sha256": mf_sha,
        "archive_path": str(archive_path) if build_tar_zst else None,
        "archive_bytes": archive_bytes,
        "archive_sha256": archive_sha256,
        "file_count": len(files_meta),
        "total_raw_bytes": total_raw_bytes,
    }


def collect_storage_overhead(
    branch_dir: Path,
    *,
    out_root: Path | None = None,
    seed: int | None = None,
    snapshot_state_filename: str,
    priority_index_arrays_estimated_bytes: int | None = None,
) -> dict[str, Any]:
    """区分版本目录磁盘占用、最新快照状态文件实际字节与索引数组估值；支持本地/Drive 两种快照布局（§9.3）。"""
    versions_dir = branch_dir / "online_capability" / "versions"
    versions_bytes: int | None = None
    if versions_dir.is_dir() and not versions_dir.is_symlink():
        versions_bytes = sum(
            int(fp.stat().st_size) for fp in versions_dir.iterdir() if fp.is_file() and not fp.is_symlink()
        )

    def _find_latest_snap_bytes(snaps_root: Path) -> int | None:
        if not snaps_root.is_dir() or snaps_root.is_symlink():
            return None
        cand_snaps = sorted(
            (d for d in snaps_root.iterdir() if d.is_dir() and d.name.startswith("step_") and not d.is_symlink()),
            key=lambda p: p.name,
        )
        for sd in reversed(cand_snaps):
            sf = sd / "coevolution_state" / snapshot_state_filename
            if sf.is_file() and not sf.is_symlink():
                return int(sf.stat().st_size)
        return None

    snap_source: str | None = None
    snap_state_bytes = _find_latest_snap_bytes(branch_dir / "snapshots")
    if snap_state_bytes is not None:
        snap_source = "branch_dir_snapshots"
    elif out_root is not None and seed is not None:
        snap_state_bytes = _find_latest_snap_bytes(Path(out_root) / "snapshots" / f"seed_{int(seed)}")
        if snap_state_bytes is not None:
            snap_source = "out_root_snapshots"

    return {
        "versions_dir_disk_bytes": versions_bytes,
        "latest_snapshot_state_file_bytes": snap_state_bytes,
        "latest_snapshot_state_source": snap_source,
        "priority_index_arrays_estimated_bytes": (
            int(priority_index_arrays_estimated_bytes) if priority_index_arrays_estimated_bytes is not None else None
        ),
    }


def compute_overhead_pair_deltas(
    ov_first_by_seed: dict[int, dict[str, Any]],
    ov_second_by_seed: dict[int, dict[str, Any]],
    seeds: list[int],
) -> dict[str, Any]:
    """按跨臂严格同口径计算开销配对差值（first - second）；任一种子/任一臂缺失则列 None。"""
    out: dict[str, Any] = {}
    for metric_name, getter in (
        ("train_wall_seconds", lambda o: o.get("train_wall_seconds")),
        ("training_loop_elapsed_seconds", lambda o: o.get("training_loop_elapsed_seconds")),
        ("eval_wall_seconds", lambda o: o.get("eval_wall_seconds")),
        ("sim_steps_total_used", lambda o: (o.get("sim_steps") or {}).get("total_used")),
        ("versions_dir_disk_bytes", lambda o: (o.get("storage_overhead_bytes") or {}).get("versions_dir_disk_bytes")),
        (
            "latest_snapshot_state_file_bytes",
            lambda o: (o.get("storage_overhead_bytes") or {}).get("latest_snapshot_state_file_bytes"),
        ),
    ):
        diffs: list[float] = []
        for s in seeds:
            v1 = finite_float_or_none(getter(ov_first_by_seed[s]))
            v2 = finite_float_or_none(getter(ov_second_by_seed[s]))
            if v1 is None or v2 is None:
                diffs = []
                break
            diffs.append(v1 - v2)
        out[metric_name] = _mean_sd(diffs) if len(diffs) == len(seeds) else None
    return out


def _calc_unseen_miss_subset(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """沿用已审实验 3（5fb63d58）跨臂统一门控与可时间归属撞损航段漏报代理指标。"""
    n_ep = len(recs)
    n_accident_ep = 0
    n_missing_time_or_events_ep = 0
    n_unattr_zero_dmg_coll_ep = 0

    attr_legs_total = 0
    ambiguous_final_return_legs = 0
    ambiguous_final_return_damage_events = 0
    unattributable_damage_events = 0
    missing_ucb_gate_legs = 0
    missing_dual_gate_legs = 0

    leg_eval_dual = 0
    leg_miss_dual = 0
    leg_damaged_dual = 0
    leg_overest_nodmg_dual = 0
    fh_eval_dual = 0
    fh_miss_dual = 0
    fh_damaged_dual = 0

    leg_eval_ucb = 0
    leg_miss_ucb = 0
    leg_damaged_ucb = 0
    fh_eval_ucb = 0
    fh_miss_ucb = 0
    fh_damaged_ucb = 0

    rec_feas_checked_legs = 0
    dual_vs_rec_mismatch_legs = 0

    ep_init_eval_dual = 0
    ep_init_feas_and_acc_dual = 0
    ep_all_eval_dual = 0
    ep_all_feas_and_acc_dual = 0
    ep_init_eval_ucb = 0
    ep_init_feas_and_acc_ucb = 0

    dec_total_recorded = 0
    dec_eval_dual = 0
    dec_pass_dual = 0
    ucb_vals: list[float] = []
    mean_vals: list[float] = []

    for r in recs:
        had_ep_accident = bool(r.get("collision", False)) or (float(r.get("damage", 0.0) or 0.0) > 1e-9)
        if had_ep_accident:
            n_accident_ep += 1

        raw_de = r.get("damage_events")
        de_valid = isinstance(raw_de, list)
        parsed_events: list[tuple[float, float, float | None]] = []
        if de_valid:
            for ev in raw_de:
                if not isinstance(ev, dict):
                    de_valid = False
                    break
                ev_t = finite_float_or_none(ev.get("t"))
                ev_dd = finite_float_or_none(ev.get("delta_damage"))
                ev_cum = finite_float_or_none(ev.get("damage"))
                if ev_t is None or ev_dd is None:
                    de_valid = False
                    break
                if ev_dd > 1e-9:
                    parsed_events.append((ev_t, ev_dd, ev_cum))
            parsed_events.sort(key=lambda x: x[0])

        if de_valid and bool(r.get("collision", False)) and len(parsed_events) == 0:
            n_unattr_zero_dmg_coll_ep += 1

        tr = (r.get("decision") or {}).get("trace") or []
        if not isinstance(tr, list) or len(tr) == 0 or not de_valid:
            n_missing_time_or_events_ep += 1
            continue

        trace_times: list[float] = []
        trace_time_ok = True
        for ti in tr:
            t_val = finite_float_or_none(ti.get("elapsed_time")) if isinstance(ti, dict) else None
            if t_val is None or (trace_times and t_val < trace_times[-1] - 1e-9):
                trace_time_ok = False
                break
            trace_times.append(t_val)
        if not trace_time_ok:
            n_missing_time_or_events_ep += 1
            continue

        for ev_t, _, _ in parsed_events:
            if ev_t <= trace_times[0]:
                unattributable_damage_events += 1

        L = len(tr)
        dual_flags: list[bool | None] = []
        ucb_flags: list[bool | None] = []
        for k in range(L):
            ti = tr[k]
            dec_total_recorded += 1
            t_k = trace_times[k]
            p_u = finite_float_or_none(ti.get("p_coll_ucb"))
            p_m = finite_float_or_none(ti.get("p_coll_mean"))
            d_u = finite_float_or_none(ti.get("dmg_ucb"))
            if p_u is not None:
                ucb_vals.append(p_u)
            if p_m is not None:
                mean_vals.append(p_m)

            cur_dmg_tk = 0.0
            for ev_t, ev_dd, ev_cum in parsed_events:
                if ev_t <= t_k:
                    cur_dmg_tk = ev_cum if ev_cum is not None else (cur_dmg_tk + ev_dd)
                else:
                    break

            u_ok = (p_u <= UNSEEN_COLL_THRESHOLD) if p_u is not None else None
            d_ok = (
                (p_u <= UNSEEN_COLL_THRESHOLD) and ((cur_dmg_tk + d_u) < (1.0 - UNSEEN_DAMAGE_MARGIN))
                if (p_u is not None and d_u is not None)
                else None
            )
            ucb_flags.append(u_ok)
            dual_flags.append(d_ok)
            if d_ok is not None:
                dec_eval_dual += 1
                if d_ok:
                    dec_pass_dual += 1

        if dual_flags[0] is not None:
            ep_init_eval_dual += 1
            if dual_flags[0] and had_ep_accident:
                ep_init_feas_and_acc_dual += 1
        if all(f is not None for f in dual_flags):
            ep_all_eval_dual += 1
            if all(bool(f) for f in dual_flags) and had_ep_accident:
                ep_all_feas_and_acc_dual += 1
        if ucb_flags[0] is not None:
            ep_init_eval_ucb += 1
            if ucb_flags[0] and had_ep_accident:
                ep_init_feas_and_acc_ucb += 1

        vis = r.get("visited")
        unvisited_remaining = (
            isinstance(vis, list) and len(vis) > 0 and sum(int(x) for x in vis) < len(vis)
        )
        n_attr_in_ep = L if unvisited_remaining else (L - 1)
        if not unvisited_remaining:
            ambiguous_final_return_legs += 1
            for ev_t, _, _ in parsed_events:
                if ev_t > trace_times[L - 1]:
                    ambiguous_final_return_damage_events += 1

        for k in range(n_attr_in_ep):
            t_start = trace_times[k]
            t_end = trace_times[k + 1] if (k + 1) < L else float("inf")
            leg_had_dmg = any((t_start < ev_t <= t_end) for ev_t, _, _ in parsed_events)
            attr_legs_total += 1

            d_ok = dual_flags[k]
            u_ok = ucb_flags[k]
            ti = tr[k]
            if "feasible" in ti and ti["feasible"] is not None:
                rec_feas_checked_legs += 1
                if d_ok is not None and (bool(d_ok) != bool(ti["feasible"])):
                    dual_vs_rec_mismatch_legs += 1

            if d_ok is None:
                missing_dual_gate_legs += 1
            else:
                leg_eval_dual += 1
                if leg_had_dmg:
                    leg_damaged_dual += 1
                if d_ok and leg_had_dmg:
                    leg_miss_dual += 1
                elif (not d_ok) and (not leg_had_dmg):
                    leg_overest_nodmg_dual += 1
                if k == 0:
                    fh_eval_dual += 1
                    if leg_had_dmg:
                        fh_damaged_dual += 1
                    if d_ok and leg_had_dmg:
                        fh_miss_dual += 1

            if u_ok is None:
                missing_ucb_gate_legs += 1
            else:
                leg_eval_ucb += 1
                if leg_had_dmg:
                    leg_damaged_ucb += 1
                if u_ok and leg_had_dmg:
                    leg_miss_ucb += 1
                if k == 0:
                    fh_eval_ucb += 1
                    if leg_had_dmg:
                        fh_damaged_ucb += 1
                    if u_ok and leg_had_dmg:
                        fh_miss_ucb += 1

    return {
        "proxy_definition": "attributable_damage_event_legs_uniform_gate",
        "gate_thresholds": {
            "coll_threshold_ucb": UNSEEN_COLL_THRESHOLD,
            "damage_margin": UNSEEN_DAMAGE_MARGIN,
        },
        "episodes_total": int(n_ep),
        "accident_episodes": int(n_accident_ep),
        "missing_time_or_events_episodes": int(n_missing_time_or_events_ep),
        "unattributable_zero_damage_collision_episodes": int(n_unattr_zero_dmg_coll_ep),
        "coverage": {
            "attributable_legs_total": int(attr_legs_total),
            "attributable_legs_evaluated_dual_gate": int(leg_eval_dual),
            "attributable_legs_evaluated_ucb_gate": int(leg_eval_ucb),
            "ambiguous_final_return_legs": int(ambiguous_final_return_legs),
            "missing_dual_gate_legs": int(missing_dual_gate_legs),
            "missing_ucb_gate_legs": int(missing_ucb_gate_legs),
            "ambiguous_final_return_damage_events": int(ambiguous_final_return_damage_events),
            "unattributable_damage_events": int(unattributable_damage_events),
            "recorded_feasible_checked_legs": int(rec_feas_checked_legs),
            "dual_gate_vs_recorded_feasible_mismatch_legs": int(dual_vs_rec_mismatch_legs),
        },
        "leg_damage_miss_num_dual": int(leg_miss_dual),
        "leg_damage_miss_den_dual": int(leg_eval_dual),
        "leg_damage_miss_rate_dual": (float(leg_miss_dual / leg_eval_dual) if leg_eval_dual > 0 else None),
        "leg_damaged_den_dual": int(leg_damaged_dual),
        "leg_damage_miss_given_damaged_rate_dual": (
            float(leg_miss_dual / leg_damaged_dual) if leg_damaged_dual > 0 else None
        ),
        "leg_overestimated_no_damage_num_dual": int(leg_overest_nodmg_dual),
        "leg_overestimated_no_damage_rate_dual": (
            float(leg_overest_nodmg_dual / leg_eval_dual) if leg_eval_dual > 0 else None
        ),
        "first_hop_damage_miss_num_dual": int(fh_miss_dual),
        "first_hop_damage_miss_den_dual": int(fh_eval_dual),
        "first_hop_damage_miss_rate_dual": (float(fh_miss_dual / fh_eval_dual) if fh_eval_dual > 0 else None),
        "first_hop_damaged_den_dual": int(fh_damaged_dual),
        "leg_damage_miss_num_ucb": int(leg_miss_ucb),
        "leg_damage_miss_den_ucb": int(leg_eval_ucb),
        "leg_damage_miss_rate_ucb": (float(leg_miss_ucb / leg_eval_ucb) if leg_eval_ucb > 0 else None),
        "leg_damaged_den_ucb": int(leg_damaged_ucb),
        "first_hop_damage_miss_num_ucb": int(fh_miss_ucb),
        "first_hop_damage_miss_den_ucb": int(fh_eval_ucb),
        "first_hop_damage_miss_rate_ucb": (float(fh_miss_ucb / fh_eval_ucb) if fh_eval_ucb > 0 else None),
        "first_hop_damaged_den_ucb": int(fh_damaged_ucb),
        "init_decision_feasible_and_episode_accident_num_dual": int(ep_init_feas_and_acc_dual),
        "init_decision_feasible_and_episode_accident_den_dual": int(ep_init_eval_dual),
        "init_decision_feasible_and_episode_accident_rate_dual": (
            float(ep_init_feas_and_acc_dual / ep_init_eval_dual) if ep_init_eval_dual > 0 else None
        ),
        "all_recorded_decisions_feasible_and_episode_accident_num_dual": int(ep_all_feas_and_acc_dual),
        "all_recorded_decisions_feasible_and_episode_accident_den_dual": int(ep_all_eval_dual),
        "all_recorded_decisions_feasible_and_episode_accident_rate_dual": (
            float(ep_all_feas_and_acc_dual / ep_all_eval_dual) if ep_all_eval_dual > 0 else None
        ),
        "init_decision_feasible_and_episode_accident_num_ucb": int(ep_init_feas_and_acc_ucb),
        "init_decision_feasible_and_episode_accident_den_ucb": int(ep_init_eval_ucb),
        "init_decision_feasible_and_episode_accident_rate_ucb": (
            float(ep_init_feas_and_acc_ucb / ep_init_eval_ucb) if ep_init_eval_ucb > 0 else None
        ),
        "decisions_total_recorded": int(dec_total_recorded),
        "decisions_evaluated_dual": int(dec_eval_dual),
        "decisions_dual_gate_pass_rate": (float(dec_pass_dual / dec_eval_dual) if dec_eval_dual > 0 else None),
        "mean_p_coll_ucb": float(np.mean(ucb_vals)) if ucb_vals else None,
        "mean_p_coll_mean": float(np.mean(mean_vals)) if mean_vals else None,
    }


def compute_unseen_miss_diagnostics(
    per_seed_evals: dict[int, dict[str, list[dict[str, Any]]]],
    seeds: list[int],
) -> dict[str, Any]:
    """按 IID 六类/汇总与连续部署汇总单臂未见场景可归属撞损航段漏报代理与回合参考诊断。"""
    categories = sorted(
        {str(r.get("category")) for s in seeds for r in per_seed_evals[s]["iid_confirm_320"]},
        key=lambda c: IID_CATEGORIES_ORDER.index(c) if c in IID_CATEGORIES_ORDER else 999,
    )
    metric_keys = (
        "leg_damage_miss_rate_dual",
        "leg_damage_miss_given_damaged_rate_dual",
        "leg_overestimated_no_damage_rate_dual",
        "first_hop_damage_miss_rate_dual",
        "leg_damage_miss_rate_ucb",
        "first_hop_damage_miss_rate_ucb",
        "init_decision_feasible_and_episode_accident_rate_dual",
        "all_recorded_decisions_feasible_and_episode_accident_rate_dual",
        "init_decision_feasible_and_episode_accident_rate_ucb",
        "decisions_dual_gate_pass_rate",
        "mean_p_coll_ucb",
        "mean_p_coll_mean",
    )

    def _agg(per_seed_map: dict[int, dict[str, Any]]) -> dict[str, Any]:
        agg_metrics: dict[str, Any] = {}
        for k in metric_keys:
            vals = [per_seed_map[s].get(k) for s in seeds]
            agg_metrics[k] = _mean_sd([float(v) for v in vals]) if all(v is not None for v in vals) else None
        cov_keys = (
            "attributable_legs_total",
            "attributable_legs_evaluated_dual_gate",
            "attributable_legs_evaluated_ucb_gate",
            "ambiguous_final_return_legs",
            "missing_dual_gate_legs",
            "missing_ucb_gate_legs",
            "ambiguous_final_return_damage_events",
            "unattributable_damage_events",
            "recorded_feasible_checked_legs",
            "dual_gate_vs_recorded_feasible_mismatch_legs",
        )
        cov_totals = {ck: int(sum(int(per_seed_map[s]["coverage"][ck]) for s in seeds)) for ck in cov_keys}
        cov_totals["missing_time_or_events_episodes"] = int(
            sum(int(per_seed_map[s]["missing_time_or_events_episodes"]) for s in seeds)
        )
        cov_totals["unattributable_zero_damage_collision_episodes"] = int(
            sum(int(per_seed_map[s]["unattributable_zero_damage_collision_episodes"]) for s in seeds)
        )
        return {
            "metrics": agg_metrics,
            "coverage_totals": cov_totals,
            "per_seed": {f"seed_{s}": per_seed_map[s] for s in seeds},
        }

    by_scene: dict[str, Any] = {}
    for cat in categories:
        by_scene[cat] = _agg(
            {
                s: _calc_unseen_miss_subset(
                    [r for r in per_seed_evals[s]["iid_confirm_320"] if str(r.get("category")) == cat]
                )
                for s in seeds
            }
        )
    by_scene["iid_confirm_320"] = _agg(
        {s: _calc_unseen_miss_subset(per_seed_evals[s]["iid_confirm_320"]) for s in seeds}
    )
    by_scene["continual_dynamic"] = _agg(
        {s: _calc_unseen_miss_subset(per_seed_evals[s]["continual_dynamic"]) for s in seeds}
    )
    return {
        "proxy_definition": "attributable_damage_event_legs_uniform_gate",
        "seeds": [int(s) for s in seeds],
        "by_scene": by_scene,
    }


def compute_paired_unseen_miss_deltas(
    diag_first: dict[str, Any],
    diag_second: dict[str, Any],
    seeds: list[int],
    *,
    pair_label: str,
) -> dict[str, Any]:
    """按跨臂严格同口径计算未见评估场景配对变化（first - second）；任一臂缺失则列 None。"""
    compare_keys = (
        "leg_damage_miss_rate_dual",
        "first_hop_damage_miss_rate_dual",
        "leg_overestimated_no_damage_rate_dual",
        "leg_damage_miss_rate_ucb",
        "first_hop_damage_miss_rate_ucb",
        "init_decision_feasible_and_episode_accident_rate_dual",
        "all_recorded_decisions_feasible_and_episode_accident_rate_dual",
        "mean_p_coll_ucb",
    )
    out_scenes: dict[str, Any] = {}
    for sname in ("iid_confirm_320", "continual_dynamic"):
        ps_a = diag_first["by_scene"][sname]["per_seed"]
        ps_b = diag_second["by_scene"][sname]["per_seed"]
        deltas: dict[str, Any] = {}
        for k in compare_keys:
            vals = []
            for s in seeds:
                va = ps_a[f"seed_{s}"].get(k)
                vb = ps_b[f"seed_{s}"].get(k)
                if va is None or vb is None:
                    vals = []
                    break
                vals.append(float(va) - float(vb))
            deltas[k] = _mean_sd(vals) if len(vals) == len(seeds) else None
        out_scenes[sname] = {
            "deltas": deltas,
            "gate_consistency_mismatch_first": int(
                diag_first["by_scene"][sname]["coverage_totals"]["dual_gate_vs_recorded_feasible_mismatch_legs"]
            ),
            "gate_consistency_mismatch_second": int(
                diag_second["by_scene"][sname]["coverage_totals"]["dual_gate_vs_recorded_feasible_mismatch_legs"]
            ),
        }
    return {
        "pair": pair_label,
        "proxy_definition": "attributable_damage_event_legs_uniform_gate",
        "by_scene": out_scenes,
    }


def verify_arm_eval_binding_readonly(
    eval_dir: Path,
    eval_records: dict[str, list[dict[str, Any]]],
    eval_meta: dict[str, Any],
    *,
    arm_name: str,
    binding_filename: str,
    seed: int,
    expected_version_id: int,
    expected_version_relpath: str,
    expected_version_sha256: str,
    expected_online_cfg_sha256: str,
    expected_anchor_ids_sha256: str,
) -> dict[str, Any]:
    """只读核验部署臂评估确实使用最后真实生效残差版本且关闭全部在线训练反馈。"""
    dec = eval_meta.get("decision_config") or {}
    for flag in (
        "record_regret",
        "enable_online_calibration",
        "enable_midleg_replan",
        "enable_nearfield_stress",
    ):
        if bool(dec.get(flag, False)):
            raise RuntimeError(f"Arm {arm_name} seed={seed} 评估必须关闭 {flag}")

    bind_p = eval_dir / binding_filename
    if bind_p.is_symlink() or not bind_p.is_file():
        raise FileNotFoundError(f"Arm {arm_name} seed={seed} 缺少版本绑定文件：{bind_p}")
    bind = json.loads(bind_p.read_text(encoding="utf-8"))
    if str(bind.get("arm")) != str(arm_name) or int(bind.get("seed", -999)) != int(seed):
        raise RuntimeError(f"{binding_filename} arm/seed 失配：{bind.get('arm')}/{bind.get('seed')}")
    if int(bind.get("online_residual_version_id", -1)) != int(expected_version_id):
        raise RuntimeError(
            f"Arm {arm_name} seed={seed} 残差版本失配："
            f"{bind.get('online_residual_version_id')} != {expected_version_id}"
        )
    if bind.get("online_residual_version_relpath") != expected_version_relpath:
        raise RuntimeError(f"Arm {arm_name} 残差版本相对路径失配")
    if bind.get("online_residual_version_sha256") != expected_version_sha256:
        raise RuntimeError(f"Arm {arm_name} 残差版本 SHA256 失配")
    if bind.get("online_coevolution_config_sha256") != expected_online_cfg_sha256:
        raise RuntimeError(f"Arm {arm_name} online_coevolution_config_sha256 失配")
    if bind.get("anchor_episode_ids_sha256") != expected_anchor_ids_sha256:
        raise RuntimeError(f"Arm {arm_name} anchor_episode_ids_sha256 失配")

    checked_decisions = 0
    for split_name in ("iid_confirm_320", "continual_dynamic"):
        for rec in eval_records[split_name]:
            tr_list = (rec.get("decision") or {}).get("trace") or []
            for ti in tr_list:
                checked_decisions += 1
                if int(ti.get("predictor_version", -1)) != int(expected_version_id):
                    raise RuntimeError(
                        f"Arm {arm_name} seed={seed} {split_name} trace predictor_version 失配："
                        f"{ti.get('predictor_version')} != {expected_version_id}"
                    )
                if ti.get("predictor_sha256") != expected_version_sha256:
                    raise RuntimeError(
                        f"Arm {arm_name} seed={seed} {split_name} trace predictor_sha256 失配："
                        f"{ti.get('predictor_sha256')} != {expected_version_sha256}"
                    )
    if checked_decisions == 0:
        raise RuntimeError(f"Arm {arm_name} seed={seed} episodes.json 未记录任何决策 trace")
    return {**bind, "verified_trace_decisions": checked_decisions}


def verify_from_start_manifest_readonly(
    out_root: Path,
    *,
    prefix: str,
    expected_experiment_id: str,
    expected_smoke: bool,
    expected_config_sha: str,
    expected_online_cfg_sha: str,
    expected_d0_splits_sha: str,
    expected_hyperparams: dict[str, Any],
    expected_scene_bindings_digest: dict[str, Any],
    expected_input_manifest_sha: str | None,
    expected_code_sha: dict[str, str] | None,
    strict_code_match: bool,
) -> tuple[dict[str, Any], str]:
    """只读强校验既有全程训练清单、配置与 D0 划分 SHA256。"""
    manifest_path = out_root / f"{prefix}_manifest.json"
    manifest_sha_path = out_root / f"{prefix}_manifest.sha256"
    config_path = out_root / f"{prefix}_config.json"
    config_sha_path = out_root / f"{prefix}_config.sha256"
    splits_path = out_root / "d0_f0_splits.json"
    for p in (manifest_path, manifest_sha_path, config_path, splits_path):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"缺少或非法既有全程训练清单/配置/D0 划分文件：{p}")
    rec_sha = manifest_sha_path.read_text(encoding="utf-8").strip().split()[0]
    got_sha = sha256_file(manifest_path)
    if rec_sha != got_sha:
        raise RuntimeError(f"{manifest_path.name} SHA256 校验失败：{got_sha} != {rec_sha}")
    got_cfg_sha = sha256_file(config_path)
    if config_sha_path.is_file():
        rec_cfg_sha = config_sha_path.read_text(encoding="utf-8").strip().split()[0]
        if rec_cfg_sha != got_cfg_sha:
            raise RuntimeError(f"{config_path.name} SHA256 校验失败：{got_cfg_sha} != {rec_cfg_sha}")
    got_sp_sha = sha256_file(splits_path)
    if got_sp_sha != expected_d0_splits_sha:
        raise RuntimeError(f"d0_f0_splits.json SHA256 校验失败：{got_sp_sha} != {expected_d0_splits_sha}")

    old_mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    if old_mf.get("experiment_id") != expected_experiment_id:
        raise RuntimeError(f"既有清单 experiment_id 失配：{old_mf.get('experiment_id')} != {expected_experiment_id}")
    if old_mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError("既有清单 physics_version 失配")
    if bool(old_mf.get("smoke")) != bool(expected_smoke):
        raise RuntimeError("既有清单 smoke 标志失配")
    if old_mf.get("config_sha256") != got_cfg_sha or old_mf.get("config_sha256") != expected_config_sha:
        raise RuntimeError("既有清单 config_sha256 失配")
    if old_mf.get("online_coevolution_config_sha256") != expected_online_cfg_sha:
        raise RuntimeError("既有清单 online_coevolution_config_sha256 失配")
    if (old_mf.get("upstream") or {}).get("d0_splits_sha256") != expected_d0_splits_sha:
        raise RuntimeError("既有清单 upstream.d0_splits_sha256 失配")
    if old_mf.get("hyperparams") != expected_hyperparams:
        raise RuntimeError("既有清单 hyperparams 与当前参数不一致，拒绝续跑/混用")
    if old_mf.get("scene_bindings") != expected_scene_bindings_digest:
        raise RuntimeError("既有清单 scene_bindings 与当前场景绑定不一致")
    old_in_mf_sha = (old_mf.get("input_bundle") or {}).get("manifest_sha256")
    if expected_input_manifest_sha is not None and old_in_mf_sha is not None and old_in_mf_sha != expected_input_manifest_sha:
        raise RuntimeError("既有清单 input_manifest_sha256 失配")
    if strict_code_match and expected_code_sha is not None and old_mf.get("code_sha256") != expected_code_sha:
        raise RuntimeError("既有清单 code_sha256 与当前代码版本不一致，拒绝续跑")
    return old_mf, got_sha


def sync_top_level_manifests_to_drive(
    out_root: Path,
    drive_root: Path,
    *,
    prefix: str,
    run_id: str,
) -> None:
    """将 5 份不可变顶层配置/清单/D0 划分文件原子同步至 Drive 根目录与 manifests/。"""
    names = (
        f"{prefix}_config.json",
        f"{prefix}_config.sha256",
        f"{prefix}_manifest.json",
        f"{prefix}_manifest.sha256",
        "d0_f0_splits.json",
    )
    mf_stage = out_root / "reports" / "_manifests_immutable"
    mf_stage.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(out_root / name, mf_stage / name)
    sync_batch_to_drive_atomic(
        mf_stage,
        drive_root / "manifests",
        batch_meta={"kind": "immutable_manifests", "prefix": prefix, "run_id": run_id},
    )
    for name in names:
        src_f = out_root / name
        dst_f = drive_root / name
        exp_sha = sha256_file(src_f)
        if not dst_f.is_file() or sha256_file(dst_f) != exp_sha:
            atomic_write_text(dst_f, src_f.read_text(encoding="utf-8"))
            if sha256_file(dst_f) != exp_sha:
                raise RuntimeError(f"Drive 顶层不可变清单回读校验失败：{dst_f}")


def sync_immutable_run_reports(
    *,
    out_root: Path,
    drive_root: Path,
    prefix: str,
    run_id: str,
    report_path: Path,
    summary_md_path: Path | None,
) -> dict[str, Any]:
    bundle_dir = out_root / "reports" / run_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    to_copy = [
        out_root / f"{prefix}_config.json",
        out_root / f"{prefix}_config.sha256",
        out_root / f"{prefix}_manifest.json",
        out_root / f"{prefix}_manifest.sha256",
        out_root / "d0_f0_splits.json",
        report_path,
        report_path.with_suffix(".sha256"),
    ]
    if summary_md_path is not None and summary_md_path.is_file():
        to_copy.append(summary_md_path)
    for src in to_copy:
        dst = bundle_dir / src.name
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
    sync_top_level_manifests_to_drive(out_root, drive_root, prefix=prefix, run_id=run_id)
    return sync_batch_to_drive_atomic(
        bundle_dir,
        drive_root / "reports" / run_id,
        batch_meta={"kind": "immutable_run_report", "run_id": run_id, "report_name": report_path.name},
    )


def load_readonly_group_a_evals(
    group_a_root: Path,
    seeds: list[int],
    scene_bindings: dict[str, Any],
    *,
    smoke: bool,
) -> tuple[dict[int, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """严格只读加载并校验历史 Group A（Arm A）逐航次评估记录。"""
    ga_root = group_a_root.resolve()
    ga_mf_p = ga_root / "group_a_manifest.json"
    if ga_mf_p.is_symlink() or not ga_mf_p.is_file():
        raise FileNotFoundError(f"缺少本地 Group A 清单：{ga_mf_p}")
    ga_mf_sha = sha256_file(ga_mf_p)
    if not smoke and ga_mf_sha != EXPECTED_GROUP_A_MANIFEST_SHA256:
        raise RuntimeError(
            f"本地 group_a_manifest.json SHA256 失配：{ga_mf_sha} != {EXPECTED_GROUP_A_MANIFEST_SHA256}"
        )
    a_evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    a_metas: dict[str, Any] = {}
    for s in seeds:
        ed = ga_root / "eval" / "group_a" / f"seed_{s}"
        meta_p = ed / "eval_meta.json"
        if meta_p.is_symlink() or not meta_p.is_file():
            raise FileNotFoundError(f"缺少本地 Group A seed={s} eval_meta.json：{meta_p}")
        meta_raw = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta_raw.get("group") != "A" or meta_raw.get("safestep_enabled") is not False:
            raise RuntimeError(f"Group A seed={s} eval_meta group/safestep 标志失配")
        if meta_raw.get("manifest_sha256") != ga_mf_sha:
            raise RuntimeError(f"Group A seed={s} eval_meta manifest_sha256 失配")
        iid_p = ed / "iid_confirm_320" / "episodes.json"
        cont_p = ed / "continual_dynamic" / "episodes.json"
        if sha256_file(iid_p) != meta_raw.get("iid_episodes_sha256") or sha256_file(cont_p) != meta_raw.get(
            "continual_episodes_sha256"
        ):
            raise RuntimeError(f"Group A seed={s} episodes.json SHA256 失配")
        iid_recs = json.loads(iid_p.read_text(encoding="utf-8"))
        cont_recs = json.loads(cont_p.read_text(encoding="utf-8"))
        _verify_episode_keys(iid_recs, cont_recs, scene_bindings, label=f"GroupA[s={s}]")
        a_evals[s] = {"iid_confirm_320": iid_recs, "continual_dynamic": cont_recs}
        a_metas[str(s)] = {
            "controller_ckpt_sha256": meta_raw.get("controller_ckpt_sha256"),
            "f1_ckpt_sha256": meta_raw.get("f1_ckpt_sha256"),
        }
    return a_evals, {"group_a_manifest_sha256": ga_mf_sha, "per_seed": a_metas}


def load_readonly_exp01_arm_f(
    exp01_root: Path,
    seeds: list[int],
    scene_bindings: dict[str, Any],
    *,
    expected_f0_sha: str,
    expected_total_steps: int,
    expected_critic_updates: int,
    expected_scene_digest: dict[str, Any],
) -> tuple[dict[int, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """严格按已批准实验 1（ccd52111）契约只读加载并校验 Arm F。"""
    e1_root = exp01_root.resolve()
    e1_mf_p = e1_root / "exp01_manifest.json"
    e1_mf_sha_p = e1_root / "exp01_manifest.sha256"
    for p in (e1_mf_p, e1_mf_sha_p):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"缺少实验 1 清单或校验文件：{p}")
    e1_mf_sha = sha256_file(e1_mf_p)
    rec_sha = e1_mf_sha_p.read_text(encoding="utf-8").strip().split()[0]
    if e1_mf_sha != rec_sha:
        raise RuntimeError(f"实验 1 exp01_manifest.json SHA256 与 .sha256 失配：{e1_mf_sha} != {rec_sha}")
    e1_mf = json.loads(e1_mf_p.read_text(encoding="utf-8"))
    if e1_mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"实验 1 physics_version 失配：{e1_mf.get('physics_version')} != {ENV_PHYSICS_VERSION}")
    e1_f0_sha = (e1_mf.get("input_bundle") or {}).get("f0_sha256")
    if e1_f0_sha != expected_f0_sha:
        raise RuntimeError(f"实验 1 清单 input_bundle.f0_sha256 失配：{e1_f0_sha} != {expected_f0_sha}")
    exp01_scene_digest = {
        "phase3b_manifest_sha256": expected_scene_digest.get("phase3b_manifest_sha256"),
        "num_scene_files": int(expected_scene_digest["num_scene_files"]),
        "iid_sha256": expected_scene_digest["iid_sha256"],
        "continual_tracks": expected_scene_digest["continual_tracks"],
    }
    if e1_mf.get("scene_bindings") != exp01_scene_digest:
        raise RuntimeError(f"实验 1 与当前实验场景绑定不一致：{e1_mf.get('scene_bindings')}")

    f_evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    f_metas: dict[str, Any] = {}
    for s in seeds:
        bd_p = (
            e1_root / "train" / "branch_fixed_1m" / "TD3" / "pi1_finetune"
            / f"branch_fixed_s{s}" / "closed" / f"seed_{s}" / "branch_fixed_done.json"
        )
        if bd_p.is_symlink() or not bd_p.is_file():
            raise FileNotFoundError(f"缺少实验 1 seed={s} branch_fixed_done.json：{bd_p}")
        bd = json.loads(bd_p.read_text(encoding="utf-8"))
        if bd.get("manifest_sha256") != e1_mf_sha or int(bd.get("seed", -999)) != int(s):
            raise RuntimeError(f"实验 1 seed={s} branch_fixed_done manifest/seed 失配")
        if bd.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError(f"实验 1 seed={s} decision_model_sha256 与 F0 失配")
        if int(bd.get("actual_new_env_steps", -1)) != int(expected_total_steps):
            raise RuntimeError(f"实验 1 seed={s} 步数失配：{bd.get('actual_new_env_steps')} != {expected_total_steps}")
        if int(bd.get("actual_critic_updates", -1)) != int(expected_critic_updates):
            raise RuntimeError(
                f"实验 1 seed={s} Critic 更新数失配：{bd.get('actual_critic_updates')} != {expected_critic_updates}"
            )
        recs, meta = load_verified_arm_eval_readonly(
            arm_name="F",
            seed=s,
            eval_dir=e1_root / "eval" / "group_f" / f"seed_{s}",
            expected_manifest_sha=e1_mf_sha,
            expected_controller_sha=str(bd["latest_ckpt_sha256"]),
            expected_capability_sha=expected_f0_sha,
            scene_bindings=scene_bindings,
        )
        f_evals[s] = recs
        f_metas[str(s)] = {
            "controller_ckpt_sha256": meta["controller_ckpt_sha256"],
            "capability_ckpt_sha256": meta["capability_ckpt_sha256"],
            "eval_wall_seconds": finite_float_or_none(meta.get("wall_seconds")),
        }
    return f_evals, {"exp01_manifest_sha256": e1_mf_sha, "per_seed": f_metas}


def load_readonly_midpoint_online_arm(
    exp_root: Path,
    seeds: list[int],
    scene_bindings: dict[str, Any],
    *,
    arm_name: str,
    expected_f0_sha: str,
    expected_total_steps: int,
    expected_critic_updates: int,
    expected_scene_digest: dict[str, Any],
) -> tuple[dict[int, dict[str, list[dict[str, Any]]]], dict[str, Any], dict[int, dict[str, Any]]]:
    """严格只读加载并校验原 500k 分叉在线实验臂（Arm R 或 Arm P）及对齐开销明细。"""
    if arm_name == "R":
        exp_prefix, branch_sub, done_name, eval_sub, bind_name, snap_file = (
            "exp02",
            "branch_r_1m",
            "branch_r_done.json",
            "arm_R",
            "arm_r_eval_binding.json",
            "curriculum_state.pt",
        )
    elif arm_name == "P":
        exp_prefix, branch_sub, done_name, eval_sub, bind_name, snap_file = (
            "exp03",
            "branch_p_1m",
            "branch_p_done.json",
            "arm_P",
            "arm_p_eval_binding.json",
            "priority_index_state.pt",
        )
    else:
        raise ValueError(f"不支持的中点在线臂：{arm_name!r}")

    root = exp_root.resolve()
    mf_p = root / f"{exp_prefix}_manifest.json"
    mf_sha_p = root / f"{exp_prefix}_manifest.sha256"
    for p in (mf_p, mf_sha_p):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"缺少 {exp_prefix} 清单或校验文件：{p}")
    mf_sha = sha256_file(mf_p)
    if mf_sha != mf_sha_p.read_text(encoding="utf-8").strip().split()[0]:
        raise RuntimeError(f"{mf_p} SHA256 与 .sha256 失配")
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    if mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"{exp_prefix} physics_version 失配")
    if (mf.get("upstream") or {}).get("f0_sha256") != expected_f0_sha:
        raise RuntimeError(f"{exp_prefix} f0_sha256 失配")
    if mf.get("scene_bindings") != expected_scene_digest:
        raise RuntimeError(f"{exp_prefix} scene_bindings 与当前实验不一致")

    evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    metas: dict[str, Any] = {}
    overheads: dict[int, dict[str, Any]] = {}
    online_cfg_sha = str(mf.get("online_coevolution_config_sha256") or "")
    for s in seeds:
        bdir = root / "train" / branch_sub / "TD3" / "pi1_finetune" / f"{branch_sub}_s{s}" / "closed" / f"seed_{s}"
        bd_p = bdir / done_name
        tsum_p = bdir / "training_summary.json"
        if bd_p.is_symlink() or not bd_p.is_file():
            raise FileNotFoundError(f"缺少 {arm_name} seed={s} {done_name}：{bd_p}")
        bd = json.loads(bd_p.read_text(encoding="utf-8"))
        if bd.get("manifest_sha256") != mf_sha or int(bd.get("seed", -999)) != int(s):
            raise RuntimeError(f"{arm_name} seed={s} {done_name} manifest/seed 失配")
        if bd.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError(f"{arm_name} seed={s} decision_model_sha256 与 F0 失配")
        if int(bd.get("actual_new_env_steps", -1)) != int(expected_total_steps):
            raise RuntimeError(f"{arm_name} seed={s} 步数失配")
        if int(bd.get("actual_critic_updates", -1)) != int(expected_critic_updates):
            raise RuntimeError(f"{arm_name} seed={s} Critic 更新数失配")

        eval_dir = root / "eval" / eval_sub / f"seed_{s}"
        recs, meta = load_verified_arm_eval_readonly(
            arm_name=arm_name,
            seed=s,
            eval_dir=eval_dir,
            expected_manifest_sha=mf_sha,
            expected_controller_sha=str(bd["latest_ckpt_sha256"]),
            expected_capability_sha=expected_f0_sha,
            scene_bindings=scene_bindings,
        )
        verify_arm_eval_binding_readonly(
            eval_dir,
            recs,
            meta,
            arm_name=arm_name,
            binding_filename=bind_name,
            seed=s,
            expected_version_id=int(bd["last_active_version_id"]),
            expected_version_relpath=f"online_capability/versions/v{int(bd['last_active_version_id']):03d}.pt",
            expected_version_sha256=str(bd["last_active_version_sha256"]),
            expected_online_cfg_sha256=online_cfg_sha,
            expected_anchor_ids_sha256=str(bd["anchor_episode_ids_sha256"]),
        )
        loop_elapsed = None
        if tsum_p.is_file() and not tsum_p.is_symlink():
            loop_elapsed = finite_float_or_none(
                json.loads(tsum_p.read_text(encoding="utf-8")).get("training_elapsed_seconds")
            )
        idx_est = None
        if arm_name == "P":
            raw_est = (bd.get("storage_overhead_bytes") or {}).get("priority_index_arrays_estimated_bytes")
            if raw_est is not None:
                idx_est = int(raw_est)
        storage = collect_storage_overhead(
            bdir,
            out_root=root,
            seed=s,
            snapshot_state_filename=snap_file,
            priority_index_arrays_estimated_bytes=idx_est,
        )
        evals[s] = recs
        metas[str(s)] = {
            "controller_ckpt_sha256": meta["controller_ckpt_sha256"],
            "last_active_version_id": bd.get("last_active_version_id"),
            "last_active_version_sha256": bd.get("last_active_version_sha256"),
            "anchor_episode_ids_sha256": bd.get("anchor_episode_ids_sha256"),
        }
        overheads[s] = {
            "train_wall_seconds": finite_float_or_none(bd.get("wall_seconds")),
            "training_loop_elapsed_seconds": loop_elapsed,
            "eval_wall_seconds": finite_float_or_none(meta.get("wall_seconds")),
            "sim_steps": bd.get("sim_steps"),
            "storage_overhead_bytes": storage,
        }
    return evals, {f"{exp_prefix}_manifest_sha256": mf_sha, "online_coevolution_config_sha256": online_cfg_sha, "per_seed": metas}, overheads


def load_readonly_from_start_arm(
    exp_root: Path,
    seeds: list[int],
    scene_bindings: dict[str, Any],
    *,
    arm_name: str,
    expected_pretrain_sha: str,
    expected_f0_sha: str,
    expected_d0_sha: str,
    expected_d0_splits_sha: str,
    expected_online_cfg_sha: str,
    expected_anchor_sha_by_seed: dict[int, str],
    expected_total_steps: int,
    expected_critic_updates: int,
    expected_scene_digest: dict[str, Any],
) -> tuple[dict[int, dict[str, list[dict[str, Any]]]], dict[str, Any], dict[int, dict[str, Any]]]:
    """严格只读加载并跨实验核验另一条全程训练臂（R0 或 P0），强绑同配置/同预训练/同 D0 与同种子锚点哈希。"""
    if arm_name == "R0":
        prefix, exp_id, branch_sub, done_name, eval_sub, bind_name, snap_file = (
            "exp02_from_start",
            "exp02_regret_from_start",
            "branch_r0_1m",
            "branch_r0_done.json",
            "arm_R0",
            "arm_r0_eval_binding.json",
            "curriculum_state.pt",
        )
    elif arm_name == "P0":
        prefix, exp_id, branch_sub, done_name, eval_sub, bind_name, snap_file = (
            "exp03_from_start",
            "exp03_replay_from_start",
            "branch_p0_1m",
            "branch_p0_done.json",
            "arm_P0",
            "arm_p0_eval_binding.json",
            "priority_index_state.pt",
        )
    else:
        raise ValueError(f"不支持的全程训练臂：{arm_name!r}")

    root = exp_root.resolve()
    mf_p = root / f"{prefix}_manifest.json"
    mf_sha_p = root / f"{prefix}_manifest.sha256"
    for p in (mf_p, mf_sha_p):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"缺少 {arm_name} 清单或校验文件：{p}")
    mf_sha = sha256_file(mf_p)
    if mf_sha != mf_sha_p.read_text(encoding="utf-8").strip().split()[0]:
        raise RuntimeError(f"{mf_p} SHA256 与 .sha256 失配")
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    if mf.get("experiment_id") != exp_id or mf.get("physics_version") != ENV_PHYSICS_VERSION:
        raise RuntimeError(f"{arm_name} manifest experiment_id/physics_version 失配")
    if mf.get("online_coevolution_config_sha256") != expected_online_cfg_sha:
        raise RuntimeError(f"{arm_name} online_coevolution_config_sha256 与当前全程配置不一致")
    up = mf.get("upstream") or {}
    if up.get("pretrain_base_sha256") != expected_pretrain_sha:
        raise RuntimeError(f"{arm_name} pretrain_base_sha256 失配")
    if up.get("f0_sha256") != expected_f0_sha:
        raise RuntimeError(f"{arm_name} f0_sha256 失配")
    if up.get("d0_npz_sha256") != expected_d0_sha or up.get("d0_splits_sha256") != expected_d0_splits_sha:
        raise RuntimeError(f"{arm_name} D0 数据或划分 SHA256 失配")
    if mf.get("scene_bindings") != expected_scene_digest:
        raise RuntimeError(f"{arm_name} scene_bindings 与当前实验不一致")

    evals: dict[int, dict[str, list[dict[str, Any]]]] = {}
    metas: dict[str, Any] = {}
    overheads: dict[int, dict[str, Any]] = {}
    for s in seeds:
        bdir = root / "train" / branch_sub / "TD3" / "pi1_finetune" / f"{branch_sub}_s{s}" / "closed" / f"seed_{s}"
        bd_p = bdir / done_name
        tsum_p = bdir / "training_summary.json"
        if bd_p.is_symlink() or not bd_p.is_file():
            raise FileNotFoundError(f"缺少 {arm_name} seed={s} {done_name}：{bd_p}")
        bd = json.loads(bd_p.read_text(encoding="utf-8"))
        if bd.get("manifest_sha256") != mf_sha or int(bd.get("seed", -999)) != int(s):
            raise RuntimeError(f"{arm_name} seed={s} {done_name} manifest/seed 失配")
        if bd.get("pretrain_base_sha256") != expected_pretrain_sha:
            raise RuntimeError(f"{arm_name} seed={s} pretrain_base_sha256 失配")
        if bd.get("decision_model_sha256") != expected_f0_sha:
            raise RuntimeError(f"{arm_name} seed={s} decision_model_sha256 与 F0 失配")
        if bd.get("d0_npz_sha256") != expected_d0_sha or bd.get("d0_splits_sha256") != expected_d0_splits_sha:
            raise RuntimeError(f"{arm_name} seed={s} D0/划分 SHA256 失配")
        if bd.get("anchor_episode_ids_sha256") != expected_anchor_sha_by_seed[s]:
            raise RuntimeError(
                f"{arm_name} seed={s} 锚点划分 SHA256 与当前臂不一致："
                f"{bd.get('anchor_episode_ids_sha256')} != {expected_anchor_sha_by_seed[s]}"
            )
        if int(bd.get("actual_new_env_steps", -1)) != int(expected_total_steps):
            raise RuntimeError(f"{arm_name} seed={s} 步数失配")
        if int(bd.get("actual_critic_updates", -1)) != int(expected_critic_updates):
            raise RuntimeError(f"{arm_name} seed={s} Critic 更新数失配")

        eval_dir = root / "eval" / eval_sub / f"seed_{s}"
        recs, meta = load_verified_arm_eval_readonly(
            arm_name=arm_name,
            seed=s,
            eval_dir=eval_dir,
            expected_manifest_sha=mf_sha,
            expected_controller_sha=str(bd["latest_ckpt_sha256"]),
            expected_capability_sha=expected_f0_sha,
            scene_bindings=scene_bindings,
        )
        verify_arm_eval_binding_readonly(
            eval_dir,
            recs,
            meta,
            arm_name=arm_name,
            binding_filename=bind_name,
            seed=s,
            expected_version_id=int(bd["last_active_version_id"]),
            expected_version_relpath=str(bd["last_active_version_relpath"]),
            expected_version_sha256=str(bd["last_active_version_sha256"]),
            expected_online_cfg_sha256=expected_online_cfg_sha,
            expected_anchor_ids_sha256=expected_anchor_sha_by_seed[s],
        )
        loop_elapsed = None
        if tsum_p.is_file() and not tsum_p.is_symlink():
            loop_elapsed = finite_float_or_none(
                json.loads(tsum_p.read_text(encoding="utf-8")).get("training_elapsed_seconds")
            )
        idx_est = None
        if arm_name == "P0":
            raw_est = (bd.get("storage_overhead_bytes") or {}).get("priority_index_arrays_estimated_bytes")
            if raw_est is not None:
                idx_est = int(raw_est)
        storage = collect_storage_overhead(
            bdir,
            out_root=root,
            seed=s,
            snapshot_state_filename=snap_file,
            priority_index_arrays_estimated_bytes=idx_est,
        )
        evals[s] = recs
        metas[str(s)] = {
            "controller_ckpt_sha256": meta["controller_ckpt_sha256"],
            "last_active_version_id": bd.get("last_active_version_id"),
            "last_active_version_sha256": bd.get("last_active_version_sha256"),
            "anchor_episode_ids_sha256": bd.get("anchor_episode_ids_sha256"),
        }
        overheads[s] = {
            "train_wall_seconds": finite_float_or_none(bd.get("wall_seconds")),
            "training_loop_elapsed_seconds": loop_elapsed,
            "eval_wall_seconds": finite_float_or_none(meta.get("wall_seconds")),
            "sim_steps": bd.get("sim_steps"),
            "storage_overhead_bytes": storage,
        }
    return evals, {f"{prefix}_manifest_sha256": mf_sha, "per_seed": metas}, overheads


def _fmt_ms(obj: dict[str, Any] | None, *, scale: float = 1.0, digits: int = 2, signed: bool = False) -> str:
    if not obj or obj.get("mean") is None:
        return "N/A"
    m = float(obj["mean"]) * scale
    sd = obj.get("sd")
    sign = "+" if signed else ""
    if sd is None:
        return f"{m:{sign}.{digits}f}"
    return f"{m:{sign}.{digits}f} ± {float(sd) * scale:.{digits}f}"


def render_from_start_markdown(
    report: dict[str, Any],
    *,
    arm_label: str,
    title: str,
) -> str:
    """渲染全程训练实验（R0 / P0）统一 Markdown 汇总报告。"""
    lines = [
        f"# {title}（SafeStep OFF）",
        "",
        f"- `run_id`: `{report['run_id']}`",
        f"- `manifest_sha256`: `{report['manifest_sha256']}`",
        f"- `config_sha256`: `{report['config_sha256']}`",
        f"- `online_coevolution_config_sha256`: `{report['online_coevolution_config_sha256']}`",
        f"- `d0_splits_sha256`: `{report.get('d0_splits_sha256')}`",
        f"- `seeds`: `{report['seeds']}` | `smoke`: `{report['smoke']}`",
        "",
    ]

    arm_sum = (report.get("arms_summary") or {}).get(arm_label)
    if arm_sum:
        bs = arm_sum.get("by_scene") or {}
        lines.extend(
            [
                f"## Arm {arm_label} 总体与分场景指标（均值 ± 样本标准差）",
                "",
                "| 场景 | CF-SR (%) | CR (%) | Dmg | PAR (%) | SR (%) | PL (m) | EC (N·s) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for sname, sdata in bs.items():
            m = sdata.get("metrics") or {}
            lines.append(
                f"| {sname} | {_fmt_ms(m.get('cf_sr'), scale=100.0)} | "
                f"{_fmt_ms(m.get('cr'), scale=100.0)} | "
                f"{_fmt_ms(m.get('dmg'), digits=4)} | "
                f"{_fmt_ms(m.get('par'), scale=100.0)} | "
                f"{_fmt_ms(m.get('sr'), scale=100.0)} | "
                f"{_fmt_ms(m.get('pl'))} | {_fmt_ms(m.get('ec'), digits=1)} |"
            )
        lines.append("")

    paired = report.get("paired_comparisons") or {}
    if paired:
        lines.extend(
            [
                "## 配对比较摘要（IID / Continual）",
                "",
                "| 对比 | 套件 | ΔCF-SR (%) | ΔCR (%) | ΔDmg | 共同成功 ΔPL (m) | 共同成功 ΔEC (N·s) | 共同成功样本数 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for k, cmp_obj in paired.items():
            bs = cmp_obj.get("by_scene") or {}
            for sname in ("iid_confirm_320", "continual_dynamic"):
                if sname not in bs:
                    continue
                d = bs[sname].get("deltas") or {}
                pl_d = bs[sname].get("common_success_pl_delta") or d.get("common_success_pl")
                ec_d = bs[sname].get("common_success_ec_delta") or d.get("common_success_ec")
                cs_n = bs[sname].get("common_success_n_per_seed")
                cs_str = "/".join(str(int(x)) for x in cs_n) if isinstance(cs_n, list) else "N/A"
                lines.append(
                    f"| {k} | {sname} | {_fmt_ms(d.get('cf_sr'), scale=100.0, signed=True)} | "
                    f"{_fmt_ms(d.get('cr'), scale=100.0, signed=True)} | "
                    f"{_fmt_ms(d.get('dmg'), digits=4, signed=True)} | "
                    f"{_fmt_ms(pl_d, signed=True)} | {_fmt_ms(ec_d, digits=1, signed=True)} | {cs_str} |"
                )
        lines.append("")

    unseen_miss = report.get("unseen_miss_diagnostics") or {}
    if unseen_miss:
        lines.extend(
            [
                "## 未见评估场景可归属撞损航段漏报代理与回合参考（跨臂统一门控）",
                "",
                "> 注：航段级指标仅覆盖可时间归属的 `damage_events` 撞损代理（不含无时间戳零损撞墙与已访全点后的返航歧义末段）；"
                "回合级列已如实命名，不作为首跳或航段漏报。",
                "",
                "| 臂 | 套件 | 可归属航段撞损漏报·双门 (%) | 首段撞损漏报·双门 (%) | 航段撞损漏报·UCB≤0.25 (%) | 初始选点可行且整回合事故·双门 (%) | 均值 p_coll_ucb |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for arm_k, um in unseen_miss.items():
            bs = um.get("by_scene") or {}
            for sname in ("iid_confirm_320", "continual_dynamic"):
                if sname not in bs:
                    continue
                m = bs[sname].get("metrics") or {}
                lines.append(
                    f"| {arm_k} | {sname} | {_fmt_ms(m.get('leg_damage_miss_rate_dual'), scale=100.0)} | "
                    f"{_fmt_ms(m.get('first_hop_damage_miss_rate_dual'), scale=100.0)} | "
                    f"{_fmt_ms(m.get('leg_damage_miss_rate_ucb'), scale=100.0)} | "
                    f"{_fmt_ms(m.get('init_decision_feasible_and_episode_accident_rate_dual'), scale=100.0)} | "
                    f"{_fmt_ms(m.get('mean_p_coll_ucb'), digits=4)} |"
                )
        lines.append("")

    paired_miss = report.get("paired_unseen_miss_deltas") or {}
    if paired_miss:
        lines.extend(
            [
                "## 未见场景配对撞损漏报代理差值（跨臂同口径，缺项列 N/A）",
                "",
                "| 对比 | 套件 | Δ可归属航段撞损漏报·双门 (%) | Δ首段撞损漏报·双门 (%) | Δ航段撞损漏报·UCB≤0.25 (%) | Δ均值 p_coll_ucb |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for pk, pm in paired_miss.items():
            bs = pm.get("by_scene") or {}
            for sname in ("iid_confirm_320", "continual_dynamic"):
                if sname not in bs:
                    continue
                d = bs[sname].get("deltas") or {}
                lines.append(
                    f"| {pk} | {sname} | {_fmt_ms(d.get('leg_damage_miss_rate_dual'), scale=100.0, signed=True)} | "
                    f"{_fmt_ms(d.get('first_hop_damage_miss_rate_dual'), scale=100.0, signed=True)} | "
                    f"{_fmt_ms(d.get('leg_damage_miss_rate_ucb'), scale=100.0, signed=True)} | "
                    f"{_fmt_ms(d.get('mean_p_coll_ucb'), digits=4, signed=True)} |"
                )
        lines.append("")

    bounds = report.get("interpretation_boundaries") or {}
    if bounds:
        lines.extend(["## 对照解释边界（§9.3）", ""])
        for k, b in bounds.items():
            lines.append(f"- **{k}**：{b.get('boundary', '')}")
        lines.append("")

    return "\n".join(lines) + "\n"
