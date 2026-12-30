"""CoEvoLoop 三组实验共用评估与配对归因模块（全程 SafeStep OFF）。

核心约定（对齐 experiments/AblationDesign.md §4–5 与 experiments/CoEvoLoopExperiments.md §6）：
  1. 严格关闭 SafeStep：直接通过 runtime.load_checkpoint 载入纯 TD3，不包装动作修正器；
  2. 11 份 confirm_v3_600k 冻结场景文件在开评前逐一复核 SHA256 与 (case_id, seed, track_id)；
  3. 支持按 IID 完整批次与连续部署单条轨迹边界保存与断点续跑，并可选原子同步到 Drive；
  4. 在 torch.set_num_threads(1) 生效后采集 runtime_env_fingerprint，避免记录启动期误导线程数；
  5. 严格按 (seed, category, case_id, scene_seed) 与 (track_id, voyage_order) 做配对统计，
     报告分场景指标、逐种子差值、三种子均值±样本标准差（ddof=1）、翻转数、共同成功 PL/EC 差值、
     首跳改变率、越限/回退统计及 A-F == (A-E) + (E-F) 加法恒等校验。
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import torch

from Decision.coevo.selector import clear_model_cache
from evaluator import evaluate_suite
from experiments.coevo_benchmark.eval_coevo import make_coevo_decision_config
from experiments.coevo_benchmark.input_migration import (
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    sync_batch_to_drive_atomic,
)
from experiments.coevo_benchmark.run_ablation_group_a import (
    EXPECTED_PHASE3B_MANIFEST_SHA256,
    IID_CATEGORIES_ORDER,
    _calc_continual_track_level,
    _calc_subset_metrics,
    _mean_sd,
)
from experiments.coevo_benchmark.run_step3a_orthogonal import collect_runtime_env_fingerprint
from runtime import load_checkpoint

ALL_METRIC_KEYS: tuple[str, ...] = (
    "cf_sr",
    "cr",
    "dmg",
    "pl",
    "ec",
    "sr",
    "par",
    "pt",
    "sm",
    "it_dec",
)


def load_and_verify_confirm_v3_bindings_from_root(
    scene_root: Path,
    phase3b_manifest_path: Path,
) -> dict[str, Any]:
    """从指定目录（本机或映射只读副本）加载并强校验 11 份 confirm_v3_600k 场景文件 SHA256。"""
    p3b_mp = Path(phase3b_manifest_path)
    if p3b_mp.is_symlink() or not p3b_mp.is_file():
        raise FileNotFoundError(f"缺少或非法 Phase 3B 清单：{p3b_mp}")
    p3b_sha = sha256_file(p3b_mp)
    if p3b_sha != EXPECTED_PHASE3B_MANIFEST_SHA256:
        raise RuntimeError(
            f"Phase 3B 清单 SHA256 失配：{p3b_sha} != {EXPECTED_PHASE3B_MANIFEST_SHA256}"
        )
    p3b_mf = json.loads(p3b_mp.read_text(encoding="utf-8"))

    s_root = Path(scene_root)
    if s_root.is_symlink() or not s_root.is_dir():
        raise FileNotFoundError(f"场景根目录不存在或为符号链接：{s_root}")

    iid_path = s_root / "iid_confirm_320.json"
    if iid_path.is_symlink() or not iid_path.is_file():
        raise FileNotFoundError(f"缺少或非法 IID 场景文件：{iid_path}")
    exp_iid_sha = str(p3b_mf["iid_confirm_320"]["sha256"])
    got_iid_sha = sha256_file(iid_path)
    if got_iid_sha != exp_iid_sha:
        raise RuntimeError(f"iid_confirm_320.json SHA256 失配：{got_iid_sha} != {exp_iid_sha}")
    iid_obj = json.loads(iid_path.read_text(encoding="utf-8"))
    iid_keys = [(str(c["case_id"]), int(c["seed"])) for c in iid_obj["cases"]]
    if len(iid_keys) != 320 or len(set(iid_keys)) != 320:
        raise RuntimeError(f"iid_confirm_320 案例数异常：{len(iid_keys)}")

    tracks_out: list[dict[str, Any]] = []
    cont_keys: list[tuple[str, int]] = []
    cont_track_by_key: dict[tuple[str, int], str] = {}
    p3b_tracks = p3b_mf["continual_dynamic"]["tracks"]
    if len(p3b_tracks) != 10:
        raise RuntimeError(f"预期 10 条 continual 轨迹，实得 {len(p3b_tracks)}")
    for tr in p3b_tracks:
        tid = str(tr["track_id"])
        exp_t_sha = str(tr["sha256"])
        tp = s_root / "continual" / f"{tid}.json"
        if (s_root / "continual").is_symlink() or tp.is_symlink() or not tp.is_file():
            raise FileNotFoundError(f"缺少或非法 continual 场景文件：{tp}")
        got_t_sha = sha256_file(tp)
        if got_t_sha != exp_t_sha:
            raise RuntimeError(f"{tid}.json SHA256 失配：{got_t_sha} != {exp_t_sha}")
        t_obj = json.loads(tp.read_text(encoding="utf-8"))
        t_keys = [(str(c["case_id"]), int(c["seed"])) for c in t_obj["cases"]]
        if len(t_keys) != 8:
            raise RuntimeError(f"{tid} 航次数异常：{len(t_keys)}")
        for ck in t_keys:
            if ck in cont_track_by_key:
                raise RuntimeError(f"continual 存在重复 (case_id, seed)：{ck}")
            cont_track_by_key[ck] = tid
        cont_keys.extend(t_keys)
        tracks_out.append(
            {
                "track_id": tid,
                "path": str(tp.resolve()),
                "sha256": got_t_sha,
                "num_cases": len(t_keys),
                "expected_keys": [[cid, sd] for cid, sd in t_keys],
            }
        )

    return {
        "phase3b_manifest_path": str(p3b_mp.resolve()),
        "phase3b_manifest_sha256": p3b_sha,
        "num_scene_files": 11,
        "iid_confirm_320": {
            "path": str(iid_path.resolve()),
            "sha256": got_iid_sha,
            "num_cases": len(iid_keys),
            "expected_keys": [[cid, sd] for cid, sd in iid_keys],
        },
        "continual_dynamic": {
            "tracks": tracks_out,
            "total_cases": len(cont_keys),
            "expected_keys": [[cid, sd] for cid, sd in cont_keys],
            "expected_track_by_key": {f"{cid}::{sd}": tid for (cid, sd), tid in cont_track_by_key.items()},
        },
    }


def _reverify_scene_files(scene_bindings: dict[str, Any]) -> None:
    iid_p = Path(scene_bindings["iid_confirm_320"]["path"])
    if iid_p.is_symlink() or not iid_p.is_file():
        raise FileNotFoundError(f"评估前复核失败，IID 场景缺失或为符号链接：{iid_p}")
    if sha256_file(iid_p) != str(scene_bindings["iid_confirm_320"]["sha256"]):
        raise RuntimeError(f"评估前复核失败，IID 场景文件 SHA256 已变化：{iid_p}")
    for tr in scene_bindings["continual_dynamic"]["tracks"]:
        tp = Path(tr["path"])
        if tp.is_symlink() or not tp.is_file():
            raise FileNotFoundError(f"评估前复核失败，continual 场景缺失或为符号链接：{tp}")
        if sha256_file(tp) != str(tr["sha256"]):
            raise RuntimeError(f"评估前复核失败，continual 场景文件 SHA256 已变化：{tp}")


def _verify_episode_keys(
    iid_recs: list[dict[str, Any]],
    cont_recs: list[dict[str, Any]],
    scene_bindings: dict[str, Any],
    *,
    label: str,
) -> None:
    exp_iid = [(str(cid), int(sd)) for cid, sd in scene_bindings["iid_confirm_320"]["expected_keys"]]
    got_iid = [(str(r.get("case_id")), int(r.get("seed", -1))) for r in iid_recs]
    if got_iid != exp_iid:
        raise RuntimeError(f"{label} IID (case_id, seed) 键序列与冻结场景不匹配")

    exp_cont = [(str(cid), int(sd)) for cid, sd in scene_bindings["continual_dynamic"]["expected_keys"]]
    got_cont = [(str(r.get("case_id")), int(r.get("seed", -1))) for r in cont_recs]
    if got_cont != exp_cont:
        raise RuntimeError(f"{label} continual (case_id, seed) 键序列与冻结场景不匹配")

    exp_track_map = dict(scene_bindings["continual_dynamic"]["expected_track_by_key"])
    for r in cont_recs:
        k = f"{r['case_id']}::{int(r['seed'])}"
        if str(r.get("track_id", "")) != exp_track_map.get(k):
            raise RuntimeError(f"{label} continual track_id 失配：{k}")


def _canonical_dec_cfg_hash_from_meta(
    dec_cfg: dict[str, Any],
    *,
    capability_ckpt_sha256: str,
    effective_residual_sha256: str,
) -> str:
    norm = copy.deepcopy(dec_cfg)
    norm.pop("model_path", None)
    norm.pop("online_residual_path", None)
    norm.pop("closedloop_adapter_path", None)
    norm["capability_ckpt_sha256"] = str(capability_ckpt_sha256)
    norm["effective_residual_sha256"] = str(effective_residual_sha256)
    raw = json.dumps(norm, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _verify_extra_binding(
    record: dict[str, Any],
    expected_extra_binding: dict[str, Any] | None,
    *,
    label: str,
) -> None:
    """强校验实验 5 扩展绑定（严格区分缺失键与显式 None，防跨组/跨行/跨列/跨种子/跨平台错用缓存）。"""
    if expected_extra_binding is None:
        return
    got = record.get("extra_binding")
    if not isinstance(got, dict):
        raise RuntimeError(f"{label} 缺少必需的 extra_binding 字段，拒绝复用旧/无绑定缓存")
    diffs: dict[str, Any] = {}
    for k, exp_v in expected_extra_binding.items():
        if k not in got:
            diffs[k] = {"expected": exp_v, "got": "<MISSING>"}
        elif isinstance(exp_v, dict):
            gv = got[k]
            if not isinstance(gv, dict) or set(gv.keys()) != set(exp_v.keys()) or any(gv[sk] != exp_v[sk] for sk in exp_v):
                diffs[k] = {"expected": exp_v, "got": gv}
        elif got[k] != exp_v:
            diffs[k] = {"expected": exp_v, "got": got[k]}
    if diffs:
        raise RuntimeError(
            f"{label} extra_binding 失配（拒绝跨组/跨行/跨列/跨种子/跨平台误用缓存）："
            f"{json.dumps(diffs, ensure_ascii=False)}"
        )


def load_verified_arm_eval_readonly(
    *,
    arm_name: str,
    seed: int,
    eval_dir: Path,
    expected_manifest_sha: str,
    expected_controller_sha: str,
    expected_capability_sha: str,
    scene_bindings: dict[str, Any],
    expected_extra_binding: dict[str, Any] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """严格只读加载并校验已完成的单臂评估产物；缺失或校验不符立即报错，绝不触发任何模型加载或补算。"""
    ed = Path(eval_dir)
    meta_path = ed / "eval_meta.json"
    iid_ep_path = ed / "iid_confirm_320" / "episodes.json"
    cont_ep_path = ed / "continual_dynamic" / "episodes.json"
    label = f"ReadOnlyEval[{arm_name},s={seed}]"
    for p in (ed, meta_path, iid_ep_path, cont_ep_path):
        if p.is_symlink() or not p.exists():
            raise FileNotFoundError(f"{label} 缺少已完成评估产物或含非法符号链接：{p}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("arm") != arm_name:
        raise RuntimeError(f"{label} eval_meta.arm 失配：{meta.get('arm')!r} != {arm_name!r}")
    if int(meta.get("seed", -999)) != int(seed):
        raise RuntimeError(f"{label} eval_meta.seed 失配：{meta.get('seed')} != {seed}")
    if meta.get("manifest_sha256") != expected_manifest_sha:
        raise RuntimeError(
            f"{label} eval_meta.manifest_sha256 失配：{meta.get('manifest_sha256')} != {expected_manifest_sha}"
        )
    if meta.get("safestep_enabled") is not False:
        raise RuntimeError(f"{label} safestep_enabled 必须为 False：{meta.get('safestep_enabled')!r}")
    if meta.get("controller_ckpt_sha256") != expected_controller_sha:
        raise RuntimeError(
            f"{label} 控制器 SHA256 失配：{meta.get('controller_ckpt_sha256')} != {expected_controller_sha}"
        )
    if meta.get("capability_ckpt_sha256") != expected_capability_sha:
        raise RuntimeError(
            f"{label} 能力模型 SHA256 失配：{meta.get('capability_ckpt_sha256')} != {expected_capability_sha}"
        )
    _verify_extra_binding(meta, expected_extra_binding, label=label)

    # 校验 eval_meta.decision_config 实际内容与 extra_binding 规范化签名一致（防止仅改 decision_config 绕过校验）
    if expected_extra_binding is not None:
        dec_cfg_meta = meta.get("decision_config")
        if not isinstance(dec_cfg_meta, dict):
            raise RuntimeError(f"{label} eval_meta 缺少有效的 decision_config")
        if "model_type" in expected_extra_binding and dec_cfg_meta.get("strategy") != expected_extra_binding["model_type"]:
            raise RuntimeError(
                f"{label} eval_meta.decision_config.strategy 失配："
                f"{dec_cfg_meta.get('strategy')!r} != {expected_extra_binding['model_type']!r}"
            )
        if "planner_mode" in expected_extra_binding:
            got_pm = dec_cfg_meta.get("planner_mode", "caproute")
            if got_pm != expected_extra_binding["planner_mode"]:
                raise RuntimeError(
                    f"{label} eval_meta.decision_config.planner_mode 失配："
                    f"{got_pm!r} != {expected_extra_binding['planner_mode']!r}"
                )
        if "effective_residual_sha256" in expected_extra_binding:
            has_res_path = bool(dec_cfg_meta.get("online_residual_path"))
            expect_no_res = expected_extra_binding["effective_residual_sha256"] == "NONE"
            if expect_no_res and has_res_path:
                raise RuntimeError(f"{label} 预期无残差，但 eval_meta.decision_config 含 online_residual_path")
            if (not expect_no_res) and (not has_res_path):
                raise RuntimeError(f"{label} 预期启用残差，但 eval_meta.decision_config 缺少 online_residual_path")
        if "canonical_decision_config_sha256" in expected_extra_binding and "effective_residual_sha256" in expected_extra_binding:
            recomputed_dec_sha = _canonical_dec_cfg_hash_from_meta(
                dec_cfg_meta,
                capability_ckpt_sha256=expected_capability_sha,
                effective_residual_sha256=str(expected_extra_binding["effective_residual_sha256"]),
            )
            if recomputed_dec_sha != expected_extra_binding["canonical_decision_config_sha256"]:
                raise RuntimeError(
                    f"{label} eval_meta.decision_config 规范化签名失配："
                    f"{recomputed_dec_sha} != {expected_extra_binding['canonical_decision_config_sha256']}"
                )

    got_iid_sha = sha256_file(iid_ep_path)
    got_cont_sha = sha256_file(cont_ep_path)
    if got_iid_sha != meta.get("iid_episodes_sha256"):
        raise RuntimeError(f"{label} iid episodes.json SHA256 与 eval_meta 不一致")
    if got_cont_sha != meta.get("continual_episodes_sha256"):
        raise RuntimeError(f"{label} continual episodes.json SHA256 与 eval_meta 不一致")

    iid_recs = json.loads(iid_ep_path.read_text(encoding="utf-8"))
    cont_recs = json.loads(cont_ep_path.read_text(encoding="utf-8"))
    _verify_episode_keys(iid_recs, cont_recs, scene_bindings, label=label)

    # 若要求强绑定，逐项核验 IID batch_done 与每条连续轨迹 done 的所有核心字段及内容与汇总完全一致
    if expected_extra_binding is not None:
        iid_done_p = ed / "iid_confirm_320" / "batch_done.json"
        if iid_done_p.is_symlink() or not iid_done_p.is_file():
            raise FileNotFoundError(f"{label} 缺少 IID 批次完成标记：{iid_done_p}")
        bd = json.loads(iid_done_p.read_text(encoding="utf-8"))
        if (
            bd.get("arm") != arm_name
            or int(bd.get("seed", -999)) != int(seed)
            or bd.get("manifest_sha256") != expected_manifest_sha
            or bd.get("controller_ckpt_sha256") != expected_controller_sha
            or bd.get("capability_ckpt_sha256") != expected_capability_sha
            or bd.get("scene_sha256") != str(scene_bindings["iid_confirm_320"]["sha256"])
            or bd.get("episodes_sha256") != got_iid_sha
            or int(bd.get("num_episodes", -1)) != len(iid_recs)
        ):
            raise RuntimeError(f"{label} IID batch_done.json 核心字段与汇总或场景不匹配：{iid_done_p}")
        _verify_extra_binding(bd, expected_extra_binding, label=f"{label}[iid_batch_done]")

        rebuilt_cont: list[dict[str, Any]] = []
        for tr in scene_bindings["continual_dynamic"]["tracks"]:
            tid = str(tr["track_id"])
            t_ep_p = ed / "continual_dynamic" / "tracks" / f"{tid}.json"
            td_p = ed / "continual_dynamic" / "tracks" / f"{tid}.done.json"
            if t_ep_p.is_symlink() or not t_ep_p.is_file() or td_p.is_symlink() or not td_p.is_file():
                raise FileNotFoundError(f"{label} 缺少连续轨迹文件或完成标记：{tid}")
            td = json.loads(td_p.read_text(encoding="utf-8"))
            got_t_sha = sha256_file(t_ep_p)
            trecs = json.loads(t_ep_p.read_text(encoding="utf-8"))
            if (
                td.get("arm") != arm_name
                or int(td.get("seed", -999)) != int(seed)
                or td.get("track_id") != tid
                or td.get("manifest_sha256") != expected_manifest_sha
                or td.get("controller_ckpt_sha256") != expected_controller_sha
                or td.get("capability_ckpt_sha256") != expected_capability_sha
                or td.get("scene_sha256") != str(tr["sha256"])
                or td.get("episodes_sha256") != got_t_sha
                or int(td.get("num_episodes", -1)) != len(trecs)
            ):
                raise RuntimeError(f"{label} track={tid} done 标记核心字段与轨迹或场景不匹配：{td_p}")
            _verify_extra_binding(td, expected_extra_binding, label=f"{label}[track={tid}]")
            rebuilt_cont.extend(trecs)
        if rebuilt_cont != cont_recs:
            raise RuntimeError(f"{label} continual_dynamic/episodes.json 与逐轨 tracks/*.json 拼接内容不一致")

    return {"iid_confirm_320": iid_recs, "continual_dynamic": cont_recs}, meta


def evaluate_arm_seed(
    *,
    arm_name: str,
    seed: int,
    controller_ckpt: Path,
    capability_ckpt: Path,
    scene_bindings: dict[str, Any],
    eval_dir: Path,
    manifest_sha: str,
    device: str = "cuda",
    resume: bool = False,
    decision_config_override: dict[str, Any] | None = None,
    drive_eval_sync_dir: Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    extra_binding: dict[str, Any] | None = None,
    resource_check_callback: Callable[[str], None] | None = None,
    inference_mode: bool = False,
    runtime_fingerprint_override: dict[str, Any] | None = None,
    compute_lifecycle_callback: Any | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """按统一口径评估单臂单种子（SafeStep OFF），支持 IID 与单条连续轨迹边界断点续跑及 Drive 同步。"""
    ctrl_p = Path(controller_ckpt)
    cap_p = Path(capability_ckpt)
    for p in (ctrl_p, cap_p):
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"评估权重缺失或为符号链接：{p}")
    ctrl_sha = sha256_file(ctrl_p)
    cap_sha = sha256_file(cap_p)

    meta_path = eval_dir / "eval_meta.json"
    iid_dir = eval_dir / "iid_confirm_320"
    iid_ep_path = iid_dir / "episodes.json"
    iid_done_path = iid_dir / "batch_done.json"
    cont_dir = eval_dir / "continual_dynamic"
    cont_ep_path = cont_dir / "episodes.json"
    tracks_dir = cont_dir / "tracks"

    label = f"Arm-{arm_name} seed={seed}"

    # 1) 若整臂已完成且指纹/哈希全一致，直接验证后复用（带 extra_binding 时复用强校验只读加载器）
    if resume and meta_path.is_file():
        if extra_binding is not None:
            loaded_recs, meta = load_verified_arm_eval_readonly(
                arm_name=arm_name,
                seed=seed,
                eval_dir=eval_dir,
                expected_manifest_sha=manifest_sha,
                expected_controller_sha=ctrl_sha,
                expected_capability_sha=cap_sha,
                scene_bindings=scene_bindings,
                expected_extra_binding=extra_binding,
            )
            if drive_eval_sync_dir is not None:
                from experiments.coevo_benchmark.exp05_oom_guard import ensure_drive_batch_synced

                ensure_drive_batch_synced(
                    eval_dir,
                    drive_eval_sync_dir,
                    batch_meta={"arm": arm_name, "seed": int(seed), "status": "complete_resync"},
                )
            print(f"[Eval:{arm_name}] Resume verified complete seed={seed}", flush=True)
            return loaded_recs, meta
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("arm") != arm_name
            or int(meta.get("seed", -999)) != int(seed)
            or meta.get("manifest_sha256") != manifest_sha
            or meta.get("controller_ckpt_sha256") != ctrl_sha
            or meta.get("capability_ckpt_sha256") != cap_sha
            or meta.get("safestep_enabled") is not False
        ):
            raise RuntimeError(f"{label} 既有评估指纹失配，拒绝静默复用：{meta_path}")
        if (
            sha256_file(iid_ep_path) != meta["iid_episodes_sha256"]
            or sha256_file(cont_ep_path) != meta["continual_episodes_sha256"]
        ):
            raise RuntimeError(f"{label} 既有评估 episodes.json SHA256 校验失败")
        iid_recs = json.loads(iid_ep_path.read_text(encoding="utf-8"))
        cont_recs = json.loads(cont_ep_path.read_text(encoding="utf-8"))
        _verify_episode_keys(iid_recs, cont_recs, scene_bindings, label=label)
        print(f"[Eval:{arm_name}] Resume verified complete seed={seed}", flush=True)
        return {"iid_confirm_320": iid_recs, "continual_dynamic": cont_recs}, meta

    t0 = time.perf_counter()
    _reverify_scene_files(scene_bindings)
    if resource_check_callback is not None:
        resource_check_callback(f"{arm_name}_s{seed}_start")

    # 先固定线程数并加载模型，再采集真实有效的 runtime_env_fingerprint（避免记录启动期 14 线程）
    torch.set_num_threads(1)
    clear_model_cache()
    agent, encoder, ckpt_meta = load_checkpoint(ctrl_p, device)
    torch.set_num_threads(1)
    runtime_fp = (
        copy.deepcopy(runtime_fingerprint_override)
        if runtime_fingerprint_override is not None
        else collect_runtime_env_fingerprint(device)
    )

    if decision_config_override is not None:
        dec_cfg = copy.deepcopy(decision_config_override)
    else:
        dec_cfg = make_coevo_decision_config(
            "coevo_cfm",
            cap_p,
            device=device,
            replan_mode="closed_loop",
            enable_midleg_replan=False,
            enable_online_calibration=False,
            enable_nearfield_stress=False,
            seed=0,
        )

    # 2) IID 批次（支持批次级断点续跑）
    iid_scene_p = Path(scene_bindings["iid_confirm_320"]["path"])
    iid_scene_sha = str(scene_bindings["iid_confirm_320"]["sha256"])
    exp_iid_keys = [(str(cid), int(sd)) for cid, sd in scene_bindings["iid_confirm_320"]["expected_keys"]]
    iid_recs: list[dict[str, Any]] | None = None
    if resume and iid_done_path.is_file() and iid_ep_path.is_file():
        bd = json.loads(iid_done_path.read_text(encoding="utf-8"))
        if (
            bd.get("arm") == arm_name
            and int(bd.get("seed", -999)) == int(seed)
            and bd.get("manifest_sha256") == manifest_sha
            and bd.get("controller_ckpt_sha256") == ctrl_sha
            and bd.get("capability_ckpt_sha256") == cap_sha
            and bd.get("scene_sha256") == iid_scene_sha
            and sha256_file(iid_ep_path) == bd.get("episodes_sha256")
        ):
            _verify_extra_binding(bd, extra_binding, label=f"{label}[iid_batch_done]")
            cand = json.loads(iid_ep_path.read_text(encoding="utf-8"))
            got = [(str(r.get("case_id")), int(r.get("seed", -1))) for r in cand]
            if got == exp_iid_keys:
                iid_recs = cand
                if drive_eval_sync_dir is not None:
                    from experiments.coevo_benchmark.exp05_oom_guard import ensure_drive_batch_synced

                    ensure_drive_batch_synced(
                        iid_dir,
                        drive_eval_sync_dir / "iid_confirm_320",
                        batch_meta={"arm": arm_name, "seed": int(seed), "batch": "iid_confirm_320"},
                    )
                print(f"[Eval:{arm_name}] Resume verified IID batch seed={seed} ({len(iid_recs)} eps)", flush=True)
            else:
                raise RuntimeError(f"{label} IID 缓存键序列不匹配")
        else:
            raise RuntimeError(f"{label} IID 缓存指纹失配，拒绝复用：{iid_done_path}")

    if iid_recs is None:
        if resource_check_callback is not None:
            resource_check_callback(f"{arm_name}_s{seed}_before_iid")
        t_iid = time.perf_counter()
        iid_suite_obj = json.loads(iid_scene_p.read_text(encoding="utf-8"))
        if compute_lifecycle_callback is not None:
            compute_lifecycle_callback("compute_enter")
        try:
            if inference_mode:
                with torch.inference_mode():
                    _, iid_recs = evaluate_suite(
                        agent,
                        encoder,
                        iid_suite_obj,
                        decision_config=copy.deepcopy(dec_cfg),
                        output_dir=None,
                        save_trajectories=False,
                        keep_online_state=False,
                    )
            else:
                _, iid_recs = evaluate_suite(
                    agent,
                    encoder,
                    iid_suite_obj,
                    decision_config=copy.deepcopy(dec_cfg),
                    output_dir=None,
                    save_trajectories=False,
                    keep_online_state=False,
                )
        finally:
            if compute_lifecycle_callback is not None:
                compute_lifecycle_callback("compute_exit")
        cat_by_id = {c["case_id"]: c.get("category") for c in iid_suite_obj["cases"]}
        tag_by_id = {c["case_id"]: c.get("stage_tag") for c in iid_suite_obj["cases"]}
        for r in iid_recs:
            cid = r.get("case_id")
            if cid in cat_by_id:
                r["category"] = cat_by_id[cid]
            if cid in tag_by_id:
                r["stage_tag"] = tag_by_id[cid]
        got = [(str(r.get("case_id")), int(r.get("seed", -1))) for r in iid_recs]
        if got != exp_iid_keys:
            raise RuntimeError(f"{label} 新评估 IID 键序列失配")
        atomic_write_json(iid_ep_path, iid_recs)
        iid_ep_sha = sha256_file(iid_ep_path)
        iid_done_payload: dict[str, Any] = {
            "arm": arm_name,
            "seed": int(seed),
            "manifest_sha256": manifest_sha,
            "controller_ckpt_sha256": ctrl_sha,
            "capability_ckpt_sha256": cap_sha,
            "scene_sha256": iid_scene_sha,
            "num_episodes": len(iid_recs),
            "episodes_sha256": iid_ep_sha,
            "wall_seconds": float(time.perf_counter() - t_iid),
        }
        if extra_binding is not None:
            iid_done_payload["extra_binding"] = copy.deepcopy(extra_binding)
        atomic_write_json(iid_done_path, iid_done_payload)
        if drive_eval_sync_dir is not None:
            sync_batch_to_drive_atomic(
                iid_dir,
                drive_eval_sync_dir / "iid_confirm_320",
                batch_meta={"arm": arm_name, "seed": int(seed), "batch": "iid_confirm_320"},
            )
        if progress_callback is not None:
            progress_callback({"arm": arm_name, "seed": int(seed), "batch": "iid_confirm_320", "count": len(iid_recs)})
        del iid_suite_obj
        gc.collect()
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        if resource_check_callback is not None:
            resource_check_callback(f"{arm_name}_s{seed}_after_iid")

    # 3) 连续部署按整条轨迹边界逐轨评估与续跑
    tracks_dir.mkdir(parents=True, exist_ok=True)
    cont_recs: list[dict[str, Any]] = []
    for tr in scene_bindings["continual_dynamic"]["tracks"]:
        tid = str(tr["track_id"])
        t_scene_p = Path(tr["path"])
        t_scene_sha = str(tr["sha256"])
        t_ep_path = tracks_dir / f"{tid}.json"
        t_done_path = tracks_dir / f"{tid}.done.json"

        t_suite = json.loads(t_scene_p.read_text(encoding="utf-8"))
        exp_t_keys = [(str(c["case_id"]), int(c["seed"])) for c in t_suite["cases"]]
        trecs: list[dict[str, Any]] | None = None

        if resume and t_done_path.is_file() and t_ep_path.is_file():
            td = json.loads(t_done_path.read_text(encoding="utf-8"))
            if (
                td.get("arm") == arm_name
                and int(td.get("seed", -999)) == int(seed)
                and td.get("track_id") == tid
                and td.get("manifest_sha256") == manifest_sha
                and td.get("controller_ckpt_sha256") == ctrl_sha
                and td.get("capability_ckpt_sha256") == cap_sha
                and td.get("scene_sha256") == t_scene_sha
                and sha256_file(t_ep_path) == td.get("episodes_sha256")
            ):
                _verify_extra_binding(td, extra_binding, label=f"{label}[track={tid}]")
                cand = json.loads(t_ep_path.read_text(encoding="utf-8"))
                got = [(str(r.get("case_id")), int(r.get("seed", -1))) for r in cand]
                if got == exp_t_keys and all(str(r.get("track_id")) == tid for r in cand):
                    trecs = cand
                    if drive_eval_sync_dir is not None:
                        from experiments.coevo_benchmark.exp05_oom_guard import ensure_drive_batch_synced

                        ensure_drive_batch_synced(
                            tracks_dir,
                            drive_eval_sync_dir / "continual_dynamic" / "tracks",
                            batch_meta={"arm": arm_name, "seed": int(seed), "latest_track": tid},
                        )
                else:
                    raise RuntimeError(f"{label} track={tid} 缓存键序列不匹配")
            else:
                raise RuntimeError(f"{label} track={tid} 缓存指纹失配，拒绝复用：{t_done_path}")

        if trecs is None:
            if resource_check_callback is not None:
                resource_check_callback(f"{arm_name}_s{seed}_before_{tid}")
            t_tr = time.perf_counter()
            if compute_lifecycle_callback is not None:
                compute_lifecycle_callback("compute_enter")
            try:
                if inference_mode:
                    with torch.inference_mode():
                        _, trecs = evaluate_suite(
                            agent,
                            encoder,
                            t_suite,
                            decision_config=copy.deepcopy(dec_cfg),
                            output_dir=None,
                            save_trajectories=False,
                            keep_online_state=False,
                        )
                else:
                    _, trecs = evaluate_suite(
                        agent,
                        encoder,
                        t_suite,
                        decision_config=copy.deepcopy(dec_cfg),
                        output_dir=None,
                        save_trajectories=False,
                        keep_online_state=False,
                    )
            finally:
                if compute_lifecycle_callback is not None:
                    compute_lifecycle_callback("compute_exit")
            t_cat = {c["case_id"]: c.get("category") for c in t_suite["cases"]}
            t_tag = {c["case_id"]: c.get("stage_tag") for c in t_suite["cases"]}
            for r in trecs:
                r["track_id"] = tid
                cid = r.get("case_id")
                if cid in t_cat:
                    r["category"] = t_cat[cid]
                if cid in t_tag:
                    r["stage_tag"] = t_tag[cid]
            got = [(str(r.get("case_id")), int(r.get("seed", -1))) for r in trecs]
            if got != exp_t_keys:
                raise RuntimeError(f"{label} track={tid} 新评估键序列失配")
            atomic_write_json(t_ep_path, trecs)
            t_done_payload: dict[str, Any] = {
                "arm": arm_name,
                "seed": int(seed),
                "track_id": tid,
                "manifest_sha256": manifest_sha,
                "controller_ckpt_sha256": ctrl_sha,
                "capability_ckpt_sha256": cap_sha,
                "scene_sha256": t_scene_sha,
                "num_episodes": len(trecs),
                "episodes_sha256": sha256_file(t_ep_path),
                "wall_seconds": float(time.perf_counter() - t_tr),
            }
            if extra_binding is not None:
                t_done_payload["extra_binding"] = copy.deepcopy(extra_binding)
            atomic_write_json(t_done_path, t_done_payload)
            if drive_eval_sync_dir is not None:
                sync_batch_to_drive_atomic(
                    tracks_dir,
                    drive_eval_sync_dir / "continual_dynamic" / "tracks",
                    batch_meta={"arm": arm_name, "seed": int(seed), "latest_track": tid},
                )
            if progress_callback is not None:
                progress_callback({"arm": arm_name, "seed": int(seed), "batch": f"continual/{tid}", "count": len(trecs)})
            gc.collect()
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            if resource_check_callback is not None:
                resource_check_callback(f"{arm_name}_s{seed}_after_{tid}")
        cont_recs.extend(trecs)

    _verify_episode_keys(iid_recs, cont_recs, scene_bindings, label=label)
    atomic_write_json(cont_ep_path, cont_recs)
    iid_sha = sha256_file(iid_ep_path)
    cont_sha = sha256_file(cont_ep_path)
    atomic_write_text(iid_dir / "episodes.sha256", f"{iid_sha}  episodes.json\n")
    atomic_write_text(cont_dir / "episodes.sha256", f"{cont_sha}  episodes.json\n")

    meta: dict[str, Any] = {
        "arm": arm_name,
        "seed": int(seed),
        "manifest_sha256": manifest_sha,
        "runtime_env_fingerprint": runtime_fp,
        "safestep_enabled": False,
        "controller_variant": "latest_1m",
        "controller_ckpt_path": str(ctrl_p.resolve()),
        "controller_ckpt_sha256": ctrl_sha,
        "controller_global_step": int(ckpt_meta.get("global_step", -1)),
        "capability_ckpt_path": str(cap_p.resolve()),
        "capability_ckpt_sha256": cap_sha,
        "decision_config": dec_cfg,
        "iid_episodes_sha256": iid_sha,
        "continual_episodes_sha256": cont_sha,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    if extra_binding is not None:
        meta["extra_binding"] = copy.deepcopy(extra_binding)
    atomic_write_json(meta_path, meta)
    if drive_eval_sync_dir is not None:
        sync_batch_to_drive_atomic(
            eval_dir,
            drive_eval_sync_dir,
            batch_meta={"arm": arm_name, "seed": int(seed), "status": "complete"},
        )
    print(
        f"[Eval:{arm_name}] Finished seed={seed} in {meta['wall_seconds']:.1f}s "
        f"(iid={len(iid_recs)}, cont={len(cont_recs)})",
        flush=True,
    )
    return {"iid_confirm_320": iid_recs, "continual_dynamic": cont_recs}, meta


def compute_arm_summary(
    per_seed_evals: dict[int, dict[str, list[dict[str, Any]]]],
    seeds: list[int],
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """按 AblationDesign.md §4 汇总单臂分场景与总体指标（先种子内统计，再跨种子均值±样本标准差）。"""
    categories = sorted(
        {str(r.get("category")) for s in seeds for r in per_seed_evals[s]["iid_confirm_320"]},
        key=lambda c: IID_CATEGORIES_ORDER.index(c) if c in IID_CATEGORIES_ORDER else 999,
    )
    by_scene: dict[str, Any] = {}
    for cat in categories:
        per_seed_m = [
            _calc_subset_metrics([r for r in per_seed_evals[s]["iid_confirm_320"] if str(r.get("category")) == cat])
            for s in seeds
        ]
        by_scene[cat] = {
            "n_per_seed": int(per_seed_m[0]["n"]),
            "metrics": {
                k: _mean_sd([float(m[k]) for m in per_seed_m])
                for k in ALL_METRIC_KEYS
                if all(m[k] is not None for m in per_seed_m)
            },
        }
    iid_per_seed = [_calc_subset_metrics(per_seed_evals[s]["iid_confirm_320"]) for s in seeds]
    by_scene["iid_confirm_320"] = {
        "n_per_seed": int(iid_per_seed[0]["n"]),
        "metrics": {
            k: _mean_sd([float(m[k]) for m in iid_per_seed])
            for k in ALL_METRIC_KEYS
            if all(m[k] is not None for m in iid_per_seed)
        },
    }
    cont_per_seed = [_calc_continual_track_level(per_seed_evals[s]["continual_dynamic"]) for s in seeds]
    by_scene["continual_dynamic"] = {
        "num_tracks_per_seed": int(cont_per_seed[0]["num_tracks"]),
        "total_voyages_per_seed": int(cont_per_seed[0]["total_voyages"]),
        "metrics": {
            k: _mean_sd([float(m[k]) for m in cont_per_seed])
            for k in ALL_METRIC_KEYS
            if all(m[k] is not None for m in cont_per_seed)
        },
    }
    return {
        "seeds": [int(s) for s in seeds],
        "sd_ddof": 1,
        "smoke": bool(smoke),
        "by_scene": by_scene,
    }


def _episode_key_iid(r: dict[str, Any]) -> tuple[str, str, int]:
    return (str(r.get("category", "")), str(r["case_id"]), int(r["seed"]))


def _episode_key_cont(r: dict[str, Any]) -> tuple[str, str, int]:
    return (str(r["track_id"]), str(r["case_id"]), int(r["seed"]))


def _is_cf_success(r: dict[str, Any]) -> bool:
    return bool(r.get("success")) and not bool(r.get("collision"))


def _failure_category(r: dict[str, Any]) -> str:
    if _is_cf_success(r):
        return "cf_success"
    reason = str(r.get("termination_reason", ""))
    par = bool(r.get("paralyzed")) or reason == "paralyzed"
    coll = bool(r.get("collision"))
    if par:
        return "paralyzed"
    if bool(r.get("success")) and coll:
        return "success_with_collision"
    if reason == "time_limit":
        return "time_limit_with_collision" if coll else "time_limit_no_collision"
    return "other_collision" if coll else "other_failure"


def _decision_diagnostics(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    tot_dec = 0
    tot_infeas = 0
    tot_fb = 0
    fail_counts: dict[str, int] = {}
    for r in recs:
        fc = _failure_category(r)
        fail_counts[fc] = fail_counts.get(fc, 0) + 1
        dsm = (r.get("decision") or {}).get("summary") or {}
        tot_dec += int(dsm.get("decision_count", 0))
        tot_infeas += int(dsm.get("infeasible_candidates", 0))
        tot_fb += int(dsm.get("fallback_count", 0))
    return {
        "episodes": int(n),
        "decision_count_total": int(tot_dec),
        "decisions_per_episode": tot_dec / max(1, n),
        "infeasible_candidates_per_decision": tot_infeas / max(1, tot_dec),
        "infeasible_candidates_per_episode": tot_infeas / max(1, n),
        "fallback_per_decision": tot_fb / max(1, tot_dec),
        "fallback_per_episode": tot_fb / max(1, n),
        "outcome_breakdown": fail_counts,
    }


def _pair_subset_seed(
    recs_a: list[dict[str, Any]],
    recs_b: list[dict[str, Any]],
    *,
    is_continual: bool,
    label: str,
) -> dict[str, Any]:
    key_fn = _episode_key_cont if is_continual else _episode_key_iid
    keys_a = [key_fn(r) for r in recs_a]
    keys_b = [key_fn(r) for r in recs_b]
    if len(keys_a) != len(set(keys_a)):
        raise RuntimeError(f"{label} A 侧存在重复配对键")
    if len(keys_b) != len(set(keys_b)):
        raise RuntimeError(f"{label} B 侧存在重复配对键")
    if keys_a != keys_b:
        raise RuntimeError(
            f"{label} 配对键序列不一致：len=({len(keys_a)}, {len(keys_b)}), "
            f"diff_a={len(set(keys_a) - set(keys_b))}, diff_b={len(set(keys_b) - set(keys_a))}"
        )

    if is_continual:
        m_a = _calc_continual_track_level(recs_a)
        m_b = _calc_continual_track_level(recs_b)
    else:
        m_a = _calc_subset_metrics(recs_a)
        m_b = _calc_subset_metrics(recs_b)

    fail_to_cf: list[str] = []
    cf_to_fail: list[str] = []
    common_pl_diffs: list[float] = []
    common_ec_diffs: list[float] = []
    first_hop_compared = 0
    first_hop_changed = 0

    for ra, rb in zip(recs_a, recs_b):
        cfa = _is_cf_success(ra)
        cfb = _is_cf_success(rb)
        if cfa and not cfb:
            fail_to_cf.append(str(ra["case_id"]))
        elif cfb and not cfa:
            cf_to_fail.append(str(ra["case_id"]))
        if bool(ra.get("success")) and bool(rb.get("success")):
            common_pl_diffs.append(float(ra["path_length"]) - float(rb["path_length"]))
            common_ec_diffs.append(float(ra["energy_proxy"]) - float(rb["energy_proxy"]))
        ta = (ra.get("decision") or {}).get("trace") or []
        tb = (rb.get("decision") or {}).get("trace") or []
        if ta and tb and ("chosen" in ta[0]) and ("chosen" in tb[0]):
            first_hop_compared += 1
            if int(ta[0]["chosen"]) != int(tb[0]["chosen"]):
                first_hop_changed += 1

    # 连续部署的共同成功 PL/EC 差值按轨内均值再等权平均（与全航次指标口径一致），同时报总共同成功航次数
    if is_continual:
        track_pl_means: list[float] = []
        track_ec_means: list[float] = []
        by_track_pairs: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        for ra, rb in zip(recs_a, recs_b):
            by_track_pairs.setdefault(str(ra["track_id"]), []).append((ra, rb))
        for tid in sorted(by_track_pairs):
            tpl = [float(a["path_length"]) - float(b["path_length"]) for a, b in by_track_pairs[tid] if a.get("success") and b.get("success")]
            tec = [float(a["energy_proxy"]) - float(b["energy_proxy"]) for a, b in by_track_pairs[tid] if a.get("success") and b.get("success")]
            if tpl:
                track_pl_means.append(sum(tpl) / len(tpl))
                track_ec_means.append(sum(tec) / len(tec))
        common_pl_delta = (sum(track_pl_means) / len(track_pl_means)) if track_pl_means else None
        common_ec_delta = (sum(track_ec_means) / len(track_ec_means)) if track_ec_means else None
    else:
        common_pl_delta = (sum(common_pl_diffs) / len(common_pl_diffs)) if common_pl_diffs else None
        common_ec_delta = (sum(common_ec_diffs) / len(common_ec_diffs)) if common_ec_diffs else None

    deltas: dict[str, float | None] = {}
    for k in ("cf_sr", "cr", "dmg", "sr", "par", "pl", "ec", "pt", "sm", "it_dec"):
        va, vb = m_a.get(k), m_b.get(k)
        deltas[k] = (float(va) - float(vb)) if (va is not None and vb is not None) else None

    return {
        "n_paired": len(recs_a),
        "deltas": deltas,
        "common_success_n": len(common_pl_diffs),
        "common_success_pl_delta": common_pl_delta,
        "common_success_ec_delta": common_ec_delta,
        "fail_to_cf_success_count": len(fail_to_cf),
        "cf_success_to_fail_count": len(cf_to_fail),
        "fail_to_cf_success_cases": fail_to_cf,
        "cf_success_to_fail_cases": cf_to_fail,
        "first_hop_compared": int(first_hop_compared),
        "first_hop_changed": int(first_hop_changed),
        "first_hop_change_rate": (first_hop_changed / first_hop_compared) if first_hop_compared > 0 else None,
        "diagnostics_first": _decision_diagnostics(recs_a),
        "diagnostics_second": _decision_diagnostics(recs_b),
    }


def compute_paired_comparison(
    evals_first: dict[int, dict[str, list[dict[str, Any]]]],
    evals_second: dict[int, dict[str, list[dict[str, Any]]]],
    seeds: list[int],
    *,
    label_first: str,
    label_second: str,
) -> dict[str, Any]:
    """严格配对比较两臂（方向：first − second），覆盖六类 IID、IID 汇总与连续部署。"""
    pair_label = f"{label_first}_minus_{label_second}"
    categories = sorted(
        {str(r.get("category")) for s in seeds for r in evals_first[s]["iid_confirm_320"]},
        key=lambda c: IID_CATEGORIES_ORDER.index(c) if c in IID_CATEGORIES_ORDER else 999,
    )

    def _agg_scene(per_seed_pairs: dict[int, dict[str, Any]]) -> dict[str, Any]:
        delta_agg: dict[str, Any] = {}
        for k in ("cf_sr", "cr", "dmg", "sr", "par", "pl", "ec", "pt", "sm", "it_dec"):
            vals = [per_seed_pairs[s]["deltas"][k] for s in seeds]
            if all(v is not None for v in vals):
                delta_agg[k] = _mean_sd([float(v) for v in vals])
            else:
                delta_agg[k] = None

        cpl_vals = [per_seed_pairs[s]["common_success_pl_delta"] for s in seeds]
        cec_vals = [per_seed_pairs[s]["common_success_ec_delta"] for s in seeds]
        fh_vals = [per_seed_pairs[s]["first_hop_change_rate"] for s in seeds]
        return {
            "n_paired_per_seed": [int(per_seed_pairs[s]["n_paired"]) for s in seeds],
            "deltas": delta_agg,
            "common_success_n_per_seed": [int(per_seed_pairs[s]["common_success_n"]) for s in seeds],
            "common_success_pl_delta": _mean_sd([float(v) for v in cpl_vals]) if all(v is not None for v in cpl_vals) else None,
            "common_success_ec_delta": _mean_sd([float(v) for v in cec_vals]) if all(v is not None for v in cec_vals) else None,
            "fail_to_cf_success_per_seed": [int(per_seed_pairs[s]["fail_to_cf_success_count"]) for s in seeds],
            "cf_success_to_fail_per_seed": [int(per_seed_pairs[s]["cf_success_to_fail_count"]) for s in seeds],
            "fail_to_cf_success_total": int(sum(per_seed_pairs[s]["fail_to_cf_success_count"] for s in seeds)),
            "cf_success_to_fail_total": int(sum(per_seed_pairs[s]["cf_success_to_fail_count"] for s in seeds)),
            "first_hop_change_rate": _mean_sd([float(v) for v in fh_vals]) if all(v is not None for v in fh_vals) else None,
            "per_seed": {f"seed_{s}": per_seed_pairs[s] for s in seeds},
        }

    by_scene: dict[str, Any] = {}
    for cat in categories:
        ps = {
            s: _pair_subset_seed(
                [r for r in evals_first[s]["iid_confirm_320"] if str(r.get("category")) == cat],
                [r for r in evals_second[s]["iid_confirm_320"] if str(r.get("category")) == cat],
                is_continual=False,
                label=f"{pair_label}[{cat},s={s}]",
            )
            for s in seeds
        }
        by_scene[cat] = _agg_scene(ps)

    iid_ps = {
        s: _pair_subset_seed(
            evals_first[s]["iid_confirm_320"],
            evals_second[s]["iid_confirm_320"],
            is_continual=False,
            label=f"{pair_label}[iid,s={s}]",
        )
        for s in seeds
    }
    by_scene["iid_confirm_320"] = _agg_scene(iid_ps)

    cont_ps = {
        s: _pair_subset_seed(
            evals_first[s]["continual_dynamic"],
            evals_second[s]["continual_dynamic"],
            is_continual=True,
            label=f"{pair_label}[continual,s={s}]",
        )
        for s in seeds
    }
    by_scene["continual_dynamic"] = _agg_scene(cont_ps)

    return {
        "pair": f"{label_first} - {label_second}",
        "first": label_first,
        "second": label_second,
        "seeds": [int(s) for s in seeds],
        "sd_ddof": 1,
        "by_scene": by_scene,
    }


def verify_additive_decomposition(
    a_minus_f: dict[str, Any],
    a_minus_e: dict[str, Any],
    e_minus_f: dict[str, Any],
    *,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """校验同样本同权重下的 CF-SR 加法恒等式：(A - F) == (A - E) + (E - F)。"""
    checks: dict[str, Any] = {}
    for scene in ("iid_confirm_320", "continual_dynamic"):
        af = a_minus_f["by_scene"][scene]["deltas"]["cf_sr"]
        ae = a_minus_e["by_scene"][scene]["deltas"]["cf_sr"]
        ef = e_minus_f["by_scene"][scene]["deltas"]["cf_sr"]
        max_err = abs(float(af["mean"]) - (float(ae["mean"]) + float(ef["mean"])))
        per_seed_errs = [
            abs(float(x) - (float(y) + float(z)))
            for x, y, z in zip(af["per_seed"], ae["per_seed"], ef["per_seed"])
        ]
        max_err = max(max_err, max(per_seed_errs) if per_seed_errs else 0.0)
        if not math.isfinite(max_err) or max_err > tol:
            raise RuntimeError(
                f"CF-SR 加法恒等校验失败 [{scene}]: max_abs_err={max_err:.3e} > tol={tol:.1e}"
            )
        checks[scene] = {
            "max_abs_err": float(max_err),
            "a_minus_f_mean": float(af["mean"]),
            "a_minus_e_mean": float(ae["mean"]),
            "e_minus_f_mean": float(ef["mean"]),
            "passed": True,
        }
    return checks
