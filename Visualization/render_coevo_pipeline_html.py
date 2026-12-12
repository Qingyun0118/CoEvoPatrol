"""生成 CoEvoPatrol 整体 Pipeline 与双层决策–控制白盒机理交互式离线 HTML5 演示页。

核心特性：
  1. 零修改核心环境/控制器/规划器代码：通过只读子类插桩在严格一致的 Phase 3B 确认配置
     （coevo_ecs_cfm_on_s0：coevo_ecs + 冻结 CFM_step0 + RH-MPR H=4/hold=1）下重跑 3 个
     未见 confirm_v3_600k 典型场景，完整采集高层 CFM_step0 候选边打分矩阵/梦境轨迹/规划游程，
     以及底层 20m 局部带噪感知、coevo_ecs 标称推力与 RH-MPR 13 候选动作 2.0s 3-DOF 预测扇；
  2. 上半区提供「在线双层闭环推理」与「离线三阶段协同训练」双标签交互架构图，支持点击任意模块
     展开精确数学公式与张量维度，并在播放仿真时实时高亮当前激活的决策/控制/RH-MPR 模块；
  3. 下半区提供浅色学术科研风白盒仿真工作室：WAM-V 16 双体艇几何（复用 Visualization/wamv_geometry.py）、
     绿色五角星途径点与 r=3.0m 虚线到达圈、全动态流场与漂移涡旋/障碍、CFM 候选边与风险罚项标注、
     20m 局部感知圈与观测障碍、RH-MPR 13 动作扇轨迹叠加、事件标注时间轴一键跳转与同步多轨波形；
  4. 底部附程序化读取自经审计 Phase 3B 确认报告（phase3b_confirmation_report.json）的精简核心实证速览条。
  5. 100% 单文件离线自包含 HTML5 + Canvas + SVG，零外部 CDN 依赖。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import sys
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import torch

from Decision.coevo.features import decode_local_trajectory_to_world
from Decision.coevo.nearfield_gpu import _extract_td3_actor_numpy
from Decision.coevo.safety_shield import (
    CausalPredictiveSafetyShield,
    _build_escape_candidates,
    _decode_obs_world_state,
)
from Decision.coevo.selector import CoEvoDreamSelector, clear_model_cache
from Decision.coevo.tour_solver import solve_open_tsp_all_first_hops
from experiments.coevo_benchmark.eval_coevo import ShieldedControlAgent, make_coevo_decision_config
from runtime import build_env, load_checkpoint, project_path, resolve_device
from Visualization.wamv_geometry import wamv_json_spec


DEFAULT_PHASE3B_ROOT = Path("Results/coevo_experiments/fair_v2/coevo_v3_phase3b_confirmation")
PUBLISHED_ARM = "coevo_ecs_cfm_on_s0"
DEFAULT_OUTPUT_HTML = Path("Results/coevo_experiments/fair_v2/coevo_v3_pipeline_demo.html")

ESCAPE_ACTION_LABELS: tuple[str, ...] = (
    "标称动作 a_nom",
    "满差速 [-1,+1]",
    "满差速 [+1,-1]",
    "大差速 [-0.3,+1]",
    "大差速 [+1,-0.3]",
    "前进差速 [+0.2,+1]",
    "前进差速 [+1,+0.2]",
    "微调 a_nom + [-0.5,+0.5]",
    "微调 a_nom + [+0.5,-0.5]",
    "最大负向推力增量 [-1,-1]",
    "中度减速 [-0.6,-0.6]",
    "差速减推 [-1,+0.2]",
    "差速减推 [+0.2,-1]",
)

DEFAULT_SHOWCASE_CASES: list[dict[str, Any]] = [
    {
        "case_id": "v3iid_298_random8_seed_610298",
        "short_tab": "场景 1 · 常规多目标 (N=8)",
        "badge": "random_dynamic_8",
        "title": "常规 8 点巡航 · 到点重规划与动作精修",
        "story": (
            "查看高层在时变海流和漂移障碍中的首跳候选、风险罚项和到点重规划。"
            "跳到 RH-MPR 介入时刻，比较标称与执行动作。"
        ),
    },
    {
        "case_id": "v3iid_209_scale15_seed_610209",
        "short_tab": "场景 2 · 零样本扩维 (N=15)",
        "badge": "scale_dynamic_15",
        "title": "15 点巡航 · 规模外推与非对称路由",
        "story": (
            "跟踪未访问点集合缩小的过程，比较同一时刻的候选边与计划访问顺序。"
            "底层仍使用与任务规模无关的 45 维局部观测。"
        ),
    },
    {
        "case_id": "v3iid_196_ood_storm_dense_seed_610196",
        "short_tab": "场景 3 · 暴风高密 OOD",
        "badge": "ood / storm_dense",
        "title": "暴风高密 OOD · 漂移障碍与近场动作比较",
        "story": (
            "查看暴风高密场景里的流场、漂移障碍和带噪感知。"
            "并列参照本机重放与冻结确认记录。"
        ),
    },
]


def _round2(v: float) -> float:
    return round(float(v), 2)


def _round3(v: float) -> float:
    return round(float(v), 3)


def _vortex_frame(env: Any, t: float) -> list[list[float]]:
    domain = env._current_domain_state(t)
    vortices = domain["vortices"] if domain is not None else [
        (v.x, v.y, v.core_radius, v.edge_speed, v.clockwise) for v in env.vortices
    ]
    return [
        [round(float(x), 1), round(float(y), 1), round((-1 if clockwise else 1) * edge_speed * radius, 2), _round2(radius)]
        for x, y, radius, edge_speed, clockwise in vortices
    ]


class _InstrumentedCFMSelector(CoEvoDreamSelector):
    """只读插桩版 CFM_step0 决策器：零改动 RNG 与生产决策输出，完整捕获每次选点的候选打分与梦境轨迹。"""

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.decision_snapshots: list[dict[str, Any]] = []
        self._last_matrix_cache: dict[str, Any] | None = None

    def _reset_episode_state(self, *, keep_online: bool) -> None:
        super()._reset_episode_state(keep_online=keep_online)
        self.decision_snapshots = []
        self._last_matrix_cache = None

    def _build_matrices(
        self,
        context: dict[str, Any],
        remaining: np.ndarray,
        sysid: dict[str, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], list[tuple[np.ndarray, np.ndarray, bool]]]:
        mat_risk, mat_opt, mat_pcoll, imm_pred, imm_pairs = super()._build_matrices(context, remaining, sysid)
        self._last_matrix_cache = {
            "mat_risk": mat_risk.copy(),
            "imm_pred": {k: np.asarray(v).copy() for k, v in imm_pred.items()},
            "imm_pairs": imm_pairs,
            "remaining": np.asarray(remaining, dtype=np.int64).copy(),
        }
        return mat_risk, mat_opt, mat_pcoll, imm_pred, imm_pairs

    def __call__(self, context: dict[str, Any]) -> int:
        self._last_matrix_cache = None
        visited = np.asarray(context["visited"], dtype=np.int8)
        remaining = np.flatnonzero(visited == 0)
        if len(remaining) == 0:
            return super().__call__(context)

        pos = np.asarray(context["position"], dtype=np.float64).reshape(2)
        wps = np.asarray(context["waypoints"], dtype=np.float64)
        cur_dmg = float(context.get("damage", 0.0))
        et_now = float(context.get("elapsed_time", 0.0))
        step_now = int(context.get("step_count", 0))

        chosen = super().__call__(context)
        trace_last = self.trace[-1] if self.trace else {}
        tour_wp = [int(x) for x in trace_last.get("planned_tour", [chosen])]
        planning_ms = float(trace_last.get("planning_seconds", 0.0)) * 1000.0

        norm_stats = self.model_meta.get("norm_stats", {})
        pt_mean = float(norm_stats.get("cost_mean", [0, 30, 0, 0, 0])[1])
        pt_std = float(norm_stats.get("cost_std", [1, 20, 1, 1, 1])[1])

        candidates: list[dict[str, Any]] = []
        if self._last_matrix_cache is not None:
            mat_risk = self._last_matrix_cache["mat_risk"]
            imm_pred = self._last_matrix_cache["imm_pred"]
            rem_arr = self._last_matrix_cache["remaining"]
            n_rem = len(rem_arr)
            all_cont_costs: dict[int, float] = {}
            if n_rem <= 10:
                _, _, _, all_cc = solve_open_tsp_all_first_hops(mat_risk, exact_limit=10)
                if all_cc is not None:
                    for j in range(1, n_rem + 1):
                        all_cont_costs[j] = float(all_cc[j])

            coll_thr = float(self.config["coll_threshold"])
            dmg_lim = 1.0 - float(self.config["damage_margin"])
            for k_idx in range(n_rem):
                wp_idx = int(rem_arr[k_idx])
                wp_xy = wps[wp_idx]
                dist_m = float(np.hypot(wp_xy[0] - pos[0], wp_xy[1] - pos[1]))
                p_mean = float(np.clip(imm_pred["p_coll_mean"][k_idx], 1e-4, 0.999))
                p_ucb = float(np.clip(imm_pred["p_coll_ucb"][k_idx], 1e-4, 0.999))
                d_ucb = float(np.clip(imm_pred["dmg_ucb"][k_idx], 0.0, 1.5))
                est_pt = max(2.0, float(imm_pred["cost_mean"][k_idx, 1]) * pt_std + pt_mean)
                feas = bool((p_ucb <= coll_thr) and (cur_dmg + d_ucb < dmg_lim))
                edge_cost = float(mat_risk[0, k_idx + 1])
                tour_cost = (
                    edge_cost + all_cont_costs[k_idx + 1]
                    if (k_idx + 1) in all_cont_costs
                    else None
                )
                dream_pts: list[list[float]] = []
                if "traj_samples" in imm_pred and imm_pred["traj_samples"].size > 0:
                    mean_loc = np.mean(imm_pred["traj_samples"][k_idx], axis=0)
                    w_traj = decode_local_trajectory_to_world(mean_loc, pos, wp_xy)
                    # 取 9 个等距控制点（含起终点）以保持曲线光滑且 JSON 轻巧
                    sel_idx = np.linspace(0, len(w_traj) - 1, 9).round().astype(int)
                    dream_pts = [[round(float(w_traj[ii, 0]), 1), round(float(w_traj[ii, 1]), 1)] for ii in sel_idx]

                candidates.append(
                    {
                        "wp": wp_idx,
                        "x": round(float(wp_xy[0]), 1),
                        "y": round(float(wp_xy[1]), 1),
                        "dist": round(dist_m, 1),
                        "p_mean": _round3(p_mean),
                        "p_ucb": _round3(p_ucb),
                        "dmg_ucb": _round3(d_ucb),
                        "pred_pt": round(est_pt, 1),
                        "edge_cost": _round2(edge_cost),
                        "tour_cost": _round2(tour_cost) if tour_cost is not None else None,
                        "feasible": feas,
                        "chosen": bool(wp_idx == chosen),
                        "dream_traj": dream_pts,
                    }
                )
            # 排序：选中项置顶或按 tour_cost / edge_cost 升序展示更直观
            candidates.sort(key=lambda c: (0 if c["chosen"] else 1, c["tour_cost"] if c["tour_cost"] is not None else c["edge_cost"], c["edge_cost"]))
        else:
            # 仅剩最后 1 个未访途径点
            wp_idx = int(chosen)
            wp_xy = wps[wp_idx]
            dist_m = float(np.hypot(wp_xy[0] - pos[0], wp_xy[1] - pos[1]))
            p_ucb = float(trace_last.get("p_coll_ucb", 0.0))
            d_ucb = float(trace_last.get("dmg_ucb", 0.0))
            p_mean = float((self._active_leg_pred or {}).get("p_coll_mean", p_ucb))
            est_pt = float((self._active_leg_pred or {}).get("pred_pt_raw", dist_m / 2.2))
            dream_pts = []
            dg = self._active_dream_guidance or {}
            if dg.get("dream_traj_world") is not None:
                w_traj = np.asarray(dg["dream_traj_world"], dtype=np.float64)
                sel_idx = np.linspace(0, len(w_traj) - 1, 9).round().astype(int)
                dream_pts = [[round(float(w_traj[ii, 0]), 1), round(float(w_traj[ii, 1]), 1)] for ii in sel_idx]
            candidates.append(
                {
                    "wp": wp_idx,
                    "x": round(float(wp_xy[0]), 1),
                    "y": round(float(wp_xy[1]), 1),
                    "dist": round(dist_m, 1),
                    "p_mean": _round3(p_mean),
                    "p_ucb": _round3(p_ucb),
                    "dmg_ucb": _round3(d_ucb),
                    "pred_pt": round(est_pt, 1),
                    "edge_cost": None,
                    "tour_cost": None,
                    "feasible": None,
                    "chosen": True,
                    "dream_traj": dream_pts,
                }
            )

        self.decision_snapshots.append(
            {
                "dec_idx": len(self.decision_snapshots),
                "step": step_now,
                "t": _round2(et_now),
                "ego": [round(float(pos[0]), 1), round(float(pos[1]), 1)],
                "chosen": int(chosen),
                "planned_tour": tour_wp,
                "planning_ms": _round2(planning_ms),
                "n_remaining": int(len(remaining)),
                "n_infeasible": int(sum(1 for c in candidates if c["feasible"] is False)),
                "candidates": candidates,
            }
        )
        return chosen


@lru_cache(maxsize=1)
def _rollout_position_line() -> int:
    """定位生产推演器子步结束的取样点，模型改动后定位失败会明确报错。"""
    lines, start = inspect.getsourcelines(CausalPredictiveSafetyShield._rollout_candidates)
    return next(
        start + i for i, line in enumerate(lines)
        if line.strip() == "dist_g_sq = (tx - x) ** 2 + (ty - y) ** 2"
    )


def _trace_rhmpr_rollout_fan(
    shield: CausalPredictiveSafetyShield,
    st: dict[str, Any],
    cand_actions: np.ndarray,
    actor: torch.nn.Module,
    *,
    damage: float,
    hold_steps_per_cand: np.ndarray,
) -> dict[str, np.ndarray]:
    """真实动作提交后，用同一生产推演器记录绘图坐标，单独于动作接受计时。"""
    method_code = CausalPredictiveSafetyShield._rollout_candidates.__code__
    capture_line = _rollout_position_line()
    samples = [np.tile([st["px"], st["py"]], (len(cand_actions), 1))]

    def trace_rollout(frame, event, arg):
        capture = (
            event == "line" and frame.f_lineno == capture_line
            and frame.f_locals["sub"] % 5 == 4
        ) or event == "return"
        if capture and "x" in frame.f_locals and "y" in frame.f_locals:
            samples.append(np.column_stack((frame.f_locals["x"], frame.f_locals["y"])))
        return trace_rollout

    def trace_calls(frame, event, arg):
        return trace_rollout if event == "call" and frame.f_code is method_code else None

    previous_trace = sys.gettrace()
    sys.settrace(trace_calls)
    try:
        result = shield._rollout_candidates(
            st, cand_actions, actor, _extract_td3_actor_numpy(actor),
            sysid_state=None, damage=damage, enable_compensation=False,
            asym_deadzone=0.08, hold_steps_per_cand=hold_steps_per_cand,
        )
    finally:
        sys.settrace(previous_trace)
    if len(samples) > 2 and np.array_equal(samples[-1], samples[-2]):
        samples.pop()
    return {**result, "trajs": np.stack(samples, axis=1)}


def _rollout_tier(fan: dict[str, np.ndarray], index: int, d_safe: float) -> int:
    coll = bool(fan["collided"][index])
    clr = float(fan["min_clear"][index])
    if not coll and not fan["wall_hit"][index] and clr >= d_safe:
        return 0
    return 1 if not coll and clr > 0.0 else 2


def _compute_trigger_diagnostics(shield: CausalPredictiveSafetyShield, st: dict[str, Any]) -> dict[str, Any]:
    obs_rad = st["obs_rad"]
    if len(obs_rad) == 0:
        return {"min_clr_eval": None, "min_proj_clr": None, "reason": "无可见障碍"}
    rx_b = st["rx_b"]
    ry_b = st["ry_b"]
    dist = np.hypot(rx_b, ry_b)
    r_eval = obs_rad.astype(np.float64) * shield.radius_inflate
    clr_now = dist - r_eval - shield.boat_radius
    inv_d = 1.0 / np.maximum(dist, 1e-6)
    v_rel_x = float(st["ug"]) - st["vxb"]
    v_rel_y = float(st["vg"]) - st["vyb"]
    v_close = np.maximum(0.0, v_rel_x * (rx_b * inv_d) + v_rel_y * (ry_b * inv_d))
    proj_clr = clr_now - v_close * shield.trigger_proj_s
    mc = float(np.min(clr_now))
    mp = float(np.min(proj_clr))
    reasons = []
    if mc < shield.trigger_clear_m:
        reasons.append(f"瞬时净空 {mc:.2f}m < {shield.trigger_clear_m:.1f}m")
    if mp < shield.d_safe + 1.0:
        reasons.append(f"2s线性预测净空 {mp:.2f}m < {shield.d_safe + 1.0:.1f}m")
    return {
        "min_clr_eval": _round2(mc),
        "min_proj_clr": _round2(mp),
        "reason": " 或 ".join(reasons) if reasons else "open_water",
    }


def _render_rollout_event(
    shield: CausalPredictiveSafetyShield,
    actor: torch.nn.Module,
    st: dict[str, Any],
    nominal: np.ndarray,
    executed: np.ndarray,
    damage: float,
    *,
    intervened: bool,
    timed_out: bool,
    deadline_missed: bool,
) -> dict[str, Any]:
    """按实际动作和超时记录重现用于展示的预测轨迹。"""
    if intervened:
        stage = 2
    else:
        actions = nominal[None, :]
        fan = _trace_rhmpr_rollout_fan(
            shield, st, actions, actor, damage=damage,
            hold_steps_per_cand=np.ones(1, dtype=np.int32),
        )
        if timed_out:
            stage = 3
        elif _rollout_tier(fan, 0, shield.d_safe) == 0:
            stage = 1
        elif not deadline_missed:
            stage = 4  # 比较全部候选后保持标称动作
        else:
            stage = 3
    if stage in (2, 4):
        actions = _build_escape_candidates(nominal)
        hold = np.full(len(actions), shield.escape_hold_steps, dtype=np.int32)
        hold[0] = 1
        fan = _trace_rhmpr_rollout_fan(shield, st, actions, actor, damage=damage, hold_steps_per_cand=hold)

    match_error = np.max(np.abs(actions - executed), axis=1)
    selected = int(np.argmin(match_error))
    if match_error[selected] > 1e-5:
        raise RuntimeError("执行动作未匹配到绘图候选")
    return {
        **_compute_trigger_diagnostics(shield, st),
        "stage": stage,
        "deadline_missed": deadline_missed,
        "selected_id": selected,
        "cands": [
            {
                "id": ci,
                "label": ESCAPE_ACTION_LABELS[ci],
                "act": [_round2(act[0]), _round2(act[1])],
                "tier": _rollout_tier(fan, ci, shield.d_safe),
                "min_clr": _round2(fan["min_clear"][ci]),
                "coll": bool(fan["collided"][ci]),
                "wall": bool(fan["wall_hit"][ci]),
                "par": bool(fan["paralyzed"][ci]),
                "dmg_d": _round3(fan["dmg_delta"][ci]),
                "dev": _round2(np.linalg.norm(act - nominal)),
                "pts": fan["trajs"][ci].round(2).tolist(),
            }
            for ci, act in enumerate(actions)
        ],
    }


def _replay_whitebox_episode(
    case_spec: dict[str, Any],
    *,
    suite_obj: dict[str, Any],
    manifest: dict[str, Any],
    base_agent: Any,
    encoder: Any,
    device: str,
    flow_grid_n: int = 11,
    flow_stride: int = 4,
) -> dict[str, Any]:
    """在严格对齐的 Phase 3B 配置下回放单个未见场景，采集逐控制步白盒决策与控制数据。"""
    cid = str(case_spec["case_id"])
    case = None
    for c in suite_obj["cases"]:
        if c["case_id"] == cid:
            case = c
            break
    if case is None:
        raise KeyError(f"在套件中未找到场景：{cid}")

    acfg = manifest["arms"]["coevo_ecs_cfm_on_s0"]
    cfm_path = manifest["checkpoints"]["cfm_step0"]["path"]
    dec_cfg = make_coevo_decision_config(
        "coevo_cfm",
        cfm_path,
        device=device,
        replan_mode="closed_loop",
        enable_midleg_replan=False,
        enable_online_calibration=False,
        enable_nearfield_stress=False,
        seed=0,
    )
    clear_model_cache()
    selector = _InstrumentedCFMSelector(dec_cfg)

    shield_agent = ShieldedControlAgent(
        base_agent,
        base_agent,
        encoder,
        mode=str(acfg.get("shield_mode", "rollout")),
        horizon_steps=int(acfg.get("shield_horizon", 4)),
        escape_hold_steps=int(acfg.get("shield_escape_hold", 1)),
        trigger_clear_m=float(acfg.get("shield_trigger_clear", 7.5)),
        trigger_proj_s=float(acfg.get("shield_trigger_proj_s", 2.0)),
        d_safe=float(acfg.get("shield_d_safe", 1.2)),
        radius_inflate=float(acfg.get("shield_radius_inflate", 1.25)),
        timeout_ms=float(acfg.get("shield_timeout_ms", 8.0)),
    )

    env_cfg = copy.deepcopy(suite_obj["env"])
    if case.get("env_overrides"):
        env_cfg.update(case["env_overrides"])
    env = build_env({"task": suite_obj["task"], "env": env_cfg}, suite_obj["task"], scene=case["scene"])
    env.target_selector = selector

    seed = int(case["seed"])
    shield_agent.prepare_episode(keep_state=False)
    obs, _ = env.reset(seed=seed)
    shield_agent.on_episode_start(obs, keep_state=False)

    map_w = float(env.map_size[0])
    map_h = float(env.map_size[1])
    boat_r = float(env.robot.r)
    visit_r = float(env.visit_radius)
    sensor_r = float(getattr(env, "sensor_range", 20.0))
    scene = case["scene"]
    start_xy = [_round2(scene["start"][0]), _round2(scene["start"][1])]
    goal_xy = [_round2(scene["goal"][0]), _round2(scene["goal"][1])]
    waypoints = [[_round2(p[0]), _round2(p[1])] for p in scene["waypoints"]]

    # 区分静态岛礁 vs 漂移障碍
    init_obs_list = env._active_obstacles(0.0)
    obs_meta = []
    for oi, o0 in enumerate(init_obs_list):
        obs_meta.append(
            {
                "id": oi,
                "r": _round2(o0.radius),
                "x0": _round2(o0.x),
                "y0": _round2(o0.y),
                "drifting": bool(o0.movable),
            }
        )

    gx = np.linspace(10.0, map_w - 10.0, flow_grid_n)
    gy = np.linspace(10.0, map_h - 10.0, flow_grid_n)
    flow_grid = np.array([(xx, yy) for yy in gy for xx in gx]).round(1)
    flow_grid_xy = flow_grid.tolist()

    steps_data: list[dict[str, Any]] = []
    flow_frames: list[list[list[float]]] = []
    rh_events = []

    terminated = False
    truncated = False
    last_info: dict[str, Any] = {}
    step_idx = 0

    try:
        while not (terminated or truncated):
            prev_obs = obs
            t_now = float(env.elapsed_time)
            dmg_now = float(getattr(env, "damage", 0.0))
            state_vec = encoder(prev_obs)

            # 1) 先读取 coevo_ecs 标称动作（纯确定性前向，无副作用）
            a_nom = np.clip(np.asarray(base_agent.act(state_vec, deterministic=True), dtype=np.float32).reshape(2), -1.0, 1.0)

            # 2) 执行生产 RH-MPR 过滤（与 Phase 3B 完全一致）
            trig_before = int(shield_agent.shield._triggers)
            int_before = int(shield_agent.shield._interventions)
            fb_before = int(shield_agent.shield._timeout_fallbacks)
            miss_before = int(shield_agent.shield._deadline_misses)
            a_exec = np.asarray(shield_agent.act(state_vec, deterministic=True, obs=prev_obs), dtype=np.float32).reshape(2)
            triggered = int(shield_agent.shield._triggers) > trig_before
            intervened = int(shield_agent.shield._interventions) > int_before
            timed_out = int(shield_agent.shield._timeout_fallbacks) > fb_before
            deadline_missed = int(shield_agent.shield._deadline_misses) > miss_before

            # 3) 提取当前控制步的物理世界状态与 20m 带噪局部感知快照
            st_dec = _decode_obs_world_state(prev_obs)
            sensed_obs = [
                [round(float(st_dec["obs_x"][k]), 1), round(float(st_dec["obs_y"][k]), 1), round(float(st_dec["obs_rad"][k]), 2)]
                for k in range(len(st_dec["obs_rad"]))
            ]

            active_obs = env._active_obstacles(t_now)
            obs_pos = [[round(float(o.x), 1), round(float(o.y), 1)] for o in active_obs]
            obs_vel = [[round(float(getattr(o, "vx", 0.0)), 2), round(float(getattr(o, "vy", 0.0)), 2)] for o in active_obs]

            # 实时真实最小表面净空（用于波形与 HUD）
            px_w, py_w = float(env.robot.x), float(env.robot.y)
            th_w = float(env.robot.theta)
            vx_w, vy_w = float(env.robot.velocity[0]), float(env.robot.velocity[1])
            spd_w = math.hypot(vx_w, vy_w)
            tl_w, tr_w = float(env.robot.left_thrust), float(env.robot.right_thrust)
            true_min_clr = min(
                (math.hypot(px_w - float(o.x), py_w - float(o.y)) - float(o.radius) - boat_r for o in active_obs),
                default=50.0,
            )

            # 涡旋与背景流场采样
            vortices_now = _vortex_frame(env, t_now)
            if step_idx % flow_stride == 0:
                flow_frames.append(env.get_current_velocity(*flow_grid.T, t=t_now).round(2).tolist())

            if triggered:
                rh_events.append((step_idx, st_dec, a_nom, a_exec, dmg_now, intervened, timed_out, deadline_missed))

            visited_mask = 0
            for wi, v_flag in enumerate(env.visited):
                if int(v_flag):
                    visited_mask |= 1 << wi

            steps_data.append(
                {
                    "s": step_idx,
                    "t": _round2(t_now),
                    "x": _round2(px_w),
                    "y": _round2(py_w),
                    "th": _round3(th_w),
                    "v": _round2(spd_w),
                    "tl": round(tl_w, 1),
                    "tr": round(tr_w, 1),
                    "dmg": _round3(dmg_now),
                    "clr": _round2(true_min_clr),
                    "tgt": int(env._target_index),
                    "vmask": int(visited_mask),
                    "anom": [_round2(a_nom[0]), _round2(a_nom[1])],
                    "aexec": [_round2(a_exec[0]), _round2(a_exec[1])],
                    "st": 0,
                    "sobs": sensed_obs,
                    "opos": obs_pos,
                    "ovel": obs_vel,
                    "vtx": vortices_now,
                }
            )

            # 5) 推进一步真实物理环境
            prior_decisions = len(selector.decision_snapshots)
            obs, _, terminated, truncated, last_info = env.step(a_exec)
            shield_agent.on_step_end(prev_obs, a_exec, obs, last_info)
            step_idx += 1
            # 子步中的选点，从下一帧开始显示，保留选点的实际仿真时刻。
            for decision in selector.decision_snapshots[prior_decisions:]:
                decision["step"] = step_idx

        # 追加终点终态帧便于播放至完全返航
        t_end = float(env.elapsed_time)
        active_obs_end = env._active_obstacles(t_end)
        visited_mask_end = 0
        for wi, v_flag in enumerate(env.visited):
            if int(v_flag):
                visited_mask_end |= 1 << wi
        px_e, py_e = float(env.robot.x), float(env.robot.y)
        clr_end = min(
            (math.hypot(px_e - float(o.x), py_e - float(o.y)) - float(o.radius) - boat_r for o in active_obs_end),
            default=50.0,
        )
        vtx_end = _vortex_frame(env, t_end)
        if step_idx % flow_stride == 0:
            flow_frames.append(env.get_current_velocity(*flow_grid.T, t=t_end).round(2).tolist())
        steps_data.append(
            {
                "s": step_idx,
                "t": _round2(t_end),
                "x": _round2(px_e),
                "y": _round2(py_e),
                "th": _round3(float(env.robot.theta)),
                "v": _round2(math.hypot(float(env.robot.velocity[0]), float(env.robot.velocity[1]))),
                "tl": round(float(env.robot.left_thrust), 1),
                "tr": round(float(env.robot.right_thrust), 1),
                "dmg": _round3(float(getattr(env, "damage", 0.0))),
                "clr": _round2(clr_end),
                "tgt": int(env._target_index),
                "vmask": int(visited_mask_end),
                "anom": [0.0, 0.0],
                "aexec": [0.0, 0.0],
                "st": 0,
                "sobs": [],
                "opos": [[round(float(o.x), 1), round(float(o.y), 1)] for o in active_obs_end],
                "ovel": [[round(float(getattr(o, "vx", 0.0)), 2), round(float(getattr(o, "vy", 0.0)), 2)] for o in active_obs_end],
                "vtx": vtx_end,
            }
        )
    finally:
        env.close()

    # 实际航次结束后再执行用于绘图的预测，避免插桩前推干扰后续控制计时。
    rh_fans = {}
    for step, st, nominal, executed, damage, intervened, timed_out, missed in rh_events:
        fan = _render_rollout_event(
            shield_agent.shield, base_agent.actor, st, nominal, executed, damage,
            intervened=intervened, timed_out=timed_out, deadline_missed=missed,
        )
        steps_data[step]["st"] = fan["stage"]
        rh_fans[str(step)] = fan

    sh_sum = shield_agent.summary()
    dec_sum = selector.summary()

    summary = {
        "success": bool(last_info.get("success", False)),
        "collision": bool(last_info.get("collision", False)),
        "collision_steps": int(last_info.get("collision_steps", 0)),
        "paralyzed": bool(last_info.get("paralyzed", False)),
        "damage": _round3(float(last_info.get("damage", 0.0))),
        "path_length": float(last_info["path_length"]),
        "elapsed_time": float(last_info["elapsed_time"]),
        "min_clearance": _round2(float(last_info.get("min_obstacle_clearance", 0.0))),
        "smoothness": _round2(float(last_info.get("path_smoothness", 0.0))),
        "energy_k": round(float(last_info.get("energy_proxy", 0.0)) / 1000.0, 1),
        "visit_order": [int(x) for x in last_info.get("visit_order", [])],
        "decisions": int(dec_sum.get("decision_count", len(selector.decision_snapshots))),
        "dec_p50_ms": _round2(float(dec_sum.get("decision_p50_ms", 0.0))),
        "penalized_edges": sum(d["n_infeasible"] for d in selector.decision_snapshots),
        "rh_triggers": int(sh_sum.get("shield_triggers", 0)),
        "rh_interventions": int(sh_sum.get("shield_interventions", 0)),
        "rh_step_ms": _round2(float(sh_sum.get("shield_step_mean_ms", 0.0))),
        "rh_trig_ms": _round2(float(sh_sum.get("shield_trig_mean_ms", 0.0))),
        "rh_timeout_fallbacks": int(sh_sum.get("shield_timeout_fallbacks", 0)),
    }

    return {
        "case_id": cid,
        "seed": seed,
        "short_tab": case_spec["short_tab"],
        "badge": case_spec["badge"],
        "title": case_spec["title"],
        "story": case_spec["story"],
        "map_w": map_w,
        "map_h": map_h,
        "boat_r": boat_r,
        "visit_r": visit_r,
        "sensor_r": sensor_r,
        "start": start_xy,
        "goal": goal_xy,
        "waypoints": waypoints,
        "obs_meta": obs_meta,
        "flow_grid_xy": flow_grid_xy,
        "flow_stride": flow_stride,
        "flow_frames": flow_frames,
        "steps": steps_data,
        "decisions": selector.decision_snapshots,
        "rh_fans": rh_fans,
        "intervention_steps": [i for i, _, _, _, _, intervened, _, _ in rh_events if intervened],
        "trigger_steps": [i for i, *_ in rh_events],
        "summary": summary,
    }


def _extract_audited_phase3b_strip(rep: dict[str, Any]) -> dict[str, Any]:
    """从经审计的确认报告提取配对效应与部署计时。"""
    arm = rep["arm_summaries"][PUBLISHED_ARM]
    s0 = arm["iid_confirm_320"]
    s0_cont = arm["continual_track_supportive"]
    seeds = rep["cross_seed_robustness_n3"]
    ms_on = seeds["internal_groups"]["coevo_ecs_cfm_on"]
    ablations = seeds["internal_ablations_per_seed_and_seed_level"]
    train_contrast = "ablation_train_cfm_vs_nn_under_cfm"
    rh_contrast = "ablation_rh_mpr_on_vs_off"
    rh_seed_gains = ablations[rh_contrast]["cf_sr_diff_seed_level"]
    pl_seed_diffs = ablations[train_contrast]["both_success_dpl_seed_level"]
    latest_diffs = rep["latest1m_sensitivity_n3"]["coevo_ecs_vs_nn_ecs_seed_level"]["both_success_dpl_m"]
    timing = s0["timing_overall"]

    scale = [s0["per_family"][f"scale_dynamic_{n}"] for n in (10, 12, 15)]
    primary_by_name = {c["name"]: c for c in rep["primary_confirmatory_verdict"]["contrasts"]}
    ablation_by_name = {c["name"]: c for c in rep["secondary_internal_ablations_seed0"]["contrasts"]}

    rh_c = ablation_by_name[rh_contrast]
    coevo_c = ablation_by_name[train_contrast]
    sff_c = primary_by_name["primary_vs_ext_sff"]
    nar_c = primary_by_name["primary_vs_ext_nar4tsp"]
    lkh_c = primary_by_name["primary_vs_ext_lkh3"]

    return {
        "benchmark": rep["benchmark"],
        "manifest_sha8": str(rep["manifest_sha256"])[:8],
        "s0_cf_sr_pct": round(float(s0["cf_sr"]) * 100.0, 2),
        "s0_cf_n": int(s0["cf_success_count"]),
        "s0_n": int(s0["n"]),
        "s0_sr_pct": round(float(s0["sr"]) * 100.0, 2),
        "s0_dmg": round(float(s0["damage_mean"]), 4),
        "s0_pl": round(float(s0["succ_pl_mean"]), 1),
        "s0_cont_cf_sr_pct": round(float(s0_cont["track_mean_cf_sr"]) * 100.0, 2),
        "ms_cf_sr_mean_pct": round(float(ms_on["iid_cf_sr"]["mean"]) * 100.0, 2),
        "ms_cf_sr_sd_pct": round(float(ms_on["iid_cf_sr"]["sd"]) * 100.0, 2),
        "scale_cf": sum(x["cf_sr_count"] for x in scale),
        "scale_n": sum(x["n"] for x in scale),
        "external_positive": sum(c["directional_positive_confirmed"] for c in primary_by_name.values()),
        "external_practical": sum(c["verdict"] == "superior_practical" for c in primary_by_name.values()),
        "sff_ci_pp": [round(x * 100, 2) for x in sff_c["cf_sr_diff_family_exact_ci"]],
        "sff_gain_pp": round(float(sff_c["cf_sr_diff"]) * 100.0, 2),
        "nar_gain_pp": round(float(nar_c["cf_sr_diff"]) * 100.0, 2),
        "lkh_gain_pp": round(float(lkh_c["cf_sr_diff"]) * 100.0, 2),
        "sff_both_cf_dpl": round(float(sff_c["both_cf_success_delta_pl_m"]), 2),
        "rh_gain_s0_pp": round(float(rh_c["cf_sr_diff"]) * 100.0, 2),
        "rh_wins": int(rh_c["b10_a_wins"]),
        "rh_losses": int(rh_c["b01_b_wins"]),
        "rh_gain_3s_mean_pp": round(float(rh_seed_gains["mean"]) * 100, 2),
        "rh_gain_3s_sd_pp": round(float(rh_seed_gains["sd"]) * 100, 2),
        "rh_step_ms": round(float(s0["timing_overall"]["shield_step_mean_ms"]), 2),
        "rh_trig_ms": round(float(s0["timing_overall"]["shield_trig_mean_ms"]), 2),
        "coevo_s0_dpl": round(float(coevo_c["both_success_delta_pl_m"]), 1),
        "coevo_3s_dpl": round(float(pl_seed_diffs["mean"]), 1),
        "coevo_lat_dpl": round(float(latest_diffs["mean"]), 1),
        "dec_p50_ms": round(float(timing["dec_p50_ms"]), 1),
        "decisions_per_ep": round(float(timing["decisions_per_episode"]), 1),
        "plan_ep_ms": round(float(timing["plan_ep_mean_ms"]), 1),
        "rh_ep_ms": round(float(timing["shield_ep_mean_ms"]), 1),
        "total_ep_ms": round(float(timing["total_plan_plus_shield_ep_mean_ms"]), 1),
        "rh_trigger_pct": round(float(timing["shield_trigger_rate"]) * 100, 2),
        "rh_intervention_pct": round(float(timing["shield_intervention_rate"]) * 100, 2),
    }


def _build_html(payload: dict[str, Any]) -> str:
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    wamv_json = json.dumps(wamv_json_spec(length=5.0, width=2.5), ensure_ascii=False, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CoEvoPatrol · 决策–控制协同进化全动态海巡 Pipeline 白盒交互演示</title>
<style>
:root {{
  --bg: #f6f8fb;
  --surface: #ffffff;
  --surface-alt: #f8fafc;
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --ink: #0f172a;
  --ink-2: #334155;
  --ink-3: #64748b;
  --indigo: #2563eb;
  --indigo-soft: #eff6ff;
  --indigo-bd: #bfdbfe;
  --teal: #0d9488;
  --teal-soft: #f0fdfa;
  --teal-bd: #99f6e4;
  --amber: #d97706;
  --amber-soft: #fffbeb;
  --amber-bd: #fde68a;
  --emerald: #059669;
  --emerald-soft: #ecfdf5;
  --emerald-bd: #a7f3d0;
  --rose: #dc2626;
  --rose-soft: #fef2f2;
  --rose-bd: #fecaca;
  --purple: #7c3aed;
  --purple-soft: #f5f3ff;
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 4px 14px rgba(15, 23, 42, 0.04);
  --radius: 12px;
  --mono: "JetBrains Mono", "SFMono-Regular", ui-monospace, Consolas, Menlo, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Noto Sans SC", "Microsoft YaHei", sans-serif;
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0; background: var(--bg); color: var(--ink);
  font-family: var(--sans); line-height: 1.5; -webkit-font-smoothing: antialiased;
}}
.container {{ max-width: 1460px; margin: 0 auto; padding: 20px 24px 36px; }}

/* Hero */
.hero {{
  background: linear-gradient(135deg, #ffffff 0%, #f0f6ff 55%, #f0fdfa 100%);
  border: 1px solid var(--border); border-radius: 16px; padding: 22px 28px;
  box-shadow: var(--shadow); margin-bottom: 18px;
  display: flex; justify-content: space-between; align-items: flex-start; gap: 20px; flex-wrap: wrap;
}}
.hero-title {{ margin: 0 0 6px; font-size: 23px; font-weight: 800; letter-spacing: -0.02em; color: var(--ink); }}
.hero-title span {{ color: var(--indigo); }}
.hero-sub {{ margin: 0; font-size: 13.5px; color: var(--ink-2); max-width: 860px; }}
.hero-badges {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }}
.badge {{
  display: inline-flex; align-items: center; gap: 5px;
  padding: 3px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600;
  background: var(--surface); border: 1px solid var(--border-strong); color: var(--ink-2);
  font-family: var(--mono);
}}
.badge.indigo {{ background: var(--indigo-soft); border-color: var(--indigo-bd); color: var(--indigo); }}
.badge.teal {{ background: var(--teal-soft); border-color: var(--teal-bd); color: var(--teal); }}
.badge.amber {{ background: var(--amber-soft); border-color: var(--amber-bd); color: var(--amber); }}

/* Section Card */
.card {{
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  box-shadow: var(--shadow); margin-bottom: 18px; overflow: hidden;
}}
.card-header {{
  padding: 13px 20px; border-bottom: 1px solid var(--border); background: var(--surface-alt);
  display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap;
}}
.card-title {{ margin: 0; font-size: 15.5px; font-weight: 700; display: flex; align-items: center; gap: 8px; }}
.card-title .dot {{ width: 9px; height: 9px; border-radius: 50%; background: var(--indigo); display: inline-block; }}
.card-subtitle {{ font-size: 12px; color: var(--ink-3); }}

/* Tabs */
.tab-group {{ display: inline-flex; background: #e2e8f0; padding: 3px; border-radius: 9px; gap: 3px; }}
.tab-btn {{
  border: none; background: transparent; color: var(--ink-2); font-size: 12.5px; font-weight: 600;
  padding: 6px 14px; border-radius: 7px; cursor: pointer; transition: all .16s ease; font-family: var(--sans);
}}
.tab-btn.active {{ background: #ffffff; color: var(--indigo); box-shadow: 0 1px 2px rgba(15,23,42,.08); }}
.tab-btn:hover:not(.active) {{ color: var(--ink); }}

/* Top Architecture Section */
.arch-body {{ padding: 16px 20px 18px; }}
.arch-svg-wrap {{
  width: 100%; overflow-x: auto; border: 1px solid var(--border); border-radius: 10px;
  background: #fbfdff; padding: 10px 8px;
}}
.arch-svg-wrap svg {{ display: block; width: 100%; height: auto; min-width: 960px; }}
.arch-node {{ cursor: pointer; transition: filter .15s ease, transform .15s ease; }}
.arch-node:hover rect.node-box {{ filter: drop-shadow(0 3px 8px rgba(37,99,235,.18)); }}
.arch-node.selected rect.node-box {{ stroke-width: 2.6 !important; filter: drop-shadow(0 0 0 3px rgba(37,99,235,.22)); }}
.arch-node.live-decision rect.node-box {{ stroke: #2563eb !important; stroke-width: 3 !important; filter: drop-shadow(0 0 10px rgba(37,99,235,.45)); }}
.arch-node.live-open rect.node-box {{ stroke: #0d9488 !important; stroke-width: 3 !important; filter: drop-shadow(0 0 10px rgba(13,148,136,.42)); }}
.arch-node.live-s1 rect.node-box {{ stroke: #059669 !important; stroke-width: 3 !important; filter: drop-shadow(0 0 10px rgba(5,150,105,.45)); }}
.arch-node.live-s2 rect.node-box {{ stroke: #d97706 !important; stroke-width: 3.2 !important; filter: drop-shadow(0 0 12px rgba(217,119,6,.55)); }}

.node-inspector {{
  margin-top: 14px; border: 1px solid var(--border); border-radius: 10px;
  background: var(--surface-alt); padding: 14px 18px;
  display: grid; grid-template-columns: 1.35fr 1.15fr 1fr; gap: 16px; align-items: start;
}}
@media (max-width: 1024px) {{ .node-inspector {{ grid-template-columns: 1fr; }} }}
.ni-tag {{
  display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 6px;
  margin-bottom: 5px; font-family: var(--mono);
}}
.ni-title {{ margin: 0 0 5px; font-size: 15px; font-weight: 700; color: var(--ink); }}
.ni-desc {{ margin: 0; font-size: 12.8px; color: var(--ink-2); }}
.ni-box {{
  background: #ffffff; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
}}
.ni-box-title {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-3); margin-bottom: 5px; }}
.ni-math {{ font-family: var(--mono); font-size: 12px; color: var(--ink); line-height: 1.65; white-space: pre-wrap; }}
.ni-io {{ font-size: 12px; color: var(--ink-2); line-height: 1.6; }}
.ni-io code {{ font-family: var(--mono); font-size: 11.5px; background: #eef2ff; color: #1e40af; padding: 1px 5px; border-radius: 4px; }}

/* Simulator Studio */
.case-bar {{
  display: flex; gap: 10px; padding: 12px 20px; border-bottom: 1px solid var(--border);
  background: #ffffff; flex-wrap: wrap; align-items: center; justify-content: space-between;
}}
.case-pills {{ display: flex; gap: 8px; flex-wrap: wrap; }}
.case-pill {{
  border: 1px solid var(--border-strong); background: var(--surface-alt); color: var(--ink-2);
  padding: 7px 14px; border-radius: 9px; font-size: 12.5px; font-weight: 600; cursor: pointer;
  transition: all .15s ease; display: flex; align-items: center; gap: 7px; font-family: var(--sans);
}}
.case-pill .pill-sub {{ font-family: var(--mono); font-size: 10.5px; padding: 1px 6px; border-radius: 5px; background: #e2e8f0; color: var(--ink-2); }}
.case-pill.active {{ background: var(--indigo); color: #ffffff; border-color: var(--indigo); box-shadow: 0 2px 8px rgba(37,99,235,.22); }}
.case-pill.active .pill-sub {{ background: rgba(255,255,255,.22); color: #ffffff; }}
.case-story {{ padding: 10px 20px; background: #f8fafc; border-bottom: 1px solid var(--border); font-size: 12.8px; color: var(--ink-2); display: flex; justify-content: space-between; gap: 14px; flex-wrap: wrap; align-items: center; }}
.case-kpis {{ display: flex; gap: 10px; flex-wrap: wrap; font-family: var(--mono); font-size: 11.5px; }}
.case-kpi {{ background: #ffffff; border: 1px solid var(--border); padding: 3px 9px; border-radius: 6px; color: var(--ink); }}
.case-kpi b {{ color: var(--indigo); }}
.case-kpi.ok b {{ color: var(--emerald); }}
.case-kpi.amber b {{ color: var(--amber); }}

.studio-grid {{
  display: grid; grid-template-columns: minmax(520px, 1.28fr) minmax(410px, 1fr);
  gap: 16px; padding: 16px 20px 18px; align-items: start;
}}
@media (max-width: 1140px) {{ .studio-grid {{ grid-template-columns: minmax(0, 1fr); }} }}

/* Canvas Panel */
.canvas-shell {{
  border: 1px solid var(--border); border-radius: 10px; background: #ffffff; overflow: hidden;
}}
.canvas-stage {{
  position: relative; width: 100%; aspect-ratio: 1 / 1; background: #eef6fc;
}}
.canvas-stage canvas {{ display: block; width: 100%; height: 100%; }}
.canvas-legend {{
  display: flex; flex-wrap: wrap; gap: 10px 14px; padding: 9px 14px;
  border-top: 1px solid var(--border); background: var(--surface-alt); font-size: 11.5px; color: var(--ink-2);
}}
.leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
.leg-sw {{ width: 11px; height: 11px; border-radius: 3px; display: inline-block; }}
.leg-line {{ width: 16px; height: 3px; border-radius: 2px; display: inline-block; }}

/* Controls & Annotated Timeline */
.controls-bar {{
  padding: 11px 14px; border-top: 1px solid var(--border); background: #ffffff;
  display: flex; flex-direction: column; gap: 10px;
}}
.ctrl-row {{ display: flex; flex-wrap: wrap; gap: 7px; align-items: center; justify-content: space-between; }}
.ctrl-group {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
.btn {{
  border: 1px solid var(--border-strong); background: #ffffff; color: var(--ink);
  padding: 5px 11px; border-radius: 7px; font-size: 12px; font-weight: 600; cursor: pointer;
  transition: all .14s ease; font-family: var(--sans); display: inline-flex; align-items: center; gap: 4px;
}}
.btn:hover {{ background: #f1f5f9; border-color: #94a3b8; }}
.btn.primary {{ background: var(--indigo); color: #ffffff; border-color: var(--indigo); }}
.btn.primary:hover {{ background: #1d4ed8; }}
.btn.dec-btn {{ border-color: var(--indigo-bd); background: var(--indigo-soft); color: var(--indigo); }}
.btn.dec-btn:hover {{ background: #dbeafe; }}
.btn.rh-btn {{ border-color: var(--amber-bd); background: var(--amber-soft); color: #b45309; }}
.btn.rh-btn:hover {{ background: #fef3c7; }}
.btn.active-spd {{ background: #0f172a; color: #ffffff; border-color: #0f172a; }}
.chk-pill {{
  display: inline-flex; align-items: center; gap: 4px; font-size: 11.5px; color: var(--ink-2);
  padding: 3px 8px; border-radius: 6px; background: var(--surface-alt); border: 1px solid var(--border);
  cursor: pointer; user-select: none;
}}
.chk-pill input {{ margin: 0; accent-color: var(--indigo); }}

.timeline-box {{ position: relative; padding-top: 16px; }}
.timeline-markers {{
  position: absolute; top: 0; left: 0; right: 0; height: 15px; pointer-events: auto;
}}
.t-mark {{
  position: absolute; top: 2px; width: 7px; height: 11px; margin-left: -3.5px;
  border-radius: 2px; cursor: pointer; opacity: 0.88; transition: transform .12s ease;
}}
.t-mark:hover {{ transform: scaleY(1.35); opacity: 1; z-index: 5; }}
.t-mark.dec {{ background: var(--indigo); }}
.t-mark.rh {{ background: var(--amber); height: 12px; top: 1px; }}
.timeline-slider {{ width: 100%; accent-color: var(--indigo); cursor: pointer; margin: 0; }}
.timeline-meta {{ display: flex; justify-content: space-between; font-size: 11.5px; color: var(--ink-3); font-family: var(--mono); }}

/* Right White-Box Inspector */
.inspector-col {{ display: flex; flex-direction: column; gap: 12px; }}
.panel {{
  border: 1px solid var(--border); border-radius: 10px; background: #ffffff; overflow: hidden;
}}
.panel-hd {{
  padding: 9px 13px; border-bottom: 1px solid var(--border); background: var(--surface-alt);
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  font-size: 12.5px; font-weight: 700; color: var(--ink);
}}
.panel-hd .sub {{ font-family: var(--mono); font-size: 11px; font-weight: 600; color: var(--ink-3); }}
.panel-bd {{ padding: 11px 13px; }}

/* Live Mode Banner */
.mode-banner {{
  border-radius: 10px; padding: 11px 14px; border: 1px solid var(--border);
  display: flex; flex-direction: column; gap: 8px; transition: background .15s ease, border-color .15s ease;
}}
.mode-banner.mode-decision {{ background: var(--indigo-soft); border-color: var(--indigo-bd); }}
.mode-banner.mode-open {{ background: var(--teal-soft); border-color: var(--teal-bd); }}
.mode-banner.mode-s1 {{ background: var(--emerald-soft); border-color: var(--emerald-bd); }}
.mode-banner.mode-s2 {{ background: var(--amber-soft); border-color: var(--amber-bd); }}
.mb-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
.mb-title {{ font-size: 13.5px; font-weight: 800; }}
.mb-badge {{ font-family: var(--mono); font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; background: rgba(255,255,255,.85); }}
.mb-desc {{ font-size: 12px; color: var(--ink-2); }}
.telem-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; }}
.telem-cell {{
  background: rgba(255,255,255,.88); border: 1px solid rgba(148,163,184,.32); border-radius: 7px;
  padding: 5px 6px; text-align: center;
}}
.telem-k {{ font-size: 10px; color: var(--ink-3); font-weight: 600; }}
.telem-v {{ font-family: var(--mono); font-size: 12.5px; font-weight: 700; color: var(--ink); }}

/* Decision Table */
.tbl-wrap {{ max-height: 215px; overflow-y: auto; }}
table.mini-tbl {{ width: 100%; border-collapse: collapse; font-size: 11.5px; font-family: var(--mono); }}
table.mini-tbl th {{
  position: sticky; top: 0; background: #f1f5f9; color: var(--ink-2); font-weight: 700;
  text-align: right; padding: 5px 6px; border-bottom: 1px solid var(--border); font-family: var(--sans); font-size: 11px;
}}
table.mini-tbl th:first-child, table.mini-tbl td:first-child {{ text-align: left; }}
table.mini-tbl td {{ padding: 5px 6px; border-bottom: 1px solid #f1f5f9; text-align: right; color: var(--ink-2); }}
table.mini-tbl tr.cand-row {{ cursor: pointer; }}
table.mini-tbl tr.cand-row:hover {{ background: #f8fafc; }}
table.mini-tbl tr.row-chosen {{ background: #eff6ff !important; font-weight: 700; }}
table.mini-tbl tr.row-chosen td {{ color: #1e3a8a; }}
table.mini-tbl tr.row-infeas td {{ color: #991b1b; background: #fef2f2; }}
.status-pill {{
  display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10.5px; font-weight: 700; font-family: var(--sans);
}}
.sp-chosen {{ background: var(--indigo); color: #ffffff; }}
.sp-feas {{ background: var(--emerald-soft); color: var(--emerald); border: 1px solid var(--emerald-bd); }}
.sp-infeas {{ background: var(--rose-soft); color: var(--rose); border: 1px solid var(--rose-bd); }}
.sp-t0 {{ background: var(--emerald-soft); color: var(--emerald); }}
.sp-t1 {{ background: var(--amber-soft); color: var(--amber); }}
.sp-t2 {{ background: var(--rose-soft); color: var(--rose); }}
.tour-seq {{
  margin-top: 7px; font-size: 11.5px; color: var(--ink-2); background: var(--surface-alt);
  border: 1px solid var(--border); border-radius: 6px; padding: 5px 9px; font-family: var(--mono);
  overflow-x: auto; white-space: nowrap;
}}

/* Thruster Bars */
.thr-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 9px; }}
.thr-box {{ background: var(--surface-alt); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
.thr-hd {{ display: flex; justify-content: space-between; font-size: 11.5px; font-weight: 700; margin-bottom: 5px; }}
.bar-row {{ display: flex; align-items: center; gap: 6px; margin: 4px 0; font-size: 11px; font-family: var(--mono); }}
.bar-lbl {{ width: 52px; color: var(--ink-3); }}
.bar-track {{ flex: 1; height: 8px; background: #e2e8f0; border-radius: 4px; position: relative; overflow: hidden; }}
.bar-mid {{ position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: #94a3b8; }}
.bar-fill {{ position: absolute; top: 0; bottom: 0; border-radius: 3px; }}
.bar-val {{ width: 42px; text-align: right; color: var(--ink); font-weight: 600; }}
.rh-status-line {{ font-size: 11.8px; color: var(--ink-2); margin-bottom: 7px; padding: 6px 9px; border-radius: 6px; background: #f8fafc; border: 1px solid var(--border); }}

/* Sparklines */
.spark-canvas {{ display: block; width: 100%; height: 170px; }}

/* Audited Phase 3B Strip */
.p3b-grid {{
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; padding: 16px 20px 18px;
}}
@media (max-width: 1040px) {{ .p3b-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
@media (max-width: 600px) {{ .p3b-grid {{ grid-template-columns: 1fr; }} }}
.kpi-card {{
  border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; background: var(--surface-alt);
  display: flex; flex-direction: column; gap: 5px;
}}
.kpi-card.accent-indigo {{ border-top: 3px solid var(--indigo); }}
.kpi-card.accent-emerald {{ border-top: 3px solid var(--emerald); }}
.kpi-card.accent-amber {{ border-top: 3px solid var(--amber); }}
.kpi-card.accent-teal {{ border-top: 3px solid var(--teal); }}
.kpi-label {{ font-size: 12px; font-weight: 700; color: var(--ink-2); }}
.kpi-big {{ font-family: var(--mono); font-size: 24px; font-weight: 800; color: var(--ink); letter-spacing: -0.02em; }}
.kpi-detail {{ font-size: 11.8px; color: var(--ink-3); line-height: 1.5; }}
.kpi-detail b {{ color: var(--ink-2); }}

.replay-reference {{ color: var(--ink-3); font-size: 12px; line-height: 1.5; overflow-wrap: anywhere; }}
.footer-note {{
  text-align: center; font-size: 11.5px; color: var(--ink-3); margin-top: 6px;
}}
</style>
</head>
<body>
<div class="container">

  <!-- HERO -->
  <header class="hero">
    <div>
      <h1 class="hero-title"><span>CoEvoPatrol</span> · 决策–控制协同进化全动态海巡 Pipeline 白盒演示</h1>
      <p class="hero-sub">
        面向全动态海洋环境（全向随机时变背景流、漂移 Rankine 涡旋、50% 静态岛礁 + 50% 刚体漂移障碍及 WAM-V 损耗/瘫痪动力学），
        展示高层闭环能力流匹配决策器 <b>CFM<sub>step0</sub></b> 如何评估风险并动态选点，以及协同进化底层控制器 <b>coevo_ecs</b>
        如何联合事件触发短时域滚动预测精修 <b>RH-MPR</b> 安全执行每一控制步。
      </p>
      <div class="hero-badges">
        <span class="badge indigo">Decision: CFM_step0 (OT-CFM Closed-Loop)</span>
        <span class="badge teal">Control: coevo_ecs (45D local_goal TD3)</span>
        <span class="badge amber">Refinement: RH-MPR (H=4 / 2.0s / 13-Action Fan)</span>
        <span class="badge">Physics: rigid_damage_v2</span>
        <span class="badge">Data: Unseen confirm_v3_600k</span>
      </div>
    </div>
  </header>

  <!-- SECTION 1: INTERACTIVE ARCHITECTURE PIPELINE -->
  <section class="card">
    <div class="card-header">
      <div>
        <h2 class="card-title"><span class="dot"></span>CoEvoPatrol 整体方法架构与数据流（点击模块展开公式 · 播放下方动画自动高亮）</h2>
        <div class="card-subtitle">Online inference and offline co-training</div>
      </div>
      <div class="tab-group" id="archTabs">
        <button class="tab-btn active" data-tab="online">在线双层闭环推理（实时联动）</button>
        <button class="tab-btn" data-tab="train">离线三阶段协同训练（Co-Evolution）</button>
      </div>
    </div>
    <div class="arch-body">
      <div class="arch-svg-wrap" id="archSvgContainer"></div>
      <div class="node-inspector" id="nodeInspector"></div>
    </div>
  </section>

  <!-- SECTION 2: WHITE-BOX REAL-PHYSICS SIMULATION STUDIO -->
  <section class="card">
    <div class="card-header">
      <div>
        <h2 class="card-title"><span class="dot" style="background:var(--teal)"></span>真实物理场景白盒仿真回放（Ours 主方法：coevo_ecs + CFM<sub>step0</sub> + RH-MPR）</h2>
        <div class="card-subtitle">使用确认套件中的三份场景在 {payload['replay_device'].upper()} 上重放（Δt = 0.5 s）。每场并列显示正式结果。重放会受到计算设备与动作接受计时影响；底部统计来自冻结报告。</div>
      </div>
      <div style="font-family:var(--mono);font-size:11.5px;color:var(--ink-3)">快捷键：Space 播放/暂停 · ←/→ 逐帧 · D 下一选点 · R 下一 RH-MPR 精修</div>
    </div>

    <div class="case-bar">
      <div class="case-pills" id="casePills"></div>
      <div class="ctrl-group" id="layerToggles">
        <label class="chk-pill"><input type="checkbox" id="chkFlow" checked />海流与涡旋</label>
        <label class="chk-pill"><input type="checkbox" id="chkCfm" checked />CFM 候选边与梦境轨迹</label>
        <label class="chk-pill"><input type="checkbox" id="chkSensor" checked />20m 感知圈与带噪障碍</label>
        <label class="chk-pill"><input type="checkbox" id="chkFan" checked />RH-MPR 13 动作扇</label>
      </div>
    </div>
    <div class="case-story" id="caseStory"></div>

    <div class="studio-grid">
      <!-- Left: Ocean Canvas + Controls -->
      <div class="canvas-shell">
        <div class="canvas-stage">
          <canvas id="oceanCanvas" aria-label="全动态海洋巡航轨迹"></canvas>
        </div>
        <div class="canvas-legend">
          <span class="leg-item"><span class="leg-sw" style="background:#10b981;border-radius:50%"></span>未访途径点(★) & r=3m 到达圈</span>
          <span class="leg-item"><span class="leg-sw" style="background:#475569"></span>静态岛礁</span>
          <span class="leg-item"><span class="leg-sw" style="background:#3b82f6;border:1px solid #1d4ed8"></span>漂移障碍</span>
          <span class="leg-item"><span class="leg-line" style="background:#2563eb"></span>CFM 规划游程 / 选中边</span>
          <span class="leg-item"><span class="leg-line" style="background:#7c3aed"></span>CFM 梦境轨迹</span>
          <span class="leg-item"><span class="leg-line" style="background:#dc2626"></span>+25 风险罚边 / 标称预测险轨</span>
          <span class="leg-item"><span class="leg-line" style="background:#d97706"></span>RH-MPR 精修轨迹</span>
          <span class="leg-item"><span class="leg-line" style="background:#059669"></span>RH-MPR 模型内净空达标候选</span>
        </div>
        <div class="controls-bar">
          <div class="ctrl-row">
            <div class="ctrl-group">
              <button class="btn primary" id="btnPlay">▶ 播放</button>
              <button class="btn" id="btnPrevStep">◀ -0.5s</button>
              <button class="btn" id="btnNextStep">+0.5s ▶</button>
              <button class="btn" id="btnReset">↺ 重置</button>
            </div>
            <div class="ctrl-group">
              <button class="btn dec-btn" id="btnPrevDec">◀ 上一选点</button>
              <button class="btn dec-btn" id="btnNextDec">下一选点 ▶</button>
              <button class="btn rh-btn" id="btnPrevRh">◀ 上一 RH-MPR</button>
              <button class="btn rh-btn" id="btnNextRh">下一 RH-MPR ▶</button>
            </div>
          </div>
          <div class="ctrl-row">
            <div class="ctrl-group" id="speedBtns">
              <span style="font-size:11.5px;color:var(--ink-3);font-weight:600">倍速:</span>
              <button class="btn" data-spd="0.5">0.5×</button>
              <button class="btn" data-spd="1">1×</button>
              <button class="btn active-spd" data-spd="2">2×</button>
              <button class="btn" data-spd="4">4×</button>
              <button class="btn" data-spd="8">8×</button>
            </div>
            <label class="chk-pill"><input type="checkbox" id="chkAutoPause" />遇选点 / RH-MPR 精修自动暂停</label>
          </div>
          <div class="timeline-box">
            <div class="timeline-markers" id="timelineMarkers"></div>
            <input type="range" class="timeline-slider" id="timelineSlider" aria-label="回放进度" min="0" max="100" value="0" step="1" />
            <div class="timeline-meta">
              <span id="timeNowText">t = 0.0 s (Step 0)</span>
              <span><b style="color:var(--indigo)">■</b> CFM 选点事件 &nbsp; <b style="color:var(--amber)">■</b> RH-MPR 精修介入（点击色标直达）</span>
              <span id="timeMaxText">0.0 s</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Right: White-Box Inspector -->
      <div class="inspector-col">
        <div class="mode-banner mode-open" id="modeBanner"></div>

        <div class="panel">
          <div class="panel-hd">
            <span>① 高层决策层透视 · CFM<sub>step0</sub> 候选边打分与门控</span>
            <span class="sub" id="decMetaText">Decision #0</span>
          </div>
          <div class="panel-bd">
            <div class="tbl-wrap">
              <table class="mini-tbl">
                <thead>
                  <tr>
                    <th>候选点</th><th>距(m)</th><th>p<sub>coll</sub><sup>ucb</sup></th><th>dmg<sup>ucb</sup></th><th>边代价</th><th>状态</th>
                  </tr>
                </thead>
                <tbody id="decTableBody"></tbody>
              </table>
            </div>
            <div class="tour-seq" id="tourSeqText">规划游程：—</div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-hd">
            <span>② 底层控制层透视 · coevo_ecs 标称推力 vs RH-MPR 精修</span>
            <span class="sub" id="ctrlMetaText">Open Water</span>
          </div>
          <div class="panel-bd">
            <div class="thr-grid" id="thrGrid"></div>
            <div class="rh-status-line" id="rhStatusLine">当前处于开阔水域，coevo_ecs 标称动作直通执行。</div>
            <div class="tbl-wrap" id="rhFanWrap" style="max-height:150px;display:none">
              <table class="mini-tbl">
                <thead>
                  <tr><th>RH-MPR 候选动作</th><th>层级</th><th>2s净空</th><th>碰撞</th><th>偏离</th></tr>
                </thead>
                <tbody id="rhFanBody"></tbody>
              </table>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-hd">
            <span>③ 实时物理遥测波形（最小表面净空 / 双桨推力 / 航速与损耗）</span>
            <span class="sub">实测净空曲线 · 1.2m / 7.5m 对照线</span>
          </div>
          <div class="panel-bd" style="padding:8px 10px">
            <canvas id="sparkCanvas" class="spark-canvas" aria-label="净空、推力、航速与损耗波形"></canvas>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- SECTION 3: AUDITED PHASE 3B SUMMARY STRIP -->
  <section class="card">
    <div class="card-header">
      <div>
        <h2 class="card-title"><span class="dot" style="background:var(--emerald)"></span>经审计 Phase 3B 未见确认集（confirm_v3_600k）核心实证速览</h2>
        <div class="card-subtitle" id="p3bSubtitle">所有指标程序化读取自 phase3b_confirmation_report.json（320 未见 IID + 10 条连续航次轨）</div>
      </div>
    </div>
    <div class="p3b-grid" id="p3bGrid"></div>
  </section>

  <div class="footer-note">
    CoEvoPatrol White-Box Interactive Pipeline Demo · Single-File Offline HTML5 (Zero External Dependencies) · Generated by Visualization/render_coevo_pipeline_html.py
  </div>
</div>

<script>
const PAYLOAD = {data_json};
const WAMV_SPEC = {wamv_json};
const EVIDENCE = PAYLOAD.phase3b;

// =========================================================================
// 1. Architecture Pipeline Data & Interactive SVG Renderer
// =========================================================================
const ONLINE_NODES = [
  {{
    id: "ctx", band: "dec", x: 24, y: 48, w: 170, h: 72, color: "#2563eb", bg: "#eff6ff",
    title: "1. 航次上下文快照", sub: "Pos/Heading/Obstacles",
    tag: "Decision Input · 事件触发",
    desc: "在初始出发与每次到达当前途径点时触发高层决策。读取艇体当前状态、未访途径点集合 U、返航基地以及当前时刻的静态/动态障碍快照（严格因果，绝不读取未来海况演化）。",
    math: "Context_t = (p_t, θ_t, v_t, D_t, U_t, g_base, O_t)\\n仅在到达事件触发重规划，无需每步运行高层求解",
    io: `正式确认集平均 <code>${{EVIDENCE.decisions_per_ep}} 次/航次</code><br/>当前位姿、速度、损耗、障碍快照与未访点集 <code>U</code>`
  }},
  {{
    id: "cfm", band: "dec", x: 224, y: 48, w: 210, h: 72, color: "#4f46e5", bg: "#eef2ff",
    title: "2. CFM_step0 能力流匹配", sub: "OT-CFM · K=8/6 · 4 ODE步",
    tag: "High-Level Generative Capability Model",
    desc: "无自编码器的条件最优传输流匹配模型（OT-CFM），以 4 步 Euler ODE 采样给定首跳与远期边的联合分布：效率代价（航程/航时/能耗/平滑）、碰撞概率均值与上界、损耗增量、16 点局部梦境轨迹与到达态串联。",
    math: "dx/dτ = v_θ(x_τ, τ | c_leg), τ ∈ [0,1] (4 steps)\\np_coll^ucb = clip(0.5·CVaR₀.₂₅ + 0.5·(μ + 0.75·σ), 0.0001, 0.999)\\n首跳 K=8 采样 + 到达态串联至远期边 K=6",
    io: "输入: 航段条件特征 <code>(26D 航段特征 + 最多 12×11 障碍特征)</code><br/>输出: <code>cost_ucb[5]</code>, <code>p_coll_ucb</code>, <code>dmg_ucb</code>, <code>traj[K,16,2]</code>, <code>arrival[7]</code>"
  }},
  {{
    id: "graph", band: "dec", x: 464, y: 48, w: 220, h: 72, color: "#2563eb", bg: "#eff6ff",
    title: "3. 风险加权边矩阵 & 门控", sub: "几何锚定 + 有限风险罚项",
    tag: "Risk-Aware Edge Scoring & Penalty",
    desc: "将基于直线距离和走廊阻塞的几何代价（0.72）与神经效率估计（0.28）融合，并叠加碰撞负对数生存风险、损耗惩罚、动态轨迹软净空惩罚；仅对超过阈值的首跳边追加 +25 有限罚项。",
    math: "C_edge = 0.72·C_geom + 0.28·C_cfm + 3.5·(-ln(1-p_coll^ucb))\\n         + 4.0·dmg_ucb + 2.4·(-ln(1-p_fail)) + 0.75·R_soft\\n首跳罚项: p_coll^ucb > 0.25 或 D + dmg_ucb ≥ 0.90 ⇒ +25",
    io: "输出: <code>(n+2)×(n+2)</code> 非对称风险有向代价矩阵 <code>M_risk</code><br/>逐首跳标注是否触发 +25 罚项"
  }},
  {{
    id: "tsp", band: "dec", x: 714, y: 48, w: 210, h: 72, color: "#1d4ed8", bg: "#dbeafe",
    title: "4. 非对称 Open-TSP 求解", sub: "闭环选点 · 下发目标 g*",
    tag: "Global Tour Optimization",
    desc: "在 (n+2)×(n+2) 风险有向矩阵上求解从当前位置出发、遍历未访途径点并返回基地的有向路线，仅提取首跳目标途径点 g* 下发给底层控制器。",
    math: "π* = argmin_π [ M_risk(0, π_1) + Σ M_risk(π_k, π_{{k+1}}) + M_risk(π_n, base) ]\\n下发首跳目标: g* = π*_1 (n≤10 精确DP / n>10 启发精炼)",
    io: `输出当前目标 <code>g* ∈ U</code> 与规划游程 <code>π*</code><br/>正式确认集规划中位耗时 <code>${{EVIDENCE.dec_p50_ms}} ms/次</code>`
  }},
  {{
    id: "obs", band: "ctrl", x: 24, y: 178, w: 170, h: 72, color: "#0d9488", bg: "#f0fdfa",
    title: "5. 45D 局部带噪观测", sub: "local_goal · R=20m · K=5",
    tag: "Causal Local Perception (Δt=0.5s)",
    desc: "每控制步（0.5 s）仅从 20 m 传感器半径内提取最近 5 个带噪障碍（含位置/速度与 0.8×r 均值半径测量衰减），结合艇体位姿、海流与相对目标 g* 编码为固定 45 维特征，与途径点总数 N 无关。",
    math: "s_t ∈ ℝ^45 = [ego(9), target_rel(4), current(2),\\n              obstacles_top5(5×5=25), mask(5)]\\n完全独立于 N ⇒ 原生支持 N=8 → N=15 零样本扩维",
    io: "维度: <code>float32[45]</code><br/>感知边界: 严格因果 <code>R_sensor = 20 m</code>，绝无全局特权"
  }},
  {{
    id: "td3", band: "ctrl", x: 224, y: 178, w: 195, h: 72, color: "#0f766e", bg: "#ccfbf1",
    title: "6. 协同进化 TD3 (coevo_ecs)", sub: "输出标称推力增量 a_nom",
    tag: "Co-Evolved Low-Level Policy",
    desc: "在冻结 CFM_step0 驱动的真实闭环路由分布下经 1M 步协同微调的 TD3 策略，学会兼顾障碍规避、能耗与轨迹平滑，在 0.5 s 控制周期输出左右双桨推力增量 a_nom ∈ [-1,1]^2（对应 ±500 N）。",
    math: "a_nom = π_φ(s_t) ∈ [-1, 1]^2\\nT_L' = clip(T_L + 500·a_0, -1000, 1000) N\\nT_R' = clip(T_R + 500·a_1, -1000, 1000) N",
    io: "输入: <code>s_t ∈ ℝ^45</code><br/>输出: 标称动作 <code>a_nom</code>"
  }},
  {{
    id: "guard", band: "ctrl", x: 449, y: 178, w: 175, h: 72, color: "#059669", bg: "#ecfdf5",
    title: "7. RH-MPR 事件触发守卫", sub: "净空<7.5m 或 2s预测<2.2m",
    tag: "Event-Triggered Guard",
    desc: "仅基于同一 20m 带噪局部观测与 r_eval=1.25·r_obs 均值偏差补偿，快速检测瞬时净空与 2s 线性逼近净空。未触发时直接放行标称动作 a_nom。",
    math: "Trigger ⇔ min_m(d_m - r_eval,m - R_boat) < 7.5 m\\n       ∨ min_m(clr_m - v_close,m · 2.0s) < 2.2 m",
    io: `正式确认集触发率 <code>${{EVIDENCE.rh_trigger_pct}}%</code><br/>未触发时 <code>a_exec = a_nom</code>`
  }},
  {{
    id: "rhmpr", band: "ctrl", x: 654, y: 178, w: 205, h: 72, color: "#d97706", bg: "#fffbeb",
    title: "8. RH-MPR 短时域滚动精修", sub: "Stage 1 核验 → Stage 2 13动作扇",
    tag: "Model-Based 3-DOF Rollout Refinement",
    desc: "阶段 1 先用 WAM-V 3-DOF 动力学前推标称动作 H=4 步（2.0s），若无撞、无触壁且净空 ≥ 1.2m 则原样放行；否则进入阶段 2 并行评估 13 候选逃逸动作扇，按 3 层字典序安全优先（无撞达标 > 低净空无撞 > 最小损耗）替换首步推力。",
    math: "H=4 (2.0s, 40 substeps), hold=1, d_safe=1.2m, τ=8ms\\nTier 0 (Safe): min 0.35‖a-a_nom‖² - 0.12·prog - 0.08·min(clr, 3)\\nTier 1 (No-Coll): 优先无触壁，再比较 -clr - 0.04·prog + 0.05‖Δa‖²\\nTier 2 (Min-Dmg): min (par, ΔD, -clr)",
    io: `正式确认集介入率 <code>${{EVIDENCE.rh_intervention_pct}}%</code><br/>均摊 <code>${{EVIDENCE.rh_step_ms}} ms/步</code>（触发均时 <code>${{EVIDENCE.rh_trig_ms}} ms</code>）`
  }},
  {{
    id: "env", band: "ctrl", x: 889, y: 178, w: 145, h: 72, color: "#334155", bg: "#f1f5f9",
    title: "9. WAM-V 全动态步进", sub: "10×0.05s 刚体碰撞/损耗",
    tag: "Full-Dynamic Ocean Physics",
    desc: "施加执行动作 a_exec 积分 10 个 0.05 s 物理子步：三自由度水动力、时变流场与漂移涡旋、二维刚体弹性碰撞（e=0.6）、障碍损耗累加与推进效能衰减 η=1-D；若到点则反馈触发高层下一轮 CFM 重规划。",
    math: "ΔD = 0.08 + 0.06·v_imp² (冷却 1.0s)\\nη_dmg = max(0, 1 - D), D ≥ 1.0 ⇒ 瘫痪终止",
    io: "反馈闭环: <code>next_obs</code> 回控制环；到达途径点 <code>r≤3.0m</code> 回决策环"
  }}
];

const TRAIN_NODES = [
  {{
    id: "stage1", x: 30, y: 65, w: 225, h: 118, color: "#0d9488", bg: "#f0fdfa",
    title: "Stage 1 · 单航段底座预训练", sub: "pretrain_base (scheme_b_damage)",
    tag: "离线阶段 1 · 全动态底层运动技能",
    desc: "在全动态刚体物理环境（起终点分离单航段，max_steps=600）下，通过 8 进程 CUDA 异步 ParallelVecEnv 训练 TD3 底座，掌握基础逆流巡航、动态避障与防损耗能力。",
    math: "R_scheme_b = R_prog - 50·I_first_hit - 5·I_sustained\\n             - 30·ΔD - 100·I_paralyzed",
    io: "输入: 45D <code>local_goal</code> 观测<br/>产物: 底座权重 <code>pretrain_base/best.pt</code> (actor_only 初始化)"
  }},
  {{
    id: "stage2", x: 295, y: 65, w: 235, h: 118, color: "#4f46e5", bg: "#eef2ff",
    title: "Stage 2 · 能力流匹配建模", sub: "CFM_step0 (OT-CFM + 4-Way 校准)",
    tag: "离线阶段 2 · 高层生成能力模型",
    desc: "用底层策略在真实全动态环境中采集大量航段执行记录，训练无 AE 条件最优传输流匹配模型（CFM_step0），并在严格回合互斥的独立验证集上按推理同口径完成温度校准，随后冻结供下游使用。",
    math: "L_CFM = E[‖v_θ(x_τ, τ|c) - (x_1 - x_0)‖²] + L_risk_bce\\n温度校准: p_coll = σ(logit / T*)（4-way 回合隔离独立校准）",
    io: "产物: 冻结能力模型 <code>coevo_cfm_step0.pt</code><br/>首跳 8 个样本、4 步 Euler 推理口径校准"
  }},
  {{
    id: "stage3", x: 570, y: 65, w: 235, h: 118, color: "#2563eb", bg: "#eff6ff",
    title: "Stage 3 · 决策–控制协同微调", sub: "coevo_ecs (1M步 · 闭环路由分布)",
    tag: "离线阶段 3 · 核心协同进化机制",
    desc: "固定冻结的 CFM_step0 在多目标闭环海巡训练期实时选点，底层 TD3 从 Stage 1 actor_only 起步，在真实闭环选点分布与 legacy_plus_ecs 奖励下微调 1M 步。高层选点改变底层训练时的目标切换分布。与最近邻路由训练相比，同一部署配置下 3 个种子的共同成功航程均更短。",
    math: "R_ecs = R_scheme_b - λ_E·E_step - λ_S·‖Δθ‖²\\n训练期由 CFM_step0 实时驱动多目标切换分布 (N=8)",
    io: `产物 <code>coevo_ecs</code>（种子 0、1、2）<br/>3 种子共同成功航程差均值 <code>${{EVIDENCE.coevo_3s_dpl}} m</code>`
  }},
  {{
    id: "deploy", x: 845, y: 65, w: 195, h: 118, color: "#d97706", bg: "#fffbeb",
    title: "部署期 · 叠加 RH-MPR", sub: "零训练依赖 · 局部物理精修",
    tag: "Test-Time Hybrid Control",
    desc: "部署时加入事件触发的模型辅助短时域滚动预测模块（RH-MPR）。它根据局部带噪观测前推模型，并择优执行首步动作。",
    math: "部署闭环 = CFM_step0 (宏观选点)\\n         + coevo_ecs (中观平滑控制)\\n         + RH-MPR (微观 2.0s 物理安全精修)",
    io: `正式确认集 <code>${{EVIDENCE.s0_cf_sr_pct.toFixed(2)}}% CF-SR (${{EVIDENCE.s0_cf_n}}/${{EVIDENCE.s0_n}})</code><br/>种子 0 模块消融增益 <code>+${{EVIDENCE.rh_gain_s0_pp.toFixed(2)}} pp</code>`
  }}
];

let currentArchTab = "online";
let selectedNodeId = "cfm";

function renderArchitectureSVG() {{
  const container = document.getElementById("archSvgContainer");
  if (currentArchTab === "online") {{
    let svg = `<svg viewBox="0 0 1058 278" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2563eb" />
        </marker>
        <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0d9488" />
        </marker>
        <marker id="arrAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#d97706" />
        </marker>
        <marker id="arrSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b" />
        </marker>
      </defs>
      <!-- Band Backgrounds -->
      <rect x="10" y="10" width="1038" height="122" rx="11" fill="#f5f8ff" stroke="#dbeafe" stroke-width="1.2" />
      <text x="24" y="31" font-size="11.5" font-weight="700" fill="#1d4ed8">高层事件驱动决策环 · High-Level Closed-Loop Decision Layer（出发与到点触发 · 中位 ${{EVIDENCE.dec_p50_ms}} ms）</text>
      <rect x="10" y="142" width="1038" height="126" rx="11" fill="#f2fbf9" stroke="#ccfbf1" stroke-width="1.2" />
      <text x="24" y="163" font-size="11.5" font-weight="700" fill="#0f766e">底层高频控制执行环 · Low-Level Hybrid Control Layer（每控制步 Δt = 0.5 s · 严格 20m 局部因果感知）</text>

      <!-- Arrows: Decision Layer -->
      <line x1="194" y1="84" x2="220" y2="84" stroke="#2563eb" stroke-width="2" marker-end="url(#arrBlue)" />
      <line x1="434" y1="84" x2="460" y2="84" stroke="#2563eb" stroke-width="2" marker-end="url(#arrBlue)" />
      <line x1="684" y1="84" x2="710" y2="84" stroke="#2563eb" stroke-width="2" marker-end="url(#arrBlue)" />

      <!-- Downward Command: TSP -> Obs/Control -->
      <path d="M 819 120 L 819 135 L 109 135 L 109 174" fill="none" stroke="#2563eb" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arrBlue)" />
      <rect x="355" y="125" width="205" height="17" rx="8" fill="#ffffff" stroke="#bfdbfe" />
      <text x="457" y="137" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">下发当前最优目标途径点 g*</text>

      <!-- Arrows: Control Layer -->
      <line x1="194" y1="214" x2="220" y2="214" stroke="#0d9488" stroke-width="2" marker-end="url(#arrTeal)" />
      <line x1="419" y1="214" x2="445" y2="214" stroke="#0d9488" stroke-width="2" marker-end="url(#arrTeal)" />
      <line x1="624" y1="214" x2="650" y2="214" stroke="#d97706" stroke-width="2" marker-end="url(#arrAmber)" />
      <text x="637" y="206" text-anchor="middle" font-size="9.5" font-weight="700" fill="#b45309">触发</text>
      <line x1="859" y1="214" x2="885" y2="214" stroke="#d97706" stroke-width="2" marker-end="url(#arrAmber)" />

      <!-- Bypass Open Water Arrow: Guard -> Env -->
      <path d="M 536 250 L 536 262 L 961 262 L 961 254" fill="none" stroke="#0d9488" stroke-width="1.7" stroke-dasharray="4,3" marker-end="url(#arrTeal)" />
      <rect x="665" y="253" width="166" height="14" rx="6" fill="#ecfdf5" stroke="#99f6e4" />
      <text x="748" y="263" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f766e">未触发 · 直通 a_nom</text>

      <!-- Feedback Arrow: Env -> Decision (on waypoint reached) -->
      <path d="M 961 178 L 961 84 L 930 84" fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="4,3" />
      <path d="M 961 178 L 961 32 L 109 32 L 109 44" fill="none" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#arrSlate)" />
      <rect x="935" y="72" width="104" height="32" rx="6" fill="#ffffff" stroke="#cbd5e1" />
      <text x="987" y="85" text-anchor="middle" font-size="9.5" font-weight="700" fill="#334155">到达 r ≤ 3.0m</text>
      <text x="987" y="98" text-anchor="middle" font-size="9.5" fill="#64748b">触发下轮重规划</text>
    `;
    for (const n of ONLINE_NODES) {{
      const sel = n.id === selectedNodeId ? "selected" : "";
      svg += `
        <g class="arch-node ${{sel}}" data-node-id="${{n.id}}">
          <rect class="node-box" x="${{n.x}}" y="${{n.y}}" width="${{n.w}}" height="${{n.h}}" rx="9" fill="${{n.bg}}" stroke="${{n.color}}" stroke-width="1.6" />
          <text x="${{n.x + n.w/2}}" y="${{n.y + 30}}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${{n.title}}</text>
          <text x="${{n.x + n.w/2}}" y="${{n.y + 51}}" text-anchor="middle" font-size="10.5" fill="#475569">${{n.sub}}</text>
        </g>`;
    }}
    svg += `</svg>`;
    container.innerHTML = svg;
  }} else {{
    let svg = `<svg viewBox="0 0 1058 232" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arrT" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2563eb" />
        </marker>
      </defs>
      <rect x="10" y="14" width="1038" height="204" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2" />
      <text x="26" y="39" font-size="12" font-weight="700" fill="#1e293b">CoEvoPatrol 离线三阶段协同进化训练与部署解耦流水线（严格控制变量，零在线测试泄露）</text>

      <line x1="255" y1="124" x2="290" y2="124" stroke="#2563eb" stroke-width="2.2" marker-end="url(#arrT)" />
      <line x1="530" y1="124" x2="565" y2="124" stroke="#2563eb" stroke-width="2.2" marker-end="url(#arrT)" />
      <line x1="805" y1="124" x2="840" y2="124" stroke="#d97706" stroke-width="2.2" marker-end="url(#arrT)" />

      <!-- Skip connection: Stage 1 actor_only -> Stage 3 -->
      <path d="M 142 183 L 142 204 L 687 204 L 687 187" fill="none" stroke="#0d9488" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arrT)" />
      <rect x="330" y="193" width="175" height="17" rx="8" fill="#ffffff" stroke="#99f6e4" />
      <text x="417" y="205" text-anchor="middle" font-size="10" font-weight="700" fill="#0f766e">actor_only 底座权重初始化</text>
    `;
    for (const n of TRAIN_NODES) {{
      const sel = n.id === selectedNodeId ? "selected" : "";
      svg += `
        <g class="arch-node ${{sel}}" data-node-id="${{n.id}}">
          <rect class="node-box" x="${{n.x}}" y="${{n.y}}" width="${{n.w}}" height="${{n.h}}" rx="10" fill="${{n.bg}}" stroke="${{n.color}}" stroke-width="1.8" />
          <text x="${{n.x + n.w/2}}" y="${{n.y + 38}}" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">${{n.title}}</text>
          <text x="${{n.x + n.w/2}}" y="${{n.y + 62}}" text-anchor="middle" font-size="11" font-weight="600" fill="${{n.color}}">${{n.sub}}</text>
          <text x="${{n.x + n.w/2}}" y="${{n.y + 92}}" text-anchor="middle" font-size="10.5" fill="#64748b">点击查看训练目标与实证细节</text>
        </g>`;
    }}
    svg += `</svg>`;
    container.innerHTML = svg;
  }}

  container.querySelectorAll(".arch-node").forEach(el => {{
    el.addEventListener("click", () => {{
      selectedNodeId = el.getAttribute("data-node-id");
      renderArchitectureSVG();
      renderNodeInspector();
      syncArchitectureLiveHighlight();
    }});
  }});
}}

function renderNodeInspector() {{
  const list = currentArchTab === "online" ? ONLINE_NODES : TRAIN_NODES;
  let node = list.find(n => n.id === selectedNodeId) || list[0];
  selectedNodeId = node.id;
  document.getElementById("nodeInspector").innerHTML = `
    <div>
      <span class="ni-tag" style="background:${{node.bg}};color:${{node.color}};border:1px solid ${{node.color}}44">${{node.tag}}</span>
      <h3 class="ni-title">${{node.title}}</h3>
      <p class="ni-desc">${{node.desc}}</p>
    </div>
    <div class="ni-box">
      <div class="ni-box-title">核心数学模型与准则</div>
      <div class="ni-math">${{node.math}}</div>
    </div>
    <div class="ni-box">
      <div class="ni-box-title">接口维度与关键指标</div>
      <div class="ni-io">${{node.io}}</div>
    </div>
  `;
}}

document.querySelectorAll("#archTabs .tab-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#archTabs .tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentArchTab = btn.getAttribute("data-tab");
    selectedNodeId = currentArchTab === "online" ? "cfm" : "stage3";
    renderArchitectureSVG();
    renderNodeInspector();
    syncArchitectureLiveHighlight();
  }});
}});

// =========================================================================
// 2. White-Box Simulation Engine & Canvas Renderer
// =========================================================================
let activeCaseIdx = 0;
let curStepFloat = 0.0;
let isPlaying = false;
let playSpeed = 2.0;
let lastRafTs = 0;
let hoveredCandWp = null;
let lastAutoPausedStep = -1;

const oceanCanvas = document.getElementById("oceanCanvas");
const oceanCtx = oceanCanvas.getContext("2d");
const sparkCanvas = document.getElementById("sparkCanvas");
const sparkCtx = sparkCanvas.getContext("2d");

function getCase() {{ return PAYLOAD.cases[activeCaseIdx]; }}

function getDecisionForStep(cs, stepIdx) {{
  let activeDec = cs.decisions[0] || null;
  let exactDec = null;
  for (const d of cs.decisions) {{
    if (d.step <= stepIdx) activeDec = d;
    if (d.step === stepIdx) exactDec = d;
  }}
  return {{ activeDec, exactDec }};
}}

function syncArchitectureLiveHighlight() {{
  if (currentArchTab !== "online") return;
  const cs = getCase();
  const si = Math.min(cs.steps.length - 1, Math.floor(curStepFloat));
  const st = cs.steps[si];
  const {{ exactDec }} = getDecisionForStep(cs, si);

  document.querySelectorAll("#archSvgContainer .arch-node").forEach(el => {{
    el.classList.remove("live-decision", "live-open", "live-s1", "live-s2");
    const id = el.getAttribute("data-node-id");
    if (exactDec && (id === "ctx" || id === "cfm" || id === "graph" || id === "tsp")) {{
      el.classList.add("live-decision");
    }}
    if (st.st === 0 && (id === "obs" || id === "td3" || id === "guard" || id === "env")) {{
      el.classList.add("live-open");
    }} else if (st.st === 1 && (id === "obs" || id === "td3" || id === "guard" || id === "rhmpr")) {{
      el.classList.add("live-s1");
    }} else if ((st.st === 2 || st.st === 3 || st.st === 4) && (id === "guard" || id === "rhmpr" || id === "env")) {{
      el.classList.add("live-s2");
    }}
  }});
}}

function initCasePills() {{
  const wrap = document.getElementById("casePills");
  wrap.innerHTML = PAYLOAD.cases.map((c, idx) => `
    <button class="case-pill ${{idx === activeCaseIdx ? "active" : ""}}" data-idx="${{idx}}">
      ${{c.short_tab}} <span class="pill-sub">${{c.badge}}</span>
    </button>
  `).join("");
  wrap.querySelectorAll(".case-pill").forEach(btn => {{
    btn.addEventListener("click", () => {{
      activeCaseIdx = parseInt(btn.getAttribute("data-idx"), 10);
      curStepFloat = 0;
      isPlaying = false;
      lastAutoPausedStep = -1;
      hoveredCandWp = null;
      updatePlayButton();
      initCasePills();
      renderCaseChrome();
      renderAll();
    }});
  }});
}}

function renderCaseChrome() {{
  const cs = getCase();
  const sm = cs.summary;
  const cfOk = sm.success && !sm.collision;
  const ref = cs.published_reference;
  const signed = v => `${{v >= 0 ? "+" : "−"}}${{Math.abs(v).toFixed(1)}}`;
  document.getElementById("caseStory").innerHTML = `
    <div><b>${{cs.title}}</b><br/><span>${{cs.story}}</span></div>
    <div class="case-kpis">
      <span class="case-kpi ${{cfOk ? "ok" : "amber"}}">本次重放: <b>${{cfOk ? "无撞完赛 ✓" : (sm.success ? "有撞完赛" : "未完赛")}}</b></span>
      <span class="case-kpi">航程: <b>${{sm.path_length.toFixed(1)}} m</b></span>
      <span class="case-kpi">航时: <b>${{sm.elapsed_time.toFixed(1)}} s</b></span>
      <span class="case-kpi">最小净空: <b>${{sm.min_clearance}} m</b></span>
      <span class="case-kpi">CFM 选点 / +25 罚边: <b>${{sm.decisions}} / ${{sm.penalized_edges}}</b></span>
      <span class="case-kpi amber">RH-MPR 触发 / 精修: <b>${{sm.rh_triggers}} / ${{sm.rh_interventions}}</b></span>
    </div>
    <div class="replay-reference">
      <b>正式记录 · ${{ref.device.toUpperCase()}}</b> · 种子 ${{cs.seed}} ·
      ${{ref.success ? (ref.collision ? "有撞完赛" : "无撞完赛") : "未完赛"}} ·
      ${{ref.path_length.toFixed(1)}} m / ${{ref.elapsed_time.toFixed(1)}} s。
      本次与归档的差值 ${{signed(ref.path_delta)}} m / ${{signed(ref.time_delta)}} s；
      ${{ref.same_order ? "选点和访问顺序一致" : "选点或访问顺序有差异"}}。
    </div>
  `;

  const slider = document.getElementById("timelineSlider");
  const maxStep = cs.steps.length - 1;
  slider.max = String(maxStep);
  slider.value = String(Math.floor(curStepFloat));
  document.getElementById("timeMaxText").textContent = `${{cs.steps[maxStep].t.toFixed(1)}} s (${{maxStep}} 步)`;

  // Timeline markers: Decision (Indigo) & RH-MPR intervention (Amber)
  const markers = document.getElementById("timelineMarkers");
  let mHtml = "";
  for (const d of cs.decisions) {{
    const pct = (d.step / Math.max(1, maxStep)) * 100;
    mHtml += `<div class="t-mark dec" style="left:${{pct.toFixed(2)}}%" title="CFM 选点 #${{d.dec_idx + 1}} @ t=${{d.t}}s → WP${{d.chosen + 1}}" data-step="${{d.step}}"></div>`;
  }}
  for (const rs of cs.intervention_steps) {{
    const pct = (rs / Math.max(1, maxStep)) * 100;
    const rt = cs.steps[rs] ? cs.steps[rs].t : 0;
    mHtml += `<div class="t-mark rh" style="left:${{pct.toFixed(2)}}%" title="RH-MPR 13动作扇精修 @ t=${{rt}}s (Step ${{rs}})" data-step="${{rs}}"></div>`;
  }}
  markers.innerHTML = mHtml;
  markers.querySelectorAll(".t-mark").forEach(el => {{
    el.addEventListener("click", () => {{
      const s = parseInt(el.getAttribute("data-step"), 10);
      isPlaying = false;
      updatePlayButton();
      curStepFloat = s;
      lastAutoPausedStep = s;
      renderAll();
    }});
  }});
}}

function drawStar(ctx, cx, cy, outerR, innerR, points = 5) {{
  ctx.beginPath();
  for (let i = 0; i < points * 2; i++) {{
    const r = (i % 2 === 0) ? outerR : innerR;
    const a = (i * Math.PI) / points - Math.PI / 2;
    const px = cx + Math.cos(a) * r;
    const py = cy + Math.sin(a) * r;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }}
  ctx.closePath();
}}

function drawWamv(ctx, x, y, theta, dmg, tl, tr, toPx, scalePx) {{
  const hullColor = dmg >= 1.0 ? "#94a3b8" : "#0f766e";
  const beamColor = dmg >= 1.0 ? "#7f1d1d" : (dmg >= 0.5 ? "#b45309" : "#1e293b");
  const thrColor = dmg >= 1.0 ? "#475569" : (dmg >= 0.5 ? "#ef4444" : "#f97316");
  const roleCol = {{ hull: hullColor, beam: beamColor, platform: beamColor, thruster: thrColor }};
  const visualScale = 1.45;
  const c = Math.cos(theta), s = Math.sin(theta);

  // Draw thruster exhaust plume lines proportional to T_L, T_R
  const drawPlume = (yBody, thrust) => {{
    if (Math.abs(thrust) < 35) return;
    const len = (Math.abs(thrust) / 1000.0) * 5.2 * visualScale;
    const dir = thrust >= 0 ? -1 : 1;
    const x0 = -2.6 * visualScale, x1 = x0 + dir * len;
    const p0 = toPx(x + c * x0 - s * yBody, y + s * x0 + c * yBody);
    const p1 = toPx(x + c * x1 - s * yBody, y + s * x1 + c * yBody);
    ctx.save();
    ctx.strokeStyle = thrust >= 0 ? "rgba(249,115,22,0.85)" : "rgba(59,130,246,0.85)";
    ctx.lineWidth = Math.max(2.0, 0.45 * scalePx);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.stroke();
    ctx.restore();
  }};
  drawPlume(-0.95 * visualScale, tl);
  drawPlume(0.95 * visualScale, tr);

  for (const part of WAMV_SPEC) {{
    ctx.beginPath();
    part.pts.forEach((pt, i) => {{
      const bx = pt[0] * visualScale, by = pt[1] * visualScale;
      const wx = x + c * bx - s * by;
      const wy = y + s * bx + c * by;
      const [px, py] = toPx(wx, wy);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }});
    ctx.closePath();
    ctx.fillStyle = roleCol[part.role] || "#475569";
    ctx.fill();
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = part.role === "hull" ? 1.1 : 0.7;
    ctx.stroke();
  }}
}}

function renderOceanCanvas() {{
  const cs = getCase();
  const rect = oceanCanvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const sizePx = Math.max(200, Math.floor(rect.width));
  if (oceanCanvas.width !== Math.floor(sizePx * dpr) || oceanCanvas.height !== Math.floor(sizePx * dpr)) {{
    oceanCanvas.width = Math.floor(sizePx * dpr);
    oceanCanvas.height = Math.floor(sizePx * dpr);
  }}
  const ctx = oceanCtx;
  ctx.save();
  ctx.scale(dpr, dpr);

  const pad = 26;
  const plotW = sizePx - 2 * pad;
  const scale = plotW / cs.map_w;
  const toPx = (wx, wy) => [pad + wx * scale, pad + (cs.map_h - wy) * scale];

  const maxStep = cs.steps.length - 1;
  const s0Idx = Math.min(maxStep, Math.floor(curStepFloat));
  const s1Idx = Math.min(maxStep, s0Idx + 1);
  const alpha = curStepFloat - s0Idx;
  const st0 = cs.steps[s0Idx];
  const st1 = cs.steps[s1Idx];

  const egoX = st0.x + (st1.x - st0.x) * alpha;
  const egoY = st0.y + (st1.y - st0.y) * alpha;
  let dTh = st1.th - st0.th;
  while (dTh > Math.PI) dTh -= 2 * Math.PI;
  while (dTh < -Math.PI) dTh += 2 * Math.PI;
  const egoTh = st0.th + dTh * alpha;

  const showFlow = document.getElementById("chkFlow").checked;
  const showCfm = document.getElementById("chkCfm").checked;
  const showSensor = document.getElementById("chkSensor").checked;
  const showFan = document.getElementById("chkFan").checked;

  // 1) Crisp ocean background & grid
  ctx.fillStyle = "#f4f9fd";
  ctx.fillRect(0, 0, sizePx, sizePx);
  ctx.fillStyle = "#eef6fc";
  ctx.fillRect(pad, pad, plotW, plotW);

  // Subtle coordinate grid (every 40m)
  ctx.strokeStyle = "rgba(148,163,184,0.22)";
  ctx.lineWidth = 1;
  ctx.font = "10px monospace";
  ctx.fillStyle = "#64748b";
  for (let g = 0; g <= cs.map_w; g += 40) {{
    const [gx0, gy0] = toPx(g, 0);
    const [, gy1] = toPx(g, cs.map_h);
    ctx.beginPath(); ctx.moveTo(gx0, gy0); ctx.lineTo(gx0, gy1); ctx.stroke();
    const [lx0, ly0] = toPx(0, g);
    const [lx1] = toPx(cs.map_w, g);
    ctx.beginPath(); ctx.moveTo(lx0, ly0); ctx.lineTo(lx1, ly0); ctx.stroke();
    ctx.fillText(g + "m", gx0 - 10, pad + plotW + 15);
    if (g > 0) ctx.fillText(g + "", 3, ly0 + 3);
  }}

  // 2) Background current heatmap & vectors + drifting Rankine vortices
  if (showFlow && cs.flow_frames.length > 0) {{
    const fPos = curStepFloat / cs.flow_stride;
    const f0 = Math.min(cs.flow_frames.length - 1, Math.floor(fPos));
    const f1 = Math.min(cs.flow_frames.length - 1, f0 + 1);
    const fa = fPos - f0;
    const ff0 = cs.flow_frames[f0], ff1 = cs.flow_frames[f1];

    for (let i = 0; i < cs.flow_grid_xy.length; i++) {{
      const [fx, fy] = cs.flow_grid_xy[i];
      const u = ff0[i][0] + (ff1[i][0] - ff0[i][0]) * fa;
      const v = ff0[i][1] + (ff1[i][1] - ff0[i][1]) * fa;
      const mag = Math.hypot(u, v);
      const [px, py] = toPx(fx, fy);
      // Soft speed tint tile
      const tintA = Math.min(0.20, mag * 0.085);
      ctx.fillStyle = `rgba(14, 165, 233, ${{tintA.toFixed(3)}})`;
      const cell = (plotW / 10.5);
      ctx.fillRect(px - cell * 0.5, py - cell * 0.5, cell, cell);
      // Vector arrow
      if (mag > 0.08) {{
        const alen = Math.min(18, mag * 8.5);
        const ux = (u / mag) * alen, uy = -(v / mag) * alen;
        ctx.strokeStyle = "rgba(3, 105, 161, 0.34)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(px - ux * 0.4, py - uy * 0.4);
        ctx.lineTo(px + ux * 0.6, py + uy * 0.6);
        ctx.stroke();
        const ang = Math.atan2(uy, ux);
        ctx.beginPath();
        ctx.moveTo(px + ux * 0.6, py + uy * 0.6);
        ctx.lineTo(px + ux * 0.6 - 4 * Math.cos(ang - 0.5), py + uy * 0.6 - 4 * Math.sin(ang - 0.5));
        ctx.moveTo(px + ux * 0.6, py + uy * 0.6);
        ctx.lineTo(px + ux * 0.6 - 4 * Math.cos(ang + 0.5), py + uy * 0.6 - 4 * Math.sin(ang + 0.5));
        ctx.stroke();
      }}
    }}

    // Drifting vortices
    for (let vi = 0; vi < st0.vtx.length; vi++) {{
      const v0 = st0.vtx[vi];
      const v1 = st1.vtx[vi] || v0;
      const vx = v0[0] + (v1[0] - v0[0]) * alpha;
      const vy = v0[1] + (v1[1] - v0[1]) * alpha;
      const gamma = v0[2], rc = v0[3];
      const [px, py] = toPx(vx, vy);
      const rPx = Math.max(8, rc * scale * 1.1);
      ctx.save();
      ctx.strokeStyle = gamma >= 0 ? "rgba(2,132,199,0.34)" : "rgba(124,58,237,0.32)";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.arc(px, py, rPx, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(px, py, rPx * 0.45, 0, Math.PI * 1.45); ctx.stroke();
      ctx.restore();
    }}
  }}

  // Map border
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(pad, pad, plotW, plotW);

  // 3) Static & Drifting Obstacles
  for (let oi = 0; oi < cs.obs_meta.length; oi++) {{
    const meta = cs.obs_meta[oi];
    const p0 = st0.opos[oi], p1 = st1.opos[oi] || p0;
    const ox = p0[0] + (p1[0] - p0[0]) * alpha;
    const oy = p0[1] + (p1[1] - p0[1]) * alpha;
    const [px, py] = toPx(ox, oy);
    const rPx = meta.r * scale;

    if (meta.drifting) {{
      // Subtle drift trail from t=0 to now
      if (s0Idx > 0) {{
        ctx.save();
        ctx.strokeStyle = "rgba(59,130,246,0.22)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        const stride = Math.max(1, Math.floor(s0Idx / 40));
        for (let k = 0; k <= s0Idx; k += stride) {{
          const [tx, ty] = toPx(cs.steps[k].opos[oi][0], cs.steps[k].opos[oi][1]);
          if (k === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
        }}
        ctx.lineTo(px, py);
        ctx.stroke();
        ctx.restore();
      }}
      ctx.fillStyle = "rgba(59, 130, 246, 0.24)";
      ctx.strokeStyle = "#2563eb";
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(px, py, rPx, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      // Velocity vector
      const ov = st0.ovel[oi];
      const sp = Math.hypot(ov[0], ov[1]);
      if (sp > 0.05) {{
        const [ex, ey] = toPx(ox + ov[0] * 4.0, oy + ov[1] * 4.0);
        ctx.strokeStyle = "#1d4ed8";
        ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(ex, ey); ctx.stroke();
      }}
    }} else {{
      ctx.fillStyle = "rgba(71, 85, 105, 0.36)";
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(px, py, rPx, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.strokeStyle = "rgba(51,65,85,0.25)";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(px, py, rPx * 0.6, 0, Math.PI * 2); ctx.stroke();
    }}
  }}

  // 4) Decision Layer Overlay (CFM_step0 candidates, pruned edges, planned tour & dream trajectory)
  const {{ activeDec, exactDec }} = getDecisionForStep(cs, s0Idx);
  if (showCfm && activeDec) {{
    // Planned tour polyline (remaining waypoints -> goal)
    ctx.save();
    ctx.strokeStyle = "rgba(37, 99, 235, 0.42)";
    ctx.lineWidth = 2.0;
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    const [sx, sy] = toPx(egoX, egoY);
    ctx.moveTo(sx, sy);
    for (const wpIdx of activeDec.planned_tour) {{
      if ((st0.vmask & (1 << wpIdx)) !== 0) continue;
      const wp = cs.waypoints[wpIdx];
      const [wx, wy] = toPx(wp[0], wp[1]);
      ctx.lineTo(wx, wy);
    }}
    const [gx, gy] = toPx(cs.goal[0], cs.goal[1]);
    ctx.lineTo(gx, gy);
    ctx.stroke();
    ctx.restore();

    // Candidate edges from the decision origin (stronger at exact decision step or when row hovered)
    const isDecFresh = exactDec !== null || (s0Idx - activeDec.step <= 5) || (hoveredCandWp !== null);
    const [dx0, dy0] = toPx(activeDec.ego[0], activeDec.ego[1]);
    for (const c of activeDec.candidates) {{
      const isHov = hoveredCandWp === c.wp;
      if (!isDecFresh && !c.chosen && !isHov) continue;
      const [cx, cy] = toPx(c.x, c.y);
      ctx.save();
      if (c.feasible === false) {{
        ctx.strokeStyle = isHov ? "rgba(220,38,38,0.95)" : "rgba(220,38,38,0.58)";
        ctx.lineWidth = isHov ? 2.6 : 1.5;
        ctx.setLineDash([4, 4]);
      }} else if (c.chosen) {{
        ctx.strokeStyle = "rgba(37,99,235,0.85)";
        ctx.lineWidth = isHov ? 3.2 : 2.3;
      }} else {{
        ctx.strokeStyle = isHov ? "rgba(37,99,235,0.85)" : "rgba(99,102,241,0.28)";
        ctx.lineWidth = isHov ? 2.4 : 1.2;
      }}
      ctx.beginPath(); ctx.moveTo(dx0, dy0); ctx.lineTo(cx, cy); ctx.stroke();
      ctx.restore();

      // Draw CFM generated mean dream trajectory for chosen leg or hovered candidate
      if ((c.chosen || isHov) && c.dream_traj && c.dream_traj.length >= 2) {{
        ctx.save();
        ctx.strokeStyle = c.chosen ? "rgba(124, 58, 237, 0.85)" : "rgba(124, 58, 237, 0.60)";
        ctx.lineWidth = c.chosen ? 2.6 : 2.0;
        ctx.beginPath();
        c.dream_traj.forEach((pt, idx) => {{
          const [tx, ty] = toPx(pt[0], pt[1]);
          if (idx === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
        }});
        ctx.stroke();
        ctx.restore();
      }}

      // Small score pill on infeasible edges or hovered edge during decision step
      if ((exactDec !== null && c.feasible === false) || isHov) {{
        const mx = dx0 + (cx - dx0) * 0.56, my = dy0 + (cy - dy0) * 0.56;
        const txt = c.feasible === false ? `+25 · p=${{c.p_ucb.toFixed(2)}}` : `WP${{c.wp+1}} p=${{c.p_ucb.toFixed(2)}}`;
        ctx.save();
        ctx.font = "bold 10px monospace";
        const tw = ctx.measureText(txt).width + 8;
        ctx.fillStyle = !c.feasible ? "rgba(254,242,242,0.95)" : "rgba(239,246,255,0.95)";
        ctx.strokeStyle = !c.feasible ? "#dc2626" : "#2563eb";
        ctx.lineWidth = 1;
        ctx.fillRect(mx - tw / 2, my - 8, tw, 15);
        ctx.strokeRect(mx - tw / 2, my - 8, tw, 15);
        ctx.fillStyle = !c.feasible ? "#991b1b" : "#1e40af";
        ctx.textAlign = "center";
        ctx.fillText(txt, mx, my + 3);
        ctx.restore();
      }}
    }}
  }}

  // 5) Executed USV Trajectory History (colored Teal for normal, Amber segment for RH-MPR refinement)
  if (s0Idx > 0) {{
    for (let k = 1; k <= s0Idx; k++) {{
      const pA = toPx(cs.steps[k - 1].x, cs.steps[k - 1].y);
      const pB = toPx(cs.steps[k].x, cs.steps[k].y);
      ctx.strokeStyle = cs.steps[k - 1].st === 2 ? "#d97706" : "#0d9488";
      ctx.lineWidth = cs.steps[k - 1].st === 2 ? 3.2 : 2.1;
      ctx.beginPath(); ctx.moveTo(pA[0], pA[1]); ctx.lineTo(pB[0], pB[1]); ctx.stroke();
    }}
    const pLast = toPx(cs.steps[s0Idx].x, cs.steps[s0Idx].y);
    const pNow = toPx(egoX, egoY);
    ctx.strokeStyle = st0.st === 2 ? "#d97706" : "#0d9488";
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(pLast[0], pLast[1]); ctx.lineTo(pNow[0], pNow[1]); ctx.stroke();
  }}

  // 6) Waypoints & Base/Goal (strictly per AGENTS.md: green 5-point star + green dashed r=3.0m circle)
  const [bpx, bpy] = toPx(cs.goal[0], cs.goal[1]);
  ctx.save();
  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.arc(bpx, bpy, cs.visit_r * scale, 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#047857";
  drawStar(ctx, bpx, bpy, 7.5, 3.4, 5);
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 0.9;
  ctx.stroke();
  ctx.font = "bold 10.5px sans-serif";
  ctx.fillStyle = "#065f46";
  ctx.fillText("基地", bpx + 9, bpy - 6);
  ctx.restore();

  for (let wi = 0; wi < cs.waypoints.length; wi++) {{
    const wp = cs.waypoints[wi];
    const [wpx, wpy] = toPx(wp[0], wp[1]);
    const visited = (st0.vmask & (1 << wi)) !== 0;
    const isTarget = st0.tgt === wi;
    ctx.save();
    // Arrival circle r = 3.0m
    ctx.strokeStyle = visited ? "rgba(16,185,129,0.28)" : (isTarget ? "#059669" : "rgba(16,185,129,0.78)");
    ctx.lineWidth = isTarget ? 2.0 : 1.2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.arc(wpx, wpy, cs.visit_r * scale, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]);
    if (isTarget && !visited) {{
      ctx.strokeStyle = "rgba(37, 99, 235, 0.45)";
      ctx.lineWidth = 2.0;
      ctx.beginPath(); ctx.arc(wpx, wpy, (cs.visit_r + 2.4) * scale, 0, Math.PI * 2); ctx.stroke();
    }}
    // Green 5-point star center
    drawStar(ctx, wpx, wpy, isTarget ? 7.2 : 5.8, isTarget ? 3.2 : 2.6, 5);
    ctx.fillStyle = visited ? "rgba(16,185,129,0.35)" : "#10b981";
    ctx.fill();
    ctx.strokeStyle = visited ? "#6ee7b7" : "#065f46";
    ctx.lineWidth = 0.8;
    ctx.stroke();
    ctx.font = isTarget ? "bold 11px monospace" : "10px monospace";
    ctx.fillStyle = visited ? "#94a3b8" : (isTarget ? "#1d4ed8" : "#0f172a");
    ctx.fillText(`W${{wi + 1}}${{visited ? "✓" : ""}}`, wpx + 8, wpy + 4);
    ctx.restore();
  }}

  // 7) Control Layer: 20m Local Sensor Circle + Top-5 Noisy Sensed Obstacles
  const [epx, epy] = toPx(egoX, egoY);
  if (showSensor) {{
    ctx.save();
    ctx.fillStyle = "rgba(13, 148, 136, 0.05)";
    ctx.strokeStyle = "rgba(13, 148, 136, 0.45)";
    ctx.lineWidth = 1.3;
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.arc(epx, epy, cs.sensor_r * scale, 0, Math.PI * 2); ctx.stroke();
    ctx.fill();
    ctx.setLineDash([]);

    for (const so of st0.sobs) {{
      const [spx, spy] = toPx(so[0], so[1]);
      // Sighting ray
      ctx.strokeStyle = "rgba(13, 148, 136, 0.30)";
      ctx.lineWidth = 1.0;
      ctx.setLineDash([2, 3]);
      ctx.beginPath(); ctx.moveTo(epx, epy); ctx.lineTo(spx, spy); ctx.stroke();
      ctx.setLineDash([]);
      // Perceived noisy obstacle ring (r_obs)
      ctx.strokeStyle = "#0d9488";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(spx, spy, so[2] * scale, 0, Math.PI * 2); ctx.stroke();
    }}
    ctx.restore();
  }}

  // 8) Control Layer: RH-MPR Rollout Fan (Stage 1 nominal safe tube OR Stage 2 13-action fan!)
  const fan = cs.rh_fans[String(s0Idx)];
  if (showFan && fan) {{
    ctx.save();
    if (fan.stage === 2) {{
      // Draw non-selected candidates first
      for (const c of fan.cands) {{
        if (c.id === fan.selected_id || c.id === 0) continue;
        ctx.strokeStyle = c.tier === 0 ? "rgba(5,150,105,0.42)" : (c.tier === 1 ? "rgba(217,119,6,0.45)" : "rgba(220,38,38,0.28)");
        ctx.lineWidth = 1.35;
        ctx.beginPath();
        c.pts.forEach((p, idx) => {{
          const [tx, ty] = toPx(p[0], p[1]);
          if (idx === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
        }});
        ctx.stroke();
      }}
      // Candidate 0 (rejected unsafe nominal action): dashed crimson with X at end
      const c0 = fan.cands[0];
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 2.3;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      c0.pts.forEach((p, idx) => {{
        const [tx, ty] = toPx(p[0], p[1]);
        if (idx === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
      }});
      ctx.stroke();
      ctx.setLineDash([]);
      const end0 = c0.pts[c0.pts.length - 1];
      const [ex0, ey0] = toPx(end0[0], end0[1]);
      ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(ex0 - 4, ey0 - 4); ctx.lineTo(ex0 + 4, ey0 + 4);
      ctx.moveTo(ex0 + 4, ey0 - 4); ctx.lineTo(ex0 - 4, ey0 + 4);
      ctx.stroke();

      // Selected refined trajectory: bold glowing amber-orange
      const cSel = fan.cands[fan.selected_id];
      if (cSel) {{
        ctx.strokeStyle = "#d97706";
        ctx.lineWidth = 3.4;
        ctx.beginPath();
        cSel.pts.forEach((p, idx) => {{
          const [tx, ty] = toPx(p[0], p[1]);
          if (idx === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
        }});
        ctx.stroke();
        const endS = cSel.pts[cSel.pts.length - 1];
        const [exs, eys] = toPx(endS[0], endS[1]);
        ctx.fillStyle = "#d97706";
        ctx.beginPath(); ctx.arc(exs, eys, 4.2, 0, Math.PI * 2); ctx.fill();
      }}
    }} else if (fan.stage === 1 && fan.cands[0]) {{
      // Stage 1 nominal verified safe trajectory (emerald)
      ctx.strokeStyle = "rgba(5, 150, 105, 0.85)";
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      fan.cands[0].pts.forEach((p, idx) => {{
        const [tx, ty] = toPx(p[0], p[1]);
        if (idx === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
      }});
      ctx.stroke();
    }}
    ctx.restore();
  }}

  // 9) WAM-V 16 Twin-Hull Catamaran
  drawWamv(ctx, egoX, egoY, egoTh, st0.dmg, st0.tl, st0.tr, toPx, scale);

  // Subtle top-left HUD pill on canvas
  ctx.save();
  const hudTxt = `t = ${{st0.t.toFixed(1)}}s  |  目标: ${{st0.tgt >= 0 ? "W" + (st0.tgt + 1) : "返航基地"}}  |  净空: ${{st0.clr.toFixed(2)}}m`;
  ctx.font = "bold 11.5px monospace";
  const hw = ctx.measureText(hudTxt).width + 18;
  ctx.fillStyle = "rgba(255,255,255,0.92)";
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1;
  ctx.fillRect(pad + 8, pad + 8, hw, 24);
  ctx.strokeRect(pad + 8, pad + 8, hw, 24);
  ctx.fillStyle = "#0f172a";
  ctx.fillText(hudTxt, pad + 17, pad + 24);
  ctx.restore();

  ctx.restore();
}}

function renderInspectorPanels() {{
  const cs = getCase();
  const si = Math.min(cs.steps.length - 1, Math.floor(curStepFloat));
  const st = cs.steps[si];
  const {{ activeDec, exactDec }} = getDecisionForStep(cs, si);
  const fan = cs.rh_fans[String(si)];

  // 1) Live Mode Banner
  const banner = document.getElementById("modeBanner");
  let cls = "mode-open", title = "底层控制 · coevo_ecs 开阔水域直通", badge = "OPEN WATER",
      desc = "当前 20m 局部感知圈内无紧迫碰撞风险，RH-MPR 保持零干预，直接执行 coevo_ecs 标称双桨推力增量。";
  if (exactDec) {{
    cls = "mode-decision";
    title = `高层决策时刻 · CFM_step0 闭环选点 → W${{exactDec.chosen + 1}}`;
    badge = `DECISION #${{exactDec.dec_idx + 1}} · ${{exactDec.planning_ms}}ms`;
    desc = ` ${{exactDec.n_remaining === 1 ? "仅剩一个未访点，直接选为下一目标。" : `求解非对称 Open-TSP，${{exactDec.n_infeasible}} 条首跳边触发 +25 罚项。`}}`;
  }} else if (st.st === 2) {{
    cls = "mode-s2";
    title = "底层控制 · RH-MPR 阶段 2 13 动作扇精修介入";
    badge = "RH-MPR STAGE 2";
    desc = `标称动作前推 2.0s 存在碰撞或低净空风险（${{fan ? fan.reason : ""}}）→ 并行推演 13 候选动作并按 3 层安全优先替换为「${{fan ? fan.cands[fan.selected_id].label : ""}}」。`;
  }} else if (st.st === 3 || st.st === 4) {{
    cls = "mode-s1";
    title = st.st === 3 ? "底层控制 · 超时回退标称动作" : "底层控制 · 候选比较后保持标称动作";
    badge = st.st === 3 ? "TIMEOUT FALLBACK" : "RH-MPR STAGE 2";
    desc = st.st === 3 ? "预测超过本机 8 ms 接受阈值，执行标称动作。" : "标称预测未达阶段 1 阈值；阶段 2 比较 13 个候选后仍选用标称动作。";
  }} else if (st.st === 1) {{
    cls = "mode-s1";
    title = "底层控制 · RH-MPR 阶段 1 核验通过（零干预）";
    badge = "RH-MPR STAGE 1 SAFE";
    desc = `近场守卫触发（${{fan ? fan.reason : ""}}），3-DOF 前推标称动作 2.0s 最小净空 ${{fan ? fan.cands[0].min_clr.toFixed(2) : ""}}m ≥ 1.2m，安全放行 coevo_ecs。`;
  }}
  banner.className = `mode-banner ${{cls}}`;

  let nVisited = 0;
  for (let i = 0; i < cs.waypoints.length; i++) if ((st.vmask & (1 << i)) !== 0) nVisited++;
  banner.innerHTML = `
    <div class="mb-top">
      <div class="mb-title">${{title}}</div>
      <span class="mb-badge">${{badge}}</span>
    </div>
    <div class="mb-desc">${{desc}}</div>
    <div class="telem-grid">
      <div class="telem-cell"><div class="telem-k">时间 t</div><div class="telem-v">${{st.t.toFixed(1)}}s</div></div>
      <div class="telem-cell"><div class="telem-k">已访进度</div><div class="telem-v">${{nVisited}}/${{cs.waypoints.length}}</div></div>
      <div class="telem-cell"><div class="telem-k">对地航速</div><div class="telem-v">${{st.v.toFixed(2)}}m/s</div></div>
      <div class="telem-cell"><div class="telem-k">最小净空</div><div class="telem-v" style="color:${{st.clr < 2.0 ? "var(--amber)" : "var(--emerald)"}}">${{st.clr.toFixed(2)}}m</div></div>
      <div class="telem-cell"><div class="telem-k">船体损耗 D</div><div class="telem-v">${{st.dmg.toFixed(3)}}</div></div>
    </div>
  `;

  // 2) Decision Panel (CFM_step0 candidate scoring table)
  if (activeDec) {{
    document.getElementById("decMetaText").textContent =
      `决策 #${{activeDec.dec_idx + 1}} @ t=${{activeDec.t.toFixed(1)}}s · ${{activeDec.planning_ms.toFixed(1)}}ms · +25 罚边 ${{activeDec.n_infeasible}}`;
    const tbody = document.getElementById("decTableBody");
    tbody.innerHTML = activeDec.candidates.map(c => {{
      const rCls = c.chosen ? "cand-row row-chosen" : (c.feasible === false ? "cand-row row-infeas" : "cand-row");
      const pill = c.chosen
        ? `<span class="status-pill sp-chosen">✓ 选中${{c.feasible === false ? " · +25" : ""}}</span>`
        : (c.feasible === false ? `<span class="status-pill sp-infeas">+25 罚项</span>` : `<span class="status-pill sp-feas">未触发罚项</span>`);
      return `<tr class="${{rCls}}" data-wp="${{c.wp}}">
        <td>W${{c.wp + 1}}</td>
        <td>${{c.dist.toFixed(1)}}</td>
        <td>${{c.p_ucb.toFixed(3)}}</td>
        <td>${{c.dmg_ucb.toFixed(3)}}</td>
        <td>${{c.edge_cost === null ? "—" : c.edge_cost.toFixed(2)}}</td>
        <td>${{pill}}</td>
      </tr>`;
    }}).join("");
    tbody.querySelectorAll("tr.cand-row").forEach(tr => {{
      const wp = parseInt(tr.getAttribute("data-wp"), 10);
      tr.addEventListener("mouseenter", () => {{ hoveredCandWp = wp; renderOceanCanvas(); }});
      tr.addEventListener("mouseleave", () => {{ hoveredCandWp = null; renderOceanCanvas(); }});
    }});
    const seqStr = activeDec.planned_tour.map(w => `W${{w + 1}}`).join(" → ") + " → 基地";
    document.getElementById("tourSeqText").textContent = `当前计划游程：${{seqStr}}`;
  }}

  // 3) Control Panel (coevo_ecs nominal vs RH-MPR refined thrust + 13-action fan table)
  const makeBar = (val, color) => {{
    const pct = Math.min(50, Math.abs(val) * 50);
    const left = val >= 0 ? 50 : 50 - pct;
    return `<div class="bar-track"><div class="bar-mid"></div><div class="bar-fill" style="left:${{left.toFixed(1)}}%;width:${{pct.toFixed(1)}}%;background:${{color}}"></div></div>`;
  }};
  const refined = st.st === 2;
  document.getElementById("ctrlMetaText").textContent = refined
    ? "RH-MPR 精修介入"
    : ({{1: "RH-MPR 阶段1核验通过", 3: "超时回退", 4: "阶段2 保持标称"}}[st.st] || "coevo_ecs 直通");
  document.getElementById("thrGrid").innerHTML = `
    <div class="thr-box">
      <div class="thr-hd"><span>左舷推力增量 ΔT<sub>L</sub></span><span style="font-family:var(--mono);color:var(--ink-3)">当前 ${{st.tl.toFixed(0)}}N</span></div>
      <div class="bar-row"><span class="bar-lbl">标称 a<sub>nom</sub></span>${{makeBar(st.anom[0], "#0d9488")}}<span class="bar-val">${{st.anom[0] >= 0 ? "+" : ""}}${{st.anom[0].toFixed(2)}}</span></div>
      <div class="bar-row"><span class="bar-lbl">执行 a<sub>exec</sub></span>${{makeBar(st.aexec[0], refined ? "#d97706" : "#2563eb")}}<span class="bar-val">${{st.aexec[0] >= 0 ? "+" : ""}}${{st.aexec[0].toFixed(2)}}</span></div>
    </div>
    <div class="thr-box">
      <div class="thr-hd"><span>右舷推力增量 ΔT<sub>R</sub></span><span style="font-family:var(--mono);color:var(--ink-3)">当前 ${{st.tr.toFixed(0)}}N</span></div>
      <div class="bar-row"><span class="bar-lbl">标称 a<sub>nom</sub></span>${{makeBar(st.anom[1], "#0d9488")}}<span class="bar-val">${{st.anom[1] >= 0 ? "+" : ""}}${{st.anom[1].toFixed(2)}}</span></div>
      <div class="bar-row"><span class="bar-lbl">执行 a<sub>exec</sub></span>${{makeBar(st.aexec[1], refined ? "#d97706" : "#2563eb")}}<span class="bar-val">${{st.aexec[1] >= 0 ? "+" : ""}}${{st.aexec[1].toFixed(2)}}</span></div>
    </div>
  `;

  const rhLine = document.getElementById("rhStatusLine");
  const rhWrap = document.getElementById("rhFanWrap");
  if (!fan) {{
    rhLine.innerHTML = `20m 局部感知到 <b>${{st.sobs.length}}</b> 个障碍 · 触发守卫未激活，<b>coevo_ecs</b> 标称指令直通执行。`;
    rhWrap.style.display = "none";
  }} else if (fan.stage === 1) {{
    rhLine.innerHTML = `触发原因：${{fan.reason}} → <b>阶段 1</b> 前推 2.0s 最小净空 <b style="color:var(--emerald)">${{fan.cands[0].min_clr.toFixed(2)}}m ≥ 1.2m</b>，零干预放行标称动作。`;
    rhWrap.style.display = "none";
  }} else if (fan.stage === 2 || fan.stage === 4) {{
    const cSel = fan.cands[fan.selected_id];
    const c0 = fan.cands[0];
    rhLine.innerHTML = `触发原因：${{fan.reason}} → 标称动作 2s 净空 <b style="color:var(--rose)">${{c0.min_clr.toFixed(2)}}m${{c0.coll ? " (碰撞!)" : ""}}</b> → 选中 <b style="color:var(--amber)">${{cSel.label}}</b>（净空 <b>${{cSel.min_clr.toFixed(2)}}m</b>）。`;
    rhWrap.style.display = "block";
    // Sort: selected first, then nominal #0, then rest by tier & min_clr desc
    const sorted = [...fan.cands].sort((a, b) => {{
      if (a.id === fan.selected_id) return -1;
      if (b.id === fan.selected_id) return 1;
      if (a.id === 0) return -1;
      if (b.id === 0) return 1;
      if (a.tier !== b.tier) return a.tier - b.tier;
      return b.min_clr - a.min_clr;
    }});
    document.getElementById("rhFanBody").innerHTML = sorted.map(c => {{
      const isSel = c.id === fan.selected_id;
      const isNom = c.id === 0;
      const tBadge = c.tier === 0 ? `<span class="status-pill sp-t0">Tier 0 安全</span>`
                   : (c.tier === 1 ? `<span class="status-pill sp-t1">Tier 1 低净空</span>`
                   : `<span class="status-pill sp-t2">Tier 2 危险</span>`);
      const rCls = isSel ? "row-chosen" : (isNom ? "row-infeas" : "");
      return `<tr class="${{rCls}}">
        <td>${{isSel ? "★ " : ""}}${{c.label}}</td>
        <td>${{tBadge}}</td>
        <td>${{c.min_clr.toFixed(2)}}m</td>
        <td>${{c.coll ? "撞" : "无"}}</td>
        <td>${{c.dev.toFixed(2)}}</td>
      </tr>`;
    }}).join("");
  }} else {{
    rhLine.innerHTML = `触发后超过 8.0ms 接受阈值，回退至标称动作。`;
    rhWrap.style.display = "none";
  }}

  // Timeline readout
  document.getElementById("timelineSlider").value = String(si);
  document.getElementById("timeNowText").textContent = `t = ${{st.t.toFixed(1)}} s (Step ${{si}})`;
}}

function renderSparklines() {{
  const cs = getCase();
  const rect = sparkCanvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(180, Math.floor(rect.width));
  const H = 170;
  if (sparkCanvas.width !== Math.floor(W * dpr) || sparkCanvas.height !== Math.floor(H * dpr)) {{
    sparkCanvas.width = Math.floor(W * dpr);
    sparkCanvas.height = Math.floor(H * dpr);
  }}
  const ctx = sparkCtx;
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const N = cs.steps.length;
  const padL = 34, padR = 8, padT = 8;
  const pw = W - padL - padR;
  const toX = i => padL + (i / Math.max(1, N - 1)) * pw;

  // Track 1 (top half): Min Clearance (0..18m)
  const t1Top = padT, t1H = 48;
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(padL, t1Top, pw, t1H);
  const yClr = v => t1Top + t1H - (Math.min(18, Math.max(0, v)) / 18) * t1H;
  // Threshold lines: 7.5m trigger & 1.2m safe
  ctx.strokeStyle = "rgba(217,119,6,0.55)"; ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(padL, yClr(7.5)); ctx.lineTo(padL + pw, yClr(7.5)); ctx.stroke();
  ctx.strokeStyle = "rgba(220,38,38,0.65)";
  ctx.beginPath(); ctx.moveTo(padL, yClr(1.2)); ctx.lineTo(padL + pw, yClr(1.2)); ctx.stroke();
  ctx.setLineDash([]);
  // Clearance curve
  ctx.strokeStyle = "#0d9488"; ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i < N; i++) {{
    const x = toX(i), y = yClr(cs.steps[i].clr);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();
  ctx.font = "9.5px monospace"; ctx.fillStyle = "#475569";
  ctx.fillText("净空", 2, t1Top + 12);
  ctx.fillText("18m", 2, t1Top + 24);
  ctx.fillText("0m", 6, t1Top + t1H);

  // Track 2 (bottom half): Dual Thrusters T_L / T_R (-1000..1000 N)
  const t2Top = t1Top + t1H + 10, t2H = 44;
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(padL, t2Top, pw, t2H);
  const yThr = v => t2Top + t2H * 0.5 - (Math.max(-1000, Math.min(1000, v)) / 1000) * (t2H * 0.46);
  ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(padL, t2Top + t2H * 0.5); ctx.lineTo(padL + pw, t2Top + t2H * 0.5); ctx.stroke();
  // T_L (indigo) & T_R (amber)
  ctx.strokeStyle = "#2563eb"; ctx.lineWidth = 1.2;
  ctx.beginPath();
  for (let i = 0; i < N; i++) {{ const x = toX(i), y = yThr(cs.steps[i].tl); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }}
  ctx.stroke();
  ctx.strokeStyle = "#f97316"; ctx.lineWidth = 1.2;
  ctx.beginPath();
  for (let i = 0; i < N; i++) {{ const x = toX(i), y = yThr(cs.steps[i].tr); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }}
  ctx.stroke();
  ctx.fillStyle = "#2563eb"; ctx.fillText("T_L", 4, t2Top + 13);
  ctx.fillStyle = "#f97316"; ctx.fillText("T_R", 4, t2Top + 26);

  // 航速和损耗各按自己的纵轴比例绘制。
  const t3Top = t2Top + t2H + 10, t3H = 42;
  const speeds = cs.steps.map(s => s.v);
  const maxSpeed = Math.max(1, Math.ceil(Math.max(...speeds)));
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(padL, t3Top, pw, t3H);
  for (const [values, max, color] of [
    [speeds, maxSpeed, "#0369a1"],
    [cs.steps.map(s => s.dmg), 1, "#be123c"],
  ]) {{
    ctx.strokeStyle = color;
    ctx.beginPath();
    values.forEach((value, i) => {{
      const y = t3Top + t3H * (1 - Math.max(0, Math.min(1, value / max)));
      if (i === 0) ctx.moveTo(toX(i), y); else ctx.lineTo(toX(i), y);
    }});
    ctx.stroke();
  }}
  ctx.fillStyle = "#0369a1"; ctx.fillText("航速", 3, t3Top + 11);
  ctx.fillText(`${{maxSpeed}}m/s`, 3, t3Top + 23);
  ctx.fillStyle = "#be123c"; ctx.fillText("D 0–1", 3, t3Top + 38);

  // Event ticks on sparkline
  for (const rs of cs.intervention_steps) {{
    const x = toX(rs);
    ctx.fillStyle = "rgba(217,119,6,0.22)";
    ctx.fillRect(x - 1.5, t1Top, 3, t3Top + t3H - t1Top);
  }}
  // Playhead cursor
  const cx = toX(Math.min(N - 1, curStepFloat));
  ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.moveTo(cx, t1Top); ctx.lineTo(cx, t3Top + t3H); ctx.stroke();
  ctx.restore();
}}

function renderAll() {{
  renderOceanCanvas();
  renderInspectorPanels();
  renderSparklines();
  syncArchitectureLiveHighlight();
}}

function updatePlayButton() {{
  const btn = document.getElementById("btnPlay");
  btn.textContent = isPlaying ? "⏸ 暂停" : "▶ 播放";
}}

function jumpToEvent(list, dir) {{
  if (!list || list.length === 0) return;
  const cur = Math.floor(curStepFloat);
  let target = list[0];
  if (dir > 0) {{
    const next = list.find(s => s > cur);
    target = next !== undefined ? next : list[0];
  }} else {{
    const prevs = list.filter(s => s < cur);
    target = prevs.length > 0 ? prevs[prevs.length - 1] : list[list.length - 1];
  }}
  isPlaying = false;
  updatePlayButton();
  curStepFloat = target;
  lastAutoPausedStep = target;
  renderAll();
}}

// Playback loop (1x = real-time 2 control steps/sec since dt = 0.5s)
function rafLoop(ts) {{
  if (!lastRafTs) lastRafTs = ts;
  const dtSec = Math.min(0.08, (ts - lastRafTs) / 1000.0);
  lastRafTs = ts;
  if (isPlaying) {{
    const cs = getCase();
    const prevInt = Math.floor(curStepFloat);
    curStepFloat += dtSec * 2.0 * playSpeed;
    const maxS = cs.steps.length - 1;
    if (curStepFloat >= maxS) {{
      curStepFloat = maxS;
      isPlaying = false;
      updatePlayButton();
    }} else if (document.getElementById("chkAutoPause").checked) {{
      const nowInt = Math.floor(curStepFloat);
      if (nowInt > prevInt) {{
        const decSteps = new Set(cs.decisions.map(d => d.step));
        const rhSteps = new Set(cs.intervention_steps);
        for (let s = prevInt + 1; s <= nowInt; s++) {{
          if ((decSteps.has(s) || rhSteps.has(s)) && s !== lastAutoPausedStep) {{
            curStepFloat = s;
            lastAutoPausedStep = s;
            isPlaying = false;
            updatePlayButton();
            break;
          }}
        }}
      }}
    }}
    renderAll();
  }}
  requestAnimationFrame(rafLoop);
}}

// Controls Wiring
document.getElementById("btnPlay").addEventListener("click", () => {{
  const cs = getCase();
  if (curStepFloat >= cs.steps.length - 1) curStepFloat = 0;
  isPlaying = !isPlaying;
  updatePlayButton();
}});
document.getElementById("btnReset").addEventListener("click", () => {{
  isPlaying = false; updatePlayButton(); curStepFloat = 0; lastAutoPausedStep = -1; renderAll();
}});
document.getElementById("btnPrevStep").addEventListener("click", () => {{
  isPlaying = false; updatePlayButton();
  curStepFloat = Math.max(0, Math.floor(curStepFloat) - 1); renderAll();
}});
document.getElementById("btnNextStep").addEventListener("click", () => {{
  const cs = getCase();
  isPlaying = false; updatePlayButton();
  curStepFloat = Math.min(cs.steps.length - 1, Math.floor(curStepFloat) + 1); renderAll();
}});
document.getElementById("btnPrevDec").addEventListener("click", () => jumpToEvent(getCase().decisions.map(d => d.step), -1));
document.getElementById("btnNextDec").addEventListener("click", () => jumpToEvent(getCase().decisions.map(d => d.step), +1));
document.getElementById("btnPrevRh").addEventListener("click", () => jumpToEvent(getCase().intervention_steps, -1));
document.getElementById("btnNextRh").addEventListener("click", () => jumpToEvent(getCase().intervention_steps, +1));
document.getElementById("timelineSlider").addEventListener("input", e => {{
  isPlaying = false; updatePlayButton();
  curStepFloat = parseInt(e.target.value, 10); renderAll();
}});
document.querySelectorAll("#speedBtns button").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#speedBtns button").forEach(b => b.classList.remove("active-spd"));
    btn.classList.add("active-spd");
    playSpeed = parseFloat(btn.getAttribute("data-spd"));
  }});
}});
["chkFlow", "chkCfm", "chkSensor", "chkFan"].forEach(id => {{
  document.getElementById(id).addEventListener("change", renderOceanCanvas);
}});
document.addEventListener("keydown", e => {{
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  if (e.code === "Space") {{ e.preventDefault(); document.getElementById("btnPlay").click(); }}
  else if (e.code === "ArrowRight") {{ e.preventDefault(); document.getElementById("btnNextStep").click(); }}
  else if (e.code === "ArrowLeft") {{ e.preventDefault(); document.getElementById("btnPrevStep").click(); }}
  else if (e.key === "d" || e.key === "D") {{ e.preventDefault(); document.getElementById("btnNextDec").click(); }}
  else if (e.key === "r" || e.key === "R") {{ e.preventDefault(); document.getElementById("btnNextRh").click(); }}
}});
window.addEventListener("resize", () => {{ renderOceanCanvas(); renderSparklines(); }});

// =========================================================================
// 3. Audited Phase 3B Executive Strip
// =========================================================================
function renderPhase3BStrip() {{
  const p = PAYLOAD.phase3b;
  document.getElementById("p3bSubtitle").textContent =
    `程序化读取自经独立审计的 Phase 3B 确认报告（报告 SHA256 ${{p.report_sha8}}… · 清单 ${{p.manifest_sha8}}… · 320 未见 IID + 10 连续轨）`;
  document.getElementById("p3bGrid").innerHTML = `
    <div class="kpi-card accent-indigo">
      <div class="kpi-label">未见确认集无碰撞成功率 (CF-SR)</div>
      <div class="kpi-big">${{p.s0_cf_sr_pct.toFixed(2)}}%</div>
      <div class="kpi-detail">
        主种子 <b>${{p.s0_cf_n}}/${{p.s0_n}}</b>（SR ${{p.s0_sr_pct.toFixed(2)}}%，均损 ${{p.s0_dmg}}），3 种子均值 <b>${{p.ms_cf_sr_mean_pct.toFixed(2)}} ± ${{p.ms_cf_sr_sd_pct.toFixed(2)}}%</b>；
        N=10/12/15 零样本扩维 <b>${{p.scale_cf}}/${{p.scale_n}} （${{(p.scale_cf / p.scale_n * 100).toFixed(1)}}%）</b>，连续轨 <b>${{p.s0_cont_cf_sr_pct.toFixed(2)}}%</b>。
      </div>
    </div>
    <div class="kpi-card accent-emerald">
      <div class="kpi-label">三大原生外部基线确证增益 (FWER≤0.05)</div>
      <div class="kpi-big">+${{p.sff_gain_pp}} ~ +${{p.lkh_gain_pp}} pp</div>
      <div class="kpi-detail">
        相对原生 <b>SFF* (+${{p.sff_gain_pp}} pp)</b>、<b>NAR4TSP (+${{p.nar_gain_pp}} pp)</b>、<b>LKH-3 (+${{p.lkh_gain_pp}} pp)</b> 
        三项中 ${{p.external_positive}} 项确认正向，${{p.external_practical}} 项达到 +3 pp 实践门槛。SFF* 的同步区间为 [${{p.sff_ci_pp.join(', ')}}] pp，共同无撞航程仍长 +${{p.sff_both_cf_dpl}} m。
      </div>
    </div>
    <div class="kpi-card accent-amber">
      <div class="kpi-label">RH-MPR 短时域预测精修消融增益</div>
      <div class="kpi-big">+${{p.rh_gain_s0_pp.toFixed(2)}} pp</div>
      <div class="kpi-detail">
        seed 0 配对 <b>${{p.rh_wins}} 胜 / ${{p.rh_losses}} 负</b>，3 种子均值 <b>+${{p.rh_gain_3s_mean_pp}} ± ${{p.rh_gain_3s_sd_pp}} pp</b>；
        每控制步均摊仅 <b>${{p.rh_step_ms}} ms</b>（触发均时 ${{p.rh_trig_ms}} ms），严格 20m 局部因果感知。
      </div>
    </div>
    <div class="kpi-card accent-teal">
      <div class="kpi-label">决策–控制协同微调增益 (coevo_ecs vs nn_ecs)</div>
      <div class="kpi-big">${{p.coevo_3s_dpl}} m</div>
      <div class="kpi-detail">
        同用 CFM<sub>step0</sub> + RH-MPR 时，<b>3/3 种子共同成功航程更短</b>，平均缩短 <b>${{Math.abs(p.coevo_3s_dpl)}} m</b>（seed 0 达 <b>${{p.coevo_s0_dpl}} m</b>，
        对称 1M 终态权重亦缩短 <b>${{Math.abs(p.coevo_lat_dpl)}} m</b>），含动作精修的合计耗时 <b>${{p.total_ep_ms}} ms/航次</b>（规划 ${{p.plan_ep_ms}} + 精修 ${{p.rh_ep_ms}} ms）。
      </div>
    </div>
  `;
}}

// Boot
renderArchitectureSVG();
renderNodeInspector();
initCasePills();
renderCaseChrome();
renderPhase3BStrip();
renderAll();
requestAnimationFrame(rafLoop);
</script>
</body>
</html>
"""
    return html


def _checked_sha256(path: Path, expected: str) -> str:
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA256 不一致：{path}")
    return actual


def _compare_published_episode(
    replay: dict[str, Any], published: dict[str, Any], device: str
) -> dict[str, Any]:
    """并列归档和重放摘要，不将本机重跑轨迹当作原始确认轨迹。"""
    if replay["seed"] != published["seed"] or replay["case_id"] != published["case_id"]:
        raise ValueError("场景与正式记录的 (case_id, seed) 不一致")
    summary = replay["summary"]
    chosen = [d["chosen"] for d in replay["decisions"]]
    reference_chosen = [d["chosen"] for d in published["decision"]["trace"] if "chosen" in d]
    same_outcome = all(summary[k] == published[k] for k in ("success", "collision", "collision_steps", "paralyzed"))
    same_order = summary["visit_order"] == published["visit_order"] and chosen == reference_chosen
    path_delta = summary["path_length"] - published["path_length"]
    time_delta = summary["elapsed_time"] - published["elapsed_time"]
    return {
        "device": device,
        "success": published["success"],
        "collision": published["collision"],
        "path_length": published["path_length"],
        "elapsed_time": published["elapsed_time"],
        "same_outcome": same_outcome,
        "same_order": same_order,
        "path_delta": path_delta,
        "time_delta": time_delta,
        "summary_match": same_outcome and same_order and abs(path_delta) < 0.01 and abs(time_delta) < 0.01,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 CoEvoPatrol 双层决策与控制的离线交互式 HTML5")
    parser.add_argument("--phase3b-root", type=Path, default=DEFAULT_PHASE3B_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_HTML)
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda")
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = str(resolve_device(args.device))
    p3b_root = project_path(args.phase3b_root)
    manifest_path = p3b_root / "phase3b_confirmation_manifest.json"
    report_path = p3b_root / "phase3b_confirmation_report.json"
    report_sha = _checked_sha256(report_path, report_path.with_suffix(".sha256").read_text().split()[0])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    _checked_sha256(manifest_path, report["manifest_sha256"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    p3b_strip = _extract_audited_phase3b_strip(report)
    p3b_strip["report_sha8"] = report_sha[:8]

    suite_path = project_path(manifest["iid_confirm_320"]["path"])
    _checked_sha256(suite_path, manifest["iid_confirm_320"]["sha256"])
    suite_obj = json.loads(suite_path.read_text(encoding="utf-8"))
    for key in ("cfm_step0", "p3a_coevo_ecs_s0_best"):
        item = manifest["checkpoints"][key]
        _checked_sha256(project_path(item["path"]), item["sha256"])

    record_path = p3b_root / "published_arms" / PUBLISHED_ARM / "iid_confirm_320" / "episodes.json"
    published = json.loads(record_path.read_text(encoding="utf-8"))
    staging_dir = p3b_root / ".blind_staging" / PUBLISHED_ARM
    stage_meta = json.loads((staging_dir / "staging_meta.json").read_text(encoding="utf-8"))
    staged_path = staging_dir / "iid_confirm_320" / "staged_records.json"
    _checked_sha256(staged_path, stage_meta["staged_file_sha256"]["iid_confirm_320"])
    if published != json.loads(staged_path.read_text(encoding="utf-8")):
        raise ValueError("发布航次与冻结暂存记录不一致")
    refs = {(e["case_id"], e["seed"]): e for e in published}

    base_agent, encoder, _ = load_checkpoint(manifest["checkpoints"]["p3a_coevo_ecs_s0_best"]["path"], device)
    t0 = time.perf_counter()
    cases_payload = []
    for spec in DEFAULT_SHOWCASE_CASES:
        print(f"[CoEvoHTML] {device} 重放 {spec['case_id']}", flush=True)
        ep_data = _replay_whitebox_episode(
            spec, suite_obj=suite_obj, manifest=manifest, base_agent=base_agent,
            encoder=encoder, device=device,
        )
        archived = refs[(ep_data["case_id"], ep_data["seed"])]
        ref = _compare_published_episode(ep_data, archived, report["runtime_env_fingerprint"]["resolved_device"])
        ep_data["published_reference"] = ref
        summary = ep_data["summary"]
        print(
            f"  碰撞步={summary['collision_steps']} 航程={summary['path_length']:.2f} m "
            f"（归档 {ref['path_length']:.2f} m） 航时={summary['elapsed_time']:.2f} s "
            f"RH-MPR 介入={summary['rh_interventions']} 次",
            flush=True,
        )
        cases_payload.append(ep_data)

    html = _build_html({
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "replay_device": device,
        "cases": cases_payload,
        "phase3b": p3b_strip,
    })
    out_path = project_path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"[CoEvoHTML] {out_path} ({out_path.stat().st_size / 1024:.1f} KiB，{time.perf_counter() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
