"""生成全动态海洋基准 7 大外部基线失败（碰撞）病例交互式 HTML5 轨迹动画诊断页。

功能特点：
  1. 直接读取 Results/dynamic_v2_nowall_baselines/evaluations/ 下真实评估轨迹（trajectory.npz + record.json）
     与对应全动态场景快照，100% 还原物理评估结果，无任何重跑偏差；
  2. 单文件离线自包含 HTML5 + Canvas + SVG（零外部 CDN 依赖），支持 60fps 流畅播放、
     倍速切换（1×–16×）、进度条拖动、键盘控制（Space/←/→）与「一键定位撞击前 6 秒慢放」；
  3. 同步渲染全向动态背景流矢量场与流速热底图、漂移涡旋、静态岛礁 vs 漂移障碍（附 t=0 虚影与漂移轨迹）、
     7 艘基线无人艇实时航迹与船艏指向、t=0 开环规划路线叠加、实时红圈撞击波纹与最小净空曲线；
  4. 底部附 random_dynamic_8 与 ood_dynamic_8 共 1,400 回合碰撞失效统计（漂移 vs 静态、时段分布、10 类 OOD 工况碰撞率）。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from runtime import build_env, load_checkpoint, project_path
from Visualization.wamv_geometry import wamv_json_spec

METHODS: list[dict[str, str]] = [
    {"slug": "ga", "name": "GA", "color": "#2563eb"},
    {"slug": "lkh3", "name": "LKH-3", "color": "#7c3aed"},
    {"slug": "sff", "name": "SFF*", "color": "#0d9488"},
    {"slug": "pomo", "name": "POMO", "color": "#059669"},
    {"slug": "am", "name": "AM", "color": "#d97706"},
    {"slug": "nar4tsp", "name": "NAR4TSP", "color": "#db2777"},
    {"slug": "grl_ef", "name": "GRL-EF†", "color": "#dc2626"},
]

DEFAULT_CASES: list[dict[str, Any]] = [
    {
        "suite": "random_dynamic_8",
        "suite_rel": "core/random_dynamic_8.json",
        "case_idx": 54,
        "tag": "远期漂移截断",
        "title": "random_dynamic_8 #54 — 远期漂流障碍截断走廊（5/7 碰撞）",
        "diagnosis": (
            "开环规划在 t=0 仅看到静态瞬时格局，未预测漂流障碍的长程平流轨迹。"
            "至 t=425–456 s 时漂流障碍累计位移达 137.6 m，直接截断 GA / SFF* / NAR4TSP 的末端走廊；"
            "而 AM 与 GRL-EF† 因 t=0 选序不同提前通过该区域，侥幸无碰撞。"
        ),
    },
    {
        "suite": "random_dynamic_8",
        "suite_rel": "core/random_dynamic_8.json",
        "case_idx": 92,
        "tag": "多漂移挤压",
        "title": "random_dynamic_8 #92 — 全动态多漂移障碍集体失守（6/7 碰撞）",
        "diagnosis": (
            "6 组碰撞基线中有 5 组直接撞击漂移障碍（最大漂移 60.7 m），碰撞横跨早/中/晚期（t=16.4–331.5 s）。"
            "固定开环次序在障碍持续向目标点与航道收拢时无法重排，仅有 GRL-EF† 无碰撞通过。"
        ),
    },
    {
        "suite": "ood_dynamic_8",
        "suite_rel": "ood/ood_dynamic_8.json",
        "case_idx": 3,
        "tag": "OOD 突发反转",
        "title": "ood_dynamic_8 #3 (abrupt_reversal) — 突发流向反转 + 156 m 漂流横扫（6/7 碰撞）",
        "diagnosis": (
            "突发流向反转触发后，所有漂流障碍随新流向大尺度折返扫过航域（位移高达 156.0 m），并在左下角基地附近沿边界堆积。"
            "6 组碰撞方法中有 5 组撞上漂移障碍（含依赖 t=0 冻结仿真的 GRL-EF†@434 s）、1 组撞击静态岛礁，仅 POMO 幸存，"
            "集中暴露 t=0 开环定序在非平稳突变与障碍汇聚封锁下的根本失效。"
        ),
    },
    {
        "suite": "ood_dynamic_8",
        "suite_rel": "ood/ood_dynamic_8.json",
        "case_idx": 17,
        "tag": "OOD 暴风高密",
        "title": "ood_dynamic_8 #17 (storm_dense) — 暴风高密障碍夹缝失守（6/7 碰撞）",
        "diagnosis": (
            "storm_dense 是 10 类 OOD 中碰撞率最高的工况（71.4% CR）。本例中 5/6 碰撞直接源于高速漂移障碍（位移 87.4 m），"
            "叠加高密静态岛礁与强背景流，开环路线将无人艇送入持续收窄的动态夹缝，仅 POMO 侥幸脱险。"
        ),
    },
    {
        "suite": "ood_dynamic_8",
        "suite_rel": "ood/ood_dynamic_8.json",
        "case_idx": 61,
        "tag": "OOD 非对称故障",
        "title": "ood_dynamic_8 #61 (asymmetric_thruster_fault) — 非对称推进器故障致转弯失控（6/7 碰撞）",
        "diagnosis": (
            "t=40 s 后推进器发生非对称效率跌落，偏航控制与转向裕度急剧下降。"
            "高层开环规划器完全不知晓底层动力学能力退化，仍按满推力假设下发急转/横流航段，导致 6/7 基线碰撞，仅 LKH-3 幸存。"
        ),
    },
    {
        "suite": "ood_dynamic_8",
        "suite_rel": "ood/ood_dynamic_8.json",
        "case_idx": 50,
        "tag": "OOD 7/7 团灭",
        "title": "ood_dynamic_8 #50 (thruster_degradation) — 推进器衰减致航时拉长与 7/7 全员碰撞",
        "diagnosis": (
            "推进器双侧衰减使实际航行时间拉长至 500–800 s，漂流障碍累计漂移高达 150.1 m，"
            "彻底击穿所有 7 组外部基线（7/7 全部碰撞），说明在能力退化与长程演化叠加下，必须引入闭环在线重规划与能力感知协同。"
        ),
    },
]


def _round_list(vals: list[float], nd: int = 2) -> list[float]:
    return [round(float(v), nd) for v in vals]


def _rollout_live_rigid_runs(
    suite: dict[str, Any],
    case: dict[str, Any],
    *,
    baselines_root: Path,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """在启用全局刚体弹性碰撞 + 损耗瘫痪的新物理环境下现场推演 7 组已训练基线。"""
    from functools import partial
    from Decision import make_selector
    from Decision.external import LIU_ROLLOUT_STRATEGY
    from experiments.dynamic_benchmark.run_baselines import (
        BASELINE_SLUGS,
        _bind_causal_grlef_ranker,
        build_baseline_decision_config,
    )

    ext_dir = baselines_root / "external_models" / "full" / "seed_0_steps_800"
    ckpt_map = {
        m["slug"]: baselines_root / "finetune" / "TD3" / "pi1_external_baseline" / f"ft_{m['slug']}_full" / "closed" / "seed_0" / "models" / "best.pt"
        for m in METHODS
    }
    env_cfg = dict(suite["env"])
    if case.get("env_overrides"):
        env_cfg.update(case["env_overrides"])
    env_cfg["visit_radius"] = 3.0

    raw_runs: list[dict[str, Any]] = []
    for m in METHODS:
        ckpt = ckpt_map[m["slug"]]
        agent, encoder, _ = load_checkpoint(ckpt, device=device)
        dec_cfg = build_baseline_decision_config(
            m["name"], external_models_dir=ext_dir, device=device, for_evaluation=True
        )
        env = build_env({"task": suite["task"], "env": env_cfg}, suite["task"], scene=case["scene"])
        env.target_selector = make_selector(dec_cfg)
        if dec_cfg.get("strategy") == LIU_ROLLOUT_STRATEGY:
            _bind_causal_grlef_ranker(agent, encoder, None, env)
        try:
            obs, _ = env.reset(seed=int(case["seed"]))
            done = False
            info: dict[str, Any] = {}
            while not done:
                act = agent.act(encoder(obs), deterministic=True)
                obs, _, term, trunc, info = env.step(act)
                done = bool(term or trunc)
            traj = np.asarray(env.trajectory, dtype=np.float64)
            rec = dict(info)
            rec["decision"] = {"strategy": dec_cfg["strategy"], "summary": env.decision_summary, "trace": env.decision_trace}
            raw_runs.append(
                {
                    "meta": m,
                    "rec": rec,
                    "traj": traj,
                    "t_finish": float(info.get("elapsed_time", (len(traj) - 1) * float(env.robot.dt))),
                }
            )
        finally:
            env.close()
    return raw_runs


def _extract_case_payload(
    spec: dict[str, Any],
    *,
    eval_root: Path,
    suite_root: Path,
    dt_frame: float = 1.0,
    flow_grid_n: int = 13,
    flow_stride: int = 3,
    live_rigid: bool = False,
    baselines_root: Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """抽取单个病例的全部同步渲染帧数据（流场、涡旋、静态/漂移障碍、7 基线轨迹与精确碰撞事件）。"""
    suite_path = suite_root / spec["suite_rel"]
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    ci = int(spec["case_idx"])
    case = suite["cases"][ci]
    seed = int(case["seed"])
    scene = case["scene"]
    env_cfg = dict(suite["env"])
    if case.get("env_overrides"):
        env_cfg.update(case["env_overrides"])
    env_cfg["visit_radius"] = 3.0

    env = build_env({"task": suite["task"], "env": env_cfg}, suite["task"], scene=scene)
    env.reset(seed=seed)
    try:
        boat_r = float(env.robot.r)
        dt_sub = float(env.robot.dt)
        map_w = float(env.map_size[0])
        map_h = float(env.map_size[1])
        visit_r = float(env.visit_radius)
        start_xy = [round(float(scene["start"][0]), 2), round(float(scene["start"][1]), 2)]
        goal_xy = [round(float(scene["goal"][0]), 2), round(float(scene["goal"][1]), 2)]
        waypoints = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in scene["waypoints"]]

        init_obs = env._active_obstacles(0.0)
        base_obs = scene["obstacles"]
        obs_meta = []
        for oi, o in enumerate(init_obs):
            dr = float(getattr(o, "drift_ratio", 0.0))
            if dr <= 1e-6 and oi < len(base_obs):
                dr = float(base_obs[oi].get("drift_ratio", 0.0))
            # 抽查 120s 位移以稳妥区分静态/漂移障碍
            o_later = env._active_obstacles(120.0)[oi]
            moved = math.hypot(float(o_later.x) - float(o.x), float(o_later.y) - float(o.y)) > 0.3
            obs_meta.append(
                {
                    "id": oi,
                    "r": round(float(o.radius), 2),
                    "x0": round(float(o.x), 2),
                    "y0": round(float(o.y), 2),
                    "drifting": bool((dr > 1e-6) or moved),
                }
            )

        # 读取 7 个基线的真实评估记录与子步轨迹（或在新刚体物理下现场推演）
        if live_rigid:
            assert baselines_root is not None
            raw_runs = _rollout_live_rigid_runs(suite, case, baselines_root=baselines_root, device=device)
            max_t = max(float(r["t_finish"]) for r in raw_runs)
        else:
            raw_runs = []
            max_t = 0.0
            for m in METHODS:
                ep_dir = eval_root / spec["suite"] / m["slug"] / f"episode_{ci:03d}_seed_{seed}"
                rec = json.loads((ep_dir / "record.json").read_text(encoding="utf-8"))
                traj = np.load(ep_dir / "trajectory.npz")["trajectory"]
                t_finish = float(rec.get("elapsed_time", (len(traj) - 1) * dt_sub))
                max_t = max(max_t, t_finish)
                raw_runs.append({"meta": m, "rec": rec, "traj": traj, "t_finish": t_finish})

        # 构造统一时间轴（最多 ~550 帧，保持流畅且体积精简）
        eff_dt = float(dt_frame)
        if max_t / eff_dt > 560:
            eff_dt = round(max_t / 520.0, 2)
        n_frames = int(math.ceil(max_t / eff_dt)) + 1
        times = [round(i * eff_dt, 2) for i in range(n_frames)]

        # 采样每帧动态障碍、涡旋、背景流与 OOD 域状态
        obs_frames: list[list[list[float]]] = []
        vort_frames: list[list[list[float]]] = []
        domain_frames: list[dict[str, Any]] = []
        flow_frames: list[dict[str, Any]] = []
        gx = np.linspace(map_w * 0.05, map_w * 0.95, flow_grid_n)
        gy = np.linspace(map_h * 0.05, map_h * 0.95, flow_grid_n)

        for fi, t_val in enumerate(times):
            act_obs = env._active_obstacles(float(t_val))
            obs_frames.append([[round(float(o.x), 2), round(float(o.y), 2)] for o in act_obs])
            st = env._current_domain_state(float(t_val))
            vorts = st.get("vortices", [])
            vort_frames.append(
                [
                    [round(float(v[0]), 1), round(float(v[1]), 1), round(float(v[2]), 1), round(float(v[3]), 2), 1 if bool(v[4]) else 0]
                    for v in vorts
                ]
            )
            bg = st.get("background_current", (0.0, 0.0))
            te = st.get("thruster_efficiency", (1.0, 1.0))
            domain_frames.append(
                {
                    "sev": round(float(st.get("severity", 0.0)), 2),
                    "bg": [round(float(bg[0]), 2), round(float(bg[1]), 2)],
                    "te": [round(float(te[0]), 2), round(float(te[1]), 2)],
                    "drag": round(float(st.get("damping_scale", 1.0)), 2),
                }
            )
            if fi % flow_stride == 0 or fi == n_frames - 1:
                uv = []
                for yv in gy:
                    row_uv = []
                    for xv in gx:
                        vel = env.get_current_velocity(float(xv), float(yv), t=float(t_val))
                        row_uv.append([round(float(vel[0]), 2), round(float(vel[1]), 2)])
                    uv.append(row_uv)
                flow_frames.append({"fi": fi, "uv": uv})

        # 采样 7 条基线轨迹，并在全子步精度（0.05 s）定位首次碰撞与全碰撞点
        obs_sub_cache: dict[int, list] = {}

        def get_sub_obs(si: int):
            if si not in obs_sub_cache:
                obs_sub_cache[si] = env._active_obstacles(si * dt_sub)
            return obs_sub_cache[si]

        methods_out: list[dict[str, Any]] = []
        for rr in raw_runs:
            m = rr["meta"]
            rec = rr["rec"]
            traj = rr["traj"]
            n_sub = len(traj)
            t_finish = rr["t_finish"]

            # 精确全子步检测碰撞事件与实时净空
            first_coll: dict[str, Any] | None = None
            coll_points: list[list[float]] = []  # [t, x, y, obs_idx]
            last_coll_t = -99.0

            if rec.get("collision", False):
                for si in range(0, n_sub, 2):
                    t_s = si * dt_sub
                    x_s, y_s = float(traj[si, 0]), float(traj[si, 1])
                    act = get_sub_obs(si)
                    for oi, o in enumerate(act):
                        d = math.hypot(x_s - float(o.x), y_s - float(o.y)) - (float(o.radius) + boat_r)
                        if d <= 0.05:
                            if first_coll is None:
                                # 向前 1 子步精定位
                                best_si = si
                                if si > 0:
                                    x_p, y_p = float(traj[si - 1, 0]), float(traj[si - 1, 1])
                                    op = get_sub_obs(si - 1)[oi]
                                    if math.hypot(x_p - float(op.x), y_p - float(op.y)) - (float(op.radius) + boat_r) <= 0.05:
                                        best_si = si - 1
                                ob = get_sub_obs(best_si)[oi]
                                disp = math.hypot(float(ob.x) - obs_meta[oi]["x0"], float(ob.y) - obs_meta[oi]["y0"])
                                first_coll = {
                                    "t": round(best_si * dt_sub, 2),
                                    "x": round(float(traj[best_si, 0]), 2),
                                    "y": round(float(traj[best_si, 1]), 2),
                                    "obs_idx": oi,
                                    "obs_type": "drifting" if obs_meta[oi]["drifting"] else "static",
                                    "obs_disp": round(disp, 1),
                                }
                            if t_s - last_coll_t >= 2.0:
                                coll_points.append([round(t_s, 1), round(x_s, 2), round(y_s, 2), oi])
                                last_coll_t = t_s
                            break

            # 按统一帧时间采样 (x, y, theta, inst_clear)
            pos_frames: list[list[float]] = []
            inst_clear_frames: list[float] = []
            wp_arr = np.asarray(scene["waypoints"], dtype=np.float64)
            visited_mask = np.zeros(len(wp_arr), dtype=bool)
            visited_count_frames: list[int] = []
            prev_si = 0

            for fi, t_val in enumerate(times):
                t_eff = min(float(t_val), t_finish)
                si = int(round(t_eff / dt_sub))
                si = max(0, min(si, n_sub - 1))
                # 累计到访点（扫描 prev_si..si）
                if len(wp_arr) > 0 and si >= prev_si:
                    seg = traj[prev_si : si + 1, :2]
                    if len(seg) > 0:
                        dists = np.linalg.norm(seg[:, None, :] - wp_arr[None, :, :], axis=-1)
                        visited_mask |= np.any(dists <= visit_r, axis=0)
                prev_si = si
                visited_count_frames.append(int(np.sum(visited_mask)))

                x_f, y_f, th_f = float(traj[si, 0]), float(traj[si, 1]), float(traj[si, 2])
                pos_frames.append([round(x_f, 2), round(y_f, 2), round(th_f, 3)])
                # 瞬时障碍净空（使用当前帧对应动态障碍位置）
                oxs = obs_frames[fi]
                c_min = 99.0
                for oi, xy_o in enumerate(oxs):
                    d_o = math.hypot(x_f - xy_o[0], y_f - xy_o[1]) - (obs_meta[oi]["r"] + boat_r)
                    if d_o < c_min:
                        c_min = d_o
                inst_clear_frames.append(round(c_min, 2))

            # 提取 t=0 开环规划路径顺序
            planned_seq: list[int] = []
            dec = rec.get("decision") or {}
            trace = dec.get("trace") or []
            if trace and isinstance(trace[0], dict) and trace[0].get("planned_sequence"):
                planned_seq = [int(x) for x in trace[0]["planned_sequence"]]
            elif rec.get("visit_order"):
                planned_seq = [int(x) for x in rec["visit_order"]] + [-1]

            min_clear_val = float(min(inst_clear_frames)) if inst_clear_frames else 0.0
            if first_coll is not None:
                min_clear_val = min(min_clear_val, 0.0)

            # 按统一帧时间采样 (x, y, theta, inst_clear, damage)
            dmg_events = rec.get("damage_events") or []
            damage_frames: list[float] = []
            for fi, t_val in enumerate(times):
                t_eff = min(float(t_val), t_finish)
                d_now = 0.0
                for dev in dmg_events:
                    if float(dev["t"]) <= t_eff + 1e-6:
                        d_now = float(dev["damage"])
                damage_frames.append(round(d_now, 3))

            methods_out.append(
                {
                    "slug": m["slug"],
                    "name": m["name"],
                    "color": m["color"],
                    "success": bool(rec.get("success", False)),
                    "collision": bool(rec.get("collision", False)),
                    "paralyzed": bool(rec.get("paralyzed", False) or rec.get("termination_reason") == "paralyzed"),
                    "final_damage": round(float(rec.get("damage", 0.0)), 3),
                    "collision_steps": int(rec.get("collision_steps", 0)),
                    "pl": round(float(rec.get("path_length", 0.0)), 1),
                    "pt": round(t_finish, 1),
                    "ec": round(float(rec.get("energy_proxy", 0.0)), 0),
                    "sm": round(float(rec.get("path_smoothness", 0.0)), 2),
                    "min_clear": round(min_clear_val, 2),
                    "t_finish": round(t_finish, 2),
                    "planned_seq": planned_seq,
                    "first_coll": first_coll,
                    "coll_points": coll_points,
                    "pos": pos_frames,
                    "clear": inst_clear_frames,
                    "visited": visited_count_frames,
                    "damage": damage_frames,
                }
            )

        de_cfg = scene.get("domain_evolution") or {}
        if live_rigid:
            n_coll_live = sum(1 for x in methods_out if x["collision"])
            n_par_live = sum(1 for x in methods_out if x["paralyzed"])
            n_succ_live = sum(1 for x in methods_out if x["success"])
            avg_hp = int(round(100.0 * float(np.mean([max(0.0, 1.0 - x["final_damage"]) for x in methods_out]))))
            case_title = (
                f"{spec['suite']} #{ci} ({case.get('category', spec['suite'])}) — "
                f"刚体弹性碰撞 + 损耗瘫痪实跑（成功 {n_succ_live}/7 · 碰撞 {n_coll_live}/7 · 瘫痪 {n_par_live}/7）"
            )
            case_diag = (
                f"新刚体物理现场推演结果：漂移障碍与边界/静态岛礁/同伴执行二维刚体弹性碰撞（e=0.6），"
                f"USV 撞击障碍或边界产生法向反弹与损耗 ΔD=w(0.08+0.06·v_imp²) 并衰减推进效能。"
                f"本例 7 组基线平均剩余健康度 {avg_hp}%，其中 {n_par_live}/7 组因损耗达 100% 彻底失去制动能力并瘫痪终止，"
                f"{n_succ_live}/7 组完成全闭环巡航。"
            )
        else:
            case_title = spec["title"]
            case_diag = spec["diagnosis"]
        return {
            "id": f"{spec['suite']}_{ci}",
            "suite": spec["suite"],
            "case_idx": ci,
            "seed": seed,
            "category": str(case.get("category", spec["suite"])),
            "tag": spec["tag"],
            "title": case_title,
            "diagnosis": case_diag,
            "map_size": [map_w, map_h],
            "boat_r": round(boat_r, 2),
            "visit_r": round(visit_r, 2),
            "start": start_xy,
            "goal": goal_xy,
            "waypoints": waypoints,
            "stages": de_cfg.get("stages", []),
            "dt_frame": eff_dt,
            "times": times,
            "obs_meta": obs_meta,
            "obs_frames": obs_frames,
            "vort_frames": vort_frames,
            "domain_frames": domain_frames,
            "flow_grid": {"gx": _round_list(gx.tolist(), 1), "gy": _round_list(gy.tolist(), 1), "frames": flow_frames},
            "methods": methods_out,
        }
    finally:
        env.close()


def _compute_global_stats(eval_root: Path, suite_root: Path) -> dict[str, Any]:
    """汇总 random_dynamic_8 与 ood_dynamic_8 共 1,400 回合的碰撞失效统计。"""
    stats: dict[str, Any] = {}
    for sname, srel in [
        ("random_dynamic_8", "core/random_dynamic_8.json"),
        ("ood_dynamic_8", "ood/ood_dynamic_8.json"),
    ]:
        suite = json.loads((suite_root / srel).read_text(encoding="utf-8"))
        cases = suite["cases"]
        ep_by_m = {
            m["slug"]: json.loads((eval_root / sname / m["slug"] / "episodes.json").read_text(encoding="utf-8"))
            for m in METHODS
        }
        cat_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        method_cr: dict[str, float] = {}
        total_coll = 0
        for m in METHODS:
            sl = m["slug"]
            c_m = sum(1 for r in ep_by_m[sl] if r.get("collision", False))
            method_cr[m["name"]] = round(100.0 * c_m / len(cases), 1)
            total_coll += c_m
            for ci, c in enumerate(cases):
                cat = str(c.get("category", sname))
                cat_counts[cat][1] += 1
                if ep_by_m[sl][ci].get("collision", False):
                    cat_counts[cat][0] += 1
        stats[sname] = {
            "total_episodes": len(cases) * len(METHODS),
            "total_collisions": total_coll,
            "overall_cr": round(100.0 * total_coll / (len(cases) * len(METHODS)), 1),
            "method_cr": method_cr,
            "by_category": [
                {"category": k, "coll": v[0], "total": v[1], "cr": round(100.0 * v[0] / max(1, v[1]), 1)}
                for k, v in sorted(cat_counts.items(), key=lambda kv: -kv[1][0] / max(1, kv[1][1]))
            ],
        }
    return stats


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>全动态海洋基准 · 7 大外部基线失败病例交互式轨迹诊断</title>
<style>
  :root {
    --bg: #f4f7fb;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #dbe3ee;
    --accent: #0284c7;
    --danger: #dc2626;
    --ok: #059669;
    --warn: #d97706;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.45;
  }
  header {
    background: linear-gradient(135deg, #0b2545 0%, #134074 60%, #1d5b8e 100%);
    color: #fff;
    padding: 16px 24px 14px;
    box-shadow: 0 2px 10px rgba(15,23,42,0.16);
  }
  .hdr-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  h1 { margin: 0; font-size: 19px; font-weight: 700; letter-spacing: 0.2px; }
  .subtitle { font-size: 12.5px; color: #cbd5e1; margin-top: 3px; }
  .badge-row { display: flex; flex-wrap: wrap; gap: 8px; }
  .badge {
    background: rgba(255,255,255,0.13);
    border: 1px solid rgba(255,255,255,0.22);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    white-space: nowrap;
  }
  .badge strong { color: #fde68a; }

  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    padding: 12px 24px 6px;
    background: #eef3f9;
    border-bottom: 1px solid var(--border);
  }
  .tab-btn {
    border: 1px solid #cbd5e1;
    background: #fff;
    color: #1e293b;
    padding: 7px 12px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 12.5px;
    font-weight: 600;
    transition: all 0.15s;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .tab-btn:hover { border-color: var(--accent); color: var(--accent); }
  .tab-btn.active {
    background: #0f172a;
    color: #fff;
    border-color: #0f172a;
    box-shadow: 0 2px 6px rgba(15,23,42,0.18);
  }
  .tab-pill {
    font-size: 10.5px;
    padding: 1px 6px;
    border-radius: 999px;
    background: #fee2e2;
    color: #b91c1c;
    font-weight: 700;
  }
  .tab-btn.active .tab-pill { background: #ef4444; color: #fff; }

  .main-grid {
    display: grid;
    grid-template-columns: minmax(520px, 1.12fr) minmax(420px, 0.88fr);
    gap: 16px;
    padding: 16px 24px;
    max-width: 1640px;
    margin: 0 auto;
  }
  @media (max-width: 1120px) {
    .main-grid { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: 0 1px 4px rgba(15,23,42,0.05);
    overflow: hidden;
  }
  .card-hdr {
    padding: 11px 15px;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    background: #f8fafc;
  }
  .card-title { font-size: 14px; font-weight: 700; }

  .arena-wrap {
    position: relative;
    padding: 12px;
    background: #f8fbff;
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  #oceanCanvas {
    width: 100%;
    max-width: 720px;
    aspect-ratio: 1 / 1;
    border-radius: 8px;
    border: 1px solid #cbd5e1;
    background: #eef6fc;
    display: block;
  }
  .legend-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 8px;
    justify-content: center;
  }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .leg-dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }

  .controls {
    width: 100%;
    padding: 10px 14px 14px;
    border-top: 1px solid var(--border);
    background: #fff;
  }
  .ctrl-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
  }
  .btn {
    border: 1px solid #cbd5e1;
    background: #fff;
    color: #0f172a;
    padding: 5px 11px;
    border-radius: 7px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
  }
  .btn:hover { background: #f1f5f9; }
  .btn.primary { background: #0284c7; border-color: #0284c7; color: #fff; }
  .btn.primary:hover { background: #0369a1; }
  .btn.sm { padding: 3px 8px; font-size: 11.5px; }
  .btn.danger { background: #fef2f2; border-color: #fca5a5; color: #b91c1c; }
  .btn.danger:hover { background: #fee2e2; }
  select {
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 4px 8px;
    font-size: 12px;
    background: #fff;
  }
  .timeline-box {
    position: relative;
    width: 100%;
    padding-top: 10px;
  }
  #timeSlider { width: 100%; cursor: pointer; accent-color: #0284c7; }
  #collTicks {
    position: absolute;
    top: 0;
    left: 7px;
    right: 7px;
    height: 10px;
    pointer-events: none;
  }
  .coll-tick {
    position: absolute;
    width: 3px;
    height: 10px;
    border-radius: 2px;
    transform: translateX(-50%);
  }
  .toggle-row {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 12px;
    color: #334155;
    margin-top: 6px;
  }
  .toggle-row label { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }

  .side-col { display: flex; flex-direction: column; gap: 14px; }
  .diag-box {
    padding: 12px 15px;
    font-size: 13px;
    color: #1e293b;
  }
  .diag-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
    font-size: 12px;
  }
  .chip {
    padding: 2px 8px;
    border-radius: 6px;
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    font-weight: 600;
  }
  .chip.alert { background: #fef2f2; border-color: #fecaca; color: #b91c1c; }
  .chip.warn { background: #fffbeb; border-color: #fde68a; color: #b45309; }

  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }
  th, td {
    padding: 7px 8px;
    border-bottom: 1px solid #edf2f7;
    text-align: center;
  }
  th { background: #f8fafc; color: #475569; font-weight: 700; font-size: 11.5px; }
  td:first-child, th:first-child { text-align: left; }
  tr.method-row { cursor: pointer; transition: background 0.12s; }
  tr.method-row:hover { background: #f8fafc; }
  tr.method-row.focused { background: #eff6ff; outline: 1.5px solid #3b82f6; }
  .swatch {
    width: 10px;
    height: 10px;
    border-radius: 3px;
    display: inline-block;
    margin-right: 5px;
    vertical-align: middle;
  }
  .st-ok { color: #059669; font-weight: 700; }
  .st-coll { color: #dc2626; font-weight: 700; }
  .st-run { color: #0284c7; font-weight: 600; }

  .spark-wrap { padding: 10px 14px 12px; }
  #clearCanvas {
    width: 100%;
    height: 165px;
    display: block;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    background: #fbfdff;
  }

  .stats-section {
    max-width: 1640px;
    margin: 0 auto 28px;
    padding: 0 24px;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }
  @media (max-width: 960px) { .stats-section { grid-template-columns: 1fr; } }
  .bar-list { padding: 12px 16px; display: flex; flex-direction: column; gap: 7px; }
  .bar-row { display: grid; grid-template-columns: 192px 1fr 62px; align-items: center; gap: 8px; font-size: 12px; }
  .bar-track { height: 14px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; }
  .mono { font-variant-numeric: tabular-nums; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
</style>
</head>
<body>
<header>
  <div class="hdr-top">
    <div>
      <h1>全动态海洋基准 · 7 大外部基线碰撞失效交互式轨迹诊断</h1>
      <div class="subtitle">全向动态背景流 + 全涡旋平流漂移 + 50% 静态岛礁 / 50% 随流漂移障碍 · 100% 还原真实评估轨迹</div>
    </div>
    <div class="badge-row" id="globalBadges"></div>
  </div>
</header>

<div class="tabs" id="caseTabs"></div>

<div class="main-grid">
  <!-- 左侧：动态海洋画布与播放控制 -->
  <div class="card">
    <div class="card-hdr">
      <div class="card-title" id="arenaTitle">加载中...</div>
      <div class="mono" style="font-size:12.5px; color:#334155;" id="timeReadout">t = 0.0 s</div>
    </div>
    <div class="arena-wrap">
      <canvas id="oceanCanvas" width="760" height="760"></canvas>
      <div class="legend-bar">
        <span class="leg-item"><span class="leg-dot" style="background:#475569;border:1.5px solid #1e293b;"></span>静态岛礁</span>
        <span class="leg-item"><span class="leg-dot" style="background:#f97316;border:1.5px solid #9a3412;"></span>漂移障碍（虚线=漂移轨迹，灰圈=t=0初位）</span>
        <span class="leg-item"><span class="leg-dot" style="background:transparent;border:1.5px dashed #0284c7;"></span>漂移涡旋</span>
        <span class="leg-item"><span class="leg-dot" style="background:#0284c7;border:1.5px solid #0c4a6e;"></span>起/终点 (S/B)</span>
        <span class="leg-item"><span style="color:#16a34a;font-weight:900;font-size:13px;">★</span>巡航途径点（绿虚线 = 到达半径）</span>
        <span class="leg-item"><span style="color:#dc2626;font-weight:900;">✕</span>真实撞击点</span>
      </div>
    </div>
    <div class="controls">
      <div class="ctrl-row">
        <button class="btn primary" id="playBtn">▶ 播放</button>
        <button class="btn" id="stepBackBtn">−2s</button>
        <button class="btn" id="stepFwdBtn">+2s</button>
        <button class="btn" id="resetBtn">↺ 重置</button>
        <label style="font-size:12px;margin-left:4px;">倍速
          <select id="speedSel">
            <option value="2">2× (慢放观察撞击)</option>
            <option value="5">5×</option>
            <option value="10" selected>10×</option>
            <option value="20">20×</option>
            <option value="40">40×</option>
          </select>
        </label>
        <button class="btn danger sm" id="nextCollBtn" style="margin-left:auto;">⚡ 跳至最早碰撞前 6s</button>
      </div>
      <div class="timeline-box">
        <div id="collTicks"></div>
        <input type="range" id="timeSlider" min="0" max="100" value="0" step="1" />
      </div>
      <div class="toggle-row">
        <label><input type="checkbox" id="chkFlow" checked /> 动态流场矢量</label>
        <label><input type="checkbox" id="chkVort" checked /> 漂移涡旋</label>
        <label><input type="checkbox" id="chkDrift" checked /> 障碍漂移轨迹 &amp; t=0 虚影</label>
        <label><input type="checkbox" id="chkPlan" checked /> 聚焦方法 t=0 开环路线</label>
        <label><input type="checkbox" id="chkLabels" checked /> 船名标签</label>
        <label><input type="checkbox" id="chkCollOnly" /> 仅看碰撞基线</label>
      </div>
    </div>
  </div>

  <!-- 右侧：病例诊断 + 7 基线实时遥测表 + 动态净空曲线 -->
  <div class="side-col">
    <div class="card">
      <div class="card-hdr">
        <div class="card-title">失效机理诊断</div>
        <span class="mono" style="font-size:11.5px;color:#64748b;" id="domainStatus">背景流 --</span>
      </div>
      <div class="diag-box">
        <div class="diag-meta" id="diagChips"></div>
        <div id="diagText"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div class="card-title">7 大基线同场实时遥测（点击行可聚焦并显示其 t=0 开环路线）</div>
        <button class="btn sm" id="clearFocusBtn">取消聚焦</button>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>显/方法</th>
              <th>当前状态</th>
              <th>首撞障碍 / 位移</th>
              <th>访问</th>
              <th>PL(m)</th>
              <th>PT(s)</th>
              <th>净空(m)</th>
              <th>定位</th>
            </tr>
          </thead>
          <tbody id="methodTbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div class="card-title">实时动态障碍表面净空曲线 d(t)（红线 = 0 m 碰撞阈值）</div>
        <span style="font-size:11.5px;color:#64748b;">点击曲线可直接跳转时刻</span>
      </div>
      <div class="spark-wrap">
        <canvas id="clearCanvas" width="600" height="170"></canvas>
      </div>
    </div>
  </div>
</div>

<!-- 底部：全套件 1,400 回合统计面板 -->
<div class="stats-section">
  <div class="card">
    <div class="card-hdr">
      <div class="card-title">ood_dynamic_8（700 回合）10 类 OOD 工况碰撞率分布</div>
      <span style="font-size:11.5px;color:#64748b;">每工况 10 病例 × 7 基线 = 70 回合</span>
    </div>
    <div class="bar-list" id="oodBars"></div>
  </div>
  <div class="card">
    <div class="card-hdr">
      <div class="card-title">random_dynamic_8 vs ood_dynamic_8 各基线碰撞率 CR (%) 对比</div>
      <span style="font-size:11.5px;color:#64748b;">全动态核心 700 回合 + OOD 700 回合</span>
    </div>
    <div class="bar-list" id="methodBars"></div>
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;

let currentCaseIdx = 0;
let frameFloat = 0;
let playing = false;
let lastTs = null;
let focusedSlug = null;
const visibleSlugs = new Set(DATA.cases[0].methods.map(m => m.slug));

const oceanCanvas = document.getElementById("oceanCanvas");
const octx = oceanCanvas.getContext("2d");
const clearCanvas = document.getElementById("clearCanvas");
const cctx = clearCanvas.getContext("2d");
const slider = document.getElementById("timeSlider");
const playBtn = document.getElementById("playBtn");
const speedSel = document.getElementById("speedSel");

function curCase() { return DATA.cases[currentCaseIdx]; }

function escHtml(v) {
  return String(v ?? "").replace(/[&<>"']/g, ch => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;"
  }[ch]));
}

function buildGlobalBadges() {
  const r = DATA.stats.random_dynamic_8;
  const o = DATA.stats.ood_dynamic_8;
  document.getElementById("globalBadges").innerHTML = `
    <div class="badge">random_dynamic_8 总体碰撞率 <strong>${r.overall_cr}%</strong> (${r.total_collisions}/${r.total_episodes})</div>
    <div class="badge">ood_dynamic_8 总体碰撞率 <strong>${o.overall_cr}%</strong> (${o.total_collisions}/${o.total_episodes})</div>
    <div class="badge">当前已载入 <strong>${DATA.cases.length}</strong> 个典型失败病例</div>
  `;
}

function buildTabs() {
  const wrap = document.getElementById("caseTabs");
  wrap.innerHTML = "";
  DATA.cases.forEach((c, idx) => {
    const nColl = c.methods.filter(m => m.collision).length;
    const btn = document.createElement("button");
    btn.className = "tab-btn" + (idx === currentCaseIdx ? " active" : "");
    btn.innerHTML = `<span>#${idx + 1} ${escHtml(c.tag)}</span><span class="tab-pill">${nColl}/7 撞</span>`;
    btn.onclick = () => selectCase(idx);
    wrap.appendChild(btn);
  });
}

function selectCase(idx) {
  currentCaseIdx = idx;
  frameFloat = 0;
  playing = false;
  focusedSlug = null;
  playBtn.textContent = "▶ 播放";
  const c = curCase();
  slider.max = String(c.times.length - 1);
  slider.value = "0";
  visibleSlugs.clear();
  const collOnly = document.getElementById("chkCollOnly").checked;
  c.methods.forEach(m => { if (!collOnly || m.collision) visibleSlugs.add(m.slug); });
  buildTabs();
  renderCaseStaticInfo();
  buildCollisionTicks();
  buildMethodRows();
  drawAll();
}

function renderCaseStaticInfo() {
  const c = curCase();
  document.getElementById("arenaTitle").textContent = c.title;
  document.getElementById("diagText").textContent = c.diagnosis;
  const nColl = c.methods.filter(m => m.collision).length;
  const driftHits = c.methods.filter(m => m.first_coll && m.first_coll.obs_type === "drifting").length;
  const maxDisp = Math.max(0, ...c.methods.map(m => (m.first_coll ? m.first_coll.obs_disp : 0)));
  const stageStr = c.stages && c.stages.length > 1 ? `OOD 触发 t=${c.stages[1][0]}s` : "常态全动态演化";
  document.getElementById("diagChips").innerHTML = `
    <span class="chip">套件: ${escHtml(c.suite)}</span>
    <span class="chip">工况: ${escHtml(c.category)}</span>
    <span class="chip">Seed: ${escHtml(c.seed)}</span>
    <span class="chip alert">碰撞: ${nColl}/7 (漂移障 ${driftHits})</span>
    <span class="chip warn">撞击障最大漂移: ${maxDisp.toFixed(1)} m</span>
    <span class="chip">${escHtml(stageStr)}</span>
  `;
}

function buildCollisionTicks() {
  const c = curCase();
  const box = document.getElementById("collTicks");
  box.innerHTML = "";
  const tMax = c.times[c.times.length - 1] || 1;
  c.methods.forEach(m => {
    if (!m.first_coll) return;
    const pct = Math.max(0, Math.min(100, (m.first_coll.t / tMax) * 100));
    const el = document.createElement("div");
    el.className = "coll-tick";
    el.style.left = pct + "%";
    el.style.background = m.color;
    el.title = `${m.name} 首撞 @ t=${m.first_coll.t}s`;
    box.appendChild(el);
  });
}

function jumpToCollision(tColl, slug) {
  const c = curCase();
  const targetT = Math.max(0, tColl - 6.0);
  frameFloat = Math.min(c.times.length - 1, targetT / c.dt_frame);
  slider.value = String(Math.round(frameFloat));
  if (slug) {
    focusedSlug = slug;
    visibleSlugs.add(slug);
  }
  speedSel.value = "2";
  playing = true;
  lastTs = null;
  playBtn.textContent = "⏸ 暂停";
  buildMethodRows();
  drawAll();
}

function buildMethodRows() {
  const c = curCase();
  const tbody = document.getElementById("methodTbody");
  tbody.innerHTML = "";
  c.methods.forEach(m => {
    const tr = document.createElement("tr");
    tr.className = "method-row" + (focusedSlug === m.slug ? " focused" : "");
    tr.id = "row_" + m.slug;
    const checked = visibleSlugs.has(m.slug) ? "checked" : "";
    const obsTxt = m.first_coll
      ? `${m.first_coll.obs_type === "drifting" ? "🟠漂移" : "⚫静态"}#${m.first_coll.obs_idx} (${m.first_coll.obs_disp}m)`
      : "—";
    const jumpBtn = m.first_coll
      ? `<button class="btn danger sm" data-jump="${m.slug}">@ ${m.first_coll.t.toFixed(0)}s</button>`
      : `<span style="color:#94a3b8;">无撞</span>`;
    tr.innerHTML = `
      <td style="white-space:nowrap;">
        <input type="checkbox" data-vis="${m.slug}" ${checked} style="vertical-align:middle;margin-right:4px;" />
        <span class="swatch" style="background:${m.color};"></span><strong>${m.name}</strong>
      </td>
      <td id="st_${m.slug}">—</td>
      <td class="mono" style="font-size:11px;">${obsTxt}</td>
      <td class="mono" id="vis_${m.slug}">0/8</td>
      <td class="mono">${m.pl.toFixed(0)}</td>
      <td class="mono">${m.pt.toFixed(0)}</td>
      <td class="mono" id="clr_${m.slug}">—</td>
      <td>${jumpBtn}</td>
    `;
    tr.onclick = (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "BUTTON") return;
      focusedSlug = (focusedSlug === m.slug) ? null : m.slug;
      buildMethodRows();
      drawAll();
    };
    tbody.appendChild(tr);
  });

  tbody.querySelectorAll("input[data-vis]").forEach(chk => {
    chk.onchange = () => {
      const sl = chk.getAttribute("data-vis");
      if (chk.checked) visibleSlugs.add(sl); else visibleSlugs.delete(sl);
      drawAll();
    };
  });
  tbody.querySelectorAll("button[data-jump]").forEach(btn => {
    btn.onclick = (e) => {
      e.stopPropagation();
      const sl = btn.getAttribute("data-jump");
      const m = curCase().methods.find(x => x.slug === sl);
      if (m && m.first_coll) jumpToCollision(m.first_coll.t, sl);
    };
  });
}

function lerp(a, b, alpha) { return a + (b - a) * alpha; }

function getInterpolatedFlow(c, fiFloat) {
  const frames = c.flow_grid.frames;
  if (frames.length === 1) return frames[0].uv;
  let k = 0;
  while (k + 1 < frames.length && frames[k + 1].fi < fiFloat) k++;
  const f0 = frames[k];
  const f1 = frames[Math.min(k + 1, frames.length - 1)];
  if (f0.fi === f1.fi) return f0.uv;
  const alpha = Math.max(0, Math.min(1, (fiFloat - f0.fi) / (f1.fi - f0.fi)));
  const rows = f0.uv.length, cols = f0.uv[0].length;
  const out = new Array(rows);
  for (let r = 0; r < rows; r++) {
    out[r] = new Array(cols);
    for (let j = 0; j < cols; j++) {
      out[r][j] = [
        lerp(f0.uv[r][j][0], f1.uv[r][j][0], alpha),
        lerp(f0.uv[r][j][1], f1.uv[r][j][1], alpha),
      ];
    }
  }
  return out;
}

function drawOcean() {
  const c = curCase();
  const W = oceanCanvas.width, H = oceanCanvas.height;
  const pad = 34;
  const plotW = W - pad * 2, plotH = H - pad * 2;
  const [mapW, mapH] = c.map_size;
  const sx = x => pad + (x / mapW) * plotW;
  const sy = y => H - pad - (y / mapH) * plotH;
  const sr = r => (r / mapW) * plotW;

  const fi0 = Math.floor(frameFloat);
  const fi1 = Math.min(c.times.length - 1, fi0 + 1);
  const alpha = frameFloat - fi0;
  const tNow = lerp(c.times[fi0], c.times[fi1], alpha);

  octx.clearRect(0, 0, W, H);
  // 背景底色
  octx.fillStyle = "#f0f7fd";
  octx.fillRect(pad, pad, plotW, plotH);

  // 网格线
  octx.strokeStyle = "#dbeafe";
  octx.lineWidth = 1;
  for (let g = 0; g <= mapW; g += 25) {
    octx.beginPath(); octx.moveTo(sx(g), sy(0)); octx.lineTo(sx(g), sy(mapH)); octx.stroke();
    octx.beginPath(); octx.moveTo(sx(0), sy(g)); octx.lineTo(sx(mapW), sy(g)); octx.stroke();
  }

  // 动态流场矢量 & 弱流速背景着色
  if (document.getElementById("chkFlow").checked) {
    const uv = getInterpolatedFlow(c, frameFloat);
    const gx = c.flow_grid.gx, gy = c.flow_grid.gy;
    const cellW = plotW / gx.length, cellH = plotH / gy.length;
    for (let r = 0; r < gy.length; r++) {
      for (let j = 0; j < gx.length; j++) {
        const [u, v] = uv[r][j];
        const spd = Math.hypot(u, v);
        const px = sx(gx[j]), py = sy(gy[r]);
        // 流速浅色热斑
        const intensity = Math.min(1, spd / 2.2);
        octx.fillStyle = `rgba(14, 165, 233, ${(0.03 + intensity * 0.14).toFixed(3)})`;
        octx.fillRect(px - cellW * 0.5, py - cellH * 0.5, cellW, cellH);
        // 箭头
        const len = Math.min(20, 4 + spd * 11);
        const ang = Math.atan2(-v, u);
        const ex = px + Math.cos(ang) * len;
        const ey = py + Math.sin(ang) * len;
        octx.strokeStyle = `rgba(3, 105, 161, ${(0.28 + intensity * 0.45).toFixed(2)})`;
        octx.lineWidth = 1.2;
        octx.beginPath(); octx.moveTo(px, py); octx.lineTo(ex, ey); octx.stroke();
        const ah = 4.2;
        octx.beginPath();
        octx.moveTo(ex, ey);
        octx.lineTo(ex - ah * Math.cos(ang - 0.5), ey - ah * Math.sin(ang - 0.5));
        octx.lineTo(ex - ah * Math.cos(ang + 0.5), ey - ah * Math.sin(ang + 0.5));
        octx.closePath();
        octx.fillStyle = octx.strokeStyle;
        octx.fill();
      }
    }
  }

  // 漂移涡旋
  if (document.getElementById("chkVort").checked) {
    const vf0 = c.vort_frames[fi0], vf1 = c.vort_frames[fi1];
    for (let i = 0; i < vf0.length; i++) {
      const vx = lerp(vf0[i][0], vf1[i][0], alpha);
      const vy = lerp(vf0[i][1], vf1[i][1], alpha);
      const vr = vf0[i][2];
      const cw = vf0[i][4] === 1;
      octx.save();
      octx.strokeStyle = cw ? "rgba(225, 29, 72, 0.35)" : "rgba(2, 132, 199, 0.35)";
      octx.setLineDash([4, 4]);
      octx.lineWidth = 1.3;
      octx.beginPath();
      octx.arc(sx(vx), sy(vy), sr(vr * 1.4), 0, Math.PI * 2);
      octx.stroke();
      octx.fillStyle = cw ? "rgba(225, 29, 72, 0.55)" : "rgba(2, 132, 199, 0.55)";
      octx.beginPath();
      octx.arc(sx(vx), sy(vy), 2.8, 0, Math.PI * 2);
      octx.fill();
      octx.restore();
    }
  }

  // 障碍（静态岛礁 vs 漂移障碍）
  const showDrift = document.getElementById("chkDrift").checked;
  const of0 = c.obs_frames[fi0], of1 = c.obs_frames[fi1];
  for (let oi = 0; oi < c.obs_meta.length; oi++) {
    const meta = c.obs_meta[oi];
    const ox = lerp(of0[oi][0], of1[oi][0], alpha);
    const oy = lerp(of0[oi][1], of1[oi][1], alpha);
    const rr = sr(meta.r);

    if (meta.drifting && showDrift) {
      // t=0 初位虚影
      octx.save();
      octx.strokeStyle = "rgba(154, 52, 18, 0.32)";
      octx.setLineDash([3, 3]);
      octx.lineWidth = 1.1;
      octx.beginPath();
      octx.arc(sx(meta.x0), sy(meta.y0), rr, 0, Math.PI * 2);
      octx.stroke();
      // 漂移轨迹线
      octx.strokeStyle = "rgba(234, 88, 12, 0.50)";
      octx.lineWidth = 1.4;
      octx.beginPath();
      for (let k = 0; k <= fi0; k += 2) {
        const pt = c.obs_frames[k][oi];
        if (k === 0) octx.moveTo(sx(pt[0]), sy(pt[1]));
        else octx.lineTo(sx(pt[0]), sy(pt[1]));
      }
      octx.lineTo(sx(ox), sy(oy));
      octx.stroke();
      octx.restore();
    }

    // 障碍主体
    octx.beginPath();
    octx.arc(sx(ox), sy(oy), rr, 0, Math.PI * 2);
    if (meta.drifting) {
      octx.fillStyle = "rgba(251, 146, 60, 0.58)";
      octx.strokeStyle = "#9a3412";
      octx.lineWidth = 2.0;
    } else {
      octx.fillStyle = "rgba(71, 85, 105, 0.68)";
      octx.strokeStyle = "#1e293b";
      octx.lineWidth = 1.8;
    }
    octx.fill();
    octx.stroke();

    // 障碍编号
    octx.fillStyle = meta.drifting ? "#7c2d12" : "#f8fafc";
    octx.font = "bold 10px ui-monospace, monospace";
    octx.textAlign = "center";
    octx.textBaseline = "middle";
    octx.fillText((meta.drifting ? "D" : "S") + oi, sx(ox), sy(oy));
  }

  // 起终点与巡航途径点（中心小绿五角星 + 绿色虚线到达半径圆）
  function drawGreenStar(ctx, cx, cy, outerR, innerR) {
    ctx.beginPath();
    for (let k = 0; k < 10; k++) {
      const ang = -Math.PI / 2 + (k * Math.PI) / 5;
      const rad = (k % 2 === 0) ? outerR : innerR;
      const px = cx + Math.cos(ang) * rad;
      const py = cy + Math.sin(ang) * rad;
      if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = "#22c55e";
    ctx.fill();
    ctx.strokeStyle = "#064e3b";
    ctx.lineWidth = 1.0;
    ctx.stroke();
  }

  octx.save();
  octx.fillStyle = "rgba(2, 132, 199, 0.16)";
  octx.strokeStyle = "#0284c7";
  octx.lineWidth = 1.8;
  octx.setLineDash([4, 3]);
  octx.beginPath(); octx.arc(sx(c.start[0]), sy(c.start[1]), sr(c.visit_r), 0, Math.PI * 2); octx.fill(); octx.stroke();
  octx.setLineDash([]);
  octx.fillStyle = "#0c4a6e"; octx.font = "bold 10.5px sans-serif"; octx.textAlign = "center"; octx.textBaseline = "middle";
  octx.fillText("S/B", sx(c.start[0]), sy(c.start[1]));

  c.waypoints.forEach((wp, wi) => {
    const wx = sx(wp[0]), wy = sy(wp[1]);
    octx.fillStyle = "rgba(22, 163, 74, 0.08)";
    octx.strokeStyle = "#16a34a";
    octx.lineWidth = 1.5;
    octx.setLineDash([4, 3]);
    octx.beginPath(); octx.arc(wx, wy, sr(c.visit_r), 0, Math.PI * 2); octx.fill(); octx.stroke();
    octx.setLineDash([]);
    drawGreenStar(octx, wx, wy, 5.8, 2.6);
    octx.fillStyle = "#065f46"; octx.font = "bold 10px sans-serif"; octx.textAlign = "left"; octx.textBaseline = "bottom";
    octx.fillText("W" + wi, wx + 7, wy - 5);
  });
  octx.restore();

  // 聚焦方法的 t=0 开环规划路线叠加
  if (focusedSlug && document.getElementById("chkPlan").checked) {
    const fm = c.methods.find(x => x.slug === focusedSlug);
    if (fm && fm.planned_seq && fm.planned_seq.length) {
      octx.save();
      octx.strokeStyle = fm.color;
      octx.globalAlpha = 0.55;
      octx.lineWidth = 2.0;
      octx.setLineDash([7, 5]);
      octx.beginPath();
      octx.moveTo(sx(c.start[0]), sy(c.start[1]));
      fm.planned_seq.forEach(idx => {
        const pt = idx >= 0 ? c.waypoints[idx] : c.goal;
        octx.lineTo(sx(pt[0]), sy(pt[1]));
      });
      octx.stroke();
      octx.restore();
    }
  }

  // 7 条基线轨迹与船体
  const showLabels = document.getElementById("chkLabels").checked;
  c.methods.forEach(m => {
    if (!visibleSlugs.has(m.slug)) return;
    const isFocus = (focusedSlug === null) || (focusedSlug === m.slug);
    const p0 = m.pos[fi0], p1 = m.pos[fi1];
    const bx = lerp(p0[0], p1[0], alpha);
    const by = lerp(p0[1], p1[1], alpha);
    const bth = p0[2];

    // 航迹线
    octx.save();
    octx.strokeStyle = m.color;
    octx.globalAlpha = isFocus ? 0.9 : 0.22;
    octx.lineWidth = (focusedSlug === m.slug) ? 3.2 : (isFocus ? 2.1 : 1.3);
    octx.beginPath();
    for (let k = 0; k <= fi0; k++) {
      const pt = m.pos[k];
      if (k === 0) octx.moveTo(sx(pt[0]), sy(pt[1]));
      else octx.lineTo(sx(pt[0]), sy(pt[1]));
    }
    octx.lineTo(sx(bx), sy(by));
    octx.stroke();
    octx.restore();

    // 真实撞击点红叉与脉冲波纹
    m.coll_points.forEach(cp => {
      if (cp[0] <= tNow + 0.05) {
        const cx = sx(cp[1]), cy = sy(cp[2]);
        const age = tNow - cp[0];
        octx.save();
        octx.globalAlpha = isFocus ? 0.95 : 0.25;
        if (age >= 0 && age < 8.0) {
          const pulseR = 6 + (age / 8.0) * 20;
          octx.strokeStyle = `rgba(220, 38, 38, ${(1 - age / 8.0).toFixed(2)})`;
          octx.lineWidth = 2.4;
          octx.beginPath(); octx.arc(cx, cy, pulseR, 0, Math.PI * 2); octx.stroke();
        }
        octx.strokeStyle = "#dc2626";
        octx.lineWidth = 2.6;
        octx.beginPath();
        octx.moveTo(cx - 5, cy - 5); octx.lineTo(cx + 5, cy + 5);
        octx.moveTo(cx + 5, cy - 5); octx.lineTo(cx - 5, cy + 5);
        octx.stroke();
        octx.restore();
      }
    });

    // WAM-V 16 双体无人艇标准外形（左右浮筒 + 双横梁 + 中央平台 + 尾部双推进器 + 实时血条）
    const dmgNow = (m.damage && m.damage[fi0] != null) ? m.damage[fi0] : 0;
    const parNow = m.paralyzed && (tNow >= m.t_finish - 0.05 || dmgNow >= 0.999);
    const hullCol = parNow ? "#94a3b8" : m.color;
    const beamCol = parNow ? "#7f1d1d" : (dmgNow >= 0.5 ? "#b45309" : "#1e293b");
    const thrCol = parNow ? "#475569" : (dmgNow >= 0.5 ? "#ef4444" : "#f97316");
    const roleFill = { hull: hullCol, beam: beamCol, platform: beamCol, thruster: thrCol };
    const wamvScale = sr(1.0) * ((focusedSlug === m.slug) ? 2.5 : 2.0);
    const parts = DATA.wamv_parts || [];

    octx.save();
    octx.translate(sx(bx), sy(by));
    octx.rotate(-bth);
    octx.globalAlpha = isFocus ? 1.0 : 0.28;
    for (let pi = 0; pi < parts.length; pi++) {
      const part = parts[pi];
      const pts = part.pts;
      octx.beginPath();
      for (let k = 0; k < pts.length; k++) {
        const px = pts[k][0] * wamvScale;
        const py = -pts[k][1] * wamvScale;
        if (k === 0) octx.moveTo(px, py); else octx.lineTo(px, py);
      }
      octx.closePath();
      octx.fillStyle = roleFill[part.role] || hullCol;
      octx.fill();
      octx.strokeStyle = "#0f172a";
      octx.lineWidth = part.role === "hull" ? 0.95 : 0.65;
      octx.stroke();
    }
    octx.restore();

    // 若发生损耗或瘫痪，在船体上方显示紧凑健康度血条
    if (isFocus && (dmgNow > 0.001 || parNow)) {
      const bw = 26, bh = 4;
      const hx = sx(bx) - bw * 0.5, hy = sy(by) - 18;
      const health = Math.max(0, 1 - dmgNow);
      octx.save();
      octx.fillStyle = "rgba(15, 23, 42, 0.78)";
      octx.fillRect(hx - 1, hy - 1, bw + 2, bh + 2);
      octx.fillStyle = parNow ? "#dc2626" : (health > 0.5 ? "#10b981" : (health > 0.25 ? "#f59e0b" : "#ef4444"));
      octx.fillRect(hx, hy, bw * health, bh);
      octx.restore();
    }

    if (showLabels && isFocus) {
      octx.save();
      octx.font = "bold 10.5px sans-serif";
      const lbl = parNow ? `${m.name} ☠` : (dmgNow > 0.001 ? `${m.name} ${Math.round((1-dmgNow)*100)}%` : m.name);
      const tw = octx.measureText(lbl).width + 6;
      const lx = sx(bx) + 11, ly = sy(by) - 10;
      octx.fillStyle = "rgba(255,255,255,0.88)";
      octx.fillRect(lx - 2, ly - 8, tw, 13);
      octx.fillStyle = parNow ? "#991b1b" : m.color;
      octx.textAlign = "left";
      octx.textBaseline = "middle";
      octx.fillText(lbl, lx + 1, ly - 1.5);
      octx.restore();
    }
  });

  // 坐标边框与刻度
  octx.strokeStyle = "#334155";
  octx.lineWidth = 1.4;
  octx.strokeRect(pad, pad, plotW, plotH);
  octx.fillStyle = "#475569";
  octx.font = "11px ui-monospace, monospace";
  octx.textAlign = "center";
  for (let g = 0; g <= mapW; g += 50) {
    octx.fillText(g + "m", sx(g), H - 12);
    octx.textAlign = "right";
    octx.fillText(g + "m", pad - 6, sy(g) + 3);
    octx.textAlign = "center";
  }

  // 画布右上角实时域状态 / OOD 扰动横幅
  const dom = c.domain_frames[fi0];
  const bgSpd = Math.hypot(dom.bg[0], dom.bg[1]);
  const bgDeg = (Math.atan2(dom.bg[1], dom.bg[0]) * 180 / Math.PI + 360) % 360;
  document.getElementById("timeReadout").textContent = `t = ${tNow.toFixed(1)} s / ${c.times[c.times.length - 1].toFixed(0)} s`;
  document.getElementById("domainStatus").textContent =
    `背景流 ${bgSpd.toFixed(2)} m/s (${bgDeg.toFixed(0)}°) · 推力 [${Math.round(dom.te[0]*100)}%, ${Math.round(dom.te[1]*100)}%]`;

  if (c.suite === "ood_dynamic_8" && dom.sev > 0.05) {
    octx.save();
    octx.fillStyle = "rgba(185, 28, 28, 0.88)";
    octx.fillRect(pad + 8, pad + 8, 290, 24);
    octx.fillStyle = "#fff";
    octx.font = "bold 12px sans-serif";
    octx.textAlign = "left";
    octx.textBaseline = "middle";
    octx.fillText(`⚠ OOD 扰动激活 (${c.category}) · 强度 ${(dom.sev * 100).toFixed(0)}%`, pad + 16, pad + 20);
    octx.restore();
  }

  // 更新右侧实时表状态
  c.methods.forEach(m => {
    const stEl = document.getElementById("st_" + m.slug);
    const visEl = document.getElementById("vis_" + m.slug);
    const clrEl = document.getElementById("clr_" + m.slug);
    if (!stEl) return;
    const hitYet = m.first_coll && tNow >= m.first_coll.t - 0.05;
    const finYet = tNow >= m.t_finish - 0.05;
    const dmgNow = (m.damage && m.damage[fi0] != null) ? m.damage[fi0] : 0;
    const hpPct = Math.round(Math.max(0, 1 - dmgNow) * 100);
    if (m.paralyzed && finYet) {
      stEl.innerHTML = `<span class="st-coll">☠ 瘫痪@${m.t_finish.toFixed(0)}s</span>`;
    } else if (hitYet) {
      const hpTag = dmgNow > 0.001 ? ` (${hpPct}%)` : "";
      stEl.innerHTML = `<span class="st-coll">✕ 撞@${m.first_coll.t.toFixed(0)}s${hpTag}</span>`;
    } else if (finYet && m.success) {
      stEl.innerHTML = `<span class="st-ok">✓ 无撞完赛</span>`;
    } else if (finYet) {
      stEl.innerHTML = `<span class="st-coll">⏱ 超时</span>`;
    } else {
      stEl.innerHTML = `<span class="st-run">航行中${dmgNow > 0.001 ? ` (${hpPct}%)` : ""}</span>`;
    }
    visEl.textContent = `${m.visited[fi0]}/${c.waypoints.length}`;
    const curClr = m.clear[fi0];
    clrEl.textContent = curClr.toFixed(1);
    clrEl.style.color = curClr <= 0.1 ? "#dc2626" : (curClr < 3.0 ? "#d97706" : "#0f172a");
  });
}

function drawClearanceSparkline() {
  const c = curCase();
  const W = clearCanvas.width, H = clearCanvas.height;
  const padL = 40, padR = 24, padT = 12, padB = 24;
  const pw = W - padL - padR, ph = H - padT - padB;
  const tMax = c.times[c.times.length - 1] || 1;
  const yMin = -2, yMax = 22;
  const tx = t => padL + (t / tMax) * pw;
  const ty = v => padT + ph - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * ph;

  cctx.clearRect(0, 0, W, H);
  // 危险带 y <= 0
  cctx.fillStyle = "rgba(239, 68, 68, 0.09)";
  cctx.fillRect(padL, ty(0), pw, ty(yMin) - ty(0));

  // 参考横线
  [0, 5, 10, 20].forEach(yv => {
    cctx.strokeStyle = yv === 0 ? "#dc2626" : "#e2e8f0";
    cctx.lineWidth = yv === 0 ? 1.5 : 1;
    cctx.beginPath(); cctx.moveTo(padL, ty(yv)); cctx.lineTo(W - padR, ty(yv)); cctx.stroke();
    cctx.fillStyle = yv === 0 ? "#dc2626" : "#64748b";
    cctx.font = "10px ui-monospace, monospace";
    cctx.textAlign = "right";
    cctx.fillText(yv + "m", padL - 5, ty(yv) + 3);
  });

  // 各方法曲线
  c.methods.forEach(m => {
    if (!visibleSlugs.has(m.slug)) return;
    const isFocus = (focusedSlug === null) || (focusedSlug === m.slug);
    cctx.save();
    cctx.strokeStyle = m.color;
    cctx.globalAlpha = isFocus ? 0.9 : 0.18;
    cctx.lineWidth = (focusedSlug === m.slug) ? 2.4 : 1.3;
    cctx.beginPath();
    for (let i = 0; i < c.times.length; i++) {
      const x = tx(c.times[i]), y = ty(m.clear[i]);
      if (i === 0) cctx.moveTo(x, y); else cctx.lineTo(x, y);
    }
    cctx.stroke();
    cctx.restore();
  });

  // 播放头竖线
  const fi0 = Math.floor(frameFloat);
  const tNow = c.times[fi0];
  cctx.strokeStyle = "#0f172a";
  cctx.lineWidth = 1.6;
  cctx.beginPath(); cctx.moveTo(tx(tNow), padT); cctx.lineTo(tx(tNow), H - padB); cctx.stroke();

  // X 轴时间刻度
  cctx.fillStyle = "#64748b";
  cctx.font = "10px ui-monospace, monospace";
  cctx.textAlign = "center";
  for (let k = 0; k <= 5; k++) {
    const tv = (tMax * k) / 5;
    cctx.fillText(tv.toFixed(0) + "s", tx(tv), H - 7);
  }
}

function drawAll() {
  drawOcean();
  drawClearanceSparkline();
}

function renderBottomStats() {
  const oodCats = DATA.stats.ood_dynamic_8.by_category;
  const oodEl = document.getElementById("oodBars");
  oodEl.innerHTML = oodCats.map(item => {
    const col = item.cr >= 40 ? "#dc2626" : (item.cr >= 25 ? "#f59e0b" : "#0284c7");
    return `<div class="bar-row">
      <div class="mono" style="text-align:right;color:#334155;">${escHtml(item.category)}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Number(item.cr)}%;background:${col};"></div></div>
      <div class="mono" style="font-weight:700;color:${col};">${Number(item.cr).toFixed(1)}%</div>
    </div>`;
  }).join("");

  const rCR = DATA.stats.random_dynamic_8.method_cr;
  const oCR = DATA.stats.ood_dynamic_8.method_cr;
  const mEl = document.getElementById("methodBars");
  mEl.innerHTML = Object.keys(rCR).map(mname => {
    const rv = rCR[mname], ov = oCR[mname];
    return `<div class="bar-row" style="grid-template-columns:76px 1fr 112px;">
      <div style="font-weight:700;">${escHtml(mname)}</div>
      <div style="display:flex;flex-direction:column;gap:3px;">
        <div class="bar-track" style="height:8px;"><div class="bar-fill" style="width:${rv}%;background:#0284c7;"></div></div>
        <div class="bar-track" style="height:8px;"><div class="bar-fill" style="width:${ov}%;background:#dc2626;"></div></div>
      </div>
      <div class="mono" style="font-size:11px;"><span style="color:#0284c7;font-weight:700;">R:${rv}%</span> / <span style="color:#dc2626;font-weight:700;">O:${ov}%</span></div>
    </div>`;
  }).join("");
}

function tick(ts) {
  if (playing) {
    if (lastTs !== null) {
      const dtReal = (ts - lastTs) / 1000;
      const spd = Number(speedSel.value);
      const c = curCase();
      frameFloat += (dtReal * spd) / c.dt_frame;
      if (frameFloat >= c.times.length - 1) {
        frameFloat = c.times.length - 1;
        playing = false;
        playBtn.textContent = "▶ 播放";
      }
      slider.value = String(Math.round(frameFloat));
      drawAll();
    }
    lastTs = ts;
  } else {
    lastTs = null;
  }
  requestAnimationFrame(tick);
}

// 绑定交互控件
playBtn.onclick = () => {
  const c = curCase();
  if (!playing && frameFloat >= c.times.length - 1) frameFloat = 0;
  playing = !playing;
  playBtn.textContent = playing ? "⏸ 暂停" : "▶ 播放";
};
document.getElementById("resetBtn").onclick = () => {
  playing = false; playBtn.textContent = "▶ 播放"; frameFloat = 0; slider.value = "0"; drawAll();
};
document.getElementById("stepBackBtn").onclick = () => {
  playing = false; playBtn.textContent = "▶ 播放";
  frameFloat = Math.max(0, frameFloat - 2.0 / curCase().dt_frame);
  slider.value = String(Math.round(frameFloat)); drawAll();
};
document.getElementById("stepFwdBtn").onclick = () => {
  playing = false; playBtn.textContent = "▶ 播放";
  frameFloat = Math.min(curCase().times.length - 1, frameFloat + 2.0 / curCase().dt_frame);
  slider.value = String(Math.round(frameFloat)); drawAll();
};
slider.oninput = () => {
  frameFloat = Number(slider.value);
  drawAll();
};
document.getElementById("clearFocusBtn").onclick = () => {
  focusedSlug = null; buildMethodRows(); drawAll();
};
document.getElementById("nextCollBtn").onclick = () => {
  const c = curCase();
  const hits = c.methods.filter(m => m.first_coll).sort((a, b) => a.first_coll.t - b.first_coll.t);
  if (hits.length) jumpToCollision(hits[0].first_coll.t, hits[0].slug);
};
["chkFlow", "chkVort", "chkDrift", "chkPlan", "chkLabels"].forEach(id => {
  document.getElementById(id).onchange = () => drawAll();
});
document.getElementById("chkCollOnly").onchange = (e) => {
  const only = e.target.checked;
  visibleSlugs.clear();
  curCase().methods.forEach(m => { if (!only || m.collision) visibleSlugs.add(m.slug); });
  buildMethodRows(); drawAll();
};
clearCanvas.onclick = (e) => {
  const rect = clearCanvas.getBoundingClientRect();
  const xNorm = (e.clientX - rect.left) * (clearCanvas.width / rect.width);
  const padL = 40, padR = 24, pw = clearCanvas.width - padL - padR;
  const frac = Math.max(0, Math.min(1, (xNorm - padL) / pw));
  frameFloat = frac * (curCase().times.length - 1);
  slider.value = String(Math.round(frameFloat));
  drawAll();
};
window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); playBtn.click(); }
  else if (e.code === "ArrowRight") { document.getElementById("stepFwdBtn").click(); }
  else if (e.code === "ArrowLeft") { document.getElementById("stepBackBtn").click(); }
});

buildGlobalBadges();
renderBottomStats();
const urlParams = new URLSearchParams(window.location.search);
const initCase = Math.max(0, Math.min(DATA.cases.length - 1, Number(urlParams.get("case") || 0)));
selectCase(initCase);
if (urlParams.has("t")) {
  const tReq = Number(urlParams.get("t"));
  if (!Number.isNaN(tReq) && tReq >= 0) {
    const c0 = curCase();
    frameFloat = Math.max(0, Math.min(c0.times.length - 1, tReq / c0.dt_frame));
    slider.value = String(Math.round(frameFloat));
    if (urlParams.get("focus")) {
      focusedSlug = urlParams.get("focus");
      buildMethodRows();
    }
    drawAll();
  }
}
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def build_diagnostics_html(
    *,
    eval_root: Path,
    suite_root: Path,
    output_html: Path,
    cases: list[dict[str, Any]] = DEFAULT_CASES,
    live_rigid: bool = False,
    baselines_root: Path | None = None,
    device: str = "cpu",
) -> Path:
    """抽取全部诊断病例并生成单文件自包含 HTML5 动画诊断页。"""
    payload = {
        "wamv_parts": wamv_json_spec(5.0, 2.5),
        "cases": [
            _extract_case_payload(
                spec,
                eval_root=eval_root,
                suite_root=suite_root,
                live_rigid=live_rigid,
                baselines_root=baselines_root,
                device=device,
            )
            for spec in cases
        ],
        "stats": _compute_global_stats(eval_root, suite_root),
    }
    payload_json = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")
    return output_html


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="生成 7 大外部基线失败病例交互式 HTML5 轨迹动画诊断页")
    p.add_argument("--eval-root", default="Results/dynamic_v2_nowall_baselines/evaluations")
    p.add_argument("--suite-root", default="Results/shared_scenes/dynamic_v2/full")
    p.add_argument("--baselines-root", default="Results/dynamic_v2_nowall_baselines")
    p.add_argument("--live-rigid", action="store_true", help="在全局刚体弹性碰撞+损耗瘫痪物理下现场推演并渲染 WAM-V 动画")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default="Results/dynamic_v2_nowall_baselines/diagnostics/baseline_failure_diagnostics.html")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = build_diagnostics_html(
        eval_root=project_path(args.eval_root),
        suite_root=project_path(args.suite_root),
        output_html=project_path(args.output),
        live_rigid=bool(args.live_rigid),
        baselines_root=project_path(args.baselines_root),
        device=str(args.device),
    )
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"已生成交互式 HTML 轨迹诊断页: {out} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
