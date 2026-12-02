"""渲染新一代刚体全动态单航段预训练模型（v2_rigid_damage）与旧 v1 零样本的 WAM-V 16 交互式 HTML5 对比动画。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from runtime import build_env, project_path
from Visualization.wamv_geometry import wamv_json_spec

MODELS = [
    {"slug": "v2_nowall", "name": "v2_nowall 新底座 (900k)", "color": "#0284c7"},
    {"slug": "v2_wall06", "name": "v2_wall06 旧含墙损 (920k)", "color": "#7c3aed"},
    {"slug": "v1_scheme_b_0shot", "name": "v1 旧模型零样本 (1M)", "color": "#d97706"},
]

CASES = [
    {
        "idx": 24,
        "tag": "避障胜出",
        "title": "test_single_leg #24 (seed=116024) — v2_nowall 零撞障超平滑 vs v1 撞障损毁 (11%)",
        "note": "v2_nowall 零撞障、0% 损耗直达（PL=255.6 m, Sm=0.29 rad²）；v2_wall06 零撞障但抖动略大（Sm=2.39）；v1 零样本撞击障碍累积 11% 损耗并大幅绕飞（PL=316.5 m, Sm=7.47）。",
    },
    {
        "idx": 27,
        "tag": "去墙损翻盘",
        "title": "test_single_leg #27 (seed=116027) — 贴边起终点：v2_nowall 丝滑直达 vs v2_wall06 惧墙甩尾",
        "note": "经典贴边病例：v2_nowall 彻底消除“过度惧墙”绕飞，仅 62.1 m、Sm=0.22 rad² 丝滑直达；v2_wall06 受旧墙损阴影影响大幅绕飞至 158.8 m（Sm=14.39）；v1 需 77.1 m（Sm=4.19）。",
    },
    {
        "idx": 29,
        "tag": "极致平滑",
        "title": "test_single_leg #29 (seed=116029) — 复杂流场长航段：Sm=0.12 vs 9.45 / 5.84 rad²",
        "note": "v2_nowall 在动态海流与漂移障碍间稳健切入，PL=190.4 m 且平滑度低至 0.12 rad²，相比 v2_wall06（233.9 m, Sm=9.45）与 v1（206.9 m, Sm=5.84）优势显著。",
    },
    {
        "idx": 14,
        "tag": "顺流直切",
        "title": "test_single_leg #14 (seed=116014) — v2_nowall 顺流直切节省 85 m 航程",
        "note": "三模型均零损耗完赛，v2_nowall 航程仅 139.4 m（Sm=0.19 rad²），较 v1（224.3 m, Sm=1.71）缩短 37.9%。",
    },
    {
        "idx": 3,
        "tag": "贴边短航段",
        "title": "test_single_leg #3 (seed=116003) — 28.7 m 干脆直达 vs v2_wall06 77.1 m 绕飞",
        "note": "短距贴边任务：v2_nowall 干脆利落 28.7 m（Sm=0.87）直接进圈；v2_wall06 因惧墙外摆绕行至 77.1 m（Sm=9.06）。",
    },
    {
        "idx": 1,
        "tag": "跨海长航段",
        "title": "test_single_leg #1 (seed=116001) — 250 m 跨海长航段零损耗超平滑对比",
        "note": "跨图长航段测试：v2_nowall 零损耗完赛，Sm=0.34 rad² 优于 v2_wall06（0.49）与 v1（2.27，PL=279.1 m）。",
    },
]


def _extract_case(suite: dict[str, Any], eval_root: Path, spec: dict[str, Any]) -> dict[str, Any]:
    ci = int(spec["idx"])
    case = suite["cases"][ci]
    seed = int(case["seed"])
    scene = case["scene"]
    env_cfg = dict(suite["env"])
    if case.get("env_overrides"):
        env_cfg.update(case["env_overrides"])

    env = build_env({"task": suite["task"], "env": env_cfg}, suite["task"], scene=scene)
    env.reset(seed=seed)
    try:
        dt_sub = float(env.robot.dt)
        boat_r = float(env.robot.r)
        map_w, map_h = float(env.map_size[0]), float(env.map_size[1])
        visit_r = float(env.visit_radius)
        init_obs = env._active_obstacles(0.0)
        obs_meta = []
        for oi, o in enumerate(init_obs):
            o_later = env._active_obstacles(80.0)[oi]
            moved = math.hypot(float(o_later.x) - float(o.x), float(o_later.y) - float(o.y)) > 0.3
            obs_meta.append(
                {
                    "id": oi,
                    "r": round(float(o.radius), 2),
                    "x0": round(float(o.x), 2),
                    "y0": round(float(o.y), 2),
                    "drifting": bool(o.movable or moved),
                }
            )

        runs = []
        max_t = 0.0
        for m in MODELS:
            ep_dir = eval_root / m["slug"] / "test_single_leg" / f"episode_{ci:03d}_seed_{seed}"
            rec = json.loads((ep_dir / "record.json").read_text(encoding="utf-8"))
            traj = np.load(ep_dir / "trajectory.npz")["trajectory"]
            t_fin = float(rec.get("elapsed_time", (len(traj) - 1) * dt_sub))
            max_t = max(max_t, t_fin)
            runs.append({"meta": m, "rec": rec, "traj": traj, "t_finish": t_fin})

        eff_dt = 0.5 if max_t <= 220 else round(max_t / 400.0, 2)
        n_frames = int(math.ceil(max_t / eff_dt)) + 1
        times = [round(i * eff_dt, 2) for i in range(n_frames)]

        gx = np.linspace(map_w * 0.05, map_w * 0.95, 13)
        gy = np.linspace(map_h * 0.05, map_h * 0.95, 13)
        obs_frames, vort_frames, flow_frames = [], [], []
        for fi, t_val in enumerate(times):
            act = env._active_obstacles(float(t_val))
            obs_frames.append([[round(float(o.x), 2), round(float(o.y), 2)] for o in act])
            st = env._current_domain_state(float(t_val))
            vorts = st.get("vortices", []) if st else []
            vort_frames.append([[round(float(v[0]), 1), round(float(v[1]), 1), round(float(v[2]), 1), 1 if bool(v[4]) else 0] for v in vorts])
            if fi % 4 == 0 or fi == n_frames - 1:
                uv = []
                for yv in gy:
                    row = []
                    for xv in gx:
                        vel = env.get_current_velocity(float(xv), float(yv), t=float(t_val))
                        row.append([round(float(vel[0]), 2), round(float(vel[1]), 2)])
                    uv.append(row)
                flow_frames.append({"fi": fi, "uv": uv})

        methods_out = []
        for r in runs:
            m, rec, traj, t_fin = r["meta"], r["rec"], r["traj"], r["t_finish"]
            n_sub = len(traj)
            dmg_events = rec.get("damage_events") or []
            pos_f, dmg_f, clr_f = [], [], []
            for fi, t_val in enumerate(times):
                t_eff = min(float(t_val), t_fin)
                si = max(0, min(int(round(t_eff / dt_sub)), n_sub - 1))
                x_f, y_f, th_f = float(traj[si, 0]), float(traj[si, 1]), float(traj[si, 2])
                pos_f.append([round(x_f, 2), round(y_f, 2), round(th_f, 3)])
                d_now = 0.0
                for dev in dmg_events:
                    if float(dev["t"]) <= t_eff + 1e-6:
                        d_now = float(dev["damage"])
                dmg_f.append(round(d_now, 3))
                c_min = 99.0
                for oi, oxy in enumerate(obs_frames[fi]):
                    c_min = min(c_min, math.hypot(x_f - oxy[0], y_f - oxy[1]) - (obs_meta[oi]["r"] + boat_r))
                clr_f.append(round(c_min, 2))
            methods_out.append(
                {
                    "slug": m["slug"],
                    "name": m["name"],
                    "color": m["color"],
                    "success": bool(rec.get("success", False)),
                    "collision": bool(rec.get("collision", False)),
                    "paralyzed": bool(rec.get("paralyzed", False)),
                    "damage": round(float(rec.get("damage", 0.0)), 3),
                    "pl": round(float(rec.get("path_length", 0.0)), 1),
                    "pt": round(t_fin, 1),
                    "ec": round(float(rec.get("energy_proxy", 0.0)), 0),
                    "sm": round(float(rec.get("path_smoothness", 0.0)), 2),
                    "t_finish": round(t_fin, 2),
                    "damage_events": [[round(float(e["t"]), 1), round(float(e["x"]), 1), round(float(e["y"]), 1), str(e["source"]), round(float(e["delta_damage"]) * 100, 1)] for e in dmg_events],
                    "pos": pos_f,
                    "dmg": dmg_f,
                    "clr": clr_f,
                }
            )

        return {
            "id": f"test_sl_{ci}",
            "seed": seed,
            "tag": spec["tag"],
            "title": spec["title"],
            "note": spec["note"],
            "map_size": [map_w, map_h],
            "visit_r": round(visit_r, 2),
            "start": [round(float(scene["start"][0]), 2), round(float(scene["start"][1]), 2)],
            "goal": [round(float(scene["goal"][0]), 2), round(float(scene["goal"][1]), 2)],
            "dt_frame": eff_dt,
            "times": times,
            "obs_meta": obs_meta,
            "obs_frames": obs_frames,
            "vort_frames": vort_frames,
            "flow_grid": {"gx": [round(float(x), 1) for x in gx], "gy": [round(float(y), 1) for y in gy], "frames": flow_frames},
            "methods": methods_out,
        }
    finally:
        env.close()


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>dynamic_v2 刚体预训练 (scheme_b_damage) vs 旧 v1 零样本 · WAM-V 16 同场对比</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif; background: #f4f7fb; color: #0f172a; }
  header { background: linear-gradient(135deg, #0b2545, #134074 60%, #0369a1); color: #fff; padding: 15px 24px; }
  h1 { margin: 0; font-size: 18px; }
  .sub { font-size: 12.5px; color: #cbd5e1; margin-top: 3px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; padding: 10px 24px; background: #e8f0f8; border-bottom: 1px solid #cbd5e1; }
  .tab { border: 1px solid #94a3b8; background: #fff; color: #1e293b; padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 12.5px; font-weight: 600; }
  .tab.active { background: #0f172a; color: #fff; border-color: #0f172a; }
  .grid { display: grid; grid-template-columns: minmax(520px, 1.15fr) minmax(380px, 0.85fr); gap: 16px; padding: 16px 24px; max-width: 1540px; margin: 0 auto; }
  .card { background: #fff; border: 1px solid #dbe3ee; border-radius: 12px; overflow: hidden; box-shadow: 0 1px 4px rgba(15,23,42,0.05); }
  .chdr { padding: 10px 14px; background: #f8fafc; border-bottom: 1px solid #dbe3ee; display: flex; justify-content: space-between; align-items: center; font-weight: 700; font-size: 13.5px; }
  .arena { padding: 12px; display: flex; flex-direction: column; align-items: center; background: #f8fbff; }
  #cv { width: 100%; max-width: 700px; aspect-ratio: 1/1; border: 1px solid #cbd5e1; border-radius: 8px; background: #eef6fc; }
  .leg { display: flex; flex-wrap: wrap; gap: 12px; font-size: 11.5px; color: #475569; margin-top: 8px; justify-content: center; }
  .ctrl { padding: 10px 14px 12px; border-top: 1px solid #dbe3ee; }
  .crow { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }
  .btn { border: 1px solid #cbd5e1; background: #fff; padding: 5px 11px; border-radius: 7px; font-size: 12px; font-weight: 600; cursor: pointer; }
  .btn.pri { background: #0284c7; border-color: #0284c7; color: #fff; }
  input[type=range] { width: 100%; accent-color: #0284c7; }
  .side { display: flex; flex-direction: column; gap: 14px; }
  .note { padding: 12px 14px; font-size: 13px; line-height: 1.5; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 8px 6px; border-bottom: 1px solid #edf2f7; text-align: center; }
  th { background: #f8fafc; color: #475569; }
  td:first-child, th:first-child { text-align: left; }
  .sw { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 5px; }
  .ok { color: #059669; font-weight: 700; }
  .bad { color: #dc2626; font-weight: 700; }
  #hpCv { width: 100%; height: 155px; display: block; border: 1px solid #e2e8f0; border-radius: 8px; }
</style>
</head>
<body>
<header>
  <h1>dynamic_v2 新底层预训练（v2_nowall, 墙损=0）vs v2_wall06 vs v1 零样本 · WAM-V 16 同场对比</h1>
  <div class="sub">刚体弹性碰撞 (e=0.6) + 仅障碍碰撞损耗/瘫痪 (wall_damage_weight=0.0) + 到达半径 3.0 m（绿五角星 + 绿虚线圈）| 60/60 满分：v2_nowall 100.0% SR / 100.0% CF-SR / 0.0% 碰撞与损耗</div>
</header>
<div class="tabs" id="tabs"></div>
<div class="grid">
  <div class="card">
    <div class="chdr"><span id="cTitle">...</span><span id="tOut" style="font-family:monospace;">t = 0.0 s</span></div>
    <div class="arena">
      <canvas id="cv" width="740" height="740"></canvas>
      <div class="leg">
        <span><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#475569;margin-right:4px;"></span>静态岛礁</span>
        <span><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#f97316;margin-right:4px;"></span>刚体漂移障碍</span>
        <span><span style="color:#0284c7;font-weight:900;">◆</span> 起点 Start</span>
        <span><span style="color:#16a34a;font-weight:900;">★</span> 终点 Goal（绿虚线 r=3 m）</span>
        <span><span style="color:#dc2626;font-weight:900;">✕</span> 刚体撞击损毁点</span>
      </div>
    </div>
    <div class="ctrl">
      <div class="crow">
        <button class="btn pri" id="playBtn">▶ 播放</button>
        <button class="btn" id="rstBtn">↺ 重置</button>
        <label style="font-size:12px;">倍速
          <select id="spd"><option value="2">2×</option><option value="4" selected>4×</option><option value="8">8×</option><option value="16">16×</option></select>
        </label>
      </div>
      <input type="range" id="sl" min="0" max="100" value="0" />
    </div>
  </div>
  <div class="side">
    <div class="card">
      <div class="chdr">病例诊断说明</div>
      <div class="note" id="cNote"></div>
    </div>
    <div class="card">
      <div class="chdr">同场实时遥测对比</div>
      <table>
        <thead><tr><th>模型</th><th>状态</th><th>剩余健康</th><th>PL(m)</th><th>PT(s)</th><th>Sm(rad²)</th><th>障碍撞击</th></tr></thead>
        <tbody id="tb"></tbody>
      </table>
    </div>
    <div class="card">
      <div class="chdr">船体健康度 H(t) = 1 − D(t) 演化曲线</div>
      <div style="padding:10px 12px;"><canvas id="hpCv" width="560" height="155"></canvas></div>
    </div>
    <div class="card">
      <div class="chdr">60 例总体指标对比（val 30 + 盲测 test 30）</div>
      <table>
        <thead><tr><th>模型 / 套件</th><th>SR</th><th>CF-SR</th><th>障撞 CR</th><th>瘫痪 PAR</th><th>均损</th><th>PL(m)</th><th>Sm</th></tr></thead>
        <tbody id="sumTb"></tbody>
      </table>
    </div>
  </div>
</div>
<script>
const DATA = __PAYLOAD__;
let cIdx = 0, fi = 0, playing = false, lastTs = null;
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const hcv = document.getElementById("hpCv"), hctx = hcv.getContext("2d");
const sl = document.getElementById("sl"), playBtn = document.getElementById("playBtn");

function cur() { return DATA.cases[cIdx]; }
function lerp(a, b, t) { return a + (b - a) * t; }

function drawStar(c, cx, cy, rOut, rIn) {
  c.beginPath();
  for (let k = 0; k < 10; k++) {
    const a = -Math.PI / 2 + k * Math.PI / 5, r = (k % 2 === 0) ? rOut : rIn;
    const x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r;
    if (k === 0) c.moveTo(x, y); else c.lineTo(x, y);
  }
  c.closePath(); c.fillStyle = "#22c55e"; c.fill(); c.strokeStyle = "#064e3b"; c.lineWidth = 1.0; c.stroke();
}

function getFlow(c, fFloat) {
  const fs = c.flow_grid.frames;
  let k = 0; while (k + 1 < fs.length && fs[k + 1].fi < fFloat) k++;
  const f0 = fs[k], f1 = fs[Math.min(k + 1, fs.length - 1)];
  if (f0.fi === f1.fi) return f0.uv;
  const a = Math.max(0, Math.min(1, (fFloat - f0.fi) / (f1.fi - f0.fi)));
  return f0.uv.map((row, r) => row.map((uv, j) => [lerp(uv[0], f1.uv[r][j][0], a), lerp(uv[1], f1.uv[r][j][1], a)]));
}

function buildTabs() {
  const el = document.getElementById("tabs"); el.innerHTML = "";
  DATA.cases.forEach((c, i) => {
    const b = document.createElement("button");
    b.className = "tab" + (i === cIdx ? " active" : "");
    b.textContent = `#${i + 1} ${c.tag} (seed=${c.seed})`;
    b.onclick = () => { cIdx = i; fi = 0; playing = false; playBtn.textContent = "▶ 播放"; sl.max = cur().times.length - 1; sl.value = 0; buildTabs(); buildTable(); draw(); };
    el.appendChild(b);
  });
}

function buildTable() {
  const c = cur();
  document.getElementById("cTitle").textContent = c.title;
  document.getElementById("cNote").textContent = c.note;
  document.getElementById("tb").innerHTML = c.methods.map(m => `
    <tr>
      <td><span class="sw" style="background:${m.color};"></span><strong>${m.name}</strong></td>
      <td id="st_${m.slug}">—</td>
      <td id="hp_${m.slug}" style="font-family:monospace;">100%</td>
      <td style="font-family:monospace;">${m.pl}</td>
      <td style="font-family:monospace;">${m.pt}</td>
      <td style="font-family:monospace;">${m.sm}</td>
      <td>${m.collision ? '<span class="bad">是</span>' : '<span class="ok">无</span>'}</td>
    </tr>
  `).join("");
}

function buildSummary() {
  const labels = { v2_nowall: "v2_nowall", v2_wall06: "v2_wall06", v1_scheme_b_0shot: "v1 零样本" };
  const rows = [];
  for (const [mname, mobj] of Object.entries(DATA.summary)) {
    const sdict = mobj.suites || mobj;
    for (const [sname, s] of Object.entries(sdict)) {
      rows.push(`<tr>
        <td><strong>${labels[mname] || mname}</strong> · ${sname === "val_single_leg" ? "val" : "test"}</td>
        <td>${(s.success_rate*100).toFixed(1)}%</td>
        <td class="${s.collision_free_success_rate >= 0.999 ? 'ok' : ''}">${(s.collision_free_success_rate*100).toFixed(1)}%</td>
        <td>${(s.collision_rate*100).toFixed(1)}%</td>
        <td>${((s.paralysis_rate||0)*100).toFixed(1)}%</td>
        <td>${((s.damage_mean||0)*100).toFixed(1)}%</td>
        <td>${(s.success_path_length_mean||0).toFixed(1)}</td>
        <td>${(s.success_path_smoothness_mean||0).toFixed(2)}</td>
      </tr>`);
    }
  }
  document.getElementById("sumTb").innerHTML = rows.join("");
}

function draw() {
  const c = cur(), W = cv.width, H = cv.height, pad = 32, pw = W - pad * 2, ph = H - pad * 2;
  const [mw, mh] = c.map_size;
  const sx = x => pad + (x / mw) * pw, sy = y => H - pad - (y / mh) * ph, sr = r => (r / mw) * pw;
  const f0 = Math.floor(fi), f1 = Math.min(c.times.length - 1, f0 + 1), a = fi - f0;
  const tNow = lerp(c.times[f0], c.times[f1], a);
  document.getElementById("tOut").textContent = `t = ${tNow.toFixed(1)} s / ${c.times[c.times.length - 1].toFixed(0)} s`;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#f0f7fd"; ctx.fillRect(pad, pad, pw, ph);

  // 流场矢量
  const uv = getFlow(c, fi), gx = c.flow_grid.gx, gy = c.flow_grid.gy;
  for (let r = 0; r < gy.length; r++) for (let j = 0; j < gx.length; j++) {
    const [u, v] = uv[r][j], spd = Math.hypot(u, v), px = sx(gx[j]), py = sy(gy[r]);
    const len = Math.min(18, 4 + spd * 10), ang = Math.atan2(-v, u);
    const ex = px + Math.cos(ang) * len, ey = py + Math.sin(ang) * len;
    ctx.strokeStyle = `rgba(3, 105, 161, ${(0.25 + Math.min(1, spd / 2.2) * 0.45).toFixed(2)})`;
    ctx.lineWidth = 1.1; ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(ex, ey); ctx.stroke();
  }

  // 涡旋
  const vf0 = c.vort_frames[f0], vf1 = c.vort_frames[f1];
  for (let i = 0; i < vf0.length; i++) {
    ctx.save(); ctx.strokeStyle = vf0[i][3] ? "rgba(225,29,72,0.35)" : "rgba(2,132,199,0.35)";
    ctx.setLineDash([4, 4]); ctx.beginPath();
    ctx.arc(sx(lerp(vf0[i][0], vf1[i][0], a)), sy(lerp(vf0[i][1], vf1[i][1], a)), sr(vf0[i][2] * 1.4), 0, Math.PI * 2);
    ctx.stroke(); ctx.restore();
  }

  // 障碍
  const of0 = c.obs_frames[f0], of1 = c.obs_frames[f1];
  c.obs_meta.forEach((m, oi) => {
    const ox = lerp(of0[oi][0], of1[oi][0], a), oy = lerp(of0[oi][1], of1[oi][1], a), rr = sr(m.r);
    if (m.drifting) {
      ctx.save(); ctx.strokeStyle = "rgba(234,88,12,0.45)"; ctx.lineWidth = 1.2; ctx.beginPath();
      for (let k = 0; k <= f0; k += 2) { const p = c.obs_frames[k][oi]; if (k === 0) ctx.moveTo(sx(p[0]), sy(p[1])); else ctx.lineTo(sx(p[0]), sy(p[1])); }
      ctx.lineTo(sx(ox), sy(oy)); ctx.stroke(); ctx.restore();
    }
    ctx.beginPath(); ctx.arc(sx(ox), sy(oy), rr, 0, Math.PI * 2);
    ctx.fillStyle = m.drifting ? "rgba(251,146,60,0.62)" : "rgba(71,85,105,0.72)";
    ctx.strokeStyle = m.drifting ? "#9a3412" : "#1e293b"; ctx.lineWidth = 1.6; ctx.fill(); ctx.stroke();
  });

  // 起点（蓝菱形）+ 终点（中心小绿五角星 + 绿虚线 3m 到达圈）
  const stX = sx(c.start[0]), stY = sy(c.start[1]);
  ctx.fillStyle = "#0284c7"; ctx.beginPath(); ctx.moveTo(stX, stY - 7); ctx.lineTo(stX + 6, stY); ctx.lineTo(stX, stY + 7); ctx.lineTo(stX - 6, stY); ctx.closePath(); ctx.fill();
  const glX = sx(c.goal[0]), glY = sy(c.goal[1]);
  ctx.save(); ctx.fillStyle = "rgba(22,163,74,0.10)"; ctx.strokeStyle = "#16a34a"; ctx.lineWidth = 1.7; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.arc(glX, glY, sr(c.visit_r), 0, Math.PI * 2); ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
  drawStar(ctx, glX, glY, 6.8, 3.0);
  ctx.fillStyle = "#065f46"; ctx.font = "bold 11px sans-serif"; ctx.fillText("Goal (r=3m)", glX + 9, glY - 6); ctx.restore();

  // 双 WAM-V 16 船体与航迹
  const wScale = sr(1.0) * 2.2;
  c.methods.forEach(m => {
    const p0 = m.pos[f0], p1 = m.pos[f1], bx = lerp(p0[0], p1[0], a), by = lerp(p0[1], p1[1], a), bth = p0[2];
    ctx.save(); ctx.strokeStyle = m.color; ctx.lineWidth = 2.6; ctx.beginPath();
    for (let k = 0; k <= f0; k++) { const p = m.pos[k]; if (k === 0) ctx.moveTo(sx(p[0]), sy(p[1])); else ctx.lineTo(sx(p[0]), sy(p[1])); }
    ctx.lineTo(sx(bx), sy(by)); ctx.stroke(); ctx.restore();

    // 损毁点
    m.damage_events.forEach(ev => {
      if (ev[0] <= tNow + 0.05) {
        const cx = sx(ev[1]), cy = sy(ev[2]);
        ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 2.2; ctx.beginPath();
        ctx.moveTo(cx - 4.5, cy - 4.5); ctx.lineTo(cx + 4.5, cy + 4.5);
        ctx.moveTo(cx + 4.5, cy - 4.5); ctx.lineTo(cx - 4.5, cy + 4.5); ctx.stroke();
      }
    });

    const dmg = m.dmg[f0], par = m.paralyzed && (tNow >= m.t_finish - 0.05 || dmg >= 0.999);
    const fillMap = { hull: par ? "#94a3b8" : m.color, beam: par ? "#7f1d1d" : (dmg >= 0.5 ? "#b45309" : "#1e293b"), platform: par ? "#7f1d1d" : "#1e293b", thruster: par ? "#475569" : "#f97316" };
    ctx.save(); ctx.translate(sx(bx), sy(by)); ctx.rotate(-bth);
    DATA.wamv_parts.forEach(pt => {
      ctx.beginPath();
      pt.pts.forEach((xy, k) => { const x = xy[0] * wScale, y = -xy[1] * wScale; if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
      ctx.closePath(); ctx.fillStyle = fillMap[pt.role]; ctx.fill(); ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 0.8; ctx.stroke();
    });
    ctx.restore();

    // 血条与标签
    const hp = Math.max(0, 1 - dmg);
    if (dmg > 0.001 || par) {
      ctx.fillStyle = "rgba(15,23,42,0.8)"; ctx.fillRect(sx(bx) - 14, sy(by) - 19, 28, 5);
      ctx.fillStyle = par ? "#dc2626" : (hp > 0.5 ? "#10b981" : "#f59e0b"); ctx.fillRect(sx(bx) - 13, sy(by) - 18, 26 * hp, 3);
    }
    ctx.fillStyle = par ? "#991b1b" : m.color; ctx.font = "bold 10.5px sans-serif";
    ctx.fillText(par ? `${m.name.split(" ")[0]} ☠` : `${m.name.split(" ")[0]} ${Math.round(hp*100)}%`, sx(bx) + 11, sy(by) - 8);

    const fin = tNow >= m.t_finish - 0.05;
    document.getElementById("st_" + m.slug).innerHTML = par ? `<span class="bad">☠ 瘫痪@${m.t_finish}s</span>` : (fin && m.success ? `<span class="ok">✓ 完赛</span>` : "航行中");
    document.getElementById("hp_" + m.slug).textContent = `${Math.round(hp * 100)}%`;
  });

  ctx.strokeStyle = "#334155"; ctx.lineWidth = 1.4; ctx.strokeRect(pad, pad, pw, ph);

  // 健康度曲线
  const hw = hcv.width, hh = hcv.height, pL = 38, pR = 16, pT = 12, pB = 22, bw = hw - pL - pR, bh = hh - pT - pB;
  const tMax = c.times[c.times.length - 1] || 1;
  const tx = t => pL + (t / tMax) * bw, ty = v => pT + bh - v * bh;
  hctx.clearRect(0, 0, hw, hh);
  [0, 0.5, 1.0].forEach(v => {
    hctx.strokeStyle = v === 0 ? "#dc2626" : "#e2e8f0"; hctx.beginPath(); hctx.moveTo(pL, ty(v)); hctx.lineTo(hw - pR, ty(v)); hctx.stroke();
    hctx.fillStyle = "#64748b"; hctx.font = "10px monospace"; hctx.textAlign = "right"; hctx.fillText(Math.round(v*100) + "%", pL - 5, ty(v) + 3);
  });
  c.methods.forEach(m => {
    hctx.strokeStyle = m.color; hctx.lineWidth = 2.2; hctx.beginPath();
    c.times.forEach((t, k) => { const x = tx(t), y = ty(Math.max(0, 1 - m.dmg[k])); if (k === 0) hctx.moveTo(x, y); else hctx.lineTo(x, y); });
    hctx.stroke();
  });
  hctx.strokeStyle = "#0f172a"; hctx.lineWidth = 1.5; hctx.beginPath(); hctx.moveTo(tx(tNow), pT); hctx.lineTo(tx(tNow), hh - pB); hctx.stroke();
}

function tick(ts) {
  if (playing) {
    if (lastTs !== null) {
      fi += ((ts - lastTs) / 1000 * Number(document.getElementById("spd").value)) / cur().dt_frame;
      if (fi >= cur().times.length - 1) { fi = cur().times.length - 1; playing = false; playBtn.textContent = "▶ 播放"; }
      sl.value = Math.round(fi); draw();
    }
    lastTs = ts;
  } else lastTs = null;
  requestAnimationFrame(tick);
}

playBtn.onclick = () => { if (!playing && fi >= cur().times.length - 1) fi = 0; playing = !playing; playBtn.textContent = playing ? "⏸ 暂停" : "▶ 播放"; };
document.getElementById("rstBtn").onclick = () => { playing = false; playBtn.textContent = "▶ 播放"; fi = 0; sl.value = 0; draw(); };
sl.oninput = () => { fi = Number(sl.value); draw(); };

buildTabs(); buildSummary(); buildTable();
const up = new URLSearchParams(location.search);
if (up.has("case")) { cIdx = Math.max(0, Math.min(DATA.cases.length - 1, Number(up.get("case")))); buildTabs(); buildTable(); }
sl.max = cur().times.length - 1;
if (up.has("t")) { fi = Math.max(0, Math.min(cur().times.length - 1, Number(up.get("t")) / cur().dt_frame)); sl.value = Math.round(fi); }
draw();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def main() -> None:
    suite = json.loads(project_path("Results/shared_scenes/dynamic_v2/full/core/test_single_leg.json").read_text(encoding="utf-8"))
    eval_root = project_path("Results/dynamic_v2_nowall_baselines/pretrain_eval")
    summary = json.loads((eval_root / "eval_summary.json").read_text(encoding="utf-8"))
    payload = {
        "wamv_parts": wamv_json_spec(5.0, 2.5),
        "cases": [_extract_case(suite, eval_root, spec) for spec in CASES],
        "summary": summary,
    }
    out = project_path("Results/dynamic_v2_nowall_baselines/diagnostics/pretrain_v2_nowall_comparison_wamv.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML_TEMPLATE.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))), encoding="utf-8")
    print(f"已生成预训练对比 WAM-V HTML5 动画: {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
