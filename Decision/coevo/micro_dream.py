"""微观 3-DOF 物理梦境反事实避险推演引擎（MBPO 范式，100% 因果观测驱动）。

核心作用：
  在 100% 完整闭环巡航（patrol8）训练期间，当高层梦境主动避险导致真实轨迹较少进入极限贴障状态时，
  直接从真实观测到的近障状态在微观 3-DOF 物理世界模型中分叉短视界（H=6 步 = 3.0 s）反事实推演：
    - 轻微扰动入场艏向/侧滑速度/相对位置（严格保持初始无碰撞净空 >= 0.45 m），模拟逼近动态障碍边缘的高危场景；
    - 使用当前实时底层策略在微梦境中闭环推进 10 子步精确 WAM-V 动力学、刚体弹性碰撞、损耗与 scheme_b 奖励；
    - 输出标准 45D local_goal 转移写入梦境经验池，与真实 patrol8 经验按比例混采，零额外真实环境步数、零单航段任务混入。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from Env.rewards import compute_learning_reward

# WAM-V 标称物理常量（与 Env/env.py Robot 严格一致）
_DT = 0.05
_SUBSTEPS = 10
_M = 400.0
_INV_M0_DT = _DT / 380.0
_INV_M1_DT = _DT / 400.0
_INV_M2_DT = _DT / 1430.0
_HALF_WIDTH = 1.25
_BOAT_RADIUS = float(math.hypot(5.0, 2.5) / 2.0)
_MIN_THRUST = -500.0
_MAX_THRUST = 1000.0
_RESTITUTION = 0.6
_TANGENTIAL_DAMPING = 0.15
_YAW_PERTURB = 0.25
_DMG_BASE = 0.08
_DMG_VEL_COEFF = 0.06
_DMG_COOLDOWN = 1.0


def _encode_micro_obs(
    x: float,
    y: float,
    theta: float,
    vrx: float,
    vry: float,
    yaw_r: float,
    t_l: float,
    t_r: float,
    cur_w: np.ndarray,
    target_w: np.ndarray,
    obs_list: list[list[float]],
    *,
    map_size: np.ndarray,
    sensor_range: float,
    max_objects: int = 5,
) -> np.ndarray:
    """将微梦境物理状态按 Env/observation.py 的 local_goal 协议编码为 45D float32 向量。"""
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    pos = np.array([x, y], dtype=np.float64)
    vg_w = np.array([vrx + float(cur_w[0]), vry + float(cur_w[1])], dtype=np.float64)
    ground_body = vg_w @ rot
    cur_body = cur_w @ rot
    target_body = (target_w - pos) @ rot

    # 筛选感知圈内障碍并按表面净空排序，保留最近 K=5 个
    visible = []
    for ox, oy, ovx, ovy, orad in obs_list:
        rel = (np.array([ox, oy], dtype=np.float64) - pos) @ rot
        dist = float(math.hypot(rel[0], rel[1]))
        if dist <= sensor_range + orad:
            vel_b = np.array([ovx, ovy], dtype=np.float64) @ rot
            visible.append((dist - orad - _BOAT_RADIUS, rel[0], rel[1], vel_b[0], vel_b[1], orad))
    visible.sort(key=lambda item: item[0])

    obs_rows = np.zeros((max_objects, 5), dtype=np.float32)
    obs_mask = np.zeros((max_objects,), dtype=np.float32)
    cnt = min(len(visible), max_objects)
    for k in range(cnt):
        _, rx, ry, rvx, rvy, rr = visible[k]
        obs_rows[k, 0] = rx / sensor_range
        obs_rows[k, 1] = ry / sensor_range
        obs_rows[k, 2] = rvx / 5.0
        obs_rows[k, 3] = rvy / 5.0
        obs_rows[k, 4] = rr / sensor_range
        obs_mask[k] = 1.0

    diag = float(math.hypot(float(map_size[0]), float(map_size[1])))
    ego = np.array(
        [
            x / float(map_size[0]),
            y / float(map_size[1]),
            s,
            c,
            ground_body[0] / 5.0,
            ground_body[1] / 5.0,
            yaw_r / 1.0,
            t_l / 1000.0,
            t_r / 1000.0,
        ],
        dtype=np.float32,
    )
    tb = (target_body / diag).astype(np.float32)
    cb = (cur_body / 5.0).astype(np.float32)
    return np.concatenate([ego, tb, tb, cb, obs_rows.reshape(-1), obs_mask]).astype(np.float32)


def _apply_bounce(
    vrx: float,
    vry: float,
    yaw_r: float,
    theta: float,
    nx: float,
    ny: float,
    ovx: float,
    ovy: float,
    cx: float,
    cy: float,
) -> tuple[float, float, float, float]:
    """严格对齐 Env/env.py Robot.apply_rigid_bounce 的刚体弹性碰撞反弹与偏航扰动。"""
    vgx = vrx + cx
    vgy = vry + cy
    rvx = vgx - ovx
    rvy = vgy - ovy
    vn = rvx * nx + rvy * ny
    v_imp = max(0.0, -vn)
    if vn < 0.0:
        tx, ty = -ny, nx
        vt = rvx * tx + rvy * ty
        vgx_new = vgx - (1.0 + _RESTITUTION) * vn * nx - _TANGENTIAL_DAMPING * vt * tx
        vgy_new = vgy - (1.0 + _RESTITUTION) * vn * ny - _TANGENTIAL_DAMPING * vt * ty
        vrx = vgx_new - cx
        vry = vgy_new - cy
        lever = math.cos(theta) * ny - math.sin(theta) * nx
        dr = float(np.clip(_YAW_PERTURB * v_imp * lever, -0.8, 0.8))
        yaw_r = float(np.clip(yaw_r + dr, -1.5, 1.5))
    return vrx, vry, yaw_r, v_imp


def _step_micro_physics(
    state_dict: dict[str, Any],
    action: np.ndarray,
    *,
    learning_reward_cfg: dict[str, Any],
    map_size: np.ndarray,
    visit_radius: float = 3.0,
) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
    """推进 1 个微梦境控制步（10 子步 = 0.5 s），严格对齐 Env/env.py 刚体反弹、损耗与 scheme_b 奖励。"""
    x = float(state_dict["x"])
    y = float(state_dict["y"])
    theta = float(state_dict["theta"])
    vrx = float(state_dict["vrx"])
    vry = float(state_dict["vry"])
    yaw_r = float(state_dict["yaw_r"])
    t_l = float(state_dict["t_l"])
    t_r = float(state_dict["t_r"])
    cur_w = state_dict["cur_w"]
    target_w = state_dict["target_w"]
    obs_list = [list(o) for o in state_dict["obs_list"]]
    damage = float(state_dict["damage"])
    sim_t = float(state_dict["sim_t"])
    last_dmg_t = dict(state_dict["last_dmg_t"])
    prev_step_coll = bool(state_dict["prev_step_coll"])
    last_dir = state_dict.get("last_dir", None)

    dist_before = float(math.hypot(target_w[0] - x, target_w[1] - y))
    step_coll = False
    out_of_bounds = False
    step_dmg = 0.0
    step_energy = 0.0
    step_smooth = 0.0
    paralyzed = False
    reached = False
    cx, cy = float(cur_w[0]), float(cur_w[1])
    w_map, h_map = float(map_size[0]), float(map_size[1])

    a = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
    dmg_before = damage

    for sub in range(_SUBSTEPS):
        prev_x, prev_y = x, y
        # 1. 位姿积分（严格保留 Env/env.py 旧速度 -> 位姿 -> 推力 -> 新速度次序）
        vgx = vrx + cx
        vgy = vry + cy
        x += vgx * _DT
        y += vgy * _DT
        theta = (theta + yaw_r * _DT) % (2.0 * math.pi)
        sim_t += _DT

        # 2. 更新推力（仅首子步）
        if sub == 0:
            t_l = float(np.clip(t_l + 500.0 * a[0], _MIN_THRUST, _MAX_THRUST))
            t_r = float(np.clip(t_r + 500.0 * a[1], _MIN_THRUST, _MAX_THRUST))

        # 3. 3-DOF 水动力更新
        dmg_eff = max(0.0, 1.0 - damage)
        dmg_damp = 1.0 + 0.5 * damage
        c, s = math.cos(theta), math.sin(theta)
        u_r = c * vrx + s * vry
        v_r = -s * vrx + c * vry
        u = c * vgx + s * vgy
        v = -s * vgx + c * vgy
        f_l = t_l * dmg_eff
        f_r = t_r * dmg_eff

        rhs0 = _M * yaw_r * v - dmg_damp * (100.0 + 150.0 * abs(u_r)) * u_r + (f_l + f_r)
        rhs1 = -_M * yaw_r * u + 20.0 * u_r * yaw_r - dmg_damp * (100.0 + 150.0 * abs(v_r)) * v_r
        rhs2 = -20.0 * u_r * v_r - dmg_damp * (980.0 + 950.0 * abs(yaw_r)) * yaw_r + (f_l - f_r) * _HALF_WIDTH

        u_r_new = u_r + rhs0 * _INV_M0_DT
        v_r_new = v_r + rhs1 * _INV_M1_DT
        yaw_r = yaw_r + rhs2 * _INV_M2_DT
        vrx = c * u_r_new - s * v_r_new
        vry = s * u_r_new + c * v_r_new
        sub_thrust_abs = abs(t_l) + abs(t_r)

        # 4. 推进可见障碍物并解算刚体弹性碰撞与损耗
        for o in obs_list:
            o[0] = float(np.clip(o[0] + o[2] * _DT, o[4], w_map - o[4]))
            o[1] = float(np.clip(o[1] + o[3] * _DT, o[4], h_map - o[4]))

        # 边界反弹（不计损耗，计 boundary_penalty）
        if x < _BOAT_RADIUS or x > w_map - _BOAT_RADIUS:
            out_of_bounds = True
            nx = 1.0 if x < _BOAT_RADIUS else -1.0
            x = _BOAT_RADIUS if x < _BOAT_RADIUS else (w_map - _BOAT_RADIUS)
            vrx, vry, yaw_r, _ = _apply_bounce(vrx, vry, yaw_r, theta, nx, 0.0, 0.0, 0.0, cx, cy)
        if y < _BOAT_RADIUS or y > h_map - _BOAT_RADIUS:
            out_of_bounds = True
            ny = 1.0 if y < _BOAT_RADIUS else -1.0
            y = _BOAT_RADIUS if y < _BOAT_RADIUS else (h_map - _BOAT_RADIUS)
            vrx, vry, yaw_r, _ = _apply_bounce(vrx, vry, yaw_r, theta, 0.0, ny, 0.0, 0.0, cx, cy)

        # 障碍刚体分离、法向反弹与法向撞击速率损耗
        for idx_o, o in enumerate(obs_list):
            dx = x - o[0]
            dy = y - o[1]
            dist = math.hypot(dx, dy)
            min_d = _BOAT_RADIUS + o[4]
            if dist <= min_d:
                step_coll = True
                if dist > 1e-9:
                    nx, ny = dx / dist, dy / dist
                else:
                    nx, ny = 1.0, 0.0
                x = float(np.clip(o[0] + nx * (min_d + 1e-3), _BOAT_RADIUS, w_map - _BOAT_RADIUS))
                y = float(np.clip(o[1] + ny * (min_d + 1e-3), _BOAT_RADIUS, h_map - _BOAT_RADIUS))

                vrx, vry, yaw_r, v_imp = _apply_bounce(vrx, vry, yaw_r, theta, nx, ny, o[2], o[3], cx, cy)
                # 同源冷却窗计损
                if sim_t - last_dmg_t.get(idx_o, -1e9) >= _DMG_COOLDOWN - 1e-9:
                    delta = _DMG_BASE + _DMG_VEL_COEFF * (v_imp ** 2)
                    prev_d = damage
                    damage = min(1.0, damage + delta)
                    step_dmg += damage - prev_d
                    last_dmg_t[idx_o] = sim_t
                    if damage >= 1.0 - 1e-9:
                        damage = 1.0
                        t_l = 0.0
                        t_r = 0.0
                        paralyzed = True
                        break

        step_energy += sub_thrust_abs * _DT
        disp_x, disp_y = x - prev_x, y - prev_y
        disp_d = math.hypot(disp_x, disp_y)
        if disp_d > 1e-9:
            cur_dir = math.atan2(disp_y, disp_x)
            if last_dir is not None:
                turn = ((cur_dir - last_dir + math.pi) % (2.0 * math.pi)) - math.pi
                step_smooth += turn * turn
            last_dir = cur_dir

        if paralyzed:
            break

        if math.hypot(target_w[0] - x, target_w[1] - y) <= visit_radius:
            reached = True
            break

    dist_after = float(math.hypot(target_w[0] - x, target_w[1] - y))
    raw_r = -0.1 + (dist_before - dist_after)
    if reached:
        raw_r += 10.0
    if paralyzed:
        raw_r -= 100.0
    if step_coll:
        raw_r -= 50.0
    if out_of_bounds:
        raw_r -= 1.0

    info_like = {
        "energy_proxy": step_energy,
        "path_smoothness": step_smooth,
        "damage": damage,
        "step_damage": step_dmg,
        "step_collision": step_coll,
        "paralyzed": paralyzed,
        "reached": reached,
    }
    before_m = {"energy_proxy": 0.0, "path_smoothness": 0.0, "damage": dmg_before}
    r_shaped, _ = compute_learning_reward(
        raw_r,
        before_m,
        info_like,
        learning_reward_cfg,
        prev_step_collision=prev_step_coll,
        native_collision_penalty=-50.0,
    )

    nxt = {
        "x": x,
        "y": y,
        "theta": theta,
        "vrx": vrx,
        "vry": vry,
        "yaw_r": yaw_r,
        "t_l": t_l,
        "t_r": t_r,
        "cur_w": cur_w,
        "target_w": target_w,
        "obs_list": obs_list,
        "damage": damage,
        "sim_t": sim_t,
        "last_dmg_t": last_dmg_t,
        "prev_step_coll": step_coll,
        "last_dir": last_dir,
    }
    # 在 patrol8 全任务中，到达中途点并不终止（需保留 Critic bootstrap）；仅瘫痪为吸收终止态
    return nxt, float(r_shaped), bool(paralyzed), info_like


class MicroDreamImaginer:
    """从真实 patrol8 因果近障观测出发，在 3-DOF 微梦境中生成反事实短视界避险转移。"""

    def __init__(
        self,
        *,
        learning_reward_cfg: dict[str, Any],
        map_size: tuple[float, float] = (200.0, 200.0),
        sensor_range: float = 20.0,
        visit_radius: float = 3.0,
        horizon: int = 6,
        seed: int = 0,
    ):
        self.learning_reward_cfg = dict(learning_reward_cfg)
        self.map_size = np.asarray(map_size, dtype=np.float64)
        self.sensor_range = float(sensor_range)
        self.visit_radius = float(visit_radius)
        self.horizon = int(horizon)
        self.rng = np.random.default_rng(int(seed))

    def _build_counterfactual_start(
        self,
        raw_obs: dict[str, Any],
        damage: float,
    ) -> dict[str, Any] | None:
        """基于真实局部观测构造一个物理合法（初始净空 >= 0.55 m）但逼近障碍边缘的反事实起点。"""
        mask = np.asarray(raw_obs["obstacle_mask"], dtype=np.int8)
        if not np.any(mask):
            return None
        ego = np.asarray(raw_obs["ego"], dtype=np.float64)
        x0, y0 = float(ego[0]), float(ego[1])
        sin0, cos0 = float(ego[2]), float(ego[3])
        theta0 = math.atan2(sin0, cos0) % (2.0 * math.pi)
        rot = np.array([[cos0, -sin0], [sin0, cos0]], dtype=np.float64)
        pos0 = np.array([x0, y0], dtype=np.float64)

        cur_w = rot @ np.asarray(raw_obs["current"], dtype=np.float64)
        vg_w = rot @ np.asarray(ego[4:6], dtype=np.float64)
        vr_w = vg_w - cur_w
        target_w = pos0 + rot @ np.asarray(raw_obs["target"], dtype=np.float64)
        if float(np.linalg.norm(target_w - pos0)) < self.visit_radius + 3.0:
            return None

        rows = np.asarray(raw_obs["obstacles"], dtype=np.float64)
        obs_list: list[list[float]] = []
        best_clear = float("inf")
        nearest_obs = None
        for k in np.flatnonzero(mask):
            op = pos0 + rot @ rows[k, :2]
            ov = rot @ rows[k, 2:4]
            orad = float(rows[k, 4])
            obs_list.append([float(op[0]), float(op[1]), float(ov[0]), float(ov[1]), orad])
            cl = float(math.hypot(op[0] - x0, op[1] - y0)) - orad - _BOAT_RADIUS
            if cl < best_clear:
                best_clear = cl
                nearest_obs = (op, orad)

        if nearest_obs is None or best_clear < 0.55 or best_clear > 14.0:
            return None

        # 反事实扰动：让船体朝向更偏近最近障碍边缘、或轻微侧向平移靠近（确保所有障碍初始净空仍 >= 0.55 m）
        op, orad = nearest_obs
        vec_to_obs = op - pos0
        dist_o = max(1e-6, float(np.linalg.norm(vec_to_obs)))
        u_obs = vec_to_obs / dist_o
        phi_obs = math.atan2(float(vec_to_obs[1]), float(vec_to_obs[0]))

        # 1) 航向扰动：部分拉向障碍中心或切线边缘（±0.20..0.48 rad）
        d_ang = ((phi_obs - theta0 + math.pi) % (2.0 * math.pi)) - math.pi
        pull = float(self.rng.uniform(0.25, 0.55))
        jitter = float(self.rng.uniform(-0.22, 0.22))
        theta_cf = (theta0 + pull * d_ang + jitter) % (2.0 * math.pi)

        # 2) 轻微推进靠近障碍（最多消耗当前剩余净空的 45%，严格保留 >= 0.55 m 合法净空）
        max_shift = max(0.0, min(2.2, (best_clear - 0.55) * 0.45))
        shift = float(self.rng.uniform(0.0, max_shift)) if max_shift > 0.1 else 0.0
        pos_cf = pos0 + shift * u_obs
        pos_cf[0] = float(np.clip(pos_cf[0], _BOAT_RADIUS + 0.5, float(self.map_size[0]) - _BOAT_RADIUS - 0.5))
        pos_cf[1] = float(np.clip(pos_cf[1], _BOAT_RADIUS + 0.5, float(self.map_size[1]) - _BOAT_RADIUS - 0.5))
        # 二次核验所有可见障碍的初始净空
        for ox, oy, _, _, rr in obs_list:
            if math.hypot(pos_cf[0] - ox, pos_cf[1] - oy) - rr - _BOAT_RADIUS < 0.50:
                pos_cf = pos0.copy()
                break

        # 3) 速度与当地流微扰（保持真实 WAM-V 速度包络）
        spd = max(0.8, min(2.8, float(np.linalg.norm(vr_w)) + float(self.rng.uniform(-0.2, 0.45))))
        vrx_cf = spd * math.cos(theta_cf)
        vry_cf = spd * math.sin(theta_cf)
        cur_cf = np.clip(cur_w + self.rng.normal(0.0, 0.12, size=2), -1.25, 1.25)

        return {
            "x": float(pos_cf[0]),
            "y": float(pos_cf[1]),
            "theta": float(theta_cf),
            "vrx": float(vrx_cf),
            "vry": float(vry_cf),
            "yaw_r": float(np.clip(float(ego[6]) + float(self.rng.normal(0.0, 0.08)), -0.6, 0.6)),
            "t_l": float(ego[7]),
            "t_r": float(ego[8]),
            "cur_w": cur_cf,
            "target_w": target_w,
            "obs_list": obs_list,
            "damage": float(np.clip(damage, 0.0, 0.65)),
            "sim_t": 0.0,
            "last_dmg_t": {},
            "prev_step_coll": False,
        }

    @torch.no_grad()
    def imagine_batch(
        self,
        agent: Any,
        seed_snapshots: list[tuple[dict[str, Any], float]],
        *,
        noise_std: float = 0.08,
    ) -> list[dict[str, Any]]:
        """对一批真实近障快照并行执行 H 步微梦境反事实推演，返回标准 TD3 transition 列表。"""
        active_states: list[dict[str, Any]] = []
        for raw_obs, dmg in seed_snapshots:
            st0 = self._build_counterfactual_start(raw_obs, dmg)
            if st0 is not None:
                active_states.append(st0)
        if not active_states:
            return []

        transitions: list[dict[str, Any]] = []
        encoded = [
            _encode_micro_obs(
                st["x"], st["y"], st["theta"], st["vrx"], st["vry"], st["yaw_r"],
                st["t_l"], st["t_r"], st["cur_w"], st["target_w"], st["obs_list"],
                map_size=self.map_size, sensor_range=self.sensor_range,
            )
            for st in active_states
        ]

        for h in range(self.horizon):
            if not active_states:
                break
            batch_s = np.stack(encoded, axis=0)
            acts = agent.act_batch(batch_s, deterministic=True)
            if noise_std > 0.0:
                acts = np.clip(
                    acts + self.rng.normal(0.0, float(noise_std), size=acts.shape), -1.0, 1.0
                ).astype(np.float32)

            next_active: list[dict[str, Any]] = []
            next_encoded: list[np.ndarray] = []
            for idx, st in enumerate(active_states):
                nxt_st, r_val, term, step_info = _step_micro_physics(
                    st,
                    acts[idx],
                    learning_reward_cfg=self.learning_reward_cfg,
                    map_size=self.map_size,
                    visit_radius=self.visit_radius,
                )
                ns_vec = _encode_micro_obs(
                    nxt_st["x"], nxt_st["y"], nxt_st["theta"], nxt_st["vrx"], nxt_st["vry"], nxt_st["yaw_r"],
                    nxt_st["t_l"], nxt_st["t_r"], nxt_st["cur_w"], nxt_st["target_w"], nxt_st["obs_list"],
                    map_size=self.map_size, sensor_range=self.sensor_range,
                )
                reached_flag = bool(step_info.get("reached", False))
                trunc = bool((not term) and (reached_flag or h == self.horizon - 1))
                transitions.append({
                    "state": encoded[idx],
                    "action": acts[idx],
                    "reward": float(r_val),
                    "next_state": ns_vec,
                    "terminated": bool(term),
                    "truncated": trunc,
                })
                if not term and not reached_flag:
                    next_active.append(nxt_st)
                    next_encoded.append(ns_vec)
            active_states = next_active
            encoded = next_encoded

        return transitions
