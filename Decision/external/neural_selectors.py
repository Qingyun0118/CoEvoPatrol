"""神经组合优化类外部基线决策器（AM、POMO、NAR4TSP、Yue Liu SR-GAT-POMO 及其 Oracle-Current 消融版）。

统一采用到点闭环重规划（与我方决策器触发时机完全一致），并精确记录推理耗时 IT 与轨迹追踪 trace。
"""

from __future__ import annotations

import copy
import hashlib
from numbers import Number
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import torch

from . import EXTERNAL_NEURAL_STRATEGIES, LIU_ROLLOUT_STRATEGY
from .cost_models import build_liu_sr_matrix, eval_open_tour_cost
from .neural_models import NAR4TSPNet, OpenAttentionTSPNet

BASE_ENV_METRICS = ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")
_EXTERNAL_NET_CACHE: dict[tuple[str, str], tuple[str, torch.nn.Module]] = {}


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_cached_external_net(strategy: str, model_path: str, device: str) -> torch.nn.Module:
    from runtime import project_path

    resolved = str(project_path(model_path).resolve())
    file_sha = _file_sha256(resolved)
    key = (resolved, str(device))
    cached = _EXTERNAL_NET_CACHE.get(key)
    if cached is not None and cached[0] == file_sha:
        return cached[1]
    if strategy == "ext_nar4tsp":
        net = NAR4TSPNet.load(resolved, device=device)
    else:
        net = OpenAttentionTSPNet.load(resolved, device=device)
    _EXTERNAL_NET_CACHE[key] = (file_sha, net)
    return net


DEFAULT_EXTERNAL_NEURAL_SETTINGS = {
    "strategy": "ext_liu_gat_pomo",
    "version": 1,
    "model_path": None,
    "device": "cpu",
    "num_samples": 32,  # POMO 与 Yue Liu 论文推荐 K=32 并行采样重排；AM 与 NAR4TSP 默认贪心/单路
    "nominal_speed": 2.5,
    "liu_c_max": 400.0,
    "liu_alpha": 1.5,
    "liu_collision_penalty": 1e4,
    "oracle_current": False,  # 仅 ext_liu_gat_pomo_oracle 与忠实原文 GRL-EF(TD3-rollout) 允许为 True
    "replan_mode": "closed_loop",  # closed_loop（到点重规划）或 open_loop（出发前一次性规划）
    "stochastic_sampling": False,  # True 时按原文固定起点多轨迹随机采样（无首步强制多样/贪心前缀）
    "seed": 0,
}


def resolve_external_neural_config(settings=None) -> dict:
    resolved = copy.deepcopy(DEFAULT_EXTERNAL_NEURAL_SETTINGS)
    if settings:
        resolved.update(copy.deepcopy(settings))
    if resolved.get("version", 1) != 1:
        raise ValueError("不支持的外部神经基线配置版本")
    strategy = resolved.get("strategy")
    if strategy not in EXTERNAL_NEURAL_STRATEGIES:
        raise ValueError(f"未知外部神经基线策略：{strategy}")
    if strategy == "ext_liu_gat_pomo_oracle":
        resolved["oracle_current"] = True
    elif strategy == "ext_liu_gat_pomo":
        resolved["oracle_current"] = False
    elif strategy == LIU_ROLLOUT_STRATEGY:
        resolved["oracle_current"] = bool(resolved.get("oracle_current", True))
    replan_mode = str(resolved.get("replan_mode", "closed_loop"))
    if replan_mode not in ("closed_loop", "open_loop"):
        raise ValueError(f"不支持的 replan_mode：{replan_mode}")
    resolved["replan_mode"] = replan_mode
    resolved["stochastic_sampling"] = bool(resolved.get("stochastic_sampling", False))
    for key in ("nominal_speed", "liu_c_max", "liu_alpha", "liu_collision_penalty"):
        val = resolved.get(key)
        if isinstance(val, bool) or not isinstance(val, Number) or not np.isfinite(val) or val <= 0:
            raise ValueError(f"{key} 必须为正有限数")
    k_val = resolved.get("num_samples", 32)
    if isinstance(k_val, bool) or not isinstance(k_val, int) or k_val <= 0:
        raise ValueError("num_samples 必须为正整数")
    return resolved


class ExternalNeuralSelector:
    """封装 AM、POMO、NAR4TSP 与 Yue Liu (Edge-GAT-POMO) 的闭环决策选择器。"""

    def __init__(
        self,
        config: dict,
        net: torch.nn.Module | None = None,
        oracle_flow_fn: Callable[[float, float], np.ndarray] | None = None,
    ):
        self.config = resolve_external_neural_config(config)
        self.strategy = self.config["strategy"]
        self.device = torch.device(self.config["device"])
        self.oracle_flow_fn = oracle_flow_fn if self.config.get("oracle_current") else None
        self.rollout_ranker = None

        if net is not None:
            self.net = net.to(self.device).eval()
        else:
            m_path = self.config.get("model_path")
            if not m_path:
                raise ValueError(f"{self.strategy} 需要提供已训练的 model_path")
            self.net = _load_cached_external_net(self.strategy, m_path, str(self.device))
        self.reset()

    def set_oracle_flow_fn(self, fn: Callable[[float, float], np.ndarray] | None):
        """仅用于 ext_liu_gat_pomo_oracle 消融评估注入当前场景流场查询函数。"""
        if self.config.get("oracle_current"):
            self.oracle_flow_fn = fn

    def reset(self):
        self.trace = []
        self._pending = None
        self._open_loop_plan = None
        self._counts = {
            "decision_count": 0,
            "planning_seconds": 0.0,
            "rollout_seconds": 0.0,
            "infeasible_candidates": 0,
            "fallback_count": 0,
            "infeasible_tours": 0,
        }

    def _close_previous(self, context: dict):
        if self._pending is None:
            return
        index, before = self._pending
        actual = [float(context["metrics"][m]) - before[i] for i, m in enumerate(BASE_ENV_METRICS)]
        ev = self.trace[index]
        ev["actual_costs"] = actual
        chosen = ev["chosen_index"]
        if chosen >= 0:
            ev["actual_target_reached"] = bool(np.asarray(context["visited"])[chosen])
        else:
            ev["actual_target_reached"] = bool(context.get("success", False))
        self._pending = None

    def finish(self, context: dict):
        self._close_previous(context)

    def summary(self) -> dict:
        return {"strategy": self.strategy, **self._counts}

    @torch.no_grad()
    def __call__(self, context: dict) -> int:
        started = perf_counter()
        remaining = sorted(int(i) for i in np.flatnonzero(np.asarray(context["visited"]) == 0))
        self._close_previous(context)

        pos0 = np.asarray(context["position"], dtype=np.float64).reshape(2)
        goal_pos = np.asarray(context["goal"], dtype=np.float64).reshape(2)
        current = np.asarray(context["current"], dtype=np.float64).reshape(2)
        points = np.asarray(context["waypoints"], dtype=np.float64).reshape(-1, 2)
        map_size = np.asarray(context["map_size"], dtype=np.float64).reshape(2)

        # Open-loop（原文 Fig. 2(b)）：出发前已锁定完整访问顺序，到点后直接顺序取下一未访点，不再重排
        if self.config.get("replan_mode") == "open_loop" and self._open_loop_plan is not None:
            visited_arr = np.asarray(context["visited"])
            rem_plan = [int(idx) for idx in self._open_loop_plan if idx >= 0 and not visited_arr[idx]]
            chosen = rem_plan[0] if rem_plan else -1
            elapsed = perf_counter() - started
            self.trace.append(
                {
                    "chosen_index": int(chosen),
                    "planned_sequence": rem_plan + [-1],
                    "planning_seconds": elapsed,
                    "tour_score": 0.0,
                    "step_count": int(context["step_count"]),
                    "position": pos0.tolist(),
                    "current": current.tolist(),
                    "forced_goal": chosen < 0,
                    "open_loop_cached": True,
                }
            )
            self._pending = (len(self.trace) - 1, [float(context["metrics"][k]) for k in BASE_ENV_METRICS])
            self._counts["planning_seconds"] += elapsed
            return int(chosen)

        m = len(remaining)
        if m == 0:
            elapsed = perf_counter() - started
            self.trace.append(
                {
                    "chosen_index": -1,
                    "planned_sequence": [-1],
                    "planning_seconds": elapsed,
                    "tour_score": 0.0,
                    "step_count": int(context["step_count"]),
                    "position": pos0.tolist(),
                    "current": current.tolist(),
                    "forced_goal": True,
                }
            )
            if self.config.get("replan_mode") == "open_loop":
                self._open_loop_plan = [-1]
            self._pending = (len(self.trace) - 1, [float(context["metrics"][k]) for k in BASE_ENV_METRICS])
            self._counts["decision_count"] += 1
            self._counts["planning_seconds"] += elapsed
            return -1

        if m == 1:
            chosen = remaining[0]
            elapsed = perf_counter() - started
            self.trace.append(
                {
                    "chosen_index": int(chosen),
                    "planned_sequence": [int(chosen), -1],
                    "planning_seconds": elapsed,
                    "tour_score": 0.0,
                    "step_count": int(context["step_count"]),
                    "position": pos0.tolist(),
                    "current": current.tolist(),
                    "forced_goal": False,
                }
            )
            if self.config.get("replan_mode") == "open_loop":
                self._open_loop_plan = [int(chosen), -1]
            self._pending = (len(self.trace) - 1, [float(context["metrics"][k]) for k in BASE_ENV_METRICS])
            self._counts["decision_count"] += 1
            self._counts["planning_seconds"] += elapsed
            return int(chosen)

        nodes = np.vstack([pos0[None, :], points[remaining], goal_pos[None, :]])  # (m+2, 2)
        nodes_norm = (nodes / map_size[None, :]).astype(np.float32)
        xy_t = torch.as_tensor(nodes_norm[None, ...], dtype=torch.float32, device=self.device)
        start_idx, goal_idx = 0, m + 1
        infeas = 0

        rollout = None
        if self.strategy in ("ext_liu_gat_pomo", "ext_liu_gat_pomo_oracle", LIU_ROLLOUT_STRATEGY):
            cost_mat, coll_mat = build_liu_sr_matrix(
                nodes,
                current_local=current,
                obstacles=context["obstacles"],
                boat_radius=float(context["boat_radius"]),
                nominal_speed=float(self.config["nominal_speed"]),
                c_max=float(self.config["liu_c_max"]),
                alpha=float(self.config["liu_alpha"]),
                collision_penalty=float(self.config["liu_collision_penalty"]),
                oracle_flow_fn=self.oracle_flow_fn,
            )
            infeas = int(np.sum(coll_mat[0, 1 : m + 1] == 1))
            ec_t = torch.as_tensor(cost_mat[None, ...], dtype=torch.float32, device=self.device)
            ex_t = torch.as_tensor(coll_mat[None, ...], dtype=torch.float32, device=self.device)
            k_samp = int(self.config["num_samples"])
            local_gen = torch.Generator(device=self.device)
            local_gen.manual_seed(int(self.config.get("seed", 0)) + self._counts["decision_count"] * 997 + m * 31)
            use_stochastic = bool(self.config.get("stochastic_sampling", False))
            out = self.net.decode(
                xy_t,
                ec_t,
                ex_t,
                num_samples=k_samp,
                greedy=(k_samp == 1),
                first_step_diverse=(False if use_stochastic else (k_samp >= m)),
                pomo_greedy_prefix=(False if use_stochastic else (k_samp >= m)),
                generator=local_gen,
            )
            seqs = out["seq"][0].cpu().numpy()  # (K, m)
            rollout_elapsed = 0.0
            if self.strategy == LIU_ROLLOUT_STRATEGY:
                if self.rollout_ranker is None:
                    raise RuntimeError("GRL-EF 仿真重排需要评估入口绑定共享控制器和仿真环境")
                routes = [tuple(remaining[int(node) - 1] for node in seq) for seq in seqs]
                # GRL-EF 的规划推理耗时仅计入高层规划（边矩阵构建 + GAT-POMO 解码与候选提取），
                # 不计入底层控制器仿真重排运行时间，以便与其余外部基线公平比较高层决策规划耗时。
                t_rollout_start = perf_counter()
                rollout = self.rollout_ranker(routes)
                rollout_elapsed = perf_counter() - t_rollout_start
                winner = rollout["candidates"][rollout["winner_index"]]
                planned = winner["planned_sequence"]
                best_cost = winner["actual_cost"]
            else:
                # 原适配版复用候选生成时的解析代价矩阵。
                best_seq = None
                best_cost = float("inf")
                for seq in seqs:
                    s_list = [int(x) for x in seq]
                    c_val = eval_open_tour_cost(cost_mat, s_list, start_idx, goal_idx)
                    if c_val < best_cost:
                        best_cost = c_val
                        best_seq = s_list
        else:
            # 纯几何神经基线（AM / POMO / NAR4TSP）：仅用欧氏距离矩阵重排或单路贪心
            diff = nodes[:, None, :] - nodes[None, :, :]
            euc_mat = np.linalg.norm(diff, axis=-1)
            if self.strategy == "ext_am":
                out = self.net.decode(xy_t, num_samples=1, greedy=True)
                best_seq = [int(x) for x in out["seq"][0, 0].cpu().numpy()]
                best_cost = eval_open_tour_cost(euc_mat, best_seq, start_idx, goal_idx)
            elif self.strategy == "ext_nar4tsp":
                out = self.net.decode(xy_t, num_samples=1, greedy=True)
                best_seq = [int(x) for x in out["seq"][0, 0].cpu().numpy()]
                best_cost = eval_open_tour_cost(euc_mat, best_seq, start_idx, goal_idx)
            else:
                # ext_pomo: 并行 K 路采样（前 m 路标准 POMO 多起点贪心 + 其余局部确定性采样）并按欧氏路径长度择优
                k_samp = int(self.config["num_samples"])
                local_gen = torch.Generator(device=self.device)
                local_gen.manual_seed(int(self.config.get("seed", 0)) + self._counts["decision_count"] * 997 + m * 31)
                out = self.net.decode(
                    xy_t,
                    num_samples=k_samp,
                    greedy=(k_samp == 1),
                    first_step_diverse=(k_samp >= m),
                    pomo_greedy_prefix=(k_samp >= m),
                    generator=local_gen,
                )
                seqs = out["seq"][0].cpu().numpy()
                best_seq = None
                best_cost = float("inf")
                for k in range(len(seqs)):
                    s_list = [int(x) for x in seqs[k]]
                    c_val = eval_open_tour_cost(euc_mat, s_list, start_idx, goal_idx)
                    if c_val < best_cost:
                        best_cost = c_val
                        best_seq = s_list

        if rollout is None:
            rollout_elapsed = 0.0
            assert best_seq is not None
            planned = [remaining[u - 1] for u in best_seq] + [-1]
        if self.config.get("replan_mode") == "open_loop":
            self._open_loop_plan = [int(x) for x in planned]
        chosen = planned[0]
        elapsed = max(0.0, (perf_counter() - started) - rollout_elapsed)
        event = {
            "chosen_index": int(chosen),
            "planned_sequence": planned,
            "planning_seconds": elapsed,
            "tour_score": float(best_cost),
            "infeasible_candidates": infeas,
            "step_count": int(context["step_count"]),
            "position": pos0.tolist(),
            "current": current.tolist(),
            "forced_goal": False,
        }
        if rollout is not None:
            event["rollout_seconds"] = rollout_elapsed
            event["rollout_rerank"] = rollout
        self.trace.append(event)
        self._pending = (len(self.trace) - 1, [float(context["metrics"][k]) for k in BASE_ENV_METRICS])
        self._counts["decision_count"] += 1
        self._counts["planning_seconds"] += elapsed
        self._counts["rollout_seconds"] += rollout_elapsed
        self._counts["infeasible_candidates"] += infeas
        return int(chosen)
