"""快速非对称开放路径 TSP 求解器（n<=10 精确 Held-Karp DP，n>10 多起点 Or-opt/2-opt）与规划遗憾计算。"""

from __future__ import annotations

import numpy as np


def _solve_exact_dp(cost: np.ndarray) -> tuple[list[int], float]:
    """精确 Held-Karp 动态规划：从节点 0 出发，访问 1..n 后返回节点 n+1。"""
    n = int(cost.shape[0]) - 2
    if n <= 0:
        return [], float(cost[0, 1]) if cost.shape[0] >= 2 else 0.0
    if n == 1:
        return [1], float(cost[0, 1] + cost[1, 2])

    goal = n + 1
    full_mask = (1 << n) - 1
    inf = 1e18
    dp = np.full((1 << n, n), inf, dtype=np.float64)
    parent = np.full((1 << n, n), -1, dtype=np.int32)

    for i in range(n):
        dp[1 << i, i] = float(cost[0, i + 1])

    # 按掩码递增遍历（天然保证子集先于超集求解）
    edge_mat = cost[1 : n + 1, 1 : n + 1]
    for mask in range(1, full_mask + 1):
        row = dp[mask]
        active = np.flatnonzero(row < inf * 0.5)
        if len(active) == 0:
            continue
        rem_bits = full_mask ^ mask
        if rem_bits == 0:
            continue
        # 遍历未访问节点 j
        tmp = rem_bits
        while tmp:
            lowbit = tmp & -tmp
            j = lowbit.bit_length() - 1
            tmp ^= lowbit
            nmask = mask | lowbit
            cands = row[active] + edge_mat[active, j]
            best_pos = int(np.argmin(cands))
            best_val = float(cands[best_pos])
            if best_val < dp[nmask, j]:
                dp[nmask, j] = best_val
                parent[nmask, j] = int(active[best_pos])

    final_costs = dp[full_mask] + cost[1 : n + 1, goal]
    last = int(np.argmin(final_costs))
    best_total = float(final_costs[last])

    # 回溯最优访问顺序（1..n 编号）
    order = []
    mask = full_mask
    cur = last
    while cur >= 0:
        order.append(cur + 1)
        prev = int(parent[mask, cur])
        mask ^= 1 << cur
        cur = prev
    order.reverse()
    return order, best_total


def _tour_cost(order: list[int], cost: np.ndarray) -> float:
    goal = cost.shape[0] - 1
    if not order:
        return float(cost[0, goal])
    total = float(cost[0, order[0]])
    for i in range(len(order) - 1):
        total += float(cost[order[i], order[i + 1]])
    total += float(cost[order[-1], goal])
    return total


def _polish_asymmetric(order: list[int], cost: np.ndarray, max_rounds: int = 8) -> tuple[list[int], float]:
    """非对称 Or-opt（1/2 节点重插）+ 2-opt 局部精炼。"""
    best = list(order)
    best_c = _tour_cost(best, cost)
    n = len(best)
    if n <= 2:
        return best, best_c

    for _ in range(max_rounds):
        improved = False
        # 1. Or-opt（单点与双点片段重插，对非对称矩阵极其有效）
        for seg_len in (1, 2):
            if n <= seg_len:
                continue
            for i in range(n - seg_len + 1):
                seg = best[i : i + seg_len]
                rest = best[:i] + best[i + seg_len :]
                for j in range(len(rest) + 1):
                    if j == i:
                        continue
                    cand = rest[:j] + seg + rest[j:]
                    c_val = _tour_cost(cand, cost)
                    if c_val + 1e-9 < best_c:
                        best, best_c = cand, c_val
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue
        # 2. 非对称 2-opt 反转检验
        for i in range(n - 1):
            for j in range(i + 1, n):
                cand = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                c_val = _tour_cost(cand, cost)
                if c_val + 1e-9 < best_c:
                    best, best_c = cand, c_val
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return best, best_c


def _solve_heuristic_multistart(cost: np.ndarray) -> tuple[list[int], float]:
    """适用于 n > 10 的多起点最近邻 + 最便宜插入 + Or-opt/2-opt 精炼。"""
    n = int(cost.shape[0]) - 2
    goal = n + 1
    nodes = list(range(1, n + 1))

    # 选首跳代价最低的前 6 个起点做多起点搜索
    first_order = np.argsort(cost[0, 1 : n + 1]) + 1
    starts = [int(x) for x in first_order[: min(6, n)]]

    best_tour: list[int] = nodes
    best_cost = float("inf")

    for st in starts:
        # 构造方法 A：贪心最近邻
        unvis = set(nodes)
        unvis.remove(st)
        tour = [st]
        cur = st
        while unvis:
            nxt = min(unvis, key=lambda j: float(cost[cur, j]))
            tour.append(nxt)
            unvis.remove(nxt)
            cur = nxt
        tour, c_val = _polish_asymmetric(tour, cost)
        if c_val < best_cost:
            best_tour, best_cost = tour, c_val

        # 构造方法 B：最便宜插入
        unvis2 = set(nodes)
        unvis2.remove(st)
        tour2 = [st]
        while unvis2:
            best_ins_node = -1
            best_ins_pos = 0
            best_ins_delta = float("inf")
            for u in unvis2:
                for pos in range(len(tour2) + 1):
                    prev_n = 0 if pos == 0 else tour2[pos - 1]
                    next_n = goal if pos == len(tour2) else tour2[pos]
                    delta = float(cost[prev_n, u] + cost[u, next_n] - cost[prev_n, next_n])
                    if delta < best_ins_delta:
                        best_ins_delta = delta
                        best_ins_node = u
                        best_ins_pos = pos
            tour2.insert(best_ins_pos, best_ins_node)
            unvis2.remove(best_ins_node)
        tour2, c_val2 = _polish_asymmetric(tour2, cost)
        if c_val2 < best_cost:
            best_tour, best_cost = tour2, c_val2

    return best_tour, best_cost


def solve_open_tsp(cost: np.ndarray, *, exact_limit: int = 10) -> tuple[list[int], float]:
    """求解从 0 出发、访问 1..n 后抵达 n+1 的非对称最短路径，返回 (访问节点列表 1..n, 总代价)。"""
    mat = np.asarray(cost, dtype=np.float64)
    n = int(mat.shape[0]) - 2
    if n <= 0:
        return [], float(mat[0, 1]) if mat.shape[0] >= 2 else 0.0
    if n <= int(exact_limit):
        return _solve_exact_dp(mat)
    return _solve_heuristic_multistart(mat)


def _solve_exact_dp_all_first_hops(
    cost: np.ndarray,
) -> tuple[list[int], float, dict[int, list[int]], dict[int, float]]:
    """单趟反向 Held-Karp DP：一次性求得最优路线以及每个首跳 j (1..n) 的精确续程与代价。"""
    n = int(cost.shape[0]) - 2
    goal = n + 1
    if n <= 0:
        return [], float(cost[0, 1]) if cost.shape[0] >= 2 else 0.0, {}, {}
    if n == 1:
        c1 = float(cost[1, goal])
        return [1], float(cost[0, 1] + c1), {1: []}, {1: c1}

    full_mask = (1 << n) - 1
    inf = 1e18
    dp = np.full((1 << n, n), inf, dtype=np.float64)
    nxt = np.full((1 << n, n), -1, dtype=np.int32)

    for i in range(n):
        dp[1 << i, i] = float(cost[i + 1, goal])

    edge_mat = cost[1 : n + 1, 1 : n + 1]
    for mask in range(1, full_mask + 1):
        # 单比特基础态已初始化，跳过
        if (mask & (mask - 1)) == 0:
            continue
        tmp = mask
        while tmp:
            lowbit = tmp & -tmp
            i = lowbit.bit_length() - 1
            tmp ^= lowbit
            sub = mask ^ lowbit
            sub_row = dp[sub]
            # sub 掩码下所有有效后继 j 均满足 sub_row[j] < inf
            cands = edge_mat[i] + sub_row
            best_j = int(np.argmin(cands))
            dp[mask, i] = float(cands[best_j])
            nxt[mask, i] = best_j

    cont_tours: dict[int, list[int]] = {}
    cont_costs: dict[int, float] = {}
    best_i = 0
    best_total = inf
    for i in range(n):
        cc = float(dp[full_mask, i])
        cont_costs[i + 1] = cc
        tot = float(cost[0, i + 1]) + cc
        if tot < best_total:
            best_total = tot
            best_i = i
        # 回溯节点 i+1 之后的精确续程
        suffix: list[int] = []
        m = full_mask
        cur = i
        while True:
            nj = int(nxt[m, cur])
            if nj < 0:
                break
            suffix.append(nj + 1)
            m ^= 1 << cur
            cur = nj
        cont_tours[i + 1] = suffix

    best_tour = [best_i + 1] + cont_tours[best_i + 1]
    return best_tour, float(best_total), cont_tours, cont_costs


def polish_fixed_first_hop(
    cost: np.ndarray,
    first_node: int,
    reference_tour: list[int],
    *,
    max_rounds: int = 2,
) -> tuple[list[int], float]:
    """大规模场景（n>10）下固定首跳 first_node，在参考路线基础上做轻量续程局部精炼，返回 (续程列表, 续程代价)。"""
    goal = int(cost.shape[0]) - 1
    suffix = [int(x) for x in reference_tour if int(x) != int(first_node)]

    def _suffix_cost(seq: list[int]) -> float:
        if not seq:
            return float(cost[first_node, goal])
        tot = float(cost[first_node, seq[0]])
        for k in range(len(seq) - 1):
            tot += float(cost[seq[k], seq[k + 1]])
        tot += float(cost[seq[-1], goal])
        return tot

    best = suffix
    best_c = _suffix_cost(best)
    m = len(best)
    if m <= 1:
        return best, best_c

    for _ in range(int(max_rounds)):
        improved = False
        for i in range(m):
            u = best[i]
            rest = best[:i] + best[i + 1 :]
            for j in range(m):
                if j == i:
                    continue
                cand = rest[:j] + [u] + rest[j:]
                c_val = _suffix_cost(cand)
                if c_val + 1e-9 < best_c:
                    best, best_c = cand, c_val
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue
        for i in range(m - 1):
            for j in range(i + 1, m):
                cand = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                c_val = _suffix_cost(cand)
                if c_val + 1e-9 < best_c:
                    best, best_c = cand, c_val
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return best, float(best_c)


def solve_open_tsp_all_first_hops(
    cost: np.ndarray,
    *,
    exact_limit: int = 10,
) -> tuple[list[int], float, dict[int, list[int]] | None, dict[int, float] | None]:
    """求解最优非对称开放 TSP；当 n<=exact_limit 时单趟返回全部首跳的精确续程，n>exact_limit 时返回 (tour, cost, None, None)。"""
    mat = np.asarray(cost, dtype=np.float64)
    n = int(mat.shape[0]) - 2
    if n <= int(exact_limit):
        return _solve_exact_dp_all_first_hops(mat)
    tour, val = _solve_heuristic_multistart(mat)
    return tour, val, None, None


def compute_planning_regret(
    cost_risk: np.ndarray,
    cost_optimistic: np.ndarray,
    p_coll_matrix: np.ndarray,
    *,
    exact_limit: int = 10,
) -> dict[str, object]:
    """计算风险感知最优路线与零风险理想路线的全局规划遗憾，并定位高价值瓶颈边。"""
    tour_risk, val_risk = solve_open_tsp(cost_risk, exact_limit=exact_limit)
    tour_opt, val_opt = solve_open_tsp(cost_optimistic, exact_limit=exact_limit)
    regret = max(0.0, float(val_risk - val_opt))

    # 找出理想路线中因风险过高而被迫放弃的瓶颈边
    n = int(cost_risk.shape[0]) - 2
    goal = n + 1
    risk_edges = set()
    prev = 0
    for node in tour_risk:
        risk_edges.add((prev, node))
        prev = node
    risk_edges.add((prev, goal))

    bottlenecks: list[dict[str, float | int]] = []
    prev = 0
    for node in tour_opt:
        edge = (prev, node)
        p_c = float(p_coll_matrix[prev, node])
        if edge not in risk_edges and p_c >= 0.08:
            bottlenecks.append({"from": prev, "to": node, "p_coll": p_c, "regret": regret})
        prev = node
    if (prev, goal) not in risk_edges and float(p_coll_matrix[prev, goal]) >= 0.08:
        bottlenecks.append({"from": prev, "to": goal, "p_coll": float(p_coll_matrix[prev, goal]), "regret": regret})

    return {
        "tour_risk": tour_risk,
        "cost_risk": float(val_risk),
        "tour_opt": tour_opt,
        "cost_opt": float(val_opt),
        "regret": float(regret),
        "bottlenecks": bottlenecks,
    }
