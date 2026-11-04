"""四组决策实验共用真实指标评分；与决策器的航段预测分开。"""

from __future__ import annotations

import copy

import numpy as np


METRICS = ("path_length", "elapsed_time", "energy_proxy", "path_smoothness")


def resolve_cost_reference(reference):
    """保留来源信息，校验真实J使用的固定顺序、权重及尺度。"""
    if not isinstance(reference, dict):
        raise ValueError("task_cost选模必须提供cost_reference")
    reference = copy.deepcopy(reference)
    weights = np.asarray(reference.get("weights"), dtype=float)
    scales = np.asarray(reference.get("scales"), dtype=float)
    if (weights.shape != (4,) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.isclose(weights.sum(), 1.)):
        raise ValueError("真实代价权重须为PL/PT/EC/S四个非负数且和为1")
    if scales.shape != (4,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("真实代价尺度须为PL/PT/EC/S四个正有限数")
    reference.update(weights=weights.tolist(), scales=scales.tolist())
    return reference


def actual_cost(record, reference):
    """从环境累计的四项真实指标计算J，不读取预测代价。"""
    return float(np.dot(reference["weights"],
                        np.asarray([record[key] for key in METRICS], dtype=float) / reference["scales"]))


def success_cost(summary, reference):
    """成功集上的线性评分等于成功回合J均值；无成功保持缺失。"""
    means = [summary[f"success_{key}_mean"] for key in METRICS]
    return (None if any(value is None for value in means) else
            float(np.dot(reference["weights"], np.asarray(means, dtype=float) / reference["scales"])))
