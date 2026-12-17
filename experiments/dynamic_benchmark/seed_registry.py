"""全动态场景体系的全局零重叠种子段注册表。

所有训练流、标定集、验证集、五大测试套件与外部神经高层训练均使用互不相交的固定种子段，
从源头上杜绝几何布局或感知噪声随机数撞车。
"""

from __future__ import annotations

from typing import Iterable


# (start_inclusive, end_exclusive)
DYNAMIC_SEED_RANGES: dict[str, tuple[int, int]] = {
    "controller_train": (0, 100000),
    "calibrate_dynamic": (110000, 110100),
    "val_single_leg": (115000, 115030),
    "test_single_leg": (116000, 116030),
    "val_dynamic_8": (120000, 120030),
    "random_dynamic_8": (200000, 200100),
    "structured_dynamic_8": (210000, 210030),
    "scale_dynamic_10": (220000, 220030),
    "scale_dynamic_12": (221000, 221030),
    "scale_dynamic_15": (222000, 222030),
    "ood_dynamic_8": (230000, 231000),
    "continual_dynamic": (240000, 241000),
    "external_neural_train": (800000, 950000),
    "external_neural_val": (950000, 1000000),
}

PROTECTED_EVAL_KEYS: tuple[str, ...] = (
    "calibrate_dynamic",
    "val_single_leg",
    "test_single_leg",
    "val_dynamic_8",
    "random_dynamic_8",
    "structured_dynamic_8",
    "scale_dynamic_10",
    "scale_dynamic_12",
    "scale_dynamic_15",
    "ood_dynamic_8",
    "continual_dynamic",
)


def seed_list(key: str, count: int | None = None) -> list[int]:
    """返回指定注册段的连续整数种子列表。"""
    if key not in DYNAMIC_SEED_RANGES:
        raise KeyError(f"未知种子段：{key}")
    lo, hi = DYNAMIC_SEED_RANGES[key]
    full = list(range(lo, hi))
    if count is None:
        return full
    if count <= 0 or count > len(full):
        raise ValueError(f"种子段 {key} 仅支持 1..{len(full)} 个种子，请求：{count}")
    return full[: int(count)]


def get_protected_seeds() -> set[int]:
    """返回全部标定、验证与五大测试套件受保护种子集合。"""
    protected: set[int] = set()
    for key in PROTECTED_EVAL_KEYS:
        lo, hi = DYNAMIC_SEED_RANGES[key]
        protected.update(range(lo, hi))
    return protected


def validate_training_seed(seed: int) -> int:
    """校验控制器训练种子处于专属训练段且严禁与任何标定/验证/测试种子重叠。"""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"训练种子必须为整数，收到：{seed!r}")
    lo, hi = DYNAMIC_SEED_RANGES["controller_train"]
    if not (lo <= seed < hi) or seed in get_protected_seeds():
        raise ValueError(
            f"训练种子 {seed} 越界或落入受保护评估/测试种子段，必须位于 [{lo}, {hi}) 内"
        )
    return int(seed)


def validate_worker_seeds(base_seed: int, num_envs: int) -> list[int]:
    """校验主种子及全部并行 worker 派生种子均严格处于训练段且与受保护评估/测试段零重叠。"""
    from Env.vec_env import compute_worker_seed

    validate_training_seed(int(base_seed))
    n = int(num_envs)
    if n < 1:
        raise ValueError(f"num_envs 必须为正整数，收到：{num_envs!r}")
    seeds = [compute_worker_seed(int(base_seed), idx) for idx in range(n)]
    for ws in seeds:
        validate_training_seed(ws)
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"并行 worker 种子存在重复：{seeds}")
    return seeds


def validate_seed_disjointness(extra_ranges: dict[str, Iterable[int]] | None = None) -> None:
    """校验全局注册表（以及可选附加种子集合）严格两两互不相交。"""
    items = [(k, set(range(lo, hi))) for k, (lo, hi) in DYNAMIC_SEED_RANGES.items()]
    if extra_ranges:
        for k, vals in extra_ranges.items():
            items.append((k, {int(v) for v in vals}))
    for i in range(len(items)):
        name_a, set_a = items[i]
        for j in range(i + 1, len(items)):
            name_b, set_b = items[j]
            inter = set_a & set_b
            if inter:
                sample = sorted(inter)[:5]
                raise ValueError(f"种子段冲突：{name_a} 与 {name_b} 重叠（示例：{sample}）")
