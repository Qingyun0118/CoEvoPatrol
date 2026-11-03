"""共享评估布局的生成与恢复；缓存不随策略或训练阶段改变。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from runtime import build_env, json_value, project_path


def _reject_constant(value):
    raise ValueError(f"场景缓存不能包含非有限值：{value}")


def _canonical(value):
    """统一元组/数组与 JSON 类型，同时拒绝 NaN 和无穷值。"""
    return json.loads(json.dumps(json_value(value), allow_nan=False))


def load_or_create_suite(task_config, seeds, path):
    """按完整任务配置读取缓存；path=None 时仅在内存生成。"""
    requested = _canonical({"task": task_config["task"], "env": task_config["env"],
                            "seeds": [int(seed) for seed in seeds]})
    if not requested["seeds"]:
        raise ValueError("评估种子列表不能为空")
    suite_path = None if path is None else project_path(path)
    if suite_path is not None and suite_path.exists():
        suite = json.loads(suite_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
        if suite.get("version") != 1 or any(suite.get(key) != value for key, value in requested.items()):
            raise ValueError(f"共享评估缓存配置与请求不一致：{suite_path}")
        cases = suite.get("cases", [])
        if (len(cases) != len(requested["seeds"])
                or [case.get("seed") for case in cases] != requested["seeds"]
                or len({case.get("case_id") for case in cases}) != len(cases)
                or any("initial_heading" not in case.get("scene", {}) for case in cases)):
            raise ValueError(f"共享评估缓存缺少完整回合快照：{suite_path}")
        return suite

    suite = {"version": 1, **requested, "cases": []}
    env = build_env(requested, requested["task"])
    try:
        for index, seed in enumerate(requested["seeds"]):
            env.reset(seed=seed)
            scene = _canonical(env.get_scene())
            scene["initial_heading"] = float(env.robot.theta)
            suite["cases"].append({"case_id": f"case_{index:03d}_seed_{seed}",
                                   "seed": seed, "scene": scene})
    finally:
        env.close()
    suite = _canonical(suite)
    if suite_path is not None:
        suite_path.parent.mkdir(parents=True, exist_ok=True)
        # 三个独立入口可同时启动；原子替换避免另一进程读到半份 JSON。
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=suite_path.parent,
                                             prefix=suite_path.name + ".", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(suite, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
            os.replace(temporary, suite_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return suite
