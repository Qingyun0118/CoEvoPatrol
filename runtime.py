"""训练与评估共用的配置、设备和对象构建工具，不包含交互主循环。"""

from __future__ import annotations

import copy
from datetime import datetime
import importlib
import json
from numbers import Number
from pathlib import Path
import random
from zoneinfo import ZoneInfo

import numpy as np
import torch

from Env.env import USVEnv, sketch_scene
from Env.observation import ObservationEncoder


PROJECT_ROOT = Path(__file__).resolve().parent
AGENT_MODULES = {"TD3": "Baseline.TD3.agent"}


def project_path(path):
    """配置中的相对路径以项目根目录为基准。"""
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path):
    """读取方法配置，返回独立字典。"""
    with project_path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    for name in ("algorithm", "env", "training", "evaluation", "logging", "output"):
        if not isinstance(config.get(name), dict):
            raise ValueError(f"配置缺少字典分组：{name}")
    return config


def resolve_device(name="auto"):
    """自动模式优先 CUDA；显式 GPU 请求不可用时直接说明原因。"""
    if str(name) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("当前执行会话无法使用 CUDA，请检查 GPU/驱动可见性或使用 --device cpu")
        torch.cuda.get_device_properties(device)
    return device


def seed_everything(seed):
    """仅在独立训练开始时设置全局种子，周期评估不得调用此函数。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_env(config, task, scene=None):
    """构建未 reset 的环境，可用固定快照或草图替换随机布局。"""
    if task not in ("open", "closed"):
        raise ValueError("task 必须为 open 或 closed")
    kwargs = copy.deepcopy(config["env"])
    if isinstance(scene, str):
        if scene != "sketch":
            raise ValueError("未知场景预设")
        scene = sketch_scene(closed_loop=task == "closed")
    if scene is not None:
        kwargs.update(copy.deepcopy(scene))
        # 固定快照的数量由列表推导，避免与随机场景数量发生冲突。
        for list_name, count_name in (("waypoints", "num_waypoints"),
                                       ("obstacles", "num_obstacles"), ("vortices", "num_vortices")):
            if list_name in scene:
                kwargs.pop(count_name, None)
    kwargs["closed_loop"] = task == "closed"
    kwargs["render_mode"] = None
    env = USVEnv(**kwargs)
    if env.closed_loop != (task == "closed"):
        raise ValueError("起终点配置与请求的 open/closed 任务不一致")
    return env


def create_agent(config, state_dim, device, seed):
    """新增算法只需添加方法目录和此处的一条映射。"""
    name = config["algorithm"]["name"]
    if name not in AGENT_MODULES:
        raise ValueError(f"未接入的算法：{name}")
    module = importlib.import_module(AGENT_MODULES[name])
    return module.Agent(state_dim, 2, config["algorithm"], device, seed)


def load_checkpoint(path, device="auto"):
    """根据检查点中的配置和编码元数据重建独立评估策略。"""
    path = project_path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    metadata = checkpoint.get("metadata")
    if not metadata or "config" not in metadata or "encoder" not in metadata:
        raise ValueError("检查点缺少 config/encoder 元数据，无法重建评估环境")
    encoder = ObservationEncoder.from_dict(metadata["encoder"])
    resolved = resolve_device(device)
    torch.set_num_threads(int(metadata["config"]["training"].get("torch_num_threads", 1)))
    agent = create_agent(metadata["config"], encoder.state_dim, resolved, int(metadata["seed"]))
    agent.load(path)
    return agent, encoder, metadata


def json_value(value):
    """将 NumPy 状态转换为可复用的原生 JSON 数据。"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def write_json(path, data):
    """保存配置或评估数据；禁止把 NaN 当作合法实验数值写入。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_value(data), ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def write_scalars(writer, prefix, values, step):
    """统一写入标量，缺失的成功回合均值保持缺失，不伪造零值。"""
    for key, value in values.items():
        tag = f"{prefix}/{key}"
        if isinstance(value, dict):
            write_scalars(writer, tag, value, step)
        elif value is not None:
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().item()
            if isinstance(value, Number) and np.isfinite(value):
                writer.add_scalar(tag, float(value), global_step=step)


def timestamp():
    """实验编号使用用户时区，微秒用于区分相邻启动。"""
    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")


def smoke_config(config):
    """缩小实际运行预算，保留正式网络结构和环境物理模型。"""
    config = copy.deepcopy(config)
    config["smoke"] = True
    config["seeds"] = [0]
    config["algorithm"].update(batch_size=32, buffer_size=2048)
    config["training"].update(total_timesteps=256, learning_starts=32,
                              train_freq=1, gradient_steps=1, torch_num_threads=1)
    config["env"]["max_steps"] = 64
    config["evaluation"].update(frequency=128, validation_seeds=[10000, 10001],
                                test_seeds=[20000, 20001])
    return config
