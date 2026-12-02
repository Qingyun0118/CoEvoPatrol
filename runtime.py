"""训练与评估共用的配置、设备和对象构建工具，不包含交互主循环。"""

from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import importlib
import json
from numbers import Number
from pathlib import Path
import random
from zoneinfo import ZoneInfo

import numpy as np
import torch

from Env.env import USVEnv, sketch_scene
from Env.observation import create_encoder, encoder_from_metadata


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


def resolve_decision_config(settings=None, calibration_path=None, pretrained=None):
    """读取并冻结启发式参数；检查点内嵌参数优先于原标定文件路径。"""
    settings = copy.deepcopy(settings or {"strategy": "nearest"})
    if not isinstance(settings, dict):
        raise ValueError("decision 必须是字典")
    strategy = settings.get("strategy", "nearest")
    if strategy == "nearest":
        return {"strategy": "nearest"}
    if strategy == "distance_tour":
        from Decision.distance import resolve_distance_config

        return resolve_distance_config(settings)
    if strategy in ("capability_greedy", "capability_tour"):
        from Decision.capability_selector import resolve_capability_config

        return resolve_capability_config(settings)
    if strategy in ("diffusion_greedy", "diffusion_tour"):
        from Decision.diffusion_selector import resolve_diffusion_config

        return resolve_diffusion_config(settings)
    if strategy in ("hybrid_cphi_tour", "hybrid_mc_tour"):
        from Decision.diffusion.hybrid import resolve_hybrid_config

        return resolve_hybrid_config(settings)
    from Decision.external import EXTERNAL_NEURAL_STRATEGIES, EXTERNAL_TRADITIONAL_STRATEGIES

    if strategy in EXTERNAL_TRADITIONAL_STRATEGIES:
        from Decision.external.traditional import resolve_traditional_config

        return resolve_traditional_config(settings)
    if strategy in EXTERNAL_NEURAL_STRATEGIES:
        from Decision.external.neural_selectors import resolve_external_neural_config

        return resolve_external_neural_config(settings)
    if strategy in ("pointer_greedy", "pointer_tour"):
        from Decision.pointer_selector import resolve_pointer_config

        return resolve_pointer_config(settings)
    if strategy not in ("cost_greedy", "cost_tour"):
        raise ValueError(f"未知决策策略：{strategy}")
    from Decision.heuristic import DEFAULT_SETTINGS, resolve_config

    resolved = copy.deepcopy(DEFAULT_SETTINGS)
    resolved.update(settings)
    resolved["version"] = 1
    if settings.get("version", 1) != 1:
        raise ValueError("不支持的决策配置版本")
    embedded = settings.get("calibration")
    requested = calibration_path or (settings.get("calibration_file") if embedded is None else None)
    if requested is not None:
        path = project_path(requested).resolve()
        embedded = json.loads(path.read_text(encoding="utf-8"))
        resolved["calibration_path"] = str(path)
    if not isinstance(embedded, dict) or embedded.get("version") != 1:
        raise ValueError("启发式决策必须提供 version=1 的标定文件或内嵌标定数据")
    for key in ("nominal_speed", "nominal_yaw_rate", "nominal_thrust"):
        value = embedded.get(key)
        if isinstance(value, bool) or not isinstance(value, Number) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"标定参数 {key} 必须为正数")
    for key in ("multipliers", "scales"):
        values = np.asarray(embedded.get(key), dtype=float)
        if values.shape != (4,) or not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError(f"标定 {key} 必须包含4个正数，顺序PL/PT/EC/S")
    weights = np.asarray(resolved.get("weights"), dtype=float)
    if (weights.shape != (4,) or not np.all(np.isfinite(weights)) or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1.)):
        raise ValueError("决策weights必须为4个非负数且总和为1")
    if pretrained is not None:
        expected = embedded.get("source_checkpoint", {}).get("sha256")
        actual = hashlib.sha256(project_path(pretrained).read_bytes()).hexdigest()
        if expected != actual:
            raise ValueError("标定来源SHA256与 --pretrained 不一致，请使用同一pi_a的标定")
    # 原始标定样本独立留档，检查点只嵌入重建决策器需要的数值和来源。
    resolved["calibration"] = {key: copy.deepcopy(embedded[key]) for key in
                               ("version", "nominal_speed", "nominal_yaw_rate", "nominal_thrust",
                                "multipliers", "scales", "source_checkpoint", "seeds", "summary")
                               if key in embedded}
    resolved.pop("calibration_file", None)
    return resolve_config(resolved)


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
        # 快照已经确定端点、背景流和初始艏向，不能重新应用训练时的随机初始化。
        kwargs["endpoint_sampling"] = None
        kwargs["random_initial_heading"] = False
        kwargs["initial_heading_range"] = None
        kwargs["random_background_current"] = None
        # 固定快照的数量由列表推导，避免与随机场景数量发生冲突。
        for list_name, count_name in (("waypoints", "num_waypoints"),
                                       ("obstacles", "num_obstacles"), ("vortices", "num_vortices")):
            if list_name in scene:
                kwargs.pop(count_name, None)
    kwargs["closed_loop"] = task == "closed"
    kwargs["render_mode"] = None
    decision = config.get("decision")
    if decision and decision.get("strategy", "nearest") != "nearest":
        from Decision.heuristic import make_selector

        kwargs["target_selector"] = make_selector(resolve_decision_config(decision))
    env = USVEnv(**kwargs)
    if env.closed_loop != (task == "closed"):
        raise ValueError("起终点配置与请求的 open/closed 任务不一致")
    if (
        env.target_selector is not None
        and hasattr(env.target_selector, "set_oracle_flow_fn")
        and getattr(env.target_selector, "config", {}).get("oracle_current")
    ):
        # 严格因果：仅查询当前决策时刻的瞬时全图流场，不泄露 t > elapsed_time 的未来演化
        env.target_selector.set_oracle_flow_fn(
            lambda x, y, _e=env: _e.get_current_velocity(x, y, t=float(_e.elapsed_time))
        )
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
    decision = metadata.get("decision", metadata["config"].get("decision"))
    if decision is None and metadata.get("experiment") in (
            "pi1_distance_tour", "pi1_heuristic_greedy", "pi1_heuristic_tour",
            "pi1_external_baseline", "pi1_capability_tour", "pi1_capability_tour_coevo"):
        raise ValueError("目标决策检查点缺少冻结决策配置，不能退回最近邻")
    if decision is not None:
        metadata["decision"] = resolve_decision_config(decision)
    encoder = encoder_from_metadata(metadata["encoder"])
    resolved = resolve_device(device)
    torch.set_num_threads(int(metadata["config"]["training"].get("torch_num_threads", 1)))
    agent = create_agent(metadata["config"], encoder.state_dim, resolved, int(metadata["seed"]))
    agent.load(path)
    return agent, encoder, metadata


def initialize_pretrained(agent, checkpoint_path, encoder, transfer_mode="actor_only",
                          allowed_source_experiments=("pi1_direct",)):
    """复制指定的在线网络并同步目标网络，不恢复优化器、经验池或更新计数。"""
    if transfer_mode not in ("actor_only", "actor_critic"):
        raise ValueError("transfer_mode 必须为 actor_only 或 actor_critic")
    path = project_path(checkpoint_path).resolve()
    checkpoint = torch.load(path, map_location=agent.device, weights_only=True)
    metadata = checkpoint.get("metadata", {})
    if metadata.get("experiment") not in tuple(allowed_source_experiments):
        raise ValueError(f"微调来源实验 {metadata.get('experiment')} 不在允许列表中：{allowed_source_experiments}")
    source_encoder = encoder_from_metadata(metadata.get("encoder", {}))
    if (encoder.to_dict().get("profile") != "local_goal"
            or source_encoder.to_dict() != encoder.to_dict()):
        raise ValueError("微调要求来源和目标均使用相同的 local_goal 编码")
    if (checkpoint["state_dim"], checkpoint["action_dim"]) != (agent.state_dim, agent.action_dim):
        raise ValueError("预训练模型的状态/动作维度与微调模型不一致")
    if checkpoint["config"]["hidden_sizes"] != agent.config["hidden_sizes"]:
        raise ValueError("预训练 Actor 的网络结构与微调模型不一致")
    agent.actor.load_state_dict(checkpoint["actor"])
    agent.actor_target.load_state_dict(agent.actor.state_dict())
    components = ["actor"]
    if transfer_mode == "actor_critic":
        agent.critic.load_state_dict(checkpoint["critic"])
        agent.critic_target.load_state_dict(agent.critic.state_dict())
        components.append("critic")
    source_budget = metadata.get(
        "training_budget_steps", metadata.get("config", {}).get("training", {}).get("total_timesteps"))
    if source_budget is None:
        raise ValueError("预训练模型缺少来源训练预算")
    # best 可能保存在运行早期，完整运行的实际成本应从同一来源运行汇总读取。
    source_steps = int(metadata.get("cumulative_training_steps",
                                    metadata.get("new_training_steps", metadata["global_step"])))
    cost_basis = "checkpoint"
    summary_path = path.parent.parent / "training_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (summary.get("training_completed") is True
                and summary.get("experiment") == metadata.get("experiment")
                and summary.get("seed") == metadata.get("seed")
                and summary.get("config") == metadata.get("config")
                and summary.get("global_step", -1) >= metadata["global_step"]):
            source_steps = int(summary.get("cumulative_training_steps", summary["new_training_steps"]))
            cost_basis = "run_summary"
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "global_step": int(metadata["global_step"]),
            "training_budget_steps": int(source_budget), "training_steps": source_steps,
            "cost_basis": cost_basis, "experiment": metadata.get("experiment"),
            "transfer_mode": transfer_mode, "transferred_components": components}


def initialize_actor(agent, checkpoint_path, encoder):
    """保留原有仅迁移 Actor 的接口及 Critic 从头初始化行为。"""
    return initialize_pretrained(agent, checkpoint_path, encoder, transfer_mode="actor_only")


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
    if "final_task" in config:
        config["final_task"]["env"]["max_steps"] = 64
        config["final_task"]["evaluation"].update(
            validation_seeds=[10000, 10001], test_seeds=[20000, 20001])
        suite_root = str(project_path(config["output"]["root"]) / "smoke_scenes")
        config["evaluation"]["suite_root"] = suite_root
        config["final_task"]["evaluation"]["suite_root"] = suite_root
        for stage in config["training_stages"]:
            stage["env"]["max_steps"] = 64
    return config
