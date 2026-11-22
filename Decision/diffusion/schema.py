"""阶段 B 轨迹的采样、速度与推力语义；缺少元数据的历史产物按旧格式读取。"""

from __future__ import annotations


def trajectory_schema(metadata: dict, *, default_version: int = 1) -> dict:
    """规范化物理语义，禁止把旧产物缺失的字段默认解释成新格式。"""
    version = int(metadata.get("traj_format_version", default_version))
    if version not in (1, 2):
        raise ValueError(f"不支持的 traj_format_version={version}")
    defaults = (
        ("arc_length", "ground", "legacy_ramp")
        if version == 1 else ("uniform_time", "water", "step_hold")
    )
    result = {
        "traj_format_version": version,
        "use_astar": bool(metadata.get("use_astar", True)),
        "traj_resampling": str(metadata.get("traj_resampling", defaults[0])),
        "traj_velocity_frame": str(metadata.get("traj_velocity_frame", defaults[1])),
        "thrust_recording": str(metadata.get("thrust_recording", defaults[2])),
    }
    if result["traj_resampling"] not in ("uniform_time", "arc_length"):
        raise ValueError(f"不支持的 traj_resampling={result['traj_resampling']!r}")
    if result["traj_velocity_frame"] not in ("water", "ground"):
        raise ValueError(f"不支持的 traj_velocity_frame={result['traj_velocity_frame']!r}")
    if result["thrust_recording"] not in ("step_hold", "legacy_ramp"):
        raise ValueError(f"不支持的 thrust_recording={result['thrust_recording']!r}")
    if version == 2 and tuple(result[k] for k in (
        "traj_resampling", "traj_velocity_frame", "thrust_recording"
    )) != ("uniform_time", "water", "step_hold"):
        raise ValueError("轨迹格式 v2 必须为等时间采样、相对水速和瞬时阶跃保持推力")
    return result


def training_trajectory_schema(config: dict) -> dict:
    """新训练只接受明确声明的新采集格式，旧轨迹的逐点时间和真实推力无法事后补齐。"""
    schema = trajectory_schema(config)
    if schema["traj_format_version"] != 2 or any(key not in config for key in schema):
        raise ValueError(
            "阶段 B 训练需要完整声明的轨迹格式 v2；请使用当前采集入口重新采集，"
            "旧等弧长或区间平均推力数据不能直接用于新格式训练"
        )
    return schema


def require_uniform_time(resampling: str) -> None:
    """缺少逐点时间的等弧长轨迹可读取，但不能按等时间计算安全积分及末点偏航速度。"""
    if resampling != "uniform_time":
        raise ValueError(
            f"轨迹 {resampling!r} 缺少逐点时间，不能进行等时间物理代价评估；"
            "请使用新采集的等时间数据训练阶段 B 模型"
        )
