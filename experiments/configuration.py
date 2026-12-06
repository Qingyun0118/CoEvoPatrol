"""实验迁移模式与选模配置解析；统一服务于动态基准与后续新方法实验。"""

from __future__ import annotations

import copy
import hashlib
import json

from runtime import project_path
from experiments.scoring import resolve_cost_reference


FINETUNE_MODES = {
    "pi1_finetune": "actor_only",
    "pi1_finetune_actor_critic": "actor_critic",
    "pi1_external_baseline": "actor_only",
}
HEURISTIC_EXPERIMENTS: dict[str, str] = {}
EXPERIMENTS = ("pi1_direct", *FINETUNE_MODES)


def resolve_selection_reference(evaluation, calibration_path=None, pretrained=None):
    """校验选模 profile；全动态基准统一采用 collision_free_success，不依赖标定 J。"""
    evaluation = copy.deepcopy(evaluation)
    profile = evaluation.get("selection_profile")
    if profile not in (None, "single_leg", "task_cost", "collision_free_success"):
        raise ValueError("未知evaluation.selection_profile")
    if profile != "task_cost":
        return evaluation
    reference = evaluation.get("cost_reference")
    if calibration_path is not None:
        path = project_path(calibration_path).resolve()
        calibration = json.loads(path.read_text(encoding="utf-8"))
        if calibration.get("version") != 1:
            raise ValueError("真实J尺度需要version=1的来源标定")
        reference = {
            "weights": [0.25] * 4,
            "scales": calibration.get("scales"),
            "source_checkpoint": calibration.get("source_checkpoint", {}),
            "calibration_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    reference = resolve_cost_reference(reference)
    if not isinstance(reference.get("calibration_sha256"), str) or len(reference["calibration_sha256"]) != 64:
        raise ValueError("task_cost缺少标定文件SHA256")
    if pretrained is not None:
        source_path = project_path(pretrained)
        source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        expected_hash = reference.get("source_checkpoint", {}).get("sha256")
        if expected_hash != source_hash:
            raise ValueError("真实J尺度的来源与预训练检查点SHA256不一致")
    evaluation["cost_reference"] = reference
    return evaluation
