"""独立评估产物指纹校验工具：防止 --resume 在更换模型、配置或场景套件后静默复用旧结果。"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from runtime import json_value, write_json

FINGERPRINT_FILE = "eval_fingerprint.json"


def _file_sha256(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_eval_fingerprint(
    ckpt_path: str | Path,
    suite_path: str | Path,
    decision_cfg: dict | None,
    cost_ref: dict | None = None,
    *,
    max_cases: int | None = None,
) -> dict:
    """计算单次套件评估的完整身份指纹（控制器、场景套件、全部决策模型权重与核心决策参数）。"""
    dec = copy.deepcopy(decision_cfg or {})
    path_keys = ("model_path", "pointer_model_path", "diffusion_model_path", "head_model_path")
    file_shas = {k: _file_sha256(dec.get(k)) for k in path_keys}

    # 归一化决策配置：设备名与本机路径不影响算法语义，模型文件身份由 SHA256 严格绑定
    dec_norm = copy.deepcopy(dec)
    dec_norm.pop("device", None)
    for k, sha in file_shas.items():
        if sha is not None:
            dec_norm.pop(k, None)

    dec_json = json.dumps(json_value(dec_norm), sort_keys=True, ensure_ascii=False)
    ref_json = json.dumps(json_value(cost_ref or {}), sort_keys=True, ensure_ascii=False)

    return {
        "version": 1,
        "controller_sha256": _file_sha256(ckpt_path),
        "suite_sha256": _file_sha256(suite_path),
        "max_cases": None if max_cases is None else int(max_cases),
        "model_sha256": file_shas["model_path"],
        "pointer_model_sha256": file_shas["pointer_model_path"],
        "diffusion_model_sha256": file_shas["diffusion_model_path"],
        "head_model_sha256": file_shas["head_model_path"],
        "decision_config_sha256": hashlib.sha256(dec_json.encode("utf-8")).hexdigest(),
        "cost_reference_sha256": hashlib.sha256(ref_json.encode("utf-8")).hexdigest(),
    }


def can_resume_eval(eval_dir: Path, expected_fingerprint: dict) -> bool:
    """仅当结果文件与 eval_fingerprint.json 全部存在且身份指纹完全一致时才允许复用。"""
    fp_path = eval_dir / FINGERPRINT_FILE
    if not ((eval_dir / "summary.json").is_file() and (eval_dir / "episodes.json").is_file() and fp_path.is_file()):
        return False
    try:
        saved = json.loads(fp_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return saved == expected_fingerprint


def write_eval_fingerprint(eval_dir: Path, fingerprint: dict) -> Path:
    """将本次评估的身份指纹持久化到评估目录。"""
    target = eval_dir / FINGERPRINT_FILE
    write_json(target, fingerprint)
    return target


def invalidate_eval_fingerprint(eval_dir: Path) -> None:
    """覆盖任一回合前撤销旧完成标记；中断后不得复用混合了新旧轨迹的目录。"""
    (Path(eval_dir) / FINGERPRINT_FILE).unlink(missing_ok=True)
