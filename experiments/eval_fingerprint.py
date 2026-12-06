"""独立评估产物指纹校验工具：防止 --resume 在更换模型、配置或场景套件后静默复用旧结果。"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path

from Env.env import ENV_PHYSICS_VERSION, USVEnv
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


def _suite_sha256(suite_spec: str | Path | list | tuple | None) -> str | None:
    """计算单个套件文件、文件序列或目录内全部 JSON 套件的确定性聚合 SHA256。"""
    if not suite_spec:
        return None
    if isinstance(suite_spec, (list, tuple)):
        files = [Path(p) for p in suite_spec]
        if not files or not all(p.is_file() for p in files):
            return None
        entries = [(p.name, _file_sha256(p)) for p in files]
        payload = json.dumps(entries, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    p = Path(suite_spec)
    if p.is_file():
        return _file_sha256(p)
    if p.is_dir():
        files = sorted(f for f in p.glob("*.json") if f.is_file())
        if not files:
            return None
        entries = [(f.name, _file_sha256(f)) for f in files]
        payload = json.dumps(entries, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    return None


def compute_eval_fingerprint(
    ckpt_path: str | Path,
    suite_path: str | Path | list | tuple,
    decision_cfg: dict | None,
    cost_ref: dict | None = None,
    *,
    max_cases: int | None = None,
    device: str | None = None,
) -> dict:
    """计算单次套件评估的完整身份指纹（控制器、场景套件、全部决策模型权重、核心决策参数与计时设备）。"""
    dec = copy.deepcopy(decision_cfg or {})
    path_keys = ("model_path", "pointer_model_path", "diffusion_model_path", "head_model_path")
    file_shas = {k: _file_sha256(dec.get(k)) for k in path_keys}

    # 设备绑定独立记录到指纹字段以防 CPU/CUDA 混用旧 IT 计时；模型文件身份由 SHA256 严格绑定
    eff_device = str(device if device is not None else dec.get("device", "") or "")
    dec_norm = copy.deepcopy(dec)
    dec_norm.pop("device", None)
    for k, sha in file_shas.items():
        if sha is not None:
            dec_norm.pop(k, None)

    dec_json = json.dumps(json_value(dec_norm), sort_keys=True, ensure_ascii=False)
    ref_json = json.dumps(json_value(cost_ref or {}), sort_keys=True, ensure_ascii=False)

    default_visit_r = float(inspect.signature(USVEnv.__init__).parameters["visit_radius"].default)
    return {
        "version": 3,
        "physics_version": str(ENV_PHYSICS_VERSION),
        "default_visit_radius": default_visit_r,
        "device": eff_device,
        "controller_sha256": _file_sha256(ckpt_path),
        "suite_sha256": _suite_sha256(suite_path),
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
