"""跨环境只读输入包校验、受限路径映射与原子 Drive 同步工具（三组 CoEvoLoop 实验共用）。

核心安全与审计约束（对齐 experiments/CoEvoLoopExperiments.md §2、§7、§8）：
  1. 只读输入包清单校验：逐文件核对相对路径、字节数与 SHA256，严禁符号链接与路径越界；
  2. 受限路径映射（RestrictedPathMapper）：
     - 仅允许把 input_manifest 登记的原仓库根目录下的白名单相对路径，映射到当前实例内对应的只读副本；
     - 严格拒绝符号链接（含任意中间目录）、路径穿越（..）、跨种子替换、未登记路径与 SHA256 失配；
     - 绝不改写原输入包，绝不注释或绕过任何来源校验；
  3. 原子落盘与 Drive 分批持久化：先写入 `.tmp` 目录并逐文件回读核对字节数与 SHA256，
     确认全部一致后再原子替换目标目录并写入完成标记；新批次验真前保留上一份完整快照。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from typing import Any, Iterable


def sha256_file(path: str | Path) -> str:
    """流式计算文件 SHA256。"""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: str | Path, text: str) -> Path:
    """同目录临时文件写入后原子替换，避免中断产生半截文件。"""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """原子写入 UTF-8 格式化 JSON。"""
    return atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _normalize_relpath(relpath: str) -> str:
    raw = str(relpath).replace("\\", "/")
    pp = PurePosixPath(raw)
    if pp.is_absolute() or not raw or raw in (".", "./"):
        raise ValueError(f"相对路径必须为非空相对 POSIX 路径：{relpath!r}")
    if any(part in ("", ".", "..") for part in pp.parts):
        raise ValueError(f"检测到非法相对路径片段（禁止 '.' / '..' / 空段）：{relpath!r}")
    return pp.as_posix()


def assert_no_symlink_under(root: Path, target: Path) -> Path:
    """校验 target 严格位于 root 边界内，且 root 到 target 沿途无任何符号链接。"""
    if root.is_symlink():
        raise RuntimeError(f"根目录不得为符号链接：{root}")
    root_res = root.resolve()
    # 先对未解引用的相对路径逐级检查符号链接
    try:
        rel = target.relative_to(root)
    except ValueError:
        try:
            rel = target.resolve().relative_to(root_res)
        except ValueError as exc:
            raise RuntimeError(f"路径越界：{target} 不在允许目录 {root_res} 内") from exc
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise RuntimeError(f"严禁符号链接：{cur}")
    target_res = cur.resolve()
    try:
        target_res.relative_to(root_res)
    except ValueError as exc:
        raise RuntimeError(f"解引用后路径越界：{target_res} 不在 {root_res} 内") from exc
    return target_res


def _build_allowed_relpaths(file_relpaths: Iterable[str]) -> frozenset[str]:
    allowed: set[str] = set()
    for rel in file_relpaths:
        norm = _normalize_relpath(rel)
        allowed.add(norm)
        pp = PurePosixPath(norm)
        for parent in pp.parents:
            p_str = parent.as_posix()
            if p_str and p_str != ".":
                allowed.add(p_str)
    return frozenset(allowed)


class RestrictedPathMapper:
    """受限只读输入路径映射器：仅允许白名单原目录路径映射到实例只读副本并核验 SHA256。"""

    def __init__(
        self,
        *,
        original_root: str | Path,
        mapped_root: str | Path,
        allowed_relpaths: Iterable[str] | None = None,
        file_hashes: dict[str, str] | None = None,
        file_bytes: dict[str, int] | None = None,
        input_id: str | None = None,
        manifest_sha256: str | None = None,
    ) -> None:
        orig_str = str(original_root).replace("\\", "/").rstrip("/")
        if not orig_str.startswith("/"):
            raise ValueError(f"original_root 必须为绝对 POSIX 路径：{original_root!r}")
        orig_pp = PurePosixPath(orig_str)
        if any(part == ".." for part in orig_pp.parts):
            raise ValueError(f"original_root 不得包含 '..'：{original_root!r}")
        self.original_root = orig_pp

        m_root = Path(mapped_root)
        if m_root.is_symlink() or not m_root.is_dir():
            raise FileNotFoundError(f"mapped_root 不存在、非目录或为符号链接：{m_root}")
        self.mapped_root = m_root.resolve()

        self.file_hashes: dict[str, str] = {}
        if file_hashes:
            for k, v in file_hashes.items():
                self.file_hashes[_normalize_relpath(k)] = str(v)

        self.file_bytes: dict[str, int] = {}
        if file_bytes:
            for k, v in file_bytes.items():
                self.file_bytes[_normalize_relpath(k)] = int(v)

        if allowed_relpaths is not None:
            self.allowed_relpaths: frozenset[str] | None = _build_allowed_relpaths(allowed_relpaths)
        elif self.file_hashes:
            self.allowed_relpaths = _build_allowed_relpaths(self.file_hashes.keys())
        else:
            self.allowed_relpaths = None

        self.input_id = input_id
        self.manifest_sha256 = manifest_sha256

    @classmethod
    def from_manifest(
        cls,
        input_root: str | Path,
        manifest_path: str | Path,
        *,
        expected_manifest_sha256: str | None = None,
    ) -> "RestrictedPathMapper":
        mp = Path(manifest_path)
        if mp.is_symlink() or not mp.is_file():
            raise FileNotFoundError(f"输入清单不存在或为符号链接：{mp}")
        got_sha = sha256_file(mp)
        sha_sidecar = mp.with_suffix(".sha256")
        if sha_sidecar.exists():
            if sha_sidecar.is_symlink() or not sha_sidecar.is_file():
                raise RuntimeError(f"输入清单校验文件非法：{sha_sidecar}")
            rec_sha = sha_sidecar.read_text(encoding="utf-8").strip().split()[0]
            if rec_sha != got_sha:
                raise RuntimeError(f"input_manifest.json SHA256 与 .sha256 不一致：{got_sha} != {rec_sha}")
        if expected_manifest_sha256 is not None and got_sha != str(expected_manifest_sha256):
            raise RuntimeError(
                f"input_manifest.json SHA256 与预期不一致：{got_sha} != {expected_manifest_sha256}"
            )
        mf = json.loads(mp.read_text(encoding="utf-8"))
        files = mf.get("files") or []
        if not files:
            raise ValueError(f"输入清单 files 为空：{mp}")
        file_hashes: dict[str, str] = {}
        file_bytes: dict[str, int] = {}
        for item in files:
            rel = _normalize_relpath(item["relpath"])
            if rel in file_hashes:
                raise ValueError(f"输入清单存在重复相对路径：{rel}")
            file_hashes[rel] = str(item["sha256"])
            file_bytes[rel] = int(item["bytes"])
        return cls(
            original_root=str(mf["original_repo_root"]),
            mapped_root=Path(input_root),
            allowed_relpaths=file_hashes.keys(),
            file_hashes=file_hashes,
            file_bytes=file_bytes,
            input_id=str(mf.get("input_id", "")),
            manifest_sha256=got_sha,
        )

    @classmethod
    def from_dict(cls, spec: dict[str, Any]) -> "RestrictedPathMapper":
        return cls(
            original_root=spec["original_root"],
            mapped_root=spec["mapped_root"],
            allowed_relpaths=spec.get("allowed_relpaths"),
            file_hashes=spec.get("file_hashes"),
            file_bytes=spec.get("file_bytes"),
            input_id=spec.get("input_id"),
            manifest_sha256=spec.get("manifest_sha256"),
        )

    def to_dict(self, *, subset_relpaths: Iterable[str] | None = None) -> dict[str, Any]:
        if subset_relpaths is not None:
            sub = [_normalize_relpath(r) for r in subset_relpaths]
            hashes = {r: self.file_hashes[r] for r in sub if r in self.file_hashes}
            sizes = {r: self.file_bytes[r] for r in sub if r in self.file_bytes}
            allowed: list[str] | None = sorted(sub)
        else:
            hashes = dict(self.file_hashes)
            sizes = dict(self.file_bytes)
            allowed = sorted(self.file_hashes.keys()) if self.file_hashes else (
                sorted(self.allowed_relpaths) if self.allowed_relpaths is not None else None
            )
        return {
            "original_root": self.original_root.as_posix(),
            "mapped_root": str(self.mapped_root),
            "allowed_relpaths": allowed,
            "file_hashes": hashes,
            "file_bytes": sizes,
            "input_id": self.input_id,
            "manifest_sha256": self.manifest_sha256,
        }

    def extract_relpath(self, raw_path: str | Path) -> str:
        """从原始绝对路径或已映射绝对路径提取受限相对路径；拒绝任意越界路径。"""
        raw_str = str(raw_path).replace("\\", "/")
        pp = PurePosixPath(raw_str)
        if not pp.is_absolute():
            raise ValueError(f"待映射路径必须为绝对路径：{raw_path!r}")
        if any(part == ".." for part in pp.parts):
            raise ValueError(f"待映射路径不得包含 '..'：{raw_path!r}")
        # 优先匹配清单登记的原始根目录
        try:
            rel_pp = pp.relative_to(self.original_root)
            return _normalize_relpath(rel_pp.as_posix())
        except ValueError:
            pass
        # 其次允许已经位于 mapped_root 内的同源路径（本地非迁移运行）
        mapped_pp = PurePosixPath(self.mapped_root.as_posix())
        try:
            rel_pp = pp.relative_to(mapped_pp)
            return _normalize_relpath(rel_pp.as_posix())
        except ValueError as exc:
            raise PermissionError(
                f"拒绝映射未授权目录路径：{raw_path!r}（仅允许 {self.original_root.as_posix()} 或 {mapped_pp.as_posix()}）"
            ) from exc

    def resolve_relpath(
        self,
        relpath: str,
        *,
        expect_file: bool = True,
        verify_hash: bool = True,
    ) -> Path:
        """将相对路径解析为 mapped_root 下的真实副本路径，强校验边界、无符号链接、字节数与 SHA256。"""
        norm = _normalize_relpath(relpath)
        if self.allowed_relpaths is not None and norm not in self.allowed_relpaths:
            raise PermissionError(f"拒绝访问不在输入清单白名单内的路径：{norm}")
        target = self.mapped_root / norm
        target_res = assert_no_symlink_under(self.mapped_root, target)
        if expect_file:
            if not target_res.is_file():
                raise FileNotFoundError(f"映射目标文件不存在：{target_res}")
            if norm in self.file_bytes:
                got_sz = target_res.stat().st_size
                if got_sz != self.file_bytes[norm]:
                    raise RuntimeError(
                        f"映射文件字节数失配：{norm} (got={got_sz} != expected={self.file_bytes[norm]})"
                    )
            if verify_hash and norm in self.file_hashes:
                got_sha = sha256_file(target_res)
                if got_sha != self.file_hashes[norm]:
                    raise RuntimeError(
                        f"映射文件 SHA256 校验失败：{norm} (got={got_sha} != expected={self.file_hashes[norm]})"
                    )
        else:
            if not target_res.is_dir():
                raise FileNotFoundError(f"映射目标目录不存在：{target_res}")
        return target_res

    def map_path(
        self,
        raw_path: str | Path,
        *,
        expected_relpath: str | None = None,
        expect_file: bool = True,
        verify_hash: bool = True,
    ) -> Path:
        """将历史绝对路径受限映射到当前副本；若指定 expected_relpath 则严格防跨种子替换。"""
        rel = self.extract_relpath(raw_path)
        if expected_relpath is not None:
            exp_norm = _normalize_relpath(expected_relpath)
            if rel != exp_norm:
                raise PermissionError(
                    f"受限路径映射拒绝跨目录/跨种子替换：got={rel!r} != expected={exp_norm!r} (raw={raw_path!r})"
                )
        return self.resolve_relpath(rel, expect_file=expect_file, verify_hash=verify_hash)

    def verify_bundle(self, relpaths: Iterable[str] | None = None) -> dict[str, Any]:
        """逐文件核对输入包完整性（字节数、SHA256、无符号链接）。"""
        targets = (
            [_normalize_relpath(r) for r in relpaths]
            if relpaths is not None
            else sorted(self.file_hashes.keys())
        )
        if not targets:
            raise ValueError("待核验输入文件列表为空")
        total_bytes = 0
        for rel in targets:
            p = self.resolve_relpath(rel, expect_file=True, verify_hash=True)
            total_bytes += p.stat().st_size
        return {
            "input_id": self.input_id,
            "manifest_sha256": self.manifest_sha256,
            "original_root": self.original_root.as_posix(),
            "mapped_root": str(self.mapped_root),
            "verified_file_count": len(targets),
            "verified_total_bytes": int(total_bytes),
        }


def verify_portable_path_matches_relpath(
    recorded_path: str | Path,
    expected_relpath: str,
    trusted_roots: Iterable[str | Path],
    *,
    label: str = "recorded_path",
) -> str:
    """只读核验历史日志中的绝对路径确实归属于某个受信源根下的指定相对路径（不要求该旧绝对路径在当前机器存在）。"""
    raw_str = str(recorded_path).replace("\\", "/")
    pp = PurePosixPath(raw_str)
    if not pp.is_absolute() or any(part == ".." for part in pp.parts):
        raise PermissionError(f"{label} 非合法绝对 POSIX 路径：{recorded_path!r}")
    exp_norm = _normalize_relpath(expected_relpath)
    seen_roots: list[str] = []
    for root in trusted_roots:
        if not root:
            continue
        r_str = str(root).replace("\\", "/").rstrip("/")
        if not r_str.startswith("/"):
            continue
        r_pp = PurePosixPath(r_str)
        if any(part == ".." for part in r_pp.parts):
            continue
        seen_roots.append(r_pp.as_posix())
        try:
            rel = _normalize_relpath(pp.relative_to(r_pp).as_posix())
        except ValueError:
            continue
        if rel == exp_norm:
            return rel
        raise PermissionError(
            f"{label} 在受信源根 {r_pp.as_posix()} 下的相对路径失配（拒绝跨种子/越权来源）：got={rel!r} != expected={exp_norm!r}"
        )
    raise PermissionError(
        f"{label} 不属于任何受信源根：{raw_str!r}（受信根={sorted(set(seen_roots))}，预期相对路径={exp_norm!r}）"
    )


def build_directory_file_manifest(
    root_dir: Path,
    *,
    exclude_dirs: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """遍历目录生成按相对路径排序的文件清单（bytes + sha256），拒绝符号链接，支持排除子目录。"""
    root_res = root_dir.resolve()
    excl = {str(x).strip("/") for x in exclude_dirs if str(x).strip("/")}
    entries: list[dict[str, Any]] = []
    for p in sorted(root_res.rglob("*")):
        rel_parts = p.relative_to(root_res).parts
        if any(part in excl for part in rel_parts):
            continue
        if p.is_symlink():
            raise RuntimeError(f"持久化目录包含非法符号链接：{p}")
        if p.is_file():
            rel = p.relative_to(root_res).as_posix()
            entries.append({"relpath": rel, "bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    return entries


def sync_batch_to_drive_atomic(
    src_dir: str | Path,
    drive_batch_dir: str | Path,
    *,
    batch_meta: dict[str, Any] | None = None,
    previous_batch_dir: str | Path | None = None,
    prune_previous_after_verify: bool = False,
    exclude_dirs: Iterable[str] = (),
) -> dict[str, Any]:
    """原子同步一个完整快照或评估批次到 Drive：先传临时目录、回读核验每文件字节数与 SHA256，最后落完成标记。"""
    src = Path(src_dir).resolve()
    if src.is_symlink() or not src.is_dir():
        raise FileNotFoundError(f"待同步源目录不存在或为符号链接：{src}")
    dst = Path(drive_batch_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp_{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)

    excl = {str(x).strip("/") for x in exclude_dirs if str(x).strip("/")}
    src_entries = build_directory_file_manifest(src, exclude_dirs=excl)

    def _ignore(_cur_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in excl}

    try:
        shutil.copytree(src, tmp, symlinks=False, ignore=_ignore if excl else None)
        # 在 Drive 端逐文件回读核验字节数与 SHA256
        for item in src_entries:
            tp = tmp / item["relpath"]
            if tp.is_symlink() or not tp.is_file():
                raise RuntimeError(f"Drive 临时目录文件缺失或非法：{tp}")
            got_sz = tp.stat().st_size
            if got_sz != item["bytes"]:
                raise RuntimeError(f"Drive 回读字节数不一致：{tp} ({got_sz} != {item['bytes']})")
            got_sha = sha256_file(tp)
            if got_sha != item["sha256"]:
                raise RuntimeError(f"Drive 回读 SHA256 不一致：{tp} ({got_sha} != {item['sha256']})")
        manifest_payload = {
            "source_dir": str(src),
            "target_dir": str(dst),
            "file_count": len(src_entries),
            "total_bytes": int(sum(x["bytes"] for x in src_entries)),
            "files": src_entries,
            "meta": dict(batch_meta or {}),
        }
        atomic_write_json(tmp / "drive_batch_manifest.json", manifest_payload)
        mf_sha = sha256_file(tmp / "drive_batch_manifest.json")
        atomic_write_text(tmp / "drive_batch_manifest.sha256", f"{mf_sha}  drive_batch_manifest.json\n")

        # 替换已有同名目标前，先保留旧目录直到新目录原子就位
        backup_old = None
        if dst.exists():
            backup_old = dst.parent / f".{dst.name}.old_{os.getpid()}"
            if backup_old.exists():
                shutil.rmtree(backup_old)
            os.replace(dst, backup_old)
        os.replace(tmp, dst)
        done_payload = {
            "status": "verified",
            "manifest_sha256": mf_sha,
            "file_count": len(src_entries),
            "total_bytes": manifest_payload["total_bytes"],
        }
        atomic_write_json(dst / "_SYNC_DONE.json", done_payload)
        if backup_old is not None and backup_old.exists():
            shutil.rmtree(backup_old)
        if prune_previous_after_verify and previous_batch_dir is not None:
            prev_p = Path(previous_batch_dir)
            if prev_p.exists() and prev_p.resolve() != dst.resolve():
                shutil.rmtree(prev_p)
        return {**done_payload, "drive_batch_dir": str(dst)}
    except Exception:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise
