"""实验 5 平台门禁、运行时指纹、资源/OOM 保护与单实例防重叠锁模块。

对齐 experiments/CapFlowCapRouteAblation.md v1.1 §2、§6–§7：
  1. 正式阶段 T4 平台门禁：要求 CUDA 可用且设备名包含独立 T4 标记（如 Tesla T4 / NVIDIA T4），
     拒绝在本机 RTX 3060 Laptop 或 CPU 上启动正式训练与确认集评估；
  2. 静态平台指纹（用于跨阶段/续跑/汇总同批兼容性强校验）与动态资源快照分离记录；
  3. 强制 FP32、关闭 TF32、Torch 线程数 1、DataLoader workers=0 与单进程串行约定；
  4. 启动与边界检查宿主 MemAvailable、进程 RSS、GPU allocated/reserved/free 与磁盘余量，
     不足时抛出 InsufficientResourceError 触发安全暂停并保留已完成断点；
  5. 运行目录活动进程锁，防止同一运行目录内出现多进程重叠。
"""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import gc
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import socket
import subprocess
from typing import Any

import numpy as np
import torch

from experiments.coevo_benchmark.colab_launcher import is_pid_alive
from experiments.coevo_benchmark.input_migration import (
    atomic_write_json,
    build_directory_file_manifest,
    sha256_file,
    sync_batch_to_drive_atomic,
)

PARENT_LOCK_FD_ENV = "EXP05_PARENT_LOCK_FD"
PARENT_LOCK_PID_ENV = "EXP05_PARENT_LOCK_PID"
PARENT_LOCK_DIR_ENV = "EXP05_PARENT_LOCK_DIR"

T4_TOKEN_PATTERN = re.compile(r"(?<![A-Za-z0-9])T4(?![A-Za-z0-9])", re.IGNORECASE)

DEFAULT_MIN_RAM_AVAIL_MIB = 1024.0
DEFAULT_MIN_VRAM_FREE_MIB = 512.0
DEFAULT_MIN_DISK_FREE_MIB = 2048.0


class InsufficientResourceError(RuntimeError):
    """系统可用内存、显存或磁盘低于安全阈值时抛出的可恢复安全暂停异常。"""

    def __init__(self, message: str, *, snapshot: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.snapshot = snapshot or {}


def is_t4_gpu_name(gpu_name: str | None) -> bool:
    """判断设备名是否包含独立的 T4 标记（如 Tesla T4 / NVIDIA T4），避免误匹配 RTX 40xx / T40 等。"""
    if not gpu_name:
        return False
    return bool(T4_TOKEN_PATTERN.search(str(gpu_name)))


def configure_exp05_runtime(*, device: str | torch.device = "cuda") -> torch.device:
    """强制设定实验 5 运行时纪律：FP32、关闭 TF32、Torch 线程数 1、低碎片显存分配提示。"""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
    torch.set_num_threads(1)
    dev_str = str(device).strip().lower()
    if dev_str == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(dev_str)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请求 CUDA 设备但当前环境 torch.cuda.is_available() 为 False")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
    return dev


def _query_nvidia_driver_version() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return lines[0] if lines else None
    except Exception:
        return None


def collect_exp05_platform_fingerprint(device: str | torch.device) -> dict[str, Any]:
    """采集实验 5 静态平台指纹（用于同批 T4 一致性校验，不把动态余量混入兼容签名）。"""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()
    gpu_name: str | None = None
    gpu_total_mib: int | None = None
    tf32_matmul: bool | None = None
    tf32_cudnn: bool | None = None
    if is_cuda:
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        gpu_name = str(props.name)
        gpu_total_mib = int(round(props.total_memory / (1024 * 1024)))
        tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
        tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
        resolved = f"cuda:{idx}"
    else:
        resolved = "cpu"
    return {
        "resolved_device": resolved,
        "gpu_name": gpu_name,
        "gpu_total_mib": gpu_total_mib,
        "is_t4": bool(is_t4_gpu_name(gpu_name)),
        "nvidia_driver_version": _query_nvidia_driver_version() if is_cuda else None,
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda is not None else None,
        "torch_num_threads": int(torch.get_num_threads()),
        "dtype": "fp32",
        "tf32_matmul": tf32_matmul,
        "tf32_cudnn": tf32_cudnn,
        "dataloader_num_workers": 0,
        "concurrency_mode": "single_process_serial",
        "machine": platform.machine(),
    }


def static_platform_signature(fp: dict[str, Any]) -> dict[str, Any]:
    """提取跨阶段、续跑与汇总必须严格一致的静态平台兼容键。"""
    keys = (
        "gpu_name",
        "gpu_total_mib",
        "nvidia_driver_version",
        "python_version",
        "numpy_version",
        "torch_version",
        "cuda_version",
        "torch_num_threads",
        "dtype",
        "tf32_matmul",
        "tf32_cudnn",
        "dataloader_num_workers",
        "concurrency_mode",
    )
    return {k: fp.get(k) for k in keys}


def assert_platform_compatible(
    expected_fp: dict[str, Any],
    actual_fp: dict[str, Any],
    *,
    label: str = "platform",
) -> None:
    """校验两份平台指纹的静态兼容键逐项一致；不兼容时硬拒绝混合续跑或汇总。"""
    s_exp = static_platform_signature(expected_fp)
    s_act = static_platform_signature(actual_fp)
    diffs = {k: {"expected": s_exp[k], "actual": s_act[k]} for k in s_exp if s_exp[k] != s_act[k]}
    if diffs:
        raise RuntimeError(f"[{label}] 运行平台指纹不兼容，拒绝混合续跑或汇总：{json.dumps(diffs, ensure_ascii=False)}")


def enforce_formal_t4_gate(
    device: str | torch.device,
    *,
    smoke: bool,
    stage_name: str,
) -> tuple[torch.device, dict[str, Any]]:
    """执行 FP32/单线程配置并在正式阶段强校验 Colab T4 设备；本机或非 T4 直接拒绝。"""
    dev = configure_exp05_runtime(device=device)
    fp = collect_exp05_platform_fingerprint(dev)
    if not smoke:
        if dev.type != "cuda" or not fp["is_t4"]:
            raise RuntimeError(
                f"正式阶段 [{stage_name}] 仅允许在具备独立 T4 标记的 GPU 上执行（如 Tesla T4 / NVIDIA T4），"
                f"已拒绝当前设备：{fp['gpu_name']!r} ({fp['resolved_device']})"
            )
    return dev, fp


def _read_proc_meminfo_mib() -> dict[str, float]:
    out: dict[str, float] = {}
    p = Path("/proc/meminfo")
    if not p.is_file():
        return out
    try:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                key = parts[0][:-1]
                if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                    out[key] = round(float(parts[1]) / 1024.0, 2)
    except OSError:
        pass
    return out


def read_pid_rss_mib(pid: int) -> float:
    """读取指定存活进程当前 VmRSS（MiB）；进程已退出或不可读时返回 0.0。"""
    st = Path(f"/proc/{int(pid)}/status")
    if not st.is_file():
        return 0.0
    try:
        for line in st.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                return round(float(line.split()[1]) / 1024.0, 2)
    except OSError:
        return 0.0
    return 0.0


def _read_self_rss_mib() -> tuple[float, float]:
    """返回 (当前进程 VmRSS MiB, 进程生命周期峰值 RSS MiB)。"""
    cur_rss = 0.0
    hwm_rss = 0.0
    st = Path("/proc/self/status")
    if st.is_file():
        try:
            for line in st.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    cur_rss = float(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    hwm_rss = float(line.split()[1]) / 1024.0
        except OSError:
            pass
    try:
        ru_mib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        ru_mib = 0.0
    peak = max(cur_rss, hwm_rss, ru_mib)
    return round(cur_rss, 2), round(peak, 2)


def _read_cgroup_mem_available_mib() -> tuple[float | None, float | None]:
    """读取容器 cgroup v2/v1 内存上限与可用余量 (avail_mib, limit_mib)；无有限上限或不可读时返回 (None, None)。"""
    # cgroup v2: /sys/fs/cgroup/memory.max 与 memory.current
    v2_max = Path("/sys/fs/cgroup/memory.max")
    v2_cur = Path("/sys/fs/cgroup/memory.current")
    if v2_max.is_file() and v2_cur.is_file():
        try:
            raw_max = v2_max.read_text(encoding="utf-8", errors="ignore").strip()
            raw_cur = v2_cur.read_text(encoding="utf-8", errors="ignore").strip()
            if raw_max.isdigit() and raw_cur.isdigit():
                lim_b = int(raw_max)
                cur_b = int(raw_cur)
                if 0 < lim_b < (1 << 50):  # 排除超大伪上限
                    avail_b = max(0, lim_b - cur_b)
                    return round(avail_b / (1024 * 1024), 2), round(lim_b / (1024 * 1024), 2)
        except OSError:
            pass
    # cgroup v1 回退
    v1_max = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    v1_cur = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if v1_max.is_file() and v1_cur.is_file():
        try:
            raw_max = v1_max.read_text(encoding="utf-8", errors="ignore").strip()
            raw_cur = v1_cur.read_text(encoding="utf-8", errors="ignore").strip()
            if raw_max.isdigit() and raw_cur.isdigit():
                lim_b = int(raw_max)
                cur_b = int(raw_cur)
                if 0 < lim_b < (1 << 50):
                    avail_b = max(0, lim_b - cur_b)
                    return round(avail_b / (1024 * 1024), 2), round(lim_b / (1024 * 1024), 2)
        except OSError:
            pass
    return None, None


def sample_resource_snapshot(
    stage: str,
    *,
    device: str | torch.device | None = None,
    watch_paths: list[str | Path] | tuple[str | Path, ...] = (),
) -> dict[str, Any]:
    """采集当前进程 RSS、宿主与 cgroup 有效可用主存、CUDA allocated/reserved/free 与磁盘余量。"""
    meminfo = _read_proc_meminfo_mib()
    host_avail = meminfo.get("MemAvailable")
    cg_avail, cg_limit = _read_cgroup_mem_available_mib()
    avail_cands = [v for v in (host_avail, cg_avail) if v is not None]
    eff_avail = min(avail_cands) if avail_cands else None
    rss_cur, rss_peak = _read_self_rss_mib()
    snap: dict[str, Any] = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "stage": str(stage),
        "pid": int(os.getpid()),
        "rss_current_mib": rss_cur,
        "rss_peak_mib": rss_peak,
        "host_mem_total_mib": meminfo.get("MemTotal"),
        "host_mem_available_mib": host_avail,
        "cgroup_mem_limit_mib": cg_limit,
        "cgroup_mem_available_mib": cg_avail,
        "effective_mem_available_mib": eff_avail,
        "host_swap_total_mib": meminfo.get("SwapTotal"),
        "host_swap_free_mib": meminfo.get("SwapFree"),
        "cuda_allocated_mib": None,
        "cuda_reserved_mib": None,
        "cuda_peak_allocated_mib": None,
        "cuda_peak_reserved_mib": None,
        "cuda_free_mib": None,
        "cuda_total_mib": None,
        "disks_free_mib": {},
    }
    dev_obj = torch.device(device) if device is not None else None
    if dev_obj is not None and dev_obj.type == "cuda" and torch.cuda.is_available():
        idx = dev_obj.index if dev_obj.index is not None else torch.cuda.current_device()
        free_b, total_b = torch.cuda.mem_get_info(idx)
        snap["cuda_allocated_mib"] = round(torch.cuda.memory_allocated(idx) / (1024 * 1024), 2)
        snap["cuda_reserved_mib"] = round(torch.cuda.memory_reserved(idx) / (1024 * 1024), 2)
        snap["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(idx) / (1024 * 1024), 2)
        snap["cuda_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(idx) / (1024 * 1024), 2)
        snap["cuda_free_mib"] = round(free_b / (1024 * 1024), 2)
        snap["cuda_total_mib"] = round(total_b / (1024 * 1024), 2)

    for wp in watch_paths:
        p = Path(wp)
        probe = p if p.exists() else p.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if probe.exists():
            du = shutil.disk_usage(probe)
            snap["disks_free_mib"][str(p)] = round(du.free / (1024 * 1024), 2)
    return snap


def release_memory(device: str | torch.device | None = None) -> None:
    """显式触发 Python 垃圾回收与 CUDA 缓存释放。"""
    gc.collect()
    if torch.cuda.is_available():
        if device is None or torch.device(device).type == "cuda":
            torch.cuda.empty_cache()


class ResourceGuard:
    """实验 5 资源监控与安全暂停守卫（记录峰值 RSS、最低可用主存与显存峰值/最低余量）。"""

    def __init__(
        self,
        *,
        device: str | torch.device = "cuda",
        watch_paths: list[str | Path] | tuple[str | Path, ...] = (),
        min_ram_avail_mib: float = DEFAULT_MIN_RAM_AVAIL_MIB,
        min_vram_free_mib: float = DEFAULT_MIN_VRAM_FREE_MIB,
        min_disk_free_mib: float = DEFAULT_MIN_DISK_FREE_MIB,
        reset_cuda_peaks: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.watch_paths = [Path(p) for p in watch_paths if p is not None]
        self.min_ram_avail_mib = float(min_ram_avail_mib)
        self.min_vram_free_mib = float(min_vram_free_mib)
        self.min_disk_free_mib = float(min_disk_free_mib)
        self.samples: list[dict[str, Any]] = []
        if reset_cuda_peaks and self.device.type == "cuda" and torch.cuda.is_available():
            idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            torch.cuda.reset_peak_memory_stats(idx)

    def record(self, stage: str, *, enforce: bool = True) -> dict[str, Any]:
        snap = sample_resource_snapshot(stage, device=self.device, watch_paths=self.watch_paths)
        self.samples.append(snap)
        if not enforce:
            return snap

        ram_av = snap.get("effective_mem_available_mib")
        if ram_av is None:
            ram_av = snap.get("host_mem_available_mib")
        if ram_av is not None and float(ram_av) < self.min_ram_avail_mib:
            raise InsufficientResourceError(
                f"系统/容器可用内存不足（安全暂停）：stage={stage}, effective_avail={ram_av:.1f} MiB "
                f"(host={snap.get('host_mem_available_mib')}, cgroup={snap.get('cgroup_mem_available_mib')}) "
                f"< {self.min_ram_avail_mib:.1f} MiB",
                snapshot=snap,
            )
        vram_free = snap.get("cuda_free_mib")
        if self.device.type == "cuda" and vram_free is not None and float(vram_free) < self.min_vram_free_mib:
            raise InsufficientResourceError(
                f"GPU 空闲显存不足（安全暂停）：stage={stage}, cuda_free={vram_free:.1f} MiB < {self.min_vram_free_mib:.1f} MiB",
                snapshot=snap,
            )
        for p_str, free_mib in (snap.get("disks_free_mib") or {}).items():
            if float(free_mib) < self.min_disk_free_mib:
                raise InsufficientResourceError(
                    f"磁盘空间不足（安全暂停）：stage={stage}, path={p_str}, free={free_mib:.1f} MiB < {self.min_disk_free_mib:.1f} MiB",
                    snapshot=snap,
                )
        return snap

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            self.record("summary_probe", enforce=False)
        rss_peaks = [float(s["rss_peak_mib"]) for s in self.samples if s.get("rss_peak_mib") is not None]
        ram_avails = [
            float(s["host_mem_available_mib"])
            for s in self.samples
            if s.get("host_mem_available_mib") is not None
        ]
        eff_ram_avails = [
            float(s["effective_mem_available_mib"])
            for s in self.samples
            if s.get("effective_mem_available_mib") is not None
        ]
        cg_ram_avails = [
            float(s["cgroup_mem_available_mib"])
            for s in self.samples
            if s.get("cgroup_mem_available_mib") is not None
        ]
        c_alloc = [
            float(s["cuda_peak_allocated_mib"])
            for s in self.samples
            if s.get("cuda_peak_allocated_mib") is not None
        ]
        c_res = [
            float(s["cuda_peak_reserved_mib"])
            for s in self.samples
            if s.get("cuda_peak_reserved_mib") is not None
        ]
        c_free = [float(s["cuda_free_mib"]) for s in self.samples if s.get("cuda_free_mib") is not None]
        c_tot = [float(s["cuda_total_mib"]) for s in self.samples if s.get("cuda_total_mib") is not None]
        disk_mins: dict[str, float] = {}
        for s in self.samples:
            for k, v in (s.get("disks_free_mib") or {}).items():
                fv = float(v)
                if k not in disk_mins or fv < disk_mins[k]:
                    disk_mins[k] = fv
        return {
            "num_samples": len(self.samples),
            "peak_rss_mib": max(rss_peaks) if rss_peaks else None,
            "min_host_mem_available_mib": min(ram_avails) if ram_avails else None,
            "min_cgroup_mem_available_mib": min(cg_ram_avails) if cg_ram_avails else None,
            "min_effective_mem_available_mib": min(eff_ram_avails) if eff_ram_avails else None,
            "peak_cuda_allocated_mib": max(c_alloc) if c_alloc else None,
            "peak_cuda_reserved_mib": max(c_res) if c_res else None,
            "min_cuda_free_mib": min(c_free) if c_free else None,
            "cuda_total_mib": max(c_tot) if c_tot else None,
            "min_disks_free_mib": disk_mins,
            "thresholds_mib": {
                "min_ram_avail_mib": self.min_ram_avail_mib,
                "min_vram_free_mib": self.min_vram_free_mib,
                "min_disk_free_mib": self.min_disk_free_mib,
            },
            "samples": self.samples,
        }


class RunDirectoryLock:
    """运行目录内核原子防重叠锁（常驻 inode fcntl.flock + 真实锁描述符子进程继承 + 独立元数据文件）。

    设计要点：
      - 互斥文件 `exp05_active.flock` 常驻 inode、永不 unlink，由内核 `flock(LOCK_EX | LOCK_NB)` 消除并发竞态；
      - 元数据文件 `exp05_active.lock.json` 仅存 pid/hostname/run_id/stage/utc（不存 cmdline），
        供冲突诊断与异常崩溃后的过期锁恢复记录；
      - 父编排进程将真实锁描述符 `fd` 设为可继承并通过 `subprocess(..., pass_fds=lock.child_pass_fds())` 与
        `EXP05_PARENT_LOCK_FD` 传递给受控子进程；子进程核验 `os.fstat(fd)` 与 `exp05_active.flock` 同 inode
        且内核确已持有排他锁后继续持有该真实描述符直至子进程退出；
      - 释放锁时**绝不显式调用 `flock(LOCK_UN)`**，仅关闭自身 `fd`（`os.close`）：这样即使父进程异常中断、
        `SIGKILL` 或提前退出，只要仍有在途子进程存活，内核排他锁依然由在途子进程持有的共享打开文件描述维持，
        立即启动的同目录 `--resume` 仍会被内核 `flock` 原子拦截，直至最后一个在途子进程退出后才自动释放。
    """

    def __init__(self, run_dir: str | Path, *, run_id: str, stage: str) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.flock_path = self.run_dir / "exp05_active.flock"
        self.meta_path = self.run_dir / "exp05_active.lock.json"
        self.run_id = str(run_id)
        self.stage = str(stage)
        self._fd: int | None = None
        self._inherited_lock_fd: int | None = None
        self._inherited_parent_lock = False
        self._keep_meta_on_release = False
        self.recovered_stale_lock: dict[str, Any] | None = None

    def mark_children_alive(self) -> None:
        """标记退出时仍有在途子进程存活，保留锁元数据供后续冲突诊断（内核锁由子进程继承描述符维持）。"""
        self._keep_meta_on_release = True

    def _adopt_inherited_lock_fd(self) -> int | None:
        """核验并接管父进程通过 pass_fds 继承下来的真实内核锁描述符。"""
        p_fd_raw = os.environ.get(PARENT_LOCK_FD_ENV, "").strip()
        p_dir_raw = os.environ.get(PARENT_LOCK_DIR_ENV, "").strip()
        p_pid_raw = os.environ.get(PARENT_LOCK_PID_ENV, "").strip()
        if not p_fd_raw or not p_dir_raw or not p_fd_raw.isdigit():
            return None
        try:
            if Path(p_dir_raw).resolve() != self.run_dir:
                return None
        except OSError:
            return None
        if not self.flock_path.exists() or not self.meta_path.is_file():
            return None
        fd = int(p_fd_raw)
        try:
            st_fd = os.fstat(fd)
            st_path = os.stat(self.flock_path)
        except OSError:
            return None
        if (st_fd.st_dev, st_fd.st_ino) != (st_path.st_dev, st_path.st_ino):
            return None
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if str(meta.get("hostname", "")) != socket.gethostname():
            return None
        if p_pid_raw.isdigit() and int(meta.get("pid", -1)) != int(p_pid_raw):
            return None
        # 用全新打开文件描述探测 flock，确认该文件当前确处于排他锁定态（防止未持锁伪造环境变量）
        probe_fd = os.open(str(self.flock_path), os.O_RDONLY)
        try:
            fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # 若探测成功加锁，说明继承描述符并未持有排他锁，立即释放探测锁并拒绝接管
            os.close(probe_fd)
            return None
        except BlockingIOError:
            os.close(probe_fd)
            return fd
        except Exception:
            os.close(probe_fd)
            return None

    def _active_lock_fd(self) -> int:
        if self._fd is not None:
            return int(self._fd)
        if self._inherited_lock_fd is not None:
            return int(self._inherited_lock_fd)
        raise RuntimeError("尚未持有运行目录锁，无法派生子进程锁描述符")

    def child_pass_fds(self) -> tuple[int, ...]:
        """返回需通过 subprocess(..., pass_fds=...) 继承给受控子进程的真实内核锁描述符。"""
        fd = self._active_lock_fd()
        os.set_inheritable(fd, True)
        return (fd,)

    def child_env_overrides(self) -> dict[str, str]:
        """为受控子进程生成锁描述符继承环境变量（必须配合 pass_fds=child_pass_fds() 使用）。"""
        fd = self._active_lock_fd()
        os.set_inheritable(fd, True)
        owner_pid = (
            os.environ.get(PARENT_LOCK_PID_ENV, str(os.getpid())).strip()
            if self._inherited_parent_lock
            else str(os.getpid())
        )
        return {
            PARENT_LOCK_FD_ENV: str(fd),
            PARENT_LOCK_PID_ENV: str(owner_pid),
            PARENT_LOCK_DIR_ENV: str(self.run_dir),
        }

    def acquire(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        inherited_fd = self._adopt_inherited_lock_fd()
        if inherited_fd is not None:
            self._inherited_lock_fd = inherited_fd
            self._inherited_parent_lock = True
            return

        fd = os.open(str(self.flock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            holder = {}
            if self.meta_path.is_file():
                try:
                    holder = json.loads(self.meta_path.read_text(encoding="utf-8"))
                except Exception:
                    holder = {}
            raise RuntimeError(
                f"拒绝并发重叠运行：{self.flock_path} 已被存活进程（含在途子评估进程）占用 "
                f"(pid={holder.get('pid')}, stage={holder.get('stage')}, run_id={holder.get('run_id')})"
            ) from exc
        except Exception:
            os.close(fd)
            raise

        os.set_inheritable(fd, True)
        host = socket.gethostname()
        if self.meta_path.is_file():
            try:
                old = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                old = {}
            old_pid = int(old.get("pid", -1))
            old_host = str(old.get("hostname", ""))
            if old_host == host and old_pid > 0 and old_pid != os.getpid() and is_pid_alive(old_pid):
                os.close(fd)
                raise RuntimeError(
                    f"拒绝并发重叠运行：检测到同机活跃元数据进程 pid={old_pid} (stage={old.get('stage')})"
                )
            self.recovered_stale_lock = old

        payload = {
            "pid": int(os.getpid()),
            "hostname": host,
            "run_id": self.run_id,
            "stage": self.stage,
            "acquired_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            atomic_write_json(self.meta_path, payload)
        except Exception:
            os.close(fd)
            raise
        self._fd = fd

    def release(self) -> None:
        # 绝不显式调用 flock(LOCK_UN)，仅通过 os.close 关闭自身描述符引用：
        # 若仍有子进程持有共享打开文件描述，内核将保持排他锁直至最后一个子进程退出。
        if self._inherited_parent_lock:
            self._inherited_parent_lock = False
            if self._inherited_lock_fd is not None:
                fd_to_close = self._inherited_lock_fd
                self._inherited_lock_fd = None
                try:
                    os.close(fd_to_close)
                except OSError:
                    pass
            os.environ.pop(PARENT_LOCK_FD_ENV, None)
            return
        if self._fd is None:
            return
        try:
            if (not self._keep_meta_on_release) and self.meta_path.is_file():
                cur = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if int(cur.get("pid", -1)) == os.getpid():
                    self.meta_path.unlink(missing_ok=True)
        except Exception:
            pass
        fd_to_close = self._fd
        self._fd = None
        try:
            os.close(fd_to_close)
        except OSError:
            pass

    def __enter__(self) -> "RunDirectoryLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def ensure_drive_batch_synced(
    local_dir: str | Path,
    drive_dir: str | Path | None,
    *,
    batch_meta: dict[str, Any] | None = None,
    exclude_dirs: tuple[str, ...] | list[str] = ("exp05_active.flock", "exp05_active.lock.json"),
) -> dict[str, Any] | None:
    """确保本地已完成目录已完整原子同步至 Drive；若 Drive 缺失或内容不一致则立即补同步。"""
    if drive_dir is None:
        return None
    src = Path(local_dir).resolve()
    dst = Path(drive_dir)
    src_entries = build_directory_file_manifest(src, exclude_dirs=exclude_dirs)

    done_p = dst / "_SYNC_DONE.json"
    mf_p = dst / "drive_batch_manifest.json"
    mf_sha_p = dst / "drive_batch_manifest.sha256"
    already_synced = False
    if done_p.is_file() and mf_p.is_file() and mf_sha_p.is_file():
        try:
            done_obj = json.loads(done_p.read_text(encoding="utf-8"))
            got_mf_sha = sha256_file(mf_p)
            rec_mf_sha = mf_sha_p.read_text(encoding="utf-8").strip().split()[0]
            if (
                done_obj.get("status") == "verified"
                and got_mf_sha == rec_mf_sha
                and got_mf_sha == done_obj.get("manifest_sha256")
            ):
                mf_obj = json.loads(mf_p.read_text(encoding="utf-8"))
                dst_entries = mf_obj.get("files") or []
                if dst_entries == src_entries:
                    # 抽验每文件字节数与 SHA256 与 Drive 实际文件一致
                    all_ok = True
                    for item in dst_entries:
                        fp = dst / item["relpath"]
                        if (
                            fp.is_symlink()
                            or not fp.is_file()
                            or fp.stat().st_size != int(item["bytes"])
                            or sha256_file(fp) != str(item["sha256"])
                        ):
                            all_ok = False
                            break
                    already_synced = all_ok
        except Exception:
            already_synced = False

    if already_synced:
        return {"status": "already_verified", "drive_batch_dir": str(dst), "file_count": len(src_entries)}
    return sync_batch_to_drive_atomic(
        src,
        dst,
        batch_meta=batch_meta,
        exclude_dirs=exclude_dirs,
    )
