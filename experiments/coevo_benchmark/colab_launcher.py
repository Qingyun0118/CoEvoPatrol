"""Colab VM 断联免疫后台启动器、防重入锁与周期轻量进度同步工具（三组实验共用）。

核心设计（对齐 experiments/CoEvoLoopExperiments.md §8.3–§8.5）：
  1. 断联免疫：以独立会话（start_new_session=True / setsid）、stdin=/dev/null、stdout/stderr
     重定向到持久化日志文件的方式在 VM 内脱离前端连接运行，本地网络波动或 websocket 断开不会中止训练；
  2. 防重复启动：启动前检查 run_dir/runner.pid 与对应进程命令行，若原进程仍在运行直接拒绝重复拉起；
  3. 轻量进度与日志同步：可选内置后台同步守护，每 N 秒（默认 300 s）收集进程存活、GPU/CPU/RAM/磁盘、
     日志尾段与步数心跳，原子写入 Drive 的 live_status/ 供断联重连后检查；
  4. 状态查询与安全停机：提供 status / launch 子命令，断线重连后先查 status 确认进程状态再决定续跑。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from experiments.coevo_benchmark.input_migration import atomic_write_json, atomic_write_text


def is_pid_alive(pid: int) -> bool:
    """检查 Linux 进程是否存在且非僵尸。"""
    if pid <= 0:
        return False
    stat_p = Path(f"/proc/{pid}/stat")
    if stat_p.is_file():
        try:
            txt = stat_p.read_text(encoding="utf-8", errors="ignore")
            rparen = txt.rfind(")")
            if rparen != -1:
                state = txt[rparen + 2 :].split()[0]
                if state == "Z":
                    return False
        except OSError:
            pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def read_proc_cmdline(pid: int) -> str:
    p = Path(f"/proc/{pid}/cmdline")
    if not p.is_file():
        return ""
    try:
        return p.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
    except OSError:
        return ""


def _read_tail(path: Path, max_lines: int = 40, max_bytes: int = 16384) -> str:
    if not path.is_file():
        return ""
    try:
        sz = path.stat().st_size
        with path.open("rb") as f:
            if sz > max_bytes:
                f.seek(sz - max_bytes)
            data = f.read().decode("utf-8", errors="replace")
        return "\n".join(data.splitlines()[-max_lines:])
    except OSError:
        return ""


def collect_host_resources(watch_paths: list[str] | None = None) -> dict[str, Any]:
    res: dict[str, Any] = {"utc": datetime.now(timezone.utc).isoformat()}
    try:
        page_sz = os.sysconf("SC_PAGE_SIZE")
        total_pages = os.sysconf("SC_PHYS_PAGES")
        avail_pages = os.sysconf("SC_AVPHYS_PAGES")
        res["ram_total_gb"] = round(page_sz * total_pages / (1024**3), 2)
        res["ram_avail_gb"] = round(page_sz * avail_pages / (1024**3), 2)
    except Exception:
        pass
    disks = {}
    for wp in watch_paths or ["/content"]:
        if os.path.exists(wp):
            u = shutil.disk_usage(wp)
            disks[wp] = {"total_gb": round(u.total / 1e9, 2), "free_gb": round(u.free / 1e9, 2)}
    res["disks"] = disks
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip()
            res["gpu"] = out
        except Exception as exc:
            res["gpu_error"] = str(exc)
    return res


def get_run_status(run_dir: Path) -> dict[str, Any]:
    """检查指定 run_dir 下脱离后台任务的真实进程状态与日志尾段。"""
    rd = Path(run_dir).resolve()
    meta_p = rd / "launcher_meta.json"
    pid_p = rd / "runner.pid"
    exit_p = rd / "runner.exitcode"
    log_p = rd / "runner.log"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    pid = int(pid_p.read_text(encoding="utf-8").strip()) if pid_p.is_file() else -1
    alive = is_pid_alive(pid) if pid > 0 else False
    exit_code = int(exit_p.read_text(encoding="utf-8").strip()) if exit_p.is_file() else None
    return {
        "run_dir": str(rd),
        "run_id": meta.get("run_id"),
        "pid": pid,
        "alive": bool(alive),
        "cmdline": read_proc_cmdline(pid) if alive else "",
        "exit_code": exit_code,
        "launched_utc": meta.get("launched_utc"),
        "command": meta.get("command"),
        "log_path": str(log_p),
        "log_bytes": int(log_p.stat().st_size) if log_p.is_file() else 0,
        "log_tail": _read_tail(log_p, max_lines=30),
        "resources": collect_host_resources(["/content", "/content/drive/MyDrive"]),
    }


def launch_detached(
    *,
    run_dir: Path,
    run_id: str,
    command: list[str],
    cwd: Path | None = None,
    drive_status_dir: Path | None = None,
    sync_interval_s: int = 300,
    approval_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """脱离前端连接启动受监控任务，带防重入锁、退出码落盘与可选周期 Drive 轻量状态同步。"""
    if not command:
        raise ValueError("command 不得为空")
    rd = Path(run_dir).resolve()
    rd.mkdir(parents=True, exist_ok=True)
    pid_p = rd / "runner.pid"
    if pid_p.is_file():
        old_pid = int(pid_p.read_text(encoding="utf-8").strip())
        if is_pid_alive(old_pid):
            raise RuntimeError(
                f"拒绝重复启动：run_dir={rd} 原进程 pid={old_pid} 仍在运行 ({read_proc_cmdline(old_pid)})"
            )

    exit_p = rd / "runner.exitcode"
    if exit_p.exists():
        exit_p.unlink()
    log_p = rd / "runner.log"
    wrapper_p = rd / "_detached_wrapper.py"
    work_cwd = str((cwd or Path.cwd()).resolve())
    drive_dir_str = str(Path(drive_status_dir).resolve()) if drive_status_dir is not None else ""

    wrapper_code = f"""import json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

run_dir = Path({str(rd)!r})
cmd = {command!r}
cwd = {work_cwd!r}
log_path = Path({str(log_p)!r})
exit_path = Path({str(exit_p)!r})
drive_status_dir = Path({drive_dir_str!r}) if {drive_dir_str!r} else None
sync_interval_s = max(10, int({int(sync_interval_s)}))

sys.path.insert(0, cwd)
from experiments.coevo_benchmark.input_migration import atomic_write_json, atomic_write_text
from experiments.coevo_benchmark.colab_launcher import collect_host_resources, _read_tail

def _sync_live(child_pid, status, returncode=None):
    payload = {{
        "run_id": {run_id!r},
        "utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "child_pid": child_pid,
        "returncode": returncode,
        "resources": collect_host_resources(["/content", "/content/drive/MyDrive"]),
        "log_tail": _read_tail(log_path, max_lines=40),
    }}
    atomic_write_json(run_dir / "heartbeat.json", payload)
    if drive_status_dir is not None:
        try:
            drive_status_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(drive_status_dir / "heartbeat.json", payload)
            atomic_write_text(drive_status_dir / "runner_tail.log", payload["log_tail"] + "\\n")
        except Exception as exc:
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(f"[WATCHDOG] Drive status sync warning: {{exc}}\\n")

with log_path.open("ab") as lf:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, env=env)
    atomic_write_text(run_dir / "child.pid", f"{{proc.pid}}\\n")
    _sync_live(proc.pid, "running", None)
    last_sync = time.monotonic()
    while True:
        rc = proc.poll()
        now = time.monotonic()
        if rc is not None:
            atomic_write_text(exit_path, f"{{rc}}\\n")
            _sync_live(proc.pid, "finished" if rc == 0 else "failed", rc)
            sys.exit(rc)
        if now - last_sync >= sync_interval_s:
            _sync_live(proc.pid, "running", None)
            last_sync = now
        time.sleep(2.0)
"""
    atomic_write_text(wrapper_p, wrapper_code)

    # 通过短命中间进程拉起脱离守护进程并立即退出，避免父进程持有子进程句柄或触发 ResourceWarning
    spawn_code = (
        "import subprocess, sys; "
        f"f = open({str(rd / 'watchdog_stderr.log')!r}, 'ab'); "
        f"p = subprocess.Popen([sys.executable, '-u', {str(wrapper_p)!r}], "
        f"cwd={work_cwd!r}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=f, "
        "start_new_session=True, close_fds=True); "
        "print(p.pid)"
    )
    spawn_res = subprocess.run(
        [sys.executable, "-c", spawn_code],
        cwd=work_cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    wrapper_pid = int(spawn_res.stdout.strip().splitlines()[-1])
    atomic_write_text(pid_p, f"{wrapper_pid}\n")
    meta = {
        "run_id": run_id,
        "launched_utc": datetime.now(timezone.utc).isoformat(),
        "wrapper_pid": int(wrapper_pid),
        "command": list(command),
        "cwd": work_cwd,
        "drive_status_dir": drive_dir_str or None,
        "sync_interval_s": int(sync_interval_s),
        "approval_record": approval_record,
    }
    atomic_write_json(rd / "launcher_meta.json", meta)
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Colab VM 断联免疫后台启动与状态查询工具")
    sub = parser.add_subparsers(dest="action", required=True)

    p_launch = sub.add_parser("launch", help="脱离前端启动受监控后台任务")
    p_launch.add_argument("--run-dir", required=True)
    p_launch.add_argument("--run-id", required=True)
    p_launch.add_argument("--cwd", default=".")
    p_launch.add_argument("--drive-status-dir", default=None)
    p_launch.add_argument("--sync-interval-s", type=int, default=300)
    p_launch.add_argument("cmd", nargs=argparse.REMAINDER)

    p_status = sub.add_parser("status", help="查询后台任务存活状态与日志尾段")
    p_status.add_argument("--run-dir", required=True)

    args = parser.parse_args(argv)
    if args.action == "launch":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        meta = launch_detached(
            run_dir=Path(args.run_dir),
            run_id=args.run_id,
            command=cmd,
            cwd=Path(args.cwd),
            drive_status_dir=Path(args.drive_status_dir) if args.drive_status_dir else None,
            sync_interval_s=args.sync_interval_s,
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
    elif args.action == "status":
        st = get_run_status(Path(args.run_dir))
        print(json.dumps(st, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
