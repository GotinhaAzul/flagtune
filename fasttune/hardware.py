"""Hardware detection with no third-party dependencies.

NVIDIA is queried through nvidia-smi; Apple and Windows memory through their
native APIs. Anything undetected falls back to a CPU-only profile, and the CLI
lets the user override VRAM with --vram-mib.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional


@dataclass
class Hardware:
    gpu_name: str = ""
    vram_total_mib: int = 0
    vram_free_mib: int = 0
    cpu_physical: int = 0
    cpu_logical: int = 0
    ram_total_mib: int = 0
    ram_available_mib: int = 0
    backend: str = "cpu"

    @property
    def has_gpu(self) -> bool:
        return self.vram_total_mib > 0

    def summary(self) -> str:
        if self.has_gpu:
            return "%s · %d MiB VRAM (%d free) · %d cores · %.1f GiB RAM" % (
                self.gpu_name,
                self.vram_total_mib,
                self.vram_free_mib,
                self.cpu_physical or self.cpu_logical,
                self.ram_total_mib / 1024.0,
            )
        return "CPU-only · %d cores · %.1f GiB RAM" % (
            self.cpu_physical or self.cpu_logical,
            self.ram_total_mib / 1024.0,
        )


def _nvidia() -> Optional[Hardware]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    first = out.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 3:
        return None
    try:
        return Hardware(
            gpu_name=parts[0],
            vram_total_mib=int(float(parts[1])),
            vram_free_mib=int(float(parts[2])),
            backend="cuda",
        )
    except ValueError:
        return None


def _cpu_counts() -> tuple:
    logical = os.cpu_count() or 1
    physical = logical
    if platform.system() == "Linux" and shutil.which("lscpu"):
        try:
            out = subprocess.run(
                ["lscpu", "-p=core,socket"], capture_output=True, text=True, timeout=10
            )
            pairs = {
                line.strip()
                for line in out.stdout.splitlines()
                if line.strip() and not line.startswith("#")
            }
            if pairs:
                physical = len(pairs)
        except (OSError, subprocess.TimeoutExpired):
            pass
    elif platform.system() == "Darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True, timeout=10
            )
            physical = int(out.stdout.strip()) or physical
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    return max(1, physical), max(1, logical)


def _ram_mib() -> tuple:
    system = platform.system()
    if system == "Linux":
        total = avail = 0
        try:
            with open("/proc/meminfo", "r", encoding="ascii", errors="ignore") as f:
                for line in f:
                    parts = line.split()
                    if parts and parts[0] == "MemTotal:":
                        total = int(parts[1]) // 1024
                    elif parts and parts[0] == "MemAvailable:":
                        avail = int(parts[1]) // 1024
        except OSError:
            pass
        return total, avail
    if system == "Darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10
            )
            total = int(out.stdout.strip()) // (1024 * 1024)
            return total, total
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return 0, 0
    if system == "Windows":
        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemStatus()
        status.dwLength = ctypes.sizeof(_MemStatus)
        windll = getattr(ctypes, "windll", None)
        if windll and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return (
                status.ullTotalPhys // (1024 * 1024),
                status.ullAvailPhys // (1024 * 1024),
            )
    return 0, 0


def detect(vram_mib_override: int = 0) -> Hardware:
    hw = _nvidia() or Hardware()
    if vram_mib_override:
        hw.vram_total_mib = vram_mib_override
        hw.vram_free_mib = vram_mib_override
        if not hw.gpu_name:
            hw.gpu_name = "manual override"
        hw.backend = hw.backend if hw.backend != "cpu" else "manual"
    hw.cpu_physical, hw.cpu_logical = _cpu_counts()
    hw.ram_total_mib, hw.ram_available_mib = _ram_mib()
    return hw


def vram_free_mib() -> int:
    """Live free VRAM, used after a model load to report real headroom."""
    hw = _nvidia()
    return hw.vram_free_mib if hw else 0
