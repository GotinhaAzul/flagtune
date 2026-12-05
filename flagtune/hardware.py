"""Hardware detection with no third-party dependencies.

NVIDIA is queried through nvidia-smi, AMD through rocm-smi, Apple through
sysctl, and everything falls back to a CPU profile. Unknown fields stay empty
rather than becoming guesses.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import List, Optional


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
    gpu_vendor: str = "none"
    gpu_count: int = 0
    compute_cap: str = ""
    driver: str = ""
    unified_memory: bool = False
    cpu_flags: List[str] = field(default_factory=list)
    os_name: str = ""
    disk_free_gib: float = 0.0
    backends: List[str] = field(default_factory=list)

    @property
    def has_gpu(self) -> bool:
        return self.vram_total_mib > 0 or self.gpu_vendor in ("nvidia", "amd", "apple", "intel")

    @property
    def capacity_mib(self) -> int:
        """Memory a model can use, with the desktop's share removed."""
        if self.unified_memory:
            return max(0, self.ram_total_mib - 4096)
        if self.has_gpu and self.vram_total_mib:
            return max(0, self.vram_total_mib - 512)
        return max(0, self.ram_available_mib - 2048)

    @property
    def has_avx512(self) -> bool:
        return any(f.startswith("avx512f") or f == "avx512" for f in self.cpu_flags)

    @property
    def has_amx(self) -> bool:
        return any(f.startswith("amx_") for f in self.cpu_flags)

    def summary(self) -> str:
        if self.has_gpu:
            label = self.gpu_name or self.gpu_vendor
            if self.gpu_count > 1:
                label += " ×%d" % self.gpu_count
            return "%s · %d MiB VRAM (%d free) · %d cores · %.1f GiB RAM" % (
                label,
                self.vram_total_mib,
                self.vram_free_mib,
                self.cpu_physical or self.cpu_logical,
                self.ram_total_mib / 1024.0,
            )
        return "CPU-only · %d cores · %.1f GiB RAM" % (
            self.cpu_physical or self.cpu_logical,
            self.ram_total_mib / 1024.0,
        )


def _run(cmd: List[str], timeout: int = 10) -> Optional[str]:
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if cp.returncode != 0:
        return None
    return cp.stdout


def _nvidia() -> Optional[Hardware]:
    if not shutil.which("nvidia-smi"):
        return None
    out = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if not out or not out.strip():
        return None
    names, total, free, caps, drivers = [], 0, 0, set(), set()
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        names.append(parts[0])
        try:
            total += int(float(parts[1]))
            free += int(float(parts[2]))
        except ValueError:
            pass
        caps.add(parts[3])
        drivers.add(parts[4])
    if not names:
        return None
    name = names[0] if len(names) == 1 else "%s ×%d" % (names[0], len(names))
    return Hardware(
        gpu_name=name,
        vram_total_mib=total,
        vram_free_mib=free,
        backend="cuda",
        gpu_vendor="nvidia",
        gpu_count=len(names),
        compute_cap=",".join(sorted(c for c in caps if c)),
        driver=",".join(sorted(d for d in drivers if d)),
    )


def _amd() -> Optional[Hardware]:
    if not shutil.which("rocm-smi"):
        return None
    total = free = 0
    count = 0
    out = _run(["rocm-smi", "--showmeminfo", "vram", "--json"])
    if out:
        try:
            data = json.loads(out)
            for card in data.values() if isinstance(data, dict) else []:
                if not isinstance(card, dict):
                    continue
                t = int(card.get("VRAM Total Memory (B)", 0))
                u = int(card.get("VRAM Total Used Memory (B)", 0))
                total += t // (1024 * 1024)
                free += max(0, t - u) // (1024 * 1024)
                count += 1
        except (ValueError, TypeError):
            pass
    name = "AMD GPU"
    prod = _run(["rocm-smi", "--showproductname", "--json"])
    if prod:
        try:
            data = json.loads(prod)
            for card in data.values() if isinstance(data, dict) else []:
                if isinstance(card, dict):
                    name = card.get("Card series") or card.get("Card SKU") or name
                    break
        except (ValueError, TypeError):
            pass
    return Hardware(
        gpu_name=name,
        vram_total_mib=total,
        vram_free_mib=free or total,
        backend="rocm",
        gpu_vendor="amd",
        gpu_count=max(1, count),
    )


def _apple() -> Optional[Hardware]:
    if platform.system() != "Darwin" or platform.machine() not in ("arm64", "aarch64"):
        return None
    chip = (_run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip() or "Apple Silicon"
    total_mib, avail_mib = _ram_mib()
    return Hardware(
        gpu_name=chip,
        vram_total_mib=total_mib,
        vram_free_mib=avail_mib,
        backend="metal",
        gpu_vendor="apple",
        gpu_count=1,
        unified_memory=True,
    )


def _intel() -> Optional[Hardware]:
    if not shutil.which("xpu-smi") and not shutil.which("sycl-ls"):
        return None
    return Hardware(
        gpu_name="Intel GPU",
        backend="xpu",
        gpu_vendor="intel",
        gpu_count=1,
    )


def _cpu_counts() -> tuple:
    logical = os.cpu_count() or 1
    physical = logical
    if platform.system() == "Linux" and shutil.which("lscpu"):
        out = _run(["lscpu", "-p=core,socket"])
        if out:
            pairs = {
                line.strip()
                for line in out.splitlines()
                if line.strip() and not line.startswith("#")
            }
            if pairs:
                physical = len(pairs)
    elif platform.system() == "Darwin":
        out = _run(["sysctl", "-n", "hw.physicalcpu"])
        try:
            physical = int((out or "").strip()) or physical
        except ValueError:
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
        out = _run(["sysctl", "-n", "hw.memsize"])
        try:
            total = int((out or "").strip()) // (1024 * 1024)
            return total, total
        except ValueError:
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


def _cpu_flags() -> List[str]:
    flags = set()
    system = platform.system()
    if system == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="ascii", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("flags"):
                        flags.update(line.split(":", 1)[1].split())
                        break
        except OSError:
            pass
    elif system == "Darwin":
        for key in ("machdep.cpu.features", "machdep.cpu.leaf7_features"):
            out = (_run(["sysctl", "-n", key]) or "").strip()
            flags.update(t.lower() for t in out.split())
    return sorted(flags)


def _backends() -> List[str]:
    found = []
    if shutil.which("nvidia-smi"):
        found.append("cuda")
    if shutil.which("rocm-smi"):
        found.append("rocm")
    if platform.system() == "Darwin":
        found.append("metal")
    if shutil.which("vulkaninfo"):
        found.append("vulkan")
    if shutil.which("sycl-ls"):
        found.append("xpu")
    return found


def _disk_free_gib(path: str) -> float:
    try:
        return shutil.disk_usage(path).free / (1024.0 ** 3)
    except OSError:
        return 0.0


def detect(vram_mib_override: int = 0, disk_path: str = "") -> Hardware:
    hw = _nvidia() or _amd() or _apple() or _intel() or Hardware()
    if vram_mib_override:
        hw.vram_total_mib = vram_mib_override
        hw.vram_free_mib = vram_mib_override
        if not hw.gpu_name:
            hw.gpu_name = "manual override"
        if hw.gpu_vendor == "none":
            hw.gpu_vendor = "manual"
        if hw.backend == "cpu":
            hw.backend = "manual"
    hw.cpu_physical, hw.cpu_logical = _cpu_counts()
    hw.ram_total_mib, hw.ram_available_mib = _ram_mib()
    hw.cpu_flags = _cpu_flags()
    hw.os_name = platform.platform()
    hw.disk_free_gib = _disk_free_gib(disk_path or os.path.expanduser("~"))
    hw.backends = _backends()
    return hw


def vram_free_mib() -> int:
    """Live free VRAM (or unified memory), used while a server is loaded."""
    if platform.system() == "Darwin":
        return _ram_mib()[1]
    hw = _nvidia()
    if hw:
        return hw.vram_free_mib
    hw = _amd()
    return hw.vram_free_mib if hw else 0
