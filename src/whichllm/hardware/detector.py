"""Unified hardware detection orchestrator."""

from __future__ import annotations

import logging
import platform

from whichllm.hardware.amd import apus_yield_to_dedicated_gpus, detect_amd_gpus
from whichllm.hardware.apple import detect_apple_gpu, detect_apple_gpu_linux
from whichllm.hardware.cpu import detect_avx_support, detect_cpu_cores, detect_cpu_name
from whichllm.hardware.intel import detect_intel_gpus
from whichllm.hardware.memory import (
    detect_available_ram_bytes,
    detect_disk_free_bytes,
    detect_ram_bytes,
)
from whichllm.hardware.nvidia import detect_nvidia_gpus
from whichllm.hardware.ram_bandwidth import _is_wsl, detect_ram_bandwidth
from whichllm.hardware.types import HardwareInfo
from whichllm.hardware.windows import detect_windows_gpus

logger = logging.getLogger(__name__)


def detect_hardware() -> HardwareInfo:
    """Detect all hardware. Each detector is fail-safe (returns empty on error)."""
    os_name = platform.system().lower()
    if os_name not in ("linux", "darwin", "windows"):
        os_name = "linux"

    # GPU detection
    gpus = []
    gpus.extend(detect_nvidia_gpus())
    if os_name == "linux":
        gpus.extend(detect_amd_gpus())
        gpus.extend(detect_intel_gpus())
        gpus.extend(detect_apple_gpu_linux())
        apus_yield_to_dedicated_gpus(gpus)
    if os_name == "darwin":
        gpus.extend(detect_apple_gpu())
    if os_name == "windows":
        gpus.extend(detect_windows_gpus())

    # CPU
    cpu_name = detect_cpu_name()
    cpu_cores = detect_cpu_cores()
    has_avx2, has_avx512 = detect_avx_support()

    # Memory
    ram_bytes = detect_ram_bytes()
    ram_available = detect_available_ram_bytes()
    disk_free = detect_disk_free_bytes()
    ram_bandwidth = detect_ram_bandwidth(os_name, cpu_name, gpus)

    return HardwareInfo(
        gpus=gpus,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        has_avx2=has_avx2,
        has_avx512=has_avx512,
        ram_bytes=ram_bytes,
        ram_available_bytes=ram_available,
        ram_bandwidth_gbps=ram_bandwidth.gbps,
        ram_bandwidth_source=ram_bandwidth.source,
        ram_bandwidth_detail=ram_bandwidth.detail,
        disk_free_bytes=disk_free,
        os=os_name,
        wsl=_is_wsl(),
    )
