"""NVIDIA GPU detection via NVML with nvidia-smi fallback."""

from __future__ import annotations

import logging
import re
import subprocess

from whichllm.constants import NVIDIA_COMPUTE_CAPABILITY, _GiB
from whichllm.hardware.gpu_db import (
    _compile_token_pattern,
    _static_bandwidth,
    dbgpu_compute_capability,
    resolve_detected_bandwidth,
)
from whichllm.hardware.jetson import (
    detect_jetson_module,
    has_tegra_gpu_driver,
    is_tegra_gpu_name,
)
from whichllm.hardware.types import GPUInfo

logger = logging.getLogger(__name__)

_NVIDIA_UNIFIED_MEMORY_MARKERS = (
    "GB10",
    "DGX SPARK",
    "JETSON",
    "XAVIER",
)


_SORTED_CC_PATTERNS: list[tuple[re.Pattern[str], tuple[int, int]]] = [
    (_compile_token_pattern(key), NVIDIA_COMPUTE_CAPABILITY[key])
    for key in sorted(NVIDIA_COMPUTE_CAPABILITY, key=len, reverse=True)
]


def _lookup_compute_capability(name: str) -> tuple[int, int] | None:
    if not name:
        return None
    for pattern, cc in _SORTED_CC_PATTERNS:
        if pattern.search(name):
            return cc
    return None


def _resolve_compute_capability(
    name: str, vram_bytes: int | None
) -> tuple[int, int] | None:
    """The curated table, then dbgpu for the cards the table leaves out."""
    return _lookup_compute_capability(name) or dbgpu_compute_capability(
        name, vram_bytes
    )


def _lookup_bandwidth(name: str) -> float | None:
    """Curated GPU_BANDWIDTH lookup. Kept for regression tests; live detection
    goes through ``resolve_detected_bandwidth``, which also consults dbgpu."""
    return _static_bandwidth(name)


def _is_unified_memory_nvidia_gpu(name: str) -> bool:
    name_upper = name.upper()
    if any(marker in name_upper for marker in _NVIDIA_UNIFIED_MEMORY_MARKERS):
        return True
    # Tegra is a unified-memory SoC: the integrated GPU has no dedicated VRAM,
    # so the driver reports NVML_ERROR_NOT_SUPPORTED for the memory queries and
    # "[N/A]" through nvidia-smi. The "(nvgpu)" suffix identifies that GPU from
    # the driver name alone.
    return is_tegra_gpu_name(name)


def _system_memory_bytes() -> int:
    from whichllm.hardware.memory import detect_ram_bytes

    ram_bytes = detect_ram_bytes()
    if ram_bytes > 0:
        return ram_bytes
    return 128 * _GiB


def _make_nvidia_gpu(
    name: str,
    vram_bytes: int | None,
    cuda_version: str | None = None,
    mem_clock_mhz: float | None = None,
    *,
    detected_by: str,
) -> GPUInfo:
    # Computed from the driver-reported name, before the substitution below.
    shared_memory = _is_unified_memory_nvidia_gpu(name)

    # NVML reports one generic name per Tegra generation ("Orin (nvgpu)") that
    # cannot distinguish a 4 GB Orin Nano from a 64 GB AGX Orin — a 6x
    # bandwidth spread. Substitute the module name resolved from the device
    # tree so the curated tables can identify the actual board. An
    # unrecognised module keeps the generic name and resolves no bandwidth.
    if shared_memory and is_tegra_gpu_name(name):
        module = detect_jetson_module()
        if module is not None:
            name = module.name

    if shared_memory and (vram_bytes is None or vram_bytes <= 0):
        vram_bytes = _system_memory_bytes()
    elif vram_bytes is None:
        vram_bytes = 0

    return GPUInfo(
        name=name,
        vendor="nvidia",
        vram_bytes=vram_bytes,
        compute_capability=_resolve_compute_capability(name, vram_bytes),
        cuda_version=cuda_version,
        memory_bandwidth_gbps=resolve_detected_bandwidth(
            name, vram_bytes, mem_clock_mhz
        ),
        shared_memory=shared_memory,
        detected_by=detected_by,
    )


def _pcie_link(pynvml, handle) -> tuple[int | None, int | None]:
    """PCIe generation and lane count the GPU and its slot support together.

    The current link drops to Gen 1 while the GPU idles, so this reads the
    maximum instead. It is shown only; no estimate uses it.
    """
    try:
        generation = int(pynvml.nvmlDeviceGetMaxPcieLinkGeneration(handle))
        lanes = int(pynvml.nvmlDeviceGetMaxPcieLinkWidth(handle))
    except Exception as error:
        logger.debug(f"PCIe link unavailable ({error})")
        return None, None
    if generation <= 0 or lanes <= 0:
        return None, None
    return generation, lanes


def _run_smi_query(fields: str) -> str:
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        capture_output=True,
        check=True,
        text=True,
        timeout=5,
    )
    return result.stdout


def _detect_nvidia_gpus_via_smi() -> list[GPUInfo]:
    """Detect NVIDIA GPUs using nvidia-smi when Python NVML cannot load.

    The max memory clock (used to disambiguate same-name memory variants such as
    GTX 1650 GDDR5/GDDR6) is queried opportunistically. If the 3-field query
    fails on a driver/card that rejects ``clocks.max.memory``, we retry the
    original 2-field query so a missing optional field never wipes out detection.
    """
    fields = 3
    try:
        stdout = _run_smi_query("name,memory.total,clocks.max.memory")
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as e:
        logger.debug(f"nvidia-smi 3-field query failed ({e}); retrying without clock")
        fields = 2
        try:
            stdout = _run_smi_query("name,memory.total")
        except (FileNotFoundError, subprocess.SubprocessError, OSError) as e2:
            logger.debug(f"nvidia-smi fallback failed: {e2}")
            return []

    gpus: list[GPUInfo] = []
    for line in stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        # A tool that ignores --query-gpu (a wrapper or shim named nvidia-smi)
        # exits 0 with its own table; one such row became a 1 MB GPU (#190).
        if not 2 <= len(parts) <= fields or not parts[0] or "|" in parts[0]:
            continue

        name, memory_mib_text = parts[0], parts[1]
        # clocks.max.memory is MHz (or "[N/A]" on some cards/drivers).
        mem_clock_mhz: float | None = None
        if len(parts) == 3:
            clock_match = re.search(r"\d+", parts[2])
            if clock_match:
                mem_clock_mhz = float(clock_match.group(0))

        match = re.fullmatch(r"(\d+)(?:\s*MiB)?", memory_mib_text)
        if not match:
            if not _is_unified_memory_nvidia_gpu(name):
                logger.debug(f"Could not parse nvidia-smi memory value: {line!r}")
                continue
            gpus.append(
                _make_nvidia_gpu(
                    name, None, mem_clock_mhz=mem_clock_mhz, detected_by="nvidia-smi"
                )
            )
            continue

        memory_mib = int(match.group(1))
        gpus.append(
            _make_nvidia_gpu(
                name,
                memory_mib * 1024**2,
                mem_clock_mhz=mem_clock_mhz,
                detected_by="nvidia-smi",
            )
        )

    return gpus


def _detect_tegra_gpu() -> list[GPUInfo]:
    """The Jetson GPU from the device tree, when no NVIDIA tool lists it.

    Xavier's JetPack 5 ships neither libnvidia-ml nor nvidia-smi, so NVML and
    the nvidia-smi fallback both come back empty on a working GPU (#190). An
    identified module whose GPU driver is loaded is that integrated GPU, and it
    shares the system RAM: MemTotal, never swap.
    """
    module = detect_jetson_module()
    if module is None or not has_tegra_gpu_driver():
        return []
    logger.debug(
        f"No NVIDIA tool listed a GPU; using {module.name} from the device tree"
    )
    return [_make_nvidia_gpu(module.name, None, detected_by="device-tree")]


def detect_nvidia_gpus() -> list[GPUInfo]:
    """Detect NVIDIA GPUs. Returns empty list on failure."""
    return _enumerate_nvidia_gpus() or _detect_tegra_gpu()


def _enumerate_nvidia_gpus() -> list[GPUInfo]:
    """GPUs NVML lists, else the ones nvidia-smi lists."""
    try:
        import pynvml
    except ImportError:
        logger.debug("pynvml not installed, trying nvidia-smi fallback")
        return _detect_nvidia_gpus_via_smi()

    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        logger.debug("NVML init failed, trying nvidia-smi fallback")
        return _detect_nvidia_gpus_via_smi()

    gpus: list[GPUInfo] = []
    try:
        count = pynvml.nvmlDeviceGetCount()
        # Get CUDA driver version
        try:
            pynvml.nvmlSystemGetDriverVersion()  # ensure driver is accessible
            cuda_version = pynvml.nvmlSystemGetCudaDriverVersion_v2()
            cuda_str = f"{cuda_version // 1000}.{(cuda_version % 1000) // 10}"
        except Exception:
            cuda_str = None

        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")

            try:
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                vram_bytes = mem_info.total
            except pynvml.NVMLError:
                if not _is_unified_memory_nvidia_gpu(name):
                    raise
                logger.debug(f"NVML did not report dedicated memory for {name}")
                vram_bytes = None

            # Max memory clock (MHz) disambiguates same-name memory variants
            # (e.g. GTX 1650 GDDR5 vs GDDR6). Optional: not all drivers expose it.
            try:
                mem_clock_mhz: float | None = float(
                    pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_MEM)
                )
            except Exception as clock_err:
                # Optional: without it, same-name memory variants fall back to the
                # curated default. Log so an unexpected under-serve is diagnosable.
                logger.debug(
                    f"max mem clock unavailable for {name} "
                    f"({clock_err}); bandwidth from name only"
                )
                mem_clock_mhz = None

            gpu = _make_nvidia_gpu(
                name, vram_bytes, cuda_str, mem_clock_mhz, detected_by="nvml"
            )
            if not gpu.shared_memory:
                gpu.pcie_generation, gpu.pcie_lanes = _pcie_link(pynvml, handle)
            gpus.append(gpu)
    except pynvml.NVMLError as e:
        logger.debug(f"Error enumerating NVIDIA GPUs: {e}")
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    if gpus:
        return gpus

    logger.debug("NVML returned no NVIDIA GPUs, trying nvidia-smi fallback")
    return _detect_nvidia_gpus_via_smi()
