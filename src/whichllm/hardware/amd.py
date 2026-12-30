"""AMD GPU detection via rocm-smi with Linux fallback probes."""

from __future__ import annotations

import json
import logging
import re
import shlex
import subprocess
from pathlib import Path

from whichllm.constants import AMD_PCI_DEVICE_NAMES, AMD_SHARED_MEMORY_APU_MARKERS, _GiB
from whichllm.hardware.gpu_db import _static_bandwidth, resolve_detected_bandwidth
from whichllm.hardware.types import GPUInfo

logger = logging.getLogger(__name__)

_DISPLAY_CLASSES = (
    "vga compatible controller",
    "3d controller",
    "display controller",
)


def _lookup_bandwidth(name: str) -> float | None:
    """Curated GPU_BANDWIDTH lookup, compound-lspci aware. Kept for regression
    tests; live detection goes through ``resolve_detected_bandwidth``, which
    also consults dbgpu."""
    return _static_bandwidth(name)


def _is_shared_memory_apu(name: str) -> bool:
    name_upper = name.upper()
    return any(marker in name_upper for marker in AMD_SHARED_MEMORY_APU_MARKERS)


def _normalize_apu_vram(name: str, vram_bytes: int) -> int:
    if _is_shared_memory_apu(name) and vram_bytes < 2 * _GiB:
        return 0
    return vram_bytes


def _make_gpu(
    name: str,
    *,
    vram_bytes: int = 0,
    rocm_version: str | None = None,
    gtt_bytes: int = 0,
) -> GPUInfo:
    shared_memory = _is_shared_memory_apu(name)
    gpu_memory = _normalize_apu_vram(name, vram_bytes)
    if shared_memory and gtt_bytes > 0:
        # An APU's GPU can use its BIOS carve-out plus the GTT, the system RAM
        # the amdgpu driver lets it map (half of RAM by default; raised with
        # amdgpu.gttsize or ttm.pages_limit). That, not all of RAM, is what
        # llama.cpp's ROCm and Vulkan backends can allocate.
        gpu_memory = vram_bytes + gtt_bytes
    return GPUInfo(
        name=name,
        vendor="amd",
        vram_bytes=gpu_memory,
        rocm_version=rocm_version,
        memory_bandwidth_gbps=resolve_detected_bandwidth(name, vram_bytes),
        shared_memory=shared_memory,
        gtt_bytes=gtt_bytes,
    )


def apus_yield_to_dedicated_gpus(gpus: list[GPUInfo]) -> None:
    """Next to a card with VRAM of its own, an APU is the system-RAM iGPU again.

    The GTT makes an APU with a 512 MB carve-out a 16 GB GPU on a 32 GB
    laptop, more than the RTX 4060 beside it, and the largest pool is the one
    models are placed and timed on. A model runs on the card, though, so
    such an APU goes back to no memory of its own, which keeps it out of the
    fit as it was before its GTT was read.

    The APU gives way when its carve-out is no larger than the card's VRAM and
    the card's memory is faster. A raised carve-out of 2, 4 or 8 GB still gives
    way to an 8 GB card, while Strix Halo keeps the fit next to a GT 1030 and
    gives way to an RTX 4090. A card with no known bandwidth counts as faster.
    """
    cards = [g for g in gpus if not g.shared_memory and g.vram_bytes >= 2 * _GiB]
    for gpu in gpus:
        if gpu.vendor != "amd" or not gpu.shared_memory or gpu.gtt_bytes <= 0:
            continue
        carve_out = gpu.vram_bytes - gpu.gtt_bytes
        bandwidth = gpu.memory_bandwidth_gbps or 0
        if any(
            carve_out <= card.vram_bytes
            and (card.memory_bandwidth_gbps or float("inf")) > bandwidth
            for card in cards
        ):
            gpu.vram_bytes = 0
            gpu.gtt_bytes = 0


_AMD_VENDOR_MARKERS = (
    "advanced micro devices",
    "amd/ati",
    "[amd]",
    "[ati]",
    "ati technologies",
)


def _vendor_is_amd(vendor: str) -> bool:
    vendor_lower = vendor.lower()
    return any(marker in vendor_lower for marker in _AMD_VENDOR_MARKERS)


def _map_generic_pci_name(name: str) -> str:
    if not name.strip().lower().startswith("device"):
        return name
    match = re.search(r"\[([0-9a-fA-F]{4})\]\s*$", name)
    if not match:
        return name
    return AMD_PCI_DEVICE_NAMES.get(f"0x{match.group(1).lower()}", name)


def _detect_from_lspci() -> list[str]:
    try:
        result = subprocess.run(
            ["lspci", "-mm", "-nn"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        logger.debug("lspci not available or timed out")
        return []

    if result.returncode != 0:
        return []

    names: list[str] = []
    seen: set[str] = set()
    for line in result.stdout.splitlines():
        # `lspci -mm` is the machine-parsable format:
        #   <slot> "<class>" "<vendor>" "<device>" [flags] ["<subvendor>" "<subdevice>"]
        # Parse the quoted columns properly and check the vendor field
        # specifically, instead of substring-matching the whole line (which
        # would treat e.g. "Intel Corpor[ati]on" as AMD).
        try:
            tokens = shlex.split(line)
        except ValueError:
            continue
        if len(tokens) < 4:
            continue
        device_class, vendor, device = tokens[1], tokens[2], tokens[3]
        normalized_class = device_class.split(" [", 1)[0].lower()
        if normalized_class not in _DISPLAY_CLASSES:
            continue
        if not _vendor_is_amd(vendor):
            continue
        name = _map_generic_pci_name(device.strip()) or "AMD Graphics"
        if name not in seen:
            names.append(name)
            seen.add(name)
    return names


def _read_int(path: Path) -> int:
    try:
        text = path.read_text().strip()
    except OSError:
        return 0
    try:
        return int(text, 0)
    except ValueError:
        return 0


def _detect_from_sysfs(drm_path: Path = Path("/sys/class/drm")) -> list[GPUInfo]:
    gpus: list[GPUInfo] = []
    seen: set[str] = set()
    try:
        cards = sorted(drm_path.glob("card[0-9]*"))
    except OSError:
        return []

    for card in cards:
        device = card / "device"
        try:
            vendor = (device / "vendor").read_text().strip().lower()
        except OSError:
            continue
        if vendor != "0x1002":
            continue

        name = "AMD Graphics"
        known_device = False
        try:
            device_id = (device / "device").read_text().strip().lower()
            mapped_name = AMD_PCI_DEVICE_NAMES.get(device_id)
            if mapped_name:
                name = mapped_name
                known_device = True
        except OSError:
            pass

        try:
            product_name = (device / "product_name").read_text().strip()
            if product_name and not known_device:
                name = product_name
        except OSError:
            pass

        vram_bytes = _read_int(device / "mem_info_vram_total")
        gtt_bytes = _read_int(device / "mem_info_gtt_total")
        key = f"{name}:{vram_bytes}"
        if key in seen:
            continue
        seen.add(key)
        gpus.append(_make_gpu(name, vram_bytes=vram_bytes, gtt_bytes=gtt_bytes))
    return gpus


def _read_sysfs_amd_vram(drm_path: Path = Path("/sys/class/drm")) -> list[int]:
    """Read VRAM for each AMD GPU from sysfs, in card order."""
    return _read_sysfs_amd_values("mem_info_vram_total", drm_path)


def _read_sysfs_amd_gtt(drm_path: Path = Path("/sys/class/drm")) -> list[int]:
    """Read the GTT size for each AMD GPU from sysfs, in card order."""
    return _read_sysfs_amd_values("mem_info_gtt_total", drm_path)


def _read_sysfs_amd_values(attribute: str, drm_path: Path) -> list[int]:
    result: list[int] = []
    try:
        cards = sorted(drm_path.glob("card[0-9]*"))
    except OSError:
        return []
    for card in cards:
        device = card / "device"
        try:
            vendor = (device / "vendor").read_text().strip().lower()
        except OSError:
            continue
        if vendor != "0x1002":
            continue
        result.append(_read_int(device / attribute))
    return result


def _detect_amd_gpus_fallback() -> list[GPUInfo]:
    # Prefer sysfs: it provides VRAM and sometimes a clean product name.
    sysfs_gpus = _detect_from_sysfs()

    if sysfs_gpus:
        # If sysfs names are generic ("AMD Graphics"), enrich with lspci names.
        has_generic = any(g.name == "AMD Graphics" for g in sysfs_gpus)
        if has_generic:
            lspci_names = _detect_from_lspci()
            if lspci_names and len(lspci_names) == len(sysfs_gpus):
                # A generic name is no APU's, so its vram_bytes is still the
                # carve-out alone and the GTT is added here, under its real
                # name.
                return [
                    _make_gpu(
                        lspci_names[i],
                        vram_bytes=gpu.vram_bytes,
                        gtt_bytes=gpu.gtt_bytes,
                    )
                    if gpu.name == "AMD Graphics"
                    else gpu
                    for i, gpu in enumerate(sysfs_gpus)
                ]
        return sysfs_gpus

    # sysfs unavailable; fall back to lspci (name only), enriching with
    # sysfs VRAM when possible.
    names = _detect_from_lspci()
    if names:
        vram_list = _read_sysfs_amd_vram()
        gtt_list = _read_sysfs_amd_gtt()
        return [
            _make_gpu(
                name,
                vram_bytes=vram_list[i] if i < len(vram_list) else 0,
                gtt_bytes=gtt_list[i] if i < len(gtt_list) else 0,
            )
            for i, name in enumerate(names)
        ]
    return []


def detect_amd_gpus() -> list[GPUInfo]:
    """Detect AMD GPUs. Returns empty list on failure."""
    gpus: list[GPUInfo] = []

    # Get product names
    try:
        result = subprocess.run(
            ["rocm-smi", "--showproductname", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return _detect_amd_gpus_fallback()
        product_data = json.loads(result.stdout)
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        logger.debug("rocm-smi not available or failed")
        return _detect_amd_gpus_fallback()

    # Get VRAM info
    try:
        result = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return _detect_amd_gpus_fallback()
        mem_data = json.loads(result.stdout)
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        logger.debug("Failed to get AMD VRAM info")
        return _detect_amd_gpus_fallback()

    # Get ROCm version
    rocm_version = None
    try:
        result = subprocess.run(
            ["rocm-smi", "--showdriverversion", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            driver_data = json.loads(result.stdout)
            # Extract version from first card entry
            for key, val in driver_data.items():
                if isinstance(val, dict) and "Driver version" in val:
                    rocm_version = val["Driver version"]
                    break
    except Exception:
        pass

    # GTT comes from sysfs; rocm-smi lists the cards in the same order.
    gtt_list = _read_sysfs_amd_gtt()

    # Parse GPU info - rocm-smi JSON keys are like "card0", "card1"
    for index, key in enumerate(
        sorted(k for k in product_data if k.startswith("card"))
    ):
        card_info = product_data[key]
        # rocm-smi JSON uses "Card Series" (capital S) for the human-readable name.
        # Fall back through SKU only as a last resort.
        name = (
            card_info.get("Card Series")
            or card_info.get("Card series")
            or card_info.get("Card SKU")
            or "Unknown AMD GPU"
        )

        vram_total = 0
        if key in mem_data:
            vram_str = mem_data[key].get("VRAM Total Memory (B)", "0")
            try:
                vram_total = int(vram_str)
            except (ValueError, TypeError):
                pass

        sku = card_info.get("Card SKU")
        identity = sku if isinstance(sku, str) and _is_shared_memory_apu(sku) else name
        gpu = _make_gpu(
            identity,
            vram_bytes=vram_total,
            rocm_version=rocm_version,
            gtt_bytes=gtt_list[index] if index < len(gtt_list) else 0,
        )
        gpu.name = name
        gpus.append(gpu)

    return gpus
