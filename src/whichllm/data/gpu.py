"""GPU bandwidth, VRAM, NVIDIA compute capability, and GPU markers."""

from __future__ import annotations

from typing import NamedTuple

_GiB = 1024**3


class CuratedGPUSpec(NamedTuple):
    """Small curated spec for GPUs missing or ambiguous in dbgpu."""

    name: str
    vendor: str
    vram_gb: float
    memory_bandwidth_gbps: float
    shared_memory: bool = False


AMD_SHARED_MEMORY_APU_MARKERS: tuple[str, ...] = (
    "STRIX HALO",
    "STRXLGEN",
    "RADEON 8050S",
    "RADEON 8060S",
    "RADEON 890M",
    "RADEON 880M",
    "RADEON 860M",
    "RADEON 840M",
    "RADEON 780M",
    "RADEON 760M",
    "RADEON 740M",
    "RADEON 680M",
    "RADEON 660M",
    "RYZEN AI 9",
    "RYZEN AI 7",
    "RYZEN AI 5",
    "RYZEN AI MAX",
)

AMD_PCI_DEVICE_NAMES: dict[str, str] = {
    "0x1586": "Strix Halo [Radeon Graphics]",
}

# GPU memory bandwidth in GB/s (theoretical peak)
# Key: substring matched against GPU name (case-insensitive)
GPU_BANDWIDTH: dict[str, float] = {
    # NVIDIA Consumer - RTX 50 series
    "RTX 5090 D v2": 1344.0,
    "RTX 5090": 1792.0,
    "RTX 5080": 960.0,
    "RTX 5070 Ti": 896.0,
    "RTX 5070": 672.0,
    "RTX 5060 Ti": 448.0,
    "RTX 5060": 448.0,
    "RTX 3050": 224.0,
    # NVIDIA Consumer - RTX 40 series
    "RTX 4090": 1008.0,
    "RTX 4080 SUPER": 736.0,
    "RTX 4080": 716.8,
    "RTX 4070 Ti SUPER": 672.0,
    "RTX 4070 Ti": 504.0,
    "RTX 4070 SUPER": 504.0,
    "RTX 4070": 504.0,
    "RTX 4060 Ti": 288.0,
    "RTX 4060": 272.0,
    # NVIDIA Consumer - RTX 30 series
    "RTX 3090 Ti": 1008.0,
    "RTX 3090": 936.2,
    "RTX 3080 Ti": 912.4,
    "RTX 3080": 760.3,
    "RTX 3070 Ti": 608.3,
    "RTX 3070": 448.0,
    "RTX 3060 Ti": 448.0,
    "RTX 3060": 360.0,
    # NVIDIA Consumer - RTX 20 series
    "RTX 2080 Ti": 616.0,
    "RTX 2080 SUPER": 496.0,
    "RTX 2080": 448.0,
    "RTX 2070 SUPER": 448.0,
    "RTX 2070": 448.0,
    "RTX 2060 SUPER": 448.0,
    "RTX 2060": 336.0,
    # NVIDIA Consumer - GTX 16 series
    "GTX 1660 Ti": 288.0,
    "GTX 1660 SUPER": 336.0,
    "GTX 1660": 192.0,
    "GTX 1650 SUPER": 192.0,
    # GTX 1650 GDDR5 (8 Gbps x 128-bit). A later GDDR6 revision runs 192 GB/s;
    # both share the TU117 die and PCI id 0x1F82, so they are disambiguated by
    # memory clock via GPU_MEMORY_CLOCK_VARIANTS below. 128 is the conservative
    # default used when the memory clock is unknown.
    "GTX 1650": 128.0,
    # NVIDIA Data Center
    # The driver names the three H100s apart; the bare key is the SXM5 module.
    "H100 PCIe": 2000.0,
    "H100 NVL": 3900.0,
    "H100": 3350.0,
    "H200": 4800.0,
    # The driver's "480GB" is the CPU's LPDDR5X, next to 96 GB of HBM3. Peaks
    # from NVIDIA's Grace Performance Tuning Guide.
    "GH200 144G": 4900.0,
    "GH200": 4000.0,
    "DGX Spark": 273.0,
    "GB10": 273.0,
    # NVIDIA Jetson Orin — unified LPDDR, theoretical peak like every other
    # entry here. Modules are identified from the device-tree part number (see
    # hardware/jetson.py) because every module of a generation reports the same
    # generic GPU name and Tegra supports neither nvmlDeviceGetMemoryInfo nor
    # clocks.max.memory. Values are from the NVIDIA module data sheets.
    #
    # Orin NX 16GB is the one measured here (p3767-0000, JetPack 6.2.3 / L4T
    # R36.5.0, MAXN): four Q4_K_M models from 4.44 to 8.38 GiB decode within
    # 1.6% of what 102.4 GB/s predicts, and no other candidate value tried came
    # within 32%. See tests/test_jetson_detection.py for the numbers.
    "Jetson AGX Orin": 204.8,
    "Jetson Orin NX 16GB": 102.4,
    "Jetson Orin NX 8GB": 102.4,
    # Orin Nano base values. JetPack 6.2 "Super Mode" raises these to 102 and
    # 51 GB/s under the higher nvpmodel profile, with no hardware change; the
    # conservative value is kept and --ram-bandwidth covers the Super case.
    "Jetson Orin Nano 8GB": 68.0,
    "Jetson Orin Nano 4GB": 34.0,
    # NVIDIA Jetson Xavier (Volta). JetPack 5 ships no NVML or nvidia-smi, so
    # these modules come from the device tree alone (#190). Data-sheet peaks:
    # AGX Xavier 256-bit LPDDR4x, Xavier NX 128-bit LPDDR4x.
    "Jetson AGX Xavier": 136.5,
    "Jetson Xavier NX": 59.7,
    # NVIDIA Jetson AGX Thor (T5000 module, 128 GB LPDDR5X). Data-sheet peak.
    "Jetson AGX Thor": 273.0,
    # The first two are what the driver calls the 80 GB cards.
    "A100-SXM4-80GB": 2039.0,
    "A100 80GB PCIe": 1935.0,
    "A100 80GB": 2039.0,
    "A100 40GB": 1555.0,
    "A100": 1555.0,
    "RTX A3000 Laptop": 264.0,
    "A6000": 768.0,
    "A5000": 768.0,
    "A4000": 448.0,
    "L40S": 864.0,
    "L40": 864.0,
    "L4": 300.0,
    "T4": 320.0,
    "V100": 900.0,
    "P100-PCIE-12GB": 549.0,
    "P100": 732.0,
    # Spelled out, or Apple's "M4" claims it.
    "Tesla M4": 88.0,
    # NVIDIA Maxwell (compute capability 5.0). Named like the Kepler Quadros
    # below, but still supported by CUDA 12 and Ollama.
    "Quadro K2200": 80.0,
    "Quadro K620": 29.0,
    # NVIDIA Kepler (legacy, Vulkan-only — no CUDA in modern llama.cpp).
    # Values are theoretical peak memory bandwidth (GB/s) from NVIDIA
    # datasheets. Kepler (compute capability 3.x) was dropped by CUDA 12 and
    # current llama.cpp CUDA builds, so these cards run via the Vulkan backend
    # on Linux. See VULKAN_ONLY_GPUS below.
    "Quadro K6000": 288.0,
    "Quadro K5200": 192.3,
    "Quadro K4200": 173.0,
    "Quadro K420": 29.0,
    "GTX 780 Ti": 336.0,
    "GTX 780": 288.4,
    "GTX 770": 224.3,
    "GTX 760": 192.2,
    # AMD
    "R9700": 640.0,
    "RX 9070 XT": 640.0,
    "RX 9070 GRE": 432.0,
    "RX 9070": 640.0,
    "RX 9060 XT": 320.0,
    "RX 7900 XTX": 960.0,
    "RX 7900 XT": 800.0,
    "RX 7800 XT": 624.0,
    "RX 7700 XT": 432.0,
    "RX 7600": 288.0,
    "RX 6950 XT": 576.0,
    "RX 6900 XT": 512.0,
    "RX 6800 XT": 512.0,
    "RX 6800": 512.0,
    "RX 6750 XT": 432.0,
    "RX 6700 XT": 384.0,
    "RX 6700": 320.0,
    "RX 6650 XT": 280.0,
    "RX 6600 XT": 256.0,
    "RX 6600": 224.0,
    # AMD APUs / shared-memory graphics
    "Ryzen AI MAX+ 395": 256.0,
    "Ryzen AI MAX 395": 256.0,
    "Radeon 890M": 120.0,
    "Radeon 880M": 120.0,
    "Radeon 860M": 90.0,
    "Radeon 840M": 60.0,
    "Radeon 780M": 90.0,
    "Radeon 760M": 75.0,
    "Radeon 740M": 60.0,
    "Radeon 680M": 75.0,
    "Radeon 660M": 55.0,
    "Radeon 8060S": 256.0,
    "Radeon 8050S": 256.0,
    "Strix Halo": 256.0,
    "STRXLGEN": 256.0,
    "MI300X": 5300.0,
    "MI250X": 3276.0,
    "MI210": 1638.0,
    # Intel discrete GPUs
    "Arc Pro B70": 608.0,
    "Battlemage G31": 608.0,
    # Apple Silicon (unified memory bandwidth)
    "M1 Ultra": 800.0,
    "M1 Max": 400.0,
    "M1 Pro": 200.0,
    "M1": 68.25,
    "M2 Ultra": 800.0,
    "M2 Max": 400.0,
    "M2 Pro": 200.0,
    "M2": 100.0,
    "M3 Ultra": 800.0,
    "M3 Max": 400.0,
    "M3 Pro": 150.0,
    "M3": 100.0,
    "M4 Ultra": 819.2,
    "M4 Max": 546.0,
    "M4 Pro": 273.0,
    "M4": 120.0,
    "M5 Max": 614.0,
    "M5 Pro": 307.0,
    "M5": 153.0,
}

# Max chips with a quarter of the memory bus disabled, by unified memory in GB.
# Each size below comes only with the 30- or 32-core GPU, so it identifies them.
APPLE_CUT_DOWN_BANDWIDTH: dict[tuple[str, int], float] = {
    ("M3 Max", 36): 300.0,
    ("M3 Max", 96): 300.0,
    ("M4 Max", 36): 410.0,
    ("M5 Max", 36): 460.0,
}

CURATED_GPU_SPECS: dict[str, CuratedGPUSpec] = {
    "Arc Pro B70": CuratedGPUSpec(
        name="Intel Arc Pro B70",
        vendor="intel",
        vram_gb=32.0,
        memory_bandwidth_gbps=608.0,
    ),
    "Battlemage G31": CuratedGPUSpec(
        name="Battlemage G31 [Intel Graphics]",
        vendor="intel",
        vram_gb=32.0,
        memory_bandwidth_gbps=608.0,
    ),
}

INTEL_PCI_DEVICE_NAMES: dict[str, str] = {
    "0xe223": "Battlemage G31 [Intel Graphics]",
}

# NVIDIA GPU compute capability lookup (substring match, case-insensitive)
NVIDIA_COMPUTE_CAPABILITY: dict[str, tuple[int, int]] = {
    # RTX 50 series (Blackwell)
    "RTX 5090": (12, 0),
    "RTX 5080": (12, 0),
    "RTX 5070": (12, 0),
    "RTX 5070 Ti": (12, 0),
    "RTX 5060": (12, 0),
    # RTX 40 series (Ada Lovelace)
    "RTX 4090": (8, 9),
    "RTX 4080": (8, 9),
    "RTX 4070": (8, 9),
    "RTX 4060": (8, 9),
    # RTX 30 series (Ampere)
    "RTX 3090": (8, 6),
    "RTX 3080": (8, 6),
    "RTX 3070": (8, 6),
    "RTX 3060": (8, 6),
    # RTX 20 series (Turing)
    "RTX 2080": (7, 5),
    "RTX 2070": (7, 5),
    "RTX 2060": (7, 5),
    # GTX 16 series (Turing)
    "GTX 1660": (7, 5),
    "GTX 1650 SUPER": (7, 5),
    "GTX 1650": (7, 5),
    # GTX 10 series (Pascal)
    "GTX 1080": (6, 1),
    "GTX 1070": (6, 1),
    "GTX 1060": (6, 1),
    # Data Center
    "H100": (9, 0),
    "H200": (9, 0),
    "GH200": (9, 0),
    "DGX Spark": (12, 1),
    "GB10": (12, 1),
    # Jetson Orin. A bare generation name, because the AGX module puts a word
    # in between ("Jetson AGX Orin").
    "Orin": (8, 7),  # Ampere
    "Xavier": (7, 2),  # Volta
    # Blackwell, as nvidia-smi's compute_cap reports it on a Jetson AGX Thor.
    "Thor": (11, 0),
    "A100": (8, 0),
    "A100X": (8, 0),
    "RTX A3000 Laptop": (8, 6),
    "A6000": (8, 6),
    "A5000": (8, 6),
    "A4000": (8, 6),
    "A4000H": (8, 6),
    "L40S": (8, 9),
    "L40": (8, 9),
    "L40G": (8, 9),
    "L4": (8, 9),
    "T4": (7, 5),
    "T4G": (7, 5),
    "V100": (7, 0),
    "V100S": (7, 0),
    "GV100": (7, 0),
    "P100": (6, 0),
    "GP100": (6, 0),
    # Maxwell, despite the K in the name
    "Quadro K2200": (5, 0),
    "Quadro K620": (5, 0),
    # Kepler series (compute capability 3.x) — legacy, Vulkan-only.
    # CUDA 12 and current llama.cpp CUDA builds dropped Kepler support, so
    # these cards only run through the Vulkan backend. See VULKAN_ONLY_GPUS.
    "Quadro K6000": (3, 5),
    "Quadro K5200": (3, 5),
    "Quadro K4200": (3, 0),
    "Quadro K420": (3, 0),
    "GTX 780": (3, 5),
    "GTX 770": (3, 0),
    "GTX 760": (3, 0),
}

# GPUs sold under one marketing name in multiple memory configurations that the
# driver name and PCI device id cannot tell apart, resolved by max memory clock
# (MHz) at detection time. Each value is a list of (min_mem_clock_mhz,
# bandwidth_gbps), highest threshold first; the first threshold the detected
# clock meets wins. The base name stays in GPU_BANDWIDTH as the conservative
# default used when the memory clock is unknown.
# Threshold sits between the two memory-clock regimes (GDDR5 ~4 GHz vs GDDR6
# ~6 GHz), well clear of either, so factory-OC boards do not straddle it.
GPU_MEMORY_CLOCK_VARIANTS: dict[str, list[tuple[float, float]]] = {
    # GTX 1650 shipped as the original GDDR5 (8 Gbps x 128-bit = 128 GB/s) and a
    # later GDDR6 revision (12 Gbps x 128-bit = 192 GB/s) on the same TU117 die
    # and PCI id 0x1F82, so only the memory clock distinguishes them. Measured on
    # a GDDR6 board (VBIOS 90.17.4D.00.1E): nvidia-smi reports clocks.max.memory
    # = 6001 MHz, and Qwen3-1.7B Q4_K_M decodes at 75.4 tok/s, matching the
    # 192 GB/s estimate (~78) and not 128's (~52). The GDDR5 board reports
    # ~4001 MHz (NVIDIA spec, 8 Gbps GDDR5; not independently measured here);
    # the 5500 MHz split is far from both.
    "GTX 1650": [(5500.0, 192.0), (0.0, 128.0)],
}

# GPUs whose driver name is the same for every memory size, although one size has
# a narrower or wider memory bus. Maps the VRAM in GB to that card's bandwidth;
# the size that is not listed keeps the GPU_BANDWIDTH value. Bus widths are from
# NVIDIA's and AMD's spec pages.
GPU_VRAM_VARIANTS: dict[str, dict[int, float]] = {
    "RTX 3080": {12: 912.4},  # 384-bit, the 10 GB card is 320-bit
    "RTX 3060": {8: 240.0},  # 128-bit, the 12 GB card is 192-bit
    "RTX 3050": {6: 168.0},  # 96-bit at 14 Gbps, the 8 GB card is 128-bit
    # lspci has one name for the whole family, "Navi 48 [Radeon RX 9070/9070 XT/
    # 9070 GRE]". Only the GRE has 12 GB.
    "RX 9070": {12: 432.0},
}

# Legacy NVIDIA GPUs with no CUDA support in modern llama.cpp builds.
# Kepler (compute capability 3.0/3.5) was removed in CUDA 12, so these cards
# can only be used through the Vulkan backend (Linux) in current llama.cpp.
# Entries are substrings matched case-insensitively against the GPU name, the
# same convention used by GPU_BANDWIDTH and NVIDIA_COMPUTE_CAPABILITY.
VULKAN_ONLY_GPUS: frozenset[str] = frozenset(
    {
        "Quadro K6000",
        "Quadro K5200",
        "Quadro K4200",
        "Quadro K420",
        "GTX 780",
        "GTX 770",
        "GTX 760",
    }
)
