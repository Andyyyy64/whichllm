from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GPUInfo:
    name: str
    vendor: str  # "nvidia" | "amd" | "apple" | "intel"
    vram_bytes: int
    usable_vram_bytes: int | None = None
    compute_capability: tuple[int, int] | None = None  # NVIDIA only
    cuda_version: str | None = None
    rocm_version: str | None = None
    memory_bandwidth_gbps: float | None = None  # from lookup table
    shared_memory: bool = False
    vram_overridden: bool = False
    # Apple Silicon: the whole unified memory, when vram_bytes is only the
    # part Metal lets the GPU use.
    unified_memory_bytes: int | None = None
    # AMD on Linux: the GTT, system RAM the amdgpu driver lets the GPU map.
    # A shared-memory APU's vram_bytes includes it.
    gtt_bytes: int = 0
    # The PCIe link the GPU and its slot support together. Shown only.
    pcie_generation: int | None = None
    pcie_lanes: int | None = None
    # How an NVIDIA GPU was found: "nvml", "nvidia-smi" or "device-tree".
    detected_by: str | None = None


@dataclass
class HardwareInfo:
    gpus: list[GPUInfo] = field(default_factory=list)
    cpu_name: str = "Unknown"
    cpu_cores: int = 0
    has_avx2: bool = False
    has_avx512: bool = False
    ram_bytes: int = 0
    ram_budget_bytes: int | None = None
    # RAM free when whichllm started. Shown only; --ram-budget auto reads it
    # again.
    ram_available_bytes: int | None = None
    # System RAM bandwidth in GB/s. It bounds CPU-side decode: CPU-only runs,
    # MoE experts kept in RAM and layers that do not fit on the GPU.
    ram_bandwidth_gbps: float | None = None
    # "detected" (memory modules read), "estimated" (from the CPU name),
    # "unified" (Apple or another unified-memory GPU), "override" (flag)
    # or "default" (nothing known; dual-channel DDR4-3200 is assumed).
    ram_bandwidth_source: str = "default"
    ram_bandwidth_detail: str | None = None
    # Copy bandwidth `whichllm hardware` measured. Shown only: estimates use
    # ram_bandwidth_gbps, which the CPU speed model is calibrated on.
    ram_bandwidth_measured_gbps: float | None = None
    disk_free_bytes: int = 0
    # The path whose volume disk_free_bytes was measured on (--disk-path), or
    # None when the home directory's volume was used.
    disk_path: str | None = None
    # True when --ignore-disk dropped the disk-space fit check.
    disk_ignored: bool = False
    os: str = "linux"  # "linux" | "darwin" | "windows"
    # Linux under WSL2, where CUDA pins at most about half of the RAM.
    wsl: bool = False
    budget_notes: list[str] = field(default_factory=list)
